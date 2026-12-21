#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/nano-gb10"
mkdir -p "$root"
{
 exec 9>"$root/switch.lock"
exec 8>"$root/fast.lock"
flock -n 8 || { echo "Fast deploy already running"; exit 1; }
cache="$root/hf"
mkdir -p "$cache"
model=mistralai/NemoChonk-Nano-95B-A7B-Preview
(
 exec 9>&- 8>&-
 exec 7>"$root/download.lock"
 flock 7
 export HF_TOKEN=${HF_TOKEN:-}
 if [[ -z "$HF_TOKEN" && -r "$HOME/.cache/huggingface/token" ]]; then HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); fi
 for i in {1..8}; do
   echo "HF attempt $i"
   if docker run --rm --user "$(id -u):$(id -g)" -e HF_TOKEN -e HF_HOME=/hf -e HOME=/tmp \
     -e HF_HUB_DOWNLOAD_TIMEOUT=180 -e HF_HUB_ETAG_TIMEOUT=60 -e HF_HUB_DISABLE_XET=1 \
     -v "$cache:/hf" python:3.12-slim sh -ec 'pip install -q --target /tmp/lib "huggingface_hub>=0.34,<1"; PYTHONPATH=/tmp/lib python -c "$1" "$2"' sh \
     'from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision="9cd610c3f4de49ebdaed5ca745acee74757713d6",local_dir="/hf/nano",max_workers=2)' "$model"; then
     echo "HF complete"; exit 0
   fi
   sleep $((i*15))
 done
 exit 1
) > "$root/download.log" 2>&1 &
dl=$!
echo "HF log: $root/download.log"
wheel=$(python3 - <<'PY'
import urllib.request as u, urllib.parse as p, json,sys
for variant in ('cu132/',''):
    base='https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/'+variant+'vllm/'
    try:
        for w in json.load(u.urlopen(base+'metadata.json',timeout=25)):
            if w.get('package_name')!='vllm' or 'aarch64' not in w['platform_tag']: continue
            url=p.urljoin(base,w['path'])
            if not url.startswith('https://wheels.vllm.ai/'): continue
            with u.urlopen(u.Request(url,headers={'Range':'bytes=0-3'}),timeout=30) as f:
                if f.read(2)!=b'PK': continue
            print(url)
            sys.exit(0)
    except Exception as e: print(base,e,file=sys.stderr)
sys.exit('No verified ARM64 wheel. Existing build untouched. HF continues.')
PY
)
echo "Wheel: $wheel"
if ! flock -n 9; then
 python3 - <<'PY'
import os,pathlib,signal
hits=[]
for p in pathlib.Path('/proc').glob('[0-9]*'):
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if (p.stat().st_uid==os.getuid() and os.path.basename(args[0])==b'docker'
            and args[1:2]==[b'build'] and b'nano-hybrid:accb0fb8853d' in args
            and b'docker/Dockerfile' in args and (p/'cwd').resolve()==pathlib.Path.cwd()):
            hits.append(int(p.name))
    except OSError: pass
if len(hits)!=1: raise SystemExit('No unique previous build found, no process stopped')
print('Cancelling previous Docker build',hits[0])
os.kill(hits[0],signal.SIGTERM)
PY
 flock -w 90 9 || exit 1
fi

 log="$root/$(date +%Y%m%d-%H%M%S).log"
 ln -sfn "$log" "$root/latest-fast.log"
 exec > >(tee -a "$log") 2>&1
}
qwen=${QWEN_CONTAINER:-}
if [[ -z "$qwen" ]]; then
 qwen=$(python3 - <<'PY'
import json, subprocess, re, sys
def docker(*args):
    return subprocess.check_output(["docker",*args],text=True)
ids=docker("ps","-q").split()
matches=[]
for cid in ids:
    c=json.loads(docker("inspect",cid))[0]
    name=c["Name"].lstrip("/")
    cfg=c["Config"]
    desc=" ".join([name,cfg["Image"],*(c.get("Args") or [])]).lower()
    ports=c["NetworkSettings"]["Ports"] or {}
    mapped=any(b["HostPort"]=="8000" for k,v in ports.items() if k.endswith("/tcp") for b in v or [])
    host=c["HostConfig"]["NetworkMode"]=="host" and bool(re.search(r"--port[= ]+8000\b",desc))
    if (mapped or host) and "qwen" in desc and not re.search(r"asr|tts|embedding|reranker",desc):
        matches.append(name)
if len(matches)!=1:
    print("Cannot identify one Qwen on port 8000. Set QWEN_CONTAINER explicitly.",file=sys.stderr)
    print(docker("ps","--format","{{.Names}}  {{.Image}}  {{.Ports}}"),file=sys.stderr)
    sys.exit(1)
print(matches[0])
PY
 )
fi
echo "Qwen container: $qwen"
old=$(docker inspect -f '{{.Id}}' "$qwen")
check_old(){
 [[ $(docker inspect -f '{{.State.Running}} {{.HostConfig.AutoRemove}} {{.Id}}' "$qwen") == "true false $old" ]] || { echo "Qwen not safely restartable"; exit 1; }
}
check_old
name=nano-gb10-$(date +%s)
tag=nano-hybrid:$(git rev-parse --short=12 HEAD)
echo "Build $tag"
tag="$tag-fast"
git archive HEAD | DOCKER_BUILDKIT=1 docker build --platform linux/arm64 --progress plain --build-arg WHEEL="$wheel" -t "$tag" -f gb10/Fast.Dockerfile -
echo "Image ready, waiting for HF"
wait "$dl" || { tail -40 "$root/download.log"; exit 1; }
gpu=(--gpus all --env-file gb10/profile.env --shm-size=4g)
docker run --rm "${gpu[@]}" -v "$cache/nano:/model:ro" --entrypoint python "$tag" -c 'from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import _read_tensor_names; names=_read_tensor_names("/model"); assert names, "Empty checkpoint"; print("Local checkpoint headers OK:",len(names),"tensors")'
gpu_check(){
  docker run --rm "${gpu[@]}" -v "$PWD/gb10:/checks:ro" --entrypoint python "$tag" /checks/check_gpu.py
}
retry_gpu=0
if gpu_check 2>&1 | tee "$root/gpu-check.log"; then
  echo "GPU preflight OK"
elif grep -Fq 'CUDA_ERROR_OUT_OF_MEMORY) from cuDevicePrimaryCtxRetain' "$root/gpu-check.log"; then
  echo "CUDA context OOM. Retrying once after Qwen stops."
  retry_gpu=1
else
  exit 1
fi
check_old
cid=
rollback(){
 rc=$?
 trap - EXIT INT TERM
 set +e
 echo "Deploy failed (exit $rc), restoring Qwen"
 if [[ -n $cid ]]; then
   docker logs --tail 200 "$cid"
   docker stop -t 25 "$cid"
 fi
 docker start "$old" || echo "URGENT: docker start $qwen failed"
 exit "$rc"
}
trap rollback EXIT
trap 'exit 130' INT TERM
echo "Stopping $qwen"
docker stop -t 120 "$old"
if (( retry_gpu )); then
  sleep 5
  free -h || true
  nvidia-smi || true
  gpu_check
fi
cid=$(docker run -d --name "$name" "${gpu[@]}" -e HF_HUB_OFFLINE=1 \
 -v "$cache/nano:/model:ro" -p 127.0.0.1:8000:8000 "$tag" /model \
 --host 0.0.0.0 --port 8000 --served-model-name "$model" \
 --tokenizer-mode mistral --config-format mistral --load-format mistral \
 --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
 --max-model-len 1048576 --max-num-seqs 16 --mm-encoder-attn-backend TORCH_SDPA \
 --gpu-memory-utilization 0.75 --kv-cache-dtype fp8_ds_mla --kv-cache-memory-bytes 11811160064 \
 --enable-prefix-caching --max-num-batched-tokens 8192 \
 --speculative-config '{"method":"mtp","num_speculative_tokens":1}')
echo "Waiting up to 30 min for $name"
for i in {1..360}; do
 [[ $(docker inspect -f '{{.State.Running}}' "$cid") == true ]] || exit 1
 if curl -fs --max-time 3 http://127.0.0.1:8000/health >/dev/null &&
    curl -fs --max-time 3 http://127.0.0.1:8000/v1/models | grep -Fq "$model"; then
   docker logs "$cid" > "$root/server.log" 2>&1
   cat "$root/server.log"
   grep -Fq 'NANO_HYBRID_KV=1 K/V=E2M1' "$root/server.log" || exit 1
   python3 gb10/capacity.py "$root/server.log" || echo 'Check reported capacity before production'
   trap - EXIT INT TERM
   echo "READY $name. Restore with: docker stop $name && docker start $qwen"
   exit 0
 fi
 sleep 5
done
exit 1
