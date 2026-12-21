#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/nano-gb10"
mkdir -p "$root"
{
 exec 9>"$root/switch.lock"
 flock -n 9 || exit 1
 log="$root/$(date +%Y%m%d-%H%M%S).log"
 ln -sfn "$log" "$root/latest.log"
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
DOCKER_BUILDKIT=1 docker build --platform linux/arm64 \
 --build-arg BUILD_BASE_IMAGE=pytorch/manylinuxaarch64-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e \
 --progress plain --target vllm-openai \
 -f docker/Dockerfile --build-arg torch_cuda_arch_list=12.1 \
 --build-arg max_jobs=2 --build-arg nvcc_threads=2 -t "$tag" .
model=mistralai/NemoChonk-Nano-95B-A7B-Preview
cache="$root/hf"
mkdir -p "$cache"
export HF_TOKEN=${HF_TOKEN:-}
if [[ -z "$HF_TOKEN" && -r "$HOME/.cache/huggingface/token" ]]; then
 HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
echo "Download checkpoint"
docker run --rm -e HF_TOKEN -e HF_HOME=/hf -v "$cache:/hf" --entrypoint python "$tag" \
 -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision="9cd610c3f4de49ebdaed5ca745acee74757713d6",local_dir="/hf/nano",max_workers=3)' "$model"
unset HF_TOKEN
gpu=(--gpus all --env-file gb10/profile.env --shm-size=4g)
docker run --rm "${gpu[@]}" -v "$PWD/gb10:/checks:ro" --entrypoint python "$tag" /checks/check_gpu.py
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
cid=$(docker run -d --name "$name" "${gpu[@]}" -e HF_HUB_OFFLINE=1 \
 -v "$cache/nano:/model:ro" -p 127.0.0.1:8000:8000 "$tag" /model \
 --host 0.0.0.0 --port 8000 --served-model-name "$model" \
 --tokenizer-mode mistral --config-format mistral --load-format mistral \
 --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
 --max-model-len 1048576 --max-num-seqs 16 --mm-encoder-attn-backend TORCH_SDPA \
 --kv-cache-dtype fp8_ds_mla --kv-cache-memory-bytes 11811160064 \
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
