#!/usr/bin/env python3
"""Enable Nano direct mode and a second model ID with rollback."""
import json, os, signal, subprocess, sys, time, urllib.request
from urllib.parse import quote

def run(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()

def inspect(cid):
    return json.loads(run('docker','container','inspect',cid))[0]

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

model = 'mistralai/NemoChonk-Nano-95B-A7B-Preview'
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def healthy(ip):
    try:
        base='http://'+ip+':8000'
        with client.open(base+'/health',timeout=3) as r:
            if r.status != 200: return False
        with client.open(base+'/v1/models',timeout=4) as r:
            return any(m['id']==model and m['max_model_len']==1048576 for m in json.load(r)['data'])
    except (OSError,ValueError,KeyError):
        return False

alias = 'nemochonk97b'
from pathlib import Path
import tempfile

def replace_once(s, a, b):
    check(s.count(a)==1,'Unexpected vLLM source: '+a[:60])
    return s.replace(a,b)

def patch(protocol, serving):
    protocol=replace_once(protocol,'reasoning_effort: ReasoningEffort | None = Field(',
        'reasoning_effort: ReasoningEffort | Literal["off", "none"] | None = Field(')
    anchor='        # Streaming response\n        tokenizer = self.renderer.tokenizer'
    serving=replace_once(serving,anchor,'''        nano_direct = request.reasoning_effort in ("none", "off")
        if nano_direct:
            if (request.continue_final_message or not request.add_generation_prompt
                    or request.use_beam_search or request.thinking_token_budget is not None
                    or request.bad_words):
                return self.create_error_response(VLLMValidationError(
                    "Nano direct mode needs a normal generation prompt without "
                    "beam search, bad_words or thinking_token_budget.",
                    parameter="reasoning_effort"))
            # Pass a native effort through mistral-common validation.
            request = request.model_copy(update={"reasoning_effort": "low"})
''' + anchor)
    anchor='        conversation, engine_inputs = result\n\n        request_id = ('
    serving=replace_once(serving,anchor,'''        conversation, engine_inputs = result
        if nano_direct:
            from mistral_common.tokens.tokenizers.base import SpecialTokens
            tok = tokenizer.tokenizer
            begin = tok.get_special_token(SpecialTokens.begin_think)
            end = tok.get_special_token(SpecialTokens.end_think)
            for item in engine_inputs:
                ids = list(item["prompt_token_ids"])
                if ids[-2:] != [begin, end]:
                    if ids[-1:] != [begin]:
                        ids.append(begin)
                    ids.append(end)
                if len(ids) >= self.model_config.max_model_len:
                    return self.create_error_response(VLLMValidationError(
                        "No room for empty thinking block.", parameter="messages"))
                item["prompt_token_ids"] = ids

        request_id = (''')
    anchor='            self._log_inputs(\n                sub_request_id,'
    serving=replace_once(serving,anchor,'''            if nano_direct:
                # The normal text encoder cannot encode these control IDs.
                sampling_params._bad_words_token_ids = [[begin], [end]]
                sampling_params.logit_bias = {
                    **(sampling_params.logit_bias or {}), begin: -100.0, end: -100.0}
''' + anchor)
    return protocol,serving

def build(old, image):
    tag='nano-direct-base:'+image.split(':')[-1][:16]
    run('docker','tag',image,tag)
    folder='/opt/nano/vllm/entrypoints/openai/chat_completion/'
    with tempfile.TemporaryDirectory() as tmp:
        files=[Path(tmp)/n for n in ('protocol.py','serving.py')]
        for p in files:
            run('docker','cp',old+':'+folder+p.name,str(p))
        for p,src in zip(files,patch(*(f.read_text() for f in files))):
            compile(src,str(p),'exec')
            p.write_text(src)
        Path(tmp,'Dockerfile').write_text('FROM '+tag+'\nCOPY protocol.py serving.py '+folder+'\n')
        out='nano-direct:'+image.split(':')[-1][:16]
        subprocess.run(['docker','build','--pull=false','--network=none','-t',out,tmp],check=True)
        return run('docker','image','inspect','--format','{{.Id}}',out)

def smoke():
    base='http://127.0.0.1:8000/v1/'
    with client.open(base+'models',timeout=5) as r:
        names={m['id'] for m in json.load(r)['data']}
        check({model,alias}<=names,'Missing served aliases')
    for effort in ('none','off'):
        body=dict(model=alias,reasoning_effort=effort,temperature=0,max_tokens=64,
            messages=[dict(role='user',content='Reply with just the word OK.')],
            stream=effort=='off',return_token_ids=True)
        req=urllib.request.Request(base+'chat/completions',json.dumps(body).encode(),
                                   {'Content-Type':'application/json'})
        with client.open(req,timeout=180) as r:
            if body['stream']:
                chunks=[json.loads(line[6:]) for line in r if line.startswith(b'data: ') and line[6:].strip()!=b'[DONE]']
                messages=[x['delta'] for t in chunks for x in t['choices']]
            else:
                result=json.load(r)
                messages=[result['choices'][0]['message']]
                ids=result.get('prompt_token_ids') or []
                check(len(ids)>=2 and ids[-1]!=ids[-2],'Missing direct prompt suffix')
                print('Prompt suffix',ids[-2:],flush=True)
                check(not set(ids[-2:]).intersection(result['choices'][0].get('token_ids') or []),'Generated thinking delimiter')
            answer=''.join(m.get('content') or '' for m in messages)
            check(answer.strip().strip('.!').upper()=='OK' and 'THINK]' not in answer and
                  not any(m.get('reasoning') or m.get('reasoning_content') for m in messages),
                  'Direct smoke failed: '+effort)
            print(effort,'stream' if body['stream'] else 'chat','OK',flush=True)

def main():
    names=run('docker','ps','--format','{{.Names}}').splitlines()
    active=[n for n in names if n in ('nano-gb10-1797884679','nano-gb10-1797884679-lan')]
    check(len(active)==1,'Expected one running Nano container')
    name=active[0]
    newname=name+'-direct'
    print('Original:',name,flush=True)
    original=inspect(name)
    old=original['Id']
    cfg=original['Config']
    host=original['HostConfig']
    check(original['State']['Running'] and healthy('127.0.0.1'),'Nano not ready on localhost')
    check(host['NetworkMode'] in ('bridge','default') and not host['AutoRemove'],'Unexpected network or auto-remove')
    check('8000/tcp' in host['PortBindings'],'Missing port')
    check(all(m['Type']=='bind' for m in original['Mounts']),'Unexpected volume')
    endpoint=os.environ.get('DOCKER_HOST') or run('docker','context','inspect','--format','{{.Endpoints.docker.Host}}')
    check(endpoint.startswith('unix://'),'Local Docker socket required')
    api=run('docker','version','--format','{{.Server.APIVersion}}')
    cmd=list(cfg['Cmd'])
    index=cmd.index('--served-model-name')+1
    check(cmd[index]==model,'Unexpected model')
    cmd.insert(index,alias)
    cfg['Cmd']=cmd
    cfg['Image']=build(old,original['Image'])
    if cfg.get('Hostname')==old[:12]: cfg['Hostname']=''
    payload=dict(cfg,HostConfig=host)
    print('Creating candidate from',cfg['Image'],flush=True)
    response=json.loads(run('curl','-sS','--noproxy','*','--unix-socket',endpoint[7:],'-H','Content-Type: application/json','--data-binary','@-','http://localhost/v'+api+'/containers/create?name='+quote(newname),input=json.dumps(payload)))
    check('Id' in response,response.get('message','Docker create failed'))
    new=response['Id']
    switched=False
    def interrupt(*args): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGHUP,interrupt)
    try:
        candidate=inspect(new)
        check(candidate['Image']==cfg['Image'],'Image mismatch')
        for key in ('Cmd','Entrypoint','Env','WorkingDir','User'):
            check(candidate['Config'][key]==cfg[key],'Config mismatch: '+key)
        for key in ('Binds','DeviceRequests','ShmSize','PortBindings','RestartPolicy'):
            check(candidate['HostConfig'][key]==host[key],'Host config mismatch: '+key)
        print('Stopping Nano, then waiting up to 30 minutes for Nano',flush=True)
        switched=True
        run('docker','stop','-t','120',old)
        run('docker','start',new)
        end=time.monotonic()+1800
        while time.monotonic()<end:
            check(inspect(new)['State']['Running'],'Candidate exited')
            if healthy('127.0.0.1'):
                smoke()
                print('READY',newname,run('docker','port',new),flush=True)
                return
            time.sleep(5)
        raise RuntimeError('Readiness timeout')
    except BaseException:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
        print('Rollback',flush=True)
        subprocess.run(['docker','logs','--tail','25',new])
        run('docker','rm','-f',new)
        if switched:
            run('docker','start',old)
            print('Original Nano restarted. Waiting for localhost',flush=True)
            for _ in range(360):
                if healthy('127.0.0.1'):
                    print('Original Nano ready',flush=True)
                    break
                time.sleep(5)
            else: print('Original not ready. Check docker logs '+name,flush=True)
        raise
if __name__=='__main__': main()
