#!/usr/bin/env python3
"""Clone a running GB10 Nano container, publishing 8000 on IPv4."""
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

def main():
    name='nano-gb10-1797884679'
    target='10.230.90.48'
    newname=name+'-lan'
    original=inspect(name)
    old=original['Id']
    cfg=original['Config']
    host=original['HostConfig']
    check(original['State']['Running'] and healthy('127.0.0.1'),'Nano not ready on localhost')
    check(host['NetworkMode'] in ('bridge','default') and not host['AutoRemove'],'Unexpected network or auto-remove')
    check(host['PortBindings']=={'8000/tcp':[{'HostIp':'127.0.0.1','HostPort':'8000'}]},'Unexpected port mapping')
    check(all(m['Type']=='bind' for m in original['Mounts']),'Unexpected volume')
    check(target in [i['local'] for a in json.loads(run('ip','-j','-4','addr')) for i in a.get('addr_info',[])],'Target IP absent: '+target)
    endpoint=os.environ.get('DOCKER_HOST') or run('docker','context','inspect','--format','{{.Endpoints.docker.Host}}')
    check(endpoint.startswith('unix://'),'Local Docker socket required')
    api=run('docker','version','--format','{{.Server.APIVersion}}')
    cfg['Image']=original['Image']
    if cfg.get('Hostname')==old[:12]: cfg['Hostname']=''
    host['PortBindings']['8000/tcp'][0]['HostIp']='0.0.0.0'
    payload=dict(cfg,HostConfig=host)
    print('Creating candidate from',original['Image'],flush=True)
    response=json.loads(run('curl','-sS','--noproxy','*','--unix-socket',endpoint[7:],'-H','Content-Type: application/json','--data-binary','@-','http://localhost/v'+api+'/containers/create?name='+quote(newname),input=json.dumps(payload)))
    check('Id' in response,response.get('message','Docker create failed'))
    new=response['Id']
    switched=False
    def interrupt(*args): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGHUP,interrupt)
    try:
        candidate=inspect(new)
        for key in ('Cmd','Entrypoint','Env','WorkingDir','User'):
            check(candidate['Config'][key]==cfg[key],'Config mismatch: '+key)
        for key in ('Binds','DeviceRequests','ShmSize','PortBindings','RestartPolicy'):
            check(candidate['HostConfig'][key]==host[key],'Host config mismatch: '+key)
        print('Stopping Nano, then waiting up to 30 minutes for LAN health',flush=True)
        switched=True
        run('docker','stop','-t','120',old)
        run('docker','start',new)
        end=time.monotonic()+1800
        while time.monotonic()<end:
            check(inspect(new)['State']['Running'],'Candidate exited')
            if healthy('127.0.0.1') and healthy(target):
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
