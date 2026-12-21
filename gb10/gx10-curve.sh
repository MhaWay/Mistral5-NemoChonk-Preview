#!/bin/bash
set -euo pipefail
k=7.0.0-1025-nvidia
d=/usr/local/lib/gx10-curve
unit=gx10-curve.service
[[ $(uname -r) == "$k" && $(cat /sys/class/dmi/id/board_name) == GX10 ]] || exit 1
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
cd "$t"
if [[ ${1:-} != --update ]]; then
git -C "$HOME/dgx-spark-fan-control" show 6de7583:kernel/dgx_ec_fan_control.c > gx10_curve.c
echo '88a98b671fe0bbcf7f6c32712ae5138428fc95ef1e9bf1cf7dcb5e6a87560e8d  gx10_curve.c' | sha256sum -c -
sed -i 's/return dmi_match(DMI_BOARD_NAME, "P4242");/return dmi_match(DMI_BOARD_NAME, "GX10") \&\& dmi_match(DMI_SYS_VENDOR, "ASUSTeK COMPUTER INC.");/;s/"dgx-ec-fan-control"/"gx10-curve"/g;s/"dgx_ec_fan_floor"/"gx10_floor"/g' gx10_curve.c
printf 'obj-m := gx10_curve.o\n' > Makefile
make -C "/lib/modules/$k/build" M="$t" modules
key=/var/lib/shim-signed/mok/MOK
sudo "/lib/modules/$k/build/scripts/sign-file" sha256 "$key.priv" "$key.der" "$t/gx10_curve.ko"
fi
cat > curve.py <<'PY'
from pathlib import Path
import signal, time, subprocess
from threading import Event
stop=Event()
for sig in (signal.SIGTERM,signal.SIGINT):
    signal.signal(sig,lambda *args: stop.set())
thermal=Path('/sys/class/thermal')
def locate(pattern,name):
    matches=[]
    seen={}
    for p in thermal.glob(pattern):
        labels=[]
        for attr in ('type','device/path','device/firmware_node/path','label'):
            try: value=(p/attr).read_text().strip()
            except OSError: continue
            labels.append(value.rsplit('.',1)[-1].lstrip(chr(92)))
        seen[p.name]=labels
        if name in labels: matches.append(p)
    if len(matches)!=1: raise RuntimeError((name,seen))
    print(name,matches[0],flush=True)
    return matches[0]
steps=[(50,1,2700),(55,3,4500),(60,4,5400),(65,6,7200),(70,8,9000),(75,10,11250),(80,12,13500)]
def choose(temp,old):
    idx=sum(temp>=t for t,_,_ in steps)
    while old>idx and temp<steps[old-1][0]-(8 if old==len(steps) else 5):
        old-=1
    return max(old,idx)
def sensors():
    zones=[locate('thermal_zone*',z)/'temp' for z in ('TGPU','TSOC')]
    for name in ('TS0E','TS0P','TS1E','TS1P','TUNC'):
        try: zones.append(locate('thermal_zone*',name)/'temp')
        except RuntimeError: print('Unavailable',name,flush=True)
    return zones
def run():
    c=locate('cooling_device*','gx10_floor')/'cur_state'
    zones=sensors()
    if int((c.parent/'max_state').read_text())!=12: raise RuntimeError('unexpected state table')
    hw=next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='dgx_ec_fan')
    old=0
    count=0
    try:
        if int(c.read_text())!=0: raise RuntimeError('busy')
        while not stop.is_set():
            temps=[int(p.read_text())/1000 for p in zones]
            if not all(0<t<150 for t in temps): raise RuntimeError(temps)
            idx=choose(max(temps),old)
            _,state,rpm=steps[idx-1] if idx else (0,0,'auto')
            if idx!=old or count%(3 if max(temps)>=70 else 15)==0:
                if int(c.read_text())!=state: c.write_text(str(state))
                if int(c.read_text())!=state: raise RuntimeError('floor mismatch')
                fans=[int((hw/f'fan{i}_input').read_text()) for i in (1,2)]
                print('peak',max(temps),zones[temps.index(max(temps))].parent.name,'GPU/SoC',temps[:2],'floor',rpm,'RPM',fans,flush=True)
                if not all(fans): raise RuntimeError('zero RPM')
                if count==0: subprocess.run(['/usr/bin/systemd-notify','--ready'],check=True)
            old=idx
            count+=1
            stop.wait(2)
    finally:
        c.write_text('0')
        if int(c.read_text())!=0: raise RuntimeError('CHECK RESTORE')
        print('AUTO verified',flush=True)
if __name__=='__main__': run()
PY
if [[ ${1:-} == --update ]]; then
    sudo -v
    systemctl is-active "$unit"
    if pgrep -u "$USER" -f '[t]ool-eval-bench .*--needle-only' >/dev/null; then echo 'STOP: Needle active'; exit 1; fi
    python3 - <<'PY'
from curve import sensors
for p in sensors():
    t=int(p.read_text())
    if not 0<t<60000: raise SystemExit(f'STOP {p}: {t/1000} C, wait for cooldown')
PY
    sudo cp -p "$d/curve.py" "$d/curve.py.previous"
    sudo install -m644 curve.py "$d/curve.py.new"
    sudo mv "$d/curve.py.new" "$d/curve.py"
    if ! sudo systemctl restart "$unit"; then
        sudo cp -p "$d/curve.py.previous" "$d/curve.py"
        sudo systemctl restart "$unit"
        echo 'Rolled back'
        exit 1
    fi
    sudo journalctl -u "$unit" -n14 --no-pager
    exit 0
fi
ins=$(command -v insmod)
rm_mod=$(command -v rmmod)
cat > "$unit" <<EOF
[Unit]
Description=GX10 additive RPM curve
ConditionKernelVersion=$k
After=systemd-modules-load.service nvfancontrol.service
[Service]
Type=notify
NotifyAccess=all
ExecStartPre=$ins $d/gx10_curve.ko
ExecStart=/usr/bin/python3 -I $d/curve.py
ExecStopPost=/bin/sh -c "if test -d /sys/module/gx10_curve; then $rm_mod gx10_curve; fi"
TimeoutStartSec=30
TimeoutStopSec=30
[Install]
WantedBy=multi-user.target
EOF

sudo systemctl stop "$unit" 2>/dev/null || true
[[ ! -L /sys/bus/arm_ffa/devices/arm-ffa-18/driver && ! -d /sys/module/gx10_curve && ! -d /sys/module/nvfancontrol ]] || { echo BUSY; exit 1; }
sudo install -d -m755 "$d"
sudo install -m644 gx10_curve.ko curve.py "$d/"
sudo install -m644 "$unit" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start "$unit" || { sudo journalctl -u "$unit" -n20 --no-pager; exit 1; }
sudo systemctl is-active "$unit"
sudo systemctl enable "$unit"
sudo journalctl -u "$unit" -n12 --no-pager
