#!/usr/bin/env python3
"""Bounded read-only host probes plus owned fixtures. Store exact stdout/status."""
import json, os, pathlib, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parents[3]
OUT=ROOT/'work/day0/linux'
OUT.mkdir(parents=True,exist_ok=True)
ENV={'PATH':os.environ.get('PATH','/usr/bin:/bin'),'HOME':str(pathlib.Path.home()),'USER':os.environ.get('USER','learner'),'LC_ALL':'C','OMP_NUM_THREADS':'4','XDG_RUNTIME_DIR':f'/run/user/{os.getuid()}','DBUS_SESSION_BUS_ADDRESS':f'unix:path=/run/user/{os.getuid()}/bus'}
PROBES={
'identity':"hostname; uname -srm; cat /etc/os-release | head -6; ps -p 1 -o pid,ppid,comm; id",
'root':"ls /; ls -ld /bin /sbin /lib /tmp /dev /proc /sys /run; findmnt -T /tmp -o TARGET,SOURCE,FSTYPE,OPTIONS",
'disk':"lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS; df -h .; df -i .; findmnt -T . -o TARGET,SOURCE,FSTYPE,OPTIONS; head -3 /proc/mounts; systemctl list-timers fstrim.timer --no-pager",
'permissions':"ls -l /usr/bin/passwd /dev/nvidia*; getcap /usr/bin/ping; getent group docker video render",
'users':"id; getent passwd \"$(id -un)\"; getent passwd nobody; who | cut -c1-45; w -h | awk '{print $1,$2,$4,$5,$6,$7}'; last -n 2 -w | cut -c1-45; loginctl show-user \"$(id -u)\" -p Linger -p State -p Sessions",
'path':"printf '%s\\n' \"$PATH\"; type -a python python3 uv nvcc; command -v python3; hash -r; env -i PATH=/usr/bin:/bin /bin/bash --noprofile --norc -c 'command -v python3; command -v nvcc || printf \"nvcc absent from PATH\\n\"'; /usr/local/cuda/bin/nvcc --version | tail -4",
'process':"ps -ef --forest | awk 'NR<=12 {print $1,$2,$3,$4,$5,$6,$7,$8}'; pstree -p 1 | head -8; ps -p $$ -o pid,ppid,pgid,sid,tty,stat,ni,comm; cat /proc/self/cgroup; free -g; head -5 /proc/meminfo; ulimit -Sn; ulimit -Hn; lscpu -e=CPU,CORE,SOCKET,ONLINE | head -24; taskset -pc $$",
'proc':"printf 'direct proc entries='; find /proc/$$ -mindepth 1 -maxdepth 1 -printf x | wc -c; head -8 /proc/$$/status; tr '\\0' ' ' < /proc/$$/cmdline; printf '\\n'; ls -l /proc/$$/fd; head -3 /proc/$$/maps; head -5 /proc/$$/limits",
'packages':"dpkg-query -W bash systemd coreutils openssh-client; dpkg -S /usr/bin/bash; dpkg -L bash | head -8; apt-cache policy bash | head -10; apt-mark showhold; snap list | head -8; ls /etc/apt/sources.list.d; ldd /usr/bin/printf; command -v locate updatedb ncdu iostat pidstat perf sar smartctl zstd",
'systemd':"systemctl --user is-system-running; systemctl list-units --type=service --state=running --no-pager | head -12; systemctl list-timers --no-pager | head -8; systemd-analyze; journalctl --user -p err -b -n 2 --no-pager",
'storage':"lsblk -f; swapon --show; cat /proc/sys/fs/inotify/max_user_watches /proc/sys/fs/inotify/max_user_instances; findmnt -t tmpfs -o TARGET,FSTYPE | head -8; du -xh --max-depth=1 code/day0/linux | sort -h",
'network':"ip -br addr; ip route show default; ip route get 127.0.0.1; ip neigh show | head -2; ss -ltnp | head -6; ss -s; resolvectl status | head -15; getent hosts localhost; hostname -I; curl --version | head -1; ssh -V; ssh -G -F /dev/null localhost 2>/dev/null | awk '$1==\"hostname\" || $1==\"port\" || $1==\"forwardagent\"'; cat /proc/net/dev | head -4; ip -s link show lo | head -8; curl --noproxy '*' --max-time 3 -I http://127.0.0.1:9",
'performance':"vmstat 1 3; top -b -H -n 1 -p $$ | head -12; for p in /proc/pressure/*; do printf '%s\\n' \"$p\"; cat \"$p\"; done; iostat -xz 1 2; pidstat -p $$ 1 1",
'gpu':"flock -w 10 /home/learner/file.transformer/.gpu.lock timeout 300 nvidia-smi dmon -c 1",
}
def run(name,cmd):
 p=subprocess.run(['/bin/bash','--noprofile','--norc','-c',cmd],cwd=ROOT,env=ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=35)
 item={'command':cmd,'output':p.stdout,'status':p.returncode,'surface':'Spark host CLI'}
 (OUT/(name+'.json')).write_text(json.dumps(item,indent=2)+'\n')
 print(name,p.returncode,len(p.stdout))
 return item
if __name__=='__main__':
 for name in (sys.argv[1:] or PROBES): run(name,PROBES[name])
