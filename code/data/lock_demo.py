"""Demonstrate advisory flock on a separate CPU-only demonstration lock."""
import fcntl,subprocess
from pathlib import Path
p=Path('work/chapters/ch39/demo.lock'); p.parent.mkdir(parents=True,exist_ok=True); p.touch(exist_ok=True)
with p.open('r') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    r=subprocess.run(['flock','-n','-E','75',str(p),'true'])
    print('while first descriptor holds lock, second flock exit',r.returncode)
r=subprocess.run(['flock','-n','-E','75',str(p),'true'])
print('after first descriptor closes, second flock exit',r.returncode)
