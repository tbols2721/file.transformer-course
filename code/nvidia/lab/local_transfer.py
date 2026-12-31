# Provenance: from the author's Spark run directory,
# ~/file.transformer/runs/27b/local_transfer.py (2026-10-06 11:55 CDT,
# sha256 5ab91d92...9e2752fb), for Chapter 27b §27b.6. The only change is RUNS:
# the output directory. The author's run wrote runs/27b; the default is now the
# reader's work/chapters/ch27b, and RUNS_DIR=DIR names another folder (the author
# sets RUNS_DIR=runs/27b to rewrite the tracked evidence on purpose).
# Run from the repository root: OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/lab/local_transfer.py
# The last two timings need code/wmt14/data/wmt14/train.pt (Chapter 23's prepared data).
"""Local filesystem experiments; these do NOT measure LAN throughput."""
from pathlib import Path
import json, os, subprocess, time
RUNS=os.environ.get('RUNS_DIR','work/chapters/ch27b').rstrip('/')
root=Path(RUNS+'/small-files'); root.mkdir(parents=True,exist_ok=True)
for i in range(20_000):
    (root/f'{i:05d}.txt').write_text(('batch tokens gradient\n'*10))
records=[]
def timed(label,cmd):
    start=time.perf_counter()
    p=subprocess.run(['bash','-c',cmd],capture_output=True,text=True,check=True,
                     env={**os.environ,'OMP_NUM_THREADS':'4'})
    seconds=time.perf_counter()-start
    records.append(dict(label=label,command=cmd,seconds=seconds,output=p.stdout+p.stderr))
    print(f'{label}: {seconds:.3f} s',flush=True)
for d in ('rsync-copy','rsync-z-copy','tar-copy'):
    Path(RUNS+'/'+d).mkdir(exist_ok=True)
timed('20k files rsync initial',f'rsync -a {RUNS}/small-files/ {RUNS}/rsync-copy/')
timed('20k files rsync unchanged',f'rsync -a --stats {RUNS}/small-files/ {RUNS}/rsync-copy/')
timed('20k files rsync -z initial',f'rsync -az {RUNS}/small-files/ {RUNS}/rsync-z-copy/')
timed('20k files tar zstd pipeline',f'tar -C {RUNS}/small-files -cf - . | zstd -q -T1 | zstd -dq | tar -xf - -C {RUNS}/tar-copy')
timed('train.pt zstd -1 to null','zstd -q -1 -T1 -c code/wmt14/data/wmt14/train.pt > /dev/null')
p=subprocess.run(['zstd','-q','-1','-T1','-c','code/wmt14/data/wmt14/train.pt'],stdout=subprocess.PIPE,check=True)
print(f'train.pt source={Path("code/wmt14/data/wmt14/train.pt").stat().st_size} compressed={len(p.stdout)} bytes')
records.append(dict(label='train.pt size',source=Path('code/wmt14/data/wmt14/train.pt').stat().st_size,compressed=len(p.stdout)))
Path(RUNS+'/local-transfer.json').write_text(json.dumps(records,indent=2))
