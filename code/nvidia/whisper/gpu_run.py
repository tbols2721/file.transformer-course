#!/usr/bin/env python3
"""Per-job flock + 900s bound, with job residency and sampled GPU board energy.
The launcher itself uses no CUDA. It holds no lock while waiting for another job.
Logs, telemetry and the gpu-jobs.jsonl ledger go to work/day0/whisper unless WHISPER_OUT
names another folder; the wrapped command inherits WHISPER_OUT.
"""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/nvidia'))
from whisper_paths import out_dir
p=argparse.ArgumentParser()
p.add_argument('--inside',action='store_true')
p.add_argument('name')
p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args()
if not a.command: p.error('command required')
if not a.inside:
    raise SystemExit(subprocess.call(['flock',str(ROOT/'.gpu.lock'),'timeout','--kill-after=10','900',
        sys.executable,str(Path(__file__).resolve()),'--inside',a.name,*a.command]))
out=out_dir(); out.mkdir(parents=True,exist_ok=True)
run_name=a.name
if (out/f'{run_name}.stdout.txt').exists():
    run_name=f'{a.name}-{time.time_ns()}'
start=time.monotonic()
rows=[]
with (out/f'{run_name}.stdout.txt').open('w') as log:
    proc=subprocess.Popen(a.command,stdout=log,stderr=subprocess.STDOUT,
                          env=dict(os.environ,OMP_NUM_THREADS='4',WHISPER_GPU_LOCKED='1',WHISPER_OUT=str(out)))
    def terminate(signum, frame):
        raise TimeoutError('bounded job terminated')
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        while proc.poll() is None:
            smi=subprocess.run(['nvidia-smi','--query-gpu=power.draw,memory.used,utilization.gpu',
                                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            rows.append([time.monotonic()-start,*[v.strip() for v in smi.stdout.strip().split(',')]])
            time.sleep(1)
        rc=proc.returncode
    except (TimeoutError, subprocess.TimeoutExpired):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        proc.terminate()
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        rc=124
elapsed=time.monotonic()-start
with (out/f'{run_name}.telemetry.csv').open('w') as f:
    writer=csv.writer(f); writer.writerow(['seconds','power_w','memory_mib','utilization_percent']); writer.writerows(rows)
energy=0.; valid=0
for prev,cur in zip(rows,rows[1:]):
    try:
        energy+=(float(prev[1])+float(cur[1]))/2*(cur[0]-prev[0]); valid+=1
    except (ValueError,IndexError): pass
record=dict(name=a.name,artifact_prefix=run_name,date=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            seconds=elapsed,gpu_minutes=elapsed/60,exit_code=rc,
            sampled_board_wh=energy/3600 if valid else None,samples=len(rows))
with (out/'gpu-jobs.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(rc)
