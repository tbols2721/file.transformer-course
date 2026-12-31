"""Time one locked final measurement, preserve source snapshots and prior evidence.
Run ONLY inside flock ~/file.transformer/.gpu.lock timeout 480, as documented in REPORT.md.
Usage: ch59_gpu_job.py NAME [--out DIR]; DIR defaults to your work/chapters/ch59
(--out runs/59 reproduces the author's reference location).
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from ch59_run import resolve_out,rel
OUT=resolve_out(sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else 'work/chapters/ch59')
JOBS={
 'judge_qwen25':['ch59_run.py','judge','--device','cuda'],
 'long_qwen25':['ch59_run.py','long','--device','cuda'],
 'agent_qwen3':['ch59_run.py','agent','--model','qwen3','--device','cuda'],
 'code_qwen25':['ch59_run.py','code','--model','qwen25','--device','cuda'],
 'code_qwen3':['ch59_run.py','code','--model','qwen3','--device','cuda'],
 'safety_qwen25':['ch59_run.py','safety','--device','cuda'],
 'rag_answers':['ch59_rag.py','--answers','--device','cuda'],
}
name=sys.argv[1];args=JOBS[name];history=OUT/'initial';history.mkdir(exist_ok=True)
for suffix in ('.json','.log'):
 p=OUT/(name+suffix)
 if p.exists() and not (history/p.name).exists():shutil.copy2(p,history/p.name)
archive=OUT/'source_snapshot';archive.mkdir(exist_ok=True)
for p in (ROOT/'code/evals').glob('ch59*.py'):shutil.copy2(p,archive/p.name)
for p in [ROOT/'code/evals/harness.py',ROOT/'code/evals/scorers.py',ROOT/'code/19_moe_rag_agents.py',ROOT/'code/eval/judge.py']:
 shutil.copy2(p,archive/p.name)
start=time.perf_counter();stamp=time.time()
with (OUT/(name+'_final.log')).open('w') as f:
 r=subprocess.run([sys.executable,str(ROOT/'code/evals'/args[0]),*args[1:],'--out',rel(OUT)],stdout=f,stderr=subprocess.STDOUT,timeout=465)
elapsed=time.perf_counter()-start
record=dict(job=name,exit_code=r.returncode,locked_job_seconds=elapsed,gpu_budget_minutes=elapsed/60,start_epoch=stamp,device='cuda',includes='child interpreter startup, model loading, inference and scoring; excludes waiting for flock')
(OUT/(name+'_timing.json')).write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(r.returncode)
