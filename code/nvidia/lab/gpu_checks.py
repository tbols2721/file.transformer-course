# Historical Chapter 28b demo, copied from runs/28b/gpu_checks.py on 2026-10-06.
# Host-specific reference; inspect before running. GPU demos require the shared lock.
# Changed since: gpu-load.csv goes to work/chapters/ch28b (the reader's lesson folder);
# RUNS_DIR=DIR names another folder (the author's run wrote runs/28b).
import os, subprocess, time, csv
from pathlib import Path
import torch
root=Path.cwd(); torch.set_num_threads(4); torch.manual_seed(0)
runs=Path(os.environ.get('RUNS_DIR',root/'work/chapters/ch28b'))
print('torch',torch.__version__,'runtime',torch.version.cuda,flush=True)
# Allocator-enforced OOM: request only 32 MiB against a 12 MiB budget.
# No attempt to exhaust shared physical memory.
torch.cuda.set_per_process_memory_fraction(0.0001)
try:
 torch.empty(8*1024*1024,device='cuda',dtype=torch.float32)
 print('unexpected allocation succeeded')
except torch.OutOfMemoryError:
 print('controlled allocator OOM caught; requested 32 MiB with fraction=0.0001',flush=True)
torch.cuda.set_per_process_memory_fraction(1.0)
# CPU-only timings use no GPU but share this bounded experiment process.
for threads in (4,10,20):
 torch.set_num_threads(threads); a=torch.randn(2048,2048); b=torch.randn(2048,2048)
 for _ in range(2): a@b
 t=time.perf_counter()
 for _ in range(5): a@b
 print(f'CPU 2048 matmul threads={threads}: {(time.perf_counter()-t)/5*1000:.3f} ms',flush=True)
torch.set_num_threads(4)
print('=== required 8192 benchmark, 60 repetitions ===',flush=True)
subprocess.run(['.venv/bin/python','code/nvidia/bench_matmul.py','--sizes','8192','--reps','60'],check=True)
# Sustain a five-minute bf16 load; no training and <1 GB tensors.
a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); b=a.clone()
rows=[]; start=time.monotonic(); next_sample=0
while time.monotonic()-start < 300:
 for _ in range(20): c=a@b
 torch.cuda.synchronize()
 elapsed=time.monotonic()-start
 if elapsed>=next_sample:
  output=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
  rows.append([f'{elapsed:.1f}',*next(csv.reader([output],skipinitialspace=True))]); print('load',rows[-1],flush=True)
  next_sample+=10
runs.mkdir(parents=True,exist_ok=True)
with (runs/'gpu-load.csv').open('w') as f:
 w=csv.writer(f); w.writerow(['elapsed_s','temp_C','power_W','sm_MHz','util_pct']); w.writerows(rows)
print('GPU checks DONE',flush=True)
