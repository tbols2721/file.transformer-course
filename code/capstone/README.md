```bash
.venv/bin/python code/capstone/proofs.py identity
```

```bash
cd /home/learner/Research/file.transformer
mkdir -p runs/capstone
if [ ! -e runs/capstone/NOTES.md ]; then cp code/capstone/notes_template.md runs/capstone/NOTES.md; fi
rsync -az --exclude __pycache__ code/capstone/ learner@192.0.2.11:~/file.transformer/code/capstone/
ssh -o BatchMode=yes learner@192.0.2.11
```

```bash
cd "$HOME/file.transformer"
mkdir -p runs/capstone
if [ ! -e runs/capstone/NOTES.md ]; then cp code/capstone/notes_template.md runs/capstone/NOTES.md; fi
uname -m
uptime
df -h .
nvidia-smi
```

```bash
.venv/bin/python code/capstone/proofs.py environment
```

```bash
cd "$HOME/file.transformer"
command -v python || true
source .venv/bin/activate
command -v python
cat .venv/pyvenv.cfg
.venv/bin/python -c 'import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda)'
.venv/bin/python -c 'import importlib.metadata as m; print("peft present:", any(d.metadata["Name"].lower()=="peft" for d in m.distributions()))'
```

```bash
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/code"
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/capstone/inductor"
export TRITON_CACHE_DIR="$PWD/runs/capstone/triton"
```

```bash
.venv/bin/python code/capstone/proofs.py batch
```

```bash
PYTHONPATH=code .venv/bin/python -m nvidia.sweep --help
.venv/bin/python code/capstone/scaling.py --help
```

```bash
flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python code/capstone/scaling.py grid \
  --device cuda --steps 300 --tag paper-v1
```

```bash
.venv/bin/python code/capstone/proofs.py corpus
```

```bash
mkdir -p runs/capstone/data
curl -fL --retry 3 https://www.gutenberg.org/cache/epub/100/pg100.txt -o runs/capstone/data/shakespeare_source.txt
.venv/bin/python -c 'from pathlib import Path; p=Path("runs/capstone/data"); (p/"shakespeare.txt").write_text((p/"shakespeare_source.txt").read_text(encoding="utf-8-sig").replace("\r\n","\n"),encoding="utf-8")'
wc -c runs/capstone/data/shakespeare.txt
sha256sum paper/attention_is_all_you_need.txt runs/capstone/data/shakespeare.txt
```

```bash
.venv/bin/python code/capstone/proofs.py optimization
```

```bash
BEST_SMALL_LR=0.001
MEDIUM_LR=$(.venv/bin/python -c "import math; print(float('$BEST_SMALL_LR')*math.sqrt(128/384))")
LARGE_LR=$(.venv/bin/python -c "import math; print(float('$BEST_SMALL_LR')*math.sqrt(128/768))")
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/scaling.py train \
  --size medium --device cuda --steps 300 --lr "$MEDIUM_LR" --tag bigger-v1 \
  --data runs/capstone/data/shakespeare.txt
flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python code/capstone/scaling.py train \
  --size large --device cuda --steps 300 --lr "$LARGE_LR" --tag bigger-v1 \
  --data runs/capstone/data/shakespeare.txt
```

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/nvidia/bench_optimizations.py sweep \
  --config 100M --batch 4 --block 1024 --batches 1,2,4 --steps 10 --warmup 2 --peak 98
```

```bash
PYTHONPATH=code flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python -m nvidia.run_experiment \
  --name capA-large-oom-retry --device cuda --bf16 true --steps 300 --lr "$LARGE_LR" \
  --d-model 768 --layers 12 --heads 12 --kv-heads 4 --d-ff 2048 \
  --batch 2 --block 1024 --accum 2 --warmup 30 --data runs/capstone/data/shakespeare.txt
```

```bash
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/nvidia/bench_optimizations.py fixes \
  --config 10M --batch 64 --block 512 --steps 30 --warmup 5 --peak 98
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/scaling.py train \
  --size medium --device cuda --steps 300 --lr "$MEDIUM_LR" --tag bigger-sdpa-compiled-v1 \
  --sdpa --compile --data runs/capstone/data/shakespeare.txt
```

```bash
.venv/bin/python code/capstone/proofs.py artifacts
```

```bash
MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl" .venv/bin/python code/capstone/scaling.py plot
cat work/chapters/ch37/A_throughput.csv
```

```bash
.venv/bin/python code/capstone/proofs.py translation
```

```bash
cd "$HOME/file.transformer"
du -sh code/wmt14/data/wmt14
ls -lh code/wmt14/data/wmt14/{train.pt,valid.pt,test.pt,spm.model,test.en,test.de}
sha256sum code/wmt14/data/wmt14/spm.model code/wmt14/data/wmt14/test.en code/wmt14/data/wmt14/test.de
```

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/wmt14/prepare_data.py \
  --dataset wmt14 --vocab_size 37000 --spm_sentences 2000000
```

```bash
bash code/nvidia/remote_run.sh --here capstone/B-smoke \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" timeout 900 .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 300 --warmup 4000 --eval_every 300 --ckpt_every 300 --keep 5 --bleu_sentences 100 --out runs/capstone/B-smoke'
tail -f runs/capstone/B-smoke.log
```

```bash
.venv/bin/python code/capstone/proofs.py lifetime
```

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
rows=[json.loads(s) for s in Path('runs/capstone/B-smoke/log.jsonl').read_text().splitlines()]
r=rows[-1]
s=r['elapsed_s']/r['step']
print(f'smoke: {s:.3f} s/update; 100k extrapolation: {s*100000/3600:.2f} h')
PY
```

```bash
bash code/nvidia/remote_run.sh --here capstone/B-full \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500 --out runs/capstone/B-full'
```

```bash
tail -n 5 runs/capstone/B-full.log
ls -lh runs/capstone/B-full/{last.pt,ckpt_*.pt,log.jsonl}
ps -eo pid,pgid,sid,tty,etime,args | rg 'train_translation|tmux'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

```bash
.venv/bin/python -c 'import torch; c=torch.load("runs/capstone/B-full/last.pt",map_location="cpu",weights_only=False); print("saved step",c["step"])'
bash code/nvidia/remote_run.sh --here capstone/B-resume \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500 --out runs/capstone/B-full --resume runs/capstone/B-full/last.pt'
```

```bash
.venv/bin/python code/capstone/proofs.py budget
```

```bash
cd "$HOME/file.transformer"
export PATH="$HOME/.local/bin:$PATH"
brev ls                     # "logged out"? run: brev login --skip-browser (Chapter 34 §34.6 Step 1)
brev create capstone-h100 --type gpu_1x_h100_sxm5 --dry-run
echo "$(date -Is) approved capstone-h100 gpu_1x_h100_sxm5 rate=\$____/h cap=\$____" >> runs/capstone/BREV_APPROVED
timeout 1500 brev create capstone-h100 --type gpu_1x_h100_sxm5 --timeout 1200
brev ls
brev refresh
```

```bash
ssh -o RequestTTY=no capstone-h100 'mkdir -p "$HOME/workspace/file.transformer"'
bash code/nvidia/brev_sync.sh push capstone-h100 --data
ssh -o RequestTTY=no capstone-h100 'cd "$HOME/workspace/file.transformer" && ls -l code/wmt14/data/wmt14 && sha256sum code/wmt14/data/wmt14/{spm.model,train.pt}'
sha256sum code/wmt14/data/wmt14/{spm.model,train.pt}
ssh -t capstone-h100 'bash "$HOME/workspace/file.transformer/code/nvidia/brev_bootstrap.sh" --mode venv'
ssh -t capstone-h100
```

```bash
cd "$HOME/workspace/file.transformer"
source .brev_env.sh
.venv/bin/python -c 'import platform, torch; print(platform.machine()); print(torch.__version__); print(torch.version.cuda)'
nvidia-smi
```

```bash
.venv/bin/python code/capstone/proofs.py backup
```

```bash
tmux new -s capstone-smoke
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 300 --warmup 4000 --eval_every 300 --ckpt_every 300 --bleu_sentences 100 \
  --out runs/capstone/B-smoke
```

```bash
tmux new -s capstone-full
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 60000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 \
  --bleu_sentences 500 --minutes 180 --out runs/capstone/B-full
```

```bash
cd "$HOME/file.transformer"
tmux new -s capstone-backup
while true; do bash code/nvidia/brev_sync.sh pull capstone-h100 runs/capstone/B-full; sleep 600; done
```

```bash
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 \
  --bleu_sentences 500 --minutes 120 --out runs/capstone/B-full \
  --resume runs/capstone/B-full/last.pt
```

```bash
bash code/nvidia/brev_sync.sh pull capstone-h100 runs/capstone/B-full
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
p=Path('runs/brev/capstone-h100/runs/capstone/B-full')
for name in ['last.pt','averaged.pt']:
    c=torch.load(p/name,map_location='cpu',weights_only=False)
    print(name,c['step'],c.get('averaged_from','optimizer resume checkpoint'))
for f in sorted(p.glob('ckpt_*.pt')):
    print(f.name,torch.load(f,map_location='cpu',weights_only=False)['step'])
PY
brev delete capstone-h100
brev ls
```

```bash
.venv/bin/python code/capstone/proofs.py evaluation
```

```bash
cd "$HOME/file.transformer"
B_CKPT=runs/brev/capstone-h100/runs/capstone/B-full/averaged.pt
.venv/bin/python -c "import torch; c=torch.load('$B_CKPT',map_location='cpu',weights_only=False); print(c['step']); print(c['averaged_from'])"
flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/translate.py \
  --ckpt "$B_CKPT" --data code/wmt14/data/wmt14 --split test --device cuda \
  --mode beam --beam 4 --alpha 0.6 --show 5 --out runs/capstone/B-hyp.de
.venv/bin/sacrebleu code/wmt14/data/wmt14/test.de -i runs/capstone/B-hyp.de -m bleu -tok 13a
```

```bash
.venv/bin/python code/capstone/proofs.py lora
```

```bash
cd "$HOME/file.transformer"
export HF_HOME="$PWD/runs/hf_cache"
.venv/bin/hf cache --help
.venv/bin/hf cache list
.venv/bin/python code/capstone/lora.py --help
```

```bash
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
```

```bash
MODEL_REVISION=main   # or the cached commit main pointed to on 2026-10-06: 7ae557604adf67be50417f59c2c2f167def9a775
.venv/bin/python code/capstone/lora.py data
```

```bash
.venv/bin/python code/capstone/proofs.py mask
```

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py before \
  --device cuda --revision "$MODEL_REVISION"
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/lora.py train \
  --device cuda --revision "$MODEL_REVISION" --epochs 1 --lr 0.0002
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py after \
  --device cuda --revision "$MODEL_REVISION"
```

```bash
mkdir -p runs/capstone/C-two
cp runs/capstone/C/{train.jsonl,heldout.jsonl} runs/capstone/C-two/
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/lora.py train \
  --out runs/capstone/C-two --device cuda --revision "$MODEL_REVISION" --epochs 2 --lr 0.0002
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py after \
  --out runs/capstone/C-two --device cuda --revision "$MODEL_REVISION"
```

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('runs/capstone/C')
for phase in ['before','after']:
    rows=[json.loads(s) for s in (p/f'{phase}.jsonl').read_text().splitlines()]
    correct=0
    for r in rows:
        try: ok=json.loads(r['answer'].strip())==json.loads(r['reference'])
        except (ValueError,TypeError): ok=False
        correct+=ok
        print(phase,r['prompt'],repr(r['answer']),ok)
    print(phase,'JSON exact answers',correct,'/',len(rows))
PY
```

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py merge \
  --device cuda --revision "$MODEL_REVISION"
```

```bash
.venv/bin/python code/evals/harness.py --task arithmetic --dry-run --model runs/capstone/C/merged
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/evals/harness.py --task arithmetic \
  --model Qwen/Qwen2.5-0.5B-Instruct --revision "$MODEL_REVISION" --device cuda \
  --out runs/capstone/C-eval/base --cache runs/capstone/C-eval/cache-base
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/evals/harness.py --task arithmetic \
  --model runs/capstone/C/merged --device cuda \
  --out runs/capstone/C-eval/merged --cache runs/capstone/C-eval/cache-merged
```

```bash
.venv/bin/python code/capstone/proofs.py reflection
```

```bash
cd /home/learner/Research/file.transformer
rsync -az learner@192.0.2.11:~/file.transformer/runs/capstone/ runs/capstone/
rsync -az 'learner@192.0.2.11:~/file.transformer/runs/36/capA-*' runs/36/
```
