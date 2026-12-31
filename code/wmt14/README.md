# `code/wmt14/` — reproducing the paper's EN→DE experiment (Chapter 23)

Three scripts, one pipeline: **prepare data → train → translate and score**.
They import `code/transformer.py` unchanged.

| Script | Does | Chapter 23 section |
|---|---|---|
| `prepare_data.py` | download (Hugging Face `datasets`), train a shared SentencePiece BPE vocabulary, encode, length-filter, measure padding waste | 23.3–23.5 |
| `train_translation.py` | paper recipe: Adam(0.9, 0.98, 1e-9), Eq. 3 schedule, label smoothing 0.1, dropout 0.1, tied embeddings, token-bucketed batches, gradient accumulation, periodic val loss + greedy BLEU, checkpoints, **averaging of the last k** | 23.6–23.7 |
| `translate.py` | greedy or beam search (beam 4, α = 0.6, max length = input + 50), SentencePiece detokenization, `sacrebleu` corpus BLEU (13a), example printing, cross-attention heatmap | 23.8–23.9 |
| `../test_translation_pipeline.py` | tests on a synthetic corpus, no network, ~2 s | |

## Install

```bash
uv pip install --python .venv/bin/python datasets sacrebleu     # sentencepiece is already installed
```

Proposed `requirements.txt` lines:

```
datasets>=3.0
sacrebleu>=2.4
sentencepiece>=0.2
```

Versions used here: `datasets` 5.1.0, `sacrebleu` 2.6.0, `sentencepiece` 0.2.2, torch 2.14 (CPU).

## A. Multi30k on CPU (minutes)

Multi30k (Elliott et al. 2016): 29,000 training pairs of English image captions
and their German translations, 1,014 validation, 1,000 test. Hub dataset
`bentrevett/multi30k`, 4.8 MB on disk.

```bash
cd /home/learner/Research/file.transformer
# 1. data (2 s after download): code/wmt14/data/multi30k/
.venv/bin/python code/wmt14/prepare_data.py --dataset multi30k

# 2a. smoke test, ~1 min: 1.9M-parameter model, 300 steps
.venv/bin/python code/wmt14/train_translation.py --quick

# 2b. the chapter's run, 15 min with 8 threads: 7.6M-parameter model, up to 1500 steps (time-capped)
OMP_NUM_THREADS=8 .venv/bin/python code/wmt14/train_translation.py \
    --steps 1500 --minutes 13.5 --warmup 600 --eval_every 150 --ckpt_every 50 --keep 5 \
    --bleu_sentences 200 --curve_fig tutorial/figures/wmt14_multi30k_curve.png

# 3. decode the test set and score
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode greedy --show 10
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode beam
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt \
    --sentence "A man in a blue shirt is riding a horse."
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt \
    --attn_fig tutorial/figures/wmt14_cross_attention.png --attn_index 3
```

Measured with exactly these commands (shared machine, 8 threads, stopped by the
time cap at step 923, 14 min 45 s wall): test BLEU 31.25 greedy / 29.63 beam for
the last checkpoint, **34.05 greedy / 33.71 beam for the 5-checkpoint average**;
greedy 41.6 s and beam 34.0 s for the 1,000 test sentences (4 threads).
`--quick` takes 1 min 13 s and reaches about 2 BLEU. Details: Chapter 23.10.

Resume an interrupted run:

```bash
.venv/bin/python code/wmt14/train_translation.py --steps 1500 --warmup 600 --resume code/wmt14/runs/multi30k/last.pt
```

## B. WMT14 EN–DE on a GPU (the paper's experiment) — (unverified)

We could not run this (no GPU in this environment). The commands are the same
scripts with different flags; sizes come from the Hub metadata (`wmt/wmt14`,
config `de-en`: 4,508,785 train pairs, 3,000 validation = newstest2013,
3,003 test = newstest2014; 818 MB download, 1.36 GB on disk).

```bash
# 1. data: ~800 MB download, SentencePiece on a 2M-sentence sample, 37k BPE vocab (paper Sec 5.1).
#    Expect (unverified) 10-30 min and ~6 GB peak RAM; the encoded train.pt is ~2 GB.
.venv/bin/python code/wmt14/prepare_data.py --dataset wmt14 --vocab_size 37000 --spm_sentences 2000000

# 2. the paper's base model. 25k tokens/step = --max_tokens x --accum.
#    On a DGX Spark (128 GB unified memory) try --max_tokens 12500 --accum 2;
#    on a 24 GB card --max_tokens 6250 --accum 4 (see Chapter 22 for the memory formula).
.venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base \
    --device cuda --max_tokens 6250 --accum 4 --steps 100000 --warmup 4000 \
    --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500

# 3. newstest2014 with the averaged model, beam 4, alpha 0.6
.venv/bin/python code/wmt14/translate.py --data code/wmt14/data/wmt14 \
    --ckpt code/wmt14/runs/wmt14/averaged.pt --mode beam --device cuda --out newstest2014.hyp
```

Targets (paper): dev PPL 4.92 / BLEU 25.8 without averaging (Table 3),
**27.3 BLEU on newstest2014 with the 5-checkpoint average** (Table 2).
`--ckpt_every 1500` approximates the paper's "10-minute intervals" at 0.4 s/step.

Expected GPU time: the paper's 8×P100 did 0.4 s/step; a single DGX Spark
(~1 PFLOP/s sparse fp4 marketing figure, roughly 100–250 TFLOP/s bf16 dense in
practice) should do a 25k-token base-model step in roughly 0.5–1.5 s, i.e.
15–40 hours for 100k steps **(unverified)**. Watch the first 10k steps: val NLL
should drop below 3 nats/token by step 10k and approach 1.6 (PPL ≈ 5) by the end.

## Outputs

```
code/wmt14/data/<dataset>/   train|valid|test.{en,de}  spm.model  spm.vocab  *.pt  stats.json
code/wmt14/runs/<dataset>/   log.jsonl  ckpt_<step>.pt (last k)  last.pt  averaged.pt
```

`averaged.pt` holds `results` (val loss / NLL / PPL / greedy BLEU for the last
checkpoint and the average) and `train_minutes`.
