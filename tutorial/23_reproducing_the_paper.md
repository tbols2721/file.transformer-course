# Chapter 23: Reproducing the paper: English→German translation end to end

> **Level:** 301. Assumes Chapters 7 (architecture), 9 (the lab), 10 (training and inference), 14 (tokenization), 19 (a full training script with checkpoints).
> **Goal:** Run the paper's experiment as a complete pipeline, data download → shared BPE vocabulary → token-bucketed batches → the §5 training recipe → checkpoint averaging → beam search with the length penalty → `sacrebleu`. On CPU you watch translation emerge on a 29k-sentence corpus in 15 minutes; with a GPU you point the same scripts at WMT14 and aim for the paper's 27.3 BLEU.
> **Code:** `code/wmt14/prepare_data.py`, `code/wmt14/train_translation.py`, `code/wmt14/translate.py`, `code/wmt14/README.md`; tests in `code/test_translation_pipeline.py`. · notebook: [notebooks/nb23_reproducing_the_paper.ipynb](../notebooks/nb23_reproducing_the_paper.ipynb)

---

## 23.1 What "reproducing" means here

Chapters 7, 10 and 21 took the paper apart. Chapter 9 trained the architecture on digit reversal, which proves the machine works but says nothing about language. This chapter closes the gap: the exact training recipe of §5, applied to real English→German text, measured with the metric the paper reports.

Two honest caveats before we start.

1. **The real experiment needs a GPU.** The base model trains on 4.5 million sentence pairs for 100,000 steps of 25,000 tokens, 12 hours on 8 P100s (§5.2). We cannot run that here, and we mark every statement about the full run **(unverified)**. What we *can* run, and did, is the identical pipeline on **Multi30k** (29,000 pairs) on a CPU for 15 minutes. Every number in 23.10 comes from that run.
2. **"Reproducing" means the recipe, not a bit-exact rerun.** The authors used tensor2tensor with its own tokenizer, data order and random seeds. We use `code/transformer.py` and SentencePiece. If you follow 23.11 on a GPU and land within ±0.5 BLEU of 27.3, you have reproduced the paper in the sense that matters.

The pipeline has three scripts. Each one is importable, and the tests exercise their functions on a synthetic corpus without any download.

```
prepare_data.py     download -> SentencePiece BPE -> ids -> length filter -> (batching helpers)
train_translation.py  Transformer + Adam + Eq. 3 + label smoothing + accumulation + ckpt averaging
translate.py        greedy / beam search -> detokenize -> sacrebleu -> examples, attention heatmap
```

### 🧠 Think: the question behind this chapter

Can we make a translation pipeline cheaper without silently changing what an update means? [Vaswani and colleagues](../paper/explainers/attention_is_all_you_need_1706.03762.md) grouped approximate lengths in §5.1. Fixed sentence counts look like a fair baseline until padded cells and actual target tokens are counted separately. Predict whether sorting reduces padding when both methods process identical examples and have identical batch-size lists.

Prediction: ____ (write it in your log before continuing)

---

## 23.2 The paper's setup as a checklist

Everything the paper says about *how* it trained and evaluated, with the line of our code that does it. Keep this table open while you read the scripts.

| # | Paper says | Where | Our code |
|---|---|---|---|
| 1 | WMT14 EN–DE, 4.5M pairs; dev newstest2013; test newstest2014 | §5.1, Table 3 caption | `prepare_data.py`: `DATASETS["wmt14"] = ("wmt/wmt14", "de-en", ...)`; HF splits `validation` (3,000) and `test` (3,003) |
| 2 | BPE, shared source–target vocabulary of ~37,000 | §5.1 | `train_spm([train.en, train.de], ..., vocab_size=37000, model_type="bpe")`: one model trained on both files |
| 3 | Batches by approximate length, ~25,000 source + 25,000 target tokens | §5.1 | `bucket_batches(src, tgt, max_tokens)` + `--accum`: `--max_tokens 6250 --accum 4` |
| 4 | Adam, $\beta_1=0.9,\ \beta_2=0.98,\ \epsilon=10^{-9}$ | §5.3 | `make_optimizer_and_scheduler` in `transformer.py` (imported, not re-written) |
| 5 | Eq. 3 schedule, warmup 4000 | §5.3 | same call: `LambdaLR` × `noam_lr(step, d_model, warmup)`; `--warmup 4000` |
| 6 | Residual dropout 0.1, on sub-layer outputs and embeddings+PE | §5.4 | `TransformerConfig(dropout=0.1)`: `SublayerConnection`, `PositionalEncoding` |
| 7 | Label smoothing $\epsilon_{ls}=0.1$ | §5.4 | `label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=0)` |
| 8 | Tied input embeddings and pre-softmax matrix | §3.4 | `TransformerConfig(share_embeddings=True)` (needs the shared vocabulary of row 2) |
| 9 | Base: 100,000 steps; checkpoints every 10 minutes; average the last 5 | §5.2, §6.1 | `--steps 100000 --ckpt_every 1500 --keep 5`; `average_checkpoints(paths)` |
| 10 | Beam search, beam 4, length penalty $\alpha=0.6$ | §6.1 | `beam_search(model, src, max_len, BOS, EOS, beam_size=4, alpha=0.6)` from `transformer.py` |
| 11 | Max output length = input length + 50, stop early when possible | §6.1 | `max_len = min(len(s) + 50, model.cfg.max_len)` in `beam_translate` / `greedy_translate` |
| 12 | BLEU on newstest2014 | Table 2 | `sacrebleu.corpus_bleu(hyps, [refs])` on detokenized text, default `13a` tokenization |
| 13 | Dev PPL 4.92 / BLEU 25.8 without averaging; test 27.3 with | Table 3, Table 2 | `log.jsonl` (`val_ppl`, `val_bleu`); `translate.py` |

Row 2 matters more than it looks: the shared vocabulary is what makes row 8 possible, and row 8 removes 2 × 37,000 × 512 ≈ 38M parameters that the model would otherwise carry (Chapter 8.12).

---

## 23.3 Getting the data

### The two corpora

| | Multi30k | WMT14 EN–DE |
|---|---|---|
| Content | captions of Flickr images, translated by professionals | news, parliament proceedings (Europarl), web crawl |
| Train / valid / test pairs | 29,000 / 1,014 / 1,000 | 4,508,785 / 3,000 / 3,003 |
| Hugging Face name | `bentrevett/multi30k` | `wmt/wmt14`, config `de-en` |
| Download | 4.8 MB | 818 MB (1.36 GB on disk) **(unverified; from the Hub metadata)** |
| Mean length (our BPE) | 14.3 EN / 14.8 DE tokens | 25–30 **(unverified)** |
| Used for | the CPU run in this chapter | the paper (§5.1) |

The WMT14 sizes above come from `load_dataset_builder("wmt/wmt14", "de-en").info`, which we queried without downloading; 4,508,785 is the paper's "about 4.5 million" (§5.1). Its `validation` split is newstest2013 and `test` is newstest2014, the two sets in Tables 3 and 2.

Audit this data (duplicates, split overlaps) and a translation eval in [Chapter 62 §§62.6](62_project_test_and_eval_suite_for_this_repo.md#626-audit-data-boundaries-before-trusting-a-score)–62.9.

Multi30k sentences are short and simple ("Two young, White males are outside near many bushes."), which is exactly why a small model learns something in 15 minutes. It is not a substitute for WMT; it is the same pipeline at 1/155 the data.

### `download()`

```python
def download(dataset, out_dir, max_train=None):
    from datasets import load_dataset
    repo, config, read = DATASETS[dataset]
    ds = load_dataset(repo, config) if config else load_dataset(repo)
    for split, hf_split in SPLIT_NAMES.items():          # train/valid/test
        rows = ds[hf_split]
        with open(out_dir / f"{split}.en", "w") as fe, open(out_dir / f"{split}.de", "w") as fd:
            for r in rows:
                en, de = read(r)
                en, de = " ".join(en.split()), " ".join(de.split())   # collapse whitespace
                fe.write(en + "\n"); fd.write(de + "\n")
```

Line by line:
- `read` is a tiny per-dataset function because the two Hub datasets store a pair differently: Multi30k as columns `en`, `de`; WMT14 as a dict `{"translation": {"de": ..., "en": ...}}`.
- We write **plain text files, one sentence per line**. Everything downstream (SentencePiece, `sacrebleu`) reads this format, and you can look at the data with `head`.
- The only normalization is collapsing whitespace. No lowercasing, no punctuation splitting, no Unicode fiddling. The next section explains why that is enough.

Run it:

```bash
.venv/bin/python code/wmt14/prepare_data.py --dataset multi30k
```

```
[1/4] downloading multi30k ...
      pairs: {'train': 29000, 'valid': 1014, 'test': 1000}   (1s)
```

---

## 23.4 A shared subword vocabulary with SentencePiece

### What the paper did, and what we do instead

The paper's pipeline (tensor2tensor, 2017) was: a rule-based tokenizer that splits off punctuation and handles contractions, then BPE merges (Chapter 14.2) learned on the tokenized text, then, for scoring, the reverse: undo the merges and *detokenize* back to normal text. Every one of those steps has a hand-written rule set and its own bugs.

**SentencePiece** (Chapter 14.6) collapses the first and last steps away. It treats the raw sentence as a stream of characters in which the space is just one more character, written `▁`. BPE merges then learn where words start on their own; decoding is "concatenate the pieces and turn `▁` back into a space", which is exact. Three consequences for us:

1. **No pre-tokenizer, no detokenizer.** `sp.decode(sp.encode(s))` reconstructs normalized text when all characters are covered. The 100-sentence test checks its fixture, not every possible string; normalization can change whitespace/Unicode and unknown characters can be lost.
2. **The same algorithm (BPE) as the paper**, with `model_type="bpe"`. The merge criterion is the one in Chapter 14.2; only the starting symbols differ (`▁the` instead of `the</w>`).
3. **Slightly different segmentation statistics.** Because punctuation is not pre-split, SentencePiece may learn pieces like `.▁` or `,` attached to words. Our Multi30k example below shows `','` as its own piece anyway. Measured sequence lengths come out close to what tensor2tensor would give, and nothing in the paper depends on the exact pieces.

So the pipeline is faithful where it matters (BPE, shared vocabulary, size) and simpler where the paper's choice was an accident of its tooling.

### `train_spm()`

```python
spm.SentencePieceTrainer.train(
    input="train.en,train.de",          # BOTH languages -> one shared vocabulary (Sec 5.1)
    model_prefix="spm", vocab_size=8000, model_type="bpe",
    character_coverage=1.0,
    pad_id=0, bos_id=1, eos_id=2, unk_id=3,   # must match code/transformer.py
    input_sentence_size=0, shuffle_input_sentence=True)
```

- `input` lists both files. One model, one id space, so an English `▁the` and a German `▁der` are different ids in the same table, and a name like `▁Berlin` is **the same id** in both languages. That shared id is what the tied embedding (row 8 of the checklist) exploits.
- `pad_id=0, bos_id=1, eos_id=2`: `TransformerConfig.pad_idx` is 0, `Embeddings` uses `padding_idx=0`, and `label_smoothed_loss` ignores target 0. If these ids disagree, the model trains on padding and nothing warns you. The test `test_spm_special_ids_match_transformer_py` pins them.
- `character_coverage=1.0`: keep every character seen in training. For 8,000 pieces on a 29k-sentence corpus that is fine; for WMT14 the default 0.9995 drops ultra-rare characters (CJK in a crawl), although the [SentencePiece options guide](https://github.com/google/sentencepiece/blob/master/doc/options.md) recommends 1.0 for small alphabets such as English and German (`prepare_data.py` exposes no flag for it; Chapter 34 §34.2's preparation used 1.0).
- `input_sentence_size=0` means "use all sentences"; for WMT14 pass `--spm_sentences 2000000` to train on a 2M-sentence sample, which is plenty for 37k merges and keeps RAM in check **(unverified)**.

Output:

```
[2/4] training shared SentencePiece BPE, vocab 8000 ...
      8000 pieces  (0s)
      id 0: '<pad>'   id 1: '<s>'   id 2: '</s>'   id 3: '<unk>'   id 4: 'in'   id 5: '▁a'
      example: 'Two young, White males are outside near many bushes.'
      pieces : ['▁Two', '▁young', ',', '▁White', '▁males', '▁are', '▁outside', '▁near', '▁many', '▁bushes', '.']
      ids    : [161, 216, 7930, 5397, 3959, 131, 457, 574, 1857, 6088, 7916]
```

Note `in` at id 4: the most frequent merged piece in the combined corpus is a word-internal `in` (English *in*, German *in*, and the inside of *-ing*, *ein*, *kein*...). Shared vocabularies reward the overlap between the two languages.

### How big should the vocabulary be?

The paper used 37,000 for 4.5M pairs (§5.1) and 16,000 / 32,000 for the parsing data (§6.3). The rule of thumb behind those numbers:

- **Too small** (character-level): long sequences, attention cost grows as $n^2$ (Chapter 8.13), the model spends capacity on spelling.
- **Too large**: rare pieces appear a handful of times and their embedding rows never train; the embedding matrix dominates the parameter count (Chapter 14.8).
- Practical range: **8k for ≤ 100k sentences, 16k–32k for 1M–10M, 32k–64k above** that, shared across languages when the alphabets overlap.

For Multi30k, 8,000 gives 14.3 tokens per English sentence versus 11.9 whitespace words, about 1.2 pieces per word. Run `prepare_data.py --vocab_size 4000` and `16000` and compare the `src_mean_len` in `stats.json` if you want to see the trade-off yourself.

---

## 23.5 Encoding, length filtering, token-bucketed batching

### Encoding and filtering

```python
def encode_split(sp, src_lines, tgt_lines, max_len=None):
    src_ids = sp.encode(src_lines)          # list of lists of ints, no BOS/EOS
    tgt_ids = sp.encode(tgt_lines)
    for s, t in zip(src_ids, tgt_ids):
        if max_len is not None and (len(s) > max_len or len(t) > max_len):
            dropped += 1; continue          # training only
```

We store ids **without** special tokens and add `BOS`/`EOS`/`PAD` when a batch is built. That keeps one source of truth: `collate()`. The length filter (`--max_len 100`) applies to the training set only; dropping test sentences would make BLEU incomparable. On Multi30k nothing is dropped (longest pair: 48 / 52 tokens); on WMT14, 4,468,939 of the 4,508,785 pairs survived download and the 100-token cap when Chapter 34 §34.2 prepared the data (0.9% removed, empty lines included); that the removed pairs are mostly misaligned is **(unverified)**.

```
[3/4] encoding ...
      train:   29,000 pairs (0 dropped > 100), mean len en 14.3 / de 14.8 tokens, max 48 / 52
      valid:    1,014 pairs (0 dropped > 100), mean len en 14.5 / de 15.3 tokens, max 43 / 47
      test :    1,000 pairs (0 dropped > 100), mean len en 14.2 / de 14.3 tokens, max 33 / 39
```

### `collate()`: the three tensors

For a batch of indices, `collate` returns `src (B, S)`, `tgt_in (B, T)` and `tgt_out (B, T)`, with `T` = longest target + 1:

```
src     : [161, 216, 7930, ...,  0,  0]          # padded with PAD=0
tgt_in  : [  1, 412,  33, ..., 988,  0,  0]       # BOS y1 ... yn       ("shifted right", Chapter 7.6)
tgt_out : [412,  33, ..., 988,   2,  0,  0]       # y1 ... yn EOS        (what the loss compares against)
```

Exactly what `code/02_train_reverse_task.py` did for digits, now for text. `test_bucketed_batches_respect_budget_and_cover_everything` asserts `tgt_in[:, 0] == BOS` and exactly one `EOS` per row.

### Why batch by tokens, and why sort

§5.1: "Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens." Two separate ideas (Chapter 10.7):

- **A token budget, not a sentence count.** A batch of 64 long sentences and a batch of 64 short ones cost very different memory and give very different gradient noise. A budget of $N$ *padded* tokens makes every step the same size.
- **Sort by length first.** Padding is wasted compute: every PAD position goes through all six layers and is then masked out. If a batch mixes a 5-token caption with a 40-token one, the short sentence is padded to 40.

### `bucket_batches()`, line by line

```python
def bucket_batches(src, tgt, max_tokens, rng=None, max_sentences=None):
    lens = np.array([pair_len(s, t) for s, t in zip(src, tgt)])   # max(len(src), len(tgt)+1)
    order = rng.permutation(n)                                     # 1. random order
    order = order[np.argsort(lens[order], kind="stable")]          # 2. sort by length (ties stay random)
    batches, cur, cur_max = [], [], 0
    for i in order:                                                # 3. fill to the budget
        L = max(cur_max, lens[i])
        if cur and (len(cur) + 1) * L > max_tokens:
            batches.append(cur); cur, cur_max = [], 0; L = lens[i]
        cur.append(int(i)); cur_max = L
    if cur: batches.append(cur)
    rng.shuffle(batches)                                           # 4. random batch order
    return batches
```

- `pair_len` is the padded width a pair occupies: the target gets BOS and EOS, so `len(tgt) + 1` columns in `tgt_in`.
- Step 1 then step 2 with a *stable* sort: sentences of equal length land in a different order each epoch, so batches are not identical from epoch to epoch (fairseq does the same).
- Step 3 is the budget rule: a batch of $n$ sentences whose longest side is $L$ costs $n \cdot L$ cells. We never exceed `max_tokens`. The rule is on *padded* cells, which is what memory actually depends on.
- Step 4 shuffles batches, not sentences, so each step still sees one length bucket but the sequence of buckets is random. Without it, every epoch would start with the shortest sentences and end with the longest, and the learning-rate schedule would be confounded with length.

**Worked example.** Six pairs with padded lengths `[7, 8, 8, 9, 15, 16]`, budget 32. Sorted, the walk goes: `[7]` cost 7; add 8 → 2×8 = 16; add 8 → 3×8 = 24; add 9 → 4×9 = 36 > 32, close the batch. Then `[9]`, add 15 → 2×15 = 30; add 16 → 48 > 32, close. Then `[16]`. Three batches with costs 24, 30, 16: 70 padded cells for 63 real ones (10% waste); one batch of all six would cost 6×16 = 96 cells for the same 63 (34% waste). (`bucket_batches` on these six returns exactly those three batches.)

### Padding waste, measured

`padding_waste()` counts real cells against padded cells over all batches (source and target sides, target including BOS/EOS). `prepare_data.py` compares the naive scheme (random order, a fixed 253 sentences per batch) with bucketing. The script picks 253 as the budget 4,096 divided by the mean padded pair width (16.2), so both schemes hold about 250 sentences per batch:

```
[4/4] padding waste on train (budget 4096 tokens/batch) ...
      real tokens (src+tgt+eos): 871,368
      random order, 253 sentences/batch:   115 batches, 2,156,627 cells, waste 59.6%
      sorted + token budget      :   116 batches, 945,433 cells, waste 7.8%
```

With random batches, **60% of the compute goes into padding**; bucketing cuts it to 8% with almost the same number of batches (116 versus 115). The bucketed arm fills 2.3× fewer cells (945,433 versus 2,156,627). On WMT14, whose lengths vary far more (a 3-word headline next to a 90-token Europarl sentence), the gap is larger. This is why every translation toolkit batches this way, and why the paper's "approximately 25000 tokens" is a budget rather than "N sentences".

As evidence for the 🧠 question, this comparison has a confound worth naming. The naive arm uses a fixed 253 sentences per batch, while the bucketed arm uses a token budget, so the two arms have different batch-size lists (115 versus 116 batches, of different sizes). The saving could come from grouping similar lengths or from the different batch sizes. The measurement rules out "bucketing costs more padding". It does not isolate grouping as the cause. The 🔬 Do block removes the confound by giving the random arm exactly the bucketed arm's batch sizes.

### A `DataLoader`-free loop

The whole data side of training is this:

```python
batches = bucket_batches(train["src"], train["tgt"], args.max_tokens, rng)   # once per epoch
for idx in batches:
    src, tgt_in, tgt_out = collate(train["src"], train["tgt"], idx, device)
```

No `Dataset`, no `DataLoader`, no workers. For a corpus that fits in RAM as lists of ints (Multi30k: 0.84M ints; WMT14: ~250M ints; list pointers alone can require about 2 GB at 8 bytes each, before integer objects, nested lists and both streams; resident memory requires measurement) this is fast enough, because `collate` is a few hundred microseconds and the model step is a second. If you ever need more, wrap the same two functions in a `DataLoader` with `batch_sampler=batches`; the logic does not change.

---

## 23.6 The training script, line by line

`train_translation.py` imports the model, optimizer, loss and decoders from `code/transformer.py` and adds the parts the paper describes but Chapter 9 skipped.

### Model and optimizer

```python
cfg = TransformerConfig(src_vocab=V, tgt_vocab=V, d_model=256, n_layers=3, n_heads=4, d_ff=1024,
                        dropout=0.1, max_len=512, share_embeddings=True, pad_idx=PAD)
model = Transformer(cfg).to(device)
opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, args.warmup, args.factor)
```

`--base` switches to the paper's row (512 / 6 / 8 / 2048). With the 8,000-piece vocabulary the base model has 48,234,496 parameters instead of 63,082,496; the difference, 14,848,000, is exactly the missing $29{,}000 \times 512$ embedding rows. The CPU model above has **7,577,600** parameters; `--quick` uses 128 / 2 / 4 / 512 (1.9M).

The schedule is Eq. 3 unchanged. Its peak is $d_\text{model}^{-0.5}\,\text{warmup}^{-0.5}$: $6.99\times10^{-4}$ for the paper's 512 / 4000 and $2.55\times10^{-3}$ for our 256 / 600. We shorten the warmup to 600 because the run is 1,500 steps; the paper's 4,000 would mean the learning rate was still rising when we stopped. The *formula* is the paper's; the warmup length must scale with the run.

### The loss, with gradient accumulation

```python
micro = batches[bi:bi + args.accum]
ntok_total = sum((len(train["tgt"][i]) + 1) for idx in micro for i in idx)
opt.zero_grad(set_to_none=True)
for idx in micro:
    src, tgt_in, tgt_out = collate(train["src"], train["tgt"], idx, device)
    with autocast():
        logits = model(src, tgt_in)                                        # (B, T, V)
    loss = label_smoothed_loss(logits.float(), tgt_out, args.label_smoothing, PAD)
    ntok = (tgt_out != PAD).sum().item()
    (loss * ntok / ntok_total).backward()
opt.step(); sched.step()
```

- `label_smoothed_loss` returns the **mean over real target tokens** of one micro-batch. With `--accum 4`, four micro-batches of different sizes are one logical batch; weighting each by `ntok / ntok_total` makes the summed gradient equal to the gradient of the mean over *all* tokens of the logical batch. Two micro-batches with 1,900 and 2,100 tokens get weights 0.475 and 0.525, not 0.5 and 0.5.
- `--max_tokens 6250 --accum 4` emulates the paper's 25,000-token batch on one GPU (Chapter 10.7). On CPU we use 4,096 × 1: about 3,900 target tokens per step (EOS included; 116 batches per epoch), 6× smaller than the paper's. Small batches are the right call for a 15-minute run; the number of *updates* matters more than their size when you have 1,500 of them.
- The label-smoothed loss has a floor: at $V = 8{,}000$ and $\epsilon = 0.1$ the entropy of the smoothed target is **1.224 nats**, so train loss cannot go below that (Chapter 21.11 computes 1.377 for $V = 37{,}000$). That is why we also log the plain negative log-likelihood (`val_nll`), whose exponential is the perplexity the paper's Table 3 reports.
- `autocast()` is `torch.autocast("cuda", dtype=torch.bfloat16)` when `--device cuda` is given (Chapter 18.9 on bf16), and a no-op on CPU. The CUDA path was later exercised by the 300-step H100 rehearsal (Chapter 34 §34.7, `runs/h100/session.log`); full-run bf16 behaviour is **(unverified)**; the loss is computed from `logits.float()` so the log-softmax runs in fp32 either way.
- `--clip` exists but defaults to 0: the paper does not clip gradients.

### Evaluation during training

Every `--eval_every` steps:

```python
val_loss, val_nll = evaluate_loss(model, valid, device)        # teacher-forced, token-weighted
bleu, _ = evaluate_bleu(model, sp, valid, valid_ref, device, args.bleu_sentences)   # greedy
```

`evaluate_bleu` calls `greedy_translate`, which sorts the sentences by length, fills batches to the token budget, runs `greedy_decode` from `transformer.py` with `max_len = input + 50`, strips everything from EOS on, and detokenizes with `sp.decode`. Greedy on 200 validation sentences costs a few seconds and tracks beam BLEU closely enough to watch training. Beam search is for the final number (23.8).

### Checkpoints and resume

Every `--ckpt_every` steps the script saves `ckpt_<step>.pt` (model, optimizer, scheduler, step, config, log), keeps the last `--keep`, and rewrites `last.pt`. `--resume last.pt` restores all of it and continues; new checkpoints also save epoch, batch cursor, running loss/token totals and PyTorch RNG states. With unchanged data/tokenizer and recipe, the next batch and dropout draws continue correctly; old checkpoints lack this state and cannot promise exact continuation. Data/tokenizer content hashes are not yet enforced by this translation trainer. The paper wrote a checkpoint every 10 minutes (§6.1); at 0.4 s/step that is every 1,500 steps, which is the `--ckpt_every` in 23.11.

---

## 23.7 Checkpoint averaging

§6.1: "For the base models, we used a single model obtained by averaging the last 5 checkpoints, which were written at 10-minute intervals." Chapter 10.6 gave the intuition: late in training the weights wander around a valley floor; their mean sits lower than any one of them. The implementation is ten lines:

```python
def average_checkpoints(paths, device="cpu"):
    avg, n = None, 0
    for p in paths:
        sd = load_checkpoint(p, device)["model"]
        if avg is None:
            avg = {k: v.detach().clone().float() for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].float()
        n += 1
    for k in avg:
        avg[k] /= n
    return avg
```

Element-wise mean of every tensor in the `state_dict`, parameters and buffers alike (the positional-encoding buffer is identical in every checkpoint, so averaging it is harmless). Tied weights appear under three keys (`src_embed.lut.weight`, `tgt_embed.lut.weight`, `generator.weight`) with identical values in every checkpoint, so their means are identical too and `load_state_dict` keeps them tied; `test_average_checkpoints_is_the_mean` checks both the arithmetic and the tying.

At the end of training the script loads the last checkpoint and the average in turn, evaluates both on the full validation set (loss, NLL, greedy BLEU) and saves the average as `averaged.pt`, with the comparison inside it. The measured numbers are in 23.10. Two results, both from this chapter's runs: in the 15-minute run, averaging the last five checkpoints (steps 750–923, the last 19% of training) raised test BLEU from 31.25 to 34.05; in the 1-minute `--quick` run, averaging checkpoints 100, 200 and 300 of a 300-step run *lowered* validation BLEU from 2.15 to 0.99. Averaging helps when the checkpoints are samples from the same valley and hurts when they span a model that is still moving fast.

---

## 23.8 Decoding: greedy and beam search

`translate.py` offers both. Greedy is batched (`greedy_translate`, the same function training uses). Beam search uses `beam_search` from `transformer.py` (Chapter 10.8), which handles one sentence at a time, so we loop:

```python
for s in src_ids:
    src = torch.tensor([s])                                   # (1, S)
    max_len = min(len(s) + 50, model.cfg.max_len)             # Sec 6.1: input length + 50
    ys = beam_search(model, src, max_len, BOS, EOS, beam_size=4, alpha=0.6)
    hyps.append(ids_to_text(sp, ys.tolist()))
```

Three details, all from §6.1:

- **Beam 4.** Each step expands 4 hypotheses by $V$ tokens and keeps the best 4 overall; a hypothesis that emits EOS moves to the finished list. The loop ends when 4 are finished or the length cap is hit.
- **Length penalty $\alpha = 0.6$.** Finished hypotheses are ranked by $\log P(Y) / lp(Y)$ with $lp(Y) = ((5+|Y|)/6)^{0.6}$: 1.36 for 5 tokens, 1.73 for 10, 2.35 for 20 (Chapter 10.8). Without it, beam search prefers short outputs, because every extra token multiplies in a probability below 1.
- **Max length = input + 50**, "but terminate early when possible". Greedy stops when every sentence in the batch has produced EOS; beam search when its finished list is full.

Speed, measured on the CPU model with 4 threads and nothing else running: batched greedy decoded the 1,000-sentence test set in 41.6 s (24.0 sentences/s); the single-sentence beam search took 34.0 s (29.4 sentences/s). Beam search being *faster* surprised us. The reason is that neither decoder has a KV cache (Chapter 10.8), so each step recomputes the whole prefix, and the batched greedy loop keeps running a batch until its *last* sentence emits EOS, padding the rest; with 14-token captions, a 4-hypothesis loop on one sentence is cheaper than that. On WMT-length sentences and a GPU, a batched decoder wins by a wide margin **(unverified)**; if you need beam search fast, batch it (keep a `(B × beam, t)` tensor and reshape the scores), which is what every toolkit does. The single-sentence version in `transformer.py` is written for readability.

Beam search is usually reported to add 0.5–1.5 BLEU over greedy on WMT. What it did on our undertrained Multi30k model is in 23.10, and it is not a gain.

---

## 23.9 Scoring: BLEU done right

### The three rules

1. **Detokenize first.** Our hypotheses are SentencePiece pieces; `sp.decode` turns them back into normal text. The references are the raw `test.de` lines, never tokenized. BLEU is computed between two plain-text files.
2. **Let `sacrebleu` tokenize.** `sacrebleu.corpus_bleu(hyps, [refs])` applies its `13a` tokenizer (the WMT standard: split punctuation, keep case) to both sides internally, counts 1- to 4-gram matches over the whole corpus, and applies the brevity penalty (Chapter 10.9). This is the number comparable with WMT results and, approximately, with the paper's Table 2.
3. **Report the corpus score, not a mean of sentence scores.** A sentence with no 4-gram match has a geometric mean of zero; with one reference, most 10-word sentences do. `translate.py --show 10` prints a sentence-level BLEU next to each example only so you can see how noisy it is.

### The trap: BLEU is not comparable across tokenizations

If you score the pieces themselves, `['▁Ein', '▁Mann', '▁f', 'ährt', ...]` against the reference pieces with `tokenize='none'`, you get a different number. `translate.py` prints both so you see the gap (greedy, averaged checkpoint, test set):

```
BLEU (sacrebleu, 13a, detokenized) = 34.05
BLEU on SentencePiece pieces (tokenize='none') = 29.95  <- not comparable
```

Same hypotheses, same references, 4 BLEU apart. Here the piece-level score is lower (a wrong word split into three pieces breaks more n-grams than a wrong word); with other vocabularies and tokenizers it can come out higher. The direction is not the point: it is a different metric. (`sacrebleu` even notices: the piece strings end in `' .'`, and it warns "That's 100 lines that end in a tokenized period" unless you pass `force=True`, which `translate.py` does for this demonstration only.) Papers from 2015–2018 often reported BLEU on *tokenized* text with the Moses tokenizer (`multi-bleu.perl`), which is again a different number: Post (2018, Table 1) measured gaps of 0.5 to 1.8 BLEU between common configurations, and not always in the same direction. The paper does not say which it used. Post's survey lists it under user-supplied tokenization, and the authors' repository ships [`get_ende_bleu.sh`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/utils/get_ende_bleu.sh), which tokenizes with Moses, splits hyphenated compounds and calls `multi-bleu.perl`, so it was very probably a tokenized score; reimplementations that report `sacrebleu` for a base model trained the same way typically land a few tenths to one point lower **(unverified)**. Treat 27.3 as "27.3 under the 2017 evaluation" and aim for 27 ± 0.5 with `sacrebleu`; never compare a tokenized-BLEU number to a detokenized one. Matthew Post's 2018 paper ["A Call for Clarity in Reporting BLEU Scores"](https://arxiv.org/abs/1804.08771) is the reference on this; `sacrebleu` exists because of it.

`test_sacrebleu_identical_is_100` is the sanity check you should always run on a new metric: identical hypotheses and references score exactly 100.

---

## 23.10 Results on Multi30k

One run, these exact commands (the first takes 15 minutes with 8 threads; the second and third about a minute each):

```bash
OMP_NUM_THREADS=8 .venv/bin/python code/wmt14/train_translation.py \
    --steps 1500 --minutes 13.5 --warmup 600 --eval_every 150 --ckpt_every 50 --keep 5 \
    --bleu_sentences 200 --curve_fig tutorial/figures/wmt14_multi30k_curve.png
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode greedy --show 10
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode beam
```

Model: 7,577,600 parameters (256 / 3 / 4 / 1024), 4,096-token batches, warmup 600. `--minutes 13.5` is a safety cap so the run plus its final evaluation fits the chapter's 15-minute budget; on our shared 32-core machine (load average 14–20 from other jobs, 8 threads for us) it stopped at **step 923**, about 8 epochs, 0.88 s per step. Total wall time including the final evaluations: 14 min 45 s. On an idle machine the same command reaches 1,500 steps in the time cap and should score higher **(unverified)**.

### Training curve

```
data: 29,000 train pairs, 1,014 valid, vocab 8000
model: 7,577,600 parameters  (d_model 256, 3 layers, 4 heads, d_ff 1024)
recipe: Adam(0.9,0.98,1e-9), Eq.3 warmup 600 (peak lr 2.55e-03), label smoothing 0.1, dropout 0.1, 4096 tokens x 1 accum per step, device cpu
step    150 ep  2 train 6.764  val 5.659  nll 5.098 (ppl 163.7)  greedy BLEU  2.36  lr 6.42e-04  186s
step    300 ep  3 train 5.170  val 4.640  nll 3.910 (ppl 49.9)  greedy BLEU  7.75  lr 1.28e-03  268s
step    450 ep  4 train 4.321  val 4.047  nll 3.180 (ppl 24.1)  greedy BLEU 19.96  lr 1.92e-03  378s
step    600 ep  6 train 3.825  val 3.739  nll 2.804 (ppl 16.5)  greedy BLEU 22.83  lr 2.55e-03  510s
step    750 ep  7 train 3.433  val 3.352  nll 2.363 (ppl 10.6)  greedy BLEU 29.78  lr 2.28e-03  715s
step    900 ep  8 train 3.191  val 3.221  nll 2.197 (ppl 9.0)  greedy BLEU 30.79  lr 2.08e-03  798s
time budget of 13.5 min reached at step 923
trained 923 steps in 13.5 min
last checkpoint       : val loss 3.176  nll 2.148 (ppl 8.57)  greedy BLEU (full val) 30.04
average of last 5     : val loss 3.120  nll 2.058 (ppl 7.83)  greedy BLEU (full val) 32.40
saved code/wmt14/runs/multi30k/averaged.pt (averaged from ['ckpt_750.pt', 'ckpt_800.pt', 'ckpt_850.pt', 'ckpt_900.pt', 'ckpt_923.pt'])
```

![training curve](figures/wmt14_multi30k_curve.png)

Reading the curve:
- **The three loss lines.** Train and validation label-smoothed losses sit on top of each other (3.19 vs 3.22 at step 900): after 8 epochs of 29k sentences with dropout 0.1 there is no overfitting yet. Validation NLL is about 1 nat lower than the smoothed loss, the gap the smoothing floor of 23.6 predicts; its exponential is the perplexity, 163.7 at step 150 down to 8.6 at the end.
- **BLEU lags loss.** Between steps 150 and 300 the NLL dropped by 1.2 nats while BLEU moved from 2.4 to 7.8: the model was still producing the most frequent German words in roughly the right order. The jump from 7.8 to 20.0 between steps 300 and 450 is where translations start to be sentences. (Chapter 16.9's point that greedy output is not the most probable sequence applies all the way through.)
- **Nothing had converged.** The learning rate peaked at step 600 ($2.55\times10^{-3}$) and had only begun its inverse-square-root decay; the losses were still falling (0.13 nats validation, 0.24 train, over the last 150 steps) when the time cap hit. These are the numbers of a run that was stopped, not finished.

### BLEU table (test set, 1,000 sentences)

| Checkpoint | Decoding | BLEU (sacrebleu 13a) |
|---|---|---|
| last (step 923) | greedy | 31.25 |
| last (step 923) | beam 4, $\alpha=0.6$ | 29.63 |
| **average of steps 750–923** | **greedy** | **34.05** |
| average of steps 750–923 | beam 4, $\alpha=0.6$ | 33.71 |

Two findings, one expected and one not.

**Checkpoint averaging: +2.8 BLEU.** Both decoders gain from the average: +2.8 BLEU greedy (31.25 → 34.05) and +4.1 beam (29.63 → 33.71), and validation NLL drops from 2.148 to 2.058. The five checkpoints are 50 steps apart at a learning rate of $2\times10^{-3}$, so each one is a noisy point and their mean is a better one. The paper does not report its averaging gain on its own (Table 2 and Table 3 differ in test set and averaging at once; 21.12). Its checkpoints come from a nearly converged model at a learning rate of $1.4\times10^{-4}$, so expect a smaller gain there **(my estimate)**. The mechanism is the same.

Read these gains as a researcher would. Each row is one training run, one seed and one test set, so the +2.8 has no error bar. The supported claim is "averaging helped in this run", not "averaging adds 2.8 BLEU". A second seed, or a paired bootstrap over the 1,000 test sentences (Chapter 42), is what would turn the row into an effect size. The same caution applies to the beam result below.

**Beam search: −0.3 and −1.6 BLEU.** Beam 4 with the paper's length penalty was *worse* than greedy on both checkpoints. We did not investigate why. A common interpretation: beam search finds sequences with higher model probability, and when the model is this undertrained, higher probability is not better translation; the finished hypotheses it prefers are shorter or repeat frequent phrases. The paper's beam-search gain is measured on a converged model. Rerun the table after a longer training run before concluding anything about beam search itself.

### Ten translations

```
[0] src: A man in an orange hat starring at something.
    hyp: Ein Mann mit einem orangefarbenen Hut betrachtet etwas.
    ref: Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt.   (sentence BLEU 50.5)
[1] src: A Boston Terrier is running on lush green grass in front of a white fence.
    hyp: Ein Mrühfa-T-Shirt läuft auf grünem Gras vor einem weißen Zaun.
    ref: Ein Boston Terrier läuft über saftig-grünes Gras vor einem weißen Zaun.   (sentence BLEU 45.3)
[2] src: A girl in karate uniform breaking a stick with a front kick.
    hyp: Ein Mädchen in Karatekleidung fährt vor einem Stock.
    ref: Ein Mädchen in einem Karateanzug bricht ein Brett mit einem Tritt.   (sentence BLEU 14.4)
[3] src: Five people wearing winter jackets and helmets stand in the snow, with snowmobiles in the background.
    hyp: Fünf Personen in Winter Winter Winterjacke stehen im Schnee.
    ref: Fünf Leute in Winterjacken und mit Helmen stehen im Schnee mit Schneemobilen im Hintergrund.   (sentence BLEU 11.3)
[4] src: People are fixing the roof of a house.
    hyp: Leute reparieren das Dach eines Hauses.
    ref: Leute Reparieren das Dach eines Hauses.   (sentence BLEU 64.3)
[5] src: A man in light colored clothing photographs a group of men wearing dark suits and hats standing around a woman dressed in a strapless gown.
    hyp: Ein Mann in hell erleuchteten Anzügen fotografiert eine Gruppe von Männern mit dunkler Kleidung und Hüten.
    ref: Ein hell gekleideter Mann fotografiert eine Gruppe von Männern in dunklen Anzügen und mit Hüten, die um eine Frau in einem trägerlosen Kleid herum stehen.   (sentence BLEU 15.4)
[6] src: A group of people standing in front of an igloo.
    hyp: Eine Gruppe von Menschen steht vor einem Darar.
    ref: Eine Gruppe von Menschen steht vor einem Iglu.   (sentence BLEU 75.1)
[7] src: A boy in a red uniform is attempting to avoid getting out at home plate, while the catcher in the blue uniform is attempting to catch him.
    hyp: Ein Junge in roter Uniform versucht, einen Schlag zu fangen, während der blaue Trikot versucht, zu fangen.
    ref: Ein Junge in einem roten Trikot versucht, die Home Base zu erreichen, während der Catcher im blauen Trikot versucht, ihn zu fangen.   (sentence BLEU 16.4)
[8] src: A guy works on a building.
    hyp: Ein Mann arbeitet an einem Gebäude.
    ref: Ein Typ arbeitet an einem Gebäude.   (sentence BLEU 64.3)
[9] src: A man in a vest is sitting in a chair and holding magazines.
    hyp: Ein Mann in einer Weste sitzt in einem Stuhl und hält Zeitschriften.
    ref: Ein Mann in einer Weste sitzt auf einem Stuhl und hält Magazine.   (sentence BLEU 59.2)
```

The first ten test sentences, greedy, averaged checkpoint, no cherry-picking. What they show:
- **Short, frequent constructions are right** ([4], [8], [9], and `--sentence "A man in a blue shirt is riding a horse."` gives "Ein Mann in einem blauen Hemd reitet auf einem Pferd." from both decoders). [4]'s reference has a capitalization typo ("Reparieren"); the model is more correct than the reference, and BLEU, being case-sensitive, docks it.
- **Rare words fail as hallucinated pieces.** "Boston Terrier" became "Mrühfa-T-Shirt" [1], "igloo" became "Darar" [6]: the BPE pieces for a word seen a few times get recombined into something German-shaped. More data fixes this; a 29k-caption corpus cannot.
- **Long sentences lose their second half** ([3], [5], [7]). The model emits a plausible first clause and then EOS. This is the undertrained model's version of the length problem that the length penalty exists for; beam search did not fix it here.
- **Sentence-level BLEU is noise.** [6] scores 75 with its noun wrong; [0] scores 50 for a good translation whose reference used a relative clause. Only the corpus score means anything (23.9).

### Cross-attention: alignment, learned

Chapter 9 Step 12 showed the digit-reversal model's cross-attention as an anti-diagonal. Here is the same view on language: the last decoder layer's encoder–decoder attention, averaged over heads, for test sentence 3. Rows are output steps (the German piece being predicted next), columns the English pieces.

```bash
.venv/bin/python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt \
    --attn_fig tutorial/figures/wmt14_cross_attention.png --attn_index 3
```

![cross-attention](figures/wmt14_cross_attention.png)

This is sentence [3] above, deliberately a flawed translation, because the heatmap explains the flaw. The alignment is there: `▁Fünf` reads `▁Five` with weight 1.0, `▁Personen` reads `▁people`, `▁stehen` reads `▁stand`, `▁Schnee` reads `▁snow`, and the first `▁Winter` reads `▁winter`. Then the failure: the second and third `▁Winter` and `jacke` all read `▁jackets` with weight 0.6–0.7 while the output repeats itself; cross-attention alone has no mechanism to know it already translated that word, and this early in training the decoder self-attention has not learned to suppress the repeat. Finally `▁im`, `.` and `</s>` spread their attention over the untranslated tail (`▁with`, `▁background`, `.`), which is where "mit Schneemobilen im Hintergrund" should have come from; note that "snowmobiles" was split into `▁snow m ob ile s`, five pieces of a word the training set barely contains. Chapter 20 shows what these maps look like in a converged model.

### Against the literature

Transformers trained to convergence on Multi30k EN→DE (tens of epochs, a 6-layer model, beam search) are commonly reported at **roughly the mid-30s in BLEU** on the 2016 test set in tutorials and papers that use it as a small benchmark; we cite this as approximate because the splits, tokenization and BLEU variants in those reports vary, which is the exact problem 23.9 describes. Our 34.05 (greedy, averaged checkpoint) after 923 steps and 13.5 minutes on CPU is within a few BLEU of those reports, which says more about Multi30k (short, formulaic captions with a small vocabulary) than about our run: the validation loss was still falling when the time cap hit. The point of the run is the pipeline, not the score. If you have an hour, `--steps 6000 --warmup 1000` with the same model should add several BLEU **(unverified)**.

---

## 23.11 Scaling to WMT14 on your GPU

Data preparation and a 300-step H100 training/evaluation rehearsal were subsequently verified (Chapter 34 §34.7; `runs/h100/session.log`). Full convergence/BLEU and Spark step time remain unverified.

Chapter 37's Run B takes this pipeline to the full WMT14 base experiment: [Chapter 37 §§37.7](37_capstone_training_runs.md#377-run-b-verify-wmt14-data-and-run-the-spark-rehearsal)–37.11.

### Step 1: data (verified preparation in Chapter 34 §34.2)

```bash
.venv/bin/python code/wmt14/prepare_data.py --dataset wmt14 --vocab_size 37000 --spm_sentences 2000000
```

Chapter 34 §34.2 records 311 seconds of preparation and a 779 MB serialized training file. That file size is not resident Python memory. The validation set is newstest2013 and the test set is newstest2014; preserve the exact tokenizer, filters and data manifest.

### Step 2: train the base model (unverified)

```bash
.venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base \
    --device cuda --max_tokens 6250 --accum 4 --steps 100000 --warmup 4000 \
    --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500
```

- `--base`: 512 / 6 / 8 / 2048, 63.1M parameters with the 37k vocabulary (Chapter 8.12).
- `--max_tokens × --accum = 25,000`: the paper's batch. The budget per micro-batch is what has to fit in memory: use a small-batch peak-memory rehearsal with your actual backend to pick `--max_tokens` for your card, then set `--accum = 25000 / max_tokens`. On a DGX Spark with 128 GB of unified memory a single 12,500- or even 25,000-token micro-batch should fit in bf16 (`--accum 2` or `1`) **(unverified on the Spark; the 80 GB H100 ran `--max_tokens 25000 --accum 1`, Chapter 34 §34.7)**; on a 24 GB card start at 6,250 × 4.
- `--warmup 4000`, `--steps 100000`: §5.2–5.3 verbatim.
- `--ckpt_every 1500`: the paper's 10-minute interval at its 0.4 s/step. Scale it to your step time; what matters is that the five averaged checkpoints span the last 5–10% of training.
- bf16 autocast is on by default on CUDA (`--no_bf16` to disable). Chapter 18.9 explains why bf16 is safe for this model where fp16 would need loss scaling.

**Time.** The canonical Spark large-GEMM reference is **98 bf16 TFLOPS** (Chapter 28 §28.8), not a WMT14 step-time measurement. No completed matched Spark timing transcript is available. Rehearse 200–300 steps and record actual non-padding tokens and elapsed time. On H100, Chapter 34 §34.7 measured 0.143 s/update over 300 updates; about four hours for 100K updates is an extrapolation.

**What to watch** (`log.jsonl`, `val_nll` and `val_ppl` on newstest2013):

| Step | Expect **(unverified)** | Why |
|---|---|---|
| 4,000 | val NLL below ~3.5 | peak learning rate reached; the model has stopped guessing the most frequent tokens |
| 20,000 | val NLL ~2.0–2.2 | most of the gain is in the first fifth |
| 100,000 | val NLL ≈ **1.6 nats/token, PPL ≈ 4.9** | Table 3 base row: PPL 4.92 ($\ln 4.92 = 1.59$) |
| 100,000 | greedy BLEU on the 500-sentence dev subset in the mid-20s | Table 3 (beam, no averaging): 25.8 |

If `val_loss` goes up while `train_loss` goes down you are overfitting, which should not happen on 4.5M pairs with dropout 0.1; check for a data bug (duplicated test sentences in training, a wrong split). If the loss is `nan` in the first 100 steps the warmup is too short or bf16 overflowed somewhere; retry with `--no_bf16` to isolate it.

### Step 3: newstest2014 (unverified)

```bash
.venv/bin/python code/wmt14/translate.py --data code/wmt14/data/wmt14 \
    --ckpt code/wmt14/runs/wmt14/averaged.pt --mode beam --device cuda --out newstest2014.hyp
```

Targets: **27.3 BLEU** with the averaged checkpoint and beam 4 (Table 2); the dev/test and averaging differences between Tables 3 and 2 do not isolate a last-checkpoint gap. `sacrebleu`'s 13a score may sit a few tenths below the paper's tokenized number (23.9). Beam search with the single-sentence `beam_search` takes about an hour for 3,003 sentences on a GPU **(unverified; Chapter 34 §34.5 budgets ~20 min, also unmeasured)**; greedy with `--mode greedy` takes a minute and lands ~1 BLEU lower.

### Pitfalls that have cost people weeks

| Pitfall | Symptom | Fix |
|---|---|---|
| Scoring tokenized or subword output | BLEU off by points, in either direction (23.9 measured 4 lower on pieces) | always `sp.decode` first; `sacrebleu` on plain text (23.9) |
| Comparing to tokenized-BLEU papers | "we are 1 BLEU below" | compare like with like; the two can differ by a point or more, in either direction (23.9) |
| Test-set leakage | dev BLEU fine, test BLEU implausibly high | newstest2014 sentences must not be in `train.en`; `grep -F -f` a sample |
| Wrong special ids | loss plateaus at the padding token | `sp.pad_id() == 0 == cfg.pad_idx` (the test checks this) |
| Averaging across a changing model | averaged BLEU *below* the last checkpoint | checkpoints must come from the tail of the run; 23.7 shows the failure mode on a 300-step run |
| Decoding without the length cap | one sentence loops forever | `max_len = input + 50` |
| Forgetting `model.eval()` | BLEU varies run to run | dropout was on; `greedy_decode` and `beam_search` set it |

---

### 🔬 Do: an experiment, end to end

**Research move: removing a confound with a matched control.** §23.5's comparison changed two things at once: how sentences are grouped and how many go in each batch. Here the control arm gets *exactly* the bucketed arm's batch-size list, so grouping is the only difference left. If the saving survives, grouping caused it.

**Hypothesis:** grouping similar lengths saves padded cells independently of batch cardinality. **Prediction:** the one you wrote in 🧠, plus a threshold before running, for example "with matched batch sizes, bucketed padded cells are below 70% of random padded cells in every seed". Write both in `work/chapters/ch23/log.md`.

**Design.** Reuse `bucket_batches`, `collate` and `padding_waste` from `wmt14/prepare_data.py`. Generate 512 synthetic pairs with source lengths uniformly drawn from 3–60 (data seed 0), and target lengths source plus index modulo three. Token IDs are placeholders; this is a batching audit, not translation training. Bucket with padded-width budget 256. For each order seed 0–2, randomly redistribute the same pairs into exactly the bucketed batch-size list. This control matches sentence counts per batch, but deliberately need not satisfy the bucketed padded-token limit. Check complete coverage and count actual non-padding target tokens.

**Metrics:** padded cells (and the waste fraction) per arm; real cells, target tokens and batch count must be *equal* across arms, so they are validity checks, not outcomes. **Error bar and variance source:** three order seeds, which change how sentences are shuffled into buckets and into the random control. Report the range of padded cells per arm and the per-seed ratio bucketed/random (the second command prints it).

**[run here]** on your CPU (about 1 s; no data download, no GPU: nothing is trained). Author evidence lives in `runs/research/reference/ch23/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch23_batch_audit.py --out work/chapters/ch23/my_run
.venv/bin/python -c "import json;r=json.load(open('work/chapters/ch23/my_run/results.json'))
for s in sorted({x['seed'] for x in r}):
    a={x['arm']:x for x in r if x['seed']==s}; print('seed',s,'bucketed/random padded cells',round(a['bucketed']['padded_cells']/a['random_matched_sizes']['padded_cells'],4))" | tee work/chapters/ch23/my_run/ratios.txt
```

Reference output **[run here]**: x86 CPU, four threads; complete rows (`runs/research/reference/ch23/reference/raw.txt`):

```text
seed | arm | batches | real_cells | padded_cells | waste | target_tokens
0 | random_matched_sizes | 77 | 34507 | 57202 | 0.396752 | 17765
0 | bucketed | 77 | 34507 | 35430 | 0.026051 | 17765
1 | random_matched_sizes | 77 | 34507 | 56680 | 0.391196 | 17765
1 | bucketed | 77 | 34507 | 35433 | 0.026134 | 17765
2 | random_matched_sizes | 77 | 34507 | 55500 | 0.378252 | 17765
2 | bucketed | 77 | 34507 | 35422 | 0.025831 | 17765
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Your rows should match exactly (integer counting with seeded shuffles). Compare padded cells at equal real cells and equal batch counts, then explain why the cell ratio is not measured throughput.

**What would change your mind:** if, with matched batch sizes, the random arm's padded cells came within 10% of the bucketed arm's in any seed, most of §23.5's saving would have come from batch sizes, not grouping, and the hypothesis would fail. Unequal real cells or target tokens between arms would make the comparison invalid, not merely weaker. **What this does not show:** speed, memory or BLEU. Cells are not seconds (attention cost grows with the square of length, and GPU kernels pad to tile sizes), the random control may exceed the bucketed token budget, and grouping also changes which sentences share a gradient, which this audit does not measure.

### 🛠 Build: the artefact

Keep a batching methods card with real-token, padded-cell and batch-count columns in `work/chapters/ch23/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, your `ratios.txt`, plus `results.md` (the card: both arms per seed, the three ratios, the coverage checks, and a **Scope** paragraph that does not turn cell savings into speed or BLEU) and `abstract.md`. Link the driver rather than copying code; compare with `runs/research/reference/ch23/reference/`, which is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch23/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch23; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "
import json
r = json.load(open('$d/my_run/results.json')); assert len(r) == 6
for s in {x['seed'] for x in r}:
    a = {x['arm']: x for x in r if x['seed'] == s}; b, m = a['bucketed'], a['random_matched_sizes']
    assert (b['batches'], b['real_cells'], b['target_tokens']) == (m['batches'], m['real_cells'], m['target_tokens'])
    assert b['padded_cells'] < m['padded_cells']" \
  && grep -q 'bucketed/random' $d/my_run/ratios.txt && grep -qi 'scope' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** audit, filling this skeleton: **claim**: "with the same 512 pairs and the same batch-size list, grouping by length cut padded cells to ___ of the random arm's in all three order seeds." **Why**: a batch is padded to its longest member, so mixing lengths wastes the difference on every shorter sentence. **Evidence**: your per-seed ratios, with the equal real-cell and target-token columns as proof that the arms process the same data. **Caveat**: synthetic lengths, cells rather than time, and a control that may exceed the token budget.

**Whiteboard, from memory:** draw two equal-cardinality batches with different length spreads and shade the padded cells; label the denominator for each loss. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch23/my_run/abstract.md` from your rows and ratios. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We isolated the padding benefit of length grouping in the translation pipeline using synthetic sentence pairs. Both arms processed the same 512 examples and shared the same list of batch cardinalities. Across three ordering seeds, bucketing used 35,422–35,433 padded cells, whereas random assignment used 55,500–57,202. Each arm retained 34,507 real source-plus-target cells and 17,765 target tokens across 77 batches. Thus the reduction persists after matching batch sizes and data coverage. The random control was not constrained to the bucketed padded-token ceiling, so the experiment identifies a grouping effect rather than a memory-matched throughput advantage. Placeholder tokens and synthetic lengths also preclude translation-quality claims. A training comparison should report actual target tokens, preserve token-weighted loss accumulation and measure elapsed time separately. The audit establishes a reproducible accounting baseline before those larger experiments. Actual throughput could differ because sequence shapes, data movement and kernel efficiency affect elapsed time beyond the counted padding.

- “Why is random batching allowed to exceed the bucket budget?” *The control isolates grouping at equal batch sizes. It is not a deployable memory-matched baseline, and the methods card must say so.*
- “Could length grouping change optimization despite identical tokens?” *Yes. It changes examples sharing an update and their gradient covariance; equal epoch coverage does not ensure identical trajectories.*

**The senior-researcher follow-up question:** “Your padded-cell count dropped by more than a third. How much faster will WMT14 training be on the Spark, and how would you measure that honestly?” *A good answer refuses to convert cells to seconds. Attention cost scales with the sum of $B\cdot T^2$, not $B\cdot T$; kernels pad to tile sizes; and data loading and optimizer steps do not shrink at all. The honest measurement is a matched rehearsal (§23.11): the same model, the same real target tokens per update, warmup excluded, several repeats, reporting real tokens per second for both batching schemes under the GPU lock.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch23/log.md`: date/timezone; question above; prediction and threshold recorded before execution; setup (command, hashes, seeds, controls); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against `ratios.txt`. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted that grouping still cuts padding with matched batch sizes *and* your threshold held in all three seeds; **near** if the direction was right but the size was not (for example, you expected most of the saving to vanish under matching); **miss** if you predicted no saving once batch sizes match. Add one sentence on why.

Open questions (real ones; the chapter does not settle them):

- [Which evaluation details must accompany a reproduction score?](../paper/explainers/post_clarity_bleu_1804.08771.md)
- [How do we preserve pipeline provenance at larger scale?](39_data_engineering.md)
- [Does length-grouped batching change what the model learns, at an equal number of real target tokens?](18_optimization_deep_dive.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch23/log.md ABSTRACT=work/chapters/ch23/my_run/abstract.md RESULTS=work/chapters/ch23/my_run/results.md RAW=work/chapters/ch23/my_run/raw.txt > work/chapters/ch23/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch23/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. Why does the paper's tied embedding require the *shared* source–target vocabulary, and what would break with two vocabularies? *(The same matrix embeds source ids, target ids and produces output logits, so all three must index the same table; with two vocabularies `generator.weight` and `src_embed` would have different shapes and `share_embeddings=True` asserts.)*
2. A batch holds 3 pairs with padded lengths 8, 8, 9 and the budget is 32. Does a fourth pair of length 10 fit? *(No: 4 × 10 = 40 > 32. The cost is sentences × longest, not the sum of lengths.)*
3. Padding waste went from 59.6% to 7.8% on Multi30k. Why is bucketing not simply "free 2.3× speed"? *(It changes which sentences share a gradient (all long or all short), which is why batch order is shuffled, and small batches of very long sentences still need the budget; the saving is in wasted FLOPs, which translates to speed only if the model, not the data loader, is the bottleneck.)*
4. Two accumulated micro-batches have 1,000 and 3,000 target tokens. What weights should their losses get so the update equals one 4,000-token batch? *(0.25 and 0.75: each loss is a per-token mean, so weight by its share of tokens.)*
5. The smoothed training loss stops at 1.22 nats on Multi30k. Is the model done? *(Not necessarily: that is the entropy of the smoothed target at $V = 8000$, the floor of the objective. Look at `val_nll` or BLEU instead.)*
6. Why does checkpoint averaging help at the end of a 100k-step run and hurt in the middle of a 1,500-step one? *(Averaging works when checkpoints are noisy samples around one basin; when the model is still moving, the mean of old and new weights is behind the newest and worse.)*
7. Why can BLEU on SentencePiece strings differ from detokenized BLEU? *(Tokenization changes n-gram matches and lengths; the direction is not guaranteed. §23.9 measures 29.95 on pieces versus 34.05 after detokenization. Report the sacrebleu signature; neither is automatically identical to the paper’s evaluation.)*
8. You get 27.1 sacrebleu BLEU on newstest2014 with the averaged base model. Have you reproduced the paper? *(Yes, within the evaluation differences of 23.9: the paper's 27.3 was most likely computed on tokenized output under tensor2tensor's 2017 evaluation, and a few tenths are within run-to-run variance.)*

Chapter 22 (memory, throughput, mixed precision, the DGX Spark) is the companion to 23.11.

## Sources

All URLs were opened on 2026-12-08. The paper's numbers were compared with the text of arXiv 1706.03762v7; library behaviour was checked against the installed sacrebleu 2.6.0, SentencePiece 0.2.3 and PyTorch 2.15.0. The repository's own measurements (every `[run here]` number, the Multi30k results, the Chapter 34 figures) are not external claims and were left as they are. The claim-by-claim record is in `runs/review_20261208/cite-d/sources_checked_23_reproducing.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani and 7 others, “Attention Is All You Need”, NIPS 2017; arXiv:1706.03762v7. <https://arxiv.org/abs/1706.03762> (§3.4, §5.1 to §5.4, §6.1, §6.3, Tables 2 and 3: every row of the checklist in 23.2, the quotations in 23.5 and 23.7, the decoding settings in 23.8, the targets in 23.11).
2. tensor2tensor, the authors' code, <https://github.com/tensorflow/tensor2tensor>: [`utils/get_ende_bleu.sh`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/utils/get_ende_bleu.sh) (Moses tokenizer, compound splitting, `multi-bleu.perl`; 23.9); [`models/transformer.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py) (`clip_grad_norm = 0.  # i.e. no gradient clipping`; 23.6); [`data_generators/translate_ende.py` at v1.6.0](https://github.com/tensorflow/tensor2tensor/blob/v1.6.0/tensor2tensor/data_generators/translate_ende.py) (`TranslateEndeWmtBpe32k` reads the pre-tokenized `train.tok.clean.bpe.32000` files; 23.4).
3. D. Britz, A. Goldie, M.-T. Luong and Q. Le, “Massive Exploration of Neural Machine Translation Architectures”, arXiv:1703.03906, 2017, <https://arxiv.org/abs/1703.03906>, with its data script [`wmt16_en_de.sh`](https://github.com/google/seq2seq/blob/master/bin/data/wmt16_en_de.sh) (Moses tokenizer, then shared BPE with 32,000 merges, about 37k symbols: the pipeline 23.4 describes; beam search “leads to consistent gains of more than one BLEU point”, 23.8).
4. M. Post, “A Call for Clarity in Reporting BLEU Scores”, arXiv:1804.08771, 2018. <https://arxiv.org/abs/1804.08771> (differences “as high as 1.8 between commonly used configurations”; Table 1; Table 2 lists Vaswani et al. 2017 under user-supplied tokenization; SacreBLEU; 23.9, 23.11).
5. sacreBLEU, <https://github.com/mjpost/sacrebleu> (README: “produces the same values as the official script (`mteval-v13a.pl`) used by WMT”; default tokenizer `13a`; the warning “That's 100 lines that end in a tokenized period” is in the installed 2.6.0 source; 23.9).
6. K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, “Bleu: a Method for Automatic Evaluation of Machine Translation”, ACL 2002. <https://aclanthology.org/P02-1040/> (the metric of 23.9; only the Anthology record was opened, see Unverified claims).
7. T. Kudo and J. Richardson, “SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing”, arXiv:1808.06226, 2018, <https://arxiv.org/abs/1808.06226> (lossless tokenization; whitespace as the meta symbol U+2581), and the SentencePiece [README](https://github.com/google/sentencepiece/blob/master/README.md) and [options guide](https://github.com/google/sentencepiece/blob/master/doc/options.md) (no pre-tokenizer; `model_type`; `character_coverage` default 0.9995 and the advice to use 1.0 for small alphabets; `input_sentence_size=0` loads the whole corpus; default ids `unk_id=0`, `bos_id=1`, `eos_id=2`, `pad_id=-1`; 23.4).
8. R. Sennrich, B. Haddow and A. Birch, “Neural Machine Translation of Rare Words with Subword Units”, arXiv:1508.07909, 2015. <https://arxiv.org/abs/1508.07909> (BPE with the end-of-word symbol `</w>`; 23.4).
9. Y. Wu and 30 others, “Google's Neural Machine Translation System”, arXiv:1609.08144, 2016. <https://arxiv.org/abs/1609.08144> (Eq. 14, the length penalty lp(Y) = (5 + |Y|)^α / (5 + 1)^α; 23.8).
10. Hugging Face Hub dataset cards: [`wmt/wmt14`](https://huggingface.co/datasets/wmt/wmt14) (config `de-en`: 4,508,785 / 3,000 / 3,003 examples; download 818,467,512 bytes; dataset 1,359,920,533 bytes) and [`bentrevett/multi30k`](https://huggingface.co/datasets/bentrevett/multi30k) (29,000 / 1,014 / 1,000); the [`wmt14.py` builder](https://github.com/huggingface/datasets/blob/1.18.0/datasets/wmt14/wmt14.py) of `datasets` 1.18.0 (validation from newstest2013, test from newstest2014) (23.3).
11. ACL 2014 Ninth Workshop on Statistical Machine Translation, *Translation Task*, <https://www.statmt.org/wmt14/translation-task.html> (training data from Europarl, News Commentary and Common Crawl; news test sets; 23.3).
12. D. Elliott, S. Frank, K. Sima'an and L. Specia, “Multi30K: Multilingual English-German Image Descriptions”, arXiv:1605.00459, 2016. <https://arxiv.org/abs/1605.00459> (an extension of Flickr30K with German translations “created by professional translators”; 23.3).
13. fairseq, [`fairseq/data/language_pair_dataset.py`](https://github.com/facebookresearch/fairseq/blob/main/fairseq/data/language_pair_dataset.py) (`ordered_indices`: a random permutation, then stable `mergesort` by length; 23.5).
14. *PyTorch 2.15 documentation*, PyTorch Foundation: [Automatic Mixed Precision](https://docs.pytorch.org/docs/2.15/amp.html) (`torch.autocast(device_type, dtype=...)`), [`LambdaLR`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LambdaLR.html) (“the initial lr times a given function”), [`torch.utils.data`](https://docs.pytorch.org/docs/2.15/data.html) (`batch_sampler`), [`Optimizer.zero_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html) (`set_to_none`), [`nn.Embedding`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html) (`padding_idx`) (23.4 to 23.6).

**Secondary sources to expand with**

- M. Popel and O. Bojar, “Training Tips for the Transformer Model”, arXiv:1804.00247, 2018, <https://arxiv.org/abs/1804.00247>: what batch size, warmup, checkpoint averaging and training time do to BLEU when the paper's recipe is rerun with tensor2tensor.
- A. Vaswani and others, “Tensor2Tensor for Neural Machine Translation”, arXiv:1803.07416, 2018, <https://arxiv.org/abs/1803.07416>: the authors' own account of the reference implementation.
- Sasha Rush and others, *The Annotated Transformer* (Harvard NLP), <https://nlp.seas.harvard.edu/annotated-transformer/>: a second end-to-end PyTorch implementation, trained on Multi30k.
- Philipp Koehn, *Neural Machine Translation* (Cambridge University Press, 2020), [author's page](https://www.statmt.org/nmt-book/): a full textbook on neural machine translation.
- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: chapter 13 of the draft opened is on machine translation.

**Unverified claims**

- Which BLEU script produced the paper's 27.3 (23.9, 23.11): the paper does not say. The authors' script and Post's table point to a tokenized score; no statement by the authors was found.
- “Reimplementations that report `sacrebleu` … land a few tenths to one point lower” (23.9) and “±0.5 BLEU” as the reproduction band (23.1): no measured comparison was opened. Labelled (unverified) in the text.
- “Beam search is usually reported to add 0.5–1.5 BLEU over greedy on WMT” (23.8): one supporting figure was found (Britz et al., more than one BLEU point); the range itself is not sourced.
- “Roughly the mid-30s in BLEU” for converged Transformers on Multi30k (23.10): no paper was opened; the text already calls it approximate.
- The vocabulary-size rule of thumb (8k / 16k–32k / 32k–64k; 23.4) and the mean WMT14 length of 25–30 tokens (23.3): teaching guidance and an unmeasured estimate.
- The details of the BLEU formula (n-grams up to 4, geometric mean, brevity penalty; 23.9): standard, and consistent with the sacrebleu source, but the 2002 paper's text was not read today.
- All statements about the full WMT14 run in 23.11 stay (unverified), as the chapter marks them.

Next: [Chapter 24: Post-training: from language model to assistant (SFT, reward models, RLHF, DPO) →](24_post_training.md)
