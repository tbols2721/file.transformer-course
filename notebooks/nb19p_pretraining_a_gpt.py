# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 19p: Pre-training a GPT in miniature, slowly
#
# Companion to [Chapter 19: LAB, build a modern GPT from scratch](../tutorial/19_build_a_modern_gpt.md), Steps 8
# and 9. Pre-training means one thing: **show the model text and train it to predict the next token**. This
# notebook takes that sentence apart. It imports the lab's reference code from `code/lab_gpt/` (`GPT`, `GPTConfig`,
# `generate`, `CharTokenizer`, `load_text`, `split_data`, `get_batch`, `lr_at`, `make_optimizer`, `estimate_loss`)
# and copies none of it.
#
# This is the slow walkthrough. [Notebook 19x](nb19x_gpt_experiments.ipynb) is the place for experiments after
# the lab (hyperparameter sweeps, sampling settings, attention patterns, the KV cache, removing the mask).
#
# **What you can tinker with** (look for `# <- edit me`)
# - the window length `BLOCK` and batch size of one batch, printed as `x` and `y`
# - the model size (`d_model`, layers, heads)
# - the training run: steps, learning rate, warmup, how often to evaluate
# - the checkpoints at which the model writes a sample, and the prompt it continues
#
# **Run time:** about 15 seconds on a 4-thread laptop CPU. On a CUDA machine the model moves to the GPU and the
# step count grows automatically. Training here uses fp32 (the lab's script uses bf16 autocast) so every number
# is easy to reproduce.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line, and a *Predict first* prompt. Write your prediction down, run the cell, then read
# *What to notice*.

# %% [markdown]
# ## 0. Set up
#
# We put `code/lab_gpt` on the import path (change that line to your own lab folder to test your code) and import
# the model and the data pipeline. `device()` returns `"cuda"` on a GPU machine and `"cpu"` otherwise.
#
# *Say it aloud:* "The notebook uses the lab's own `get_batch` and `GPT`; it only adds prints."

# %%
import sys
sys.path.insert(0, "../code/lab_gpt")              # <- point this at your own lab folder to test your code
sys.path.insert(0, ".")
import math
import time
from collections import Counter

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from nbhelpers import PAPER_TXT, device, scaled

from my_gpt import GPT, GPTConfig, generate
from train_gpt import CharTokenizer, estimate_loss, get_batch, load_text, lr_at, make_optimizer, split_data
import contextlib

torch.set_num_threads(4)
dev = device()
FP32 = contextlib.nullcontext()                    # "no autocast": plain fp32
T_START = time.time()
# %matplotlib inline
print("device:", dev)

# %% [markdown]
# ## 1. The text becomes a list of numbers
#
# `load_text` reads the paper and collapses every run of whitespace to one space. `CharTokenizer` gives every
# distinct character an id: its position in the sorted list of characters. `encode` turns text into ids,
# `decode` turns ids back into text.
#
# *Say it aloud:* "The vocabulary is the sorted set of characters; a character's id is its index in that list."
#
# *Predict first:* how many distinct characters does the paper use?

# %%
text = load_text(PAPER_TXT)
tok = CharTokenizer(sorted(set(text)))
print(f"characters: {len(text):,}   vocabulary (distinct characters): {tok.vocab_size}")
print("the first 60 characters:", repr(text[:60]))
sample_ids = tok.encode("Attention")
print("encode('Attention') =", sample_ids, " -> decode =", repr(tok.decode(sample_ids)))

# %% [markdown]
# **What to notice.** 39,652 characters and 104 distinct symbols, as Chapter 19 Step 8 says. Every number the
# model will ever see lies between 0 and 103.

# %% [markdown]
# ## 2. Train and validation: a contiguous split
#
# `split_data` keeps the first 90 % of the ids for training and the last 10 % for validation. The split is
# contiguous on purpose: random windows from the same paragraph in both halves would let the model "validate" on
# text it trained on.
#
# *Say it aloud:* "The model never trains on the validation text, so validation loss measures prediction of new
# text."

# %%
train_data, val_data = split_data(tok.encode(text))
print(f"train {len(train_data):,} ids, val {len(val_data):,} ids")
print("validation starts with:", repr(tok.decode(val_data[:80].tolist())))

# %% [markdown]
# **What to notice.** 35,686 and 3,966 ids. The validation text is the end of the paper (references and
# captions), which reads differently from the body, so validation loss will be harsher than training loss even
# without overfitting.

# %% [markdown]
# ## 3. One batch: x, and y shifted by one
#
# `get_batch(data, block_size, batch_size)` picks `batch_size` random start positions `i` and returns two tensors
# of shape `(batch_size, block_size)`:
#
# - `x = data[i : i + T]` (what the model reads)
# - `y = data[i + 1 : i + T + 1]` (what it must predict: the same window moved one step to the right)
#
# *Say it aloud:* "At every position t, the target `y[t]` is the next character, `x[t + 1]`."
#
# *Predict first:* one window of `T` characters gives the model how many separate prediction problems?

# %%
BLOCK, BATCH = 16, 2                     # <- edit me
g = torch.Generator().manual_seed(0)
x, y = get_batch(train_data, BLOCK, BATCH, generator=g)
print("x shape", tuple(x.shape), " y shape", tuple(y.shape))
for b in range(BATCH):
    print(f"\nrow {b}")
    print("  x ids :", x[b].tolist())
    print("  y ids :", y[b].tolist())
    print("  x text:", repr(tok.decode(x[b].tolist())))
    print("  y text:", repr(tok.decode(y[b].tolist())))
print("\nx[:, 1:] equals y[:, :-1] ->", torch.equal(x[:, 1:], y[:, :-1]))

# %% [markdown]
# **What to notice.** Each `y` row is its `x` row slid one character to the left. Read row 0 column by column:
# "given everything up to here, the next character is ...". One window of `T` characters is `T` prediction
# problems, one per position, all trained at once; the causal mask (Chapter 19 Step 3) stops position t from
# peeking at t + 1.
#
# The next cell lists every prediction problem in the first row, the way the model sees them.

# %%
row = x[0].tolist()
for t in range(min(BLOCK, 8)):
    context = tok.decode(row[: t + 1])
    print(f"  t={t:2d}: context {context!r:22s} -> target {tok.decode([y[0, t].item()])!r}")

# %% [markdown]
# ### Where can a window start?
#
# A window of length `T` needs `T + 1` tokens (inputs plus one extra target). With `N` tokens, the legal starts are
# `0, 1, ..., N - T - 1`: that is `N - T` starts. `torch.randint(N - T, ...)` draws from exactly that range (its
# upper bound is exclusive). The October 2026 fix (sampler v2, `runs/sampler_v2_20261009/REPORT.md`) made sure the
# *last* legal window can be drawn. We check it on a tiny sequence of `N = 6` tokens.
#
# *Predict first:* with `N = 6` and `T = 4`, which starts are legal?

# %%
tiny = torch.arange(6)                   # tokens 0..5
T_tiny = 4                               # <- edit me (at most 5)
gen = torch.Generator().manual_seed(0)
starts = set()
for _ in range(200):
    xx, yy = get_batch(tiny, T_tiny, 1, generator=gen)
    starts.add(int(xx[0, 0]))
print(f"N = {len(tiny)}, T = {T_tiny}: starts drawn in 200 batches = {sorted(starts)}  (expected 0..{len(tiny) - T_tiny - 1})")
xx, yy = get_batch(tiny, T_tiny, 1, generator=torch.Generator().manual_seed(1))
print("one window:  x =", xx[0].tolist(), "  y =", yy[0].tolist())

# %% [markdown]
# **What to notice.** Starts 0 and 1 both occur, and nothing larger: start 1 uses tokens 1..5, the last token
# included. A start of 2 would need a target at position 6, which does not exist.

# %% [markdown]
# ## 4. The loss before any training
#
# A fresh model has random weights, initialised small (normal with standard deviation 0.02). Small weights give
# small logits, so softmax gives almost the same probability to every character: about 1 / V. The cross-entropy
# of a uniform guess is `-ln(1/V) = ln V`.
#
# *Say it aloud:* "At initialisation the loss should be close to ln of the vocabulary size."
#
# *Predict first:* V = 104. What is ln 104, and will the measured loss be above, below or near it?

# %%
D_MODEL, N_LAYERS, N_HEADS, N_KV_HEADS, D_FF = 64, 2, 4, 2, 176    # <- edit me


def new_model(seed=0):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS,
                    n_kv_heads=N_KV_HEADS, d_ff=D_FF, max_seq_len=256)
    return GPT(cfg).to(dev)


model = new_model()
print(f"parameters: {model.num_params():,}")
with torch.no_grad():
    logits = model(x.to(dev))
loss0 = F.cross_entropy(logits.flatten(0, 1), y.to(dev).flatten())
print("logits shape:", tuple(logits.shape), "= (batch, block, vocab)")
print(f"loss at initialisation: {loss0.item():.4f}    ln(V) = ln({tok.vocab_size}) = {math.log(tok.vocab_size):.4f}")
p0 = logits[0, 0].softmax(-1)
print(f"position 0: largest probability {p0.max().item():.4f}, smallest {p0.min().item():.4f}, 1/V = {1 / tok.vocab_size:.4f}")

# %% [markdown]
# **What to notice.** The loss sits right at ln 104, and every probability is close to 1/104. This is the sanity
# check for any pre-training run: if the step-0 loss is far from ln V, something (initialisation, the shift, the
# mask) is wrong before training starts.
#
# **The loss is an average over every position.** `F.cross_entropy` flattens the `(batch, block)` grid into
# `batch * block` separate predictions and averages them. The next cell shows the per-position values.
#
# *Say it aloud:* "One batch gives `batch * block` predictions; the loss is their mean."

# %%
per_pos = F.cross_entropy(logits.flatten(0, 1), y.to(dev).flatten(), reduction="none").view(BATCH, BLOCK)
print("per-position loss, row 0:", [round(v, 2) for v in per_pos[0].tolist()])
print(f"number of predictions in this batch: {per_pos.numel()} = {BATCH} x {BLOCK}")
print(f"mean of all of them: {per_pos.mean().item():.4f}  (equals the loss above)")

# %% [markdown]
# **What to notice.** Every position costs about ln V now. Training will make some positions cheap (the "e"
# after "th") and leave others expensive (the first letter of a new word).

# %% [markdown]
# ## 5. A short pre-training run
#
# The loop is the lab's Step 9 loop, written out: set the learning rate from the warmup-plus-cosine schedule
# `lr_at`, draw a batch, forward, cross-entropy, backward, clip, AdamW step. Every `EVAL_EVERY` steps we measure
# the validation loss on fixed windows (`estimate_loss` reuses the same seed each time, so the curve is not noisy),
# and at each step in `SAMPLE_AT` the model writes a short continuation of `PROMPT`.
#
# *Say it aloud:* "Pre-training is this loop: predict the next character everywhere, measure how wrong, nudge
# every weight, repeat."
#
# *Predict first:* after 800 steps, will the samples be English words, or the right letters in roughly the right
# rhythm?

# %%
STEPS = scaled(800, 3000)                # <- edit me
LR, MIN_LR, WARMUP = 3e-3, 3e-4, 40      # <- edit me
TRAIN_BLOCK, TRAIN_BATCH = 64, 16        # <- edit me
EVAL_EVERY = 50                          # <- edit me
SAMPLE_AT = [0, 50, 200, STEPS]          # <- edit me: steps at which to write a sample
PROMPT = "The Transformer "              # <- edit me (only characters from the paper)


def write_sample(m, n=80, seed=0):
    torch.manual_seed(seed)              # same random draws at every checkpoint, so samples are comparable
    idx = torch.tensor([tok.encode(PROMPT)], device=dev)
    out = generate(m, idx, n, temperature=0.8, top_k=10)
    m.train()
    return tok.decode(out[0].tolist())


def pretrain(steps=STEPS, lr=LR, data=train_data, seed=0, sample_at=SAMPLE_AT, log=True):
    m = new_model(seed)
    opt = make_optimizer(m, lr, weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed)
    hist = {"step": [], "train": [], "val": [], "train_curve": []}
    samples = {}
    if 0 in sample_at:
        samples[0] = write_sample(m)
    m.train()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, lr, MIN_LR, WARMUP, steps)
        xb, yb = get_batch(data, TRAIN_BLOCK, TRAIN_BATCH, generator=gen)
        logits = m(xb.to(dev))
        loss = F.cross_entropy(logits.flatten(0, 1), yb.to(dev).flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        hist["train_curve"].append(loss.item())
        done = step + 1
        if done % EVAL_EVERY == 0 or done == steps:
            tr = estimate_loss(m, data, TRAIN_BLOCK, TRAIN_BATCH, 8, FP32, dev)
            va = estimate_loss(m, val_data, TRAIN_BLOCK, TRAIN_BATCH, 8, FP32, dev)
            hist["step"].append(done); hist["train"].append(tr); hist["val"].append(va)
            if log:
                print(f"step {done:4d}  lr {opt.param_groups[0]['lr']:.2e}  train {tr:.3f}  val {va:.3f}")
        if done in sample_at:
            samples[done] = write_sample(m)
    return m, hist, samples


t0 = time.time()
model, hist, samples = pretrain()
print(f"\n{STEPS} steps in {time.time() - t0:.1f} s")

# %% [markdown]
# **What to notice.** Both losses fall fast from about ln 104 = 4.64. The training-set number (measured on fixed
# training windows, like validation) is below the validation number. Read the next two cells for the curve and
# the samples.

# %% [markdown]
# ## 6. Training versus validation loss
#
# The thin line is the loss of every training batch (noisy: each batch is different). The markers are the losses
# on fixed windows of the training text and of the validation text.
#
# *Say it aloud:* "The gap between validation and training loss is how much of what the model learned does not
# transfer to new text."

# %%
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(1, len(hist["train_curve"]) + 1), hist["train_curve"], lw=0.6, alpha=0.5, label="each training batch")
ax.plot(hist["step"], hist["train"], "o-", label="train (fixed windows)")
ax.plot(hist["step"], hist["val"], "s-", label="validation")
ax.axhline(math.log(tok.vocab_size), ls="--", c="gray", label="ln V (uniform guess)")
ax.set(xlabel="step", ylabel="cross-entropy (nats per character)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
gap = hist["val"][-1] - hist["train"][-1]
print(f"final train {hist['train'][-1]:.3f}, val {hist['val'][-1]:.3f}, gap {gap:.3f}")
print(f"perplexity: train {math.exp(hist['train'][-1]):.1f}, val {math.exp(hist['val'][-1]):.1f} "
      f"(the model is as unsure as a uniform choice among that many characters; at step 0 it was {tok.vocab_size})")

# %% [markdown]
# **What to notice.** Perplexity is `exp(loss)`: a loss of ln 104 means "as unsure as picking among 104 characters";
# the trained model is choosing among only a handful. The gap is positive. Part of it is the different style of
# the validation text (section 2); part is the model fitting its training text. A longer run on this 36 K-character
# corpus makes the gap grow (Try it 3 shows it on an even smaller corpus).

# %% [markdown]
# ## 7. Watch the text improve
#
# The same prompt, the same random seed, at each checkpoint. Only the weights differ.
#
# *Say it aloud:* "Sampling draws the next character from the model's distribution, appends it, and repeats."

# %%
for step, s in samples.items():
    print(f"--- step {step} ---\n{s}\n")

# %% [markdown]
# **What to notice.** At step 0 the text is random characters from the vocabulary. Soon spaces and common letters
# appear in a plausible rhythm, then frequent short words. Real words and phrases from the paper come last. Nothing
# about English was programmed in: every improvement came from lowering the next-character loss.

# %% [markdown]
# ## Try it
#
# **Try it 1.** A model that ignores context and always predicts the overall character frequencies (a *unigram*
# model) has a loss equal to the entropy of those frequencies. Predict: is that baseline above or below the
# trained model's validation loss? Compute it on the training text.

# %%
freq = Counter(train_data.tolist())
n = len(train_data)
unigram_train = -sum(c / n * math.log(c / n) for c in freq.values())
val_counts = Counter(val_data.tolist())
unigram_val = -sum(c / len(val_data) * math.log(freq.get(i, 0.5) / n) for i, c in val_counts.items())
print(f"unigram loss: train {unigram_train:.3f}, val {unigram_val:.3f}   trained model val loss: {hist['val'][-1]:.3f}")

# %% [markdown]
# *Answer.* The unigram baseline sits well below ln V (some characters are far more common than others) but well
# above the trained model. Everything between the unigram line and the model's loss is what the model learned
# from *context*. (Characters that never occur in the training text get a count of one half, so their log is
# finite.)
#
# **Try it 2.** Change `BLOCK` in section 3 to 64. Predict: how many prediction problems does a batch of 16 windows
# give?

# %%
xb, yb = get_batch(train_data, 64, 16, generator=torch.Generator().manual_seed(0))
print(f"one batch of shape {tuple(xb.shape)} holds {yb.numel()} next-character predictions")

# %% [markdown]
# *Answer.* 16 x 64 = 1,024. Longer windows give more predictions per batch *and* longer contexts to predict from.
#
# **Try it 3.** Pre-train on only the first 2,000 training characters for 300 steps. Predict: what happens to the
# training loss and the validation loss?

# %%
_, h_small, _ = pretrain(steps=300, data=train_data[:2000], sample_at=[], log=False)
print("step :", h_small["step"])
print("train:", [round(v, 2) for v in h_small["train"]])
print("val  :", [round(v, 2) for v in h_small["val"]])

# %% [markdown]
# *Answer.* The training loss keeps falling: the model memorises 2,000 characters. The validation loss stops
# improving early and then rises (compare its lowest value with its last). That widening gap is overfitting, and it
# is why pre-training needs far more text than parameters.
#
# **Try it 4.** Set the learning rate a hundred times higher (`3e-1`) and train 150 steps. Predict: faster, or worse?

# %%
_, h_hot, _ = pretrain(steps=150, lr=3e-1, sample_at=[], log=False)
_, h_ok, _ = pretrain(steps=150, lr=LR, sample_at=[], log=False)
print(f"lr 3e-1: val after 150 steps {h_hot['val'][-1]:.3f}")
print(f"lr {LR:.0e}: val after 150 steps {h_ok['val'][-1]:.3f}")

# %% [markdown]
# *Answer.* The high rate ends with a clearly higher validation loss. A rate that is too high makes each step
# overshoot, so the loss falls less, even though every step is "bigger". (Gradient clipping and warmup keep it from
# blowing up completely; try `3e-2` too, which is only slightly worse.) The lab's Chapter 19 🔬 experiment compares learning rates
# properly, over three seeds.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
