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
# # Notebook 10: Training and inference, one line at a time
#
# Companion to [Chapter 10: Training and inference in depth](../tutorial/10_training_and_inference.md).
# Every function comes from `code/transformer.py` (`label_smoothed_loss`, `noam_lr`, `make_optimizer_and_scheduler`,
# `greedy_decode`, `beam_search`) and `code/02_train_reverse_task.py` (`make_batch`, `show`, the vocabulary).
# This notebook copies none of them. It imports them, feeds them numbers you can change, and prints what happens
# in between.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the toy task: the longest digit string `MAX_LEN` the model must reverse
# - the tiny model: `d_model`, layers, heads, feed-forward width, dropout
# - the six lines of one training step (forward, loss, backward, clip, step, schedule), run one at a time
# - the Noam learning-rate schedule: `d_model` and a list of `warmup` values, plotted
# - label smoothing: the vocabulary size `V`, `eps`, and the model's confidence, computed by hand and by the function
# - the full training run: steps, warmup, clipping threshold, smoothing
# - decoding: greedy versus beam search, beam size, the length penalty `alpha`
#
# **Run time:** about 15 seconds on a 4-thread laptop CPU. Everything stays on the CPU on purpose: the model has
# about 40 thousand parameters, and the chapter's training script is CPU-sized too.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression put into words you could speak), and a *Predict first* prompt.
# Write your prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up
#
# This cell imports PyTorch, the chapter's two code files, and matplotlib. `load_module` is a small helper in
# `nbhelpers.py`: Python cannot write `import 02_train_reverse_task` (a name may not start with a digit), so the
# helper imports the file by its path. We also fix the random seed, so every run of this notebook prints the same
# numbers.
#
# *Say it aloud:* "`rt` is the reverse-task script, loaded as a module; nothing in it runs until I call it."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import math
import time

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from nbhelpers import load_module

rt = load_module("02_train_reverse_task.py")          # make_batch, show, PAD/BOS/EOS/OFFSET/VOCAB
from transformer import (Transformer, TransformerConfig, beam_search, count_parameters,
                         greedy_decode, label_smoothed_loss, make_optimizer_and_scheduler, noam_lr)

torch.set_num_threads(4)
torch.manual_seed(0)
T_START = time.time()
# %matplotlib inline
print("vocabulary: PAD =", rt.PAD, " BOS =", rt.BOS, " EOS =", rt.EOS,
      " digits 0..9 are ids", rt.OFFSET, "..", rt.OFFSET + 9, " -> VOCAB =", rt.VOCAB)

# %% [markdown]
# **What to notice.** The vocabulary has 13 entries: three special tokens and ten digits. A token is just a
# whole number (an *id*). The digit 0 is id 3, the digit 9 is id 12. The model never sees the characters "0"–"9";
# it only sees ids.

# %% [markdown]
# ## 1. The task and one batch of data
#
# The task is "translation" from a digit string to the same string reversed: `3 9 4` becomes `4 9 3`.
# `rt.make_batch(B)` returns three tensors with `B` rows each:
#
# - `src`: the input digits, padded with `PAD` (id 0) to a fixed width;
# - `tgt_in`: what the decoder *reads*: `BOS` followed by the reversed digits ("shifted right");
# - `tgt_out`: what the decoder must *predict* at each position: the reversed digits followed by `EOS`.
#
# The script reads its length limit from the module variable `rt.MAX_LEN` every time it builds a batch, so we can
# set a smaller value here to make training faster.
#
# *Say it aloud:* "At position t the decoder reads `tgt_in[t]` and must output `tgt_out[t]`; `tgt_out` is `tgt_in`
# moved one step to the left."
#
# *Predict first:* for a source of length 4, how many non-PAD entries does `tgt_out` have?

# %%
rt.MAX_LEN = 8                          # <- edit me: longest string to reverse (the chapter's script uses 10)
torch.manual_seed(0)
src, tgt_in, tgt_out = rt.make_batch(2)
for name, t in [("src", src), ("tgt_in", tgt_in), ("tgt_out", tgt_out)]:
    print(f"{name:8s} shape {tuple(t.shape)}\n{t}\n")
print("row 0 as digits:  src =", rt.show(src[0].tolist()), "  ->  target =", rt.show(tgt_out[0].tolist()))
print("non-PAD entries in tgt_out row 0:", int((tgt_out[0] != rt.PAD).sum()),
      " (source length", int((src[0] != rt.PAD).sum()), "+ 1 for EOS)")

# %% [markdown]
# **What to notice.** `tgt_in` starts with 1 (`BOS`); `tgt_out` ends its real part with 2 (`EOS`). Read the two
# rows column by column: the number in `tgt_out` at column t is the number in `tgt_in` at column t+1. This is
# *teacher forcing*: during training the decoder always reads the true previous token, never its own guess.
# Answer to the prediction: a length-4 source gives 4 digits plus `EOS` = 5 non-PAD targets.

# %% [markdown]
# ## 2. A tiny model you can resize
#
# `TransformerConfig` holds the architecture's numbers; `Transformer(cfg)` builds the full encoder-decoder from
# Chapter 7. The chapter's script uses `d_model=64, n_layers=2, n_heads=4, d_ff=256` (234,304 parameters).
# We start smaller so the whole notebook trains in seconds.
#
# *Say it aloud:* "`d_model` is the width of every token vector; `n_heads` splits it into `d_model / n_heads`
# per head."
#
# *Predict first:* if you double `d_model`, does the parameter count roughly double or roughly quadruple?

# %%
D_MODEL, N_LAYERS, N_HEADS, D_FF, DROPOUT = 32, 2, 4, 64, 0.1     # <- edit me (D_MODEL divisible by N_HEADS)


def new_model(seed=0):
    torch.manual_seed(seed)
    cfg = TransformerConfig(src_vocab=rt.VOCAB, tgt_vocab=rt.VOCAB, d_model=D_MODEL, n_layers=N_LAYERS,
                            n_heads=N_HEADS, d_ff=D_FF, dropout=DROPOUT, max_len=64)
    return Transformer(cfg)


model = new_model()
print(f"parameters: {count_parameters(model):,}")

# %% [markdown]
# **What to notice.** Most weights sit in `d_model x d_model` and `d_model x d_ff` matrices, so doubling `d_model`
# (with `d_ff` scaled along) roughly quadruples the count. Try it after you finish the notebook.

# %% [markdown]
# ## 3. One training step, taken apart
#
# A training step is six lines. The chapter's script writes them in one loop:
#
# ```python
# logits = model(src, tgt_in)                       # 1. forward
# loss = label_smoothed_loss(logits, tgt_out, ...)  # 2. loss
# opt.zero_grad(); loss.backward()                  # 3. backward
# #  (the chapter's script does not clip)           # 4. clip
# opt.step()                                        # 5. step
# sched.step()                                      # 6. schedule
# ```
#
# We run them one cell at a time and print what each one changes. Step 4, gradient clipping, is not in the
# chapter's script; we add it because almost every real training loop has it, and you can switch it off.
#
# First, the optimizer and the schedule. `make_optimizer_and_scheduler` returns Adam with the paper's betas and a
# `LambdaLR` scheduler that multiplies a base rate of 1.0 by `noam_lr(step)`.
#
# *Say it aloud:* "The learning rate at step s is `noam_lr(s + 1, d_model, warmup)`."

# %%
WARMUP = 100                            # <- edit me (the chapter's script uses 400 for 2,500 steps)
opt, sched = make_optimizer_and_scheduler(model, D_MODEL, warmup=WARMUP)
print("learning rate the first step will use:", f"{sched.get_last_lr()[0]:.3e}",
      " = noam_lr(1, d_model, warmup) =", f"{noam_lr(1, D_MODEL, WARMUP):.3e}")

# %% [markdown]
# ### 3.1 Forward
#
# The model reads the whole source and the whole shifted target at once and returns one row of 13 scores
# (*logits*) for every target position. A logit is an unnormalised score; softmax turns a row into probabilities.
#
# *Say it aloud:* "logits has shape (batch, target length, vocabulary)."
#
# *Predict first:* with a batch of 2 and `MAX_LEN = 8`, what is the shape? (Hint: `tgt_in` has `MAX_LEN + 1` columns.)

# %%
model.train()
logits = model(src, tgt_in)
print("logits shape:", tuple(logits.shape))
probs = logits[0, 0].softmax(-1)
print("row 0, position 0, probabilities over the 13 ids:\n", probs.detach().numpy().round(3))
print("largest probability:", f"{probs.max().item():.3f}", " uniform would be 1/13 =", f"{1 / rt.VOCAB:.3f}")

# %% [markdown]
# **What to notice.** The untrained model is *not* uniform: compare the largest probability with 1/13. Random
# initial weights give it random preferences (this model ties its output layer to the embeddings, which are scaled
# up by sqrt(d_model), so the initial logits are fairly large). The preferences are random, so they are wrong far
# more often than right.

# %% [markdown]
# ### 3.2 Loss
#
# `label_smoothed_loss` compares each row of probabilities with a softened target: 1 − eps on the right id, eps
# shared by the other V − 1 ids. Positions whose target is `PAD` are skipped. Section 5 computes this by hand.
#
# A useful reference: a model that guesses uniformly over V ids has plain cross-entropy ln V.
#
# *Say it aloud:* "Loss is the average, over real target positions, of minus the sum of target-probability times
# log model-probability."
#
# *Predict first:* will the loss at initialisation be near ln 13, far above it, or far below it?

# %%
EPS = 0.1                               # <- edit me: label smoothing (the paper uses 0.1)
loss = label_smoothed_loss(logits, tgt_out, eps=EPS, pad_idx=rt.PAD)
print(f"loss at initialisation: {loss.item():.4f}")
print(f"ln(VOCAB) = ln({rt.VOCAB}) = {math.log(rt.VOCAB):.4f}")

# %% [markdown]
# **What to notice.** The loss is of the same size as ln V but above it. A uniform guess would score ln V;
# random preferences that put weight on the wrong ids cost more than that. Checking the step-0 loss against ln V is
# the first sanity check of any training run: far above it means the initial logits are too large (a bad
# initialisation), and far below it means the model can already see the answer (a leak).

# %% [markdown]
# ### 3.3 Backward
#
# `opt.zero_grad()` erases the gradients from the previous step (PyTorch *adds* new gradients to old ones, so this
# line matters). `loss.backward()` then fills `p.grad` for every parameter `p` with d(loss)/d(p).
#
# The *gradient norm* is the length of all gradients stacked into one long vector:
# sqrt(sum over parameters of sum of squares).
#
# *Say it aloud:* "After backward, every parameter holds its own gradient in `.grad`, with the same shape as the
# parameter."

# %%
opt.zero_grad()
print("before backward, a .grad is:", model.generator.weight.grad)
loss.backward()
g = model.generator.weight.grad
print("after backward, generator.weight.grad has shape", tuple(g.shape), "like the weight", tuple(model.generator.weight.shape))
grad_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None))
print(f"total gradient norm: {grad_norm.item():.4f}")

# %% [markdown]
# **What to notice.** Before `backward` the gradient is `None`; after, it is a tensor of the parameter's shape.
# One number, the total gradient norm, summarises how hard the loss is pulling on the whole model.

# %% [markdown]
# ### 3.4 Clip (optional)
#
# `torch.nn.utils.clip_grad_norm_(params, max_norm)` measures the total gradient norm. If it is larger than
# `max_norm`, it scales every gradient by `max_norm / norm`, so the direction stays the same and only the length
# shrinks. It returns the norm measured *before* clipping.
#
# *Say it aloud:* "Clipping caps the length of the gradient vector at `max_norm`, never its direction."
#
# *Predict first:* with `CLIP = 1.0`, will the norm after clipping be 1.0, or the value printed above?

# %%
CLIP = 1.0                              # <- edit me: None = no clipping, as in the chapter's script
if CLIP is not None:
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    after = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))
    print(f"norm before clipping {before.item():.4f} -> after {after.item():.4f}  (max_norm = {CLIP})")
else:
    print("no clipping")

# %% [markdown]
# **What to notice.** If the norm was above `CLIP`, it is now exactly `CLIP`; if it was below, nothing changed.

# %% [markdown]
# ### 3.5 Step
#
# `opt.step()` changes every parameter by Adam's rule (Chapter 10.4). We copy one weight before and after to see
# the change.
#
# *Say it aloud:* "Adam moves each parameter by about the learning rate, in the direction that lowers the loss."
#
# *Predict first:* will the largest change in this weight be about the learning rate printed in section 3, or much
# bigger?

# %%
w_before = model.generator.weight.detach().clone()
lr_used = sched.get_last_lr()[0]
opt.step()
change = (model.generator.weight.detach() - w_before).abs()
print(f"learning rate used: {lr_used:.3e}")
print(f"largest |change| in generator.weight: {change.max().item():.3e}")

# %% [markdown]
# **What to notice.** On the first step Adam's bias correction makes each update almost exactly ± learning rate,
# so the largest change matches the learning rate. This is why the schedule matters so much: it sets the step size
# of every parameter directly.

# %% [markdown]
# ### 3.6 Schedule
#
# `sched.step()` advances the step counter, so the next `opt.step()` uses the next learning rate.
#
# *Predict first:* during warmup, does the learning rate go up or down after this line?

# %%
print(f"lr before sched.step(): {sched.get_last_lr()[0]:.3e}")
sched.step()
print(f"lr after  sched.step(): {sched.get_last_lr()[0]:.3e}")
model.eval()
with torch.no_grad():
    new_loss = label_smoothed_loss(model(src, tgt_in), tgt_out, eps=EPS, pad_idx=rt.PAD)
print(f"loss on the same batch: {loss.item():.4f} before the step, {new_loss.item():.4f} after")

# %% [markdown]
# **What to notice.** During warmup the rate grows linearly, so it doubles from step 1 to step 2. One tiny step
# barely moves the loss (the change can even go either way, because the first loss was computed with dropout on).
# Learning is the sum of thousands of such steps.

# %% [markdown]
# ## 4. The Noam schedule, plotted
#
# The paper's equation 3:  `lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)`.
# Before `warmup` the second term is smaller, so the rate rises linearly. After `warmup` the first term is smaller,
# so the rate falls like 1/sqrt(step). The two terms are equal at `step = warmup`, the peak, where
# `lr = (d_model * warmup)^-0.5`.
#
# *Say it aloud:* "Warm up linearly for `warmup` steps, then decay with the inverse square root of the step."
#
# *Predict first:* if you double `warmup`, does the peak rise or fall, and by what factor?

# %%
SCHED_D_MODEL = 512                     # <- edit me (the paper's base model)
WARMUPS = [1000, 4000, 8000]            # <- edit me
steps = range(1, 30001)

fig, ax = plt.subplots(figsize=(7, 3.2))
for w in WARMUPS:
    ax.plot(steps, [noam_lr(s, SCHED_D_MODEL, w) for s in steps], label=f"warmup {w}")
    print(f"warmup {w:5d}: peak at step {w}, lr {noam_lr(w, SCHED_D_MODEL, w):.2e} "
          f"= (d_model*warmup)^-0.5 = {(SCHED_D_MODEL * w) ** -0.5:.2e}")
ax.set(xlabel="step", ylabel="learning rate", title=f"noam_lr, d_model = {SCHED_D_MODEL}")
ax.legend(); plt.tight_layout(); plt.show()

print("\nThe chapter's table (d_model 512, warmup 4000):")
for s in [1, 100, 1000, 4000, 8000, 16000, 100000]:
    print(f"  step {s:6d}: {noam_lr(s, 512, 4000):.1e}")

# %% [markdown]
# **What to notice.** Doubling `warmup` lowers the peak by a factor sqrt(2) and moves it later. After the peak
# every curve falls along the same line `d_model^-0.5 * step^-0.5`: warmup changes only the start. The printed
# table matches Chapter 10.5 (1.7e-7 at step 1, 7.0e-4 at the peak, 1.4e-4 at step 100,000).

# %% [markdown]
# ## 5. Label smoothing on one target, by hand and by the function
#
# Take one position with a vocabulary of `V` ids; the correct id is 0. The smoothed target puts 1 − eps on id 0 and
# eps / (V − 1) on each other id. The loss is minus the sum of target times log model-probability.
#
# We do it twice: by hand with plain Python lists, then with `label_smoothed_loss`. To give the function a
# probability vector `p`, we pass `log p` as the logits; `log_softmax(log p)` returns `log p` again because `p`
# already sums to 1. `pad_idx = -1` makes sure no position is dropped as padding.
#
# *Say it aloud:* "Smoothed cross-entropy is the plain cross-entropy against a target that is 90 % sure, not 100 %."
#
# *Predict first:* of the three confidences 0.7, 0.9, 0.99 on the right id, which gives the lowest smoothed loss?

# %%
V, EPS_LS = 4, 0.1                      # <- edit me
CONFIDENCES = [0.7, 0.9, 0.99]          # <- edit me: model probability on the correct id

target_dist = [1 - EPS_LS] + [EPS_LS / (V - 1)] * (V - 1)
print("smoothed target:", [round(t, 4) for t in target_dist])
print(f"{'p_correct':>9s} | {'plain CE':>8s} | {'smoothed, by hand':>17s} | {'label_smoothed_loss':>19s}")
for c in CONFIDENCES:
    p = [c] + [(1 - c) / (V - 1)] * (V - 1)
    plain = -math.log(p[0])
    by_hand = -sum(t * math.log(pi) for t, pi in zip(target_dist, p))
    logits_1 = torch.tensor([[p]], dtype=torch.float64).log()          # shape (1, 1, V)
    by_fn = label_smoothed_loss(logits_1, torch.tensor([[0]]), eps=EPS_LS, pad_idx=-1).item()
    print(f"{c:9.2f} | {plain:8.4f} | {by_hand:17.4f} | {by_fn:19.4f}")
entropy = -sum(t * math.log(t) for t in target_dist)
print(f"\nentropy of the smoothed target = {entropy:.4f}  (the smallest possible smoothed loss)")

# %% [markdown]
# **What to notice.** The hand column and the function column agree to every printed digit, so you now know
# exactly what the function computes. Plain cross-entropy keeps falling as confidence rises. The smoothed loss is
# lowest when the model's probabilities equal the target (0.9 here), and that minimum equals the target's
# entropy. Confidence beyond the target *raises* the loss. These are the numbers in Chapter 10.3's table.
#
# The next cell scans every confidence from 0.3 to 0.999 to show the whole curve, and also runs PyTorch's built-in
# `F.cross_entropy(label_smoothing=eps)`, which spreads eps over all V ids (the correct one too), so it aims at a
# different target.

# %%
cs = [0.3 + i * 0.001 for i in range(700)]
smooth, builtin = [], []
for c in cs:
    p = torch.tensor([[c] + [(1 - c) / (V - 1)] * (V - 1)], dtype=torch.float64)
    smooth.append(label_smoothed_loss(p.log()[None], torch.tensor([[0]]), eps=EPS_LS, pad_idx=-1).item())
    builtin.append(F.cross_entropy(p.log(), torch.tensor([0]), label_smoothing=EPS_LS).item())
best = cs[smooth.index(min(smooth))]
best_b = cs[builtin.index(min(builtin))]
print(f"exclude-correct (this repo): lowest loss at p_correct = {best:.3f}")
print(f"built-in PyTorch:            lowest loss at p_correct = {best_b:.3f}"
      f"  (its target puts 1 - eps + eps/V = {1 - EPS_LS + EPS_LS / V:.3f} on the right id)")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(cs, smooth, label="label_smoothed_loss"); ax.plot(cs, builtin, label="F.cross_entropy(label_smoothing)")
ax.plot(cs, [-math.log(c) for c in cs], "--", label="plain CE")
ax.set(xlabel="probability on the correct id", ylabel="loss (nats)"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Both smoothed curves turn upward; plain cross-entropy never does. The two smoothing
# conventions bottom out at different confidences, because "eps = 0.1" means a different target in each. This is
# the question the chapter's 🔬 experiment measures.

# %% [markdown]
# ## 6. The full training loop
#
# Now the six lines run in a loop. Each step draws a fresh batch of 64 random strings, so the model never sees the
# same example twice: there is no overfitting to worry about on this task. Every `EVAL_EVERY` steps we measure
# *exact match*: the share of 200 new strings that greedy decoding reverses perfectly.
#
# *Say it aloud:* "forward, loss, zero-grad, backward, clip, step, schedule; repeat."
#
# *Predict first:* label smoothing with eps = 0.1 sets a floor under the loss. Using section 5's idea, roughly
# where will the training loss level off: near 0, or near some positive value?

# %%
STEPS, BATCH, EVAL_EVERY = 800, 64, 100   # <- edit me


def exact_match(m, n=200):
    s, _, t = rt.make_batch(n)
    pred = greedy_decode(m, s, rt.MAX_LEN + 2, rt.BOS, rt.EOS)[:, 1:]
    return sum(rt.show(p.tolist()) == rt.show(q.tolist()) for p, q in zip(pred, t)) / n


def train(steps=STEPS, warmup=WARMUP, eps=EPS, clip=CLIP, seed=0, verbose=True):
    m = new_model(seed)
    o, sch = make_optimizer_and_scheduler(m, D_MODEL, warmup=warmup)
    hist = {"loss": [], "lr": [], "eval_step": [], "exact": []}
    for step in range(1, steps + 1):
        m.train()
        s, ti, to = rt.make_batch(BATCH)
        lo = label_smoothed_loss(m(s, ti), to, eps=eps, pad_idx=rt.PAD)   # 1-2. forward, loss
        o.zero_grad(); lo.backward()                                       # 3. backward
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)           # 4. clip
        hist["lr"].append(sch.get_last_lr()[0])
        o.step(); sch.step()                                               # 5-6. step, schedule
        hist["loss"].append(lo.item())
        if step % EVAL_EVERY == 0:
            hist["eval_step"].append(step); hist["exact"].append(exact_match(m))
            if verbose:
                print(f"step {step:4d}  loss {lo.item():.3f}  lr {hist['lr'][-1]:.2e}  exact-match {hist['exact'][-1]:6.1%}")
    return m, hist


t0 = time.time()
model, hist = train()
print(f"trained in {time.time() - t0:.1f} s")
tail = sum(hist["loss"][-100:]) / 100
print(f"mean loss over the last 100 steps: {tail:.3f}")

# %%
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].plot(hist["loss"]); ax[0].axhline(entropy, ls="--", c="gray")
ax[0].set(xlabel="step", ylabel="training loss", title="loss (dashed: V=4 floor from section 5)")
ax[1].plot(hist["lr"]); ax[1].set(xlabel="step", ylabel="lr", title="learning rate")
ax[2].plot(hist["eval_step"], hist["exact"], "o-"); ax[2].set(xlabel="step", ylabel="exact match", ylim=(0, 1.05))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The loss falls fast during warmup and then flattens well above 0. Exact match climbs towards
# 100 % even though the loss stops falling: the model already puts most probability on the right digit, and label
# smoothing forbids it from becoming more certain. The floor here is higher than the dashed V = 4 line, because
# with V = 13 the smoothed target spreads eps over 12 ids and has a larger entropy (Try it 1 computes it).

# %% [markdown]
# ## 7. Inference: greedy decoding, one step at a time
#
# Training reads the true target all at once. Generation has no true target: it starts from `BOS`, asks the model
# for the next id, appends its own guess, and repeats until `EOS`. Greedy decoding always takes the most likely id.
# `greedy_decode` does exactly this loop; below we write the loop out by hand with `model.encode` and
# `model.decode` and print the top three choices at every step.
#
# *Say it aloud:* "Encode the source once; then decode one token per step, feeding back what I have generated so far."
#
# *Predict first:* how sure (what probability) will the model be of each reversed digit?

# %%
from transformer import make_pad_mask, make_tgt_mask
SOURCE_DIGITS = [1, 2, 3, 4, 5, 6]      # <- edit me (at most MAX_LEN digits)

src1 = torch.tensor([[rt.OFFSET + d for d in SOURCE_DIGITS]])
model.eval()
with torch.no_grad():
    src_mask = make_pad_mask(src1, rt.PAD)
    memory = model.encode(src1, src_mask)
    ys = torch.tensor([[rt.BOS]])
    for t in range(rt.MAX_LEN + 1):
        out = model.decode(ys, memory, src_mask, make_tgt_mask(ys, rt.PAD))
        p = model.generator(out[:, -1]).softmax(-1)[0]
        top = p.topk(3)
        names = ["EOS" if i == rt.EOS else str(i - rt.OFFSET) if i >= rt.OFFSET else f"id{i}" for i in top.indices.tolist()]
        print(f"step {t}: top-3 " + ", ".join(f"{n}:{v:.2f}" for n, v in zip(names, top.values.tolist())))
        nxt = top.indices[:1].view(1, 1)
        ys = torch.cat([ys, nxt], dim=1)
        if nxt.item() == rt.EOS:
            break
print("by hand      :", rt.show(ys[0, 1:].tolist()))
print("greedy_decode:", rt.show(greedy_decode(model, src1, rt.MAX_LEN + 2, rt.BOS, rt.EOS)[0, 1:].tolist()))

# %% [markdown]
# **What to notice.** The hand loop and `greedy_decode` give the same output. The top probability is high but
# not 1.00: label smoothing taught the model to keep some probability for the other ids.

# %% [markdown]
# ## 8. Greedy versus beam search
#
# Beam search keeps the `BEAM` best partial sequences, scored by the sum of log-probabilities, and ranks finished
# ones by `logP / lp`, with the length penalty `lp = ((5 + length) / 6) ** alpha`. On a task this easy the two
# usually agree. We compare them on the same 100 random strings, and also on a half-trained model, where the
# model is less sure and beam search has more to fix.
#
# *Say it aloud:* "Greedy keeps one hypothesis; beam search keeps k and picks the best finished one."
#
# *Predict first:* on the fully trained model, will beam search beat greedy by much?

# %%
BEAM, ALPHA, N_TEST = 4, 0.6, 100       # <- edit me


def compare(m, n=N_TEST, seed=1):
    torch.manual_seed(seed)
    g_ok = b_ok = differ = 0
    for _ in range(n):
        s, _, t = rt.make_batch(1)
        truth = rt.show(t[0].tolist())
        g = rt.show(greedy_decode(m, s, rt.MAX_LEN + 2, rt.BOS, rt.EOS)[0, 1:].tolist())
        b = rt.show(beam_search(m, s, rt.MAX_LEN + 2, rt.BOS, rt.EOS, beam_size=BEAM, alpha=ALPHA)[1:].tolist())
        g_ok += g == truth; b_ok += b == truth; differ += g != b
    return g_ok / n, b_ok / n, differ


half, _ = train(steps=150, verbose=False)
for name, m in [("half-trained (150 steps)", half), (f"trained ({STEPS} steps)", model)]:
    g, b, d = compare(m)
    print(f"{name:26s} greedy exact {g:5.1%}   beam-{BEAM} exact {b:5.1%}   outputs differ on {d}/{N_TEST}")

# %% [markdown]
# **What to notice.** On the trained model both are (nearly) perfect and rarely differ: beam search buys little
# when the model is already sure. On the weaker model the two give different outputs far more often, yet the
# exact-match rates printed above show whether that helped: a different answer is not automatically a better one.
# Beam search pays off when a locally best token leads to a worse sequence, which happens more in real translation
# than in digit reversal.

# %% [markdown]
# ## Try it
#
# Each exercise says what to change. Predict the result, then run the answer cell below it.
#
# **Try it 1.** The training loss in section 6 levelled off well above 0. Compute the floor for this task: the
# entropy of the smoothed target with V = 13 and eps = 0.1. Is it close to the mean loss of the last 100 steps?

# %%
V13 = rt.VOCAB
floor = -((1 - EPS) * math.log(1 - EPS) + (V13 - 1) * (EPS / (V13 - 1)) * math.log(EPS / (V13 - 1)))
print(f"floor for V = {V13}, eps = {EPS}: {floor:.3f};  measured mean loss over the last 100 steps: {tail:.3f}")

# %% [markdown]
# *Answer.* The floor is a little above 0.5, and the measured loss sits just above it. The chapter's script ends at
# loss 0.601 for the same reason. The gap above the floor is what is left to learn (plus dropout noise).
#
# **Try it 2.** The comment in `02_train_reverse_task.py` says that with `d_model = 64` and `warmup = 400` the peak
# learning rate is 6.25e-3. Check it with `noam_lr`, and find the peak for this notebook's model.

# %%
print(f"d_model 64, warmup 400: peak {noam_lr(400, 64, 400):.2e}")
print(f"this notebook, d_model {D_MODEL}, warmup {WARMUP}: peak {noam_lr(WARMUP, D_MODEL, WARMUP):.2e}")

# %% [markdown]
# *Answer.* 6.25e-3, as the script says. A smaller model and a shorter warmup give a larger peak: both factors in
# `(d_model * warmup)^-0.5` shrink.
#
# **Try it 3.** Set `eps = 0` (no smoothing) and retrain for 400 steps. Predict: will the final loss be lower or
# higher than with smoothing? Will exact match change much?

# %%
_, h0 = train(steps=400, eps=0.0, verbose=False)
_, h1 = train(steps=400, eps=EPS, verbose=False)
print(f"eps = 0.0 : last-50 mean loss {sum(h0['loss'][-50:]) / 50:.3f}, exact match {h0['exact'][-1]:.1%}")
print(f"eps = {EPS} : last-50 mean loss {sum(h1['loss'][-50:]) / 50:.3f}, exact match {h1['exact'][-1]:.1%}")

# %% [markdown]
# *Answer.* Without smoothing the loss is much lower and keeps falling, because nothing stops the model from
# becoming certain. The exact-match numbers stay in the same range. A lower loss is not a better model here; it
# is a different target.
#
# **Try it 4.** Beam search with `beam_size = 1` keeps one hypothesis. Predict: does it give the same outputs as
# greedy? Then compute the length penalty `lp` for lengths 1, 5, 10, 20 with alpha = 0.6.

# %%
saved = BEAM
BEAM = 1
g, b, d = compare(model, n=50)
BEAM = saved
print(f"beam_size 1 vs greedy: outputs differ on {d}/50")
print("lp(length) with alpha 0.6:", [round(((5 + n) / 6) ** 0.6, 2) for n in [1, 5, 10, 20]])

# %% [markdown]
# *Answer.* Beam size 1 reduces to greedy decoding, so the outputs match. The length penalties are the chapter's
# 1.0, 1.36, 1.73, 2.35: dividing a (negative) log-probability by a larger number for longer outputs stops beam
# search from preferring short answers.
#
# **Try it 5.** Remove warmup: `warmup = 1` means the schedule starts at its peak and only decays. Predict the
# first-step learning rate for `d_model = 32`, and whether a 400-step run still learns (clipping stays on).

# %%
print(f"warmup 1: first-step lr = noam_lr(1, {D_MODEL}, 1) = {noam_lr(1, D_MODEL, 1):.3f}"
      f"  (with warmup {WARMUP} it was {noam_lr(1, D_MODEL, WARMUP):.1e})")
_, hw = train(steps=400, warmup=1, verbose=False)
print(f"warmup 1  : last-50 mean loss {sum(hw['loss'][-50:]) / 50:.3f}, exact match {hw['exact'][-1]:.1%}")
print(f"warmup {WARMUP}: last-50 mean loss {sum(h1['loss'][-50:]) / 50:.3f}, exact match {h1['exact'][-1]:.1%}")

# %% [markdown]
# *Answer.* Without warmup the very first steps use a learning rate about a thousand times larger. In this run
# the no-warmup model stays near its starting loss and reaches no exact matches: the first huge steps pushed this
# post-LN model into a region it does not leave, even with clipping on. Chapter 18.4 shows the same failure in a
# larger post-LN model.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
