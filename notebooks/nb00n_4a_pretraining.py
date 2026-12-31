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
# # Notebook NN 4A: Pre-training a language model, with every number editable
#
# Companion to [Neural Networks Foundations 4A: Pre-training a language model, one idea at a time](../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md).
# The functions come from the lesson's script `code/nn/pretrain_steps.py` (imported here as `ps`), and the model,
# tokenizer, batch sampler and text generator are Chapter 19's files `code/lab_gpt/my_gpt.py` and
# `code/lab_gpt/train_gpt.py`. Nothing is copied: this notebook only feeds those functions numbers you can change,
# and repeats each calculation by hand next to the function so you can see they agree.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the tiny text `TEXT`: its vocabulary and its integer ids are printed
# - the block size `T` and the start of one input/target pair (the same text shifted by one)
# - the batch size `B` and the `SEED` that picks one batch
# - the bigram count table (drawn as a heatmap) and its loss, added up by hand
# - the logits a model outputs at step 0, and their loss against `ln V`
# - the learning rate of one SGD step on one weight, done by hand and by PyTorch
# - the number of training steps of the lesson's tiny GPT, with the train and validation curves plotted
# - a loss converted to perplexity
# - the temperature used to sample text
#
# **Run time:** about 10 seconds on a laptop CPU with 4 threads. No network, no GPU, nothing written to disk.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the lesson's code
#
# `sys.path` is the list of folders Python searches when it meets `import name`. We add `code/nn` (the lesson's
# script) to it; `nbhelpers` has already added `code/lab_gpt` (Chapter 19's model). `torch.set_num_threads(4)` fixes
# the number of CPU threads, because the last decimals of a training run depend on it.
#
# **Say it aloud:** "`import pretrain_steps as ps` loads the lesson's script and lets me call its functions as
# `ps.something`."
#
# **Predict first:** the lesson's text is `"hello hell"`. How many characters is that, counting the space?

# %%
import math
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "nn"))

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import pretrain_steps as ps
from my_gpt import generate
from train_gpt import CharTokenizer, get_batch

# %matplotlib inline
torch.set_num_threads(ps.THREADS)

print("lesson script   :", os.path.relpath(ps.__file__, CODE.parent))
print("the lesson text :", repr(ps.TEXT), "->", len(ps.TEXT), "characters")
print("the corpus      :", len(ps.CORPUS), "characters, starting", repr(ps.CORPUS[:40]))
print("threads         :", torch.get_num_threads())

# %% [markdown]
# **What to notice.** The space is a character like any other, so it is counted. Everything from here on is built
# from two texts: this tiny one (sections 1 to 8) and the longer corpus (sections 9 to 11).

# %% [markdown]
# ## 1. "Predict the next token": the training examples are already inside the text
#
# A language model is given some text and asked which piece comes next. For now a piece (a **token**) is one
# character. The cell walks along the text and prints every "current character → next character" pair, then collects
# what followed one chosen character.
#
# **Say it aloud:** "`text[i + 1]` is the character one place after `text[i]`; the pair is one question and its
# answer."
#
# **Predict first:** a text of `n` characters contains how many current → next pairs? In `"hello hell"`, what follows
# the letter `l`, and how often?

# %%
TEXT = "hello hell"                                            # <- edit me (keep it short; try "banana band")
LOOK_AT = "l"                                                  # <- edit me: a character of TEXT

print("length:", len(TEXT))
for i in range(len(TEXT) - 1):
    print(f"  pair {i}: {TEXT[i]!r} -> {TEXT[i + 1]!r}")
print("number of pairs:", len(TEXT) - 1, "(one fewer than the length: the last character has no next one)")

followers = [TEXT[i + 1] for i in range(len(TEXT) - 1) if TEXT[i] == LOOK_AT]
print(f"\nafter {LOOK_AT!r} came:", followers)
for ch in sorted(set(followers)):
    print(f"  {ch!r} follows {LOOK_AT!r} {followers.count(ch)} times out of {len(followers)}"
          f" = {followers.count(ch) / len(followers):.4f}")

# %% [markdown]
# **What to notice.** Nobody labelled anything. The text itself supplies both the question (the current character)
# and the answer (the next one). After `l` the text does not always continue the same way, so the honest answer to
# "what follows `l`?" is a set of chances, not a single character. That is why a language model outputs a
# probability for every possible next token.

# %% [markdown]
# ## 2. Text to integers: vocabulary, encode, decode
#
# A network computes with numbers, so each character gets an integer. The **vocabulary** is the sorted list of
# distinct characters; a character's **id** is its position in that list. `V` is the vocabulary size. **Encode** turns
# text into ids; **decode** turns ids back into text. The cell does it with plain Python, then with the lesson's
# `ps.char_vocab`, `ps.encode`, `ps.decode`, then with Chapter 19's `CharTokenizer`.
#
# **Say it aloud:** "`sorted(set(text))` keeps one copy of each character and puts them in order; `stoi` maps a
# string to its integer."
#
# **Predict first:** what is `V` for `"hello hell"`? Which character gets id 0? (In the sort order a space comes
# before every letter.)

# %%
chars = sorted(set(TEXT))                                      # the vocabulary
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}                   # "string to integer"
ids = [stoi[ch] for ch in TEXT]                                # encode
back = "".join(chars[i] for i in ids)                          # decode

print("vocabulary:", chars)
print("V =", V)
print("stoi:", stoi)
print("ids :", ids)
print("decoded:", repr(back), " round trip ok?", back == TEXT)

print("\nthe lesson's functions agree?",
      ps.char_vocab(TEXT) == chars and ps.encode(TEXT, chars) == ids and ps.decode(ids, chars) == TEXT)
tok = CharTokenizer(chars)
print("Chapter 19's tokenizer agrees?", tok.encode(TEXT) == ids and tok.decode(ids) == TEXT)

NOT_IN_TEXT = "z"                                              # <- edit me: a character the text does not contain
try:
    ps.encode(NOT_IN_TEXT, chars)
    print(f"\n{NOT_IN_TEXT!r} is in the vocabulary, so it encodes to", ps.encode(NOT_IN_TEXT, chars))
except KeyError as error:
    print("\nKeyError:", error)

# %% [markdown]
# **What to notice.** The ids carry no meaning: `3` is not "more" than `1`, it is only a name. Decoding the encoded
# text gives the text back exactly. A character that never appeared in the text has no id, and encoding it fails
# with a `KeyError`; a model trained on this vocabulary cannot even be shown that character.

# %% [markdown]
# ## 3. Training pairs: the same text, shifted by one
#
# We cut a window of `T` tokens out of the data and call it `x`, the **input**. The **target** `y` is the window that
# starts one place later. `T` is the **block size** (also called the context length). At position `t` the model may
# see `x[0] ... x[t]` and must predict `y[t]`, so one window holds `T` training examples.
#
# **Say it aloud:** "`x` is `data[start : start + T]`; `y` is `data[start + 1 : start + T + 1]`: the same slice moved
# one step to the right."
#
# **Predict first:** with `T = 4` and `start = 0`, write down `x` and `y` as text. How many tokens of the data does
# the pair use altogether?

# %%
T = 4                                                          # <- edit me: block size (1 .. len(TEXT) - 1)
START = 0                                                      # <- edit me: where the window begins

x, y = ps.window(ids, START, T)
print("data:", ids)
print("x   :", x, repr(ps.decode(x, chars)), " = data[%d:%d]" % (START, START + T))
print("y   :", y, repr(ps.decode(y, chars)), " = data[%d:%d]" % (START + 1, START + T + 1))
print("tokens used:", T + 1, "(T inputs and one extra token for the last target)\n")
for t, (context, target) in enumerate(ps.context_target_pairs(x, y)):
    print(f"  position {t}: the model sees {ps.decode(context, chars)!r:>{T + 2}} {context} -> must predict "
          f"{chars[target]!r} ({target})")
print("\nx[1:] == y[:-1]?", x[1:] == y[:-1], " (the target of one position is the input of the next)")

# %% [markdown]
# **What to notice.** `y` is not new information: every element of `y` except the last is already in `x`, one place
# to the left. The pair exists so that a single pass through the model answers `T` questions at once: predict
# after 1 token, after 2 tokens, and so on up to `T`.

# %% [markdown]
# ## 4. A batch: B windows stacked, and the legal start positions
#
# A **batch** is `B` windows stacked into one table of shape `(B, T)`: `B` rows, each `T` tokens. A window needs
# `T + 1` tokens, so a start position is **legal** only if `start + T` is still inside the data. With `N` tokens the
# legal starts are `0 ... N - T - 1`, which is `N - T` of them. Chapter 19's `get_batch` draws `B` legal starts at
# random; a seeded generator makes the draw repeatable.
#
# **Say it aloud:** "`torch.randint(N - T, (B,))` draws B whole numbers from 0 up to, but not including, N minus T."
#
# **Predict first:** for the 10-token data and `T = 4`, which is the last legal start? How many targets does a batch
# of `B = 2` rows contain?

# %%
B = 2                                                          # <- edit me: batch size
SEED = 0                                                       # <- edit me: which random batch

N = len(ids)
for start in range(N):
    xs, ys = ids[start:start + T], ids[start + 1:start + T + 1]
    verdict = "legal" if len(xs) == T and len(ys) == T else "NOT legal (runs off the end)"
    print(f"  start {start}: x {xs} y {ys}  {verdict}")
legal = ps.legal_starts(N, T)
print("legal starts:", list(legal), "-> how many:", len(legal), "= N - T =", N, "-", T)

data = torch.tensor(ids)
g = torch.Generator().manual_seed(SEED)
starts = torch.randint(N - T, (B,), generator=g)               # what get_batch does first
g = torch.Generator().manual_seed(SEED)                        # same seed again, so get_batch draws the same starts
xb, yb = get_batch(data, block_size=T, batch_size=B, generator=g)

print("\nstarts drawn with seed", SEED, ":", starts.tolist())
print("xb shape:", tuple(xb.shape), " yb shape:", tuple(yb.shape), " (B, T)")
for b in range(B):
    print(f"  row {b}: x {xb[b].tolist()} {ps.decode(xb[b].tolist(), chars)!r}"
          f"   y {yb[b].tolist()} {ps.decode(yb[b].tolist(), chars)!r}")
print("targets to predict in this batch: B x T =", B, "x", T, "=", B * T)

# %% [markdown]
# **What to notice.** The illegal starts are exactly the ones whose `y` would need a token past the end. The rows of
# a batch are independent windows; they may overlap or even repeat, and that is fine. The loss of the batch will be
# an average over all `B × T` targets, so a bigger `B` gives a steadier average, not a different goal.

# %% [markdown]
# ## 5. The simplest model: a bigram count table, and its loss by hand
#
# A **bigram** model looks only at the current character. Count how often each character was followed by each
# character, then divide every row by its row total: row `a` becomes the probabilities `P(next | a)`. The **loss**
# for one pair is `ln(1 / p)`, the *surprise*, where `p` is the probability the model gave to the character that
# really came next. `ln` is the natural logarithm and its unit is the **nat**. The loss of the text is the mean
# surprise over all pairs.
# A finite loss requires `p > 0`. A new pair assigned probability zero has infinite mathematical loss;
# `math.log(1 / 0.0)` raises `ZeroDivisionError` instead. Before scoring new text, use smoothing:
# reserve positive probability for unseen followers. [Lesson 4A.5](../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md#u-bigram)
# and Chapter 16 section 16.7 explain this and empty rows.
#
# **Say it aloud:** "P of next given current equals the count of the pair divided by the count of the row. The loss
# is the average of log of one over p."
#
# **Predict first:** for which pairs of `"hello hell"` is the surprise exactly zero? Which pair is the most
# surprising?

# %%
counts = ps.bigram_counts(TEXT)                                # counts[a][b] = how often b followed a
probs = ps.bigram_probs(TEXT)                                  # each row divided by its total

print("counts (row = current character, column = next character)")
print("       " + "    ".join(repr(b) for b in chars))
for a in chars:
    print(f"  {a!r}   " + "      ".join(str(counts[a][b]) for b in chars), "   row total", sum(counts[a].values()))

total = 0.0
print("\nthe loss, one pair at a time:")
for a, b in zip(TEXT, TEXT[1:]):
    p = counts[a][b] / sum(counts[a].values())                 # by hand: pair count / row total
    surprise = math.log(1 / p)
    total += surprise
    print(f"  {a!r} -> {b!r}   p = {counts[a][b]}/{sum(counts[a].values())} = {p:.4f}   ln(1/p) = {surprise:.4f}")
loss_by_hand = total / (len(TEXT) - 1)
print(f"sum of surprises {total:.4f} / {len(TEXT) - 1} pairs = {loss_by_hand:.4f} nats per character")
print("ps.bigram_loss(TEXT) =", round(ps.bigram_loss(TEXT), 4),
      " equal?", math.isclose(loss_by_hand, ps.bigram_loss(TEXT)))

labels = [repr(c) for c in chars]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, grid, title, fmt in [(axes[0], [[counts[a][b] for b in chars] for a in chars], "counts", "{:d}"),
                             (axes[1], [[probs[a][b] for b in chars] for a in chars], "P(next | current)", "{:.2f}")]:
    top = max(max(row) for row in grid)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=top)
    ax.set_xticks(range(V)); ax.set_xticklabels(labels)
    ax.set_yticks(range(V)); ax.set_yticklabels(labels)
    ax.set_xlabel("next character"); ax.set_ylabel("current character")
    ax.set_title(f"bigram {title} from {TEXT!r}", fontsize=10)
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(j, i, fmt.format(value), ha="center", va="center",
                    color="white" if value > top / 2 else "black", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Rows with a single non-zero cell are certain: the model gives the true next character
# probability 1 and the surprise is `ln 1 = 0`. All of the loss comes from the row with two possible continuations.
# This table is the best any model that sees only one character can do on this text, so its loss is a **floor** we
# will meet again in section 8. Each row of the right-hand heatmap sums to 1; the left-hand one does not.
# Why a floor? Each current character must receive one fixed prediction. If `r` is its observed follower
# distribution and `q` is a candidate prediction, the row loss equals the loss at `r` plus
# `sum(r[j] * ln(r[j] / q[j]))`. This nonnegative extra term is KL divergence; it vanishes at `q = r`.
# Thus the observed proportions minimize each row and their weighted average. Lesson 4A.8 gives the
# notation and links to the proof. The floor is for this training text, not for unseen text.

# %% [markdown]
# ## 6. The loss at step 0 should be near ln V
#
# A network does not output probabilities directly. It outputs one real number per token, a **logit**, and
# **softmax** turns the `V` logits into probabilities: `p_j = exp(logit_j) / sum of all exp(logit)`. The loss is
# still `-ln p[target]`, called **cross-entropy**. Our reference is a uniform predictor:
# equal logits, `p = 1/V` for every token, loss `-ln(1/V) = ln V`. This model's initialization gives
# small logits, so we expect a nearby score; being untrained alone does not require that score.
#
# Below, `LOGITS` is the row of `V` logits the pretend model outputs at **every** position. Edit it and compare the
# loss with `ln V`.
#
# **Say it aloud:** "Softmax of equal logits is one over V for each token, and minus log of one over V is log V."
#
# **Predict first:** with all logits equal to 0 the loss is `ln V`. What if all logits equal 7 instead? What if the
# model is very sure of one token that is usually wrong?

# %%
LOGITS = [0.0] * V                                             # <- edit me: V numbers, e.g. [7.0] * V, or one big entry
FAVOURITE = 0                                                  # <- edit me: the id the over-confident model below prefers

targets = ids[1:]                                              # the true next token at every position of the text
p = ps.softmax(LOGITS)
loss_now = ps.mean_cross_entropy([LOGITS] * len(targets), targets)
print("logits       :", LOGITS)
print("softmax      :", [round(q, 4) for q in p], " sum =", round(sum(p), 4))
print("loss         :", round(loss_now, 4))
print("ln V = ln", V, "=", round(math.log(V), 4), "  loss - ln V =", f"{loss_now - math.log(V):+.4f}")
print("PyTorch agrees:", round(F.cross_entropy(torch.tensor([LOGITS] * len(targets)), torch.tensor(targets)).item(), 4))

print("\nln V for other vocabulary sizes:")
for size in [V, len(set(ps.CORPUS)), 50257]:
    print(f"  V = {size:>5}   ln V = {math.log(size):.4f}")

confidences = [c / 4 for c in range(0, 33)]                    # 0, 0.25, ..., 8
curve = []
for c in confidences:
    row = [c if j == FAVOURITE else 0.0 for j in range(V)]     # one logit raised to c, the others 0
    curve.append(ps.mean_cross_entropy([row] * len(targets), targets))
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(confidences, curve, label=f"all the confidence on {chars[FAVOURITE]!r} (id {FAVOURITE})")
ax.axhline(math.log(V), color="gray", linestyle=":", label=f"ln V = {math.log(V):.3f}")
ax.set_xlabel("logit given to the favourite token (the others stay 0)")
ax.set_ylabel("loss (nats)")
ax.set_title("A model that is confident before it has learned anything")
ax.legend(); plt.tight_layout(); plt.show()
print("share of targets that really are", repr(chars[FAVOURITE]), ":", targets.count(FAVOURITE), "of", len(targets))

print("\nthe real, untrained GPT of this lesson on one window of the text:")
# ps.new_tiny_gpt keeps the lesson's architecture fixed: 64 features per token, 2 blocks,
# 4 attention heads sharing 2 key/value heads, hidden feed-forward width 128, context limit 32.
# Attention heads read earlier tokens; keys and values supply matching information and content.
# Chapter 19 builds these internals; hold them fixed while changing the data and training budget here.
xw, yw = ps.window(ids, 0, min(4, len(ids) - 1))
for seed in [0, 1, 2]:
    torch.manual_seed(seed)
    model = ps.new_tiny_gpt(V)
    loss = F.cross_entropy(model(torch.tensor([xw])).view(-1, V), torch.tensor(yw)).item()
    print(f"  seed {seed}: loss {loss:.4f}   loss - ln V = {loss - math.log(V):+.4f}")

# %% [markdown]
# **What to notice.** Adding the same number to every logit changes nothing: softmax only sees differences, so
# equal logits of any size give `ln V`. Confidence in a token that is rarely the answer makes the loss climb far
# above `ln V`: the curve rises almost in a straight line, because every wrong position pays about one more nat per
# unit of logit. The untrained GPT lands close to `ln V`, a little above or below depending on the seed. This is the
# first check of a run intended to start near uniform: a large difference calls for inspecting the initial
# logits and loss calculation. Seed 2 already beats uniform before training. To assess learning, compare
# before and after on the same evaluation; an improving loss can still be above `ln V`.

# %% [markdown]
# ## 7. One step of gradient descent on one weight, by hand
#
# Now the table is **learned** instead of counted. `W` is a `V × V` table of logits, all zero at the start: row `a`
# holds the logits for "what follows `a`". The **gradient** of the loss with respect to one weight says how the loss
# changes when that weight grows. For cross-entropy it has a short form. For each pair whose current character is
# `a`, the weight `W[a][j]` receives `softmax(row a)[j] − 1` if `j` was the true next character and
# `softmax(row a)[j] − 0` otherwise; the contributions are summed and divided by the number of pairs.
# **SGD** (stochastic gradient descent) then moves the weight against the gradient:
# `new weight = old weight − learning rate × gradient`.
#
# **Say it aloud:** "The gradient is predicted probability minus one where the answer was, averaged over the pairs.
# The step is: weight minus learning rate times gradient."
#
# **Predict first:** the weight `W[h][e]` scores "`e` follows `h`", which is always true in the text. Is its gradient
# positive or negative? Which way does the weight move?

# %%
LR = 1.0                                                       # <- edit me: the learning rate (try 0.1, 5.0, 50.0)
CURRENT, NEXT = "h", "e"                                       # <- edit me: which weight W[CURRENT][NEXT] to follow

a, j = stoi[CURRENT], stoi[NEXT]
W0 = [[0.0] * V for _ in range(V)]                             # the table before any training
pairs = list(zip(ids, ids[1:]))

grad = 0.0
print(f"pairs whose current character is {CURRENT!r}:")
for cur, nxt in pairs:
    if cur == a:
        p_j = ps.softmax(W0[a])[j]
        hit = 1.0 if nxt == j else 0.0
        grad += (p_j - hit) / len(pairs)
        print(f"  {chars[cur]!r} -> {chars[nxt]!r}: softmax[{NEXT!r}] = {p_j:.4f}, was {NEXT!r} the answer? {hit:.0f}"
              f"  -> adds ({p_j:.4f} - {hit:.0f}) / {len(pairs)} = {(p_j - hit) / len(pairs):+.4f}")
print(f"gradient of W[{CURRENT}][{NEXT}] by hand       : {grad:+.4f}")
print(f"ps.table_gradient (no autograd)      : {ps.table_gradient(W0, ids)[a][j]:+.4f}")

W = torch.zeros(V, V, requires_grad=True)
xs_all, ys_all = torch.tensor(ids[:-1]), torch.tensor(ids[1:])
loss_before = F.cross_entropy(W[xs_all], ys_all)
loss_before.backward()                                         # PyTorch computes every gradient
print(f"PyTorch autograd                     : {W.grad[a, j].item():+.4f}")

new_weight = 0.0 - LR * grad
print(f"\nthe step: new = old - lr x gradient = 0.0 - {LR} x ({grad:+.4f}) = {new_weight:+.4f}")
with torch.no_grad():
    W -= LR * W.grad                                           # the same step for all V x V weights at once
print(f"PyTorch's weight after the step      : {W[a, j].item():+.4f}")
loss_after = F.cross_entropy(W[xs_all], ys_all).item()
print(f"loss before {loss_before.item():.4f}  ->  loss after one step {loss_after:.4f}"
      f"   ({'went down' if loss_after < loss_before.item() else 'did NOT go down'})")

# %% [markdown]
# **What to notice.** The gradient is negative: the model gave the true answer too little probability, so raising
# this weight lowers the loss, and "minus learning rate times a negative gradient" raises it. Three routes agree on
# the gradient: the sum by hand, the lesson's plain-Python `table_gradient`, and PyTorch's autograd. The learning
# rate only scales the step. A small rate makes a small, safe move; a very large one can overshoot (try it and read
# the last line).

# %% [markdown]
# ## 8. Repeat the step: the learned table approaches the count table
#
# A **training loop** repeats four lines: compute the loss, clear the old gradients, compute new gradients, step.
# `ps.table_training(TEXT, steps, lr)` runs that loop in plain Python and returns the loss before each step. We plot
# it against the count-table loss from section 5.
#
# **Say it aloud:** "Each step lowers the loss a little; the loss can approach the count table's loss but never go
# below it."
#
# **Predict first:** the count table gives some pairs probability exactly 1. Can a softmax of finite logits ever
# output exactly 1? What does that mean for reaching the floor?

# %%
TABLE_STEPS = 300                                              # <- edit me
weights, losses = ps.table_training(TEXT, TABLE_STEPS, lr=LR)
floor = ps.bigram_loss(TEXT)

for step in sorted({0, 1, 10, 100, TABLE_STEPS - 1}):
    if step < len(losses):
        print(f"  loss before step {step:>4}: {losses[step]:.4f}   above the floor by {losses[step] - floor:+.4f}")
print(f"count-table loss (the floor): {floor:.4f}")
print(f"learned P(next | {LOOK_AT!r}):", {c: round(q, 3) for c, q in zip(chars, ps.softmax(weights[stoi[LOOK_AT]]))})
print(f"counted P(next | {LOOK_AT!r}):", {c: round(q, 3) for c, q in probs[LOOK_AT].items()})

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(range(len(losses)), losses, label=f"learned table, lr = {LR}")
ax.axhline(floor, color="tab:red", linestyle="--", label=f"count table = {floor:.4f}")
ax.axhline(math.log(V), color="gray", linestyle=":", label=f"ln V = {math.log(V):.4f}")
ax.set_xlabel("step"); ax.set_ylabel("loss (nats per character)")
ax.set_title("Gradient descent on a V x V logit table")
ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The curve starts at `ln V` (all-zero logits, section 6) and bends towards the dashed line. It
# gets close but stays above it: softmax gives probability exactly 1 only with an infinite logit, so the certain
# rows keep a tiny leftover loss that shrinks ever more slowly. Counting and gradient descent arrive at the same
# probabilities; gradient descent matters because it still works when the model is a Transformer and no counting
# formula exists.

# %% [markdown]
# ## 9. The tiny GPT: train and validation curves
#
# Now the real thing, small. The corpus is split: the first 80% of its characters are the **training** data, the
# last 20% are **validation** data that the model never trains on. `ps.loss_curves(seed, steps, eval_steps)` builds
# Chapter 19's GPT at this lesson's size, runs `steps` updates with the AdamW optimizer on random training batches,
# and at each step listed in `eval_steps` measures the loss on both splits.
#
# How to read two curves:
# - both high and close together: possible **underfitting**, failed optimization, or uncertainty that
#   the available context cannot resolve. These losses alone do not tell you which;
# - train loss keeps falling while validation loss turns upward: **overfitting**, the model is memorising the
#   training text instead of learning the language.
#
# **Say it aloud:** "Training loss says how well the model fits what it studied; validation loss says how well it
# does on text it never saw."
#
# **Predict first:** the model has far more weights than the training text has characters. Will the validation loss
# keep falling for all the steps? Where should both curves start?

# %%
STEPS = 400                                                    # <- edit me: number of updates (keep it under ~2000)
TRAIN_SEED = 0                                                 # <- edit me
EVAL_EVERY = 25                                                # <- edit me: measure both losses every this many steps

tok_c, train_ids, val_ids = ps.corpus_data()
V_corpus = tok_c.vocab_size
print(f"corpus {len(ps.CORPUS)} characters -> train {len(train_ids)}, validation {len(val_ids)};  V = {V_corpus},"
      f"  ln V = {math.log(V_corpus):.3f}")
print("parameters in the model:", ps.new_tiny_gpt(V_corpus).num_params())
print(f"tokens seen in training: steps x B x T = {STEPS} x {ps.BATCH} x {ps.BLOCK} = {STEPS * ps.BATCH * ps.BLOCK}"
      f"  = {STEPS * ps.BATCH * ps.BLOCK / len(train_ids):.1f} equivalent passes over the training characters")

started = time.perf_counter()
rows = ps.loss_curves(TRAIN_SEED, steps=STEPS, eval_steps=tuple(range(0, STEPS + 1, EVAL_EVERY)))
seconds = time.perf_counter() - started

print("\nstep  train   val    val - train")
for step, train_loss, val_loss in rows:
    if step in ps.EVAL_STEPS or step == rows[-1][0]:
        print(f"{step:>4}  {train_loss:.3f}  {val_loss:.3f}  {val_loss - train_loss:+.3f}")
best_step, best_train, best_val = min(rows, key=lambda row: row[2])
print(f"lowest validation loss: {best_val:.3f} at step {best_step};"
      f" at the last step it is {rows[-1][2]:.3f} ({rows[-1][2] - best_val:+.3f})")
print(f"training took {seconds:.1f} seconds")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="o", markersize=3, label="train loss")
ax.plot([r[0] for r in rows], [r[2] for r in rows], marker="s", markersize=3, label="validation loss")
ax.axhline(math.log(V_corpus), color="gray", linestyle=":", label=f"ln {V_corpus} (uniform guess)")
ax.axvline(best_step, color="gray", linestyle="--", linewidth=0.8)
ax.annotate("lowest validation loss", (best_step, best_val), textcoords="offset points", xytext=(8, -14))
ax.set_xlabel("training step"); ax.set_ylabel("loss (nats per character)")
ax.set_ylim(0, None)
ax.set_title(f"Tiny GPT on the {len(ps.CORPUS)}-character corpus, seed {TRAIN_SEED}")
ax.legend(loc="lower left"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Both curves start together near `ln V`, as expected for this initialization. For a while they fall
# together. Then the training loss keeps falling while the validation loss turns and climbs: from the dashed line
# on, more training makes the model *worse* on unseen text. The answer to "does more training always lower the
# validation loss?" is no. The step with the lowest validation loss is the checkpoint to keep, and the gap
# `val − train` is the generalization gap, not a direct count of memorized text. The rows printed at steps 0, 25, 50, 100, 200, 300, 400 are the ones
# the lesson's unit 4A.9 prints for seed 0.
# The printed exposure ratio counts equivalent passes. Random overlapping windows can repeat or remain
# unseen; the ratio does not count completed traversals or visits to every window.

# %% [markdown]
# ## 10. Perplexity is exp(loss)
#
# A loss in nats is hard to picture. **Perplexity** is `exp(loss)`: the number of equally likely choices that would
# give the same loss. A loss of `ln 5` is a perplexity of 5: "as unsure as picking among 5 equally likely tokens".
#
# **Say it aloud:** "Perplexity is e to the loss. Loss is log of perplexity."
#
# **Predict first:** what is the perplexity of a loss of 0? Of the uniform guess over `V` tokens?

# %%
LOSS = 2.118                                                   # <- edit me: any loss in nats (0 or more)

print(f"loss {LOSS} nats -> perplexity exp({LOSS}) = {ps.perplexity(LOSS):.3f}")
print(f"back again: ln({ps.perplexity(LOSS):.3f}) = {math.log(ps.perplexity(LOSS)):.4f}\n")
for name, value in [("perfect prediction", 0.0), (f"count table on {TEXT!r}", ps.bigram_loss(TEXT)),
                    ("a fair coin, ln 2", math.log(2)), (f"uniform over V = {V}", math.log(V)),
                    (f"uniform over V = {V_corpus}", math.log(V_corpus)),
                    (f"tiny GPT, best validation (step {best_step})", best_val),
                    (f"tiny GPT, validation at step {rows[-1][0]}", rows[-1][2]),
                    (f"tiny GPT, train at step {rows[-1][0]}", rows[-1][1])]:
    print(f"  {name:<42} loss {value:.4f}  ->  perplexity {ps.perplexity(value):7.3f}")

given = [0.5, 0.25, 0.125, 0.125]                              # <- edit me: probabilities given to four true tokens
losses_4 = [-math.log(q) for q in given]
mean_loss = sum(losses_4) / len(losses_4)
print("\nprobabilities given to the true tokens:", given)
print("mean loss:", round(mean_loss, 4), " -> perplexity:", round(math.exp(mean_loss), 4))
print("one over the geometric mean of the probabilities:", round(1 / math.prod(given) ** (1 / len(given)), 4))
print("mean of the separate perplexities (the wrong way):", round(sum(math.exp(l) for l in losses_4) / len(losses_4), 4))

# %% [markdown]
# **What to notice.** Perplexity 1 means certainty; perplexity `V` means the model is no better than a uniform
# guess. At its best validation step the tiny GPT is as unsure as a choice among a handful of characters, far fewer
# than `V`. Average the **losses** first and exponentiate once: that equals one over the geometric mean of the
# probabilities. Exponentiating first and averaging afterwards gives a different, larger number, and is wrong.
# Across batches, weight each mean loss by its number of scored tokens before exponentiating. An ordinary
# mean of batch means works only when those counts are equal, as in this lesson's evaluation.

# %% [markdown]
# ## 11. Sampling text, and temperature
#
# To write text, the model outputs logits for the next character, we pick one character from the resulting
# probabilities, append it, and repeat. **Temperature** divides the logits before softmax:
# `p = softmax(logits / temperature)`. Below 1 the differences between logits grow and the favourite gets more of
# the probability; above 1 they shrink and the choice becomes more even; temperature 0 is defined as "always take
# the largest logit" (**greedy** decoding).
#
# `ps.train_tiny_gpt(seed, steps)` returns the model after `steps` updates. We look at its probabilities for the
# character after a prompt at several temperatures, then let Chapter 19's `generate` write.
# The model accepts at most 32 context tokens. When that window fills, `generate` discards its saved
# attention keys and values (the cache) and restarts from the last 16 tokens. The returned text can keep
# growing, but older tokens no longer influence its next prediction.
#
# **Say it aloud:** "Divide the logits by the temperature, then softmax. Low temperature sharpens, high temperature
# flattens."
#
# **Predict first:** at a very high temperature, what does the probability of every character approach? What will
# the text look like at temperature 0?

# %%
TEMPERATURE = 0.5                                              # <- edit me (0 means greedy)
CHECKPOINT = 100                                               # <- edit me: how many updates the sampled model had
PROMPT = "the "                                                # <- edit me: only characters of the corpus
SAMPLE_SEED = 7                                                # <- edit me

model, tok_m = ps.train_tiny_gpt(seed=TRAIN_SEED, steps=CHECKPOINT)
prompt_ids = torch.tensor([tok_m.encode(PROMPT)])
with torch.no_grad():
    next_logits = model(prompt_ids)[0, -1]                     # logits for the character after the prompt, shape (V,)

shown = sorted({0.5, 1.0, 2.0, TEMPERATURE} - {0.0})
order = next_logits.argsort(descending=True)[:8].tolist()      # the 8 most likely characters
print(f"model after {CHECKPOINT} updates; the 8 most likely characters after {PROMPT!r}:")
print("  temperature " + "".join(f"{tok_m.decode([i])!r:>7}" for i in order) + "   largest p")
for temp in shown:
    q = F.softmax(next_logits / temp, dim=-1)
    print(f"  {temp:>11} " + "".join(f"{q[i].item():7.3f}" for i in order) + f"   {q.max().item():.3f}")
print(f"  uniform would be 1/{V_corpus} = {1 / V_corpus:.3f} for every character")

fig, ax = plt.subplots(figsize=(7, 3.2))
width = 0.8 / len(shown)
for k, temp in enumerate(shown):
    q = F.softmax(next_logits / temp, dim=-1)
    ax.bar([n + k * width for n in range(len(order))], [q[i].item() for i in order], width, label=f"temperature {temp}")
ax.set_xticks([n + 0.4 - width / 2 for n in range(len(order))]); ax.set_xticklabels([repr(tok_m.decode([i])) for i in order])
ax.set_ylabel("probability"); ax.set_title(f"Next character after {PROMPT!r}")
ax.legend(); plt.tight_layout(); plt.show()

print("generated text (same random seed for every line):")
for temp in sorted({0.0, 0.5, 1.0, 2.0, TEMPERATURE}):
    torch.manual_seed(SAMPLE_SEED)
    out = generate(model, prompt_ids, max_new_tokens=50, temperature=temp)
    mark = "  <- your TEMPERATURE" if temp == TEMPERATURE else ""
    print(f"  temperature {temp}: {tok_m.decode(out[0].tolist())!r}{mark}")

# %% [markdown]
# **What to notice.** The logits are the same in every row of the table; only the division changes. A low
# temperature moves probability onto the favourite, a high one spreads it towards the uniform value. In the
# generated lines, temperature 0 repeats the single most likely continuation and gets stuck in a loop; a high
# temperature produces letter soup; values in between trade repetition against nonsense. Temperature changes how we
# *use* the model. It does not change the model, its loss or its perplexity.

# %% [markdown]
# ## Try it
#
# 1. **A text with no surprises.** Find a short text whose bigram loss is exactly 0. What must be true of it?
# 2. **Illegal by one.** For the 10-token data, what is the largest block size `T` that still has a legal start? Ask
#    the lesson's `ps.window` for one more and read the error.
# 3. **Too large a learning rate.** Repeat the table training with learning rates 1, 10 and 100. Which ends lowest
#    after 50 steps? Does any of them rise at some step?
# 4. **Another seed.** Train the tiny GPT with seed 1. Is the step with the lowest validation loss the same as for
#    seed 0? Is the conclusion the same?
# 5. **Temperature by hand.** For the logits `[2, 1, 0]`, compute the probabilities at temperature 1 and at
#    temperature 0.5 by hand, then check.

# %% [markdown]
# **Answer 1.** Every character must always be followed by the same character, so every row of the count table has a
# single non-zero cell and every probability used is 1. `"abcabcab"` is one such text.

# %%
for text in ["abcabcab", "abab", "abba", TEXT]:
    rows_with_choice = [a for a, row in ps.bigram_counts(text).items() if sum(1 for c in row.values() if c) > 1]
    print(f"{text!r:>14}: bigram loss {ps.bigram_loss(text):.4f}   characters with more than one continuation: "
          f"{rows_with_choice}")

# %% [markdown]
# **Answer 2.** A window needs `T + 1` tokens, so with `N` tokens the largest block size is `N − 1`, and it has
# exactly one legal start, 0.

# %%
N_demo = len(ps.encode(ps.TEXT, ps.char_vocab(ps.TEXT)))
demo_ids = ps.encode(ps.TEXT, ps.char_vocab(ps.TEXT))
print("N =", N_demo, " largest T =", N_demo - 1, " legal starts:", list(ps.legal_starts(N_demo, N_demo - 1)))
print("the one window:", ps.window(demo_ids, 0, N_demo - 1))
try:
    ps.window(demo_ids, 0, N_demo)
except ValueError as error:
    print("ValueError:", error)
try:
    ps.window(demo_ids, 1, N_demo - 1)
except IndexError as error:
    print("IndexError:", error)

# %% [markdown]
# **Answer 3.** The cell prints the loss before a few steps for each rate, and counts the steps at which the loss
# went **up**. On this problem the loss surface is gentle (it is convex, and its slopes are bounded), so a larger
# rate simply arrives sooner until it becomes so large that single steps overshoot.

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
for lr in [1.0, 10.0, 100.0]:
    _, run = ps.table_training(ps.TEXT, 51, lr=lr)
    rises = sum(later > earlier for earlier, later in zip(run, run[1:]))
    print(f"lr {lr:>5}: loss before step 1 {run[1]:.4f}, step 10 {run[10]:.4f}, step 50 {run[50]:.4f};"
          f"  steps where the loss rose: {rises}")
    ax.plot(run, label=f"lr = {lr}")
print("floor (count table):", round(ps.bigram_loss(ps.TEXT), 4))
ax.axhline(ps.bigram_loss(ps.TEXT), color="tab:red", linestyle="--", label="count table")
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_yscale("log"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer 4.** The exact numbers move with the seed; the shape does not. Validation loss falls, reaches a lowest
# point, then rises while the training loss keeps falling.

# %%
rows_1 = ps.loss_curves(1)                                     # the lesson's settings: 400 steps, 7 evaluation points
print("step  train   val")
for step, train_loss, val_loss in rows_1:
    print(f"{step:>4}  {train_loss:.3f}  {val_loss:.3f}")
best_1 = min(rows_1, key=lambda row: row[2])
print(f"seed 1: lowest validation loss {best_1[2]:.3f} at step {best_1[0]}; at step {rows_1[-1][0]}: {rows_1[-1][2]:.3f}")
rows_0 = [r for r in ps.loss_curves(0)]
best_0 = min(rows_0, key=lambda row: row[2])
print(f"seed 0: lowest validation loss {best_0[2]:.3f} at step {best_0[0]}; at step {rows_0[-1][0]}: {rows_0[-1][2]:.3f}")
print("validation loss rose after its lowest point for both seeds:",
      rows_1[-1][2] > best_1[2] and rows_0[-1][2] > best_0[2])

# %% [markdown]
# **Answer 5.** At temperature 1 the logits are used as they are. At temperature 0.5 each logit is divided by 0.5,
# which doubles it: `[4, 2, 0]`. Then `p_j = exp(logit_j) / sum`.

# %%
raw = [2.0, 1.0, 0.0]
for temp in [1.0, 0.5]:
    scaled = [value / temp for value in raw]
    exps = [math.exp(value) for value in scaled]
    by_hand = [e / sum(exps) for e in exps]
    print(f"temperature {temp}: logits / T = {scaled}")
    print("   exp of each:", [round(e, 4) for e in exps], " sum:", round(sum(exps), 4))
    print("   by hand    :", [round(q, 4) for q in by_hand])
    print("   ps.softmax :", [round(q, 4) for q in ps.softmax(scaled)])
    print("   PyTorch    :", [round(q, 4) for q in F.softmax(torch.tensor(raw) / temp, dim=-1).tolist()])
