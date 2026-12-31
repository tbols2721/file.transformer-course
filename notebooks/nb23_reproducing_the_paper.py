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
# # Notebook 23: The translation pipeline's moving parts, on data made in the notebook
#
# Companion to [Chapter 23: Reproducing the paper](../tutorial/23_reproducing_the_paper.md).
# The functions come from the chapter's pipeline: `code/wmt14/prepare_data.py` (`collate`, `pair_len`,
# `bucket_batches`, `fixed_size_batches`, `padding_waste`), `code/wmt14/train_translation.py` (`build_model`,
# `average_checkpoints`, `corpus_bleu`) and `code/transformer.py` (`label_smoothed_loss`). This notebook copies
# none of them.
#
# **This notebook works offline.** The chapter downloads a real corpus and trains for minutes. Here every input
# is made inside the notebook: sentence *lengths* drawn from a distribution you choose, toy weights, and a
# handful of sentence pairs typed in. It shows how each part works; the chapter's own runs give the real numbers.
#
# **What you can tinker with** (look for `# <- edit me`)
# - §23.5 batching: the length distribution of a synthetic corpus, the token budget, four batching schemes
#   and the share of padding each one wastes
# - §23.6 the label-smoothed loss on a padded batch: vocabulary size, `eps`, and the floor under the loss
# - §23.7 checkpoint averaging: how many checkpoints, how far apart they are, on real `state_dict`s of a tiny model
# - §23.9 BLEU: a few hypothesis and reference sentences, corpus score against the mean of sentence scores,
#   and the tokenization trap
#
# **Run time:** about 5 seconds on a 4-thread laptop CPU. Everything stays on the CPU. Scratch files (the toy
# checkpoints) go to a temporary folder that is deleted at the end.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up
#
# The pipeline's files live in `code/wmt14/`. Adding that folder to `sys.path` lets us write
# `import prepare_data`. Importing these files does not download or train anything: their work happens only
# inside functions that we choose to call. `tempfile.mkdtemp()` creates a fresh empty folder outside the
# repository for the files this notebook writes.
#
# *Say it aloud:* "`prep` is the data-preparation file as a module; `tt` is the training file as a module."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, "../code/wmt14")
sys.path.insert(0, ".")
import math
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F

import prepare_data as prep
import train_translation as tt
from transformer import label_smoothed_loss

torch.set_num_threads(4)
torch.manual_seed(0)
torch.set_grad_enabled(False)          # nothing is trained here
T_START = time.time()
SCRATCH = Path(tempfile.mkdtemp(prefix="nb23_"))
# %matplotlib inline
print("special token ids: PAD =", prep.PAD, " BOS =", prep.BOS, " EOS =", prep.EOS, " UNK =", prep.UNK)
print("scratch folder is outside the repository:", "file.transformer" not in str(SCRATCH))

# %% [markdown]
# ## 1. Three sentence pairs become three tensors (`collate`, §23.5)
#
# After tokenization a sentence is a list of whole numbers (token ids), and each sentence has its own length.
# A batch must be a rectangle. `collate` pads every sentence of the batch to the longest one with `PAD` (0) and
# returns three tensors:
#
# - `src`: the source sentences;
# - `tgt_in`: what the decoder reads: `BOS`, then the target tokens ("shifted right");
# - `tgt_out`: what the decoder must predict: the target tokens, then `EOS`.
#
# *Say it aloud:* "The batch is as wide as its longest sentence; every shorter one is filled with PAD."
#
# *Predict first:* the three target sentences below have 2, 4 and 3 tokens. How wide is `tgt_in`?

# %%
toy_src = [[11, 12, 13], [21, 22, 23, 24, 25, 26], [31, 32]]            # <- edit me: three source sentences
toy_tgt = [[41, 42], [51, 52, 53, 54], [61, 62, 63]]                    # <- edit me: their translations
src_b, tgt_in, tgt_out = prep.collate(toy_src, toy_tgt, idx=[0, 1, 2])
for name, t in [("src", src_b), ("tgt_in", tgt_in), ("tgt_out", tgt_out)]:
    print(f"{name:8s} shape {tuple(t.shape)}\n{t}")
cells = src_b.numel() + tgt_in.numel()
real = int((src_b != prep.PAD).sum() + (tgt_in != prep.PAD).sum())
print(f"cells in src + tgt_in: {cells}; real tokens: {real}; PAD: {cells - real} = {(cells - real) / cells:.0%} of the cells")
print("pair_len of each pair (the width it needs):", [prep.pair_len(s, t) for s, t in zip(toy_src, toy_tgt)])

# %% [markdown]
# **What to notice.** `tgt_in` is one wider than the longest target, because of `BOS`. `tgt_out` is `tgt_in`
# moved one step to the left, ending in `EOS` (2). The zeros are padding: the model computes on them, and
# then the result is thrown away. `pair_len` is the width one pair needs: the longer of its source and its
# target plus one.

# %% [markdown]
# ## 2. The chapter's worked example of `bucket_batches`
#
# §23.5 walks through six pairs whose padded lengths are 7, 8, 8, 9, 15, 16 with a budget of 32. The rule: a
# batch of `n` sentences whose longest is `L` costs `n * L` cells, and that cost may never exceed the budget.
# Sorted by length, the function adds sentences to the current batch until the next one would break the budget.
#
# We build six fake pairs with exactly those lengths (the token ids do not matter, only the lengths) and let
# the real function batch them.
#
# *Say it aloud:* "Cost equals number of sentences times the longest length in the batch."
#
# *Predict first:* with budget 32, which sentences end up together? Work it out before you run the cell.

# %%
LENGTHS, BUDGET = [7, 8, 8, 9, 15, 16], 32                              # <- edit me
ex_src = [[5] * L for L in LENGTHS]                                     # source of length L
ex_tgt = [[5] * (L - 1) for L in LENGTHS]                               # target of length L-1, so pair_len = L
batches = prep.bucket_batches(ex_src, ex_tgt, max_tokens=BUDGET, rng=np.random.default_rng(0))
batches = sorted(batches, key=lambda b: LENGTHS[b[0]])                  # show them shortest first
total_cost = 0
for b in batches:
    lens = [LENGTHS[i] for i in b]
    cost = len(b) * max(lens)
    total_cost += cost
    print(f"batch with lengths {lens}: {len(b)} x {max(lens)} = {cost} cells (budget {BUDGET})")
one_batch = len(LENGTHS) * max(LENGTHS)
print(f"bucketed: {total_cost} cells for {sum(LENGTHS)} real ones -> waste {1 - sum(LENGTHS) / total_cost:.0%}")
print(f"all six in one batch: {len(LENGTHS)} x {max(LENGTHS)} = {one_batch} cells -> waste {1 - sum(LENGTHS) / one_batch:.0%}")

# %% [markdown]
# **What to notice.** These are the three batches and the two waste figures of the chapter's worked example.
# Short sentences travel together, and a batch of short sentences holds *more* sentences than a batch of long
# ones: the budget is on cells, not on sentences.

# %% [markdown]
# ## 3. A synthetic corpus: only the lengths matter
#
# Padding depends on sentence *lengths* and on nothing else. So instead of downloading a corpus we draw
# lengths from a distribution. Real sentence lengths are skewed: many short sentences and a long tail. A
# *log-normal* distribution has that shape. The target length is the source length times a random factor near 1.
#
# *Say it aloud:* "Most sentences are short, a few are long: a skewed distribution."
#
# *Predict first:* if the median source length is 12, will the mean be below or above 12?

# %%
N_PAIRS, MEDIAN_LEN, SPREAD, MAX_LEN = 4000, 12, 0.5, 100               # <- edit me
rng = np.random.default_rng(0)
src_len = np.clip(np.round(rng.lognormal(math.log(MEDIAN_LEN), SPREAD, N_PAIRS)), 2, MAX_LEN).astype(int)
tgt_len = np.clip(np.round(src_len * rng.normal(1.05, 0.15, N_PAIRS)), 2, MAX_LEN).astype(int)
corpus_src = [[7] * int(n) for n in src_len]                            # the ids are placeholders
corpus_tgt = [[7] * int(n) for n in tgt_len]
pair_lens = np.array([prep.pair_len(s, t) for s, t in zip(corpus_src, corpus_tgt)])
print(f"{N_PAIRS} pairs; source length: median {np.median(src_len):.0f}, mean {src_len.mean():.1f},"
      f" shortest {src_len.min()}, longest {src_len.max()}")
print(f"padded pair width (pair_len): mean {pair_lens.mean():.1f}, longest {pair_lens.max()}")

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.hist(pair_lens, bins=range(0, pair_lens.max() + 2), color="tab:blue")
ax.axvline(pair_lens.mean(), color="black", ls="--", lw=0.8, label="mean")
ax.set(xlabel="padded pair width (tokens)", ylabel="pairs", title="synthetic corpus: many short pairs, a long tail")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The mean lies above the median, because the long tail pulls it up. That tail is what
# makes naive batching expensive: one long sentence forces every other sentence in its batch to its width.

# %% [markdown]
# ## 4. Padding waste by batching scheme (§23.5)
#
# `padding_waste(src, tgt, batches)` counts, over all batches, the cells that hold real tokens and the cells
# of the padded rectangles, on the source and the target side. Waste = `1 - real / padded`.
#
# Four schemes:
#
# 1. **random, fixed count:** random order, the same number of sentences in every batch (`fixed_size_batches`);
# 2. **sorted, fixed count:** sort by length, then the same fixed number per batch;
# 3. **random, bucketed sizes:** random order, but with exactly the batch sizes that scheme 4 produced
#    (the chapter's control: it separates "similar lengths together" from "different batch sizes");
# 4. **sorted + token budget:** `bucket_batches`, the paper's scheme.
#
# The fixed count is chosen as the chapter's script chooses it: budget divided by the mean pair width.
#
# *Say it aloud:* "Waste is one minus real cells over padded cells."
#
# *Predict first:* rank the four schemes from most waste to least.

# %%
MAX_TOKENS = 1024                                                       # <- edit me: cells per batch
per_batch = max(1, int(MAX_TOKENS / pair_lens.mean()))

bucketed = prep.bucket_batches(corpus_src, corpus_tgt, MAX_TOKENS, rng=np.random.default_rng(0))
random_fixed = prep.fixed_size_batches(corpus_src, corpus_tgt, per_batch, rng=np.random.default_rng(0))
by_length = np.argsort(pair_lens, kind="stable")
sorted_fixed = [by_length[i:i + per_batch].tolist() for i in range(0, N_PAIRS, per_batch)]
perm = np.random.default_rng(0).permutation(N_PAIRS)
random_bucket_sizes, start = [], 0
for b in bucketed:                                                      # same sizes as `bucketed`, random members
    random_bucket_sizes.append(perm[start:start + len(b)].tolist())
    start += len(b)

SCHEMES = [(f"1 random, {per_batch} per batch", random_fixed), (f"2 sorted, {per_batch} per batch", sorted_fixed),
           ("3 random, bucketed sizes", random_bucket_sizes), ("4 sorted + token budget", bucketed)]
print(f"budget {MAX_TOKENS} cells, mean pair width {pair_lens.mean():.1f} -> {per_batch} sentences per fixed batch")
print(f"{'scheme':30s} {'batches':>8s} {'real':>9s} {'padded':>9s} {'waste':>7s} {'largest batch (n x L)':>22s}")
wastes = []
for name, bs in SCHEMES:
    waste, real_cells, padded_cells = prep.padding_waste(corpus_src, corpus_tgt, bs)
    largest = max(len(b) * max(pair_lens[i] for i in b) for b in bs)
    wastes.append(waste)
    print(f"{name:30s} {len(bs):8d} {real_cells:9,d} {padded_cells:9,d} {waste:7.1%} {largest:22,d}")
print(f"cells filled, scheme 1 / scheme 4 = {prep.padding_waste(corpus_src, corpus_tgt, random_fixed)[2] / prep.padding_waste(corpus_src, corpus_tgt, bucketed)[2]:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].barh([n for n, _ in SCHEMES][::-1], [100 * w for w in wastes][::-1], color="tab:blue")
ax[0].set(xlabel="padding waste (% of cells)", title="waste by batching scheme")
ax[1].scatter([max(pair_lens[i] for i in b) for b in bucketed], [len(b) for b in bucketed], s=10)
ax[1].set(xlabel="longest pair in the batch (L)", ylabel="sentences in the batch (n)",
          title=f"bucketed batches: n x L stays under {MAX_TOKENS}")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.**
#
# - The real-token count is the same in every row: the schemes only differ in how much padding surrounds it.
# - Random order wastes the most, with either set of batch sizes (schemes 1 and 3). Sorting is what removes
#   the padding (schemes 2 and 4). So the saving comes from grouping similar lengths, not from the batch sizes.
# - Scheme 2 has little waste but its *largest batch* is far over the budget: a fixed count of the longest
#   sentences is a huge rectangle, and on a GPU that batch runs out of memory. Scheme 4 keeps every batch under
#   the budget. That is why the paper states its batch size in tokens.
# - The right-hand plot is the budget rule drawn: few long sentences per batch, many short ones.
#
# The chapter measures the same comparison on its real corpus (§23.5, "Padding waste, measured"); the
# percentages differ because the length distribution differs, the ranking is the same.

# %% [markdown]
# ## 5. The label-smoothed loss on a padded batch, and its floor (§23.6)
#
# The training script computes `label_smoothed_loss(logits, tgt_out, eps, PAD)`. Two facts about it matter
# when you read a training log:
#
# 1. **Padding is ignored.** Positions whose target is `PAD` do not count.
# 2. **The loss has a floor above zero.** The target puts `1 - eps` on the right token and spreads `eps`
#    over the other `V - 1`. The best any model can do is predict exactly that, and then the loss equals the
#    target's entropy `H = -(1-eps) ln(1-eps) - eps ln(eps/(V-1))`.
#
# We take the padded `tgt_out` from section 1 and build logits by hand for a "perfect" model: at every
# position its predicted distribution equals the smoothed target.
#
# *Say it aloud:* "The floor is the entropy of the smoothed target."
#
# *Predict first:* the plain negative log-likelihood (NLL) of that same perfect model is `-ln(1 - eps)`.
# Is that above or below the smoothed loss?

# %%
V_TOY, EPS = 8000, 0.1                                                  # <- edit me


def floor(V, eps):
    return -(1 - eps) * math.log(1 - eps) - eps * math.log(eps / (V - 1))


def perfect_logits(tgt_out, V, eps):
    """Log-probabilities that equal the smoothed target at every position."""
    probs = torch.full((*tgt_out.shape, V), eps / (V - 1))
    probs.scatter_(-1, tgt_out.unsqueeze(-1), 1 - eps)
    return probs.log()


logits = perfect_logits(tgt_out, V_TOY, EPS)
ls = float(label_smoothed_loss(logits, tgt_out, EPS, prep.PAD))
nll = float(F.cross_entropy(logits.view(-1, V_TOY), tgt_out.view(-1), ignore_index=prep.PAD))
n_real = int((tgt_out != prep.PAD).sum())
print(f"tgt_out has {tgt_out.numel()} positions, {n_real} real and {tgt_out.numel() - n_real} PAD")
print(f"V = {V_TOY}, eps = {EPS}: floor by the formula      = {floor(V_TOY, EPS):.3f} nats")
print(f"label_smoothed_loss of the perfect model      = {ls:.3f} nats")
print(f"plain NLL of the same model = -ln(1 - eps)    = {nll:.3f} nats  (formula: {-math.log(1 - EPS):.3f})")
print(f"gap smoothed loss - NLL                       = {ls - nll:.3f} nats")

garbage = logits.clone()
garbage[tgt_out == prep.PAD] = torch.randn(int((tgt_out == prep.PAD).sum()), V_TOY)     # scramble the PAD positions
print(f"after scrambling the logits at PAD positions  = {float(label_smoothed_loss(garbage, tgt_out, EPS, prep.PAD)):.3f} nats (unchanged)")

# %% [markdown]
# **What to notice.** The function's value for the perfect model equals the formula, and scrambling the
# predictions at padded positions changes nothing. The floor printed here for a vocabulary of 8,000 is the
# figure §23.6 quotes for the chapter's own run. The plain NLL of the same model is far lower. This is why the
# training script logs both: a smoothed loss that has stopped falling near its floor says nothing about
# whether the model is still improving; the NLL (and BLEU) do.

# %% [markdown]
# ## 6. Checkpoint averaging (§23.7)
#
# A *checkpoint* is a file with the model's weights at one moment of training. The paper averages the last
# few: for every weight, take the mean of that weight over the checkpoints.
#
# ### 6a. The arithmetic, on real `state_dict`s
#
# We build one tiny model with the pipeline's `build_model`, make `N_CKPT` copies whose weights are nudged by
# small random amounts (standing in for "a few hundred more training steps each"), save them the way the
# training script does, and call the pipeline's `average_checkpoints`.
#
# *Say it aloud:* "The averaged weight is the sum of that weight over the checkpoints, divided by how many there are."
#
# *Predict first:* the model ties three matrices together (source embedding, target embedding, output layer).
# After averaging and loading, are they still one and the same tensor?

# %%
N_CKPT, WOBBLE = 5, 0.05                                                # <- edit me
CFG = dict(src_vocab=40, tgt_vocab=40, d_model=16, n_layers=1, n_heads=2, d_ff=32, dropout=0.0, max_len=32)
torch.manual_seed(0)
center = tt.build_model(CFG)
paths = []
for i in range(N_CKPT):
    m = tt.build_model(CFG)
    m.load_state_dict(center.state_dict())
    for p in m.parameters():                                            # tied tensors are visited once
        p.add_(WOBBLE * torch.randn_like(p))
    path = SCRATCH / f"ckpt_{i}.pt"
    torch.save({"model": m.state_dict()}, path)
    paths.append(path)

avg = tt.average_checkpoints(paths)
KEY = "encoder.layers.0.ffn.w_1.weight"                                 # <- edit me: any key of the state_dict
values = [float(torch.load(p, weights_only=False)["model"][KEY][0, 0]) for p in paths]
print(f"{len(avg)} tensors averaged over {N_CKPT} checkpoints")
print(f"{KEY}[0, 0] in each checkpoint: {[round(v, 4) for v in values]}")
print(f"their mean by hand: {sum(values) / len(values):.4f}   average_checkpoints gives: {float(avg[KEY][0, 0]):.4f}")

model_avg = tt.build_model(CFG)
model_avg.load_state_dict(avg)
print("tied after loading the average: generator.weight is src_embed.lut.weight ->",
      model_avg.generator.weight is model_avg.src_embed.lut.weight)
print("the three tied keys hold equal values in the average:",
      torch.equal(avg["src_embed.lut.weight"], avg["generator.weight"])
      and torch.equal(avg["src_embed.lut.weight"], avg["tgt_embed.lut.weight"]))
dist_each = [float(sum((torch.load(p, weights_only=False)["model"][k].float() - center.state_dict()[k]).pow(2).sum()
                       for k in avg).sqrt()) for p in paths]
dist_avg = float(sum((avg[k] - center.state_dict()[k]).pow(2).sum() for k in avg).sqrt())
print(f"distance from the centre: each checkpoint {[round(x, 2) for x in dist_each]}; their average {dist_avg:.2f}")
print(f"ratio average / typical checkpoint = {dist_avg / np.mean(dist_each):.2f};  1 / sqrt({N_CKPT}) = {1 / math.sqrt(N_CKPT):.2f}")

# %% [markdown]
# **What to notice.** The function's result is the plain mean, weight by weight. The tied matrices stay
# tied. And the average lies much closer to the centre than any single checkpoint: independent wobbles
# cancel, and the distance shrinks by about `1 / sqrt(number of checkpoints)`.
#
# ### 6b. Why "closer to the centre" means "lower loss": a valley in two dimensions
#
# Late in training the weights wander around the bottom of a valley. We draw that with two weights and a
# bowl-shaped loss. The checkpoints are points scattered around the lowest point.
#
# *Predict first:* is the loss at the average lower than the loss at the *best* single checkpoint?

# %%
def bowl(w):
    """A bowl with its lowest point at (1, 2); steeper in the second direction."""
    return (w[..., 0] - 1.0) ** 2 + 4.0 * (w[..., 1] - 2.0) ** 2


N_POINTS, NOISE = 5, 0.6                                                # <- edit me
rng2 = np.random.default_rng(1)
ckpts = np.array([1.0, 2.0]) + NOISE * rng2.standard_normal((N_POINTS, 2))
mean_w = ckpts.mean(axis=0)
print("loss at each checkpoint:", [round(float(bowl(c)), 3) for c in ckpts])
print(f"best single checkpoint: {float(bowl(ckpts).min()):.3f}   mean of the losses: {float(bowl(ckpts).mean()):.3f}")
print(f"loss at the averaged weights: {float(bowl(mean_w)):.3f}")

g = np.stack(np.meshgrid(np.linspace(-0.5, 2.5, 80), np.linspace(0.8, 3.2, 80)), axis=-1)
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.contour(g[..., 0], g[..., 1], bowl(g), levels=12, cmap="Greys")
ax.scatter(ckpts[:, 0], ckpts[:, 1], label="checkpoints")
ax.scatter(*mean_w, marker="*", s=220, color="tab:red", label="their average")
ax.scatter(1, 2, marker="x", color="black", label="lowest point")
ax.set(xlabel="weight 1", ylabel="weight 2", title="averaging checkpoints scattered around a valley floor")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# **What to notice.** The average sits nearer the lowest point than the checkpoints do, and its loss is
# below the mean of their losses. For a bowl this is guaranteed (the loss at the mean is never above the mean
# of the losses). Whether it also beats the *best* single checkpoint depends on the draw; the printed numbers
# say what happened here. "Try it 3" shows the case where averaging hurts.

# %% [markdown]
# ## 7. BLEU on a handful of sentences (§23.9)
#
# BLEU compares the system's output (the *hypothesis*) with a human translation (the *reference*). It counts
# how many word sequences of length 1, 2, 3 and 4 (*n-grams*) of the hypothesis also occur in the reference,
# takes the geometric mean of those four precisions, and multiplies by a *brevity penalty* that punishes
# output shorter than the reference. The pipeline's `corpus_bleu` calls `sacrebleu` for this.
#
# *Say it aloud:* "BLEU is the brevity penalty times the geometric mean of the one- to four-gram precisions."
#
# *Predict first:* the second hypothesis below differs from its reference in one word. Does that cost one
# n-gram, or more?

# %%
REFS = ["Ein Mann fährt mit dem Fahrrad durch die Stadt .",             # <- edit me: reference translations
        "Zwei Kinder spielen im Park mit einem Ball .",
        "Eine Frau liest ein Buch auf einer Bank .",
        "Der Hund rennt schnell über die grüne Wiese ."]
HYPS = ["Ein Mann fährt mit dem Fahrrad durch die Stadt .",             # <- edit me: system outputs
        "Zwei Kinder spielen im Garten mit einem Ball .",
        "Eine Frau liest ein Buch .",
        "Ein Hund läuft über die Wiese ."]

print(f"identical hypotheses and references: BLEU = {tt.corpus_bleu(REFS, REFS):.1f}")
print(f"corpus BLEU of HYPS against REFS   : {tt.corpus_bleu(HYPS, REFS):.2f}")
res = sacrebleu.corpus_bleu(HYPS, [REFS])
print(f"  matched / total n-grams, n = 1..4: {list(zip(res.counts, res.totals))}")
print(f"  precisions (%): {[round(p, 1) for p in res.precisions]}")
print(f"  hypothesis length {res.sys_len}, reference length {res.ref_len} -> brevity penalty {res.bp:.3f}")
by_hand = res.bp * math.exp(sum(math.log(p / 100) for p in res.precisions) / 4) * 100
print(f"  by hand: bp * geometric mean of the precisions = {by_hand:.2f}")

# %% [markdown]
# **What to notice.** Identical text scores 100: the sanity check to run on any metric first. The precisions
# fall as `n` grows, because one wrong word breaks every n-gram that contains it. The hypotheses are shorter
# in total than the references, so the brevity penalty is below 1. The by-hand product reproduces the score.
#
# ### Corpus score, not the mean of sentence scores
#
# *Predict first:* will the mean of the four sentence scores equal the corpus score?

# %%
sent = [sacrebleu.sentence_bleu(hyp, [ref]).score for hyp, ref in zip(HYPS, REFS)]
for hyp, s in zip(HYPS, sent):
    print(f"{s:6.1f}  {hyp}")
print(f"mean of the sentence scores: {np.mean(sent):.2f}   corpus score: {tt.corpus_bleu(HYPS, REFS):.2f}")

# %% [markdown]
# **What to notice.** The two numbers differ. The corpus score pools the n-gram counts of all sentences
# before it divides; sentence scores swing wildly on short sentences. Report the corpus score.
#
# ### The tokenization trap
#
# The model works on subword pieces. If you score the *pieces* instead of the detokenized text, you get a
# different number for the same translations. We imitate subword splitting with a tiny rule (cut every word
# longer than `PIECE` letters into chunks) so that no tokenizer model is needed.
#
# *Predict first:* same hypotheses, same references, different tokenization. Same BLEU?

# %%
PIECE = 4                                                               # <- edit me: longest piece, in letters


def to_pieces(sentence):
    """A stand-in for subword tokenization: '▁' marks the start of a word, long words are cut up."""
    out = []
    for word in sentence.split():
        chunks = [word[i:i + PIECE] for i in range(0, len(word), PIECE)]
        out += ["▁" + chunks[0]] + chunks[1:]
    return " ".join(out)


print("text  :", HYPS[1])
print("pieces:", to_pieces(HYPS[1]))
detok = sacrebleu.corpus_bleu(HYPS, [REFS]).score
pieces = sacrebleu.corpus_bleu([to_pieces(x) for x in HYPS], [[to_pieces(x) for x in REFS]],
                               tokenize="none", force=True).score
print(f"BLEU (sacrebleu, 13a, detokenized text) = {detok:.2f}")
print(f"BLEU on pieces (tokenize='none')        = {pieces:.2f}  <- not comparable")

# %% [markdown]
# **What to notice.** Two different numbers for the same four translations. Neither is "wrong"; they are
# different metrics. Only the first one can be compared with published results. The chapter shows the same
# gap on its real test set with real SentencePiece pieces.

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** Change the token budget. Predict how the waste of scheme 4 (sorted + budget) and the number
# of batches change when the budget goes from 256 to 4096.

# %%
print(f"{'budget':>7s} {'batches':>8s} {'waste':>7s} {'mean sentences per batch':>25s}")
for budget in (256, 512, 1024, 2048, 4096):
    bs = prep.bucket_batches(corpus_src, corpus_tgt, budget, rng=np.random.default_rng(0))
    w, _, _ = prep.padding_waste(corpus_src, corpus_tgt, bs)
    print(f"{budget:7d} {len(bs):8d} {w:7.1%} {N_PAIRS / len(bs):25.1f}")

# %% [markdown]
# *Answer.* A larger budget means fewer, larger batches, and each batch spans a wider range of lengths, so
# the waste creeps up. It stays far below the random schemes. The remaining waste comes from two sources:
# lengths inside a batch are similar but not equal, and the source and target of one pair differ in length.
#
# **Try it 2.** Make the corpus *less* varied: lower `SPREAD` from 0.5 to 0.1. Predict what happens to the
# waste of random batching.

# %%
for spread in (0.1, 0.5, 0.9):
    r = np.random.default_rng(0)
    sl = np.clip(np.round(r.lognormal(math.log(MEDIAN_LEN), spread, N_PAIRS)), 2, MAX_LEN).astype(int)
    tl = np.clip(np.round(sl * r.normal(1.05, 0.15, N_PAIRS)), 2, MAX_LEN).astype(int)
    s_, t_ = [[7] * int(n) for n in sl], [[7] * int(n) for n in tl]
    mean_width = np.mean([prep.pair_len(a, b) for a, b in zip(s_, t_)])
    w_rand = prep.padding_waste(s_, t_, prep.fixed_size_batches(s_, t_, max(1, int(MAX_TOKENS / mean_width)),
                                                               rng=np.random.default_rng(0)))[0]
    w_buck = prep.padding_waste(s_, t_, prep.bucket_batches(s_, t_, MAX_TOKENS, rng=np.random.default_rng(0)))[0]
    print(f"spread {spread}: longest pair {max(sl.max(), tl.max() + 1):3d}; random waste {w_rand:.1%}; bucketed waste {w_buck:.1%}")

# %% [markdown]
# *Answer.* The more the lengths vary, the more random batching wastes; bucketing is much less sensitive.
# This is the chapter's remark that the gap is larger on WMT14 (very mixed lengths) than on short captions.
#
# **Try it 3.** When does averaging hurt? In section 6b the checkpoints were scattered *around* the lowest
# point. Now take checkpoints from a model that is still travelling *towards* it: points on a straight path
# that ends near the lowest point. Predict: is the average better or worse than the last checkpoint?

# %%
start_w, end_w = np.array([-0.4, 3.1]), np.array([0.95, 2.05])           # <- edit me: where training began and ended
path_ckpts = np.array([start_w + f * (end_w - start_w) for f in np.linspace(0.2, 1.0, 5)])
print("loss at each checkpoint along the path:", [round(float(bowl(c)), 3) for c in path_ckpts])
print(f"loss at the last checkpoint: {float(bowl(path_ckpts[-1])):.3f}")
print(f"loss at the average        : {float(bowl(path_ckpts.mean(axis=0))):.3f}")

# %% [markdown]
# *Answer.* Worse. The average of points along a path is the middle of the path, which is an *earlier*
# model. Averaging helps only when the checkpoints are samples around the same place. The chapter reports
# both cases from real runs: a gain in the long run, a loss in the one-minute `--quick` run whose checkpoints
# span a model that is still moving.
#
# **Try it 4.** BLEU and word order. Take a perfect hypothesis and swap two neighbouring words. Predict which
# n-gram precisions fall, and whether the 1-gram precision changes.

# %%
ref = REFS[0]
words = ref.split()
words[2], words[3] = words[3], words[2]                                 # <- edit me: which two words to swap
swapped = " ".join(words)
r = sacrebleu.sentence_bleu(swapped, [ref])
print("reference :", ref)
print("hypothesis:", swapped)
print(f"precisions n = 1..4 (%): {[round(p, 1) for p in r.precisions]}   BLEU = {r.score:.1f}")

# %% [markdown]
# *Answer.* Every word is still present, so the 1-gram precision stays at 100. The longer n-grams that cross
# the swap are broken, and the more so the longer they are. BLEU sees word order only through n-grams of
# length two and more.

# %%
shutil.rmtree(SCRATCH)
print("scratch folder removed:", not SCRATCH.exists())
print(f"total notebook run time: {time.time() - T_START:.1f} s")
