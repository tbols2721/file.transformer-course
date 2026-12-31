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
# # Notebook 00t-10: The whole Transformer by hand
#
# Companion to [The Transformer, line by line 10: the whole model by hand](../tutorial/00_transformer_line_by_line_10_whole_model_by_hand.md).
# Everything is imported from `code/transformer_lbl/part10.py` and `code/transformer.py`; nothing is copied.
#
# **What you can tinker with**
# - the seed of the tiny model and the three token lists (source, decoder input, target)
# - which ledger entries to print, and which head / position the worked arithmetic follows
# - the weight that is nudged, the size of the nudge `h`, and the learning rate of the Adam step
# - the configuration numbers in the parameter and multiplication formulas
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.

# %% [markdown]
# ## 1. The model, the batch and the ledger
#
# The next cell builds the section's tiny model and runs the forward pass twice: once in pure Python
# (`by_hand_forward`, lists and `math` only) and once in the real PyTorch model with hooks (`capture_real`).
# Pass one sentence with integer ids from 0 to 7. Source and decoder input must each have 1 to 16 tokens.
# The targets must match the decoder input length, with at least one nonpadding target.
#
# **Say it aloud:** "led is the by-hand forward of the model on source, target-in and target-out."
#
# **Predict first:** the source has 4 tokens and the decoder input 3. How many rows and columns will the encoder's
# score table have per head? And the cross-attention score table?

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, "../code/transformer_lbl")

import math
import torch
import common
import part10

SEED = 0                      # <- edit me
SRC = [3, 5, 4, 0]            # <- edit me (ids 0..7; 0 is padding)
TGT_IN = [1, 6, 7]            # <- edit me (starts with 1, the beginning mark)
TGT_OUT = [6, 7, 2]           # <- edit me (TGT_IN shifted left, ends with 2)

model = common.tiny_model(SEED)
src, tgt_in, tgt_out = torch.tensor([SRC]), torch.tensor([TGT_IN]), torch.tensor([TGT_OUT])
led = part10.by_hand_forward(model, src, tgt_in, tgt_out)
real = part10.capture_real(model, src, tgt_in, tgt_out)

print(f"{len(led.entries)} ledger entries; by-hand loss {led['loss']:.6f}; real loss {float(real['loss']):.6f}")
for name in ("enc.self.scores", "dec.self.scores", "dec.cross.scores", "logits"):
    e = led.index[name]
    print(f"{name:<18} lines {part10.lines_text(e['lines']):<6} shape {e['shape']}")

# %% [markdown]
# **What to notice.** The shapes read (heads, query positions, key positions). The cross-attention table has one
# row per decoder position and one column per source position. The two losses agree to the printed digits.

# %% [markdown]
# ## 2. Does every entry match the real model?
#
# **Say it aloud:** "For every ledger entry, the largest absolute difference between by hand and real."
#
# **Predict first:** the by-hand code uses 64-bit numbers, the model 32-bit. Which power of ten will the worst
# difference be?

# %%
rows = part10.compare(led, real)
worst_name, worst = max(rows, key=lambda r: r[1])
exact = [n for n, d in rows if d == 0.0]
print(f"entries compared: {len(rows)}")
print(f"worst difference: {worst:.1e} at {worst_name}")
print(f"below the 1e-6 diagnostic threshold: {worst < 1e-6}")
print("entries with difference exactly 0:", ", ".join(exact))
print(f"one rounding unit of a 32-bit number near 1: {torch.finfo(torch.float32).eps:.1e}")

# %% [markdown]
# **What to notice.** The worst difference is a few 32-bit rounding units. The entries that agree exactly involve
# no rounding: masks, and table rows before and after the multiplication by the square root of d_model.
# A result above 1e-6 calls for investigation; it does not by itself prove an implementation error.
# The saved-ledger gate instead compares with a 64-bit reference using matching position constants.

# %% [markdown]
# ## 3. Read any stage of the ledger
#
# **Say it aloud:** "Show the entries named in the list."
#
# **Predict first:** in `enc.self.scores_masked`, which column will hold the fill value -3.4e38?

# %%
SHOW = ["src_mask", "enc.self.scores", "enc.self.scores_masked", "enc.self.attn"]   # <- edit me (see led.names())
print(part10.show_entries(led, SHOW))

# %% [markdown]
# **What to notice.** The fill value sits in every column whose source token is padding, and the attention weight
# in that column is exactly 0. Every row of weights adds to 1.

# %% [markdown]
# ## 4. One score, one softmax row, one weighted sum, by hand
#
# The `worked_*` functions print every multiplication and addition and assert that the result equals the ledger.
#
# **Say it aloud:** "The score is q dot k, divided by the square root of d-k."
#
# **Predict first:** look at the weights printed in section 3 for head 0, query 0. Which key has the largest score?

# %%
TAG, HEAD, QUERY = "enc.self", 0, 0     # <- edit me: TAG in enc.self / dec.self / dec.cross
print(part10.worked_scores(led, tag=TAG, h=HEAD, i=QUERY))
print()
print(part10.worked_softmax(led, tag=TAG, h=HEAD, i=QUERY))
print()
print(part10.worked_weighted_sum(led, tag=TAG, h=HEAD, i=QUERY))

# %% [markdown]
# **What to notice.** Each printed line is one calculator step. The softmax subtracts the largest score first, so
# the largest exponent is e^0 = 1. The weighted sum is an average of the value column, weighted by the softmax.

# %% [markdown]
# ## 5. The same arithmetic with your own three lines of Python
#
# **Say it aloud:** "Scores: for each key, q dot k over root d-k. Weights: softmax of the scores."
#
# **Predict first:** if you delete the mask step below, will the weight on the last key be zero?

# %%
q = led[f"{TAG}.q"][HEAD][QUERY]
keys = led[f"{TAG}.k"][HEAD]
keep = [True] * len(keys) if TAG == "dec.self" else led["src_mask"]
if TAG == "dec.self":
    keep = led["tgt_mask"][QUERY]

scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(len(q)) for k in keys]
masked = [s if ok else part10.F32_MIN for s, ok in zip(scores, keep)]
weights = part10.softmax(masked)
print("scores :", [round(s, 6) for s in scores])
print("weights:", [round(w, 6) for w in weights])
print("ledger :", [round(w, 6) for w in led[f"{TAG}.attn"][HEAD][QUERY]])
print("equal to the ledger:", all(abs(a - b) < 1e-12 for a, b in zip(weights, led[f"{TAG}.attn"][HEAD][QUERY])))

# %% [markdown]
# **What to notice.** Three lines reproduce a row of attention weights. Nothing else happens inside attention
# before the values are averaged.

# %% [markdown]
# ## 6. The loss, by hand
#
# **Say it aloud:** "Log-p is the logit minus the log of the sum of exponentials. The loss is minus the sum of the
# smoothed target times log-p."
#
# **Predict first:** a model that knows nothing gives each of the 8 tokens the same probability. What loss does it
# get? (The cell prints the answer after the worked example.)

# %%
POSITION = 0      # <- edit me
print(part10.worked_loss(led, t=POSITION) if (SEED, SRC, TGT_IN, TGT_OUT) == (0, [3, 5, 4, 0], [1, 6, 7], [6, 7, 2])
      else part10.show_entries(led, ["loss.logp", "loss.per_position", "loss"]))
print(f"\nuniform guess over 8 tokens: loss = ln 8 = {math.log(8):.6f}")
floor = -(0.9 * math.log(0.9) + 7 * (0.1 / 7) * math.log(0.1 / 7))
print(f"smallest possible smoothed loss (entropy of the target): {floor:.6f}")

# %% [markdown]
# **What to notice.** The untrained model's loss is close to the uniform-guess loss. Label smoothing puts a floor
# under the loss: it can never reach 0. (The step-by-step printout appears for the lesson's own case; for your own
# tokens the cell prints the ledger entries instead.)

# %% [markdown]
# ## 7. Backwards for one weight: nudge it and watch the ledger
#
# **Say it aloud:** "The gradient is L of w plus h, minus L of w minus h, over two h."
#
# **Predict first:** the weight lies in the output projection of the decoder's cross-attention. Which is the first
# ledger entry that changes when it is nudged?

# %%
CHOSEN = ("decoder.layers.0.cross_attn.w_o.weight", 0, 1)   # <- edit me (name, row, column)
H = 1e-5                                                    # <- edit me

W = part10.read_weights(model)
def loss_at(delta):
    return part10.by_hand_forward(model, src, tgt_in, tgt_out, weights=part10.nudged_weights(W, delta, CHOSEN))

up, down = loss_at(+H), loss_at(-H)
first_changed = next(e0["name"] for e0, e1 in zip(led.entries, up.entries) if e0["values"] != e1["values"])
fd = (up["loss"] - down["loss"]) / (2 * H)

m64 = __import__("copy").deepcopy(model).double()
from transformer import label_smoothed_loss, noam_lr
loss64 = label_smoothed_loss(m64(src, tgt_in), tgt_out, eps=0.1, pad_idx=0)
loss64.backward()
g = dict(m64.named_parameters())[CHOSEN[0]].grad[CHOSEN[1], CHOSEN[2]].item()

print("first entry that changes:", first_changed)
print(f"loss(w+h) = {up['loss']:.12f}   loss(w-h) = {down['loss']:.12f}")
print(f"central difference : {fd:+.9f}")
print(f"autograd (float64) : {g:+.9f}")
print(f"|difference|       : {abs(fd - g):.1e}")

# %% [markdown]
# **What to notice.** Entries computed before the weight is used cannot change. The measured slope agrees with
# the gradient from `loss.backward()` within the printed error. `.double()` preserves the original rounded
# position buffer; the by-hand code recomputes it. This accounts for part of the difference.
# The central-difference error argument requires a smooth interval: check that no affected ReLU input crosses
# zero between the two nudges. Floating-point rounding eventually limits smaller nudges too.

# %% [markdown]
# ## 8. One Adam step for that weight
#
# **Say it aloud:** "m is one minus beta-1 times g; v is one minus beta-2 times g squared; divide each by its
# correction; step by the learning rate times m-hat over root v-hat."
#
# **Predict first:** if the gradient were ten times larger, how would the first step change?

# %%
LR = noam_lr(1, d_model=model.cfg.d_model, warmup=4000)    # <- edit me (the schedule's rate at step 1)
w = W[CHOSEN[0]][CHOSEN[1]][CHOSEN[2]]
step = part10.adam_first_step(w, g, LR)
bigger = part10.adam_first_step(w, 10 * g, LR)
for k, v in step.items():
    print(f"{k:<6} {v:+.12e}")
print(f"learning rate {LR:.6e};  step / learning rate = {step['step'] / LR:+.9f}")
print(f"with a 10x larger gradient the step is {bigger['step']:+.6e}")

opt = torch.optim.Adam(m64.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
opt.step()
after = dict(m64.named_parameters())[CHOSEN[0]][CHOSEN[1], CHOSEN[2]].item()
print(f"torch.optim.Adam gives w = {after:+.12f};  by hand {step['w_new']:+.12f};  |difference| {abs(after - step['w_new']):.1e}")

# %% [markdown]
# **What to notice.** On the first step, step / learning-rate = g / (abs(g) + epsilon). It is close to +1 or -1
# only when the gradient magnitude is much larger than epsilon. A zero gradient gives a zero first step.
# Later steps use running moments and can disagree with the direction suggested by the current gradient.

# %% [markdown]
# ## 9. Scale up: only the configuration numbers change
#
# **Say it aloud:** "An attention block has four linear layers from D to D: four times D squared plus D."
#
# **Predict first:** which single term has the most multiplications in the base model for a short sentence?

# %%
from transformer import Transformer, TransformerConfig, count_parameters

V, D, DFF, N = 37000, 512, 2048, 6        # <- edit me (the paper's base model)
S_LEN, T_LEN = 30, 30                     # <- edit me (sentence lengths)

total, parts = part10.parameter_formula(V, D, DFF, N)
for k, v in parts.items():
    print(f"{k:<26} {v:>14,}")
print(f"{'total parameters':<26} {total:>14,}")
if (V, D, DFF, N) == (37000, 512, 2048, 6):
    print("PyTorch's count for the base model:", f"{count_parameters(Transformer(TransformerConfig())):,}")
tiny_total, _ = part10.parameter_formula(8, 4, 8, 1)
print("tiny model, formula:", tiny_total, " PyTorch:", count_parameters(common.tiny_model(0)))

mult, mparts = part10.multiply_formula(V, D, DFF, N, S_LEN, T_LEN)
print()
for k, v in mparts.items():
    print(f"{k:<26} {v:>16,}")
print(f"{'total multiplications':<26} {mult:>16,}")
print("tiny model: formula", part10.multiply_formula(8, 4, 8, 1, 4, 3)[0], " counted while running:", part10.counted_multiplies())

# %% [markdown]
# **What to notice.** The formulas reproduce PyTorch's parameter count for both models, and for the tiny model
# the multiplication formula equals a count taken while the by-hand code ran.

# %% [markdown]
# ## Try it
#
# 1. **Remove the padding.** Predict what happens to column 3 of the encoder's attention weights if the last
#    source token is a real token. The next cell runs it.
# 2. **A different weight.** Predict the gradient of a weight in the *encoder's* query projection: will the first
#    changed entry be earlier or later than before?
# 3. **A wider nudge.** Predict how the error of the one-sided estimate (L(w+h) - L(w)) / h changes when h grows
#    ten times.
# 4. **Twice the width.** Predict the factor by which one attention block's parameter count grows when D doubles.

# %%
# Worked answer 1: no padding in the source
led2 = part10.by_hand_forward(model, torch.tensor([[3, 5, 4, 6]]), tgt_in, tgt_out)
print("src_mask:", led2["src_mask"])
print("column 3 of the encoder weights, head 0:", [round(row[3], 6) for row in led2["enc.self.attn"][0]])
print("rows still add to 1:", [round(sum(row), 6) for row in led2["enc.self.attn"][0]])

# %%
# Worked answer 2: a weight in the encoder's query projection
other = ("encoder.layers.0.self_attn.w_q.weight", 0, 0)
up2 = part10.by_hand_forward(model, src, tgt_in, tgt_out, weights=part10.nudged_weights(W, +1e-5, other))
down2 = part10.by_hand_forward(model, src, tgt_in, tgt_out, weights=part10.nudged_weights(W, -1e-5, other))
names = led.names()
first2 = next(e0["name"] for e0, e1 in zip(led.entries, up2.entries) if e0["values"] != e1["values"])
g2 = dict(m64.named_parameters())[other[0]].grad[other[1], other[2]].item()
print(f"first changed entry: {first2} (number {names.index(first2) + 1}; before it was number {names.index(first_changed) + 1})")
print(f"central difference {(up2['loss'] - down2['loss']) / 2e-5:+.9f}   autograd {g2:+.9f}")

# %%
# Worked answer 3: one-sided error grows in proportion to h
for h in (1e-4, 1e-3, 1e-2):
    one_sided = (loss_at(h)["loss"] - led["loss"]) / h
    print(f"h = {h:<6}  one-sided estimate {one_sided:+.9f}   error {abs(one_sided - g):.2e}")

# %%
# Worked answer 4: an attention block is 4 (D^2 + D)
for d in (4, 8, 512, 1024):
    block = part10.parameter_formula(8, d, 8, 1)[1]["one attention block"]
    print(f"D = {d:<5} one attention block = {block:>10,}")
a, b = (part10.parameter_formula(8, d, 8, 1)[1]["one attention block"] for d in (512, 1024))
print(f"doubling D from 512 to 1024 multiplies it by {b / a:.4f}")
