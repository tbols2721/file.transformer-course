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
# # Notebook 37: LoRA on one linear layer, from first principles
#
# Companion to [Chapter 37: Capstone: your training runs](../tutorial/37_capstone_training_runs.md), Run C (§37.12–37.13).
# The capstone adapts a real pretrained model (Qwen2.5-0.5B) with the helper `code/capstone/lora.py`. That run belongs
# to you, on the Spark. This notebook takes the **same class** from that file, `LoRALinear`, and the same `attach`
# function, and studies them on layers small enough to print.
#
# The notebook imports `lora.py`; it never calls its `main()`, so it loads no pretrained model, needs no network and
# writes no file.
#
# What you will check with numbers:
#
# 1. what a LoRA layer computes: `frozen W(x) + learned B(A(x))`;
# 2. the **parameter count** `r·(d_in + d_out)` against `d_in·d_out`;
# 3. why `B` starts at zero, and which factor receives the first gradient;
# 4. the **rank** of the update `B·A`;
# 5. **merge**: the merged plain layer gives the same output as the adapted layer;
# 6. a short **adaptation run** on a toy task, for several ranks, and then on a tiny attention block through `attach`.
#
# **Device.** `nbhelpers.device()` picks the GPU on the Spark and the CPU here. The tensors are tiny, so the result is
# the same on both; on a GPU the adaptation runs take more steps (`nbhelpers.scaled`). The first cell prints the path.
#
# **What you can tinker with**
# - the layer size `d_in`, `d_out` and the rank `r`
# - the size used in the parameter-count table
# - the true rank of the change the toy task needs, and the list of adapter ranks that try to learn it
# - the learning rate and step count of the adaptation runs
#
# **Run time:** about 10 seconds on 4 CPU threads.

# %% [markdown]
# ## 0. Setup
#
# The cell imports `LoRALinear`, `attach` and `rows` from `code/capstone/lora.py`, and picks the device.
#
# **Say it aloud:** "LoRA: low-rank adaptation. Keep the big weight frozen; learn a small product of two matrices."
#
# **Predict first:** does importing `lora.py` download or load a model? (Look for what runs at import time: only
# `import` lines, a constant and definitions.)

# %%
import re
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "../code/capstone")

import matplotlib.pyplot as plt
import torch
from torch import nn

from lora import LoRALinear, attach, rows
from nbhelpers import CODE, device, scaled

# %matplotlib inline
torch.set_num_threads(4)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)
DEV = device()
CHAPTER = CODE.parent / "tutorial" / "37_capstone_training_runs.md"
print("PATH THAT RUNS:", DEV, "(tiny tensors: same numbers up to rounding on CPU and GPU)")
print("LoRALinear comes from:", sys.modules["lora"].__file__)

# %% [markdown]
# ## 1. A linear layer, and the LoRA wrapper around it
#
# A linear layer computes `y = x Wᵀ + b`. `W` has shape `(d_out, d_in)`: one row per output, one column per input.
#
# `LoRALinear(base, rank=r)` wraps an existing layer `base` and does three things (read its `__init__`):
#
# 1. `base.requires_grad_(False)`: the original `W` and `b` are **frozen**; no gradient will change them.
# 2. It creates `A` with shape `(r, d_in)`, filled with small random numbers.
# 3. It creates `B` with shape `(d_out, r)`, filled with **zeros**.
#
# The cell builds the same layer as the chapter's proof `python code/capstone/proofs.py lora` (16 inputs, 12 outputs,
# rank 8, seed 0), prints the three counts, and compares them with the chapter's recorded output.
#
# **Say it aloud:** "W is d-out by d-in. A is r by d-in. B is d-out by r."
#
# **Predict first:** how many numbers are in `W` and `b` together? In `A` and `B` together?

# %%
d_in, d_out, r = 16, 12, 8                     # <- edit me (the chapter's proof uses 16, 12, 8)

torch.manual_seed(0)
layer = LoRALinear(nn.Linear(d_in, d_out).to(DEV), rank=r)
x = torch.randn(2, d_in, device=DEV)

print("W:", tuple(layer.base.weight.shape), " b:", tuple(layer.base.bias.shape),
      " A:", tuple(layer.A.shape), " B:", tuple(layer.B.shape))
base_params = sum(p.numel() for p in layer.base.parameters())
adapter_params = layer.A.numel() + layer.B.numel()
identical = torch.equal(layer(x), layer.base(x))
ours = f"base parameters: {base_params}\nadapter parameters: {adapter_params}\ninitial outputs identical: {identical}"
print(ours)
print("trainable:", [n for n, p in layer.named_parameters() if p.requires_grad],
      "| frozen:", [n for n, p in layer.named_parameters() if not p.requires_grad])

recorded = next(b for b in re.findall(r"```[a-z]*\n(.*?)```", CHAPTER.read_text(encoding="utf-8"), flags=re.S)
                if b.startswith("base parameters:")).strip()
print("\nrecorded in the chapter:\n" + recorded)
print("same as this notebook:", recorded == ours, "(expected True only for the chapter's sizes 16, 12, 8)")

# %% [markdown]
# **What to notice.** For this toy size the adapter has **more** numbers than the layer it adapts. LoRA saves
# parameters only when the rank is small compared with the layer's sides; section 3 computes where the saving starts.
# The outputs are identical before any training; section 4 shows why.

# %% [markdown]
# ## 2. The forward pass, one matrix at a time
#
# `LoRALinear.forward` is two lines:
#
# ```python
# delta = (x.float() @ self.A.T) @ self.B.T
# return self.base(x) + (delta * self.scale).to(x.dtype)
# ```
#
# Follow one input row `x` of length `d_in`:
#
# 1. `x @ A.T` squeezes it to `r` numbers;
# 2. `… @ B.T` expands those to `d_out` numbers: the **correction**;
# 3. the frozen layer's own output is added.
#
# By associativity, `(x Aᵀ) Bᵀ = x (B A)ᵀ`. So the adapted layer behaves exactly like a plain linear layer whose weight
# is `W + scale · B A`. The cell gives `B` non-zero values (as if training had happened) and checks both forms.
#
# **Say it aloud:** "x times A-transpose times B-transpose equals x times, B A, transpose."
#
# **Predict first:** what is the shape of the product `B @ A`?

# %%
torch.manual_seed(1)
with torch.no_grad():
    layer.B.copy_(0.1 * torch.randn_like(layer.B))       # pretend some training happened

x1 = x[:1]                                               # one row: shape (1, d_in)
step1 = x1 @ layer.A.T
step2 = step1 @ layer.B.T
print("x            :", tuple(x1.shape))
print("x @ A.T      :", tuple(step1.shape), " <- squeezed to r numbers")
print("... @ B.T    :", tuple(step2.shape), " <- expanded to d_out numbers: the correction")
BA = layer.B @ layer.A
print("B @ A        :", tuple(BA.shape), " <- same shape as W")

two_step = layer(x)
one_matrix = x @ (layer.base.weight + layer.scale * BA).T + layer.base.bias
print("\nscale (alpha / r) =", layer.scale)
print("largest difference between the two forms:", (two_step - one_matrix).abs().max().item())

# %% [markdown]
# **What to notice.** `B @ A` has the shape of `W`, but the layer never builds it during training: it stores and
# multiplies only the two thin matrices. The difference between the two forms is floating-point rounding.

# %% [markdown]
# ## 3. Parameter count: when does LoRA save anything?
#
# - Full matrix: `d_in × d_out` numbers.
# - Adapter: `A` has `r × d_in`, `B` has `d_out × r`, together `r × (d_in + d_out)`.
#
# The adapter is smaller when `r × (d_in + d_out) < d_in × d_out`, that is when
# `r < d_in × d_out / (d_in + d_out)`. For a square layer of side `d` this is `r < d / 2`.
#
# The cell prints the table for one layer size and several ranks.
#
# **Say it aloud:** "Adapter parameters equal r times, d-in plus d-out."
#
# **Predict first:** a square layer with side 1024 and rank 8. What fraction of the full matrix is the adapter:
# about 10 %, 1.6 % or 0.1 %?

# %%
side_in, side_out = 1024, 1024                 # <- edit me: one projection matrix of a model
ranks = [1, 2, 4, 8, 16, 64, 256, 512]         # <- edit me

full = side_in * side_out
print(f"full matrix: {side_in} x {side_out} = {full:,} parameters")
print(f"break-even rank = {side_in} * {side_out} / ({side_in} + {side_out}) = {full / (side_in + side_out):.0f}")
fractions = []
for rk in ranks:
    n = rk * (side_in + side_out)
    fractions.append(n / full)
    print(f"  rank {rk:4d}: {rk} * ({side_in} + {side_out}) = {n:9,} parameters = {100 * n / full:7.3f} % of the full matrix")

toy_break_even = d_in * d_out / (d_in + d_out)
print(f"\nthe toy layer of section 1: break-even rank = {d_in} * {d_out} / {d_in + d_out} = {toy_break_even:.2f}; "
      f"its rank {r} is {'above' if r > toy_break_even else 'below'} that, so its adapter is "
      f"{'larger' if adapter_params > d_in * d_out else 'smaller'} than W ({adapter_params} vs {d_in * d_out})")

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.plot(ranks, [100 * f for f in fractions], marker="o", color="#4878a8")
ax.axhline(100, linestyle="--", color="gray")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set(xlabel="rank r", ylabel="adapter size, % of the full matrix",
       title=f"{side_in} x {side_out} layer: the adapter grows linearly with r")
ax.title.set_fontsize(9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The adapter's size is linear in the rank and in the layer's sides; the full matrix is quadratic
# in the sides. The bigger the model, the smaller the fraction at a fixed rank. `lora.py train` prints this fraction
# for the whole model as `trainable=… total_with_adapters=… fraction=…`.

# %% [markdown]
# ## 4. Why `B` starts at zero, and who gets the first gradient
#
# With `B = 0` the correction `x Aᵀ Bᵀ` is zero for every input. The adapted model starts as an exact copy of the
# pretrained model; training begins from the pretrained behaviour, not from noise.
#
# What about gradients at the start? The correction is a product. The gradient with respect to `A` passes **through
# `B`**, and `B` is zero, so `A` receives a zero gradient on the first step. The gradient with respect to `B` passes
# through `A`, which is random, so `B` does receive a gradient.
#
# The cell builds a fresh layer, computes one loss and prints the gradient norms.
#
# **Say it aloud:** "The gradient into A is multiplied by B, and B is zero; the gradient into B is multiplied by A."
#
# **Predict first:** which three gradients are `None` or zero: `W`, `A`, `B`?

# %%
torch.manual_seed(0)
fresh = LoRALinear(nn.Linear(d_in, d_out).to(DEV), rank=r)
xb = torch.randn(32, d_in, device=DEV)
target = torch.randn(32, d_out, device=DEV)

loss = ((fresh(xb) - target) ** 2).mean()
loss.backward()
print("B is all zeros at the start:", bool((fresh.B == 0).all()))
print("gradient of the frozen W   :", fresh.base.weight.grad)
print(f"gradient norm of A         : {fresh.A.grad.norm().item():.6f}")
print(f"gradient norm of B         : {fresh.B.grad.norm().item():.6f}")

opt = torch.optim.SGD([fresh.A, fresh.B], lr=0.1)
opt.step(); opt.zero_grad()
((fresh(xb) - target) ** 2).mean().backward()
print(f"after ONE update: gradient norm of A = {fresh.A.grad.norm().item():.6f} (B is no longer zero, so A can learn)")

# %% [markdown]
# **What to notice.** The frozen weight has no gradient at all (`None`): autograd does not even compute it, which
# saves memory and time. On the first step only `B` moves. From the second step both factors learn. That is the
# chapter's sentence "The first gradients change B; after it is nonzero, both factors can learn."

# %% [markdown]
# ## 5. The rank of the update
#
# The **rank** of a matrix is the number of independent directions it can produce. `B A` sends every input through a
# bottleneck of `r` numbers, so it has rank **at most `r`**, whatever the values in `A` and `B`.
#
# The **singular values** of a matrix measure how strongly it acts along each of its independent directions. A matrix
# of rank `r` has exactly `r` non-zero singular values. The cell computes them for `B A` and for `W`.
#
# **Say it aloud:** "Rank of B A is at most r, because everything passes through r numbers."
#
# **Predict first:** `W` is 12 × 16 and random. What is its rank? And the rank of `B A` with `r = 4`?

# %%
r_small = 4                                    # <- edit me (try 1, 2, 4, 8)

torch.manual_seed(0)
low = LoRALinear(nn.Linear(d_in, d_out), rank=r_small)
with torch.no_grad():
    low.B.copy_(torch.randn_like(low.B))
update = (low.B @ low.A).detach()
s_update = torch.linalg.svdvals(update)
s_w = torch.linalg.svdvals(low.base.weight.detach())

print(f"W   : shape {tuple(low.base.weight.shape)}, rank {torch.linalg.matrix_rank(low.base.weight.detach()).item()}")
print(f"B A : shape {tuple(update.shape)}, rank {torch.linalg.matrix_rank(update).item()}  (adapter rank r = {r_small})")
print("singular values of B A:", [round(v, 4) for v in s_update.tolist()])

fig, ax = plt.subplots(figsize=(5.5, 2.8))
idx = range(1, len(s_w) + 1)
ax.bar([i - 0.2 for i in idx], s_w.tolist(), width=0.4, label="W (full rank)", color="#4878a8")
ax.bar([i + 0.2 for i in idx], s_update.tolist(), width=0.4, label=f"B A (rank {r_small})", color="#c44e52")
ax.set(xlabel="singular value number", ylabel="size"); ax.legend(fontsize=8)
ax.set_title("B A has only r non-zero singular values", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** After the first `r` bars the red bars are zero (up to rounding). LoRA's bet is that the **change**
# a task needs is close to low rank, even when the pretrained weight itself is full rank. Section 7 tests what happens
# when the bet holds and when the rank is too small.

# %% [markdown]
# ## 6. Merge: fold the adapter into the weight
#
# For deployment you can remove the extra branch. `LoRALinear.merge()` adds `scale · B A` to the frozen weight **in
# place** and returns the plain `nn.Linear`. The merged layer must give the same outputs as the adapted layer; the
# capstone's `lora.py merge` refuses to export if that check fails.
#
# The cell records the adapted outputs, merges, and compares.
#
# **Say it aloud:** "Merged weight equals W plus scale times B A."
#
# **Predict first:** after merging, the wrapper object still exists and still holds `A` and `B`. If you call the
# **wrapper** again, will its output equal the output before the merge?

# %%
torch.manual_seed(0)
lay = LoRALinear(nn.Linear(d_in, d_out).to(DEV), rank=r)
with torch.no_grad():
    lay.B.copy_(0.1 * torch.randn_like(lay.B))
xm = torch.randn(5, d_in, device=DEV)

w_before = lay.base.weight.detach().clone()
with torch.no_grad():
    out_adapted = lay(xm)                       # frozen W(x) + B(A(x))
    merged = lay.merge()                        # a plain nn.Linear with W + B A
    out_merged = merged(xm)
    out_wrapper_again = lay(xm)                 # the wrapper after merging: W + B A, plus B A again

print("merge() returned:", type(merged).__name__, "| it is the wrapper's own base layer:", merged is lay.base)
print(f"W changed by merge: largest |W_after - W_before - B A| = "
      f"{(merged.weight - w_before - lay.scale * (lay.B @ lay.A)).abs().max().item():.2e}")
print(f"merged vs adapted outputs : largest difference {(out_merged - out_adapted).abs().max().item():.2e}  "
      f"allclose: {torch.allclose(out_merged, out_adapted, atol=1e-5)}")
print(f"wrapper called AFTER merge: largest difference {(out_wrapper_again - out_adapted).abs().max().item():.2e}  "
      f"<- the adapter was applied twice")

# %% [markdown]
# **What to notice.** The merged plain layer reproduces the adapted outputs up to rounding. The merge changed the base
# weight in place, so the old wrapper now adds the correction a second time. Use the **returned** layer and discard
# the wrapper; the chapter says the same: do not apply an adapter again to already merged weights.

# %% [markdown]
# ## 7. A short adaptation run on a toy task
#
# **The task.** A "pretrained" layer `W0` is frozen. The new task needs a different layer, `W0 + ΔW`, where the needed
# change `ΔW` has a known rank `true_rank`. Training data are random inputs `x` with targets `x (W0 + ΔW)ᵀ + b`. Only
# the adapter can learn.
#
# **The question.** How well can an adapter of rank 1, 2, 4, 8 learn a change of rank `true_rank`?
#
# **The prediction from linear algebra.** The best rank-`r` approximation of `ΔW` keeps its `r` largest singular values
# and loses the rest. For inputs with independent unit-variance coordinates, the mean squared error that remains is
# `(sum of the squares of the lost singular values) / d_out`. The cell computes that floor and compares it with what
# training reaches.
#
# **Say it aloud:** "An adapter of rank r can represent the r strongest directions of the change, and no more."
#
# **Predict first:** with `true_rank = 2`, which adapter ranks reach a loss near zero?

# %%
true_rank = 2                                  # <- edit me: rank of the change the task needs
adapter_ranks = [1, 2, 4, 8]                   # <- edit me
lr = 0.01                                      # <- edit me
steps = scaled(400, 2000, "training steps per adapter rank")

torch.manual_seed(0)
W0 = nn.Linear(d_in, d_out).to(DEV)                          # the "pretrained" layer
U = torch.randn(d_out, true_rank, device=DEV)
V = torch.randn(true_rank, d_in, device=DEV)
dW = 0.3 * U @ V                                             # the change the new task needs (rank true_rank)
sv = torch.linalg.svdvals(dW)
print("singular values of the needed change dW:", [round(v, 3) for v in sv.tolist()[:true_rank + 2]], "...")


def make_batch(n, gen):
    xb = torch.randn(n, d_in, generator=gen).to(DEV)
    with torch.no_grad():
        return xb, xb @ (W0.weight + dW).T + W0.bias


def adapt(rank, seed=0):
    """Train a rank-`rank` adapter on the toy task. Returns (loss history, held-out loss, layer)."""
    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out).to(DEV)
    base.load_state_dict(W0.state_dict())                    # every adapter starts from the same pretrained layer
    lay = LoRALinear(base, rank=rank)
    opt = torch.optim.Adam([lay.A, lay.B], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(steps):
        xb, yb = make_batch(64, gen)
        loss = ((lay(xb) - yb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    xh, yh = make_batch(4096, torch.Generator().manual_seed(999))     # fresh inputs: held out
    with torch.no_grad():
        held = ((lay(xh) - yh) ** 2).mean().item()
    return history, held, lay


xh, yh = make_batch(4096, torch.Generator().manual_seed(999))
with torch.no_grad():
    before = ((W0(xh) - yh) ** 2).mean().item()
print(f"held-out loss of the frozen pretrained layer alone (no adapter): {before:.4f}")
print(f"  linear-algebra value sum(sv^2) / d_out = {(sv ** 2).sum().item() / d_out:.4f}\n")

print(f"{'rank':>4} {'trainable':>10} {'held-out loss':>14} {'floor from the lost singular values':>36}")
curves, trained = {}, {}
for rk in adapter_ranks:
    history, held, lay = adapt(rk)
    curves[rk], trained[rk] = history, lay
    floor = (sv[rk:] ** 2).sum().item() / d_out
    print(f"{rk:4d} {lay.A.numel() + lay.B.numel():10d} {held:14.5f} {floor:36.5f}")

fig, ax = plt.subplots(figsize=(6.5, 3.3))
for rk, history in curves.items():
    ax.plot(history, label=f"rank {rk}")
ax.set_yscale("log"); ax.set(xlabel="training step", ylabel="training loss (MSE, log scale)")
ax.set_title(f"adapting to a rank-{true_rank} change on {DEV}", fontsize=10); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.**
# - An adapter whose rank is **below** the rank of the needed change stops at a floor. The floor is the one linear
#   algebra predicts from the singular values it cannot represent; compare the last two columns.
# - An adapter whose rank is **at least** the needed rank drives the loss toward zero (how close depends on the number
#   of steps). Extra rank beyond the need costs parameters and brings no lower floor.
# - The frozen layer alone has exactly the loss that the full change `ΔW` explains.

# %% [markdown]
# ### 7.1 Was the base really frozen? And does the trained adapter merge?
#
# Two checks on a trained adapter, the same two the capstone asks you to record.
#
# **Predict first:** after hundreds of optimizer steps, is the base weight bit-for-bit equal to `W0`?

# %%
rk_check = max(adapter_ranks)
lay = trained[rk_check]
print(f"rank-{rk_check} adapter after training:")
print("  base weight identical to the pretrained W0:", torch.equal(lay.base.weight, W0.weight))
learned = (lay.scale * lay.B @ lay.A).detach()
print(f"  ||B A - dW|| / ||dW|| = {((learned - dW).norm() / dW.norm()).item():.4f}  (how close the learned change is to the needed one)")
print("  singular values of the needed dW :", [round(v, 3) for v in torch.linalg.svdvals(dW).tolist()[:true_rank + 2]])
print("  singular values of the learned BA:", [round(v, 3) for v in torch.linalg.svdvals(learned).tolist()[:true_rank + 2]],
      f"(the adapter was allowed rank {rk_check}; the task needed rank {true_rank})")
with torch.no_grad():
    out_a = lay(xh)
    out_m = lay.merge()(xh)
print(f"  merge check: largest output difference {(out_a - out_m).abs().max().item():.2e}")

# %% [markdown]
# **What to notice.** The optimizer was given only `A` and `B`, and the base had `requires_grad=False`: two independent
# reasons it did not move. The large singular values of the learned product match those of the needed change. The
# adapter was allowed more rank; the extra singular values stay near zero (small leftovers of unfinished training).

# %% [markdown]
# ### 7.2 `attach`: the capstone's function on a tiny attention block
#
# In the capstone, `attach(model)` walks through the model, finds every `nn.Linear` whose name ends in `q_proj` or
# `v_proj` (the query and value projections of attention), and replaces it with a `LoRALinear` of rank 8. Everything
# else is frozen.
#
# The cell defines a one-head attention block with the same four projection names as the real model, puts it inside a
# small parent model, and calls the real `attach` on it. A "teacher" copy with changed query and value projections defines the task.
#
# **Say it aloud:** "Attach freezes the whole model, then wraps the query and value projections."
#
# **Predict first:** the block has four projections. How many does `attach` wrap? Which stay plain and frozen?

# %%
class TinyAttention(nn.Module):
    """One attention head with the projection names the capstone's model uses."""

    def __init__(self, d):
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):                                        # x: (batch, tokens, d)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        weights = torch.softmax(q @ k.transpose(-2, -1) / x.shape[-1] ** 0.5, dim=-1)
        return self.o_proj(weights @ v)


class TinyModel(nn.Module):
    """A model that CONTAINS the attention block, as real models do: the layers are then named `attn.q_proj`, ...
    (`attach` splits each name into parent and key, so it expects this nesting)."""

    def __init__(self, d):
        super().__init__()
        self.attn = TinyAttention(d)

    def forward(self, x):
        return self.attn(x)


d_att = 32                                     # <- edit me (rank 8 is fixed inside attach)
torch.manual_seed(0)
student = TinyModel(d_att).to(DEV)
teacher = TinyModel(d_att).to(DEV)
teacher.load_state_dict(student.state_dict())
with torch.no_grad():                                            # the new task: a rank-2 change of q and of v
    for proj in (teacher.attn.q_proj, teacher.attn.v_proj):
        proj.weight.add_(0.5 * torch.randn(d_att, 2, device=DEV) @ torch.randn(2, d_att, device=DEV) / d_att ** 0.5)
frozen_copy = {n: p.detach().clone() for n, p in student.named_parameters()}

names = attach(student)
trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
total = sum(p.numel() for p in student.parameters())
print("wrapped by attach:", names)
print("module types now :", {n: type(m).__name__ for n, m in student.attn.named_children()})
print(f"trainable={trainable} total_with_adapters={total} fraction={trainable / total:.6%}")

steps_att = scaled(300, 1500, "training steps for the attention block")
params = [p for p in student.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.0)       # as in lora.py: AdamW sees only adapter tensors
gen = torch.Generator().manual_seed(0)
att_hist = []
for _ in range(steps_att):
    xb = torch.randn(32, 6, d_att, generator=gen).to(DEV)
    with torch.no_grad():
        yb = teacher(xb)
    loss = ((student(xb) - yb) ** 2).mean()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    att_hist.append(loss.item())
print(f"training loss: first step {att_hist[0]:.5f} -> mean of the last 20 steps {sum(att_hist[-20:]) / 20:.5f} "
      f"({att_hist[0] / (sum(att_hist[-20:]) / 20):.0f}x lower)")

unchanged = all(torch.equal(p, frozen_copy[n.replace(".base.", ".")]) for n, p in student.named_parameters()
                if not p.requires_grad)
print("every frozen tensor identical to its value before training:", unchanged)

xt = torch.randn(4, 6, d_att, generator=torch.Generator().manual_seed(5)).to(DEV)
with torch.no_grad():
    out_before = student(xt)
    for name in names:                                           # the merge loop of lora.py's `merge` action
        parent, key = name.rsplit(".", 1)
        setattr(student.get_submodule(parent), key, student.get_submodule(name).merge())
    out_after = student(xt)
print("after merging, module types:", {n: type(m).__name__ for n, m in student.attn.named_children()})
print(f"merge_max_logit_difference={(out_before - out_after).abs().max().item():.8g}  "
      f"allclose(rtol=1e-3, atol=1e-3): {torch.allclose(out_before, out_after, rtol=1e-3, atol=1e-3)}")

# %% [markdown]
# **What to notice.** `attach` wrapped two of the four projections; the key and output projections stayed plain and
# frozen, and every frozen tensor is bit-for-bit unchanged after training. The loss still fell, through the adapters
# alone. After the merge loop the model consists of ordinary linear layers again and gives the same outputs. Those are
# the numbers the capstone asks you to record for the real model: the trainable fraction, the loss, the merge error.

# %% [markdown]
# ### 7.3 The capstone's data, without the model
#
# `rows()` builds the capstone's tiny fine-tuning set: "Add a and b." with a JSON answer. It is pure Python and needs
# no model. The cell shows one row and checks that no held-out prompt appears in the training set.
#
# **Predict first:** 20 values of `a` times 10 values of `b`, 10 rows held out. How many training rows?

# %%
train_rows, held_rows = rows()
print(f"train={len(train_rows)} heldout={len(held_rows)}")
for message in train_rows[0]["messages"]:
    print(f"  {message['role']:9s}: {message['content']}")
prompts = lambda data: {row["messages"][1]["content"] for row in data}
print("prompts shared by train and held-out:", len(prompts(train_rows) & prompts(held_rows)))
print("one optimizer update per training row, so one epoch =", len(train_rows), "updates")

# %% [markdown]
# **What to notice.** The update count per epoch equals the number of training rows; the chapter states the same
# number for the real run. In the real run the loss is computed only on the assistant's answer tokens (the prompt's
# labels are set to −100); that part needs the tokenizer and is yours to run on the Spark.

# %% [markdown]
# ## Try it
#
# Write your prediction before you run each answer cell.
#
# ### Try it 1: count parameters for a real shape
#
# A projection of 896 inputs and 896 outputs, rank 8. Predict the adapter's parameter count and its percentage of the
# full matrix. Then the same for a rectangular 896 → 128 projection.

# %%
# Worked answer 1
for di, do in [(896, 896), (896, 128)]:        # <- edit me
    rk = 8
    probe = LoRALinear(nn.Linear(di, do, bias=False), rank=rk)
    n = probe.A.numel() + probe.B.numel()
    print(f"{di} -> {do}, rank {rk}: A {tuple(probe.A.shape)} + B {tuple(probe.B.shape)} = {n:,} parameters "
          f"= {100 * n / (di * do):.2f} % of {di * do:,}")
print("The formula r * (d_in + d_out) holds for any shape; the saving is smaller for the thin rectangular layer.")

# %% [markdown]
# ### Try it 2: start with A = 0 and B = 0
#
# Set **both** factors to zero and train. Predict the loss after 100 steps compared with the loss at step 0.

# %%
# Worked answer 2
torch.manual_seed(0)
dead = LoRALinear(nn.Linear(d_in, d_out).to(DEV), rank=4)
with torch.no_grad():
    dead.A.zero_()
opt = torch.optim.Adam([dead.A, dead.B], lr=0.01)
xb, yb = torch.randn(64, d_in, device=DEV), torch.randn(64, d_out, device=DEV)
first = None
for _ in range(100):
    loss = ((dead(xb) - yb) ** 2).mean()
    first = loss.item() if first is None else first
    opt.zero_grad(); loss.backward(); opt.step()
print(f"loss at step 0: {first:.6f}; after 100 steps: {loss.item():.6f}; changed: {loss.item() != first}")
print("gradient norms at the end: A", dead.A.grad.norm().item(), " B", dead.B.grad.norm().item())
print("Each factor's gradient is multiplied by the OTHER factor. Both zero -> both gradients zero -> nothing ever moves.")
print("That is why exactly one factor starts at zero: the output starts unchanged AND learning can start.")

# %% [markdown]
# ### Try it 3: change the scale
#
# `LoRALinear.scale` is `alpha / r` and equals 1 in the capstone helper. Set `scale = 2` on a layer with non-zero `B`.
# Predict: how does the **correction** change? Is merge still exact?

# %%
# Worked answer 3
torch.manual_seed(0)
sc = LoRALinear(nn.Linear(d_in, d_out).to(DEV), rank=4)
with torch.no_grad():
    sc.B.copy_(0.1 * torch.randn_like(sc.B))
xs = torch.randn(3, d_in, device=DEV)
with torch.no_grad():
    corr1 = sc(xs) - sc.base(xs)
    sc.scale = 2.0                              # <- edit me
    corr2 = sc(xs) - sc.base(xs)
    out_a = sc(xs)
    out_m = sc.merge()(xs)
print(f"correction norm with scale 1: {corr1.norm().item():.4f}; with scale {sc.scale}: {corr2.norm().item():.4f}; "
      f"ratio {corr2.norm().item() / corr1.norm().item():.3f}")
print(f"merge with scale {sc.scale}: largest output difference {(out_a - out_m).abs().max().item():.2e}")
print("The scale multiplies the correction, and merge() uses the same scale, so merging stays exact.")

# %% [markdown]
# ### Try it 4: a change that needs more rank than you have
#
# Set the needed change to rank 4 and train adapters of rank 1, 2, 4. Predict which reach the floor of zero, and whether
# the floors of ranks 1 and 2 follow the singular values.

# %%
# Worked answer 4
torch.manual_seed(3)
dW = 0.3 * torch.randn(d_out, 4, device=DEV) @ torch.randn(4, d_in, device=DEV)      # replaces the task of section 7
sv4 = torch.linalg.svdvals(dW)
print("singular values of the new needed change:", [round(v, 3) for v in sv4.tolist()[:5]])
for rk in (1, 2, 4):                           # <- edit me
    _, held, _ = adapt(rk)
    print(f"rank {rk}: held-out loss {held:.5f}; floor from the lost singular values {(sv4[rk:] ** 2).sum().item() / d_out:.5f}")
print("Each extra unit of rank removes the next-largest singular value from the floor.")

# %% [markdown]
# ## Where to go next
#
# - Run C of the chapter (§37.12–37.13) on the Spark: `lora.py data`, `before`, `train`, `after`, `merge`, each with
#   your own `--out` folder. Record the trainable fraction, the losses and `merge_max_logit_difference` next to the
#   toy values from this notebook.
# - Notebook 17 (`nb17_linear_algebra_lora`) looks at the singular values of real pretrained matrices.
