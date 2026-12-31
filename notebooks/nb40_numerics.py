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
# # Notebook 40: Floating-point numerics on a CPU: formats, rounding, softmax overflow, loss scaling
#
# Companion to [Chapter 40: Numerics and mixed precision](../tutorial/40_numerics_and_mixed_precision.md).
# The functions come from `code/numerics/`: `fields` and `formats` (`float_formats.py`), `kahan` (`error_experiments.py`) and `TinyDynamicScaler` with its `scaler_demo` (`mixed_precision_train.py`). The notebook imports them (nothing is copied) and works through each idea with numbers you can change. Everything runs on the CPU: PyTorch can store and compute fp16 and bf16 tensors there, so overflow, underflow and loss scaling show up exactly as on a GPU (speed is a separate question the chapter measures on the Spark).
#
# **What you can tinker with**
# - a number to decode into sign, exponent and fraction bits, in fp32 and bf16
# - the table of `eps`, `max` and `tiny` for fp32, bf16 and fp16 (and fp8, printed by the chapter's `formats()`)
# - values to round into each format; the size of a repeated small update; the length of a long sum
# - softmax logits: watch naive `exp` overflow or underflow, then fix it with the log-sum-exp trick
# - a gradient size and a loss scale `S`: the fp16 gradient vanishes, then survives scaling
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **Run time:** a few seconds on a laptop CPU (the long-sum cell loops in Python); the last cell prints the measured time. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# `code/numerics/` files import each other by plain name, so the folder goes on the search path. `mixed_precision_train.py` also imports the Chapter 19 lab GPT; importing it defines functions only (its training run is behind `if __name__ == "__main__":`).
#
# **Say it aloud:** `torch.finfo(torch.float16)` is "the floating-point facts of half precision".
#
# **Predict first:** which format has the larger maximum, bf16 or fp16? Which has the finer spacing near 1?

# %%
import sys
sys.path.insert(0, "../code/numerics")
sys.path.insert(0, ".")

import math
import struct
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

import float_formats
import error_experiments
import mixed_precision_train

torch.set_num_threads(4)
T_START = time.time()
# %matplotlib inline
print("imported fields, formats, kahan, TinyDynamicScaler")

# %% [markdown]
# **What to notice:** nothing was trained or written; the next cells do the work.

# %% [markdown]
# ## Step 1: float formats: eps, max, tiny (§40.1)
#
# A float stores a **sign**, an **exponent** (the range) and a **fraction** (the resolution). Three numbers summarise a format:
# - `eps`: the gap between 1 and the next representable number (resolution near 1);
# - `max`: the largest finite value (range at the top);
# - `tiny`: the smallest positive *normal* value; below it come **subnormals**, which lose precision gradually down to the smallest positive number.
#
# **Say it aloud:** "eps is the spacing at one; max is where overflow starts; tiny is where precision starts to drain away".
#
# **Predict first:** bf16 and fp32 both have 8 exponent bits. Will their `max` be almost equal? Will their `eps` be?

# %%
print(f"{'format':6s} {'bits':>4s} {'exp bits':>8s} {'frac bits':>9s} {'eps':>12s} {'max':>13s} {'tiny (normal)':>14s} {'smallest subnormal':>19s}")
layout = {torch.float32: (8, 23), torch.bfloat16: (8, 7), torch.float16: (5, 10)}
for name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
    f = torch.finfo(dt)
    sub = torch.nextafter(torch.tensor(0., dtype=dt), torch.tensor(1., dtype=dt)).item()
    e_bits, m_bits = layout[dt]
    print(f"{name:6s} {f.bits:4d} {e_bits:8d} {m_bits:9d} {f.eps:12.4e} {f.max:13.4e} {f.tiny:14.4e} {sub:19.4e}")
    assert f.eps == 2.0 ** -m_bits                    # eps is 2 to the minus (fraction bits)
print("\neps = 2^-(fraction bits): fp32 2^-23, bf16 2^-7, fp16 2^-10")
print("\nthe chapter's formats() printout:")
float_formats.formats()

# %% [markdown]
# **What to notice:** bf16 keeps fp32's range (same exponent bits, `max` about `3.4e38`) but has coarse resolution (`eps = 2^-7 ≈ 0.0078`). fp16 has finer resolution (`eps = 2^-10`) but overflows above 65504 and its normal range ends at about `6.1e-5`. Range and resolution are different axes.
#
# ### 1b. Decode one number by hand
#
# `float_formats.fields(value, dtype)` returns the sign, exponent and fraction bit strings. A normal value is `(-1)^sign * (1 + fraction) * 2^(exponent - 127)` for fp32 and bf16 (bias 127).
#
# **Say it aloud:** "one point fraction, times two to the exponent minus the bias".
#
# **Predict first:** `6.5 = 1.625 * 4`. What is the stored exponent? What are the first three fraction bits?

# %%
value = 6.5                                      # <- edit me
for dt in (torch.float32, torch.bfloat16):
    s_bit, e_bits, f_bits = float_formats.fields(value, dt)
    E = int(e_bits, 2)
    frac = sum(int(b) * 2.0 ** -(i + 1) for i, b in enumerate(f_bits))
    decoded = (-1) ** int(s_bit) * (1 + frac) * 2.0 ** (E - 127)
    print(f"{str(dt):15s} sign {s_bit} exponent {e_bits} (= {E}, minus bias 127 = {E - 127}) fraction {f_bits}")
    print(f"{'':15s} value = (1 + {frac}) x 2^{E - 127} = {decoded}   (stored value {torch.tensor(value, dtype=dt).item()})")

# %% [markdown]
# **What to notice:** bf16 is literally the top 16 bits of fp32: same sign, same exponent, fraction cut from 23 to 7 bits. Try `value = 0.1`: neither format stores it exactly, and bf16's decoded value is visibly different.

# %% [markdown]
# ## Step 2: rounding examples (§40.2)
#
# Every operation rounds its result to the nearest representable value. The spacing between representable values grows with magnitude: it is `eps * 2^exponent`. So a small update to a large number can disappear.
#
# **Say it aloud:** "the gap between neighbours doubles every time the number doubles".
#
# **Predict first:** what does `1.003` become in bf16? Does `1 + eps/2` round up or down?

# %%
values = [1.003, 0.1, 70000.0, 1e-8, 1.001]      # <- edit me: values to round into each format
print(f"{'value':>10s} {'fp32':>16s} {'bf16':>14s} {'fp16':>14s}")
for v in values:
    row = [torch.tensor(v, dtype=dt).item() for dt in (torch.float32, torch.bfloat16, torch.float16)]
    print(f"{v:10.6g} {row[0]:16.10g} {row[1]:14.8g} {row[2]:14.8g}")

print("\nspacing between neighbours in bf16 (nextafter(x) - x):")
for x in (1.0, 2.0, 256.0, 1024.0):
    t = torch.tensor(x, dtype=torch.bfloat16)
    print(f"   at {x:7.1f}: {(torch.nextafter(t, t * 2) - t).item():g}")
one = torch.tensor(1.0, dtype=torch.bfloat16)
eps = torch.finfo(torch.bfloat16).eps
print(f"\nbf16: 1 + eps/2 = {(one + eps / 2).item()}, 1 + eps = {(one + eps).item()}")

# %% [markdown]
# **What to notice:** `70000` is `inf` in fp16 (overflow) but fine in bf16 (rounded to a nearby value); `1e-8` is `0` in fp16 (underflow) but representable in bf16. `1.003` becomes exactly `1.0` in bf16: its neighbours are 1 and 1.0078125, and 1.003 is closer to 1. Halfway cases round to the neighbour with an even last bit, so `1 + eps/2` stays at 1.
#
# ### 2b. Small updates stagnate; long sums drift
#
# Subtract `0.001` from a weight of 1, a hundred times, in bf16 and in fp32. Then add a small number a million times: in bf16 storage, with an fp32 accumulator, and with Kahan's compensated summation (`error_experiments.kahan`).
#
# **Say it aloud:** "in bf16, one minus a thousandth rounds back to one, every time".
#
# **Predict first:** what will the bf16 weight be after 100 updates?

# %%
step = 0.001                                     # <- edit me: size of each update
for dt in (torch.float32, torch.bfloat16):
    wt = torch.tensor(1.0, dtype=dt)
    for _ in range(100):
        wt -= step
    print(f"100 updates of -{step} in {str(dt):15s}: {wt.item():.7f}  (exact {1 - 100 * step:.7f})")

n_terms = 1_000_000                              # <- edit me
x = torch.full((n_terms,), 0.001, dtype=torch.bfloat16)
ref = x.double().sum().item()
print(f"\nsum of {n_terms:,} copies of bf16(0.001) = {x[0].item()}: exact {ref:.4f}")
print(f"   bf16 accumulation result : {x.sum().item():.4f}")
print(f"   fp32 accumulation result : {x.sum(dtype=torch.float32).item():.4f}")
print(f"   Kahan fp32 (chapter code): {error_experiments.kahan(x.float().numpy()):.4f}")
serial = torch.tensor(0.0, dtype=torch.bfloat16)
for _ in range(4096):
    serial += torch.tensor(0.001, dtype=torch.bfloat16)
print(f"   explicit serial bf16 additions, first 4096 terms: {serial.item()} (exact {4096 * x[0].item():.4f})")

# %% [markdown]
# **What to notice:** the bf16 weight never moves: each subtraction is smaller than half the spacing at 1. This is why optimizers keep an fp32 **master copy** of the weights (§40.4). The explicit serial bf16 sum gets stuck once the running total is so large that adding 0.001 is less than half a gap. Library sums may use wider internal accumulators or tree reductions, so check which accumulator a reduction uses rather than assume it.

# %% [markdown]
# ## Step 3: overflow and underflow in softmax, and the log-sum-exp fix (§40.2, §40.9)
#
# Softmax is `exp(z_i) / sum_j exp(z_j)`. With logits around 100, `exp(100) ≈ 2.7e43` overflows fp32 (max about `3.4e38`), so the naive formula gives `inf / inf = nan`. With logits around -1000, every `exp` underflows to 0, giving `0 / 0 = nan`. The fix: subtract the largest logit first. Softmax does not change when the same number is subtracted from every logit, and after the shift the largest `exp` is exactly `exp(0) = 1`.
#
# **Say it aloud:** "subtract the max, then exponentiate: the biggest term becomes one, so nothing overflows and the sum is at least one".
#
# **Predict first:** for logits `[100, 101]`, what are the softmax probabilities? (Only the difference of 1 matters.)

# %%
logits_list = [[100.0, 101.0], [-1000.0, -1001.0], [1.0, 2.0, 3.0]]   # <- edit me
for vals in logits_list:
    z = torch.tensor(vals)
    naive = z.exp() / z.exp().sum()
    m = z.max()
    shifted = (z - m).exp()
    stable = shifted / shifted.sum()
    print(f"logits {vals}")
    print(f"   exp(z)            = {z.exp().tolist()}")
    print(f"   naive softmax     = {naive.tolist()}")
    print(f"   exp(z - max)      = {shifted.tolist()}   (max = {m.item()})")
    print(f"   stable softmax    = {stable.tolist()}")
    print(f"   torch.softmax     = {torch.softmax(z, 0).tolist()}")

# %% [markdown]
# **What to notice:** naive and stable agree when the logits are small, and the stable version alone survives large positive or negative logits. `torch.softmax` already uses the shift.
#
# ### 3b. Log-sum-exp and log-softmax
#
# Cross-entropy needs `log softmax(z)_i = z_i - log sum_j exp(z_j)`. The term `log sum exp(z)` overflows the same way, and the same shift fixes it: `LSE(z) = m + log sum_j exp(z_j - m)`. In fp16 the naive version overflows much sooner, since `exp(z)` exceeds 65504 once `z > ln 65504 ≈ 11.09`.
#
# **Say it aloud:** "log-sum-exp equals the max plus the log of the sum of the shifted exponentials".
#
# **Predict first:** at which logit does the naive fp16 `exp` turn into `inf`?

# %%
z_lse = torch.tensor([10.0, 11.0, 12.0])        # <- edit me
print(f"ln(fp16 max) = ln(65504) = {math.log(65504):.4f}")
for dt in (torch.float16, torch.float32):
    zz = z_lse.to(dt)
    naive_lse = zz.exp().sum().log()
    m = zz.max()
    stable_lse = m + (zz - m).exp().sum().log()
    print(f"{str(dt):14s} exp(z) = {zz.exp().tolist()}; naive LSE = {naive_lse.item()}; stable LSE = {stable_lse.item():.4f}; torch.logsumexp = {torch.logsumexp(zz.float(), 0).item():.4f}")
print("log_softmax by hand:", (z_lse - (z_lse.max() + (z_lse - z_lse.max()).exp().sum().log())).tolist())
print("torch.log_softmax  :", torch.log_softmax(z_lse, 0).tolist())

zs = np.linspace(8, 14, 200)
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.semilogy(zs, np.exp(zs), label="exp(z) exact")
ax.axhline(65504, color="r", ls="--", label="fp16 max = 65504")
ax.axvline(math.log(65504), color="gray", ls=":")
ax.set_xlabel("logit z"); ax.set_ylabel("exp(z)"); ax.legend(frameon=False); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** with logit 12 the naive fp16 computation is `inf`, while the shifted one is fine in either format. This is why attention scores and losses are computed with the max-shift, and often in fp32.

# %% [markdown]
# ## Step 4: loss scaling, demonstrated on the CPU (§40.3)
#
# In fp16, a gradient smaller than the smallest subnormal (about `6e-8`) becomes 0 during backward. **Loss scaling** multiplies the loss by `S` before backward, so every gradient is `S` times larger while it is stored in fp16, then divides by `S` in fp32 before the update. Mathematically `grad(S L) / S = grad(L)`.
#
# The cell builds a tiny fp16 computation whose true gradient is `c * x` per weight, runs backward without scaling and with scale `S`, and unscales in fp32.
#
# **Say it aloud:** "multiply the loss by S, backpropagate in half precision, divide the gradient by S in single precision".
#
# **Predict first:** with `c * x = 1e-8`, what is the unscaled fp16 gradient? Will `S = 1024` rescue it?

# %%
c, x_val = 1e-5, 1e-3                           # <- edit me: the true gradient per weight is c * x
S = 1024.0                                      # <- edit me: the loss scale
w16 = torch.ones(4, dtype=torch.float16, requires_grad=True)
x16 = torch.full((4,), x_val, dtype=torch.float16)
c16 = torch.tensor(c, dtype=torch.float16)
print(f"true gradient c * x = {c * x_val:.3e}; fp16 smallest subnormal = {torch.nextafter(torch.tensor(0., dtype=torch.float16), torch.tensor(1., dtype=torch.float16)).item():.3e}")

loss = (w16 * x16).sum() * c16
loss.backward()
print(f"no scaling      : fp16 gradient = {w16.grad.tolist()}")

w16.grad = None
loss_scaled = (w16 * x16).sum() * c16 * torch.tensor(S, dtype=torch.float16)
loss_scaled.backward()
unscaled = w16.grad.float() / S
print(f"scaled by S={S:g}: fp16 gradient = {w16.grad.tolist()} -> divided by S in fp32 = {unscaled.tolist()}")
print(f"relative error after unscaling: {abs(unscaled[0].item() - c * x_val) / (c * x_val):.2e}")

g, S2 = 1e-8, 65536.0
print(f"\nthe chapter's worked example: g = {g}, S = {S2:g}: fp16(g) = {torch.tensor(g, dtype=torch.float16).item()}, fp16(S g) / S = {torch.tensor(g * S2, dtype=torch.float16).float().item() / S2}")

# %% [markdown]
# **What to notice:** without scaling the fp16 gradient is exactly zero, so the update is lost. With scaling it survives with a small relative error, from rounding to fp16's 10 fraction bits. The second line reproduces the chapter's `g = 1e-8, S = 65536` numbers.
#
# ### 4b. Too small loses gradients, too large overflows them
#
# Real gradients span many orders of magnitude. The cell draws 10,000 gradient magnitudes spread log-uniformly over `[1e-12, 1e-2]` (editable), stores `S * g` in fp16 for a range of scales, and counts how many become 0 (underflow) or `inf` (overflow).
#
# **Say it aloud:** "the scale slides the whole gradient distribution along fp16's window".
#
# **Predict first:** at `S = 1`, roughly what fraction of these gradients is lost? At `S = 2^30`?

# %%
lo_exp, hi_exp = -12, -2                        # <- edit me: gradient magnitudes 10^lo .. 10^hi
grads = 10.0 ** np.random.default_rng(0).uniform(lo_exp, hi_exp, 10_000)
log2_scales = np.arange(0, 41, 2)
under, over = [], []
for k2 in log2_scales:
    stored = torch.tensor(grads * 2.0 ** k2, dtype=torch.float32).half()
    under.append(float((stored == 0).float().mean()))
    over.append(float(torch.isinf(stored).float().mean()))
for k2, u, o in zip(log2_scales[::4], under[::4], over[::4]):
    print(f"S = 2^{k2:2d}: underflow to 0 {u:6.1%}, overflow to inf {o:6.1%}")
fig, ax = plt.subplots(figsize=(5.5, 2.8))
ax.plot(log2_scales, under, "o-", label="underflow (became 0)")
ax.plot(log2_scales, over, "s-", label="overflow (became inf)")
ax.set_xlabel("log2 of loss scale S"); ax.set_ylabel("fraction of gradients"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** the two curves cross: there is a band of scales where few gradients are lost, and outside it you lose small ones or overflow large ones. A **dynamic scaler** searches for that band during training: it halves `S` and skips the step when it sees an `inf`, and doubles `S` after a run of good steps.
#
# ### 4c. The chapter's dynamic scaler, next to PyTorch's
#
# `mixed_precision_train.scaler_demo()` runs `TinyDynamicScaler` and `torch.amp.GradScaler("cpu")` side by side on a one-parameter problem, injecting an infinite gradient at step 2.
#
# **Say it aloud:** "a non-finite gradient means skip the update and halve the scale; two good steps mean double it".
#
# **Predict first:** at step 2, will the weight change? What will the scale be after it?

# %%
mixed_precision_train.scaler_demo()

# %% [markdown]
# **What to notice:** both scalers skip the update at step 2 (the weight stays 0.81), halve the scale from 256 to 128, and produce identical weights. These lines match the chapter's §40.3 transcript.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then run the worked answer.
#
# **Try it 1.** Is `0.1 + 0.2 == 0.3` in fp32? In bf16? Predict, then check.

# %%
# Worked answer 1
for dt in (torch.float32, torch.bfloat16, torch.float64):
    a_, b_, c_ = (torch.tensor(v, dtype=dt) for v in (0.1, 0.2, 0.3))
    print(f"{str(dt):15s} 0.1 + 0.2 = {(a_ + b_).item():.10g}, 0.3 = {c_.item():.10g}, equal: {bool(a_ + b_ == c_)}")
print("each format rounds 0.1, 0.2 and 0.3 separately; equality is an accident of the format, not a rule")

# %% [markdown]
# **Try it 2.** In Step 2b change `step` to `0.01`. Predict whether the bf16 weight moves now. (Spacing at 1 is `2^-7 ≈ 0.0078`; below 1 it is half that.)

# %%
# Worked answer 2
wt2 = torch.tensor(1.0, dtype=torch.bfloat16)
for _ in range(100):
    wt2 -= 0.01
print(f"bf16 after 100 updates of -0.01: {wt2.item():.6f} (exact 0.0); each step rounds, so the result drifts from the exact value")

# %% [markdown]
# **Try it 3.** In Step 3 use logits `[1000, 1000]`. Predict the naive and the stable softmax.

# %%
# Worked answer 3
z3 = torch.tensor([1000.0, 1000.0])
print("naive:", (z3.exp() / z3.exp().sum()).tolist(), " stable:", torch.softmax(z3, 0).tolist())

# %% [markdown]
# **Try it 4.** In Step 4 keep `c * x = 1e-8` and set `S = 2.0 ** 24`. Predict whether the scaled fp16 gradient overflows (fp16 max is 65504).

# %%
# Worked answer 4
for S4 in (2.0 ** 10, 2.0 ** 24, 2.0 ** 40):
    stored4 = torch.tensor(1e-8 * S4, dtype=torch.float32).half()
    print(f"S = 2^{int(math.log2(S4))}: S g = {1e-8 * S4:.4g} -> fp16 {stored4.item()} -> unscaled {stored4.float().item() / S4:.4g}")
print(f"2^24 x 1e-8 = {2.0 ** 24 * 1e-8:.3f} is fine; 1e-8 itself overflows only above S = 65504 / 1e-8 = 2^{math.log2(65504 / 1e-8):.1f},")
print("but larger gradients in the same step overflow far sooner: the scale must fit the largest gradient, not the smallest")

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
