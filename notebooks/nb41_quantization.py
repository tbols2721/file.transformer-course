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
# # Notebook 41: Quantisation by hand: affine and symmetric grids, error vs bits, RTN vs GPTQ
#
# Companion to [Chapter 41: Quantization and deployment](../tutorial/41_quantization_and_deployment.md).
# The functions come from `code/quant/`: `quantize`, `dequantize`, `quantize_torch` and the `examples()` printout (`quantize_basics.py`), and `obs_round` and `one_update()` (`gptq_toy.py`, the chapter's toy GPTQ). The notebook imports them (nothing is copied) and recomputes each step by hand.
#
# **What you can tinker with**
# - a small weight vector and the bit width: the scale, zero-point, integer codes and reconstruction of the affine and the symmetric quantiser
# - the grid spacing of the rounding-error experiment (`Delta^2 / 12`)
# - a weight matrix with an editable outlier: reconstruction error against bit width for per-tensor, per-channel and per-group scales, plotted
# - the 2-weight GPTQ worked example (`H`, `w`, the rounded value)
# - a tiny layer with correlated inputs: round-to-nearest against the GPTQ-style sequential update, on calibration and held-out inputs
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **The chapter's real-layer data.** The chapter's GPTQ comparison uses inputs captured from the first query projection of Qwen2.5-0.5B (`runs/41/layer.pt`). That file is produced by a model run and is not tracked in git, so this notebook checks for it and, when it is missing, builds a small synthetic layer with correlated inputs instead. The first line printed by Step 6 says which path ran.
#
# **Run time:** a few seconds on a laptop CPU; the last cell prints the measured time. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# `gptq_toy.py` imports `quantize_basics` by plain name, so we put `code/quant/` on the search path.
#
# **Say it aloud:** `from quantize_basics import quantize, dequantize` is "take the chapter's reference quantiser and its inverse".
#
# **Predict first:** these are NumPy reference implementations. Are the integer codes packed into half-bytes, or stored one per array element?

# %%
import sys
sys.path.insert(0, "../code/quant")
sys.path.insert(0, ".")

import math
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

import quantize_basics as qb
import gptq_toy
from quantize_basics import quantize, dequantize, quantize_torch

T_START = time.time()
np.set_printoptions(precision=6, suppress=True)
# %matplotlib inline
print("imported quantize, dequantize, quantize_torch, obs_round")
print("the chapter's demo printout, for comparison with the steps below:")
qb.examples()

# %% [markdown]
# **What to notice:** the docstring of `quantize_basics.py` says it plainly: codes are unpacked (`int16` arrays), so this is a teaching implementation, not a fast kernel. The demo lines above are the chapter's §41.2 transcript; Steps 1–3 rebuild each one.

# %% [markdown]
# ## Step 1: affine quantisation by hand (§41.2)
#
# An **affine** quantiser stores an integer code `q` per weight plus a **scale** `s` and an integer **zero-point** `z` per group. Codes run from `0` to `2^b - 1`. The range is first widened to include 0. Then
# `s = (w_max - w_min) / (2^b - 1)`, `z = round(-w_min / s)`, `q = clip(round(w / s) + z, 0, 2^b - 1)`, and the reconstruction is `w_hat = s (q - z)`.
#
# **Say it aloud:** "the scale is the range divided by the number of steps; the zero-point is the code that means zero".
#
# **Predict first:** for `w = [-1, -0.4, 0.2, 1]` at 3 bits there are 7 steps. What is `s`? Which code represents 0?

# %%
w = np.array([-1.0, -0.4, 0.2, 1.0])            # <- edit me: a small weight vector
bits = 3                                        # <- edit me (2..8)

qmax = 2 ** bits - 1
w_min, w_max = min(w.min(), 0.0), max(w.max(), 0.0)
s = (w_max - w_min) / qmax
z = int(np.clip(np.rint(-w_min / s), 0, qmax))
codes = np.clip(np.rint(w / s) + z, 0, qmax)
w_hat = s * (codes - z)
print(f"codes 0..{qmax}; range [{w_min}, {w_max}] -> s = {w_max - w_min:.4f} / {qmax} = {s:.6f}; z = round({-w_min:.4f} / {s:.6f}) = {z}")
print(f"{'w':>8} {'w/s':>9} {'round+z':>8} {'code':>5} {'w_hat = s(q - z)':>17} {'error':>9}")
for wi, ci, hi in zip(w, codes, w_hat):
    print(f"{wi:8.4f} {wi / s:9.4f} {np.rint(wi / s) + z:8.0f} {ci:5.0f} {hi:17.6f} {hi - wi:+9.6f}")

q_aff = quantize(w[None, :], bits, symmetric=False)
print(f"\nquantize(..., symmetric=False): scale {q_aff.scale.ravel()}, zero {q_aff.zero.ravel()}, codes {q_aff.codes.ravel()}")
print("dequantize:", dequantize(q_aff).ravel())

# %% [markdown]
# **What to notice:** the hand table and the function agree. The endpoints `-1` and `1` do **not** come back exactly: forcing the zero-point to an integer shifts the whole grid. Note that `np.rint` rounds ties to the even integer.

# %% [markdown]
# ## Step 2: symmetric quantisation by hand
#
# A **symmetric** quantiser fixes `z = 0` and centres the grid on zero. With `Q = 2^(b-1) - 1` and `a = max |w|`: `s = a / Q`, `q = clip(round(w / s), -Q, Q)`, `w_hat = s q`. This implementation leaves the most negative code unused so both ends match (int4 uses -7..7).
#
# **Say it aloud:** "the scale is the largest magnitude divided by Q; zero is always exactly representable".
#
# **Predict first:** at 3 bits, `Q = 3`. What are the codes for `[-1, -0.4, 0.2, 1]`?

# %%
Q = 2 ** (bits - 1) - 1
a = np.abs(w).max()
s_sym = a / Q
codes_sym = np.clip(np.rint(w / s_sym), -Q, Q)
w_hat_sym = s_sym * codes_sym
print(f"Q = {Q}; a = max|w| = {a}; s = {a} / {Q} = {s_sym:.6f}")
for wi, ci, hi in zip(w, codes_sym, w_hat_sym):
    print(f"   w = {wi:+.4f} -> w/s = {wi / s_sym:+.4f} -> code {ci:+.0f} -> w_hat = {hi:+.6f} (error {hi - wi:+.6f})")
q_sym = quantize(w[None, :], bits)
print(f"quantize(..., symmetric=True): scale {q_sym.scale.ravel()}, codes {q_sym.codes.ravel()}, dequantize {dequantize(q_sym).ravel()}")
print(f"\nmean squared error: affine {np.mean((w_hat - w) ** 2):.6f}, symmetric {np.mean((w_hat_sym - w) ** 2):.6f}")

# %% [markdown]
# **What to notice:** the largest magnitudes reconstruct exactly and zero stays zero. Which quantiser has the smaller error depends on the data: a lopsided vector (try `w = [0.1, 0.5, 0.9, 1.0]`) wastes half of the symmetric grid on negative values that never occur.

# %% [markdown]
# ## Step 3: the rounding error has variance `Delta^2 / 12`
#
# If a weight's position inside its grid cell is uniform, the rounding error is uniform on `[-Delta/2, Delta/2]`, and its variance is `Delta^2 / 12`. We sample that assumption, and then measure the actual error of symmetric quantisation on Gaussian weights.
#
# **Say it aloud:** "the variance of a uniform error of width Delta is Delta squared over twelve".
#
# **Predict first:** for `Delta = 0.25`, compute `0.25² / 12`.

# %%
Delta = 0.25                                    # <- edit me: grid spacing
e = np.random.default_rng(0).uniform(-Delta / 2, Delta / 2, 1_000_000)
print(f"Delta = {Delta}: analytic Delta^2/12 = {Delta ** 2 / 12:.8f}; sampled variance = {e.var():.8f}")

wg = np.random.default_rng(1).normal(0, 1, (1, 100_000))
for b in (4, 6, 8):
    qq = quantize(wg, b)
    step = float(qq.scale.ravel()[0])
    print(f"Gaussian weights, {b} bits per tensor: spacing {step:.5f}, predicted MSE {step ** 2 / 12:.3e}, measured MSE {np.mean((dequantize(qq) - wg) ** 2):.3e}")

# %% [markdown]
# **What to notice:** the sampled variance matches the formula (that is just checking the uniform assumption against itself). On real Gaussian weights the prediction is close but not exact: the extreme values set the scale and the cell positions are not perfectly uniform.

# %% [markdown]
# ## Step 4: error against bit width, and why scale granularity matters (§41.2)
#
# One outlier enlarges a shared scale and coarsens the grid for every weight that shares it. Below, a `16 x 256` Gaussian matrix gets one large outlier. We quantise it at 2–8 bits with one scale for the whole tensor, one per output row ("channel"), and one per group of 32 inputs, and plot the mean squared reconstruction error on a log scale.
#
# **Say it aloud:** "each extra bit halves the spacing, so the squared error falls by about four".
#
# **Predict first:** which layout suffers most from the outlier? By roughly what factor does the error fall per extra bit?

# %%
outlier = 20.0                                  # <- edit me: size of one outlier weight (0 = none)
group_size = 32                                 # <- edit me
W = np.random.default_rng(2).normal(0, 0.05, (16, 256))
W[3, 17] = outlier * 0.05
bit_range = range(2, 9)
layouts = [("tensor", 128), ("channel", 128), ("group", group_size)]
mse = {name: [] for name, _ in layouts}
for b in bit_range:
    for name, g in layouts:
        mse[name].append(np.mean((dequantize(quantize(W, b, name, g)) - W) ** 2))
print("bits " + " ".join(f"{(n if n != 'group' else f'group{group_size}'):>12s}" for n, _ in layouts))
for i, b in enumerate(bit_range):
    print(f"{b:4d} " + " ".join(f"{mse[n][i]:12.3e}" for n, _ in layouts))
print("\nratio of MSE from 7 to 8 bits (per channel):", round(mse["channel"][-2] / mse["channel"][-1], 2))

fig, ax = plt.subplots(figsize=(5.5, 3.2))
for name, g in layouts:
    ax.semilogy(list(bit_range), mse[name], "o-", label=name if name != "group" else f"group of {g}")
ax.set_xlabel("bits per weight"); ax.set_ylabel("mean squared error"); ax.set_title(f"16x256 Gaussian weights, one outlier of {outlier} sigma")
ax.legend(frameon=False); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** at moderate and high bit widths every curve falls by about a factor of four per bit (one bit halves the spacing). At 2–3 bits the per-tensor grid is so coarse that almost every ordinary weight rounds to zero, so its error is stuck near the weights' own variance until the grid becomes fine enough. The per-tensor curve sits highest because the outlier sets one scale for all 4,096 weights; per-channel confines the damage to row 3, and per-group to one group of that row. Set `outlier = 0` and the three curves move closer together.
#
# ### 4b. The torch implementation agrees, and what groups cost in bytes
#
# `quantize_torch` is the same symmetric quantiser in PyTorch, used per channel or per group. Smaller groups also add metadata: with packed int4 codes and one fp16 scale per group of `g`, the cost is about `0.5 + 2/g` bytes per weight.
#
# **Say it aloud:** "half a byte for the code plus two bytes of scale shared by g weights".
#
# **Predict first:** bytes per weight for groups of 32, 64 and 128?

# %%
codes_t, scales_t, recon_t = quantize_torch(torch.tensor(W, dtype=torch.float32), bits=4, group_size=group_size)
recon_np = dequantize(quantize(W, 4, "group", group_size))
print(f"max |torch - numpy| reconstruction difference at 4 bits, groups of {group_size}: {np.abs(recon_t.numpy() - recon_np).max():.2e}")
print("codes dtype:", codes_t.dtype, "| code range:", int(codes_t.min()), "to", int(codes_t.max()))
for g in (32, 64, 128):
    print(f"group {g:3d}: {0.5 + 2 / g:.6f} bytes per weight")

# %% [markdown]
# **What to notice:** the two implementations agree to float32 rounding. The int4 codes sit in an `int8` container: real deployments pack two codes per byte and need a kernel that reads them.

# %% [markdown]
# ## Step 5: the GPTQ compensation update on two weights (§41.4)
#
# GPTQ cares about the layer's **output** error `||X delta||²`, not the weight error. With `H = (2/n) X^T X`, rounding coordinate `j` with error `e = w_j - q_j` is best followed by moving the other weights by `delta = -e H^{-1}[:, j] / H^{-1}[j, j]`. The cost is `e² / (2 H^{-1}[j, j])`.
#
# **Say it aloud:** "after rounding one weight, push its error onto the correlated weights, in proportion to the inverse-Hessian column".
#
# **Predict first:** with `H = [[2, 1], [1, 2]]`, `w = [0.3, 0.4]` and the first weight rounded to `0.25`, does the second weight go up or down?

# %%
H = np.array([[2.0, 1.0], [1.0, 2.0]])           # <- edit me: a positive-definite 2x2 Hessian
w2 = np.array([0.3, 0.4])                        # <- edit me
q0 = 0.25                                        # <- edit me: the grid value chosen for w2[0]
Hinv = np.linalg.inv(H)
err = w2[0] - q0
delta = -err * Hinv[:, 0] / Hinv[0, 0]
cost_comp = 0.5 * delta @ H @ delta
plain = np.array([-err, 0.0])
cost_plain = 0.5 * plain @ H @ plain
print(f"H^-1 = {Hinv.tolist()}")
print(f"e = {w2[0]} - {q0} = {err:.4f}; delta = -e x H^-1[:,0] / H^-1[0,0] = {delta}")
print(f"new weights = {w2 + delta}")
print(f"output cost with compensation {cost_comp:.6f} (formula e^2 / (2 H^-1[0,0]) = {err ** 2 / (2 * Hinv[0, 0]):.6f}); without {cost_plain:.6f}")
print("\nthe chapter's one_update():")
gptq_toy.one_update()

# %% [markdown]
# **What to notice:** the first weight reaches its grid value in both cases, but moving the correlated second weight cancels part of the output change. With uncorrelated features (`H = [[2, 0], [0, 2]]`) the compensation is zero.

# %% [markdown]
# ## Step 6: round-to-nearest vs the GPTQ-style update on a tiny layer
#
# Now a whole layer. **RTN** rounds every weight to its nearest grid point. `gptq_toy.obs_round` rounds column by column and, after each, compensates the not-yet-rounded columns using the calibration inputs' Hessian. Both use the same symmetric per-row 4-bit grid. We compare weight error and output error on the calibration inputs and on held-out inputs.
#
# **Say it aloud:** "RTN minimises each weight's error alone; GPTQ minimises the error the inputs actually see".
#
# **Predict first:** which method has the smaller *weight* error? Which has the smaller *output* error on held-out inputs?

# %%
layer_file = Path("../runs/41/layer.pt")
if layer_file.exists():
    data = torch.load(layer_file, map_location="cpu", weights_only=True)
    Wl = data["w"][:64, :128].numpy(); Xl = data["x"][:, :128].numpy()
    calib, held = Xl[:128], Xl[128:]
    print(f"path: the chapter's captured Qwen layer {layer_file} (read only), submatrix {Wl.shape}")
else:
    out_dim, in_dim, rank = 16, 32, 4             # <- edit me: layer shape and how correlated the inputs are
    gen = np.random.default_rng(3)
    Wl = gen.normal(0, 0.1, (out_dim, in_dim))
    mix = gen.normal(0, 1, (rank, in_dim))
    def inputs(m):                                # correlated features: a few shared factors plus noise
        return gen.normal(0, 1, (m, rank)) @ mix + 0.1 * gen.normal(0, 1, (m, in_dim))
    calib, held = inputs(256), inputs(256)
    print(f"path: synthetic layer (runs/41/layer.pt is not in this checkout): W {Wl.shape}, inputs from {rank} shared factors plus noise")

bits_l = 4                                       # <- edit me
hi = 2 ** (bits_l - 1) - 1
scale_rows = np.max(np.abs(Wl), axis=1, keepdims=True) / hi
rtn = np.clip(np.rint(Wl / scale_rows), -hi, hi) * scale_rows
gptq = gptq_toy.obs_round(Wl, calib, bits=bits_l)
print(f"{'method':9s} {'weight MSE':>12s} {'calib output MSE':>17s} {'held-out output MSE':>20s}")
for name, Wq in [("RTN", rtn), ("toy-GPTQ", gptq)]:
    dW = Wl - Wq
    print(f"{name:9s} {np.mean(dW ** 2):12.4e} {np.mean((calib @ dW.T) ** 2):17.4e} {np.mean((held @ dW.T) ** 2):20.4e}")
same_grid = np.allclose(np.rint(gptq / scale_rows), gptq / scale_rows)
print("every toy-GPTQ weight lies on the same grid as RTN:", same_grid)

# %% [markdown]
# **What to notice:** the GPTQ-style weights have a *larger* weight error and a *smaller* output error. They lie on exactly the same grid; only the choice of grid point changed. That is the chapter's §41.4 result in miniature: "the nearest weight, considered alone" is not "the nearest layer output". Set `rank` equal to `in_dim` (nearly uncorrelated inputs) and the advantage shrinks.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then run the worked answer.
#
# **Try it 1.** Quantise the lopsided vector `[0.1, 0.5, 0.9, 1.0]` at 3 bits, affine and symmetric. Predict which has the smaller error.

# %%
# Worked answer 1
v = np.array([[0.1, 0.5, 0.9, 1.0]])
for sym in (False, True):
    qv = quantize(v, 3, symmetric=sym)
    print(f"{'symmetric' if sym else 'affine   '}: codes {qv.codes.ravel()}, reconstruction {np.round(dequantize(qv).ravel(), 4)}, MSE {np.mean((dequantize(qv) - v) ** 2):.5f}")
print("symmetric spends half its codes on negative values that never occur")

# %% [markdown]
# **Try it 2.** In Step 4, predict the per-channel MSE ratio between 4 bits and 6 bits.

# %%
# Worked answer 2
print(f"MSE(4 bits) / MSE(6 bits) = {mse['channel'][2] / mse['channel'][4]:.1f}  (two extra bits: about 4 x 4 = 16)")

# %% [markdown]
# **Try it 3.** In Step 5 set `H = [[2, 0], [0, 2]]`. Predict `delta`.

# %%
# Worked answer 3
Hi3 = np.linalg.inv(np.array([[2.0, 0.0], [0.0, 2.0]]))
print("delta =", -(0.3 - 0.25) * Hi3[:, 0] / Hi3[0, 0], " (no correlation, so nothing to compensate)")

# %% [markdown]
# **Try it 4.** Run Step 6's comparison at 3 bits and at 8 bits. Predict whether GPTQ's advantage in output error grows or shrinks with more bits.

# %%
# Worked answer 4
for bb in (3, 8):
    h_ = 2 ** (bb - 1) - 1
    s_ = np.max(np.abs(Wl), axis=1, keepdims=True) / h_
    r_ = np.clip(np.rint(Wl / s_), -h_, h_) * s_
    g_ = gptq_toy.obs_round(Wl, calib, bits=bb)
    o_r, o_g = np.mean((held @ (Wl - r_).T) ** 2), np.mean((held @ (Wl - g_).T) ** 2)
    print(f"{bb} bits: held-out output MSE RTN {o_r:.3e}, toy-GPTQ {o_g:.3e}, ratio {o_g / o_r:.2f}")
print("both errors shrink with more bits; the ratio says how much of RTN's error the compensation removes")

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
