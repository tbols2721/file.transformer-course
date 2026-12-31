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
# # Prereq document 03 workbench: Attention Is All You Need
#
# Companion to the [document 03 tutorial](../../prereq/documents/03_transformer/TUTORIAL.md) and its step-by-step layer. It follows the tutorial's order: positions (section 4), softmax (5), equation (1) by hand and the scaling footnote (6), the causal mask (7), multi-head attention (8), the residual-and-normalise wrapper (9), the feed-forward block (10), the learning-rate schedule (14), Table 1 (15), and the investigation of "Thinking like a researcher".
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Most cells use the tutorial's running example `Q = [[1,0],[0,1],[1,1]]`, `K = [[1,1],[2,0],[0,2]]`, `V = [[1,0],[0,1],[2,2]]`; change it and watch every quantity move.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy (no PyTorch: the tutorial's snippets do the PyTorch comparisons). It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the tutorial's figure script by its file path, draws its nine figures into a temporary folder, and defines `show(name)` to display one of them.
#
# **Say it aloud:** "figure paths is a dictionary from file name to path, filled by make of the temporary folder."
#
# **Predict first:** how many figures does the tutorial show?

# %%
import importlib.util
import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC03.py"
spec = importlib.util.spec_from_file_location("fDOC03", script)
fDOC03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC03)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC03_"))
figure_paths = {p.name: p for p in fDOC03.make(figure_folder)}
# %matplotlib inline


def show(name):
    display(Image(filename=str(figure_paths[name])))


print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice.** Nine figures, all redrawn now from the script, not loaded from the repository.

# %% [markdown]
# ## Step 1: the position table (paper section 3.5)
#
# This cell builds one row of `PE(p, 2i) = sin(p / 10000^(2i/D))`, `PE(p, 2i+1) = cos(...)` with a plain loop, for the position and width you choose. Choose a positive even integer `D`: this paired-channel loop writes two coordinates per iteration. The lesson's full `model.py` also supports odd widths by keeping the final unpaired sine.
#
# **Say it aloud:** "P E at p comma two i equals sine of p over ten thousand to the power two i over D."
#
# **Predict first:** for `D = 4` and `p = 3`, the first entry is `sin(3)`. Is it positive or negative, large or small?

# %%
def pe_row(p, D):
    row = []
    for i in range(D // 2):
        frequency = 1.0 / 10000 ** (2 * i / D)
        row.extend([math.sin(p * frequency), math.cos(p * frequency)])
    return row


p = 3  # <- edit me
D = 4  # <- edit me (positive even integer)
print(f"PE_{p} for D={D}:", [round(x, 6) for x in pe_row(p, D)])
print("sin^2 + cos^2 for each pair:", [round(a * a + b * b, 12) for a, b in zip(pe_row(p, D)[0::2], pe_row(p, D)[1::2])])
show("DOC03_positional_encoding.png")

# %% [markdown]
# **What to notice.** `sin(3) ≈ 0.141120` is small and positive, because 3 radians is a little less than π. Every (sine, cosine) pair has squared length 1. In the picture, the fast waves (left columns) separate neighbouring positions; the slow waves (right columns) barely change.

# %% [markdown]
# ## Step 2: softmax and its Jacobian, checked symbolically
#
# This cell computes a stable softmax, then asks SymPy to differentiate `p_i = exp(z_i)/Σ exp(z_r)` and compares the result with the formula `p_i(δ_ij − p_j)`.
#
# **Say it aloud:** "the partial derivative of p i with respect to z j equals p i times, delta i j minus p j."
#
# **Predict first:** what does every row of the Jacobian add up to?

# %%
z = np.array([2.0, 1.0, 0.0])  # <- edit me
w = np.exp(z - z.max())
print("softmax:", np.round(w / w.sum(), 6))

z1, z2, z3 = sp.symbols("z1 z2 z3")
zs = [z1, z2, z3]
den = sum(sp.exp(v) for v in zs)
ps = [sp.exp(v) / den for v in zs]
ok = all(sp.simplify(sp.diff(ps[i], zs[j]) - ps[i] * ((1 if i == j else 0) - ps[j])) == 0
         for i in range(3) for j in range(3))
print("SymPy confirms p_i (delta_ij - p_j) for all 9 entries:", ok)
row_sum = sp.simplify(sum(sp.diff(ps[0], v) for v in zs))
print("sum of row 1 of the Jacobian:", row_sum)
show("DOC03_softmax.png")

# %% [markdown]
# **What to notice.** Every row of the Jacobian sums to 0: raising every score by the same amount changes no probability. The picture shows the same invariance for the forward pass.

# %% [markdown]
# ## Step 3: equation (1) by hand, stage by stage
#
# This cell runs the five stages of section 6 on the running example and prints every intermediate table.
#
# **Say it aloud:** "attention of Q, K, V equals softmax of Q K transpose over root d k, times V."
#
# **Predict first:** query 3 scores every key equally. What is its output row?

# %%
Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # <- edit me
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])  # <- edit me
V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])  # <- edit me


def attention(Q, K, V, keep=None):
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(Q.shape[-1])
    if keep is not None:
        S = np.where(keep, S, -np.inf)
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V, A


print("1. dot products Q K^T:\n", Q @ K.T)
print("2. scaled by 1/sqrt(d_k):\n", np.round(Q @ K.T / math.sqrt(Q.shape[-1]), 6))
O, A = attention(Q, K, V)
print("3-4. weights (rows sum to 1):\n", np.round(A, 6))
print("5. output:\n", np.round(O, 6))
show("DOC03_attention_by_hand.png")

# %% [markdown]
# **What to notice.** Query 3's output is `[1, 1]`, the plain average of the three values. Row 1 is `[0.564054, 0.856034]`. The score table is not symmetric, so attention is not symmetric.

# %% [markdown]
# ## Step 4: why divide by √d_k (the footnote), with a plot you can change
#
# This cell draws random queries and keys with mean 0 and variance 1, measures the variance of `q · k` and the average largest softmax weight, and plots both against `d_k`.
#
# **Say it aloud:** "the variance of q dot k is d k; divided by root d k it is one."
#
# **Predict first:** at `d_k = 256`, what is the raw variance, roughly? How close to 1 is the largest weight without scaling?

# %%
widths = [1, 4, 16, 64, 256]  # <- edit me
n_keys = 8  # <- edit me
rng = np.random.default_rng(0)  # <- edit me (the seed)
raw_var, raw_max, scaled_max = [], [], []
for d_k in widths:
    q = rng.standard_normal((2000, d_k))
    k = rng.standard_normal((2000, n_keys, d_k))
    s = np.einsum("nd,nkd->nk", q, k)
    raw_var.append(s.var())
    for scores, store in ((s, raw_max), (s / np.sqrt(d_k), scaled_max)):
        pw = np.exp(scores - scores.max(axis=1, keepdims=True))
        store.append((pw / pw.sum(axis=1, keepdims=True)).max(axis=1).mean())
    print(f"d_k={d_k:5d}: var(q.k)={raw_var[-1]:8.2f}  max weight raw {raw_max[-1]:.3f}  scaled {scaled_max[-1]:.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.loglog(widths, raw_var, "o-", label="raw")
a1.loglog(widths, widths, ":", label="variance = d_k")
a1.set_xlabel("d_k")
a1.set_ylabel("variance of q . k")
a1.legend()
a2.semilogx(widths, raw_max, "o-", label="raw")
a2.semilogx(widths, scaled_max, "s--", label="scaled")
a2.axhline(1 / n_keys, color="grey", ls=":")
a2.set_xlabel("d_k")
a2.set_ylabel("average largest weight")
a2.legend()
fig.suptitle(f"Your settings: {n_keys} keys")
plt.show()

# %% [markdown]
# **What to notice.** The raw variance tracks `d_k`; the raw largest weight climbs towards 1 (a nearly one-hot row: one entry near 1 and the others near 0, with a nearly zero Jacobian); the scaled maximum rises from 0.307 at width 1 to 0.346 at 4, then stays near 0.36 for the tested widths of 16 and above. Try `n_keys = 64`: the uniform level `1/n_keys` drops, and the saturation is still there.

# %% [markdown]
# ## Step 5: the causal mask
#
# This cell applies the keep table `j <= i`, prints the masked weights, and checks that editing a later value cannot change an earlier output.
#
# **Say it aloud:** "keep i j is true when j is at most i; forbidden scores become minus infinity."
#
# **Predict first:** what is the masked output of query 1?

# %%
keep = np.tril(np.ones((3, 3), dtype=bool))
Om, Am = attention(Q, K, V, keep)
print("masked weights:\n", np.round(Am, 6))
print("masked output:\n", np.round(Om, 6))
V_edit = V.copy()
V_edit[2] = [100.0, -100.0]  # <- edit me
print("rows 1-2 unchanged:", np.array_equal(Om[:2], attention(Q, K, V_edit, keep)[0][:2]))
show("DOC03_causal_mask.png")

# %% [markdown]
# **What to notice.** Query 1 can read only key 1, so its output is exactly `v_1 = [1, 0]`. Row 2's weights are `[0.669762, 0.330238, 0]`. The future edit changes row 3 only.

# %% [markdown]
# ## Step 6: multi-head attention as split, attend, join
#
# This cell cuts width-4 tables into two heads of width 2, attends in each, joins, and mixes with `W^O`. Choose a positive integer `H` that divides `Dm` exactly.
#
# `lambda X: expression` creates a function that returns the expression's value when called with X. The assignment names it `split`; it performs the same calculation as:
#
# ```python
# def split(X):
#     return X.reshape(T, H, Dm // H).transpose(1, 0, 2)
# ```
#
# **Say it aloud:** "multi-head equals concat of the heads, times W O."
#
# **Predict first:** head 2 has all-zero queries. What are its weights?

# %%
Q4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=float)
K4 = np.array([[1, 1, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0]], dtype=float)
V4 = np.array([[1, 0, 3, 0], [0, 1, 0, 3], [2, 2, 0, 0]], dtype=float)
WO = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]], dtype=float)
H = 2  # <- edit me (1, 2 or 4)
T, Dm = Q4.shape
split = lambda X: X.reshape(T, H, Dm // H).transpose(1, 0, 2)
heads, weights = attention(split(Q4), split(K4), split(V4))
for h in range(H):
    print(f"head {h + 1} weights:\n", np.round(weights[h], 6))
C = heads.transpose(1, 0, 2).reshape(T, Dm)
print("joined C:\n", np.round(C, 6))
print("Y = C @ WO:\n", np.round(C @ WO, 6))
show("DOC03_multihead.png")

# %% [markdown]
# **What to notice.** With `H = 2`, head 2's weights are all `1/3` (every score is 0), so it averages; head 1 is the running example. With `H = 1` there is one head of width 4, and the result differs: the scale is `1/√4`, and the two halves no longer get separate weight tables.

# %% [markdown]
# ## Step 7: residual and layer normalisation
#
# This cell computes `LayerNorm(x + f(x))` on a width-4 row with the population variance.
#
# **Say it aloud:** "y equals layer norm of x plus f of x."
#
# **Predict first:** the residual sum is `[2, 0, 2, 2]`. What is its mean, and what is the normalised value of the second feature?

# %%
x = np.array([1.0, -1.0, 2.0, 0.0])  # <- edit me
W = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=float)
eps = 1e-5  # <- edit me
r = x + x @ W
c = r - r.mean()
n = c / np.sqrt((c * c).mean() + eps)
print("r =", r, " mean =", r.mean(), " population variance =", (c * c).mean())
print("normalised n =", np.round(n, 6), " mean(n^2) =", round(float((n * n).mean()), 6))
show("DOC03_layernorm.png")

# %% [markdown]
# **What to notice.** Mean 1.5, variance 0.75, and the second feature becomes `−1.732039`, almost `−√3`. Set `eps = 0.25` to see `mean(n²)` drop to `0.75/1.0 = 0.75`.

# %% [markdown]
# ## Step 8: the position-wise feed-forward block (equation (2))
#
# This cell applies `max(0, x W1 + b1) W2 + b2` to two rows and checks that swapping the rows swaps the outputs.
#
# **Say it aloud:** "F F N of x equals the maximum of zero and x W one plus b one, times W two, plus b two."
#
# **Predict first:** the tutorial's row `[1, −2]` gives `[2.5, 2.5]`. What does `[3, 1]` give?

# %%
X = np.array([[1.0, -2.0], [3.0, 1.0]])  # <- edit me
W1, b1 = np.eye(2), np.array([0.0, 1.0])
W2, b2 = np.array([[2.0, 3.0], [4.0, 5.0]]), np.array([0.5, -0.5])
ffn = lambda X: np.maximum(X @ W1 + b1, 0.0) @ W2 + b2
print("FFN(X) =", ffn(X).tolist())
print("swap rows -> outputs swap:", np.array_equal(ffn(X[::-1]), ffn(X)[::-1]))

# %% [markdown]
# **What to notice.** `[3, 1]` gives `[14.5, 18.5]`. The swap test is `True`: no row reads another.

# %% [markdown]
# ## Step 9: the learning-rate schedule (equation (3)), with a plot you can change
#
# This cell evaluates `lrate = d_model^(−0.5) · min(step^(−0.5), step · warmup^(−1.5))` at the three hand steps and plots the curve for your settings.
#
# **Say it aloud:** "l rate equals d model to the minus one half times the minimum of step to the minus one half and step times warmup to the minus three halves."
#
# **Predict first:** if you double `warmup`, where is the peak, and is it higher or lower?

# %%
d_model = 512  # <- edit me
warmup = 4000  # <- edit me


def lrate(step):
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


for step in (1, warmup, 4 * warmup):
    print(f"step {step:6d}: {lrate(step):.6e}")
steps = np.arange(1, 10 * warmup)
plt.figure(figsize=(8, 3.5))
plt.plot(steps, [lrate(s) for s in steps])
plt.axvline(warmup, ls="--", color="grey")
plt.xlabel("step")
plt.ylabel("learning rate")
plt.title(f"d_model={d_model}, warmup={warmup}: peak {lrate(warmup):.3e} at step {warmup}")
plt.show()
show("DOC03_lr_schedule.png")

# %% [markdown]
# **What to notice.** The peak is at `step = warmup` with height `(d_model · warmup)^(−0.5)`; doubling `warmup` moves it right and lowers it by the factor `1/√2`. At `4 · warmup` the rate is half the peak.

# %% [markdown]
# ## Step 10: Table 1, counted
#
# This cell compares the representative Table 1 terms `n² d` and `n d²`, then counts both attention products as `2n²d`. It excludes projections and softmax, so it does not compare full implementations.
#
# **Say it aloud:** "self-attention costs order n squared d; a recurrent layer costs order n d squared."
#
# **Predict first:** for `n = 50`, `d = 512`, which representative term is smaller, and what happens to the ratio when both attention products are counted?

# %%
n_tokens = 50  # <- edit me
d = 512  # <- edit me
print(f"representative term n^2 d = {n_tokens ** 2 * d:,}   recurrent n d^2 = {n_tokens * d ** 2:,}   ratio = {d / n_tokens:.2f}")
print(f"both attention products 2*n^2*d = {2 * n_tokens ** 2 * d:,}   recurrent/attention ratio = {d / (2*n_tokens):.2f}")
show("DOC03_table1_cost.png")

# %% [markdown]
# **What to notice.** The representative terms have ratio `d/n = 10.24` and cross at `n = d`. Counting both attention products gives ratio `d/(2n) = 5.12`, with a crossing at `n = d/2`. The figure plots only the representative terms. Try `n_tokens = 4096`.

# %% [markdown]
# ## Step 11: the investigation, the Jacobian norm against d_k
#
# This cell repeats the tutorial's investigation: the average Frobenius norm of the softmax Jacobian, unscaled and scaled.
#
# **Say it aloud:** "the Jacobian norm is the square root of the sum of the squared entries of p i times, delta i j minus p j."
#
# **Predict first:** by what factor does the unscaled norm fall from `d_k = 1` to `d_k = 1024`?

# %%
rng = np.random.default_rng(0)
eye = np.eye(8)
for d_k in (1, 4, 16, 64, 256, 1024):
    q = rng.standard_normal((2000, d_k))
    k = rng.standard_normal((2000, 8, d_k))
    s = np.einsum("nd,nkd->nk", q, k)
    norms = []
    for scores in (s, s / np.sqrt(d_k)):
        pw = np.exp(scores - scores.max(axis=1, keepdims=True))
        pw /= pw.sum(axis=1, keepdims=True)
        J = pw[:, :, None] * (eye[None] - pw[:, None, :])
        norms.append(np.sqrt((J ** 2).sum(axis=(1, 2))).mean())
    print(f"d_k={d_k:5d}: unscaled {norms[0]:.4f}  scaled {norms[1]:.4f}")
show("DOC03_scaling.png")

# %% [markdown]
# **What to notice.** The same numbers as the tutorial: unscaled from 0.3500 to 0.0442, about one eighth; scaled stays between 0.35 and 0.37. These are softmax Jacobian norms, not measurements of learning speed. A larger change in the scaled norm would reject the extra prediction about this statistic, not the variance calculation: equal score variance need not give identical softmax statistics.

# %% [markdown]
# ## Try it 1
#
# One query `q = [2, 0]`, keys `[1, 0]` and `[0, 1]`, values `[4]` and `[0]`. Compute the output on paper (tutorial, More practice, problem 1), then run.
#
# **Predict first:** a number between 0 and 4. Closer to which end?

# %%
out, wts = attention(np.array([[2.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[4.0], [0.0]]))
print("weights:", np.round(wts, 6), " output:", round(float(out[0, 0]), 6))

# %% [markdown]
# **Worked answer.** Scores `2/√2 ≈ 1.414214` and 0; exponentials `4.113250` and 1; weights `0.804430` and `0.195570`; output `4 · 0.804430 = 3.217720` from the rounded weight; using the unrounded weight gives `≈ 3.217719`, closer to 4.

# %% [markdown]
# ## Try it 2
#
# For `D = 8`, compute `PE(2, 2)` and `PE(2, 3)` (problem 2).
#
# **Predict first:** which frequency belongs to channels 2 and 3?

# %%
print([round(v, 6) for v in pe_row(2, 8)])
print("frequencies:", [1 / 10000 ** (2 * i / 8) for i in range(4)])

# %% [markdown]
# **Worked answer.** Channels 2 and 3 are pair `i = 1`, frequency `1/10000^(1/4) = 0.1`; the angle is 0.2; `sin(0.2) ≈ 0.198669`, `cos(0.2) ≈ 0.980067`.

# %% [markdown]
# ## Try it 3
#
# Show by computation that adding the same vector to every key leaves the weights unchanged, while the specified one-key edit changes them (problem 7). Then test distinct shifts whose dot products with a fixed query are equal.
#
# **Predict first:** the largest change in each case. Can shifts along the second coordinate change a dot product with `[1, 0]`?

# %%
c_shift = np.array([5.0, -3.0])  # <- edit me
print("all keys moved: largest change below 1e-12:", bool(np.abs(attention(Q, K, V)[1] - attention(Q, K + c_shift, V)[1]).max() < 1e-12))
K_one = K.copy()
K_one[2] += [1.0, 0.0]
print("one key moved :", round(float(np.abs(attention(Q, K, V)[1] - attention(Q, K_one, V)[1]).max()), 6))
q_fixed = np.array([[1.0, 0.0]])
k_fixed = np.array([[1.0, 0.0], [0.0, 1.0]])
shifts = np.array([[0.0, 1.0], [0.0, 2.0]])
v_fixed = np.eye(2)
print("distinct shifts, same weights:", np.array_equal(attention(q_fixed, k_fixed, v_fixed)[1],
                                                        attention(q_fixed, k_fixed + shifts, v_fixed)[1]))

# %% [markdown]
# **Worked answer.** Moving every key by c adds `q_i · c / √d_k` to every score of row i, a constant per row, so the softmax is unchanged (the first comparison prints True: `1e-12` is well above the roughly `1e-16` float64 residue for these inputs and far below the one-key change). This one-key edit changes the weights (second number about 0.17). Different shifts need not do so: the last example keeps dot products `[1, 0]` and prints `True`. For each query, equal added dot products across the allowed keys suffice; the shift vectors need not be identical.

# %% [markdown]
# ## Try it 4
#
# Find the error: a normalisation that divides by the sample standard deviation (`ddof=1`). Compare with the population version on `r = [2, 0, 2, 2]`.
#
# **Predict first:** by what factor are the wrong values too small?

# %%
rr = np.array([2.0, 0.0, 2.0, 2.0])
wrong = (rr - rr.mean()) / np.sqrt(np.var(rr, ddof=1) + 1e-5)
right = (rr - rr.mean()) / np.sqrt(np.var(rr) + 1e-5)
print("wrong:", np.round(wrong, 6), " right:", np.round(right, 6), " ratio:", round(float(wrong[0] / right[0]), 6))

# %% [markdown]
# **Worked answer.** The sample variance divides by `D − 1 = 3` instead of 4, so it is `4/3` times larger, and each nonzero normalised value is multiplied by `sqrt((0.75 + 1e-5)/(1 + 1e-5)) ≈ 0.866027` (six decimal places). The factor is exactly `√(3/4)` only with epsilon zero. The paper's layer normalisation and PyTorch's `LayerNorm` divide by D.

# %% [markdown]
# ## Try it 5
#
# Evaluate equation (3) at step 8000 for `d_model = 512`, `warmup = 4000`, by hand, then check.
#
# **Predict first:** above or below half the peak?

# %%
d_model, warmup = 512, 4000
print(f"lrate(8000) = {lrate(8000):.6e}   peak = {lrate(4000):.6e}   ratio = {lrate(8000) / lrate(4000):.6f}")

# %% [markdown]
# **Worked answer.** After the peak, `lrate = 512^(−0.5) · 8000^(−0.5) = 1/√(4,096,000) ≈ 4.941059·10⁻⁴`. The ratio to the peak is `√(4000/8000) = 1/√2 ≈ 0.707107`: above half the peak, because half is reached only at step 16000.
