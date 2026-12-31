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
# # Prereq NN08 workbench: initialisation and signal propagation
#
# Companion to [neural-network chapter 08](../../prereq/research/neural_networks/08_initialization_and_signal_propagation.md). It follows the chapter's order: one layer and its shapes; mean, second moment and variance; the second moment of one unit's output; two equal units; the uniform bound and the published rules; one coordinate against the whole vector; the factor of one half for ReLU; a signal watched forward and backward through 30 layers; singular values of a product; spread within units and between units.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** under a minute. The notebook uses the standard library, NumPy, SymPy and Matplotlib. It writes only into a temporary folder. The chapter's PyTorch measurements are in the chapter's snippets, not here.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the chapter's figures into a temporary folder, and defines `show`, which displays one of them.
#
# **Say it aloud:** "make draws every figure of the chapter into the folder it is given and returns the paths."
#
# **Predict first:** how many figures does the chapter show?

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN08.py"
spec = importlib.util.spec_from_file_location("fNN08", script)
fNN08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN08)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN08_"))
figure_paths = {p.name: p for p in fNN08.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


# %% [markdown]
# **What to notice.** Five figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: one layer and its shapes
#
# The cell computes `z = h W + b` for one row with explicit loops and with `@`, then for a batch.
#
# **Say it aloud:** "W has shape n-in by n-out; column j holds the weights entering unit j."
#
# **Predict first:** for `B = 64` rows and a 16-to-32 layer, what are the shapes of `W`, of `Z`, and how many parameters are there?

# %%
h = np.array([1.0, 2.0])                      # <- edit me
W = np.array([[1.0, 0.0, -1.0],
              [2.0, 1.0, 0.0]])               # <- edit me
b = np.array([0.0, 1.0, 0.0])

for j in range(W.shape[1]):
    total = sum(h[i] * W[i, j] for i in range(W.shape[0]))
    print(f"unit {j + 1}: weighted sum {total:5.1f}  plus bias {b[j]:3.1f}  = {total + b[j]:5.1f}")
print("h @ W + b =", h @ W + b)

B, n_in, n_out = 64, 16, 32                   # <- edit me
rng = np.random.default_rng(7)
W_big = rng.uniform(-0.25, 0.25, (n_in, n_out))
H = np.random.default_rng(0).standard_normal((B, n_in))
print("H", H.shape, " W", W_big.shape, " Z", (H @ W_big).shape, "  parameters:", W_big.size + n_out)

# %% [markdown]
# **What to notice.** Each output is a sum of `n_in` products. `Z` has one row per example and one column per unit; there are `16·32 + 32 = 544` parameters. The fan-in is the first axis of `W` in this layout.

# %% [markdown]
# ## Step 2: mean, second moment, variance
#
# The cell computes the three numbers for a finite law exactly, and for a list of recorded numbers.
#
# **Say it aloud:** "v equals q minus mu squared."
#
# **Predict first:** for the values 0 and 2 with equal probability, what are `mu`, `q` and `v`? Which of the three changes when 1 is subtracted from each value?

# %%
values = [Fraction(0), Fraction(2)]           # <- edit me: equally likely values


def moments(xs):
    mu = sum(xs) / len(xs)
    q = sum(x * x for x in xs) / len(xs)
    return mu, q, q - mu * mu


print("mu, q, v:", [str(m) for m in moments(values)])
print("after centring:", [str(m) for m in moments([x - moments(values)[0] for x in values])])
data = np.array([1.0, 2.0, 3.0, 6.0])         # <- edit me
print("data: mean", data.mean(), " second moment", (data ** 2).mean(), " variance", data.var(),
      " RMS", round(float(np.sqrt((data ** 2).mean())), 4), " standard deviation", round(float(data.std()), 4))

# %% [markdown]
# **What to notice.** `(1, 2, 1)`, and after centring `(0, 1, 1)`: centring keeps the variance and lowers the second moment by `mu²`. For the data, RMS 3.54 and standard deviation 1.87 differ because the mean is not zero.

# %% [markdown]
# ## Step 3: the second moment of one unit's output
#
# First exactly, for two inputs that are always equal, under three weight laws. Then by sampling with many inputs, where you choose the fan-in, the weight variance and the input mean.
#
# **Say it aloud:** "the expectation of Z squared equals v-W times the sum of the input second moments; the cross terms vanish because the weights are centred and uncorrelated."
#
# **Predict first:** with 100 inputs of variance 1 and mean 1, and weight variance 0.02, is `E[Z²]` equal to 2 or to 4?

# %%
half, quarter = Fraction(1, 2), Fraction(1, 4)
inputs = [((0, 0), half), ((2, 2), half)]


def second_moment(weight_law):
    return sum(p_w * p_h * (w1 * h1 + w2 * h2) ** 2 for (w1, w2), p_w in weight_law for (h1, h2), p_h in inputs)


print("independent centred weights:", second_moment([((a, c), quarter) for a, c in product([-half, half], repeat=2)]))
print("one shared weight:          ", second_moment([((a, a), half) for a in (-half, half)]))
print("weights 0 or 1 (not centred):", second_moment([((a, c), quarter) for a, c in product([Fraction(0), Fraction(1)], repeat=2)]))

n_in = 100          # <- edit me
v_W = 0.02          # <- edit me
input_mean = 1.0    # <- edit me
draws = 100000
rng = np.random.default_rng(0)
H = input_mean + 0.6 * rng.standard_normal((draws, 1)) + 0.8 * rng.standard_normal((draws, n_in))
W = rng.standard_normal((draws, n_in)) * math.sqrt(v_W)
Z = (W * H).sum(axis=1)
q_H = (H ** 2).mean()
print(f"q_H = {q_H:.3f}   measured E[Z^2] = {(Z ** 2).mean():.3f}   n_in * v_W * q_H = {n_in * v_W * q_H:.3f}")
show("NN08_fan_in_rule.png")

# %% [markdown]
# **What to notice.** Exactly 1, 2 and 3: among these three cases, the formula `v_W × 4 = 1` holds for the centred independent weights. More generally, centred pairwise uncorrelated weights independent of the input vector suffice, even though the two inputs are fully dependent. In the sample, `E[Z²]` is about 4, not 2: the formula uses the second moment `q_H = v_H + mean²`, not the variance. Set `input_mean = 0.0` and it becomes 2. The figure shows the output growing in proportion to the fan-in at a fixed weight variance, and staying level when the variance is `1/n`.

# %% [markdown]
# ## Step 4: two equal units stay equal
#
# A tanh hidden layer of four units is trained on four XOR rows from equal columns, then from random columns. Here `tanh(z) = (exp(z) − exp(−z))/(exp(z) + exp(−z))`; its derivative is `1 − tanh(z)²`. With cached activations `Hh`, the slope is `1 − Hh*Hh`. Biases, outgoing coefficients and update rules match across units.
#
# The objective is `L = (1/(2B)) Σ_b (o_b − y_b)²`, with `o = Hh @ c` and B example rows. Differentiating gives `∂L/∂o_b = (o_b − y_b)/B`, which explains the division by `len(y)` in `d_o`. Parameter gradients sum those contributions without another division.
#
# **Say it aloud:** "units with matching incoming weights, biases, outgoing coefficients, update states and operations receive equal gradients, so one update leaves them equal."
#
# **Predict first:** after 200 steps from equal columns, are the four columns of `W` still equal?

# %%
steps = 200         # <- edit me
start_value = 0.5   # <- edit me


def train(W, steps, rate=0.1):
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    W, b, c = W.copy(), np.full(4, 0.25), np.full(4, 0.2)
    for _ in range(steps):
        Hh = np.tanh(X @ W + b)
        d_o = (Hh @ c - y) / len(y)
        d_Z = np.outer(d_o, c) * (1 - Hh * Hh)
        c -= rate * (Hh.T @ d_o)
        W -= rate * (X.T @ d_Z)
        b -= rate * d_Z.sum(axis=0)
    return W


equal = train(np.full((2, 4), start_value), steps)
print("equal start:  columns still equal:", np.allclose(equal, equal[:, :1]), "  one column:", np.round(equal[:, 0], 4))
random_start = train(np.random.default_rng(0).uniform(-0.5, 0.5, (2, 4)), steps)
print("random start: columns still equal:", np.allclose(random_start, random_start[:, :1]))
print(np.round(random_start, 4))

# %% [markdown]
# **What to notice.** From equal columns the four units are still one unit repeated, whatever `steps` is. From random columns they differ. Random draws are one way to avoid identical-unit symmetry. Distinct deterministic columns can also avoid it; for identity activation, zero biases and `W = I`, input `(1,0)` gives distinct outputs `(1,0)`.

# %% [markdown]
# ## Step 5: a bound, a variance, and the rules
#
# The cell integrates the uniform density symbolically, then prints the published rules for a layer of your choosing.
#
# **Say it aloud:** "a uniform on minus a to a has variance a squared over three; Glorot's variance is two divided by the sum of n-in and n-out; He's is two over n-in."
#
# **Predict first:** for a 300-to-100 layer, which rule gives the largest weights, and what is the forward factor `n_in × v_W` of a uniform bound `1/sqrt(n_in)`?

# %%
a, u = sp.symbols("a u", positive=True)
print("second moment of a uniform on [-a, a]:", sp.integrate(u ** 2 / (2 * a), (u, -a, a)))

n_in, n_out = 300, 100                        # <- edit me
rules = {"bound 1/sqrt(n_in)": 1 / (3 * n_in), "fan-in": 1 / n_in, "fan-out": 1 / n_out,
         "Glorot": 2 / (n_in + n_out), "He": 2 / n_in}
rng = np.random.default_rng(0)
for name, v in rules.items():
    bound = math.sqrt(3 * v)
    sample = rng.uniform(-bound, bound, (n_in, n_out))
    print(f"{name:20s} v_W = {v:.6f}  std = {math.sqrt(v):.5f}  bound = {bound:.5f}"
          f"  F = {n_in * v:.3f}  R = {n_out * v:.3f}  measured n_in*var = {n_in * sample.var():.3f}")
show("NN08_uniform_bound.png")

# %% [markdown]
# **What to notice.** `a**2/3`. The fan-out rule gives the largest weights here because `n_out` is the smaller fan. The bound `1/sqrt(n_in)`, which is the default of `torch.nn.Linear`, has weight contribution 1/3; a default nonzero bias adds its own second moment. Glorot's `F` and `R` lie on either side of one; set `n_out = n_in` and both become one.

# %% [markdown]
# ## Step 6: one coordinate against the whole vector
#
# The cell measures, over many drawn 8-to-2 matrices, the second moment of one output coordinate and the ratio of expected squared lengths, forward and backward.
#
# **Say it aloud:** "per coordinate the forward factor is n-in times v-W; for the squared length it is n-out times v-W."
#
# **Predict first:** with Glorot's variance 1/5, the forward coordinate factor is 8/5. Is the output vector longer or shorter than the input vector on average?

# %%
n_in, n_out = 8, 2                            # <- edit me
draws = 200000
v_W = 2 / (n_in + n_out)
bound = math.sqrt(3 * v_W)
rng = np.random.default_rng(0)
W = rng.uniform(-bound, bound, (draws, n_in, n_out))
H = rng.choice([-1.0, 1.0], (draws, n_in))
Z = np.einsum("di,dio->do", H, W)
Q = rng.choice([-1.0, 1.0], (draws, n_out))
G = np.einsum("do,dio->di", Q, W)
print(f"forward:  coordinate {np.mean(Z ** 2):.3f} (n_in v_W = {n_in * v_W:.3f})   squared length ratio"
      f" {np.mean((Z ** 2).sum(1)) / n_in:.3f} (n_out v_W = {n_out * v_W:.3f})")
print(f"backward: coordinate {np.mean(G ** 2):.3f} (n_out v_W = {n_out * v_W:.3f})   squared length ratio"
      f" {np.mean((G ** 2).sum(1)) / n_out:.3f} (n_in v_W = {n_in * v_W:.3f})")

# %% [markdown]
# **What to notice.** Each output coordinate is larger (1.6) and the output vector is shorter (ratio 0.4), because two coordinates replace eight. Backward the two numbers swap.

# %% [markdown]
# ## Step 7: ReLU keeps half of the second moment
#
# The cell applies `max(0, z)` to a finite symmetric law exactly, and to samples.
#
# **Say it aloud:** "for a preactivation that is symmetric about zero, the expectation of ReLU of Z squared is half the expectation of Z squared."
#
# **Predict first:** is the ratio still one half when the sample has mean 1?

# %%
symmetric = [Fraction(v) for v in (-2, -1, 1, 2)]     # <- edit me: keep it symmetric, or break it on purpose
relu = [max(Fraction(0), v) for v in symmetric]
q_z = sum(v * v for v in symmetric) / len(symmetric)
q_relu = sum(v * v for v in relu) / len(relu)
print("E[Z^2] =", q_z, "  E[ReLU(Z)^2] =", q_relu, "  ratio", q_relu / q_z, "  mean of ReLU(Z) =", sum(relu) / len(relu))
shift = 1.0                                           # <- edit me
rng = np.random.default_rng(0)
for name, z in (("normal, mean 0", rng.standard_normal(500000)), (f"normal, mean {shift}", shift + rng.standard_normal(500000))):
    print(f"{name:18s} ratio {(np.maximum(z, 0) ** 2).mean() / (z ** 2).mean():.4f}")

# %% [markdown]
# **What to notice.** Exactly 1/2 for the symmetric law, and the ReLU output has a nonzero mean (3/4), so its variance is not half of anything simple. With a shifted sample the ratio is far from 1/2: the symmetry assumption matters, and a nonzero bias breaks it.

# %% [markdown]
# ## Step 8: a signal through 30 layers, forward and backward
#
# The cell uses the chapter's `propagate` function from the figure script, for scales `n × v_W` and an activation of your choosing, prints the sizes, and plots both directions.
#
# **Say it aloud:** "a per-layer factor compounds as a power of the depth; on a logarithmic axis that is a straight line."
#
# **Predict first:** for ReLU and `n × v_W = 1`, the RMS is multiplied by about 0.707 per layer. What is it after 30 layers? Which scale gives a level line?

# %%
activation = "relu"                 # <- edit me: "relu" or "tanh"
scales = [1.0, 2.0, 4.0]            # <- edit me: values of n * v_W
depth, width = 30, 256              # <- edit me

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for scale, marker in zip(scales, "os^Dv"):
    forward, backward = fNN08.propagate(activation, scale, depth=depth, width=width)
    print(f"n*v_W = {scale}: forward RMS at the last layer {forward[-1]:.3g}   backward RMS at layer 0 {backward[0]:.3g}")
    axes[0].plot(range(depth + 1), forward, marker=marker, markevery=3, label=f"n·v_W = {scale}")
    axes[1].plot(range(depth + 1), backward, marker=marker, markevery=3, label=f"n·v_W = {scale}")
for ax, title in zip(axes, ("forward: RMS of the activations", "backward: RMS of the sensitivity")):
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_title(f"{activation}, {title}")
    ax.grid(True, alpha=0.3)
    ax.legend()
axes[0].set_ylabel("RMS (logarithmic scale)")
plt.show()
show("NN08_forward_30_layers.png")
show("NN08_backward_30_layers.png")

# %% [markdown]
# **What to notice.** For ReLU: `n × v_W = 1` falls to about `4·10⁻⁵` (the prediction `2⁻¹⁵` is `3·10⁻⁵`), 2 stays near one, 4 grows to about `5·10⁴`, and the backward panel mirrors the forward one. Now set `activation = "tanh"` and `scales = [0.25, 1.0, 4.0]`: the scale 4 is flat forward, because tanh saturates, and grows backward. A flat forward curve is not proof of health.

# %% [markdown]
# ## Step 9: singular values of a product
#
# The cell multiplies independent Gaussian square matrices with `n × v_W = 1` and prints the largest, median and smallest singular value of the product.
#
# **Say it aloud:** "the mean squared gain can be one while most directions are almost erased."
#
# **Predict first:** after 30 matrices, is the median singular value closer to 1 or to 0.00001?

# %%
n = 64                              # <- edit me
depths_to_print = (1, 5, 30)        # <- edit me
rng = np.random.default_rng(0)
running = np.eye(n)
for depth in range(1, max(depths_to_print) + 1):
    running = (rng.standard_normal((n, n)) / math.sqrt(n)) @ running
    if depth in depths_to_print:
        s = np.linalg.svd(running, compute_uv=False)
        print(f"product of {depth:2d}: largest {s.max():.3g}  median {np.median(s):.3g}  smallest {s.min():.3g}"
              f"  mean squared {np.mean(s ** 2):.3f}")
show("NN08_singular_values_depth.png")

# %% [markdown]
# **What to notice.** The largest singular value stays of order one while the median falls to about `2·10⁻⁵`. This Gaussian product treats directions very differently, despite unit expected squared gain per layer. The ensemble mean squared gain is 1, but this one draw does not measure how often large-gain draws occur. Random signed permutation matrices give a counterexample to a general claim: each satisfies `WᵀW = I`, and every product has all singular values equal to 1.

# %% [markdown]
# ## Step 10: spread within units and between units
#
# The logistic sigmoid is `σ(z) = 1/(1 + exp(−z))`; its slope is `σ(z)(1 − σ(z))`. The cell passes paired inputs through sigmoid layers and splits the pooled variance of the activations into the part across examples and the part between unit means.
#
# **Say it aloud:** "pooled variance equals the mean within-unit variance plus the variance of the unit means."
#
# **Predict first:** at layer 12, which part carries the pooled variance?

# %%
layers_total = 12                   # <- edit me
units = 16                          # <- edit me
rng = np.random.default_rng(0)
X = rng.standard_normal((32, units))
H = np.vstack([X, -X])
bound = math.sqrt(6 / (units + units))
print("layer   pooled      within      between")
for layer in range(1, layers_total + 1):
    H = 1 / (1 + np.exp(-(H @ rng.uniform(-bound, bound, (units, units)))))
    if layer in (1, 2, 4, layers_total):
        print(f"{layer:5d}   {H.var():.3e}   {H.var(axis=0).mean():.3e}   {H.mean(axis=0).var():.3e}")

# %% [markdown]
# **What to notice.** At layer 1 all the spread is across examples. By layer 12 the within-unit part is of order `10⁻¹⁶`: input differences are strongly contracted but remain nonzero. The pooled variance is dominated by differences between unit means. Report the within-unit part when the claim is about the input's signal.

# %% [markdown]
# ## Try it 1
#
# A layer has 784 inputs and 128 outputs. Compute, for Glorot's rule and for He's rule, the weight variance, the standard deviation and the uniform bound. Work it by hand, then run the answer.

# %%
n_in_1, n_out_1 = 784, 128
for name, v in (("Glorot", 2 / (n_in_1 + n_out_1)), ("He", 2 / n_in_1)):
    print(f"{name:7s} variance {v:.6f}  std {math.sqrt(v):.5f}  bound {math.sqrt(3 * v):.5f}")

# %% [markdown]
# **Worked answer.** Glorot: `2/912 ≈ 0.002193`, standard deviation 0.04683, bound `sqrt(6/912) ≈ 0.08111`. He: `2/784 ≈ 0.002551`, standard deviation 0.05051, bound `sqrt(6/784) ≈ 0.08748`. The bound is `sqrt(3)` times the standard deviation in both cases.

# %% [markdown]
# ## Try it 2
#
# Ten ReLU layers of equal width use a uniform bound `1/sqrt(n)` and no biases. Predict the RMS after ten layers for an input of RMS 1, then measure it.

# %%
rng = np.random.default_rng(0)
width_2 = 256
H2 = rng.standard_normal((128, width_2))
for _ in range(10):
    H2 = np.maximum(H2 @ rng.uniform(-1 / math.sqrt(width_2), 1 / math.sqrt(width_2), (width_2, width_2)), 0)
print(f"predicted (1/6)^5 = {(1 / 6) ** 5:.3g}   measured {math.sqrt((H2 ** 2).mean()):.3g}")

# %% [markdown]
# **Worked answer.** The variance is `(1/n)/3`, so `n × v_W = 1/3`; ReLU halves it: `1/6` per layer in second moment. After ten layers the RMS is `(1/6)^5 ≈ 1.29·10⁻⁴`. The measurement is within a factor of about 1.5 of that, which is the fluctuation of one draw compounded over ten layers.

# %% [markdown]
# ## Try it 3
#
# For `J1 = [[1, 2], [0, 1]]` and `J2 = [[1, 0], [3, 1]]`, compute the JVP of `J2 J1` with `v = (1, 1)`, the VJP with `q = (1, −1)`, and show that the wrong order gives a different JVP.

# %%
J1 = np.array([[1, 2], [0, 1]])
J2 = np.array([[1, 0], [3, 1]])
v3, q3 = np.array([1, 1]), np.array([1, -1])
J = J2 @ J1
print("J2 @ J1 =", J.tolist(), "  JVP:", (J @ v3).tolist(), "  VJP:", (J.T @ q3).tolist())
print("q.(Jv) =", int(q3 @ (J @ v3)), "  (J^T q).v =", int((J.T @ q3) @ v3))
print("wrong order JVP:", ((J1 @ J2) @ v3).tolist())

# %% [markdown]
# **Worked answer.** `J1 v = (3, 1)`, then `J2 (3, 1) = (3, 10)`: the JVP. `J2ᵀ q = (1 − 3, −1) = (−2, −1)`, then `J1ᵀ (−2, −1) = (−2, −4 − 1) = (−2, −5)`: the VJP. Both pairings give `3 − 10 = −7` and `−2 − 5 = −7`. The wrong order gives `(9, 4)`.

# %% [markdown]
# ## Try it 4
#
# Two units over three examples take the values `(1, 2, 3)` and `(10, 10, 10)`. Split the pooled variance into its within-unit and between-unit parts.

# %%
table = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]])
print("pooled", round(table.var(), 4), "  within", round(table.var(axis=0).mean(), 4), "  between", round(table.mean(axis=0).var(), 4))

# %% [markdown]
# **Worked answer.** Unit means 2 and 10; unit variances `2/3` and 0; mean within-unit variance `1/3`. The unit means have mean 6 and variance `(16 + 16)/2 = 16`. Pooled variance `16 + 1/3 ≈ 16.3333`. Almost all the pooled spread is the offset between the two units.

# %% [markdown]
# ## Try it 5
#
# A leaky ReLU returns `z` for positive `z` and `alpha × z` otherwise. For a symmetric preactivation, what factor multiplies the second moment, and what weight variance keeps the per-layer factor at one? Check for `alpha = 0.2` and width 256 through 30 layers.

# %%
alpha = 0.2
rng = np.random.default_rng(0)
z5 = rng.standard_normal(500000)
print(f"measured factor {(np.where(z5 > 0, z5, alpha * z5) ** 2).mean() / (z5 ** 2).mean():.4f}   (1 + alpha^2)/2 = {(1 + alpha ** 2) / 2:.4f}")
width_5 = 256
H5 = rng.standard_normal((128, width_5))
for _ in range(30):
    Z5 = H5 @ (rng.standard_normal((width_5, width_5)) * math.sqrt(2 / ((1 + alpha ** 2) * width_5)))
    H5 = np.where(Z5 > 0, Z5, alpha * Z5)
print(f"RMS after 30 layers with variance 2 / ((1 + alpha^2) n): {math.sqrt((H5 ** 2).mean()):.3f}")

# %% [markdown]
# **Worked answer.** The positive half contributes `½E[Z²]` and the negative half `alpha² × ½E[Z²]`, so the factor is `(1 + alpha²)/2 = 0.52`. The per-layer factor `n × v_W × (1 + alpha²)/2` is one when `v_W = 2 / ((1 + alpha²) n)`. With that variance the RMS after 30 layers is of order one.
