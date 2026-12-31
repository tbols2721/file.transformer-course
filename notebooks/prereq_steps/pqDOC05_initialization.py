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
# # Document 05 workbench: initialization and signal propagation (Glorot and Bengio 2010; He et al. 2015)
#
# Companion to the [initialization tutorial](../../prereq/documents/05_initialization/TUTORIAL.md). It follows the tutorial's order: a product of gains, the variance of one unit (exactly, over all outcomes), the uniform bound, fan-in and fan-out, depth products, He's factor one half, the 30-layer measurement, the reverse pass, and the investigation of Glorot and Bengio's average singular values.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** under a minute. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the tutorial's figure script by its file path, and draws all of its figures into a temporary folder.
#
# **Say it aloud:** "figure paths is the dictionary from file name to path of everything make drew."
#
# **Predict first:** how many figures does the tutorial show?

# %%
import importlib.util
import itertools
import math
import shutil
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC05.py"
spec = importlib.util.spec_from_file_location("fDOC05", script)
fDOC05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC05)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC05_"))
figure_paths = {p.name: p for p in fDOC05.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice:** eight figures. The cells below show each one at the point of the tutorial where it belongs.

# %% [markdown]
# ## Step 1: a product of local gains (section 1)
#
# Each layer multiplies the size of a signal by a factor beta. This cell multiplies the factors and prints the total after 10, 20 and 30 layers.
#
# **Say it aloud:** "total is assigned total times beta, thirty times."
#
# **Predict first:** with beta = 0.9, is the signal after 30 layers closer to 0.7 or to 0.04?

# %%
beta = 0.9          # <- edit me
depth = 30          # <- edit me
total = 1.0
for layer in range(1, depth + 1):
    total *= beta
    if layer % 10 == 0:
        print(f"after {layer:2d} layers: total gain = {total:.4e}")
print("additive reasoning would claim a remaining", round(1 - depth * (1 - beta), 3))
display(Image(filename=str(figure_paths["DOC05_gain_powers.png"])))

# %% [markdown]
# **What to notice:** 0.9 per layer leaves about 4 percent after 30 layers. Additive reasoning gives a negative size, which is impossible. On the log axis every constant gain is a straight line.

# %% [markdown]
# ## Step 2: the variance of one unit, exactly (section 5)
#
# This cell lists all 64 equally likely outcomes of three weights in {-1/2, 1/2} and three inputs in {-1, 1}, and computes E[Z] and E[Z^2] with exact fractions.
#
# **Say it aloud:** "E of Z squared equals n times v times q: three times one quarter times one."
#
# **Predict first:** what is E[Z^2]? What happens to it if you change the input values to {0, 2}?

# %%
weight_values = [Fraction(-1, 2), Fraction(1, 2)]   # <- edit me
input_values = [-1, 1]                              # <- edit me (try [0, 2])
n_inputs = 3                                        # <- edit me (1 to 4 is quick)
counts = Counter()
for w in itertools.product(weight_values, repeat=n_inputs):
    for h in itertools.product(input_values, repeat=n_inputs):
        counts[sum(wi * hi for wi, hi in zip(w, h))] += 1
total_outcomes = sum(counts.values())
EZ = sum(Fraction(c, total_outcomes) * z for z, c in counts.items())
EZ2 = sum(Fraction(c, total_outcomes) * z * z for z, c in counts.items())
v = sum(Fraction(1, len(weight_values)) * w * w for w in weight_values)
q = sum(Fraction(1, len(input_values)) * h * h for h in input_values)
print("outcomes:", total_outcomes, "  E[Z] =", EZ, "  E[Z^2] =", EZ2, "  n v q =", n_inputs * v * q)
print("Var(Z) =", EZ2 - EZ ** 2)
display(Image(filename=str(figure_paths["DOC05_variance_sum.png"])))

# %% [markdown]
# **What to notice:** with centered inputs E[Z^2] = 3/4 = n v q. With inputs {0, 2}, q becomes 2 and E[Z^2] doubles, while the inputs' variance (1) did not change: the formula needs the second moment. The cross terms vanished because the weights have mean zero and are independent, not because the inputs are.

# %% [markdown]
# ## Step 3: from a variance to a uniform bound (section 6)
#
# SymPy integrates w^2/(2a) from -a to a and solves for the bound that gives a wanted variance. Then the cell evaluates Glorot and Bengio's equations (1) and (16) at a width you choose.
#
# **Say it aloud:** "the variance of a uniform on minus a to a is a squared over three, so the bound is root three v."
#
# **Predict first:** for equation (1), does n Var(W) depend on n?

# %%
a_sym, v_sym = sp.symbols("a v", positive=True)
w_sym = sp.symbols("w", real=True)
second_moment = sp.integrate(w_sym ** 2 / (2 * a_sym), (w_sym, -a_sym, a_sym))
print("E[W^2] =", second_moment, "   bound for variance v:", sp.solve(sp.Eq(second_moment, v_sym), a_sym))
width = 16          # <- edit me
for name, bound in (("eq. (1) ", 1 / math.sqrt(width)), ("eq. (16)", math.sqrt(6 / (2 * width)))):
    print(f"{name}: bound {bound:.4f}, Var {bound ** 2 / 3:.6f}, n Var {width * bound ** 2 / 3:.4f}")
display(Image(filename=str(figure_paths["DOC05_uniform_bound.png"])))

# %% [markdown]
# **What to notice:** equation (1) always gives n Var = 1/3 (Glorot and Bengio's equation 15); equation (16) at equal widths gives 1. The standard deviation is the bound divided by root three. The bound and wanted variance are positive; the integration variable is real because its interval includes negative values.

# %% [markdown]
# ## Step 4: fan-in, fan-out and the compromise (section 7)
#
# The cell computes the forward factor n_in v and the backward factor n_out v for three rules, then samples many weight matrices to check the compromise.
#
# **Say it aloud:** "Glorot's variance is two over n in plus n out; the forward factor is n in times v, the backward factor n out times v."
#
# **Predict first:** for 16 to 32, which factor is above one under Glorot's rule?

# %%
n_in, n_out = 16, 32    # <- edit me
for name, var in (("1/n_in", Fraction(1, n_in)), ("1/n_out", Fraction(1, n_out)),
                  ("2/(n_in+n_out)", Fraction(2, n_in + n_out))):
    print(f"v = {name:15s} = {str(var):6s} forward {str(n_in * var):5s} backward {n_out * var}")
rng = np.random.default_rng(0)
var = 2 / (n_in + n_out)
bound = math.sqrt(3 * var)
fwd, bwd = [], []
for draw in range(300):
    W = rng.uniform(-bound, bound, (n_in, n_out))
    fwd.append(np.mean((rng.standard_normal((64, n_in)) @ W) ** 2))
    bwd.append(np.mean((rng.standard_normal((64, n_out)) @ W.T) ** 2))
print("sampled forward factor", round(float(np.mean(fwd)), 3), " sampled backward factor", round(float(np.mean(bwd)), 3))
display(Image(filename=str(figure_paths["DOC05_fan_factors.png"])))

# %% [markdown]
# **What to notice:** at 16 to 32 the compromise gives 2/3 forward and 4/3 backward; neither is one, and no single variance makes both one. All rules agree when n_in = n_out.

# %% [markdown]
# ## Step 5: depth products in a linear network (section 8)
#
# A linear network of `depth` maps. The cell prints, at a few maps, the activation second moment, the back-propagated gradient second moment and the single-example weight-gradient second moment.
#
# **Say it aloud:** "the weight gradient of map l is H sub l times G sub l-plus-one; their depths add to L minus one, whatever l is."
#
# **Predict first:** with n Var = 1/3, which of the three is the same at every map?

# %%
n, B, depth = 128, 256, 30      # <- edit me
nvar = 1 / 3                    # <- edit me (try 1.0)
rng = np.random.default_rng(0)
bound = math.sqrt(3 * nvar / n)
Ws = [rng.uniform(-bound, bound, (n, n)) for _ in range(depth)]
H = [rng.standard_normal((B, n))]
for W in Ws:
    H.append(H[-1] @ W)
G = [None] * (depth + 1)
G[depth] = rng.standard_normal((B, n))
for l in range(depth - 1, -1, -1):
    G[l] = G[l + 1] @ Ws[l].T
for l in sorted({0, depth // 3, 2 * depth // 3, depth - 1}):
    wg = np.mean(np.mean(H[l] ** 2, axis=1) * np.mean(G[l + 1] ** 2, axis=1))
    print(f"map {l + 1:2d}: E[H^2] {np.mean(H[l] ** 2):.2e}  E[G^2] {np.mean(G[l + 1] ** 2):.2e}  E[dW^2] {wg:.2e}")
print("prediction for E[dW^2]:", f"{nvar ** (depth - 1):.2e}")
display(Image(filename=str(figure_paths["DOC05_linear_depth.png"])))

# %% [markdown]
# **What to notice:** the weight-gradient column barely moves, while the other two change by many orders of magnitude. These are squared entrywise quantities, not norms. This matches the exponent in Glorot and Bengio's equation (14) when d = depth minus one, and illustrates their Figure 8 remark.

# %% [markdown]
# ## Step 6: He's factor one half (section 9)
#
# The cell checks E[relu(Y)^2] = E[Y^2]/2 for a four-point symmetric law with exact fractions, and for a normal law with SymPy. A non-symmetric law can change the factor. Try [-1, 0, 0, 1] to put half the probability at zero: the forward identity still holds, but the backward gate is one only one quarter of the time. At zero ReLU has no ordinary derivative; the code chooses a backward slope of zero.
#
# **Say it aloud:** "ReLU keeps one of two mirror-image halves of E of Y squared."
#
# **Predict first:** for the law {-2, -1, 1, 2}, what is E[relu(Y)^2]? For {1, 1, 1, 1}?

# %%
law = [-2, -1, 1, 2]        # <- edit me (try [-1, 0, 0, 1] or [1, 1, 1, 1])
p = Fraction(1, len(law))
EY2 = sum(p * y * y for y in law)
EX2 = sum(p * max(0, y) ** 2 for y in law)
EX = sum(p * max(0, y) for y in law)
print("E[Y^2] =", EY2, " E[relu(Y)^2] =", EX2, " ratio =", EX2 / EY2 if EY2 else "undefined (zero denominator)", " Var(relu(Y)) =", EX2 - EX ** 2)
gate_second = sum(p * int(y > 0) ** 2 for y in law)
print("backward gate factor for an independent unit-second-moment adjoint:", gate_second)
y_sym = sp.symbols("y", real=True)
normal = sp.exp(-y_sym ** 2 / 2) / sp.sqrt(2 * sp.pi)
print("standard normal: E[relu(Y)^2] =", sp.integrate(y_sym ** 2 * normal, (y_sym, 0, sp.oo)))
display(Image(filename=str(figure_paths["DOC05_relu_second_moment.png"])))

# %% [markdown]
# **What to notice:** the forward ratio is 1/2 for a symmetric law with nonzero second moment. With all inputs zero, both second moments are zero and their ratio is undefined. For a nonzero symmetric law the ReLU variance is less than half the input second moment because the ReLU mean is positive. The backward factor, with an independent incoming adjoint, is P(Y > 0); for a symmetric law it is (1 - P(Y = 0))/2. The two factors need different assumptions.

# %% [markdown]
# ## Step 7: the 30-layer measurement, with your own scales (section 9)
#
# This cell runs the forward pass and the backward pass through a deep stack and plots the standard deviation of activations and of back-propagated gradients per layer, on log axes. Choose the activation and the weight variances.
#
# **Say it aloud:** "d Z is d H times f prime of Z; d H below is d Z times W transpose."
#
# **Predict first:** for ReLU with Glorot's variance, what preactivation standard-deviation factor does the model predict? What extra assumption connects it to the plotted post-ReLU standard deviations? Use the case where successive symmetric preactivation laws retain their shape up to scaling.

# %%
activation = "relu"                 # <- edit me: "relu" or "tanh"
n, B, depth = 256, 512, 30          # <- edit me
my_scales = {"Glorot 1/n": 1 / n, "He 2/n": 2 / n, "my choice": 1.5 / n}   # <- edit me
if activation == "relu":
    f, fprime = (lambda z: np.maximum(z, 0)), (lambda z: (z > 0).astype(float))
else:
    f, fprime = np.tanh, (lambda z: 1 - np.tanh(z) ** 2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for (name, var), style in zip(my_scales.items(), ("-o", "--s", "-.^", ":v")):
    rng = np.random.default_rng(0)
    bound = math.sqrt(3 * var)
    Ws = [rng.uniform(-bound, bound, (n, n)) for _ in range(depth)]
    h = rng.standard_normal((B, n))
    Zs, fwd = [], []
    for W in Ws:
        z = h @ W
        h = f(z)
        Zs.append(z)
        fwd.append(h.std())
    dh = rng.standard_normal((B, n))
    bwd = [0.0] * depth
    for l in range(depth - 1, -1, -1):
        dz = dh * fprime(Zs[l])
        bwd[l] = dz.std()
        dh = dz @ Ws[l].T
    layers = range(1, depth + 1)
    axes[0].plot(layers, fwd, style, markevery=3, label=name)
    axes[1].plot(layers, bwd, style, markevery=3, label=name)
    print(f"{name:10s} activation std: layer 1 {fwd[0]:.2e}, layer {depth} {fwd[-1]:.2e};"
          f"  gradient std: layer 1 {bwd[0]:.2e}, layer {depth} {bwd[-1]:.2e}")
for ax, title in zip(axes, ("activations", "back-propagated gradients dPsi/dZ")):
    ax.set_yscale("log")
    ax.set_xlabel("layer (1 = nearest the input)")
    ax.set_ylabel("standard deviation (log scale)")
    ax.set_title(f"{activation}: {title}")
    ax.grid(True, color="#eeeeee")
axes[0].legend()
fig.tight_layout()
plt.show()
display(Image(filename=str(figure_paths["DOC05_depth_30_layers.png"])))

# %% [markdown]
# **What to notice:** in this run, ReLU with Glorot shrinks the post-ReLU standard deviation by about 1/sqrt(2) per layer; He keeps it roughly level. The model predicts a preactivation variance factor (1/2) n Var(W). Extending its square root to post-ReLU standard deviations assumes that the symmetric preactivation laws keep approximately the same shape up to scaling: ReLU(cY) = c ReLU(Y) for c > 0. A changing shape can change the centered-variance ratio. The backward prediction also assumes independent gates and incoming adjoints, and no probability at zero; the code chooses slope zero there. Switch to tanh and compare with the tutorial's 2-by-2 figure below your plot.

# %% [markdown]
# ## Step 8: the nonsquare reverse pass (section 10)
#
# The cell recomputes the tutorial's 2 to 3 to 1 example and checks one entry of dW1 with a finite difference.
#
# **Say it aloud:** "d W one equals X transpose d H; it sums both examples."
#
# **Predict first:** what is dW1[0, 0]?

# %%
X = np.array([[1.0, 2.0], [-1.0, 1.0]])
W1 = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, -1.0]])
b1 = np.array([0.0, 1.0, 0.0])
W2 = np.array([[2.0], [-1.0], [1.0]])
Q = np.array([[1.0], [-1.0]])


def psi(W1):
    return float((((X @ W1 + b1) @ W2) * Q).sum())


dH = Q @ W2.T
dW1 = X.T @ dH
h = 1e-6            # <- edit me
W1_plus = W1.copy()
W1_plus[0, 0] += h
print("Psi =", psi(W1), "  dW1 =", dW1.tolist())
print("finite difference for dW1[0,0]:", round((psi(W1_plus) - psi(W1)) / h, 6))

# %% [markdown]
# **What to notice:** the formula and the finite difference both give 4. Keeping only one example's row would give 2 in that place.

# %% [markdown]
# ## Step 9: the investigation (Thinking like a researcher)
#
# Glorot and Bengio report an average Jacobian singular value of about 0.8 with their normalized initialization and 0.5 with the standard one. The cell tests whether one toy initialization gives similar values; it does not reproduce their experiment.
#
# **Say it aloud:** "J is diag of tanh prime of s times W transpose; take the mean of its singular values."
#
# **Predict first:** what should the ratio of the two W-alone means be?

# %%
results = fDOC05.jacobian_singular_values()
for name, means in results.items():
    print(f"{name:9s}", " ".join(f"{m:.3f}" for m in means))
display(Image(filename=str(figure_paths["DOC05_jacobian_singular.png"])))

# %% [markdown]
# **What to notice:** the normalized initialization approaches 0.8 by layer 5 and the standard one approaches 0.5. Similar values can occur without training. A mismatch would not identify a cause: widths, realized weights and inputs all affect the Jacobian. The tutorial also measures W alone (about 0.85 for normalized initialization) before tanh slopes reduce its singular values.

# %% [markdown]
# ## Try it
#
# Five exercises. Write your answer first, then run the answer cell below each one.
#
# **Try it 1.** Compute Glorot's equation (16) bound and the forward and backward factors for a 300 to 100 layer.

# %%
n_in, n_out = 300, 100
var = Fraction(2, n_in + n_out)
print("Var =", var, " bound =", round(math.sqrt(3 * var), 5), " forward", n_in * var, " backward", n_out * var)

# %% [markdown]
# **Try it 2.** For a leaky ReLU with slope 1/4 on the negative side, compute E[f(Y)^2]/E[Y^2] for the law {-2, -1, 1, 2} and compare with He's (1 + a^2)/2.

# %%
a = Fraction(1, 4)
law = [-2, -1, 1, 2]
leaky = [y if y > 0 else a * y for y in law]
ratio = sum(Fraction(x) ** 2 for x in leaky) / sum(Fraction(y) ** 2 for y in law)
print("ratio =", ratio, "  (1 + a^2)/2 =", (1 + a * a) / 2)

# %% [markdown]
# **Try it 3.** A student draws He weights with `rng.normal(0, 2/n, ...)`. For n = 256, compute the per-layer factor (1/2) n Var and its 30th power.

# %%
n = 256
var_wrong = (2 / n) ** 2
print("per-layer factor", 0.5 * n * var_wrong, " after 30 layers", f"{(0.5 * n * var_wrong) ** 30:.2e}")
print("repair: scale = sqrt(2/n) =", round(math.sqrt(2 / n), 5))

# %% [markdown]
# **Try it 4.** Chapter 18 reports 0.584 at layer 1 and 3.4e-5 at layer 30 for Xavier with ReLU. Compute the implied per-layer factor and its percentage difference from 1/sqrt(2), without rounding intermediate values. The endpoints are rounded measurements; the post-ReLU comparison uses the shape assumption in Step 7.

# %%
from decimal import Decimal, localcontext

with localcontext() as ctx:
    ctx.prec = 50
    ratio = Decimal("0.000034") / Decimal("0.584")
    factor = (ratio.ln() / Decimal(29)).exp()
    reference = 1 / Decimal(2).sqrt()
    relative_percent = 100 * (factor / reference - 1)
    print(f"per-layer factor {factor:.8f}   1/sqrt(2) = {reference:.8f}")
    print(f"relative excess = {relative_percent:.5f}%")

# %% [markdown]
# **What to notice:** about 1.04 percent is slightly more than one percent. These endpoints do not identify whether the difference comes from finite-width variation, distribution shape or rounding.

# %% [markdown]
# **Try it 5.** Show by sampling that multiplying a matrix by c multiplies its singular values by |c|, with c = -1/sqrt(3).

# %%
rng = np.random.default_rng(1)
M = rng.standard_normal((6, 4))
c = -1 / math.sqrt(3)
s = np.linalg.svd(M, compute_uv=False)
s_c = np.linalg.svd(c * M, compute_uv=False)
print("singular values of M:  ", np.round(s, 4))
print("singular values of cM: ", np.round(s_c, 4))
print("ratio:", np.round(s_c / s, 4), "  |c| =", round(abs(c), 4))

# %% [markdown]
# ## Clean up
#
# This cell deletes the temporary folder that holds the figures.

# %%
shutil.rmtree(figure_folder)
print("temporary figure folder removed:", not figure_folder.exists())
