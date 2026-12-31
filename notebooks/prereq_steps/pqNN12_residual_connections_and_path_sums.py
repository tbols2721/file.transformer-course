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
# # Prereq NN12 workbench: residual connections, products of Jacobians and path sums
#
# Companion to [chapter NN12](../../prereq/research/neural_networks/12_residual_connections_and_path_sums.md). It follows the chapter's order: one block `y = x + f(x)` by hand, its derivative `1 + f'(x)`, a vector block with the dot test, a stack as a product of single numbers, 50 layers of matrices on a logarithmic plot, the product expanded into `2^n` paths, which path lengths carry the gradient, singular-value bounds, post-norm against pre-norm, and a pre-norm block with its `dy +`.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the figures into a temporary folder, and defines the helper `show`.
#
# **Say it aloud:** "make returns the list of figure paths."
#
# **Predict first:** how many figures did the chapter show?

# %%
import importlib.util
import itertools
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN12.py"
spec = importlib.util.spec_from_file_location("fNN12", script)
fNN12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN12)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN12_"))
figure_paths = {p.name: p for p in fNN12.make(figure_folder)}
# %matplotlib inline
np.set_printoptions(precision=6, suppress=True)
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


# %% [markdown]
# **What to notice.** Five figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: one number through one block
#
# The cell computes the shortcut, the branch and their sum for `y = x + f(x)`, and the slope by the two-route rule and by a central difference.
#
# **Say it aloud:** "y equals x plus f of x; d y d x equals one plus f prime of x."
#
# **Predict first:** for `f(x) = x²` at `x = 3`: y, the slope, and `dx` when the upstream gradient is 2.

# %%
x = 3.0                      # <- edit me


def f(x):                    # <- edit me: the branch
    return x * x


def f_prime(x):              # <- edit me: its derivative
    return 2 * x


y = x + f(x)
slope = 1 + f_prime(x)
h = 1e-5
central = ((x + h) + f(x + h) - (x - h) - f(x - h)) / (2 * h)
dy = 2.0
print("shortcut", x, " branch", f(x), " y", y)
print("copy route 1  + branch route", f_prime(x), " = slope", slope, "  central difference", round(central, 8))
print("dx = dy*1 + dy*f'(x) =", dy * 1 + dy * f_prime(x))

# %% [markdown]
# **What to notice.** `y = 12`, slope `7`, `dx = 14`. The slope of a plain layer `y = f(x)` would be 6: the difference is the copy route's 1.

# %%
show("NN12_block_routes.png")

# %% [markdown]
# **What to notice.** The same numbers on the two routes: solid for the copy, dashed for the branch; forward on the left, backward on the right.

# %% [markdown]
# ## Step 2: a vector block, forward product, reverse product, dot test
#
# The cell builds `K = I + alpha A` for the branch `F(x) = A x`, pushes a change forward, pulls a gradient back, and compares the two dot products.
#
# **Say it aloud:** "K equals the identity plus alpha times the branch Jacobian; g x equals g plus alpha J transpose g."
#
# **Predict first:** with `A = diag(2, −1)`, `alpha = 1/2`, `g = (3, 4)`: the two parts of `g_x` and their sum.

# %%
A = np.diag([2.0, -1.0])       # <- edit me
alpha = 0.5                    # <- edit me
g = np.array([3.0, 4.0])
dx = np.array([1.0, -2.0])

K = np.eye(2) + alpha * A
shortcut_part = g
branch_part = alpha * (A.T @ g)
gx = shortcut_part + branch_part
print("K =\n", K)
print("shortcut part", shortcut_part, " branch part", branch_part, " g_x", gx)
print("g.(K dx) =", g @ (K @ dx), "   g_x.dx =", gx @ dx)

# %% [markdown]
# **What to notice.** `g_x = (3, 4) + (3, −2) = (6, 2)`; both dot products are 2. Coordinate 2 has shortcut derivative 1 and total derivative 1/2: the branch opposed the shortcut. Set `A = np.diag([-2.0, -2.0])` to make `K` the zero matrix.

# %% [markdown]
# ## Step 3: a stack of single numbers
#
# The cell multiplies L equal factors: `a` for a plain layer, `1 + a` for a residual block.
#
# **Say it aloud:** "plain: a to the power L; residual: one plus a, to the power L."
#
# **Predict first:** for `a = 0.01` and `L = 50`, the order of magnitude of each product.

# %%
a = 0.01          # <- edit me: the branch slope
L = 50            # <- edit me: the depth
print("plain   :", f"{a ** L:.3e}")
print("residual:", f"{(1 + a) ** L:.3e}")
for other in (0.5, -0.5, 1.5):
    print(f"a = {other:5}: plain {other ** L:.3e}   residual {(1 + other) ** L:.3e}")
print("exact, a = 1/2, L = 3:", Fraction(1, 2) ** 3, "and", Fraction(3, 2) ** 3)

# %% [markdown]
# **What to notice.** `1e-100` against `1.645`. The shortcut turns a factor near 0 into a factor near 1. It is not a cure for everything: `a = −0.5` still vanishes and `a = 1.5` explodes faster.

# %% [markdown]
# ## Step 4: matrices over many layers (a plot you can change)
#
# The cell sends a unit gradient down through `L` layers. A plain layer multiplies by `(c A)ᵀ`; a residual block by `(I + c A)ᵀ`, with a fresh random `A` per layer.
#
# **Say it aloud:** "g zero equals K one transpose times K two transpose, up to K L transpose, times g L."
#
# **Predict first:** with `c = 0.8` for the plain stack and `c = 0.1` for the residual stack, where does each curve end after 50 layers: near 1, far below, or far above?

# %%
d, L = 16, 50                # <- edit me
plain_scale = 0.8            # <- edit me
residual_scale = 0.1         # <- edit me
seed = 0                     # <- edit me


def gradient_lengths(make_jacobian, seed):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(d)
    g = g / np.linalg.norm(g)
    lengths = [1.0]
    for _ in range(L):
        A = rng.standard_normal((d, d)) / np.sqrt(d)
        g = make_jacobian(A).T @ g
        lengths.append(np.linalg.norm(g))
    return np.array(lengths)


plain = gradient_lengths(lambda A: plain_scale * A, seed)
resid = gradient_lengths(lambda A: np.eye(d) + residual_scale * A, seed)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.plot(plain, color="#D55E00", linestyle="--", marker="v", markevery=5, label=f"plain, {plain_scale} A")
ax.plot(resid, color="#0072B2", linestyle="-", marker="o", markevery=5, label=f"residual, I + {residual_scale} A")
ax.axhline(1.0, color="#777777", linewidth=1)
ax.set_yscale("log")
ax.set_xlabel("layers passed")
ax.set_ylabel("gradient length (log axis)")
ax.set_title("Gradient length against depth")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
print("after", L, "layers: plain", f"{plain[-1]:.3e}", "  residual", f"{resid[-1]:.3e}")

# %% [markdown]
# **What to notice.** Plain: `3.071e-06`. Residual: `1.099`. Now set `residual_scale = 0.8`: the residual curve climbs to about `8e+04`. This seed at this depth retains a moderate gradient with weak branches. Weak branches alone do not prevent deep products from growing or shrinking; try `L = 1000` in Step 3 with `a = 0.01` and then `a = -0.01`.

# %%
show("NN12_gradient_vs_depth.png")

# %% [markdown]
# **What to notice.** The chapter's version with four curves: two plain stacks (one vanishing, one exploding) and two residual stacks (one flat, one exploding).

# %% [markdown]
# ## Step 5: the product is a sum over paths
#
# The cell lists every choice of shortcut or branch for a stack of blocks, multiplies each choice out, and compares the sum with the direct product.
#
# **Say it aloud:** "identity plus A two, times identity plus A one, equals identity, plus A one, plus A two, plus A two A one."
#
# **Predict first:** how many paths for 3 blocks, and how many of each length?

# %%
A1 = np.array([[0.0, 1.0], [0.0, 0.0]])     # <- edit me
A2 = np.array([[0.0, 0.0], [1.0, 0.0]])     # <- edit me
A3 = np.array([[0.5, 0.0], [0.0, -0.5]])    # <- edit me
branches = [A1, A2, A3]                     # <- edit me: try [A1, A2]
I2 = np.eye(2)

total = np.zeros((2, 2))
by_length = {}
for choice in itertools.product((0, 1), repeat=len(branches)):
    term = I2
    for A_l, taken in zip(branches, choice):
        term = (A_l if taken else I2) @ term
    name = " ".join(f"A{k + 1}" for k in reversed(range(len(branches))) if choice[k]) or "I"
    by_length.setdefault(sum(choice), []).append(name)
    total = total + term
product = I2
for A_l in branches:
    product = (I2 + A_l) @ product
for length, names in sorted(by_length.items()):
    print("length", length, ":", names)
print("sum of paths =", total.tolist())
print("product      =", product.tolist(), " equal:", bool(np.allclose(total, product)))
print("A2 A1 =", (A2 @ A1).tolist(), "  A1 A2 =", (A1 @ A2).tolist())

# %% [markdown]
# **What to notice.** Eight paths: 1 of length 0, 3 of length 1, 3 of length 2, 1 of length 3. Their sum equals the product. `A2 A1` and `A1 A2` differ: the order inside a path may not be changed.

# %%
show("NN12_paths.png")

# %% [markdown]
# **What to notice.** Each row is one path; a dashed bump is a branch taken. Adding a block doubles the number of rows.

# %% [markdown]
# ## Step 6: which path lengths carry the gradient
#
# The cell computes, for `n` blocks whose branches all have slope `a`, the share of paths and the share of the slope at each length.
#
# **Say it aloud:** "length k has n choose k paths, and each contributes a to the k."
#
# **Predict first:** for `n = 54`, `a = 0.1`: the most common path length, and the length that carries the largest share of the slope.

# %%
n = 54            # <- edit me
a = 0.1           # <- edit me: nonnegative for shares
if a < 0:
    raise ValueError("nonnegative a is required for nonnegative path shares")
counts = np.array([math.comb(n, k) for k in range(n + 1)], dtype=float)
weights = counts * a ** np.arange(n + 1)
shares = weights / weights.sum()
print("paths:", 2 ** n, "  most common length:", int(counts.argmax()))
print("largest share of the slope at length:", int(shares.argmax()), " share", round(float(shares.max()), 4))
print("weighted mean length:", round(float(np.arange(n + 1) @ shares), 4), "  formula n a/(1+a):", round(n * a / (1 + a), 4))
print("share carried by lengths <= 10:", round(float(shares[:11].sum()), 4))

# %% [markdown]
# **What to notice.** Most paths have length 27; the slope is carried by lengths around 4 and 5 (weighted mean 4.91), and 99% of it by lengths of 10 or less. Set `a = 1.0`: the two distributions coincide. These additive shares apply to equal nonnegative scalar slopes. Negative slopes can cancel; matrix length-group vectors can also cancel, so their squared norms do not partition the total gradient's squared norm. The lesson's investigation defines a different statistic for matrices.

# %%
show("NN12_path_lengths.png")

# %% [markdown]
# **What to notice.** The hatched bell is the count of paths; the narrow solid bars are the share of the gradient.

# %% [markdown]
# ## Step 7: singular-value bounds
#
# The cell computes eigenvalues and singular values of `K = I + J` and the bounds `1 + r` and `max(0, 1 − r)` with `r = ||J||`.
#
# **Say it aloud:** "sigma max of K is at most one plus r; sigma min of K is at least one minus r, or zero."
#
# **Predict first:** for `K = [[1, 2], [0, 1]]`: the eigenvalues. Are the two singular values equal?

# %%
K8 = np.array([[1.0, 2.0], [0.0, 1.0]])     # <- edit me
J8 = K8 - np.eye(2)
r = np.linalg.norm(J8, 2)
sv = np.linalg.svd(K8, compute_uv=False)
print("eigenvalues:", np.linalg.eigvals(K8).real, "  singular values:", sv.round(6))
print("r =", r, "  bounds:", max(0.0, 1 - r), "<= sigma <=", 1 + r)
print("sqrt(2)+1 =", round(math.sqrt(2) + 1, 6), "  sqrt(2)-1 =", round(math.sqrt(2) - 1, 6))

# %% [markdown]
# **What to notice.** Both eigenvalues are 1; the singular values are `2.414` and `0.414`. Eigenvalues near 1 do not mean lengths are preserved. The lower bound is 0 because `r = 2 ≥ 1`: the bound says nothing here, and the true value is positive.

# %% [markdown]
# ## Step 8: post-norm and pre-norm
#
# The cell builds the two blocks `N(x + F(x))` and `x + F(N(x))`, measures both Jacobians at the zero vector (Hand example 10), and switches the branch off.
#
# **Say it aloud:** "post: the normaliser multiplies both routes. Pre: the identity stands alone."
#
# **Predict first:** `K_pre` times `(1, 1)`. And what does each block return when the branch outputs zero?

# %%
def layer_norm(v, eps=1.0):
    c = v - v.mean()
    return c / np.sqrt((c * c).mean() + eps)


A10 = np.diag([1.0, 2.0])      # <- edit me


def post(x, on=1.0):
    return layer_norm(x + on * (A10 @ x))


def pre(x, on=1.0):
    return x + on * (A10 @ layer_norm(x))


def jacobian(fn, at, h=1e-6):
    return np.stack([(fn(at + h * e) - fn(at - h * e)) / (2 * h) for e in np.eye(len(at))], axis=1)


zero = np.zeros(2)
K_post, K_pre = jacobian(post, zero), jacobian(pre, zero)
print("K_post =", K_post.round(6).tolist(), "  rank", np.linalg.matrix_rank(K_post, tol=1e-6))
print("K_pre  =", K_pre.round(6).tolist(), "  determinant", round(float(np.linalg.det(K_pre)), 6))
print("K_pre @ (1,1) =", (K_pre @ np.ones(2)).round(6), "   K_post @ (1,1) =", (K_post @ np.ones(2)).round(6))
xt = np.array([0.5, -1.0])
print("branch off: pre ->", pre(xt, on=0.0), "  post ->", post(xt, on=0.0).round(4))

# %% [markdown]
# **What to notice.** `K_post = [[1, −1.5], [−1, 1.5]]` has rank 1. `K_pre = [[1.5, −0.5], [−1, 2]]` has determinant 2.5 and returns `(1, 1)` unchanged. With the branch off, pre-norm returns its input; post-norm returns the normalised input.

# %%
show("NN12_pre_post.png")

# %% [markdown]
# **What to notice.** In the left diagram the box `N` sits on the solid main line. In the right diagram it sits on the dashed branch.

# %% [markdown]
# ## Step 9: a pre-norm block's reverse pass, and the missing `dy +`
#
# The cell writes one pre-norm block `y = x + tanh(N(x) W)` with its reverse pass and compares the reverse pass, with and without the shortcut term, to central differences.
#
# **Say it aloud:** "d x equals d y, plus the normaliser's reverse of the branch's reverse of d y."
#
# **Predict first:** what do the entries of the wrong gradient (without `dy +`) add up to?

# %%
rng = np.random.default_rng(0)
W9 = 0.5 * rng.standard_normal((4, 4))
x9 = rng.standard_normal(4)
dy9 = rng.standard_normal(4)


def block9(x):
    return x + np.tanh(layer_norm(x, 1e-5) @ W9)


c9 = x9 - x9.mean()
s9 = np.sqrt((c9 * c9).mean() + 1e-5)
h9 = c9 / s9
out9 = np.tanh(h9 @ W9)
d_branch = (dy9 * (1 - out9 ** 2)) @ W9.T                               # reverse of the branch
d_norm = (d_branch - d_branch.mean() - h9 * (d_branch * h9).mean()) / s9  # reverse of the normaliser
right = dy9 + d_norm
wrong = d_norm
numeric = jacobian(lambda v: np.array([dy9 @ block9(v)]), x9)[0]
print("right  :", right.round(6))
print("numeric:", numeric.round(6))
print("wrong  :", wrong.round(6), "  sum of entries:", round(float(wrong.sum()), 10) + 0.0)
print("sum of right:", round(float(right.sum()), 6), "  sum of dy:", round(float(dy9.sum()), 6))

# %% [markdown]
# **What to notice.** `right` equals the central differences. `wrong` sums to zero, because everything in it passed through a normaliser's reverse; `right` sums to the sum of `dy`, because the all-ones component travelled down the shortcut untouched.

# %% [markdown]
# ## Try it 1
#
# A block computes `y = x + x³/4`. At `x = 2`, find y, the slope, and `dx` for upstream gradient 5.
#
# **Say it aloud:** "one plus three x squared over four."
#
# **Predict first:** three numbers.

# %%
xv = 2.0
print("y =", xv + xv ** 3 / 4, "  slope =", 1 + 3 * xv ** 2 / 4, "  dx =", 5 * (1 + 3 * xv ** 2 / 4))

# %% [markdown]
# **Worked answer.** Branch `8/4 = 2`, so `y = 4`. Branch slope `3·4/4 = 3`, block slope `1 + 3 = 4`. `dx = 5·1 + 5·3 = 20`.

# %% [markdown]
# ## Try it 2
#
# Three blocks have single-number branch slopes `1/2`, `−1/3`, `1/4`. List the eight path contributions and check their sum against the product.
#
# **Say it aloud:** "one path of length zero, three of length one, three of length two, one of length three."
#
# **Predict first:** the sum.

# %%
slopes = [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4)]
total_f = Fraction(0)
for choice in itertools.product((0, 1), repeat=3):
    term = math.prod((s for s, taken in zip(slopes, choice) if taken), start=Fraction(1))
    total_f += term
    print(choice, "length", sum(choice), "contribution", term)
print("sum", total_f, "  product", math.prod((1 + s for s in slopes), start=Fraction(1)))

# %% [markdown]
# **Worked answer.** `1; 1/2, −1/3, 1/4; −1/6, 1/8, −1/12; −1/24`. Sum `30/24 = 5/4`, equal to `(3/2)(2/3)(5/4)`.

# %% [markdown]
# ## Try it 3
#
# How many residual blocks and paths does a 6-layer Transformer encoder have (two sub-layers per layer)? What fraction of the paths have length 2 or less?
#
# **Say it aloud:** "two to the twelve."
#
# **Predict first:** the number of paths.

# %%
blocks = 6 * 2
short = sum(math.comb(blocks, k) for k in range(3))
print(blocks, "blocks,", 2 ** blocks, "paths,", short, "of length <= 2 =", f"{short / 2 ** blocks:.4%}")

# %% [markdown]
# **Worked answer.** 12 blocks, `2¹² = 4096` paths. A length-two path selects two different blocks: 12 choices for the first, then 11 for the second. This counts each pair twice, so `C(12, 2) = 12·11/2 = 66`. Selection order does not change the path: it traverses the chosen blocks in network order. Add the one length-zero path and the 12 length-one paths: `1 + 12 + 66 = 79`, about 1.93% of all paths.

# %% [markdown]
# ## Try it 4
#
# For `J = [[0, −1], [1, 0]]` and `alpha = 1/2`, find the singular values of `K = I + alpha J` and the stretch after ten such blocks.
#
# **Say it aloud:** "K transpose K is five quarters times the identity."
#
# **Predict first:** the condition number.

# %%
K4 = np.eye(2) + 0.5 * np.array([[0.0, -1.0], [1.0, 0.0]])
print("K^T K =", (K4.T @ K4).tolist(), "  singular values", np.linalg.svd(K4, compute_uv=False).round(6))
print("ten blocks stretch by", round(float(np.linalg.svd(np.linalg.matrix_power(K4, 10), compute_uv=False)[0]), 6), "(exact stretch:", 3125 / 1024, ")")

# %% [markdown]
# **Worked answer.** `KᵀK = (5/4)I`, so both singular values are `√5/2 ≈ 1.118` and the condition number is 1. Ten blocks: `(5/4)⁵ = 3125/1024 ≈ 3.05`. Perfect conditioning, and every direction still grows.

# %% [markdown]
# ## Try it 5
#
# A branch is masked by `m = (2, 0)`: `y = x + (1/2)(m ⊙ A x)` with `A = [[1, 2], [−1, 1]]`. For upstream `g = (3, 4)` compute the input gradient, and the wrong answer that masks the shortcut too.
#
# **Say it aloud:** "the mask multiplies the branch's gradient; the shortcut receives g unchanged."
#
# **Predict first:** both vectors.

# %%
A5 = np.array([[1.0, 2.0], [-1.0, 1.0]])
m5 = np.array([2.0, 0.0])
g5 = np.array([3.0, 4.0])
seed5 = 0.5 * (m5 * g5)
print("right:", g5 + A5.T @ seed5, "  wrong:", m5 * g5 + A5.T @ seed5)
numeric5 = jacobian(lambda v: np.array([g5 @ (v + 0.5 * (m5 * (A5 @ v)))]), np.array([1.0, 2.0]))[0]
print("central differences:", numeric5.round(6))

# %% [markdown]
# **Worked answer.** Branch seed `(1/2)(6, 0) = (3, 0)`; through the branch `Aᵀ(3, 0) = (3, 6)`; plus the shortcut `(3, 4)`: `(6, 10)`. Masking the shortcut gives `(6, 0) + (3, 6) = (9, 6)`, which the central differences reject.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
