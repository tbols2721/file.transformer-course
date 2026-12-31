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
# # Prereq NN13 workbench: convolution, shared weights and pooling
#
# Companion to [chapter NN13](../../prereq/research/neural_networks/13_convolutions_shared_weights_and_pooling.md). The notebook follows the chapter's order. Read a section of the chapter first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the input and the kernel in one and two dimensions, the padding and stride, the seed of the reverse pass, the shift, the pooling table. Change one value, predict the new output, run again.
#
# **What it needs.** NumPy and Matplotlib only. PyTorch is not used here; the chapter's snippets make the PyTorch comparisons.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the chapter's figure script
#
# This cell loads NumPy and Matplotlib, and loads the chapter's figure script `code/prereq_steps/figures/fNN13.py` by its path, so that the notebook draws the chapter's pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name np.
#
# **Predict first:** the cell prints the names of the figure functions it found. The chapter shows six pictures. How many names do you expect?

# %%
import importlib.util
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN13.py"
spec = importlib.util.spec_from_file_location("fNN13", script)
fNN13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN13)

TMP = Path(tempfile.mkdtemp(prefix="pqNN13_"))


def show(draw, **settings):
    """Draw one of the chapter's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name for name in dir(fNN13) if name.startswith("fig_")))

# %% [markdown]
# **What to notice.** Six functions, one per picture. `show(fNN13.fig_conv1d_windows, x=..., k=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: one dimension, every window
#
# The cell slides a kernel of three numbers over seven numbers with two plain loops and prints every product.
#
# **Say it aloud:** "y at u equals the sum over a of k at a times x at u plus a."
#
# **Predict first:** how many outputs will there be? What is the first one?

# %%
x = [1, 2, 0, -1, 3, 1, 2]      # <- edit me
k = [2, -1, 1]                  # <- edit me

L, M = len(x), len(k)
y = []
for u in range(L - M + 1):
    total = 0
    parts = []
    for a in range(M):
        total += k[a] * x[u + a]
        parts.append(f"({k[a]})({x[u + a]})")
    print(f"u={u}: " + " + ".join(parts) + f" = {total}")
    y.append(total)
print("y =", y)

# %% [markdown]
# **What to notice.** `7 − 3 + 1 = 5` outputs. The kernel entries `2, −1, 1` are the same in every line; only the three inputs under them change. Change `k` to `[1, 1, 1]`: each output is then the sum of a window.

# %% [markdown]
# ## Step 2: the picture of the windows
#
# The cell draws the chapter's first figure from your `x` and `k`.
#
# **Say it aloud:** "the orange cells are the window; the number after the times sign is the kernel entry on that cell."
#
# **Predict first:** in which row does the orange window touch the right end of the input?

# %%
show(fNN13.fig_conv1d_windows, x=x, k=k)

# %% [markdown]
# **What to notice.** The last row. Its left end is `u = L − M`. One more step to the right would need an input that does not exist.

# %% [markdown]
# ## Step 3: the kernel reversed
#
# The cell computes the same sliding product with NumPy's two functions and with the reversed kernel.
#
# **Say it aloud:** "np.correlate does not reverse the kernel; np.convolve reverses it."
#
# **Predict first:** which of the four printed lines will be equal to each other?

# %%
xa, ka = np.array(x), np.array(k)


def slide(xa, ka):
    return np.array([int(ka @ xa[u:u + len(ka)]) for u in range(len(xa) - len(ka) + 1)])


print("slide(x, k)          :", slide(xa, ka))
print("np.correlate         :", np.correlate(xa, ka, mode="valid"))
print("slide(x, k reversed) :", slide(xa, ka[::-1]))
print("np.convolve          :", np.convolve(xa, ka, mode="valid"))

# %% [markdown]
# **What to notice.** Lines 1 and 2 agree; lines 3 and 4 agree. A deep-learning "conv" layer computes line 1 (the chapter checks this with PyTorch). Set `k = [1, 5, 1]` in step 1 and run steps 1 and 3 again: all four lines agree, because that kernel equals its own reverse.

# %% [markdown]
# ## Step 4: count the windows with padding and stride
#
# The cell lists every legal window start by trying them one by one, then compares the count with the formula.
#
# **Say it aloud:** "L o equals the floor of, L plus two p minus E, over s; plus one."
#
# **Predict first:** with `L = 7`, `M = 3`, `p = 1`, `s = 2`, which starts are legal? (Position −1 is the padded zero on the left.)

# %%
L_in, M_k = 7, 3    # <- edit me
p, s, d = 1, 2, 1   # <- edit me: padding on each side, stride, dilation

E = d * (M_k - 1) + 1
starts = []
start = 0
while start + E <= L_in + 2 * p:
    starts.append(start - p)
    start += s
print("extent E =", E)
print("starts in stored coordinates:", starts)
print("count:", len(starts), "  formula:", (L_in + 2 * p - E) // s + 1)
print("unused tail:", (L_in + 2 * p - E) % s)

# %% [markdown]
# **What to notice.** Starts `−1, 1, 3, 5`: four windows, and the formula gives `floor(6/2) + 1 = 4`. Now set `L_in = 8, p = 0`: three windows and an unused tail of 1. The last input is never read.

# %% [markdown]
# ## Step 5: the picture of the window starts
#
# The cell draws the chapter's counting figure for your `L_in` and `M_k`: no padding; padding 1; padding 1 with stride 2.
#
# **Say it aloud:** "each orange bar is one window; its black tick is the start."
#
# **Predict first:** how many bars will the middle panel have?

# %%
show(fNN13.fig_padding_stride, L=L_in, M=M_k)

# %% [markdown]
# **What to notice.** These panels use stride 1 in the middle and dilation 1 throughout. With those settings, a kernel of length 3 and padding 1 keeps the input's length. With dilation d, an odd kernel length M needs padding `d·(M − 1)/2` at stride 1.

# %% [markdown]
# ## Step 6: two dimensions, loops
#
# The cell computes a 3×3 kernel on a 5×5 image with four nested loops.
#
# **Say it aloud:** "Y at u, v equals the sum over a and t of K at a, t times X at u plus a, v plus t."
#
# **Predict first:** compute `Y[0][0]` on paper before you run.

# %%
X = [[1, 2, 0, 1, 3],
     [0, 1, 2, 3, 1],
     [2, 0, 1, 1, 0],
     [1, 3, 0, 2, 2],
     [0, 1, 1, 0, 1]]           # <- edit me
K = [[1, 0, -1],
     [0, 2, 0],
     [-1, 1, 0]]                # <- edit me

Ho, Wo = len(X) - len(K) + 1, len(X[0]) - len(K[0]) + 1
Y = [[0] * Wo for _ in range(Ho)]
for u in range(Ho):
    for v in range(Wo):
        for a in range(len(K)):
            for t in range(len(K[0])):
                Y[u][v] += K[a][t] * X[u + a][v + t]
for row in Y:
    print(row)

# %% [markdown]
# **What to notice.** `Y[0][0] = 1`: the rows of the window give `1`, `2` and `−2`. The output is 3×3 because each axis has `5 − 3 + 1 = 3` starts.

# %% [markdown]
# ## Step 7: the picture of the nine windows
#
# The cell draws the chapter's second figure from your `X` and `K`.
#
# **Say it aloud:** "bold is the pixel; the small number after the times sign is the kernel entry on it."
#
# **Predict first:** which pixel of the image lies inside all nine windows?

# %%
show(fNN13.fig_conv2d_windows, X=X, K=K)

# %% [markdown]
# **What to notice.** The centre pixel `X[2][2]` is inside every window. Corner pixels are inside one window only. Step 10 shows what this means for gradients.

# %% [markdown]
# ## Step 8: two dimensions with NumPy, and the flipped kernel
#
# The cell takes all nine windows at once with `sliding_window_view` and contracts them with the kernel.
#
# **Say it aloud:** "for each u, v: sum over a and t of windows times K."
#
# **Predict first:** what is the shape of the array of windows?

# %%
from numpy.lib.stride_tricks import sliding_window_view

Xa, Ka = np.array(X), np.array(K)
windows = sliding_window_view(Xa, Ka.shape)
print("windows.shape:", windows.shape)
Y_np = np.einsum("uvat,at->uv", windows, Ka)
print(Y_np)
print("equal to the loops:", np.array_equal(Y_np, np.array(Y)))
print("with the kernel flipped (true convolution):")
print(np.einsum("uvat,at->uv", windows, Ka[::-1, ::-1]))

# %% [markdown]
# **What to notice.** Shape `(3, 3, 3, 3)`: which window (u, v), then where inside it (a, t). The flipped kernel gives a different table.

# %% [markdown]
# ## Step 9: count parameters, convolution against dense
#
# The cell counts the trainable numbers of an ungrouped convolution layer (`G = 1`) and of a dense layer with the same input and output sizes. Both use biases; the use count is for one sample. With G groups, replace C by C/G in the convolution weight count. Across B samples, each dense weight has B uses; each convolution weight has B times the number of output positions.
#
# **Say it aloud:** "O times C times K h times K w, plus O."
#
# **Predict first:** for one channel in, one channel out, a 3×3 kernel and a 5×5 image: how many parameters does each layer have?

# %%
C_in, C_out = 1, 1      # <- edit me
side, ksize = 5, 3      # <- edit me

out_side = side - ksize + 1
conv_params = C_out * C_in * ksize * ksize + C_out
dense_params = (C_in * side * side) * (C_out * out_side * out_side) + C_out * out_side * out_side
print("convolution:", conv_params)
print("dense      :", dense_params)
print("uses of each kernel weight per sample:", out_side * out_side)

# %% [markdown]
# **What to notice.** 10 against 234. Set `side = 32`: the convolution still has 10 parameters; the dense layer has hundreds of thousands. The chapter's weight-sharing picture is drawn next.

# %%
show(fNN13.fig_weight_sharing)

# %% [markdown]
# **What to notice.** On the right, all lines of one style are one parameter. Each output has one line of each style. The drawing shows weights only. To turn the dense affine layer into this convolution, also tie all output biases within a channel to the same scalar; otherwise this example would have 9 weights plus 9 biases, not 10 parameters.

# %% [markdown]
# ## Step 10: the kernel gradient, the rule against finite differences
#
# The cell computes `dK[a,t] = Σ Δ[u,v]·X[u+a, v+t]` and checks it by changing each kernel entry a little.
#
# **Say it aloud:** "d K at a, t equals the sum over u and v of delta at u, v times X at u plus a, v plus t."
#
# **Predict first:** `dK` has the shape of which array: the input, the kernel or the output?

# %%
Delta = np.array([[1.0, 0.0, -1.0],
                  [2.0, 1.0, 0.0],
                  [0.0, -1.0, 2.0]])     # <- edit me: one seed per output


def forward(Xa, Ka):
    return np.einsum("uvat,at->uv", sliding_window_view(Xa, Ka.shape), Ka)


def psi(Xa, Ka):
    return float(np.sum(Delta * forward(Xa, Ka)))


Xf, Kf = Xa.astype(float), Ka.astype(float)
dK = np.zeros_like(Kf)
for a in range(3):
    for t in range(3):
        for u in range(3):
            for v in range(3):
                dK[a, t] += Delta[u, v] * Xf[u + a, v + t]

h = 1e-3
fd = np.zeros_like(Kf)
for a in range(3):
    for t in range(3):
        up, down = Kf.copy(), Kf.copy()
        up[a, t] += h
        down[a, t] -= h
        fd[a, t] = (psi(Xf, up) - psi(Xf, down)) / (2 * h)

print("dK by the rule:\n", dK)
print("largest difference from finite differences:", float(np.abs(dK - fd).max().round(9)))

dX = np.zeros_like(Xf)
for u in range(3):
    for v in range(3):
        for a in range(3):
            for t in range(3):
                dX[u + a, v + t] += Delta[u, v] * Kf[a, t]
print("dX by scatter-add:\n", dX)
print("Psi =", psi(Xf, Kf), "  sum(K * dK) =", float(np.sum(Kf * dK)), "  sum(X * dX) =", float(np.sum(Xf * dX)))

# %% [markdown]
# **What to notice.** `dK` has the kernel's shape, and the rule agrees with finite differences on this input. That checks the derivative of the implemented forward function; both could still describe the wrong operation. Check hand-computed forward examples too. `dX` has the image's shape. The three numbers on the last line are equal because Ψ is a straight-line function of K and of X separately. This one inner-product check is evidence, not a proof for every input and seed. A shared weight sums signed contributions, so more uses do not guarantee a larger gradient.

# %% [markdown]
# ## Step 11: shift the input and watch the output (a plot you can change)
#
# The cell shifts a one-dimensional input, slides the kernel over both versions and plots the two outputs.
#
# **Say it aloud:** "shift then convolve equals convolve then shift."
#
# **Predict first:** with `stride = 1` and `shift = 2`, where will the dashed curve be relative to the solid one? What do you expect for `stride = 2`, `shift = 1`?

# %%
signal = np.array([0, 0, 1, 3, 2, 0, 0, 0, 0, 0, 0, 0])   # <- edit me
kernel = np.array([2, -1, 1])                             # <- edit me
shift = 2                                                 # <- edit me
stride = 1                                                # <- edit me


def slide_strided(xs, ks, stride):
    return np.array([int(ks @ xs[u:u + len(ks)]) for u in range(0, len(xs) - len(ks) + 1, stride)])


shifted = np.zeros_like(signal)
shifted[shift:] = signal[:len(signal) - shift]
out_a = slide_strided(signal, kernel, stride)
out_b = slide_strided(shifted, kernel, stride)
print("output of x        :", out_a)
print("output of shifted x:", out_b)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(signal, "o-", color="#0072B2", label="x")
axes[0].plot(shifted, "s--", color="#D55E00", label=f"x shifted by {shift}")
axes[0].set_title("inputs")
axes[0].set_xlabel("input position i")
axes[0].set_ylabel("value")
axes[0].legend()
axes[1].plot(out_a, "o-", color="#0072B2", label="output of x")
axes[1].plot(out_b, "s--", color="#D55E00", label="output of shifted x")
axes[1].set_title(f"outputs, stride {stride}")
axes[1].set_xlabel("output position u")
axes[1].set_ylabel("value")
axes[1].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** With stride 1 the dashed output is the solid output moved `shift` places to the right. Set `stride = 2, shift = 1`: the dashed curve is no longer a moved copy; its values are different numbers. Set `stride = 2, shift = 2`: it is a moved copy again, by one output position.

# %% [markdown]
# ## Step 12: pooling, forward and reverse
#
# The cell computes 2×2 max and average pooling and sends a seed back through the max pool.
#
# **Say it aloud:** "the winner receives the whole seed; every other entry of the window receives nothing."
#
# **Predict first:** which entry wins the top-left window, and what does the average of that window equal?

# %%
P = [[1, 3, 2, 0],
     [4, 2, 1, 1],
     [0, 1, 5, 2],
     [2, 1, 3, 4]]          # <- edit me
seed = [[10, 20], [30, 40]]

d_max = [[0] * 4 for _ in range(4)]
for u in range(2):
    for v in range(2):
        cells = [(2 * u + a, 2 * v + t) for a in range(2) for t in range(2)]
        values = [P[i][j] for i, j in cells]
        winner = cells[values.index(max(values))]       # index() returns the first maximum
        d_max[winner[0]][winner[1]] += seed[u][v]
        print(f"window ({u},{v}): values {values}  max {max(values)}  mean {sum(values) / 4}  winner at {winner}")
print("max-pool reverse:")
for row in d_max:
    print("   ", row)
show(fNN13.fig_pooling, P=P)

# %% [markdown]
# **What to notice.** These windows do not overlap, so at most one of four inputs in each window gets a nonzero seed. With overlapping windows, most inputs can receive nonzero gradients: size 2, stride 1 on `(1, 2, 3, 4)` with unit seeds gives `(0, 1, 1, 1)`. The 4 at row 1, column 0 wins the first window; its mean is 2.5. In the reverse table each seed sits at its window's winner. Make a tie (set `P[1][1] = 4`) and run again: the first maximum in row-major order still receives the seed, by the chapter's stated convention.

# %% [markdown]
# ## Try it 1
#
# Compute by hand the valid cross-correlation of `x = (3, 1, 0, 2)` with `k = (1, −1)`. Then run the cell.

# %%
x1, k1 = np.array([3, 1, 0, 2]), np.array([1, -1])
ans1 = slide(x1, k1)
print(ans1)
assert list(ans1) == [2, 1, -2]

# %% [markdown]
# **Worked answer.** Three windows (`4 − 2 + 1`). `(3, 1)`: `3 − 1 = 2`. `(1, 0)`: `1 − 0 = 1`. `(0, 2)`: `0 − 2 = −2`. With a kernel `(1, −1)` each output is "left neighbour minus right neighbour".

# %% [markdown]
# ## Try it 2
#
# An image of side 224 goes through a convolution with kernel 7, stride 2 and padding 3. What is the output side? Then a 3×3 max pool with stride 2 and padding 1?

# %%
side1 = (224 + 2 * 3 - 7) // 2 + 1
side2 = (side1 + 2 * 1 - 3) // 2 + 1
print(side1, side2)
assert (side1, side2) == (112, 56)

# %% [markdown]
# **Worked answer.** `224 + 6 − 7 = 223`; `floor(223/2) = 111`; plus one: 112. Then `112 + 2 − 3 = 111`; `floor(111/2) = 55`; plus one: 56. The remainder 1 in each step is an unused tail: one padded position that no window reads.

# %% [markdown]
# ## Try it 3
#
# An ungrouped convolution layer (`G = 1`) with biases reads 64 channels and writes 128 with a 3×3 kernel. How many parameters does it have? Does the answer change with the image size?

# %%
params3 = 128 * 64 * 3 * 3 + 128
print(params3)
assert params3 == 73856

# %% [markdown]
# **Worked answer.** `128·64 = 8192`; `8192·9 = 73,728`; plus 128 biases: 73,856. The image size does not appear in the formula: the same kernel is reused at every position.

# %% [markdown]
# ## Try it 4
#
# For `x = (1, 2, 0, −1, 3, 1, 2)`, `k = (2, −1, 1)` and the seed `Δ = (0, 0, 1, 0, 0)` (only the middle output matters), predict `dk` and `dx` without calculating products. Then run the cell.

# %%
delta4 = np.array([0, 0, 1, 0, 0])
dk4 = np.correlate(np.array([1, 2, 0, -1, 3, 1, 2]), delta4, mode="valid")
dx4 = np.convolve(delta4, np.array([2, -1, 1]), mode="full")
print("dk:", dk4)
print("dx:", dx4)
assert list(dk4) == [0, -1, 3] and list(dx4) == [0, 0, 2, -1, 1, 0, 0]

# %% [markdown]
# **Worked answer.** Only window `u = 2` has a seed. That window read `x[2], x[3], x[4] = 0, −1, 3`, so `dk = (0, −1, 3)`: the inputs the kernel met there. And `dx` is the kernel `(2, −1, 1)` written at positions 2, 3, 4 with zeros elsewhere: the kernel entries that those inputs met.

# %% [markdown]
# ## Try it 5
#
# Two stacked convolutions with kernel 3, stride 2, no padding, no dilation. What is the receptive-field span of one final output, and how far apart (in input positions) are two neighbouring final outputs?

# %%
r, j = 1, 1
for M5, s5 in [(3, 2), (3, 2)]:
    r, j = r + (M5 - 1) * j, s5 * j
print("span:", r, " jump:", j)
assert (r, j) == (7, 4)

# %% [markdown]
# **Worked answer.** Layer 1: `r = 1 + 2·1 = 3`, `j = 2`. Layer 2: `r = 3 + 2·2 = 7`, `j = 4`. Check by paths: a final output reads layer-1 outputs m, m+1, m+2, which start at inputs 2m, 2m+2, 2m+4 and each read three inputs: from 2m to 2m+6, seven positions.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [chapter](../../prereq/research/neural_networks/13_convolutions_shared_weights_and_pooling.md) and work its "More practice, fully worked" section on paper.
