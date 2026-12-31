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
# # Prereq NN14 workbench: sequence networks and temporal gradients
#
# Companion to [chapter NN14](../../prereq/research/neural_networks/14_sequence_networks_and_temporal_gradients.md). The notebook follows the chapter's order. Read a section of the chapter first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the token IDs, the inputs and weights of the recurrent cell, the direct seeds of the reverse pass, the scales of the recurrent matrix, the gradient and the clipping threshold, the forget-gate values, the sequence lengths. Change one value, predict the new output, run again.
#
# **What it needs.** NumPy and Matplotlib only. PyTorch is not used here; the chapter's snippets make the PyTorch comparisons.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the chapter's figure script
#
# This cell loads NumPy and Matplotlib, and loads the chapter's figure script `code/prereq_steps/figures/fNN14.py` by its path, so that the notebook draws the chapter's pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name np.
#
# **Predict first:** the cell prints the names of the figure functions it found. The chapter shows six pictures. How many names do you expect?

# %%
import importlib.util
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN14.py"
spec = importlib.util.spec_from_file_location("fNN14", script)
fNN14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN14)

TMP = Path(tempfile.mkdtemp(prefix="pqNN14_"))


def show(draw, **settings):
    """Draw one of the chapter's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name for name in dir(fNN14) if name.startswith("fig_")))

# %% [markdown]
# **What to notice.** Six functions, one per picture. `show(fNN14.fig_bptt, x=..., w_h=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: lookup and scatter-add
#
# The cell copies table rows by ID, then sends one gradient row per position back into the table row it came from, with a plain loop and `+=`.
#
# **Say it aloud:** "E bar at row v is the sum of the seeds of every position whose ID is v."
#
# **Predict first:** the IDs are 2, 1, 2 and the seeds are (1, 2), (3, 4), (5, 6). Write the three rows of `dE` before running. Which row stays zero?

# %%
E = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, 1.0]])
ids = [2, 1, 2]                                          # <- edit me (whole numbers 0, 1 or 2)
seeds = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])   # <- edit me (one row per position)

X = np.array([E[i] for i in ids])
dE = np.zeros_like(E)
for pos, i in enumerate(ids):
    dE[i] += seeds[pos]
    print(f"position {pos}: ID {i} -> row {X[pos].tolist()};  dE[{i}] is now {dE[i].tolist()}")
print("dE =", dE.tolist())

# %% [markdown]
# **What to notice.** Row 2 was used twice and received `(1, 2) + (5, 6) = (6, 8)`. Row 0 was never used by this lookup and its lookup gradient stays zero. A tied output layer reuses the same embedding-table parameter to compute output scores; this is weight tying. That use adds its own gradient contribution, which can reach absent input IDs. Change `ids` to `[0, 0, 0]`: all three seeds land in row 0.

# %% [markdown]
# ## Step 2: one step of the recurrent cell
#
# The cell computes `z = x W_x + h W_h + b` with loops over single numbers and then applies tanh.
#
# **Say it aloud:** "z equals x times W x, plus the old state times W h, plus b; the new state is tanh of z."
#
# **Predict first:** with `h_0 = (0, 0)` and `x_1 = (1, 0)`, which row of `W_x` is copied into `z`? What is `z` after adding `b = (0, 0.1)`?

# %%
W_x = [[0.5, 1.0], [-0.5, 0.0]]     # <- edit me
W_h = [[0.5, -0.5], [1.0, 0.5]]     # <- edit me
b = [0.0, 0.1]                      # <- edit me


def step(x, h):
    """One recurrent step with plain loops. Returns the pre-activation z and the new state."""
    z = []
    for j in range(2):
        from_input = sum(x[d] * W_x[d][j] for d in range(2))
        from_state = sum(h[k] * W_h[k][j] for k in range(2))
        z.append(from_input + from_state + b[j])
    return z, [math.tanh(v) for v in z]


z1, h1 = step([1.0, 0.0], [0.0, 0.0])
print("z_1 =", [round(v, 4) for v in z1])
print("h_1 =", [round(v, 4) for v in h1])

# %% [markdown]
# **What to notice.** `z_1 = (0.5, 1.1)`: row 0 of `W_x` plus the bias, because the input is `(1, 0)` and the old state is zero. `h_1 ≈ (0.4621, 0.8005)` (four decimal places): both entries between −1 and 1.

# %% [markdown]
# ## Step 3: three steps, the state carried
#
# The cell calls `step` three times; each call receives the state that the previous call returned. Then it draws the unrolled picture.
#
# **Say it aloud:** "the state computed at one step is the old state of the next; the weights are the same at every step."
#
# **Predict first:** `x_1 = (1, 0)` is not an input of step 3. Can changing `x_1` change `h_3`? Through which states?

# %%
xs = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]   # <- edit me (add more rows for more steps)

h = [0.0, 0.0]
for t, x in enumerate(xs, start=1):
    z, h = step(x, h)
    print(f"t={t}  x={x}  z={[round(v, 4) for v in z]}  h={[round(v, 4) for v in h]}")

show(fNN14.fig_unrolled, steps=len(xs))

# %% [markdown]
# **What to notice.** `h_3 ≈ (0.4669, 0.7566)` (four decimal places), the chapter's hand result. In the picture every copy of the cell carries the same labels `W_x` and `W_h`: unrolling copies the drawing, not the parameters. Yes: `x_1` reaches `h_3` through `h_1` and `h_2`.

# %% [markdown]
# ## Step 4: backpropagation through time, the adjoint table
#
# A scalar tanh cell, three steps. The cell runs forward, then goes backward from the last step to the first and prints one table row per step.
#
# **Say it aloud:** "the total seed at t is the direct seed plus the seed from the future; z bar is the total times one minus h squared; the step adds old state times z bar to the gradient of W h and sends z bar times W h back."
#
# **Predict first:** the direct seeds are (0, 1, 2). At time 3 the total is 2. Is the total at time 2 equal to 1, or larger? Why is the contribution of time 1 to `dW_h` zero?

# %%
x = (1.0, 0.5, -1.0)        # <- edit me
w_x, w_h = 1.0, 0.5         # <- edit me
direct = (0.0, 1.0, 2.0)    # <- edit me: how strongly the objective reads h_1, h_2, h_3


def bptt(x, w_x, w_h, direct, h0=0.0):
    h = [h0]
    for v in x:
        h.append(math.tanh(v * w_x + h[-1] * w_h))
    dW_x = dW_h = 0.0
    future = 0.0
    rows = []
    for t in range(len(x), 0, -1):
        g = direct[t - 1] + future
        z_bar = g * (1 - h[t] ** 2)
        dW_x += x[t - 1] * z_bar
        dW_h += h[t - 1] * z_bar
        future = z_bar * w_h
        rows.append((t, g, z_bar, h[t - 1] * z_bar, future))
    return h, rows, dW_x, dW_h, future


h, rows, dW_x, dW_h, dh0 = bptt(x, w_x, w_h, direct)
print("states:", [round(v, 4) for v in h])
print(" t   total g     z_bar   adds to dW_h   sent back")
for t, g, z_bar, c, sent in rows:
    print(f"{t:2d} {g:9.4f} {z_bar:9.4f} {c:14.4f} {sent:11.4f}")
print(f"dW_x = {dW_x:.6f}   dW_h = {dW_h:.6f}   dh_0 = {dh0:.6f}")


def loss(w_h_value):
    hh = 0.0
    total = 0.0
    for v, s in zip(x, direct):
        hh = math.tanh(v * w_x + hh * w_h_value)
        total += s * hh
    return total


e = 1e-6
print(f"finite difference for dW_h: {(loss(w_h + e) - loss(w_h - e)) / (2 * e):.6f}")
show(fNN14.fig_bptt, x=x, w_x=w_x, w_h=w_h, direct=direct)

# %% [markdown]
# **What to notice.** Using the four-place display, the total at time 2 is approximately `1 + 0.6758 = 1.6758`: direct plus future. `dW_h ≈ 1.594027` (six decimal places) is the sum of the three unrounded contributions in the column "adds to dW_h". The finite difference agrees with the full-precision sum. Adding the four-place displays instead gives `0.9554 + 0.6387 + 0 = 1.5941`. The contribution of time 1 is zero because `h_0 = 0`. The picture shows the same numbers on the graph.

# %% [markdown]
# ## Step 5: the product of Jacobians over 50 steps (a plot you can change)
#
# The cell builds recurrent matrices W = scale × Q with Q orthogonal, so their singular values all equal a chosen scale and plots the norm of the product of step Jacobians against the number of steps, on a log axis.
#
# **Say it aloud:** "a change t steps ago is multiplied by t step Jacobians; each has norm at most sigma max times the largest tanh slope."
#
# **Predict first:** for scales 0.9, 1.0 and 1.1, compute `scale^50` roughly (use `0.9^10 ≈ 0.35` and `1.1^10 ≈ 2.6`). Which line on a log axis goes down, which stays flat, which goes up?

# %%
scales = (0.9, 1.0, 1.1)    # <- edit me (try 0.5, 0.99, 1.5)
T = 50                      # <- edit me

for s in scales:
    print(f"scale {s}: bound scale^{T} = {s ** T:.4e}")
show(fNN14.fig_jacobian_norms, scales=scales, T=T)

# %% [markdown]
# **What to notice.** Left panel (states near zero): curves close to the bounds, down for 0.9 (to about 0.005), nearly flat for 1, up for 1.1 (to about 115). A largest singular value of 1 does not guarantee preservation; even the nearly zero states have slopes slightly below 1. Right panel (states pushed away from zero by inputs): every curve falls far below its dotted bound, because tanh slopes are then well below 1. The bound is an upper limit, not a prediction.

# %% [markdown]
# ## Step 6: clipping by norm
#
# The cell clips one gradient by hand and draws the chapter's clipping picture. Use finite real gradient entries and a squared sum that stay finite in float64, and a finite, strictly positive threshold. Convert entries before squaring or rescaling so an editable NumPy int32 or float16 input cannot overflow in its original dtype.
#
# **Say it aloud:** "if the norm is at least the threshold, multiply the gradient by threshold over norm."
#
# **Predict first:** `g = (3, 4)`, threshold 1. What is the norm, what is the factor, what is the clipped gradient, and what is its norm?

# %%
g = (3.0, 4.0)       # <- edit me
threshold = 1.0      # <- edit me (finite and strictly positive)

threshold = float(threshold)
if not math.isfinite(threshold) or threshold <= 0:
    raise ValueError("threshold must be finite and positive")

g = tuple(float(v) for v in g)  # widen NumPy scalars before multiplication
norm = math.sqrt(sum(v * v for v in g))
factor = threshold / norm if norm >= threshold else 1.0
clipped = [factor * v for v in g]
print("norm:", norm, " factor:", factor, " clipped:", [round(v, 6) for v in clipped])
print("norm after:", round(math.sqrt(sum(v * v for v in clipped)), 6))
show(fNN14.fig_clipping, g=g, threshold=threshold)

# %% [markdown]
# **What to notice.** Norm 5, factor 0.2, clipped `(0.6, 0.8)`, norm 1: the short arrow lies along the long one and ends on the circle. The right panel is the chapter's exploding example `h_50 = w^50`: without clipping the run is destroyed by its first update; with clipping the loss falls and then oscillates near the solution. The pre-clip norm is 5; the post-clip norm is 1. For plain gradient descent, the update length is the learning rate times the latter.

# %% [markdown]
# ## Step 7: padding and the state mask
#
# The cell runs the linear cell `h = x + h/2` on a sequence whose tail is padding, once with freezing and once without.
#
# **Say it aloud:** "where the mask is zero, copy the old state and do not read the input."
#
# **Predict first:** inputs (2, 99, −77), real length 1. What are the three states with freezing? What are they without?

# %%
inputs = [2.0, 99.0, -77.0]   # <- edit me
length = 1                    # <- edit me: how many positions are real

frozen, updated = [], []
h_f = h_u = 0.0
for t, v in enumerate(inputs):
    if t < length:
        h_f = v + 0.5 * h_f
    h_u = v + 0.5 * h_u
    frozen.append(h_f)
    updated.append(h_u)
print("with freezing:   ", frozen)
print("without the mask:", updated)

# %% [markdown]
# **What to notice.** With freezing: `2, 2, 2`, whatever the padding is. Without: `2, 100, −27`; the padding became the state. Change the padding values and run again: the first line does not move.

# %% [markdown]
# ## Step 7b: a batch mask needs a feature axis
#
# The cell compares a wrong (B,) mask with the intended (B,1) mask on finite, already computed candidates. With B = H = 2, both broadcast, but they choose different axes. To skip computing inactive candidates, keep the branch used in Step 7.
#
# **Say it aloud:** "m colon t None inserts one feature slot; each batch row's decision repeats across its features."
#
# **Predict first:** which rows should survive when the mask is True for the first batch member and False for the second?

# %%
import numpy as np

m = np.array([[True], [False]])       # (B=2, T=1)
candidate = np.array([[1, 2], [3, 4]]) # (B=2, H=2), finite values
old = np.array([[10, 20], [30, 40]])
wrong_mask = m[:, 0]                  # (B,), mistakenly aligns with features
right_mask = m[:, 0, None]            # (B, 1), repeats across features
print('mask shapes:', wrong_mask.shape, right_mask.shape)
print('wrong: selects columns:', np.where(wrong_mask, candidate, old).tolist())
print('right: selects rows:', np.where(right_mask, candidate, old).tolist())

# %% [markdown]
# **What to notice.** The wrong mask chooses columns: [[1,20],[3,40]]. The (B,1) mask chooses whole rows: [[1,2],[30,40]]. NumPy matches shapes from the right. The same feature axis is needed when broadcasting the reverse identity-route mask. A frozen step sends its total seed to the preceding state as a future contribution. Add the preceding time's direct seed before reversing that time: seeds (1,2,3) on a length-one sequence give totals 3, then 2+3 = 5, then 1+5 = 6.

# %% [markdown]
# ## Step 8: the LSTM cell line
#
# The cell computes one LSTM step from given gate values, the seed that reaches the previous cell, and the factor `f^T` on the direct cell route. Then it draws the chapter's LSTM picture.
#
# **Say it aloud:** "c equals f times the old c plus i times g; the seed of the old cell is the seed of the new cell times f."
#
# **Predict first:** with `f = i = o = 0.5`, `g = 0.5`, old cell 1: what is the new cell? If the forget gate stayed 0.5 for 50 steps, roughly how small is `0.5^50`? (Use `0.5^10 ≈ 0.001`.)

# %%
f_gate, i_gate, o_gate, g_cand = 0.5, 0.5, 0.5, 0.5   # <- edit me (gates between 0 and 1)
c_prev = 1.0                                          # <- edit me
gates = (0.5, 0.9, 0.99, 1.0)                         # <- edit me: forget-gate values to compare

c = f_gate * c_prev + i_gate * g_cand
v = math.tanh(c)
h_new = o_gate * v
c_bar = 1.0 * o_gate * (1 - v ** 2)          # hidden seed 1, no future cell seed
print(f"c = {c}   h = {h_new:.6f}")
print(f"c_bar = {c_bar:.6f}   seed sent to the previous cell = c_bar * f = {c_bar * f_gate:.6f}")
for f in gates:
    print(f"f = {f}: f^50 = {f ** 50:.3e}")
show(fNN14.fig_lstm, gates=gates, T=50)

# %% [markdown]
# **What to notice.** `c = 0.75`, `h ≈ 0.317574` (six decimal places), and the seed is halved by the forget gate (0.298293 to 0.149146). Over 50 steps `0.5^50 ≈ 9·10⁻¹⁶`, `0.9^50 ≈ 0.005`, `0.99^50 ≈ 0.6`, `1^50 = 1`. Long retention on this direct route needs gates close to 1 along the coordinate over time. A mean gate does not determine those products: fixed coordinates 0.1 and 0.9 have mean 0.5 but different products. The full derivative also includes hidden/gate routes.

# %% [markdown]
# ## Step 8b: finish the reverse through pre-activations and matrices
#
# The cell realizes the same gates with `x = (1,2)`, `h_prev = 1/2`, `c_prev = 1`. Every input column is `(1/4,-1/8)` and recurrent weight is `1/2`; biases cancel the recurrent contribution, except that the candidate bias also adds `atanh(1/2)`. A pre-activation is the input to an activation function. The three sigmoid pre-activations are gate logits; the tanh candidate pre-activation is not a logit. Here the three sigmoid logits are zero and the candidate is 1/2. `atanh` is the inverse of tanh.
#
# **Say it aloud:** "gate or candidate seed times slope gives pre-activation seed; input transpose times pre-activation seed gives the matrix contribution; add all gate routes into the old hidden state and keep the old cell seed separate."
#
# Write `v = tanh(3/4)` and `C = (1-v*v)/2`. Gate-value seeds in f, i, o, g order are `(C,C/2,v,C/2)`; slopes are `(1/4,1/4,1/4,3/4)`. Their products are `(C/4,C/8,v/4,3C/8)`. For each pre-activation seed qbar, the input matrix gets `(qbar,2*qbar)`, the recurrent matrix gets `qbar/2`, and the bias gets qbar. Summing the four seeds to S gives `dx = (S/4,-S/8)`, `dh_prev = S/2`, and the separate `dc_prev = C/2`.
#
# **Predict first:** why is the second entry of every input-matrix gradient twice the first? Which input value sets that ratio? Predict before running the table and the independent finite differences.

# %%
import numpy as np

# Two input features, one hidden feature. Order throughout: f, i, o, g.
x = np.array([1.0, 2.0])
h_prev, c_prev = 0.5, 1.0
W = np.array([[0.25, -0.125]] * 4)  # row a stores W_a[:, 0]
U = np.full(4, 0.5)                 # U_a is a 1-by-1 matrix
bias = np.array([-0.25, -0.25, -0.25, np.arctanh(0.5) - 0.25])


def forward(x, h_prev, c_prev, W, U, bias):
    q = W @ x + h_prev * U + bias
    f, i, o = 1 / (1 + np.exp(-q[:3]))
    g = np.tanh(q[3])
    c = f * c_prev + i * g
    return o * np.tanh(c), (q, f, i, o, g, c)


loss, (q, f, i, o, g, c) = forward(x, h_prev, c_prev, W, U, bias)
v = np.tanh(c)
c_bar = o * (1 - v * v)             # objective L = h: hidden seed 1, future cell seed 0
gate_bar = np.array([c_bar * c_prev, c_bar * g, v, c_bar * i])
slopes = np.array([f * (1-f), i * (1-i), o * (1-o), 1-g*g])
q_bar = gate_bar * slopes
dW = q_bar[:, None] * x[None, :]    # each row holds the two entries of x^T q_bar_a
dU, db = h_prev * q_bar, q_bar.copy()
dx, dh_prev, dc_prev = q_bar @ W, q_bar @ U, c_bar * f
print("q (f, i, o, g):", np.round(q, 6).tolist())
print(f"c = {c:.6f}  h = {loss:.6f}  c_bar = {c_bar:.6f}")
print("gate   gate_bar    slope     q_bar     dW_a[0]  dW_a[1]    dU_a      db_a")
for k, a in enumerate("fiog"):
    print(f" {a}    {gate_bar[k]:9.6f} {slopes[k]:8.6f} {q_bar[k]:9.6f}"
          f" {dW[k, 0]:10.6f} {dW[k, 1]:9.6f} {dU[k]:9.6f} {db[k]:9.6f}")
print("dx:", np.round(dx, 6).tolist(), f" dh_prev: {dh_prev:.6f}  dc_prev: {dc_prev:.6f}")

# Independent check: perturb every input, previous state, weight and bias in the forward only.
args = [x, np.array(h_prev), np.array(c_prev), W, U, bias]
grads = [dx, np.array(dh_prev), np.array(dc_prev), dW, dU, db]
checks = []
eps = 1e-6
for k, (arg, grad) in enumerate(zip(args, grads)):
    for index in np.ndindex(arg.shape):
        plus, minus = [a.copy() for a in args], [a.copy() for a in args]
        plus[k][index] += eps
        minus[k][index] -= eps
        fd = (forward(*plus)[0] - forward(*minus)[0]) / (2 * eps)
        checks.append(np.isclose(fd, grad[index], rtol=1e-6, atol=1e-8))
print("every input/state/parameter derivative agrees with finite differences:", bool(all(checks)))

# %% [markdown]
# **What to notice.** The f row has input-matrix entries approximately 0.074573 and 0.149146 (six decimal places). The ratio is set by `x = (1,2)`. Both previous-state seeds are nonzero and have different values. `W[k]` stores gate k's input column as a row for printing. The finite-difference loop perturbs every input, state and parameter in the forward equations; its True checks this example without using the reverse formulas to form the estimates.

# %% [markdown]
# ## Step 8c: a full reset-before GRU reverse
#
# The cell follows the lesson's two-coordinate GRU example. It has one state. Gates are r = (1/2,3/4), z = (1/4,1/2), candidate n = (-1/2,1/2), and previous state (1/2,-1/2). Fixed biases realize these values with nonzero input and recurrent matrices. The objective h[0] + 2*h[1] supplies seed (1,2).
#
# **Say it aloud:** "candidate pre-activation seed times U n transpose reaches u; split u into reset and old-state routes; add all four old-state routes."
#
# **Predict first:** the candidate pre-activation seed is (3/16,3/4) and U_n is [[1,2],[3,4]]. Compute u_bar by multiplying by U_n transpose. Which old-state input belongs in the candidate-matrix outer product: h_prev or u?

# %%
import numpy as np

# One input feature, two hidden features; gate order r, z, n.
x = np.array([1.0])
h_prev = np.array([0.5, -0.5])
seed = np.array([1.0, 2.0])                  # objective L = h[0] + 2*h[1]
W = np.array([[[0.25, -0.5]], [[-0.25, 0.5]], [[0.25, -0.5]]])
U = np.array([[[0.5, 0.0], [0.0, 0.5]],
              [[0.25, 0.0], [0.0, 0.5]],
              [[1.0, 2.0], [3.0, 4.0]]])
r_target = np.array([0.5, 0.75])
u_target = r_target * h_prev
bias = np.array([
    np.array([0.0, np.log(3.0)]) - x @ W[0] - h_prev @ U[0],
    np.array([-np.log(3.0), 0.0]) - x @ W[1] - h_prev @ U[1],
    np.arctanh(np.array([-0.5, 0.5])) - x @ W[2] - u_target @ U[2],
])


def forward(x, h_prev, W, U, bias):
    r = 1 / (1 + np.exp(-(x @ W[0] + h_prev @ U[0] + bias[0])))
    z = 1 / (1 + np.exp(-(x @ W[1] + h_prev @ U[1] + bias[1])))
    u = r * h_prev
    n = np.tanh(x @ W[2] + u @ U[2] + bias[2])
    h = (1-z) * h_prev + z * n
    return h @ seed, (r, z, u, n, h)


loss, (r, z, u, n, h) = forward(x, h_prev, W, U, bias)
n_bar = seed * z
z_bar = seed * (n-h_prev)
q_n_bar = n_bar * (1-n*n)
u_bar = q_n_bar @ U[2].T
r_bar = u_bar * h_prev
q_r_bar = r_bar * r * (1-r)
q_z_bar = z_bar * z * (1-z)
q_bar = np.array([q_r_bar, q_z_bar, q_n_bar])
routes = np.array([seed*(1-z), u_bar*r, q_r_bar @ U[0].T, q_z_bar @ U[1].T])
dh_prev = routes.sum(axis=0)
dx = sum(q_bar[k] @ W[k].T for k in range(3))
dW = np.array([np.outer(x, q_bar[k]) for k in range(3)])
dU = np.array([np.outer(h_prev, q_r_bar), np.outer(h_prev, q_z_bar), np.outer(u, q_n_bar)])
db = q_bar.copy()
format_row = lambda a: np.round(a, 6).tolist()
print('r:', format_row(r), 'z:', format_row(z), 'u:', format_row(u), 'n:', format_row(n), 'h:', format_row(h))
print('n_bar:', format_row(n_bar), 'z_bar:', format_row(z_bar))
print('q_n_bar:', format_row(q_n_bar), 'u_bar:', format_row(u_bar), 'r_bar:', format_row(r_bar))
print('q_r_bar:', format_row(q_r_bar), 'q_z_bar:', format_row(q_z_bar))
for name, route in zip(('direct', 'through u', 'reset logit', 'write logit'), routes):
    print('h_prev route', name + ':', format_row(route))
print('dx:', format_row(dx), 'dh_prev:', format_row(dh_prev))
for k, gate in enumerate('rzn'):
    print(gate, 'dW:', format_row(dW[k]), 'dU:', format_row(dU[k]), 'db:', format_row(db[k]))

# Perturb every input, old-state, weight and bias entry, keeping the other arguments fixed.
args = [x, h_prev, W, U, bias]
grads = [dx, dh_prev, dW, dU, db]
eps = 1e-6
checks = []
for k, (arg, grad) in enumerate(zip(args, grads)):
    for index in np.ndindex(arg.shape):
        plus, minus = [a.copy() for a in args], [a.copy() for a in args]
        plus[k][index] += eps
        minus[k][index] -= eps
        fd = (forward(*plus)[0] - forward(*minus)[0]) / (2*eps)
        checks.append(np.isclose(fd, grad[index], rtol=1e-6, atol=1e-8))
print('every input/state/parameter derivative agrees with finite differences:', bool(all(checks)))
print('using h_prev instead of u gives the right dU_n:', bool(np.allclose(np.outer(h_prev, q_n_bar), dU[2])))
assert all(checks)

# %% [markdown]
# **What to notice.** u_bar = (27/16,57/16). The four old-state routes sum to (423/256,3845/1024), and the input derivative is 193/1024. dU_n uses u = (1/4,-3/8), so its rows are (3/64,3/16) and (-9/128,-9/32). The last two lines confirm every finite-difference comparison and reject the ungated-state substitution. Over a sequence, add these per-step parameter contributions and send dh_prev to the preceding time as a future contribution; add that time's direct seed before reversing its cell.

# %% [markdown]
# ## Step 9: path length, recurrent network against self-attention
#
# The cell measures the influence of the first input on the last output for several sequence lengths, for a tanh recurrent layer and for one self-attention layer, and draws the chapter's last picture. Here influence is the **Frobenius norm** of their Jacobian J: `sqrt(sum of every J[i,j]**2)`, computed by `np.linalg.norm(J)`. Step 5 used `np.linalg.norm(J, 2)`, the largest singular value. For the two-by-two identity these are `sqrt(2)` and 1, respectively.
#
# The last position's query q stays fixed when the first input changes (`n >= 2`). The first key changes score `s_0`. Write `Z = sum_k exp(s_k)` and `a_j = exp(s_j)/Z`. The numerator derivative is `1_{j=0} exp(s_j)` and the denominator derivative is `exp(s_0)`. The quotient rule gives `[1_{j=0} exp(s_j) Z - exp(s_j) exp(s_0)]/Z**2`. Factoring `exp(s_j)/Z` gives `a_j*(1_{j=0}-a_0)`, where the indicator is 1 only at j = 0. Thus `delta a_j = a_j*(1_{j=0}-a_0)*delta s_0` for every weight. Summing `delta a_j * v_j` yields `a_0*(v_0-out)*delta s_0`. Also `delta s_0 = delta x_1 W_k q^T / sqrt(d)` and the first value changes by `delta x_1 W_v`. Thus the Jacobian is `a_0 W_v + outer(W_k q^T/sqrt(d), a_0*(v_0-out))`. This explains both terms in the figure script; the first key affects every normalized weight.
#
# **Say it aloud:** "in the recurrent network the first input reaches the last state through n steps; in this unmasked self-attention layer it reaches the last output in one. A mask can remove a route; the first-to-last route also remains allowed under a causal mask."
#
# **Predict first:** from n = 2 to n = 64, by roughly how many powers of ten does the recurrent influence fall if each step multiplies by at most 0.9 and by tanh slopes? And the attention influence, if it behaves like 1/n?

# %%
lengths = (2, 4, 8, 16, 32, 64)   # <- edit me
scale = 0.9                       # <- edit me: singular values of the recurrent matrix

ns, rnn_values, attention_values = fNN14.path_influence(lengths=lengths, scale=scale)
print("   n   recurrent   attention")
for n, r_val, a_val in zip(ns, rnn_values, attention_values):
    print(f"{n:4d}  {r_val:10.3e}  {a_val:10.3e}")
show(fNN14.fig_path_length, lengths=lengths, scale=scale)

# %% [markdown]
# **What to notice.** The recurrent influence falls from 1.7 to `5·10⁻¹⁶`: fifteen powers of ten. The attention influence falls from 1.6 to 0.04, close to the dotted `1/n` line: these are medians of different random inputs and projection matrices at each n. The derivative contains both the first attention weight and a matrix factor that also varies. This experiment does not isolate the effect of the weight; it shows no product of n recurrent factors in the attention route. The Maximum Path Length column of the Transformer paper's Table 1 gives `O(n)` for recurrent layers and `O(1)` for self-attention.

# %% [markdown]
# ## Try it 1
#
# Use `bptt` from step 4 with `x = (1, 0.5, -1)`, `w_x = 1`, `w_h = 0.5`, and the objective `L = h_3` only (direct seeds `(0, 0, 1)`). Predict: is `dW_h` larger or smaller than with seeds `(0, 1, 2)`? Then compute it and check with a finite difference.

# %%
x1 = (1.0, 0.5, -1.0)
_, rows1, _, dW_h1, _ = bptt(x1, 1.0, 0.5, (0.0, 0.0, 1.0))


def last_state(w):
    hh = 0.0
    for v in x1:
        hh = math.tanh(v * 1.0 + hh * w)
    return hh


fd1 = (last_state(0.5 + 1e-6) - last_state(0.5 - 1e-6)) / 2e-6
print(f"dW_h = {dW_h1:.6f}   finite difference = {fd1:.6f}")
print("contributions (t = 3, 2, 1):", [round(r[3], 4) for r in rows1])
assert abs(dW_h1 - fd1) < 1e-8

# %% [markdown]
# **Worked answer.** All decimal states and seeds here are rounded to four places. Time 3: total 1, slope `1 − h_3² ≈ 1 − 0.5694² ≈ 0.6758`, `z̄_3 ≈ 0.6758`, contribution `h_2·z̄_3 ≈ 0.7068·0.6758 ≈ 0.4777`, sent approximately 0.3379. Time 2: total approximately 0.3379, slope approximately 0.5004, `z̄_2 ≈ 0.1691`, contribution approximately `0.7616·0.1691 ≈ 0.1288`. Time 1: contribution 0. Sum approximately 0.6065, smaller than 1.594 because fewer and weaker seeds enter.

# %% [markdown]
# ## Try it 2
#
# A recurrent matrix has all singular values equal to 0.8. Without running the plot: what is the bound on the norm of a 20-step Jacobian product? After how many steps does the bound fall below one thousandth?

# %%
print(f"0.8^20 = {0.8 ** 20:.5f}")
steps_needed = next(t for t in range(1, 1000) if 0.8 ** t < 1e-3)
print("first t with 0.8^t < 0.001:", steps_needed)
assert steps_needed == 31

# %% [markdown]
# **Worked answer.** `0.8^10 ≈ 0.1074` (four places), so `0.8^20 ≈ 0.1074² ≈ 0.01153` (five places). For one thousandth: `0.8^30 ≈ 0.1074³ ≈ 0.00124`, still above; `0.8^31 ≈ 0.00099` (five places), below. So 31 steps.

# %% [markdown]
# ## Try it 3
#
# Two gradient arrays: `(1, 2, 2)` and `(4)`. Clip them together to global norm 2.5. Then clip each one separately to 2.5 and compare the directions.

# %%
g_a, g_b = np.array([1.0, 2.0, 2.0]), np.array([4.0])
total = math.sqrt(float((g_a ** 2).sum() + (g_b ** 2).sum()))
together = (g_a * 2.5 / total, g_b * 2.5 / total)
separate = (g_a * min(1.0, 2.5 / np.linalg.norm(g_a)), g_b * min(1.0, 2.5 / np.linalg.norm(g_b)))
print("global norm:", total)
print("together:", together[0].tolist(), together[1].tolist(), " ratio of norms:", np.linalg.norm(together[0]) / np.linalg.norm(together[1]))
print("separate:", np.round(separate[0], 4).tolist(), separate[1].tolist(), " ratio of norms:", np.linalg.norm(separate[0]) / np.linalg.norm(separate[1]))
assert total == 5.0

# %% [markdown]
# **Worked answer.** Global norm: `√(1 + 4 + 4 + 16) = 5`; factor `2.5/5 = 0.5`; result `(0.5, 1, 1)` and `(2)`; the ratio of the two arrays' norms stays `3 : 4 = 0.75`. Separately: the first array has norm 3 and is scaled by `2.5/3`, the second has norm 4 and is scaled by `2.5/4`; both end with norm 2.5, ratio 1. The direction of the full gradient has changed.

# %% [markdown]
# ## Try it 4
#
# Token losses of two sequences: A `(2, 4)`, B `(1, 1, 1, 1, 1, 1)`. Compute the token mean and the sequence mean. Which sequence dominates each?

# %%
loss_A, loss_B = [2.0, 4.0], [1.0] * 6
token_mean = (sum(loss_A) + sum(loss_B)) / (len(loss_A) + len(loss_B))
sequence_mean = (sum(loss_A) / len(loss_A) + sum(loss_B) / len(loss_B)) / 2
print("token mean:", token_mean, "  sequence mean:", sequence_mean)
assert (token_mean, sequence_mean) == (1.5, 2.0)

# %% [markdown]
# **Worked answer.** Token mean: `(6 + 6)/8 = 1.5`; B has six of the eight tokens, so B dominates. Sequence mean: A's mean is 3, B's is 1, and `(3 + 1)/2 = 2`; each sequence counts equally, so A's two tokens weigh `1/4` each and B's six tokens `1/12` each.

# %% [markdown]
# ## Try it 5
#
# Complementing a sigmoid gate negates its logit: `1 - 1/(1+exp(-q)) = exp(-q)/(1+exp(-q)) = 1/(1+exp(q)) = sigmoid(-q)`. Multiplying numerator and denominator by exp(q) gives the middle equality. If q = xW + hU + b, its negative uses -W, -U and -b.
#
# A GRU-style update with old state `0.8`, candidate `−0.4` and gate value `0.1`. Compute the new state when the gate means "share of the candidate to write" and when it means "share of the old state to keep".

# %%
h_old, cand, gate = 0.8, -0.4, 0.1
write_reading = (1 - gate) * h_old + gate * cand
retain_reading = gate * h_old + (1 - gate) * cand
print("write reading:", round(write_reading, 6), "  retain reading:", round(retain_reading, 6))
assert round(write_reading, 6) == 0.68 and round(retain_reading, 6) == -0.28

# %% [markdown]
# **Worked answer.** Write reading: `0.9·0.8 + 0.1·(−0.4) = 0.72 − 0.04 = 0.68`: the state hardly moves. Retain reading: `0.1·0.8 + 0.9·(−0.4) = 0.08 − 0.36 = −0.28`: the state is almost replaced. One number, two functions; the convention must be read from the equations.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [chapter](../../prereq/research/neural_networks/14_sequence_networks_and_temporal_gradients.md) and work its "More practice, fully worked" section on paper.
