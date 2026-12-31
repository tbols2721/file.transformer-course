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
# # Prereq NN01 workbench: neurons, decision boundaries and learned representations
#
# Companion to [chapter 01 of the neural-network part](../../prereq/research/neural_networks/01_neurons_and_representations.md). The notebook follows the chapter's order. Read the chapter's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the weights, bias and input of the single neuron; the weights and bias of the boundary picture; the candidate line for XOR; the hidden weights of the ReLU network; the output weights of the tanh network. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end. The notebook uses the standard library, NumPy and Matplotlib. The comparison with `torch` is in the chapter (snippet NN01-13).

# %% [markdown]
# ## Step 0: imports and the chapter's figure script
#
# This cell loads the tools. The chapter's figures are drawn by `code/prereq_steps/figures/fNN01.py`; the cell loads that file by its path so that the notebook can draw the same pictures and reuse its drawing helpers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name `np`.
#
# **Predict first:** the cell prints the names of the figures the script can draw. The chapter shows eight pictures. How many names do you expect?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN01.py"
spec = importlib.util.spec_from_file_location("fNN01", script)
fNN01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN01)

TMP = Path(tempfile.mkdtemp(prefix="pqNN01_"))
FIGS = dict(fNN01.FIGURES)


def show(name):
    """Draw one of the chapter's figures again and display it."""
    target = TMP / name
    FIGS[name](plt, target)
    display(Image(filename=str(target)))


CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
XOR = (0, 1, 1, 0)
print(sorted(FIGS))

# %% [markdown]
# **What to notice.** Eight names, each starting with `NN01_`. `show("NN01_neuron_by_hand.png")` draws one of them from the script, not from a stored file. `CORNERS` and `XOR` hold the truth table in the chapter's order.

# %% [markdown]
# ## Step 1: one neuron by hand
#
# The cell computes one neuron in four stages and prints every stage: each product, the sum, the bias, the activation.
#
# **Say it aloud:** "a equals w one x one plus w two x two plus b; h equals the larger of zero and a."
#
# **Predict first:** with `w = (3, 4)`, `b = 1`, `x = (2, -1)`, write the two products, the sum, the preactivation and the ReLU output before you run.

# %%
w = (3, 4)        # <- edit me
b = 1             # <- edit me
x = (2, -1)       # <- edit me

total = 0
for k in range(len(w)):
    term = w[k] * x[k]
    total = total + term
    print("k =", k, ":", w[k], "*", x[k], "=", term, "  running total =", total)
a = total + b
h = max(0, a)
print("preactivation a =", total, "+", b, "=", a)
print("ReLU output h = max(0,", a, ") =", h)

# %% [markdown]
# **What to notice.** Products 6 and −4, sum 2, preactivation 3, output 3: row A of the chapter's table. Change `x` to `(0, -1)` (row B): the preactivation becomes −3 and ReLU returns 0. Change `x` to `(-1, 0.5)` (row D): the preactivation is exactly 0.

# %% [markdown]
# ## Step 2: the picture of the neuron and of ReLU
#
# The cell draws the chapter's first figure from the figure script.
#
# **Say it aloud:** "negative preactivations give zero; positive preactivations pass through."
#
# **Predict first:** on the ReLU graph, which of the five inputs A to E sit on the flat part?

# %%
show("NN01_neuron_by_hand.png")

# %% [markdown]
# **What to notice.** B and E (negative preactivation) are on the flat part, D is at the corner, A and C are on the sloped part. The left panel is the cell above as boxes and arrows.

# %% [markdown]
# ## Step 3: the loss of a constant model
#
# The cell evaluates the total squared loss of the model "predict θ for every example" on the targets 2 and 6, for several θ, and compares it with the completed-square formula `2(θ−4)²+8`.
#
# **Say it aloud:** "the loss at theta is the square of the quantity theta minus two, plus the square of the quantity theta minus six."
#
# **Predict first:** which θ gives the smallest loss, and what is that loss? Is it zero?

# %%
targets = (2, 6)                # <- edit me
thetas = (2, 3, 4, 5, 6)        # <- edit me

for theta in thetas:
    losses = [(theta - y) ** 2 for y in targets]
    print("theta =", theta, " losses:", losses, " total:", sum(losses), " formula 2(theta-4)^2+8:", 2 * (theta - 4) ** 2 + 8)

grid = np.linspace(0, 8, 161)
curve = sum((grid - y) ** 2 for y in targets)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(grid, curve, color=fNN01.BLUE, linewidth=2)
best = grid[np.argmin(curve)]
ax.scatter([best], [curve.min()], color=fNN01.ORANGE, edgecolor="black", s=80, zorder=5)
ax.set_xlabel("parameter θ")
ax.set_ylabel("total squared loss")
ax.set_title(f"lowest point at θ = {best:g}, loss {curve.min():g}")
ax.grid(True, color="#dddddd")
plt.show()

# %% [markdown]
# **What to notice.** The smallest loss is 8 at θ = 4, the mean of the targets, and it is not zero: the best constant is still wrong on both examples. The formula column equals the total column only for the targets `(2, 6)`; change `targets` to `(2, 6, 10)` and the curve's lowest point moves to the new mean, 6, while the formula column (written for the old targets) no longer matches.

# %% [markdown]
# ## Step 4: the decision boundary as a line
#
# The cell turns `w₁x₁ + w₂x₂ + b = 0` into `x₂ = m·x₁ + q` with exact fractions, finds two points on the line, and checks that the weight vector is perpendicular to the step between them.
#
# **Say it aloud:** "the boundary is where the score is zero; its slope is minus w one over w two."
#
# **Predict first:** for `w = (3, 4)`, `b = 1`: the slope, the intercept, and the dot product of w with a step along the line.

# %%
w1, w2, bias = Fraction(3), Fraction(4), Fraction(1)     # <- edit me (keep w2 nonzero)

slope, intercept = -w1 / w2, -bias / w2
print("x2 =", slope, "* x1 +", intercept)
P = (Fraction(1), slope * 1 + intercept)
Q = (Fraction(-3), slope * (-3) + intercept)
step = (Q[0] - P[0], Q[1] - P[1])
print("P =", [str(v) for v in P], " score at P:", w1 * P[0] + w2 * P[1] + bias)
print("Q =", [str(v) for v in Q], " score at Q:", w1 * Q[0] + w2 * Q[1] + bias)
print("step along the line:", [str(v) for v in step], "  w . step =", w1 * step[0] + w2 * step[1])
print("score one full w away from P:", w1 * (P[0] + w1) + w2 * (P[1] + w2) + bias, " = w1^2 + w2^2 =", w1 ** 2 + w2 ** 2)

# %% [markdown]
# **What to notice.** Slope −3/4, intercept −1/4. Both points have score 0, and `w . step` is 0: walking along the line does not change the score. One full copy of w away from the line the score is `w₁² + w₂²`. These statements stay true for any weights you type, as long as `w2` is not zero.

# %% [markdown]
# ## Step 5: a boundary you can move
#
# The cell draws the boundary, the shaded side where the score is at least zero, the weight vector as an arrow from the point of the line nearest the origin, and the starting boundary as a dotted line for comparison. To find that nearest point, walk from the origin by `−t·w` until `a(−t·w)=bias−t(w₁²+w₂²)=0`. Thus `t=bias/(w₁²+w₂²)`, and the foot is `−bias·w/(w₁²+w₂²)`. The denominator requires a nonzero weight vector; keep `w2` nonzero too because the last line prints a slope.
#
# **Say it aloud:** "the weights turn the line; the bias slides it; the arrow points to the positive side."
#
# **Predict first:** change only `bias` from −2 to 0. Does the line turn, or slide? Then multiply all three numbers by 3. What changes in the picture?

# %%
w1, w2, bias = 1.0, 2.0, -2.0      # <- edit me
start = (1.0, 2.0, -2.0)

lim = (-3.5, 4.5)
fig, ax = plt.subplots(figsize=(5.6, 5.6))
fNN01._boundary(ax, w1, w2, bias, lim)
fNN01._boundary(ax, *start, lim, color=fNN01.GREY, style=":", shade=False)
n2 = w1 * w1 + w2 * w2
foot = (-bias * w1 / n2, -bias * w2 / n2)
fNN01._arrow(ax, foot, (foot[0] + w1, foot[1] + w2), fNN01.ORANGE)
ax.set_xlim(*lim)
ax.set_ylim(*lim)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")
ax.set_title(f"a = {w1:g}·x₁ + {w2:g}·x₂ + ({bias:g});  shaded: a ≥ 0;  arrow: w")
plt.show()
print("slope:", -w1 / w2, " intercept:", -bias / w2)

# %% [markdown]
# **What to notice.** With the starting values the solid line covers the dotted one. Changing `bias` keeps the slope and moves the intercept: the line slides. Changing a weight changes the slope: the line turns. Multiplying all three by 3 leaves slope and intercept unchanged, so the line stays, and only the arrow becomes three times as long. The chapter's six-panel figure shows these cases side by side: run `show("NN01_weight_bias_grid.png")` in a new cell to see it.

# %% [markdown]
# ## Step 6: try to separate XOR with one line
#
# The cell applies the rule "predict one when the score is at least zero" to the four corners for a line you choose, counts the correct rows, and draws the line with the four XOR points. Then it searches a grid of 15,625 lines.
# In `sum(g == t for g, t in zip(got, XOR))`, `zip` pairs each predicted label with its target. Each comparison gives `True` or `False`; in the sum these contribute 1 or 0, so the sum counts correct rows. The later search uses the same counting rule.
#
# **Say it aloud:** "exclusive or: one when exactly one input is one."
#
# **Predict first:** can you find numbers that get all four rows right? What is the largest number of correct rows you expect from the search?

# %%
w1, w2, bias = 1.0, 1.0, -0.5      # <- edit me: try to get 4 of 4

got = tuple(1 if w1 * x1 + w2 * x2 + bias >= 0 else 0 for x1, x2 in CORNERS)
right = sum(g == t for g, t in zip(got, XOR))
print("predictions:", got, " targets:", XOR, " correct rows:", right, "of 4")

fig, ax = plt.subplots(figsize=(4.8, 4.8))
fNN01._boundary(ax, w1, w2, bias, (-0.6, 1.9))
fNN01._points(ax, CORNERS, XOR)
ax.set_xlim(-0.6, 1.9)
ax.set_ylim(-0.6, 1.9)
ax.set_aspect("equal")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")
ax.set_title(f"{right} of 4 correct (triangle: target 1, circle: target 0)")
plt.show()

values = [Fraction(k, 4) for k in range(-12, 13)]
best = 0
for u1, u2, u0 in product(values, repeat=3):
    pred = tuple(1 if u1 * x1 + u2 * x2 + u0 >= 0 else 0 for x1, x2 in CORNERS)
    best = max(best, sum(g == t for g, t in zip(pred, XOR)))
print("lines searched:", len(values) ** 3, " most rows any line gets right:", best)
u1, u2, u0 = Fraction(7, 3), Fraction(-5, 2), Fraction(1, 9)
print("diagonal sums of the scores:", u0 + (u1 + u2 + u0), "and", (u1 + u0) + (u2 + u0))

# %% [markdown]
# **What to notice.** Three of four is the most any line reaches, by hand and in the search. The last line shows why: the scores at `(0,0)` and `(1,1)` add to the same number as the scores at `(1,0)` and `(0,1)`, for any weights. XOR needs the first sum negative and the second not. The search is evidence; the eight-step argument in the chapter is the proof.

# %% [markdown]
# ## Step 7: two ReLU features move the points
#
# The cell computes the hidden values of a two-unit ReLU layer for the four corners and draws the four examples in the hidden plane, with the output neuron's line.
#
# **Say it aloud:** "h one is the larger of zero and x one minus x two; the hidden representation of an input is its pair of hidden values."
#
# **Predict first:** where do `(0,0)` and `(1,1)` land in the hidden plane? Then change the first hidden unit's weights to `(1, 1)` and predict whether one line still separates the classes.

# %%
W = [[1.0, -1.0],      # <- edit me: input weights of hidden unit 1
     [-1.0, 1.0]]      # <- edit me: input weights of hidden unit 2
hidden_bias = [0.0, 0.0]            # <- edit me
out_w, out_b = (1.0, 1.0), -0.5     # <- edit me: the output neuron

hidden_points = []
print("x       h1    h2    score  label target")
for (x1, x2), t in zip(CORNERS, XOR):
    hs = [max(0.0, W[j][0] * x1 + W[j][1] * x2 + hidden_bias[j]) for j in range(2)]
    score = out_w[0] * hs[0] + out_w[1] * hs[1] + out_b
    hidden_points.append(tuple(hs))
    print((x1, x2), f"{hs[0]:5.2f} {hs[1]:5.2f}  {score:6.2f}  {int(score >= 0):5d} {t:6d}")

fig, ax = plt.subplots(figsize=(4.8, 4.8))
fNN01._boundary(ax, out_w[0], out_w[1], out_b, (-0.6, 2.4))
fNN01._points(ax, hidden_points, XOR)
ax.set_xlim(-0.6, 2.4)
ax.set_ylim(-0.6, 2.4)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.set_xlabel("hidden feature h₁")
ax.set_ylabel("hidden feature h₂")
ax.set_title("the four examples in the hidden plane")
plt.show()

# %% [markdown]
# **What to notice.** With the chapter's weights both circles land on `(0, 0)` and the triangles on `(1, 0)` and `(0, 1)`: only three distinct points are visible, and the line separates them. With hidden unit 1 changed to `(1, 1)` the points land elsewhere, and the labels in the table show whether the same output line still works (it does not: the row `(1, 1)` becomes wrong). The hidden layer decides where the points go; the output neuron can only draw one line through the result.

# %% [markdown]
# ## Step 8: without the bend, two layers are one
#
# The cell composes two affine layers with no activation and compares the result with the single combined layer `(CA)x + (Cb + d)`.
#
# **Say it aloud:** "z equals C A times x, plus C b plus d."
#
# **Predict first:** for `A = [[2, 1], [0, 3]]`, `b = (1, -1)`, `C = (1, -2)`, `d = 4`: the two combined weights and the combined bias.

# %%
A = np.array([[2, 1], [0, 3]])     # <- edit me
b_vec = np.array([1, -1])          # <- edit me
C = np.array([1, -2])              # <- edit me
d = 4                              # <- edit me

print("combined weights C A =", C @ A, "  combined bias C b + d =", C @ b_vec + d)
for x in (np.array([1, 1]), np.array([-2, 5]), np.array([0, 0])):
    print("x =", x, " two layers:", C @ (A @ x + b_vec) + d, " one layer:", (C @ A) @ x + (C @ b_vec + d))
print("default XOR classifier without ReLU, bias -0.5 kept:", [1 * (x1 - x2) + 1 * (x2 - x1) - 0.5 for x1, x2 in CORNERS])

# %% [markdown]
# **What to notice.** Combined weights `[2, -5]`, combined bias 7, and the two columns agree for every input and for any numbers you type. The last line removes only ReLU from the default XOR classifier of Step 7: keeping its output bias −0.5 gives −0.5 everywhere. The chapter's earlier zero-bias network would instead give zero everywhere.

# %% [markdown]
# ## Step 9: tanh and the sigmoid from their formulas
#
# The cell computes tanh from the two exponentials, compares with the library function, and computes the sigmoid of three logits.
#
# **Say it aloud:** "tanch of a equals e to the a minus e to the minus a, over e to the a plus e to the minus a."
#
# **Predict first:** `tanh(0)`; the sign of `tanh(-0.5)`; the sigmoid of 0.

# %%
values_a = (0.0, 0.5, -0.5, 1.5)     # <- edit me

for a in values_a:
    up, down = math.exp(a), math.exp(-a)
    print(f"a = {a:5.2f}  e^a = {up:.6f}  e^-a = {down:.6f}  formula = {(up - down) / (up + down):9.6f}  math.tanh = {math.tanh(a):9.6f}")
for z in (0.0, 0.996937, -0.927876):
    print(f"z = {z:9.6f}  sigmoid = {1 / (1 + math.exp(-z)):.6f}")
show("NN01_tanh_sigmoid.png")

# %% [markdown]
# **What to notice.** `tanh(0) = 0`, `tanh(-0.5) = -tanh(0.5)`, and the sigmoid of 0 is 0.5. The formula and the library agree to the printed digits. In the picture, tanh never reaches the dotted lines at ±1.

# %% [markdown]
# ## Step 10: the hand-chosen tanh network, plain Python and NumPy
#
# The cell runs the 2-2-1 tanh network on the four corners twice: with loops over single numbers, and with NumPy arrays for all four inputs at once. It prints both and the largest difference.
# `plain[i]` stores `(h₁, h₂, z, p)` for input row i, so `plain[i][2]` selects its logit (positions start at zero). `z_all[i]` selects the matching NumPy logit. The generator inside `max` visits `i=0,1,2,3`, producing one absolute logit difference per input; `max` keeps the largest. This notebook checks four logits. The chapter's NN01-13 also checks the hidden values and probabilities, for 16 comparisons per library.
#
# **Say it aloud:** "X at W transpose plus b: every input row through every hidden unit."
#
# **Predict first:** the four labels. Then double `v` and `c` and predict what happens to the labels and to the probabilities.

# %%
W = [[1.0, 1.0], [1.0, 1.0]]
b_hidden = [-0.5, -1.5]
v = [4.0, -4.0]      # <- edit me: try [8.0, -8.0] together with c = -5.4
c = -2.7             # <- edit me

plain = []
for x in CORNERS:
    hs = [math.tanh(b_hidden[j] + sum(W[j][k] * x[k] for k in range(2))) for j in range(2)]
    z = c + sum(v[j] * hs[j] for j in range(2))
    plain.append((hs[0], hs[1], z, 1 / (1 + math.exp(-z))))

X = np.array(CORNERS, dtype=float)
H = np.tanh(X @ np.array(W).T + np.array(b_hidden))
z_all = H @ np.array(v) + c
p_all = 1 / (1 + np.exp(-z_all))
print("shapes: X", X.shape, " H", H.shape, " z", z_all.shape)
print("x        h1         h2         z          p         label target   (NumPy z)")
for i, x in enumerate(CORNERS):
    h1, h2, z, p = plain[i]
    print(x, f"{h1:10.6f} {h2:10.6f} {z:10.6f} {p:9.6f} {int(p >= 0.5):5d} {XOR[i]:6d}   {z_all[i]:10.6f}")
worst = max(abs(plain[i][2] - z_all[i]) for i in range(4))
print("plain Python and NumPy logits agree to within 1e-12:", worst < 1e-12)
show("NN01_xor_hidden_tanh.png")

# %% [markdown]
# **What to notice.** Labels `0, 1, 1, 0` with probabilities 0.283 and 0.730. Doubling `v` and `c` doubles every logit: the labels stay and the probabilities move to 0.135 and 0.880. In the picture the two triangles coincide in the hidden plane. Parameter count: `2·2 + 2 + 2 + 1 = 9`.

# %% [markdown]
# ## Try it 1
#
# A neuron has `w = (-2, 3)`, `b = 2` (the chapter's exercise 1). Compute the preactivation and the ReLU output for `x = (4, 1)`, then for `x = (1, 1)`.

# %%
w_try, b_try = (-2, 3), 2
for x_try in ((4, 1), (1, 1)):
    a_try = w_try[0] * x_try[0] + w_try[1] * x_try[1] + b_try
    print("x =", x_try, " products:", w_try[0] * x_try[0], w_try[1] * x_try[1], " a =", a_try, " ReLU:", max(0, a_try))
assert (-2) * 4 + 3 * 1 + 2 == -3

# %% [markdown]
# **Worked answer.** For `(4, 1)`: products −8 and 3, sum −5, plus the bias 2 gives −3, and ReLU gives 0. For `(1, 1)`: products −2 and 3, sum 1, plus 2 gives 3, and ReLU gives 3.

# %% [markdown]
# ## Try it 2
#
# Give the boundary of the neuron `w = (2, -4)`, `b = 4` as `x₂ = m·x₁ + q`, and check one point of your line in the original equation.

# %%
w1_try, w2_try, b0_try = Fraction(2), Fraction(-4), Fraction(4)
m_try, q_try = -w1_try / w2_try, -b0_try / w2_try
print("x2 =", m_try, "* x1 +", q_try)
point = (Fraction(2), m_try * 2 + q_try)
print("point:", [str(v) for v in point], " score:", w1_try * point[0] + w2_try * point[1] + b0_try)
assert (m_try, q_try) == (Fraction(1, 2), 1)

# %% [markdown]
# **Worked answer.** `2x₁ − 4x₂ + 4 = 0` gives `−4x₂ = −2x₁ − 4`, and dividing by −4 gives `x₂ = (1/2)x₁ + 1`. The point `(2, 2)` has score `4 − 8 + 4 = 0`. The usual slip is to keep the minus signs after dividing by −4.

# %% [markdown]
# ## Try it 3
#
# Build an OR neuron and check all four rows (the chapter's exercise 2). Then count its parameters and the parameters of a laboratory network with `d = 3`, `h = 5`.

# %%
or_w, or_b = (1, 1), -0.5
print("OR predictions:", [1 if or_w[0] * x1 + or_w[1] * x2 + or_b >= 0 else 0 for x1, x2 in CORNERS])
d_try, h_try = 3, 5
count = h_try * d_try + h_try + h_try + 1
print("one neuron with two inputs:", 2 + 1, "parameters;  d = 3, h = 5 network:", count)
assert count == 26

# %% [markdown]
# **Worked answer.** Scores −0.5, 0.5, 0.5, 1.5 give labels 0, 1, 1, 1. The neuron has 3 parameters. The network has `15 + 5 + 5 + 1 = 26`: input weights, hidden biases, output weights, output bias.

# %% [markdown]
# ## Try it 4
#
# Compute the two ReLU features and their sum at `x = (-1, 2)` and at `x = (2, 0)`. Is the sum a probability?

# %%
for x1, x2 in ((-1, 2), (2, 0)):
    f1, f2 = max(0, x1 - x2), max(0, x2 - x1)
    print("x =", (x1, x2), " h1 =", f1, " h2 =", f2, " sum =", f1 + f2, " |x1 - x2| =", abs(x1 - x2))
assert max(0, -1 - 2) + max(0, 2 + 1) == 3

# %% [markdown]
# **Worked answer.** At `(-1, 2)`: features 0 and 3, sum 3. At `(2, 0)`: features 2 and 0, sum 2. The sum is `|x₁ − x₂|`, which can exceed 1, so it is not a probability. It matches the XOR table only on the four binary inputs.

# %% [markdown]
# ## Try it 5
#
# Find, by scanning, how far the output bias `c` of the tanh network can be raised from −2.7 (in steps of 0.01) before some label becomes wrong. Predict from the logits `−0.928` and `0.997` first.

# %%
def tanh_labels(c_value):
    out = []
    for x1, x2 in CORNERS:
        s = x1 + x2
        out.append(1 if 4 * math.tanh(s - 0.5) - 4 * math.tanh(s - 1.5) + c_value >= 0 else 0)
    return tuple(out)


n = 0
while tanh_labels(-2.7 + n / 100) == XOR:
    n += 1
print("labels stay correct up to a raise of", (n - 1) / 100, "and first fail at", n / 100)
assert n == 93

# %% [markdown]
# **Worked answer.** Raising `c` raises every logit by the same amount. The two negative logits are approximately −0.927876; the exact threshold is the negative of their unrounded value. At that raise they reach zero (and the label flips to one under the rule `z ≥ 0`): on a grid of 0.01 the first failure is at 0.93. The chapter's investigation repeats this for all nine parameters and finds the hidden parameters fail much sooner.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [chapter](../../prereq/research/neural_networks/01_neurons_and_representations.md) and work its "More practice, fully worked" section on paper, then continue to chapter 02, where the gradient of a network of this shape is computed by hand.
