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
# # Document 06 workbench: the historical perceptron (Rosenblatt 1958) and the textbook perceptron
#
# Companion to the [perceptron tutorial](../../prereq/documents/06_perceptron/TUTORIAL.md). It follows the tutorial's order: fixed threshold detectors, the decision rule, source sets and complementary inhibition, the free score and abstention, the alpha gain and the source-total identity, all eight events, then the contrast the step-by-step layer builds: the textbook mistake-driven perceptron on six points, its update as a gradient step, the six-bit arms, XOR, the counts, and the convergence bound.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** well under a minute. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes at the end.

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
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC06.py"
spec = importlib.util.spec_from_file_location("fDOC06", script)
fDOC06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC06)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC06_"))
figure_paths = {p.name: p for p in fDOC06.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice:** ten figures. The cells below show each one at the point of the tutorial where it belongs.

# %% [markdown]
# ## Step 1: a threshold cell (section 1)
#
# A cell fires when the signed sum of its inputs reaches its threshold. This cell evaluates one detector at all four two-bit inputs, with `>=` and with `>`.
#
# **Say it aloud:** "z equals c zero times x zero plus c one times x one; the cell fires when z is at least theta."
#
# **Predict first:** with the 00 detector (coefficients −1, −1, threshold 0), at which inputs do `>=` and `>` disagree?

# %%
c, theta = (-1, -1), 0          # <- edit me: try (1, 1), 2 or (-1, 1), 1
for x in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    z = c[0] * x[0] + c[1] * x[1]
    print(f"x={x}  z={z:>2}  fires with >= : {int(z >= theta)}   with > : {int(z > theta)}")

# %% [markdown]
# **What to notice:** the two rules disagree exactly where `z` equals `theta`. For the 00 detector that is the input `(0,0)`, the only input it should fire for.

# %%
display(Image(filename=str(figure_paths["DOC06_detectors.png"])))

# %% [markdown]
# ## Step 2: the decision rule on four points (section 1, second half)
#
# The same inequality with a bias: score `s = w·x + b`, prediction `sign(s)`, mistake when `y·s <= 0`.
#
# **Say it aloud:** "s equals w one x one plus w two x two plus b; a mistake when y times s is at most zero."
#
# **Predict first:** with `w = (−2, 1)` and `b = 0`, which of the four points A, B, C, D is a mistake?

# %%
w, b = (-2, 1), 0               # <- edit me
points = {"A": ((0, 1), +1), "B": ((2, 0), -1), "C": ((0, 2), +1), "D": ((2, 1), -1)}
for name, (x, y) in points.items():
    s = w[0] * x[0] + w[1] * x[1] + b
    print(f"{name} x={x} y={y:+d}  s={s:>2}  y*s={y * s:>2}  {'right' if y * s > 0 else 'MISTAKE'}")

# %% [markdown]
# **What to notice:** none is a mistake: every `y*s` is positive. Try `b = 1`: point D gets `s = −2`, still right. Try `w = (−1, 1)`: all four are still right, but D now has `s = −1`, closer to the boundary.

# %%
display(Image(filename=str(figure_paths["DOC06_decision_rule.png"])))

# %% [markdown]
# ## Step 3: sets, masks and the complement in the whole bank (section 2)
#
# This cell builds the membership rows from the source sets and compares the right feedback mask with the wrong one.
#
# **Say it aloud:** "actual j equals raw j times M y j."
#
# **Predict first:** for raw `(1,0,1,1)` and forced response 0, which cells are switched off by the right rule, and which by "remove the other set"?

# %%
U = [0, 1, 2, 3]
S = {0: {0, 2}, 1: {1, 2}}              # <- edit me: try making the sets disjoint
raw = [1, 0, 1, 1]                      # <- edit me
y = 0                                   # <- edit me
M = [[int(j in S[r]) for j in U] for r in (0, 1)]
right = [raw[j] * M[y][j] for j in U]
wrong = [raw[j] * (1 - M[1 - y][j]) for j in U]
print("M =", M)
print("right:", right, " wrong:", wrong, " differ at cells", [j for j in U if right[j] != wrong[j]])

# %% [markdown]
# **What to notice:** the rules differ at the shared cell 2 and the outside cell 3. Make the sets `{0, 2}` and `{1, 3}` (disjoint, covering the bank) and the difference disappears: that bank cannot detect the error.

# %%
display(Image(filename=str(figure_paths["DOC06_source_sets.png"])))

# %% [markdown]
# ## Step 4: free scores and abstention (section 3)
#
# **Say it aloud:** "I r equals the sum over j of M r j times raw j times V j; predict the unique positive maximum, else abstain."
#
# **Predict first:** what is the free response at input `(0,0,1)`?

# %%
V = [Fraction(1, 2), Fraction(1), Fraction(1, 4), Fraction(2)]   # <- edit me
M4 = [[1, 0, 1, 0], [0, 1, 1, 0]]


def raw_activity(x):
    return [x[0], x[1], int(x[0] + x[1] >= 1), x[2]]


def free_response(I):
    best = max(I)
    return I.index(best) if best > 0 and I.count(best) == 1 else "abstain"


for x in [(1, 0, 1), (0, 0, 1), (1, 1, 0)]:                      # <- edit me
    a = raw_activity(x)
    I = [sum(M4[r][j] * a[j] * V[j] for j in range(4)) for r in (0, 1)]
    print(f"x={x} raw={a} I=({I[0]}, {I[1]}) free={free_response(I)}")

# %% [markdown]
# **What to notice:** `(0,0,1)` activates only cell 3, which feeds neither response, so both scores are 0 and the model abstains.

# %% [markdown]
# ## Step 5: the alpha gain and the source-total identity (section 4)
#
# **Say it aloud:** "V new j equals V old j plus actual j; each source total gains its number of active cells."
#
# **Predict first:** for event 1 (actual `(1,0,1,0)`), how many owned increments, and what do the two source-total gains add to?

# %%
actual = [1, 0, 1, 0]                   # <- edit me
V_new = [V[j] + actual[j] for j in range(4)]
for r in (0, 1):
    gain = sum(V_new[j] - V[j] for j in S[r])
    print(f"S_{r}: gain {gain}, active count N_a{r} = {sum(actual[j] for j in S[r])}")
print("owned increments:", sum(actual), " sum of gains:", sum(sum(actual[j] for j in S[r]) for r in (0, 1)))

# %% [markdown]
# **What to notice:** 2 owned increments, gains 2 and 1: the shared cell's single increment is counted in both totals.

# %% [markdown]
# ## Step 6: all eight events (section 6)
#
# This cell runs the eight teacher-forced events and prints the state after each. Edit the teacher list to see a different history; set `endogenous = True` to force the free winner instead (ties then fall back to the teacher).
#
# **Say it aloud:** "scores from old values, free response, forced feedback, gain, new values."
#
# **Predict first:** with `endogenous = True`, is the free difference on input `(1,1,0)` after event 3 positive or negative?

# %%
events = [((1, 0, 1), 0), ((0, 1, 0), 1), ((1, 1, 0), 0), ((0, 0, 1), 0),
          ((1, 0, 0), 0), ((0, 1, 1), 1), ((1, 1, 1), 0), ((0, 1, 0), 1)]   # <- edit me
endogenous = False                                                         # <- edit me
Vt = [Fraction(1, 2), Fraction(1), Fraction(1, 4), Fraction(2)]
for t, (x, teacher) in enumerate(events, start=1):
    a = raw_activity(x)
    I = [sum(M4[r][j] * a[j] * Vt[j] for j in range(4)) for r in (0, 1)]
    free = free_response(I)
    forced = free if (endogenous and free != "abstain") else teacher
    act = [a[j] * M4[forced][j] for j in range(4)]
    Vt = [Vt[j] + act[j] for j in range(4)]
    print(f"event {t}: free={free!s:>7} forced={forced}  V=({', '.join(str(v) for v in Vt)})")
a = raw_activity((1, 1, 0))
print("free difference I0 - I1 on (1,1,0) at the end:",
      sum(M4[0][j] * a[j] * Vt[j] for j in range(4)) - sum(M4[1][j] * a[j] * Vt[j] for j in range(4)))

# %% [markdown]
# **What to notice:** with the teacher, the final values are `(9/2, 4, 29/4, 2)`. With `endogenous = True`, reinforcing the model's own answers can strengthen a wrong preference: event 3 reinforces response 1.

# %%
display(Image(filename=str(figure_paths["DOC06_eight_events.png"])))

# %% [markdown]
# ## Step 7: the mistake-driven perceptron on six points (the contrast in section 6)
#
# This cell runs the textbook rule `w <- w + y x` on mistakes and prints the weights after every update. A second cell draws the boundary after every update for whatever points you choose.
#
# **Say it aloud:** "if y times w dot x is at most zero, w becomes w plus y x."
#
# **Predict first:** how many updates before a clean sweep, in the order A to F?

# %%
pts = [(0, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 1)]      # <- edit me
labels = [+1, -1, +1, -1, +1, -1]                            # <- edit me
ws, who, per_sweep = fDOC06.perceptron_trace(pts, labels)
for k, w_k in enumerate(ws):
    cause = "start" if k == 0 else f"point {who[k - 1] + 1} {pts[who[k - 1]]}"
    print(f"update {k}: {cause:>16}  w = {w_k}")
print("mistakes per sweep:", per_sweep)

# %% [markdown]
# **What to notice:** 5 updates (A, B, E, F, then E again) and the mistakes per sweep `[4, 1, 0]`. Three of the five updates were caused by a score of exactly 0.

# %%
display(Image(filename=str(figure_paths["DOC06_mistake_updates.png"])))

# %% [markdown]
# **A plot you can change.** The boundary after every update for the points and labels of the cell above. Change them there (for example add a point, or swap one label so the data stop being separable) and rerun both cells.
#
# **Predict first:** if you swap the label of D to +1, does the run still stop?

# %%
n_panels = min(len(ws), 8)
fig, axes = plt.subplots(1, n_panels, figsize=(2.6 * n_panels, 2.9), squeeze=False)
g = np.linspace(-1, 4, 200)
G0, G1 = np.meshgrid(g, g)
for k, ax in enumerate(axes[0]):
    w_k = ws[k]
    if any(w_k):
        ax.contour(G0, G1, w_k[0] * G0 + w_k[1] * G1 + w_k[2], levels=[0], colors="#0072B2")
    for (x1, x2), y in zip(pts, labels):
        ax.plot(x1, x2, "^" if y > 0 else "s", color="#D55E00" if y > 0 else "#009E73", markeredgecolor="k")
    ax.set_title(f"after {k}: w={w_k}", fontsize=8)
    ax.set_xlim(-1, 4)
    ax.set_ylim(-1, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("x1", fontsize=8)
axes[0][0].set_ylabel("x2", fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **What to notice:** each panel is one update. If the data are not separable, `perceptron_trace` stops after its sweep limit (50) and only the first 8 panels are drawn.

# %% [markdown]
# ## Step 8: the update as a gradient step (section 4)
#
# A partial derivative is the loss's slope when one weight changes and the others stay fixed. The gradient `∇f(w)`, read "grad f of w", collects these slopes. At a differentiable point with a nonzero gradient, subtracting a sufficiently small positive multiple lowers the loss. The chain rule multiplies the slope −1 in `m = y(w·x)` by the coordinate slope `y x_k`, giving `−y x_k`.
#
# **Say it aloud:** "the hinge loss max of zero and one minus y w dot x has gradient minus y x where it slopes; a step of size one adds y x."
#
# **Predict first:** at a correct point with signed score 0.5, does the perceptron move? Does the hinge gradient vanish?

# %%
x_e, y_e = np.array([1.0, 2.0, 1.0]), 1.0
for w_try in ([-4, 1, 0], [-2, 1, 0], [-1.5, 1, 0], [-1, 1, 0], [-3, 4, 1]):   # <- edit me
    w_try = np.array(w_try, dtype=float)
    m = y_e * w_try @ x_e
    # At m == 1 there is no ordinary gradient; this demonstration chooses zero.
    hinge_grad = -y_e * x_e if 1 - m > 0 else np.zeros(3)
    moves = m <= 0
    print(f"m = {m:>4}: perceptron moves: {moves!s:>5}   chosen hinge (sub)gradient {hinge_grad}")

# %% [markdown]
# **What to notice:** at m = 1 the hinge has a corner, and this cell chooses the zero subgradient. This is a choice, not an ordinary derivative. On mistakes (m <= 0) the hinge gradient is `−y x`, so a step of size 1 is the perceptron update. At m = 0.5 the hinge still has a gradient while the perceptron stays: the textbook makes the link exact by using the hinge only on mistake rounds.

# %%
display(Image(filename=str(figure_paths["DOC06_losses.png"])))

# %% [markdown]
# ## Step 9: the six-bit arms and XOR (section 7)
#
# **Say it aloud:** "the gap G equals three times the quantity one plus n p in the structured arm, and three in both controls."
#
# **Predict first:** after 200 events, what is the smallest gap of the wrong-feedback arm?

# %%
arms = fDOC06.six_bit_arms()
for name, series in arms.items():
    print(f"{name:>16}: first {series[:4]}  min {min(series)}  max {max(series)}")

# %% [markdown]
# **What to notice:** the two controls never leave 3; the structured arm rises to 156; the constant arm swings between −24 and 24 and reaches 0, where it abstains.

# %%
display(Image(filename=str(figure_paths["DOC06_gap_arms.png"])))

# %% [markdown]
# **XOR.** The mistake-driven rule on the four corners with XOR labels.
#
# **Predict first:** what are the weights after each full sweep?

# %%
xor_pts, xor_labels = [(0, 0), (0, 1), (1, 0), (1, 1)], [-1, +1, +1, -1]   # <- edit me: try AND [-1, -1, -1, +1]
ws_x, who_x, per_x = fDOC06.perceptron_trace(xor_pts, xor_labels, max_sweeps=10)
print("mistakes per sweep:", per_x)
print("weights after updates 1 to 8:", ws_x[1:9])

# %% [markdown]
# **What to notice:** four mistakes in every sweep, and after every fourth update the weights are back at `(0, 0, 0)`: the run repeats forever. With AND labels it stops.

# %%
display(Image(filename=str(figure_paths["DOC06_xor_sweeps.png"])))

# %% [markdown]
# ## Step 10: the convergence bound (section 8)
#
# **Say it aloud:** "the number of updates is at most R squared over gamma squared."
#
# **Predict first:** with the separating direction `v = (−1, 1, 0)`, what are R squared, gamma, and the bound?

# %%
v = np.array([-1.0, 1.0, 0.0])                 # <- edit me (it must separate the points)
Xa = np.array([[x1, x2, 1.0] for x1, x2 in pts])
Ya = np.array(labels, dtype=float)
margins = Ya * (Xa @ v) / np.linalg.norm(v)
R2 = float((Xa ** 2).sum(axis=1).max())
gamma = float(margins.min())
print("signed distances under u = v/‖v‖:", np.round(margins, 4))
if gamma > 0:
    print(f"R^2 = {R2:g}, gamma = {gamma:.4f}, bound (R/gamma)^2 = {R2 / gamma ** 2:.2f}, updates made = {len(ws) - 1}")
else:
    print("v does not separate these points: the theorem gives no bound")

# %% [markdown]
# **What to notice:** `R² = 11`, `γ = 1/√2 ≈ 0.7071`, bound 22, and the run made 5. Try `v = (−1, 1, −0.5)`: it still separates, but its margin is smaller and the bound is larger.

# %%
display(Image(filename=str(figure_paths["DOC06_novikoff.png"])))
display(Image(filename=str(figure_paths["DOC06_orders_hist.png"])))

# %% [markdown]
# ## Try it
#
# Five exercises. Write your answer first, then run the answer cell below each one.
#
# **Try it 1.** Values `(1, 1, 1, 1)`, input `(1, 1, 1)`, teacher 1. Compute the free response, the new values and both source-total gains.

# %%
V1 = [1, 1, 1, 1]
a = raw_activity((1, 1, 1))
I = [sum(M4[r][j] * a[j] * V1[j] for j in range(4)) for r in (0, 1)]
act = [a[j] * M4[1][j] for j in range(4)]
V2 = [V1[j] + act[j] for j in range(4)]
print("scores", I, "free", free_response(I), "new values", V2,
      "gains", [sum(V2[j] - V1[j] for j in S[r]) for r in (0, 1)])

# %% [markdown]
# Here `‖x‖² = x·x` means the sum of squared entries, including the bias input 1.
#
# **Try it 2.** One perceptron update: `w = (−2, 1, 0)`, point E `(1, 2)` with label +1. Compute the new weights and check that the signed score of E rose by `‖x‖²`.

# %%
w0, xE, yE = np.array([-2, 1, 0]), np.array([1, 2, 1]), 1
w1 = w0 + yE * xE
print("new w", w1, " signed score rise", yE * (w1 @ xE) - yE * (w0 @ xE), " ‖x‖^2", xE @ xE)

# %% [markdown]
# **Try it 3.** Take any line, for example `w = (1, 1)`, `b = −1.5`. Check which XOR corners it gets wrong. Then compute the sum of the scores of the two +1 corners and the sum for the two −1 corners: the proof in section 7 says the first must be positive and the second negative for a line that gets all four right. Why can that never happen?

# %%
w_line, b_line = (1, 1), -1.5
for (x1, x2), y in zip(xor_pts, xor_labels):
    s = w_line[0] * x1 + w_line[1] * x2 + b_line
    print((x1, x2), "label", y, "score", s, "right" if y * s > 0 else "WRONG")
sum_plus = (w_line[0] * 0 + w_line[1] * 1 + b_line) + (w_line[0] * 1 + w_line[1] * 0 + b_line)
sum_minus = (b_line) + (w_line[0] + w_line[1] + b_line)
print("sum over +1 corners:", sum_plus, "  sum over -1 corners:", sum_minus,
      "  both equal w1 + w2 + 2b, so they cannot have opposite signs")

# %% [markdown]
# **Try it 4.** Compute the Novikoff bound for AND with `v = (2, 2, −3)` and compare it with the updates the perceptron makes.

# %%
and_labels = [-1, -1, -1, +1]
Xand = np.array([[x1, x2, 1.0] for x1, x2 in xor_pts])
vv = np.array([2.0, 2.0, -3.0])
g_and = (np.array(and_labels) * (Xand @ vv)).min() / np.linalg.norm(vv)
R2_and = (Xand ** 2).sum(axis=1).max()
ws_and, _, _ = fDOC06.perceptron_trace(xor_pts, and_labels)
print(f"bound {R2_and / g_and ** 2:.2f}   updates made {len(ws_and) - 1}")

# %% [markdown]
# **Try it 5.** Run all 720 orders of the six points and report the smallest and largest number of updates. Choose the first point in 6 ways, then choose from 5 unused points, then 4, 3, 2 and 1. Multiplying gives `6·5·4·3·2·1 = 720`, written `6!` and read "six factorial". Each order uses every point once.

# %%
counts = fDOC06.order_counts()
print("orders", len(counts), " min", min(counts), " max", max(counts))

# %% [markdown]
# ## Clean up
#
# This cell deletes the temporary folder that holds the figures.

# %%
shutil.rmtree(figure_folder)
print("temporary figure folder removed:", not figure_folder.exists())
