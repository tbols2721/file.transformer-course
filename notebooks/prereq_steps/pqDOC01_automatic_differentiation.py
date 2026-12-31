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
# # Document 01 workbench: automatic differentiation
#
# Companion to the [automatic-differentiation walkthrough](../../prereq/documents/01_automatic_differentiation/TUTORIAL.md). It follows the walkthrough's order: three ways to get a derivative, the evaluation trace, forward mode with pairs and with a `Dual` class, directions, the reverse table and the tape, JVPs and VJPs, operation counts, branch traps, and the comparison rule. The running example is the survey's `f(x₁,x₂) = ln(x₁) + x₁x₂ − sin(x₂)` at (2,5).
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. Standard library, NumPy, Matplotlib and SymPy only (no PyTorch). It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the walkthrough's figure script by its file path, draws every figure into a temporary folder, and defines the function f.
#
# **Say it aloud:** "f of x one, x two is the log of x one, plus x one times x two, minus the sine of x two."
#
# **Predict first:** how many figures does the walkthrough show?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC01.py"
spec = importlib.util.spec_from_file_location("fDOC01", script)
fDOC01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC01)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC01_"))
figure_paths = {p.name: p for p in fDOC01.make(figure_folder)}
# %matplotlib inline


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


print(len(figure_paths), "figures:", sorted(figure_paths))
print("f(2, 5) =", f(2.0, 5.0))

# %% [markdown]
# **What to notice:** eleven figures, all drawn fresh from the script. `f(2, 5) = 11.652071455223084`, the survey's 11.652 before rounding.

# %% [markdown]
# ## Step 1: Way 1, symbolic differentiation
#
# SymPy applies the derivative rules to the formula and returns formulas; then we put in the point.
#
# **Say it aloud:** "the partial of f with respect to x one is one over x one plus x two; with respect to x two it is x one minus cos x two."
#
# **Predict first:** the exact gradient at (2,5), before you run.

# %%
s1, s2 = sp.symbols("x1 x2", positive=True)
F = sp.log(s1) + s1 * s2 - sp.sin(s2)
point = {s1: 2, s2: 5}                       # <- edit me (keep x1 > 0)
grad = [sp.diff(F, s1), sp.diff(F, s2)]
print("formulas:", grad)
print("exact at the point:", [g.subs(point) for g in grad])
print("floats:", [float(g.subs(point)) for g in grad])

# %% [markdown]
# **What to notice:** `x2 + 1/x1` and `x1 - cos(x2)`; at (2,5) the exact values `11/2` and `2 - cos(5)`. The decimal `1.7163378145367738` is only the float form of `2 − cos 5`.

# %% [markdown]
# ## Step 2: Way 2, central differences and their error against the step
#
# This cell computes the forward and central differences for ∂f/∂x₁ at (2,5) for many steps h and plots the error on log-log axes, like the survey's Figure 3. Change the point or the range of h and the plot redraws.
#
# **Say it aloud:** "f at x plus h, minus f at x minus h, over two h."
#
# **Predict first:** at which h is the central difference best, and how many correct digits does it keep there?

# %%
x0 = (2.0, 5.0)                              # <- edit me (keep x1 > 0)
exact = 1 / x0[0] + x0[1]
hs = np.logspace(-13, -1, 49)                # <- edit me
fwd = [abs((f(x0[0] + h, x0[1]) - f(*x0)) / h - exact) for h in hs]
cen = [abs((f(x0[0] + h, x0[1]) - f(x0[0] - h, x0[1])) / (2 * h) - exact) for h in hs]
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(hs, fwd, "s-", ms=3, color="#0072B2", label="forward difference")
ax.loglog(hs, cen, "o-", ms=3, color="#D55E00", label="central difference")
ax.set_xlabel("step h")
ax.set_ylabel("absolute error of ∂f/∂x₁")
ax.set_title(f"Error against step at x = {x0}")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
best = int(np.argmin(cen))
print(f"best central step on this grid: h = {hs[best]:.1e}, error {cen[best]:.2e}")
display(Image(filename=str(figure_paths["DOC01_fd_error.png"])))

# %% [markdown]
# **What to notice:** the central error falls with slope 2 (truncation error h²/24 here) until about h = 10⁻⁵, then rises with slope −1 as round-off takes over. The best error is about 10⁻¹¹: central differences here keep about 10 to 11 significant digits in float64. Forward differences keep fewer; neither count is a guarantee for other functions or precisions. The second picture is the walkthrough's version of the same plot, with the forward difference's best step (near 10⁻⁷) marked too.

# %% [markdown]
# ## Step 3: the evaluation trace
#
# This cell evaluates the trace row by row and prints each row with the values it reads.
#
# **Say it aloud:** "v sub two is v sub minus one times v sub zero: it reads two earlier rows."
#
# **Predict first:** the value of row v3 (sin 5) to three decimals, and its sign.

# %%
x1, x2 = 2.0, 5.0                            # <- edit me (keep x1 > 0)
rows = {"v-1": x1, "v0": x2}
rows["v1"] = math.log(rows["v-1"])
rows["v2"] = rows["v-1"] * rows["v0"]
rows["v3"] = math.sin(rows["v0"])
rows["v4"] = rows["v1"] + rows["v2"]
rows["v5"] = rows["v4"] - rows["v3"]
for label, value in rows.items():
    print(f"{label:>3} = {value:.15f}")
display(Image(filename=str(figure_paths["DOC01_graph.png"])))

# %% [markdown]
# **What to notice:** `v3 = −0.959`: 5 radians lies between 3π/2 and 2π, where the sine is negative, so `v5 = v4 − v3` is larger than `v4`. In the graph, each input sends out two arrows: the shared uses.

# %% [markdown]
# ## Step 4: forward mode with pairs
#
# Five pair functions, one per primitive, and the forward table for a seed you choose.
#
# **Say it aloud:** "the tangent of a product is d a times b plus a times d b."
#
# **Predict first:** with seed (0, 1), the tangent of row v3.

# %%
def d_add(p, q): return (p[0] + q[0], p[1] + q[1])
def d_sub(p, q): return (p[0] - q[0], p[1] - q[1])
def d_mul(p, q): return (p[0] * q[0], p[1] * q[0] + p[0] * q[1])
def d_log(p): return (math.log(p[0]), p[1] / p[0])
def d_sin(p): return (math.sin(p[0]), math.cos(p[0]) * p[1])


def forward_table(point, seed):
    r = {"v-1": (point[0], seed[0]), "v0": (point[1], seed[1])}
    r["v1"] = d_log(r["v-1"])
    r["v2"] = d_mul(r["v-1"], r["v0"])
    r["v3"] = d_sin(r["v0"])
    r["v4"] = d_add(r["v1"], r["v2"])
    r["v5"] = d_sub(r["v4"], r["v3"])
    return r


seed = (0.0, 1.0)                            # <- edit me
for label, (primal, tangent) in forward_table((2.0, 5.0), seed).items():
    print(f"{label:>3}: primal {primal:12.6f}   tangent {tangent:12.6f}")
display(Image(filename=str(figure_paths["DOC01_forward_table.png"])))

# %% [markdown]
# **What to notice:** with seed (0,1) the tangent of v3 is `cos 5 ≈ 0.283662` and the final tangent is `2 − cos 5 ≈ 1.716338` (six decimal places). The primal column never depends on the seed. The figure shows the seed (1,0) table.

# %% [markdown]
# ## Step 5: dual numbers as a class
#
# A `Dual` class with `+`, `−`, `×` and the lifts of `ln` and `sin`. Its `_lift` method uses `isinstance(o, Dual)` to test whether o is already a Dual; otherwise `Dual(o)` wraps the plain number with tangent zero. The same function `f_dual` written like the math, run on dual inputs.
#
# **Say it aloud:** "the quantity a plus b epsilon, times the quantity c plus d epsilon, equals a c plus the quantity a d plus b c, times epsilon."
#
# **Predict first:** what does `eps * eps` print?

# %%
class Dual:
    def __init__(self, a, b=0):
        self.a, self.b = a, b

    def __repr__(self):
        return f"{self.a} + {self.b}ε"

    def _lift(self, o):
        return o if isinstance(o, Dual) else Dual(o)

    def __add__(self, o):
        o = self._lift(o)
        return Dual(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        o = self._lift(o)
        return Dual(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        o = self._lift(o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, o):
        return Dual(o) - self


def dlog(x): return Dual(math.log(x.a), x.b / x.a)
def dsin(x): return Dual(math.sin(x.a), math.cos(x.a) * x.b)
def f_dual(x1, x2): return dlog(x1) + x1 * x2 - dsin(x2)


eps = Dual(0, 1)
print("eps * eps =", eps * eps)
print("(2+eps)(1/2 - eps/4) =", Dual(Fraction(2), Fraction(1)) * Dual(Fraction(1, 2), Fraction(-1, 4)))
print("f(2+eps, 5) =", f_dual(Dual(2.0, 1.0), Dual(5.0, 0.0)))
print("f(2, 5+eps) =", f_dual(Dual(2.0, 0.0), Dual(5.0, 1.0)))
display(Image(filename=str(figure_paths["DOC01_dual_tangent.png"])))

# %% [markdown]
# **What to notice:** `eps * eps = 0 + 0ε`, the defining rule. The ε slots of the last two lines are the two partial derivatives, 5.5 and 1.7163378145367738. In the picture, the dual number is the point and the tangent's slope; a secant needs a second point.

# %% [markdown]
# ## Step 6: a direction, and the slice of f along it
#
# Seed a nonzero direction d, compare with ∇f·d, and plot f along the path (2,5) + t·d with the tangent line. Change d and the plot redraws. `math.hypot(*d)` unpacks d into separate coordinates and returns the vector’s Euclidean length, √(d₀²+d₁²); divide the tangent by this length for a rate per unit distance.
#
# **Say it aloud:** "the tangent for seed d is the gradient dotted with d, per unit of t."
#
# **Predict first:** for d = (2, −3), the tangent, and the slope per unit distance.

# %%
d = (2.0, -3.0)                              # <- edit me
tangent = f_dual(Dual(2.0, d[0]), Dual(5.0, d[1])).b
grad_f = (5.5, 2 - math.cos(5))
print("seeded tangent:", tangent, "  gradient . d:", grad_f[0] * d[0] + grad_f[1] * d[1])
print("per unit distance:", tangent / math.hypot(*d))
ts = np.linspace(-0.15, 0.15, 200)
vals = [f(2 + t * d[0], 5 + t * d[1]) for t in ts]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(ts, vals, color="black", label="f along the path")
ax.plot(ts, f(2, 5) + tangent * ts, "--", color="#0072B2", label=f"tangent, slope {tangent:.3f}")
ax.set_xlabel("t")
ax.set_ylabel("f((2,5) + t d)")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
display(Image(filename=str(figure_paths["DOC01_direction.png"])))

# %% [markdown]
# **What to notice:** 5.850986556389679 against ∇f·d = 5.850986556389678: equal except in the last digit, because the two routes group the arithmetic differently. Per unit distance the slope is 1.6228, smaller by the factor √13. The walkthrough's figure adds the contour view: the dashed direction arrow and the gradient arrow are not parallel, so the slope along d is less than the gradient's length 5.76.

# %% [markdown]
# ## Step 7: reverse mode on a tape
#
# Record the tape during the forward pass, then sweep it backward, printing every update. Change the reverse seed.
#
# **Say it aloud:** "adjoint of parent plus-equals adjoint of child times local partial."
#
# **Predict first:** the seventh update (the second contribution to v̄0).

# %%
reverse_seed = 1.0                           # <- edit me
X1, X2 = 2.0, 5.0
tape = [(X1, ()), (X2, ()), (math.log(X1), ((0, 1 / X1),)), (X1 * X2, ((0, X2), (1, X1))),
        (math.sin(X2), ((1, math.cos(X2)),))]
tape.append((tape[2][0] + tape[3][0], ((2, 1.0), (3, 1.0))))
tape.append((tape[5][0] - tape[4][0], ((5, 1.0), (4, -1.0))))
LABELS = ["v-1", "v0", "v1", "v2", "v3", "v4", "v5"]
bar = [0.0] * 7
bar[6] = reverse_seed
for child in range(6, -1, -1):
    for parent, partial in tape[child][1]:
        before = bar[parent]
        bar[parent] += bar[child] * partial
        print(f"from {LABELS[child]:>3}: bar_{LABELS[parent]:<3} {before:+.6f} -> {bar[parent]:+.6f}")
print("gradient:", bar[0], bar[1])
display(Image(filename=str(figure_paths["DOC01_tape.png"])))
display(Image(filename=str(figure_paths["DOC01_reverse_table.png"])))

# %% [markdown]
# **What to notice:** update 7 takes v̄0 from −0.283662 to +1.716338: it adds to what the sine route stored. With seed −0.5 every adjoint halves and changes sign. In the tape picture the records are written left to right and read right to left; in the reverse graph the circled numbers are the eight printed updates, in the same order.

# %% [markdown]
# ## Step 8: JVP and VJP on F(x₁,x₂) = (x₁x₂, x₁² + x₂)
#
# Forward mode gives J d, reverse mode gives Jᵀw; check against the matrix and the identity.
#
# **Say it aloud:** "w dot J d equals J transpose w dot d."
#
# **Predict first:** J d for d = (1, −1) and Jᵀw for w = (1, 2).

# %%
dd = np.array([1.0, -1.0])                   # <- edit me
ww = np.array([1.0, 2.0])                    # <- edit me
a, b = 2.0, 5.0
Jd = np.array([dd[0] * b + a * dd[1], 2 * a * dd[0] + dd[1]])        # forward-mode tangents
JTw = np.array([ww[0] * b + ww[1] * 2 * a, ww[0] * a + ww[1] * 1])   # reverse-mode adjoints
J = np.array([[b, a], [2 * a, 1.0]])
print("J d =", Jd, " matrix check", J @ dd)
print("J^T w =", JTw, " matrix check", J.T @ ww)
print("w . Jd =", ww @ Jd, "  JTw . d =", JTw @ dd)
display(Image(filename=str(figure_paths["DOC01_jvp_vjp.png"])))

# %% [markdown]
# **What to notice:** (3, 3) and (13, 4); both dot products are 9. The JVP mixes columns, the VJP mixes rows.

# %% [markdown]
# ## Step 9: counting passes
#
# Passes needed for a full Jacobian of a map with n inputs and m outputs, for the two modes.
#
# **Say it aloud:** "forward mode pays once per input, reverse mode once per output."
#
# **Predict first:** for n = 10⁶ and m = 1, the ratio of forward passes to reverse passes.

# %%
for n, m in [(2, 1), (1, 3), (1_000_000, 1), (500, 500)]:   # <- edit me
    print(f"n = {n:>9}, m = {m:>3}: forward {n:>9} passes, reverse {m:>3} passes, central differences {2 * n} calls")
display(Image(filename=str(figure_paths["DOC01_pass_count.png"])))

# %% [markdown]
# **What to notice:** a training loss is the case n = 10⁶, m = 1: forward mode needs a million times as many passes. Their costs per pass can differ, so this is not an exact work ratio. With n = m their pass counts tie.

# %% [markdown]
# ## Step 10: branch traps
#
# Program Q(t) = 0 if t == 0 else sin t. AD on the executed branch, at and near 0.
#
# **Say it aloud:** "AD differentiates the branch that ran."
#
# **Predict first:** the AD derivative of Q at t = 0, and the true derivative.

# %%
def Q(t):
    return Dual(0.0, 0.0) if t.a == 0 else dsin(t)


for t0 in (-0.01, 0.0, 0.01):                # <- edit me
    print(f"t = {t0:+.2f}: AD gives {Q(Dual(t0, 1.0)).b:+.6f}, true cos t = {math.cos(t0):+.6f}")
display(Image(filename=str(figure_paths["DOC01_branch.png"])))

# %% [markdown]
# **What to notice:** AD returns 0 at t = 0 although Q is the smooth function sin, whose derivative there is 1. Away from 0 AD is correct.

# %% [markdown]
# ## Step 11: the comparison rule
#
# The protocol's rule `|a − b| ≤ atol + rtol·max(|a|, |b|)` applied to the finite-difference result and to the survey's display.
#
# **Say it aloud:** "the gap is at most a-tol plus r-tol times the larger size."
#
# **Predict first:** does 1.716 pass against 2 − cos 5 with atol = rtol = 10⁻¹²?

# %%
def passes(a, b, atol, rtol):
    allowance = atol + rtol * max(abs(a), abs(b))
    return abs(a - b) <= allowance, abs(a - b), allowance


exact2 = 2 - math.cos(5)
fd2 = (f(2, 5 + 1e-5) - f(2, 5 - 1e-5)) / ((5 + 1e-5) - (5 - 1e-5))
for name, a_, atol, rtol in [("FD", fd2, 1e-8, 1e-7), ("display", 1.716, 1e-12, 1e-12),
                             ("display", 1.716, 5e-4, 0.0)]:          # <- edit me
    ok, gap, allow = passes(a_, exact2, atol, rtol)
    print(f"{name:8s} gap {gap:.3e} allowance {allow:.3e} pass {ok}")
display(Image(filename=str(figure_paths["DOC01_tolerance.png"])))

# %% [markdown]
# **What to notice:** the finite difference passes its own allowance; the display fails at 10⁻¹² and passes at its own precision (5×10⁻⁴).

# %% [markdown]
# ## Try it
#
# Five exercises. Write your answer first, then run the answer cell below each one.
#
# **Try it 1.** Using the `Dual` class, compute ∂f/∂x₁ and ∂f/∂x₂ at (1, π).
#
# **Say it aloud:** "seed x one with epsilon, read the epsilon slot."
#
# **Predict first:** the exact values, in terms of π.

# %%
t1 = f_dual(Dual(1.0, 1.0), Dual(math.pi, 0.0)).b
t2 = f_dual(Dual(1.0, 0.0), Dual(math.pi, 1.0)).b
print("answer:", t1, "(1 + pi =", 1 + math.pi, ")", t2, "(1 - cos pi = 2)")

# %% [markdown]
# **What to notice:** `1/x₁ + x₂ = 1 + π` and `x₁ − cos x₂ = 1 − (−1) = 2`, the same as Problem 1 of the walkthrough.
#
# **Try it 2.** Replace `+=` by `=` in the backward sweep of Step 7.
#
# **Say it aloud:** "overwrite instead of add."
#
# **Predict first:** the wrong gradient, and which route each input keeps.

# %%
wrong = [0.0] * 7
wrong[6] = 1.0
for child in range(6, -1, -1):
    for parent, partial in tape[child][1]:
        wrong[parent] = wrong[child] * partial
print("answer: wrong gradient", (wrong[0], wrong[1]), "- each input keeps only its last route")

# %% [markdown]
# **What to notice:** (0.5, 2.0): x₁ keeps only the logarithm route (1/2) and x₂ only the product route (2), because those updates came last in the sweep. The true gradient is (5.5, 1.716…).
#
# **Try it 3.** Add a cosine primitive `dcos` to the dual numbers and differentiate `cos(x²)` at x = 1.
#
# **Say it aloud:** "the tangent of cos u is minus sin u times the tangent of u."
#
# **Predict first:** compare with the formula `−2x sin(x²)` at x = 1, to three decimals.

# %%
def dcos(x):
    return Dual(math.cos(x.a), -math.sin(x.a) * x.b)


xd = Dual(1.0, 1.0)
print("answer:", dcos(xd * xd).b, " formula:", -2 * 1.0 * math.sin(1.0))

# %% [markdown]
# **What to notice:** both give −2 sin 1 ≈ −1.682941969615793 (the displayed float approximation). The chain rule happened without being written: `x*x` produced the tangent 2, and `dcos` multiplied it by −sin 1.
#
# **Try it 4.** For d = (1, 1), compute the forward tangent by the pair table and by ∇f·d.
#
# **Say it aloud:** "seed both inputs with one."
#
# **Predict first:** the tangent, written with cos 5.

# %%
tab = forward_table((2.0, 5.0), (1.0, 1.0))["v5"][1]
print("answer:", tab, " gradient . d =", 5.5 + 2 - math.cos(5), " = 7.5 - cos 5")

# %% [markdown]
# **What to notice:** 7.216337814536773 both ways, every printed digit: one forward pass with seed (1,1) gives the sum of the two partial derivatives, because tangents are linear in the seed.
#
# **Try it 5.** With SymPy, expand the central-difference error for ∂f/∂x₁ at x₁ = 2 as a series in h.
#
# **Say it aloud:** "central difference minus the exact eleven halves, as a power series in h."
#
# **Predict first:** the first term.

# %%
h = sp.symbols("h", positive=True)
central = (sp.log(2 + h) - sp.log(2 - h) + 10 * h) / (2 * h)
print("answer:", sp.series(central - sp.Rational(11, 2), h, 0, 5))
shutil.rmtree(figure_folder)
print("temporary figure folder removed")

# %% [markdown]
# **What to notice:** the series starts `h**2/24 + h**4/160`: the two terms that predicted the error 0.000417 at h = 0.1 in the walkthrough. The last line deletes the temporary folder, so the notebook leaves nothing behind.
