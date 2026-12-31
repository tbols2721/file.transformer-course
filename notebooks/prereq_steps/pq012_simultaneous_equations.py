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
# # Prereq 012 workbench: simultaneous equations and identifiability
#
# Companion to [lesson 012](../../prereq/lessons/02_algebra/012_simultaneous_equations.md).
# The notebook follows the lesson's order. Every cell is a small program you can change.
#
# **What you can change** (every such value is marked `# <- edit me`)
# - the pair that is tested against a system
# - the six numbers `a, b, r, c, d, s` of a system `ax + by = r`, `cx + dy = s`, which are then solved,
#   classified and drawn
# - the two observations of the affine model `t(n) = a + bn`
# - the gap between two nearly parallel lines and the size of the change in one right side
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a
# **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice**
# says what the output means.
#
# **Run time:** a few seconds. The only files written are pictures in a temporary folder that is deleted at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# The cell loads `Fraction`, NumPy, Matplotlib and SymPy, then finds and loads the lesson's figure script
# `code/prereq_steps/figures/f012.py` and draws the lesson's pictures into a temporary folder.
#
# **Say it aloud.** "Import Fraction from fractions; import NumPy as np; load the figure script under the name
# figures."
#
# **Predict first.** How many pictures does the lesson show?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from IPython.display import Image, display

here = Path.cwd()
script = None
for folder in [here, *here.parents]:
    candidate = folder / "code" / "prereq_steps" / "figures" / "f012.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f012", script)
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)

picture_folder = tempfile.TemporaryDirectory(prefix="pq012_")
pictures = {path.name: path for path in figures.make(Path(picture_folder.name))}
# The figure script switches Matplotlib to a file-only mode. The next line switches back, so that the plots
# drawn by later cells appear inside the notebook.
get_ipython().run_line_magic("matplotlib", "inline")
print(sorted(pictures))

# %% [markdown]
# **What to notice.** Five file names, drawn a moment ago by the same script that made the lesson's pictures.

# %% [markdown]
# ## Step 1: test a pair against every equation
#
# The cell substitutes one pair into both equations of `x + y = 7`, `2x + y = 11`.
#
# **Say it aloud.** "The pair x, y satisfies the system when x plus y equals seven and two x plus y equals eleven."
#
# **Predict first.** For `(4, 3)`: two truth values. For `(2, 5)`: two truth values. For `(3, 4)`?

# %%
x, y = 4, 3   # <- edit me: try (2, 5) and (3, 4)

first_holds = x + y == 7
second_holds = 2 * x + y == 11
print("x + y =", x + y, "| first equation holds:", first_holds)
print("2x + y =", 2 * x + y, "| second equation holds:", second_holds)
print("solution of the system:", first_holds and second_holds)
display(Image(filename=str(pictures["012_two_lines.png"])))

# %% [markdown]
# **What to notice.** `(4, 3)` passes both tests and is the red circle on both lines. `(2, 5)` passes only the
# first: it is the green square on the solid line. `(3, 4)` passes the first and fails the second: the order of a
# pair matters.

# %% [markdown]
# ## Step 2: the solution set as an intersection
#
# The cell collects the whole-number pairs that satisfy each equation and intersects the two sets.
#
# **Say it aloud.** "The solution set of the system is the intersection of the solution sets of its equations."
#
# **Predict first.** How many whole-number pairs with entries from 0 to 7 satisfy `x + y = 7`? How many satisfy both?

# %%
largest = 7   # <- edit me: the grid runs from 0 to this number

first, second = set(), set()
for x in range(0, largest + 1):
    for y in range(0, largest + 1):
        if x + y == 7:
            first.add((x, y))
        if 2 * x + y == 11:
            second.add((x, y))
print("first: ", sorted(first))
print("second:", sorted(second))
print("both:  ", sorted(first & second))

# %% [markdown]
# **What to notice.** Eight pairs, four pairs, and one shared pair. A larger grid adds members to each set and
# never adds a second shared pair.

# %% [markdown]
# ## Step 3: substitution
#
# For `3x - 2y = 8`, `x + y = 1` the cell substitutes `y = 1 - x` and checks that the substituted left side
# `3x - 2(1 - x)` equals `5x - 2` at several inputs, then solves.
#
# **Say it aloud.** "Substitute one minus x for y; three x minus two times the quantity one minus x equals eight."
#
# **Predict first.** What does `-2·(1 - x)` become when the brackets are removed? What is x?

# %%
for x in [-1, 0, 1, 2, 3]:   # <- edit me
    print("x =", x, "| 3x - 2(1 - x) =", 3 * x - 2 * (1 - x), "| 5x - 2 =", 5 * x - 2)

x = Fraction(8 + 2, 5)
y = 1 - x
print("x =", x, "| y =", y, "| checks:", 3 * x - 2 * y == 8, x + y == 1)

# %% [markdown]
# **What to notice.** The two columns agree in every row, so `3x - 2(1 - x) = 5x - 2` passed five tests (the
# distributive law proves it for every x). The solution is `(2, -1)` and both original equations hold.

# %% [markdown]
# ## Step 4: elimination on coefficient lists
#
# An equation `ax + by = r` is the list `[a, b, r]`. The cell replaces B by `B - m·A` and shows the undo step.
#
# **Say it aloud.** "Replace the second equation by the second minus m times the first; keep the first."
#
# **Predict first.** With `A = [1, 1, 7]`, `B = [2, 1, 11]` and `m = 1`: the new B? Which m makes the x coefficient
# of the new B zero?

# %%
A = [1, 1, 7]      # <- edit me
B = [2, 1, 11]     # <- edit me
m = 1              # <- edit me: try 2

new_B = [B[k] - m * A[k] for k in range(3)]
undo = [new_B[k] + m * A[k] for k in range(3)]
print("A:", A, "| B:", B, "| B - m*A:", new_B, "| undo:", undo)

before, after = [], []
for x in range(-10, 11):
    for y in range(-10, 11):
        in_A = A[0] * x + A[1] * y == A[2]
        if in_A and B[0] * x + B[1] * y == B[2]:
            before.append((x, y))
        if in_A and new_B[0] * x + new_B[1] * y == new_B[2]:
            after.append((x, y))
print("grid solutions before:", before, "| after:", after)
display(Image(filename=str(pictures["012_elimination.png"])))

# %% [markdown]
# **What to notice.** With `m = 1` the new B is `[1, 0, 4]`: `x = 4`, the vertical dotted line in the right panel.
# With `m = 2` it is `[0, -1, -3]`: `-y = -3`, a horizontal line. Either way the grid solutions before and after are
# the same list, and the undo step returns the old B. (`[expression for k in range(3)]` builds a list by evaluating
# the expression for k = 0, 1, 2.)

# %% [markdown]
# ## Step 5: classify a system, solve it, and draw it
#
# The cell computes `D = ad - bc`, classifies the system, solves it when `D ≠ 0`, and draws both lines.
#
# **Say it aloud.** "D equals a d minus b c. If D is not zero there is exactly one solution: x equals r d minus b s
# over D, y equals a s minus c r over D."
#
# **Predict first.** For `2x + 3y = 13`, `3x - 2y = 0`: D, x and y. Then change `s` and predict which way the
# solution moves.

# %%
a, b, r = 2, 3, 13    # <- edit me: first equation  a x + b y = r
c, d, s = 3, -2, 0    # <- edit me: second equation c x + d y = s

D = a * d - b * c
print("D =", D)
solution = None
if D != 0:
    solution = (Fraction(r * d - b * s, D), Fraction(a * s - c * r, D))
    print("one solution: x =", solution[0], "| y =", solution[1])
    print("checks:", a * solution[0] + b * solution[1] == r, c * solution[0] + d * solution[1] == s)
elif (a, b) == (0, 0) or (c, d) == (0, 0):
    print("D = 0 and one equation has no x and no y: not two lines; decide by reading the equations")
elif r * d - b * s == 0 and a * s - c * r == 0:
    print("D = 0 and the second equation is a multiple of the first: infinitely many solutions")
else:
    print("D = 0 and the equations contradict each other: no solution")

centre = (0.0, 0.0) if solution is None else (float(solution[0]), float(solution[1]))
fig, ax = plt.subplots(figsize=(7, 5.5))
grid = np.linspace(centre[0] - 5, centre[0] + 5, 200)
for (p, q, t), colour, style, label in [((a, b, r), "#0072B2", "-", f"{a}x + {b}y = {r}"),
                                        ((c, d, s), "#E69F00", "--", f"{c}x + {d}y = {s}")]:
    if q != 0:
        ax.plot(grid, (t - p * grid) / q, color=colour, linestyle=style, linewidth=2.5, label=label)
    elif p != 0:
        ax.axvline(t / p, color=colour, linestyle=style, linewidth=2.5, label=label)
if solution is not None:
    ax.plot([centre[0]], [centre[1]], "o", color="#D55E00", markersize=12, markeredgecolor="black", label="solution")
ax.set_xlim(centre[0] - 5, centre[0] + 5)
ax.set_ylim(centre[1] - 5, centre[1] + 5)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("The two equations as lines")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** `D = -13`, `x = 2`, `y = 3`, and the lines cross at the marked point. Now try
# `c, d, s = 4, 6, 26` (the first equation doubled): D is 0, the message says infinitely many, and the two lines are
# drawn on top of each other. Then `c, d, s = 4, 6, 27`: D is 0, no solution, parallel lines. The lesson's picture
# of the three outcomes:

# %%
display(Image(filename=str(pictures["012_three_cases.png"])))

# %% [markdown]
# ## Step 6: what NumPy does with the same systems
#
# `np.linalg.solve` takes the coefficient table and the right sides. `np.array` creates a NumPy array
# from the nested Python list below; the array and the input list are different types.
# For a table with determinant zero, `np.linalg.solve` raises an error.
#
# **Say it aloud.** "Solve the system with this coefficient table and these right sides."
#
# **Predict first.** What does NumPy return for the lesson's example? What happens for `x + y = 3`, `2x + 2y = 6`?

# %%
table = np.array([[2.0, 3.0], [3.0, -2.0]])
right = np.array([13.0, 0.0])
print("determinant:", np.linalg.det(table), "| solution:", np.linalg.solve(table, right))

for second_right in [6.0, 7.0]:
    try:
        np.linalg.solve(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([3.0, second_right]))
    except np.linalg.LinAlgError as error:
        print("second right side", second_right, "->", type(error).__name__ + ":", error)

# %% [markdown]
# **What to notice.** Floats `2.` and `3.` for the example. For the dependent system (right side 6) and for the
# inconsistent one (right side 7) the error is the same, `Singular matrix`: NumPy reports that D is zero and does
# not say which of the two cases it is.

# %% [markdown]
# ## Step 7: two observations determine an affine model
#
# The model is `t(n) = a + bn`. Each observation `(n, t)` is one equation `a + n·b = t` in the unknowns a and b.
#
# **Say it aloud.** "a and b are identifiable from observations at two different inputs, under the affine model."
#
# **Predict first.** For observations `(2, 7)` and `(5, 13)`: b, then a. What is D when both observations use
# n = 2?

# %%
n1, t1 = 2, 7     # <- edit me
n2, t2 = 5, 13    # <- edit me: try n2 = 2

D = 1 * n2 - n1 * 1
print("D = n2 - n1 =", D)
if D != 0:
    b_fit = Fraction(t2 - t1, n2 - n1)
    a_fit = t1 - b_fit * n1
    print("b =", b_fit, "seconds per record | a =", a_fit, "seconds")
    print("prediction for 4 records:", a_fit + b_fit * 4, "| observed in the lesson: 12 | residual:", 12 - (a_fit + b_fit * 4))
else:
    print("the two observations use the same input: D = 0")
    if t1 != t2:
        print("the two times disagree at the same input: no pair fits both observations")
    else:
        print("the parameter pair (a, b) is not uniquely identified")
        if n1 == 0:
            print("a =", t1, "is fixed; b is free")
        else:
            print("neither a nor b is individually fixed")
        for b_try in [0, 1, 2, 3]:
            print("   b =", b_try, "with a =", t1 - b_try * n1, "fits both observations")

# %% [markdown]
# **What to notice.** `b = 2`, `a = 3`, and the prediction 11 for four records, one second below the observed 12:
# two points fit a line whatever the process is, and the third point tests the model. With `n2 = 2` the
# determinant is 0. If the two observed times also agree, a whole family fits; if the times differ, no pair fits both.
# Also try `n1 = n2 = 0`, `t1 = t2 = 7`: a is fixed at 7 while b is free. The pair is not uniquely identified,
# even though a is. At a common nonzero count with matching times, neither parameter is individually fixed.

# %% [markdown]
# ## Step 8: a unique solution can be fragile
#
# The system is `x + y = 2`, `x + (1 + gap)·y = 2 + gap`, with solution `(1, 1)`. The cell raises the second right
# side by `change` and solves again, exactly.
#
# **Say it aloud.** "A change of one thousandth in one right side changed each unknown by one."
#
# **Predict first.** With `gap = 1/1000` and `change = 1/1000`: the new solution. With `gap = 1/10`?

# %%
gap = Fraction(1, 1000)      # <- edit me
change = Fraction(1, 1000)   # <- edit me

a, b, r = Fraction(1), Fraction(1), Fraction(2)
c, d = Fraction(1), 1 + gap
for s in [2 + gap, 2 + gap + change]:
    D = a * d - b * c
    x = (r * d - b * s) / D
    y = (a * s - c * r) / D
    print("second right side", s, "| D =", D, "| x =", x, "| y =", y)
print("change in y divided by change in the right side:", (change / gap) / change)
display(Image(filename=str(pictures["012_sensitivity.png"])))

# %% [markdown]
# **What to notice.** The solution moves from `(1, 1)` to `(0, 2)`: the change is amplified by `1/gap = 1000`. With
# `gap = 1/10` the amplification is 10. The picture shows the same effect with a gap of 0.2, wide enough to see.

# %% [markdown]
# ## Step 9: a plot you can change: how far the solution moves
#
# For gaps from 1 down to one millionth, the cell plots the amplification and the determinant, for the equations
# as written and for both equations multiplied by positive `scale`. Both amplification columns divide by
# `change` in the original measurement units; the scaled right side changes by `scale * change`.
# Both axes use logarithmic scales: equal distances multiply values by a fixed factor (a log-log plot).
#
# **Say it aloud.** "Rescaling changes the determinant and preserves the response per original measurement unit."
#
# **Predict first.** If both equations are multiplied by 1000, by what factor does D change? By what factor does
# the amplification change?

# %%
scale = 1000   # <- edit me

change = Fraction(1, 1000)
gaps, amplification, amplification_scaled, dets, dets_scaled = [], [], [], [], []
for k in range(0, 7):
    gap = Fraction(1, 10**k)
    row = []
    for factor in [1, scale]:
        a, b, r = factor * 1, factor * 1, factor * 2
        c, d = factor * 1, factor * (1 + gap)
        D = a * d - b * c
        y_before = (a * factor * (2 + gap) - c * r) / D
        y_after = (a * factor * (2 + gap + change) - c * r) / D
        row.append((y_after - y_before) / change)
        row.append(D)
    gaps.append(float(gap))
    amplification.append(float(row[0]))
    dets.append(float(row[1]))
    amplification_scaled.append(float(row[2]))
    dets_scaled.append(float(row[3]))
    print("gap", gap, "| amplification", row[0], "and", row[2], "| D", row[1], "and", row[3])

fig, (left, right_axis) = plt.subplots(1, 2, figsize=(11, 4.6))
left.loglog(gaps, amplification, "o", color="#0072B2", markersize=12, markerfacecolor="none", markeredgewidth=2, label="as written")
left.loglog(gaps, amplification_scaled, "x", color="#D55E00", markersize=8, markeredgewidth=2, label=f"times {scale}")
left.invert_xaxis()
left.set_xlabel("gap (shrinks to the right)")
left.set_ylabel("change in y / original unscaled change")
left.set_title("Amplification")
left.grid(True, which="both", alpha=0.3)
left.legend()
right_axis.loglog(gaps, dets, "o", color="#0072B2", markersize=12, markerfacecolor="none", markeredgewidth=2, label="as written")
right_axis.loglog(gaps, dets_scaled, "x", color="#D55E00", markersize=8, markeredgewidth=2, label=f"times {scale}")
right_axis.invert_xaxis()
right_axis.set_xlabel("gap (shrinks to the right)")
right_axis.set_ylabel("determinant D")
right_axis.set_title("Determinant")
right_axis.grid(True, which="both", alpha=0.3)
right_axis.legend()
plt.show()

# %% [markdown]
# **What to notice.** In the left plot the circles and crosses coincide: the amplification is `1/gap` whatever the
# positive scale. Dividing by the scaled right-side change instead would give `1/(scale * gap)`.
# In the right plot the determinants differ by a factor of `scale × scale`. The size of D alone does not measure sensitivity. The
# lesson's stored version of this plot:

# %%
display(Image(filename=str(pictures["012_amplification.png"])))

# %% [markdown]
# ## Try it 1
#
# Solve `3x + 2y = 7`, `5x - 3y = 4` by the determinant formulas, exactly. Predict D first.

# %%
a, b, r = 3, 2, 7
c, d, s = 5, -3, 4
D = a * d - b * c
x = Fraction(r * d - b * s, D)
y = Fraction(a * s - c * r, D)
print("D =", D, "| x =", x, "| y =", y, "| checks:", a * x + b * y == r, c * x + d * y == s)

# %% [markdown]
# **Worked answer.** `D = 3·(-3) - 2·5 = -19`. `x = (7·(-3) - 2·4)/(-19) = 29/19`, `y = (3·4 - 5·7)/(-19) = 23/19`.
# By elimination: three times the first plus two times the second gives `19x = 29`.

# %% [markdown]
# ## Try it 2
#
# Classify `2x - 4y = 6`, `-3x + 6y = -9` and describe all its solutions with a parameter. Check three members.

# %%
print("D =", 2 * 6 - (-4) * (-3))
for t in [0, 1, Fraction(-5, 2)]:
    x, y = 3 + 2 * t, t
    print("t =", t, "| pair", (str(x), str(y)), "| checks:", 2 * x - 4 * y == 6, -3 * x + 6 * y == -9)

# %% [markdown]
# **Worked answer.** `D = 12 - 12 = 0`. Adding 3/2 times the first equation to the second gives `0 = 0`: dependent.
# From `x - 2y = 3` with `y = t`: the solutions are `(3 + 2t, t)` for every real t. With right side 5 in place of
# −9 the same step gives `0 = 14`: no solution.

# %% [markdown]
# ## Try it 3
#
# A solution claims: "`x + 2y = 5`, `3x - y = 1`; add them: `4x + y = 6`; so `(0, 6)`." Test the claim and find
# the correct pair with SymPy.

# %%
x, y = 0, 6
print("(0, 6): sum equation", 4 * x + y == 6, "| first original", x + 2 * y == 5, "| second original", 3 * x - y == 1)
xs, ys = sympy.symbols("x y")
print(sympy.solve([sympy.Eq(xs + 2 * ys, 5), sympy.Eq(3 * xs - ys, 1)], [xs, ys]))

# %% [markdown]
# **Worked answer.** `(0, 6)` satisfies the sum and neither original. The sum is a consequence of the system and
# does not replace it. Keeping an original: `y = 3x - 1`, so `x + 2(3x - 1) = 5`, `7x = 7`, `x = 1`, `y = 2`.

# %% [markdown]
# ## Try it 4
#
# Fit `t(n) = a + bn` to the three observations `(2, 7)`, `(5, 13)`, `(4, 12)` by least squares: solve the normal
# equations `3a + 11b = 32`, `11a + 45b = 127`, and compare the sum of squared residuals with that of the line
# `3 + 2n`.

# %%
ns, ts = [2, 5, 4], [7, 13, 12]
D = 3 * 45 - 11 * 11
a_ls = Fraction(32 * 45 - 11 * 127, D)
b_ls = Fraction(3 * 127 - 11 * 32, D)
print("D =", D, "| a =", a_ls, "| b =", b_ls)
for name, a_line, b_line in [("least squares", a_ls, b_ls), ("3 + 2n", 3, 2)]:
    total = sum([(t - (a_line + b_line * n)) ** 2 for n, t in zip(ns, ts)])
    print(name, "| sum of squared residuals:", total)

# %% [markdown]
# **Worked answer.** `D = 135 - 121 = 14`, `a = 43/14`, `b = 29/14`. The sum of squared residuals is 9/14 for the
# least-squares line and 1 for the line through the first two points. Lesson 027 derives the normal equations.

# %% [markdown]
# ## Try it 5
#
# For which k does `kx + 2y = 4`, `2x + ky = k + 2` fail to have exactly one solution? Find the values with SymPy
# and solve the system for one other k.

# %%
k = sympy.symbols("k")
determinant = k * k - 2 * 2
print("D =", sympy.factor(determinant), "| zero at k =", sympy.solve(determinant, k))
for value in [0, 1, 3]:
    D = value * value - 4
    x = Fraction(4 * value - 2 * (value + 2), D)
    y = Fraction(value * (value + 2) - 2 * 4, D)
    print("k =", value, "| x =", x, "= 2/(k+2):", x == Fraction(2, value + 2), "| y =", y, "= (k+4)/(k+2):", y == Fraction(value + 4, value + 2))

# %% [markdown]
# **Worked answer.** `D = k² - 4 = (k - 2)(k + 2)`, zero at `k = 2` and `k = -2`. For `k = 2` both equations are
# `2x + 2y = 4`: infinitely many solutions. For `k = -2` adding the equations gives `0 = 4`: none. For every other
# k the one solution is `x = 2/(k + 2)`, `y = (k + 4)/(k + 2)`.

# %%
picture_folder.cleanup()
print("temporary pictures removed")

# %% [markdown]
# **What to notice.** The temporary folder is gone. Nothing else was written to disk.
