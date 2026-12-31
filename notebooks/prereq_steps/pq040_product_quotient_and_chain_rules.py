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
# # Prereq 040 workbench: product, quotient and chain rules
#
# Companion to [lesson 040](../../prereq/lessons/05_calculus/040_product_quotient_and_chain_rules.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the base point of the slope pictures, the two factors and the base point of the product rule, the quotient and its test inputs, the steps of a chain and its input, the step of a numerical check. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. `sympy` does algebra with letters. The lesson's figures are drawn by `code/prereq_steps/figures/f040.py`; the cell loads that file by its path so the notebook draws the same pictures, some of them from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints how many figures the script can draw. The lesson shows nine pictures. What number do you expect?

# %%
import importlib.util
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f040.py"
spec = importlib.util.spec_from_file_location("f040", script)
f040 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f040)

TMP = Path(tempfile.mkdtemp(prefix="pq040_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(len(f040.FIGURES), "figures:", [name for name, _ in f040.FIGURES])

# %% [markdown]
# **What to notice.** Nine figures, the nine the lesson shows. `show(f040._slopes_add, c=2.0)` draws one of them with the number you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: sums and constant multiples, exactly
#
# The cell forms difference quotients of `4x²`, of `−3x + 7` and of their sum at one base point, with exact fractions.
#
# **Say it aloud:** "the quotient of the sum equals the sum of the quotients, for every increment".
#
# **Predict first:** at `c = 2` with `h = 1/10`, the quotient of `4x²` is `16 + 4h`. What are the three numbers in that row?

# %%
c = Fraction(2)                       # <- edit me: the base point


def first(x):
    return 4 * x * x


def second(x):
    return -3 * x + 7


def quotient(function, c, h):
    return (function(c + h) - function(c)) / h


print("      h   4x^2   -3x+7     sum   sum of the two")
for h in [Fraction(1), Fraction(1, 10), Fraction(1, 100), Fraction(-1, 100)]:
    q1 = quotient(first, c, h)
    q2 = quotient(second, c, h)
    q3 = quotient(lambda x: first(x) + second(x), c, h)
    print(f"{str(h):>7}  {float(q1):>5}  {float(q2):>6}  {float(q3):>6}  {float(q1 + q2):>6}")
    assert q3 == q1 + q2

# %% [markdown]
# **What to notice.** The last two columns are equal in every row, exactly (the `assert` compares fractions). The middle column is −3 in every row: a line has the same slope for every increment, and the constant 7 never appears. As `h` shrinks the first column approaches 16 and the sum approaches 13.

# %% [markdown]
# ## Step 2: the picture of adding slopes
#
# The cell draws the lesson's three-panel figure at the base point of Step 1.
#
# **Say it aloud:** "the slope of the sum is the sum of the slopes".
#
# **Predict first:** if you change `c` to 1, what three slopes will the legends show?

# %%
show(f040._slopes_add, c=float(c))

# %% [markdown]
# **What to notice.** The legends read 16, −3 and 13 for `c = 2`. For `c = 1` they would read 8, −3 and 5. The middle slope never changes.

# %% [markdown]
# ## Step 3: the product rule as two strips and a corner
#
# The cell computes the change of the product `p = f·g` for a step `h` and splits it into three pieces: `f(c)·Δg`, `g(c)·Δf` and `Δf·Δg`. The Greek capital letter Δ, read "delta", means "change in": `Δf = f(c+h) − f(c)` and `Δg = g(c+h) − g(c)`.
#
# **Say it aloud:** "the change of the product is f times the change of g, plus g times the change of f, plus the product of the two changes".
#
# **Predict first:** when `h` is divided by 10, the two strips become about 10 times smaller. What happens to the corner?

# %%
def f(x):
    return x * x + 1                  # <- edit me: the first factor


def g(x):
    return 3 * x - 2                  # <- edit me: the second factor


c = Fraction(2)                       # <- edit me: the base point

print("      h   f*dg/h   g*df/h   corner/h   total/h")
for h in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
    df = f(c + h) - f(c)
    dg = g(c + h) - g(c)
    total = f(c + h) * g(c + h) - f(c) * g(c)
    assert total == f(c) * dg + g(c) * df + df * dg
    print(f"{str(h):>7}  {float(f(c) * dg / h):>7.4f}  {float(g(c) * df / h):>7.4f}  {float(df * dg / h):>9.6f}  {float(total / h):>8.5f}")

# %% [markdown]
# **What to notice.** The first column is 15 in every row (`f(c)·g′(c) = 5·3`). The second approaches 16 (`g(c)·f′(c) = 4·4`). The corner divided by `h` shrinks toward 0, because the corner is a product of two small changes. The total approaches `15 + 16 = 31`. The `assert` confirms that the three pieces account for the whole change exactly.

# %% [markdown]
# ## Step 4: the rectangle and the two-path graph
#
# The cell draws the lesson's rectangle for the base point and a step you choose, then the graph with two paths.
#
# **Say it aloud:** "two strips and a corner; two paths, added".
#
# **Predict first:** with `h = 0.1` instead of `0.5`, which piece shrinks fastest?

# %%
show(f040._product_rectangle, c=2.0, h=0.5)      # <- edit me: try h=0.1
show(f040._product_two_paths)

# %% [markdown]
# **What to notice.** In the rectangle the corner is the small cross-hatched piece; with a smaller `h` it becomes negligible beside the strips. In the graph, the upper path multiplies `4 × 4` and the lower path `3 × 5`; the sum is 31, the same number as in Step 3.

# %% [markdown]
# ## Step 5: a plot you can change: the two parts of the product rule
#
# The cell plots, over an interval, the two parts `f′·g` and `g′·f` and their sum, and compares the sum with a central difference of the product.
#
# **Say it aloud:** "p prime equals f prime times g, plus g prime times f".
#
# **Predict first:** for `f = x² + 1` and `g = 3x − 2`, at which `x` is the part `f′·g` equal to zero? (There are two.)

# %%
def f(x):
    return x ** 2 + 1                 # <- edit me


def f_prime(x):
    return 2 * x                      # <- edit me: must match f


def g(x):
    return 3 * x - 2                  # <- edit me


def g_prime(x):
    return 3 + 0 * x                  # <- edit me: must match g


xs = np.linspace(-2.0, 3.0, 201)     # <- edit me: the interval
part_one = f_prime(xs) * g(xs)
part_two = g_prime(xs) * f(xs)
step = 1e-5
numeric = (f(xs + step) * g(xs + step) - f(xs - step) * g(xs - step)) / (2 * step)

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(xs, part_one, color="#0072B2", linestyle="--", linewidth=2, label="f′·g")
ax.plot(xs, part_two, color="#009E73", linestyle="-.", linewidth=2, label="g′·f")
ax.plot(xs, part_one + part_two, color="#D55E00", linewidth=2.5, label="sum: the product rule")
ax.plot(xs[::20], numeric[::20], "o", color="black", markersize=6, label="central difference of f·g")
ax.axhline(0, color="grey", linewidth=0.8)
ax.set_xlabel("input x")
ax.set_ylabel("rate")
ax.set_title("The two parts of the product rule and their sum")
ax.legend()
ax.grid(alpha=0.3)
plt.show()
print("largest gap between the rule and the central difference:", f"{np.max(np.abs(part_one + part_two - numeric)):.1e}")

# %% [markdown]
# **What to notice.** The black dots sit on the solid curve: the sum of the two parts matches the measured rate of the product across the interval, with a largest gap of about `1e-9`. The dashed part `f′·g = 2x(3x − 2)` crosses zero at `x = 0` and at `x = 2/3`. If you change `f` and forget to change `f_prime`, the dots leave the curve: that is the check doing its job.

# %% [markdown]
# ## Step 6: the quotient rule and its excluded input
#
# The cell evaluates `r(x) = (x² + 1)/(x − 1)` and the quotient-rule formula at several inputs, and shows what happens at the excluded input.
#
# **Say it aloud:** "f prime g minus f g prime, all over g squared, where g is not zero".
#
# **Predict first:** what does Python do when asked for `r(1)` with exact fractions?

# %%
def r(x):
    return (x * x + 1) / (x - 1)      # <- edit me: the quotient


def r_prime(x):
    return (x * x - 2 * x - 1) / (x - 1) ** 2   # <- edit me: must match r


h = Fraction(1, 1000)
for x in [Fraction(3), Fraction(0), Fraction(-2), Fraction(1)]:   # <- edit me: the test inputs
    try:
        central = (r(x + h) - r(x - h)) / (2 * h)
        print(f"x = {str(x):>2}: r = {str(r(x)):>5}, formula {str(r_prime(x)):>5} = {float(r_prime(x)):.6f}, central difference {float(central):.6f}")
    except ZeroDivisionError as error:
        print(f"x = {str(x):>2}: no value ({type(error).__name__}); the input is outside the domain")

show(f040._quotient_domain)

# %% [markdown]
# **What to notice.** At 3, 0 and −2 the formula and the central difference agree to within `0.000002`. At `x = 1` Python raises `ZeroDivisionError`: the function has no value there, so no derivative either. In the right panel the cancelled quotient is a line with a hole; the hole stays.

# %% [markdown]
# ## Step 7: the chain rule as two stretch factors
#
# The cell follows a small interval of `x` through the inner function `u = 3x² − 1` and the outer function `f(u) = u²`, and prints the two stretch factors and their product.
#
# **Say it aloud:** "f prime at u of c, times u prime at c".
#
# **Predict first:** at `c = 1` the limits of the two factors are `u′(1) = 6` and `f′(2) = 4`. What does their product approach?

# %%
def u(x):
    return 3 * x * x - 1              # <- edit me: the inner function


def outer(v):
    return v * v                      # <- edit me: the outer function


c = Fraction(1)                       # <- edit me: the base point
print("       h   inner stretch   outer stretch   product")
for h in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000), Fraction(1, 10000)]:
    inner_change = u(c + h) - u(c)
    outer_change = outer(u(c + h)) - outer(u(c))
    print(f"{str(h):>8}  {float(inner_change / h):>14.6f}  {float(outer_change / inner_change):>14.6f}  {float(outer_change / h):>8.5f}")

show(f040._chain_stretch, c=1.0, h=0.01)          # <- edit me: try h=0.001
show(f040._zero_inner_increment)

# %% [markdown]
# **What to notice.** The inner stretch approaches 6, the outer stretch approaches 4, and the product approaches 24. This table divides by `inner_change`, which is allowed here because it is not zero for these steps. The last picture shows an inner function for which that division fails for every step to the right; the lesson's proof never divides by the inner change.

# %% [markdown]
# ## Step 8: the chain rule as a procedure on a graph
#
# The cell runs a list of small steps forward, multiplies the local derivatives, and compares with a central difference and with SymPy.
#
# **Say it aloud:** "values travel forward; one local derivative per arrow; multiply along the path".
#
# **Predict first:** for `F = (3x² − 1)⁴` at `x = 1` in four steps, the local derivatives are 2, 3, 1 and 32. What is the product?

# %%
steps = [                             # <- edit me: (label, function, local derivative)
    ("s = x^2", lambda x: x * x, lambda x: 2 * x),
    ("t = 3s", lambda s: 3 * s, lambda s: Fraction(3)),
    ("u = t - 1", lambda t: t - 1, lambda t: Fraction(1)),
    ("F = u^4", lambda v: v ** 4, lambda v: 4 * v ** 3),
]
x0 = Fraction(1)                      # <- edit me: the input


def run_chain(steps, x):
    value, product = x, Fraction(1)
    for label, function, local in steps:
        slope = local(value)
        value = function(value)
        product = product * slope
        print(f"  {label:<10} value {str(value):>4}   local derivative {str(slope):>4}   product so far {str(product):>4}")
    return value, product


def whole(x):
    for _, function, _ in steps:
        x = function(x)
    return x


value, derivative = run_chain(steps, x0)
h = Fraction(1, 1000)
symbol = sympy.Symbol("x")
symbolic = sympy.diff(whole(symbol), symbol).subs(symbol, sympy.Rational(x0.numerator, x0.denominator))
print("chain product:", derivative, "  central difference:", float((whole(x0 + h) - whole(x0 - h)) / (2 * h)), "  SymPy:", symbolic)

show(f040._chain_graph)

# %% [markdown]
# **What to notice.** The running product reads 2, 6, 6, 192. The central difference is `192.002592` and SymPy gives `192`. The picture shows the same numbers on the arrows of the lower row; the upper row groups the first three arrows into one with local derivative 6.

# %% [markdown]
# ## Step 9: forward and backward accumulation
#
# The cell multiplies the same local derivatives from the input side and from the output side. `zip(steps, values)` pairs each step with the value before it and stops at the shorter list, so the last value (the output, which has no arrow leaving it) gets no local derivative.
#
# **Say it aloud:** "forward keeps d node d x; backward keeps d F d node".
#
# **Predict first:** the backward list starts with 1 at `F`. What is its value at the node `t`, two arrows before the output? (Local derivatives after `t`: 1 and 32.)

# %%
values = [x0]
for _, function, _ in steps:
    values.append(function(values[-1]))
slopes = [local(value) for (_, _, local), value in zip(steps, values)]

forward = [Fraction(1)]
for slope in slopes:
    forward.append(forward[-1] * slope)

backward = [Fraction(1)]
for slope in reversed(slopes):
    backward.append(backward[-1] * slope)
backward.reverse()

names = ["x"] + [label.split(" = ")[0] for label, _, _ in steps]
print("node:                  ", names)
print("forward  (d node / d x):", [str(v) for v in forward])
print("backward (d F / d node):", [str(v) for v in backward])

# %% [markdown]
# **What to notice.** Forward: `1, 2, 6, 6, 192`. Backward: `192, 96, 32, 32, 1`. Both lists hold 192 as the derivative of the output with respect to the input; the other entries answer different questions. The backward entry at `t` is 32: nudging `t` alone changes `F` at 32 times the nudge. The backward order is backpropagation.

# %% [markdown]
# ## Step 10: a three-step chain
#
# The cell reuses `run_chain` for `K(x) = 1/(2x + 1)³` at `x = 1/2` and draws the lesson's picture.
#
# **Say it aloud:** "two, times twelve, times minus one sixty-fourth".
#
# **Predict first:** what is the sign of the derivative, and which arrow gives it that sign?

# %%
three = [
    ("u = 2x + 1", lambda x: 2 * x + 1, lambda x: Fraction(2)),
    ("v = u^3", lambda v: v ** 3, lambda v: 3 * v * v),
    ("y = 1/v", lambda v: 1 / v, lambda v: -1 / (v * v)),
]
value, derivative = run_chain(three, Fraction(1, 2))     # <- edit me: the input (not -1/2)
print("K =", value, "  K' =", derivative)
show(f040._chain_three_steps)

# %% [markdown]
# **What to notice.** The local derivatives are 2, 12 and −1/64; the product is −3/8. The sign comes from the reciprocal arrow alone.

# %% [markdown]
# ## Step 11: what a numerical check shows
#
# The cell computes the central difference of the lesson's cubic at 2 for several float steps and compares the error with the predicted `3·step²`.
#
# **Say it aloud:** "the central difference of this cubic equals the derivative plus three step squared".
#
# **Predict first:** the error at step `0.25` is `3/16 = 0.1875`. What is it at step `0.125`? And does a step of `1e-12` give a better answer than `1e-6`?

# %%
def product(value):
    return (value ** 2 + 1) * (3 * value - 2)


for step in [0.25, 0.125, 1e-3, 1e-6, 1e-12]:     # <- edit me: the steps
    estimate = (product(2.0 + step) - product(2.0 - step)) / (2 * step)
    print(f"step {step:>6}: estimate {estimate!r:>20}, error {estimate - 31.0:>10.3e}, predicted {3 * step ** 2:.3e}")

show(f040._central_error, center=2.0)

# %% [markdown]
# **What to notice.** For the first three steps the error equals the prediction (`1.875e-01`, `4.688e-02`, `3.000e-06`). At `1e-6` the error is about `−1.1e-10`, larger in size than the predicted `3e-12`: rounding has taken over. At `1e-12` the error is about `2.8e-03`, worse than at `1e-3` and at `1e-6`: a smaller step, a worse answer. In the picture the points follow the dashed line on the right and climb on the left.

# %% [markdown]
# ## Try it 1
#
# Differentiate `p(x) = (2x + 3)(x² − 1)` by the product rule on paper, evaluate at `x = 2`, then run the cell.

# %%
def p(x):
    return (2 * x + 3) * (x * x - 1)


x = Fraction(2)
rule = 2 * (x * x - 1) + 2 * x * (2 * x + 3)
h = Fraction(1, 1000)
print("product rule:", rule, "  central difference:", float((p(x + h) - p(x - h)) / (2 * h)))
assert rule == 34

# %% [markdown]
# **Worked answer.** `f = 2x + 3`, `g = x² − 1`, `f′ = 2`, `g′ = 2x`. `p′ = 2(x² − 1) + 2x(2x + 3) = 6x² + 6x − 2`. At 2: `2·3 + 4·7 = 34`. The central difference is `34.000002`.

# %% [markdown]
# ## Try it 2
#
# Differentiate `q(x) = 3x/(x² + 1)` by the quotient rule on paper. Where is `q′` zero? Then run the cell.

# %%
symbol = sympy.Symbol("x")
q_prime = sympy.simplify(sympy.diff(3 * symbol / (symbol ** 2 + 1), symbol))
print("q' =", q_prime)
print("zeros of q':", sympy.solve(q_prime, symbol))
print("q'(2) =", q_prime.subs(symbol, 2))

# %% [markdown]
# **Worked answer.** `q′ = [3(x² + 1) − 3x·2x]/(x² + 1)² = (3 − 3x²)/(x² + 1)²`, zero at `x = −1` and `x = 1`; `q′(2) = −9/25`. SymPy may print the same expression in a different arrangement. The denominator is never zero, so no input is excluded.

# %% [markdown]
# ## Try it 3
#
# A formula claims that the derivative of `(3x² − 1)⁴` is `4(3x² − 1)³`. Before running: at which input would a check wrongly pass it?

# %%
def F(x):
    return (3 * x * x - 1) ** 4


h = Fraction(1, 1000)
for x in [Fraction(1), Fraction(1, 2), Fraction(1, 6)]:
    claimed = 4 * (3 * x * x - 1) ** 3
    central = (F(x + h) - F(x - h)) / (2 * h)
    print(f"x = {str(x):>3}: claimed {float(claimed):>10.6f}, central difference {float(central):>10.6f}")

# %% [markdown]
# **Worked answer.** The claimed formula lacks the inner factor `6x`. At `x = 1` it gives 32 against about 192; at `x = 1/2`, −0.0625 against about −0.1875. At `x = 1/6` the inner factor is 1, so the two agree (about −3.081): a check at that single input would pass a wrong formula. Test at several ordinary inputs.

# %% [markdown]
# ## Try it 4
#
# Write the steps for `y = 1/(x² + 2)³` and predict the derivative at `x = 1` on paper (forward values 3, 27, 1/27). Then run the cell.

# %%
mine = [
    ("u = x^2 + 2", lambda x: x * x + 2, lambda x: 2 * x),
    ("v = u^3", lambda v: v ** 3, lambda v: 3 * v * v),
    ("y = 1/v", lambda v: 1 / v, lambda v: -1 / (v * v)),
]
value, derivative = run_chain(mine, Fraction(1))
assert derivative == Fraction(-2, 27)
print("derivative:", derivative)

# %% [markdown]
# **Worked answer.** Local derivatives: `2x = 2`, `3u² = 27`, `−1/v² = −1/729`. Product: `−54/729 = −2/27`.

# %% [markdown]
# ## Try it 5
#
# A tiny network: `a = w1·x`, `h = a²`, `ŷ = w2·h`, `e = ŷ − t`, `L = e²`, with `x = 2`, `t = 3`, `w1 = 1/2`, `w2 = 2`. Do the backward sweep on paper to find `dL/dw1` and `dL/dw2`. Then run the cell.

# %%
x, t = Fraction(2), Fraction(3)
w1, w2 = Fraction(1, 2), Fraction(2)   # <- edit me: the parameters

a = w1 * x
hidden = a * a
y_hat = w2 * hidden
e = y_hat - t
L = e * e

dL_de = 2 * e
dL_dy = dL_de * 1
dL_dw2 = dL_dy * hidden
dL_dhidden = dL_dy * w2
dL_da = dL_dhidden * 2 * a
dL_dw1 = dL_da * x
print("L =", L, "  dL/dw1 =", dL_dw1, "  dL/dw2 =", dL_dw2)


def loss(w1, w2):
    return (w2 * (w1 * x) ** 2 - t) ** 2


step = Fraction(1, 1000)
print("central differences:", float((loss(w1 + step, w2) - loss(w1 - step, w2)) / (2 * step)),
      float((loss(w1, w2 + step) - loss(w1, w2 - step)) / (2 * step)))

# %% [markdown]
# **Worked answer.** Forward: `a = 1`, `h = 1`, `ŷ = 2`, `e = −1`, `L = 1`. Backward: `dL/de = −2`, `dL/dŷ = −2`, `dL/dw2 = −2·h = −2`, `dL/dh = −2·w2 = −4`, `dL/da = −4·2a = −8`, `dL/dw1 = −8·x = −16`. The central differences are `−15.999872` and `−2.0`. The value `dL/dŷ` was computed once and used for both parameters.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/040_product_quotient_and_chain_rules.md) and work its "More practice, fully worked" section on paper.
