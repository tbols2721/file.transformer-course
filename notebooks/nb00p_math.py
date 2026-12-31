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
# # Notebook 0p-math: read a formula, do it by hand, check it with Python
#
# Companion to [Day 0 primer: math](../tutorial/00_primer_math.md).
#
# The lesson's code is `code/day0/math_check.py`. It holds four small functions written with plain Python lists (`softmax`, `dot`, `matmul`, `mean_variance`), a function `checks()` that returns the lesson's 20 phrasebook answers as a dictionary, and a `--powers` table. This notebook **imports** that file (nothing is copied) and walks the lesson's six paper tasks one arithmetic step at a time, printing every intermediate value, then asks the lesson's function for the same answer.
#
# **What you can tinker with**
# - your own predictions for the phrasebook entries, scored against `checks()`
# - the scores given to softmax, and a constant added to all of them
# - the two vectors of the dot product and the two tables of the matrix product (including shapes that do not fit)
# - the five numbers of the mean and variance task
# - the number whose `log2` you take, and `N` and `D` of the `6ND` estimate
# - the step `h` of the slope estimate
# - the sizes `n`, the number of seeds and the seed batches of the lesson's noise experiment
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line for the key expression, and a **Predict first** prompt. Do the prediction on paper *before* running the cell; the lesson's protocol is "paper first, Python second". After the cell, **What to notice** says what the output shows.

# %% [markdown]
# ## Step 0: import the lesson's script and print its 20 answers
#
# `import math_check as mc` runs the file once and binds the short name `mc` to it. `mc.checks()` returns a dictionary: each key is a topic name from the lesson's phrasebook, each value is the answer as text.
#
# **Say it aloud:** `mc.checks()["dot"]` is "call checks in mc, then take the entry at the key dot".
#
# **Predict first:** the lesson calls its section 2 "The 20 things you will use every day". How many keys will the dictionary have?

# %%
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "../code/day0")      # the lesson's script lives here

import contextlib
import io
import math
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
# %matplotlib inline

import math_check as mc

answers = mc.checks()
print("number of topics:", len(answers))
for topic, answer in answers.items():
    print(f"  {topic:<12} {answer}")

# %% [markdown]
# **What to notice.** These lines are the lesson's recorded transcript of `math_check.py` (without the final `6ND` line, which the script's `main` adds; section 6 below computes it). Every value is a `str`: the script stores what it would print.

# %% [markdown]
# ## 1. Phrasebook warm-up: predict six entries
#
# Six of the 20 entries, as formulas to read aloud and evaluate in your head. Type your answers as text, exactly as Python would print them.
#
# | key | formula | read it as |
# |---|---|---|
# | `sum` | $\sum_{i=1}^{3} x_i$ for $x = (1, 2, 3)$ | "the sum, for i from one to three, of x sub i" |
# | `product` | $\prod_{i} x_i$ for the same $x$ | "the product over i of x sub i" |
# | `argmax` | $\arg\max_i x_i$ for the same $x$, counting positions from 0 | "the index i at which x sub i is largest" |
# | `norm` | $\lVert (3, 4) \rVert$ | "the length of the vector three, four" |
# | `fractions` | $\frac{3}{8} + \frac{5}{12}$ | "three eighths plus five twelfths" |
# | `expectation` | $\mathbb E[X]$ when $X = 0$ with probability 0.25 and $X = 4$ with probability 0.75 | "the expected value of X" |
#
# **Predict first:** fill in `my_answers`. (Two stored answers are common mistakes, so you can see a mismatch.)

# %%
my_answers = {
    "sum": "6",
    "product": "6",
    "argmax": "3",                      # <- edit me
    "norm": "7",                        # <- edit me
    "fractions": "19/24",
    "expectation": "3.0",
}                                       # <- edit me: any key printed in Step 0 can be added

score = 0
print(f"{'topic':<12} {'you said':<10} {'the script says':<16} same?")
for topic, mine in my_answers.items():
    score += mine == answers[topic]
    print(f"{topic:<12} {mine:<10} {answers[topic]:<16} {'yes' if mine == answers[topic] else 'NO'}")
print(f"agreement: {score} of {len(my_answers)}")

# %% [markdown]
# **What to notice.** `argmax` answers "*where* is the largest value", not "what is it": the largest of `(1, 2, 3)` is `3`, and it sits at index `2` because Python counts from 0. The length of `(3, 4)` is $\sqrt{3^2 + 4^2}$, the square root of the sum of squares, not the sum `3 + 4`.

# %% [markdown]
# ## 2. First task: softmax of the scores `[1, 2, 3]`
#
# **Softmax** turns a list of scores (any finite numbers) into positive weights that add to one:
#
# $$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
#
# The lesson's stable recipe, which `mc.softmax` follows, has four steps: (1) find the largest score; (2) subtract it from every score; (3) take `exp` of each result; (4) divide each by their total. Subtracting the largest score cancels a common factor from the top and the bottom of the fraction, so the answer is unchanged.
#
# **Say it aloud:** "softmax of z, component i, is e to the z sub i, over the sum over j of e to the z sub j."
#
# **Predict first:** which score gets the largest weight? Will the weights be in the proportion 1 : 2 : 3?

# %%
scores = [1, 2, 3]                      # <- edit me

largest = max(scores)                                   # step 1
shifted = [z - largest for z in scores]                 # step 2
exps = [math.exp(s) for s in shifted]                   # step 3
total = sum(exps)
weights = [e / total for e in exps]                     # step 4

print(f"step 1  largest score          = {largest}")
print(f"step 2  scores minus largest   = {shifted}")
print(f"step 3  exp of each            = {[round(e, 6) for e in exps]}")
print(f"        their total            = {total:.6f}")
print(f"step 4  each divided by total  = {[round(w, 6) for w in weights]}")
print(f"        the weights add to       {sum(weights):.6f}")
print(f"lesson's function mc.softmax   = {[round(w, 6) for w in mc.softmax(scores)]}")
print(f"ratio of neighbouring weights  = {[round(weights[i + 1] / weights[i], 6) for i in range(len(weights) - 1)]}"
      f"   (e = {math.e:.6f})")

# %% [markdown]
# **What to notice.** The largest score gets the largest weight, but the weights are *not* in the proportion of the scores. A gap of 1 between two scores multiplies the weight by `e`, whatever the scores are: softmax turns **differences** of scores into **ratios** of weights. The hand steps and `mc.softmax` agree to every printed digit, and they match the `softmax=` part of the `statistics` line in Step 0.
#
# The next cell tests the claim behind step 2: adding the same constant to every score changes nothing.
#
# **Predict first:** if you add 100 to every score, do the weights change? If you *multiply* every score by 2, do they?

# %%
shift = 100                             # <- edit me
factor = 2                              # <- edit me

base = mc.softmax(scores)
added = mc.softmax([z + shift for z in scores])
multiplied = mc.softmax([z * factor for z in scores])
print("softmax(scores)          =", [round(w, 6) for w in base])
print(f"softmax(scores + {shift})    =", [round(w, 6) for w in added])
print(f"softmax(scores * {factor})      =", [round(w, 6) for w in multiplied])
print("largest change after adding     :", f"{max(abs(a - b) for a, b in zip(base, added)):.2e}")
print("largest change after multiplying:", f"{max(abs(a - b) for a, b in zip(base, multiplied)):.2e}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
names = [f"score {z}" for z in scores]
for ax, (title, values) in zip(axes, [("softmax(scores)", base), (f"scores + {shift}: same weights", added),
                                      (f"scores × {factor}: sharper", multiplied)]):
    bars = ax.bar(names, values, color="tab:blue")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values])
    ax.set_title(title); ax.set_ylim(0, 1.1)
axes[0].set_ylabel("weight (the three add to 1)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Adding a constant leaves the weights unchanged (the change printed is zero or rounding noise): this is **shift invariance**, and it is why subtracting the largest score is allowed. Multiplying the scores widens the gaps between them, so the largest weight grows and the others shrink. Chapter 2 §2.9 returns to both facts.

# %% [markdown]
# ## 3. Second task: the dot product
#
# The **dot product** of two lists of the same length multiplies aligned entries and adds the products:
#
# $$a \cdot b = \sum_i a_i b_i$$
#
# The result is one number (a **scalar**), not a list.
#
# **Say it aloud:** "a dot b is the sum over i of a sub i times b sub i."
#
# **Predict first:** for `a = [1, 2, 3]` and `b = [4, 5, 6]`, write the three products and their sum.

# %%
a = [1, 2, 3]                           # <- edit me
b = [4, 5, 6]                           # <- edit me (same length as a)

products = [x * y for x, y in zip(a, b)]            # zip pairs the first entries, then the second, ...
for i, (x, y) in enumerate(zip(a, b)):
    print(f"i = {i}:  a[{i}] * b[{i}] = {x} * {y} = {x * y}")
print("add the products:", " + ".join(str(p) for p in products), "=", sum(products))
print("lesson's function mc.dot(a, b) =", mc.dot(a, b), "  type:", type(mc.dot(a, b)).__name__)
print("a . a =", mc.dot(a, a), " so the length of a is sqrt of that:", round(math.sqrt(mc.dot(a, a)), 6))

# %% [markdown]
# **What to notice.** Three products, one sum, one number. The last line shows where entry 10 of the phrasebook (the length, or norm) comes from: the length of a vector is the square root of its dot product with itself. Later, attention scores a *query* against a *key* with exactly this operation.

# %% [markdown]
# ## 4. Third task: matrix multiplication, one output slot at a time
#
# A **matrix** is a table of numbers; its **shape** is (rows × columns). The product $AB$ exists when the number of columns of $A$ equals the number of rows of $B$: shapes $(m \times k)(k \times n)$ give $(m \times n)$. The entry in row `i`, column `j` of the result is the dot product of **row `i` of A** with **column `j` of B**.
#
# **Say it aloud:** "A B, entry i j, is row i of A dotted with column j of B." For shapes: "m by k times k by n gives m by n; the inner sizes must match."
#
# **Predict first:** for `A = [[1, 2], [3, 4]]` and `B = [[5, 6], [7, 8]]`, compute the top-left entry on paper. (It is not `1 * 5`.)

# %%
A = [[1, 2], [3, 4]]                    # <- edit me
B = [[5, 6], [7, 8]]                    # <- edit me (rows of B must equal columns of A)

columns_of_B = [list(column) for column in zip(*B)]     # zip(*B) turns rows into columns
print(f"A is {len(A)} x {len(A[0])},  B is {len(B)} x {len(B[0])},  so AB is {len(A)} x {len(B[0])}")
for i, row in enumerate(A):
    for j, column in enumerate(columns_of_B):
        terms = " + ".join(f"{x}*{y}" for x, y in zip(row, column))
        print(f"slot ({i},{j}): row {i} of A {row} . column {j} of B {column} = {terms} = {mc.dot(row, column)}")
print("lesson's function mc.matmul(A, B) =", mc.matmul(A, B))
print("the other order, mc.matmul(B, A)  =", mc.matmul(B, A))

# %% [markdown]
# **What to notice.** The first row of the result is two *different* dot products that share one left row, as the lesson says. `BA` is a different table from `AB`: matrix multiplication depends on the order.
#
# The next cell multiplies shapes that do not fit. `mc.matmul` raises a `ValueError`; the cell catches it and prints the message instead of stopping.
#
# **Predict first:** `C` is 2 × 3 and `D` is 2 × 2. Which of `CD` and `DC` exists?

# %%
C = [[1, 0, 2], [0, 1, 3]]              # <- edit me: 2 rows, 3 columns
D = [[1, 1], [0, 1]]                    # <- edit me: 2 rows, 2 columns

for left_name, left, right_name, right in (("C", C, "D", D), ("D", D, "C", C)):
    shape_text = f"({len(left)} x {len(left[0])})({len(right)} x {len(right[0])})"
    try:
        print(f"{left_name}{right_name}: {shape_text} = {mc.matmul(left, right)}")
    except ValueError as error:
        print(f"{left_name}{right_name}: {shape_text} is refused: ValueError: {error}")

# %% [markdown]
# **What to notice.** Only the product whose inner sizes match exists. The lesson adds a warning worth repeating: matching shapes *permit* the calculation; they do not show that it means what you intended.

# %% [markdown]
# ## 5. Fourth task: mean and variance
#
# The **mean** $\mu$ is the sum divided by the count. A **deviation** is a value minus the mean. The **population variance** $\sigma^2$ is the mean of the squared deviations; the **standard deviation** $\sigma$ is its square root and has the same unit as the data.
#
# $$\mu = \frac{1}{n}\sum_i x_i \qquad \sigma^2 = \frac{1}{n}\sum_i (x_i - \mu)^2$$
#
# **Say it aloud:** "mu is one over n times the sum of the x sub i. Sigma squared is one over n times the sum of the squared deviations from mu."
#
# **Predict first:** for `[1, 2, 3, 4, 5]`, what do the five deviations add up to? (This is true for any list.)

# %%
data = [1, 2, 3, 4, 5]                  # <- edit me

n = len(data)
mean = sum(data) / n
print(f"sum = {sum(data)},  count = {n},  mean = {mean}")
print(f"{'x':>6} {'x - mean':>10} {'(x - mean)^2':>14}")
for x in data:
    print(f"{x:>6} {x - mean:>10.3f} {(x - mean) ** 2:>14.3f}")
squares = [(x - mean) ** 2 for x in data]
print(f"the deviations add to {sum(x - mean for x in data):.3f}; the squares add to {sum(squares):.3f}")
print(f"population variance = {sum(squares):.3f} / {n} = {sum(squares) / n:.3f};  standard deviation = {math.sqrt(sum(squares) / n):.4f}")
print("lesson's function mc.mean_variance(data) =", mc.mean_variance(data))
print(f"dividing by n - 1 instead (the sample variance, used when the {n} values are a sample) gives {sum(squares) / (n - 1):.3f}")

# %% [markdown]
# **What to notice.** The signed deviations always cancel to zero, which is why they are squared before averaging. The lesson asks for the **population** variance (divide by `n`), and `mc.mean_variance` does that; the last line shows the other convention so you can recognize it when a library uses it.

# %% [markdown]
# ## 6. Fifth and sixth tasks: `log2(1024)` and `6ND`
#
# $\log_2 x$ answers "how many doublings take 1 to x?". The cell builds the doubling chain and counts the steps.
#
# `6ND` is a rough rule for training compute: 6 × (number of parameters `N`) × (number of training tokens `D`) floating-point operations (**FLOPs**). The lesson uses the rounded `N` of 63 million and `D` of 2.5 billion. In **scientific notation** a number is written as a coefficient times a power of ten; to multiply, multiply the coefficients and add the exponents.
#
# **Say it aloud:** `math.log2(1024)` is "log base two of one thousand twenty-four". `6.3e7` is "six point three times ten to the seventh".
#
# **Predict first:** how many doublings reach 1024? And for `6ND`: what power of ten will the answer have?

# %%
target = 1024                           # <- edit me (a power of two gives a whole answer)
N = 63_000_000                          # <- edit me: parameters
D = 2_500_000_000                       # <- edit me: training tokens

value, doublings, chain = 1, 0, [1]
while value < target:
    value *= 2
    doublings += 1
    chain.append(value)
print("doubling chain:", " -> ".join(str(v) for v in chain))
print(f"doublings needed: {doublings};  math.log2({target}) = {math.log2(target)}")

flops = 6 * N * D
print(f"\nN = {N:,} = {N:.1e};  D = {D:,} = {D:.1e}")
coefficient = 6 * (N / 10 ** math.floor(math.log10(N))) * (D / 10 ** math.floor(math.log10(D)))
exponent = math.floor(math.log10(N)) + math.floor(math.log10(D))
print(f"coefficients: 6 * {N / 10 ** math.floor(math.log10(N)):g} * {D / 10 ** math.floor(math.log10(D)):g} = {coefficient:g};"
      f"  exponents: {math.floor(math.log10(N))} + {math.floor(math.log10(D))} = {exponent}")
print(f"so 6ND = {coefficient:g}e{exponent} = {flops:.3e} FLOPs")
print(f"exact integer: 6ND={flops} FLOPs")

out = io.StringIO()
with contextlib.redirect_stdout(out):
    sys.argv, saved = ["math_check.py"], sys.argv       # run the lesson's main() with no options
    try:
        mc.main()
    finally:
        sys.argv = saved
print("last line the lesson's script prints:", out.getvalue().splitlines()[-1])

# %% [markdown]
# **What to notice.** The chain has one more number than there are doublings (it starts at 1, which is zero doublings). The coefficient came out larger than 10, so the power of ten in normalized form is one higher than the sum of the two exponents; the `.3e` line shows the normalized form. Python integers are exact at any size, so the last two lines agree digit for digit with the lesson's transcript. A FLOP count is not a time: the lesson stresses that the unit matters.

# %% [markdown]
# ## 7. Slope: a secant, then a smaller and smaller step (phrasebook entries 16 and 17)
#
# The **slope** between two points is rise over run, $\Delta y / \Delta x$ ("delta y over delta x"). For a curve, the slope *at* a point is what $\frac{f(x + h) - f(x)}{h}$ approaches as the step `h` shrinks. The script's `slope` entry uses $f(x) = x^2$ at $x = 3$ with $h = 0.0001$.
#
# **Say it aloud:** "f of x plus h, minus f of x, all over h."
#
# **Predict first:** for $f(x) = x^2$ at $x = 3$ and $h = 1$, the estimate is $(16 - 9)/1$. What will it be near when `h` is tiny?

# %%
def f(x):
    return x ** 2                       # <- edit me: try x ** 3 or math.exp(x)


x0 = 3.0                                # <- edit me
steps = [1.0, 0.5, 0.1, 0.01, 0.0001]   # <- edit me

print(f"{'h':>8} {'(f(x0+h) - f(x0)) / h':>24}")
estimates = [(f(x0 + h) - f(x0)) / h for h in steps]
for h, estimate in zip(steps, estimates):
    print(f"{h:>8} {estimate:>24.6f}")
print("the script's entry:", answers["slope"])

xs = np.linspace(x0 - 1.5, x0 + 1.5, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, [f(x) for x in xs], color="black", label="f(x)")
for h, estimate in list(zip(steps, estimates))[:3]:
    ax.plot(xs, [f(x0) + estimate * (x - x0) for x in xs], "--", label=f"h = {h:g}: slope {estimate:.2f}")
    ax.plot([x0 + h], [f(x0 + h)], "o", color="gray")
ax.plot([x0], [f(x0)], "o", color="red", label=f"the point x0 = {x0:g}")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Secant lines through x0 and x0 + h, for shrinking h")
ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** As `h` shrinks the estimates settle toward one number, and the dashed lines swing toward the line that just touches the curve at the red point. The last row of the table is the `local=` value of the script's `slope` entry. The `gradient` entry of the script is this idea applied once per input of a function with several inputs.

# %% [markdown]
# ## 8. The experiment's warm-up: equal steps of the exponent give equal factors
#
# The lesson runs `math_check.py --powers`. The cell calls the script's own `main()` with that option, then plots the same powers on an ordinary axis and on a logarithmic one.
#
# **Say it aloud:** `2**n` is "two to the n" or "two to the power n".
#
# **Predict first:** when `n` goes up by 5, by what factor does `2**n` go up? Does the *difference* between neighbouring rows stay the same?

# %%
sys.argv, saved = ["math_check.py", "--powers"], sys.argv
try:
    mc.main()
finally:
    sys.argv = saved

exponents = list(range(0, 31, 5))       # <- edit me
powers = [2 ** n for n in exponents]
print("\ndifferences between neighbouring rows:", [powers[i + 1] - powers[i] for i in range(len(powers) - 1)])
print("ratios between neighbouring rows     :", [powers[i + 1] // powers[i] for i in range(len(powers) - 1)])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
left.plot(exponents, powers, "o-"); left.set_title("2**n on an ordinary (linear) axis")
right.semilogy(exponents, powers, "o-"); right.set_title("the same points on a logarithmic axis")
for ax in (left, right):
    ax.set_xlabel("n"); ax.set_ylabel("2**n"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The ratio column is constant while the differences explode. On the linear axis every point but the last hugs the bottom; on the logarithmic axis equal *factors* become equal *distances*, so the points fall on a straight line. That is why learning rates, dataset sizes and compute budgets are plotted on log axes.

# %% [markdown]
# ## 9. The lesson's experiment: how fast does noise shrink when you average more numbers?
#
# The lesson's code (it is given inline in the lesson, not in a script) draws `n` numbers from a standard normal distribution (mean 0, standard deviation 1), takes their mean, repeats that for 20 **seeds**, and reports the standard deviation of the 20 means. It does this for `n = 100` and `n = 10,000`, for two batches of seeds, and prints the **shrink factor**: the standard deviation at the small `n` divided by the one at the large `n`.
#
# **Say it aloud:** `np.random.default_rng(s).normal(0.0, 1.0, n).mean()` is "make a random generator seeded with s, draw n normal numbers with mean zero and standard deviation one, and take their mean".
#
# **Predict first:** `n` grows by a factor of 100. Is the shrink factor about 100, about 10, or about 1?

# %%
sizes = (100, 10_000)                                   # <- edit me
batches = (("A", range(0, 20)), ("B", range(20, 40)))   # <- edit me: more seeds per batch gives steadier estimates

shrink = {}
for batch, seeds in batches:
    sd = {}
    for n in sizes:
        means = [np.random.default_rng(s).normal(0.0, 1.0, n).mean() for s in seeds]
        sd[n] = np.std(means)
        print(f"batch={batch} n={n:>6} seeds={len(seeds)} sd_of_means={sd[n]:.5f}")
    shrink[batch] = sd[sizes[0]] / sd[sizes[-1]]
    print(f"batch={batch} shrink_factor={shrink[batch]:.2f}")
print(f"\nn grew by a factor of {sizes[-1] // sizes[0]}; its square root is {math.sqrt(sizes[-1] / sizes[0]):g}")
print(f"the rule 1/sqrt(n) predicts sd {1 / math.sqrt(sizes[0]):g} at n={sizes[0]} and {1 / math.sqrt(sizes[-1]):g} at n={sizes[-1]}")

# %% [markdown]
# **What to notice.** With the stored settings these six lines are the lesson's reference output, digit for digit (the seeds make the draws reproducible). Both shrink factors are near the **square root** of the factor by which `n` grew, not near that factor itself: one hundred times more data makes the average only about ten times steadier. The two batches disagree with each other because a standard deviation estimated from 20 values is itself noisy.
#
# The plot repeats the measurement at more sizes and with more seeds, against the rule $1/\sqrt{n}$.

# %%
many_sizes = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000]   # <- edit me
seed_counts = [20, 200]                                         # <- edit me

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for count, marker in zip(seed_counts, ("o", "s")):
    spread = [np.std([np.random.default_rng(s).normal(0.0, 1.0, n).mean() for s in range(count)]) for n in many_sizes]
    ax.loglog(many_sizes, spread, marker, label=f"measured, {count} seeds")
    worst = max(abs(s * math.sqrt(n) - 1) for s, n in zip(spread, many_sizes))
    print(f"{count:>4} seeds: largest relative distance from 1/sqrt(n) over the {len(many_sizes)} sizes = {100 * worst:.0f}%")
ax.loglog(many_sizes, [1 / math.sqrt(n) for n in many_sizes], "-", color="gray", label="the rule 1 / sqrt(n)")
ax.set_xlabel("n (how many numbers are averaged)"); ax.set_ylabel("standard deviation of the mean across seeds")
ax.set_title("Averaging n numbers: the noise falls like 1 / sqrt(n)")
ax.legend(); ax.grid(alpha=0.3, which="both")
plt.show()

# %% [markdown]
# **What to notice.** On log-log axes the rule is a straight line that drops one decade for every two decades of `n` (a slope of minus one half: square root is the power ½, and a power becomes a slope on log-log axes, which connects this to the doubling table). The points measured with more seeds sit closer to the line: more seeds give a better estimate of the *same* spread; they do not make the spread smaller. As the lesson says, this assumes independent draws; it is not a statement about every average in machine learning.

# %% [markdown]
# ## Try it
#
# Four exercises. Predict on paper, then run the answer cell.
#
# ### Try it 1: softmax of equal scores, and of one dominant score
# Predict `softmax([5, 5, 5, 5])` and, roughly, `softmax([0, 0, 10])`. Then predict what `mc.softmax([])` does.

# %%
for trial in ([5, 5, 5, 5], [0, 0, 10]):            # <- edit me
    print(f"softmax({trial}) = {[round(w, 6) for w in mc.softmax(trial)]}")
try:
    mc.softmax([])
except ValueError as error:
    print("softmax([]) is refused: ValueError:", error)

# %% [markdown]
# **Worked answer.** Equal scores give equal weights, one over the count, whatever the common score is (shift invariance again). One score far above the rest takes almost all the weight: each of the others is smaller by the factor `exp(10)`. An empty list has nothing to share one unit among, so the lesson's function refuses it.
#
# ### Try it 2: a dot product that is zero
# Find a vector `b` whose dot product with `a = [1, 2, 3]` is zero, with no zero entries in `b`. Predict the three products first.

# %%
a = [1, 2, 3]
b = [1, 1, -1]                          # <- edit me
print("products:", [x * y for x, y in zip(a, b)], " dot:", mc.dot(a, b))
print("lengths:", round(math.sqrt(mc.dot(a, a)), 4), "and", round(math.sqrt(mc.dot(b, b)), 4), "(neither vector is zero)")

# %% [markdown]
# **Worked answer.** The products `1`, `2`, `-3` cancel. Two non-zero vectors with dot product zero are called **orthogonal** (at right angles). A zero score in attention would mean "this query and this key have nothing in common", not that either is empty.
#
# ### Try it 3: shapes
# `P` is 3 × 2 and `Q` is 2 × 4. Predict the shape of `PQ` and how many dot products it takes. Does `QP` exist?

# %%
P = [[1, 2], [3, 4], [5, 6]]            # <- edit me: 3 x 2
Q = [[1, 0, 1, 0], [0, 1, 0, 1]]        # <- edit me: 2 x 4
PQ = mc.matmul(P, Q)
print(f"PQ is {len(PQ)} x {len(PQ[0])}: {PQ}")
print("dot products needed:", len(PQ) * len(PQ[0]), "each of", len(P[0]), "terms")
try:
    mc.matmul(Q, P)
except ValueError as error:
    print(f"QP, ({len(Q)} x {len(Q[0])})({len(P)} x {len(P[0])}), is refused: ValueError: {error}")

# %% [markdown]
# **Worked answer.** The outer sizes give the result's shape; one dot product per output slot. `QP` needs the columns of `Q` to equal the rows of `P`, and they do not.
#
# ### Try it 4: what does a tenfold noise reduction cost?
# The lesson asks: if halving the noise needs four times the data, how much data does a tenfold reduction need? Predict, then check by measurement with the numbers below.

# %%
n_small = 50                            # <- edit me
reduction = 10                          # <- edit me: how many times smaller the noise should be
n_large = n_small * reduction ** 2      # the square-root rule's answer
seeds = range(200)                      # <- edit me

sd_small = np.std([np.random.default_rng(s).normal(0.0, 1.0, n_small).mean() for s in seeds])
sd_large = np.std([np.random.default_rng(s).normal(0.0, 1.0, n_large).mean() for s in seeds])
print(f"rule: {reduction} times less noise needs {reduction}**2 = {reduction ** 2} times the data: n = {n_small} -> {n_large}")
print(f"measured over {len(seeds)} seeds: sd {sd_small:.5f} -> {sd_large:.5f}, a factor of {sd_small / sd_large:.2f}")

# %% [markdown]
# **Worked answer.** Noise falls like $1/\sqrt{n}$, so to divide the noise by `r` you multiply the data by `r²`. The measured factor is close to the requested reduction, not exactly equal, because the two standard deviations are themselves estimates.
