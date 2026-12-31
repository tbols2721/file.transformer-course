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
# # Notebook 0m-1E: Reading math notation, one symbol at a time
#
# Companion to [Math Foundations 1E: Reading math notation, step by step](../tutorial/00_math_foundations_1e_reading_math_notation.md).
# The lesson's code is `code/math/notation_steps.py`. It defines each piece of notation twice where that makes sense: once as a plain Python loop that follows the symbols one at a time (`entry`, `sigma`, `sigma_terms`, `pi_product`, `double_sum_rows_first`, `max_loop`, `argmax_loop`, `norm2`, `softmax_loop`, `attention_loop`, `ffn_loop`, `positional_encoding_loop`, `lrate`, `smoothed_ce_loop`) and once as the NumPy call a practitioner writes (`softmax_np`, `attention_np`, `ffn_np`, `positional_encoding_np`, `lrate_np`, `smoothed_ce_np`). This notebook imports that file (nothing is copied) and calls those functions with numbers you can change.
#
# **What you can tinker with**
# - the list and the subscript of `x_i` (unit N.1), including a subscript that does not exist
# - the bounds and the term of a sum Σ and of a product Π, with every term and the running result printed (N.5, N.7)
# - the matrix and the axis of a sum over a grid, and the order of a double sum (N.6)
# - a set and a membership test, and the shape that "x ∈ ℝ³" states (N.8)
# - the list given to max and argmax, with the scan printed (N.10)
# - the vector measured by three norms (N.12)
# - the inputs of the six paper formulas: the softmax scores (N.17); `Q`, `K`, `V` of attention with a heatmap of the weights (N.18); the feed-forward network's `W` and `b` (N.19); `pos` and `i` of the positional encoding with the plotted wave (N.20); `step` and `warmup` of the learning rate with the plotted curve (N.21); the label-smoothing value (N.22)
#
# Every formula is computed **with loops first, then with NumPy**, and the two results are compared.
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The first two lines tell Python where the lesson's script lives. `import notation_steps as ns` loads the file and gives it the short name `ns`.
#
# **Say it aloud:** "import notation-steps as n s": "load the file; I will call its functions as `ns.something`."
#
# **Predict first:** the lesson reads six formulas from the paper. Name as many as you can before the cell prints them.

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math

import numpy as np
import matplotlib.pyplot as plt
import notation_steps as ns
# %matplotlib inline

np.set_printoptions(precision=4, suppress=True)
print("the six paper formulas in the script:", ", ".join(ns.FORMULAS))


def agree(loop_value, numpy_value):
    """Largest absolute difference between a loop result and a NumPy result."""
    return float(np.max(np.abs(np.asarray(loop_value, dtype=float) - np.asarray(numpy_value, dtype=float))))


# %% [markdown]
# **What to notice.** `ns.FORMULAS` is a dictionary: each name maps to a function that returns the transcript the lesson prints for that formula. `print("\n".join(ns.FORMULAS["softmax"]()))` reproduces the lesson's block. The helper `agree` defined here is used in every "loops versus NumPy" comparison below: it returns the largest gap between the two answers.

# %% [markdown]
# ## N.1 A subscript picks one entry: `x_i`
#
# `x` is a list. The small low number, the **subscript**, picks one entry. Mathematics numbers the entries from 1. Python numbers the same entries from 0. So `x_i` on paper is `x[i - 1]` in Python.
#
# **Say it aloud:** `x_i` is "x sub i". `x[i - 1]` is "x at i minus one".
#
# **Predict first:** for the list and the subscript below, which entry is `x_i`? Which Python index holds it? What happens for a subscript one past the end?

# %%
x = [5, 8, 2]                          # <- edit me: the list
i = 3                                  # <- edit me: the subscript, counted from 1 as in mathematics

n = len(x)
print(f"x = {x}   length n = {n}   valid subscripts: 1 to {n}")
for subscript in range(1, n + 1):
    print(f"  x_{subscript} = x[{subscript - 1}] = {x[subscript - 1]}")
print(f"loop form:    x_{i} = x[{i} - 1] = {x[i - 1]}")
print(f"lesson's fn:  ns.entry(x, {i}) = {ns.entry(x, i)}")
print(f"NumPy form:   np.array(x)[{i} - 1] = {np.array(x)[i - 1]}")
try:
    ns.entry(x, n + 1)
except IndexError as err:
    print(f"x_{n + 1}:", err)

# %% [markdown]
# **What to notice.** The same box has two labels: the mathematical one and the Python one, and they differ by exactly one. The lesson's `ns.entry` refuses a subscript outside `1..n` with a message. Plain Python is less strict: `x[-1]` silently returns the *last* entry, so an off-by-one mistake at the left end does not raise an error.

# %% [markdown]
# ## N.5 The sum sign Σ is a loop with a running total
#
# Under the sigma: the **index** and the **lower bound**. Above it: the **upper bound**, which is included. To the right: the **term**. The index takes every whole number from the lower bound to the upper bound; for each value compute the term and add it to a running total that starts at 0.
#
# **Say it aloud:** "the sum from i equals one to four of i squared." In code: "total gets total plus term."
#
# **Predict first:** write the terms in a row with plus signs between them (this is *unrolling* the sum), then the running total after each one.

# %%
lower, upper = 1, 4                    # <- edit me: the bounds (both included)
term = lambda i: i ** 2                # <- edit me: the term, as a function of the index

print(f"sum from i = {lower} to {upper}; number of terms: max(0, {upper} - {lower} + 1) = {max(0, upper - lower + 1)}")
total = 0                              # the running total starts at 0
print(f"  start                total = {total}")
for i in range(lower, upper + 1):      # range stops BEFORE its second argument, hence the + 1
    total = total + term(i)
    print(f"  i = {i}: term = {term(i):<6} total = {total}")

terms = [term(i) for i in range(lower, upper + 1)]
print("unrolled:", " + ".join(str(t) for t in terms) or "(no terms)", "=", total)
print(f"loop: {total}   lesson's ns.sigma: {ns.sigma(term, lower, upper)}   "
      f"Python sum(): {sum(terms)}   NumPy np.sum: {np.sum(np.array(terms))}")

# %% [markdown]
# **What to notice.** For these small integers, all four ways give the same total. For floats, Python's `sum` uses improved summation, and NumPy often uses partial pairwise summation, depending on the axis and layout. Neither must match a literal running-total loop. The `+ 1` in `range(lower, upper + 1)` is the single most common place for an off-by-one error: mathematics includes the upper bound, `range` excludes its second argument.

# %% [markdown]
# ### The lesson's own trace, for comparison
#
# `ns.sigma_lines(lower, upper)` returns the transcript the lesson prints in N.5 (always with the term i²). Printing it next to your loop shows the two agree when your term is `i ** 2`.

# %%
print("\n".join(ns.sigma_lines(lower, upper)))

# %% [markdown]
# **What to notice.** This is the same table as the cell above, produced by the lesson's script. The last line confirms that Python's `sum` and NumPy's `np.sum` give the same total as the loop.

# %% [markdown]
# ## N.7 The product sign Π: the same loop, starting at 1 and multiplying
#
# Π has the same index, bounds and term as Σ. Two things change: the running result starts at **1** (multiplying by 1 changes nothing), and the loop body multiplies.
#
# **Say it aloud:** "the product from i equals one to four of i." In code: "result gets result times term."
#
# **Predict first:** write the running result after each multiplication. Then predict the logarithm trick: is the log of the product equal to the sum of the logs of the terms?

# %%
lower, upper = 1, 4                    # <- edit me
term = lambda i: i                     # <- edit me (try lambda i: 1 / i, or lambda i: 0.5)

result = 1                             # the running result starts at 1, not 0
print(f"  start                result = {result}")
for i in range(lower, upper + 1):
    result = result * term(i)
    print(f"  i = {i}: term = {term(i):<6} result = {result}")

terms = [term(i) for i in range(lower, upper + 1)]
print("unrolled:", " * ".join(str(t) for t in terms) or "(no terms)", "=", result)
print(f"loop: {result}   lesson's ns.pi_product: {ns.pi_product(term, lower, upper)}   "
      f"math.prod: {math.prod(terms)}   np.prod: {np.prod(np.array(terms))}")
if terms and all(t > 0 for t in terms):
    log_sum = 0.0
    for t in terms:
        log_sum = log_sum + math.log(t)
    print(f"sum of the logs: {log_sum:.6f}   log of the product: {math.log(result):.6f}   "
          f"NumPy: {np.sum(np.log(np.array(terms, dtype=float))):.6f}")

# %% [markdown]
# **What to notice.** With the default term this product is a factorial. The last line is the reason machine learning works with log-probabilities: "the log of a product is the sum of the logs", so a long product of small numbers can be replaced by a sum of ordinary negative numbers.

# %% [markdown]
# ## N.5 and N.7 An empty range: the sum is 0 and the product is 1
#
# If the upper bound is below the lower bound, the index has no values. The loop body never runs, so the result is the starting value.
#
# **Say it aloud:** "an empty sum is zero; an empty product is one."
#
# **Predict first:** what do the two lines print for the bounds below?

# %%
lower, upper = 3, 2                    # <- edit me: an upper bound below the lower bound

print(f"index values: {list(range(lower, upper + 1))}")
print(f"empty sum:     ns.sigma(i -> i**2, {lower}, {upper})      = {ns.sigma(lambda i: i ** 2, lower, upper)}   sum([]) = {sum([])}   np.sum([]) = {np.sum([])}")
print(f"empty product: ns.pi_product(i -> i, {lower}, {upper})   = {ns.pi_product(lambda i: i, lower, upper)}   math.prod([]) = {math.prod([])}   np.prod([]) = {np.prod([])}")

# %% [markdown]
# **What to notice.** The empty results are not special rules to memorise. They are the starting values of the two loops, and each is the number that changes nothing under its operation (adding 0, multiplying by 1).

# %% [markdown]
# ## N.6 A sum over a grid: which subscript is summed away?
#
# A matrix entry `A_ij` has two subscripts: `i` for the row, `j` for the column. A sigma "eats" one subscript. Summing over `j` leaves one total per row. Summing over `i` leaves one total per column. NumPy calls the row subscript **axis 0** and the column subscript **axis 1**, and you pass the axis of the subscript that is *summed away*.
#
# **Say it aloud:** `np.sum(A, axis=1)` is "sum A along axis one: the column index is summed away, one total per row."
#
# **Predict first:** for the matrix and the axis below, how many numbers come out, and what are they?

# %%
A = [[1, 2, 3],
     [4, 5, 6]]                        # <- edit me: a list of equal-length rows
axis = 1                               # <- edit me: 0 or 1, the subscript that is summed away

rows, cols = ns.shape_of(A)
print(f"A has shape ({rows}, {cols})")
if axis == 1:
    loop_totals = []
    for i in range(rows):              # i stays free: one result per row
        total = 0
        for j in range(cols):          # j is summed away
            total = total + A[i][j]
        loop_totals.append(total)
        print(f"  row {i + 1}: " + " + ".join(str(v) for v in A[i]) + f" = {total}")
else:
    loop_totals = []
    for j in range(cols):              # j stays free: one result per column
        total = 0
        for i in range(rows):          # i is summed away
            total = total + A[i][j]
        loop_totals.append(total)
        print(f"  column {j + 1}: " + " + ".join(str(A[i][j]) for i in range(rows)) + f" = {total}")
numpy_totals = np.sum(np.array(A), axis=axis)
print(f"loop:  {loop_totals}")
print(f"NumPy: np.sum(A, axis={axis}) = {numpy_totals}   shape {numpy_totals.shape}")
print(f"largest difference, loop versus NumPy: {agree(loop_totals, numpy_totals)}")

# %% [markdown]
# **What to notice.** The axis you name *disappears* from the shape. A `(2, 3)` matrix summed along axis 1 has shape `(2,)`; summed along axis 0 it has shape `(3,)`. Flip `axis` and re-run to see the other one.

# %% [markdown]
# ## N.6 The double sum, in both orders
#
# Two sigmas eat both subscripts and leave one number. Work from the inside out. With fixed bounds the order does not matter, because the same numbers are added either way.
#
# **Say it aloud:** "the sum over i, the sum over j, of A sub i j", or "the double sum over i and j".
#
# **Predict first:** the row totals, then their sum; the column totals, then their sum. Are the two grand totals equal?

# %%
A = [[1, 2, 3],
     [4, 5, 6]]                        # <- edit me

row_totals = [sum(row) for row in A]
col_totals = [sum(A[i][j] for i in range(len(A))) for j in range(len(A[0]))]
print(f"rows first:    row totals {row_totals} -> {' + '.join(map(str, row_totals))} = {ns.double_sum_rows_first(A)}")
print(f"columns first: column totals {col_totals} -> {' + '.join(map(str, col_totals))} = {ns.double_sum_columns_first(A)}")
print(f"NumPy, no axis: np.sum(A) = {np.sum(np.array(A))}")
print("the two orders agree:", ns.double_sum_rows_first(A) == ns.double_sum_columns_first(A))

# %% [markdown]
# **What to notice.** `np.sum(A)` with no `axis` sums over every subscript and returns one number, the double sum. The two loop orders visit the same entries in a different order. These small integer entries give the same total; floating-point totals can differ because the addition order affects rounding.

# %% [markdown]
# ## N.8 Sets and "is in": `∈`
#
# A **set** is a collection of distinct things with no order. `2 ∈ S` says "2 is an element of S". The same sign states a shape: `x ∈ ℝ³` says "x is a list of three real numbers", which in code is an array of shape `(3,)`.
#
# **Say it aloud:** `2 ∈ S` is "two is in S". `x ∈ ℝ³` is "x is in R three". `W ∈ ℝ^(2×3)` is "W is in R two by three".
#
# **Predict first:** is the candidate below in the set? Is the smaller set a subset? How many numbers does a matrix in ℝ^(m×n) hold?

# %%
S = {1, 2, 3}                          # <- edit me: a set
candidate = 5                          # <- edit me: the thing to test
smaller = {1, 2}                       # <- edit me: a set to test as a subset
m, n_cols = 2, 3                       # <- edit me: the shape in "W is in R m by n"

found = False                          # the loop that `in` stands for
for element in S:
    if element == candidate:
        found = True
print(f"loop:   is {candidate} in {S}?  {found}")
print(f"Python: {candidate} in S  ->  {candidate in S}")
print(f"NumPy:  np.isin({candidate}, list(S))  ->  {bool(np.isin(candidate, list(S)))}")
print(f"subset: {smaller} <= {S}  ->  {smaller <= S}")
print(f"order and repeats do not matter: {{3, 1, 2, 2}} == {{1, 2, 3}}  ->  {({3, 1, 2, 2}) == ({1, 2, 3})}")
W = np.zeros((m, n_cols))
print(f"W in R^({m} x {n_cols}):  W.shape = {W.shape}   it holds {m} * {n_cols} = {W.size} numbers")

# %% [markdown]
# **What to notice.** `in` is the keyboard spelling of `∈`. When a paper writes "`W ∈ ℝ^(m×n)`" it is stating a shape, and the first thing to do is translate it: `m` rows, `n` columns, `m * n` numbers.

# %% [markdown]
# ## N.10 max and argmax: "how large?" versus "where?"
#
# **max** returns a value from the list. **argmax** returns the *position* of that value. The loop scans the list once and remembers the best value so far and where it was.
#
# **Say it aloud:** "the max over i of x sub i"; "the arg max over i of x sub i".
#
# **Predict first:** trace the scan on paper. Then say the position twice: counting from 1 (mathematics) and counting from 0 (Python).

# %%
x = [3, 9, 4]                          # <- edit me (try a tie: [7, 2, 7])

best_value, best_index = x[0], 0
print(f"  start: best value {best_value} at Python index {best_index}")
for index in range(1, len(x)):
    if x[index] > best_value:          # strictly greater: a tie keeps the first position
        best_value, best_index = x[index], index
        print(f"  index {index}: {x[index]} is larger -> best value {best_value} at index {best_index}")
    else:
        print(f"  index {index}: {x[index]} is not larger -> no change")
print(f"loop:      max = {best_value}   argmax = {best_index} (from 0) = {best_index + 1} (from 1)")
print(f"lesson:    ns.max_loop = {ns.max_loop(x)}   ns.argmax_loop = {ns.argmax_loop(x)}")
print(f"NumPy:     np.max = {np.max(x)}   np.argmax = {np.argmax(x)}")
print(f"the link:  x[argmax] = x[{best_index}] = {x[best_index]} = max")

# %% [markdown]
# **What to notice.** The entry *at* the argmax *is* the max. A model that picks its next token takes the argmax of its scores, because it needs to know *which* token, not how large the score was. On a tie, the loop (strict `>`) and `np.argmax` both keep the first position.

# %% [markdown]
# ## N.12 Three norms: one number for the size of a list
#
# Double bars mean **norm**. The subscript names the recipe. The 2-norm squares each entry, adds, and takes the square root. The 1-norm adds the absolute values. The max norm (written with the subscript ∞) takes the largest absolute value.
#
# **Say it aloud:** "the two-norm of x", "the one-norm of x", "the max norm of x".
#
# **Predict first:** compute all three on paper for the vector below. Which is largest?

# %%
x = [3, -4]                            # <- edit me

squares = [value * value for value in x]
absolutes = [abs(value) for value in x]
print(f"x = {x}")
print(f"2-norm:   squares {squares} -> sum {sum(squares)} -> square root {math.sqrt(sum(squares)):.4f}")
print(f"1-norm:   absolute values {absolutes} -> sum {sum(absolutes)}")
print(f"max norm: absolute values {absolutes} -> largest {max(absolutes)}")
print(f"lesson:   ns.norm2 = {ns.norm2(x):.4f}   ns.norm1 = {ns.norm1(x):.4f}")
v = np.array(x, dtype=float)
print(f"NumPy:    np.linalg.norm(v) = {np.linalg.norm(v):.4f}   ord=1: {np.linalg.norm(v, ord=1):.4f}   ord=np.inf: {np.linalg.norm(v, ord=np.inf):.4f}")
print(f"largest difference, loop versus NumPy: "
      f"{agree([ns.norm2(x), ns.norm1(x), max(absolutes)], [np.linalg.norm(v), np.linalg.norm(v, 1), np.linalg.norm(v, np.inf)])}")

# %% [markdown]
# **What to notice.** The three norms are ordered: max norm ≤ 2-norm ≤ 1-norm, for every vector. `np.linalg.norm` with no `ord` is the 2-norm, matching the convention that double bars with no subscript mean the 2-norm.

# %% [markdown]
# ## N.17 Formula 1 of 6: softmax
#
# `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)`. In words: raise e to each score (this makes every number positive), add those up, and divide each one by the total (this makes them sum to 1). The input `z` is a list of scores; the output is a list of probabilities of the same length.
#
# **Say it aloud:** "softmax of z, sub i, equals e to the z sub i, over the sum over j of e to the z sub j."
#
# Direct exponentials can overflow for large scores. Subtract the largest score before exponentiating. The common factor cancels from the softmax fraction, so this leaves the mathematical probabilities unchanged. Decimals below are rounded for display; calculations retain full precision.
#
# **Predict first:** which output is largest? Do the outputs sum to 1? If you add 10 to every score, do the outputs change?

# %%
z = [2.0, 1.0, 0.0]                    # <- edit me: the scores (the lesson's tiny case)

largest = max(z)
exps = []
for score in z:                        # step 1: e to each shifted score
    exps.append(math.exp(score - largest))
    print(f"  exp({score:g} - {largest:g}) ≈ {exps[-1]:.4f}")
total = 0.0
for e in exps:                         # step 2: the sum in the denominator
    total = total + e
print(f"  sum of the shifted exps ≈ {total:.4f}")
by_hand = [e / total for e in exps]    # step 3: divide each by the total
for i, (e, p) in enumerate(zip(exps, by_hand), start=1):
    print(f"  softmax(z)_{i} ≈ {e:.4f} / {total:.4f} ≈ {p:.4f}")

loop = ns.softmax_loop(z)
fast = ns.softmax_np(np.array(z))
print(f"loops: {np.array(loop)}   sum = {sum(loop):.4f}")
print(f"NumPy: {fast}   sum = {fast.sum():.4f}")
print(f"largest difference, loop versus NumPy: {agree(loop, fast):.1e}")
shifted = ns.softmax_np(np.array(z) + 10.0)
print(f"scores + 10: {shifted}   changed by at most {agree(fast, shifted):.1e}")

# %% [markdown]
# **What to notice.** Mathematically the outputs are positive and sum to 1. A very small probability can round to zero in floating point, even after shifting; N.22 computes log-probabilities directly. Adding the same number to every score leaves the output unchanged: softmax looks only at the *differences* between scores.

# %% [markdown]
# ## N.18 Formula 2 of 6: scaled dot-product attention
#
# `Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V`. Read it from the inside out, in four steps: (1) `Q Kᵀ` gives one score for every (query, key) pair: the dot product of that query row with that key row; (2) divide every score by `sqrt(d_k)`, where `d_k` is the number of entries in one query; (3) softmax each row, so each query's scores become weights that sum to 1; (4) multiply by `V`: each output row is a weighted mix of the rows of `V`.
#
# **Say it aloud:** "attention of Q, K and V equals the softmax of Q K-transpose over the square root of d sub k, times V."
#
# **Predict first:** write the shape of each of the four intermediate results. For the first query, which key gets the largest weight?

# %%
Q = [[1.0, 0.0, 1.0, 0.0],
     [0.0, 2.0, 0.0, 2.0]]             # <- edit me: one query per row, shape (n_q, d_k)
K = [[1.0, 0.0, 1.0, 0.0],
     [0.0, 1.0, 0.0, 1.0],
     [1.0, 1.0, 1.0, 1.0]]             # <- edit me: one key per row, shape (n_k, d_k)
V = [[1.0, 0.0],
     [0.0, 1.0],
     [2.0, 2.0]]                       # <- edit me: one value per key, shape (n_k, d_v)

d_k = len(Q[0])
raw = ns.matmul(Q, ns.transpose(K))                                  # step 1, three loops inside ns.matmul
scaled = [[s / math.sqrt(d_k) for s in row] for row in raw]          # step 2
weights = [ns.softmax_loop(row) for row in scaled]                   # step 3
print(f"shapes: Q {ns.shape_of(Q)}  K {ns.shape_of(K)}  K^T {ns.shape_of(ns.transpose(K))}  V {ns.shape_of(V)}")
print(f"step 1  Q K^T, shape {ns.shape_of(raw)}:\n{np.array(raw)}")
print(f"step 2  divided by sqrt({d_k}) = {math.sqrt(d_k):g}:\n{np.array(scaled)}")
print(f"step 3  softmax of each row; row sums {[round(sum(row), 4) for row in weights]}:\n{np.array(weights)}")
loop = ns.attention_loop(Q, K, V)                                    # steps 1-4 with plain loops
fast = ns.attention_np(np.array(Q), np.array(K), np.array(V))        # the one-line NumPy version
print(f"step 4  times V, shape {ns.shape_of(loop)}:")
print(f"loops:\n{np.array(loop)}")
print(f"NumPy:  softmax(Q @ K.T / sqrt(d_k)) @ V\n{fast}")
print(f"largest difference, loop versus NumPy: {agree(loop, fast):.1e}")

# %% [markdown]
# **What to notice.** The shapes chain: `(n_q, d_k)` times `(d_k, n_k)` gives `(n_q, n_k)`, one score per query-key pair; times `(n_k, d_v)` gives `(n_q, d_v)`, one output row per query. The loop version and the one-line NumPy version agree to rounding error.

# %% [markdown]
# ### The attention weights as a heatmap
#
# The matrix from step 3 is the part of attention people draw. Row = a query (who is asking). Column = a key (who is being looked at). Each row sums to 1.
#
# **Predict first:** which cell of each row is darkest?

# %%
W_att = np.array(weights)
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.imshow(W_att, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(W_att.shape[1])); ax.set_xticklabels([f"key {j + 1}" for j in range(W_att.shape[1])])
ax.set_yticks(range(W_att.shape[0])); ax.set_yticklabels([f"query {i + 1}" for i in range(W_att.shape[0])])
for i in range(W_att.shape[0]):
    for j in range(W_att.shape[1]):
        ax.text(j, i, f"{W_att[i, j]:.3f}", ha="center", va="center",
                color="white" if W_att[i, j] > 0.5 else "black")
ax.set_title("softmax(Q K^T / sqrt(d_k)): each row sums to 1", fontsize=10)
plt.tight_layout(); plt.show()
for i, row in enumerate(W_att, start=1):
    print(f"query {i} looks most at key {int(np.argmax(row)) + 1} (weight {row.max():.4f})")

# %% [markdown]
# **What to notice.** A query gives the most weight to the key whose dot product with it is largest. Two keys with the same dot product get the same weight (a tie), and `np.argmax` then reports the first of them. Change one row of `K` in the cell above (for example make key 2 equal to the first query) and re-run both cells: the dark cell moves.

# %% [markdown]
# ## N.19 Formula 3 of 6: the feed-forward network
#
# `FFN(x) = max(0, x W₁ + b₁) W₂ + b₂`. Three steps: (1) `x W₁ + b₁` is a row vector times a matrix, plus a bias: one number per hidden unit; (2) `max(0, ·)` replaces every negative number by 0 (this is the ReLU); (3) times `W₂`, plus `b₂`.
#
# **Say it aloud:** "F F N of x equals the max of zero and x W one plus b one, times W two, plus b two."
#
# **Predict first:** compute the hidden values before the `max`. Which of them does the `max(0, ·)` set to zero?

# %%
x = [1.0, -2.0]                        # <- edit me: one row vector, d_model entries
W1 = [[1.0, 0.0, -1.0],
      [0.0, 1.0, 1.0]]                 # <- edit me: shape (d_model, d_ff)
b1 = [0.0, 3.0, 1.0]                   # <- edit me: d_ff entries
W2 = [[2.0, 0.0],
      [1.0, 1.0],
      [5.0, 5.0]]                      # <- edit me: shape (d_ff, d_out)
b2 = [0.5, -1.0]                       # <- edit me: d_out entries

d_model, d_ff = ns.shape_of(W1)
hidden = []
for j in range(d_ff):                  # one hidden unit at a time
    total = b1[j]
    pieces = []
    for i in range(d_model):
        total = total + x[i] * W1[i][j]
        pieces.append(f"{x[i]:g}*{W1[i][j]:g}")
    hidden.append(max(0.0, total))
    print(f"  hidden {j + 1}: {' + '.join(pieces)} + {b1[j]:g} = {total:g}   max(0, {total:g}) = {hidden[-1]:g}")
out = []
for c in range(len(b2)):               # one output at a time
    total = b2[c]
    pieces = []
    for j in range(d_ff):
        total = total + hidden[j] * W2[j][c]
        pieces.append(f"{hidden[j]:g}*{W2[j][c]:g}")
    out.append(total)
    print(f"  output {c + 1}: {' + '.join(pieces)} + {b2[c]:g} = {total:g}")

loop = ns.ffn_loop(x, W1, b1, W2, b2)
fast = ns.ffn_np(np.array(x), np.array(W1), np.array(b1), np.array(W2), np.array(b2))
print(f"this cell: {out}")
print(f"loops:     {loop}   (ns.ffn_loop)")
print(f"NumPy:     {fast}   np.maximum(0, x @ W1 + b1) @ W2 + b2")
print(f"largest difference, loop versus NumPy: {agree(loop, fast):.1e}")

# %% [markdown]
# **What to notice.** A hidden unit that the `max` sets to 0 contributes nothing to any output, whatever its row of `W₂` holds. Raise or lower one entry of `b1` so that a different hidden unit is switched off, and watch which output changes.

# %% [markdown]
# ## N.20 Formula 4 of 6: the positional encoding
#
# `PE(pos, 2i) = sin(pos / 10000^(2i/d_model))` and `PE(pos, 2i+1) = cos(the same angle)`. `pos` is the position of a token, counted from 0. `i` is a *pair number*: pair `i` fills column `2i` with a sine and column `2i + 1` with a cosine. The larger `i` is, the larger the divisor, so the slower the wave. This implementation requires a positive even width. Row 0 contains `d_model / 2` copies of `(0, 1)`.
#
# **Say it aloud:** "P E at pos, two i, equals the sine of pos over ten thousand to the two i over d-model."
#
# **Predict first:** for the `pos` and `i` below, is the angle large or small? Which pair gives the fastest wave: `i = 0` or the largest `i`?

# %%
pos = 3                                # <- edit me: the position, 0 or more
i = 1                                  # <- edit me: the pair number, 0 to d_model/2 - 1
d_model = 8                            # <- edit me: the model width (positive and even)
n_pos = 60                             # <- edit me: how many positions to tabulate and plot

divisor = 10000 ** (2 * i / d_model)
angle = pos / divisor
print(f"pair i = {i} fills columns {2 * i} (sine) and {2 * i + 1} (cosine)")
print(f"divisor: 10000 ** (2*{i}/{d_model}) ≈ 10000 ** {2 * i / d_model:g} ≈ {divisor:.4f}")
print(f"angle:   {pos} / {divisor:.4f} ≈ {angle:.4f} radians")
print(f"by hand: PE({pos}, {2 * i}) ≈ {math.sin(angle):.4f}    PE({pos}, {2 * i + 1}) ≈ {math.cos(angle):.4f}")

loop = ns.positional_encoding_loop(n_pos, d_model)
fast = ns.positional_encoding_np(n_pos, d_model)
print(f"loops:   table[{pos}][{2 * i}] = {loop[pos][2 * i]:.4f}    table[{pos}][{2 * i + 1}] = {loop[pos][2 * i + 1]:.4f}")
print(f"NumPy:   table[{pos}, {2 * i}] = {fast[pos, 2 * i]:.4f}    table[{pos}, {2 * i + 1}] = {fast[pos, 2 * i + 1]:.4f}")
print(f"table shape {fast.shape}; largest difference, loop versus NumPy: {agree(loop, fast):.1e}")

# %% [markdown]
# **What to notice.** Your hand computation, the loop table and the NumPy table give the same two numbers. The table has one row per position and one column per dimension: shape `(n_pos, d_model)`.

# %% [markdown]
# ### The wave, plotted
#
# Left: the sine column of each pair as a function of position. Right: the whole table as a picture. The dot marks your `(pos, 2i)`.
#
# **Predict first:** which curve on the left wiggles fastest? How many positions does pair 0 need for one full cycle? (One cycle is 2π radians.)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for pair in range(d_model // 2):
    ax[0].plot(fast[:, 2 * pair], lw=2.2 if pair == i else 1, label=f"i = {pair} (column {2 * pair})")
ax[0].plot([pos], [fast[pos, 2 * i]], "ko")
ax[0].set(xlabel="pos", ylabel="PE(pos, 2i)", title="the sine column of each pair")
ax[0].legend(fontsize=7, loc="lower right")
im = ax[1].imshow(fast.T, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
ax[1].plot([pos], [2 * i], "ko")
ax[1].set(xlabel="pos", ylabel="column (dimension)", title="the whole table PE[pos, column]")
plt.colorbar(im, ax=ax[1], fraction=0.04)
plt.tight_layout(); plt.show()
for pair in range(d_model // 2):
    print(f"pair i = {pair}: one full cycle every 2*pi*10000**({2 * pair}/{d_model}) ≈ {2 * math.pi * 10000 ** (2 * pair / d_model):.1f} positions")

# %% [markdown]
# **What to notice.** Pair 0 completes a cycle in a handful of positions; the last pair barely moves over the whole plot. Each position therefore gets a different pattern across the columns, which is how the model can tell positions apart.

# %% [markdown]
# ## N.21 Formula 5 of 6: the learning rate
#
# `lrate = d_model^(-0.5) · min(step^(-0.5), step · warmup^(-1.5))`. `min(a, b)` is the smaller of two numbers. The second argument grows in a straight line with the step; the first shrinks. Early in training the straight line is the smaller one (the **warm-up**); later the shrinking curve is. They are equal exactly at `step = warmup`.
#
# **Say it aloud:** "l-rate equals d-model to the minus one half, times the min of step-num to the minus one half and step-num times warmup-steps to the minus one point five."
#
# **Predict first:** for the step below, which of the two arguments of `min` is smaller? At which step is the learning rate largest?

# %%
step = 1000                            # <- edit me: the training step, 1 or more
warmup = 4000                          # <- edit me: warmup_steps (4000 in the paper)
d_model = 512                          # <- edit me: the model width (512 in the paper)
last_step = 20000                      # <- edit me: how far the plot runs

a = step ** -0.5
b = step * warmup ** -1.5
print(f"d_model ** -0.5       = 1 / sqrt({d_model}) = {d_model ** -0.5:.6f}")
print(f"step ** -0.5          = {a:.6e}   (shrinks as the step grows)")
print(f"step * warmup ** -1.5 = {b:.6e}   (grows in a straight line)")
print(f"min picks the {'second (still warming up)' if b < a else 'first (decaying)'}: {min(a, b):.6e}")
print(f"by hand: lrate = {d_model ** -0.5 * min(a, b):.6e}")
print(f"lesson:  ns.lrate({step}, {d_model}, {warmup}) = {ns.lrate(step, d_model, warmup):.6e}")

steps = np.arange(1, last_step + 1)
loop = [ns.lrate(int(s), d_model, warmup) for s in steps]            # one step at a time
fast = ns.lrate_np(steps, d_model, warmup)                           # the whole array at once
peak = int(steps[np.argmax(fast)])
print(f"loops versus NumPy over {len(steps)} steps: largest difference {agree(loop, fast):.1e}")
print(f"largest learning rate: {fast.max():.6e} at step {peak}   (warmup = {warmup})")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(steps, fast, label="lrate")
ax.plot(steps, d_model ** -0.5 * steps * warmup ** -1.5, ":", label="d_model^-0.5 * step * warmup^-1.5")
ax.plot(steps, d_model ** -0.5 * steps ** -0.5, "--", label="d_model^-0.5 * step^-0.5")
ax.axvline(warmup, color="gray", lw=0.8)
if step <= last_step:
    ax.plot([step], [ns.lrate(step, d_model, warmup)], "ko", label=f"your step {step}")
ax.set(xlabel="step", ylabel="learning rate", ylim=(0, 1.6 * fast.max()), title="rise in a straight line, then decay")
ax.legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The solid curve is always the *lower* of the two dashed ones: that is what `min` does. The peak sits at `step = warmup` (argmax of the curve, printed above). A larger `warmup` moves the peak right and makes it lower.

# %% [markdown]
# ## N.22 Formula 6 of 6: label-smoothed cross-entropy
#
# `L = − Σ_i ỹ_i · ln(p_i)`. `p` is the softmax of the model's scores. `ỹ` ("y tilde") is the **smoothed target**: instead of 1 on the correct class and 0 elsewhere, it puts `1 − ε` on the correct class and shares `ε` equally among the others. `ε` (epsilon) is the smoothing value.
#
# **Say it aloud:** "L equals minus the sum over i of y-tilde sub i times the natural log of p sub i."
#
# **Predict first:** with `ε = 0` only one term of the sum is not zero. Which one? Does raising `ε` raise or lower the loss here?

# %%
eps = 0.1                              # <- edit me: the smoothing value (0.1 in the paper; try 0.0)
logits = [0.0, 0.0, math.log(6.0), math.log(2.0)]   # <- edit me: the scores (the lesson's tiny case)
correct = 2                            # <- edit me: the correct class, counted from 0 as in the code

p = ns.softmax_loop(logits)
shifted = [z - max(logits) for z in logits]
log_bottom = math.log(sum(math.exp(s) for s in shifted))
log_p = [s - log_bottom for s in shifted]  # avoids log(0) if a probability underflows
target = ns.smoothed_target(len(logits), correct, eps)
print(f"p  = softmax(logits) = {np.array(p)}")
print(f"y~ = {np.array(target)}   (sum {sum(target):.4f})")
total = 0.0
for i in range(len(logits)):           # the sum, one term at a time
    term = target[i] * log_p[i]
    total = total + term
    print(f"  i = {i + 1}: target_i * log_p_i ≈ {target[i]:.4f} * {log_p[i]:.4f} ≈ {term:.4f}")
print(f"sum ≈ {total:.4f}   L = -(sum) ≈ {-total:.4f}")
loop = ns.smoothed_ce_loop(logits, correct, eps)
fast = ns.smoothed_ce_np(np.array(logits), correct, eps)
print(f"loops: {loop:.6f}   NumPy: {fast:.6f}   difference: {abs(loop - fast):.1e}")
print(f"plain cross-entropy (eps = 0): -log_p[{correct}] ≈ {-log_p[correct]:.6f}; function ≈ {ns.smoothed_ce_loop(logits, correct, 0.0):.6f}")

# %% [markdown]
# The calculation forms log-probabilities directly as `shifted - log(sum(exp(shifted)))`; it never takes the logarithm of a stored probability that might have rounded to zero. The displayed decimals are rounded; the sum uses unrounded terms.
#
# **What to notice.** With smoothing, *every* class contributes a term, so the model is charged a little for being very sure of the classes it considers unlikely. With `eps = 0.0` the formula collapses to the plain cross-entropy: minus the log of the probability given to the correct class. Here the prediction is fixed: changing the target changes the objective, but does not change token perplexity. Token perplexity uses the exponential of the mean unsmoothed negative log-probability of observed tokens.

# %% [markdown]
# ## The lesson's experiment: do the loop and the NumPy call compute the same number?
#
# The lesson's Do block uses five seeds for the softmax, attention, FFN, learning-rate and smoothing inputs. Positional encoding always uses the same 50 positions and width 16; its zero range does not measure variation across inputs. The experiment reports the largest gap between the loop version and the NumPy version. `ns.experiment_lines(seeds)` returns that table.
#
# **Say it aloud:** "largest absolute difference": "take loop minus NumPy, drop the signs, keep the biggest."
#
# **Predict first:** will the differences be exactly zero? If not, how many zeros after the decimal point?

# %%
seeds = [0, 1, 2, 3, 4]                # <- edit me: the seeds of the random inputs

print("\n".join(ns.experiment_lines(seeds)))

# %% [markdown]
# **What to notice.** The differences are not all exactly zero, and they are tiny: the last two lines of the table give the largest one and confirm that it is below `1e-12`. The two versions implement the same mathematical formulas, but their operation order can differ. Rounding can change the last digits or cause a large difference under cancellation. Passing this tolerance on these inputs does not prove a correct formula translation; failing it does not by itself prove a reading mistake. This is why code compares floats with a tolerance (`np.allclose`, `math.isclose`) and not with `==`.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: change the lower bound
# Compute the sum of `i²` from `i = 3` to `i = 6`. How many terms? Unroll it on paper first.

# %%
lower, upper = 3, 6                    # <- edit me
rows = ns.sigma_terms(lambda i: i ** 2, lower, upper)
print(f"number of terms: max(0, {upper} - {lower} + 1) = {len(rows)}")
for i, value, running in rows:
    print(f"  i = {i}: term {value:<4} running total {running}")
print("unrolled:", " + ".join(str(value) for _, value, _ in rows), "=", ns.sigma(lambda i: i ** 2, lower, upper),
      "  NumPy:", np.sum(np.arange(lower, upper + 1) ** 2))

# %% [markdown]
# ### Try 2: a product of probabilities, and its logarithm
# Three tokens have probabilities 0.5, 0.25 and 0.1. Compute the product, then the sum of the logs, and confirm that `exp(sum of logs)` is the product. Then do the same for 200 probabilities of 0.01.

# %%
p = [0.5, 0.25, 0.1]                   # <- edit me
many, count = 0.01, 200                # <- edit me
product = ns.pi_product(lambda i: p[i - 1], 1, len(p))
log_sum = ns.sigma(lambda i: math.log(p[i - 1]), 1, len(p))
print(f"product = {product}   sum of logs = {log_sum:.6f}   exp(sum of logs) = {math.exp(log_sum):.6f}")
print(f"{count} factors of {many}: product = {math.prod([many] * count)!r}   sum of logs = {count * math.log(many):.4f}")

# %% [markdown]
# ### Try 3: sharpen and flatten a softmax
# Multiply the scores `(2, 1, 0)` by 5, then by 0.2. Predict which output distribution is closer to "all weight on one class" and which is closer to uniform.

# %%
z = np.array([2.0, 1.0, 0.0])          # <- edit me
for factor in (1.0, 5.0, 0.2):         # <- edit me
    loop = ns.softmax_loop((factor * z).tolist())
    fast = ns.softmax_np(factor * z)
    print(f"scores * {factor:<4}: {fast}   argmax = {int(np.argmax(fast))}   loop agrees: {agree(loop, fast) < 1e-12}")

# %% [markdown]
# ### Try 4: make a query attend to a different key
# Replace key 2 by a copy of query 1, scaled by 3. Predict which key query 1 now attends to most, and whether query 2's weights change.

# %%
scale = 3.0                            # <- edit me
K_new = [row[:] for row in ns.ATT_K]
K_new[1] = [scale * value for value in ns.ATT_Q[0]]
d_k = len(ns.ATT_Q[0])
before = ns.softmax_np(np.array(ns.ATT_Q) @ np.array(ns.ATT_K).T / math.sqrt(d_k))
after = ns.softmax_np(np.array(ns.ATT_Q) @ np.array(K_new).T / math.sqrt(d_k))
print(f"weights before:\n{before}\nweights after:\n{after}")
print(f"query 1 looks most at key {int(np.argmax(before[0])) + 1} before and key {int(np.argmax(after[0])) + 1} after")
print(f"output before:\n{ns.attention_np(np.array(ns.ATT_Q), np.array(ns.ATT_K), np.array(ns.ATT_V))}")
print(f"output after (loops):\n{np.array(ns.attention_loop(ns.ATT_Q, K_new, ns.ATT_V))}")

# %% [markdown]
# ### Try 5: where does the learning rate peak, and how high?
# Predict the peak step and the peak value for `warmup = 1000`, `4000` and `8000` with `d_model = 512`. (Hint: at `step = warmup` both arguments of `min` equal `warmup ** -0.5`.)

# %%
d_model = 512                          # <- edit me
for warmup in (1000, 4000, 8000):      # <- edit me
    steps = np.arange(1, 4 * warmup + 1)
    curve = ns.lrate_np(steps, d_model, warmup)
    predicted = d_model ** -0.5 * warmup ** -0.5
    print(f"warmup {warmup:>5}: peak at step {int(steps[np.argmax(curve)]):>5}, value {curve.max():.6e}; "
          f"predicted d_model**-0.5 * warmup**-0.5 = {predicted:.6e}")

# %% [markdown]
# **Where next.** Return to the lesson and its "Act" block: log the experiment and repair the planted mistake. The slow, worked version of the Σ and Π units is [Math 1F](../tutorial/00_math_foundations_1f_sigma_pi.md) and its notebook `nb00m_1f_sigma_pi`.
