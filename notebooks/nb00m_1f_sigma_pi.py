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
# # Notebook 0m-1F: Sigma and Pi, one operation at a time
#
# Companion to [Math 1F: Read Sigma and Pi one operation at a time](../tutorial/00_math_foundations_1f_sigma_pi.md).
# The lesson's code is `code/math/sigma_pi.py`. It defines two small tools, `inclusive_indices(lower, upper)` (the index values of a sum or product, both bounds included) and `fold_trace(values, operation)` (the accumulator before the first term and after every term), plus six example functions in `EXAMPLES` that print the transcripts the lesson quotes. This notebook imports that file (nothing is copied) and calls those tools with numbers you can change.
#
# **What you can tinker with**
# - the list and the label of a selection `x_i` (SP.1)
# - the bounds and the term of a sum Σ and of a product Π, with the accumulator traced line by line and plotted (SP.2, SP.3)
# - an empty range, and what the sum and the product return for it (SP.4)
# - a reindexing shift: the original and the shifted form printed side by side and compared, next to the classic wrong shift (SP.5)
# - nested bounds, drawn as a grid that shows which `(i, j)` pairs are visited and in which order, in both loop orders (SP.6)
# - a constant inside a sum and inside a product (SP.7)
# - the per-token probabilities and log-probabilities of a sequence loss (SP.8)
#
# Each idea is computed with a plain loop first and then with NumPy, and the two are compared.
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The first two lines tell Python where the lesson's script lives. `import sigma_pi as sp` loads the file and gives it the short name `sp`.
#
# **Say it aloud:** "import sigma-pi as s p": "load the file; I will call its functions as `sp.something`."
#
# **Predict first:** the lesson has six runnable examples. The cell prints their names; guess what the one called `likelihood` is about.

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import sigma_pi as sp
# %matplotlib inline

print("examples the lesson runs:", ", ".join(sp.EXAMPLES))
print("index values for bounds 2 and 4:", list(sp.inclusive_indices(2, 4)))
print("accumulator states for the sum of [2, 3, 4]:", sp.fold_trace([2, 3, 4], "sum"))

# %% [markdown]
# **What to notice.** `sp.inclusive_indices(2, 4)` includes **both** bounds, as the notation does. `sp.fold_trace` returns one more number than there are terms: the first is the accumulator *before* any term is used. `sp.EXAMPLES["basic"]()` prints the lesson's transcript for that example.

# %% [markdown]
# ## SP.1 A label selects a value
#
# Think of a row of numbered cards. `x_i` means: point to the card labelled `i`, then read its value. The label says *where to look*. The value is *what enters the calculation*. Mathematics labels the cards from 1; a Python list labels the same cards from 0, so `x_i` is `x[i - 1]`.
#
# **Say it aloud:** `x_i` is "x sub i". `x[i - 1]` is "x at i minus one".
#
# **Predict first:** for the list and the label below, which value is selected? Is the label ever added to anything?

# %%
x = [2, 3, 4]                          # <- edit me: the values on the cards
i = 2                                  # <- edit me: the label, counted from 1

for label in sp.inclusive_indices(1, len(x)):
    marker = "   <- selected" if label == i else ""
    print(f"  label {label}: x_{label} = x[{label} - 1] = x[{label - 1}] = {x[label - 1]}{marker}")
print(f"loop form:  x_{i} = {x[i - 1]}")
print(f"NumPy form: np.array(x)[{i} - 1] = {np.array(x)[i - 1]}")

# %% [markdown]
# **What to notice.** The label and the value are different things. Selecting card 2 does not put the number 2 into the calculation; it puts the *value written on card 2* into it.

# %% [markdown]
# ## SP.2 Sigma: select, evaluate, then add
#
# Σ repeats three actions for every index value from the lower bound to the upper bound: **select** (take the next index value), **evaluate** (compute the term for it), **add** (add the term to the accumulator). The **accumulator** is the running total. It starts at 0.
#
# **Say it aloud:** "the sum over i from one through three of x sub i." For the line `total = total + term`: "total gets total plus term."
#
# **Predict first:** write the accumulator after each term. How many lines will the trace have?

# %%
x = [2, 3, 4]                          # <- edit me
lower, upper = 1, 3                    # <- edit me: both bounds are included
term_of = lambda i: x[i - 1]           # <- edit me: the term (try lambda i: i * x[i - 1], or lambda i: i ** 2)

total = 0                              # the accumulator starts at the number that changes nothing when added
print(f"before any term:                    total = {total}")
for i in sp.inclusive_indices(lower, upper):
    term = term_of(i)                  # select the index value i, evaluate the term
    print(f"  i = {i}: term = {term:<5} total = {total} + {term} = {total + term}")
    total = total + term               # add

terms = [term_of(i) for i in sp.inclusive_indices(lower, upper)]
sum_states = sp.fold_trace(terms, "sum")
print("expanded:", " + ".join(str(t) for t in terms) or "(no terms)", "=", total)
print(f"lesson's fold_trace states: {sum_states}")
print(f"loop: {total}   Python sum(): {sum(terms)}   NumPy np.sum: {np.sum(np.array(terms))}   "
      f"NumPy running totals np.cumsum: {np.cumsum(np.array(terms))}")

# %% [markdown]
# **What to notice.** The trace has one line per index value. `sp.fold_trace` lists the same accumulator values, with the starting 0 in front. `np.cumsum` ("cumulative sum") is NumPy's name for the running totals after each term; its last entry is `np.sum`.

# %% [markdown]
# ## SP.3 Pi: the same loop with a different operation and a different start
#
# Π keeps the index, the bounds and the term. Two things change: the operation is multiplication, and the accumulator starts at **1**. Each operation starts at its **identity**: the number that changes nothing (adding 0, multiplying by 1).
#
# **Say it aloud:** "the product over i from one through three of x sub i." For `product = product * term`: "product gets product times term."
#
# **Predict first:** the accumulator after each factor. What would the result be if the accumulator wrongly started at 0?

# %%
x = [2, 3, 4]                          # <- edit me
lower, upper = 1, 3                    # <- edit me
term_of = lambda i: x[i - 1]           # <- edit me

product = 1                            # the accumulator starts at the number that changes nothing when multiplied
print(f"before any factor:                  product = {product}")
for i in sp.inclusive_indices(lower, upper):
    term = term_of(i)
    print(f"  i = {i}: factor = {term:<4} product = {product} * {term} = {product * term}")
    product = product * term

terms = [term_of(i) for i in sp.inclusive_indices(lower, upper)]
product_states = sp.fold_trace(terms, "product")
print("expanded:", " * ".join(str(t) for t in terms) or "(no factors)", "=", product)
print(f"lesson's fold_trace states: {product_states}")
print(f"loop: {product}   math.prod: {math.prod(terms)}   NumPy np.prod: {np.prod(np.array(terms))}   "
      f"NumPy running products np.cumprod: {np.cumprod(np.array(terms))}")
wrong = 0
for t in terms:
    wrong = wrong * t
print(f"the same loop started at 0 instead of 1 gives {wrong}")

# %% [markdown]
# **What to notice.** Same terms, same bounds, a different accumulator. Starting a product at 0 gives 0 whatever the factors are, because 0 times anything is 0. That is why the starting value must be the identity of the operation.

# %% [markdown]
# ### The two accumulators, plotted
#
# The lesson's figure draws both traces for the same terms. This cell redraws it from `sp.fold_trace` with the terms of the two cells above, so it changes when you change them.
#
# **Predict first:** which curve is higher after the last term? Is that always so? (Try terms that are all 1, or fractions.)

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
for operation, color in (("sum", "#176791"), ("product", "#a64b10")):
    states = sp.fold_trace(terms, operation)
    ax.plot(range(len(states)), states, "o-", color=color, label=operation)
    for step, value in enumerate(states):
        ax.annotate(str(value), (step, value), xytext=(5, 6), textcoords="offset points")
ax.set(title=f"same terms {terms}, different accumulator", xlabel="number of terms used", ylabel="accumulator",
       xticks=range(len(terms) + 1))
ax.margins(y=0.15); ax.legend(); ax.grid(alpha=0.2)
plt.tight_layout(); plt.show()
print("sum states:    ", sp.fold_trace(terms, "sum"))
print("product states:", sp.fold_trace(terms, "product"))

# %% [markdown]
# **What to notice.** At "0 terms used" the two curves start at different heights: 0 for the sum, 1 for the product. Those are the two identities. Everything after that is the same loop.

# %% [markdown]
# ## SP.4 Bounds decide the work, including no work
#
# The number of index values is `upper - lower + 1` when that is positive. Equal bounds give one term. An upper bound below the lower bound gives an **empty** index set: the loop body never runs, and the result is the starting value of the accumulator.
#
# **Say it aloud:** "the empty sum is zero; the empty product is one."
#
# **Predict first:** for the bounds below, list the index values. What do the sum and the product return?

# %%
lower, upper = 4, 3                    # <- edit me (try 3, 3 for one term and 2, 4 for three)
term_of = lambda i: i * i              # <- edit me

indices = list(sp.inclusive_indices(lower, upper))
terms = [term_of(i) for i in indices]
print(f"bounds {lower} through {upper}: index values {indices}   count = {len(indices)}")
print(f"sum:     states {sp.fold_trace(terms, 'sum')}   result {sp.fold_trace(terms, 'sum')[-1]}   "
      f"sum() = {sum(terms)}   np.sum = {np.sum(np.array(terms, dtype=int))}")
print(f"product: states {sp.fold_trace(terms, 'product')}   result {sp.fold_trace(terms, 'product')[-1]}   "
      f"math.prod() = {math.prod(terms)}   np.prod = {np.prod(np.array(terms, dtype=int))}")
try:
    sp.inclusive_indices(1, 2.5)
except TypeError as err:
    print("a bound that is not a whole number:", err)

# %% [markdown]
# **What to notice.** With no index values, each trace holds only its starting value, and that is the answer. Nothing special is being decided for the empty case; it is what the loop already does. The lesson's helper also refuses a bound that is not an integer: an index counts positions, so "2.5" has no meaning.

# %% [markdown]
# ## SP.5 Reindexing: shift the labels, translate the term
#
# **Reindexing** changes the labels used to list the terms. It must keep the same terms, once each. To make an index that starts at `lower` start at `new_lower` instead, set `j = i - shift` with `shift = lower - new_lower`, so `i = j + shift`. You must substitute `j + shift` for `i` **in the term as well as in the bounds**.
#
# **Say it aloud:** "the sum over i from two through four of i squared equals the sum over j from zero through two of j plus two, squared."
#
# **Predict first:** write both term lists. Then write what you get if you change only the bounds and leave the term as `j²`.

# %%
lower, upper = 2, 4                    # <- edit me: the original bounds
term_of = lambda i: i * i              # <- edit me: the original term
new_lower = 0                          # <- edit me: where the new index should start

shift = lower - new_lower              # i = j + shift
new_upper = upper - shift
print(f"substitution: j = i - {shift}, so i = j + {shift};   new bounds {new_lower} through {new_upper}")
print(f"{'original':<28}{'shifted (term translated)':<34}{'wrong (bounds only)'}")
original, shifted, wrong = [], [], []
for i in sp.inclusive_indices(lower, upper):
    j = i - shift
    original.append(term_of(i))        # the term at the old label
    shifted.append(term_of(j + shift)) # the new label, translated back before the term is evaluated
    wrong.append(term_of(j))           # the new label used as if it were the old one
    print(f"{f'i = {i}: term {original[-1]}':<28}{f'j = {j}: term at j + {shift} = {shifted[-1]}':<34}"
          f"j = {j}: term at j = {wrong[-1]}")
print(f"{f'sum = {sum(original)}':<28}{f'sum = {sum(shifted)}':<34}sum = {sum(wrong)}")
print("term lists equal, original versus shifted:", original == shifted)
print("term lists equal, original versus wrong:  ", original == wrong)
j_values = np.arange(new_lower, new_upper + 1)
i_values = np.arange(lower, upper + 1)
print(f"NumPy: term over i = {i_values}: {term_of(i_values)}   term at j + {shift} over j = {j_values}: {term_of(j_values + shift)}   "
      f"equal: {np.array_equal(term_of(i_values), term_of(j_values + shift))}")

# %% [markdown]
# **What to notice.** Compare the **term lists**, not only the totals: two different lists can happen to have the same sum. The shifted form produces the same terms in the same order, because `j -> j + shift` pairs each new label with exactly one old label. The "wrong" column changed the bounds and forgot the term, so it adds different numbers.

# %% [markdown]
# ### The lesson's transcript for the same idea
#
# `sp.EXAMPLES["indices"]()` prints the block the lesson shows in SP.5, including the free index `j` (a letter the sum does *not* bind, so the answer still depends on it).

# %%
sp.EXAMPLES["indices"]()

# %% [markdown]
# **What to notice.** The lines `original`, `shifted` and `wrong` are the default values of the cell above. The two `free j` lines show a sum over `i` whose answer changes with `j`: the sigma gives values to `i` only.

# %% [markdown]
# ## SP.6 Nested sums: which `(i, j)` pairs are visited?
#
# A double sum has two indices. The outer loop picks `i`; for each `i` the inner loop runs over its own range of `j`. If the inner bound is a fixed number the visited pairs fill a rectangle. If the inner bound **depends on `i`** (for example `j` from 1 through `i`), only part of the rectangle is visited.
#
# **Say it aloud:** "for each i from one through three, sum ten i plus j for j from one through i."
#
# **Predict first:** on paper, draw a 3 by 3 grid and shade the cells that are visited. How many are there? In which order are they visited?

# %%
outer_lower, outer_upper = 1, 3        # <- edit me: the bounds of the outer index i
inner_lower = lambda i: 1              # <- edit me: the inner lower bound (may use i)
inner_upper = lambda i: i              # <- edit me: the inner upper bound (lambda i: 3 gives the full rectangle)
term_of = lambda i, j: 10 * i + j      # <- edit me: the term

pairs, grand_total = [], 0
for i in sp.inclusive_indices(outer_lower, outer_upper):
    subtotal = 0                       # reset inside the outer loop: each i gets its own inner sum
    row_terms = []
    for j in sp.inclusive_indices(inner_lower(i), inner_upper(i)):
        pairs.append((i, j))
        row_terms.append(term_of(i, j))
        subtotal = subtotal + term_of(i, j)
    grand_total = grand_total + subtotal
    print(f"  i = {i}: permitted j = {list(sp.inclusive_indices(inner_lower(i), inner_upper(i)))}   "
          f"terms {row_terms}   subtotal {subtotal}   total so far {grand_total}")
print(f"pairs visited, in order: {pairs}")
print(f"number of pairs: {len(pairs)}   grand total: {grand_total}")

# %% [markdown]
# **What to notice.** The inner range is recomputed for every `i`, so the rows have different lengths. `subtotal = 0` sits *inside* the outer loop; moving it outside would let one row's total leak into the next.

# %% [markdown]
# ### The grid of visited pairs, drawn
#
# Green cells are visited; grey cells are excluded by the bounds. The small number in the corner is the order of the visit; the large number is the term.
#
# **Predict first:** if you visit **columns first** (outer `j`, inner `i`), which cells are green? Which numbers change: the terms, or the visiting order?

# %%
def draw_grid(ax, visited, title):
    """Shade the visited (i, j) cells and write the visiting order and the term in each."""
    all_i = [i for i, _ in visited] or [1]
    all_j = [j for _, j in visited] or [1]
    order = {pair: k for k, pair in enumerate(visited, start=1)}
    for i in range(min(all_i), max(all_i) + 1):
        for j in range(min(all_j), max(all_j) + 1):
            allowed = (i, j) in order
            ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, color="#d0e9d6" if allowed else "#ececec"))
            ax.text(j, i, str(term_of(i, j)) if allowed else "excluded", ha="center", va="center",
                    fontsize=11 if allowed else 8)
            if allowed:
                ax.text(j - 0.38, i - 0.3, f"#{order[(i, j)]}", fontsize=7, color="#555555")
    ax.set(title=title, xlabel="index j", ylabel="index i",
           xticks=range(min(all_j), max(all_j) + 1), yticks=range(min(all_i), max(all_i) + 1),
           xlim=(min(all_j) - 0.5, max(all_j) + 0.5), ylim=(max(all_i) + 0.5, min(all_i) - 0.5))
    ax.set_aspect("equal")


# columns first: for each j, visit exactly the i whose inner range contains that j
all_j = sorted({j for _, j in pairs})
swapped = [(i, j) for j in all_j for i in sp.inclusive_indices(outer_lower, outer_upper)
           if inner_lower(i) <= j <= inner_upper(i)]
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
draw_grid(ax[0], pairs, "rows first: outer i, inner j")
draw_grid(ax[1], swapped, "columns first: outer j, inner i")
plt.tight_layout(); plt.show()
print(f"rows first:    {pairs}")
print(f"columns first: {swapped}")
print(f"same set of pairs: {set(pairs) == set(swapped)}   "
      f"totals: {sum(term_of(i, j) for i, j in pairs)} and {sum(term_of(i, j) for i, j in swapped)}")
I, J = np.meshgrid(np.arange(outer_lower, outer_upper + 1), np.array(all_j or [1]), indexing="ij")
mask = np.array([[inner_lower(int(i)) <= j <= inner_upper(int(i)) for j in J[0]] for i in I[:, 0]])
print(f"NumPy mask of permitted cells (rows i, columns j):\n{mask.astype(int)}")
print(f"NumPy total over the mask: {int(np.sum(np.where(mask, np.array([[term_of(int(i), int(j)) for j in J[0]] for i in I[:, 0]]), 0)))}")

# %% [markdown]
# **What to notice.** Changing the loop order changes the small visiting numbers and nothing else: the same cells are green, the terms are the same, and the total is the same. The NumPy version states the bounds as a **mask** (1 = permitted, 0 = excluded) and sums the terms where the mask is 1. For the default bounds the mask is a lower triangle: the same shape as the causal mask of a decoder.

# %% [markdown]
# ### The lesson's transcript for nested sums
#
# `sp.EXAMPLES["nested"]()` prints the lesson's SP.6 block: a rectangular table summed by rows, then the triangle in both orders.

# %%
sp.EXAMPLES["nested"]()

# %% [markdown]
# **What to notice.** With the default values, the `triangle` and `swapped` lists and their totals are what the two cells above computed.

# %% [markdown]
# ## SP.7 A constant factor: once in a sum, once per factor in a product
#
# Multiplying every term of a sum by a constant `c` multiplies the sum by `c`. Multiplying every factor of a product by `c` multiplies the product by `c` **once per factor**, which is `c` to the power of the number of factors.
#
# **Say it aloud:** "the sum of c x sub i equals c times the sum of x sub i." "The product of c x sub i equals c to the n, times the product of x sub i."
#
# **Predict first:** for the list and constant below, write all four numbers. Is the sum of the squares equal to the square of the sum?

# %%
x = [2, 3, 4]                          # <- edit me
c = 2                                  # <- edit me

scaled = [c * value for value in x]
print(f"sum of c*x_i:      {sp.fold_trace(scaled, 'sum')[-1]}      c * (sum of x_i) = {c} * {sum(x)} = {c * sum(x)}")
print(f"product of c*x_i:  {sp.fold_trace(scaled, 'product')[-1]}    c**n * (product of x_i) = {c}**{len(x)} * {math.prod(x)} = {c ** len(x) * math.prod(x)}")
print(f"                           c * (product of x_i) = {c * math.prod(x)}   <- not the same, unless n = 1 or c = 1")
print(f"sum of squares: {sum(value ** 2 for value in x)}   square of the sum: {sum(x) ** 2}")
a = np.array(x)
print(f"NumPy: np.sum(c * a) = {np.sum(c * a)}   np.prod(c * a) = {np.prod(c * a)}   np.sum(a ** 2) = {np.sum(a ** 2)}   np.sum(a) ** 2 = {np.sum(a) ** 2}")

# %% [markdown]
# **What to notice.** Where the parentheses sit decides what is repeated. A constant comes out of a sum unchanged and out of a product as a power. Squaring each term and then adding is a different calculation from adding and then squaring.

# %% [markdown]
# ## SP.8 A sequence probability is a product; the loss is a sum
#
# A sequence model gives each observed token a probability `p_t`, given the tokens before it. The probability of the whole sequence is the **product** of those. The **loss** of one token is `-log(p_t)`. Because the log of a product is the sum of the logs, the loss of the sequence is the **sum** of the per-token losses. With `log2` the unit is the **bit**.
#
# **Say it aloud:** "the product over token positions t from one through T of p sub t." "Minus log two of the product equals the sum of minus log two of p sub t."
#
# **Predict first:** write the running product as fractions. Which token has the largest loss: the most probable one or the least probable one?

# %%
probabilities = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)]   # <- edit me: one probability per token, each above 0 and at most 1

likelihood = Fraction(1)               # an exact 1: the starting value of a product
bit_total = 0.0                        # the starting value of a sum
for t, p in enumerate(probabilities, start=1):
    likelihood = likelihood * p
    loss = -math.log2(p)
    bit_total = bit_total + loss
    print(f"  t = {t}: p = {str(p):<5} running product = {str(likelihood):<7} "
          f"loss = -log2({str(p)}) = {loss:.6f} bits   running loss = {bit_total:.6f}")
print(f"lesson's fold_trace, product: {[str(v) for v in sp.fold_trace(probabilities, 'product')]}")
print(f"sum of the per-token losses:      {bit_total:.6f} bits")
print(f"minus log2 of the product:        {-math.log2(likelihood):.6f} bits")
print(f"mean loss per token:              {bit_total / len(probabilities):.6f} bits")
p_array = np.array([float(p) for p in probabilities])
print(f"NumPy: np.prod(p) = {np.prod(p_array):.6f}   -np.sum(np.log2(p)) = {-np.sum(np.log2(p_array)):.6f}   "
      f"-np.mean(np.log2(p)) = {-np.mean(np.log2(p_array)):.6f}")

# %% [markdown]
# **What to notice.** The sum of the losses and "minus the log of the product" are the same number, reached two ways. A sum and a product of the *same terms* are not equal; the logarithm is what converts one into the other. The least probable token has the largest loss. A token with probability 1 would add a loss of 0.

# %% [markdown]
# ### The same loss from log-probabilities, as a training framework reports it
#
# A framework does not hand you probabilities. It hands you one **log-probability** per token (natural log, so the unit is the **nat**): a number that is zero or negative. The sequence loss is minus their sum. The reported "loss" is usually the **mean** per token, and `exp(mean loss)` is the **perplexity**.
#
# **Say it aloud:** "the loss is minus the sum over t of log p sub t"; "the mean loss is that, over T."
#
# **Predict first:** the list below is the natural logs of the three probabilities above. What is `exp` of their sum? If you make one entry more negative, does the loss go up or down?

# %%
log_probs = [math.log(0.5), math.log(0.25), math.log(0.75)]   # <- edit me: one log-probability per token (each <= 0), e.g. [-0.1, -2.3, -0.7]

total = 0.0
print(f"before any token:                    running sum = {total:.6f}")
for t, lp in enumerate(log_probs, start=1):
    total = total + lp
    print(f"  t = {t}: log p = {lp:+.6f}   p = exp(log p) = {math.exp(lp):.6f}   running sum = {total:+.6f}")
T = len(log_probs)
print(f"sequence loss  = -(sum) = {-total:.6f} nats = {-total / math.log(2):.6f} bits")
print(f"mean per token = {-total / T:.6f} nats   perplexity = exp(mean) = {math.exp(-total / T):.6f}")
print(f"sequence probability = exp(sum) = {math.exp(total):.6f}")
lp_array = np.array(log_probs)
print(f"NumPy: -np.sum(log_probs) = {-np.sum(lp_array):.6f}   -np.mean(log_probs) = {-np.mean(lp_array):.6f}   "
      f"loop and NumPy differ by {abs(-total - (-np.sum(lp_array))):.1e}")

# %% [markdown]
# **What to notice.** With the default list this cell and the previous one describe the same sequence: the bits figure here equals the "sum of the per-token losses" there, and `exp(sum)` is the product as a decimal. Working with log-probabilities means the computer only ever *adds* ordinary-sized negative numbers, so a long sequence cannot underflow to zero.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: a sum with a new term and new bounds
# Expand and evaluate the sum over `k` from 2 through 4 of `k + 1`. Then the product over `k` from 0 through 3 of `k + 1`.

# %%
sum_bounds, product_bounds = (2, 4), (0, 3)        # <- edit me
term_of = lambda k: k + 1                          # <- edit me
sum_terms = [term_of(k) for k in sp.inclusive_indices(*sum_bounds)]
product_terms = [term_of(k) for k in sp.inclusive_indices(*product_bounds)]
print(f"sum:     {' + '.join(map(str, sum_terms))}   states {sp.fold_trace(sum_terms, 'sum')}   NumPy {np.sum(sum_terms)}")
print(f"product: {' * '.join(map(str, product_terms))}   states {sp.fold_trace(product_terms, 'product')}   NumPy {np.prod(product_terms)}")

# %% [markdown]
# ### Try 2: reindex the sum of the first four odd numbers
# The sum over `i` from 1 through 4 of `2i - 1`. Rewrite it with an index `j` that starts at 0, then check both term lists.

# %%
lower, upper, new_lower = 1, 4, 0                  # <- edit me
term_of = lambda i: 2 * i - 1                      # <- edit me
shift = lower - new_lower
original = [term_of(i) for i in sp.inclusive_indices(lower, upper)]
shifted = [term_of(j + shift) for j in sp.inclusive_indices(new_lower, upper - shift)]
print(f"i = j + {shift}, so the term 2i - 1 becomes 2(j + {shift}) - 1 = 2j + {2 * shift - 1}")
print(f"original: {original} sum {sum(original)}")
print(f"shifted:  {shifted} sum {sum(shifted)}   same terms: {original == shifted}")
print(f"written out, 2j + {2 * shift - 1} for j = {new_lower}..{upper - shift}: {[2 * j + 2 * shift - 1 for j in range(new_lower, upper - shift + 1)]}")

# %% [markdown]
# ### Try 3: count the pairs of a triangle without listing them
# For the bounds `1 <= j <= i <= n`, predict how many pairs are visited for `n = 4`, `5`, `10`. (Hint: row `i` has `i` pairs, so the count is itself a sum.)

# %%
for n in (4, 5, 10):                               # <- edit me
    pairs = [(i, j) for i in sp.inclusive_indices(1, n) for j in sp.inclusive_indices(1, i)]
    row_counts = [i for i in sp.inclusive_indices(1, n)]
    print(f"n = {n:>2}: listed {len(pairs)} pairs;   sum of the row counts 1 + ... + {n} = {sum(row_counts)};   "
          f"n(n + 1)/2 = {n * (n + 1) // 2};   NumPy lower-triangle count = {int(np.tril(np.ones((n, n))).sum())}")

# %% [markdown]
# ### Try 4: one factor of zero, one term of zero
# Predict the sum and the product of `[-2, 0, 5]`. Then say which token would make a sequence probability zero, and what its loss would be.

# %%
values = [-2, 0, 5]                                # <- edit me
print(f"sum states:     {sp.fold_trace(values, 'sum')}")
print(f"product states: {sp.fold_trace(values, 'product')}   (after a zero factor the product stays 0)")
factors = [Fraction(1, 3), Fraction(1), Fraction(1, 2)]   # <- edit me
print(f"probabilities {[str(f) for f in factors]}: product {sp.fold_trace(factors, 'product')[-1]}; "
      f"losses in bits {[round(-math.log2(f), 6) + 0.0 for f in factors]}   (probability 1 adds a loss of 0)")
try:
    math.log2(0)
except ValueError as err:
    print("the loss of a token with probability 0: math.log2(0) ->", err, "(the loss is unbounded)")

# %% [markdown]
# ### Try 5: a longer sequence
# Twelve tokens, each with probability 0.9, and then one surprising token with probability 0.001. Predict which contributes more to the sequence loss: the twelve together, or the one.

# %%
likely, n_likely, surprising = 0.9, 12, 0.001      # <- edit me
log_probs = [math.log(likely)] * n_likely + [math.log(surprising)]
states = sp.fold_trace(log_probs, "sum")
print(f"loss of the {n_likely} likely tokens together: {-states[n_likely]:.4f} nats")
print(f"loss of the one surprising token:        {-(states[-1] - states[n_likely]):.4f} nats")
print(f"sequence loss: {-states[-1]:.4f} nats;  mean per token: {-states[-1] / len(log_probs):.4f};  "
      f"perplexity: {math.exp(-states[-1] / len(log_probs)):.4f};  NumPy mean: {-np.mean(log_probs):.4f}")

# %% [markdown]
# **Where next.** Return to the lesson's SP.9 practice and SP.10 investigation and do them on paper before checking with these cells. The wider tour of notation is [Math 1E](../tutorial/00_math_foundations_1e_reading_math_notation.md) and its notebook `nb00m_1e_reading_math_notation`.
