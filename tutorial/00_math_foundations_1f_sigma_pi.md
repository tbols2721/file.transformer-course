# Math 1F: Read Sigma and Pi one operation at a time

> **Level:** 101. You can add and multiply signed numbers, read a fraction, and follow a Python list and `for` loop. Review [Arithmetic 1A](00_math_foundations_1a_arithmetic.md) and the [Python primer](00_primer_python.md) as needed. SP.8 uses a base-two logarithm; [Math 1D](00_math_foundations_1d_exponents_and_logarithms.md) teaches logarithms one idea at a time, and [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) teaches probability from counting.
> **Goal:** Expand a finite indexed formula, trace its Python translation, and explain what changes when the bounds or repeated operation change.
> **Code:** [sigma_pi.py](../code/math/sigma_pi.py), [tests](../code/math/test_sigma_pi.py). · notebook: [notebooks/nb00m_1f_sigma_pi.ipynb](../notebooks/nb00m_1f_sigma_pi.ipynb)
> **Time:** Work in short sittings. Continue when you can explain a step without copying its example.

This is a slow companion to [Math 1, item 24](00_math_foundations_1_numbers_algebra_functions.md#notation). That item introduces several ideas together. Here we separate selection, repetition, and accumulation. No calculus, vectors, or probability theory is needed for the opening. The final application connects to sequence probabilities; it defines the quantities it uses. For how to read mathematical notation in general, see [Math 1E: Reading math notation](00_math_foundations_1e_reading_math_notation.md); this lesson is the slow, worked version of its Σ and Π units.

All examples are finite. An infinite series needs a limit and has additional rules; continue to [Math 1, item 25](00_math_foundations_1_numbers_algebra_functions.md#series) for that topic. We use exact integer or fraction arithmetic until we explicitly introduce logarithms and floating point.

## SP.1 A label selects a value

Imagine three measured values written on cards. Their labels and their values are different things:

| Mathematical label | Selected value | Python position in `x = [2, 3, 4]` |
|---|---|---|
| $x_1$ | $2$ | `x[0]` |
| $x_2$ | $3$ | `x[1]` |
| $x_3$ | $4$ | `x[2]` |

We say $x_i$ as “x sub i,” or “the x value at index i.” The subscript is a label. It is not multiplication and it is not a power. In this lesson the mathematical labels start at one. Python list positions start at zero, so mathematical $x_i$ maps to `x[i - 1]`. This is a chosen convention, not a universal rule: another formula may define $x_0$ as its first value.

An **index** identifies which value to select. An **indexed family** is the collection of values together with its labels. Here the permitted labels are the integers from one through three. Asking for $x_4$ has no defined answer in this family. Python would also reject `x[3]`. More subtly, Python accepts negative positions, so `x[-1]` would silently select the last value. That feature does not grant the mathematical family a value called $x_0$.

> **Mental model:** First point to a card. Then do arithmetic with its value. The label tells you where to look; the value tells you what enters the calculation.

The distinction matters in $i x_i$. Both pieces change as $i$ changes. The terms are $1(2)$, $2(3)$, and $3(4)$. Their sum is $20$. Choosing the single label three and multiplying every value by three would give $27$. The `indices` example below checks both results.

## SP.2 Sigma means select, evaluate, then add

The Greek capital Sigma, $\Sigma$, supplies the summation symbol $\sum$. A **sum** combines terms by addition. A **term** is the complete expression evaluated for one selected index. Read

$$\sum_{i=1}^{3} x_i$$

as “the sum, for i from one through three, of x sub i.” The bottom supplies the index name and starting label. The top supplies the final label. Both endpoints are included. The expression to the right supplies the term.

Expand before calculating:

$$\sum_{i=1}^{3}x_i=x_1+x_2+x_3=2+3+4=9.$$

The first equality uses the definition of finite summation. The second substitutes the selected values. The third performs addition. Each equality has a different job. A computer can check this example, but the definition explains why the expansion is correct.

An **accumulator** stores the answer so far. Start it at zero. Add the first term, then the next, until every label has been visited. Zero is the **additive identity**: adding it leaves a value unchanged. Starting there means the program needs no special case for the first term.

```python
x = [2, 3, 4]
total = 0
for i in range(1, 4):
    term = x[i - 1]
    total = total + term
    print(i, term, total)
```

Line by line: `x = ...` stores the three values in order. `total = 0` establishes the identity before reading any value. `range(1, 4)` visits one, two, and three; Python excludes its stop value. Each pass assigns the next index to `i`. `term = x[i - 1]` translates the mathematical label to a Python position. `total = total + term` reads the old total, adds the term, then stores the new total. The assignment statement describes a state change; it is not an algebraic claim that a number equals itself plus a nonzero term. The final line prints the selected label, its value, and the updated total.

The complete `basic` example in SP.3 starts with these observed rows:

```text
1 2 2
2 3 5
3 4 9
```

Read a row as an event: after selecting label two, the program adds value three and leaves total five. The accumulator after a pass equals the sum of the values already visited. This statement is a **loop invariant**, a fact preserved by every pass. It holds initially: before the first pass no values have been visited, and the total is zero. If it holds before a pass, adding the next value makes it hold for the enlarged visited set. When all labels have been visited, the total is the desired finite sum.

## SP.3 Pi changes the operation and its identity

The Greek capital Pi supplies $\prod$. Read

$$\prod_{i=1}^{3}x_i$$

as “the product, for i from one through three, of x sub i.” A **product** combines factors by multiplication. A **factor** is one input to a multiplication. The index visits exactly the same labels as the preceding sum; the combining operation changes:

$$\prod_{i=1}^{3}x_i=x_1x_2x_3=2\cdot3\cdot4=24.$$

Capital $\prod$ does not mean the circle constant $\pi$. Lowercase $\pi$ is a number; the indexed product symbol tells you to perform repeated multiplication. Context also distinguishes summation $\sum$ from $\Sigma$ used as a matrix name elsewhere in mathematics.

```python
product = 1
for i in range(1, 4):
    product = product * x[i - 1]
```

`product = 1` starts at the **multiplicative identity**. Multiplying by one preserves the first factor. The loop visits the same labels as before. The indented assignment multiplies the old product by the selected value. Starting at zero would erase every factor, since zero times any finite number is zero. The invariant now says that the accumulator equals the product of the factors already visited.

Run the complete example from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example basic
```

**[run here]** (this machine's processor; nothing remote)

```text
=== basic ===
1 2 2
2 3 5
3 4 9
product: 24
empty: 0 1
sum states: [0, 2, 5, 9]
product states: [1, 2, 6, 24]
```

![Left: adding 2, 3, 4 gives accumulator states 0, 2, 5, 9; multiplying them gives 1, 2, 6, 24. Right: a three-by-three index grid includes only cells whose column j is at most row i, with included values 11, 21, 22, 31, 32, 33.](figures/math/sigma_pi.png)

The left panel shows **states**, not terms. Its initial point appears before any term is consumed. The right panel will explain a dependent bound in SP.6. The text and tables give the same information without requiring color or the image.

## SP.4 Bounds determine the work, including no work

For integers $a\le b$, the labels in $\sum_{i=a}^{b}f(i)$ are $a,a+1,\ldots,b$. The notation $f(i)$ means the value of a rule at input $i$. There are $b-a+1$ terms: the difference counts gaps, and adding one counts the first label. For $a=b$, there is one term. We use the common finite-index convention that $a>b$ gives an empty index set. It does not count backward.

```python
def inclusive_indices(lower, upper):
    if type(lower) is not int or type(upper) is not int:
        raise TypeError("bounds must be integers, not booleans")
    return range(lower, upper + 1)
```

`def` names a reusable function. Its parameters receive the two bounds. The `if` line checks that both are integers. Python treats booleans as a kind of integer in some operations, so the exact `type` check deliberately excludes them. `raise` stops a call with an explanation of an invalid input. `return` sends back a range whose excluded stop is one past the intended final label. With the default positive step, a start beyond that stop gives no labels. Negative integer bounds are allowed; fractions are not labels for this convention.

The `indices` example in SP.5 starts with these observed rows:

```text
2 through 4: [2, 3, 4]
one term: [3]
no terms: []
```

An **empty sum** equals zero. An **empty product** equals one. These definitions make the accumulator rule continue to work when there are no passes. They also make splitting ranges consistent. Appending no terms must leave a sum unchanged; appending no factors must leave a product unchanged. Those requirements select the two identities.

The empty product does not assert that there is a factor equal to one. There are no factors. Likewise, an empty batch has sum zero but no ordinary mean: dividing its sum by its count would divide by zero. A one-term product is just its factor. A product containing a zero factor is zero; an empty product contains no zero factor.

## SP.5 A local index can be renamed; a shifted index needs a map

A **bound index** receives its values from an enclosing sum or product. Its name is local to that operation:

$$\sum_{i=1}^{3}x_i=\sum_{k=1}^{3}x_k.$$

Both expressions select the same cards and add their values. Renaming works only when every use of the bound name changes consistently and the new name does not collide with another quantity in scope. It does not give unrelated values called $x_k$ a new meaning.

A **free index** receives no value from the operation. For example,

$$S_j=\sum_{i=1}^{3}(i+j)$$

still depends on $j$. We say “S sub j is the sum over i from one through three of i plus j.” At $j=1$ the terms are $2,3,4$ and the answer is $9$. At $j=2$ they are $3,4,5$ and the answer is $12$. The sum binds $i$; it does not bind $j$. Reusing `j` as the summation index would destroy this distinction. Python loops also leave their variables accessible afterward, so mathematical locality should not be inferred from Python variable lifetime.

**Reindexing** changes the labels used to enumerate the terms. It must preserve which terms are visited, once each. Consider

$$\sum_{i=2}^{4}i^2=2^2+3^2+4^2=29.$$

To start the labels at zero, set $j=i-2$, so $i=j+2$. The first old label maps to zero, and the last maps to two. Substitute in the term as well as the bounds:

$$\sum_{i=2}^{4}i^2=\sum_{j=0}^{2}(j+2)^2.$$

This equality holds because $j\mapsto j+2$ pairs each new label with exactly one old label. Such a pairing is a **bijection**. No terms disappear and none repeat. Merely changing the bounds to zero through two while leaving the term as $j^2$ computes a different sum.

```python
original = [i * i for i in range(2, 5)]
shifted = [(j + 2) ** 2 for j in range(3)]
wrong = [j * j for j in range(3)]
```

Each bracketed expression is a **list comprehension**: evaluate the expression before `for` for each value supplied by the range. The first line squares old labels. The second reconstructs the old label from the new label before squaring. The last squares the new labels without translating them. `** 2` and multiplication by itself both compute a square here.

Run the complete index examples:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example indices
```

**[run here]** (this machine's processor; nothing remote)

```text
=== indices ===
2 through 4: [2, 3, 4]
one term: [3]
no terms: []
original: [4, 9, 16] 29
shifted: [4, 9, 16] 29
wrong: [0, 1, 4] 5
free j: 1 [2, 3, 4] 9
free j: 2 [3, 4, 5] 12
sum i*x_i: 20
fixed 3 * sum x_i: 27
```

Matching totals alone would be weak evidence of a correct reindexing. Different terms can happen to sum to the same total. Comparing term lists helps diagnose the change; the bijection argument establishes the general identity.

## SP.6 Nested sums describe which pairs to visit

A **double sum** adds terms selected by two indices. Start with a rectangular table, a **matrix**, whose entries have row label $i$ and column label $j$:

$$A=\begin{bmatrix}2&5&1\\4&3&6\end{bmatrix},\qquad
\sum_{i=1}^{2}\left(\sum_{j=1}^{3}A_{ij}\right).$$

Say “sum over rows i, and within each row sum over columns j, of A sub i j.” The inner sum is completed separately for each outer index. The first row gives $2+5+1=8$. The second gives $4+3+6=13$. The outer sum adds these subtotals: $8+13=21$.

```python
grid = [[2, 5, 1], [4, 3, 6]]
row_totals = []
for row in grid:
    subtotal = 0
    for value in row:
        subtotal = subtotal + value
    row_totals.append(subtotal)
print(sum(row_totals))
```

The first line stores rows as inner lists. `row_totals = []` prepares a list for completed subtotals. The outer loop chooses one row. Resetting `subtotal` **inside** it gives each row its own total. The inner loop visits the values in that row. Its assignment adds one value to the current subtotal. `append` stores the completed subtotal after the inner loop finishes. The last line adds the stored row totals. Its indentation places it outside both loops.

For finite sums of exact real numbers, adding columns first gives the same grand total. You visit the same entries and use associativity and commutativity of addition. However, the bound for one index may depend on the other. That changes the permitted pairs.

Consider $\sum_{i=1}^{3}\sum_{j=1}^{i}(10i+j)$. The inner upper bound is the current value of $i$. We say “for each i from one through three, sum ten i plus j for j from one through i.” The right panel of the figure marks the permitted cells:

| Outer $i$ | Permitted $j$ | Terms | Row subtotal |
|---|---|---|---|
| 1 | 1 | 11 | 11 |
| 2 | 1, 2 | 21, 22 | 43 |
| 3 | 1, 2, 3 | 31, 32, 33 | 96 |

These terms total $150$. To visit columns first, fix $j$ and ask which rows include it. A cell exists when $j\le i\le3$, so the new inner bounds are $i=j$ through three:

$$\sum_{i=1}^{3}\sum_{j=1}^{i}(10i+j)
=\sum_{j=1}^{3}\sum_{i=j}^{3}(10i+j).$$

The order changes; the set of pairs does not. Replacing the inner range by one through three would include excluded cells. Swapping symbols mechanically would be equally unsafe.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example nested
```

**[run here]** (this machine's processor; nothing remote)

```text
=== nested ===
row totals: [8, 13]
all entries: 21
triangle: [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
swapped: [(1, 1), (2, 1), (3, 1), (2, 2), (3, 2), (3, 3)]
triangle total: 150
swapped total: 150
```

In the script, `[(i, j) for i in range(1, 4) for j in range(1, i + 1)]` is nested iteration written compactly. `(i, j)` stores a pair. The first `for` is the outer loop; the second runs inside it. The second range includes its upper label by adding one to the excluded Python stop. `sum(10 * i + j for i, j in triangle)` unpacks each pair into its two names, evaluates its term, and accumulates those terms. The parentheses supply a **generator expression**, which yields terms as requested rather than building a new term list first.

## SP.7 Parentheses and constants change the calculation

The combining operation does not reach inside a term and change its arithmetic. Compare:

$$\sum_{i=1}^{3}x_i^2=4+9+16=29,\qquad
\left(\sum_{i=1}^{3}x_i\right)^2=9^2=81.$$

The first squares each selected value before adding. The second adds first, then squares the single result. Squaring a sum introduces cross terms, so the results need not agree.

For a constant $c$ that does not depend on the bound index, finite sums obey

$$\sum_{i=1}^{n}cx_i=c\sum_{i=1}^{n}x_i.$$

Expand the left side as $cx_1+\cdots+cx_n$. Distributivity lets you factor out the shared $c$. For $c=2$ and our values, both sides give $18$. This works because **each added term** carries the same constant. It does not justify pulling a varying $i$ outside the sum.

A product behaves differently. For a positive integer $n$, the number of factors,

$$\prod_{i=1}^{n}(cx_i)=c^n\prod_{i=1}^{n}x_i.$$

Expand as $(cx_1)(cx_2)\cdots(cx_n)$. Regroup the copies of $c$: there are $n$ of them. With $c=2$ and three factors, the result is $192$. Pulling out just one copy of $c$ would omit the other copies. Empty products are handled directly as one; no special interpretation of $0^0$ is needed here.

Products also do not distribute over a sum of families in the way a learner might guess. For families $(2,3)$ and $(5,7)$, adding their separate products gives $2(3)+5(7)=41$. Multiplying the entrywise sums gives $(2+5)(3+7)=70$. Expanding the latter introduces extra cross terms. Always expand a small case before trusting an unfamiliar symbolic shortcut.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example algebra
```

**[run here]** (this machine's processor; nothing remote)

```text
=== algebra ===
sum scaled: 18 18
product scaled: 192 192
sum of squares: 29
square of sum: 81
separate products: 41
product of sums: 70
zero factor: 0
signed factors: 24
loop rounding: 1.0 0.0
```

`sum(c * value for value in x)` generates a scaled term for each value, then adds them. `c * sum(x)` adds first and scales once. `prod(...)`, imported from Python's `math` module, multiplies generated factors and returns one for an empty input. `c ** len(x)` computes one copy of the constant per list entry; `len` counts entries. Parentheses decide which operation finishes first.

The last row uses an explicit left-to-right floating-point loop, not the integer examples. Adding $10^{16}$, $-10^{16}$, and $1$ in that order leaves `1.0`. Adding $10^{16}$, $1$, and $-10^{16}$ loses the small increment and leaves `0.0`. A float is a stored approximation with finite spacing. Exact associativity does not guarantee identical rounded results for different summation orders. Python's built-in [`sum`](https://docs.python.org/3/library/functions.html#sum) can use a more accurate algorithm than this simple loop; this row describes only `fold_trace` in the companion script.

## SP.8 From a product of conditional probabilities to a sum of losses

A **conditional probability** describes an event given specified information. A sequence model supplies a probability for each observed token given the preceding tokens. Let $p_t$ denote that probability at position $t$. For a sequence of length $T$, the probability chain rule gives

$$P(\text{sequence})=\prod_{t=1}^{T}p_t.$$

We say “the product over token positions t from one through T of p sub t.” These are conditional probabilities; multiplying unrelated marginal probabilities would require assumptions such as independence. [Chapter 16](16_probability_and_information_theory.md) develops the probability argument. Here we inspect the repeated arithmetic.

Take conditional factors $1/2$, $1/4$, and $3/4$. The running products are $1/2$, $1/8$, and $3/32$. All factors must be positive to use an ordinary logarithm. Also, probabilities are at most one. The **base-two logarithm** $\log_2 y$ answers “what power of two equals positive y?” Review [Math 1's log-loss item](00_math_foundations_1_numbers_algebra_functions.md#logloss) for the product law. [Math 1D](00_math_foundations_1d_exponents_and_logarithms.md) derives that law slowly, and [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) builds the probabilities and the loss from counting.

A **bit loss** for an observed event is $-\log_2 p_t$. Applying the product law for logarithms gives

$$-\log_2\left(\prod_{t=1}^{T}p_t\right)
=-\sum_{t=1}^{T}\log_2 p_t
=\sum_{t=1}^{T}(-\log_2 p_t).$$

The first equality changes a log of a positive product into a sum of logs. The second moves a constant minus sign into each term by distributivity. We have changed the representation of the calculation, not declared that a sum and product of the same terms are equal.

```python
from fractions import Fraction
from math import log2

probabilities = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)]
likelihood = Fraction(1)
for probability in probabilities:
    likelihood = likelihood * probability
    print("factor:", str(probability), "running:", str(likelihood))
losses = [-log2(p) for p in probabilities]
```

The imports name the exact rational type and the logarithm function. `Fraction(1, 2)` stores numerator and denominator exactly. `Fraction(1)` establishes an exact multiplicative identity. The loop reads a probability value directly, so no conversion between mathematical labels and list positions is needed. Multiplication keeps the running probability rational. `str` formats each fraction for display. The final comprehension evaluates one negative logarithm per factor. Unlike the running fraction, those logarithms are floating-point approximations.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example likelihood
```

**[run here]** (this machine's processor; nothing remote)

```text
=== likelihood ===
factor: 1/2 running: 1/2
factor: 1/4 running: 1/8
factor: 3/4 running: 3/32
bit losses: [1.0, 2.0, 0.415037]
sequence bits: 3.415037
negative log product: 3.415037
mean bits: 1.138346
```

The script prints the loss list with `round(value, 6)` to show six decimal places at most. An f-string such as `f"{sum(losses):.6f}"` formats a total with six digits after the decimal point. Formatting does not make a float exact. Dividing the total loss by the positive count gives a mean per token; it is not the sequence loss itself. A factor equal to one contributes zero loss. A zero factor makes the product zero, but `log2(0)` is undefined. The loss $-\log_2 p$ grows without bound as $p$ approaches zero from above; that limit is what an infinite loss at zero means. An empty sequence has empty product one and total bit loss zero under this convention; its mean token loss is undefined.

## SP.9 Practice with less support

Make an attempt before opening a solution. Write the index values, the evaluated terms, and the accumulator states separately. State whether you are using exact arithmetic or rounded values.

1. **Guided.** Expand $\sum_{k=2}^{4}(k+1)$. Begin by listing the labels. How many terms are there, and why does `range(2, 4)` omit one of them?
2. **Independent.** Translate $\prod_{k=0}^{3}(k+1)$ to a loop. Choose the initial accumulator and explain it. Then give the empty-range result without running the loop.
3. **Changed labels.** Reindex $\sum_{i=1}^{4}(2i-1)$ with $j=i-1$. Give both new bounds and the new term. Explain why matching the number of terms alone is insufficient.
4. **Changed region.** Evaluate $\sum_{i=1}^{4}\sum_{j=1}^{i}(i-j)$ by rows. Write bounds that visit the same pairs in the opposite order. Explain why there are zero-valued diagonal terms but the index set is not empty.
5. **Changed situation.** A model assigns conditional factors $1/3$, $1$, and $1/2$ to an observed sequence. Find the sequence probability exactly. Which position contributes no bit loss? Explain what fails if the middle factor changes to zero.
6. **Failure diagnosis.** Replace the values by $(-2,0,5)$. Predict sum and product. Does their behavior support the claim “an empty product must be zero”? Explain the distinction.

<details><summary>Solutions and CPU checks — open after an attempt</summary>

1. Labels two, three, and four give terms three, four, and five. Their sum is $12$. There are $4-2+1$ terms. Python's excluded stop requires `range(2, 5)`.
2. Start `product = 1`; for `k in range(4)`, assign `product = product * (k + 1)`. The factors are one, two, three, and four, giving $24$. The empty product stays at its initial value one.
3. Since $i=j+1$, the new labels run zero through three and the term becomes $2(j+1)-1=2j+1$. Both lists contain one, three, five, and seven, summing to $16$. A different list of the same length could produce another sum; the substitution must preserve each term.
4. Row terms are $(0)$, $(1,0)$, $(2,1,0)$, and $(3,2,1,0)$, giving total $10$. Reverse the visits with $\sum_{j=1}^{4}\sum_{i=j}^{4}(i-j)$. A zero-valued term still belongs to the region. The diagonal has $i=j$, so its evaluated term is zero.
5. The product is $1/6$. The middle factor contributes $-\log_2 1=0$ bit loss. Changing it to zero makes the sequence probability zero; the finite-log expression is no longer defined and its loss diverges as a limit.
6. The sum is $3$ and the product is $0$. This product contains a zero factor. An empty product has no factors at all and equals one, so the example does not support that claim.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example practice
```

**[run here]** (this machine's processor; nothing remote)

```text
=== practice ===
guided sum: 12
independent product: 24
transfer sums: 16 16
triangle transfer: 10
changed factors: 1/6
changed sum: 3
changed product: 0
```

</details>

## SP.10 Check your explanation and investigate a change

### 🔬 Do: test a proposed translation

Create your lesson folder once, from the repository root, with `OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py day0/math_foundations_1f_sigma_pi`. That command creates `work/day0/math_foundations_1f_sigma_pi/` with a `log.md`, a `notes.md`, a `critique.md` and the folders `code/`, `notebooks/`, `figures/` and `speak/`. Before running anything else, write a **Prediction: ____** in `work/day0/math_foundations_1f_sigma_pi/log.md`. Choose integer lower and upper bounds for a sum of squares. Predict its labels, term list, total, and a correct translation whose new lower bound is zero. Include a one-term case and an empty case. Use your own values, not the worked example.

Create your own script under `work/day0/math_foundations_1f_sigma_pi/code/`. Use `inclusive_indices` as a guide, or import it: put `import sys` and `sys.path.insert(0, "code/math")` on the first two lines of your script, then `from sigma_pi import inclusive_indices`. Run your script from the repository root. Then run the reference checks locally, **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/sigma_pi.py --example indices
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/math/test_sigma_pi.py -q -p no:cacheprovider
```

**Research move:** use a counterexample to challenge a translation rule. Your metric is the number of mismatched term lists and mismatched totals between old and new labels. With exact integers, the script has no seed variance or rounding error; variation comes from the chosen bounds. A correct change of labels must preserve the terms, including empty cases. Any mismatch would falsify your proposed translation. A matching total with different terms would change your mind about the claim that total agreement alone establishes a valid reindexing.

Save the chosen bounds, predictions, term lists, and results under your `work/` directory. **What this does not show:** a finite collection of checks does not prove the identity for every bound. Explain the bijection to supply that argument. It also does not establish rules for infinite sums or the rounding behavior of tensor reductions.

### 📓 Act: state what the calculation established

In `work/day0/math_foundations_1f_sigma_pi/log.md`, record Date, Question, Prediction, Result, Surprise, and Next step. Score your prediction as hit, near, or miss with a reason. Keep an open question about a rule you cannot yet explain. Submit your log and your term-by-term explanation for critique using [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask the reviewer to check your index map rather than only your final total.

## ✅ Check yourself

1. Why do a sum and product begin with different accumulator values? *(They use different identities: adding zero and multiplying by one preserve the visited terms.)*
2. What must change when you shift an index? *(Map the bounds and every use of that index in the term, preserving the selected terms once each.)*
3. What does a free index tell you? *(The result still depends on that label; it was not supplied by the summation.)*
4. Why can a triangular double sum not be swapped mechanically? *(The permitted inner labels depend on the outer label; recover the same set of pairs before writing new bounds.)*
5. What is the difference between zero loss, zero probability, and no tokens? *(Probability one has zero log loss; probability zero has no finite log loss; no tokens gives empty product one and total loss zero, but the mean token loss is undefined.)*

You are ready to continue when you can select the values, expand the terms, choose the identity, and justify a changed set of labels without relying on a matching output. For a next application, read [Math 1, item 25: finite series](00_math_foundations_1_numbers_algebra_functions.md#series), then [Math 2A](00_math_foundations_2a_lists_to_matrix_multiplication.md) and [Math 2's linear algebra](00_math_foundations_2_linear_algebra.md) for the indexed sums inside dot products and matrix multiplication.

## Sources

All URLs were opened on 2026-12-08. The evidence table for this lesson is the file `sources_checked_1f_sigma_pi.md` in the 2026-12-08 review folder `cite-g`. The pages under `docs.python.org/3/` describe a newer Python than the 3.13 installed here; each cited behaviour was also run on Python 3.13.5 on the laptop. The identities for finite sums and products are proved in the lesson and checked by `code/math/test_sigma_pi.py`.

**Primary sources**

1. *The Python Standard Library*, Python Software Foundation. [Built-in Types](https://docs.python.org/3/library/stdtypes.html): a negative index counts from the end; a `range` stops before its stop value; `bool` is a subclass of `int` (SP.1, SP.2, SP.4). [Built-in Functions](https://docs.python.org/3/library/functions.html): `sum` starts at 0 and, since Python 3.12, adds floats with “an algorithm that gives higher accuracy”; `round`; `len` (SP.2, SP.7, SP.8). [`math`, Python 3.13](https://docs.python.org/3.13/library/math.html): `math.prod` starts at 1 and returns that start value for an empty input; `math.log2`; `log(0.0)` raises `ValueError` (SP.4, SP.7, SP.8). [`fractions`](https://docs.python.org/3/library/fractions.html): exact rational arithmetic (SP.8). [Format Specification Mini-Language](https://docs.python.org/3/library/string.html#format-specification-mini-language): the `f` presentation type (SP.8). Accessed 2026-12-08.
2. *The Python Language Reference*, Python Software Foundation. [Compound statements](https://docs.python.org/3/reference/compound_stmts.html#the-for-statement): “Names in the target list are not deleted when the loop is finished” (SP.5). Accessed 2026-12-08.
3. *The Python Tutorial*, Python Software Foundation. [Data Structures](https://docs.python.org/3/tutorial/datastructures.html): list comprehensions and `list.append` (SP.5, SP.6). [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html): floats are stored approximations with 53 bits of precision (SP.7). Accessed 2026-12-08.

**Secondary sources to expand with**

- Ronald L. Graham, Donald E. Knuth and Oren Patashnik, *Concrete Mathematics*, 2nd ed. (Addison-Wesley, 1994), [author's page](https://www-cs-faculty.stanford.edu/~knuth/gkp.html): the standard treatment of sum notation, index changes and multiple sums. Only the author's page was opened.
- David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *Computing Surveys*, March 1991, [reprint hosted by Oracle](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): why the order of a float sum changes the result (SP.7).
- OpenStax, *Calculus Volume 1*, [§1.5 Exponential and Logarithmic Functions](https://openstax.org/books/calculus-volume-1/pages/1-5-exponential-and-logarithmic-functions): the product property of logarithms used in SP.8.

**Unverified claims**

- The empty sum is zero and the empty product is one (SP.4): Python's `sum` and `math.prod` follow this, and the lesson gives the reason; no mathematics text was opened for the convention.
- The probability chain rule behind the product of conditional probabilities (SP.8): standard, and developed in [Chapter 16](16_probability_and_information_theory.md); no outside page was opened.
- A generator expression yields its terms on request (SP.6): confirmed by running Python 3.13; the documentation page that defines generator expressions was not opened.
