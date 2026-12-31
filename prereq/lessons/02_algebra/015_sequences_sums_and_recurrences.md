# 015 Sequences sums and recurrences

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself, and predict its output before you run it.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 009–014. You need integer powers, fractions, logarithms, and the base and step of induction. This lesson develops indexed quantities so that a training schedule, a running total, and an update rule become readable mathematical objects.

## Learning goals

Distinguish a sequence, an individual term, and a sum. Translate between a recurrence and a formula. Derive arithmetic and geometric sums, handle their exceptional cases, and explain convergence for a geometric series. Trace a Python loop without confusing a new value with the old one.

## An index selects a term

A **sequence** assigns one value to each index in an ordered domain, usually integers starting at zero or one. Write `a_n` for the term at index n. A subscript is a label, not multiplication: `a_3` means the term at index three, not `a×3`. State the start index. With `a_n=3+2n` for n≥0, the first four terms are 3, 5, 7, 9, indexed 0, 1, 2, 3.

The formula is an **explicit rule**: it computes a term directly from its index. A **recurrence** defines new terms using earlier terms. The same sequence has `a_0=3` and `a_(n+1)=a_n+2`. The initial condition selects the sequence; the update alone also permits 10, 12, 14, and many other starts.

An **arithmetic sequence** has constant difference d: `a_(n+1)-a_n=d`. Starting at zero gives `a_n=a_0+nd`. After n increments, d has been added n times. This argument can be formalized by induction: it holds at n=0; assuming the formula at k, adding d gives `a_0+(k+1)d`.

A **geometric sequence** multiplies by a fixed ratio r: `a_(n+1)=r a_n`, hence `a_n=a_0 r^n` when these powers are defined. For r=0, treat n=0 directly as the initial term and all later terms as zero. For example, starting at 80 and halving gives 80, 40, 20, 10. A negative ratio alternates signs when the initial term is nonzero; it is still geometric even though the positive-base real exponential of lesson 014 has a different domain.

### Step by step: what an index is, and the two ways to give a sequence

This section has four ideas: a sequence with its index, the explicit rule, the recurrence with its initial condition, and the two named families (arithmetic and geometric). Each one is slowed down below.

#### Idea 1: a sequence, a term and an index

**Say it aloud.** `a_n` is read "a sub n". By meaning: "the term of the sequence a at index n". `a_3` is "a sub three", meaning "the term at index three". `a_(n+1)` is "a sub the quantity n plus one", meaning "the term one index after index n". Do not say "a times n" and do not say "a to the n": the small lowered `n` is a label that picks one value out of the list. It is not a factor and it is not an exponent. Also keep `a_(n+1)` and `a_n + 1` apart when you speak. The first is "a sub the quantity n plus one" (move one place along the list). The second is "a sub n, plus one" (take the term and add the number one).

**How to think about it.** Ask these questions in this order.

1. *What kind of object is this?* A sequence is a function (lesson 008): a rule with one output for each allowed input. Its inputs are whole-number indices and its outputs are the terms. `a_n` is another way to write `a(n)`.
2. *What are the inputs?* The indices. You must be told where they start. In this lesson they start at 0 unless a line says otherwise. Python lists also start at index 0, so `a_0` matches `a[0]`.
3. *What is the output?* One number for each index. `a` is the whole sequence, `a_n` is one number in it, and `n` is a position. These are three different things.
4. *What is fixed and what varies?* The rule is fixed. The index varies.
5. *What is the smallest example?* The sequence 3, 5, 7, 9 with `a_0=3`, `a_1=5`, `a_2=7`, `a_3=9`.
6. *What is it NOT saying?* It does not say the terms are different from each other (7, 7, 7 is a sequence). It does not say the terms follow a tidy formula. It does not say there are values between index 1 and index 2: there is no `a_1.5`.

**Picture.** Look first at the left panel. The horizontal axis is the index n (which term). The vertical axis is the term `a_n` (the value). Each round blue marker is one term, and the label beside it names the term and its value. The dashed arrows are labelled "+2" because each term is 2 more than the one before. The right panel shows the halving sequence 80, 40, 20, 10 with square orange markers and arrows labelled "×1/2". Conclude two things. A sequence is a set of separate points, not a continuous line. An arithmetic sequence changes by equal steps: it climbs when d > 0, falls when d < 0, and stays constant when d = 0. A geometric sequence changes by equal factors. In this picture, the positive start and ratio 1/2 make its drops get smaller.

![Two panels. Left: points at heights 3, 5, 7, 9 over indices 0 to 3 joined by arrows labelled plus 2. Right: points at heights 80, 40, 20, 10 over indices 0 to 3 joined by arrows labelled times one half.](../../figures/015_index_and_terms.png)

#### Idea 2: the explicit rule `a_n = 3 + 2n`

**Say it aloud.** Symbol by symbol: "a sub n equals three plus two n, for n greater than or equal to zero". By meaning: "to get the term at index n, multiply the index by two and add three".

**By hand, every step.** Compute the first four terms of `a_n = 3 + 2n`, with n starting at 0.

1. Index 0. Substitute n=0 into the rule: `a_0 = 3 + 2×0`. (Substitution: replace n by its value.)
2. Multiply first: `2×0 = 0`. (Multiplication comes before addition.)
3. Add: `3 + 0 = 3`. So `a_0 = 3`.
4. Index 1. Substitute n=1: `a_1 = 3 + 2×1`.
5. Multiply: `2×1 = 2`.
6. Add: `3 + 2 = 5`. So `a_1 = 5`.
7. Index 2. Substitute n=2: `a_2 = 3 + 2×2`.
8. Multiply: `2×2 = 4`.
9. Add: `3 + 4 = 7`. So `a_2 = 7`.
10. Index 3. Substitute n=3: `a_3 = 3 + 2×3`.
11. Multiply: `2×3 = 6`.
12. Add: `3 + 6 = 9`. So `a_3 = 9`.
13. Check by a different route. Neighbouring terms should differ by 2: `5−3=2`, `7−5=2`, `9−7=2`. They do.

Four terms were produced by the indices 0, 1, 2, 3. The largest index is 3, not 4. With a start at zero, the number of terms is one more than the last index.

#### Idea 3: the recurrence `a_0 = 3`, `a_(n+1) = a_n + 2`

**Say it aloud.** "a sub zero equals three" is the **initial condition**: it states where the sequence starts. "a sub the quantity n plus one equals a sub n plus two" is the **update rule**. By meaning: "the next term equals the current term plus two". The pair of lines is the recurrence. The update rule alone is not a sequence. It describes a whole family of sequences, one for each possible start.

**How to think about it.** An explicit rule lets you jump to any index in one calculation. A recurrence makes you walk: to reach index 3 you must pass through indices 1 and 2. Ask: what do I need to know before I can take one step? Here you need one earlier term, so you need one initial value. What would break it? Leaving out the initial condition. Then 3, 5, 7, 9 and 10, 12, 14, 16 both obey the update rule, and nothing selects one of them.

**By hand, every step.** Walk the recurrence from `a_0 = 3`.

1. `a_0 = 3`. (Initial condition: given, nothing to compute.)
2. Use the update rule with n=0: `a_1 = a_0 + 2`.
3. Substitute `a_0 = 3`: `a_1 = 3 + 2 = 5`.
4. Use the update rule with n=1: `a_2 = a_1 + 2`.
5. Substitute `a_1 = 5`: `a_2 = 5 + 2 = 7`.
6. Use the update rule with n=2: `a_3 = a_2 + 2`.
7. Substitute `a_2 = 7`: `a_3 = 7 + 2 = 9`.
8. Check by a different route: the explicit rule gave 3, 5, 7, 9 in Idea 2. The two lists agree.

Now the general claim `a_n = a_0 + nd`, which the lesson proves by induction (lesson 010). Slowed down:

- *What is to be shown:* for every whole number n ≥ 0, `a_n = a_0 + nd`.
- *What may be assumed:* the update rule `a_(n+1) = a_n + d` for every n ≥ 0, and nothing else.
- *Base case, n=0:* the claim reads `a_0 = a_0 + 0×d`. Since `0×d = 0`, the right side is `a_0`. True.
- *Inductive step:* suppose the claim holds at one index k, so `a_k = a_0 + kd` (this is the induction hypothesis). The update rule with n=k gives `a_(k+1) = a_k + d`. Replace `a_k` by `a_0 + kd` (this is where the hypothesis is used): `a_(k+1) = a_0 + kd + d`. Factor d out of the last two terms (distributive law): `a_(k+1) = a_0 + (k+1)d`. That is the claim at index k+1.
- *Conclusion:* the base case holds, and each case forces the next. So the claim holds for every n ≥ 0.

**In Python, line by line.** This snippet is plain Python: no imports and no libraries.

<!-- run:015-01 -->
```python
# Explicit rule: a_n = 3 + 2n, for n = 0, 1, 2, 3.
for n in range(4):
    a_n = 3 + 2 * n
    print("explicit   index", n, "term", a_n)

# Recurrence: a_0 = 3, then a_(n+1) = a_n + 2.
a = 3
for n in range(4):
    print("recurrence index", n, "term", a)
    a = a + 2
print("after the loop the name a holds", a)

# The same update rule with a different initial condition.
a = 10
for n in range(4):
    print("other start index", n, "term", a)
    a = a + 2
```
<!-- out:015-01 -->
```text
explicit   index 0 term 3
explicit   index 1 term 5
explicit   index 2 term 7
explicit   index 3 term 9
recurrence index 0 term 3
recurrence index 1 term 5
recurrence index 2 term 7
recurrence index 3 term 9
after the loop the name a holds 11
other start index 0 term 10
other start index 1 term 12
other start index 2 term 14
other start index 3 term 16
```

- `for n in range(4):` runs the indented lines four times. `range(4)` supplies 0, 1, 2, 3 in order, and the name `n` holds the current one. Say: "for n in range four".
- `a_n = 3 + 2 * n` evaluates the right side with the current `n` and binds the name `a_n` to the result. The underscore is part of this one name. Python also supports subscripting: `a[n]` selects the item at index n from a sequence named `a`, while `a_n` is an independent name. Say: "assign three plus two times n to a underscore n".
- `print("explicit   index", n, "term", a_n)` displays its four arguments separated by spaces.
- `a = 3` is the initial condition `a_0 = 3`. After it, `a` holds 3.
- In the second loop, `print(...)` comes first, so it shows the term for the current index. Then `a = a + 2` is the update rule. The right side `a + 2` is evaluated with the old value of `a`, and then the name `a` is rebound to the new value. Say: "a becomes a plus two". Do not say "a equals a plus two": as a mathematical equation that would be false.
- `print("after the loop the name a holds", a)` shows 11. The loop updated `a` four times (3 → 5 → 7 → 9 → 11) but printed before each update, so 11 is `a_4`, a term that was computed and never printed. This off-by-one detail comes back in the section on tracing.
- The third loop starts at `a = 10` and applies the same update. The output 10, 12, 14, 16 is a different sequence with the same update rule. The initial condition selected it.

#### Idea 4: arithmetic and geometric sequences

**Say it aloud.** `a_(n+1) − a_n = d`: "a sub the quantity n plus one, minus a sub n, equals d", meaning "each term minus the term before it gives the same number d, the common difference". `a_(n+1) = r a_n`: "a sub the quantity n plus one equals r times a sub n", meaning "each term is the term before it multiplied by the same number r, the common ratio". `a_n = a_0 r^n`: "a sub n equals a sub zero times r to the n", meaning "start at a sub zero and multiply by r, n times".

**How to think about it.** To classify a list of numbers, run two tests. Subtract neighbours: if every difference is the same, the list is arithmetic. Divide neighbours (when no term is zero): if every quotient is the same, the list is geometric. For 80, 40, 20, 10 the differences are −40, −20, −10 (not constant) and the quotients are 1/2, 1/2, 1/2 (constant). So it is geometric with r = 1/2. A list can fail both tests: 1, 4, 9, 16 has differences 3, 5, 7 and quotients 4, 9/4, 16/9. What is NOT being said: "geometric" does not mean "growing". With `|r| < 1`, each nonzero term shrinks in size on the next step. If r = 0, all terms after the first are zero. With r < 0 and a nonzero start, the signs alternate. A zero start stays zero for any r.

**By hand, every step.** Find `a_3` for `a_0 = 80`, `r = 1/2` in two ways.

1. Recurrence: `a_1 = (1/2)×80 = 40`. (Update rule with n=0.)
2. `a_2 = (1/2)×40 = 20`. (Update rule with n=1.)
3. `a_3 = (1/2)×20 = 10`. (Update rule with n=2.)
4. Explicit rule: `a_3 = 80×(1/2)^3`. (Substitute n=3.)
5. `(1/2)^3 = (1/2)×(1/2)×(1/2) = 1/8`. (Definition of a positive integer power, lesson 006.)
6. `80×(1/8) = 80/8 = 10`. (Multiply a whole number by a fraction, lesson 004.)
7. The two routes agree: `a_3 = 10`.

The special case r = 0: the terms are 80, 0, 0, 0. The formula `a_0 r^n` at n=0 would need `0^0`, which mathematics leaves to a convention. The lesson avoids the question by reading the first term directly from the initial condition. Python makes a choice: its documentation says "Python defines `pow(0, 0)` and `0 ** 0` to be `1`", so `80 * 0**0` gives 80 there.

**In Python, line by line.** This snippet uses `fractions.Fraction` from the standard library, so every value is an exact fraction and nothing is rounded.

<!-- run:015-02 -->
```python
from fractions import Fraction

for r in [Fraction(1, 2), Fraction(-1, 2), Fraction(0)]:
    term = Fraction(80)
    shown = []
    for n in range(5):
        shown.append(str(term))
        term = r * term
    print("ratio", r, "terms", shown)

a_0 = Fraction(80)
r = Fraction(1, 2)
print("explicit rule at n = 3:", a_0 * r**3)
print("ratio of neighbours:", Fraction(40) / Fraction(80), Fraction(20) / Fraction(40))
print("difference of neighbours:", 40 - 80, 20 - 40)
```
<!-- out:015-02 -->
```text
ratio 1/2 terms ['80', '40', '20', '10', '5']
ratio -1/2 terms ['80', '-40', '20', '-10', '5']
ratio 0 terms ['80', '0', '0', '0', '0']
explicit rule at n = 3: 10
ratio of neighbours: 1/2 1/2
difference of neighbours: -40 -20
```

- `from fractions import Fraction` makes the name `Fraction` available. `Fraction(1, 2)` is the exact number one half.
- `for r in [Fraction(1, 2), Fraction(-1, 2), Fraction(0)]:` runs the indented block three times, with `r` holding each ratio in turn. The square brackets make a **list**, an ordered collection of values.
- `term = Fraction(80)` is the initial condition. `shown = []` binds `shown` to an empty list that will collect text for printing.
- `shown.append(str(term))` adds one item to the end of the list. `str(term)` converts the fraction to text such as `'40'`, so the printed list is easy to read. Say: "append the string of term to shown".
- `term = r * term` is the update rule `a_(n+1) = r a_n`. Say: "term becomes r times term".
- The three printed lines show halving, alternating signs for r = −1/2, and the r = 0 case where every term after the first is zero.
- `a_0 * r**3` is the explicit rule at n=3. `**` is Python's power operator. The output 10 matches step 6 above.
- The last two lines run the two classification tests on 80, 40, 20: the quotients are both 1/2 and the differences are −40 and −20.

**Common mistake.** Reading a subscript as multiplication, and forgetting the start index. Both are run here.

<!-- run:015-03 -->
```python
a = [80, 40, 20, 10]           # a[0], a[1], a[2], a[3]

print("a_3, the term at index 3:", a[3])
print("a_0 times 3, a different number:", a[0] * 3)
print("the list times 3 in Python:", a * 3)

start_at_zero = []
for n in range(0, 4):
    start_at_zero.append(3 + 2 * n)
start_at_one = []
for n in range(1, 5):
    start_at_one.append(3 + 2 * n)
print("3 + 2n with n from 0:", start_at_zero)
print("3 + 2n with n from 1:", start_at_one)
```
<!-- out:015-03 -->
```text
a_3, the term at index 3: 10
a_0 times 3, a different number: 240
the list times 3 in Python: [80, 40, 20, 10, 80, 40, 20, 10, 80, 40, 20, 10]
3 + 2n with n from 0: [3, 5, 7, 9]
3 + 2n with n from 1: [5, 7, 9, 11]
```

`a[3]` is the term at index 3, which is 10. The wrong reading "a times 3" gives 240 when a means the first term. Python has its own version of this trap: `a * 3` on a list does not multiply the numbers at all; it repeats the list three times. The last two lines show the start-index mistake. The same formula `3 + 2n` produces 3, 5, 7, 9 when n starts at 0 and 5, 7, 9, 11 when n starts at 1. How to notice: write the index under each term before you calculate, and test the formula at the first index. The repair: always state "for n ≥ 0" or "for n ≥ 1" next to a formula, and use square brackets, not `*`, to select a term in Python.

**Why a researcher cares.** Training changes a model in a sequence of steps. Its **parameters** are adjustable numbers, such as the weights that multiply inputs. A **loss** is a number that measures how wrong its predictions are. The **learning rate** scales an update. An **optimizer** is the rule that computes updates to try to reduce the loss. These terms connect the function and schedule examples of [lesson 008](../01_foundations/008_functions_coordinates_and_lines.md) to a sequence. The model's parameters after step t are written `θ_t` (say “theta sub t”), the loss at step t is `L_t`, and the learning rate at step t is `η_t` (say “eta sub t”). An optimizer gives a recurrence for its state: it computes `θ_(t+1)` from `θ_t`, the current data and any stored quantities such as moving averages. The learning-rate schedule of the Transformer paper is an explicit rule in the step number, and [chapter 10 of the tutorial](../../../tutorial/10_training_and_inference.md) (section 10.5) evaluates it at steps 1, 100, 1,000 and 4,000. That formula counts steps from 1, because at step 0 the factor `step^(−0.5)` would divide by zero. The function `lr_schedule` in [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py) (line 298) says in its first line "step counts from 0" and therefore uses `step + 1` in its warm-up formula. If `step` were used there instead of `step + 1`, the first update would have learning rate zero and would change nothing. This is the start-index mistake above, in real code.

## A sum accumulates terms

The capital Greek sigma denotes summation:

```text
Σ_{k=0}^{3} a_k = a_0+a_1+a_2+a_3.
```

k is the **summation index**. Its name is local to the sum: replacing k by j changes no value. The lower and upper bounds are included, so there are four terms. A sum from k=0 through n−1 has n terms. A sum from k=1 through n also has n terms but may select different values. Counting terms before calculating prevents many mistakes.

For finite sums, distributivity and regrouping give:

```text
Σ_{k=0}^{n-1} (u_k+v_k) = Σ u_k + Σ v_k
Σ_{k=0}^{n-1} c u_k = c Σ u_k
Σ_{k=0}^{n-1} c = nc.
```

In the first two lines the abbreviated sums retain the same bounds. c does not depend on k, which is why it can be taken outside. A changing `c_k` cannot generally be pulled out as one constant. For n=0, the sum over no terms is zero, the **empty sum**. A product over no factors is conventionally one, the **empty product**, so extending an accumulated product does not change its initial identity.

Define `S_n=Σ_{k=0}^{n-1} a_k`. Then `S_0=0` and `S_(n+1)=S_n+a_n`. Notice the different roles: `a_n` is the next term, whereas `S_n` already totals the n earlier terms. A running total and a running term are two pieces of state.

### Step by step: reading sigma notation and using its rules

This section has five ideas: the sigma symbol, counting terms, the three rules for finite sums, the empty sum and empty product, and the running total `S_n`.

#### Idea 1: what `Σ_{k=0}^{3} a_k` tells you to do

**Say it aloud.** Symbol by symbol: "sigma, from k equals zero to three, of a sub k". By meaning: "the sum of a sub k as k runs from zero through three". Then say the expansion: "a sub zero plus a sub one plus a sub two plus a sub three". Say "through three", not "up to three", because "up to" leaves it unclear whether the last index is included. It is included.

**How to think about it.** A sigma expression has four parts. Find each one before you calculate.

1. The **index name** (here k). It is a counter that exists only inside the sum.
2. The **lower bound** (here 0): the first value of the counter.
3. The **upper bound** (here 3): the last value of the counter, included.
4. The **summand** (here `a_k`): the expression that is evaluated once for each value of the counter.

Then ask: what kind of object is the whole expression? A single number. The counter k does not appear in the answer. That is why the lesson says its name is local: `Σ_{k=0}^{3} a_k` and `Σ_{j=0}^{3} a_j` are the same number. What is it NOT? It is not a product, and it is not `a_3` alone.

**By hand, every step.** Evaluate `Σ_{k=0}^{3} a_k` for the sequence `a_k = 3 + 2k`.

1. List the values of the counter: k = 0, 1, 2, 3. (From the bounds; both ends included.)
2. Evaluate the summand at k=0: `a_0 = 3`.
3. Evaluate the summand at k=1: `a_1 = 5`.
4. Evaluate the summand at k=2: `a_2 = 7`.
5. Evaluate the summand at k=3: `a_3 = 9`.
6. Write the sum: `3 + 5 + 7 + 9`.
7. Add the first two: `3 + 5 = 8`.
8. Add the next: `8 + 7 = 15`.
9. Add the last: `15 + 9 = 24`.
10. Check by a different route. Group the outer pair and the inner pair: `(3+9) + (5+7) = 12 + 12 = 24`. (Addition may be regrouped and reordered.)

#### Idea 2: count the terms before you add

**Say it aloud.** "For integers m less than or equal to n, the sum from k equals m through n has n minus m plus one terms." For example: "from two through five is five minus two plus one, four terms".

**How to think about it.** The mistake to guard against is subtracting the bounds and stopping. From 2 through 5 the counter takes the values 2, 3, 4, 5. Subtracting gives `5 − 2 = 3`, which counts the gaps between the values. The values themselves number one more than the gaps: 4. Fence posts and fence panels give the same picture: four posts hold three panels. If n < m, no integer can be both at least m and at most n. This lesson calls that an empty sum, with zero terms and value 0. For example, setting n = 0 in `Σ_{k=0}^{n−1} a_k` gives bounds 0 through −1: no indices. The count for either case is `max(0, n − m + 1)`, where max selects the larger number.

**By hand, every step.**

1. Bounds 0 through 3: `3 − 0 + 1 = 4` terms. Check by listing: 0, 1, 2, 3. Four.
2. Bounds 2 through 5: `5 − 2 + 1 = 4` terms. Check by listing: 2, 3, 4, 5. Four.
3. Bounds 0 through n−1: `(n−1) − 0 + 1 = n` terms. (Subtract zero; then −1 and +1 cancel.)
4. Bounds 1 through n: `n − 1 + 1 = n` terms. (−1 and +1 cancel.)
5. Steps 3 and 4 give the same count but different indices. With `a_k = 3 + 2k` and n=4: indices 0 through 3 select 3, 5, 7, 9 (sum 24), and indices 1 through 4 select 5, 7, 9, 11 (sum 32).

**In Python, line by line.** Plain Python. A list stores the terms, and a loop adds them.

<!-- run:015-04 -->
```python
a = [3, 5, 7, 9]

total = 0
for k in range(0, 4):
    total = total + a[k]
    print("k =", k, "  a_k =", a[k], "  total so far =", total)
print("loop total:", total)
print("built-in sum:", sum(a))

print("terms from 0 through 3:", 3 - 0 + 1, len(range(0, 4)))
print("terms from 2 through 5:", 5 - 2 + 1, len(range(2, 6)))
print("terms from 0 through n-1 with n = 7:", len(range(0, 7)))
print("terms from 1 through n with n = 7:", len(range(1, 8)))
```
<!-- out:015-04 -->
```text
k = 0   a_k = 3   total so far = 3
k = 1   a_k = 5   total so far = 8
k = 2   a_k = 7   total so far = 15
k = 3   a_k = 9   total so far = 24
loop total: 24
built-in sum: 24
terms from 0 through 3: 4 4
terms from 2 through 5: 4 4
terms from 0 through n-1 with n = 7: 7
terms from 1 through n with n = 7: 7
```

- `a = [3, 5, 7, 9]` binds `a` to a list of four terms. `a[0]` is 3 and `a[3]` is 9. Say "a at zero" or "a sub zero".
- `total = 0` starts the accumulator at zero, the value of a sum before any term is added.
- `for k in range(0, 4):` makes `k` take the values 0, 1, 2, 3. The second argument of `range` is a stopping point that is **not** included. The Python tutorial says: "The given end point is never part of the generated sequence". So the mathematical upper bound 3 becomes the Python stopping point 4.
- `total = total + a[k]` adds the current term. Say: "total becomes total plus a at k". The printed trace shows the totals 3, 8, 15, 24, the same partial results as steps 7 to 9 of the hand calculation.
- `sum(a)` is the built-in function that adds the items of a list. It gives 24, the same as the loop.
- The last four lines count terms in two ways: the formula `upper − lower + 1` and `len(range(lower, upper + 1))`. `len` returns the number of items. The translation rule is: **sigma from m through n** becomes **`range(m, n + 1)`**.

**Common mistake.** Translating the upper bound directly into `range`. The target is `Σ_{k=1}^{4} k = 1+2+3+4 = 10`.

<!-- run:015-05 -->
```python
# Target: the sum of k for k = 1 through 4, which is 1 + 2 + 3 + 4 = 10.
wrong = 0
for k in range(1, 4):
    wrong = wrong + k
print("range(1, 4) visits", list(range(1, 4)), "and gives", wrong)

right = 0
for k in range(1, 5):
    right = right + k
print("range(1, 5) visits", list(range(1, 5)), "and gives", right)

also_wrong = 0
for k in range(4):
    also_wrong = also_wrong + k
print("range(4) visits", list(range(4)), "and gives", also_wrong)
```
<!-- out:015-05 -->
```text
range(1, 4) visits [1, 2, 3] and gives 6
range(1, 5) visits [1, 2, 3, 4] and gives 10
range(4) visits [0, 1, 2, 3] and gives 6
```

`range(1, 4)` stops before 4, so the term 4 is missing and the answer is 6. `range(4)` starts at 0 and also stops before 4, and it also gives 6: here the wrong start happens to add zero, so the mistake is the same size. No error message appears in either case, which is why this mistake survives in real code. How to notice: print `list(range(...))` once and compare it with the indices you wrote by hand, or check `len(range(...))` against `max(0, n − m + 1)` for these unit-step ranges. The repair is `range(1, 5)`.

#### Idea 3: three rules for finite sums

**Say it aloud.** First rule: "the sum of u sub k plus v sub k equals the sum of u sub k plus the sum of v sub k", meaning "adding pair by pair gives the same total as adding each list and then adding the two totals". Second rule: "the sum of c times u sub k equals c times the sum of u sub k", meaning "a factor that is the same in every term can be taken outside the sum". Third rule: "the sum of the constant c, n times, is n c".

**How to think about it.** These are not new facts. They are the laws of ordinary addition and multiplication from lessons 002 and 007, written for a list of any length. The first rule is reordering and regrouping an addition. The second is the distributive law `c×p + c×q = c×(p+q)`. The third is the definition of multiplication as repeated addition. The key question for the second rule is: *does c depend on the counter k?* If c is the same number in every term, it comes out. If it changes from term to term (a `c_k`), it does not.

**By hand, every step.** Take `u = (1, 4, 2, 6)`, `v = (10, 20, 30, 40)`, `c = 3`, n = 4.

1. Rule 1, left side. Add pair by pair: `(1+10) + (4+20) + (2+30) + (6+40)`.
2. Evaluate each bracket: `11 + 24 + 32 + 46`.
3. Add: `11 + 24 = 35`; `35 + 32 = 67`; `67 + 46 = 113`.
4. Rule 1, right side. `1+4+2+6 = 13` and `10+20+30+40 = 100`. Then `13 + 100 = 113`. The two sides agree.
5. Rule 2, left side. `3×1 + 3×4 + 3×2 + 3×6 = 3 + 12 + 6 + 18 = 39`.
6. Rule 2, right side. `3×(1+4+2+6) = 3×13 = 39`. The two sides agree.
7. Rule 3. `3 + 3 + 3 + 3 = 12` and `n×c = 4×3 = 12`. The two sides agree.
8. A changing factor. With `w = (1, 2, 3, 4)`: `1×1 + 2×4 + 3×2 + 4×6 = 1 + 8 + 6 + 24 = 39`. There is no single number to take outside: `1×13 = 13`, `2×13 = 26`, `3×13 = 39`, `4×13 = 52`. One of them matches 39, and that is a coincidence of this example, not a rule.

A general argument for rule 2 with n=2, so that every step is visible: `c u_0 + c u_1 = c(u_0 + u_1)` by the distributive law. For three terms, apply it twice: `c u_0 + c u_1 + c u_2 = c(u_0 + u_1) + c u_2 = c(u_0 + u_1 + u_2)`. Each extra term needs one more use of the same law. That "one more use each time" is an induction on the number of terms.

#### Idea 4: the empty sum is 0 and the empty product is 1

**Say it aloud.** "The sum over no terms is zero. The product over no factors is one."

**How to think about it.** Ask what value an accumulator must start from so that the first real term gives the right answer. For a sum, `start + a_0` must equal `a_0`, so the start is 0. For a product, `start × a_0` must equal `a_0`, so the start is 1. Zero is the number that changes nothing under addition; one is the number that changes nothing under multiplication. These conventions keep the rule `S_(n+1) = S_n + a_n` true at n=0 with no special case.

#### Idea 5: the running total `S_n`

**Say it aloud.** `S_n = Σ_{k=0}^{n-1} a_k`: "S sub n equals the sum of a sub k as k runs from zero through n minus one". By meaning: "S sub n is the total of the first n terms". `S_(n+1) = S_n + a_n`: "the total of the first n plus one terms equals the total of the first n terms plus the term at index n".

**How to think about it.** The subscript of S is a *count of terms*, not the index of the last term added. `S_4` adds the four terms with indices 0, 1, 2, 3. Its last index is 3. So `S_n` and `a_n` never overlap: `a_n` is the first term that `S_n` has *not* included. Two pieces of state move forward together: the total so far, and the next term to add.

**By hand, every step.** Build `S_0` to `S_4` for 3, 5, 7, 9.

1. `S_0 = 0`. (Empty sum: no terms added.)
2. `S_1 = S_0 + a_0 = 0 + 3 = 3`. (Recurrence with n=0.)
3. `S_2 = S_1 + a_1 = 3 + 5 = 8`. (Recurrence with n=1.)
4. `S_3 = S_2 + a_2 = 8 + 7 = 15`. (Recurrence with n=2.)
5. `S_4 = S_3 + a_3 = 15 + 9 = 24`. (Recurrence with n=3.)
6. Check: `S_4` is the sum from Idea 1, and that was 24.

**In Python, line by line.** Plain Python plus `math.prod` from the standard library.

<!-- run:015-06 -->
```python
import math

u = [1, 4, 2, 6]
v = [10, 20, 30, 40]
c = 3
n = 4

both = 0
for k in range(n):
    both = both + (u[k] + v[k])
print("sum of (u_k + v_k):", both, "  sum u + sum v:", sum(u) + sum(v))

scaled = 0
for k in range(n):
    scaled = scaled + c * u[k]
print("sum of c*u_k:", scaled, "  c * sum u:", c * sum(u))

constant = 0
for k in range(n):
    constant = constant + c
print("sum of c, n times:", constant, "  n*c:", n * c)

w = [1, 2, 3, 4]
changing = 0
for k in range(n):
    changing = changing + w[k] * u[k]
print("sum of w_k*u_k:", changing)
for k in range(n):
    print("  w_k * sum u with k =", k, "gives", w[k] * sum(u))

print("empty sum:", sum([]), "  empty product:", math.prod([]))

S = [0]
for k in range(n):
    S.append(S[k] + [3, 5, 7, 9][k])
print("running totals S_0..S_4:", S)
```
<!-- out:015-06 -->
```text
sum of (u_k + v_k): 113   sum u + sum v: 113
sum of c*u_k: 39   c * sum u: 39
sum of c, n times: 12   n*c: 12
sum of w_k*u_k: 39
  w_k * sum u with k = 0 gives 13
  w_k * sum u with k = 1 gives 26
  w_k * sum u with k = 2 gives 39
  w_k * sum u with k = 3 gives 52
empty sum: 0   empty product: 1
running totals S_0..S_4: [0, 3, 8, 15, 24]
```

- `import math` makes the standard `math` module available.
- The first loop adds `u[k] + v[k]` pair by pair and gets 113. `sum(u) + sum(v)` gets 113 as well: rule 1.
- The second loop adds `c * u[k]` and gets 39. `c * sum(u)` gets 39: rule 2.
- The third loop adds the constant `c` four times and gets 12, the same as `n * c`: rule 3.
- The fourth loop uses a factor `w[k]` that changes with k. Its total is 39. The four lines printed under it try each `w[k]` as if it were a constant factor outside the sum and give 13, 26, 39, 52: four different answers, so no single one is "the" factored form.
- `sum([])` is the sum of an empty list, 0. `math.prod([])` is the product of an empty list, 1. The documentation of `math.prod` says: "When the iterable is empty, return the start value", and the start value is 1.
- `S = [0]` starts a list with `S_0 = 0`. In the loop, `S[k]` is the total so far and `[3, 5, 7, 9][k]` is the term at index k. `S.append(...)` stores the next total. The printed list `[0, 3, 8, 15, 24]` has five entries, `S_0` through `S_4`, for a sequence of four terms: one more total than terms, because `S_0` exists before any term is added.

**Why a researcher cares.** Almost every quantity reported in machine learning is a sum over an index: a loss summed over the examples of a batch, a gradient summed over examples, an attention output that is a weighted sum over positions. Rule 2 is the reason "the mean loss" and "the summed loss" differ only by the constant factor 1/n, which is the same for every example and can be moved outside. Rule 2 also has a limit that matters: a weight that changes per example cannot be moved outside. Averaging per-batch mean losses when the batches have different sizes treats the changing factor `1/n_b` as if it were constant, and gives a wrong overall mean. The study guide of this course lists exactly that entry for an error log ("averaged batch means with unequal batch sizes"). The running total `S_n` is the cumulative sum that [chapter 18 of the tutorial](../../../tutorial/18_optimization_deep_dive.md) uses when it unrolls an optimizer's moving average into a sum over all earlier gradients.

## Derive the arithmetic sum

For n≥1, list the n terms forward and backward. Each pair sums to the first plus last term:

```text
S_n = a_0 + (a_0+d) + ... + [a_0+(n-1)d]
S_n = [a_0+(n-1)d] + ... + (a_0+d) + a_0
2S_n = n[2a_0+(n-1)d]
S_n = n[2a_0+(n-1)d]/2.
```

For 3, 5, 7, 9, n=4 and d=2, so the sum is `4(6+6)/2=24`. There are four terms but only three increments between the endpoints. For a finite arithmetic sequence, the average term is the midpoint of the first and last terms. That statement does not apply to an arbitrary sequence.

### Step by step: the forward and backward trick for an arithmetic sum

**Say it aloud.** `S_n = n[2a_0 + (n−1)d]/2`: symbol by symbol, "S sub n equals n times the quantity two a sub zero plus the quantity n minus one times d, all divided by two". By meaning: "the number of terms times the sum of the first and last terms, all divided by two". The second reading is the one to remember, because `2a_0 + (n−1)d` is `a_0 + [a_0 + (n−1)d]`, the first term plus the last term. A third reading with the same value: "the number of terms times the average of the first and last term". How NOT to say it: "n times first plus last over two" without a pause. That can be heard as `n×first + last/2`. Say "n times the quantity first plus last, all divided by two".

**How to think about it.**

1. *What kind of object is this?* A formula for one number, the sum of n terms of an arithmetic sequence.
2. *What are its inputs?* Three numbers: the first term `a_0`, the common difference d, and the number of terms n.
3. *What does it require?* The terms must be arithmetic (constant difference). The derivation below uses that hypothesis in exactly one place, marked there.
4. *What is the smallest example?* n=1: one term, and the formula gives `1×[2a_0 + 0]/2 = a_0`. Correct.
5. *What is the idea?* The terms rise by d going forward and fall by d going backward. So when you add the forward list to the backward list, position by position, the rise and the fall cancel and every pair has the same total.
6. *What is it NOT saying?* It does not say "the average of any list is the midpoint of its ends". That is true for an arithmetic sequence and false in general: 1, 2, 10 has average 13/3 and midpoint 11/2.

**By hand, every step.** First with the numbers 3, 5, 7, 9 (so `a_0=3`, d=2, n=4).

1. Write the sum forward: `S = 3 + 5 + 7 + 9`.
2. Write the same sum backward: `S = 9 + 7 + 5 + 3`. (Addition may be reordered, so this is the same number S.)
3. Add the two equations. Left sides: `S + S = 2S`. Right sides, position by position: `(3+9) + (5+7) + (7+5) + (9+3)`. (Adding equals to equals; then regrouping.)
4. Evaluate each pair: `12 + 12 + 12 + 12`.
5. Four equal pairs: `2S = 4×12 = 48`. (Repeated addition is multiplication.)
6. Divide both sides by 2: `S = 24`. (Divide both sides by the nonzero number 2.)
7. Check by a different route: add directly, `3+5 = 8`, `8+7 = 15`, `15+9 = 24`.

Now the same steps with symbols, for any n ≥ 1.

1. Forward: the term in position j (counting positions j = 0, 1, …, n−1) is `a_0 + jd`. (Explicit rule of an arithmetic sequence. **This is where the hypothesis "arithmetic" is used.**)
2. Backward: the term in position j of the reversed list is the forward term with index `n−1−j`, which is `a_0 + (n−1−j)d`. (Reversing a list of n items sends position j to position n−1−j.)
3. Add the two terms in position j: `[a_0 + jd] + [a_0 + (n−1−j)d]`.
4. Collect the two `a_0`: `2a_0 + jd + (n−1−j)d`. (Reorder the addition.)
5. Factor d from the last two terms: `2a_0 + [j + (n−1−j)]d`. (Distributive law.)
6. Simplify the bracket: `j + n − 1 − j = n − 1`. (j and −j cancel.) So the pair total is `2a_0 + (n−1)d`, and j has disappeared: every position gives the same total.
7. There are n positions, so `2S_n = n[2a_0 + (n−1)d]`. (Add n equal numbers.)
8. Divide both sides by 2: `S_n = n[2a_0 + (n−1)d]/2`. (Divide both sides by the nonzero number 2.)
9. Check with the numbers: `4×[2×3 + 3×2]/2 = 4×[6 + 6]/2 = 4×12/2 = 48/2 = 24`. It matches.

The count `n − 1` in the formula is the number of increments between the first and last term. Four terms have three increments between them. The last term is therefore `a_0 + (n−1)d = 3 + 3×2 = 9`, not `3 + 4×2 = 11`.

**Picture.** Look first at row 1. The plain blue bar has length 3 (the first term) and the hatched orange bar beside it has length 9 (the last term). Together they reach 12. Now move your eye down the rows: the blue bars grow 3, 5, 7, 9 (the sum forward) and the orange bars shrink 9, 7, 5, 3 (the same sum backward), and every row ends at 12. The horizontal axis is length in units, and each row is one term. Conclude: two copies of the sum fill a rectangle that is 4 rows by 12 units, area 48. One copy is half of it, 24. The colours are also marked by hatching, so the picture reads the same in grey.

![Four rows of bars. Each row has a plain blue bar of length 3, 5, 7 or 9 followed by a hatched orange bar of length 9, 7, 5 or 3, so that every row has total length 12.](../../figures/015_arithmetic_pairing.png)

**In Python, line by line.** Plain Python, then `Fraction` for an exact check over many cases.

<!-- run:015-07 -->
```python
a_0 = 3
d = 2
n = 4

forward = []
for k in range(n):
    forward.append(a_0 + k * d)
backward = list(reversed(forward))
print("forward :", forward)
print("backward:", backward)

pairs = []
for k in range(n):
    pairs.append(forward[k] + backward[k])
print("pairs   :", pairs)
print("2*S_n =", sum(pairs), "  n*(2*a_0+(n-1)*d) =", n * (2 * a_0 + (n - 1) * d))
print("S_n by loop:", sum(forward), "  S_n by formula:", n * (2 * a_0 + (n - 1) * d) // 2)
print("average term:", sum(forward) / n, "  midpoint of first and last:", (forward[0] + forward[-1]) / 2)

from fractions import Fraction
checked = 0
for a_0 in [3, -7, 0, Fraction(1, 3)]:
    for d in [2, -3, 0, Fraction(5, 2)]:
        for n in range(0, 8):
            by_loop = sum(a_0 + k * d for k in range(n))
            by_formula = Fraction(n) * (2 * a_0 + (n - 1) * d) / 2
            assert by_loop == by_formula
            checked = checked + 1
print("cases where loop and formula agree:", checked)

other = [1, 2, 10]
print("not arithmetic:", other, " average", Fraction(sum(other), 3), " midpoint", Fraction(1 + 10, 2))
```
<!-- out:015-07 -->
```text
forward : [3, 5, 7, 9]
backward: [9, 7, 5, 3]
pairs   : [12, 12, 12, 12]
2*S_n = 48   n*(2*a_0+(n-1)*d) = 48
S_n by loop: 24   S_n by formula: 24
average term: 6.0   midpoint of first and last: 6.0
cases where loop and formula agree: 128
not arithmetic: [1, 2, 10]  average 13/3  midpoint 11/2
```

- `forward.append(a_0 + k * d)` builds the terms with the explicit rule. After the loop `forward` is `[3, 5, 7, 9]`.
- `backward = list(reversed(forward))` makes a new list with the same items in the opposite order. `reversed` produces the items from last to first, and `list(...)` collects them.
- The second loop adds position by position: `forward[k] + backward[k]`. Every pair is 12, as in step 4 by hand.
- `sum(pairs)` is `2S`, which is 48, and it equals `n * (2 * a_0 + (n - 1) * d)`.
- `//` is integer division. Here 48 divided by 2 is exactly 24, so nothing is lost.
- `forward[-1]` is the last item of a list: the index −1 counts from the end. The average term and the midpoint of the first and last terms are both 6.0.
- The three nested loops try 4 first terms, 4 differences and 8 values of n (0 through 7): `4×4×8 = 128` cases. `sum(a_0 + k * d for k in range(n))` adds the expression for each k; this compact form is called a generator expression, and it does the same work as the accumulator loop above. `assert` stops the program with an error if the comparison is false. The program reached the last line, so the loop and the formula agreed in all 128 cases, including negative differences, a zero difference, fractions and n=0 (where both give 0).
- The last line is the counterexample from the list above: 1, 2, 10 is not arithmetic, its average is 13/3, and the midpoint of its ends is 11/2.

A run over 128 cases is evidence, not a proof. The symbolic derivation above is what covers every n. The run protects against a slip in copying the formula.

**Common mistake.** Using the number of increments where the number of terms is needed.

<!-- run:015-08 -->
```python
first = 3
last = 9
d = 2

increments = (last - first) // d
terms = increments + 1
print("increments between the endpoints:", increments)
print("number of terms:", terms)
print("wrong, uses the increment count:", increments * (first + last) // 2)
print("right, uses the term count:", terms * (first + last) // 2)
print("direct check:", 3 + 5 + 7 + 9)
```
<!-- out:015-08 -->
```text
increments between the endpoints: 3
number of terms: 4
wrong, uses the increment count: 18
right, uses the term count: 24
direct check: 24
```

From 3 to 9 in steps of 2 there are `(9−3)/2 = 3` increments and therefore 4 terms. Using 3 as the term count gives 18, and the true sum is 24. How to notice: test the formula on a list short enough to add in your head. The repair: when d ≠ 0 and last is a term reached from first by a nonnegative whole number of steps, the number of terms is `(last − first)/d + 1`. Check that the quotient is a nonnegative integer before using it; `//` alone would hide a fractional quotient. For d = 0, every term is the same, so the endpoints do not tell you the count. You must be given it separately.

**Why a researcher cares.** The same pairing argument gives `0 + 1 + 2 + … + (n−1) = n(n−1)/2`, the number of unordered pairs of different items among n items. For large n that is close to half of `n²`. Self-attention compares every position with every position, `n²` scores in all, and this square growth is the cost that [chapter 25 of the tutorial](../../../tutorial/25_efficient_attention_and_ssms.md) measures and calls the quadratic wall. A second use: a linear learning-rate warm-up is an arithmetic sequence, and the total of the learning rates over the warm-up steps is an arithmetic sum. The formula gives the total of the learning rates. To bound distance traveled, you also need the update rule and a bound on the gradients. For one weight w, the **gradient** g is the signed slope of the loss near that weight; plain gradient descent subtracts the learning rate times that slope.

**By hand, every step.** For a scalar weight, assume nonnegative learning rates `η_t` and a bound `|g_t| ≤ M` at every step. Read η as “eta”.

1. The update is `w_(t+1) = w_t − η_t g_t`. Subtract `w_t`: `w_(t+1) − w_t = −η_t g_t`.
2. Take absolute values: the step distance is `η_t |g_t|`, because `η_t ≥ 0`.
3. Apply the gradient bound: `η_t |g_t| ≤ η_t M`.
4. Sum over the warm-up steps: total distance is at most `M Σ η_t`. The sum of rates alone is not a distance bound.
5. Check with rates 1 and 2. Their total is 3. Gradients of magnitude 1 give distance 3; gradients of magnitude 10 give distance 30.

**In Python, line by line.** This plain-Python loop measures each step before replacing the old weight.

<!-- run:015-27 -->
```python
rates = [1, 2]
print("total learning rate:", sum(rates))
for gradient in [1, 10]:
    w = 0
    distance = 0
    for rate in rates:
        new_w = w - rate * gradient
        distance = distance + abs(new_w - w)
        w = new_w
    print("gradient magnitude:", abs(gradient), " distance traveled:", distance)
```
<!-- out:015-27 -->
```text
total learning rate: 3
gradient magnitude: 1  distance traveled: 3
gradient magnitude: 10  distance traveled: 30
```

`new_w` applies gradient descent. `abs(new_w - w)` is the distance of that step, and `distance` accumulates it. Both runs use the same rates; only the gradient changes.

## Derive the geometric sum

Let `G_n=1+r+...+r^(n-1)` for n≥1. Multiply by r and subtract:

```text
G_n  = 1 + r + r² + ... + r^(n-1)
rG_n =     r + r² + ... + r^(n-1) + r^n
(1-r)G_n = 1-r^n.
```

If r≠1, division gives `G_n=(1-r^n)/(1-r)`. Multiplying by a starting value a gives the sum `aG_n`. If r=1, every term is one, so `G_n=n`; the quotient formula divides by zero and must not be used. If n=0, the empty sum is zero and should be handled directly where powers such as `0^0` would otherwise appear.

For `a=80`, r=1/2, and n=4, the sum is `80(1-1/16)/(1/2)=150`. The next term is five, so five terms sum to 155. The total is not the final term multiplied by the number of terms; multiplying one term by the term count is guaranteed for a constant sequence but does not generally sum a varying sequence.

### Step by step: multiply, shift and subtract

**Say it aloud.** `G_n = 1 + r + … + r^(n−1)`: "G sub n equals one plus r, and so on, through r to the power of the quantity n minus one". By meaning: "the sum of the first n powers of r, starting from the zeroth power". `G_n = (1 − r^n)/(1 − r)`: symbol by symbol, "G sub n equals the quantity one minus r to the n, divided by the quantity one minus r, for r not equal to one". By meaning: "one minus the first power that was left out, divided by one minus the ratio". How NOT to say it: "one minus r to the n over one minus r" with no pauses, which a listener cannot group. Say "the quantity … divided by the quantity …". Also avoid "r to the n minus one": it does not say where the exponent ends. Read `r^(n−1)` as "r to the power of the quantity n minus one" and `r^n − 1` as "r to the n, then subtract one". The dots abbreviate n terms: for n = 1 the sum is just 1, and for n = 2 it is just `1 + r`. Throughout the mathematical derivation the first term is the literal number 1, including when r = 0; no value for `0^0` is needed.

**How to think about it.**

1. *What kind of object is this?* `G_n` is one number for each pair (r, n).
2. *What is fixed and what varies?* Inside the sum, r is fixed and the exponent k runs from 0 through n−1. There are n terms. The highest exponent is n−1, not n.
3. *What is the idea?* Multiplying every term by r turns each term into the next one. So `rG_n` is the same list shifted by one place. Subtracting a list from its shifted copy cancels everything that the two share, which is everything except the first term of one and the last term of the other.
4. *What would break it?* r = 1. Then `1 − r = 0`, and the last step, a division by `1 − r`, is not allowed. The equation before the division, `(1−r)G_n = 1 − r^n`, is still true at r=1: it reads `0 = 0`. It is true and it tells you nothing about `G_n`. For r=1 use the direct sum: n terms, each equal to 1, total n.
5. *What is the smallest example?* n=1: `G_1 = 1` and the formula gives `(1 − r)/(1 − r) = 1`. n=2: `G_2 = 1 + r` and the formula gives `(1 − r²)/(1 − r)`. Since `1 − r² = (1−r)(1+r)` (difference of squares, lesson 011), the quotient is `1 + r`.
6. *What is it NOT saying?* It is not a formula for a sum that starts at `r^1`. That sum is `r G_n`. Check the first term every time.

**By hand, every step.** First with numbers: r = 1/2, n = 4.

1. Write the sum: `G = 1 + 1/2 + 1/4 + 1/8`. (Powers `(1/2)^0` to `(1/2)^3`.)
2. Multiply both sides by 1/2: `(1/2)G = 1/2 + 1/4 + 1/8 + 1/16`. (Distributive law: every term is halved.)
3. Subtract the second equation from the first. Left side: `G − (1/2)G = (1 − 1/2)G = (1/2)G`. (Factor G.)
4. Right side: `(1 + 1/2 + 1/4 + 1/8) − (1/2 + 1/4 + 1/8 + 1/16)`. The terms 1/2, 1/4 and 1/8 appear in both brackets and cancel. What is left is `1 − 1/16`.
5. Evaluate: `1 − 1/16 = 16/16 − 1/16 = 15/16`. So `(1/2)G = 15/16`.
6. Divide both sides by 1/2, which is the same as multiplying by 2: `G = 15/8`. (Divide both sides by the nonzero number 1/2.)
7. Check by a different route: common denominator 8. `1 = 8/8`, `1/2 = 4/8`, `1/4 = 2/8`, `1/8 = 1/8`. The sum is `(8+4+2+1)/8 = 15/8`. It matches.
8. With the starting value 80: `80×15/8 = 10×15 = 150`. Direct check: `80 + 40 + 20 + 10 = 150`.

Now with symbols, for n ≥ 1.

1. `G_n = 1 + r + r² + … + r^(n−1)`. (Definition.)
2. Multiply both sides by r: `rG_n = r + r² + … + r^(n−1) + r^n`. (Distributive law; `r×r^k = r^(k+1)` by the product rule for powers, lesson 006.)
3. Subtract: `G_n − rG_n = 1 − r^n`. (The terms `r, r², …, r^(n−1)` are in both lists and cancel. From the first list 1 remains. From the second list `r^n` remains, with a minus sign.)
4. Factor the left side: `(1 − r)G_n = 1 − r^n`. (Distributive law.) This line is true for every r, including r = 1.
5. If r ≠ 1, divide both sides by `1 − r`: `G_n = (1 − r^n)/(1 − r)`. (Divide both sides by a nonzero number. **This is where the hypothesis r ≠ 1 is used**, and it is the only place.)
6. If r = 1: every term of the sum is `1^k = 1`, and there are n of them, so `G_n = n`.

Why may step 3 be trusted for every n and not only n=4? The cancellation removes the terms that both lists share, however many there are. The lesson's Checkpoint asks you to explain this difference between testing n=4 and the symbolic subtraction; a formal version is an induction on n (see the practice problems).

**Picture.** Look first at the bar from 0 to 150. It is cut into four pieces of lengths 80, 40, 20 and 10, each marked with its own colour and its own pattern. The horizontal axis is the running total after each term, so the tick marks 80, 120, 140, 150 are the partial sums. Then look at the dashed box from 150 to 160: its length is 10, the same as the last piece. Each term covers exactly half of the gap that remained before it. Conclude: after n terms the gap to 160 is `160×(1/2)^n`. That is 10 after four terms, and it is never zero for any finite n.

![A horizontal bar from 0 to 150 cut into pieces of length 80, 40, 20 and 10, followed by a dashed empty box of length 10 that ends at a vertical line marked 160, the limit.](../../figures/015_geometric_bar.png)

**Moving picture.** [Geometric sums: add a bar, shrink the tail](../../viz/pages/015_geometric_series.html) Watch 80, 40, 20 and 10 join into a total of 150, with a tail of 10 to the limit 160. Change the ratio to compare convergence, alternating sums and divergence. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a ratio slider, a term-count slider, a first-term choice and a tail switch, 2 questions to answer before you look, and a Python program that prints the same numbers. Add the four terms and compute 80 × (1/2)⁴/(1 − 1/2) by hand first.

**In Python, line by line.** `Fraction` keeps every value exact.

<!-- run:015-09 -->
```python
from fractions import Fraction

r = Fraction(1, 2)
n = 4

G_terms = []
for k in range(n):
    G_terms.append(r**k)
rG_terms = []
for k in range(n):
    rG_terms.append(r * G_terms[k])
print("terms of G_n  :", [str(t) for t in G_terms])
print("terms of r*G_n:", [str(t) for t in rG_terms])

G = sum(G_terms)
print("G_n =", G, "  r*G_n =", r * G)
print("G_n - r*G_n =", G - r * G, "  1 - r^n =", 1 - r**n)
print("formula (1 - r^n)/(1 - r) =", (1 - r**n) / (1 - r))
print("80 * G_n =", 80 * G)

checked = 0
for r in [Fraction(2), Fraction(-3), Fraction(1, 3), Fraction(-1, 2), Fraction(0)]:
    for n in range(1, 9):
        by_loop = sum(r**k for k in range(n))
        by_formula = (1 - r**n) / (1 - r)
        assert by_loop == by_formula
        checked = checked + 1
print("cases where loop and formula agree:", checked)

r = Fraction(1)
print("r = 1, direct sum of 4 terms:", sum(r**k for k in range(4)))
try:
    print((1 - r**4) / (1 - r))
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:015-09 -->
```text
terms of G_n  : ['1', '1/2', '1/4', '1/8']
terms of r*G_n: ['1/2', '1/4', '1/8', '1/16']
G_n = 15/8   r*G_n = 15/16
G_n - r*G_n = 15/16   1 - r^n = 15/16
formula (1 - r^n)/(1 - r) = 15/8
80 * G_n = 150
cases where loop and formula agree: 40
r = 1, direct sum of 4 terms: 4
ZeroDivisionError - Fraction(1, 0)
```

- The first loop stores the terms `r**k` for k = 0, 1, 2, 3. The second loop multiplies each stored term by `r`. The two printed lists are the two rows of the derivation: the second row is the first row shifted by one place, with 1/16 added at the end and 1 missing at the start.
- `[str(t) for t in G_terms]` is a **list comprehension**. For each term t in `G_terms`, it computes `str(t)` and puts that text in a new list. The list under it does the same for `rG_terms`. Say: “a list of the string of t, for each t in G terms”.
- `G = sum(G_terms)` is 15/8, and `r * G` is 15/16.
- `G - r * G` is 15/16 and `1 - r**n` is 15/16: the subtraction step, checked.
- `(1 - r**n) / (1 - r)` is the quotient formula: 15/8.
- `80 * G` is 150.
- The nested loops check 5 ratios (2, −3, 1/3, −1/2 and 0) against 8 values of n: 40 cases with no failed `assert`.
- The last block sets r = 1. The direct sum of 4 terms is 4. The quotient formula is placed inside `try:` … `except ZeroDivisionError as e:`. Python tries the indented line under `try`. When it raises the named error, Python runs the lines under `except` instead of stopping, and `e` holds the error. `type(e).__name__` is the name of the error and `e` prints as its message. The message printed here is `Fraction(1, 0)`. It does not show the numerator 0 of your quotient; read the name `ZeroDivisionError` as the information and treat the message text as a detail of the `fractions` module.

**Common mistake.** Two of them, both run here.

<!-- run:015-10 -->
```python
from fractions import Fraction

terms = [80, 40, 20, 10]
print("true sum:", sum(terms))
print("last term times count:", terms[-1] * len(terms))
print("first term times count:", terms[0] * len(terms))

# The quotient formula in floats when r is very close to 1.
r = 1 + 1e-9
n = 3
by_loop = 1 + r + r * r
by_formula = (1 - r**n) / (1 - r)
R = Fraction(r)                      # the exact value of the float r
exact = 1 + R + R * R
print("loop   :", by_loop)
print("formula:", by_formula)
print("exact  :", float(exact))
print("top of the quotient:", 1 - r**n, "  bottom:", 1 - r)
print("error of the loop   :", float(abs(Fraction(by_loop) - exact)))
print("error of the formula:", float(abs(Fraction(by_formula) - exact)))
```
<!-- out:015-10 -->
```text
true sum: 150
last term times count: 40
first term times count: 320
loop   : 3.0000000030000002
formula: 3.0
exact  : 3.0000000030000002
top of the quotient: -3.000000248221113e-09   bottom: -1.000000082740371e-09
error of the loop   : 1.0000001654807488e-18
error of the formula: 3.000000249221113e-09
```

First: multiplying one term by the number of terms. The last term times the count gives 40 and the first term times the count gives 320; the true sum is 150. That shortcut is guaranteed when every term is the same. A varying sequence can match it by coincidence, so it is not a general rule for varying terms. Second: using the quotient formula in floating-point arithmetic when r is very close to 1. A **float** is Python's ordinary decimal-point number type; it keeps about 16 significant digits and rounds every result to fit. With `r = 1 + 1e-9` the direct sum of three terms is `3.0000000030000002`, which matches `float(exact)`, the exact fraction rounded to a float. It does not equal the exact fraction: the printed loop error is about `1.0e-18`. The quotient formula returns `3.0`. Its error is about `3e-09`, so it is right to only about 9 significant digits, where the loop is right to all 16. The reason is printed on the next line. The top `1 - r**n` and the bottom `1 - r` are both tiny differences of numbers near 1, and each subtraction keeps only the few digits that survived rounding. Subtracting two nearly equal rounded numbers is called **cancellation**. How to notice: compare the formula with a direct loop on a small n. The repair: for r near 1 add the terms directly, or use exact fractions.

**Why a researcher cares.** Adam's exponential moving average uses geometric weights. Adam's first moving average is `m_t = β m_(t−1) + (1−β) g_t` (line 218 of [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py)). For 0 ≤ β < 1, a constant gradient g and `m_0 = 0`, unrolling gives `m_t = (1−β) g (1 + β + … + β^(t−1))`, and the geometric sum turns the bracket into `(1 − β^t)/(1 − β)`. The factor `(1−β)` cancels and `m_t = g(1 − β^t)`. So the average is too small by the factor `1 − β^t`, and Adam divides by exactly that factor (line 221 of the same file). [Chapter 18 of the tutorial](../../../tutorial/18_optimization_deep_dive.md), part (d), writes this derivation in one line and names the geometric series. The geometric sum explains the correction of the first average. The update size also depends on the second average and the denominator below. Read β as “beta”.

**By hand, every step.** Adam keeps a second average v of the squared gradients. Take zero initial averages, `0 ≤ β1, β2 < 1`, a positive number ε (say “epsilon”) to keep the denominator nonzero, and no weight decay (no extra term that shrinks the weight). For one weight with first gradient g:

1. First averages: `m_1 = (1−β1)g` and `v_1 = (1−β2)g²`.
2. Divide by their correction factors: `m̂_1 = g` and `v̂_1 = g²`. Read the hat as “corrected”.
3. The code subtracts `η m̂_1/(√v̂_1 + ε)`. Since `√(g²) = |g|`, the first change is `−ηg/(|g| + ε)`.
4. Its magnitude is `η|g|/(|g| + ε)`. It is approximately η when `|g|` is much larger than ε; it is not exactly η.
5. With `g = ε = 10^(−8)` and `η = 1/10`, the magnitude is `(1/10)×ε/(2ε) = 1/20 = 0.05`. With g = 0 it is zero.

These are the two corrections and the update in [Adam, Algorithm 1](https://arxiv.org/pdf/1412.6980), page 2, and in the cited `adam_step` function. The geometric-sum argument alone does not determine an Adam update.

**In Python, line by line.** Exact fractions isolate the formula from floating-point rounding.

<!-- run:015-28 -->
```python
from fractions import Fraction

eta = Fraction(1, 10)
epsilon = Fraction(1, 10**8)
beta1, beta2 = Fraction(9, 10), Fraction(999, 1000)
for g in [epsilon, Fraction(0)]:
    m1 = (1 - beta1) * g
    v1 = (1 - beta2) * g * g
    m_hat = m1 / (1 - beta1)
    v_hat = v1 / (1 - beta2)
    assert v_hat == g * g
    change = -eta * m_hat / (abs(g) + epsilon)
    print("g:", g, " corrected first average:", m_hat)
    print("corrected squared-gradient average:", v_hat)
    print("first update magnitude:", abs(change), " learning rate:", eta)
```
<!-- out:015-28 -->
```text
g: 1/100000000  corrected first average: 1/100000000
corrected squared-gradient average: 1/10000000000000000
first update magnitude: 1/20  learning rate: 1/10
g: 0  corrected first average: 0
corrected squared-gradient average: 0
first update magnitude: 0  learning rate: 1/10
```

`m1` and `v1` start from zero averages. The next two lines divide out the correction factors. The assertion checks `v_hat = g²`, so `abs(g)` is its square root. `change` includes ε; the two printed magnitudes differ from the learning rate.

## Infinite sums are limits of finite sums

An **infinite series** denotes the limit of its partial sums if that limit exists as a finite real number. It is not an instruction to finish infinitely many additions. For real r with `|r|<1`, powers r^n approach zero as n increases. The finite geometric formula therefore gives:

```text
Σ_{k=0}^{∞} a r^k = a/(1-r).
```

Calculus will define limits precisely and justify the power limit. Here the geometric formula shows what assumption is needed and what finite remainder it predicts. After n terms, for `|r|<1`, the omitted tail is `a r^n/(1-r)`; its absolute value measures the error in truncating the sum.

For a=80 and r=1/2, the limit is 160, but four terms give only 150; the remaining tail is ten. Negative r can make partial sums alternate around the limit. With a=1 and r=−1/2, the limit is 2/3. With r=−1, partial sums alternate between one and zero and have no limit. With a≠0 and `|r|≥1`, the geometric series does not converge. The exceptional zero sequence has sum zero regardless of r when terms are defined directly as zero.

### Step by step: partial sums, limits and tails

**Say it aloud.** `Σ_{k=0}^{∞} a r^k = a/(1−r)`: symbol by symbol, "the sum from k equals zero to infinity of a times r to the k equals a divided by the quantity one minus r, for absolute value of r less than one". By meaning: "the partial sums of this geometric series approach a over one minus r". How NOT to say it: "if you add infinitely many terms you get a over one minus r". Nobody adds infinitely many terms. The symbol ∞ on top of the sigma is not a number that k reaches; it says "take the limit of the finite sums". `|r| < 1` is read "the absolute value of r is less than one", meaning r lies strictly between −1 and 1.

**How to think about it.**

1. *What kind of object is this?* The left side is a **limit**: one number that a sequence of numbers (the partial sums `S_1, S_2, S_3, …`) gets close to and stays close to. A working description for this lesson: the limit is L if the gap `|S_n − L|` can be made smaller than any positive tolerance you choose by taking n large enough, and it stays smaller for every larger n. Lessons 037 and 038 make this precise.
2. *What sequence are we looking at?* Not the terms `a r^k`. The partial sums. There are two sequences in play: the terms 80, 40, 20, 10, … and the partial sums 80, 120, 140, 150, …. Asking "does the series converge?" is a question about the second one.
3. *What is the hypothesis?* `|r| < 1`. It is used in one place: to say that `r^n` approaches 0. For r = 1/2 the powers are 1/2, 1/4, 1/8, …. For r = 2 they are 2, 4, 8, … and do not approach 0. For r = −1 they are −1, 1, −1, … and do not approach 0.
4. *What does the finite formula say?* For r ≠ 1, `S_n = a(1 − r^n)/(1 − r)`. Split the fraction: `S_n = a/(1−r) − a r^n/(1−r)`. The first part does not depend on n. The second part is the **tail**: what is still missing after n terms.
5. *What would break it?* `|r| ≥ 1` with a ≠ 0. Then the terms do not shrink toward zero, and the partial sums cannot settle. Here is the missing link: the earlier rule `S_(n+1) = S_n + a_n` gives `a_n = S_(n+1) − S_n`. If both partial sums approached a finite limit L, their difference would approach `L − L = 0`. More explicitly, `|a_n| ≤ |S_(n+1) − L| + |S_n − L|`, and both gaps would become arbitrarily small. Thus terms tending to zero are necessary for a series to converge; that condition alone does not prove convergence.
6. *What is it NOT saying?* It does not say that any partial sum equals the limit. With a = 80 and r = 1/2, every partial sum is below 160.

**By hand, every step.** Take a = 80, r = 1/2.

1. The limit: `a/(1−r) = 80/(1 − 1/2)`. (Substitute.)
2. `1 − 1/2 = 1/2`. (Subtract fractions.)
3. `80/(1/2) = 80×2 = 160`. (Dividing by a fraction is multiplying by its reciprocal, lesson 004.)
4. The tail after n=4 terms: `a r^n/(1−r) = 80×(1/2)^4/(1/2)`. (Substitute.)
5. `(1/2)^4 = 1/16`. (Power of a fraction.)
6. `80×(1/16) = 5`. (80 divided by 16.)
7. `5/(1/2) = 5×2 = 10`. (Reciprocal again.) The tail is 10.
8. Check by a different route: the partial sum is `80+40+20+10 = 150`, and `160 − 150 = 10`. It matches.

How many terms are needed before the tail is below 0.001? This uses the logarithms of lesson 014.

1. The tail after n terms is `160×(1/2)^n`. (From steps 4 to 7 with n left as a symbol: `80×(1/2)^n×2`.)
2. Require `160×(1/2)^n < 0.001`.
3. Divide both sides by 160: `(1/2)^n < 0.001/160`. (Divide by a positive number; the inequality keeps its direction.)
4. Rewrite `(1/2)^n` as `1/2^n` and take reciprocals of both positive sides: `2^n > 160/0.001 = 160000`. (Taking reciprocals of positive numbers reverses the inequality.)
5. Take the base-2 logarithm of both sides: `n > log₂(160000)`. (The base-2 logarithm is increasing, so the direction is kept.)
6. `log₂(160000) ≈ 17.29` (computed below). n is a whole number, so the smallest n is 18.
7. Check: at n=17 the tail is `160/2^17 = 0.00122…`, which is not below 0.001. At n=18 it is `0.00061…`, which is below. So 18 is the first n that works.

The negative ratio. With a = 1 and r = −1/2:

1. Limit: `1/(1 − (−1/2)) = 1/(3/2) = 2/3`. (Subtracting a negative adds; then the reciprocal.)
2. Partial sums: `S_1 = 1`; `S_2 = 1 − 1/2 = 1/2`; `S_3 = 1/2 + 1/4 = 3/4`; `S_4 = 3/4 − 1/8 = 5/8`.
3. Gaps to 2/3: `1 − 2/3 = 1/3`; `1/2 − 2/3 = −1/6`; `3/4 − 2/3 = 1/12`; `5/8 − 2/3 = −1/24`. The sign alternates and the size halves each time. The partial sums jump from one side of the limit to the other and close in on it.

**Picture.** Look first at the left panel. The horizontal axis is n, the number of terms added, and the vertical axis is the partial sum. The round blue markers rise 80, 120, 140, 150, … toward the dashed black line at 160 and stay below it. Then the middle panel: the square green markers jump above and below the dashed line at 2/3, and each jump is half the size of the one before. Then the right panel: the diamond markers alternate between 1 and 0 for ever, and no dashed line is drawn, because no single value is approached. Conclude: "the infinite sum" is the height of the dashed line, when such a line exists. The markers are the things that can actually be computed.

![Three panels of partial sums against the number of terms. Left: points rising toward a dashed line at 160. Middle: points alternating above and below a dashed line at two thirds with shrinking gaps. Right: points alternating between 1 and 0 with no limit line.](../../figures/015_partial_sums.png)

**In Python, line by line.** Exact fractions first.

<!-- run:015-11 -->
```python
from fractions import Fraction

a = Fraction(80)
r = Fraction(1, 2)
limit = a / (1 - r)
print("limit a/(1-r) =", limit)

total = Fraction(0)
term = a
print(" n   S_n          limit - S_n   a*r^n/(1-r)")
for n in range(0, 9):
    gap = limit - total
    tail = a * r**n / (1 - r)
    print(f"{n:2d}   {str(total):12s} {str(gap):13s} {str(tail)}")
    total = total + term
    term = r * term
```
<!-- out:015-11 -->
```text
limit a/(1-r) = 160
 n   S_n          limit - S_n   a*r^n/(1-r)
 0   0            160           160
 1   80           80            80
 2   120          40            40
 3   140          20            20
 4   150          10            10
 5   155          5             5
 6   315/2        5/2           5/2
 7   635/4        5/4           5/4
 8   1275/8       5/8           5/8
```

- `limit = a / (1 - r)` is 160.
- The loop runs n from 0 through 8. At the top of each pass, `total` holds `S_n`, the sum of the first n terms. The gap and the tail are computed *before* the next term is added, so each printed row belongs to one n.
- `gap = limit - total` is what is missing. `tail = a * r**n / (1 - r)` is the formula for what is missing. The last two columns are equal in every row: the formula for the tail is correct for n = 0 through 8.
- The `print` line uses an f-string (lesson 005): `{n:2d}` prints n in a field two characters wide, and `{str(total):12s}` prints the text of `total` padded to 12 characters, so the columns line up.
- `total = total + term` then `term = r * term` moves both pieces of state forward by one step.
- Read down the gap column: 160, 80, 40, 20, 10, 5, 5/2, 5/4, 5/8. Each is half of the one above. It never reaches zero.

The other cases of the lesson, with one helper function:

<!-- run:015-12 -->
```python
from fractions import Fraction

def partial_sums(a, r, count):
    sums = []
    total = Fraction(0)
    term = Fraction(a)
    for n in range(count):
        total = total + term
        term = r * term
        sums.append(total)
    return sums

print("r = -1/2:", [str(s) for s in partial_sums(1, Fraction(-1, 2), 7)])
print("limit 1/(1-r) =", 1 / (1 - Fraction(-1, 2)))
for s in partial_sums(1, Fraction(-1, 2), 7):
    print("   S - 2/3 =", s - Fraction(2, 3))
print("r = -1  :", [str(s) for s in partial_sums(1, Fraction(-1), 7)])
print("r = 2   :", [str(s) for s in partial_sums(1, Fraction(2), 7)])
print("r = 1   :", [str(s) for s in partial_sums(1, Fraction(1), 7)])
print("a = 0, r = 5:", [str(s) for s in partial_sums(0, Fraction(5), 4)])
```
<!-- out:015-12 -->
```text
r = -1/2: ['1', '1/2', '3/4', '5/8', '11/16', '21/32', '43/64']
limit 1/(1-r) = 2/3
   S - 2/3 = 1/3
   S - 2/3 = -1/6
   S - 2/3 = 1/12
   S - 2/3 = -1/24
   S - 2/3 = 1/48
   S - 2/3 = -1/96
   S - 2/3 = 1/192
r = -1  : ['1', '0', '1', '0', '1', '0', '1']
r = 2   : ['1', '3', '7', '15', '31', '63', '127']
r = 1   : ['1', '2', '3', '4', '5', '6', '7']
a = 0, r = 5: ['0', '0', '0', '0']
```

- `def partial_sums(a, r, count):` defines a **function**: a named block of code with inputs. The indented lines run each time the function is called, with `a`, `r` and `count` bound to the values in the call. `return sums` hands the list back to the caller. Say: "define partial sums of a, r and count".
- Inside, the loop is the same accumulator as before, and `sums.append(total)` stores `S_1, S_2, …`.
- r = −1/2: the partial sums 1, 1/2, 3/4, 5/8, 11/16, 21/32, 43/64, and the gaps to 2/3 are 1/3, −1/6, 1/12, −1/24, 1/48, −1/96, 1/192. Alternating sign, halving size, as computed by hand.
- r = −1: the partial sums are 1, 0, 1, 0, …. No limit.
- r = 2: 1, 3, 7, 15, …. They grow without bound. r = 1: 1, 2, 3, 4, …. They also grow without bound.
- a = 0 with r = 5: every term is zero, so every partial sum is zero and the limit is zero. This is the exceptional zero sequence that the lesson mentions: `|r| ≥ 1` breaks convergence only when a ≠ 0.

**Common mistake.** Concluding from a floating-point run that the sum "reaches" its limit.

<!-- run:015-13 -->
```python
import math
from fractions import Fraction

# Floats: the running total is rounded at every step.
total = 0.0
term = 80.0
n = 0
while total != 160.0:
    total = total + term
    term = term / 2
    n = n + 1
print("float total equals 160.0 after", n, "terms")
print("the term that was added last:", term * 2)

# Exact fractions: the same number of terms does not reach 160.
exact = Fraction(0)
term = Fraction(80)
for k in range(n):
    exact = exact + term
    term = term / 2
print("exact total equals 160:", exact == 160)
print("exact gap is 160 / 2**n with n =", n, ":", Fraction(160) - exact == Fraction(160, 2**n))
print("as a float the gap is about", float(Fraction(160) - exact))
print("exact partial sum rounded once:", float(exact))

# How many terms until the tail 160 * (1/2)**n is below 0.001?
print("log2(160000) =", math.log2(160000))
print("tail at n = 17:", float(160 * Fraction(1, 2)**17))
print("tail at n = 18:", float(160 * Fraction(1, 2)**18))
```
<!-- out:015-13 -->
```text
float total equals 160.0 after 53 terms
the term that was added last: 1.7763568394002505e-14
exact total equals 160: False
exact gap is 160 / 2**n with n = 53 : True
as a float the gap is about 1.7763568394002505e-14
exact partial sum rounded once: 159.99999999999997
log2(160000) = 17.28771237954945
tail at n = 17: 0.001220703125
tail at n = 18: 0.0006103515625
```

- `while total != 160.0:` is a **while loop**: it repeats the indented lines as long as the condition is true. `!=` means "is not equal to". Here it stops as soon as the float total equals 160.0.
- It stops after 53 terms. The last term added was about `1.78e-14`. After that, the float total is exactly `160.0`.
- The exact calculation with the same 53 terms does not equal 160. Its gap is exactly `160/2^53`, about `1.78e-14`.
- `float(exact)` rounds the exact 53-term sum only once and prints `159.99999999999997`, the float immediately below 160.0. The loop instead reaches `160.0` because its additions round along the way. Rounding at successive additions and rounding the exact final sum once can give different results. The nonzero exact gap still exists.
- The last three lines are the hand calculation above: `log₂(160000)` is about 17.29, the tail at n=17 is above 0.001 and the tail at n=18 is below.

How to notice: a statement such as "the series reaches its limit after 53 terms" contradicts the tail formula, which is never zero. The repair: say "the partial sum is within the float rounding error of the limit after 53 terms", and when the difference matters, compute it with exact fractions.

**Why a researcher cares.** Training need not converge. For a constant gradient g and fixed `0 ≤ β < 1`, the moving average `m_t = β m_(t−1) + (1−β)g` approaches g; changing gradients require separate analysis. For plain gradient descent with bounded gradients, positive geometrically decaying learning rates have a finite total and bound the total distance traveled, as derived in the warm-up example. That does not show that the loss reaches its minimum (the practice problem uses a gradient of magnitude 1). In reinforcement learning the total of future rewards is weighted by a discount factor γ with `0 ≤ γ < 1`, and a constant reward of 1 has total value `1/(1−γ)`: the infinite geometric series of this section. [Chapter 43 of the tutorial](../../../tutorial/43_rl_for_post_training.md) defines the return as the discounted sum `G_t = Σ_{k=t}^{T} γ^(k−t) r_k` over a finite horizon T, and then explains why it sets γ = 1 for its own experiments. When a paper writes an infinite sum, first check whether its summands really are geometric. If they are, ask for their ratio, whether its absolute value is below one, and the tail after the terms computed. Read γ as “gamma”.

**A check on the training claim.** With β = 1/2, `m_0 = 0`, and gradients alternating +1, −1, the averages begin `1/2, −1/4, 3/8, −5/16`. They do not approach the input mean zero. Two updates give `m_(2k+2) = (1/2)[(1/2)m_(2k) + 1/2] − 1/2 = m_(2k)/4 − 1/4`. The even-step values therefore approach −1/3, the value unchanged by that two-step rule. The next odd-step value approaches `(1/2)(−1/3) + 1/2 = 1/3`. The fixed-point argument in the next section explains these limits.

Loss need not settle either. Take the quadratic loss `L(w) = w²/2`, whose gradient is w (take that derivative as given until lesson 039). With learning rate 3, the rule is `w_new = w − 3w = −2w`. Starting at 1 gives weights 1, −2, 4 and losses 1/2, 2, 8. Each loss is four times the one before, so the loss grows without bound.

**In Python, line by line.** Exact fractions check both examples.

<!-- run:015-29 -->
```python
from fractions import Fraction

beta = Fraction(1, 2)
m = Fraction(0)
for t in range(1, 5):
    g = Fraction(1 if t % 2 else -1)
    m = beta * m + (1 - beta) * g
    print("t:", t, " gradient:", g, " moving average:", m)

# Gradient descent for L(w) = w**2 / 2 has gradient w.
w = Fraction(1)
eta = Fraction(3)
for t in range(3):
    print("step:", t, " weight:", w, " loss:", w * w / 2)
    w = w - eta * w
```
<!-- out:015-29 -->
```text
t: 1  gradient: 1  moving average: 1/2
t: 2  gradient: -1  moving average: -1/4
t: 3  gradient: 1  moving average: 3/8
t: 4  gradient: -1  moving average: -5/16
step: 0  weight: 1  loss: 1/2
step: 1  weight: -2  loss: 2
step: 2  weight: 4  loss: 8
```

`t % 2` selects +1 on odd steps and −1 on even steps. The first loop uses the current gradient in the moving average. The second loop prints the current weight and loss before subtracting three times the gradient. Neither sequence of losses or averages has the convergence claimed for a fixed, shrinking geometric example.

## A recurrence can combine multiplication and addition

Consider `x_(n+1)=r x_n+b`, with a given x_0. Expand a few steps:

```text
x_1 = r x_0+b
x_2 = r² x_0+rb+b
x_3 = r³ x_0+r²b+rb+b.
```

For n≥1 this suggests `x_n=r^n x_0+b Σ_{k=0}^{n-1} r^k`. Substitution into the recurrence verifies the next case, and x_0 supplies the base. For r≠1 the sum formula applies. For r=1 the answer is `x_n=x_0+nb`.

A **fixed point** x* is unchanged by the rule: `x*=r x*+b`. For r≠1 it equals `b/(1-r)`. Subtracting this equality from the update gives `x_(n+1)-x*=r(x_n-x*)`, so the deviation after n≥1 steps is `r^n(x_0-x*)`. At n=0 use the given initial deviation directly, avoiding a power convention when r=0. When `|r|<1`, deviations shrink. This is a first model of convergence in iterative algorithms; nonlinear or changing update rules require separate analysis.

For r=1/2, b=2, and x_0=0, the terms are 0, 2, 3, 7/2, and approach four. Each step halves the remaining distance. Reaching exactly four after a finite number of these exact steps is a different claim from approaching it.

### Step by step: unrolling `x_(n+1) = r x_n + b` and finding where it settles

This section has three ideas: unrolling the recurrence into a formula, the fixed point, and the deviation from the fixed point.

#### Idea 1: unroll the recurrence

**Say it aloud.** `x_(n+1) = r x_n + b`: "x sub the quantity n plus one equals r times x sub n, plus b". By meaning: "to get the next value, scale the current value by r and then add b". `x_n = r^n x_0 + b Σ_{k=0}^{n−1} r^k`: "x sub n equals r to the n times x sub zero, plus b times the sum of r to the k as k runs from zero through n minus one". By meaning: "the starting value has been scaled n times; each of the n added b's has been scaled by however many steps came after it".

**How to think about it.**

1. *What kind of object is this?* A recurrence with two fixed numbers r and b and one initial value `x_0`. The sequence `x_0, x_1, x_2, …` is the output.
2. *What special cases do I already know?* b = 0 gives the geometric sequence `x_n = r^n x_0`. r = 1 gives the arithmetic sequence `x_n = x_0 + nb`. This recurrence contains both.
3. *What is the method?* Substitute the rule into itself and watch the pattern. This is called **unrolling**. A pattern seen in three lines is a guess; the proof is the induction below.
4. *What would break the direct formula?* The sigma expression computes `x_n` without walking through the earlier x values: it is an explicit rule, as defined at the start. Replacing the sum by its evaluated formula gives a **closed form**: a formula with a fixed number of arithmetic operations and powers instead of n recurrence steps. For r ≠ 1 it is `r^n x_0 + b(1 − r^n)/(1 − r)`. For r = 1 use `x_0 + nb`. At n = 0 use the initial value directly.

**By hand, every step.** With symbols first, because the pattern is the point.

1. `x_1 = r x_0 + b`. (Rule with n=0.)
2. `x_2 = r x_1 + b`. (Rule with n=1.)
3. Substitute step 1 into step 2: `x_2 = r(r x_0 + b) + b`.
4. Expand the bracket: `x_2 = r² x_0 + rb + b`. (Distributive law; `r×r = r²`.)
5. `x_3 = r x_2 + b`. (Rule with n=2.)
6. Substitute step 4: `x_3 = r(r² x_0 + rb + b) + b`.
7. Expand: `x_3 = r³ x_0 + r²b + rb + b`. (Distributive law.)
8. Factor b from the last three terms: `x_3 = r³ x_0 + b(r² + r + 1)`. (Distributive law, in reverse.) The bracket is `Σ_{k=0}^{2} r^k`, which is `G_3` of the previous section.

Proof of the general formula by induction, slowed down.

- *To show:* for every n ≥ 1, `x_n = r^n x_0 + b Σ_{k=0}^{n−1} r^k`.
- *May assume:* the rule `x_(n+1) = r x_n + b` for every n ≥ 0.
- *Base case n=1:* the formula reads `x_1 = r x_0 + b×1 = r x_0 + b`, taking the one-term sum as the literal number 1, also when r = 0. That is the rule with n=0. True.
- *Inductive step:* assume the formula at n = m. Then `x_(m+1) = r x_m + b` (rule) `= r[r^m x_0 + b Σ_{k=0}^{m−1} r^k] + b` (hypothesis used here) `= r^(m+1) x_0 + b Σ_{k=0}^{m−1} r^(k+1) + b` (distributive law, and rule 2 for sums to take r inside). The sum `Σ_{k=0}^{m−1} r^(k+1)` is `r + r² + … + r^m`. Adding the final `b = b×1` supplies the missing first term 1. So `x_(m+1) = r^(m+1) x_0 + b(1 + r + … + r^m) = r^(m+1) x_0 + b Σ_{k=0}^{m} r^k`. That is the formula at n = m+1.
- *Conclusion:* the formula holds for every n ≥ 1.

With numbers: r = 1/2, b = 2, `x_0 = 0`.

1. `x_1 = (1/2)×0 + 2 = 0 + 2 = 2`.
2. `x_2 = (1/2)×2 + 2 = 1 + 2 = 3`.
3. `x_3 = (1/2)×3 + 2 = 3/2 + 2 = 3/2 + 4/2 = 7/2`.
4. Check `x_3` with the closed form: `r³ x_0 + b(r² + r + 1) = (1/8)×0 + 2×(1/4 + 1/2 + 1) = 2×(7/4) = 7/2`. It matches.

#### Idea 2: the fixed point

**Say it aloud.** `x* = r x* + b`: "x star equals r times x star plus b". By meaning: "x star is a value that the rule sends to itself". `x* = b/(1−r)`: "x star equals b divided by the quantity one minus r, for r not equal to one". The star is part of the name. It is not multiplication and it is not a power.

**How to think about it.** A fixed point is the answer to "if the sequence ever stopped changing, at what value would it be?". Notice the kind of sentence: `x* = r x* + b` is an *equation to solve* for the unknown `x*`, while `x_(n+1) = r x_n + b` is a *rule to apply*. The fixed point depends on r and b only. It does not depend on `x_0`. What is it NOT saying? It does not say the sequence goes to `x*`. Existence of a fixed point and movement toward it are separate claims.

**By hand, every step.** Solve `x* = r x* + b` for `x*`.

1. `x* = r x* + b`. (Definition of a fixed point.)
2. Subtract `r x*` from both sides: `x* − r x* = b`. (Subtract the same quantity from both sides.)
3. Factor `x*`: `(1 − r)x* = b`. (Distributive law.)
4. If r ≠ 1, divide both sides by `1 − r`: `x* = b/(1 − r)`. (Divide both sides by a nonzero number.)
5. If r = 1, step 3 reads `0 = b`. For b ≠ 0 no fixed point exists: every step adds b, so nothing stays put. For b = 0 the rule is `x_(n+1) = x_n` and every value is a fixed point.
6. Numbers: r = 1/2, b = 2: `x* = 2/(1 − 1/2) = 2/(1/2) = 4`.
7. Check by substituting into the rule: `(1/2)×4 + 2 = 2 + 2 = 4`. The rule returns 4 when given 4.

#### Idea 3: the deviation is geometric

**Say it aloud.** `x_(n+1) − x* = r(x_n − x*)`: "x sub the quantity n plus one, minus x star, equals r times the quantity x sub n minus x star". By meaning: "one step multiplies the signed deviation from the fixed point by r, and the distance by the absolute value of r". The **signed deviation** `e_n = x_n − x*` can be negative; the **distance** `|e_n|` cannot. For a nonzero current deviation, `|r| < 1` makes the next distance smaller, while `|r| > 1` makes it larger. A zero deviation stays zero. If r = 0, any start reaches the fixed point after one step and stays there.

**How to think about it.** Change the question from "where is `x_n`?" to "how far is `x_n` from `x*`?". Name the signed deviation `e_n = x_n − x*`; its absolute value is the distance. The offset b disappears, and the gap obeys the pure geometric rule `e_(n+1) = r e_n`. So everything known about geometric sequences applies to the gap. Measuring from the right reference point turns a harder recurrence into the easiest one. This move is used constantly in the analysis of optimization.

**By hand, every step.**

1. `x_(n+1) = r x_n + b`. (The rule.)
2. `x* = r x* + b`. (The fixed-point equation.)
3. Subtract line 2 from line 1, left side minus left side and right side minus right side: `x_(n+1) − x* = (r x_n + b) − (r x* + b)`. (Subtract equals from equals.)
4. Remove the brackets: `x_(n+1) − x* = r x_n + b − r x* − b`. (Subtracting a bracket changes the sign of each term inside.)
5. Cancel b and −b: `x_(n+1) − x* = r x_n − r x*`.
6. Factor r: `x_(n+1) − x* = r(x_n − x*)`. (Distributive law.)
7. Apply this n times: `x_n − x* = r^n (x_0 − x*)` for n ≥ 1. (Geometric sequence with ratio r and first term `x_0 − x*`.)
8. Numbers: `x_0 − x* = 0 − 4 = −4`. Then `x_1 − 4 = −2`, `x_2 − 4 = −1`, `x_3 − 4 = −1/2`. Check against Idea 1: `2 − 4 = −2`, `3 − 4 = −1`, `7/2 − 4 = −1/2`. They match.

The gap after n steps is `−4×(1/2)^n`. It is never zero, so the sequence never equals 4 after a finite number of exact steps. "Approaches 4" and "reaches 4" are different claims, as the lesson says.

**Picture.** Look first at the left panel. The horizontal axis is the step n and the vertical axis is the value `x_n`. The dashed black line is the fixed point 4. The round blue markers start at 0 and the square orange markers start at 8. Both move toward the dashed line, and the vertical gap halves at every step. Now the right panel, where the rule is `x_(n+1) = 2x_n + 1` and the fixed point is −1. The two starts, −0.99 and −1.01, are each only 0.01 away from the dashed line, and both move away from it, with the gap doubling at every step. Conclude: both pictures have a fixed point. Only the left one, with `|r| < 1`, pulls values toward it.

![Two panels. Left: two sequences starting at 0 and at 8 both closing in on a dashed line at 4. Right: two sequences starting at minus 0.99 and minus 1.01 both moving away from a dashed line at minus 1.](../../figures/015_fixed_point.png)

**In Python, line by line.** Exact fractions.

<!-- run:015-14 -->
```python
from fractions import Fraction

r = Fraction(1, 2)
b = Fraction(2)
x_0 = Fraction(0)
fixed = b / (1 - r)
print("fixed point b/(1-r) =", fixed)
print("check: r*fixed + b =", r * fixed + b)

x = x_0
print(" n   x_n      closed form   x_n - fixed   r^n*(x_0 - fixed)")
for n in range(0, 6):
    G = sum(r**k for k in range(n))
    closed = r**n * x_0 + b * G
    print(f"{n:2d}   {str(x):8s} {str(closed):13s} {str(x - fixed):13s} {str(r**n * (x_0 - fixed))}")
    x = r * x + b

r = Fraction(1)
x = Fraction(5)
b = Fraction(3)
line = []
for n in range(5):
    line.append(str(x))
    x = r * x + b
print("r = 1, x_0 = 5, b = 3:", line, " x_0 + 4*b =", 5 + 4 * 3)
```
<!-- out:015-14 -->
```text
fixed point b/(1-r) = 4
check: r*fixed + b = 4
 n   x_n      closed form   x_n - fixed   r^n*(x_0 - fixed)
 0   0        0             -4            -4
 1   2        2             -2            -2
 2   3        3             -1            -1
 3   7/2      7/2           -1/2          -1/2
 4   15/4     15/4          -1/4          -1/4
 5   31/8     31/8          -1/8          -1/8
r = 1, x_0 = 5, b = 3: ['5', '8', '11', '14', '17']  x_0 + 4*b = 17
```

- `fixed = b / (1 - r)` computes `x*`, and the next line substitutes it into the rule: both print 4.
- In the loop, `G = sum(r**k for k in range(n))` is the geometric sum `Σ_{k=0}^{n−1} r^k`. For n=0, `range(0)` is empty and the sum is 0, the empty sum.
- `closed = r**n * x_0 + b * G` is the closed form. The second and third columns agree on every row, n = 0 through 5.
- `x - fixed` is the deviation, and `r**n * (x_0 - fixed)` is the formula for it. The last two columns agree: −4, −2, −1, −1/2, −1/4, −1/8.
- `x = r * x + b` is the update, placed after the print so that each row shows `x_n` for its own n.
- The last block sets r = 1 with `x_0 = 5` and b = 3: 5, 8, 11, 14, 17. That is the arithmetic case `x_n = x_0 + nb`, and `5 + 4×3 = 17`.

**Common mistake.** Finding the fixed point and reporting it as "the value the sequence converges to".

<!-- run:015-15 -->
```python
from fractions import Fraction

r = Fraction(2)
b = Fraction(1)
fixed = b / (1 - r)
print("fixed point:", fixed, "  check r*fixed + b =", r * fixed + b)

for x_0 in [Fraction(1), Fraction(-1), Fraction(-99, 100)]:
    x = x_0
    values = []
    gaps = []
    for n in range(6):
        values.append(str(x))
        gaps.append(str(x - fixed))
        x = r * x + b
    print("start", x_0)
    print("   terms     :", values)
    print("   x_n - x*  :", gaps)

r = Fraction(1)
try:
    print(b / (1 - r))
except ZeroDivisionError as e:
    print("r = 1:", type(e).__name__, "-", e)
```
<!-- out:015-15 -->
```text
fixed point: -1   check r*fixed + b = -1
start 1
   terms     : ['1', '3', '7', '15', '31', '63']
   x_n - x*  : ['2', '4', '8', '16', '32', '64']
start -1
   terms     : ['-1', '-1', '-1', '-1', '-1', '-1']
   x_n - x*  : ['0', '0', '0', '0', '0', '0']
start -99/100
   terms     : ['-99/100', '-49/50', '-24/25', '-23/25', '-21/25', '-17/25']
   x_n - x*  : ['1/100', '1/50', '1/25', '2/25', '4/25', '8/25']
r = 1: ZeroDivisionError - Fraction(1, 0)
```

For r = 2 and b = 1 the fixed point is −1, and the check line confirms it. Starting at 1, the terms are 1, 3, 7, 15, 31, 63 and the gaps to −1 are 2, 4, 8, 16, 32, 64: doubling. Starting exactly at −1, the sequence stays at −1 for ever. Starting at −99/100, one hundredth away, the gaps are 1/100, 1/50, 1/25, 2/25, 4/25, 8/25: doubling again. So the fixed point is real, and every start other than the fixed point itself moves away. The last line shows the other failure: with r = 1 the formula `b/(1−r)` divides by zero, and the error is caught and printed. How to notice: compute `|r|` before you use the word "converges". The repair: report two facts separately, "for r ≠ 1, the fixed point is b/(1−r)" and "the signed deviation is multiplied by r each step, so a nonzero distance decreases when |r| < 1". A start at the fixed point stays there even when |r| > 1.

**Why a researcher cares.** Three places.

- *Moving averages.* `m_t = β m_(t−1) + (1−β) g` is this recurrence with r = β and b = (1−β)g. For 0 ≤ β < 1 and constant g, its fixed point is `b/(1−r) = (1−β)g/(1−β) = g`, and the average converges to that gradient. Its deviation is `m_t − g = β^t (0 − g)` when `m_0 = 0`, so `m_t = g(1 − β^t)`. This is the bias that Adam corrects ([`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py), lines 218 and 221; Adam paper, section 3).
- *Gradient descent on a quadratic.* For the loss `L(w) = (c/2)w²` with c > 0, the gradient is `c w` and one step with learning rate η (eta) gives `w_(t+1) = w_t − η c w_t = (1 − ηc) w_t`. That is a geometric sequence with ratio `r = 1 − ηc`. A nonzero weight shrinks in magnitude when `|1 − ηc| < 1`. To solve this, write `−1 < 1 − ηc < 1`, subtract 1 to get `−2 < −ηc < 0`, then multiply by −1 and reverse the inequalities: `0 < ηc < 2`. Dividing by c > 0 gives `0 < η < 2/c`. If η > 2/c and the initial weight is nonzero, then r < −1: the weights alternate sign and grow in magnitude at every step, and the loss grows. A zero start stays zero. [Chapter 18 of the tutorial](../../../tutorial/18_optimization_deep_dive.md) (section 18.2) states the same thing for a loss with positive curvature λ (lambda): one step multiplies the coordinate by `(1 − ηλ)`, and a nonzero coordinate shrinks in magnitude when `0 < ηλ < 2`. (Derivatives are taught in lesson 039; here take the gradient formula as given.)
- *Weight decay.* The decay part of AdamW alone obeys `θ ← (1 − ηλ)θ`, with θ read “theta”, η “eta”, and λ “lambda”. The arrow `←` means “becomes”: compute the right side from the old value, then store the new value on the left, as Python assignment does. With constant η and λ this part is a geometric update. The full optimizer can also move a weight through stored momentum even when the current gradient is zero. The same chapter discusses this decay term.

In research, a training run that diverges is often this `|r| > 1` case hidden inside a larger system. The first diagnostic question is the one from this section: what multiplies the deviation at each step?

## Trace accumulation in Python

A `for` loop executes its indented statements once for each supplied item. `range(4)` supplies 0, 1, 2, 3. The variable `step` names the current item even though this example does not use its value. Assignment evaluates the right side with the current values before rebinding the left name. Thus `total = total + term` is an update, not the impossible mathematical equation `total=total+term` for a nonzero term. See [Python control flow](https://docs.python.org/3.14/tutorial/controlflow.html).

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
from fractions import Fraction

term = Fraction(80)
total = Fraction(0)
for step in range(4):
    total = total + term
    term = term / 2
print(total)
print(term)
print(Fraction(160) - total)

x = Fraction(0)
for step in range(3):
    x = x / 2 + 2
print(x)
```

Expect `150`, `5`, `10`, `7/2`. The variable `term` ends at the next unadded term. Trace the first loop as `(total,term)`: `(0,80)`, `(80,40)`, `(120,20)`, `(140,10)`, `(150,5)`. Reversing the two assignments would omit 80 and include five instead. The trace connects indexing, order of execution, and the intended mathematical sum.

### Step by step: tracing the loop one pass at a time

**Say it aloud.** `total = total + term`: "total becomes total plus term", or "assign total plus term to total". By meaning: "add the current term to the running total". `term = term / 2`: "term becomes term divided by two", meaning "prepare the next term". `for step in range(4):` is "for step in range four", meaning "do the indented lines four times". How NOT to say it: "total equals total plus term". As mathematics that sentence would force term to be zero. The Python `=` is an instruction that is carried out at one moment; it is not a statement that stays true.

**How to think about it.** A loop that accumulates has **state**: the values held by its names at one moment. Tracing means writing the state down after every pass. Ask in this order.

1. *What are the pieces of state?* Here two: `total` and `term`.
2. *What is true before the first pass?* `total = 0` (the empty sum `S_0`) and `term = 80` (the term `a_0`).
3. *What stays true after every pass?* After n passes, `total` holds `S_n`, the sum of the first n terms, and `term` holds `a_n`, the first term not yet added. A statement that is true before the loop and after every pass is called a **loop invariant**. It is the programming form of the recurrence pair `S_(n+1) = S_n + a_n`, `a_(n+1) = a_n/2`.
4. *What does the order of the two lines do?* Line 1 uses `term` before line 2 changes it. Swap them and line 1 uses the already-halved term.
5. *What is NOT happening?* The two assignments do not happen at the same time. Python finishes the first line completely, then starts the second.

**By hand, every step.** Trace the first loop of the lesson. One row per pass; each row applies the two assignments in order.

1. Before the loop: `total = 0`, `term = 80`.
2. Pass 1 (`step` is 0). Line 1: the right side is `0 + 80 = 80`, so `total` becomes 80. Line 2: the right side is `80/2 = 40`, so `term` becomes 40.
3. Pass 2 (`step` is 1). Line 1: `80 + 40 = 120`, so `total` becomes 120. Line 2: `40/2 = 20`, so `term` becomes 20.
4. Pass 3 (`step` is 2). Line 1: `120 + 20 = 140`, so `total` becomes 140. Line 2: `20/2 = 10`, so `term` becomes 10.
5. Pass 4 (`step` is 3). Line 1: `140 + 10 = 150`, so `total` becomes 150. Line 2: `10/2 = 5`, so `term` becomes 5.
6. `range(4)` has no more items. The loop ends with `total = 150` and `term = 5`.
7. Check by a different route: the geometric formula gives `80×(1 − 1/16)/(1/2) = 150` for four terms, and the explicit rule gives `a_4 = 80×(1/2)^4 = 5` for the next term. The invariant holds at the end: `total = S_4`, `term = a_4`.

The second loop of the lesson, `x = x / 2 + 2` three times from `x = 0`: pass 1 gives `0/2 + 2 = 2`; pass 2 gives `2/2 + 2 = 3`; pass 3 gives `3/2 + 2 = 7/2`. That is `x_3` from the previous section.

**In Python, line by line.** The lesson's program with a print inside the loop, so that the machine writes the trace.

<!-- run:015-16 -->
```python
from fractions import Fraction

term = Fraction(80)
total = Fraction(0)
print("before the loop: total =", total, " term =", term)
for step in range(4):
    total = total + term
    term = term / 2
    print("after pass with step =", step, ": total =", total, " term =", term)
print("total:", total)
print("term:", term)
print("160 - total:", Fraction(160) - total)

print("range(4) supplies:", list(range(4)))
print("range(0) supplies:", list(range(0)))
empty = Fraction(0)
for step in range(0):
    empty = empty + 1
print("a loop over range(0) leaves the total at", empty)
```
<!-- out:015-16 -->
```text
before the loop: total = 0  term = 80
after pass with step = 0 : total = 80  term = 40
after pass with step = 1 : total = 120  term = 20
after pass with step = 2 : total = 140  term = 10
after pass with step = 3 : total = 150  term = 5
total: 150
term: 5
160 - total: 10
range(4) supplies: [0, 1, 2, 3]
range(0) supplies: []
a loop over range(0) leaves the total at 0
```

- `term = Fraction(80)` and `total = Fraction(0)` set the state before the loop. The first `print` shows it.
- `for step in range(4):` supplies 0, 1, 2, 3. The name `step` is bound to each in turn. The body does not use `step` in its arithmetic; it only counts the passes.
- `total = total + term`: evaluate the right side with the current values, then rebind `total`.
- `term = term / 2`: for a `Fraction`, `/` gives an exact `Fraction`. (For two integers, `/` would give a float.)
- The `print` inside the loop is indented, so it runs on every pass. The four printed rows are rows 2 to 5 of the hand trace.
- The three prints after the loop are not indented, so they run once: 150, 5 and `160 − 150 = 10`, the tail.
- `list(range(4))` shows what the loop was given: `[0, 1, 2, 3]`. `list(range(0))` is `[]`: nothing.
- The final loop runs over `range(0)`. Its body never executes, and the total keeps its starting value 0. The empty sum is zero in code for the same reason as in mathematics: the accumulator starts at the value that changes nothing.

**Common mistake.** Two of them: the wrong order of the two assignments, and trusting float addition to be exact.

<!-- run:015-17 -->
```python
from fractions import Fraction

term = Fraction(80)
total = Fraction(0)
for step in range(4):
    term = term / 2            # wrong order: the term changes first
    total = total + term
    print("after pass with step =", step, ": total =", total, " term =", term)
print("wrong total:", total, "  intended total:", 80 + 40 + 20 + 10)

total = 0.0
for step in range(10):
    total = total + 0.1
print("ten float additions of 0.1:", total, "  equals 1.0?", total == 1.0)

exact = Fraction(0)
for step in range(10):
    exact = exact + Fraction(1, 10)
print("ten exact additions of 1/10:", exact, "  equals 1?", exact == 1)
```
<!-- out:015-17 -->
```text
after pass with step = 0 : total = 40  term = 40
after pass with step = 1 : total = 60  term = 20
after pass with step = 2 : total = 70  term = 10
after pass with step = 3 : total = 75  term = 5
wrong total: 75   intended total: 150
ten float additions of 0.1: 0.9999999999999999   equals 1.0? False
ten exact additions of 1/10: 1   equals 1? True
```

With `term = term / 2` placed first, the trace is (40, 40), (60, 20), (70, 10), (75, 5). The total is 75 instead of 150: the term 80 was never added and the term 5 was added. No error message appears. How to notice: check the invariant after the first pass. After one pass the total must equal the first term, 80; here it is 40. The repair: add the current term first, then prepare the next.

The second half adds the float `0.1` ten times. The result prints as `0.9999999999999999` and the comparison with `1.0` is `False`. The Python tutorial explains why: "the decimal value 0.1 cannot be represented exactly as a base 2 fraction", so each stored 0.1 is slightly off and each addition is rounded again. The same loop with `Fraction(1, 10)` gives exactly 1. How to notice: never compare an accumulated float with `==`. The repair: compare with a tolerance (`math.isclose`), or use exact fractions when the question is exact.

**In Python, line by line.** The same sum with the standard library and then with NumPy. NumPy is a library for arrays of numbers; it is the base of most numerical work in Python. Lessons 061 and 062 teach it in full. Here is the smallest useful preview.

<!-- run:015-18 -->
```python
import itertools
import numpy as np

# Plain Python: a list and the standard library.
terms = [80 / 2**k for k in range(4)]
print("list of terms:", terms)
print("running totals:", list(itertools.accumulate(terms)))

# NumPy: one array holds all indices, and one expression computes all terms.
k = np.arange(4)
print("k:", k, " type:", type(k).__name__, " dtype:", k.dtype)
terms_np = 80 * 0.5**k
print("terms:", terms_np, " dtype:", terms_np.dtype)
print("np.sum:", np.sum(terms_np))
print("np.cumsum:", np.cumsum(terms_np))
print("np.cumsum of no terms:", np.cumsum(np.array([])), " np.sum of no terms:", np.sum(np.array([])))

# The recurrence x_(n+1) = x_n/2 + 2 cannot be written as one array expression
# without its closed form, so the loop stays.
x = np.empty(6)
x[0] = 0.0
for n in range(5):
    x[n + 1] = x[n] / 2 + 2
print("x:", x)
print("closed form:", 4 - 4 * 0.5**np.arange(6))
```
<!-- out:015-18 -->
```text
list of terms: [80.0, 40.0, 20.0, 10.0]
running totals: [80.0, 120.0, 140.0, 150.0]
k: [0 1 2 3]  type: ndarray  dtype: int64
terms: [80. 40. 20. 10.]  dtype: float64
np.sum: 150.0
np.cumsum: [ 80. 120. 140. 150.]
np.cumsum of no terms: []  np.sum of no terms: 0.0
x: [0.    2.    3.    3.5   3.75  3.875]
closed form: [0.    2.    3.    3.5   3.75  3.875]
```

- `import itertools` and `import numpy as np` load one standard-library module and the NumPy library. `np` is the usual short name.
- `terms = [80 / 2**k for k in range(4)]` is a **list comprehension**: it builds a list by evaluating `80 / 2**k` for each k. It is plain Python. The values are floats because `/` on integers gives a float.
- `itertools.accumulate(terms)` yields the running totals `S_1, S_2, S_3, S_4`. Its documentation describes it as returning "accumulated sums". It is still plain Python.
- `k = np.arange(4)` is NumPy: one **array** holding 0, 1, 2, 3. Its type is `ndarray` and its `dtype` (the type of each item) is `int64`, a 64-bit integer.
- `terms_np = 80 * 0.5**k` computes all four terms in one expression: NumPy applies the power and the multiplication to every item of `k`. The result has dtype `float64`, the same kind of number as a Python float.
- `np.sum(terms_np)` is the sigma: 150.0. `np.cumsum(terms_np)` is the NumPy array of running totals: 80, 120, 140, 150.
- `np.sum(np.array([]))` is 0.0, the empty sum again, and the cumulative sum of nothing is an empty array.
- The last block is the recurrence. Each `x[n + 1]` needs `x[n]`, so the values must be produced in order and a loop remains. `np.empty(6)` makes an array of 6 floats whose contents are not yet set; the loop fills positions 1 to 5 after `x[0] = 0.0`.
- The closed form `4 - 4 * 0.5**np.arange(6)` is `x* + r^n (x_0 − x*)` with `x* = 4` and `x_0 − x* = −4`. It needs no loop, and it prints the same six values.

Which is which: `range`, lists, `sum`, `itertools` and `Fraction` are plain Python and can be exact. `np.arange`, `np.sum` and `np.cumsum` are NumPy; they work on whole arrays at once. Their floats can round. Their fixed-size integers are exact while values and intermediate results stay within the type's range; outside it, integer sums can overflow and wrap around without an error. For example, `int64` ranges from `−2^63` through `2^63 − 1`. Exactness depends on the numeric type and operation, not on whether a loop is written explicitly.

**Why a researcher cares.** A training loop is this loop. Its state is the parameters, the optimizer's moving averages and the step counter, and each pass reads the old state and writes the new one. The order of statements inside the loop is part of the algorithm. In `adam_step` in [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py) (lines 208 to 225) the step counter `t` is increased first, then `m` and `v` are updated, then the corrections `1 - beta1 ** t` use the new `t`. If the counter were increased after the correction, the first step would divide by `1 − β^0 = 0`. That is the reversed-assignment mistake of this section with a much higher cost. Float accumulation matters as well: a loss summed over a million batches in single precision loses digits in the same way as the ten additions of 0.1, which is one reason [chapter 40 of the tutorial](../../../tutorial/40_numerics_and_mixed_precision.md) treats floating-point behaviour as a research skill.

## Mental model

A sequence is an indexed record of values; a recurrence is a rule for extending the record; a partial sum is an accumulator over a specified part of it. A fixed point is a value an update leaves unchanged. The “machine moving toward a target” picture works only after checking the update shrinks deviations; a fixed point can exist while nearby values move away.

## Speaking the language

Read `a_n` as “a sub n, the term at index n.” Read `Σ_{k=0}^{n-1} a_k` as “the sum of a sub k as k runs from zero through n minus one.” Read `x_(n+1)=r x_n+b` as “the next term equals r times the current term plus b.” Distinguish term, index, partial sum, ratio, initial condition, recurrence, fixed point, and limit.

## Translation practice

“Add the first five terms starting at index zero” becomes `S_5=Σ_{k=0}^4 a_k`, with five loop iterations. “Halve the current distance” becomes `d_(n+1)=d_n/2`, or Python `distance = distance / 2`. Repair “a sub n means a times n”: the subscript selects an indexed value. Repair “the infinite sum equals every partial sum”: the finite sums approach the limit and generally differ from it.

## Exercises

1. For `a_0=7`, `a_(n+1)=a_n−3`, find a_4 and the sum of terms indexed zero through four.
2. Expand `Σ_{k=2}^5 (2k+1)` and compute it. How many terms occur?
3. Sum the first six terms of 3, 6, 12, ... . Give the next term separately.
4. Evaluate `Σ_{k=0}^{7} 1`. Explain why substituting r=1 into the quotient formula is invalid.
5. For a=1 and r=1/3, find the infinite geometric sum and the exact omitted tail after three terms.
6. Find the fixed point and first four terms including x_0 for `x_0=1`, `x_(n+1)=2x_n+1`. Does having a fixed point imply this sequence converges to it?
7. Prove by induction that `x_0=0`, `x_(n+1)=x_n+2n+1` yields x_n=n².
8. Translate `Σ_{k=0}^{3} 2^k` into a Python loop using `term` and `total`. Predict both names after the final iteration and explain the assignment order.

## Worked solutions

1. The terms are 7, 4, 1, −2, −5. Thus a_4=−5 and their sum is five; the formula gives `5(7−5)/2=5`.
2. `5+7+9+11=32`. Inclusive bounds give `5−2+1=4` terms.
3. `3(2⁶−1)/(2−1)=189`. The last included term is 96; the next is 192, indexed six when 3 is at index zero.
4. Eight. Each of the eight terms equals one. The quotient has denominator zero; the direct sum still makes sense.
5. The limit is `1/(1−1/3)=3/2`. Three terms total `1+1/3+1/9=13/9`. Tail `(1/3)³/(1−1/3)=1/18`, and `3/2−13/9=1/18`.
6. Fixed point solves x*=2x*+1, so x*=−1. Terms 1, 3, 7, 15 move away. Their deviation from −1 doubles at each step. Existence of a fixed point does not imply attraction.
7. Base x_0=0=0². If x_k=k², then `x_(k+1)=k²+2k+1=(k+1)²`. The conditional step and base cover every n≥0.
8. Start `term=1`, `total=0`; repeat `total = total + term` then `term = 2 * term` four times. The final total is 15 and term is 16. Each iteration adds the current term before preparing the next.

**A reading note for worked solution 3.** The geometric formula gives `3(1−2⁶)/(1−2)`. Multiplying both the numerator and denominator by −1 leaves the fraction unchanged: `3(1−2⁶)/(1−2) = 3(2⁶−1)/(2−1) = 3×63/1 = 189`. That is the form printed above.

## Checkpoint

Without copying a formula, derive `1+3+...+3^(n−1)=(3^n−1)/2` for n≥1 by multiplying the sum by three and subtracting. At n=4 the sum is 40 and the next term is 81. Explain why a finite test at n=4 checks that instance, while the symbolic subtraction covers every allowed n. Then describe a recurrence whose fixed point exists but repels a different starting value.

[Previous lesson](014_exponentials_and_logarithms.md) · [Next lesson](016_geometry_distance_and_similarity.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a sequence, a sum or an update rule appears in a paper or in code.

1. **Where does the index start, and what is the last index?** Write the first and last index under the first and last term.
2. **How many terms are there?** Last index minus first index plus one. Compare with the `range` you wrote.
3. **Is this a term, a partial sum or a limit?** `a_n`, `S_n` and `Σ…∞` are three different objects.
4. **Is the rule explicit or a recurrence?** If it is a recurrence, where is the initial condition?
5. **Is it arithmetic, geometric, both mixed (`r x + b`), or none of these?** Test differences and ratios of neighbours.
6. **What is the ratio, and is its absolute value below one?** For geometric terms or deviations in a recurrence with fixed r and b, this controls growth and decay. A changing input requires separate analysis; also check whether the starting term or deviation is zero.
7. **Which special case breaks the formula?** r = 1 for the quotient formula, n = 0 for powers such as `0^0`, a = 0 for convergence claims.
8. **If there is a fixed point, does the update shrink or grow the deviation?** Existence is not attraction.
9. **In code: what is the state, what is the invariant, and in what order are the assignments made?**
10. **Exact or float?** If floats, which digits can be trusted?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- **Adam's moving averages have inputs that can change each step.** Its first average has `m_t = β m_(t−1) + b_t`, where `b_t = (1−β)g_t`. It is the constant-b recurrence of this lesson when the gradient is constant. Its second average uses squared gradients as inputs. [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py), line 218: `m = beta1 * m + (1 - beta1) * g`. Lines 221 and 222 divide by `1 - beta1 ** t` and `1 - beta2 ** t`, the geometric-sum factor.
- **The derivation of that factor as a geometric series.** [Chapter 18 of the tutorial](../../../tutorial/18_optimization_deep_dive.md), part (d) "Adam = momentum + RMSProp + bias correction", and exercise 2 of that chapter. The Adam paper derives it in its section 3 (see Sources).
- **The "effective window" `1/(1−β)` of a moving average.** The same chapter, part (f). The small investigation below tests what that number does and does not mean.
- **For the quadratic model with fixed positive curvature λ, one plain gradient step multiplies a coordinate by `1 − ηλ`.** The same chapter, section 18.2. With a fixed learning rate η, successive steps form a geometric sequence; a zero coordinate stays zero, while a nonzero coordinate follows the ratio's growth or decay.
- **A learning-rate schedule is a sequence indexed by the step.** [Chapter 10 of the tutorial](../../../tutorial/10_training_and_inference.md), section 10.5, and `lr_schedule` at line 298 of `code/12_optimization_experiments.py`, which counts steps from 0.
- **Discounted returns are sums with geometric weights.** [Chapter 43 of the tutorial](../../../tutorial/43_rl_for_post_training.md) defines `G_t = Σ γ^(k−t) r_k`. Constant rewards make the summands geometric. With γ = 1/2 and rewards 1, 2, 1, the summands are `1×1 = 1`, `(1/2)×2 = 1`, `(1/4)×1 = 1/4`. Their successive ratios, 1 and 1/4, differ. The geometric-sum formula cannot sum these varying-reward terms as one geometric sequence.

<!-- run:015-30 -->
```python
from fractions import Fraction

gamma = Fraction(1, 2)
rewards = [1, 2, 1]
terms = [gamma**k * reward for k, reward in enumerate(rewards)]
ratios = [terms[k + 1] / terms[k] for k in range(len(terms) - 1)]
print("discounted terms:", [str(term) for term in terms])
print("successive ratios:", [str(ratio) for ratio in ratios])
```
<!-- out:015-30 -->
```text
discounted terms: ['1', '1', '1/4']
successive ratios: ['1', '1/4']
```

`enumerate(rewards)` supplies each index k together with its reward. The first list multiplies that reward by its discount weight. The second list divides each term by its predecessor; these terms are nonzero, so both divisions are allowed.

### A small investigation

**Question.** A moving average `m ← β m + (1−β) g` starts at `m = 0` and receives the constant input `g = 1`. People say its "effective window" is `1/(1−β)` steps. Does that mean the average has reached its target after `1/(1−β)` steps?

**Prediction, written before running.** Write yours now. A tempting prediction is: "yes, after about `1/(1−β)` steps the average is within 1% of the target; that is 10 steps for β = 0.9, 100 for β = 0.99 and 1,000 for β = 0.999".

**Method.** Run the recurrence in floats for the three values of β. Count the steps until `|g − m| ≤ 0.01`. Also record the gap at step `1/(1−β)`. Compare with the theory of this lesson: the gap after t steps is `β^t`, so the count should be the smallest whole t with `β^t ≤ 0.01`. Here 0 < β < 1. Take natural logarithms, which preserve order: `ln(β^t) ≤ ln(0.01)`. The power rule gives `t ln(β) ≤ ln(0.01)`. Since ln(β) < 0, dividing by ln(β) reverses the inequality: `t ≥ ln(0.01)/ln(β)`. Python's `math.log` with one argument is the natural logarithm, ln. Round this threshold upward to the next integer step.

**Criterion, decided before running.** The tempting prediction is accepted if the measured step count is within 20% of `1/(1−β)` for all three values of β. Otherwise it is rejected.

<!-- run:015-19 -->
```python
import math

g = 1.0
print("beta    rule 1/(1-beta)   steps to within 1%   log(0.01)/log(beta)   gap at the rule's step")
for beta in [0.9, 0.99, 0.999]:
    rule = round(1 / (1 - beta))
    m = 0.0
    steps = 0
    gap_at_rule = None
    while abs(g - m) > 0.01 * g:
        m = beta * m + (1 - beta) * g
        steps = steps + 1
        if steps == rule:
            gap_at_rule = g - m
    predicted = math.log(0.01) / math.log(beta)
    print(f"{beta:<7} {rule:<17d} {steps:<21d} {predicted:<21.2f} {gap_at_rule:.4f}")
print("ln(100) =", round(math.log(100), 4))
print("beta    (1-beta)/(-ln(beta))")
for beta in [0.9, 0.99, 0.999]:
    print(f"{beta:<7} {(1 - beta) / (-math.log(beta)):.6f}")
```
<!-- out:015-19 -->
```text
beta    rule 1/(1-beta)   steps to within 1%   log(0.01)/log(beta)   gap at the rule's step
0.9     10                44                    43.71                 0.3487
0.99    100               459                   458.21                0.3660
0.999   1000              4603                  4602.87               0.3677
ln(100) = 4.6052
beta    (1-beta)/(-ln(beta))
0.9     0.949122
0.99    0.994992
0.999   0.999500

```

**Result.** The tempting prediction is rejected. The measured counts are 44, 459 and 4,603 steps, 4.4, 4.59 and 4.603 times the respective window sizes. The theory predicted 43.71, 458.21 and 4602.87, and the next whole numbers above those are 44, 459 and 4,603: an exact match. At the window step itself the gap is still 0.35 to 0.37, so the average has covered only about 63% to 65% of the distance. Here is the link to window size. Since `0.01 = 1/100`, the logarithm rule from lesson 014 gives `ln(0.01) = −ln(100)`. The real-valued threshold is therefore `ln(100)/(−ln(β))` steps. Divide by the window `W = 1/(1−β)` to express it in windows: `ln(100) × (1−β)/(−ln(β))`. For β close to 1, `−ln(β) ≈ 1−β`, so that last factor is close to 1. This approximation comes from the slope of ln at 1, which is 1: near 1, `ln(β) ≈ ln(1) + (β−1) = β−1`. This is a [calculus result taught later](https://openstax.org/books/calculus-volume-1/pages/3-9-derivatives-of-exponential-and-logarithmic-functions), not an identity. The extra output checks the factor for these three inputs. Thus the threshold approaches `ln(100) ≈ 4.6052` windows as β approaches 1 from below. At β = 0.9, keep the measured 4.4 windows instead of replacing it by 4.6.

**What to take from it.** "Effective window" describes how much weight the most recent `1/(1−β)` inputs carry (about 63%, as chapter 18 of the tutorial says). It is not the time needed to be close to the target. With β = 0.999, a moving average that starts at zero needs about 4,600 steps to be within 1%, and that is why Adam's bias correction matters during the first thousands of steps.

**What would have changed my mind.** If the measured counts had been 10, 100 and 1,000, the gap formula `β^t` would have been wrong, and I would have looked for an error in the derivation of the deviation. If the counts had not matched `log(0.01)/log(β)` rounded up, I would have suspected float rounding and repeated the run with exact fractions.

### Say it in one minute

"A sequence gives one value for each index, and I always say where the index starts. I can define it by an explicit rule, which jumps straight to any term, or by a recurrence, which needs an initial condition and builds each term from the one before. An arithmetic sequence adds a constant; a geometric sequence multiplies by a constant ratio r. Sigma notation adds the terms between two bounds, both included, so for integers m no greater than n there are n minus m plus one terms. Bounds with the upper value below the lower give an empty sum. For an arithmetic sum I write the list forward and backward, and every pair has the same total, so the sum is the number of terms times the quantity first plus last, all divided by two. For a geometric sum I multiply by r, subtract, and almost everything cancels, which gives the first term times the quantity one minus r to the n, divided by the quantity one minus r, as long as r is not one. An infinite series is the limit of its partial sums; for a geometric series that limit exists when the absolute value of r is below one, and the signed tail after n terms is the quantity a times r to the n, divided by the quantity one minus r. For r not equal to one, the rule 'next equals r times current plus b' has the fixed point b divided by the quantity one minus r. The signed deviation is multiplied by r; the distance is multiplied by the absolute value of r. Starting away from that fixed point, the sequence converges to it exactly when the absolute value of r is below one. A start at a fixed point stays there, even for larger ratios. For r equal to one and b equal to zero, every start stays fixed. In code this is a loop with state, and the order of the assignments decides which sum I actually compute."

## More practice, fully worked

Try each problem before you read its solution. The problems go from routine to hard.

### Problem 1 (by hand): an arithmetic sum given by its ends

Find `4 + 7 + 10 + … + 31`.

**Solution.**

1. Test the type: `7 − 4 = 3` and `10 − 7 = 3`. Constant difference d = 3, so the terms are arithmetic.
2. Count the increments from 4 to 31: `(31 − 4)/3 = 27/3 = 9`.
3. Count the terms: increments plus one, `9 + 1 = 10`.
4. First plus last: `4 + 31 = 35`.
5. Apply the formula: `10×35/2 = 350/2 = 175`.
6. Check by a different route: pair the terms from the two ends. `4+31`, `7+28`, `10+25`, `13+22`, `16+19` are five pairs of 35, and `5×35 = 175`.

### Problem 2 (by hand): a geometric sum that does not start at index 0

Find `Σ_{k=2}^{5} 3·2^k`.

**Solution.**

1. Count the terms: `5 − 2 + 1 = 4`.
2. Take the constant 3 outside (rule 2): `3 Σ_{k=2}^{5} 2^k`.
3. Write out the sum: `2² + 2³ + 2⁴ + 2⁵`.
4. Factor `2²` from every term: `2²(1 + 2 + 2² + 2³)`. (Distributive law; `2^k = 2²×2^(k−2)`.)
5. The bracket is `G_4` with r = 2: `(1 − 2⁴)/(1 − 2) = (1 − 16)/(−1) = (−15)/(−1) = 15`.
6. Multiply: `3×4×15 = 180`.
7. Check directly: `3×4 + 3×8 + 3×16 + 3×32 = 12 + 24 + 48 + 96 = 180`.

Steps 2 to 4 changed the index from k (2 through 5) to `j = k − 2` (0 through 3). This is called re-indexing. The number of terms stays 4.

<!-- run:015-20 -->
```python
first, last, d = 4, 31, 3
n = (last - first) // d + 1
print("n =", n)
print("formula:", n * (first + last) // 2)
print("loop   :", sum(range(first, last + 1, d)))
print("re-indexed geometric:", sum(3 * 2**k for k in range(2, 6)), 12 * sum(2**j for j in range(0, 4)))
```
<!-- out:015-20 -->
```text
n = 10
formula: 175
loop   : 175
re-indexed geometric: 180 180
```

`range(first, last + 1, d)` has a third argument, the step: it supplies 4, 7, 10, …, 31. The first three lines check Problem 1 and the last line checks Problem 2 in two ways.

### Problem 3 (find and repair the error)

A page of notes says: "`Σ_{k=1}^{n} r^k = (1 − r^n)/(1 − r)` for r ≠ 1." Find the error and repair it.

**Solution.**

1. Test the smallest informative case, n = 2 and r = 2. Left side: `2¹ + 2² = 2 + 4 = 6`.
2. Right side: `(1 − 2²)/(1 − 2) = (1 − 4)/(−1) = 3`. The two sides differ, so the claim is false. One counterexample is enough.
3. Find the cause. The quotient formula belongs to the sum whose first term is the literal number 1: `1 + r + … + r^(n−1)`. The sum in the notes starts at `r^1` and ends at `r^n`. Every term is r times the matching term of the standard sum.
4. Repair: `Σ_{k=1}^{n} r^k = r(1 + r + … + r^(n−1)) = r(1 − r^n)/(1 − r)`.
5. Check the repair at n = 2, r = 2: `2×(1 − 4)/(1 − 2) = 2×3 = 6`. It matches the left side.

<!-- run:015-21 -->
```python
from fractions import Fraction

r = Fraction(2)
n = 2
left = sum(r**k for k in range(1, n + 1))
claimed = (1 - r**n) / (1 - r)
repaired = r * (1 - r**n) / (1 - r)
print("left side :", left)
print("claimed   :", claimed)
print("repaired  :", repaired)

agree = 0
for r in [Fraction(2), Fraction(1, 3), Fraction(-5, 2)]:
    for n in range(1, 8):
        assert sum(r**k for k in range(1, n + 1)) == r * (1 - r**n) / (1 - r)
        agree = agree + 1
print("repaired formula agrees in", agree, "cases")
```
<!-- out:015-21 -->
```text
left side : 6
claimed   : 3
repaired  : 6
repaired formula agrees in 21 cases
```

The habit to keep: before you use a sum formula, compare the first term of your sum with the first term of the formula's sum.

### Problem 4 (explain aloud): why is 0.999… equal to 1?

Explain to a colleague, in words, what the claim `0.999… = 1` means and why it is true.

**Model answer.** "The dots mean a limit. `0.9` is nine tenths, `0.99` is nine tenths plus nine hundredths, and so on. So `0.999…` names the limit of the partial sums of a geometric series with first term nine tenths and ratio one tenth. The ratio has absolute value below one, so the limit exists, and it is a over one minus r: nine tenths divided by nine tenths, which is one. I am not saying that some finite string of nines equals one. After n nines the gap to one is exactly one over ten to the n, which is never zero. I am saying that the partial sums get closer to one than any tolerance you name, and the infinite decimal is defined to be that limit. So `0.999…` and `1` are two names for the same number."

<!-- run:015-22 -->
```python
from fractions import Fraction

a = Fraction(9, 10)
r = Fraction(1, 10)
total = Fraction(0)
term = a
for n in range(1, 6):
    total = total + term
    term = r * term
    print(n, "nines:", total, " gap to 1:", 1 - total)
print("limit a/(1-r):", a / (1 - r))
```
<!-- out:015-22 -->
```text
1 nines: 9/10  gap to 1: 1/10
2 nines: 99/100  gap to 1: 1/100
3 nines: 999/1000  gap to 1: 1/1000
4 nines: 9999/10000  gap to 1: 1/10000
5 nines: 99999/100000  gap to 1: 1/100000
limit a/(1-r): 1
```

The gap after n nines is `1/10^n`, and the limit formula gives exactly 1.

### Problem 5 (coding, with a machine-learning meaning): a learning rate that decays geometrically

A training run uses the learning rate `0.1×0.9^n` at step n (n = 0, 1, 2, …). (a) Write a function that adds the learning rates of the first `steps` steps and compare it with the formula. (b) What is the limit of the total? (c) A weight starts at 0 and its best value is 3. At every visited weight the loss gradient is −1, so plain gradient descent moves the weight toward 3. Can this schedule ever bring the weight to 3?

**Solution.**

1. The learning rates form a geometric sequence with a = 0.1 and r = 0.9.
2. Total of the first n rates: `0.1×(1 − 0.9^n)/(1 − 0.9)`. Since `1 − 0.9 = 0.1`, this is `1 − 0.9^n`.
3. Limit: `a/(1 − r) = 0.1/0.1 = 1`.
4. Gradient descent subtracts the gradient: `w_new = w − rate×(−1) = w + rate`. At the first step, `0 − 0.1×(−1) = 0.1`; a gradient of +1 would instead give −0.1. Thus every update moves toward 3 by the learning rate. The total distance after n steps is `1 − 0.9^n`, which is below 1 for every finite n.
5. The weight can never pass 1. The target 3 is out of reach, however long the run is.

<!-- run:015-23 -->
```python
def total_rate(first, ratio, steps):
    """Add the learning rates first, first*ratio, first*ratio**2, ... for `steps` steps."""
    total = 0.0
    rate = first
    for step in range(steps):
        total = total + rate
        rate = ratio * rate
    return total

first = 0.1
ratio = 0.9
for steps in [1, 10, 50, 200]:
    by_loop = total_rate(first, ratio, steps)
    by_formula = first * (1 - ratio**steps) / (1 - ratio)
    print(f"steps {steps:3d}   loop {by_loop:.6f}   formula {by_formula:.6f}")
print(f"limit first/(1-ratio) = {first / (1 - ratio):.6f}")

# The loss gradient is -1 at each visited weight; subtracting it moves toward 3.
w = 0.0
rate = first
for step in range(200):
    w = w - rate * (-1.0)
    rate = ratio * rate
print(f"weight after 200 steps: {w:.6f}   distance still to go: {3 - w:.6f}")
```
<!-- out:015-23 -->
```text
steps   1   loop 0.100000   formula 0.100000
steps  10   loop 0.651322   formula 0.651322
steps  50   loop 0.994846   formula 0.994846
steps 200   loop 1.000000   formula 1.000000
limit first/(1-ratio) = 1.000000
weight after 200 steps: 1.000000   distance still to go: 2.000000
```

- `def total_rate(first, ratio, steps):` defines the function; the text in triple quotes under it is a **docstring**, a description for the reader that Python does not execute as arithmetic.
- Inside is the accumulator loop of this lesson: add the current rate, then prepare the next.
- The table shows the loop and the formula agreeing to six decimal places at 1, 10, 50 and 200 steps. `{by_loop:.6f}` prints a float with six digits after the point.
- `w = w - rate * (-1.0)` subtracts the negative loss gradient, which increases w. After 200 steps the weight prints as 1.000000 and the distance still to go is 2.000000. Those displays round to six decimal places; they do not make the exact finite-step weight equal to 1.

The research lesson: a schedule whose learning rates have a finite total can stop a run far from the optimum, and the loss curve will look as if training "converged". Before blaming the model, add up the schedule.

### Problem 6 (machine learning, by hand): Adam's bias correction with exact fractions

With β = 9/10, constant gradient g = 2 and `m_0 = 0`, compute `m_1`, `m_2`, `m_3` and the corrected values `m_t/(1 − β^t)`.

**Solution.**

1. The rule is `m_t = β m_(t−1) + (1−β) g`, with `1 − β = 1/10` and `(1−β)g = 2/10 = 1/5`.
2. `m_1 = (9/10)×0 + 1/5 = 1/5`.
3. `m_2 = (9/10)×(1/5) + 1/5 = 9/50 + 10/50 = 19/50`.
4. `m_3 = (9/10)×(19/50) + 1/5 = 171/500 + 100/500 = 271/500`.
5. Correction factors: `1 − β = 1/10`; `1 − β² = 1 − 81/100 = 19/100`; `1 − β³ = 1 − 729/1000 = 271/1000`.
6. Corrected values: `(1/5)/(1/10) = 2`; `(19/50)/(19/100) = 2`; `(271/500)/(271/1000) = 2`.
7. Check by the theory: the fixed point is g = 2 and the deviation is `β^t(0 − 2)`, so `m_t = 2(1 − β^t)`, and dividing by `1 − β^t` gives 2 at every step.

<!-- run:015-24 -->
```python
from fractions import Fraction

beta = Fraction(9, 10)
g = Fraction(2)
m = Fraction(0)
for t in range(1, 4):
    m = beta * m + (1 - beta) * g
    correction = 1 - beta**t
    print("t =", t, "  m =", m, "  1 - beta^t =", correction, "  m/(1 - beta^t) =", m / correction)
```
<!-- out:015-24 -->
```text
t = 1   m = 1/5   1 - beta^t = 1/10   m/(1 - beta^t) = 2
t = 2   m = 19/50   1 - beta^t = 19/100   m/(1 - beta^t) = 2
t = 3   m = 271/500   1 - beta^t = 271/1000   m/(1 - beta^t) = 2
```

The uncorrected average at step 1 is 1/5, one tenth of the true gradient 2. The corrected value is 2 at every step.

### Problem 7 (hard, proof): the geometric sum by induction

Prove by induction that for r ≠ 1 and every n ≥ 1, `1 + r + … + r^(n−1) = (1 − r^n)/(1 − r)`.

**Solution.**

- *To show:* the equation, for every n ≥ 1. *May assume:* r ≠ 1, so that dividing by `1 − r` is allowed.
- *Base case n = 1.* Left side: the single, literal term `1`, also when r = 0. Right side: `(1 − r)/(1 − r) = 1`. Equal.
- *Inductive step.* Assume the equation for n = m: `1 + r + … + r^(m−1) = (1 − r^m)/(1 − r)`.
  1. The sum with m+1 terms is the sum with m terms plus the new term `r^m`. (Definition of the sum; this is `S_(m+1) = S_m + a_m`.)
  2. Replace the m-term sum by the hypothesis: `(1 − r^m)/(1 − r) + r^m`.
  3. Write `r^m` with the denominator `1 − r`: `r^m = r^m(1 − r)/(1 − r)`. (Multiply and divide by the nonzero number `1 − r`.)
  4. Add the fractions: `[1 − r^m + r^m(1 − r)]/(1 − r)`.
  5. Expand `r^m(1 − r) = r^m − r^(m+1)`. (Distributive law.)
  6. The numerator is `1 − r^m + r^m − r^(m+1) = 1 − r^(m+1)`. (`−r^m` and `+r^m` cancel.)
  7. So the sum with m+1 terms is `(1 − r^(m+1))/(1 − r)`. That is the equation for n = m+1.
- *Conclusion.* Base case and inductive step together cover every n ≥ 1.

Where was r ≠ 1 used? In step 3 and in the base case, each time a division by `1 − r` was written. A check that the related closed form of this lesson equals the recurrence in many exact cases:

<!-- run:015-26 -->
```python
from fractions import Fraction

checked = 0
for r in [Fraction(1, 2), Fraction(-2), Fraction(1), Fraction(0), Fraction(3)]:
    for b in [Fraction(2), Fraction(-1), Fraction(0)]:
        for x_0 in [Fraction(0), Fraction(5), Fraction(-7, 3)]:
            x = x_0
            for n in range(1, 8):
                x = r * x + b
                closed = r**n * x_0 + b * sum(r**k for k in range(n))
                assert x == closed
                checked = checked + 1
print("closed form equals the recurrence in", checked, "cases")
```
<!-- out:015-26 -->
```text
closed form equals the recurrence in 315 cases
```

### Problem 8 (hard, coding): a repelling fixed point and rounding

The rule `x ← 3x + 0.2` has the fixed point `0.2/(1 − 3) = −0.1`. In exact arithmetic, a start at the fixed point stays there for ever. Predict what happens in floats when you start at `x = -0.1`, then run it.

**Solution.**

1. Exact reasoning: the deviation is multiplied by r = 3 at every step. If the starting deviation is exactly 0, it stays 0.
2. Float reasoning: neither −0.1 nor 0.2 is stored exactly in binary. But the stored value of 0.2 is exactly −2 times the stored value of −0.1. Thus the stored start is the exact fixed point of the rule with the stored coefficients, before arithmetic is rounded. Representation error alone does not explain this drift.
3. The first multiplication `3 * -0.1` rounds. Its error is exactly `−1/2^55`, as the fraction check below shows. The following addition introduces no further error on this step. So the first nonzero deviation occurs at n = 1.
4. Ignoring later rounding, at n ≥ 1 its size is `3^(n−1)/2^55`. A deviation of at least 1 needs `(n−1) ln(3) ≥ 55 ln(2)`, hence `n ≥ 1 + 55 ln(2)/ln(3) ≈ 35.70` (rounded to two decimal places). The first whole step is 36. This predicts the scale of the drift; the float loop can introduce later rounding too.

<!-- run:015-25 -->
```python
from fractions import Fraction

# Exact arithmetic: start exactly at the fixed point of x -> 3x + 1/5.
r = Fraction(3)
b = Fraction(1, 5)
fixed = b / (1 - r)
x = fixed
for n in range(40):
    x = r * x + b
print("exact fixed point:", fixed, "  after 40 exact steps:", x)

# Fractions expose the exact values already stored in the floats.
x_0 = -0.1
addend = 0.2
stored_start = Fraction(x_0)
stored_fixed = Fraction(addend) / (1 - 3)
product = 3 * x_0
first_value = product + addend
first = Fraction(first_value) - stored_start
print("stored start:", stored_start)
print("stored fixed point equals stored start:", stored_fixed == stored_start)
print("first multiplication roundoff:", Fraction(product) - 3 * stored_start)
print("first addition roundoff:", Fraction(first_value) - (Fraction(product) + Fraction(addend)))
print("first float deviation:", float(first))

x = x_0
print(f"n = {0:2d}   x = {x!r}")
for n in range(1, 41):
    x = 3 * x + addend
    if n % 8 == 0:
        print(f"n = {n:2d}   x = {x!r}")
propagated = abs(first) * 3**39
measured = abs(Fraction(x) - stored_start)
print("first error propagated 39 more steps:", float(propagated))
print("measured deviation at step 40:", float(measured))
print("measured minus propagated, exactly:", measured - propagated)

import math
print("estimated step for deviation at least 1:", round(1 + 55 * math.log(2) / math.log(3), 2))
```
<!-- out:015-25 -->
```text
exact fixed point: -1/10   after 40 exact steps: -1/10
stored start: -3602879701896397/36028797018963968
stored fixed point equals stored start: True
first multiplication roundoff: -1/36028797018963968
first addition roundoff: 0
first float deviation: -2.7755575615628914e-17
n =  0   x = -0.1
n =  8   x = -0.10000000000006071
n = 16   x = -0.10000000039826218
n = 24   x = -0.10000261299811863
n = 32   x = -0.11714388065632142
n = 40   x = -112.58100098612479
first error propagated 39 more steps: 112.4810009861248
measured deviation at step 40: 112.4810009861248
measured minus propagated, exactly: -27/4503599627370496
estimated step for deviation at least 1: 35.7

```

- The exact loop starts at the fraction −1/10 and is still at −1/10 after 40 steps.
- The float loop prints every eighth value. `n % 8 == 0` is true when n divided by 8 leaves remainder 0. `{x!r}` prints the float with all the digits Python needs to identify it.
- `Fraction(x_0)` records the exact fraction stored in the float, not the decimal fraction −1/10. The equality check proves that this stored start is the fixed point of the stored coefficients. Subtracting the exact product from the rounded product isolates the multiplication error; the next line does the same for addition.
- At n = 8 the value differs from −0.1 by about `6e-14`. At n = 16 the difference is about `4e-10`, at n = 24 about `2.6e-06`, at n = 32 about `0.017`. At n = 40 the value is approximately −112.58 (rounded to two decimal places).
- The first deviation is exactly `−1/2^55`, about `−2.8e-17`. It occurs at n = 1, so there are 39 further updates through n = 40. Multiplying its magnitude by `3^39` gives `4052555153018976267/36028797018963968`, which prints as `112.4810009861248` after conversion to a float. The measured deviation prints the same.
- Those matching printed values are not an exact equality: `measured − propagated = −27/4503599627370496`. The fraction calculation exposes the smaller effect of later rounding. Some operations are exact; a new rounding error need not appear at every step.
- The logarithm calculation prints the estimated threshold 35.70 rounded to two decimal places (Python displays 35.7), so step 36 is the first integer above it.

The research lesson: when an update has `|r| > 1` in some direction, rounding errors can start divergence, even from the exact fixed point of the stored coefficients. Repulsion does not force drift if every update is exact: the earlier integer example `x = -1`, `x = 2*x + 1` stays fixed. Check both the recurrence and its numerical implementation.

## Notebook

The companion notebook follows this lesson in the same order: the explicit rule and the recurrence, sigma as a loop, the forward and backward pairing, the shift and subtract derivation, partial sums and tails, the fixed point, and the loop trace. Every number you can change is marked `# <- edit me`. It draws the five figures of this lesson live, adds a plot of the moving average whose β you can change, and ends with five "Try it" exercises with worked answer cells. Open [pq015_sequences_sums_and_recurrences.ipynb](../../../notebooks/prereq_steps/pq015_sequences_sums_and_recurrences.ipynb); its source of truth is the paired file `pq015_sequences_sums_and_recurrences.py` in the same folder.

## Sources

The original source record is `runs/prereq_steps_20261208/015_sources_checked.md`. The first review repair pass reopened the sources used below on 2026-12-08; its supporting quotations and additional source checks are in `runs/prereq_steps_20261208/neon_review/015_disposition.md`. The second review's calculations and the sources reopened for its repairs are recorded separately in `runs/prereq_steps_20261208/second_pass/015_disposition.md`.

**Primary sources**

1. *The Python Tutorial, 4. More Control Flow Tools* (Python 3.13 documentation, Python Software Foundation). <https://docs.python.org/3.13/tutorial/controlflow.html>. Accessed 2026-12-08. States that `for` iterates over the items of a sequence in order and that for `range` "The given end point is never part of the generated sequence". Used in the steps for "A sum accumulates terms" and "Trace accumulation in Python".
2. *fractions: Rational numbers* (Python 3.13 documentation). <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. States how a `Fraction` is constructed, that a zero denominator raises `ZeroDivisionError`, and that `Fraction(1.1)` is the exact value of the float and not 11/10. Used in every exact snippet.
3. *Built-in Functions* (Python 3.13 documentation). <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Entries for `sum` ("Sums start and the items of an iterable from left to right"), `reversed` and `len`. Used in the steps for sums and for the arithmetic sum.
4. *Built-in Types* (Python 3.13 documentation). <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. States "Python defines `pow(0, 0)` and `0 ** 0` to be `1`, as is common for programming languages", describes sequence repetition `s * n`, and gives the contents of a range as `r[i] = start + step*i`. Used in the steps for "An index selects a term".
5. *math: Mathematical functions* (Python 3.13 documentation). <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.prod`: "When the iterable is empty, return the start value" (default 1); `math.log2`; `math.isclose`; `math.log` with one argument takes the natural logarithm. Used in the steps for the empty product, the tail calculation, and the moving-average threshold.
6. *itertools: Functions creating iterators for efficient looping* (Python 3.13 documentation). <https://docs.python.org/3.13/library/itertools.html>. Accessed 2026-12-08. `accumulate` returns "accumulated sums"; its example is `accumulate([1,2,3,4,5]) → 1 3 6 10 15`. Used in the NumPy comparison snippet.
7. *The Python Tutorial, 15. Floating-Point Arithmetic: Issues and Limitations* (Python 3.13 documentation). <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. States that "the decimal value 0.1 cannot be represented exactly as a base 2 fraction" and shows that ten additions of 0.1 do not equal 1.0. Used in the common mistakes on float accumulation.
8. *numpy.cumsum* (NumPy 2.5 manual). <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>. Accessed 2026-12-08. "Return the cumulative sum of the elements along a given axis." Used in the NumPy comparison snippet.
9. Jay Abramson, *College Algebra 2e*, section 9.4 "Series and Their Notations" (OpenStax, Rice University, 2021). <https://openstax.org/books/college-algebra-2e/pages/9-4-series-and-their-notations>. Accessed 2026-12-08. States the arithmetic sum `S_n = n(a_1 + a_n)/2`, the geometric sum `S_n = a_1(1 − r^n)/(1 − r)` for r ≠ 1, and the infinite geometric sum `a_1/(1 − r)` for −1 < r < 1. The standard text for the three formulas derived in this lesson. Note that it numbers terms from 1, where this lesson numbers from 0.
10. Diederik P. Kingma and Jimmy Ba, *Adam: A Method for Stochastic Optimization* (arXiv:1412.6980, submitted 22 December 2014; published at ICLR 2015). <https://arxiv.org/abs/1412.6980>. Accessed 2026-12-08; pages 2 and 3 of the PDF read. Algorithm 1 gives `m_t ← β1·m_(t−1) + (1−β1)·g_t` and `m̂_t ← m_t/(1−β1^t)`; section 3, "Initialization bias correction", derives the factor `(1 − β2^t)`. Used in every "Why a researcher cares" block that mentions Adam and in Problem 6.

11. *The Python Tutorial, 5. Data Structures*, “List Comprehensions” (Python 3.13 documentation). <https://docs.python.org/3.13/tutorial/datastructures.html#list-comprehensions>. Accessed 2026-12-08. Defines the bracketed expression and its loop. Used in the explanation of snippet 015-09.
12. *Data types*, “Overflow errors” (NumPy 2.5 manual). <https://numpy.org/doc/stable/user/basics.types.html#overflow-errors>. Accessed 2026-12-08. Shows exact integer calculations and overflow, and gives the int64 bounds. Used in the Python/NumPy comparison.
13. Gilbert Strang and Edwin Herman, *Calculus Volume 1*, section 3.9, Theorem 3.15 (OpenStax). <https://openstax.org/books/calculus-volume-1/pages/3-9-derivatives-of-exponential-and-logarithmic-functions>. Accessed 2026-12-08. Gives the derivative of ln(x) as 1/x for x > 0. Used only to identify the later calculus behind the near-1 approximation in the moving-average investigation.
14. *Character entity references in HTML 4*, section 24.3.1 (W3C). <https://www.w3.org/TR/html4/sgml/entities.html>. Accessed 2026-12-08. Lists the Greek letter names theta, eta, beta, gamma and lambda with their characters. Used in the spoken readings.

15. *Expressions*, section 6.3.2 “Subscriptions” (Python 3.13 documentation). <https://docs.python.org/3.13/reference/expressions.html#subscriptions>. Accessed 2026-12-08 in the second review repair. Describes indexing a sequence with square brackets. Used to distinguish the name `a_n` from the subscription `a[n]`.

**Secondary sources to expand with**

- Albert R. Meyer and Adam Chlipala, *Mathematics for Computer Science* (MIT OpenCourseWare 6.042J, Spring 2015). <https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/>. The course page was opened; it links an open textbook and readings. A full university treatment of proofs, induction and counting for computer scientists.
- The repository's own [chapter 18](../../../tutorial/18_optimization_deep_dive.md): the place where the geometric sum and the recurrence of this lesson are used on real optimizers, with runnable experiments.
- The earlier lessons this one builds on: [010 Proofs and counterexamples](010_proofs_and_counterexamples.md) for induction and [014 Exponentials and logarithms](014_exponentials_and_logarithms.md) for solving `r^n < tolerance`.

**Unverified**

- The contents of the MIT open textbook (which chapter treats sums and recurrences) were not opened today, so no chapter is cited.
- Ronald L. Graham, Donald E. Knuth and Oren Patashnik, *Concrete Mathematics* (Addison-Wesley) is widely recommended for sums and recurrences. The book was not opened today, so no chapter, edition or page is cited.
- The documentation pages for `numpy.arange` and `numpy.sum` were not opened. What this lesson says about them is what the snippet printed with NumPy 2.5.4 on this machine.

[Previous lesson](014_exponentials_and_logarithms.md) · [Next lesson](016_geometry_distance_and_similarity.md) · [Course map](../../COURSE_MAP.md)
