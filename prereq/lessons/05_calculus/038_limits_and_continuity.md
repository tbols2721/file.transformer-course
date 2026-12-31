# 038 Limits and continuity

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula aloud, which questions to ask about it, each calculation and proof by hand with one move per step, the same thing in Python explained line by line, and a picture. The ε–δ definition is played as a game on concrete numbers, then proved in general, then written as a Python function that returns δ for a given ε. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lesson 037: real completeness, absolute-value estimates, sequence convergence, subsequences, and Bolzano–Weierstrass. Use the function and domain language from algebra. An interval contains every real number between any two of its members; [a,b] includes its endpoints, while (a,b) excludes them. All functions here are real-valued unless stated otherwise.

## Learning goals

State a function limit with the correct quantifier order and domain. Prove basic limit laws and use continuity to pass to limits. Derive the intermediate value, extreme value, and uniform continuity theorems from completeness and the subsequence results already proved. Separate local statements from conclusions requiring an entire closed bounded interval.

## A limit controls outputs near a specified input

Let f have domain D⊆ℝ. A point a is an **accumulation point** of D when every positive-radius interval around a contains a point of D different from a. At such a point, write `lim_{x→a} f(x)=L` when:

```text
for every ε>0, there exists δ>0 such that
x∈D and 0<|x−a|<δ imply |f(x)−L|<ε.
```

ε, “epsilon,” specifies the output tolerance; δ, “delta,” specifies a sufficient input tolerance. δ may depend on ε and the fixed point a, but cannot be chosen separately for each x after x arrives. The inequality 0<|x−a| removes a itself. Thus a limit does not require f(a) to exist or to equal L. The accumulation-point requirement prevents an empty neighborhood from making every L satisfy the implication.

For f(x)=x² at a=3, factor the error: `|x²−9|=|x−3||x+3|`. First require |x−3|<1, which ensures |x+3|<7. Given ε>0, choose `δ=min(1,ε/7)`. Then 0<|x−3|<δ gives |x²−9|<ε. The extra restriction δ≤1 controls a factor that initially depends on x. A sufficient δ need not be the largest possible one.

For x≠1, `(x²−1)/(x−1)=x+1`, so the quotient has limit two at one. Cancellation establishes equality only on the punctured domain. Assigning the original expression a value at one requires defining a new function; it is not a consequence of dividing by zero.

A **right-hand limit** restricts the condition to a<x<a+δ; a left-hand limit uses a−δ<x<a. When both sides accumulate in D, the two-sided limit exists exactly when both one-sided limits exist and agree. The forward implication follows by restricting inputs; for the converse, use the smaller of the two δ values. For f(x)=|x|/x on x≠0, the right limit is one and the left limit −1, so there is no two-sided limit.

### Step by step: the ε–δ definition of a limit

This part takes the definition one word at a time, plays it as a game, proves two limits with every inequality justified, turns the proof into a function that returns δ, draws the band and the window, and shows a function that has no limit together with the quantifier that fails. Lesson 037 did the same for sequences. The new feature is that the challenger's second move is a real number `x` near `a` instead of an index `n` beyond `N`.

#### Idea 1: accumulation point

**Say it aloud.** "a is an accumulation point of D" means "every interval around a, however short, contains a point of D other than a". Other books say "cluster point" or "limit point" for the same thing. Read `D ⊆ ℝ` as "D is a subset of the real numbers".

**How to think about it.**

1. *What kind of statement is it?* A statement about a point `a` and a set `D`, the domain. It does not mention the function. It asks: can inputs from `D` get arbitrarily close to `a` without being `a`?
2. *Does `a` have to be in `D`?* No. For `D = (0, 1)`, the point 0 is an accumulation point and is not in `D`. For `D` = all real numbers except 1, the point 1 is an accumulation point.
3. *What is a point that fails?* For `D = {1, 2, 3}`, the point 2 is in `D` but is not an accumulation point: the interval `(1.5, 2.5)` contains no point of `D` other than 2. Such a point is called **isolated**.
4. *Why does the definition of a limit need it?* The definition below says "every allowed x near a has output near L". If no allowed `x` is near `a`, that sentence is true for every `L` (a statement about all members of an empty collection is true), and "the limit" would be every number at once. The requirement removes that case.

#### Idea 2: read the definition one quantifier at a time

```text
lim_{x→a} f(x) = L   means   ∀ε > 0   ∃δ > 0   ∀x ∈ D   ( 0 < |x − a| < δ   ⇒   |f(x) − L| < ε )
```

**Say it aloud.** Symbol by symbol: "the limit of f of x as x approaches a equals L means: for every epsilon greater than zero there exists a delta greater than zero such that, for every x in D, if zero is less than the absolute value of x minus a, and that is less than delta, then the absolute value of f of x minus L is less than epsilon". δ is the Greek letter delta. By meaning: "however small an output tolerance you ask for, there is an input tolerance such that every allowed input within it, other than a itself, has its output within the output tolerance of L". How not to say it: do not say "f of x gets closer to L as x gets closer to a"; like "closer and closer" for sequences, that is true of wrong limits too. Do not say "the limit is what you get by plugging in a": the definition never evaluates `f` at `a`. Do not say "x equals a in the limit": `x ≠ a` throughout.

**How to think about it.** Take the pieces in order and ask who chooses each one, and what it may depend on.

1. `∀ε > 0`: the **challenger** names an output tolerance. It is a distance on the vertical (output) axis. You may not restrict it.
2. `∃δ > 0`: **your reply**, an input tolerance. It is a distance on the horizontal (input) axis. You choose it after seeing ε, so it may depend on ε. It may also depend on the point `a` and on the function, which are fixed before the game. It must be positive.
3. `∀x ∈ D with 0 < |x − a| < δ`: the challenger picks any allowed input inside your window, other than `a`. You chose δ before `x` was named, so δ cannot depend on `x`.
4. `|f(x) − L| < ε`: the test. The output must land in the ε band around `L`.

*What do the two inequalities on x say?* `|x − a| < δ` says `x` is in the open interval `(a − δ, a + δ)`: the **δ window**. `0 < |x − a|` says `x ≠ a`: the centre of the window is removed. A window with its centre removed is called a **punctured** window.

*What is fixed and what varies?* `f`, `D`, `a` and `L` are fixed. ε varies over all positive numbers. δ is your answer to each ε. `x` varies over the punctured window.

*What does winning mean?* A strategy: a rule that turns every ε into a δ that works. A proof of a limit is that rule plus the reason it always works. In this lesson the rule is a Python function `delta_for(eps)`.

*What is it not saying?* Nothing about `f(a)`: it may be undefined, or defined and different from `L`. Nothing about the largest possible δ: any working δ is acceptable, and a smaller δ than a working one also works, because a narrower window contains fewer inputs to test.

*What is the smallest example?* A constant function `f(x) = 5`: `|f(x) − 5| = 0 < ε` for every `x`, so any δ works, for example δ = 1.

**By hand, every step.** A first game, with a straight line: `f(x) = 3x + 1` at `a = 2`, claimed limit `L = 7`.

```text
Scratch work (not the proof): what does the output error look like?
1. |f(x) − 7| = |3x + 1 − 7|               definition of f
2.            = |3x − 6|                   1 − 7 = −6
3.            = |3(x − 2)|                 factor out 3
4.            = 3|x − 2|                   |uv| = |u||v| and |3| = 3
5. 3|x − 2| < ε  exactly when  |x − 2| < ε/3      divide by the positive number 3
So the reply is δ = ε/3.

The proof, in the order of the quantifiers:
6. Let ε > 0 be given.
7. Choose δ = ε/3. It is positive because ε is.
8. Let x satisfy 0 < |x − 2| < δ.
9. |f(x) − 7| = 3|x − 2| < 3δ = 3 · (ε/3) = ε.    step 4, then step 8, then step 7
```

Rounds of the game: ε = 3 gets δ = 1. ε = 0.03 gets δ = 0.01. ε = 1/1000 gets δ = 1/3000. Check one round with a number: ε = 0.03, δ = 0.01, and the input `x = 2.009` is inside the window; `f(2.009) = 7.027`, and `|7.027 − 7| = 0.027 < 0.03`. The scratch work runs backwards from the goal to find δ. The proof runs forwards from δ to the goal. Only the forward direction is the proof.

#### Idea 3: `x² → 9` as `x → 3`, where one factor depends on `x`

**Say it aloud.** Read `|x² − 9| = |x − 3||x + 3|` as "the absolute value of x squared minus nine equals the absolute value of x minus three times the absolute value of x plus three". Read `δ = min(1, ε/7)` as "delta equals the minimum of one and epsilon over seven". By meaning: "use the smaller of the two input tolerances, so that both requirements hold at once".

**How to think about it.** For the straight line, the output error was a constant times `|x − 2|`. Here it is `|x + 3|` times `|x − 3|`, and the multiplier `|x + 3|` changes with `x`. You cannot set δ = ε/`|x + 3|`, because δ must be chosen before `x`. The standard method has two stages. Stage 1: agree in advance to look only at inputs within distance 1 of 3. For those inputs the multiplier is below a fixed number. Stage 2: with that fixed number in place of the multiplier, proceed as for the straight line. The final δ must satisfy both stages, so it is the minimum of the two tolerances.

**By hand, every step.**

```text
Scratch work.
1. |x² − 9| = |(x − 3)(x + 3)|             difference of squares (lesson 011)
2.          = |x − 3| · |x + 3|            |uv| = |u||v|
3. Stage 1: suppose |x − 3| < 1.
4.   Then 2 < x < 4.                        two-sided form of |x − 3| < 1
5.   Then 5 < x + 3 < 7.                    add 3 to all three parts
6.   So |x + 3| < 7.                        x + 3 is positive and below 7
7. Stage 2: then |x² − 9| ≤ 7|x − 3|, and 7|x − 3| < ε when |x − 3| < ε/7.
8. Both stages hold when |x − 3| < 1 and |x − 3| < ε/7, that is, when |x − 3| < min(1, ε/7).

The proof.
9.  Let ε > 0 be given.
10. Choose δ = min(1, ε/7). It is positive, and δ ≤ 1 and δ ≤ ε/7.      a minimum is at most each of its arguments
11. Let x satisfy 0 < |x − 3| < δ.
12. |x − 3| < δ ≤ 1, so |x + 3| < 7.                                     steps 3 to 6
13. |x² − 9| = |x − 3| · |x + 3|                                         step 2
14.          < δ · 7                                                     step 11 and step 12; all factors are nonnegative
15.          ≤ (ε/7) · 7 = ε.                                            δ ≤ ε/7
```

Rounds of the game. Predict the δ column before reading it.

| Challenger: ε | ε/7 | Reply: δ = min(1, ε/7) | Which stage decides δ |
|---|---|---|---|
| 14 | 2 | 1 | stage 1 (the cap at 1) |
| 7 | 1 | 1 | both agree |
| 1 | 1/7 | 1/7 | stage 2 |
| 1/100 | 1/700 | 1/700 | stage 2 |
| 1/1000000 | 1/7000000 | 1/7000000 | stage 2 |

Why the cap matters: for ε = 14, the reply δ = ε/7 = 2 without the cap would allow `x = 4.9`, where `|x + 3| = 7.9`, and `|x² − 9| = 15.01`, which is not below 14. The bound `|x + 3| < 7` was proved only for inputs within 1 of 3.

Check with a number: ε = 1/100, δ = 1/700 ≈ 0.001429. Take `x = 3.001`: `x² = 9.006001`, error 0.006001 < 0.01. The largest δ that works for ε = 1/100 is `√9.01 − 3 ≈ 0.001666`; the proof's δ is smaller, and that is acceptable. The definition asks for some δ.

**In Python, line by line.** `delta_for` is the strategy. `check_window` tests it at 4 000 exact rational inputs inside the punctured window. The last lines test a tempting wrong strategy.

<!-- run:038-01 -->
```python
from fractions import Fraction


def f(x):
    return x * x


def delta_for(eps):
    """The reply in the game for f(x) = x*x at a = 3 with L = 9: a delta that works for this eps."""
    return min(Fraction(1), eps / 7)


def check_window(eps, delta, points_per_side=2000):
    """Test |f(x) - 9| < eps at many x with 0 < |x - 3| < delta. Return the worst error seen, or a failing x."""
    worst = Fraction(0)
    for k in range(1, points_per_side + 1):
        step = delta * k / (points_per_side + 1)       # 0 < step < delta
        for x in (3 - step, 3 + step):
            error = abs(f(x) - 9)
            if not error < eps:
                return ("FAIL at x =", x)
            worst = max(worst, error)
    return worst


print("eps       | delta = min(1, eps/7) | worst error at 4000 points | worst/eps")
for eps in [Fraction(14), Fraction(7), Fraction(1), Fraction(1, 100), Fraction(1, 10**6)]:
    delta = delta_for(eps)
    worst = check_window(eps, delta)
    print(f"{str(eps):9} | {str(delta):21} | {float(worst):26.10f} | {float(worst / eps):.4f}")

# A delta that is too generous: the value 6 is |x + 3| at x = 3 itself, not a bound for nearby x.
eps = Fraction(1)
bad_delta = eps / 6
print("with delta = eps/6:", check_window(eps, bad_delta))
x = 3 + bad_delta * Fraction(99, 100)
print("x =", x, " |x - 3| < delta:", abs(x - 3) < bad_delta, " |x*x - 9| =", abs(f(x) - 9), "=", float(abs(f(x) - 9)))
```
<!-- out:038-01 -->
```text
eps       | delta = min(1, eps/7) | worst error at 4000 points | worst/eps
14        | 1                     |               6.9960022488 | 0.4997
7         | 1                     |               6.9960022488 | 0.9994
1         | 1/7                   |               0.8771022703 | 0.8771
1/100     | 1/700                 |               0.0085691838 | 0.8569
1/1000000 | 1/7000000             |               0.0000008567 | 0.8567
with delta = eps/6: ('FAIL at x =', Fraction(37967, 12006))
x = 633/200  |x - 3| < delta: True  |x*x - 9| = 40689/40000 = 1.017225
```

- `def delta_for(eps): return min(Fraction(1), eps / 7)` is step 10 of the proof. Say: "delta for epsilon is the minimum of one and epsilon over seven". With a `Fraction` argument the result is exact.
- `check_window` builds inputs on both sides of 3. `step = delta * k / (points_per_side + 1)` runs through 2 000 distances strictly between 0 and δ, so every tested `x` satisfies `0 < |x − 3| < δ`. The input 3 itself is never tested, as the definition requires.
- `error = abs(f(x) - 9)` is the output error. If one error is not below ε the function returns at once with the failing input. Otherwise it returns the largest error it saw.
- The table: for each of the five challenges, the worst error is below ε (the last column is below 1). For ε = 14 the worst error is about half of ε: the cap at 1 made δ much smaller than necessary. For small ε the ratio settles near 0.857, which is 6/7: near 3 the multiplier `|x + 3|` is about 6, and the proof budgeted for 7.
- The three statements after the comment below the loop test δ = ε/6 with ε = 1. The check fails and reports the first failing input it met, `37967/12006 ≈ 3.1623`. The final two statements choose and print another failing input: the input `x = 633/200 = 3.165` is inside that window and has error `40689/40000 = 1.017225`, above 1.

What the check does and does not prove. It tests five tolerances and 4 000 inputs for each. The definition quantifies over every positive ε and every real `x` in the punctured window: infinitely many of each, and almost all of those `x` are not rational numbers a program can write down. So the passing rows are evidence, and the proof (steps 9 to 15) is what establishes the limit. The failing row is different: one failing input is a complete disproof of the strategy δ = ε/6, because the definition says "for every x".

**Picture.** Look at the left panel first. The horizontal dotted band is the challenger's ε = 2: outputs between 7 and 11. The vertical hatched strip is the reply δ = min(1, 2/7) ≈ 0.286: inputs between 2.71 and 3.29. The thick part of the curve is the graph over the window, and it lies wholly inside the band: it enters and leaves through the sides of the strip, never through the top or bottom of the band. The hollow circle at (3, 9) is a reminder that the input 3 itself is not tested. The right panel is the round ε = 0.5: a thinner band, and a narrower strip. Conclude: a limit means that for every horizontal band around `L` there is a vertical strip around `a` over which the graph stays in the band.

![Two plots of the parabola near x = 3, each with a horizontal band around the output 9 and a vertical strip around the input 3; the part of the curve over the strip lies inside the band, and both band and strip are narrower in the second plot](../../figures/038_epsilon_delta.png)

**Moving picture.** [Answer an epsilon band with a delta window](../../viz/pages/038_epsilon_delta.html) Challenge x² near a = 3 and L = 9 with ε = 2, then halve the band. Compare the lesson’s reply δ = min(1, ε/7) with the largest valid window, and test the jump |x|/x at 0. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for ε and the jump’s trial δ, choices of function and reply, 2 questions to answer before you look, and a Python program that prints the same numbers. First factor |x² − 9| and calculate min(1, 2/7) by hand.

**Common mistake.** Bounding the changing factor by its value at the point. At `x = 3` the factor `|x + 3|` equals 6, so it is tempting to write `|x² − 9| = 6|x − 3|` and reply δ = ε/6. The run shows the failure: with ε = 1 and δ = 1/6, the input 3.165 gives an error of 1.017225. For inputs to the right of 3 the factor is larger than 6. How to notice: the factor was evaluated at the one input the definition excludes. The repair: stage 1, a bound that holds for every input in a window (here 7 on the window of radius 1).

#### Idea 4: a limit where the function has no value

**Say it aloud.** Read `(x² − 1)/(x − 1) = x + 1 for x ≠ 1` as "x squared minus one, over x minus one, equals x plus one, for x not equal to one". The condition is part of the sentence. Without it the sentence is false, because the left side has no value at 1.

**How to think about it.** Two different functions are in play. `g(x) = (x² − 1)/(x − 1)` has domain "all reals except 1". `h(x) = x + 1` has domain "all reals". They agree at every input where both are defined. The limit at 1 looks only at inputs other than 1, so it cannot tell them apart: both have limit 2 at 1. The value at 1 is a separate question: `h(1) = 2`, and `g(1)` does not exist.

**By hand, every step.**

```text
1. For x ≠ 1: x² − 1 = (x − 1)(x + 1).            difference of squares
2. For x ≠ 1: g(x) = (x − 1)(x + 1)/(x − 1) = x + 1.     divide by x − 1, allowed because x − 1 ≠ 0
3. |g(x) − 2| = |x + 1 − 2| = |x − 1|.             for x ≠ 1
4. Let ε > 0. Choose δ = ε. If 0 < |x − 1| < δ, then x ≠ 1 and |g(x) − 2| = |x − 1| < δ = ε.
```

The condition `0 < |x − 1|` in the definition is exactly what makes step 2 legal for every tested input.

<!-- run:038-02 -->
```python
from fractions import Fraction


def g(x):
    """The quotient (x*x - 1)/(x - 1). Not defined at x = 1."""
    return (x * x - 1) / (x - 1)


print("x               | g(x)            | |g(x) - 2|  | |x - 1|")
for h in [Fraction(1, 2), Fraction(-1, 10), Fraction(1, 1000), Fraction(-1, 10**6)]:
    x = 1 + h
    print(f"{str(x):15} | {str(g(x)):15} | {str(abs(g(x) - 2)):11} | {abs(x - 1)}")

try:
    g(Fraction(1))
except ZeroDivisionError as e:
    print("g(1):", type(e).__name__, "-", e)
```
<!-- out:038-02 -->
```text
x               | g(x)            | |g(x) - 2|  | |x - 1|
3/2             | 5/2             | 1/2         | 1/2
9/10            | 19/10           | 1/10        | 1/10
1001/1000       | 2001/1000       | 1/1000      | 1/1000
999999/1000000  | 1999999/1000000 | 1/1000000   | 1/1000000
g(1): ZeroDivisionError - Fraction(1, 0)
```

- `g` computes the quotient as written, with exact fractions. The loop evaluates it at four inputs near 1, on both sides.
- In every row the last two columns are equal: the output error equals the input distance, as step 3 says.
- `g(Fraction(1))` divides by zero. The `try` block catches the error and prints its type: `ZeroDivisionError`. The function has no value at 1, and the limit 2 exists anyway.

#### Idea 5: one-sided limits, and a function with no limit

**Say it aloud.** Read `lim_{x→a⁺} f(x)` as "the limit of f of x as x approaches a from the right", or "from above". Read `lim_{x→a⁻} f(x)` as "the limit as x approaches a from the left". The negation of the definition is `∃ε > 0 ∀δ > 0 ∃x ∈ D with 0 < |x − a| < δ and |f(x) − L| ≥ ε`: "there is a tolerance such that every window, however narrow, contains an allowed input whose output misses the band".

**How to think about it.** A right-hand limit plays the same game with the window cut in half: only `a < x < a + δ` is tested. To show that a two-sided limit does not exist you become the challenger. You name one ε. For every δ the other side proposes, you exhibit one input inside the punctured window whose output is at least ε from `L`. This must be done for every candidate `L`.

**By hand, every step.** `s(x) = |x|/x` for `x ≠ 0`. For `x > 0`, `|x| = x` and `s(x) = 1`. For `x < 0`, `|x| = −x` and `s(x) = −1`.

```text
Right-hand limit is 1: for any ε, any δ works: if 0 < x < δ then |s(x) − 1| = |1 − 1| = 0 < ε.
Left-hand limit is −1: if −δ < x < 0 then |s(x) − (−1)| = 0 < ε.

No two-sided limit. To show: for every L there is ε > 0 such that every δ > 0 fails.
1. Let L be any real number. Choose ε = 1.
2. Let δ > 0 be any proposed window.
3. The inputs x = δ/2 and x = −δ/2 both satisfy 0 < |x| < δ.       half of δ is positive and below δ
4. Their outputs are s(δ/2) = 1 and s(−δ/2) = −1.
5. If both outputs were inside the band: |1 − L| < 1 and |−1 − L| < 1.
6. Then 2 = |1 − (−1)| ≤ |1 − L| + |L − (−1)| < 1 + 1 = 2.          triangle inequality through L
7. 2 < 2 is false. So one of the two inputs has |s(x) − L| ≥ 1.
```

The quantifier that fails is `∃δ`, for the tolerance ε = 1. This is the argument that showed `(−1)^n` has no limit in lesson 037, with "an even and an odd index beyond N" replaced by "a positive and a negative input inside the window".

<!-- run:038-03 -->
```python
from fractions import Fraction


def sgn(x):
    """|x|/x for x != 0: 1 for positive x, -1 for negative x."""
    return abs(x) / x


def escaping_input(L, delta):
    """For a claimed limit L at 0 and a claimed delta, return x with 0 < |x| < delta and |sgn(x) - L| >= 1."""
    for x in (delta / 2, -delta / 2):
        if abs(sgn(x) - L) >= 1:
            return x
    return None


print("claimed L | claimed delta | x with 0 < |x| < delta | sgn(x) | |sgn(x) - L|")
for L in [Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 3)]:
    for delta in [Fraction(1), Fraction(1, 10**9)]:
        x = escaping_input(L, delta)
        print(f"{str(L):>9} | {str(delta):>13} | {str(x):>22} | {str(sgn(x)):>6} | {abs(sgn(x) - L)}")
```
<!-- out:038-03 -->
```text
claimed L | claimed delta | x with 0 < |x| < delta | sgn(x) | |sgn(x) - L|
        0 |             1 |                    1/2 |      1 | 1
        0 |  1/1000000000 |           1/2000000000 |      1 | 1
        1 |             1 |                   -1/2 |     -1 | 2
        1 |  1/1000000000 |          -1/2000000000 |     -1 | 2
       -1 |             1 |                    1/2 |      1 | 2
       -1 |  1/1000000000 |           1/2000000000 |      1 | 2
      1/3 |             1 |                   -1/2 |     -1 | 4/3
      1/3 |  1/1000000000 |          -1/2000000000 |     -1 | 4/3
```

- `escaping_input(L, delta)` is the challenger's strategy from steps 3 to 7: it tries `δ/2` and `−δ/2` and returns the first whose output is at least 1 away from `L`.
- The loops try four claimed limits and two claimed windows. Every row ends with a distance of at least 1.
- Read one row aloud: "claimed limit one third, claimed delta one billionth: the input minus one over two billion is inside the window, its output is minus one, at distance four thirds from the claimed limit".

Eight defeated claims are evidence; steps 1 to 7 defeat every claim.

**Picture.** Left panel: a function that is continuous at 1; the filled dot is its value, and the value equals the limit. Middle panel: the quotient from Idea 4 with the value 7 assigned at 1. The hollow circle marks the limit 2, which is not a value; the square marks the assigned value. Right panel: `|x|/x`. The dotted band is the candidate `L = 1` with ε = 1, the open band `(0, 2)`. The hatched strip is one δ window. The thick segment at height −1 is the part of the graph over the left half of the window: it is outside the band, and it is there for every window, however narrow. Conclude: "limit" and "value" are separate facts, and a limit can fail to exist even when the function is bounded and piecewise constant.

![Three plots: a line with a filled point on it; the same line with a hole at height 2 and a separate point at height 7; and a step from −1 to 1 at zero with a band around 1 and a vertical window whose left half contains outputs outside the band](../../figures/038_limit_vs_value.png)

**Why a researcher cares.** The derivative, which the next lesson defines, is a limit of exactly the "hole" type: the difference quotient `[f(a + h) − f(a)]/h` has no value at `h = 0`, and the derivative is its limit there. For a scalar function of several parameters, a **partial derivative** is this limit when one parameter changes and the others stay fixed. The **gradient** is the vector of those partial derivatives, where they exist; lesson [045](045_multivariable_derivatives_and_jacobians.md) develops it. For example, for `f(u, v) = u² + v²`, the quotients for changing `u` and `v` are `2u + h` and `2v + h`, so the gradient is `(2u, 2v)`. A training program may also return a chosen value at a corner where a derivative limit does not exist. The main tutorial meets this in [Math foundations 3A, section B.6](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) ("it does not instruct us to divide by zero") and shows the two-sided failure in [section B.9](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), where the quotient for `|x|` at 0 is `|h|/h`: the function of Idea 5. A network that uses ReLU (the function `ReLU(x) = max(0, x)`, which returns zero for negative inputs and the input otherwise), as this repository's feed-forward layer does at [`code/transformer.py`, line 123](../../../code/transformer.py), has such a corner at 0 in each unit. At that corner, `[ReLU(h) − ReLU(0)]/h` equals 0 for `h < 0` and 1 for `h > 0`, so no two-sided derivative exists. PyTorch uses a chosen backward value at such points (primary source 6); that convention does not create the missing limit. A researcher who thinks "the limit is the value at the point" cannot make sense of a gradient check, and one who chooses the step of a numerical check "as small as possible" meets the float effects in this lesson's investigation.

## Limit laws come from error estimates

Constant functions have their constant as a limit; x has limit a at a because choosing δ=ε controls its error. Suppose f→A and g→B at the same accumulation point, with both functions defined on the common domain being considered. Then f+g→A+B: make each error below ε/2 and add them with the triangle inequality.

For products, use the identity `fg−AB=f(g−B)+B(f−A)`. First make |f−A|<1, giving |f|<|A|+1. Also make `|g−B|<ε/[2(|A|+1)]` and `|f−A|<ε/[2(|B|+1)]`. Choosing the minimum of these three input thresholds gives |fg−AB|<ε. This proves the product law even when A or B is zero.

If B≠0, eventually |g−B|<|B|/2, so |g|>|B|/2 and g is nonzero. Now `|1/g−1/B|=|g−B|/(|g||B|)≤2|g−B|/|B|²`, which tends to zero. Combining this with the product law proves the quotient law f/g→A/B. It has no conclusion when B=0; that case needs a separate argument. Repeated sums and products prove continuity of polynomials once continuity is defined below.

The **squeeze theorem** says that if p(x)≤f(x)≤q(x) near a and p,q both tend to L, then f→L. Put both bounds between L−ε and L+ε; the trapped output lies there too. For example, if |v(x)|≤1, then |x²v(x)|≤x², so x²v(x)→0 at zero regardless of oscillations in v. A finite table does not establish the assumed bound on v.

### Step by step: the limit laws

A limit law is a way to build a new δ strategy from old ones. This part slows down the sum law, the product law, the reciprocal step of the quotient law and the squeeze theorem, and then writes the first two as Python functions that take strategies and return a strategy.

#### Idea 1: the sum law and the "ε over two" move

**Say it aloud.** Read `f → A` as "f tends to A" (at the point under discussion). The sum law: "if f tends to A and g tends to B at a, then f plus g tends to A plus B at a". By meaning: "the limit of a sum is the sum of the limits, when both limits exist".

**How to think about it.** The output error of the sum is `|(f(x) + g(x)) − (A + B)|`. Regroup it as `|(f(x) − A) + (g(x) − B)|`. The triangle inequality bounds it by the two separate errors. There are two pieces, so each piece is given half of ε. Each piece comes with its own δ; the smaller of the two windows satisfies both. This is the same move as "past both thresholds, take the larger N" for sequences; for windows, "inside both" means "take the smaller δ".

**By hand, every step.**

```text
To show: f + g → A + B at a.   May be assumed: f → A and g → B at a.
1. Let ε > 0. Then ε/2 > 0.
2. f → A, used with ε/2: there is δ1 > 0 with |f(x) − A| < ε/2 whenever 0 < |x − a| < δ1.
3. g → B, used with ε/2: there is δ2 > 0 with |g(x) − B| < ε/2 whenever 0 < |x − a| < δ2.
4. Choose δ = min(δ1, δ2). Let 0 < |x − a| < δ. Then x is in both windows.
5. |(f(x) + g(x)) − (A + B)| = |(f(x) − A) + (g(x) − B)|       regroup
6.                           ≤ |f(x) − A| + |g(x) − B|         triangle inequality
7.                           < ε/2 + ε/2 = ε.                  steps 2 and 3
```

Concrete case at `a = 2`: `f(x) = x` with `A = 2` (strategy δ = ε) and `g(x) = 3x + 1` with `B = 7` (strategy δ = ε/3). For ε = 1: δ1 = 1/2, δ2 = (1/2)/3 = 1/6, δ = 1/6. Direct check: the sum is `4x + 1` with limit 9, and `|4x + 1 − 9| = 4|x − 2| < 4/6 < 1` inside the window.

#### Idea 2: the product law

**Say it aloud.** Read `fg − AB = f(g − B) + B(f − A)` as "f g minus A B equals f times the quantity g minus B, plus B times the quantity f minus A". By meaning: "the error of a product splits into the error of g, scaled by f, plus the error of f, scaled by B".

**How to think about it.** First verify the identity; then ask what must be small. The first piece is `|f| · |g − B|`: the error of `g` multiplied by the size of `f`. The size of `f` changes with `x`, the same difficulty as `|x + 3|` in the last section, and it is handled the same way: stage 1 confines `f` near `A` so that `|f| < |A| + 1`. The second piece is `|B| · |f − A|`. Each piece gets half of ε. The denominators use `|A| + 1` and `|B| + 1`, not `|A|` and `|B|`, so that nothing is divided by zero when a limit is 0.

**By hand, every step.**

```text
The identity:
1. f(g − B) + B(f − A) = fg − fB + Bf − BA       distribute twice
2.                     = fg − AB                 −fB + Bf = 0 and BA = AB

To show: fg → AB at a.
3. Let ε > 0.
4. Requirement (i): |f(x) − A| < 1.                    gives |f(x)| = |(f(x) − A) + A| ≤ |f(x) − A| + |A| < 1 + |A|
      (Add and subtract A, then apply the triangle inequality.)
5. Requirement (ii): |g(x) − B| < ε / (2(|A| + 1)).    a positive tolerance, so g → B supplies a window
6. Requirement (iii): |f(x) − A| < ε / (2(|B| + 1)).   a positive tolerance, so f → A supplies a window
7. Choose δ = the minimum of the three windows. Let 0 < |x − a| < δ. All three requirements hold.
8. |f(x)g(x) − AB| = |f(x)(g(x) − B) + B(f(x) − A)|            the identity
9.                 ≤ |f(x)| · |g(x) − B| + |B| · |f(x) − A|    triangle inequality and |uv| = |u||v|
10.                < (|A| + 1) · ε/(2(|A| + 1)) + |B| · ε/(2(|B| + 1))     (i) with (ii); and (iii)
11.                ≤ ε/2 + ε/2 = ε.                            the first product is ε/2; |B|/(|B| + 1) < 1
```

Concrete case at `a = 2` with the same `f` and `g`: `A = 2`, `B = 7`. (i) needs `|x − 2| < 1`. (ii) needs `|g − 7| < ε/(2 · 3) = ε/6`, which `g`'s strategy delivers for `|x − 2| < ε/18`. (iii) needs `|f − 2| < ε/(2 · 8) = ε/16`, that is `|x − 2| < ε/16`. So δ = min(1, ε/18, ε/16) = min(1, ε/18). For ε = 1 that is 1/18.

#### Idea 3: the reciprocal step, and where `B ≠ 0` is used

**Say it aloud.** Read `|1/g − 1/B| = |g − B| / (|g||B|)` as "the absolute value of one over g minus one over B equals the absolute value of g minus B, over the product of the absolute values of g and B".

**By hand, every step.**

```text
To show: if g → B and B ≠ 0, then 1/g → 1/B.
1. |B|/2 > 0 because B ≠ 0.                      hypothesis B ≠ 0 used: this is a legal tolerance
2. Stage 1: require |g(x) − B| < |B|/2.
3. Then |g(x)| ≥ |B| − |g(x) − B| > |B| − |B|/2 = |B|/2.      reverse triangle inequality (lesson 037)
4. So g(x) ≠ 0 and 1/|g(x)| < 2/|B|.             a larger positive denominator gives a smaller fraction
5. 1/g(x) − 1/B = (B − g(x)) / (g(x) B)          common denominator
6. |1/g(x) − 1/B| = |g(x) − B| / (|g(x)| |B|) ≤ 2|g(x) − B| / |B|².       step 4; the numerator may be zero
7. Stage 2: require also |g(x) − B| < ε|B|²/2. Then |1/g(x) − 1/B| ≤ 2|g(x) − B|/|B|² < ε.
8. δ = the smaller of the two windows that g → B supplies for the tolerances |B|/2 and ε|B|²/2.
```

With `B = 0` step 1 fails, and so it should: `g(x) = x` tends to 0 at 0, and `1/x` has no limit there. The law gives no conclusion in that case, in either direction: `x/x` has the limit 1 at 0 although its denominator tends to 0. A law whose hypothesis fails says nothing; the limit must then be found another way.

**In Python, line by line.** A strategy is a function from ε to δ. A limit law is a function that takes strategies and returns a strategy. Functions that take and return functions were introduced in lesson 034; `lambda eps: …` writes a small unnamed function.

<!-- run:038-04 -->
```python
from fractions import Fraction


def delta_sum(delta_f, delta_g):
    """Strategy for f + g from strategies for f and g: give each half of eps."""
    return lambda eps: min(delta_f(eps / 2), delta_g(eps / 2))


def delta_product(delta_f, delta_g, A, B):
    """Strategy for f * g from strategies for f -> A and g -> B (the lesson's three requirements)."""
    def strategy(eps):
        d1 = delta_f(Fraction(1))                      # makes |f - A| < 1, so |f| < |A| + 1
        d2 = delta_g(eps / (2 * (abs(A) + 1)))         # makes |g - B| < eps / (2(|A| + 1))
        d3 = delta_f(eps / (2 * (abs(B) + 1)))         # makes |f - A| < eps / (2(|B| + 1))
        return min(d1, d2, d3)
    return strategy


a = Fraction(2)
f = lambda x: x                      # f(x) = x       -> A = 2 at a = 2, with delta = eps
g = lambda x: 3 * x + 1              # g(x) = 3x + 1  -> B = 7 at a = 2, with delta = eps/3
delta_f = lambda eps: eps
delta_g = lambda eps: eps / 3
A, B = f(a), g(a)

d_sum = delta_sum(delta_f, delta_g)
d_prod = delta_product(delta_f, delta_g, A, B)


def worst_error(h, limit, delta, n=1000):
    """Largest |h(x) - limit| over 2n points x with 0 < |x - a| < delta."""
    worst = Fraction(0)
    for k in range(1, n + 1):
        step = delta * k / (n + 1)
        worst = max(worst, abs(h(a - step) - limit), abs(h(a + step) - limit))
    return worst


print("eps    | delta for f+g | worst error | delta for f*g | worst error")
for eps in [Fraction(1), Fraction(1, 10), Fraction(1, 1000)]:
    ds, dp = d_sum(eps), d_prod(eps)
    ws = worst_error(lambda x: f(x) + g(x), A + B, ds)
    wp = worst_error(lambda x: f(x) * g(x), A * B, dp)
    print(f"{str(eps):6} | {str(ds):13} | {float(ws):11.6f} | {str(dp):13} | {float(wp):11.6f}")
    assert ws < eps and wp < eps
```
<!-- out:038-04 -->
```text
eps    | delta for f+g | worst error | delta for f*g | worst error
1      | 1/6           |    0.666001 | 1/18          |    0.730741
1/10   | 1/60          |    0.066600 | 1/180         |    0.072242
1/1000 | 1/6000        |    0.000666 | 1/18000       |    0.000722
```

- `delta_sum(delta_f, delta_g)` returns a new function. Given ε, that function asks each old strategy for a window for ε/2 and returns the smaller. This is steps 1 to 4 of the sum proof. Say: "delta sum of delta f and delta g is the strategy that sends epsilon to the minimum of delta f of epsilon over two and delta g of epsilon over two".
- `delta_product` defines an inner function `strategy` and returns it. Its three lines `d1`, `d2`, `d3` are requirements (i), (ii), (iii) of the product proof, each obtained by calling an old strategy with the tolerance that the proof names.
- `f`, `g`, `delta_f`, `delta_g` are the concrete case: the functions `x` and `3x + 1` at `a = 2`, with their strategies δ = ε and δ = ε/3. `A, B = f(a), g(a)` are their limits there, 2 and 7.
- `worst_error(h, limit, delta)` measures the largest output error of a function `h` over 2 000 exact inputs in the punctured window.
- Output: for ε = 1 the sum's strategy gives δ = 1/6 and the product's gives δ = 1/18, the hand values. In every row the worst error is below ε; the `assert` would stop the program otherwise.

What this shows: the laws are constructive. Each proof is a recipe that turns strategies for the parts into a strategy for the whole, and the recipe can be executed. The runs test three tolerances at 2 000 inputs each; the proofs cover every tolerance and every input. The worst errors are about 0.67ε and 0.73ε: the constructed windows are valid and not the largest possible, as usual.

#### Idea 4: the squeeze theorem

**Say it aloud.** "If p of x is at most f of x, which is at most q of x, near a, and p and q both tend to L, then f tends to L." By meaning: "a function trapped between two functions that share a limit has that limit".

**How to think about it.** The squeeze theorem is for functions whose own formula is hard to control but whose size is easy to bound. `v(x)` may oscillate wildly; if `|v(x)| ≤ 1`, then `x² v(x)` is trapped between `−x²` and `x²`, and both of those tend to 0 at 0. The theorem needs the trapping inequality as a hypothesis for all inputs near `a`. A table of values cannot supply it.

**By hand, every step.**

```text
To show: f → L at a.   May be assumed: p(x) ≤ f(x) ≤ q(x) for 0 < |x − a| < r, and p → L, q → L.
1. Let ε > 0.
2. p → L gives δ1 with L − ε < p(x) < L + ε on its punctured window.       two-sided form
3. q → L gives δ2 with L − ε < q(x) < L + ε on its punctured window.
4. Choose δ = min(δ1, δ2, r). Let 0 < |x − a| < δ.
5. L − ε < p(x) ≤ f(x) ≤ q(x) < L + ε.        lower half of step 2, the trapping hypothesis, upper half of step 3
6. So |f(x) − L| < ε.
```

Concrete case: `f(x) = x² sin(1/x)` for `x ≠ 0`. The sine of any number lies between −1 and 1 (lesson 017), so `−x² ≤ f(x) ≤ x²`. Both bounds tend to 0 at 0: `|x² − 0| < ε` when `|x| < √ε`. So δ = `√ε`, and `f → 0` at 0. For ε = 1/100, δ = 1/10.

<!-- run:038-05 -->
```python
import math

print("squeeze: -x^2 <= x^2 sin(1/x) <= x^2")
print("x          | x^2 sin(1/x)   | x^2")
for x in [0.5, 0.1, 0.01, -0.001, 0.0001]:
    value = x * x * math.sin(1 / x)
    print(f"{x:10} | {value:14.3e} | {x * x:.3e}   inside: {-x * x <= value <= x * x}")

print("sin(1/x) alone has no limit at 0:")
print("k  | x = 1/(pi/2 + k*pi) | sin(1/x)")
for k in range(6):
    x = 1 / (math.pi / 2 + k * math.pi)
    print(f"{k:2} | {x:19.6f} | {math.sin(1 / x):+.6f}")
```
<!-- out:038-05 -->
```text
squeeze: -x^2 <= x^2 sin(1/x) <= x^2
x          | x^2 sin(1/x)   | x^2
       0.5 |      2.273e-01 | 2.500e-01   inside: True
       0.1 |     -5.440e-03 | 1.000e-02   inside: True
      0.01 |     -5.064e-05 | 1.000e-04   inside: True
    -0.001 |     -8.269e-07 | 1.000e-06   inside: True
    0.0001 |     -3.056e-09 | 1.000e-08   inside: True
sin(1/x) alone has no limit at 0:
k  | x = 1/(pi/2 + k*pi) | sin(1/x)
 0 |            0.636620 | +1.000000
 1 |            0.212207 | -1.000000
 2 |            0.127324 | +1.000000
 3 |            0.090946 | -1.000000
 4 |            0.070736 | +1.000000
 5 |            0.057875 | -1.000000
```

- This snippet uses floats and `math.sin`, so its numbers are rounded; it illustrates and does not prove.
- The first table evaluates `x² sin(1/x)` at five inputs approaching 0 from both sides and compares with `x²`. `-3.056e-09` means −3.056 × 10⁻⁹. Each value lies between `−x²` and `x²`.
- The second table chooses inputs `x = 1/(π/2 + kπ)`, which approach 0 as `k` grows. There `1/x = π/2 + kπ`, and the sine is +1 for even `k` and −1 for odd `k`.

The second table is the reason the product law cannot be used on `x² · sin(1/x)`: the factor `sin(1/x)` has no limit at 0. Inside every window around 0 there are inputs with output +1 and inputs with output −1, and the argument in the first section, Idea 5 (ε = 1) rules out every candidate limit. The squeeze theorem does not need the limit of that factor; it needs only its bound.

**Picture.** Look first at the two bounding curves: the dashed upper bound `x²` and the dash-dotted lower bound `−x²`. They meet at the origin. The thin solid curve is `x² sin(1/x)`. It oscillates faster and faster toward 0, and it never leaves the shaded region between the bounds. The hollow circle at the origin marks the limit 0, which is not a value of the function. Conclude: the oscillation does not matter; the two bounds force the limit.

![The curve x squared times sine of one over x oscillating between the parabolas x squared and minus x squared, which meet at the origin, where a hollow circle marks the limit](../../figures/038_squeeze.png)

**Common mistake.** Using a law when its hypothesis fails, in either of two ways. First way: "the limit of a product is the product of the limits, and `sin(1/x)` has no limit, so `x² sin(1/x)` has no limit". The run shows values shrinking to 0; the law has a hypothesis (both limits exist) that fails, so it gives no conclusion, and the squeeze theorem gives the limit 0. Second way: "`x/x` at 0: the denominator tends to 0, so the limit does not exist". For every `x ≠ 0`, `x/x = 1`, so the limit is 1. How to notice: before applying a law, state its hypotheses aloud and check each. The repair: when a hypothesis fails, change tools (simplify on the punctured domain, or bound and squeeze); never read "the law does not apply" as "the limit does not exist".

**Why a researcher cares.** Error analyses of numerical code are built from these laws. If each of two computed quantities is within a tolerance of its ideal value, the sum law says how far the sum can be off, and the product law says the product's error involves each error multiplied by the size of the other factor: errors are amplified by magnitudes. The main tutorial's [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md), "Rounding and error: where the information disappears", works through such amplification for float arithmetic. The squeeze pattern, "I cannot compute this quantity, but I can bound it between two things I can compute", is the form of most convergence proofs in optimisation: the error is trapped between 0 and a bound that tends to 0, like the `O(1/K)` bound in lesson [048](048_convexity_smoothness_and_gradient_descent.md).

## Continuity includes the function's value

A function is **continuous at a∈D**, relative to its domain, when for every ε>0 some δ>0 makes `|f(x)−f(a)|<ε` for every x∈D with |x−a|<δ. At an accumulation point this says the limit equals the defined value. At an isolated domain point it holds automatically by excluding all other domain points with a sufficiently small δ. Endpoint continuity on [a,b] uses only inputs in that interval.

The limit laws show sums and products of continuous functions are continuous, as are quotients wherever the denominator is nonzero. Composition also preserves continuity. If g is continuous at a and f at g(a), first obtain an allowed tolerance η on g's output from f's continuity, then obtain δ from g's continuity for that η. This two-stage choice controls `|f(g(x))−f(g(a))|`. Require that the composite is defined for the inputs under discussion.

The **sequential criterion** says f is continuous at a exactly when every sequence x_n∈D with x_n→a satisfies f(x_n)→f(a). For the forward direction, continuity supplies δ for a requested ε; sequence convergence eventually puts x_n inside that δ. Conversely, if continuity fails, some ε₀>0 allows, for every n, a point x_n∈D with |x_n−a|<1/n but |f(x_n)−f(a)|≥ε₀. This sequence approaches a while its outputs fail to approach f(a), contradicting the criterion. The same proof characterizes a function limit using sequences with x_n≠a.

Limits of functions are unique: otherwise choose any punctured-domain sequence approaching a and use uniqueness of its output limit. Such a sequence exists by choosing a domain point within 1/n of an accumulation point. These arguments turn between sequence language and neighborhood language without silently assuming one proves the other.

### Step by step: continuity at a point

This part slows down the definition of continuity and its difference from a limit, the three-question test, composition as a two-stage game, the sequential criterion in both directions, and what continuity can and cannot mean for a function on floats.

#### Idea 1: the definition, and what changed from a limit

```text
f is continuous at a   means   ∀ε > 0   ∃δ > 0   ∀x ∈ D   ( |x − a| < δ   ⇒   |f(x) − f(a)| < ε )
```

**Say it aloud.** Symbol by symbol: "for every epsilon greater than zero there exists a delta greater than zero such that for every x in D, if the absolute value of x minus a is less than delta, then the absolute value of f of x minus f of a is less than epsilon". By meaning: "inputs close to a have outputs close to the output at a". As a slogan: "a small change in the input causes only a small change in the output", where "small" is made exact by the quantifiers. Do not say "f is continuous" without saying where: continuity is first a property at one point, and "continuous on D" means continuous at every point of `D`. Do not use "the graph can be drawn without lifting the pen" as the definition; the lesson's mental-model section says where that picture stops.

**How to think about it.**

1. *What changed from the limit definition?* Two things. The target `L` is replaced by the actual value `f(a)`, so `a` must be in the domain. And the condition `0 < |x − a|` is gone: `x = a` is allowed, and it is harmless because `|f(a) − f(a)| = 0 < ε`.
2. *What is the three-question test at an accumulation point?* (i) Is `f(a)` defined? (ii) Does `lim_{x→a} f(x)` exist? (iii) Are the two equal? Continuity at `a` is "yes" three times. Each "no" is a different kind of failure: a missing value, a missing limit, or a value in the wrong place.
3. *What happens at an isolated point of the domain?* Choose δ so small that the window contains no domain point other than `a`. Then the only `x` to test is `a` itself, and the test passes. So every function is continuous at every isolated point of its domain. This looks like a technicality. Idea 4 shows it is the whole story for functions on floats.
4. *What would break it?* A jump (`|x|/x` with any value assigned at 0), a wrongly placed value (the quotient of the first section with `f(1) = 7`), or oscillation that does not die out (`sin(1/x)` with any value at 0).
5. *What is it not saying?* It does not say the function is smooth, has a slope, or changes slowly. `|x|` is continuous at 0 and has a corner there. And δ may be very small compared with ε: continuity allows a function to be extremely steep.

**By hand, every step.** Two cases from the lesson.

```text
Case 1: f(x) = x² is continuous at 3.
1. f(3) = 9 is defined.
2. The proof of the first section gives, for each ε > 0, δ = min(1, ε/7) with |x² − 9| < ε for 0 < |x − 3| < δ.
3. For x = 3 the error is 0. So |x² − 9| < ε for all |x − 3| < δ. Continuous at 3.

Case 2: f(1) = 7 and f(x) = (x² − 1)/(x − 1) otherwise. Not continuous at 1.
To show the negation: ∃ε > 0 ∀δ > 0 ∃x with |x − 1| < δ and |f(x) − f(1)| ≥ ε.
4. Choose ε = 1.
5. Let δ > 0. Let h = min(δ/2, 1), and x = 1 + h. Then 0 < |x − 1| = h < δ.        h ≤ δ/2 < δ
6. f(x) = x + 1 = 2 + h, and h ≤ 1, so f(x) ≤ 3.                                 x ≠ 1, so the quotient applies
7. |f(x) − f(1)| = |2 + h − 7| = 5 − h ≥ 4 ≥ 1 = ε.                              h ≤ 1
8. Every window contains an input whose output misses the band around f(1) = 7. Not continuous.
```

The three-question test for Case 2: (i) yes, `f(1) = 7`; (ii) yes, the limit is 2; (iii) no, `2 ≠ 7`. The middle panel of the limit-versus-value picture in the first section shows it: the hollow circle and the square are at different heights.

#### Idea 2: composition is a two-stage game

**Say it aloud.** Read `f(g(x))` as "f of g of x". By meaning: "apply g first, then apply f to the result". Read `f ∘ g` as "f composed with g" or "f after g". The Greek letter η is "eta" ("AY-tuh"); here it names an intermediate tolerance.

**How to think about it.** There are two functions in a chain: `x → g(x) → f(g(x))`. The challenger's ε is a tolerance on the final output. Work backwards along the chain. Ask `f`: "how close must your input be to `g(a)` so that your output is within ε of `f(g(a))`?" The answer is a tolerance η. Then ask `g`: "how close must `x` be to `a` so that your output is within η of `g(a)`?" The answer is δ. The tolerance flows backwards through the chain while the values flow forwards. The same backward flow, with derivatives in place of tolerances, is the idea of backpropagation in later lessons.

**By hand, every step.** `g(x) = 3x + 1` at `a = 2`, so `g(a) = 7`. `f(u) = u²` at `u = 7`, so `f(g(a)) = 49`. The composite is `(3x + 1)²`.

```text
Strategy of f at 7: |u² − 49| = |u − 7||u + 7|. If |u − 7| < 1 then 6 < u < 8 and |u + 7| < 15.
   So η = min(1, ε/15) gives |u² − 49| < ε whenever |u − 7| < η.
Strategy of g at 2: |g(x) − 7| = 3|x − 2| < η whenever |x − 2| < η/3.

1. Let ε > 0.
2. η = min(1, ε/15).                         f's continuity at g(a), used with ε
3. δ = η/3.                                  g's continuity at a, used with η
4. Let |x − 2| < δ. Then |g(x) − 7| < η.     step 3
5. Then |f(g(x)) − 49| < ε.                  step 2, applied to the input u = g(x)
```

For ε = 1: η = 1/15 and δ = 1/45. Check with a number: `x = 2.02` is inside the window (0.02 < 1/45 ≈ 0.0222); `g(x) = 7.06`; `f(g(x)) = 49.8436`; error 0.8436 < 1.

<!-- run:038-06 -->
```python
from fractions import Fraction


def delta_compose(delta_f_at_ga, delta_g_at_a):
    """Strategy for f(g(x)) at a: first ask f how close its input must be, then ask g to deliver that."""
    def strategy(eps):
        eta = delta_f_at_ga(eps)          # tolerance allowed on g's output
        return delta_g_at_a(eta)          # tolerance on x that achieves it
    return strategy


a = Fraction(2)
g = lambda x: 3 * x + 1                   # g(2) = 7
f = lambda u: u * u                       # f(7) = 49
delta_g = lambda eta: eta / 3             # |g(x) - 7| = 3|x - 2| < eta when |x - 2| < eta/3
delta_f = lambda eps: min(Fraction(1), eps / 15)   # |u*u - 49| = |u - 7||u + 7| <= 15|u - 7| when |u - 7| < 1

delta = delta_compose(delta_f, delta_g)
print("eps     | eta = min(1, eps/15) | delta = eta/3 | worst |f(g(x)) - 49| over 2001 points")
for eps in [Fraction(30), Fraction(1), Fraction(1, 100)]:
    d = delta(eps)
    worst = Fraction(0)
    for k in range(0, 1001):              # k = 0 is x = a itself: continuity allows it
        step = d * k / 1001
        worst = max(worst, abs(f(g(a - step)) - 49), abs(f(g(a + step)) - 49))
    print(f"{str(eps):7} | {str(delta_f(eps)):20} | {str(d):13} | {float(worst):.6f}")
    assert worst < eps
```
<!-- out:038-06 -->
```text
eps     | eta = min(1, eps/15) | delta = eta/3 | worst |f(g(x)) - 49| over 2001 points
30      | 1                    | 1/3           | 14.984017
1       | 1/15                 | 1/45          | 0.936837
1/100   | 1/1500               | 1/4500        | 0.009324
```

- `delta_compose` returns a strategy that calls the outer function's strategy first and feeds its answer to the inner function's strategy. The order of the two calls is the reverse of the order in which the functions are applied to `x`. Say: "eta is delta f of epsilon; delta is delta g of eta".
- `delta_f` and `delta_g` are the two hand strategies. `delta = delta_compose(delta_f, delta_g)` is the composite strategy.
- The inner loop starts at `k = 0`, so the point `x = a` is among the tested inputs: for continuity, unlike a limit, the centre is included.
- Output: for ε = 1, η = 1/15 and δ = 1/45, the hand values, and the worst error over the window is about 0.937, below 1. For ε = 30 the cap gives η = 1.

#### Idea 3: the sequential criterion

**Say it aloud.** "f is continuous at a exactly when, for every sequence x sub n in D that converges to a, the sequence f of x sub n converges to f of a." By meaning: "continuity is the permission to move a limit inside the function: the limit of f of x sub n is f of the limit of x sub n".

**How to think about it.** This criterion connects the two games: the ε–N game of lesson 037 and the ε–δ game of this lesson. It is used in two directions. To use continuity: when you know `x_n → a` and `f` is continuous at `a`, you may conclude `f(x_n) → f(a)`. The proofs of the next three sections all do this. To disprove continuity: exhibit one sequence `x_n → a` whose outputs do not converge to `f(a)`. One sequence is enough, because the criterion says "every sequence".

**By hand, every step.**

```text
Direction 1. Assume f is continuous at a and x_n → a (x_n in D). To show: f(x_n) → f(a).
1. Let ε > 0.
2. Continuity gives δ > 0 with |f(x) − f(a)| < ε whenever x ∈ D and |x − a| < δ.
3. x_n → a, used with the tolerance δ: there is N with |x_n − a| < δ for all n ≥ N.
      (The δ from continuity plays the role of "ε" in the sequence definition.)
4. For n ≥ N: |f(x_n) − f(a)| < ε.                 step 2 with x = x_n

Direction 2. Assume f is NOT continuous at a. To show: some sequence x_n → a has f(x_n) not → f(a).
5. Not continuous: there is ε0 > 0 such that every δ > 0 fails.       the negated definition
6. For each n, the window δ = 1/n fails: there is x_n ∈ D with |x_n − a| < 1/n and |f(x_n) − f(a)| ≥ ε0.
7. x_n → a.            given ε, choose N > 1/ε; for n ≥ N, |x_n − a| < 1/n ≤ 1/N < ε
8. f(x_n) does not converge to f(a): every term misses the band of half-width ε0.
```

Direction 2 is a proof by contrapositive (lesson 010): "if every sequence behaves, then `f` is continuous" is proved as "if `f` is not continuous, then some sequence misbehaves". Step 6 makes infinitely many choices, one for each `n`; each choice is possible because each window fails.

Concrete use, to disprove continuity: the step function `H(x) = 0` for `x < 0` and `H(x) = 1` for `x ≥ 0`. Take `x_n = −1/n`. Then `x_n → 0`, and `H(x_n) = 0` for every `n`, so `H(x_n) → 0`. But `H(0) = 1`. One sequence violates the criterion, so `H` is not continuous at 0.

#### Idea 4: functions on floats

**How to think about it.** A float function has a domain that is a finite set of numbers, and every point of a finite set is isolated. By Idea 1, item 3, every function on floats is continuous at every float, by the definition, for the trivial reason that a small enough δ window contains only one float. So the definition of continuity cannot distinguish a "good" float function from a "bad" one. Statements such as "ReLU is continuous" and "argmax is not continuous" (argmax returns the index of the largest score, with a specified rule for ties) are statements about the real functions that the code approximates. What can be observed in floats is quantitative: how much the output changes for the smallest available change of input.

**In Python, line by line.**

<!-- run:038-07 -->
```python
from fractions import Fraction
import math


def step(x):
    """0 for x < 0, 1 for x >= 0."""
    return 1 if x >= 0 else 0


print("n       | x_n = -1/n  | step(x_n) | step(0)")
for n in [1, 10, 1000, 10**6]:
    x = Fraction(-1, n)
    print(f"{n:7} | {str(x):11} | {step(x):9} | {step(0)}")

up = math.nextafter(1.0, 2.0)
down = math.nextafter(1.0, 0.0)
print("next float above 1.0: 1.0 +", up - 1.0)
print("next float below 1.0: 1.0 -", 1.0 - down)
print("a window of radius 1e-17 around 1.0 contains these floats:", [x for x in (down, 1.0, up) if abs(x - 1.0) < 1e-17])

relu = lambda x: max(0.0, x)
inputs = (-1e-3, -1e-9, 0.0, 1e-9, 1e-3)
print("relu near 0:", [relu(x) for x in inputs])
print("step near 0:", [step(x) for x in inputs])
print("one-sided check of step at 0: step(0 + 1e-9) == step(0) is", step(1e-9) == step(0.0))
print("the other side:               step(0 - 1e-9) == step(0) is", step(-1e-9) == step(0.0))
```
<!-- out:038-07 -->
```text
n       | x_n = -1/n  | step(x_n) | step(0)
      1 | -1          |         0 | 1
     10 | -1/10       |         0 | 1
   1000 | -1/1000     |         0 | 1
1000000 | -1/1000000  |         0 | 1
next float above 1.0: 1.0 + 2.220446049250313e-16
next float below 1.0: 1.0 - 1.1102230246251565e-16
a window of radius 1e-17 around 1.0 contains these floats: [1.0]
relu near 0: [0.0, 0.0, 0.0, 1e-09, 0.001]
step near 0: [0, 0, 1, 1, 1]
one-sided check of step at 0: step(0 + 1e-9) == step(0) is True
the other side:               step(0 - 1e-9) == step(0) is False
```

- The first loop is the sequence `x_n = −1/n` with exact fractions: `step(x_n)` is 0 in every row, and `step(0)` is 1.
- `math.nextafter(1.0, 2.0)` returns the next float after 1.0 in the direction of 2.0; `math.nextafter(1.0, 0.0)` the next one toward 0.0. The gaps print as about 2.22 × 10⁻¹⁶ above and 1.11 × 10⁻¹⁶ below.
- The list comprehension keeps those of the three floats that lie within 10⁻¹⁷ of 1.0. Only `1.0` itself survives: in the set of floats, 1.0 is an isolated point.
- `relu` is `max(0.0, x)`. Its outputs for inputs from −0.001 to 0.001 are 0, 0, 0, 10⁻⁹, 0.001: outputs change by no more than the inputs do. `step` jumps from 0 to 1 between −10⁻⁹ and 0.
- The last two lines compare `step` slightly to the right and slightly to the left of 0 with its value at 0.

**Common mistake.** Checking continuity by comparing `f(a + tiny)` with `f(a)` on one side. For the step function the right-hand comparison prints `True`: `step(1e-9)` and `step(0.0)` are both 1. The left-hand comparison prints `False`. A jump can sit entirely on one side. How to notice: the definition's window `|x − a| < δ` is two-sided. The repair: probe both sides, at several distances, and treat the result as evidence about the real function; the proof of continuity is an ε–δ argument or a combination of the laws.

**Why a researcher cares.** Gradient-based training moves parameters by small steps and expects the loss to respond by small amounts. Continuity of the loss as a function of the parameters expresses that expectation. Differentiability, introduced next lesson, is an additional condition: continuity alone does not provide a gradient. These real-valued pieces of a Transformer are continuous: sums, products, the exponential inside softmax (which divides each exponentiated score by the sum of all exponentiated scores to produce probabilities), and ReLU, which the feed-forward layer applies at [`code/transformer.py`, line 123](../../../code/transformer.py) and which PyTorch documents as `ReLU(x) = max(0, x)`. With token inputs and any dropout masks fixed, the composition rule gives continuity of these real-valued computations in the parameters. A continuous outer loss then gives a continuous parameter-to-loss map, on the domain where all operations are defined. The step from scores to a chosen token is different. Greedy decoding at [`code/transformer.py`, line 367](../../../code/transformer.py) takes `argmax(-1)`, and argmax is not continuous: Problem 6 at the end of this lesson shows a change of 2 × 10⁻⁶ in one score flipping the chosen token while the probabilities move by 5 × 10⁻⁷. This is why accuracy, exact match and other argmax-based metrics do not supply useful ordinary gradients for direct gradient-based training, and why two runs with nearly identical scores can produce different text. A researcher who does not separate the continuous part of the pipeline from the discontinuous part will be surprised by both.

## Intermediate values follow from a supremum argument

The **intermediate value theorem**, IVT, states: if f is continuous on [a,b], where a<b, and y is between f(a) and f(b), some c∈[a,b] satisfies f(c)=y. Endpoint values are immediate. Assume f(a)<y<f(b); reversing the signs covers the other orientation.

Let S={x∈[a,b]:f(x)≤y}. It is nonempty because it contains a, and bounded above by b. Put c=sup S. For each n choose s_n∈S with c−1/n<s_n≤c. Then s_n→c, and c∈[a,b]. Continuity gives f(s_n)→f(c). Since all f(s_n)≤y, the closed-bound argument from 037 gives f(c)≤y.

If f(c)<y, then c<b because f(b)>y. Continuity with tolerance y−f(c) gives a right-hand neighborhood where f(x)<y. Choose a point there greater than c and still at most b. It belongs to S, contradicting the upper bound c. Hence f(c)=y. The proof does not assume the graph can literally be drawn without lifting a pencil.

Applied to f(x)=x² on [1,2], IVT gives a real number with square two. It is unique in this interval: for 0≤u<v, `v²−u²=(v−u)(v+u)>0`. This establishes the positive square root's existence through completeness. IVT gives existence, not a general count of roots or a finite exact formula for them.

### Step by step: the intermediate value theorem

This part slows down the statement of the theorem, its proof with the place where each hypothesis is used, bisection as the computable companion of the proof, and what goes wrong without continuity, without completeness, and in floats.

#### Idea 1: the statement and its hypotheses

**Say it aloud.** "If f is continuous on the closed interval from a to b, and y is between f of a and f of b, then there is a c in the interval with f of c equal to y." By meaning: "a continuous function on an interval cannot get from one value to another without taking every value in between". IVT is said letter by letter: "I V T".

**How to think about it.**

1. *What kind of theorem is this?* An **existence** theorem: it says some `c` exists. It gives no formula for `c`, does not say `c` is unique, and does not say how to find it.
2. *What are the hypotheses?* (i) The domain is an interval `[a, b]`: no gaps in the inputs. (ii) `f` is continuous at every point of it. (iii) `y` lies between the two end values.
3. *What breaks without each?* Without (ii): the step function `H` on `[−1, 1]` has `H(−1) = 0`, `H(1) = 1` and never takes the value 1/2. Without (i): `f(x) = x` on the domain `[0, 1] ∪ [2, 3]` (two separate pieces) takes the values 1 and 2 and never 1.5. Without the completeness of ℝ: on the rational numbers alone, `x²` goes from 1 to 4 on `[1, 2]` and never equals 2.
4. *What is it not saying?* Not "between any two inputs the function is monotone". Not "there is exactly one c". `f(x) = x³ − x` on `[−2, 2]` takes the value 0 at three inputs: −1, 0 and 1.

#### Idea 2: the proof, slowed down

**By hand, every step.** To show: if `f` is continuous on `[a, b]` and `f(a) < y < f(b)`, some `c` in `[a, b]` has `f(c) = y`.

```text
1. Let S = {x ∈ [a, b] : f(x) ≤ y}.              the inputs where f has not yet exceeded y
2. S is nonempty: a ∈ S, because f(a) < y.       hypothesis f(a) < y used
3. S is bounded above by b.                      S is a subset of [a, b]
4. c = sup S exists, and a ≤ c ≤ b.              completeness axiom; a ∈ S gives c ≥ a; b is an upper bound gives c ≤ b
5. For each n there is s_n ∈ S with c − 1/n < s_n ≤ c.         supremum property (lesson 037), with ε = 1/n
6. s_n → c.                                      |s_n − c| < 1/n, and 1/n → 0
7. f(s_n) → f(c).                                f is continuous at c: sequential criterion, direction 1
8. f(s_n) ≤ y for every n.                       s_n ∈ S
9. f(c) ≤ y.                                     limits keep closed bounds (lesson 037)

It remains to exclude f(c) < y.
10. Suppose f(c) < y.                            for contradiction
11. Then c ≠ b, because f(b) > y. So c < b.      hypothesis y < f(b) used
12. Let ε = y − f(c) > 0. Continuity at c gives δ > 0 with |f(x) − f(c)| < ε for x ∈ [a, b], |x − c| < δ.
13. Choose x with c < x < c + δ and x ≤ b.       possible because c < b; for example x = min(c + δ/2, b)
14. f(x) < f(c) + ε = y.                         upper half of the two-sided form of step 12
15. So x ∈ S and x > c.                          f(x) ≤ y, and x ∈ [a, b]
16. That contradicts c being an upper bound of S.
17. Therefore f(c) = y.                          steps 9 and 10–16
```

Where each ingredient was used: completeness in step 4 (it creates `c`); continuity twice, at step 7 (from the left, through a sequence) and at step 12 (to the right, through a window); `f(a) < y` in step 2; `y < f(b)` in step 11. The candidate `c` is "the last input at which `f` is still at most `y`", made precise as a supremum. Nothing in the proof refers to a drawing.

#### Idea 3: bisection, the computable companion

**Say it aloud.** "Bisection: keep a bracket whose left end has f at most y and whose right end has f above y; replace it by the half that still has that property." The **invariant** (lesson 032: a statement that stays true through every round of a loop) is `f(left) ≤ y < f(right)`.

**How to think about it.** The proof above finds `c` as a supremum, which cannot be computed directly. Bisection finds a nested sequence of brackets, each half as wide, each containing a point where `f = y`. After `n` steps the bracket has width `(b − a)/2^n`. This is an ε–N statement with a formula for `N`: to make the width less than a tolerance `tol`, take `n > log₂((b − a)/tol)`. Each bracket still contains a solution because IVT applies to it: `f` is continuous on the bracket and `y` is between the end values. In exact arithmetic, the midpoint is at most half the bracket width from any solution in that bracket. Halving the width halves this error bound, not necessarily the actual error. For `f(x) = x − 0.49` on `[0, 1]`, the midpoint 0.5 has error 0.01. Its positive sign retains `[0, 0.5]`, whose midpoint 0.25 has error 0.24. The bound fell from 0.5 to 0.25 while the actual error grew.

**By hand, every step.** `f(x) = x³ − x − 1` on `[1, 2]`, `y = 0`. `f(1) = 1 − 1 − 1 = −1` and `f(2) = 8 − 2 − 1 = 5`. A polynomial is continuous (sums and products of continuous functions). So IVT gives a zero in `(1, 2)`.

```text
Step 1: middle 3/2.  f(3/2) = 27/8 − 12/8 − 8/8 = 7/8 > 0.         new bracket [1, 3/2], width 1/2
Step 2: middle 5/4.  f(5/4) = 125/64 − 80/64 − 64/64 = −19/64 < 0. new bracket [5/4, 3/2], width 1/4
Step 3: middle 11/8. f(11/8) = 1331/512 − 704/512 − 512/512 = 115/512 > 0.   new bracket [5/4, 11/8], width 1/8
Step 4: middle 21/16. f(21/16) = 9261/4096 − 5376/4096 − 4096/4096 = −211/4096 < 0.  new bracket [21/16, 11/8], width 1/16
```

How many steps for width below 1/1000? `1/2^n < 1/1000` needs `2^n > 1000`; `2^9 = 512` and `2^10 = 1024`, so `n = 10`.

**In Python, line by line.**

<!-- run:038-08 -->
```python
from fractions import Fraction
import math


def bisect(f, left, right, y, tol):
    """f continuous on [left, right] with f(left) <= y < f(right). Return a bracket of width < tol and the step count."""
    steps = 0
    while right - left >= tol:
        middle = (left + right) / 2
        if f(middle) <= y:
            left = middle            # keeps f(left) <= y
        else:
            right = middle           # keeps f(right) > y
        steps += 1
    return left, right, steps


cube = lambda x: x**3 - x - 1
print("f(x) = x^3 - x - 1 on [1, 2]: f(1) =", cube(1), " f(2) =", cube(2))
left, right = Fraction(1), Fraction(2)
for step in range(1, 5):
    middle = (left + right) / 2
    value = cube(middle)
    if value <= 0:
        left = middle
    else:
        right = middle
    print(f"step {step}: middle = {str(middle):5}  f(middle) = {str(value):9}  bracket [{left}, {right}]  width {right - left}")

print("tol       | steps taken | smallest n with 1/2^n < tol | bracket as decimals")
for tol in [Fraction(1, 10), Fraction(1, 1000), Fraction(1, 10**6)]:
    lo, hi, steps = bisect(cube, Fraction(1), Fraction(2), 0, tol)
    predicted = math.floor(math.log2(1 / tol)) + 1
    print(f"{str(tol):9} | {steps:11} | {predicted:27} | [{float(lo):.7f}, {float(hi):.7f}]")
    assert cube(lo) <= 0 < cube(hi)
```
<!-- out:038-08 -->
```text
f(x) = x^3 - x - 1 on [1, 2]: f(1) = -1  f(2) = 5
step 1: middle = 3/2    f(middle) = 7/8        bracket [1, 3/2]  width 1/2
step 2: middle = 5/4    f(middle) = -19/64     bracket [5/4, 3/2]  width 1/4
step 3: middle = 11/8   f(middle) = 115/512    bracket [5/4, 11/8]  width 1/8
step 4: middle = 21/16  f(middle) = -211/4096  bracket [21/16, 11/8]  width 1/16
tol       | steps taken | smallest n with 1/2^n < tol | bracket as decimals
1/10      |           4 |                           4 | [1.3125000, 1.3750000]
1/1000    |          10 |                          10 | [1.3242188, 1.3251953]
1/1000000 |          20 |                          20 | [1.3247175, 1.3247185]
```

- `bisect(f, left, right, y, tol)` loops while the bracket is at least `tol` wide. `middle` is the midpoint. The `if` replaces one end by the midpoint, choosing the end so that the invariant `f(left) ≤ y < f(right)` stays true. `steps` counts the rounds. The function returns three values at once.
- The first loop repeats the four hand steps and prints them: the same middles, the same values `7/8`, `−19/64`, `115/512`, `−211/4096`, the same brackets.
- The second loop asks for brackets narrower than 1/10, 1/1000 and 1/1000000. The steps taken are 4, 10 and 20, equal to the predicted `floor(log₂(1/tol)) + 1`.
- `assert cube(lo) <= 0 < cube(hi)` checks the invariant on the final bracket with exact arithmetic.

What the run establishes: an exact bracket `[lo, hi]` of width below 10⁻⁶ with `f(lo) ≤ 0 < f(hi)`. Combined with IVT (which needs the continuity of the polynomial, a fact proved by the limit laws and not by the program), that is a proof that a zero lies between 1.3247175 and 1.3247185. The program alone does not prove that a zero exists; it never finds an input where `f` is exactly 0.

**Picture.** Top panel: the graph of `x³ − x − 1` on `[1, 2]`, with the downward triangle marking the negative end value and the upward triangle the positive one. The curve crosses the horizontal zero line once; the dashed vertical line marks the crossing. Bottom panel: each bar is the bracket after one more bisection step, with its endpoints marked. The bars halve in length and the dashed line passes through all of them. Conclude: IVT says the crossing exists; bisection says where it is, to any stated width.

![Top: the cubic rising from −1 at x = 1 to 5 at x = 2 and crossing zero near 1.32. Bottom: six nested brackets, each half as wide as the one above, all containing the crossing](../../figures/038_ivt_bisection.png)

#### Idea 4: without continuity, and in floats

**In Python, line by line.** The first half runs bisection for `x² = 2` in floats until the bracket cannot be halved. The second half runs bisection on `1/x`, which changes sign on `[−1, 2]` and is not continuous on that interval (it is not even defined at 0).

<!-- run:038-09 -->
```python
from fractions import Fraction
import math

# Bisection for x*x = 2 in floats: stop when the midpoint is no longer strictly inside the bracket.
left, right = 1.0, 2.0
steps = 0
while True:
    middle = (left + right) / 2
    if middle == left or middle == right:
        break
    if middle * middle <= 2.0:
        left = middle
    else:
        right = middle
    steps += 1
print("steps until the bracket cannot be halved:", steps)
print("left  =", repr(left), " left*left   =", repr(left * left))
print("right =", repr(right), " right*right =", repr(right * right))
print("right is the next float after left:", right == math.nextafter(left, 2.0))
print("does either end square to exactly 2.0?", left * left == 2.0 or right * right == 2.0)

# A sign change without continuity: 1/x on [-1, 2].
f = lambda x: 1 / x
left, right = Fraction(-1), Fraction(2)
for _ in range(20):
    middle = (left + right) / 2
    if f(middle) <= 0:
        left = middle
    else:
        right = middle
print("1/x 'root' bracket after 20 steps:", f"[{float(left):.7f}, {float(right):.7f}]")
print("values at the ends:", f"{float(f(left)):.1f}", "and", f"{float(f(right)):.1f}")
```
<!-- out:038-09 -->
```text
steps until the bracket cannot be halved: 52
left  = 1.414213562373095  left*left   = 1.9999999999999996
right = 1.4142135623730951  right*right = 2.0000000000000004
right is the next float after left: True
does either end square to exactly 2.0? False
1/x 'root' bracket after 20 steps: [-0.0000010, 0.0000019]
values at the ends: -1048576.0 and 524288.0
```

- The first loop has no tolerance. It stops when the computed midpoint equals one of the ends, which happens when the ends are neighbouring floats. That takes 52 steps here. Binary64 has 53 significant binary digits (Python source 3): in `[1, 2)` one digit is the leading 1, leaving 52 fractional digits. Adjacent floats are therefore `2⁻⁵²` apart. The initial width is 1; after `n` exact halvings it is `2⁻ⁿ`. After 52 halvings the bracket is one spacing wide, and its midpoint rounds to an endpoint.
- The final ends are 1.414213562373095 and 1.4142135623730951. Their float squares are 1.9999999999999996 and 2.0000000000000004. `right == math.nextafter(left, 2.0)` confirms that no float lies between them.
- So the float function `x * x − 2` is negative at one float and positive at the very next float, and is zero at neither. On the floats, the conclusion of IVT is false for this function. The theorem is about real numbers: its proof used completeness, and the floats have gaps.
- The second loop bisects `1/x` on `[−1, 2]` with exact fractions. The bracket shrinks toward 0, and the values at its ends are about −1 048 576 and 524 288: they grow without bound. No root exists; the "root" that bisection converges to is the discontinuity.

**Common mistake.** Taking "the sign changed, so there is a root in between" as a fact about any function. The run shows `1/x`: a sign change, a bracket that shrinks to width below 3 × 10⁻⁶, and no root. How to notice: evaluate the function at the ends of the final bracket; near a true root of a continuous function those values are near 0, while here they are of order a million. The repair: establish continuity on the whole bracket before invoking IVT, by the limit laws or by knowing the function's construction; and report `f` at the bracket ends together with the bracket.

**Why a researcher cares.** IVT can justify solving for a parameter that makes a scalar quantity hit a target. First establish continuity on a closed bracket and check that the endpoint values bracket the target. Monotonicity alone is not enough. The main tutorial's [Chapter 10](../../../tutorial/10_training_and_inference.md) uses sampling temperature as a dial. Solving for a chosen entropy can use IVT if entropy is continuous on the selected positive-temperature bracket and its endpoint values bracket that entropy. In contrast, the **empirical false-positive rate** is the fraction of negative examples classified as positive on a finite evaluation set. It is a step function of the threshold. With negative examples of scores 0 and 1 and the rule "predict positive when score ≥ t", the rate is 1 for `t ≤ 0`, 1/2 for `0 < t ≤ 1`, and 0 for `t > 1`. No threshold gives 1/4. A fraction counting how many gradient magnitudes lie below a clipping threshold has the same finite-count problem. IVT gives no existence guarantee for those step functions. For a continuous function with a valid bracket, bisection halves the bracket width and the midpoint error bound per step in exact arithmetic. In floats, a loop that waits for `f(x) == 0` exactly may never stop, since no float may satisfy it; use a bracket-width or residual tolerance and detect when the midpoint rounds to an endpoint.

## Extreme values require both continuity and the right domain

The **extreme value theorem**, EVT, says a continuous function on a nonempty closed bounded interval [a,b] attains a maximum and a minimum. For a=b the single output is both. Suppose a<b. First we prove boundedness of the outputs. If they were unbounded in magnitude, choose x_n∈[a,b] with |f(x_n)|>n. Bolzano–Weierstrass supplies x_{n_j}→c∈[a,b]. Continuity implies f(x_{n_j})→f(c), hence this output subsequence is bounded. But |f(x_{n_j})|>n_j≥j contradicts boundedness.

The output set therefore has a finite supremum M. Choose x_n with `M−1/n<f(x_n)≤M`. A subsequence x_{n_j} converges to some c∈[a,b]. The displayed bounds force f(x_{n_j})→M, while continuity forces the limit f(c). Uniqueness gives f(c)=M: the supremum is attained. Apply the same argument to −f to get a minimum. The location c need not be unique.

Each hypothesis matters. The continuous function f(x)=x on (0,1) has neither maximum nor minimum. On all ℝ, f(x)=x is unbounded. On [0,1], the discontinuous function defined by f(x)=x for x<1 and f(1)=0 has supremum one but no maximum. A bounded input interval alone cannot replace continuity or endpoint inclusion.

### Step by step: the extreme value theorem

This part slows down the statement, the two-stage proof (bounded first, then attained), the three counterexamples, and why a computer search always "finds a maximum" whether or not one exists.

#### Idea 1: the statement, and three different claims

**Say it aloud.** "A continuous function on a nonempty closed bounded interval attains a maximum and a minimum." By meaning: "some input in the interval gives the largest output, and some input gives the smallest". "Attains" means "takes that value at some input in the domain". EVT is said "E V T".

**How to think about it.** Separate three claims about the set of outputs `{f(x) : x ∈ D}`, in increasing strength. (i) **Bounded above**: some number `K` has `f(x) ≤ K` for all `x`. (ii) **Has a supremum** `M`: this follows from (i) by completeness, with no further work. (iii) **Attains a maximum**: some input `c` has `f(c) = M`. EVT's content is that continuity on `[a, b]` gives (i) and then (iii). The lesson's "Speaking the language" section makes the same three-way distinction. A maximiser is also written `argmax` ("arg max"): the input at which the maximum is attained, as opposed to `max`, the output value.

*What is it not saying?* Not that the maximiser is unique. Not where it is. Not that it can be computed. And nothing about functions on open, unbounded or gapped domains.

#### Idea 2: the proof, slowed down

**By hand, every step.**

```text
Stage 1. To show: f is bounded on [a, b]. Proof by contradiction.
1. Suppose f is not bounded: for every n there is x_n ∈ [a, b] with |f(x_n)| > n.
2. (x_n) is a bounded sequence (it lies in [a, b]).                 the interval is bounded: hypothesis used
3. Some subsequence x_{n_j} converges to a number c.                Bolzano–Weierstrass (lesson 037)
4. c ∈ [a, b].                                                      limits keep closed bounds: the interval is closed
5. f(x_{n_j}) → f(c).                                               continuity at c, sequential criterion
6. So the sequence f(x_{n_j}) is bounded.                           a convergent sequence is bounded (lesson 037)
7. But |f(x_{n_j})| > n_j ≥ j for every j.                          step 1, and n_j ≥ j
8. Steps 6 and 7 contradict each other. So f is bounded.

Stage 2. To show: the supremum of the outputs is attained.
9.  The set of outputs is nonempty and bounded above, so M = sup{f(x) : x ∈ [a, b]} exists.     completeness
10. For each n there is x_n ∈ [a, b] with M − 1/n < f(x_n) ≤ M.     supremum property with ε = 1/n
11. Some subsequence x_{n_j} converges to some c ∈ [a, b].          Bolzano–Weierstrass and closedness, as in 3 and 4
12. f(x_{n_j}) → M.                                                 |f(x_{n_j}) − M| < 1/n_j ≤ 1/j
13. f(x_{n_j}) → f(c).                                              continuity at c
14. f(c) = M.                                                       a sequence has only one limit (lesson 037)
```

Each hypothesis has its step. Bounded interval: step 2, so that Bolzano–Weierstrass applies. Closed interval: step 4, so that the limit point `c` is still in the domain and `f(c)` makes sense. Continuity: steps 5 and 13, to pass from `x_{n_j} → c` to `f(x_{n_j}) → f(c)`. The proof is the same pattern twice: build a sequence of inputs with a desired property, extract a convergent subsequence, and use continuity to carry the property to the limit point. This pattern is called a **compactness argument**, and it is the standard way to prove that an optimum exists.

#### Idea 3: the three counterexamples

**By hand, every step.**

```text
(a) f(x) = x on (0, 1): continuous, bounded interval, endpoints missing.
    Outputs: all numbers strictly between 0 and 1. Supremum 1, infimum 0 (lesson 037). Neither is an output.
    Where the proof breaks: step 4. The inputs x_n = 1 − 1/(n+1) converge to 1, which is not in the domain.

(b) f(x) = x on ℝ: continuous, closed (no endpoints to miss), not bounded.
    Outputs are unbounded. Where the proof breaks: step 2. The inputs x_n = n have no convergent subsequence.

(c) f(x) = x for 0 ≤ x < 1 and f(1) = 0, on [0, 1]: closed bounded interval, not continuous at 1.
    Outputs: [0, 1). Supremum 1, not attained.
    Where the proof breaks: step 13. x_n = 1 − 1/(n+1) → 1 and f(x_n) → 1, but f(1) = 0.
```

**In Python, line by line.** A grid search evaluates a function at finitely many inputs and returns the largest value found. The snippet runs it on a function that has a maximum and on cases (a) and (c).

<!-- run:038-10 -->
```python
from fractions import Fraction


def grid_max(f, a, b, n, closed):
    """Largest value of f on n equal steps across the interval; endpoints included only if closed."""
    ks = range(0, n + 1) if closed else range(1, n)
    best_x = max((a + (b - a) * Fraction(k, n) for k in ks), key=f)
    return best_x, f(best_x)


hump = lambda x: x * (1 - x)                      # continuous on [0, 1]
identity = lambda x: x                            # continuous; used on the open interval (0, 1)
broken = lambda x: x if x < 1 else Fraction(0)    # on [0, 1], not continuous at 1

print("n      | x(1-x) on [0,1]  | x on (0,1)       | x for x<1, 0 at 1, on [0,1]")
for n in [10, 100, 1000, 10000]:
    r1 = grid_max(hump, Fraction(0), Fraction(1), n, closed=True)
    r2 = grid_max(identity, Fraction(0), Fraction(1), n, closed=False)
    r3 = grid_max(broken, Fraction(0), Fraction(1), n, closed=True)
    print(f"{n:6} | max {str(r1[1]):4} at {str(r1[0]):4} | max {str(r2[1]):12} | max {str(r3[1]):12}")
```
<!-- out:038-10 -->
```text
n      | x(1-x) on [0,1]  | x on (0,1)       | x for x<1, 0 at 1, on [0,1]
    10 | max 1/4  at 1/2  | max 9/10         | max 9/10        
   100 | max 1/4  at 1/2  | max 99/100       | max 99/100      
  1000 | max 1/4  at 1/2  | max 999/1000     | max 999/1000    
 10000 | max 1/4  at 1/2  | max 9999/10000   | max 9999/10000  
```

- `grid_max` builds the grid points `a + (b − a)k/n`. For a closed interval `k` runs from 0 to `n`, endpoints included; for an open one from 1 to `n − 1`. `max(..., key=f)` returns the grid point at which `f` is largest. The function returns that point and its value.
- `hump` is `x(1 − x)`. By hand: `x(1 − x) = 1/4 − (x − 1/2)²` (completing the square, lesson 013), so its maximum is 1/4 at `x = 1/2`.
- Output, first column: the grid maximum is 1/4 at 1/2 for every grid size. The answer is stable.
- Second and third columns: the grid maximum is 9/10, then 99/100, then 999/1000, then 9999/10000. It moves every time the grid is refined, always toward 1, never reaching it.

**Common mistake.** Reading the output of a search as "the maximum". Every search over a nonempty finite set of inputs returns a largest value. For cases (a) and (c) the returned value is not the maximum of the function, because there is none. How to notice: refine the search and see whether the answer and its location settle (first column) or keep moving toward a boundary or a jump (other columns). The repair: before reporting "the optimum", ask which argument establishes its existence. If the domain is open or unbounded or the function has a jump, EVT gives no conclusion. Check boundedness and attainment separately. On `(0, 1)`, `x(1 − x) = 1/4 − (x − 1/2)² ≤ 1/4`, with equality at the allowed input `1/2`: its maximum is attained. On ℝ, `x² ≥ 0` attains its minimum at 0. Even the discontinuous step function from the continuity section attains both 0 and 1. Call a supremum or infimum unattained only after proving that no allowed input takes that value.

**Picture.** Left panel: a continuous function on the closed interval; filled dots at the endpoints say they belong to the domain; the star marks the attained maximum. Middle panel: `f(x) = x` on the open interval; hollow circles say the endpoints are missing; the dashed line is the supremum 1, which no point of the graph reaches. Right panel: the same line with the endpoint included but moved down to height 0; the hollow circle at the top right is the missing value. Conclude: remove an endpoint or break continuity at one point, and a supremum can stop being a maximum.

![Three plots on the interval from 0 to 1: an arch with its top marked as the attained maximum; a rising line with hollow circles at both ends under a dashed supremum line; and the same rising line whose right endpoint has been moved down to zero](../../figures/038_evt.png)

**Why a researcher cares.** "Let θ* be a minimiser of the loss" is the opening line of many theoretical arguments, and EVT is the first place to ask whether θ* exists. Parameters of a network range over all of ℝⁿ, which is not bounded, so EVT does not apply as it stands. Problem 7 at the end of this lesson works a one-parameter case: the logistic loss `log(1 + e^(−w))` is positive for every `w`, has infimum 0, and has no minimiser; adding a weight-decay term `λw²/2` makes large `|w|` expensive, confines the search to a closed bounded interval, and EVT then gives a minimiser. In a real run without such a term, "the loss keeps decreasing slowly and the weights keep growing" is what an unattained infimum looks like. Chapter 18 of the main tutorial treats weight decay in [section 18.7](../../../tutorial/18_optimization_deep_dive.md).

## Uniform continuity uses one input tolerance for the entire domain

f is **uniformly continuous** on D if for every ε>0 there is δ>0 such that every x,y∈D with |x−y|<δ satisfies |f(x)−f(y)|<ε. Unlike pointwise continuity, the chosen δ must work at all domain locations simultaneously. Its choice cannot depend on x or y.

Every continuous function on [a,b] is uniformly continuous. If not, some ε₀>0 would permit pairs x_n,y_n∈[a,b] with |x_n−y_n|<1/n but |f(x_n)−f(y_n)|≥ε₀. Extract x_{n_j}→c∈[a,b]. The triangle inequality gives y_{n_j}→c too. Continuity sends both output subsequences to f(c), so their difference tends to zero, contradicting the lower bound ε₀. This proves the theorem using only the subsequence result and continuity.

On (0,1), f(x)=1/x is continuous but not uniformly continuous: take x_n=1/(n+1), y_n=1/(n+2). Their distance tends to zero, yet the output difference is always one. For any proposed δ, sufficiently late members violate the uniform condition for ε=1/2. The omitted endpoint matters even though the input domain is bounded.

### Step by step: uniform continuity

This part puts the two definitions side by side and finds the one difference, computes the largest δ at each location for two functions, slows down the proof of the theorem, and connects the idea to Lipschitz constants.

#### Idea 1: the two definitions side by side

```text
continuous on D:           ∀a ∈ D   ∀ε > 0   ∃δ > 0   ∀x ∈ D   ( |x − a| < δ  ⇒  |f(x) − f(a)| < ε )
uniformly continuous on D:          ∀ε > 0   ∃δ > 0   ∀x ∈ D   ∀y ∈ D   ( |x − y| < δ  ⇒  |f(x) − f(y)| < ε )
```

**Say it aloud.** First line: "for every point a in D and every epsilon greater than zero, there exists a delta greater than zero, such that every x in D at distance strictly less than delta from a has f of x within epsilon of f of a". Second line: "for every epsilon greater than zero there exists a delta greater than zero such that every two points of D at distance strictly less than delta from each other have outputs within epsilon of each other". By meaning: in the first, δ is chosen after the location `a` is known; in the second, δ is chosen before any location is named and must serve all of them. Do not say "uniformly continuous at a point": uniform continuity is a property of a function on a whole set.

**How to think about it.**

1. *What moved?* The quantifier over the location. In the first line, `∀a` comes before `∃δ`, so δ may depend on `a` and on ε: write `δ(a, ε)`. In the second line, both points come after `∃δ`, so δ depends on ε only: `δ(ε)`.
2. *What is the game?* Ordinary continuity: the challenger names a location and an ε; you reply with δ. Uniform continuity: the challenger names only ε; you reply with δ; then the challenger chooses the location, and will choose the worst one.
3. *How do you decide which you have?* For a fixed ε > 0, consider all positive δ values that work at each location `a`. Call their supremum `δ*(a)`, allowing `∞` when every δ works and using 0 when none works. A constant function has `δ*(a) = ∞`: there is no largest finite δ. The function is uniformly continuous exactly when, for each ε, these suprema have a positive lower bound over all `a` in `D`. Choose a positive δ strictly below that bound; a smaller window than a working one also works. If the suprema become arbitrarily small, no single δ serves. Finding merely a small sufficient δ does not prove failure: a larger one might also work.
4. *What is it not saying?* It is not a stronger smoothness condition at any one point. `1/x` is perfectly well behaved near each point of `(0, 1)`. The failure is collective: the points near 0 need ever smaller windows.

**By hand, every step.** Three cases.

```text
Case 1: f(x) = x² on [0, 3] is uniformly continuous.
1. |x² − y²| = |x − y| · |x + y|.                 difference of squares
2. For x, y in [0, 3]: 0 ≤ x + y ≤ 6.             each is at most 3
3. So |x² − y²| ≤ 6|x − y|.
4. Let ε > 0. Choose δ = ε/6. If |x − y| < δ then |x² − y²| ≤ 6|x − y| < 6δ = ε.
   δ did not depend on x or y.

Case 2: f(x) = x² on all of ℝ is not uniformly continuous.
To show: ∃ε > 0 ∀δ > 0 ∃x, y with |x − y| < δ and |f(x) − f(y)| ≥ ε.
5. Choose ε = 1. Let δ > 0. Take x = 1/δ and y = 1/δ + δ/2.
6. |x − y| = δ/2 < δ.
7. |x² − y²| = |x − y| · |x + y| = (δ/2)(2/δ + δ/2) = 1 + δ²/4 ≥ 1.
   The same gap δ/2 between inputs produces an output gap of at least 1, if the inputs are far enough out.

Case 3: f(x) = 1/x on (0, 1) is not uniformly continuous (the lesson's pairs).
8. x_n = 1/(n+1), y_n = 1/(n+2). Both are in (0, 1).
9. |x_n − y_n| = 1/(n+1) − 1/(n+2) = 1/((n+1)(n+2)).       common denominator
10. |1/x_n − 1/y_n| = |(n+1) − (n+2)| = 1.
11. Choose ε = 1/2. Let δ > 0. Choose a positive integer n > 1/δ.
    The Archimedean property (lesson 037) says the positive integers have no upper bound.
    Then (n+1)(n+2) > n > 1/δ, as required.
12. Then |x_n − y_n| < δ and |f(x_n) − f(y_n)| = 1 ≥ 1/2. The window δ fails. Every δ fails.
```

Case 1 against Case 2: the same formula on two domains gives two answers. Uniform continuity is a property of the pair (function, domain).

#### Idea 2: the largest δ at each location

**By hand, every step.** For `f(x) = 1/x` on `(0, ∞)` at a location `a > 0` and a tolerance ε > 0, find the largest δ. The formula also applies on `(0, 1)` when `a` is in that interval: the limiting input lies to its left, still inside the domain.

```text
1. The condition |1/x − 1/a| < ε is 1/a − ε < 1/x < 1/a + ε.
2. For 0 < δ < a, compare the changes at equal distances on each side:
   left: 1/(a − δ) − 1/a = δ/[a(a − δ)]; right: 1/a − 1/(a + δ) = δ/[a(a + δ)].
   The left denominator is smaller and both are positive, so the left change is larger.
   Each change increases with distance from a, so the left edge is the binding side.
3. At the edge: 1/(a − δ) − 1/a = ε.
4. δ / (a(a − δ)) = ε                           common denominator: (a − (a − δ)) / (a(a − δ))
5. δ = εa(a − δ) = εa² − εaδ                    multiply by a(a − δ), then distribute
6. δ(1 + εa) = εa²                              collect the δ terms
7. δ*(a) = εa² / (1 + εa). This is below a since εa/(1 + εa) < 1.
8. At distance δ* the error equals ε, but the window excludes its edges. Every smaller distance passes.
   Any larger window includes the left edge that fails, so δ* is largest.
```

Check with numbers, ε = 1/2 and `a = 1/2`: `δ* = (1/2)(1/4)/(1 + 1/4) = (1/8)/(5/4) = 1/10`. Test the edge: `x = 1/2 − 1/10 = 2/5`, `1/x = 5/2`, and `5/2 − 2 = 1/2 = ε`. As `a → 0`, `δ*(a) ≤ εa²`, which tends to 0: there is no positive lower bound, in agreement with Case 3. For `x²` on `[0, ∞)` at `a ≥ 0`, compare equal offsets `t > 0`. The right change is `(a + t)² − a² = 2at + t²`. If the left input is allowed (`t ≤ a`), its change is `a² − (a − t)² = 2at − t²`, which is smaller. The right edge therefore decides the largest window: `(a + δ)² − a² = ε`, so `δ*(a) = √(a² + ε) − a`. To see why this decreases, rationalise:

```text
√(a² + ε) − a = [(a² + ε) − a²] / [√(a² + ε) + a] = ε / [√(a² + ε) + a].
```

The numerator is fixed and positive. The denominator strictly increases with `a ≥ 0`, so the quotient strictly decreases. Evaluated at locations `a ∈ [0, 3]`, this larger-domain formula is at least `√(9 + ε) − 3 > 0`. That is a sufficient uniform δ for the restricted domain `[0, 3]`; it need not be the largest δ there, because inputs above 3 are no longer tested.

**In Python, line by line.**

<!-- run:038-11 -->
```python
from fractions import Fraction
import math


def best_delta_reciprocal(a, eps):
    """Largest delta such that |1/x - 1/a| < eps whenever |x - a| < delta (x > 0). Exact."""
    return eps * a * a / (1 + eps * a)


def best_delta_square(a, eps):
    """Largest delta such that |x*x - a*a| < eps whenever |x - a| < delta, on x >= 0, at a >= 0. A float."""
    return math.sqrt(a * a + eps) - a


eps = Fraction(1, 2)
print("f(x) = 1/x on (0, 1), eps = 1/2")
print("a        | largest delta at a")
for a in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
    d = best_delta_reciprocal(a, eps)
    print(f"{str(a):8} | {str(d):10} = {float(d):.3e}")

print("f(x) = x*x on [0, infinity), locations a in [0, 3], eps = 1/2")
print("a    | largest delta at a")
for a in [0.0, 1.0, 2.0, 3.0]:
    print(f"{a:4} | {best_delta_square(a, 0.5):.6f}")
print("one delta for all of [0, 3] from Case 1: eps/6 =", f"{0.5 / 6:.6f}")

print("the lesson's pairs for 1/x: x_n = 1/(n+1), y_n = 1/(n+2)")
for n in [1, 10, 1000]:
    x, y = Fraction(1, n + 1), Fraction(1, n + 2)
    print(f"n = {n:4}: |x - y| = {str(abs(x - y)):10}  |1/x - 1/y| = {abs(1 / x - 1 / y)}")
```
<!-- out:038-11 -->
```text
f(x) = 1/x on (0, 1), eps = 1/2
a        | largest delta at a
1/2      | 1/10       = 1.000e-01
1/10     | 1/210      = 4.762e-03
1/100    | 1/20100    = 4.975e-05
1/1000   | 1/2001000  = 4.998e-07
f(x) = x*x on [0, infinity), locations a in [0, 3], eps = 1/2
a    | largest delta at a
 0.0 | 0.707107
 1.0 | 0.224745
 2.0 | 0.121320
 3.0 | 0.082207
one delta for all of [0, 3] from Case 1: eps/6 = 0.083333
the lesson's pairs for 1/x: x_n = 1/(n+1), y_n = 1/(n+2)
n =    1: |x - y| = 1/6         |1/x - 1/y| = 1
n =   10: |x - y| = 1/132       |1/x - 1/y| = 1
n = 1000: |x - y| = 1/1003002   |1/x - 1/y| = 1
```

- `best_delta_reciprocal` is formula 7, exact with `Fraction`. `best_delta_square` uses `math.sqrt`, so it returns a float.
- First table: at `a = 1/2` the largest δ is 1/10, the hand value. At `a = 1/1000` it is `1/2001000`, about 5 × 10⁻⁷. Moving the location 500 times closer to 0 made the largest δ about 200 000 times smaller.
- Second table: for `x²` on `[0, ∞)`, the largest δ falls from about 0.707107 at `a = 0` to about 0.082207 at `a = 3` (six decimal places). The table stops at location 3; the domain of this calculation does not. The δ from Case 1, ε/6 ≈ 0.083333, is printed for comparison.
- Third table: the lesson's pairs. The inputs are 1/6, then 1/132, then 1/1003002 apart; the outputs are always exactly 1 apart.

Compare the two printed numbers 0.083333 and 0.082207. Case 1 uses only pairs in `[0, 3]`; the table's formula tests inputs beyond 3 too. On `[0, 3]` itself at `a = 3` and ε = 1/2, the condition is `9 − x² < 1/2`, or `x > √(17/2)`. Thus the largest δ there is `3 − √(17/2) ≈ 0.084524` (six decimal places). It exceeds the sufficient uniform δ `ε/6 = 1/12 ≈ 0.083333`. The smaller 0.082207 is also sufficient on `[0, 3]`. Restricting the domain removes inputs to test, so it cannot make a working window fail.

**Picture.** Left panel: the graph of `1/x`, with the same ε = 0.5 used at two locations. At `a = 0.5` the hatched window that keeps outputs inside the dashed band has half-width 0.1. At `a = 0.125`, where the graph is steep, the window that does the same job is so narrow that it is barely visible: half-width about 0.0074. Right panel: the largest δ as a function of the location, on a logarithmic vertical axis. The dashed curve, for `1/x` on `(0, 1)`, falls without limit as `a → 0`. The solid curve uses the largest δ for `x²` on `[0, ∞)`, evaluated only at locations from 0 to 3. It supplies sufficient windows on `[0, 3]`, all at least the dotted positive floor. Conclude: those sufficient windows prove uniform continuity on `[0, 3]`; the best windows for `1/x` shrink to zero, proving failure on `(0, 1)`.

![Left: the hyperbola one over x with equal output bands at two inputs and a much narrower input window at the input nearer zero. Right: largest delta for one over x on (0, 1), and sufficient delta for x squared restricted to [0, 3], obtained from the larger domain [0, infinity)](../../figures/038_uniform.png)

#### Idea 3: the theorem, slowed down

**By hand, every step.** To show: a continuous function on `[a, b]` is uniformly continuous. Proof by contradiction, with the same compactness pattern as EVT.

```text
1. Suppose f is not uniformly continuous on [a, b].
2. Negation: there is ε0 > 0 such that every δ > 0 fails.
3. For δ = 1/n: there are x_n, y_n ∈ [a, b] with |x_n − y_n| < 1/n and |f(x_n) − f(y_n)| ≥ ε0.
4. A subsequence x_{n_j} converges to some c ∈ [a, b].        Bolzano–Weierstrass; [a, b] closed and bounded
5. y_{n_j} → c as well:
   |y_{n_j} − c| ≤ |y_{n_j} − x_{n_j}| + |x_{n_j} − c| < 1/n_j + |x_{n_j} − c|, and both terms tend to 0.     triangle inequality
6. f(x_{n_j}) → f(c) and f(y_{n_j}) → f(c).                    continuity at c, twice
7. So f(x_{n_j}) − f(y_{n_j}) → f(c) − f(c) = 0.               sum law for sequences
8. But |f(x_{n_j}) − f(y_{n_j})| ≥ ε0 > 0 for every j.         step 3
9. Steps 7 and 8 contradict each other. So f is uniformly continuous.
```

For `1/x` on `(0, 1)` the argument breaks at step 4: the lesson's pairs converge to 0, which is outside the domain, so continuity at the limit point cannot be used.

#### Idea 4: Lipschitz functions

**Say it aloud.** A function is **Lipschitz** ("LIP-shits") on `D` with a nonnegative constant `K` when `|f(x) − f(y)| ≤ K|x − y|` for all `x`, `y` in `D`. By meaning: "outputs differ by at most K times what the inputs differ by".

**How to think about it.** A Lipschitz bound is the simplest way to get uniform continuity: given ε > 0 and `K > 0`, choose δ = ε/K, and then `|f(x) − f(y)| ≤ K|x − y| < Kδ = ε`. If `K = 0`, all outputs are equal, so any positive δ works; do not divide by zero. Case 1 was exactly this, with `K = 6`. The constant `K` is a number you can compute, compare and multiply: if `g` is Lipschitz with constant `K1` and `f` with constant `K2`, then `f(g(x))` is Lipschitz with constant `K1 K2`, because `|f(g(x)) − f(g(y))| ≤ K2|g(x) − g(y)| ≤ K2 K1|x − y|`. The converse fails: `√x` on `[0, 1]` is uniformly continuous (it is continuous on a closed bounded interval) and is not Lipschitz, as Problem 8 below shows.

**Common mistake.** Dropping the word "closed" from the theorem: "a continuous function on a bounded interval is uniformly continuous". The run shows the counterexample: `1/x` on the bounded interval `(0, 1)` has pairs of inputs `1/1003002` apart whose outputs are 1 apart. How to notice: ask what happens to the function near each end of the interval; if an endpoint is missing, look for steepness that grows without bound there. The repair: state the domain with its endpoints, and if an endpoint is missing, restrict to a closed subinterval `[r, s]` with `0 < r < s < 1`. For `x, y` there, `xy ≥ r² > 0`, so `|1/x − 1/y| = |x − y|/(xy) ≤ |x − y|/r²`. Given ε > 0, the choice `δ = εr²` makes the output gap less than ε whenever the input gap is less than δ. Both endpoints now belong to the original domain `(0, 1)`.

**Why a researcher cares.** Assumptions in optimisation theory are uniform statements. Lesson [048](048_convexity_smoothness_and_gradient_descent.md) assumes "a globally L-Lipschitz gradient": one constant `L` that bounds how fast the gradient can change, everywhere. The safe step size there, `1/L`, is a single number because the assumption is uniform; with only pointwise continuity of the gradient, the safe step would depend on where the iterate is, and no fixed learning rate could be guaranteed. The composition rule for Lipschitz constants is why depth is delicate: a bound for a deep network multiplies one constant per layer, and a product of many factors larger than 1 is large. Chapter 18 of the main tutorial discusses gradient clipping, a direct cap on how far one step may move, in [section 18.6](../../../tutorial/18_optimization_deep_dive.md). Distinguish two assumptions, and name the domain for each:

- If `f` is `K`-Lipschitz with `K > 0`, then **f itself** is uniformly continuous with `δ = ε/K`. If `K = 0`, `f` is constant and any positive δ works.
- **L-smooth** means that `f` is differentiable and its **gradient** is `L`-Lipschitz: `‖∇f(x) − ∇f(y)‖ ≤ L‖x − y‖` for all inputs in the domain, with `L ≥ 0`. Read `∇f` as "the gradient of f" and `‖·‖` as Euclidean length. By meaning: changing the parameter vector by a distance changes the gradient by at most L times that distance. For `L > 0`, the gradient is uniformly continuous with `δ = ε/L`. For `L = 0`, the gradient is constant and any positive δ works for the gradient.

In one variable, the gradient is the derivative `f′`, a number. For `f(x) = x²`, the quotient `[(x + h)² − x²]/h = 2x + h` for `h ≠ 0` has limit `2x`, so `f′(x) = 2x`. Thus `|f′(x) − f′(y)| = 2|x − y|`: `f` is 2-smooth on ℝ. Yet Case 2 proved that `x²` is not uniformly continuous on ℝ. Smoothness controls changes in the gradient; it does not supply a uniform tolerance for values of `f` on an unbounded domain.

## A strictly monotone continuous function has a continuous inverse

If f is continuous and strictly increasing on an interval I, its output set J=f(I) is an interval by IVT, and every y∈J corresponds to exactly one x∈I. Thus the inverse f⁻¹:J→I exists. At an interior point x₀, choose nearby inputs x₀−η and x₀+η in I. Their output gaps from f(x₀) are positive. Any output within the smaller gap must, by strict increase, have its inverse between these two inputs. For a requested input tolerance ε, choose η<ε; the minimum output gap is the inverse's δ. This proves inverse continuity at f(x₀).

At an included endpoint, use only the inward bracket: the domain already bounds the inverse on its other side. A singleton interval is trivial. Strictly decreasing functions use reversed inequalities, or apply the argument to −f. This is a continuity result; no derivative formula for the inverse has been assumed.

### Step by step: the continuous inverse

An **interior point** `x₀` of `I` is a point with some radius `r > 0` such that `(x₀ − r, x₀ + r)` lies inside `I`. For an interval this means it is not an endpoint. The original paragraph uses this condition so that both bracket inputs can be chosen in `I`.

This part slows down what an inverse is and when it exists, the bracket proof of its continuity on a concrete function, and how to compute an inverse by bisection.

#### Idea 1: strictly increasing, and the inverse

**Say it aloud.** Read `f⁻¹` as "f inverse". By meaning: "the function that undoes f: it takes an output of f back to the input it came from". Read `f⁻¹(y) = x` as "f inverse of y equals x", which says the same as `f(x) = y`. Do not read `f⁻¹` as "f to the minus one" or "one over f": `f⁻¹(y)` is not `1/f(y)`. For `f(x) = 2x + 3`, `f⁻¹(y) = (y − 3)/2`, while `1/f(y) = 1/(2y + 3)`.

**How to think about it.**

1. *When does an inverse exist?* When each output comes from exactly one input. **Strictly increasing** means: `u < v` implies `f(u) < f(v)`. Then two different inputs give two different outputs, so no output is produced twice.
2. *What is the domain of the inverse?* The set of outputs `J = f(I)`. By IVT, if `I` is an interval and `f` is continuous, every value between two outputs is also an output, so `J` is an interval too.
3. *What is being proved?* Continuity of `f⁻¹`: outputs of `f` that are close together come from inputs that are close together. Notice the exchange of roles: for `f⁻¹`, the challenger's ε is a tolerance on the `x` axis and the reply δ is a tolerance on the `y` axis.
4. *What would break it?* Without strict monotonicity there may be no inverse (`x²` on `[−1, 1]`: both −1 and 1 give 1). Without an interval domain the inverse can jump: on the domain `[0, 1) ∪ [2, 3]`, the function `f(x) = x` for `x < 1` and `f(x) = x − 1` for `x ≥ 2` is continuous and strictly increasing with outputs `[0, 2]`, and its inverse jumps from values slightly below 1 to the value 2 at `y = 1`.

#### Idea 2: the bracket proof on `f(x) = x²`, `x ≥ 0`

**By hand, every step.** `f(x) = x²` is continuous and strictly increasing on `[0, ∞)`: for `0 ≤ u < v`, `v² − u² = (v − u)(v + u) > 0`. Its inverse is the square-root function. Show that the inverse is continuous at `y₀ = 9`, where `x₀ = 3`.

```text
1. Let ε > 0 be the tolerance on the inverse's output (the x axis).
2. Choose η with 0 < η < ε and η ≤ x₀, for example η = min(ε/2, 3/2).      so that x₀ − η is in the domain
3. The two bracket inputs: x₀ − η and x₀ + η.
4. Their outputs: (3 − η)² = 9 − 6η + η² and (3 + η)² = 9 + 6η + η².
5. Output gaps from 9: below, 6η − η²; above, 6η + η². Both are positive.   6η − η² = η(6 − η) > 0 since η < 6
6. Choose δ = the smaller gap = 6η − η².
7. Let y satisfy |y − 9| < δ. Then 9 − δ < y < 9 + δ.
   Below: 9 − δ = 9 − (6η − η²) = (3 − η)².
   Above: y < 9 + (6η − η²) < 9 + (6η + η²) = (3 + η)², since η > 0.
   Therefore (3 − η)² < y < (3 + η)².
8. Let x = f⁻¹(y). If x ≤ 3 − η, strict increase would give y = f(x) ≤ (3 − η)². That contradicts step 7.
9. If x ≥ 3 + η, strict increase would give y ≥ (3 + η)². That also contradicts step 7.
10. So 3 − η < x < 3 + η, that is, |f⁻¹(y) − 3| < η < ε.
```

Concrete round: ε = 1 gives η = 1/2. The brackets are 2.5 and 3.5 with outputs 6.25 and 12.25; the gaps are 2.75 and 3.25; δ = 2.75. So every `y` with `|y − 9| < 2.75`, that is `6.25 < y < 11.75`, has its square root within 1/2 of 3. Check: `√6.25 = 2.5` and `√11.75 ≈ 3.428`, the first is exactly 0.5 from 3 at the excluded edge, and the second is strictly within 0.5.

The proof never computed a square root and never used a formula for the inverse. It used only two facts about `f`: it is strictly increasing (steps 8 and 9), and the bracket inputs are in its domain (step 2). Continuity of `f` was used earlier, to know that the outputs form an interval, so that every `y` in step 7 is an output at all.

**In Python, line by line.** The inverse is computed by bisection, which needs only the ability to evaluate `f` and the fact that `f` is increasing. The δ is computed by the bracket construction.

<!-- run:038-12 -->
```python
from fractions import Fraction


def f(x):
    return x * x                       # strictly increasing on [0, infinity)


def inverse_by_bisection(y, tol=Fraction(1, 10**12)):
    """A bracket [lo, hi] of width < tol that contains the x >= 0 with f(x) = y."""
    lo, hi = Fraction(0), max(Fraction(1), y)
    while hi - lo >= tol:
        mid = (lo + hi) / 2
        if f(mid) <= y:
            lo = mid
        else:
            hi = mid
    return lo, hi


def delta_for_inverse(x0, eps):
    """The lesson's construction at an interior point x0 > 0: brackets x0 - eta, x0 + eta; delta = smaller output gap."""
    eta = min(eps / 2, x0 / 2)                      # eta < eps, and x0 - eta stays positive
    gap_below = f(x0) - f(x0 - eta)
    gap_above = f(x0 + eta) - f(x0)
    return eta, min(gap_below, gap_above)


x0 = Fraction(3)
y0 = f(x0)
print("eps    | eta    | delta         | worst |inverse(y) - 3| over 400 outputs y within delta of 9")
for eps in [Fraction(1), Fraction(1, 10), Fraction(1, 1000)]:
    eta, delta = delta_for_inverse(x0, eps)
    worst = Fraction(0)
    for k in range(1, 201):
        shift = delta * k / 201
        for y in (y0 - shift, y0 + shift):
            lo, hi = inverse_by_bisection(y)
            worst = max(worst, abs(lo - x0), abs(hi - x0))
    print(f"{str(eps):6} | {str(eta):6} | {str(delta):13} | {float(worst):.8f}")
    assert worst < eps
```
<!-- out:038-12 -->
```text
eps    | eta    | delta         | worst |inverse(y) - 3| over 400 outputs y within delta of 9
1      | 1/2    | 11/4          | 0.49726518
1/10   | 1/20   | 119/400       | 0.04974915
1/1000 | 1/2000 | 11999/4000000 | 0.00049751
```

- `inverse_by_bisection(y)` starts with the bracket `[0, max(1, y)]`. For `y ≥ 0` this bracket satisfies `f(lo) ≤ y ≤ f(hi)`: `f(0) = 0 ≤ y`, and if `y ≥ 1` then `f(y) = y² ≥ y`, while if `y < 1` then `f(1) = 1 > y`. The loop halves the bracket until it is narrower than 10⁻¹². The true `f⁻¹(y)` lies inside the returned bracket.
- `delta_for_inverse(x0, eps)` is steps 2 to 6 of the hand proof: choose η, compute the two output gaps with exact arithmetic, return η and the smaller gap.
- The main loop tests 400 outputs `y` within δ of 9. For each it computes the bracket for `f⁻¹(y)` and records the larger distance of the bracket's ends from 3. Since the true inverse value is inside the bracket, the recorded number is an upper bound for `|f⁻¹(y) − 3|`.
- Output: for ε = 1, η = 1/2 and δ = 11/4 = 2.75, the hand values, and the worst distance is 0.497, below η = 0.5 and so below ε.

**Picture.** Look first at the three dots on the curve: the bracket inputs 2.5, 3 and 3.5, with dotted lines down to the `x` axis and across to the `y` axis. The vertical hatched strip is the input bracket `(x₀ − η, x₀ + η)`. The horizontal dotted band is the output window of half-width δ = 2.75, the smaller of the two output gaps: its lower edge is level with `f(x₀ − η) = 6.25`, and its upper edge, 11.75, is below `f(x₀ + η) = 12.25`. Read the picture from the `y` axis to the `x` axis: any height inside the band is reached by the curve only above the strip. Conclude: for the inverse, the horizontal band is the "δ window" and the vertical strip is the narrower "η band" inside the requested "ε band"; the roles of the two axes are exchanged. Here η = 1/2 gives the drawn strip `(2.5, 3.5)`, inside the requested ε = 1 band `(2, 4)`. The proof gives `|f⁻¹(y) − 3| < η < ε`.

![The increasing curve y equals x squared near x = 3, with a vertical strip from 2.5 to 3.5 and a horizontal band around 9 whose edges lie within the outputs of the strip's ends](../../figures/038_inverse.png)

#### Idea 3: an included endpoint needs only one bracket

**How to think about it.** The interior construction needs a positive η on both sides of `x₀`. At `x₀ = 0` for `f(x) = x²` on `[0, ∞)`, its formula would give η = 0. Use the domain's lower bound on one side and an inward bracket on the other.

**Say it aloud.** "For every positive epsilon, choose delta equal to epsilon squared. Every allowed y with zero at most y less than delta has square root between zero and epsilon." Only `y ≥ 0` belongs to the inverse's domain.

**By hand, every step.** To prove continuity of the square root at 0:

```text
1. Let ε > 0. The inward bracket input ε is in [0, ∞).
2. Choose δ = f(ε) − f(0) = ε² > 0.
3. Let y ≥ 0 with |y − 0| < δ. Then 0 ≤ y < ε².
4. Let x = f⁻¹(y). The inverse's range gives x ≥ 0, and x² = y.
5. If x ≥ ε, then x² ≥ ε², contradicting step 3. So 0 ≤ x < ε.
6. Therefore |f⁻¹(y) − f⁻¹(0)| = x < ε. This includes y = 0.
```

For a general strictly increasing `f` on an interval with included lower endpoint `a`, choose `b ∈ I` with `a < b < a + ε`. Such a point exists unless the interval is a singleton. Set `δ = f(b) − f(a) > 0`. If `y ∈ f(I)` and `|y − f(a)| < δ`, the domain gives `f⁻¹(y) ≥ a`, while `y < f(b)` gives `f⁻¹(y) < b < a + ε`. At an included upper endpoint `b`, choose `a ∈ I` with `b − ε < a < b` and use `δ = f(b) − f(a)`; now `b − ε < f⁻¹(y) ≤ b`. For a singleton the inverse is constant, so any positive δ works.

**In Python, line by line.** Test the square-root endpoint construction at exactly representable rational squares. This checks three rounds; the proof above covers every ε and every allowed y.

<!-- run:038-17 -->
```python
from fractions import Fraction

for eps in [Fraction(1), Fraction(1, 10), Fraction(1, 1000)]:
    delta = eps * eps
    root = eps / 2
    y = root * root
    print(f"eps={eps}, delta={delta}, y={y}, sqrt(y)={root}")
    print("input in window:", 0 <= y < delta, "root in band:", 0 <= root < eps)
```
<!-- out:038-17 -->
```text
eps=1, delta=1, y=1/4, sqrt(y)=1/2
input in window: True root in band: True
eps=1/10, delta=1/100, y=1/400, sqrt(y)=1/20
input in window: True root in band: True
eps=1/1000, delta=1/1000000, y=1/4000000, sqrt(y)=1/2000
input in window: True root in band: True
```

- `eps` is the requested output tolerance; `delta = eps * eps` implements step 2.
- `root = eps / 2` chooses a root strictly inside the allowed output window. `y = root * root` constructs its input without rounding.
- The printed comparisons check `0 ≤ y < δ` and `0 ≤ √y < ε`. Because `root ≥ 0` and `root² = y`, this `root` is the square root of `y`.

**Common mistake.** Reading `f⁻¹` as a reciprocal. For `f(x) = 2x + 3` and `y = 7`: the inverse gives `f⁻¹(7) = (7 − 3)/2 = 2`, and indeed `f(2) = 7`. The reciprocal gives `1/f(7) = 1/17`. How to notice: check whether `f(f⁻¹(y)) = y`. `f(2) = 7` passes. `f(1/17) = 2/17 + 3`, which is not 7. The repair: write "the inverse function of f" in words the first time, and write `1/f(x)` or `f(x)⁻¹` with the argument inside when a reciprocal is meant.

**Why a researcher cares.** Many pairs of functions in machine learning are inverses of each other on suitable domains: the exponential and the logarithm (lesson 014), the logistic sigmoid `σ(z) = 1/(1 + e^(−z))` from ℝ to `(0, 1)` and its inverse, the logit `log(p/(1 − p))` for `0 < p < 1`, a normalising transformation and its undo. This theorem says the inverse is continuous, so inverting is a legitimate, stable-in-the-limit operation. It does not say the inverse's δ is of comfortable size. Where `f` is nearly flat, the output gaps in step 5 are tiny, so δ is tiny: a small change in `y` moves `f⁻¹(y)` a long way. For the sigmoid, `1 − σ(z) = 1/(1 + e^z)` tends to 0 as `z` grows. For a fixed positive input increment `h`, monotonicity gives `0 < σ(z + h) − σ(z) < 1 − σ(z)`, so equal input steps produce ever smaller output steps: the sigmoid flattens toward output 1. The logit reverses this: as `p → 1`, `1 − p → 0` while `p → 1`, so `p/(1 − p)` and then its logarithm grow without bound. For example, probabilities `9/10`, `99/100` and `999/1000` give odds 9, 99 and 999, with logits approximately 2.197225, 4.595120 and 6.906755 (six decimal places). That is the sensitivity of the logit near probability 1, and in floats it becomes a failure: the main tutorial's [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md) treats overflow and underflow, where a computed probability becomes exactly 0.0 or 1.0 and the inverse (a logarithm) has no finite value. Code that takes logarithms of probabilities therefore works with log-probabilities directly, as this repository's loss does with `log_softmax` at [`code/transformer.py`, line 342](../../../code/transformer.py).

## Mental model

Continuity translates a requested output accuracy into a sufficient input accuracy. Uniform continuity supplies a tolerance valid everywhere in a specified domain. The graph-without-gaps picture can guide a guess, but quantifiers, domains, and completeness establish the theorems; plotting resolution cannot certify them.

## Speaking the language

Read `lim_{x→a}f(x)=L` as “the limit of f of x as x approaches a is L,” meaning every requested output neighborhood eventually contains all allowed nearby outputs. Read `f⁻¹` as “the inverse function,” not the reciprocal 1/f. Distinguish “bounded above,” “has a supremum,” and “attains a maximum”: these are different claims.

## Translation practice

IVT turns “the square crosses two between one and two” into an existence theorem. **Bisection** keeps a sign-changing closed interval and replaces it by one of its halves. Predict these four exact rational brackets before execution.

```python
from fractions import Fraction

left = Fraction(1)
right = Fraction(2)
for iteration in range(1, 5):
    middle = (left + right) / 2
    if middle**2 < 2:
        left = middle
    else:
        right = middle
    print(iteration, left, right, right - left)
```

Expected output:

```text
1 1 3/2 1/2
2 5/4 3/2 1/4
3 11/8 3/2 1/8
4 11/8 23/16 1/16
```

`Fraction` keeps these comparisons exact; assignment replaces one endpoint. The invariant is `left²≤2≤right²`, with positive endpoints. Explain aloud why the root stays inside every bracket and why four iterations leave width 1/16. If an exact midpoint root occurs, the `else` branch retains it as the right endpoint, so the invariant still holds. Repair “bisection proves every function has a root”: it needs a suitable bracket and continuity to justify existence.

## Exercises

1. Give a valid δ for ε=0.01 in the proof that x²→9 as x→3.
2. Define f(1)=7 and f(x)=(x²−1)/(x−1) otherwise. Find its limit at one and decide continuity there.
3. Explain the failed hypothesis when using the quotient law on x/x at zero. Find the actual punctured limit.
4. If |v(x)|≤4, prove x v(x)→0 as x→0.
5. State the quantifier difference between continuity and uniform continuity.
6. Prove x³−x−1 has a root in (1,2). Does IVT alone prove uniqueness?
7. Give a continuous function on a bounded interval that fails to attain its supremum, and identify the missing EVT hypothesis.
8. Explain why a bounded sequence of input points is enough for a convergent subsequence but not enough to pass the function through its limit.
9. Use monotone brackets to prove continuity of the inverse of f(x)=2x+3.

## Worked solutions

1. δ=min(1,0.01/7)=1/700 works. Every allowed input inside that radius has output error less than 0.01; this is sufficient rather than optimal.
2. Away from one, cancellation gives x+1, so the limit is two. The assigned value is seven, hence the function is not continuous at one.
3. The denominator tends to zero, so the quotient law does not apply. For every x≠0, x/x=1; therefore the limit is one. Failure of a theorem's hypothesis does not imply failure of the desired conclusion.
4. |xv(x)|≤4|x|. Choose δ=ε/4, so 0<|x|<δ gives output magnitude below ε.
5. Continuity at each point allows δ to depend on that point. Uniform continuity requires one δ for each ε that controls all pairs of domain points.
6. The polynomial is continuous; its values at one and two are −1 and five. IVT gives a zero, and neither endpoint is zero, so it lies inside. IVT alone makes no uniqueness assertion.
7. f(x)=x on (0,1) has supremum one, which is never attained. The interval omits its endpoints, so it is not a closed interval [a,b].
8. Bolzano–Weierstrass uses only boundedness of real inputs. Passing outputs to the value at the subsequential limit requires continuity there and requires the limit to lie in the domain.
9. Around any x₀, the two input brackets x₀±η have output gaps 2η. Output displacement below 2η therefore gives inverse displacement below η. Equivalently the inverse (y−3)/2 has error |y−y₀|/2, so δ=2ε works.

## Checkpoint

Build an epsilon-delta proof by first bounding an inconvenient factor. Reconstruct the supremum step in IVT and the subsequence step in EVT. Explain why uniform continuity changes the order of choices. Give a counterexample for a missing domain hypothesis, and distinguish a theorem proving existence from a finite computation locating an approximation.

[Previous lesson](037_real_numbers_sequences_and_completeness.md) · [Next lesson](039_derivatives_as_local_linear_maps.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a text says "limit", "continuous", "smooth", "Lipschitz", "attains its minimum" or "there exists a solution", ask these in order.

1. **What is the domain?** Open or closed, bounded or not, an interval or a set with gaps? Most counterexamples in this lesson change only the domain.
2. **Limit or value?** Is the claim about nearby inputs (a limit), about the point itself (a value), or about their agreement (continuity)?
3. **Which quantifier order?** Is δ allowed to depend on the location (continuity) or not (uniform continuity, Lipschitz)? A δ that depends on `x` is not a δ.
4. **Is there a δ(ε) formula?** A proof that produces δ as a formula tells you the sensitivity: how precisely the input must be controlled for a given output precision.
5. **Which hypotheses, and what fails without each?** For IVT: continuity, an interval. For EVT: continuity, closed, bounded. For the continuous inverse: strict monotonicity, an interval.
6. **Existence or computation?** IVT and EVT say that something exists. Bisection and grid search produce approximations. Which of the two does the sentence need?
7. **Proof or probe?** A plot or a table samples finitely many inputs and can refute a claim; it cannot establish one about all inputs.
8. **Real function or float function?** On floats every point is isolated, inputs cannot approach closer than one spacing, and roots may not exist. Is the statement about the mathematical function or about the code?

### Where this lives in real systems

Each pointer below was opened and read on 2026-12-08.

- **ReLU: continuous, with a corner.** [`code/transformer.py`, line 123](../../../code/transformer.py): `self.w_2(self.dropout(F.relu(self.w_1(x))))`. Problem 6 proves that ReLU changes its output by at most the change of its input.
- **Argmax: not continuous.** [`code/transformer.py`, line 367](../../../code/transformer.py): greedy decoding takes `.argmax(-1)` of the scores. Problem 6 shows the jump.
- **Log-probabilities instead of the inverse of a saturated function.** [`code/transformer.py`, line 342](../../../code/transformer.py): `logits.log_softmax(dim=-1)`.
- **A limit that never evaluates at the point.** [Math foundations 3A, section B.6](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), "What approaching a value means", and [section B.9](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), "A corner and a misleading symmetric check", where the quotient `|h|/h` has two different one-sided limits.
- **Uniform assumptions in convergence proofs.** Lesson [048](048_convexity_smoothness_and_gradient_descent.md): "a globally L-Lipschitz gradient" and the step size `1/L`.
- **Rounding error and cancellation.** [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) defines catastrophic cancellation: "large nearly equal quantities are subtracted and their small difference contains few trustworthy digits". The investigation below produces it.
- **Weight decay and gradient clipping.** [Chapter 18, sections 18.6 and 18.7](../../../tutorial/18_optimization_deep_dive.md).
- **The next lesson.** Lesson [039](039_derivatives_as_local_linear_maps.md) defines the derivative as the limit of a difference quotient, a limit of the kind studied in the first section here.

### A small investigation

**Question.** The quotient `(x² − a²)/(x − a)` has the limit `2a` as `x → a`, and for real `x ≠ a` its distance from the limit is exactly `|x − a|` (it equals `x + a`). What does the float computation do as `x = a + h` is moved closer to `a`, for `a = 1` and `a = 3`?

**Prediction, written before running.** For large `h` the error will equal `h`, as in exact arithmetic. For small `h` the numerator subtracts two nearly equal floats, and the rounding error of about 10⁻¹⁶ in `x*x`, divided by `h`, will be added. So the total error will be about `h + 10⁻¹⁶/h`: a V shape on logarithmic axes, with its lowest point near `h = 10⁻⁸` and a smallest error near 10⁻⁸. Below `h = 10⁻¹⁶` the sum `a + h` will be stored as `a`, and the division will fail.

**Method.** For `h = 10⁻¹, 10⁻², …, 10⁻¹⁷`, compute the quotient in floats and its distance from `2a`. Catch the division error.

**Criterion, decided before running.** The prediction is confirmed if (a) the error equals `h` to three digits for `h ≥ 10⁻⁶`, (b) the smallest error occurs for `h` between 10⁻⁹ and 10⁻⁷ and the error rises again for smaller `h`, and (c) the division fails for `h ≤ 10⁻¹⁶`.

<!-- run:038-13 -->
```python
import math


def quotient_error(a, h):
    """Error of the float value of (x*x - a*a)/(x - a) at x = a + h against the limit 2a; None if it has no value."""
    x = a + h
    try:
        return abs((x * x - a * a) / (x - a) - 2 * a)
    except ZeroDivisionError:
        return None


print("h      | error at a = 1 (limit 2) | error at a = 3 (limit 6)")
for k in range(1, 18):
    h = 10.0 ** -k
    cells = []
    for a in (1.0, 3.0):
        error = quotient_error(a, h)
        cells.append("ZeroDivisionError" if error is None else f"{error:.3e}")
    print(f"1e-{k:02d}  | {cells[0]:24} | {cells[1]}")
print("spacing of floats at 1.0:", math.ulp(1.0), "  at 3.0:", math.ulp(3.0))
print("1.0 + 1e-16 == 1.0:", 1.0 + 1e-16 == 1.0, "  3.0 + 1e-16 == 3.0:", 3.0 + 1e-16 == 3.0)
```
<!-- out:038-13 -->
```text
h      | error at a = 1 (limit 2) | error at a = 3 (limit 6)
1e-01  | 1.000e-01                | 1.000e-01
1e-02  | 1.000e-02                | 1.000e-02
1e-03  | 1.000e-03                | 1.000e-03
1e-04  | 1.000e-04                | 1.000e-04
1e-05  | 1.000e-05                | 1.000e-05
1e-06  | 1.000e-06                | 1.000e-06
1e-07  | 9.992e-08                | 9.770e-08
1e-08  | 0.000e+00                | 0.000e+00
1e-09  | 0.000e+00                | 0.000e+00
1e-10  | 0.000e+00                | 0.000e+00
1e-11  | 0.000e+00                | 0.000e+00
1e-12  | 0.000e+00                | 0.000e+00
1e-13  | 0.000e+00                | 8.889e-03
1e-14  | 0.000e+00                | 8.696e-02
1e-15  | 0.000e+00                | 0.000e+00
1e-16  | ZeroDivisionError        | ZeroDivisionError
1e-17  | ZeroDivisionError        | ZeroDivisionError
spacing of floats at 1.0: 2.220446049250313e-16   at 3.0: 4.440892098500626e-16
1.0 + 1e-16 == 1.0: True   3.0 + 1e-16 == 3.0: True
```

Reading the code: `quotient_error(a, h)` forms `x = a + h` in floats, evaluates the quotient as written, and returns its distance from `2a`. If `x − a` is the float 0.0, the division raises `ZeroDivisionError`, and the function returns `None`. `math.ulp(1.0)` is the spacing between 1.0 and the next float above it.

**Result.** Part (a) holds: for `h` from 10⁻¹ to 10⁻⁶ the error is `h` to three digits, at both points. Part (c) holds: at `h = 10⁻¹⁶` and `10⁻¹⁷` there is no value, because `a + h` is stored as `a`. Part (b) fails, and the prediction was wrong in an informative way. At `a = 1` there is no V at all: from `h = 10⁻⁸` down to `10⁻¹⁵` the computed quotient is exactly 2.0, error zero. At `a = 3` the error is also exactly zero for most small `h`, and then at `h = 10⁻¹³` and `10⁻¹⁴` it jumps to 8.9 × 10⁻³ and 8.7 × 10⁻², a hundred thousand to a million times larger than the error at `h = 10⁻⁷`, before returning to zero at `10⁻¹⁵`.

**Why, for `a = 1`.** Let `h'` be the float that `x − 1` actually equals; `x = 1 + h'` exactly. The exact square is `1 + 2h' + h'²`. When `h'` is below about 10⁻⁸, the term `h'²` is less than half the float spacing at 1 (about 1.1 × 10⁻¹⁶), so the float product `x*x` is rounded to `1 + 2h'`, which is a float. Then `x*x − 1` is exactly `2h'`, `x − 1` is exactly `h'`, and the quotient is exactly 2. The rounding did not add an error of size 10⁻¹⁶/h, as predicted; it removed the `h'²` term exactly. The prediction treated the rounding error as independent of the denominator, and here the two are tied together. For `a = 3` the same cancellation mostly happens, and the two exceptional rows show that it is not guaranteed; this lesson does not derive which `h` are exceptional.

**Picture.** The horizontal axis is the distance `h`, on a logarithmic scale, with inputs closer to `a = 3` to the right. The vertical axis is the error against the limit, also logarithmic. Round markers are nonzero errors. They follow the dashed line "error = h" down to 10⁻⁷. Hollow squares along the bottom mark the `h` at which the computed quotient equals the limit exactly. The two round markers at the upper right are the jumps at 10⁻¹³ and 10⁻¹⁴. The crosses mark `h` for which no value exists.

![Error of the float quotient against the limit for h from one tenth down to ten to the minus seventeen: points follow the line error equals h down to ten to the minus seven, then mostly exact values, two large errors near ten to the minus thirteen and fourteen, and no value at the two smallest h](../../figures/038_float_limit.png)

**What it means.** For real numbers the definition promises: closer inputs (inside the δ window) keep the output inside the ε band. The float computation breaks that promise in three ways seen here. Closer inputs gave a larger error (`h = 10⁻¹⁴` against `10⁻⁷` at `a = 3`). Inputs cannot come closer than one float spacing, so "for every δ" stops having new inputs to offer. And the computed function was locally constant, equal to the limit, at inputs where the real function is not. "Take h as small as possible" is therefore not how a limit is approximated numerically; the next lesson and [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) return to the choice of `h`.

**What would have changed my mind.** The V shape was the hypothesis, and the run refuted it for this formula. A formula in which the rounding error and the denominator are not tied together should show the V; the exceptional rows at `a = 3` are a glimpse of it. The run covers 17 values of `h` at two points; it is a description of this computation, and the explanation for `a = 1` is an argument about rounding that the run supports and does not prove.

### Say it in one minute

"The limit of f at a is L when, for every output tolerance epsilon greater than zero, there is an input tolerance delta greater than zero such that every allowed input within delta of a, other than a itself, has its output within epsilon of L. Epsilon is given first, delta answers it, and delta may not depend on x. A proof is a rule that turns epsilon into delta; for x squared at three the rule is the minimum of one and epsilon over seven, where the one keeps x near three so that the factor x plus three stays below seven. The limit ignores the value at a. At an accumulation point a in the domain, continuity says the limit equals the value; at an isolated point, continuity holds automatically. Sums, products, quotients with nonzero denominators and compositions of continuous functions are continuous, and each of those proofs builds a new delta from old ones. On a closed bounded interval, continuity has three global consequences, all resting on completeness: the function takes every intermediate value; it attains a maximum and a minimum; and it is uniformly continuous, which means one delta works at every location. Remove an endpoint or boundedness, and attainment of extrema or uniform continuity can fail. The intermediate value property still holds on every interval: between any two inputs u and v, apply IVT on the closed subinterval from u to v. Remove continuity or put a gap in the domain, and the intermediate value property can fail. A strictly increasing continuous function on an interval has a continuous inverse. These are theorems about real numbers. A plot or a float computation samples finitely many inputs: it can refute a claim and cannot prove one."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

(a) Prove `lim_{x→1} (5x − 2) = 3` and give δ for ε = 1/10. (b) Prove `lim_{x→−2} x² = 4`.

**Worked solution.** (a)

```text
1. |5x − 2 − 3| = |5x − 5| = 5|x − 1|.           factor out 5
2. Let ε > 0. Choose δ = ε/5. If 0 < |x − 1| < δ then |5x − 2 − 3| = 5|x − 1| < 5δ = ε.
```

For ε = 1/10, δ = 1/50. Check: `x = 1.01` is in the window; `5(1.01) − 2 = 3.05`; error 0.05 < 0.1.

(b)

```text
1. |x² − 4| = |x + 2| · |x − 2|.                 difference of squares; the factor |x + 2| is the distance to a = −2
2. Stage 1: if |x + 2| < 1 then −3 < x < −1.     two-sided form
3. Then −5 < x − 2 < −3, so |x − 2| < 5.         subtract 2 from all parts; a number between −5 and −3 has size below 5
4. Let ε > 0. Choose δ = min(1, ε/5). If 0 < |x + 2| < δ, then |x² − 4| = |x + 2| · |x − 2| < δ · 5 ≤ ε.
```

Note that `|x − a|` here is `|x − (−2)| = |x + 2|`. Check with ε = 1: δ = 1/5; `x = −2.1` gives `x² = 4.41`, error 0.41 < 1.

### Problem 2 (by hand, a reciprocal)

Prove `lim_{x→2} 1/x = 1/2`. Give δ for ε = 1/10.

**Worked solution.**

```text
1. |1/x − 1/2| = |2 − x| / (2|x|).               common denominator 2x
2. Stage 1: if |x − 2| < 1 then 1 < x < 3, so |x| > 1 and 1/(2|x|) < 1/2.
3. Then |1/x − 1/2| ≤ |x − 2| / 2; equality holds if x = 2.
4. Let ε > 0. Choose δ = min(1, 2ε). If 0 < |x − 2| < δ then |1/x − 1/2| < δ/2 ≤ ε.
```

For ε = 1/10: δ = 1/5. Check: `x = 1.85` is in the window; `1/1.85 ≈ 0.5405`; error 0.0405 < 0.1. Stage 1 keeps `x` away from 0, where `1/x` is unbounded; without it, no multiple of `|x − 2|` bounds the error.

### Problem 3 (find and repair the error)

A student writes: "To prove `x² → 9` as `x → 3`: `|x² − 9| = |x − 3||x + 3|`. Given ε, choose δ = ε/|x + 3|. Then `|x − 3| < δ` gives `|x² − 9| < δ|x + 3| = ε`." Find the error and repair it.

**Worked solution.** The algebra in each line is correct. The error is in the choice "δ = ε/|x + 3|": this δ contains `x`. In the definition, δ is chosen after ε and before `x`: `∀ε ∃δ ∀x`. The student's "δ" is not one number; it is a different number for each `x`, chosen after `x` is known, which is the statement `∀ε ∀x ∃δ`. That statement is true for every function and every claimed `L`, so it proves nothing: given `x ≠ a`, pick δ smaller than `|x − a|`; then the hypothesis `|x − a| < δ` is false, and an implication with a false hypothesis is true. Repair: replace the factor that depends on `x` by a bound that does not. Restrict to `|x − 3| < 1`; then `|x + 3| < 7`; choose δ = min(1, ε/7), which contains only ε. The check to run on any ε–δ proof: read the line where δ is chosen and ask "which letters appear in it?" Only ε, the point `a`, and fixed constants are allowed.

### Problem 4 (explain aloud)

Explain aloud, in under a minute, the difference between "f is continuous on (0, 1)" and "f is uniformly continuous on (0, 1)", using `1/x` as the example.

**Model answer.** "Both are statements with an epsilon and a delta; the difference is when delta is chosen. Continuity on the interval means: at each point a, for each epsilon greater than zero, there is a delta greater than zero that works at that point. Delta may depend on a. Uniform continuity means: for each epsilon greater than zero there is one delta greater than zero that works at every point at once; any two inputs closer than delta have outputs closer than epsilon. One over x on the open interval from zero to one is continuous at every point, but the delta that works shrinks as the point moves toward zero, because the graph gets steeper without bound: for epsilon one half, the largest delta at a is about a squared over two. No positive number is below all of those, so no single delta works. Concretely, the inputs one divided by the quantity n plus one, and one divided by the quantity n plus two, get as close together as you like, and their outputs are always exactly one apart. On the closed subinterval from one tenth to nine tenths, the bound for one over x is one hundred times the input gap, so delta equal to epsilon divided by one hundred works everywhere on that subinterval."

### Problem 5 (coding)

Prove `lim_{x→2} x³ = 8` with an explicit δ, write `delta_for(eps)`, and test it with exact arithmetic.

**Worked solution.**

```text
1. x³ − 8 = (x − 2)(x² + 2x + 4).                check: (x − 2)(x² + 2x + 4) = x³ + 2x² + 4x − 2x² − 4x − 8 = x³ − 8
2. Stage 1: if |x − 2| < 1 then 1 < x < 3.
3. Then x² < 9 and 2x < 6, so 0 < x² + 2x + 4 < 9 + 6 + 4 = 19.
4. Let ε > 0. Choose δ = min(1, ε/19). If 0 < |x − 2| < δ then |x³ − 8| = |x − 2| · |x² + 2x + 4| < δ · 19 ≤ ε.
```

<!-- run:038-14 -->
```python
from fractions import Fraction


def delta_for(eps):
    """x**3 at a = 2, L = 8: |x^3 - 8| = |x - 2||x^2 + 2x + 4| <= 19|x - 2| when |x - 2| < 1."""
    return min(Fraction(1), eps / 19)


print("eps     | delta   | worst |x^3 - 8| over 2000 points | below eps")
for eps in [Fraction(38), Fraction(1), Fraction(1, 100)]:
    d = delta_for(eps)
    worst = max(abs((2 + s * d * Fraction(k, 1001)) ** 3 - 8) for k in range(1, 1001) for s in (1, -1))
    print(f"{str(eps):7} | {str(d):7} | {float(worst):33.8f} | {worst < eps}")
```
<!-- out:038-14 -->
```text
eps     | delta   | worst |x^3 - 8| over 2000 points | below eps
38      | 1       |                       18.97303595 | True
1       | 1/19    |                        0.64768066 | True
1/100   | 1/1900  |                        0.00631114 | True
```

The generator expression inside `max` visits `x = 2 ± d·k/1001` for `k` from 1 to 1000: 2 000 exact inputs in the punctured window. For ε = 1 the reply is δ = 1/19 and the worst error is about 0.648; near 2 the factor `x² + 2x + 4` is about 12, and the proof budgeted 19, so the window is about 12/19 of the size it could be. For ε = 38 the cap gives δ = 1 and the worst error is about 18.97, half of ε. The run tests three tolerances; steps 1 to 4 prove the limit.

### Problem 6 (connects to machine learning)

(a) Prove that `ReLU(x) = max(0, x)` satisfies `|ReLU(x) − ReLU(y)| ≤ |x − y|` for all real `x`, `y`, and conclude that it is uniformly continuous on ℝ. (b) For two scores `(1, 1 + h)`, the softmax probabilities are `e^1/(e^1 + e^(1+h))` and `e^(1+h)/(e^1 + e^(1+h))`, and argmax returns the position of the larger score (position 0 on a tie). Compute both for `h = ±10⁻²` and `h = ±10⁻⁶` and say which of the two maps is continuous at `h = 0`.

**Worked solution.** (a) By cases on the signs.

```text
Case x ≥ 0 and y ≥ 0: ReLU(x) − ReLU(y) = x − y, so the two sides are equal.
Case x < 0 and y < 0: ReLU(x) − ReLU(y) = 0 − 0 = 0 ≤ |x − y|.
Case x ≥ 0 > y: ReLU(x) − ReLU(y) = x − 0 = x. And x ≤ x − y because −y > 0. So |x| = x ≤ x − y = |x − y|.
Case y ≥ 0 > x: the same with the names exchanged.
```

So ReLU is Lipschitz with constant 1. Given ε, δ = ε works at every location: uniformly continuous on all of ℝ, an unbounded domain, where the theorem about closed bounded intervals does not apply and the Lipschitz bound does the work.

<!-- run:038-15 -->
```python
import math


def softmax2(z0, z1):
    """Softmax of two scores, computed after subtracting the larger score."""
    m = max(z0, z1)
    e0, e1 = math.exp(z0 - m), math.exp(z1 - m)
    return e0 / (e0 + e1), e1 / (e0 + e1)


def argmax2(z0, z1):
    return 0 if z0 >= z1 else 1


print("h      | softmax of (1, 1 + h)       | argmax")
for h in [-1e-2, -1e-6, 0.0, 1e-6, 1e-2]:
    p = softmax2(1.0, 1.0 + h)
    print(f"{h:+.0e} | ({p[0]:.8f}, {p[1]:.8f})    | {argmax2(1.0, 1.0 + h)}")
p_minus, p_plus = softmax2(1.0, 1.0 - 1e-6), softmax2(1.0, 1.0 + 1e-6)
print("change of h:", 2e-6, " change of the first probability:", f"{abs(p_plus[0] - p_minus[0]):.3e}",
      " change of argmax:", abs(argmax2(1.0, 1.0 + 1e-6) - argmax2(1.0, 1.0 - 1e-6)))
```
<!-- out:038-15 -->
```text
h      | softmax of (1, 1 + h)       | argmax
-1e-02 | (0.50249998, 0.49750002)    | 0
-1e-06 | (0.50000025, 0.49999975)    | 0
+0e+00 | (0.50000000, 0.50000000)    | 0
+1e-06 | (0.49999975, 0.50000025)    | 1
+1e-02 | (0.49750002, 0.50249998)    | 1
change of h: 2e-06  change of the first probability: 5.000e-07  change of argmax: 1
```

`softmax2` subtracts the same `m` from both scores. To check that this preserves probabilities, divide the numerator and denominator of `e^z0/(e^z0 + e^z1)` by the positive number `e^m`. The exponential rule `e^z/e^m = e^(z − m)` gives `e^(z0 − m)/(e^(z0 − m) + e^(z1 − m))`; the same argument applies to the second score. Choosing `m = max(z0, z1)` makes both exponent arguments nonpositive, which avoids overflow in those exponentials.

(b) Reading the output: as `h` passes from −10⁻⁶ to 10⁻⁶, a change of 2 × 10⁻⁶ in one score, the first probability changes by about 5 × 10⁻⁷, and smaller changes of `h` give smaller changes of the probabilities. The argmax changes from 0 to 1: a jump of size 1 for an arbitrarily small change of input. By the sequential criterion: `h_n = 1/n → 0` gives argmax 1 for every `n`, while the argmax at `h = 0` is 0, so argmax is not continuous at `h = 0`. Softmax is built from the exponential, sums and a quotient with a positive denominator, so the limit laws give its continuity once the exponential's continuity is known (a later lesson proves that; here it is taken as given). Consequence: if the probabilities depend continuously on the parameters and the loss is continuous in those probabilities, the composition rule gives a continuous parameter-to-loss map. Both conditions matter. For `p(h) = e^h/(1 + e^h)`, define a loss of 0 when `p < 1/2` and 1 otherwise. If `h < 0`, then `e^h < 1`, hence `2e^h < 1 + e^h` and `p(h) < 1/2`: the loss is 0. At `h = 0`, `p(0) = 1/2` and the loss is 1. Thus `h_n = −1/n → 0` gives a jump in this loss despite continuous probabilities. Even a continuous loss need not have derivatives; ordinary gradient updates need those derivatives, or a stated rule where they do not exist. A metric built on argmax, such as accuracy, is locally constant away from ties and can jump at a tie, so its ordinary derivative supplies no useful direction there. The run uses floats and shows five values of `h`; the discontinuity is proved by the sequence argument, not by the table.

### Problem 7 (harder: when does a minimiser exist?)

Let `ℓ(w) = log(1 + e^(−w))` for real `w` (the logistic loss of one example). Take as given that the exponential and the natural logarithm are continuous and strictly increasing (lesson 014 defines them; their continuity is proved in a later lesson). (a) Show that `ℓ(w) > 0` for all `w`, that the infimum of `ℓ` is 0, and that `ℓ` has no minimiser. (b) Let `P(w) = ℓ(w) + λw²/2` with `λ > 0`. Show that `P` has a minimiser.

**Worked solution.** (a)

```text
1. e^(−w) > 0, so 1 + e^(−w) > 1, so ℓ(w) = log(1 + e^(−w)) > log 1 = 0.      log is strictly increasing
2. So 0 is a lower bound of the outputs.
3. Let ε > 0. Want w with ℓ(w) < ε.
4. The symbol ⇔ means "if and only if": each move below is reversible.
   log(1 + e^(−w)) < ε ⇔ 1 + e^(−w) < e^ε      apply the increasing function exp
                       ⇔ e^(−w) < e^ε − 1      subtract 1
                       ⇔ −w < log(e^ε − 1)     apply increasing log; e^ε − 1 > 0
                       ⇔ w > −log(e^ε − 1).    multiply by −1, reversing the inequality
5. Such w exists. So no positive number is a lower bound: the infimum is 0.
6. No w has ℓ(w) = 0 (step 1). The infimum is not attained: no minimiser.
```

EVT does not apply because the domain ℝ is not bounded, and the conclusion fails. (b)

```text
7. P(0) = log 2 + 0 = log 2.
8. Let R = √(2 log 2 / λ). If |w| > R then λw²/2 > log 2, and ℓ(w) > 0, so P(w) > log 2 = P(0).
9. P is continuous on the closed bounded interval [−R, R].            sums, products and compositions of continuous functions
10. EVT: there is c ∈ [−R, R] with P(c) ≤ P(w) for all w ∈ [−R, R].
11. 0 ∈ [−R, R], so P(c) ≤ P(0).
12. For |w| > R: P(w) > P(0) ≥ P(c).                                   step 8 and step 11
13. So P(c) ≤ P(w) for every real w: c is a minimiser on all of ℝ.
```

The method of steps 8 to 13 is the standard way to use EVT on an unbounded domain: show that outside some closed bounded set the function is larger than at one known point, then apply EVT inside.

<!-- run:038-16 -->
```python
import math


def loss(w):
    """Logistic loss of one example with label +1 and feature 1: log(1 + exp(-w))."""
    return math.log1p(math.exp(-w))


print("w     | loss(w)")
for w in [0, 1, 5, 10, 20, 30]:
    print(f"{w:5} | {loss(w):.3e}")

lam = 0.01
penalised = lambda w: loss(w) + 0.5 * lam * w * w
R = math.sqrt(2 * math.log(2) / lam)
print("with weight decay 0.01: R =", f"{R:.3f}", " penalised(0) =", f"{penalised(0):.6f}")
grid = [-R + 2 * R * k / 200000 for k in range(200001)]
w_best = min(grid, key=penalised)
print("grid minimiser on [-R, R]:", f"{w_best:.3f}", " value:", f"{penalised(w_best):.6f}")
print("values 0.1 outside the interval:", f"{penalised(-R - 0.1):.6f}", f"{penalised(R + 0.1):.6f}")
```
<!-- out:038-16 -->
```text
w     | loss(w)
    0 | 6.931e-01
    1 | 3.133e-01
    5 | 6.715e-03
   10 | 4.540e-05
   20 | 2.061e-09
   30 | 9.358e-14
with weight decay 0.01: R = 11.774  penalised(0) = 0.693147
grid minimiser on [-R, R]: 3.359  value: 0.090594
values 0.1 outside the interval: 12.579078 0.704978
```

`math.log1p(t)` computes `log(1 + t)`. The first table shows the loss falling from 0.693 at `w = 0` toward 0 and staying positive: 9.4 × 10⁻¹⁴ at `w = 30`. With `λ = 0.01`, `R ≈ 11.774`; a grid search on `[−R, R]` finds its smallest value, about 0.0906, near `w = 3.359`, well inside the interval, and the values 0.1 outside it are larger than `P(0) ≈ 0.6931`. The grid search is evidence about where the minimiser is; steps 7 to 13 prove that one exists. In training terms: without the penalty the best `w` does not exist and gradient steps increase `w` forever while the loss creeps toward 0; with the penalty there is a finite best `w`.

### Problem 8 (harder: uniformly continuous but not Lipschitz)

Show that `f(x) = √x` is uniformly continuous on `[0, ∞)` with δ = ε², and that it is not Lipschitz on `[0, 1]`. (The square root exists and is continuous by the intermediate value theorem and continuous inverse sections.)

**Worked solution.**

```text
Uniform continuity. Let x ≥ y ≥ 0.
1. 0 ≤ √x − √y ≤ √x + √y.                         both roots are nonnegative
2. (√x − √y)² ≤ (√x − √y)(√x + √y) = x − y.       multiply step 1 by the nonnegative number √x − √y; difference of squares
3. So √x − √y ≤ √(x − y).                         take square roots; the root function is increasing
4. In general |√x − √y| ≤ √|x − y|.               exchange the names if y > x
5. Let ε > 0. Choose δ = ε². If |x − y| < δ then |√x − √y| ≤ √|x − y| < √δ = ε.

Not Lipschitz on [0, 1]. Suppose |√x − √y| ≤ K|x − y| for all x, y in [0, 1], with some K > 0.
6. Take y = 0 and x = 1/(4K²) if K ≥ 1/2 (then x ≤ 1); if K < 1/2 use K = 1/2 instead, since a larger constant also bounds.
7. √x = 1/(2K), and K·x = 1/(4K).
8. The assumption gives 1/(2K) ≤ 1/(4K), that is 2 ≤ 1. False.
```

Check with numbers: `K = 10`, `x = 1/400`: `√x = 1/20 = 0.05`, and `K·x = 10/400 = 0.025`; `0.05 ≤ 0.025` is false. What this shows: δ = ε² is a valid uniform δ, so `√x` is uniformly continuous; but δ is not proportional to ε, and near 0 the function is steeper than any straight line through the origin. Uniform continuity is strictly weaker than the Lipschitz property. For a researcher: "continuous", "uniformly continuous" and "Lipschitz" are three assumptions of increasing strength, and a convergence proof that needs a Lipschitz constant does not go through under the weaker two.

## Notebook

The companion notebook is [pq038_limits_and_continuity.ipynb](../../../notebooks/prereq_steps/pq038_limits_and_continuity.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the tolerance ε in the ε–δ game, a wrong δ strategy to test, the claimed limit and window for `|x|/x`, the functions and tolerances of the limit-law and composition strategies, the bracket and tolerance of bisection, the grid of the maximum search, the locations for the uniform-continuity comparison, and the point `a` of the float experiment. It redraws the lesson's figures from your numbers, adds an ε-band and δ-window plot for a function of your own, and ends with five "Try it" exercises with worked answer cells.

## Sources

Every source below was opened on 2026-12-08, and the cited statement was read in it.

**Primary sources**

1. Jiří Lebl, *Basic Analysis I: Introduction to Real Analysis, Volume I*, version 6.3 (May 15, 2026), <https://www.jirka.org/ra/realanal.pdf>, accessed 2026-12-08. Definition 3.1.1 (cluster point, this lesson's "accumulation point"), Definition 3.1.3 (limit of a function: "for every ε > 0, there exists a δ > 0 such that whenever x ∈ S \ {c} and |x − c| < δ, we have |f(x) − L| < ε"), Proposition 3.1.4 (the limit is unique), Lemma 3.1.7 (limits through sequences), Definition 3.2.1 (continuity at a point), Proposition 3.2.7 (composition), Lemma 3.3.1 and Theorem 3.3.2 (a continuous function on `[a, b]` is bounded and "achieves both an absolute minimum and an absolute maximum"), Theorem 3.3.8 (Bolzano's intermediate value theorem), Definition 3.4.1 and Theorem 3.4.4 (uniform continuity; a continuous function on `[a, b]` is uniformly continuous), Definition 3.4.7 (Lipschitz continuous), Proposition 3.6.6 (the inverse of a strictly monotone function on an interval is continuous). Used as the reference statement for every definition and theorem that the step-by-step parts slow down.
2. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.nextafter`: "Return the floating-point value steps steps after x towards y"; `math.ulp`: "Return the value of the least significant bit of the float x". Used in snippets 038-07, 038-09 and 038-13.
3. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that Python floats are "IEEE 754 binary64 'double precision' values" with "53 bits of precision". Used for the float experiments.
4. PyTorch documentation, "ReLU", <https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html>, accessed 2026-12-08. Gives the formula `ReLU(x) = (x)⁺ = max(0, x)`. Used in the continuity section and in Problem 6.
5. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. "A Fraction instance can be constructed from a pair of rational numbers, from a single number, or from a string." Used in every snippet that computes exactly.

6. PyTorch documentation, "Autograd mechanics", section "Gradients for non-differentiable functions", <https://docs.pytorch.org/docs/2.15/notes/autograd.html#gradients-for-non-differentiable-functions>, accessed 2026-12-08. It specifies: "If the function is convex (at least locally), use a subgradient of minimum norm." Used for the distinction between a derivative limit and a chosen backward value in the first section.

**Secondary sources to expand with**

- 3Blue1Brown, "Limits, L'Hôpital's rule, and epsilon delta definitions", <https://www.3blue1brown.com/lessons/limits>: an animated account of the ε–δ definition; watch it for the moving band and window.
- MIT OpenCourseWare, 18.100A *Real Analysis*, Fall 2020, Dr. Casey Rodriguez, <https://ocw.mit.edu/courses/18-100a-real-analysis-fall-2020/>: lecture notes and lecture videos for a full course; the lectures on continuity give these proofs at a board.
- Wikipedia, "Limit of a function", <https://en.wikipedia.org/wiki/Limit_of_a_function>: the history of the definition; it says that "in 1861, Karl Weierstrass first introduced the epsilon-delta definition of limit in the form it is usually written today" and traces the idea to Bernard Bolzano in 1817.
- Wikipedia, "Bisection method", <https://en.wikipedia.org/wiki/Bisection_method>: the method as an algorithm, "selecting the subinterval in which the function changes sign", with the interval "reduced in width by 50% at each step".
- Wikipedia, "Lipschitz continuity", <https://en.wikipedia.org/wiki/Lipschitz_continuity>: the definition and the chain "every Lipschitz continuous map is uniformly continuous, and hence continuous", with examples.
- Lebl's book (primary source 1), section 3.5 "Limits at infinity" and section 3.6 "Monotone functions and continuity": the next topics after this lesson.

**Unverified**

- The continuity of the exponential and logarithm functions is used in Problems 6 and 7 and is stated there as taken for granted; this course proves it in a later lesson, and no outside source was cited for it.
- The explanation in the investigation of why the float quotient at `a = 1` is exactly 2 for small `h` is an argument about rounding made in this lesson; it agrees with the run and was not checked against an outside source. The pattern of exceptional values at `a = 3` is reported and not explained.

[Previous lesson](037_real_numbers_sequences_and_completeness.md) · [Next lesson](039_derivatives_as_local_linear_maps.md) · [Course map](../../COURSE_MAP.md)
