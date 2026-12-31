# 072 Finite entropy, cross-entropy, and KL divergence

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. The layer builds every quantity from something you can count: the surprise of one outcome as a number of yes/no questions, entropy as an average surprise, cross-entropy as the average surprise of a wrong belief, KL divergence as the extra cost, and then the loss of a language model on a batch of tokens, perplexity and label smoothing. In the hand calculations, `=` means exact equality and `≈` marks rounding. Decimal approximations keep the places shown, usually six; intermediate steps sometimes keep extra places. Printed program output is a display of the computed value, not a claim of exact real arithmetic. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Use [014's logarithm domains and laws](../../lessons/02_algebra/014_exponentials_and_logarithms.md), [051's finite probability weights](../../lessons/06_probability/051_sample_spaces_events_and_probability.md), [052's independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md), [053's mass functions](../../lessons/06_probability/053_random_variables_joint_and_marginal_laws.md), and [054's weighted expectations](../../lessons/06_probability/054_expectation_and_conditional_expectation.md). [038](../../lessons/05_calculus/038_limits_and_continuity.md) supplies limits, [041](../../lessons/05_calculus/041_elementary_and_inverse_derivatives.md) derives the derivative of ln, and [042](../../lessons/05_calculus/042_mean_value_and_taylor_theorems.md) turns derivative signs into monotonicity. [063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) explains why a computed logarithm or zero is a representation issue as well as a mathematical domain question.

We work on a nonempty **finite alphabet** of K labeled outcomes, K≥1. General densities, measure-theoretic relative entropy, mutual information, channel capacity, and coding theorems require further lessons. A finite sum proved here does not silently prove those extensions. The next stable log-sum-exp lesson will connect the present probability theory to finite real logits and numerical log loss.

## Learning goals

Define entropy, cross-entropy, and directed KL divergence with correct zero and infinite cases. Derive the zero extension and the log inequality rather than inserting an unexplained convention. Prove Gibbs inequality with its full equality and support conditions, then derive cross-entropy decomposition, entropy extrema, and entropy concavity. Connect categorical likelihood to empirical average log loss. Distinguish the minimum over the closed probability simplex from an unattained infimum when finite logits can only produce positive probabilities. Compute and interpret hand examples before trusting decimal displays.

## Mental model

A probability distribution assigns weight to labeled outcomes. The log loss of predicting probability q_i when outcome i occurs is −ln(q_i): a small assigned probability gives a large penalty. Averaging that loss using the actual model weights p_i gives cross-entropy. Predicting with p itself gives entropy. The excess expected loss from using q instead of p is KL divergence.

The direction matters: p chooses the averaging weights and which outcomes require support; q supplies the prediction probabilities inside the logarithm. If p gives positive mass to an outcome q declares impossible, the expected loss is infinite. An outcome with p_i=0 contributes no weight, even when q_i=0 too. These are branches in a definition, not permission to evaluate log(0), 0/0, or 0 times infinity on a calculator.

## Speaking the language

| Symbol or term | Spoken reading | Meaning |
| --- | --- | --- |
| `p=(p₁,…,p_K)` | “p is the probability vector” | p_i≥0 and Σ_i p_i=1 on the stated alphabet. |
| `Δ_K` | “delta K, the probability simplex” | The set of all such vectors, including its zero-coordinate boundary. |
| `supp(p)` | “support of p” | The labels i for which p_i>0. |
| `−ln p_i` | “negative natural log p i” | Surprise or log loss for a positive-probability outcome. |
| `H(p)` | “entropy of p” | Average surprise when predictions use p itself. |
| `H(p,q)` | “cross-entropy of p against q” | Average q log loss under weights p. Some texts use a different argument order; read the definition. |
| `D_KL(p∥q)` | “K L divergence of p from q” | Directed excess expected log loss. The double bar is not a norm. |
| nat / bit | “nat” / “bit” | Units from natural logs / base-two logs. |
| `+∞` | “positive infinity” | An extended value, not a large finite penalty. |
| `p̂_i=n_i/n` | “p hat i” | Observed empirical frequency from counts n_i. |
| infimum | “greatest lower bound” | A lower limiting value that need not be reached within the allowed domain. |
| attained minimum | “a minimizing point exists” | An allowed vector actually gives the smallest value. |

For every logarithm base b>1, `log_b x=ln x/ln b`. Thus changing units divides H, cross-entropy, and KL by the same positive constant. A base between zero and one would reverse their signs; it is not the convention used for information quantities here. Probabilities and their ratios are dimensionless log arguments. Entropy measured in bits is not automatically the length of a realizable integer-length codeword: that connection needs a coding theorem and a stated code model.

### Step by step: surprise of one outcome, bits and nats, before any proof

The sections above name the quantities. This part builds the first one, the surprise of a single outcome, from something you can count: yes/no questions. Then it converts between the two units by hand. Everything later in the lesson is an average of surprises, so this part must be solid first.

Three words used below, defined once. An **outcome** is one result that can happen (lesson 051). A **probability** is a number from 0 to 1 attached to an outcome; the probabilities of all outcomes add to 1. A **logarithm** answers "which power?" (lesson 014): `log₂ 8 = 3` because `2³ = 8`, and `ln x` is the logarithm whose base is the number `e ≈ 2.71828`.

#### Idea 1: surprise is the number of yes/no questions

**Say it aloud.** Read `−log₂ p` symbol by symbol as "minus log base two of p". Read it by meaning as "the number of fair yes/no questions it takes to single out an outcome whose probability is p". Read `log₂(1/p)` as "log base two of one over p"; it is the same number, because `log₂(1/p) = log₂ 1 − log₂ p = 0 − log₂ p`. Do not say "the log of the probability" and stop there: `log₂ p` alone is negative or zero for a probability, and the surprise is its negative. Do not say "p bits": the bits are `−log₂ p`, not `p`.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A function. Its input is one probability `p` with `0 < p ≤ 1`. Its output is one real number that is zero or positive.
2. *What are the units?* The input has no unit (a probability is a pure ratio). The output has the unit **bit** when the logarithm has base 2 and **nat** when it is the natural logarithm.
3. *What is the smallest example?* A fair coin. Two outcomes, each with `p = 1/2`. One yes/no question ("is it heads?") settles it. `−log₂(1/2) = 1` bit.
4. *What is the next example?* A card drawn from eight equally likely cards numbered 1 to 8. Ask "is it in 1 to 4?" That halves the candidates to four. Ask again to halve to two. Ask again to halve to one. Three questions. Each card has `p = 1/8`, and `−log₂(1/8) = 3` bits. The count of halvings is the logarithm base 2, because `8 = 2 × 2 × 2`.
5. *What is fixed and what varies?* The base of the logarithm is fixed by the choice of unit. The probability varies. A smaller probability gives a larger surprise.
6. *What would break it?* `p = 0`. There is no real number `log₂ 0`. An outcome with probability zero never happens, so its surprise is never needed; the lesson handles that case by a separate rule, not by evaluating a logarithm.
7. *What is it not saying?* It is not saying that every probability corresponds to a whole number of questions. For `p = 1/3` the surprise is `log₂ 3 ≈ 1.585` bits. No single guessing game has 1.585 questions. The fractional value is what the formula gives; the claim that it is an achievable average over long sequences needs a coding theorem, which this lesson does not prove.

**By hand, every step.** Compute the surprise of an outcome with probability `1/8`, in bits.

1. Write the definition: surprise `= −log₂ p`. (Definition.)
2. Substitute `p = 1/8`: surprise `= −log₂(1/8)`. (Substitution.)
3. Write `1/8` as a power of 2: `8 = 2³`, so `1/8 = 2⁻³`. (A negative exponent means "one over", lesson 014.)
4. Take the logarithm: `log₂(2⁻³) = −3`. (The logarithm base 2 returns the exponent of 2.)
5. Apply the minus sign: `−(−3) = 3`. (The negative of a negative number is positive.)
6. Attach the unit: 3 bits.

Check by a different route: count halvings. `8 → 4 → 2 → 1` is three arrows. Three questions. The check agrees.

Now the same calculation for two **independent** outcomes (lesson 052: two events are independent when the probability that both happen is the product of their probabilities). A fair coin shows heads (`p = 1/2`) and, separately, one of four equally likely cards is drawn (`p = 1/4`).

1. Probability that both happen: `1/2 × 1/4 = 1/8`. (Independence: multiply.)
2. Surprise of both: `−log₂(1/8) = 3` bits. (Computed above.)
3. Surprise of the first alone: `−log₂(1/2) = 1` bit.
4. Surprise of the second alone: `−log₂(1/4) = 2` bits.
5. Add: `1 + 2 = 3` bits. It equals step 2.

This is the reason the logarithm is used and not, say, `1/p`: probabilities of independent outcomes multiply, and the logarithm turns a product into a sum (`log(ab) = log a + log b`, lesson 014), so surprises of independent outcomes add.

**Picture.** Look first at the three round markers. They sit at `p = 1/2`, `1/4` and `1/8`, and their heights are 1, 2 and 3 bits: each halving of the probability raises the curve by exactly one bit. The horizontal axis is the probability of the outcome that happened. The left vertical axis is the surprise in bits; the right vertical axis shows the same height in nats. The square marker at the bottom right is a certain outcome: probability 1, surprise 0. Then look at the left edge: as `p` falls toward 0 the curve rises without any ceiling. Conclude two things. Rare outcomes carry large surprise. And the curve is steep near zero, so a small change in a small probability changes the surprise a lot; that steepness is why a model is punished hard for giving a tiny probability to the token that occurs. (A **token** is one unit of text that a language model reads and predicts, such as a word, a piece of a word or a single character; Idea 2 of the likelihood part below works with tokens in detail.)

![Curve of surprise in bits against probability, falling from the top left to zero at probability one, with markers at one half, one quarter and one eighth showing one, two and three bits](../../figures/072_surprise.png)

#### Idea 2: bits and nats are the same quantity in two units

**Notation.** A subscript 2 on an information quantity means that its logarithms have base two and its unit is bits: `H₂(p) = H(p)/ln 2`, `H₂(p,q) = H(p,q)/ln 2`, and `D₂(p∥q) = D_KL(p∥q)/ln 2`. Read `H₂(p)` as "H sub two of p" and `D₂(p∥q)` as "D sub two of p from q". The subscript names the log base; it is not a power. These formulas follow by substituting `log₂ x = ln x/ln 2` into each weighted sum. In hand calculations explicitly labelled "in bits", the shorter `H` and `D` also denote those base-two quantities.

**Say it aloud.** Read `log₂ x = ln x / ln 2` as "log base two of x equals the natural log of x divided by the natural log of two". By meaning: "to change a surprise from nats to bits, divide by ln 2; to change from bits to nats, multiply by ln 2". Read `ln 2 ≈ 0.693147` as "the natural log of two is approximately zero point six nine three one four seven". A common wrong reading is "a nat is smaller than a bit because 0.693 is smaller than 1". It is the other way round: one bit equals 0.693 nats, so the nat is the larger unit, in the same way that one centimetre equals 0.01 metres and the metre is the larger unit.

**How to think about it.** Ask: is this a new quantity or a new unit? It is a new unit. A length does not change when you measure it in centimetres. A surprise does not change when you measure it in nats. Then ask: which way does the conversion factor go? Use one case you know. A fair coin flip is 1 bit. In nats it is `−ln(1/2) = ln 2 ≈ 0.693147`. So "bits × 0.693147 = nats". Every other conversion follows from that one case.

**By hand, every step.** Convert 1.5 bits to nats, then back.

1. One bit is `ln 2` nats. (The fair-coin case above.)
2. So 1.5 bits is `1.5 × ln 2` nats. (Multiply the amount by the size of one unit.)
3. Use `ln 2 ≈ 0.693147`: `1.5 × 0.693147`. Split 1.5 as `1 + 0.5`. (Distributive law.)
4. `1 × 0.693147 = 0.693147`.
5. `0.5 × 0.693147 = 0.3465735`. (Half of 0.693147.)
6. Add: `0.693147 + 0.3465735 = 1.0397205`. So 1.5 bits `≈ 1.039721` nats.
7. Back to bits: divide by `ln 2`. `1.0397205 / 0.693147 = 1.5`. (Division undoes the multiplication of step 2.)

Check by a different route: the snippet below prints `nats / bits` for five different probabilities. If the two units differ by one fixed factor, the ratio must be the same number on every row.

**In Python, line by line.** This snippet is plain Python: only the standard library's `math` and `fractions` modules. `math.log2(x)` is the base-2 logarithm and `math.log(x)` with one argument is the natural logarithm. The counter accepts powers of two only: `n_equal_outcomes = 2**k` for an integer `k ≥ 0`. Only then does each question split the remaining candidates into two equal sets.

The `f` before a quoted string makes an **f-string**. Python evaluates the expression inside each `{...}` and inserts its value into the text. A colon starts the display instructions: `{n:2d}` prints the integer `n` in base ten, right-aligned in at least two characters; `{str(p):>4}` converts the fraction to text and right-aligns it in at least four characters; `{math.log2(1 / p):.1f}` prints one digit after the decimal point. In the second table, `:8.4f` means a minimum width of eight with four places after the point. These instructions pad or round the display; they do not change the stored value. Say `{n:2d}` as "insert n as an integer in a two-character field".

<!-- run:072-01 -->
```python
import math
from fractions import Fraction


def questions_needed(n_equal_outcomes):
    """Count exact halvings; require n_equal_outcomes = 2**k for an integer k >= 0."""
    candidates = n_equal_outcomes
    count = 0
    while candidates > 1:
        candidates = candidates // 2
        count = count + 1
    return count


for n in (1, 2, 4, 8, 16):
    p = Fraction(1, n)
    print(f"{n:2d} equally likely outcomes: p = {str(p):>4}, yes/no questions = {questions_needed(n)}, "
          f"log2(1/p) = {math.log2(1 / p):.1f}")

print()
print("     p     -log2(p) bits   -ln(p) nats   nats / bits")
for p in (0.9, 0.5, 1 / 3, 0.25, 0.01):
    bits = -math.log2(p)
    nats = -math.log(p)
    print(f"{p:8.4f}   {bits:10.6f}   {nats:10.6f}   {nats / bits:10.6f}")
print("ln 2 =", f"{math.log(2):.6f}")

print()
a = Fraction(1, 2)
b = Fraction(1, 4)
print("two independent events with p = 1/2 and p = 1/4 both happen with p =", a * b)
print("surprise of both:", -math.log2(a * b), "bits; sum of the two surprises:", -math.log2(a) - math.log2(b), "bits")
```
<!-- out:072-01 -->
```text
 1 equally likely outcomes: p =    1, yes/no questions = 0, log2(1/p) = 0.0
 2 equally likely outcomes: p =  1/2, yes/no questions = 1, log2(1/p) = 1.0
 4 equally likely outcomes: p =  1/4, yes/no questions = 2, log2(1/p) = 2.0
 8 equally likely outcomes: p =  1/8, yes/no questions = 3, log2(1/p) = 3.0
16 equally likely outcomes: p = 1/16, yes/no questions = 4, log2(1/p) = 4.0

     p     -log2(p) bits   -ln(p) nats   nats / bits
  0.9000     0.152003     0.105361     0.693147
  0.5000     1.000000     0.693147     0.693147
  0.3333     1.584963     1.098612     0.693147
  0.2500     2.000000     1.386294     0.693147
  0.0100     6.643856     4.605170     0.693147
ln 2 = 0.693147

two independent events with p = 1/2 and p = 1/4 both happen with p = 1/8
surprise of both: 3.0 bits; sum of the two surprises: 3.0 bits
```

Line by line:

- `import math` makes the functions `math.log2` and `math.log` available. `from fractions import Fraction` makes exact fractions available, so `Fraction(1, 8)` is the exact number one eighth and not a rounded decimal.
- `def questions_needed(n_equal_outcomes):` defines a function. Say: "define questions needed of n equal outcomes". Its body is the indented block.
- `candidates = n_equal_outcomes` and `count = 0` set up two names. `candidates` holds how many outcomes are still possible. `count` holds how many questions have been asked.
- `while candidates > 1:` repeats the indented block as long as more than one candidate is left. Say: "while candidates is greater than one".
- `candidates = candidates // 2` halves the candidates exactly under the power-of-two contract. `//` is floor division: for 8 it gives 4, then 2, then 1. `count = count + 1` records one more question. For 8 outcomes the loop runs three times and `count` ends at 3.
- `return count` hands the count back to the caller. An unsupported input of 3 would run `3 // 2 = 1` and return 1, but one yes/no answer has only two possibilities and cannot distinguish three outcomes. Such a game needs up to two questions. For a supported input `2**k`, after `j` questions `2**(k-j)` candidates remain, so exactly `k` questions suffice.
- `for n in (1, 2, 4, 8, 16):` runs the block once for each listed number. Inside, `p = Fraction(1, n)` is the probability of one of `n` equally likely outcomes, and `math.log2(1 / p)` is its surprise in bits. The snippet computes `log₂(1/p)` and not `−log₂ p` for one small reason: for `p = 1` the second form produces the float `-0.0`, which prints with a minus sign.
- The second loop takes five probabilities that are not all powers of one half. `bits = -math.log2(p)` and `nats = -math.log(p)` hold the same surprise in two units. `nats / bits` is their ratio.
- The last three lines multiply two exact probabilities and compare the surprise of the product with the sum of the surprises.

Read the output. In the first block, the number of yes/no questions equals `log₂(1/p)` on every row. In the second block, the last column is `0.693147` on every row, and the line under it shows that this number is `ln 2`. The surprise of `p = 1/3` is 1.584963 bits (the snippet uses the float approximation produced by `1 / 3`, not the shorter displayed decimal `0.3333`, whose own surprise would be 1.585107 bits; `Fraction(1, 3)` would store the input exactly, but `math.log2` would still return a float): not a whole number, as predicted in question 7 above. The last line confirms additivity: 3.0 bits both ways.

**Common mistake.** Mixing units inside one calculation. Suppose a loss is reported as "1.5" from a table of bits per token, and you compare it with a PyTorch loss of 1.2. PyTorch's cross-entropy uses the natural logarithm, so its 1.2 is in nats. Converted, 1.5 bits is 1.0397 nats (computed above), which is smaller than 1.2 nats, although "1.5 > 1.2" as bare numbers. The repair is a habit: never write an entropy, cross-entropy or loss without its unit, and convert to one unit before comparing.

**Why a researcher cares.** Every language-model loss you will read is a surprise averaged over tokens. Papers report it in nats per token (the training loss), in bits per character or bits per byte (compression-style tables), or as a perplexity (later in this lesson). [Math 4A section 4A.22](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md#4a22-surprise-in-bits) builds surprise in bits in the main tutorial, [section 4A.21](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md#4a21-the-natural-logarithm-and-the-bits-nats-conversion) does the bits-to-nats conversion, and [Chapter 16 section 16.5](../../../tutorial/16_probability_and_information_theory.md#165-entropy-the-average-surprise) states the conversion `1 bit = ln 2 ≈ 0.6931 nats` and notes that PyTorch's loss is in nats. Two results that look different can be the same number in two units, and two that look equal can differ by the factor 0.693.

## Prove the log inequality and the zero extension

For x>0 let `f(x)=x−1−ln x`. Its derivative is `f′(x)=1−1/x`. This derivative is negative on (0,1) and positive on (1,∞). By the mean value theorem, f strictly decreases toward f(1)=0 and strictly increases after one. Therefore

```text
ln x ≤ x−1,       equality exactly when x=1.
```

Both the domain and equality condition will matter. This inequality is a supporting-line statement for the logarithm, but the derivative proof above already establishes it locally without assuming an unproved Jensen inequality.

Now justify the entropy boundary. Set t=1/x for 0<x≤1. Then t≥1 and `−x ln x=ln t/t`. Apply the log inequality to √t:

```text
0 ≤ ln t/t = 2 ln(√t)/t ≤ 2(√t−1)/t ≤ 2/√t.
```

As x→0+, t→∞ and the right side tends to zero. The squeeze theorem gives `lim_(x→0+) x ln x=0`. Hence defining `−0 ln 0` as the value zero continuously extends the function `−x ln x` to x=0. There remains no real ln(0). The notation is shorthand for the extended product function, not an ordinary multiplication of two defined real numbers.

### Step by step: the log inequality and the value of `0 ln 0`

The section above proves two facts in a few lines. Both are used for the rest of the lesson. The first, `ln x ≤ x − 1`, is the single inequality behind Gibbs' inequality. The second explains why an outcome with probability zero adds nothing to an entropy. This part slows both proofs down.

#### Idea 1: `ln x ≤ x − 1`, with equality only at `x = 1`

**Say it aloud.** Read `ln x ≤ x − 1` as "the natural log of x is less than or equal to x minus one". By meaning: "the logarithm curve never rises above the straight line that touches it at the point where x is one". Read `f(x) = x − 1 − ln x` as "f of x equals x minus one minus the natural log of x"; by meaning, `f(x)` is the height of the line above the curve at `x`, the **gap**. Read `f′(x) = 1 − 1/x` as "f prime of x equals one minus one over x": the rate at which the gap changes as `x` grows. Do not read `≤` as "less than": the two sides are equal at `x = 1`, and the proof of Gibbs' inequality needs to know that this is the only place.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A statement about every positive real number `x`. It is an inequality between two functions, the curve `ln x` and the line `x − 1`.
2. *What is the domain?* `x > 0`, because `ln x` exists only there. The line `x − 1` exists for every `x`, but the comparison is only made where both exist.
3. *How do you prove one function is below another everywhere?* Study the difference. If the gap `f(x) = (x − 1) − ln x` is never negative, the inequality holds. So the task becomes: find the smallest value of `f`.
4. *How do you find the smallest value of a function?* Look at where it goes down and where it goes up. The sign of the derivative tells you (lesson 042: on an interval where the derivative is negative the function decreases; where it is positive the function increases).
5. *What is the smallest example?* `x = 1`: `ln 1 = 0` and `1 − 1 = 0`. Equal. `x = 2`: `ln 2 ≈ 0.693` and `2 − 1 = 1`. The log is smaller. `x = 1/2`: `ln(1/2) ≈ −0.693` and `1/2 − 1 = −0.5`. The log is smaller again (more negative).
6. *What is it not saying?* It does not say `ln x` is close to `x − 1`. At `x = 10` the gap is 6.7. They are close only near `x = 1`.

**By hand, every step.** What is to be shown: for every `x > 0`, `ln x ≤ x − 1`, and the two sides are equal only when `x = 1`. What may be assumed: the derivative of `ln x` is `1/x` (lesson 041), and the sign of a derivative on an interval decides whether the function decreases or increases there (lesson 042, a consequence of the mean value theorem).

1. Define the gap `f(x) = x − 1 − ln x` for `x > 0`. The claim `ln x ≤ x − 1` is the same as `f(x) ≥ 0`. (Subtract `ln x` from both sides.)
2. Differentiate term by term: the derivative of `x` is 1, of the constant `−1` is 0, of `−ln x` is `−1/x`. So `f′(x) = 1 − 1/x`. (Sum rule and the derivative of ln.)
3. Take any `x` with `0 < x < 1`. Then `1/x > 1`. (Dividing 1 by a positive number smaller than 1 gives a number larger than 1; for example `1/0.5 = 2`.) So `f′(x) = 1 − 1/x < 0`. (Subtracting a number larger than 1 from 1 gives a negative number.)
4. Take any `x > 1`. Then `0 < 1/x < 1`, so `f′(x) = 1 − 1/x > 0`.
5. At `x = 1`: `f′(1) = 1 − 1 = 0` and `f(1) = 1 − 1 − ln 1 = 0 − 0 = 0`. (`ln 1 = 0` because `e⁰ = 1`.)
6. On the interval `(0, 1)` the derivative is negative, so `f` is strictly decreasing there. Moving right toward 1, `f` goes down to `f(1) = 0`. So for every `x` in `(0, 1)`, `f(x) > f(1) = 0`. (This is where the mean value theorem is used: between `x` and 1 the change `f(1) − f(x)` equals a derivative value, which is negative, times the positive length `1 − x`. So `f(1) − f(x) < 0`.)
7. On the interval `(1, ∞)` the derivative is positive, so `f` is strictly increasing. Moving right from 1, `f` goes up from 0. So for every `x > 1`, `f(x) > 0`. (Mean value theorem again.)
8. Collect: `f(x) > 0` when `x ≠ 1` and `f(1) = 0`. So `f(x) ≥ 0` for every `x > 0`, with equality exactly at `x = 1`. That is the claim.

Where was each hypothesis used? `x > 0` was used so that `ln x` and `1/x` exist. The word "strictly" in steps 6 and 7 is what gives "equality only at 1"; a derivative that was allowed to be zero on a whole interval would not give it.

Check by a different route, with numbers. At `x = 0.5`: `ln 0.5 ≈ −0.693147` and `0.5 − 1 = −0.5`; the gap is `−0.5 − (−0.693147) = 0.193147`, positive. At `x = 2`: the gap is `1 − 0.693147 = 0.306853`, positive. At `x = 1`: 0. The snippet below prints these and five more.

**Picture.** Look first at the round marker at `x = 1`. The solid curve is `ln x` and the dashed line is `x − 1`; they touch there and nowhere else. The grey band between them is the gap `f(x)`. It has zero thickness at `x = 1` and grows on both sides. The short vertical segment at `x = 0.5` is the gap 0.193 computed above. The horizontal axis is `x`; in Gibbs' proof `x` will be the ratio `q_i / p_i` of predicted to true probability for one outcome. Conclude: wherever a prediction differs from the truth (`x ≠ 1`), the line is strictly above the curve, and that strict gap is what will make KL divergence strictly positive.

![The curve ln x drawn below the dashed straight line x minus one, touching it only at x equals one, with the gap between them shaded](../../figures/072_log_tangent.png)

#### Idea 2: `x ln x` tends to 0 as `x` falls to 0, so a zero-probability outcome adds nothing

**Say it aloud.** Read `lim_(x→0+) x ln x = 0` as "the limit, as x goes to zero from above, of x times the natural log of x, equals zero". By meaning: "as a probability shrinks toward zero, its entropy term `−x ln x` shrinks toward zero too, although the surprise `−ln x` alone grows without limit". Read `−0 ln 0` aloud as "the zero term" and add "defined as zero". Do not say "zero times the log of zero is zero because anything times zero is zero": `ln 0` is not a number, so there is no product to take.

**How to think about it.** Two things pull in opposite directions. As `x → 0`, the factor `x` goes to 0 and the factor `−ln x` goes to `+∞`. A product of "very small" and "very large" can be anything; it has to be examined. The question to ask is: which one wins? The proof shows that `x` wins: `−x ln x` is squeezed between 0 and `2√x`, and `2√x` goes to 0. The **squeeze theorem** (lesson 038) says: if a quantity is trapped between two others that both tend to the same limit, it tends to that limit too.

**By hand, every step.** What is to be shown: `−x ln x → 0` as `x → 0+`. What may be assumed: `ln u ≤ u − 1` for `u > 0` (Idea 1), the log laws of lesson 014, and the squeeze theorem.

1. Take `x` with `0 < x ≤ 1` and set `t = 1/x`. Then `t ≥ 1`. (One over a positive number that is at most 1 is at least 1.)
2. Rewrite the quantity in terms of `t`: `x = 1/t` and `ln x = ln(1/t) = −ln t`. So `−x ln x = −(1/t)(−ln t) = ln t / t`. (Log of a reciprocal; a minus times a minus is a plus.)
3. Lower bound: `t ≥ 1` gives `ln t ≥ 0`, and `t > 0`, so `ln t / t ≥ 0`. (A nonnegative number divided by a positive one is nonnegative.)
4. Write `t = √t × √t`, so `ln t = ln √t + ln √t = 2 ln √t`. (Log of a product.)
5. Apply Idea 1 to `u = √t`: `ln √t ≤ √t − 1`. So `ln t = 2 ln √t ≤ 2(√t − 1)`. (Multiply the inequality by the positive number 2.)
6. Drop the `−1`: `2(√t − 1) < 2√t`. (Removing a subtraction makes the number larger.)
7. Divide by `t > 0`: `ln t / t ≤ 2√t / t = 2/√t`. (`√t / t = 1/√t` because `t = √t × √t`.)
8. Return to `x`: `1/√t = √x`. So `0 ≤ −x ln x ≤ 2√x`. (Substitute `t = 1/x`.)
9. As `x → 0+`, `2√x → 0`. The left bound is the constant 0. By the squeeze theorem, `−x ln x → 0`.

With a number: at `x = 0.01`, `−x ln x ≈ 0.01 × 4.605170 ≈ 0.046052`, and the bound is `2 × √0.01 = 2 × 0.1 = 0.2`. Indeed `0 ≤ 0.046052 ≤ 0.2`.

What this licenses, and what it does not. It licenses the definition "an outcome with `p_i = 0` contributes 0 to the entropy", because that choice makes the function `−x ln x` continuous at 0: there is no jump between tiny probabilities and probability zero. It does not make `ln 0` a number, and it says nothing about `p_i ln q_i` when `p_i > 0` and `q_i = 0`; that case is infinite, as the next section shows.

**In Python, line by line.** Plain Python. The first table checks Idea 1 at eight values of `x`. The second table checks Idea 2 at eight shrinking values. The last three lines show what Python does with `ln 0`.

<!-- run:072-02 -->
```python
import math

print("     x        ln x       x - 1    gap = (x - 1) - ln x    slope of gap = 1 - 1/x")
for x in (0.01, 0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0):
    gap = (x - 1) - math.log(x)
    print(f"{x:7.2f}  {math.log(x):9.6f}  {x - 1:9.6f}  {gap:12.6f}  {1 - 1 / x:20.6f}")

print()
print("        x         -x ln x      bound 2*sqrt(x)")
for k in range(1, 9):
    x = 10.0 ** (-k)
    print(f"{x:9.0e}   {-x * math.log(x):12.9f}   {2 * math.sqrt(x):12.9f}")

try:
    math.log(0.0)
except ValueError as error:
    print("math.log(0.0) raises", type(error).__name__ + ":", error)
```
<!-- out:072-02 -->
```text
     x        ln x       x - 1    gap = (x - 1) - ln x    slope of gap = 1 - 1/x
   0.01  -4.605170  -0.990000      3.615170            -99.000000
   0.10  -2.302585  -0.900000      1.402585             -9.000000
   0.50  -0.693147  -0.500000      0.193147             -1.000000
   0.90  -0.105361  -0.100000      0.005361             -0.111111
   1.00   0.000000   0.000000      0.000000              0.000000
   1.10   0.095310   0.100000      0.004690              0.090909
   2.00   0.693147   1.000000      0.306853              0.500000
  10.00   2.302585   9.000000      6.697415              0.900000

        x         -x ln x      bound 2*sqrt(x)
    1e-01    0.230258509    0.632455532
    1e-02    0.046051702    0.200000000
    1e-03    0.006907755    0.063245553
    1e-04    0.000921034    0.020000000
    1e-05    0.000115129    0.006324555
    1e-06    0.000013816    0.002000000
    1e-07    0.000001612    0.000632456
    1e-08    0.000000184    0.000200000
math.log(0.0) raises ValueError: math domain error
```

Line by line:

- `for x in (0.01, 0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0):` runs the block once per value. Four values are below 1, one is 1, three are above.
- `gap = (x - 1) - math.log(x)` is `f(x)`. Say: "gap gets x minus one, minus the natural log of x".
- The `print` line shows `ln x`, `x − 1`, the gap, and `1 - 1 / x`, the derivative of the gap. The text inside braces after a colon, such as `:9.6f`, is a **format specification**: width 9, six digits after the point.
- `for k in range(1, 9):` gives `k = 1, 2, …, 8`. `x = 10.0 ** (-k)` is `10⁻ᵏ`: 0.1, 0.01, and so on down to 0.00000001. `**` is Python's power operator.
- `-x * math.log(x)` is the entropy term. `2 * math.sqrt(x)` is the bound from step 8.
- `try:` … `except ValueError as error:` runs `math.log(0.0)` and, when Python raises an error, catches it and prints its type and message, so the program does not stop.

Read the output. In the first table the gap column is positive on every row except `x = 1.00`, where it is exactly 0. The last column (the slope of the gap) is negative for `x < 1`, zero at 1 and positive for `x > 1`: the gap falls to its minimum at 1 and then rises, as steps 3 to 7 proved. In the second table the middle column shrinks toward 0 and stays below the bound in the right column on every row. The last line is Python's own statement that `ln 0` is not a number: a `ValueError` with the message `math domain error`.

**Common mistake.** Reading the inequality backwards, as `ln x ≥ x − 1`. Test any number other than 1 before using an inequality you half remember: at `x = 2`, `ln 2 ≈ 0.693` and `2 − 1 = 1`, and `0.693 ≥ 1` is false. A second mistake is to apply it to `x ≤ 0`, for example to a difference `p_i − q_i` that may be negative, instead of to the ratio `q_i / p_i`, which is positive. The repair is to state the domain every time: "for every positive x".

**Why a researcher cares.** This one inequality is the reason the cross-entropy loss has a floor. [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) uses it ("the logarithm sits below its tangent line at 1") to prove that KL divergence is never negative, and [Transformer line by line 6, section 6.7](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#67-the-floor-of-the-smoothed-loss) uses the same line to find the lowest value a label-smoothed loss can reach. The zero extension is why every correct implementation masks out zero-probability outcomes before taking a logarithm; an implementation that does not will return `nan`, which the next section shows.

## Define the quantities on their actual supports

Let S=supp(p), which is nonempty because p sums to one. Define

```text
H(p) = −Σ_(i∈S) p_i ln p_i.
```

This finite sum is finite and nonnegative: every positive p_i≤1, so ln p_i≤0. It is the expectation under p of the surprise on supported outcomes. The zero-weight convention agrees with the limit just proved.

If every q_i is positive on S, define

```text
H(p,q) = −Σ_(i∈S) p_i ln q_i,
D_KL(p∥q) = Σ_(i∈S) p_i ln(p_i/q_i).
```

If there is any i∈S with q_i=0, define **both** quantities as +∞. There are no negative infinite terms to cancel in KL on a finite alphabet: supported p_i is positive, q_i≤1, and any term with q_i>0 is finite. A positive-weight zero-prediction term alone forces the infinite branch.

If p_i=0, the contribution is zero whether q_i is positive or zero. In particular, a displayed p_i=q_i=0 is not evaluated as ln(0/0). Support inclusion `supp(p)⊆supp(q)` is precisely the condition for finite cross-entropy and KL in this finite setting. It is directional. Entropy is always finite here; cross-entropy and KL need not be.

Individual finite KL terms can be negative. For example, p=(3/4,1/4) and q=(1/2,1/2) give second term `(1/4)ln(1/2)<0`, because q assigns that outcome more probability than p does. Nonnegativity is a theorem about the complete probability-weighted sum, not every coordinate's contribution.

### Step by step: entropy, cross-entropy and KL divergence as three averages of surprise

The section above defines three quantities in six lines. This part builds each one from the surprise of a single outcome, computes each term by term for small distributions in bits and in nats, and then goes through the rules for zeros one case at a time.

One word first. The section sums over `S = supp(p)`, the **support** of `p`: the set of labels whose probability is greater than zero. For `p = (1/2, 1/2, 0)` the support is the first two labels. "Sum over `i ∈ S`" means "add one term for each label that can occur, and no term for a label that cannot".

#### Idea 1: entropy is the average surprise

**Say it aloud.** Read `H(p) = −Σ_(i∈S) p_i ln p_i` symbol by symbol as "H of p equals minus the sum, over i in S, of p i times the natural log of p i". By meaning: "the entropy of p is the average surprise: each outcome's surprise, weighted by how often that outcome happens, added up". It helps to move the minus sign inside and say `Σ p_i × (−ln p_i)`: "probability times surprise, summed". Do not say "the entropy of the outcome": one outcome has a surprise; a whole distribution has an entropy. Do not say "H of p" when you mean "H of p comma q"; they are different quantities.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A function that takes a whole probability vector and returns one number that is zero or positive.
2. *What is the recipe?* It is an **expectation** (lesson 054): a weighted average in which each value is multiplied by its probability and the products are added. The values being averaged here are the surprises `−ln p_i`.
3. *What are the units?* Bits when the logarithm is base 2, nats when it is natural. The probabilities carry no unit.
4. *What is fixed and what varies?* The alphabet (the list of labels) is fixed. The vector `p` varies.
5. *What is the smallest example?* A certain outcome, `p = (1)`. Its surprise is 0 and it happens with probability 1. The average is 0. Entropy zero means "no uncertainty".
6. *What is the next example?* A fair coin. Both outcomes have surprise 1 bit. The average of 1 and 1 with weights 1/2 and 1/2 is 1 bit.
7. *What is it not saying?* It does not measure how spread out the labels are as numbers (labels have no numeric meaning here; relabelling changes nothing). It does not say what the outcome will be. And the entropy in bits is not automatically the length of a real code; the section above says so.

**By hand, every step.** Entropy of `p = (1/2, 1/4, 1/4)` in bits.

1. List the surprises. `−log₂(1/2) = 1`, `−log₂(1/4) = 2`, `−log₂(1/4) = 2` bits. (`1/4 = 2⁻²`.)
2. Multiply each surprise by its probability. `1/2 × 1 = 1/2`. `1/4 × 2 = 1/2`. `1/4 × 2 = 1/2`. (One product per outcome.)
3. Add the products. `1/2 + 1/2 + 1/2 = 3/2`. (Sum.)
4. Attach the unit: `H = 1.5` bits.
5. Convert to nats: `1.5 × ln 2 ≈ 1.5 × 0.693147 ≈ 1.039721` nats. (Worked in the bits-and-nats part above.)

Check by a different route: a guessing game. Ask "is it outcome 1?" Half the time the answer is yes and you used one question. The other half you ask one more question to separate outcomes 2 and 3 and you used two. Average number of questions: `1/2 × 1 + 1/2 × 2 = 1.5`. It equals the entropy.

Entropy of `p = (1/2, 1/4, 1/8, 1/8)` in bits.

1. Surprises: 1, 2, 3, 3 bits. (`1/8 = 2⁻³`.)
2. Products: `1/2 × 1 = 1/2 = 4/8`. `1/4 × 2 = 1/2 = 4/8`. `1/8 × 3 = 3/8`. `1/8 × 3 = 3/8`.
3. Sum: `4/8 + 4/8 + 3/8 + 3/8 = 14/8 = 7/4`.
4. `H = 1.75` bits, which is `1.75 × ln 2 ≈ 1.75 × 0.6931472 = 1.2130076 ≈ 1.213008` nats. (Seven places of `ln 2` are kept: `1.75 × 0.693147 = 1.21300725` would round to `1.213007`, one off in the last place.)

Entropy of a biased coin `p = (9/10, 1/10)`, where the logarithms are not whole numbers.

1. Surprise of the common outcome: `−log₂(9/10) = log₂(10/9) ≈ 0.152003` bits. (From a calculator or the snippet; `10/9 ≈ 1.111` is a little more than `2⁰ = 1`, so the surprise is a little more than 0.)
2. Surprise of the rare outcome: `−log₂(1/10) = log₂ 10 ≈ 3.321928` bits. (10 lies between `2³ = 8` and `2⁴ = 16`, so the value lies between 3 and 4.)
3. Products: `0.9 × 0.152003 ≈ 0.136803`. `0.1 × 3.321928 ≈ 0.332193`.
4. Sum: `0.136803 + 0.332193 = 0.468996`. `H ≈ 0.469` bits.

Look at step 3: the rare outcome has a surprise more than twenty times larger, and it still contributes only about two and a half times as much to the average, because it happens one time in ten. Entropy is always this trade between "how surprising" and "how often".

The general pattern, in symbols: for each label `i` in the support, form `p_i × (−log p_i)`; add the results; name the unit.

**In Python, line by line.** Plain Python with exact fractions for the probabilities. The function prints every term, so you can compare each line with the hand steps above.

<!-- run:072-03 -->
```python
import math
from fractions import Fraction as F


def entropy_table(name, p):
    """Print every term of the entropy of p, in bits and in nats, and return the total in bits."""
    print(f"{name}: p = ({', '.join(str(x) for x in p)})")
    total_bits = 0.0
    total_nats = 0.0
    for i, x in enumerate(p, start=1):
        if x == 0:
            print(f"  outcome {i}: p = 0, skipped")
            continue
        surprise_bits = math.log2(1 / x)
        surprise_nats = math.log(1 / x)
        term_bits = float(x) * surprise_bits
        term_nats = float(x) * surprise_nats
        total_bits = total_bits + term_bits
        total_nats = total_nats + term_nats
        print(f"  outcome {i}: p = {str(x):>4}  surprise = {surprise_bits:.6f} bits  "
              f"p * surprise = {term_bits:.6f} bits = {term_nats:.6f} nats")
    print(f"  entropy = {total_bits:.6f} bits = {total_nats:.6f} nats"
          f"   check: bits * ln 2 = {total_bits * math.log(2):.6f}")
    return total_bits


entropy_table("fair coin", [F(1, 2), F(1, 2)])
entropy_table("biased coin", [F(9, 10), F(1, 10)])
entropy_table("three outcomes", [F(1, 2), F(1, 4), F(1, 4)])
entropy_table("four outcomes", [F(1, 2), F(1, 4), F(1, 8), F(1, 8)])
entropy_table("fair die", [F(1, 6)] * 6)
entropy_table("certain outcome", [F(1), F(0), F(0)])
```
<!-- out:072-03 -->
```text
fair coin: p = (1/2, 1/2)
  outcome 1: p =  1/2  surprise = 1.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  outcome 2: p =  1/2  surprise = 1.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  entropy = 1.000000 bits = 0.693147 nats   check: bits * ln 2 = 0.693147
biased coin: p = (9/10, 1/10)
  outcome 1: p = 9/10  surprise = 0.152003 bits  p * surprise = 0.136803 bits = 0.094824 nats
  outcome 2: p = 1/10  surprise = 3.321928 bits  p * surprise = 0.332193 bits = 0.230259 nats
  entropy = 0.468996 bits = 0.325083 nats   check: bits * ln 2 = 0.325083
three outcomes: p = (1/2, 1/4, 1/4)
  outcome 1: p =  1/2  surprise = 1.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  outcome 2: p =  1/4  surprise = 2.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  outcome 3: p =  1/4  surprise = 2.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  entropy = 1.500000 bits = 1.039721 nats   check: bits * ln 2 = 1.039721
four outcomes: p = (1/2, 1/4, 1/8, 1/8)
  outcome 1: p =  1/2  surprise = 1.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  outcome 2: p =  1/4  surprise = 2.000000 bits  p * surprise = 0.500000 bits = 0.346574 nats
  outcome 3: p =  1/8  surprise = 3.000000 bits  p * surprise = 0.375000 bits = 0.259930 nats
  outcome 4: p =  1/8  surprise = 3.000000 bits  p * surprise = 0.375000 bits = 0.259930 nats
  entropy = 1.750000 bits = 1.213008 nats   check: bits * ln 2 = 1.213008
fair die: p = (1/6, 1/6, 1/6, 1/6, 1/6, 1/6)
  outcome 1: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  outcome 2: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  outcome 3: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  outcome 4: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  outcome 5: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  outcome 6: p =  1/6  surprise = 2.584963 bits  p * surprise = 0.430827 bits = 0.298627 nats
  entropy = 2.584963 bits = 1.791759 nats   check: bits * ln 2 = 1.791759
certain outcome: p = (1, 0, 0)
  outcome 1: p =    1  surprise = 0.000000 bits  p * surprise = 0.000000 bits = 0.000000 nats
  outcome 2: p = 0, skipped
  outcome 3: p = 0, skipped
  entropy = 0.000000 bits = 0.000000 nats   check: bits * ln 2 = 0.000000
```

Line by line:

- `from fractions import Fraction as F` makes `F(1, 4)` a short spelling of the exact fraction one quarter.
- `def entropy_table(name, p):` defines a function of a label for the printout and a list of probabilities. The text in triple quotes directly under it is a **docstring**: a description, not an instruction.
- `total_bits = 0.0` and `total_nats = 0.0` are two running totals, both starting at zero.
- `for i, x in enumerate(p, start=1):` walks through the list. `enumerate` pairs each entry with its position, counting from 1 here, so `i` is the outcome number and `x` is its probability.
- `if x == 0:` asks whether this outcome has probability zero. If it does, the function prints "skipped" and `continue` jumps to the next outcome. No logarithm is taken. This is the support rule `i ∈ S` written as code.
- `surprise_bits = math.log2(1 / x)` is the surprise in bits; `surprise_nats = math.log(1 / x)` is the same surprise in nats.
- `term_bits = float(x) * surprise_bits` is "probability times surprise". `float(x)` converts the exact fraction to a decimal-point number so it can be multiplied by the logarithm.
- `total_bits = total_bits + term_bits` adds the term to the running total. Say: "total bits gets total bits plus term bits".
- The last `print` shows the entropy in both units and checks the conversion: bits times `ln 2` must equal the nats total.
- The six calls at the bottom run the function on six distributions.

Read the output. The three hand calculations appear exactly: 1.5 bits, 1.75 bits and 0.468996 bits. The fair coin gives 1 bit. The fair die gives `log₂ 6 ≈ 2.584963` bits: every outcome has the same surprise, so the average equals that surprise. The certain outcome gives 0 and skips two labels. On every block the check value equals the nats value.

#### Idea 2: cross-entropy is the average surprise when you believe `q` and the world is `p`

**Say it aloud.** Read `H(p,q) = −Σ_(i∈S) p_i ln q_i` as "H of p comma q equals minus the sum, over i in S, of p i times the natural log of q i". By meaning: "the world produces outcomes with probabilities p; you measure your surprise with your belief q; the cross-entropy is the surprise you experience on average". Say which letter does which job: "p outside the log gives the weights; q inside the log gives the surprise". Do not say "the cross-entropy between p and q" as if the order did not matter: `H(p,q)` and `H(q,p)` can differ, so always specify the argument order. Do not say "the entropy of q": that is `H(q)`, which uses `q` in both places.

**How to think about it.** A story with numbers. Tomorrow's weather is sun with probability 1/2, cloud with 1/4, rain with 1/4. That is the world, `p`. You believe sun 1/4, cloud 1/4, rain 1/2. That is your belief, `q`. Each day one outcome happens, and your surprise that day is computed from *your* number for it: on a sunny day you are surprised by `−log₂(1/4) = 2` bits, because you thought sun was unlikely. But how many days are sunny is decided by the *world*: half of them. So over many days your average surprise is "the world's frequency times your surprise", summed. Then ask the usual questions.

1. *What kind of object?* A function of two probability vectors on the same labels. The output is a nonnegative number or `+∞`.
2. *What is fixed and what varies?* In training a model, `p` (the data) is fixed and `q` (the model) varies.
3. *What would break it?* An outcome that happens (`p_i > 0`) and that you declared impossible (`q_i = 0`). Your surprise that day is unbounded, and such days do occur, so the average is `+∞`.
4. *What is it not saying?* It is not symmetric, and it is not a distance between `p` and `q`: `H(p,p)` is `H(p)`, not zero.

**By hand, every step.** Cross-entropy of the weather example, in bits. World `p = (1/2, 1/4, 1/4)`, belief `q = (1/4, 1/4, 1/2)`.

1. Surprises under the belief: sun `−log₂(1/4) = 2`, cloud `−log₂(1/4) = 2`, rain `−log₂(1/2) = 1` bits. (Use `q`, the number inside the log.)
2. Weight each by the world's probability: sun `1/2 × 2 = 1`, cloud `1/4 × 2 = 1/2`, rain `1/4 × 1 = 1/4`. (Use `p`, the number outside the log.)
3. Add: `1 + 1/2 + 1/4 = 7/4`.
4. `H(p,q) = 1.75` bits.
5. Compare with the entropy of the world from Idea 1: `H(p) = 1.5` bits. The wrong belief costs `1.75 − 1.5 = 0.25` extra bits per day.

Check by a different route: use the correct belief, `q = p`. Then step 1 gives surprises 1, 2, 2 and step 2 gives 1/2, 1/2, 1/2, which sum to 1.5. So `H(p,p) = H(p)`: predicting with the truth costs exactly the entropy, and no less.

For this particular weather pair, the reverse cross-entropy happens to agree: `H₂(q,p) = (1/4) × 1 + (1/4) × 2 + (1/2) × 2 = 7/4 = H₂(p,q)`. Also `H₂(q) = H₂(p) = 3/2`, so both KL directions equal `1/4` bit. "Not symmetric" means equality is not guaranteed; it does not mean equality is forbidden.

#### Idea 3: KL divergence is the extra cost of the wrong belief

**Say it aloud.** Read `D_KL(p∥q) = Σ_(i∈S) p_i ln(p_i/q_i)` as "the K L divergence of p from q equals the sum, over i in S, of p i times the natural log of p i over q i". Some people say "K L of p given q"; avoid that, because "given" already means conditioning in probability. By meaning: "the extra average surprise you pay for predicting with q when the world follows p". The two vertical bars are a separator between the two arguments. They are not an absolute value, not a norm and not "parallel". Do not say "the distance between p and q": the next section shows that swapping the arguments can change the value.

**How to think about it.** Ask: for one outcome, how much more surprised am I using `q` than I would be using `p`? The answer is "surprise under q minus surprise under p":

```text
(−log q_i) − (−log p_i) = log p_i − log q_i = log(p_i / q_i).
```

Then average that extra surprise with the world's weights `p_i`. That average is the KL divergence. So the formula with the ratio is not a new idea; it is "cross-entropy minus entropy", done one outcome at a time. Further questions:

1. *Can the extra surprise of one outcome be negative?* Yes. If your belief gives an outcome *more* probability than the world does, you are less surprised by it than the truth warrants, and its term is negative. In the weather example you believe rain has probability 1/2 and the world gives it 1/4.
2. *Can the total be negative?* No. That is Gibbs' inequality, proved in the next section. The negative terms are always outweighed.
3. *When is the total zero?* Only when `q = p`.
4. *What is fixed?* The direction. The first argument supplies the weights. The second supplies the prediction.

**By hand, every step.** KL divergence of the weather example, term by term, in bits.

1. Sun: `p/q = (1/2)/(1/4) = 2`. `log₂ 2 = 1`. Weighted: `1/2 × 1 = +1/2`. (Dividing by 1/4 is multiplying by 4.)
2. Cloud: `p/q = (1/4)/(1/4) = 1`. `log₂ 1 = 0`. Weighted: `1/4 × 0 = 0`. (Belief and world agree on cloud, so cloud costs nothing extra.)
3. Rain: `p/q = (1/4)/(1/2) = 1/2`. `log₂(1/2) = −1`. Weighted: `1/4 × (−1) = −1/4`. (A negative term.)
4. Add: `1/2 + 0 − 1/4 = 1/4`.
5. `D(p∥q) = 0.25` bits `≈ 0.25 × 0.693147 ≈ 0.173287` nats.

Check by a different route: cross-entropy minus entropy, from Ideas 1 and 2. `1.75 − 1.5 = 0.25` bits. The two routes agree. The section "Cross-entropy decomposes into entropy and divergence" below proves that they always agree.

**In Python, line by line.** Plain Python. One loop computes all three quantities for the weather example and prints the extra surprise of each outcome.

<!-- run:072-04 -->
```python
import math
from fractions import Fraction as F

names = ["sun", "cloud", "rain"]
p = [F(1, 2), F(1, 4), F(1, 4)]     # the world: how often each outcome happens
q = [F(1, 4), F(1, 4), F(1, 2)]     # the belief: the probabilities used to predict

entropy = 0.0
cross_entropy = 0.0
kl = 0.0
print("outcome   p    q    surprise if you use p   surprise if you use q   extra   p * extra")
for name, p_i, q_i in zip(names, p, q):
    surprise_p = -math.log2(p_i)
    surprise_q = -math.log2(q_i)
    extra = surprise_q - surprise_p
    entropy = entropy + float(p_i) * surprise_p
    cross_entropy = cross_entropy + float(p_i) * surprise_q
    kl = kl + float(p_i) * extra
    print(f"{name:7s} {str(p_i):>4} {str(q_i):>4} {surprise_p:16.2f} bits {surprise_q:18.2f} bits "
          f"{extra:7.2f} {float(p_i) * extra:10.3f}")

print(f"entropy H(p)          = {entropy:.4f} bits = {entropy * math.log(2):.6f} nats")
print(f"cross-entropy H(p, q) = {cross_entropy:.4f} bits = {cross_entropy * math.log(2):.6f} nats")
print(f"KL D(p || q)          = {kl:.4f} bits = {kl * math.log(2):.6f} nats")
print(f"cross-entropy - entropy = {cross_entropy - entropy:.4f} bits")

uniform = [F(1, 3)] * 3
ce_uniform = sum(float(p_i) * -math.log2(q_i) for p_i, q_i in zip(p, uniform))
print(f"with the uniform belief: H(p, u) = {ce_uniform:.6f} bits, KL = {ce_uniform - entropy:.6f} bits")
ce_self = sum(float(p_i) * -math.log2(q_i) for p_i, q_i in zip(p, p))
print(f"with the correct belief: H(p, p) = {ce_self:.6f} bits, KL = {ce_self - entropy:.6f} bits")
```
<!-- out:072-04 -->
```text
outcome   p    q    surprise if you use p   surprise if you use q   extra   p * extra
sun      1/2  1/4             1.00 bits               2.00 bits    1.00      0.500
cloud    1/4  1/4             2.00 bits               2.00 bits    0.00      0.000
rain     1/4  1/2             2.00 bits               1.00 bits   -1.00     -0.250
entropy H(p)          = 1.5000 bits = 1.039721 nats
cross-entropy H(p, q) = 1.7500 bits = 1.213008 nats
KL D(p || q)          = 0.2500 bits = 0.173287 nats
cross-entropy - entropy = 0.2500 bits
with the uniform belief: H(p, u) = 1.584963 bits, KL = 0.084963 bits
with the correct belief: H(p, p) = 1.500000 bits, KL = 0.000000 bits
```

Line by line:

- `p = [...]` and `q = [...]` are the two lists. The comments (text after `#`) record which is the world and which is the belief. Python ignores comments; they are for the reader.
- `entropy = 0.0`, `cross_entropy = 0.0`, `kl = 0.0` start three running totals.
- `for name, p_i, q_i in zip(names, p, q):` walks through three lists at once. `zip` pairs the first entries, then the second entries, and so on. On the first pass `name` is `"sun"`, `p_i` is `1/2` and `q_i` is `1/4`.
- `surprise_p = -math.log2(p_i)` is the surprise you would have with the correct belief. `surprise_q = -math.log2(q_i)` is the surprise with your belief.
- `extra = surprise_q - surprise_p` is the extra surprise for this outcome: `log₂(p_i/q_i)`.
- The three `+` lines add `p_i × surprise_p` to the entropy, `p_i × surprise_q` to the cross-entropy, and `p_i × extra` to the KL divergence. All three use the weight `p_i`.
- After the loop, four lines print the totals in bits and nats and the difference.
- `uniform = [F(1, 3)] * 3` builds the list `[1/3, 1/3, 1/3]`: multiplying a list by 3 repeats it.
- `sum(... for p_i, q_i in zip(p, uniform))` is a **generator expression** inside `sum`: it computes one product per pair and adds them, the loop above written in one line.

Read the output. The `extra` column is `+1`, `0`, `−1` bits, and the weighted column is `+0.500`, `0.000`, `−0.250`, exactly the hand steps. The totals are 1.5, 1.75 and 0.25 bits. With the uniform belief, the cross-entropy is `log₂ 3 ≈ 1.584963` bits and the extra cost is 0.084963 bits; this matches the hand calculation in bits in the cross-entropy decomposition section below ("Hand calculation in bits"). With the correct belief the extra cost is 0.

#### Idea 4: the rules for zeros, one case at a time

**Say it aloud.** Read `supp(p) ⊆ supp(q)` as "the support of p is a subset of the support of q". By meaning: "every outcome that can happen is given some probability by the prediction". Read `+∞` as "positive infinity", and say "the cross-entropy is infinite", not "the cross-entropy is very large".

**How to think about it.** For one label, there are four cases. Ask two questions about it: can it happen (`p_i > 0`)? Did the prediction allow it (`q_i > 0`)?

| Case | Can it happen? | Did `q` allow it? | Entropy term | Cross-entropy term | KL term | Why |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | yes | yes | `−p_i ln p_i` | `−p_i ln q_i` | `p_i ln(p_i/q_i)` | Ordinary arithmetic; every logarithm has a positive argument. |
| 2 | yes | no | `−p_i ln p_i` | `+∞` | `+∞` | An outcome that occurs was called impossible. One such label makes the whole sum infinite. |
| 3 | no | yes | 0 | 0 | 0 | The outcome never occurs, so it has weight zero in every average. Its effect is indirect: the mass `q` spends on it is missing elsewhere. |
| 4 | no | no | 0 | 0 | 0 | The outcome never occurs. Nothing is evaluated; in particular not `ln(0/0)`. |

The order of the questions matters in code: test `p_i > 0` first. If the answer is no, stop; never look at `q_i`. If the answer is yes, test `q_i > 0` before taking any logarithm.

**In Python, line by line.** The same three quantities with NumPy. NumPy (imported as `np`) is the array library: it applies an operation to every entry of an array at once, which replaces the explicit loops above. The four cases become one **mask**, an array of `True` and `False` values that selects entries.

<!-- run:072-05 -->
```python
import math

import numpy as np


def entropy(p):
    """H(p) in nats. Outcomes with p = 0 are left out of the sum."""
    p = np.asarray(p, dtype=float)
    keep = p > 0
    return float(-(p[keep] * np.log(p[keep])).sum())


def cross_entropy(p, q):
    """H(p, q) in nats; +inf when q is zero somewhere that p is positive."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    keep = p > 0
    if np.any(q[keep] == 0):
        return math.inf
    return float(-(p[keep] * np.log(q[keep])).sum())


def kl(p, q):
    """D(p || q) in nats; +inf when q is zero somewhere that p is positive."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    keep = p > 0
    if np.any(q[keep] == 0):
        return math.inf
    return float((p[keep] * (np.log(p[keep]) - np.log(q[keep]))).sum())


p = np.array([0.5, 0.25, 0.25])
q = np.array([0.25, 0.25, 0.5])
keep = p > 0
print("keep mask:", keep)
print("p * ln p, term by term:", np.round(p[keep] * np.log(p[keep]), 6))
print("nats:", round(entropy(p), 6), round(cross_entropy(p, q), 6), round(kl(p, q), 6))
print("bits:", round(entropy(p) / math.log(2), 6), round(cross_entropy(p, q) / math.log(2), 6),
      round(kl(p, q) / math.log(2), 6))
print("zero in p only:", round(kl([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]), 6))
print("zero in q where p is positive:", kl([0.5, 0.5, 0.0], [1.0, 0.0, 0.0]))
print("zero in both:", kl([1.0, 0.0], [1.0, 0.0]))
```
<!-- out:072-05 -->
```text
keep mask: [ True  True  True]
p * ln p, term by term: [-0.346574 -0.346574 -0.346574]
nats: 1.039721 1.213008 0.173287
bits: 1.5 1.75 0.25
zero in p only: 0.693147
zero in q where p is positive: inf
zero in both: 0.0
```

Line by line:

- `p = np.asarray(p, dtype=float)` turns the input (a list or an array) into a NumPy array of floats. A **float** is the computer's decimal-point number type.
- `keep = p > 0` compares every entry with zero at once. The result is an array of booleans, one per label: `True` where the outcome can happen. This is the support `S`.
- `p[keep]` selects only the entries where the mask is `True`. This is **boolean indexing**. `np.log(p[keep])` takes the natural logarithm of each selected entry.
- `(p[keep] * np.log(p[keep])).sum()` multiplies entry by entry and adds the products. The leading `-` makes it the entropy. `float(...)` turns NumPy's number into a plain Python float.
- In `cross_entropy`, `if np.any(q[keep] == 0): return math.inf` is case 2 of the table: if any label that can happen has `q = 0`, return infinity before any logarithm is computed.
- In `kl`, `np.log(p[keep]) - np.log(q[keep])` is `ln(p_i/q_i)` computed as a difference of logarithms.
- The print lines show the mask, the three terms of `p ln p`, the three quantities in nats and in bits, and the three zero cases.

Read the output. The nats line is `1.039721 1.213008 0.173287` and the bits line is `1.5 1.75 0.25`: the plain-Python values of the previous snippet. "Zero in p only" gives `0.693147 = ln 2` (finite: case 3). "Zero in q where p is positive" gives `inf` (case 2). "Zero in both" gives `0.0` (case 4).

**Common mistake.** Two of them, both run below. The first is to compute `p * np.log(p)` on the whole array without a mask. For a zero entry NumPy computes `log(0) = -inf` and then `0 × (−inf)`, which is `nan` ("not a number"), and one `nan` makes the whole sum `nan`. NumPy also prints a warning; the snippet silences the warning with `np.errstate` so that only the values show. The second mistake is to swap the arguments. With `p = (1/2, 1/2, 0)` and `q = (1/4, 1/4, 1/2)`, `H(p,q)` is finite, and `H(q,p)` is infinite, because under `q` the third label happens and `p` calls it impossible.

<!-- run:072-06 -->
```python
import numpy as np

p = np.array([0.5, 0.5, 0.0])
q = np.array([0.25, 0.25, 0.5])

with np.errstate(divide="ignore", invalid="ignore"):
    terms = p * np.log(p)
    print("np.log(p)      :", np.log(p))
    print("p * np.log(p)  :", terms)
    print("naive entropy  :", -terms.sum())

keep = p > 0
print("masked entropy :", round(float(-(p[keep] * np.log(p[keep])).sum()), 6))

right_order = float(-(p[keep] * np.log(q[keep])).sum())
keep_q = q > 0
with np.errstate(divide="ignore"):
    wrong_order = float(-(q[keep_q] * np.log(p[keep_q])).sum())
print("H(p, q), weights p, log of q:", round(right_order, 6))
print("H(q, p), weights q, log of p:", wrong_order)
```
<!-- out:072-06 -->
```text
np.log(p)      : [-0.69314718 -0.69314718        -inf]
p * np.log(p)  : [-0.34657359 -0.34657359         nan]
naive entropy  : nan
masked entropy : 0.693147
H(p, q), weights p, log of q: 1.386294
H(q, p), weights q, log of p: inf
```

How to notice the first mistake: a loss that prints `nan`. How to notice the second: a loss that prints `inf` for inputs you believed were compatible, or, worse, a finite number that is the wrong direction's value and looks plausible. The repair for the first is the mask `p > 0`. The repair for the second is to say the roles aloud before calling the function: "weights from the data, logarithm of the model".

**Why a researcher cares.** In a language model, `p` at one position is the one-hot distribution of the token that occurred and `q` is the model's predicted distribution. A **one-hot** distribution puts probability 1 on one label, here the token that occurred, and 0 on every other label. Then `H(p,q)` has a single term, `−ln q(correct token)`, which is the training loss of that position; [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) states this, and [Math 4A section 4A.24](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md#4a24-cross-entropy-surprise-when-your-belief-is-wrong) builds cross-entropy from the same "world against belief" story. The direction matters in practice: the forward direction `D(data ∥ model)` is what maximum likelihood minimises (**maximum likelihood**: choosing the model that makes the observed data most probable, developed in the likelihood section below), and the reverse direction `D(model ∥ data)` appears in variational methods (methods that approximate a hard distribution by the closest member of a simpler family, with "closest" measured in that direction) and behaves differently (the investigation at the end of this lesson measures the difference). A paper that writes "the KL between the two distributions" without naming the direction has left out information you need to reproduce it.

## Gibbs inequality, including missing support mass

If q misses positive p support, D(p∥q)=+∞≥0. Otherwise apply the proved log inequality to x=q_i/p_i on S. Negating and weighting gives

```text
p_i ln(p_i/q_i) ≥ p_i−q_i.
```

Sum only over S:

```text
D(p∥q) ≥ Σ_(i∈S)(p_i−q_i)
        = 1−q(S) ≥ 0,
q(S)=Σ_(i∈S)q_i ≤ 1.
```

This is **Gibbs inequality**. To determine equality, each log inequality has a nonnegative gap weighted by a positive p_i. If D=0, both those gaps and the support-mass gap must be zero. Thus q_i/p_i=1 for every i∈S and q has no mass outside S. Consequently q=p on the whole alphabet. Conversely, q=p makes every supported ratio one and D=0. Hence

```text
D_KL(p∥q) ≥ 0,       equality exactly when p=q.
```

Do not merely renormalize q inside S and conclude equality. Let s=q(S)>0 and define r_i=q_i/s on S. If q is positive on S, algebra gives the sharper decomposition

```text
D(p∥q) = D(p∥r) − ln s ≥ −ln s.
```

Here r is a probability distribution on S, so its divergence is governed by the same proved theorem. Equality in this sharper bound means r=p, while zero total divergence also needs s=1. Allocating prediction mass to outcomes impossible under p reduces the available supported mass and costs −ln s even when the conditional proportions match perfectly.

KL is directed and generally asymmetric. It is not a metric: symmetry already fails. The name “divergence” does not license replacing it with a distance in arguments requiring metric properties.

### Step by step: Gibbs' inequality proved slowly, tested on random pairs, and the asymmetry of KL

The section above proves that KL divergence is never negative, and is zero only when the two distributions are equal. This is the central theorem of the lesson. This part restates it, proves it one step at a time on numbers and then in symbols, shows the same proof by a second route (Jensen's inequality), tests it on a hundred thousand random pairs, and then shows on a concrete pair that the two directions of KL differ.

#### Idea 1: the statement and the proof, one step at a time

**Say it aloud.** Read `D_KL(p∥q) ≥ 0, equality exactly when p = q` as "the K L divergence of p from q is greater than or equal to zero, with equality exactly when p equals q". By meaning: "a wrong belief never lowers your average surprise below what the truth gives, and any wrong belief raises it". Read `q(S) = Σ_(i∈S) q_i` as "q of S equals the sum of q i over i in S": the total probability that the prediction puts on outcomes that can occur. Do not say "each term of the KL sum is nonnegative": some terms are negative, and the theorem is about the total.

**How to think about it.** Ask these questions in order.

1. *What is to be shown?* An inequality for the whole sum, for every pair of probability vectors on the same labels, plus the exact condition for equality.
2. *What may be assumed?* That `p` and `q` are probability vectors (entries not negative, each sums to 1), and the log inequality `ln x ≤ x − 1` for `x > 0` with equality only at `x = 1`.
3. *Why is it not immediate?* Because individual terms `p_i ln(p_i/q_i)` can be negative. An argument that looks at one term at a time cannot work. Something must connect the terms, and the only thing that does is that both vectors sum to 1.
4. *What is the plan?* Replace each logarithm by something simpler that is always on the safe side (the line `x − 1`). The simpler terms can be added exactly, and their sum is `1 − q(S)`, which is not negative.
5. *Where can it break?* If `q_i = 0` for an outcome that occurs, there is no logarithm to bound. That case is handled first, separately: the divergence is `+∞` there, and `+∞ ≥ 0`.
6. *What is the smallest example?* Two outcomes, `p = (1/2, 1/2)` and `q = (1/4, 3/4)`. The terms are `1/2 × ln 2 ≈ +0.34657` and `1/2 × ln(2/3) ≈ −0.20273`. One is negative. The total is `0.34657 − 0.20273 = +0.14384`, about `+0.1438`. (Five places are kept: rounded to four places first, the terms `0.3466 − 0.2027` would give `0.1439`, one off in the last place.)

**By hand, every step.** First on numbers: `p = (1/2, 1/4, 1/4)` and `q = (1/4, 1/4, 1/2)`, the weather example. Natural logarithms throughout, so the unit is nats.

1. Every `q_i` is positive, so every logarithm below exists. The support of `p` is all three labels. (Check of the hypothesis.)
2. For each label form the ratio `x_i = q_i / p_i`: `x₁ = (1/4)/(1/2) = 1/2`, `x₂ = (1/4)/(1/4) = 1`, `x₃ = (1/2)/(1/4) = 2`. (Division by `p_i` is allowed because `p_i > 0`.)
3. Apply the log inequality to each ratio: `ln(1/2) ≈ −0.693147 ≤ 1/2 − 1 = −0.5`. `ln 1 = 0 ≤ 1 − 1 = 0`. `ln 2 ≈ 0.693147 ≤ 2 − 1 = 1`. All three hold. The middle one holds with equality, because `x₂ = 1`.
4. Multiply each inequality by `−1`, which reverses it: `−ln(1/2) ≈ 0.693147 ≥ 0.5`. `0 ≥ 0`. `−ln 2 ≈ −0.693147 ≥ −1`. (Multiplying an inequality by a negative number flips its direction.)
5. Rewrite the left sides: `−ln(q_i/p_i) = ln(p_i/q_i)`. (The log of a reciprocal is the negative of the log.) So `ln(p₁/q₁) ≥ 0.5`, `ln(p₂/q₂) ≥ 0`, `ln(p₃/q₃) ≥ −1`.
6. Multiply each by its `p_i`, which is positive and so keeps the direction: `1/2 × 0.693147 ≈ 0.346574 ≥ 1/2 × 0.5 = 0.25`. `1/4 × 0 = 0 ≥ 0`. `1/4 × (−0.693147) ≈ −0.173287 ≥ 1/4 × (−1) = −0.25`.
7. Notice what the right sides are: `0.25 = 1/2 − 1/4 = p₁ − q₁`, `0 = p₂ − q₂`, `−0.25 = 1/4 − 1/2 = p₃ − q₃`. In general `p_i × (1 − q_i/p_i) = p_i − q_i`. (Distributive law; `p_i` cancels.)
8. Add the three inequalities: left side `0.346574 + 0 − 0.173287 = 0.173287`, which approximates `D(p∥q)`. Right side `0.25 + 0 − 0.25 = 0`. So `D(p∥q) ≈ 0.173287 ≥ 0`. (Inequalities in the same direction can be added.)

Check by a different route: the value 0.173287 nats is `0.25 × 0.693147`, the 0.25 bits found in the previous part.

Now in symbols, for any pair. Let `S` be the support of `p`.

1. *Case A: some label in `S` has `q_i = 0`.* By definition `D(p∥q) = +∞`, and `+∞ ≥ 0`. Done. (This is where the definition of the infinite branch is used.)
2. *Case B: `q_i > 0` for every `i` in `S`.* For each such `i`, the ratio `x_i = q_i/p_i` is a positive real number. (`p_i > 0` because `i ∈ S`; `q_i > 0` by the case.)
3. `ln(q_i/p_i) ≤ q_i/p_i − 1`. (The log inequality at `x = x_i`. This is the only place it is used.)
4. `ln(p_i/q_i) ≥ 1 − q_i/p_i`. (Multiply by `−1` and use `−ln(q_i/p_i) = ln(p_i/q_i)`.)
5. `p_i ln(p_i/q_i) ≥ p_i − q_i`. (Multiply by `p_i > 0` and distribute.)
6. `Σ_(i∈S) p_i ln(p_i/q_i) ≥ Σ_(i∈S) p_i − Σ_(i∈S) q_i`. (Add step 5 over all `i` in `S`.)
7. The left side is `D(p∥q)`. On the right, `Σ_(i∈S) p_i = 1`, because `p` sums to 1 and has no mass outside its support. And `Σ_(i∈S) q_i = q(S)`. So `D(p∥q) ≥ 1 − q(S)`. (This is where "p is a probability vector" is used.)
8. `q(S) ≤ 1`, because `q` has nonnegative entries that sum to 1 over the whole alphabet, and `S` is part of the alphabet. So `1 − q(S) ≥ 0`, and `D(p∥q) ≥ 0`. (This is where "q is a probability vector" is used. It is an inequality and not an equality because `q` may put some mass outside `S`.)

The equality case. Suppose `D(p∥q) = 0`.

1. Then both inequalities in the chain `D ≥ 1 − q(S) ≥ 0` hold with equality. (A chain that starts and ends at 0 has no room.)
2. `1 − q(S) = 0` gives `q(S) = 1`: `q` has no mass outside `S`. So `q_i = 0 = p_i` for every label outside `S`.
3. `D = 1 − q(S)` means the sum in step 6 holds with equality. Each term in step 5 has a gap `p_i ln(p_i/q_i) − (p_i − q_i)` that is zero or positive. A sum of nonnegative gaps is zero only if every gap is zero. (If one gap were positive, the sum would be positive.)
4. A zero gap in step 5, with `p_i > 0`, means equality in step 3, the log inequality. Equality there happens only at `x_i = 1`, so `q_i = p_i` for every `i` in `S`. (This is where "equality only at x = 1" is used.)
5. Steps 2 and 4 together: `q = p` on the whole alphabet. Conversely, if `q = p` then every ratio is 1, every logarithm is 0, and `D = 0`.

**Picture.** The figure drawn for the log inequality in the earlier part is the picture of this proof: every label contributes one point on the horizontal axis, at `x = q_i/p_i`, and step 3 replaces the height of the curve there by the height of the dashed line. In the weather example the three points are `x = 1/2`, `1` and `2`. Only the point at `x = 1` has no gap.

#### Idea 2: mass wasted outside the support costs `−ln q(S)`

**Say it aloud.** Read `D(p∥q) = D(p∥r) − ln s` as "the divergence of p from q equals the divergence of p from r, minus the natural log of s", where `s = q(S)` and `r` is `q` rescaled to sum to 1 inside the support. By meaning: "the cost splits into two parts: getting the proportions wrong inside the support, and wasting probability on outcomes that never happen".

**How to think about it.** A prediction can be wrong in two separate ways. It can have the wrong shape on the outcomes that occur. Or it can have the right shape there and still put some of its probability on outcomes that never occur. Ask: if I remove the second error by rescaling, what is left? The decomposition answers that. `−ln s` is positive whenever `s < 1`, so matching proportions is not enough for zero divergence.

**By hand, every step.** `p = (1/2, 1/2, 0)` and `q = (1/4, 1/4, 1/2)`.

1. Support: `S = {1, 2}`, the labels with `p_i > 0`.
2. Mass of `q` on the support: `s = 1/4 + 1/4 = 1/2`.
3. Rescale `q` inside the support: `r₁ = (1/4)/(1/2) = 1/2`, `r₂ = (1/4)/(1/2) = 1/2`. So `r = (1/2, 1/2) = p` on `S`.
4. `D(p∥r) = 1/2 × ln 1 + 1/2 × ln 1 = 0`. (The proportions match.)
5. `−ln s = −ln(1/2) = ln 2 ≈ 0.693147`.
6. So `D(p∥q) ≈ 0 + 0.693147 = 0.693147` nats.
7. Directly: `D(p∥q) = 1/2 × ln((1/2)/(1/4)) + 1/2 × ln((1/2)/(1/4)) = 1/2 ln 2 + 1/2 ln 2 = ln 2`. The third label is skipped because `p₃ = 0`. The two routes agree.
8. The bound from Gibbs' proof: `1 − q(S) = 1/2`. Indeed `0.693147 ≥ 0.5`.

Why the general formula holds: for `i` in `S`, `q_i = s × r_i`, so `ln(p_i/q_i) = ln(p_i/r_i) − ln s`. Multiply by `p_i` and add over `S`; the weights `p_i` sum to 1, so the `−ln s` comes out once.

**In Python, line by line.** Plain Python with exact fractions. The first table is the eight numbered steps above, one row per label. The second block is the wasted-mass example.

<!-- run:072-07 -->
```python
import math
from fractions import Fraction as F

p = [F(1, 2), F(1, 4), F(1, 4)]
q = [F(1, 4), F(1, 4), F(1, 2)]

print("  i    p     q    x = q/p     ln x     x - 1   p*ln(p/q)   p - q")
total_left = 0.0
total_right = F(0)
for i, (p_i, q_i) in enumerate(zip(p, q), start=1):
    x = q_i / p_i
    left = float(p_i) * math.log(p_i / q_i)
    right = p_i - q_i
    total_left = total_left + left
    total_right = total_right + right
    print(f"  {i}  {str(p_i):>4}  {str(q_i):>4}  {str(x):>6}  {math.log(x):9.6f}  {float(x - 1):6.2f}  "
          f"{left:9.6f}  {float(right):6.2f}   ln x <= x - 1: {math.log(x) <= x - 1}   "
          f"p*ln(p/q) >= p - q: {left >= right}")
print(f"sum of p*ln(p/q) = D(p || q) = {total_left:.6f} nats; sum of (p - q) = {total_right}")

print()
p = [F(1, 2), F(1, 2), F(0)]
q = [F(1, 4), F(1, 4), F(1, 2)]
support = [i for i, p_i in enumerate(p) if p_i > 0]
q_on_support = sum(q[i] for i in support)
d = sum(float(p[i]) * math.log(p[i] / q[i]) for i in support)
print("support of p (0-based positions):", support, " q(S) =", q_on_support)
print(f"D(p || q) = {d:.6f} nats; lower bound 1 - q(S) = {1 - q_on_support} = {float(1 - q_on_support):.6f}")
r = [q[i] / q_on_support for i in support]
d_r = sum(float(p[i]) * math.log(p[i] / r[k]) for k, i in enumerate(support))
print("q rescaled inside the support: r =", ", ".join(str(x) for x in r))
print(f"D(p || r) = {d_r:.6f}; -ln q(S) = {-math.log(q_on_support):.6f}; "
      f"D(p || r) - ln q(S) = {d_r - math.log(q_on_support):.6f}")
```
<!-- out:072-07 -->
```text
  i    p     q    x = q/p     ln x     x - 1   p*ln(p/q)   p - q
  1   1/2   1/4     1/2  -0.693147   -0.50   0.346574    0.25   ln x <= x - 1: True   p*ln(p/q) >= p - q: True
  2   1/4   1/4       1   0.000000    0.00   0.000000    0.00   ln x <= x - 1: True   p*ln(p/q) >= p - q: True
  3   1/4   1/2       2   0.693147    1.00  -0.173287   -0.25   ln x <= x - 1: True   p*ln(p/q) >= p - q: True
sum of p*ln(p/q) = D(p || q) = 0.173287 nats; sum of (p - q) = 0

support of p (0-based positions): [0, 1]  q(S) = 1/2
D(p || q) = 0.693147 nats; lower bound 1 - q(S) = 1/2 = 0.500000
q rescaled inside the support: r = 1/2, 1/2
D(p || r) = 0.000000; -ln q(S) = 0.693147; D(p || r) - ln q(S) = 0.693147
```

Line by line:

- `x = q_i / p_i` is the ratio of step 2, an exact fraction.
- `left = float(p_i) * math.log(p_i / q_i)` is the true KL term. `right = p_i - q_i` is the simpler term that replaces it.
- The two comparisons at the end of the `print` line, `math.log(x) <= x - 1` and `left >= right`, are steps 3 and 6. Each prints `True` or `False`.
- `total_left` accumulates the KL divergence; `total_right` accumulates `Σ (p_i − q_i)` exactly.
- `support = [i for i, p_i in enumerate(p) if p_i > 0]` is a **list comprehension**: it builds the list of positions where `p_i > 0`. Python counts positions from 0, so labels 1 and 2 appear as positions 0 and 1.
- `q_on_support = sum(q[i] for i in support)` is `q(S)`.
- `r = [q[i] / q_on_support for i in support]` rescales `q` inside the support.
- The last line prints `D(p∥r)`, `−ln q(S)` and their combination.

Read the output. In the table, both comparisons print `True` on every row, the third KL term is negative (`−0.173287`), and the totals are `0.173287` against `0`. In the second block `q(S) = 1/2`, the divergence is `0.693147`, the lower bound is `0.5`, `r` equals `p`, and the decomposition gives `0.693147` again.

#### Idea 3: the same theorem by Jensen's inequality

The section above says its proof avoids "an unproved Jensen inequality". Many textbooks prove Gibbs' inequality with Jensen's inequality, so you need to recognise that route. Here it is, with the one fact it needs proved in place.

**Say it aloud.** **Jensen's inequality for the logarithm** says: for positive numbers `x_i` and weights `p_i > 0` that sum to 1, `Σ p_i ln x_i ≤ ln(Σ p_i x_i)`. Read it as "the weighted average of the logs is less than or equal to the log of the weighted average". By meaning: "taking the logarithm after averaging gives at least as much as averaging the logarithms". The reason is the shape of the curve: `ln` is **concave**, which means the curve lies on or below each of its tangent lines (lesson 048 treats convex functions; a concave function is the negative of a convex one).

**How to think about it.** Ask where the average `m = Σ p_i x_i` sits, and draw the tangent line to `ln` at that point. Every point of the curve is on or below that line. Averaging points on a line stays on the line. So the average of the curve's heights cannot exceed the line's height at the average position, which is `ln m`.

**By hand, every step.** First the inequality, from the log inequality already proved.

1. Let `m = Σ p_i x_i`, the weighted average. It is positive because every `x_i` and `p_i` is.
2. For each `i`, apply `ln u ≤ u − 1` to `u = x_i/m`: `ln(x_i/m) ≤ x_i/m − 1`. (`u > 0`.)
3. `ln(x_i/m) = ln x_i − ln m`, so `ln x_i ≤ ln m + x_i/m − 1`. (Log of a quotient; add `ln m` to both sides.) The right side is the tangent line to `ln` at `m`.
4. Multiply by `p_i > 0` and add over `i`: `Σ p_i ln x_i ≤ ln m × Σ p_i + (Σ p_i x_i)/m − Σ p_i`.
5. `Σ p_i = 1` and `Σ p_i x_i = m`, so the right side is `ln m + m/m − 1 = ln m`. So `Σ p_i ln x_i ≤ ln m`. That is Jensen's inequality for the logarithm.

Now Gibbs' inequality from it, in case B (every `q_i > 0` on `S`).

1. `−D(p∥q) = Σ_(i∈S) p_i ln(q_i/p_i)`. (Pull the minus sign inside: `−ln(p_i/q_i) = ln(q_i/p_i)`.)
2. Apply Jensen with `x_i = q_i/p_i`: `Σ_(i∈S) p_i ln(q_i/p_i) ≤ ln(Σ_(i∈S) p_i × q_i/p_i)`. (This is the one place Jensen is used. The weights `p_i` over `S` are positive and sum to 1.)
3. Inside the logarithm `p_i` cancels: `Σ_(i∈S) q_i = q(S)`. So `−D(p∥q) ≤ ln q(S)`.
4. `q(S) ≤ 1`, so `ln q(S) ≤ 0`. So `−D(p∥q) ≤ 0`, which is `D(p∥q) ≥ 0`.

Step 3 gives slightly more than the first proof: `D(p∥q) ≥ −ln q(S)`. That is the sharper bound in the section above. It is at least as strong as `1 − q(S)`, because `−ln s ≥ 1 − s` is the log inequality again. With the weather numbers: the weighted average of the logs is `1/2 × (−0.693147) + 0 + 1/4 × 0.693147 ≈ −0.173287`, and the log of the weighted average is `ln(1/2 × 1/2 + 1/4 × 1 + 1/4 × 2) = ln(1/4 + 1/4 + 1/2) = ln 1 = 0`. Indeed `−0.173287 ≤ 0`.

#### Idea 4: test the theorem on thousands of random pairs

**How to think about it.** A proof settles the theorem. A test does a different job: it checks that *you* have understood the statement and written the formula correctly, and it tries to find a counterexample to your understanding. Decide before running what would count as a failure: a single pair with a negative total. Also predict two things. How many of the random pairs will have at least one negative *term*? And how close to zero will the smallest total be?

**In Python, line by line.** The first half is plain Python with the standard library's `random` module and a fixed seed, so the run is repeatable. The second half does the same with NumPy on a hundred thousand pairs at once.

<!-- run:072-08 -->
```python
import math
import random

import numpy as np


def kl_terms(p, q):
    return [p_i * math.log(p_i / q_i) for p_i, q_i in zip(p, q) if p_i > 0]


def positive_weight(rng):
    weight = rng.random()
    while weight == 0.0:
        weight = rng.random()
    return weight


def random_law(rng, k):
    weights = [positive_weight(rng) for _ in range(k)]
    total = sum(weights)
    return [w / total for w in weights]


rng = random.Random(72)
smallest = math.inf
negative_totals = 0
pairs_with_a_negative_term = 0
jensen_failures = 0
n_pairs = 10_000
for _ in range(n_pairs):
    k = rng.randint(2, 6)
    p = random_law(rng, k)
    q = random_law(rng, k)
    terms = kl_terms(p, q)
    total = sum(terms)
    smallest = min(smallest, total)
    negative_totals += total < 0
    pairs_with_a_negative_term += min(terms) < 0
    average_of_logs = sum(p_i * math.log(q_i / p_i) for p_i, q_i in zip(p, q))
    log_of_average = math.log(sum(p_i * (q_i / p_i) for p_i, q_i in zip(p, q)))
    jensen_failures += average_of_logs > log_of_average + 1e-12
print("plain Python,", n_pairs, "random pairs with 2 to 6 outcomes")
print("  smallest D(p || q):", f"{smallest:.8f}")
print("  pairs with a negative total:", negative_totals)
print("  pairs with at least one negative term:", pairs_with_a_negative_term)
print("  pairs where the average of logs exceeded the log of the average:", jensen_failures)

gen = np.random.default_rng(72)
P = gen.dirichlet(np.ones(5), size=100_000)
Q = gen.dirichlet(np.ones(5), size=100_000)
D = (P * (np.log(P) - np.log(Q))).sum(axis=1)
print("NumPy, 100000 random pairs with 5 outcomes")
print("  shape of P:", P.shape, " every row sums to 1:", bool(np.allclose(P.sum(axis=1), 1.0)))
print("  smallest:", f"{D.min():.6f}", " mean:", f"{D.mean():.4f}", " largest:", f"{D.max():.4f}")
print("  negative totals:", int((D < 0).sum()))

P[:, 3:] = 0.0
P = P / P.sum(axis=1, keepdims=True)
keep = P > 0
terms = np.zeros_like(P)
terms[keep] = P[keep] * (np.log(P[keep]) - np.log(Q[keep]))
D = terms.sum(axis=1)
bound = 1.0 - (Q * keep).sum(axis=1)
print("after forcing p to zero on the last two outcomes")
print("  smallest D:", f"{D.min():.6f}", " smallest of D - (1 - q(S)):", f"{(D - bound).min():.6f}")
```
<!-- out:072-08 -->
```text
plain Python, 10000 random pairs with 2 to 6 outcomes
  smallest D(p || q): 0.00000012
  pairs with a negative total: 0
  pairs with at least one negative term: 10000
  pairs where the average of logs exceeded the log of the average: 0
NumPy, 100000 random pairs with 5 outcomes
  shape of P: (100000, 5)  every row sums to 1: True
  smallest: 0.002496  mean: 0.8001  largest: 7.9954
  negative totals: 0
after forcing p to zero on the last two outcomes
  smallest D: 0.005818  smallest of D - (1 - q(S)): 0.000731
```

Line by line:

- `def kl_terms(p, q):` returns the list of terms `p_i ln(p_i/q_i)`, one per label with `p_i > 0`. Keeping the terms separate lets the test look at their signs.
- `rng.random()` returns a float in `[0, 1)`: zero is allowed. `positive_weight` repeats a draw while it is zero and returns a strictly positive weight. `random_law` draws `k` such weights and divides each by their positive total. The following logarithms and divisions need this positivity. All draws in the fixed run shown here were already positive, so rejecting zeros leaves its output unchanged.
- `rng = random.Random(72)` creates a random-number generator with the **seed** 72. A seed fixes the sequence of "random" numbers, so every run prints the same output.
- Inside the loop, `k = rng.randint(2, 6)` picks how many outcomes this pair has. `terms = kl_terms(p, q)` and `total = sum(terms)` compute the divergence.
- `negative_totals += total < 0` adds 1 when the comparison is `True` and 0 when it is `False`. Python treats `True` as 1 in arithmetic. `+=` means "add to the name on the left".
- `pairs_with_a_negative_term += min(terms) < 0` counts the pairs whose smallest term is negative.
- `average_of_logs` and `log_of_average` are the two sides of Jensen's inequality from Idea 3. The small number `1e-12` (that is `10⁻¹²`) allows for rounding in floating-point arithmetic.
- `gen = np.random.default_rng(72)` is NumPy's seeded generator. `gen.dirichlet(np.ones(5), size=100_000)` draws 100,000 random probability vectors of length 5. The **Dirichlet distribution** is a distribution over probability vectors; it is used here only as a convenient source of many different ones. The result `P` is a two-dimensional array with 100,000 rows and 5 columns.
- `(P * (np.log(P) - np.log(Q))).sum(axis=1)` computes every term of every pair at once and adds along each row. `axis=1` means "add across the columns of each row", giving one divergence per pair.
- The last block sets the last two columns of `P` to zero and rescales each row, so `p` has zeros. It then checks the stronger bound `D ≥ 1 − q(S)`. Line by line:
  - `P[:, 3:] = 0.0` is two-dimensional slicing: before the comma, `:` means "every row"; after it, `3:` means "columns 3 onward", here columns 3 and 4, the last two of five. All those entries become 0.
  - `P = P / P.sum(axis=1, keepdims=True)` divides each row by its own total. `P.sum(axis=1)` alone would give a flat list of 100,000 totals; `keepdims=True` keeps it as a column of shape `(100000, 1)`, so that NumPy divides every entry of row `i` by total `i`.
  - `keep = P > 0` is a **boolean mask**: an array of the same shape holding `True` where the entry is positive and `False` where it is 0.
  - `terms = np.zeros_like(P)` makes an array of zeros with the same shape as `P`. `terms[keep] = ...` fills only the positions where `keep` is `True`; `P[keep]` and `Q[keep]` pick those same positions, so no logarithm of 0 is taken. The other positions stay 0, the value a label with `p_i = 0` contributes.
  - `(Q * keep).sum(axis=1)` multiplies `Q` by the mask; in arithmetic `True` counts as 1 and `False` as 0, so this keeps `q_i` on the support of `p` and zeroes it elsewhere. The row sum is `q(S)`, and `bound` is `1 − q(S)`.

Read the output. No pair has a negative total, in either half. The smallest totals are tiny and positive. Every one of the 10,000 plain-Python pairs has at least one negative term. That is not luck. If `p ≠ q` and both sum to 1, then `q` must be larger than `p` somewhere (they cannot both sum to 1 if `p` is at least `q` everywhere and larger somewhere). In these random pairs every `p_i` is positive, so at that label the term `p_i ln(p_i/q_i)` is a positive weight times a negative logarithm: negative. So every pair of different distributions *in which p has no zeros* has a negative term and a positive total. (When `p` has zeros the excess of `q` can sit entirely on labels with `p_i = 0`, which are skipped; the wasted-mass example of Idea 2 has two positive terms and no negative one.) Jensen's inequality never failed. In the last block, with zeros in `p`, the smallest value of `D − (1 − q(S))` is positive: the bound of the proof holds on every pair.

What this test does not show: it is not a proof, it covers only pairs with up to six outcomes drawn in one particular way, and no equality case occurred in this run. A random pair can coincide; use a deliberate `q = p` test to cover equality reliably.

#### Idea 5: KL has a direction

**Say it aloud.** Say "K L of p from q" for `D(p∥q)` and "K L of q from p" for `D(q∥p)`, and say which one you mean every time. "KL is asymmetric" means `D(p∥q)` and `D(q∥p)` are generally different numbers. Do not say "the KL distance": a distance is the same in both directions.

**How to think about it.** The first argument chooses which outcomes matter and how much (the weights). Swap the arguments and different outcomes get the large weights, so different mismatches are counted. Ask for each direction: which outcomes carry weight, and on those outcomes, is the other distribution too small (a positive term) or too large (a negative term)? Also ask: is there any outcome with positive weight and zero prediction? If so, that direction is infinite, and the other direction may still be finite.

**By hand, every step.** `p = (1/2, 1/4, 1/8, 1/8)` and `q = (1/8, 1/2, 1/8, 1/4)`, in bits. Every ratio is a power of 2, so every logarithm is a whole number.

Direction `D(p∥q)`, weights from `p`:

1. Outcome 1: `p/q = (1/2)/(1/8) = 4`, `log₂ 4 = 2`, weighted `1/2 × 2 = +1`.
2. Outcome 2: `p/q = (1/4)/(1/2) = 1/2`, `log₂(1/2) = −1`, weighted `1/4 × (−1) = −1/4`.
3. Outcome 3: `p/q = 1`, `log₂ 1 = 0`, weighted `0`.
4. Outcome 4: `p/q = (1/8)/(1/4) = 1/2`, `log₂(1/2) = −1`, weighted `1/8 × (−1) = −1/8`.
5. Total: `1 − 1/4 + 0 − 1/8 = 8/8 − 2/8 − 1/8 = 5/8 = 0.625` bits.

Direction `D(q∥p)`, weights from `q`:

1. Outcome 1: `q/p = (1/8)/(1/2) = 1/4`, `log₂(1/4) = −2`, weighted `1/8 × (−2) = −1/4`.
2. Outcome 2: `q/p = (1/2)/(1/4) = 2`, `log₂ 2 = 1`, weighted `1/2 × 1 = +1/2`.
3. Outcome 3: `0`.
4. Outcome 4: `q/p = (1/4)/(1/8) = 2`, `log₂ 2 = 1`, weighted `1/4 × 1 = +1/4`.
5. Total: `−1/4 + 1/2 + 0 + 1/4 = 1/2 = 0.5` bits.

The two totals differ: 0.625 bits against 0.5 bits. The same mismatch on outcome 1 (a factor of 4) costs `+1` bit in the first direction, where outcome 1 has weight 1/2, and counts `−1/4` in the second, where it has weight 1/8.

Check by a different route: cross-entropy minus entropy for the first direction. `H(p) = 1.75` bits (computed earlier). `H(p,q) = 1/2 × 3 + 1/4 × 1 + 1/8 × 3 + 1/8 × 2 = 12/8 + 2/8 + 3/8 + 2/8 = 19/8 = 2.375` bits. `2.375 − 1.75 = 0.625` bits. It agrees.

**Picture.** Look first at the two bottom panels. Each bar is one outcome's contribution to the divergence, in bits; plain bars are positive and crossed bars are negative. The totals in the two panel titles are 0.625 and 0.500. Then look at the top panels: striped bars are the distribution that supplies the weights, dotted bars are the one inside the logarithm. In the left column `p` supplies the weights; in the right column the roles are swapped, and the same two sets of bars change jobs. Trace outcome 1: in the left column it has the tallest striped bar and a short dotted bar, so it is heavily weighted and badly predicted, and it contributes `+1.000`. In the right column it has a short striped bar, so it barely counts, and its contribution is `−0.250`. Conclude: KL is not a property of an unordered pair. Changing the direction changes which outcomes are counted heavily.

![Four panels: top row shows bars for p and q with roles swapped between the columns; bottom row shows each outcome's contribution to D of p from q, totalling 0.625 bits, and to D of q from p, totalling 0.500 bits](../../figures/072_kl_bars.png)

**Moving picture.** [Entropy is the baseline; KL is the gap](../../viz/pages/072_entropy_and_kl.html) Hold p = (1/2, 1/4, 1/8, 1/8) fixed while q moves to (1/8, 1/2, 1/8, 1/4). Watch the gap reach 0.625 bits, swap the roles to get 0.500 bits, and trace the coin entropy curve. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a mixture slider, a role swap, an example selector and a coin probability slider, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the four weighted surprises and both directed KL sums by hand.

The second picture shows that this pair is typical. Each dot is one random pair of distributions on three outcomes. Its horizontal position is `D(p∥q)` and its vertical position is `D(q∥p)`, both in nats. Look first at the dashed diagonal: a dot on it would have equal values in both directions. Almost no dot is on it. Then look at the axes: no dot is to the left of the vertical axis or below the horizontal one, which is Gibbs' inequality seen 2,000 times.

![Scatter plot of two thousand random pairs with D of p from q on the horizontal axis and D of q from p on the vertical axis; all points have nonnegative coordinates and most lie away from the dashed diagonal](../../figures/072_kl_scatter.png)

**In Python, line by line.** Plain Python, exact fractions. Because every ratio here is a power of 2, the logarithms are whole numbers and the totals are exact fractions. The second half runs an example from the next section ("Matched proportions with wasted support mass"), `p = (1/2, 1/2, 0)` against `q' = (1, 0, 0)` (the snippet names it `q`), where one direction is infinite.

<!-- run:072-09 -->
```python
import math
from fractions import Fraction as F


def kl_bits_table(first_name, first, second_name, second):
    """Print D(first || second) in bits, term by term. The first law gives the weights."""
    print(f"D({first_name} || {second_name}): weights from {first_name}, extra surprise from using {second_name}")
    total = F(0)
    for i, (a, b) in enumerate(zip(first, second), start=1):
        if a == 0:
            print(f"  outcome {i}: weight 0, skipped")
            continue
        if b == 0:
            print(f"  outcome {i}: weight {a} but predicted probability 0, so the total is +infinity")
            return math.inf
        log_ratio = F(math.log2(a / b))
        total = total + a * log_ratio
        print(f"  outcome {i}: weight {str(a):>4}  log2({str(a):>4} / {str(b):>4}) = {str(log_ratio):>2}  "
              f"contribution {str(a * log_ratio):>5}")
    print(f"  total = {total} = {float(total)} bits")
    return total


p = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]
q = [F(1, 8), F(1, 2), F(1, 8), F(1, 4)]
forward = kl_bits_table("p", p, "q", q)
backward = kl_bits_table("q", q, "p", p)
print("the two directions differ by", forward - backward, "bits")
print()
p = [F(1, 2), F(1, 2), F(0)]
q = [F(1), F(0), F(0)]
kl_bits_table("p", p, "q", q)
kl_bits_table("q", q, "p", p)
```
<!-- out:072-09 -->
```text
D(p || q): weights from p, extra surprise from using q
  outcome 1: weight  1/2  log2( 1/2 /  1/8) =  2  contribution     1
  outcome 2: weight  1/4  log2( 1/4 /  1/2) = -1  contribution  -1/4
  outcome 3: weight  1/8  log2( 1/8 /  1/8) =  0  contribution     0
  outcome 4: weight  1/8  log2( 1/8 /  1/4) = -1  contribution  -1/8
  total = 5/8 = 0.625 bits
D(q || p): weights from q, extra surprise from using p
  outcome 1: weight  1/8  log2( 1/8 /  1/2) = -2  contribution  -1/4
  outcome 2: weight  1/2  log2( 1/2 /  1/4) =  1  contribution   1/2
  outcome 3: weight  1/8  log2( 1/8 /  1/8) =  0  contribution     0
  outcome 4: weight  1/4  log2( 1/4 /  1/8) =  1  contribution   1/4
  total = 1/2 = 0.5 bits
the two directions differ by 1/8 bits

D(p || q): weights from p, extra surprise from using q
  outcome 1: weight  1/2  log2( 1/2 /    1) = -1  contribution  -1/2
  outcome 2: weight 1/2 but predicted probability 0, so the total is +infinity
D(q || p): weights from q, extra surprise from using p
  outcome 1: weight    1  log2(   1 /  1/2) =  1  contribution     1
  outcome 2: weight 0, skipped
  outcome 3: weight 0, skipped
  total = 1 = 1.0 bits
```

Line by line:

- `def kl_bits_table(first_name, first, second_name, second):` takes the two distributions in order. The first supplies the weights.
- `if a == 0:` … `continue` is the zero-weight rule: skip the label without looking at the other distribution.
- `if b == 0:` … `return math.inf` is the infinite branch: a label with positive weight and zero prediction. The function stops and returns infinity.
- `log_ratio = F(math.log2(a / b))` computes `log₂(a/b)`. For a power of 2 the float result is a whole number, and `F(...)` turns it into an exact fraction so the total stays exact.
- `total = total + a * log_ratio` adds the weighted term.
- The first two calls compute both directions for the hand example. The last two calls use `p = (1/2, 1/2, 0)` and `q = (1, 0, 0)`.

Read the output. The contributions match the hand steps line for line: `1, −1/4, 0, −1/8` with total `5/8`, and `−1/4, 1/2, 0, 1/4` with total `1/2`. In the second example, `D(p∥q)` stops at outcome 2: weight `1/2`, predicted probability 0, so the total is `+∞`. In the other direction, `q` puts all its weight on outcome 1, where `p` is positive, and labels 2 and 3 both have weight 0 under `q` and are skipped. Label 2 has `p₂ = 1/2`; label 3 has `p₃ = 0`, so only label 2 disagrees about zero. In this direction the total is 1 bit, which is `ln 2` nats, the value stated in the next section for `D(q'∥p)`. One direction infinite, the other finite: that is as asymmetric as two numbers can be.

**Common mistake.** Reporting "the KL between the model and the data" after computing the wrong direction. With the pair above you would report 0.5 bits where the correct value is 0.625 bits, and nothing would look wrong: both are positive and plausible. Worse is the infinite case: `D(p∥q) = +∞` while `D(q∥p) = 1` bit. How to notice: recompute with the arguments swapped; if the number changes, you must know which one you wanted. The repair is to write the direction into the function name or the variable name (`kl_data_from_model`), and to state it in every caption.

**Why a researcher cares.** Gibbs' inequality bounds a language model's expected loss on fresh text by the population's conditional entropy: the entropy of the next-token law at each context, averaged over contexts. A finite held-out mean estimates that expectation and can fall below it through sampling variation. [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) gives the same proof in four lines and reports its own test on 10,000 random pairs. The bound describes expected loss. A flat finite-sample curve alone cannot tell you whether the model has reached it. The asymmetry matters whenever a method minimises a KL divergence: maximum-likelihood training minimises `D(data ∥ model)`, which is infinite if the model gives zero probability to anything in the data, so such models are pushed to cover everything; minimising `D(model ∥ target)` weights mismatches by the model instead. The resulting fit depends on the target and the allowed model family. The investigation in "Thinking like a researcher" below measures this on a small example.

## Cross-entropy decomposes into entropy and divergence

In the finite-support case, distribute the log ratio:

```text
D(p∥q) = Σ_(i∈S)p_i ln p_i − Σ_(i∈S)p_i ln q_i
        = −H(p)+H(p,q),
H(p,q) = H(p)+D(p∥q).
```

In the mismatch case, H(p) is finite and the other two quantities are +∞, so the last identity remains well-defined as `+∞=finite+(+∞)`. Do not obtain it by subtracting two infinities. There is no such ambiguity in this finite-alphabet formulation.

Therefore the expected q log loss is always at least H(p), with equality exactly at q=p. Self cross-entropy H(p,p) is H(p). This is a prediction-loss identity under a specified p; it does not prove that p is known from a finite dataset, or that an arbitrary learning algorithm reaches its minimizer.

### Hand calculation in bits

For p=(1/2,1/4,1/4), the supported surprises are one, two, and two bits. Their weighted average is

```text
H₂(p) = (1/2)·1+(1/4)·2+(1/4)·2 = 3/2 bits.
```

With uniform q=(1/3,1/3,1/3), every q surprise is log₂3, so `H₂(p,q)=log₂3` and `D₂(p∥q)=log₂3−3/2≈0.084963` bits. In nats each value is multiplied by ln2. Uniform prediction is slightly worse for this p, even though its own entropy is maximal. The averaging law is p, not q.

### Matched proportions with wasted support mass

Take p=(1/2,1/2,0), q=(1/4,1/4,1/2). Then S={1,2}, q(S)=1/2, and q's normalized restriction to S equals p. Nevertheless

```text
H(p)=ln2,     H(p,q)=ln4,     D(p∥q)=ln2=−ln q(S).
```

The third coordinate has zero direct p-weighted contribution. Its effect comes through the normalization of q: only half the prediction mass remains on S. This is why support mass belongs in the equality proof.

Now replace q by q'=(1,0,0). The second supported p coordinate meets a zero q' probability, so H(p,q') and D(p∥q') are infinite. In reverse, `D(q'∥p)=ln2` is finite because q' only requires the first label. Infinite divergence in one direction does not force it in the other.

### Step by step: cross-entropy = entropy + KL, on numbers and in symbols

The section above and its two worked examples show one identity: `H(p,q) = H(p) + D(p∥q)`. Earlier parts of this layer checked it on the weather example (`1.75 = 1.5 + 0.25` bits). This part proves it one step at a time, redoes the section's hand calculation in bits and in nats with exact values, and reads the "wasted support" example through it.

**Say it aloud.** Read `H(p,q) = H(p) + D(p∥q)` as "H of p comma q equals H of p plus the K L divergence of p from q". By meaning: "the average surprise of a believer in q equals the average surprise that nobody can avoid, plus the extra cost of the wrong belief". Name the three parts when you say it: "cross-entropy is entropy plus divergence". Do not say "cross-entropy is the divergence": they differ by `H(p)`, which is zero only when `p` puts all its mass on one outcome.

**How to think about it.** Ask these questions in order.

1. *What kind of statement is this?* An identity: it holds for every pair of distributions on the same labels, with the convention that `finite + (+∞) = +∞`.
2. *Which part can a model change?* Only `D(p∥q)`. `H(p)` contains no `q`. If `p` is the data and `q` is the model, training can lower the divergence and cannot touch the entropy.
3. *What follows at once?* Because `D(p∥q) ≥ 0` (Gibbs), `H(p,q) ≥ H(p)`, with equality only at `q = p`. The cross-entropy has a floor, and the floor is the entropy.
4. *What is the special case used in training?* If `p` is one-hot (all mass on one label), then `H(p) = 0` and the cross-entropy *equals* the divergence. That is why, for hard labels, "minimise cross-entropy" and "minimise KL" are the same instruction.
5. *What is it not saying?* It does not say you know `H(p)`. For real text nobody knows the entropy of the data; you observe only the cross-entropy.

**By hand, every step.** First in symbols, for the case where `q_i > 0` on the support `S` of `p`.

1. Start from the definition: `D(p∥q) = Σ_(i∈S) p_i ln(p_i/q_i)`.
2. Split the logarithm of the quotient: `ln(p_i/q_i) = ln p_i − ln q_i`. (Log law, lesson 014; both arguments are positive on `S`.)
3. Distribute `p_i`: `p_i ln(p_i/q_i) = p_i ln p_i − p_i ln q_i`. (Distributive law.)
4. Split the sum into two sums: `D(p∥q) = Σ_(i∈S) p_i ln p_i − Σ_(i∈S) p_i ln q_i`. (A finite sum of differences is the difference of the sums.)
5. Recognise each sum: `Σ p_i ln p_i = −H(p)` and `−Σ p_i ln q_i = H(p,q)`. (The definitions, with their minus signs.)
6. So `D(p∥q) = −H(p) + H(p,q)`. Add `H(p)` to both sides: `H(p,q) = H(p) + D(p∥q)`.

In the other case, some label in `S` has `q_i = 0`. Then `H(p,q) = +∞` and `D(p∥q) = +∞` by definition, and `H(p)` is finite, so the identity reads `+∞ = finite + ∞`, which is true. Nothing is subtracted in that case: `∞ − ∞` has no value, and the proof never forms it.

Now the section's hand calculation, with every number. `p = (1/2, 1/4, 1/4)`, `q = (1/3, 1/3, 1/3)`, in bits.

1. `H₂(p) = 3/2` bits. (Computed term by term earlier.)
2. Every `q_i` is `1/3`, so every surprise under `q` is `log₂ 3`. The weights sum to 1, so the average is `log₂ 3` too: `H₂(p,q) = (1/2 + 1/4 + 1/4) × log₂ 3 = log₂ 3 ≈ 1.584963` bits. (A weighted average of equal numbers is that number.)
3. `D₂(p∥q) = H₂(p,q) − H₂(p) = log₂ 3 − 3/2 ≈ 1.584963 − 1.5 = 0.084963` bits.
4. Convert each to nats by multiplying by `ln 2 ≈ 0.693147`: `H ≈ 1.5 × 0.693147 ≈ 1.039721`. `H(p,q) = log₂ 3 × ln 2 = ln 3 ≈ 1.098612` (because `log₂ 3 = ln 3 / ln 2`). `D ≈ 0.084963 × 0.693147 ≈ 0.058892`.
5. Check the identity in nats: `1.039721 + 0.058892 = 1.098613`, which is `ln 3 ≈ 1.098612` up to the rounding of the two six-digit addends.

Check by a different route: compute `D₂` directly from its own definition. `1/2 × log₂((1/2)/(1/3)) + 2 × 1/4 × log₂((1/4)/(1/3)) = 1/2 log₂(3/2) + 1/2 log₂(3/4)`. Use `log₂(3/2) = log₂ 3 − 1` and `log₂(3/4) = log₂ 3 − 2`: `1/2 (log₂ 3 − 1) + 1/2 (log₂ 3 − 2) = log₂ 3 − 3/2`. The same value. Its two terms are `+0.292481` and `−0.207519`; the second is negative because the uniform belief gives outcomes 2 and 3 more probability (1/3) than the world does (1/4).

The "wasted support" example through the identity. `p = (1/2, 1/2, 0)`, `q = (1/4, 1/4, 1/2)`.

1. `H(p) = 1/2 ln 2 + 1/2 ln 2 = ln 2 ≈ 0.693147` nats.
2. `H(p,q) = 1/2 × ln 4 + 1/2 × ln 4 = ln 4 ≈ 1.386294` nats. (`−ln(1/4) = ln 4`; the third label has weight 0.)
3. `D(p∥q) = H(p,q) − H(p) = ln 4 − ln 2 = ln(4/2) = ln 2 ≈ 0.693147` nats.

This agrees with the value found in the previous part by the route `D(p∥r) − ln q(S) = 0 + ln 2`.

**In Python, line by line.** This snippet uses SymPy, a library for exact symbolic mathematics, to keep `log 3` and `log 2` as symbols and not as rounded decimals; then it repeats the calculation with plain floats. SymPy's `log(x, 2)` is the logarithm base 2 and it writes natural logarithms as `log`.

<!-- run:072-10 -->
```python
import math

import sympy as sp

half, quarter, third = sp.Rational(1, 2), sp.Rational(1, 4), sp.Rational(1, 3)
p = [half, quarter, quarter]
q = [third, third, third]

H = sum(-p_i * sp.log(p_i, 2) for p_i in p)
CE = sum(-p_i * sp.log(q_i, 2) for p_i, q_i in zip(p, q))
KL = sum(p_i * sp.log(p_i / q_i, 2) for p_i, q_i in zip(p, q))
print("in bits, exact:")
print("  H(p)     =", sp.nsimplify(sp.simplify(H)))
print("  H(p, q)  =", sp.simplify(CE))
print("  D(p||q)  =", sp.simplify(KL), "=", sp.N(KL, 6))
print("  H(p, q) - H(p) - D(p||q) simplifies to", sp.simplify(CE - H - KL))

ln2 = sp.log(2)
print("in nats, exact (each value times ln 2):")
print("  H(p)     =", sp.simplify(H * ln2), "=", sp.N(H * ln2, 7))
print("  H(p, q)  =", sp.simplify(CE * ln2), "=", sp.N(CE * ln2, 7))
print("  D(p||q)  =", sp.simplify(sp.expand_log(KL * ln2, force=True)), "=", sp.N(KL * ln2, 5))

print("with plain floats:")
h = sum(-float(p_i) * math.log(float(p_i)) for p_i in p)
ce = sum(-float(p_i) * math.log(float(q_i)) for p_i, q_i in zip(p, q))
kl = sum(float(p_i) * math.log(float(p_i) / float(q_i)) for p_i, q_i in zip(p, q))
print(f"  H = {h:.6f}, CE = {ce:.6f}, KL = {kl:.6f}, H + KL = {h + kl:.6f}, CE - (H + KL) = {ce - (h + kl):.1e}")
```
<!-- out:072-10 -->
```text
in bits, exact:
  H(p)     = 3/2
  H(p, q)  = log(3)/log(2)
  D(p||q)  = -3/2 + log(3)/log(2) = 0.0849625
  H(p, q) - H(p) - D(p||q) simplifies to 0
in nats, exact (each value times ln 2):
  H(p)     = 3*log(2)/2 = 1.039721
  H(p, q)  = log(3) = 1.098612
  D(p||q)  = -3*log(2)/2 + log(3) = 0.058892
with plain floats:
  H = 1.039721, CE = 1.098612, KL = 0.058892, H + KL = 1.098612, CE - (H + KL) = 2.2e-16
```

Line by line:

- `import sympy as sp` loads SymPy under the short name `sp`. `sp.Rational(1, 2)` is the exact number one half.
- `H = sum(-p_i * sp.log(p_i, 2) for p_i in p)` builds the entropy in bits as an exact expression. Nothing is rounded.
- `CE` and `KL` are built the same way from their definitions. `KL` is built from the ratio, not as `CE − H`, so the comparison below is a real test.
- `sp.simplify(...)` rewrites an expression in a shorter equal form. `sp.nsimplify` turns the result into a plain fraction when it is one. `sp.N(expr, 6)` evaluates an expression to six significant digits.
- `sp.simplify(CE - H - KL)` is the identity itself: if `H(p,q) = H(p) + D(p∥q)` then this expression is 0 exactly, as a symbolic fact and not as a rounded number.
- `ln2 = sp.log(2)` is the conversion factor. Multiplying each bits value by it gives the nats value.
- The last block recomputes everything with `math.log` and ordinary floats and prints the difference `CE − (H + KL)` in scientific notation.

Read the output. In bits: `3/2`, `log(3)/log(2)` (which is `log₂ 3`), and `−3/2 + log(3)/log(2) ≈ 0.0849625`. The identity line prints `0`. In nats: `3*log(2)/2 ≈ 1.039721`, `log(3) ≈ 1.098612`, and `0.058892`. With floats the identity holds up to `2.2e-16`, the size of one rounding step in double-precision arithmetic (lesson 063): the float check is evidence, the symbolic `0` is exact.

**Common mistake.** Reading a cross-entropy as if it were a divergence. Suppose two models are evaluated on two different datasets and get cross-entropies 2.1 and 2.4 nats. It is tempting to say the first model is closer to its data. The identity shows why that does not follow: each number is `H(data) + D(data ∥ model)`, and the two datasets have different entropies. A dataset whose next token is more predictable has a lower floor. Only on the *same* data does a lower cross-entropy mean a lower divergence. How to notice: ask "is `H(p)` the same in the two numbers I am comparing?" The repair: compare models on the same evaluation set, or report the difference to a common baseline.

**Why a researcher cares.** This identity is boxed in [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) as "the identity to memorize", and three consequences are listed there: the minimum of a label-smoothed loss, the constant term in fitted scaling laws (read as an estimate of the entropy of text), and the reason maximum likelihood on counts returns the observed frequencies. [Transformer line by line 6, section 6.7](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#67-the-floor-of-the-smoothed-loss) derives the same split by adding and subtracting `Σ q_k ln q_k`. When a training loss flattens at a value above zero, this identity gives the two candidate explanations to separate: the divergence has stopped shrinking (an optimisation or capacity problem), or it is near zero and the remaining loss is entropy (nothing left to learn from this objective).

## Entropy bounds and equality cases

We already know H(p)≥0. If H(p)=0, every supported term `−p_i ln p_i` must vanish; p_i>0 implies ln p_i=0 and p_i=1. Normalization permits only one such coordinate. Thus lower equality holds exactly for a point mass, a law concentrated on one label.

For the uniform u_i=1/K,

```text
D(p∥u)=Σ_(i∈S)p_i ln p_i + lnK = lnK−H(p) ≥ 0.
```

Hence `0≤H(p)≤lnK`, with upper equality exactly when p=u by Gibbs equality. If K=1, the single law is both uniform and a point mass, and both bounds are zero. If the actual support has R labels, repeat the upper-bound argument on that support to obtain `H(p)≤lnR`. Equality there means uniform on the support; it need not mean uniform on the larger listed alphabet.

### Step by step: the smallest and largest possible entropy

The section above proves `0 ≤ H(p) ≤ ln K` and says exactly which distributions reach each end. This part works both ends on a coin, where the whole story fits in one picture, and then on `K` outcomes.

**Say it aloud.** Read `0 ≤ H(p) ≤ ln K` as "zero is less than or equal to H of p, which is less than or equal to the natural log of K". By meaning: "the average surprise is never negative, and on K labels it is never more than the surprise of one of K equally likely outcomes". Say the two extreme cases by name: a **point mass** is a distribution with probability 1 on one label ("the outcome is certain"); the **uniform** distribution has probability `1/K` on each of the `K` labels ("every outcome is equally likely"). Read `D(p∥u) = ln K − H(p)` as "the divergence of p from the uniform law equals log K minus the entropy of p": entropy measures how far `p` is from uniform, counted downward from `ln K`. Do not say "high entropy means the model is wrong": entropy describes one distribution's spread, not its agreement with anything.

**How to think about it.** Ask these questions in order.

1. *What is the least uncertain situation?* The outcome is known in advance. Surprise 0 every time. Entropy 0.
2. *What is the most uncertain situation on K labels?* No label is favoured. Each has surprise `ln K`, so the average is `ln K`.
3. *Why can nothing beat uniform?* Use Gibbs with the uniform law `u` as the second argument. `D(p∥u) ≥ 0`, and `D(p∥u)` works out to `ln K − H(p)`. So `H(p) ≤ ln K`, with equality only when `p = u`.
4. *Which alphabet?* The bound depends on the number of labels you list. If only `R` of the `K` listed labels have positive probability, the sharper bound is `ln R`.
5. *What is the smallest example?* A coin with probability `b` of heads. `b = 0` or `b = 1`: entropy 0. `b = 1/2`: entropy 1 bit `= log₂ 2`.

**By hand, every step.** Lower end. Show `H(p) ≥ 0` and find when `H(p) = 0`.

1. Each supported `p_i` satisfies `0 < p_i ≤ 1`, so `ln p_i ≤ 0`. (The logarithm of a number between 0 and 1 is negative or zero.)
2. So each term `−p_i ln p_i` is a positive number times a number that is zero or positive: each term is `≥ 0`.
3. A sum of nonnegative terms is nonnegative: `H(p) ≥ 0`.
4. If `H(p) = 0`, every term is 0. (A sum of nonnegative terms is zero only if each is.)
5. A term `−p_i ln p_i` with `p_i > 0` is zero only if `ln p_i = 0`, which means `p_i = 1`.
6. So every supported label has probability 1. The probabilities sum to 1, so there is exactly one supported label. `p` is a point mass.

Upper end, on numbers first. `p = (1/2, 1/4, 1/8, 1/8)`, `K = 4`, uniform `u = (1/4, 1/4, 1/4, 1/4)`, in bits.

1. `D₂(p∥u) = Σ p_i log₂(p_i / (1/4)) = Σ p_i log₂(4 p_i)`. (Dividing by 1/4 is multiplying by 4.)
2. Terms: `1/2 × log₂ 2 = 1/2`. `1/4 × log₂ 1 = 0`. `1/8 × log₂(1/2) = −1/8`. `1/8 × log₂(1/2) = −1/8`.
3. Sum: `1/2 + 0 − 1/8 − 1/8 = 1/4` bit.
4. Compare: `log₂ K − H₂(p) = 2 − 1.75 = 0.25` bit. The same.

In symbols:

1. `D(p∥u) = Σ_(i∈S) p_i ln(p_i / (1/K))`. (Definition, with `u_i = 1/K > 0`, so the divergence is finite.)
2. `ln(p_i / (1/K)) = ln(K p_i) = ln K + ln p_i`. (Log of a product.)
3. `D(p∥u) = ln K × Σ_(i∈S) p_i + Σ_(i∈S) p_i ln p_i`. (Distribute `p_i` and split the sum.)
4. `Σ_(i∈S) p_i = 1` and `Σ_(i∈S) p_i ln p_i = −H(p)`. So `D(p∥u) = ln K − H(p)`.
5. `D(p∥u) ≥ 0` by Gibbs, so `H(p) ≤ ln K`. Equality in Gibbs needs `p = u`, so the maximum is reached only by the uniform law.

Check by a different route, for the coin: the snippet prints `H` for nine values of `b`. The largest printed value must be at `b = 0.5` and equal 1 bit, and the values must be symmetric (`b` and `1 − b` give the same entropy, because swapping the names of the two outcomes changes nothing).

**Picture.** Look first at the top of the arch: the square marker at `b = 0.5`, entropy 1 bit, the maximum. Then look at the two feet of the arch at `b = 0` and `b = 1`, where the entropy is 0: the outcome is certain. The horizontal axis is the probability of heads; the vertical axis is the entropy in bits. The triangle marks the biased coin of the earlier part: `b = 0.9` gives 0.469 bits, less than half the fair coin's entropy although the coin is still random. The dashed chord and the vertical segment belong to the next section (mixing). Conclude: entropy is highest where no outcome is favoured and falls to zero as one outcome takes all the probability; and it falls slowly near the top and steeply near the ends.

![Arch-shaped curve of the entropy of a coin in bits against the probability of heads, zero at both ends and one bit at one half, with a dashed chord from the fair coin to the certain coin and the mixture point marked above the chord](../../figures/072_coin_entropy.png)

**In Python, line by line.** Plain Python.

<!-- run:072-11 -->
```python
import math


def entropy_bits(p):
    return sum(x * math.log2(1 / x) for x in p if x > 0)


print("coin with P(heads) = b")
for b in (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0):
    print(f"  b = {b:4.2f}   H = {entropy_bits([b, 1 - b]):.6f} bits")

print("uniform law on K outcomes")
for k in (1, 2, 4, 8, 6, 37000):
    uniform = [1 / k] * k
    print(f"  K = {k:5d}   H = {entropy_bits(uniform):9.6f} bits   log2 K = {math.log2(k):9.6f}")

p = [0.5, 0.25, 0.125, 0.125]
k = len(p)
h = entropy_bits(p)
d_to_uniform = sum(x * math.log2(x / (1 / k)) for x in p if x > 0)
print(f"p = {p}: H = {h} bits, D(p || uniform) = {d_to_uniform} bits, log2 K - H = {math.log2(k) - h} bits")

three_of_five = [1 / 3, 1 / 3, 1 / 3, 0.0, 0.0]
print(f"uniform on three of five labels: H = {entropy_bits(three_of_five):.6f} bits; "
      f"log2 3 = {math.log2(3):.6f}; log2 5 = {math.log2(5):.6f}")
```
<!-- out:072-11 -->
```text
coin with P(heads) = b
  b = 0.00   H = 0.000000 bits
  b = 0.01   H = 0.080793 bits
  b = 0.10   H = 0.468996 bits
  b = 0.25   H = 0.811278 bits
  b = 0.50   H = 1.000000 bits
  b = 0.75   H = 0.811278 bits
  b = 0.90   H = 0.468996 bits
  b = 0.99   H = 0.080793 bits
  b = 1.00   H = 0.000000 bits
uniform law on K outcomes
  K =     1   H =  0.000000 bits   log2 K =  0.000000
  K =     2   H =  1.000000 bits   log2 K =  1.000000
  K =     4   H =  2.000000 bits   log2 K =  2.000000
  K =     8   H =  3.000000 bits   log2 K =  3.000000
  K =     6   H =  2.584963 bits   log2 K =  2.584963
  K = 37000   H = 15.175238 bits   log2 K = 15.175238
p = [0.5, 0.25, 0.125, 0.125]: H = 1.75 bits, D(p || uniform) = 0.25 bits, log2 K - H = 0.25 bits
uniform on three of five labels: H = 1.584963 bits; log2 3 = 1.584963; log2 5 = 2.321928
```

Line by line:

- `def entropy_bits(p): return sum(x * math.log2(1 / x) for x in p if x > 0)` is the whole entropy in one line. `for x in p if x > 0` visits only the entries greater than zero, which is the support rule.
- The first loop builds the coin `[b, 1 - b]` for nine values of `b`, including the two ends, where one entry is 0 and is skipped.
- The second loop builds the uniform law `[1 / k] * k` for six sizes and prints its entropy beside `log₂ K`.
- `d_to_uniform = sum(x * math.log2(x / (1 / k)) for x in p if x > 0)` is `D₂(p∥u)` from its definition.
- `three_of_five` is uniform on three labels and zero on two more.

Read the output. The coin values rise from 0 to 1 bit at `b = 0.50` and fall back symmetrically; `b = 0.10` and `b = 0.90` both give 0.468996. For every `K` the uniform entropy equals `log₂ K`; for `K = 37000`, a vocabulary size used in the main tutorial, it is 15.175238 bits. For the four-outcome `p`, both `D(p∥uniform)` and `log₂ K − H` print `0.25`. The last line: uniform on three of five labels has entropy `log₂ 3 ≈ 1.584963` bits. It reaches the bound for its support size 3 and stays below `log₂ 5 ≈ 2.321928`, the bound for the listed alphabet.

**Common mistake.** Comparing an entropy with the wrong maximum. A model's predicted distribution over a vocabulary of 37,000 tokens with entropy 3 bits sounds "low", and a coin with entropy 0.9 bits sounds "lower still", but the coin is at 90 percent of its maximum (1 bit) and the model is at about 20 percent of its maximum (15.18 bits). How to notice: an entropy quoted without the number of outcomes. The repair: always state `K` (or the support size) with an entropy, or report `H / log K`.

**Why a researcher cares.** `ln K` is the loss of uniform prediction over `K` labels. Nearly equal initial logits give loss near `ln V` for vocabulary size `V`; [Chapter 16 section 16.5](../../../tutorial/16_probability_and_information_theory.md#165-entropy-the-average-surprise) records the uniform baseline. The **logits** are the model's raw scores, one per token, before conversion to probabilities. A large departure from `ln V` is a reason to inspect differences between logits, target frequencies and the loss reduction (sum or mean); the loss alone does not identify the cause. For example, fix `q = (0.9, 0.1)` before seeing a batch that contains only label 0. Its correctly averaged loss is `−ln 0.9 ≈ 0.105361 < ln 2 ≈ 0.693147` nats, with no label leakage. Adding a common constant to all logits leaves their probabilities unchanged: the factor `exp(c)` cancels between numerator and denominator in softmax, derived in the next part. Problem 6 measures the effect of logit spread. The lower entropy bound matters too: a prediction with entropy 0 is certain, and it assigns zero probability to every other label.

## Mixing laws increases entropy relative to their average

Let p and r be two laws on the same alphabet, 0<λ<1, and `m=λp+(1−λ)r`. Every supported p or r coordinate is positive in m, so both divergences into m are finite. Expand:

```text
λD(p∥m)+(1−λ)D(r∥m)
 = −λH(p)−(1−λ)H(r)−Σ_i m_i ln m_i
 = H(m)−λH(p)−(1−λ)H(r) ≥ 0.
```

Each zero-weight term is interpreted with the established support convention. Thus entropy is **concave** on the simplex: entropy of the mixture is at least the mixture of entropies. Equality for 0<λ<1 forces both divergences zero, so p=m=r; conversely equal laws give equality. This is strict concavity for distinct laws. The endpoints λ=0 or 1 give equality for any two laws because there is then no mixture.

For point masses p=(1,0) and r=(0,1) mixed equally, each entropy is zero but m=(1/2,1/2) has entropy ln2. Mixing does not guarantee H(m) exceeds **both** H(p) and H(r): mixing a uniform binary law with a point mass produces a nonuniform law with less entropy than the uniform input, while still meeting the proved average bound.

### Step by step: mixing two distributions and the entropy of the mixture

The section above proves that entropy is concave: the entropy of a mixture is at least the mixture of the entropies. This part defines the mixture on numbers, proves the identity behind the statement one step at a time, and marks what the statement does not say.

**Say it aloud.** Read `m = λp + (1−λ)r` as "m equals lambda p plus one minus lambda times r", where `λ` (the Greek letter lambda) is a number between 0 and 1. By meaning: "to draw from m, first toss a coin that shows heads with probability lambda; on heads draw from p, on tails draw from r". Read `H(m) ≥ λH(p) + (1−λ)H(r)` as "the entropy of the mixture is at least the weighted average of the two entropies". By meaning: "not knowing which source produced the outcome can only add uncertainty, on average". Do not say "mixing increases entropy": the mixture's entropy can be lower than the larger of the two input entropies. It is only guaranteed to be at least their *average*.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `m`?* A probability vector on the same labels. Entry by entry, `m_i = λ p_i + (1−λ) r_i`. It sums to 1 because `λ × 1 + (1−λ) × 1 = 1`.
2. *What is being compared?* Two numbers: the entropy of the blended distribution, and the blend of the two entropies. The first averages the distributions and then takes entropy. The second takes entropies and then averages.
3. *Why should the first be larger?* An observer of `m` is uncertain about the outcome *and* about which source was used. An observer who is told the source faces `H(p)` or `H(r)`, on average `λH(p) + (1−λ)H(r)`.
4. *What is the smallest example?* `p = (1, 0)` and `r = (0, 1)`, mixed half and half. Each has entropy 0. The mixture is the fair coin, entropy `ln 2`. The gap is the whole `ln 2`.
5. *What would break it?* Nothing, for `0 ≤ λ ≤ 1`. At `λ = 0` or `λ = 1` there is no mixing and the two sides are equal.
6. *What is the word?* A function is **concave** when its value at every weighted average of two inputs is at least the weighted average of its values (lesson 048 defines convex, the mirror image). On a graph: the curve lies on or above each chord, the straight segment that joins two of its points.

**By hand, every step.** The section's second example: `p = (1/2, 1/2)` (a fair coin), `r = (1, 0)` (a coin that always shows heads), `λ = 1/2`. Natural logarithms.

1. Mixture, entry by entry: `m₁ = 1/2 × 1/2 + 1/2 × 1 = 1/4 + 1/2 = 3/4`. `m₂ = 1/2 × 1/2 + 1/2 × 0 = 1/4`. So `m = (3/4, 1/4)`.
2. `H(p) = ln 2 ≈ 0.693147`. (Fair coin.)
3. `H(r) = 0`. (Point mass.)
4. `H(m) = −(3/4) ln(3/4) − (1/4) ln(1/4) ≈ 0.75 × 0.2876821 + 0.25 × 1.3862944 ≈ 0.2157616 + 0.3465736 = 0.5623352 ≈ 0.562335`. (`−ln(3/4) = ln(4/3) ≈ 0.2876821`; `−ln(1/4) = ln 4 ≈ 1.3862944`. Seven places are kept until the end: with six-place terms, `0.215762 + 0.346574 = 0.562336`, one off in the last place.)
5. Average of the entropies: `1/2 × 0.6931472 + 1/2 × 0 = 0.3465736 ≈ 0.346574`.
6. Compare: `0.562335 ≥ 0.346574`. The statement holds, with a gap of `0.5623352 − 0.3465736 = 0.2157616 ≈ 0.215762`.
7. And note: `H(m) ≈ 0.562335` is *below* `H(p) ≈ 0.693147`. Mixing the fair coin with a certain coin lowered the entropy relative to the fair coin. The theorem is about the average of the inputs, not about the larger one.

Check by a different route: the identity of the section says the gap equals `λD(p∥m) + (1−λ)D(r∥m)`.

1. `D(p∥m) = 1/2 ln((1/2)/(3/4)) + 1/2 ln((1/2)/(1/4)) = 1/2 ln(2/3) + 1/2 ln 2 ≈ 1/2 × (−0.405465) + 1/2 × 0.693147 = 0.143841`.
2. `D(r∥m) = 1 × ln(1/(3/4)) = ln(4/3) ≈ 0.287682`. (The second label has weight 0 under `r` and is skipped.)
3. `1/2 × 0.143841 + 1/2 × 0.287682 ≈ 0.215762`. It equals the gap of step 6.

Now the identity in symbols. What may be assumed: `0 < λ < 1`, and the decomposition `D(a∥b) = H(a,b) − H(a)`.

1. Every label with `p_i > 0` has `m_i ≥ λ p_i > 0`, and every label with `r_i > 0` has `m_i ≥ (1−λ) r_i > 0`. So both `D(p∥m)` and `D(r∥m)` are finite. (This is where `0 < λ < 1` is used.)
2. `D(p∥m) = H(p,m) − H(p) = −Σ_i p_i ln m_i − H(p)`. (Decomposition; a label with `p_i = 0` adds 0 to the sum.)
3. `D(r∥m) = −Σ_i r_i ln m_i − H(r)`. (Same.)
4. Multiply the first by `λ`, the second by `1−λ`, and add: `λD(p∥m) + (1−λ)D(r∥m) = −Σ_i (λ p_i + (1−λ) r_i) ln m_i − λH(p) − (1−λ)H(r)`. (Collect the two sums over the same index.) Before collecting, the two sums must run over the same labels. The sum from step 2 skips labels with `p_i = 0` and the sum from step 3 skips labels with `r_i = 0`. Extend both to every label with `m_i > 0`. A label added to the first sum has `p_i = 0` and `m_i > 0`, so its term is `0 × ln m_i = 0`, the product of 0 and a finite number; the same holds for the second sum. So extending changes neither sum. A label with `m_i = 0` has `p_i = r_i = 0` and is in neither sum.
5. The bracket is `m_i`. So the first sum is `−Σ_i m_i ln m_i = H(m)`. (Definition of `m`, then of entropy.)
6. `λD(p∥m) + (1−λ)D(r∥m) = H(m) − λH(p) − (1−λ)H(r)`.
7. The left side is a weighted sum of two divergences, each `≥ 0` by Gibbs. So the right side is `≥ 0`. That is concavity.
8. Equality needs both divergences to be 0, so `p = m` and `r = m`, so `p = r`. For two different distributions and `0 < λ < 1` the inequality is strict. At either endpoint, check the entropy inequality directly: its gap is zero. Do not substitute endpoints into the weighted-divergence identity; a vanishing coefficient can multiply an infinite divergence.

**Picture.** Return to the coin figure in the previous part. The dashed chord joins the fair coin (`b = 0.5`, entropy 1 bit) to the certain coin (`b = 1`, entropy 0). The mixture with `λ = 1/2` is the coin with `b = 0.75`. Look at the vertical segment above `b = 0.75`: its lower end, the cross on the chord, is the average of the two entropies, 0.5 bit; its upper end, the round marker on the curve, is the entropy of the mixture, 0.811 bit. (In nats these are the 0.346574 and 0.562335 computed above; divide by `ln 2` to convert.) The curve is above the chord, and the round marker is below the top of the arch: above the average, below the larger input.

**In Python, line by line.** Plain Python. The first half is the hand example; the second half tests the identity on 10,000 random cases.

<!-- run:072-12 -->
```python
import math
import random


def entropy(p):
    return sum(x * math.log(1 / x) for x in p if x > 0)


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def positive_weight(rng):
    weight = rng.random()
    while weight == 0.0:
        weight = rng.random()
    return weight


def mix(lam, p, r):
    return [lam * a + (1 - lam) * b for a, b in zip(p, r)]


p = [0.5, 0.5]      # a fair coin
r = [1.0, 0.0]      # a coin that always shows heads
lam = 0.5
m = mix(lam, p, r)
average_of_entropies = lam * entropy(p) + (1 - lam) * entropy(r)
gap = entropy(m) - average_of_entropies
weighted_kl = lam * kl(p, m) + (1 - lam) * kl(r, m)
print("mixture m =", m)
print(f"H(p) = {entropy(p):.6f}, H(r) = {entropy(r):.6f}, H(m) = {entropy(m):.6f} nats")
print(f"average of the two entropies = {average_of_entropies:.6f}")
print(f"H(m) - average = {gap:.6f}")
print(f"lam * D(p || m) + (1 - lam) * D(r || m) = {weighted_kl:.6f}")
print("H(m) is above the average:", entropy(m) > average_of_entropies)
print("H(m) is above both inputs:", entropy(m) > max(entropy(p), entropy(r)))

rng = random.Random(72)
worst_gap = math.inf
worst_identity_error = 0.0
for _ in range(10_000):
    k = rng.randint(2, 6)
    p = [positive_weight(rng) for _ in range(k)]
    r = [positive_weight(rng) for _ in range(k)]
    p = [x / sum(p) for x in p]
    r = [x / sum(r) for x in r]
    lam = positive_weight(rng)
    m = mix(lam, p, r)
    gap = entropy(m) - lam * entropy(p) - (1 - lam) * entropy(r)
    identity = lam * kl(p, m) + (1 - lam) * kl(r, m)
    worst_gap = min(worst_gap, gap)
    worst_identity_error = max(worst_identity_error, abs(gap - identity))
print(f"10000 random cases: smallest gap = {worst_gap:.8f}, largest identity error = {worst_identity_error:.1e}")
```
<!-- out:072-12 -->
```text
mixture m = [0.75, 0.25]
H(p) = 0.693147, H(r) = 0.000000, H(m) = 0.562335 nats
average of the two entropies = 0.346574
H(m) - average = 0.215762
lam * D(p || m) + (1 - lam) * D(r || m) = 0.215762
H(m) is above the average: True
H(m) is above both inputs: False
10000 random cases: smallest gap = 0.00000001, largest identity error = 5.2e-16
```

Line by line:

- `def mix(lam, p, r): return [lam * a + (1 - lam) * b for a, b in zip(p, r)]` builds the mixture entry by entry. The name `lam` stands for `λ`; `lambda` itself is a reserved word in Python and cannot be used as a name.
- `average_of_entropies = lam * entropy(p) + (1 - lam) * entropy(r)` is the chord value.
- `gap = entropy(m) - average_of_entropies` is the left side minus the right side of the concavity statement.
- `weighted_kl = lam * kl(p, m) + (1 - lam) * kl(r, m)` is the other side of the identity.
- `entropy(m) > max(entropy(p), entropy(r))` asks whether the mixture beats *both* inputs.
- In the random test, `positive_weight` rejects zero draws, as in the Gibbs test. Normalising its positive weights gives laws with no zero entries. `lam = positive_weight(rng)` gives `0 < lam < 1`, the domain of the weighted-divergence identity. No zero was drawn in the recorded run; the output is unchanged.
- `worst_gap` keeps the smallest gap seen; `worst_identity_error` keeps the largest difference between the two sides of the identity.

Read the output. The mixture is `[0.75, 0.25]`. The entropies are `0.693147`, `0.000000` and `0.562335`; the average is `0.346574`; the gap `0.215762` equals the weighted divergence `0.215762`. "Above the average" prints `True`. "Above both inputs" prints `False`, the warning in step 7. Over 10,000 random cases the smallest gap is positive and the two sides of the identity differ by at most `5.2e-16`, which is rounding.

**Why a researcher cares.** Mixtures appear whenever predictions are averaged. An **ensemble** averages the predicted distributions of several models; by this section the entropy of the averaged prediction is at least the average entropy of the members, and the excess is a weighted sum of divergences from each member to the average, which measures how much the members disagree. Label smoothing, later in this lesson, is also a mixture: the target is `(1−ε)` times a one-hot vector plus `ε` times the uniform distribution, and for `K ≥ 2` and `0 < ε < 1`, concavity gives a positive entropy bound: `H(t) ≥ ε ln K > 0`. For `K = 1`, both inputs and the mixture are the point mass `(1)`, with entropy 0. [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) computes that entropy for a four-class target.

## A minimum over probabilities can become an infimum over finite logits

On the closed simplex Δ_K, Gibbs inequality proves that q=p is the unique minimizer of H(p,q), including target distributions p with zero entries. The minimum H(p) is actually attained there.

For finite real logits z_i, exact normalized exponentials are

```text
q_i(z)=exp(z_i)/Σ_j exp(z_j).
```

Every numerator is strictly positive, and the finite denominator is positive, so every q_i(z)>0. Conversely any strictly positive law q is represented by z_i=ln q_i, or by ln q_i plus any common real constant. Finite logits therefore represent the interior of the simplex. They do not represent its zero-coordinate boundary. These are exact real statements; overflowing exponentials are a separate implementation failure.

If every p_i>0, q=p is representable and z_i=ln p_i+c attains H(p). If p has any zero, no finite logits can give q=p. Gibbs equality shows every such logit prediction has cross-entropy strictly greater than H(p). Nevertheless H(p) is its infimum. For 0<ε<1 and uniform u, set

```text
q_ε=(1−ε)p+εu.
```

This law is strictly positive and q_ε,i≥(1−ε)p_i on S. Therefore each supported ratio satisfies `ln(p_i/q_ε,i)≤−ln(1−ε)`, so

```text
0≤D(p∥q_ε)≤−ln(1−ε)→0 as ε→0+.
```

The lower bound is Gibbs; no assumption that each individual KL term is nonnegative was made. This supplies allowed predictions with losses arbitrarily close to H(p). Their logits ln q_ε,i are finite for every ε>0, but off-support logits tend to −∞ while supported ones approach finite ln p_i. No finite endpoint attains the boundary value. K=1 has no zero-target case because its sole probability is one.

For the direct binary example p=(1,0), q=(1−ε,ε), `H(p)=0` and `H(p,q)=D(p∥q)=−ln(1−ε)>0` for every 0<ε<1. It tends to zero but is never zero in that interval. A rounded display of zero for tiny loss does not establish an exact finite minimizer. The smoothing family above is an approximation family, not a theorem that smoothing estimates an unknown population optimally.

### Step by step: logits, softmax, a minimum that is not reached, and label smoothing

The section above uses two things the course has not built yet at this point: **logits** and the normalised exponential that turns them into probabilities (the next lesson, 073, treats them in full). This part teaches both in place with one example, then works the difference between a minimum and an infimum on numbers, and then uses the same reasoning for **label smoothing**, a change of the target distribution used in training real models.

#### Idea 1: logits and softmax, in place

**Say it aloud.** Read `q_i(z) = exp(z_i) / Σ_j exp(z_j)` as "q i of z equals e to the z i, divided by the sum over j of e to the z j". By meaning: "make every score positive by exponentiating it, then divide by the total so the results sum to one". The numbers `z_i` are called **logits**: real-valued scores, one per label, with no restriction on sign or size. The function that maps the vector `z` to the vector `q` is called **softmax**. Do not call logits "probabilities" or "log-probabilities": they can be any real numbers, they need not sum to anything, and adding the same constant to all of them changes nothing in the output.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `z`?* A list of `K` real numbers. What is `q(z)`? A probability vector with `K` entries.
2. *Why exponentiate?* `exp` of any real number is positive, so every entry of the output is positive. This is the fact the section relies on: **finite logits can never produce a probability of exactly zero**.
3. *Why divide by the sum?* So the entries add to 1.
4. *What is not determined?* The logits themselves. `z` and `z + c` (the same constant added to every entry) give the same `q`, because `exp(z_i + c) = exp(c) × exp(z_i)` and the common factor `exp(c)` cancels in the quotient.
5. *Which probability vectors can be produced?* Every vector with all entries positive: take `z_i = ln q_i`. No vector with a zero entry.
6. *What is the smallest example?* Two labels with equal logits `(0, 0)`: `exp(0) = 1` for both, total 2, output `(1/2, 1/2)`.

**By hand, every step.** Softmax of `z = (0, ln 2, ln 4, 0)`. The logits are chosen as logarithms of whole numbers so that every step is exact.

1. Exponentiate each: `exp(0) = 1`, `exp(ln 2) = 2`, `exp(ln 4) = 4`, `exp(0) = 1`. (`exp` undoes `ln`.)
2. Add: `1 + 2 + 4 + 1 = 8`.
3. Divide each by the total: `1/8`, `2/8 = 1/4`, `4/8 = 1/2`, `1/8`.
4. Check: `1/8 + 1/4 + 1/2 + 1/8 = 1/8 + 2/8 + 4/8 + 1/8 = 8/8 = 1`. A probability vector, every entry positive.

Now add 5 to every logit: the exponentials become `e⁵ × 1`, `e⁵ × 2`, `e⁵ × 4`, `e⁵ × 1`, the total becomes `e⁵ × 8`, and each quotient is unchanged. The output is the same vector.

#### Idea 2: a minimum on the simplex, an infimum over finite logits

**Say it aloud.** A **minimum** is a smallest value that some allowed input actually produces. An **infimum** is the greatest lower bound: the largest number that no value goes below. Say "the minimum is attained at q equals p" when an allowed `q` gives the value, and "the infimum is zero and is not attained" when values get as close to zero as you like and never equal it. For at least two classes, do not say "the loss reaches zero" about exact softmax with finite logits and a one-hot target; say "the loss can be made as small as you like".

**How to think about it.** Take the one-hot target `p = (1, 0)` on two labels, and a model with logits `(g, 0)`, where `g` is how far the correct label's score is above the other's.

1. *What does the model predict?* `q₁ = e^g / (e^g + 1)`. For every finite `g` this is less than 1.
2. *What is the loss?* `H(p,q) = −ln q₁`. Since `q₁ < 1`, the loss is greater than 0.
3. *What is the floor?* `H(p) = 0`, by Gibbs. It would be reached only at `q = p = (1, 0)`.
4. *Can the model reach it?* No: `q₂ = 1/(e^g + 1) > 0` for every finite `g`. But the loss can be pushed below any positive number by making `g` large.
5. *What does the objective reward?* Increasing any finite gap `g` lowers the loss. Approaching its infimum requires `g → ∞`. This states a property of the objective. Whether training makes the gap diverge depends on the update rule and its step sizes; no training rule has been specified yet.

**By hand, every step.** The loss for the logits `(g, 0)` and the target `(1, 0)`.

1. `q₁ = e^g / (e^g + 1)`. (Softmax.)
2. Divide the numerator and the denominator by `e^g`: `q₁ = 1 / (1 + e^(−g))`. (`e^g / e^g = 1` and `1 / e^g = e^(−g)`.)
3. Loss: `−ln q₁ = −ln(1 / (1 + e^(−g))) = ln(1 + e^(−g))`. (Log of a reciprocal.)
4. At `g = 0`: `ln(1 + 1) = ln 2 ≈ 0.693147`. The model is a fair coin.
5. At `g = 5`: `e⁻⁵ ≈ 0.006738`, so the loss is `ln(1.006738) ≈ 0.006715`.
6. For any `g`: `e^(−g) > 0`, so `1 + e^(−g) > 1`, so the loss `ln(1 + e^(−g)) > 0`. It is never zero. And as `g → ∞`, `e^(−g) → 0`, so the loss tends to `ln 1 = 0`. The infimum is 0.

To check the direction of improvement, differentiate `L(g) = ln(1 + e^(−g))`. The chain rule gives `L′(g) = −e^(−g)/(1 + e^(−g))`. Multiply numerator and denominator by `e^g` to get `L′(g) = −1/(1 + e^g) < 0`. Say: "L prime of g is negative, so increasing the gap decreases this loss."

**A correction to the text above.** The sentence beginning "This law is strictly positive" skips a reciprocal step before its logarithm bound. The bound is correct; the missing working is below.

**By hand, every step.** Here `S = supp(p)`, `0 < ε < 1`, and `q_ε = (1−ε)p + εu` with uniform `u`.

1. For `i ∈ S`, `p_i > 0` and `1−ε > 0`, so `(1−ε)p_i > 0`.
2. The mixture gives `q_ε,i = (1−ε)p_i + ε/K ≥ (1−ε)p_i`. The added term is positive.
3. Take reciprocals of these positive numbers. This reverses the inequality: `1/q_ε,i ≤ 1/((1−ε)p_i)`.
4. Multiply by `p_i > 0`, which preserves the direction, then cancel it on the right: `p_i/q_ε,i ≤ 1/(1−ε)`.
5. The natural logarithm is increasing on positive inputs, so `ln(p_i/q_ε,i) ≤ ln(1/(1−ε)) = −ln(1−ε)`. Say: "the supported probability ratio is at most one over one minus epsilon, so its log is at most minus log one minus epsilon."
6. Multiply each inequality by `p_i` and sum over `S`. Since `Σ_(i∈S) p_i = 1`, this gives `D(p∥q_ε) ≤ −ln(1−ε)`. Gibbs gives the separate lower bound 0. Both bounds tend to 0 as `ε → 0+`.

Worked solution 12 uses the same reciprocal step.

**In Python, line by line.** Plain Python. The first lines are the hand example of Idea 1; the loop is the hand example of Idea 2.

<!-- run:072-13 -->
```python
import math


def softmax(z):
    """Turn a list of real scores (logits) into probabilities."""
    weights = [math.exp(value) for value in z]
    total = sum(weights)
    return [w / total for w in weights]


z = [math.log(1), math.log(2), math.log(4), math.log(1)]
print("logits        :", [round(value, 6) for value in z])
print("exp of logits :", [round(math.exp(value), 6) for value in z])
print("softmax       :", softmax(z), " sum =", sum(softmax(z)))
shifted = [value + 5.0 for value in z]
print("logits + 5    :", [round(value, 6) for value in softmax(shifted)])

target = [0.5, 0.25, 0.125, 0.125]
recovered = softmax([math.log(t) + 3.0 for t in target])
print("softmax(ln t + 3) for a positive target t:", [round(value, 12) for value in recovered])

print("one-hot target (1, 0): logits (g, 0), loss = -ln q_1")
for g in (0, 1, 2, 5, 10, 20, 30, 40):
    q = softmax([float(g), 0.0])
    exact_loss = math.log1p(math.exp(-g))
    print(f"  g = {g:2d}   q_1 = {q[0]!r:22}   -ln(q_1) = {math.log(1 / q[0]):.3e}   exact loss ln(1 + e^-g) = {exact_loss:.3e}")
```
<!-- out:072-13 -->
```text
logits        : [0.0, 0.693147, 1.386294, 0.0]
exp of logits : [1.0, 2.0, 4.0, 1.0]
softmax       : [0.125, 0.25, 0.5, 0.125]  sum = 1.0
logits + 5    : [0.125, 0.25, 0.5, 0.125]
softmax(ln t + 3) for a positive target t: [0.5, 0.25, 0.125, 0.125]
one-hot target (1, 0): logits (g, 0), loss = -ln q_1
  g =  0   q_1 = 0.5                      -ln(q_1) = 6.931e-01   exact loss ln(1 + e^-g) = 6.931e-01
  g =  1   q_1 = 0.7310585786300049       -ln(q_1) = 3.133e-01   exact loss ln(1 + e^-g) = 3.133e-01
  g =  2   q_1 = 0.8807970779778824       -ln(q_1) = 1.269e-01   exact loss ln(1 + e^-g) = 1.269e-01
  g =  5   q_1 = 0.9933071490757152       -ln(q_1) = 6.715e-03   exact loss ln(1 + e^-g) = 6.715e-03
  g = 10   q_1 = 0.9999546021312976       -ln(q_1) = 4.540e-05   exact loss ln(1 + e^-g) = 4.540e-05
  g = 20   q_1 = 0.9999999979388464       -ln(q_1) = 2.061e-09   exact loss ln(1 + e^-g) = 2.061e-09
  g = 30   q_1 = 0.9999999999999064       -ln(q_1) = 9.370e-14   exact loss ln(1 + e^-g) = 9.358e-14
  g = 40   q_1 = 1.0                      -ln(q_1) = 0.000e+00   exact loss ln(1 + e^-g) = 4.248e-18
```

Line by line:

- `def softmax(z):` computes the three hand steps: `weights = [math.exp(value) for value in z]` exponentiates each logit, `total = sum(weights)` adds them, and `return [w / total for w in weights]` divides each by the total.
- `z = [math.log(1), math.log(2), math.log(4), math.log(1)]` builds the logits `(0, ln 2, ln 4, 0)`.
- `shifted = [value + 5.0 for value in z]` adds 5 to every logit.
- `recovered = softmax([math.log(t) + 3.0 for t in target])` takes a target with all entries positive, uses `ln t_i + 3` as logits, and applies softmax. If the claim "`z_i = ln p_i + c` represents `p`" is right, the target comes back.
- In the loop, `q = softmax([float(g), 0.0])` is the two-label model. `!r` inserts the float's `repr`: decimal text that converts back to the same float. It does not print every digit of the exact stored value. The `:22` pads this text to a field at least 22 characters wide.
- `math.log(1 / q[0])` is the loss computed from the rounded probability. `math.log1p(math.exp(-g))` is the exact formula of step 3: `math.log1p(x)` computes `ln(1 + x)` accurately when `x` is tiny.

Read the output. Softmax of the example is `[0.125, 0.25, 0.5, 0.125]` and sums to 1. Adding 5 to the logits changes nothing. The positive target `(0.5, 0.25, 0.125, 0.125)` is recovered from `ln t + 3`. In the table, the loss falls from `6.931e-01` at `g = 0` to `9.358e-14` at `g = 30` and is still positive. At `g = 40` the stored probability prints as `1.0` and the loss computed from it prints as `0.000e+00`, while the exact loss is `4.248e-18`. The zero is a rounding artefact: the true `q₁` is less than 1 by about `4 × 10⁻¹⁸`, which is smaller than the spacing between floats near 1. A printed zero loss is not evidence of an attained minimum. The row `g = 30` already shows the two columns disagreeing in the third digit (`9.370e-14` against `9.358e-14`) for the same reason.

**Common mistake.** Inferring that training must send `g` to infinity because the objective has no finite minimiser. Consider **gradient descent** on this one variable: each update subtracts a positive step size times the current derivative. Choose `g₀ = 0` and step sizes `α_t = 2^(−t−1)` for `t = 0, 1, …`.

1. Substitute the derivative above: `g_(t+1) = g_t − α_t L′(g_t) = g_t + α_t/(1 + e^(g_t))`.
2. The denominator exceeds 1, so each increment is positive and smaller than `α_t`.
3. Starting at zero and adding the increments gives `0 ≤ g_T < Σ_(t=0)^(T−1) α_t` for every integer `T ≥ 1`.
4. The finite geometric sum is `1/2 + 1/4 + … + 2^(−T) = 1 − 2^(−T) < 1`. To check the equality, multiply the sum by 2 and subtract the original sum; the middle terms cancel.
5. Thus `g_T < 1` for every number of steps. The gap increases but cannot diverge. Since `L` decreases, its loss stays above `L(1) = ln(1 + e⁻¹) > 0`.

**In Python, line by line.** Predict whether twenty updates can make this gap exceed 1. The following run illustrates the bound; the finite-sum argument proves it for every step count.

<!-- run:072-25 -->
```python
import math

g = 0.0
print("steps   gap g       loss ln(1 + exp(-g))")
print(f"{0:5d}   {g:.6f}   {math.log1p(math.exp(-g)):.6f}")
for t in range(20):
    alpha = 2.0 ** (-t - 1)
    g = g + alpha / (1 + math.exp(g))
    if t + 1 in (1, 2, 5, 10, 20):
        print(f"{t + 1:5d}   {g:.6f}   {math.log1p(math.exp(-g)):.6f}")
print("gap stays below 1 in this run:", g < 1)
```
<!-- out:072-25 -->
```text
steps   gap g       loss ln(1 + exp(-g))
    0   0.000000   0.693147
    1   0.250000   0.575939
    2   0.359456   0.529484
    5   0.448035   0.494014
   10   0.459809   0.489441
   20   0.460187   0.489295
gap stays below 1 in this run: True
```

`g` stores the current gap. `alpha` is the next step size, and `g = g + ...` applies the update from step 1. The `if` prints selected steps; `math.log1p(math.exp(-g))` evaluates the loss. The gap reaches about 0.460187 after twenty updates while the loss remains about 0.489295 nats. This run does not approach the objective's zero infimum. The repair to the reasoning is to state the update rule and step sizes before claiming a training trajectory diverges.

#### Idea 3: label smoothing changes the target, and so changes the lowest possible loss

Assume `K ≥ 2` and `0 < ε < 1` throughout this argument. The prediction for this one target can be any finite-logit softmax distribution. For a batch, one shared model may be unable to match every target at once; the batch-loss part below works that case. For `K = 1`, one-hot and uniform both equal `(1)`, so `t = (1−ε)(1) + ε(1) = (1)` and `H(t) = −ln 1 = 0`. Softmax produces `(1)` at every finite logit. The positive floor and the contrast with an unattained one-hot optimum require at least two classes.

**Say it aloud.** **Label smoothing** with amount `ε` ("epsilon", a small positive number such as 0.1) replaces the one-hot target by `t = (1−ε) × one-hot + ε × uniform`. Read it as "t equals one minus epsilon times the one-hot vector, plus epsilon times the uniform vector". By meaning: "take a little probability away from the correct class and spread it evenly over all classes". The loss is then the cross-entropy `H(t, q)` between this new target and the model. Do not say "label smoothing adds noise to the labels": no label is changed at random; the target distribution is changed deterministically.

**How to think about it.** Everything proved so far applies with `t` in the role of `p`.

1. *What kind of object is `t`?* A probability vector, a mixture of two probability vectors, as in the mixing section.
2. *Is any entry zero?* No. Every entry is at least `ε/K > 0`. So `t` is in the interior of the simplex.
3. *What is the lowest possible loss?* `H(t, q) = H(t) + D(t∥q) ≥ H(t)`. The floor is the entropy of the smoothed target. It is positive, because `t` is not a point mass.
4. *Is the floor reached?* Yes. `q = t` is produced by the finite logits `z_i = ln t_i + c`. This is the opposite of the one-hot case: the minimum is attained, at finite logits, and pushing the logits further apart makes the loss go back *up*.
5. *What is the exact effect on the minimum?* With a one-hot target the infimum of the loss is 0 and no finite logits reach it. With the smoothed target the minimum is `H(t) = −(1−ε+ε/K) ln(1−ε+ε/K) − (K−1)(ε/K) ln(ε/K)`, reached when the model's probabilities equal `t`.
6. *What is it not saying?* It does not say smoothing makes a model better. Whether it helps accuracy is an empirical question. The mathematics only says where the minimum of the loss moves.

There are two conventions for where the `ε` goes, and they give different targets. PyTorch's `label_smoothing` argument and the paper that introduced the method spread `ε` over all `K` classes, the correct one included, as above. The Transformer implementation in this repository spreads `ε` over the `K − 1` wrong classes only. The snippet prints the floor for both.

**By hand, every step.** `K = 4` classes, `ε = 0.1`, correct class first. PyTorch's convention.

1. One-hot target: `(1, 0, 0, 0)`. Uniform: `(1/4, 1/4, 1/4, 1/4)`.
2. Correct class: `(1 − 0.1) × 1 + 0.1 × 1/4 = 0.9 + 0.025 = 0.925`. (Mixture, entry by entry.)
3. Each wrong class: `(1 − 0.1) × 0 + 0.1 × 1/4 = 0.025`.
4. Check the sum: `0.925 + 3 × 0.025 = 0.925 + 0.075 = 1`.
5. Entropy of the target, the floor. Correct-class term: `−0.925 × ln 0.925 ≈ 0.925 × 0.077962 ≈ 0.072115`. (`ln 0.925 ≈ −0.077962`.)
6. Wrong-class terms: each is `−0.025 × ln 0.025 ≈ 0.025 × 3.688879 ≈ 0.092222`; three of them give `0.276666`.
7. Floor: `0.072115 + 0.276666 = 0.348781` nats (the snippet prints `0.348780`; the last digit differs because the two addends above were rounded first).
8. Loss of a particular model, `q = (0.7, 0.1, 0.1, 0.1)`: `H(t,q) = 0.925 × (−ln 0.7) + 3 × 0.025 × (−ln 0.1) ≈ 0.925 × 0.356675 + 0.075 × 2.302585 ≈ 0.329924 + 0.172694 = 0.502618` nats.
9. The plain (unsmoothed) loss of the same model is `−ln 0.7 ≈ 0.356675` nats. The smoothed loss is larger, because it also charges for the small probabilities given to the wrong classes, weighted by 0.025 each.

Check by a different route: the snippet computes step 8 with `torch.nn.functional.cross_entropy(..., label_smoothing=0.1)` and prints both values.

**Picture.** Look first at the round marker. It is the lowest point of the solid curve, the label-smoothed loss, and it sits at `p(correct) = 0.925`, the target's own value, at height 0.3488 nats, the dotted floor line. The horizontal axis is the probability the model gives to the correct class, with the rest shared equally among the three wrong classes. The dashed curve is the plain loss `−ln p(correct)`. Now follow both curves to the right edge. The dashed curve keeps falling toward 0 as the model becomes more confident. The solid curve turns upward after 0.925: more confidence than the target is penalised. Conclude: smoothing moves the minimiser from "infinitely confident" to "exactly as confident as the target", and raises the lowest possible loss from 0 to the entropy of the target.

![Two curves of loss against the probability given to the correct class: the dashed plain loss falls to zero at probability one, the solid label-smoothed loss has its minimum at 0.925 where it touches a dotted floor line at 0.3488 nats and then rises](../../figures/072_smoothing_floor.png)

**In Python, line by line.** This snippet uses PyTorch (`torch`), the tensor library used for the models in the main tutorial, for one check. Everything else is plain Python.

<!-- run:072-14 -->
```python
import math

import torch
import torch.nn.functional as F

K = 4          # number of classes
eps = 0.1      # smoothing amount
y = 0          # the correct class

one_hot = [1.0 if k == y else 0.0 for k in range(K)]
uniform = [1.0 / K] * K
target = [(1 - eps) * h + eps * u for h, u in zip(one_hot, uniform)]
floor = sum(t * math.log(1 / t) for t in target)
print("one-hot target :", one_hot)
print("smoothed target:", [round(t, 6) for t in target], " sum =", round(sum(target), 12))
print(f"entropy of the one-hot target  = {sum(t * math.log(1 / t) for t in one_hot if t > 0):.6f} nats")
print(f"entropy of the smoothed target = {floor:.6f} nats   (the floor of the smoothed loss)")

print("p(correct)   plain loss   smoothed loss   smoothed - floor")
for p_correct in (0.25, 0.5, 0.8, 0.9, 0.925, 0.95, 0.99, 0.999999):
    q = [p_correct if k == y else (1 - p_correct) / (K - 1) for k in range(K)]
    plain = -math.log(q[y])
    smoothed = sum(t * -math.log(q_k) for t, q_k in zip(target, q))
    print(f"{p_correct:10.6f}   {plain:10.6f}   {smoothed:13.6f}   {smoothed - floor:16.6f}")

q = [0.7, 0.1, 0.1, 0.1]
by_hand = sum(t * -math.log(q_k) for t, q_k in zip(target, q))
logits = torch.tensor([[math.log(q_k) for q_k in q]], dtype=torch.float64)
label = torch.tensor([y])
from_torch = F.cross_entropy(logits, label, label_smoothing=eps).item()
print(f"q = {q}: by hand {by_hand:.9f}, torch label_smoothing=0.1 {from_torch:.9f}")

print("floors for eps = 0.1, target (1 - eps) on the correct class and eps / (V - 1) on each other class")
for V in (8, 13, 37000):
    other = eps / (V - 1)
    print(f"  V = {V:5d}: {-(1 - eps) * math.log(1 - eps) - (V - 1) * other * math.log(other):.6f}")
print("floors for eps = 0.1, PyTorch's target: (1 - eps) one-hot + eps * uniform")
for V in (4, 8, 13, 37000):
    correct = 1 - eps + eps / V
    other = eps / V
    print(f"  V = {V:5d}: {-correct * math.log(correct) - (V - 1) * other * math.log(other):.6f}")
```
<!-- out:072-14 -->
```text
one-hot target : [1.0, 0.0, 0.0, 0.0]
smoothed target: [0.925, 0.025, 0.025, 0.025]  sum = 1.0
entropy of the one-hot target  = 0.000000 nats
entropy of the smoothed target = 0.348780 nats   (the floor of the smoothed loss)
p(correct)   plain loss   smoothed loss   smoothed - floor
  0.250000     1.386294        1.386294           1.037514
  0.500000     0.693147        0.775543           0.426763
  0.800000     0.223144        0.409512           0.060731
  0.900000     0.105361        0.352548           0.003768
  0.925000     0.077962        0.348780           0.000000
  0.950000     0.051293        0.354522           0.005742
  0.990000     0.010050        0.437080           0.088300
  0.999999     0.000001        1.118560           0.769780
q = [0.7, 0.1, 0.1, 0.1]: by hand 0.502618205, torch label_smoothing=0.1 0.502618205
floors for eps = 0.1, target (1 - eps) on the correct class and eps / (V - 1) on each other class
  V =     8: 0.519674
  V =    13: 0.573574
  V = 37000: 1.376948
floors for eps = 0.1, PyTorch's target: (1 - eps) one-hot + eps * uniform
  V =     4: 0.348780
  V =     8: 0.466982
  V =    13: 0.537221
  V = 37000: 1.376913
```

Line by line:

- `one_hot = [1.0 if k == y else 0.0 for k in range(K)]` builds `(1, 0, 0, 0)`: the expression `1.0 if k == y else 0.0` gives 1 at the correct class and 0 elsewhere.
- `target = [(1 - eps) * h + eps * u for h, u in zip(one_hot, uniform)]` is the mixture of step 2 and step 3.
- `floor = sum(t * math.log(1 / t) for t in target)` is the entropy of the target.
- In the loop, `q = [p_correct if k == y else (1 - p_correct) / (K - 1) for k in range(K)]` is a model that gives `p_correct` to the correct class and shares the rest equally. `plain` is its one-hot loss; `smoothed` is `H(t, q)`.
- `logits = torch.tensor([[math.log(q_k) for q_k in q]], dtype=torch.float64)` builds a **tensor** (PyTorch's array type) with one row of four logits `ln q_k`, in double precision. By Idea 1, softmax of these logits is `q`. The double square brackets make the tensor two-dimensional, of shape `(1, 4)`: a batch of one example with four class scores. PyTorch's documentation lists the input shapes `(C)` and `(N, C)`, so a flat list of four would also be accepted (with the label `torch.tensor(y)`, of shape `()`), and it gives the same loss here; the batch form `(N, C)` is used because it is the shape of real training, where `N` examples are scored at once, and the shape used for the batch of three later in this lesson.
- `label = torch.tensor([y])` is the index of the correct class.
- `F.cross_entropy(logits, label, label_smoothing=eps).item()` is PyTorch's loss with smoothing; `.item()` converts the one-element tensor to a Python float.
- The last two loops print the floor for several vocabulary sizes under the two conventions.

Read the output. The smoothed target is `[0.925, 0.025, 0.025, 0.025]`. The one-hot target has entropy 0 and the smoothed target has entropy `0.348780`. In the table the plain loss falls all the way to `0.000001`, while the smoothed loss falls to `0.348780` at `p(correct) = 0.925`, where "smoothed − floor" is `0.000000`, and then rises to `1.118560` at `p(correct) = 0.999999`. The hand calculation and PyTorch agree; both give `0.502618205` to nine decimal places. The floors under the repository's convention, `0.519674`, `0.573574` and `1.376948` for `V = 8, 13, 37000`, are the three values printed in [Transformer line by line 6, section 6.7](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#67-the-floor-of-the-smoothed-loss). Under PyTorch's convention the floors are a little lower for small `V` (`0.466982` at `V = 8`) and nearly the same at `V = 37000` (`1.376913`).

**Common mistake.** Judging a label-smoothed training run by expecting the loss to approach zero. With `ε = 0.1` and a vocabulary of 37,000 tokens the loss cannot go below about 1.377 nats, however good the model is. A run whose smoothed loss sits at 1.5 is about 0.12 nats above this entropy bound. The best value its model can achieve can be higher than the bound if it cannot match all targets at once. A related mistake is to compare a smoothed training loss with an unsmoothed validation loss and read the gap as overfitting or underfitting; they are cross-entropies against two different targets. How to notice: a training loss that plateaus at a suspiciously "high" value while accuracy is high. The repair: compute `H(t)` for your `ε` and `V` and subtract it, or evaluate both splits with the same unsmoothed loss.

**Why a researcher cares.** The Transformer paper trains with label smoothing 0.1 and states that this "hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score"; [Transformer line by line 6, sections 6.5 to 6.7](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#65-label_smoothed_loss-line-by-line) walk through the implementation, the three conventions in use, and the floor. The code is `label_smoothed_loss` in `code/transformer.py` (lines 336 to 349: line 345 fills the target with `eps / (V - 1)` and line 346 writes `1.0 - eps` at the correct token), and `smoothing_floor` in `code/transformer_lbl/part6.py` (line 105) computes the entropy of that target. The minimum-versus-infimum distinction describes a pressure from the objective: if the correct-class logit is strictly largest on every training example and the model family permits scaling all logits together, increasing that scale lowers the one-hot losses. For one freely chosen prediction with a smoothed target, the loss has a finite optimum. These objective properties do not prove that a training algorithm converges. For a shared model on a batch, attaining every target entropy also requires matching every target simultaneously.

## Observed counts connect likelihood to cross-entropy

Suppose n≥1 observed labels y₁,…,y_n have counts n_i≥0, Σ_i n_i=n. Define empirical law `p̂_i=n_i/n`. Under a **declared iid categorical model** q, independence gives the likelihood of this ordered record:

```text
L(q)=∏_(j=1)^n q_(y_j)=∏_(i:n_i>0)q_i^(n_i).
```

An unobserved label contributes no factor; one may equivalently use the empty-product convention q_i⁰=1 even when q_i=0. This is a likelihood-product convention, not a general assertion that every expression 0⁰ has the same meaning. A positive count with q_i=0 gives L=0 and negative log likelihood +∞. Otherwise log product becomes a sum:

```text
−ln L(q)=−Σ_i n_i ln q_i=n H(p̂,q).
```

The infinite support-mismatch branch satisfies the same extended identity. Counts require independence for their iid likelihood product, not for the algebraic definition of an empirical average. If one models the **count vector** rather than the ordered record, its multinomial likelihood has an additional combinatorial factor n!/(∏_i n_i!). That factor is independent of q and does not change the optimizer, but its negative log likelihood is not literally the same numeric expression as the ordered-record loss.

The unique closed-simplex maximum-likelihood estimate is q=p̂ because minimizing nH(p̂,q) minimizes H(p̂,q). When an empirical count is zero, this minimizer is on a boundary. Finite logits have an unattained infimum unless all counts are positive. The empirical law describes the observed record; identifying it with the unknown population p requires further statistical reasoning.

### Worked record

An ordered record with counts (3,1,0) has n=4 and p̂=(3/4,1/4,0). At q=(1/2,1/4,1/4), its likelihood is `(1/2)³(1/4)=1/32`. Thus

```text
−ln L = 5 ln2,
H(p̂,q) = (3/4)ln2+(1/4)ln4 = (5/4)ln2.
```

At the closed-simplex optimum, likelihood is `(3/4)³(1/4)=27/256` and average log loss is `−(3/4)ln(3/4)−(1/4)ln(1/4)`. For count-vector likelihood, multiply either likelihood by four because there are four placements of the single second label. Specify the observed object before reporting a likelihood value.

### Step by step: from likelihood to the loss of a language model on a batch of tokens, and perplexity

The section above shows that the negative log likelihood of a record of labels is `n` times a cross-entropy. This is the bridge from the mathematics of this lesson to the number printed during the training of every language model. This part walks the section's identity on its own worked record, then computes the loss of a model on three tokens four ways (by hand, plain Python, NumPy, PyTorch), and then turns that loss into a perplexity and says what the perplexity means.

#### Idea 1: likelihood, negative log likelihood, and `n` times cross-entropy

**Say it aloud.** Read `L(q) = ∏_(j=1)^n q_(y_j)` as "L of q equals the product, for j from one to n, of q sub y j". The symbol `∏` (capital pi) means "multiply", as `Σ` means "add". By meaning: "the probability the model q gives to the whole record: the probability it gave to the first observed label, times the one it gave to the second, and so on". Read `−ln L(q) = n H(p̂, q)` as "minus the natural log of the likelihood equals n times the cross-entropy of p hat against q". By meaning: "the total surprise of the model at the record equals the number of observations times its average surprise". `p̂` ("p hat") is the **empirical distribution**: the observed fraction of each label. Do not call `L(q)` "the probability that q is right": it is the probability of the *data* under `q`.

**How to think about it.** Ask these questions in order.

1. *What is observed?* A record: `n` labels in the order they arrived.
2. *What is assumed?* The model: each label is drawn independently from the same distribution `q` ("iid": independent and identically distributed). Independence is what allows probabilities to be multiplied (lesson 052).
3. *Why take a logarithm?* A product of many probabilities is a very small number and awkward to compare. The logarithm turns the product into a sum of surprises, one per observation.
4. *Why does a cross-entropy appear?* A sum over observations can be regrouped by label: label `i` occurs `n_i` times and contributes `−ln q_i` each time. Dividing by `n` turns the counts `n_i` into fractions `p̂_i = n_i/n`, and `Σ p̂_i (−ln q_i)` is the cross-entropy with `p̂` as the weights.
5. *What follows?* Making the data as probable as possible (**maximum likelihood**) is the same as making the average surprise as small as possible (minimum cross-entropy). By Gibbs, the best `q` on the simplex is `p̂` itself.
6. *What is it not saying?* `p̂` describes this record. It is not the unknown distribution that produced the record.

**By hand, every step.** The section's record: counts `(3, 1, 0)`, so four observations, for example the labels `1, 1, 2, 1` in that order. Model `q = (1/2, 1/4, 1/4)`.

1. Probability of each observation under `q`: `1/2`, `1/2`, `1/4`, `1/2`. (Look up `q` at the observed label.)
2. Multiply, because the model says the draws are independent: `1/2 × 1/2 = 1/4`. `1/4 × 1/4 = 1/16`. `1/16 × 1/2 = 1/32`. So `L(q) = 1/32`.
3. Take the negative logarithm: `−ln(1/32) = ln 32 = ln 2⁵ = 5 ln 2 ≈ 5 × 0.6931472 = 3.465736`. (Seven places of `ln 2` are kept here: `5 × 0.693147 = 3.465735`, one off in the last place.) (`32 = 2⁵`; the log of a power is the exponent times the log.)
4. The same total as a sum of surprises: `ln 2 + ln 2 + ln 4 + ln 2 ≈ 0.693147 + 0.693147 + 1.386294 + 0.693147 = 3.465735` (the last digit differs from step 3 only by rounding of the four addends).
5. Empirical distribution: `p̂ = (3/4, 1/4, 0)`. (Counts divided by `n = 4`.)
6. Cross-entropy: `H(p̂, q) = 3/4 × ln 2 + 1/4 × ln 4 = 3/4 × ln 2 + 1/4 × 2 ln 2 = (3/4 + 2/4) ln 2 = (5/4) ln 2 ≈ 0.866434`. (The third label has weight 0 and is skipped.)
7. Multiply by `n`: `4 × (5/4) ln 2 = 5 ln 2 ≈ 3.465736`. It equals step 3.

Check by a different route: the mean loss per observation is `3.465736 / 4 = 0.866434`, which is the cross-entropy of step 6.

**By hand, every step.** Why the count vector needs a factor. `n!`, read "n factorial", counts orders of `n` distinct objects: choose the first in `n` ways, the next in `n−1` ways, down to one way. Thus `4! = 4 × 3 × 2 × 1 = 24`. Define `0! = 1`: there is one empty ordering.

1. Temporarily mark the three copies of label 1 as different objects. Along with the single label 2 there are `4! = 24` orders.
2. Erase the marks. For each visible order, the three copies of label 1 can exchange their marks in `3! = 6` ways without changing the visible record. Label 2 contributes `1! = 1` way; the absent label contributes `0! = 1`.
3. Divide out those repeats: `4!/(3! 1! 0!) = 24/(6 × 1 × 1) = 4` distinct records. They are `1112`, `1121`, `1211` and `2111`, a separate count that checks the result.
4. Under the iid model all four records have the same probability `1/32`. Their events are disjoint, so the count-vector probability is their sum, `4 × 1/32 = 1/8`. For general counts the same argument divides `n!` by each within-label factor `n_i!`, giving `n!/(∏_i n_i!)`.

**In Python, line by line.** Plain Python with exact fractions for the likelihood.

<!-- run:072-15 -->
```python
import math
from fractions import Fraction as F

record = [0, 0, 1, 0]                 # four observed labels, in the order they arrived
q = [F(1, 2), F(1, 4), F(1, 4)]       # one fixed prediction law for every draw

likelihood = F(1)
total_loss = 0.0
for step, label in enumerate(record, start=1):
    likelihood = likelihood * q[label]
    loss = -math.log(q[label])
    total_loss = total_loss + loss
    print(f"draw {step}: label {label}, q = {q[label]}, likelihood so far = {likelihood}, "
          f"loss = {loss:.6f}, loss so far = {total_loss:.6f}")

n = len(record)
counts = [record.count(label) for label in range(len(q))]
p_hat = [F(c, n) for c in counts]
cross_entropy = sum(float(w) * -math.log(q_i) for w, q_i in zip(p_hat, q) if w > 0)
print("counts:", counts, " empirical law:", ", ".join(str(w) for w in p_hat))
print(f"-ln(likelihood) = {-math.log(likelihood):.6f}")
print(f"n * H(p_hat, q) = {n} * {cross_entropy:.6f} = {n * cross_entropy:.6f}")
print(f"5 * ln 2        = {5 * math.log(2):.6f}")
print(f"mean loss per draw = {total_loss / n:.6f} = H(p_hat, q)")

orders = math.factorial(n) // math.prod(math.factorial(c) for c in counts)
print("orders with the same counts:", orders, " count-vector likelihood:", orders * likelihood)
best = math.prod(w ** c for w, c in zip(p_hat, counts) if c > 0)
print("likelihood at q = p_hat:", best, "=", round(float(best), 6), " against", likelihood, "=", float(likelihood))
```
<!-- out:072-15 -->
```text
draw 1: label 0, q = 1/2, likelihood so far = 1/2, loss = 0.693147, loss so far = 0.693147
draw 2: label 0, q = 1/2, likelihood so far = 1/4, loss = 0.693147, loss so far = 1.386294
draw 3: label 1, q = 1/4, likelihood so far = 1/16, loss = 1.386294, loss so far = 2.772589
draw 4: label 0, q = 1/2, likelihood so far = 1/32, loss = 0.693147, loss so far = 3.465736
counts: [3, 1, 0]  empirical law: 3/4, 1/4, 0
-ln(likelihood) = 3.465736
n * H(p_hat, q) = 4 * 0.866434 = 3.465736
5 * ln 2        = 3.465736
mean loss per draw = 0.866434 = H(p_hat, q)
orders with the same counts: 4  count-vector likelihood: 1/8
likelihood at q = p_hat: 27/256 = 0.105469  against 1/32 = 0.03125
```

Line by line:

- `record = [0, 0, 1, 0]` is the ordered record. Python counts labels from 0, so the hand example's labels 1, 1, 2, 1 are 0, 0, 1, 0 here.
- `likelihood = likelihood * q[label]` multiplies in the probability of one more observation. `q[label]` is **indexing**: it picks the entry of `q` at position `label`.
- `loss = -math.log(q[label])` is the surprise of this observation; `total_loss` accumulates the sum.
- `counts = [record.count(label) for label in range(len(q))]` counts how often each label occurs. `p_hat = [F(c, n) for c in counts]` divides by `n`.
- `cross_entropy = sum(float(w) * -math.log(q_i) for w, q_i in zip(p_hat, q) if w > 0)` is `H(p̂, q)` with the zero-weight label skipped.
- `orders = math.factorial(n) // math.prod(math.factorial(c) for c in counts)` is the number of different orders with the same counts, `4!/(3! 1! 0!) = 4`. Multiplying the ordered likelihood by it gives the likelihood of the count vector.
- `best = math.prod(w ** c for w, c in zip(p_hat, counts) if c > 0)` is the likelihood when the model equals the empirical distribution.

Read the output. The likelihood shrinks `1/2, 1/4, 1/16, 1/32` while the running loss grows `0.693147, 1.386294, 2.772589, 3.465736`: each multiplication of the likelihood is one addition to the loss. The three lines `-ln(likelihood)`, `n * H(p_hat, q)` and `5 * ln 2` all print `3.465736`. The count-vector likelihood is `1/8`, four times the ordered one. At `q = p̂` the likelihood is `27/256 ≈ 0.105469`, larger than `1/32 = 0.03125`: the empirical distribution makes the record more probable than the model did, as Gibbs' inequality requires.

#### Idea 2: the loss of a language model on a batch of three tokens, four ways

**Say it aloud.** A **token** is one unit of text for a model (a word piece or a character); the **vocabulary** is the list of all tokens, of size `V`. At each position the model outputs `V` logits, and softmax turns them into a predicted distribution over the next token. Read the loss `−(1/n) Σ_t ln q_t(y_t)` as "minus one over n times the sum over positions t of the natural log of q t at y t". By meaning: "at each position, look up the probability the model gave to the token that came next; take minus its logarithm; average over the positions". Say "the loss is the mean negative log-probability of the correct token". Do not say "the loss is the fraction of wrong predictions": that is the error rate, a different quantity.

**How to think about it.** First state why multiplication still works when tokens depend on earlier tokens. Let `Q` denote the model's law for a sequence, and write `q_t(y_t) = Q(Y_t = y_t | Y₁ = y₁, …, Y_(t−1) = y_(t−1))`. The vertical bar means "given the preceding tokens". The conditional-probability product rule from lesson 052 gives `Q(A ∩ B) = Q(A)Q(B | A)` when `Q(A) > 0`. Apply it repeatedly. For three tokens:

1. `Q(y₁,y₂,y₃) = Q(y₁,y₂)Q(y₃ | y₁,y₂)`. Split off the last token.
2. `Q(y₁,y₂) = Q(y₁)Q(y₂ | y₁)`. Split the prefix again.
3. Substitute: `Q(y₁,y₂,y₃) = Q(y₁)Q(y₂ | y₁)Q(y₃ | y₁,y₂) = ∏_(t=1)^3 q_t(y_t)`. Read the last expression as "the product of the three conditional probabilities". No independence assumption is needed.
4. For positive factors, minus the logarithm turns this product into the sum of the three losses. Divide by three to get the mean. Exact finite-logit softmax gives positive factors; if a model assigns zero probability to an observed token, the sequence probability is zero and its loss is infinite.

This sequence interpretation assumes the rows are successive predictions conditioned on the observed prefix. A batch can also contain positions from unrelated sequences; its mean per-position loss is still defined, but its rows need not form one sequence. Now compare with Idea 1.

1. *What is the same?* The loss is still a total surprise divided by the number of observations, and it is still minus the logarithm of the probability the model gave to the whole observed sequence, divided by `n`.
2. *What is different?* In Idea 1 one fixed `q` predicted every draw. A language model conditions `q_t` on the context at each position. Predictions can differ across contexts. With fixed parameters and deterministic prediction, identical model inputs give identical predictions, even if their observed next tokens differ.
3. *Where is the cross-entropy?* At each position the target is one-hot: probability 1 on the token `y_t` that occurred. The cross-entropy of a one-hot target against `q_t` has one term: `1 × (−ln q_t(y_t))`. Every other label has weight 0. The batch loss is the average of these per-position cross-entropies.
4. *What are the shapes?* Logits: `n` rows (positions) and `V` columns (tokens). Targets: `n` whole numbers, each a column index. Loss: one number.
5. *What is the lower bound?* Each one-hot target has entropy 0, so every position's loss and their mean are at least 0. Zero is the batch infimum only if the allowed model can make all observed target probabilities approach 1 simultaneously. Shared parameters or conflicting labels for the same context can prevent this. On new text the expected loss is bounded by the population's conditional entropy, averaged over the same contexts; a finite sample mean can lie below that bound on the expectation.

**By hand, every step.** A zero bound for each target need not be the batch infimum. Take two occurrences of exactly the same model input, one followed by label 0 and one by label 1. A deterministic model must use the same prediction `q = (a, 1−a)` for both, with `0 < a < 1`.

1. The first position's loss is `−ln a`; the second's is `−ln(1−a)`.
2. Their mean is `L(a) = −(1/2)ln a − (1/2)ln(1−a) = −(1/2)ln[a(1−a)]`. (Log of a product.)
3. Complete the square: `a(1−a) = a − a² = 1/4 − (a−1/2)² ≤ 1/4`. (A square is nonnegative.)
4. The logarithm is increasing, so `ln[a(1−a)] ≤ ln(1/4)`. Multiply by `−1/2` and reverse the inequality: `L(a) ≥ −(1/2)ln(1/4) = ln 2`.
5. Equality occurs at `a = 1/2`, where the square is zero. Logits `(0, 0)` give this prediction. The batch has an attained positive minimum, `ln 2 ≈ 0.693147` nats, although both one-hot targets have entropy zero.

Check by another route: group the observations by their shared context. Its empirical next-label law is `(1/2, 1/2)`, so the mean is `H((1/2,1/2), q)`, whose minimum is `ln 2` by Gibbs.

Smoothing does not remove the shared-input constraint. With `ε = 0.1` on two classes, the targets become `(0.95, 0.05)` and `(0.05, 0.95)`. Their average is still `(1/2, 1/2)`, so the mean loss against a shared `q` is the same `L(a)`. Each target has entropy about 0.198515 nats, yet the minimum batch loss remains about 0.693147 nats. For general per-position targets `t_t`, averaging the decomposition gives `mean H(t_t,q_t) = mean H(t_t) + mean D(t_t∥q_t)`. Say: "the mean target entropy is a lower bound; equality needs every divergence to be zero at the same model parameters." Thus a shared model attains this bound only if it can match every target simultaneously.

**In Python, line by line.** Predict which shared probability gives the smallest mean, with and without smoothing.

<!-- run:072-26 -->
```python
import math

hard_targets = [[1.0, 0.0], [0.0, 1.0]]
eps = 0.1
smooth_targets = [[(1 - eps) * x + eps / 2 for x in t] for t in hard_targets]


def cross_entropy(target, prediction):
    return sum(-x * math.log(y) for x, y in zip(target, prediction) if x > 0)


print("same context twice; labels 0 and 1")
print("  a     mean hard loss   mean smoothed loss")
for a in (0.25, 0.5, 0.75):
    q = [a, 1 - a]  # the same prediction must serve both positions
    hard = sum(cross_entropy(t, q) for t in hard_targets) / 2
    smooth = sum(cross_entropy(t, q) for t in smooth_targets) / 2
    print(f"{a:.2f}    {hard:.6f}         {smooth:.6f}")
print(f"each hard target's entropy = {cross_entropy(hard_targets[0], hard_targets[0]):.6f}")
print(f"each smoothed target's entropy = {cross_entropy(smooth_targets[0], smooth_targets[0]):.6f}")
print(f"best shared prediction (1/2, 1/2): mean loss = {math.log(2):.6f}")
```
<!-- out:072-26 -->
```text
same context twice; labels 0 and 1
  a     mean hard loss   mean smoothed loss
0.25    0.836988         0.836988
0.50    0.693147         0.693147
0.75    0.836988         0.836988
each hard target's entropy = 0.000000
each smoothed target's entropy = 0.198515
best shared prediction (1/2, 1/2): mean loss = 0.693147
```

`hard_targets` records the two conflicting one-hot targets. `smooth_targets` applies the same mixture to each. `cross_entropy` skips zero target weights before taking a logarithm. For each `a`, the loop builds one `q` for both positions and averages their losses. Both mean columns are smallest at `a = 0.5` among these tested values and agree there at 0.693147 nats. The last lines compare this value with each target's entropy. The hand proof establishes the minimum over all allowed `a`, beyond these three checks.

**By hand, every step.** Three positions, a vocabulary of four tokens numbered 0 to 3. The logits are logarithms of whole numbers so that the arithmetic is exact.

| Position | Logits `z` | Correct token |
| --- | --- | --- |
| 1 | `(ln 1, ln 2, ln 4, ln 1)` | 2 |
| 2 | `(ln 4, ln 8, ln 2, ln 2)` | 0 |
| 3 | `(ln 1, ln 10, ln 4, ln 1)` | 0 |

Position 1.

1. Exponentiate the logits: `1, 2, 4, 1`. (`exp(ln a) = a`.)
2. Add: `1 + 2 + 4 + 1 = 8`.
3. Probability of the correct token (token 2, weight 4): `4/8 = 1/2`.
4. Loss: `−ln(1/2) = ln 2 ≈ 0.693147` nats, which is 1 bit.

Position 2.

1. Exponentiate: `4, 8, 2, 2`.
2. Add: `4 + 8 + 2 + 2 = 16`.
3. Probability of the correct token (token 0, weight 4): `4/16 = 1/4`. The model's favourite here is token 1 (weight 8, probability 1/2); it is wrong at this position, and the correct token still received 1/4.
4. Loss: `−ln(1/4) = ln 4 = 2 ln 2 ≈ 1.386294` nats, which is 2 bits.

Position 3.

1. Exponentiate: `1, 10, 4, 1`.
2. Add: `1 + 10 + 4 + 1 = 16`.
3. Probability of the correct token (token 0, weight 1): `1/16`.
4. Loss: `−ln(1/16) = ln 16 = 4 ln 2 ≈ 2.772589` nats, which is 4 bits.

The batch.

1. Sum of the losses: `ln 2 + 2 ln 2 + 4 ln 2 = 7 ln 2 ≈ 7 × 0.6931472 = 4.8520304 ≈ 4.852030` nats. (Seven places of `ln 2` are kept: `7 × 0.693147 = 4.852029`, one off in the last place.) (Collect the multiples of `ln 2`.)
2. Mean: `7 ln 2 / 3 ≈ 4.852030 / 3 ≈ 1.617343` nats per token.
3. In bits: `(1 + 2 + 4)/3 = 7/3 ≈ 2.333333` bits per token.

Check by a different route: the probability the model gave to the whole sequence of three correct tokens is `1/2 × 1/4 × 1/16 = 1/128`. `−ln(1/128) = ln 2⁷ = 7 ln 2`. Divided by 3: the same mean. The loss is "minus the log of the probability of the data, per token", as in Idea 1.

**In Python, line by line.** The same number four ways. The first is the hand formula. The second is plain Python with loops. The third is NumPy on whole arrays. The fourth is `torch.nn.functional.cross_entropy`, PyTorch's built-in loss, which takes the logits and the indices of the correct tokens.

<!-- run:072-16 -->
```python
import math

import numpy as np
import torch
import torch.nn.functional as F

# Three positions of a batch. Four tokens in the vocabulary. One row of scores (logits) per position.
logits = [
    [math.log(1), math.log(2), math.log(4), math.log(1)],
    [math.log(4), math.log(8), math.log(2), math.log(2)],
    [math.log(1), math.log(10), math.log(4), math.log(1)],
]
targets = [2, 0, 0]          # the token that really came next at each position

# 1. By hand: the probabilities worked out on paper in the lesson.
hand_probabilities = [1 / 2, 1 / 4, 1 / 16]
hand = (math.log(2) + math.log(4) + math.log(16)) / 3

# 2. Plain Python: softmax each row, pick the correct token, take minus the log, average.
losses = []
for position, (row, target) in enumerate(zip(logits, targets), start=1):
    weights = [math.exp(value) for value in row]
    total = sum(weights)
    probability = weights[target] / total
    losses.append(-math.log(probability))
    print(f"position {position}: exp(logits) = {[round(w, 6) for w in weights]}, sum = {total:.6f}, "
          f"p(correct) = {probability:.6f}, loss = {-math.log(probability):.6f}")
plain = sum(losses) / len(losses)

# 3. NumPy: the same steps on whole arrays.
Z = np.array(logits)
T = np.array(targets)
log_probabilities = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
picked = log_probabilities[np.arange(len(T)), T]
with_numpy = float(-picked.mean())
print("NumPy picked log-probabilities:", np.round(picked, 6))

# 4. PyTorch's built-in loss.
with_torch = F.cross_entropy(torch.tensor(logits, dtype=torch.float64), torch.tensor(targets)).item()

print(f"by hand, (ln 2 + ln 4 + ln 16) / 3 : {hand:.12f}")
print(f"plain Python                       : {plain:.12f}")
print(f"NumPy                              : {with_numpy:.12f}")
print(f"torch.nn.functional.cross_entropy  : {with_torch:.12f}")
print(f"largest difference among the four  : {max(hand, plain, with_numpy, with_torch) - min(hand, plain, with_numpy, with_torch):.1e}")
print(f"in bits: {hand / math.log(2):.6f}   perplexity = exp(loss) = {math.exp(hand):.6f}")
print(f"geometric mean of p(correct) = {(hand_probabilities[0] * hand_probabilities[1] * hand_probabilities[2]) ** (1 / 3):.6f}"
      f"   1 / perplexity = {1 / math.exp(hand):.6f}")
```
<!-- out:072-16 -->
```text
position 1: exp(logits) = [1.0, 2.0, 4.0, 1.0], sum = 8.000000, p(correct) = 0.500000, loss = 0.693147
position 2: exp(logits) = [4.0, 8.0, 2.0, 2.0], sum = 16.000000, p(correct) = 0.250000, loss = 1.386294
position 3: exp(logits) = [1.0, 10.0, 4.0, 1.0], sum = 16.000000, p(correct) = 0.062500, loss = 2.772589
NumPy picked log-probabilities: [-0.693147 -1.386294 -2.772589]
by hand, (ln 2 + ln 4 + ln 16) / 3 : 1.617343421307
plain Python                       : 1.617343421307
NumPy                              : 1.617343421307
torch.nn.functional.cross_entropy  : 1.617343421307
largest difference among the four  : 2.2e-16
in bits: 2.333333   perplexity = exp(loss) = 5.039684
geometric mean of p(correct) = 0.198425   1 / perplexity = 0.198425
```

Line by line:

- `logits = [...]` is a list of three lists: one row per position, four numbers per row. `targets = [2, 0, 0]` holds the index of the correct token at each position.
- `hand = (math.log(2) + math.log(4) + math.log(16)) / 3` is the hand result: the mean of the three losses found on paper.
- In the plain-Python loop, `enumerate(zip(logits, targets), start=1)` gives the position number, the row of logits and the target together. `weights = [math.exp(value) for value in row]` exponentiates; `total = sum(weights)` adds; `probability = weights[target] / total` picks the correct token's share; `losses.append(-math.log(probability))` stores the loss in a list.
- `plain = sum(losses) / len(losses)` is the mean.
- `Z = np.array(logits)` is a NumPy array with **shape** `(3, 4)`: three rows, four columns. `T = np.array(targets)` has shape `(3,)`.
- `np.exp(Z).sum(axis=1, keepdims=True)` exponentiates every entry and adds along each row. `keepdims=True` keeps the result as a column of shape `(3, 1)`, so that it can be subtracted from every entry of its own row. This automatic matching of shapes is called **broadcasting**.
- `log_probabilities = Z - np.log(...)` is `ln q = z − ln Σ exp(z)`: the logarithm of the softmax, computed without dividing. (`ln(a/b) = ln a − ln b`, and `ln exp(z) = z`.)
- `picked = log_probabilities[np.arange(len(T)), T]` selects one entry per row: row 0 column `T[0]`, row 1 column `T[1]`, row 2 column `T[2]`. `np.arange(3)` is the array `[0, 1, 2]`. This is the lookup "the log-probability of the correct token at each position".
- `with_numpy = float(-picked.mean())` is minus the mean.
- `F.cross_entropy(torch.tensor(logits, dtype=torch.float64), torch.tensor(targets)).item()` gives PyTorch the logits (shape `(3, 4)`) and the targets (shape `(3,)`). It applies the logarithm of softmax, picks the correct entries and averages, the same three steps.
- The last lines print the four values, their largest difference, the loss in bits, the perplexity, and the geometric mean of the three probabilities.

Read the output. The three position lines show the exponentials `[1, 2, 4, 1]`, `[4, 8, 2, 2]`, `[1, 10, 4, 1]`, the sums 8, 16, 16, the probabilities 0.5, 0.25, 0.0625 and the losses 0.693147, 1.386294, 2.772589: the hand steps. NumPy's picked log-probabilities are the negatives of the same three losses. The four answers:

| Method | Mean loss (nats) |
| --- | --- |
| By hand, `(ln 2 + ln 4 + ln 16)/3` | 1.617343421307 |
| Plain Python | 1.617343421307 |
| NumPy | 1.617343421307 |
| `torch.nn.functional.cross_entropy` | 1.617343421307 |

They agree to twelve printed places; the largest difference among them is `2.2e-16`, one rounding step. In bits the loss is exactly `7/3 ≈ 2.333333`.

**Picture.** Look first at the three round markers on the curve. They are the three tokens of the batch: probability 0.5 with loss 0.693, probability 0.25 with loss 1.386, probability 0.0625 with loss 2.773. The horizontal axis is the probability the model gave to the correct token; the vertical axis is the loss of that token in nats. The curve is `−ln p`: it is 0 at `p = 1` and rises steeply as `p` falls toward 0. The dashed horizontal line is the mean of the three losses, 1.617 nats, and the diamond on it marks where that line meets the curve, at `p = 0.198`: a model that gave *every* token probability 0.198 would have the same mean loss. The dotted line is the loss `ln 20 ≈ 2.996`, with the square at `p = 1/20`. Conclude: one badly predicted token (the left marker) pulls the mean up more than a well predicted token pulls it down, because the curve is steep on the left and flat on the right.

![Curve of loss in nats against the probability given to the correct token, with three marked tokens, a dashed line at their mean loss of 1.617 nats and a dotted line at the loss ln 20](../../figures/072_loss_vs_prob.png)

#### Idea 3: perplexity is `exp` of the loss

**Say it aloud.** Read `PPL = exp(L̄)` as "perplexity equals e to the L bar", where `L̄` is the mean loss in nats per token. With the loss in bits, `PPL = 2^(loss in bits)`; it is the same number. By meaning: "the number of equally likely choices that would produce the same average loss". For "perplexity 20", say: "the model has the same average log loss as a predictor that gives probability one twentieth to each observed token". Equivalently: "the geometric mean of the probabilities it gave to the correct tokens is one twentieth". Do not say "the model is right one time in twenty": perplexity is not an accuracy. Do not say "the model considers 20 tokens at each step": it is an average over positions; at some positions the model may be nearly certain and at others it may be spread over thousands of tokens.

**How to think about it.** Ask these questions in order.

1. *Why exponentiate?* A loss of 2.996 nats is hard to picture. Undo the logarithm and it becomes a count.
2. *What anchors the scale?* The uniform model. If a model spreads its probability evenly over `k` tokens and the correct one is among them, each token's loss is `ln k` and the perplexity is `exp(ln k) = k`. So perplexity `k` means "the same loss as a uniform choice among `k`".
3. *What are its limits?* Perplexity 1 means loss 0: the model gave probability 1 to every correct token. That is the lower limit. A model that predicts uniformly over the vocabulary has perplexity `V`, the vocabulary size. That is a benchmark, not an upper limit: there is no upper limit. A confidently wrong model can have perplexity far above `V`. If it gives probability `10⁻⁶` to every correct token, its loss is `ln(10⁶) ≈ 13.815511` nats and its perplexity is `1,000,000`, far above `V = 37000`; Problem 6 below prints a perplexity of 3,893,161.7 for `V = 37000`. If it gives probability 0 to a correct token, the loss and the perplexity are `+∞`.
4. *What kind of average is inside?* `exp` of a mean of logarithms is a **geometric mean**: `exp((1/n) Σ ln(1/p_t)) = (∏ 1/p_t)^(1/n)`. So perplexity is the geometric mean of `1/p(correct)`, and `1/PPL` is the geometric mean of `p(correct)`.
5. *What depends on the unit?* The number changes with the unit of text. Perplexity per character, per word piece and per word are different numbers for the same model and text. Always state the unit.
6. *What is it not?* Not linear. Going from perplexity 8 to 4 and from 4 to 2 are the same improvement: one bit per token each time.

**By hand, every step.** Perplexity of the three-token batch.

1. Mean loss: `7 ln 2 / 3` nats. (From Idea 2.)
2. Exponentiate: `exp(7 ln 2 / 3) = (exp(ln 2))^(7/3) = 2^(7/3)`. (`exp(a × b) = (exp a)^b`.)
3. `2^(7/3) = 2² × 2^(1/3) ≈ 4 × 1.259921 = 5.039684`. (`7/3 = 2 + 1/3`; the cube root of 2 is about 1.259921.)
4. Perplexity `≈ 5.04`.

Check by a different route: the geometric mean. The product of the three probabilities is `1/128`. Its cube root is `1/128^(1/3) ≈ 1/5.039684 ≈ 0.198425`. One over that is `5.039684`. The same.

"Perplexity 20" worked backwards.

1. `PPL = 20` means `exp(L̄) = 20`.
2. Take the natural log of both sides: `L̄ = ln 20 ≈ 2.995732` nats per token.
3. In bits: `log₂ 20 = ln 20 / ln 2 ≈ 2.9957323 / 0.6931472 ≈ 4.321928` bits per token. (Seven places are kept: with six-place inputs, `2.995732 / 0.693147 ≈ 4.3219288`, which rounds to `4.321929`, one off in the last place.)
4. Geometric mean of the probability of the correct token: `1/20 = 0.05`.

So "perplexity 20" compares average log losses; it does not describe the model's own uncertainty. For example, a two-label model `q = (0.05, 0.95)` evaluated on the first label has loss `−ln 0.05 = ln 20 ≈ 2.995732` nats and perplexity 20. Yet its predictive entropy is `H(q) = −0.05 ln 0.05 − 0.95 ln 0.95 ≈ 0.198515` nats. It is confident in the wrong label. The check after Problem 3 prints both quantities.

**In Python, line by line.** Plain Python.

<!-- run:072-17 -->
```python
import math

for k in (1, 2, 20, 37000):
    loss = math.log(k)
    print(f"uniform over {k:5d} tokens: loss = ln {k} = {loss:.6f} nats, perplexity = {math.exp(loss):.6f}")

print(f"perplexity 20 means: mean loss = ln 20 = {math.log(20):.6f} nats = {math.log2(20):.6f} bits per token")

confident = [0.9] * 99 + [1e-6]
losses = [-math.log(p) for p in confident]
mean_loss = sum(losses) / len(losses)
print(f"99 tokens at p = 0.9 and one at p = 1e-6: mean loss = {mean_loss:.6f}, perplexity = {math.exp(mean_loss):.6f}")
print(f"  the one bad token contributes {losses[-1] / sum(losses):.1%} of the total loss")

steady = [1 / 20] * 100
mixed = [1.0] * 50 + [1 / 400] * 50
for name, probabilities in (("always 1/20", steady), ("half certain, half 1/400", mixed)):
    mean_loss = sum(-math.log(p) for p in probabilities) / len(probabilities)
    mean_probability = sum(probabilities) / len(probabilities)
    print(f"{name:25s}: perplexity = {math.exp(mean_loss):.4f}, arithmetic mean of p(correct) = {mean_probability:.5f}")

per_token_perplexities = [math.exp(-math.log(p)) for p in (1 / 2, 1 / 4, 1 / 16)]
print("wrong: mean of per-token perplexities =", sum(per_token_perplexities) / 3)
print("right: exp of the mean loss           =", round(math.exp((math.log(2) + math.log(4) + math.log(16)) / 3), 6))
```
<!-- out:072-17 -->
```text
uniform over     1 tokens: loss = ln 1 = 0.000000 nats, perplexity = 1.000000
uniform over     2 tokens: loss = ln 2 = 0.693147 nats, perplexity = 2.000000
uniform over    20 tokens: loss = ln 20 = 2.995732 nats, perplexity = 20.000000
uniform over 37000 tokens: loss = ln 37000 = 10.518673 nats, perplexity = 37000.000000
perplexity 20 means: mean loss = ln 20 = 2.995732 nats = 4.321928 bits per token
99 tokens at p = 0.9 and one at p = 1e-6: mean loss = 0.242462, perplexity = 1.274383
  the one bad token contributes 57.0% of the total loss
always 1/20              : perplexity = 20.0000, arithmetic mean of p(correct) = 0.05000
half certain, half 1/400 : perplexity = 20.0000, arithmetic mean of p(correct) = 0.50125
wrong: mean of per-token perplexities = 7.123456789005333
right: exp of the mean loss           = 5.039684
```

Line by line:

- The first loop computes the loss and perplexity of a uniform model over `k` tokens for four sizes.
- `confident = [0.9] * 99 + [1e-6]` builds a list of 100 probabilities: 99 copies of 0.9 and one of `10⁻⁶`. `+` joins two lists.
- `losses = [-math.log(p) for p in confident]` turns each into a loss; `mean_loss` averages them; `math.exp(mean_loss)` is the perplexity.
- `losses[-1] / sum(losses)` is the share of the total loss that comes from the last token. The index `-1` means "the last entry". The format `:.1%` prints a fraction as a percentage with one decimal.
- `steady` is 100 tokens each predicted with probability `1/20`. `mixed` is 50 tokens predicted with probability 1 and 50 with probability `1/400`.
- The loop over the two prints the perplexity and the ordinary (arithmetic) mean of the probabilities.
- The last two lines compare a wrong recipe (average the per-token perplexities) with the right one (exponentiate the mean loss) on the three-token batch.

Read the output. Uniform over `k` tokens gives perplexity `k` on every row: 1, 2, 20, 37000. Perplexity 20 is `2.995732` nats or `4.321928` bits per token. The 100-token example has mean loss `0.242462` and perplexity `1.274383`, and the single badly predicted token supplies `57.0%` of the total loss. The two models "always 1/20" and "half certain, half 1/400" both have perplexity `20.0000`, while the arithmetic means of their probabilities are `0.05000` and `0.50125`: the same perplexity can come from a steady model and from one that is certain half the time and very wrong the other half. The wrong recipe gives `7.33`; the right one gives `5.039684`.

**Common mistake.** Averaging perplexities. Per-token perplexities of the batch are 2, 4 and 16; their mean is 7.33, which is not the batch perplexity 5.04. The same error appears when a loss is averaged per batch and the batches have different numbers of tokens, or when perplexities of several test files are averaged. How to notice: a perplexity that changes when you change the batch size. The repair: add up the losses of all tokens in nats, divide once by the total number of tokens, and exponentiate once at the end.

**Why a researcher cares.** This is the number on the vertical axis of every language-model training curve. [Transformer line by line 6, section 6.4](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#64-cross-entropy-for-one-position-then-the-average) computes it position by position on the tutorial's tiny model and checks it against `F.cross_entropy`; [Math 4A section 4A.25](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md#4a25-checking-one-example-against-pytorch) does the check for one example and [section 4A.27](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md#4a27-perplexity-the-effective-number-of-choices) introduces perplexity as "the effective number of equally likely choices"; [Chapter 16 section 16.7](../../../tutorial/16_probability_and_information_theory.md#167-perplexity-precisely) treats the unit problem and reports the Transformer paper's perplexity of 4.92 per word piece. In the repository's GPU training script the loss is this exact call: `code/train_gpu.py` line 189 is `loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())`, where `flatten` reshapes the logits to "one row per position" and the targets to "one index per position", the shapes used above. Three things go wrong in practice when this is misunderstood: padding positions are averaged in and the loss looks better than it is; perplexities with different units (per word piece against per word) are compared; and a single near-zero probability, which the steep left end of the curve turns into a very large loss, is mistaken for a general failure of the model.

## Python: make support branches explicit

The function below accepts exact Fraction laws, verifies their normalization, skips zero p weights, and checks missing q support **before** taking a log. The finite outputs are rounded six-place displays from floating-point logs. Support and normalization checks are exact; displayed log values are not certified exact digits.

```python
from fractions import Fraction as F
from math import inf, log

def information(p, q):
    for law in (p, q):
        if not law or any(x < 0 for x in law) or sum(law) != 1:
            raise ValueError("invalid probability law")
    if len(p) != len(q):
        raise ValueError("different alphabets")
    h = sum(-float(x)*log(float(x)) for x in p if x > 0)
    if any(x > 0 and y == 0 for x, y in zip(p, q)):
        return h, inf, inf
    ce = sum(-float(x)*log(float(y)) for x, y in zip(p, q) if x > 0)
    kl = sum(float(x)*(log(float(x))-log(float(y)))
             for x, y in zip(p, q) if x > 0)
    return h, ce, kl

cases = {
    "dyadic vs uniform": ([F(1,2), F(1,4), F(1,4)], [F(1,3)]*3),
    "wasted support": ([F(1,2), F(1,2), F(0)], [F(1,4), F(1,4), F(1,2)]),
    "missing support": ([F(1,2), F(1,2), F(0)], [F(1), F(0), F(0)]),
    "reverse direction": ([F(1), F(0), F(0)], [F(1,2), F(1,2), F(0)]),
    "zero-zero skipped": ([F(1), F(0)], [F(1), F(0)]),
}
for name, (p, q) in cases.items():
    h, ce, kl = information(p, q)
    print(name, "H CE KL", *(f"{x:.6f}" for x in (h, ce, kl)))
try:
    log(0.0)
except ValueError:
    print("naive log zero rejected")
try:
    information([F(1,2), F(1,4)], [F(1,2), F(1,2)])
except ValueError:
    print("unnormalized law rejected")
```

Expected output:

```text
dyadic vs uniform H CE KL 1.039721 1.098612 0.058892
wasted support H CE KL 0.693147 1.386294 0.693147
missing support H CE KL 0.693147 inf inf
reverse direction H CE KL 0.000000 0.693147 0.693147
zero-zero skipped H CE KL 0.000000 0.000000 0.000000
naive log zero rejected
unnormalized law rejected
```

Subtracting log values rather than forming p_i/q_i avoids an unnecessary ratio-range hazard, but it does not make this example an all-range library. Converting an extremely small positive Fraction to float can underflow to zero and invalidate the finite calculation. The chosen bounded fractions avoid that issue. A general implementation needs an explicit representation and range contract. An exactly positive finite-logit probability can likewise round to stored zero; that numerical zero is not an exact support statement about the finite real logits. The next stable lesson computes log probabilities directly for that reason.

### Step by step: reading the `information` function line by line

The section above gives one function that returns entropy, cross-entropy and KL divergence, with every zero case handled before a logarithm is taken. This part reads it line by line, then runs a traced copy that prints one line per decision.

**Say it aloud.** Read `def information(p, q):` as "define information of p and q". Read `if any(x > 0 and y == 0 for x, y in zip(p, q)):` as "if, for any pair x, y taken from p and q together, x is greater than zero and y equals zero". By meaning: "if some outcome can happen and the prediction calls it impossible". Read `return h, inf, inf` as "return h, infinity, infinity": the function hands back three values at once.

**How to think about it.** Ask of any function that computes these quantities:

1. *What does it accept?* Two lists of exact fractions of the same length.
2. *What does it refuse?* An empty list, a negative entry, a list that does not sum to exactly 1, lists of different lengths. Each raises a `ValueError` and nothing is computed.
3. *In what order does it decide?* Validate first. Then entropy, skipping zeros of `p`. Then the support test. Only then any logarithm of `q`.
4. *Why exact fractions for the input?* So that "sums to 1" and "equals 0" are exact questions. With floats, `0.7 + 0.2 + 0.1 == 1.0` is false, as the snippet shows, and a correct distribution would be rejected.
5. *Where does it stop being exact?* At `float(x)` and `log(...)`. The six printed digits are rounded values of floating-point results.

The original function, line by line:

- `from fractions import Fraction as F` and `from math import inf, log` import the exact fraction type, the float value for infinity, and the natural logarithm.
- `for law in (p, q):` runs the validity test once for `p` and once for `q`.
- `if not law or any(x < 0 for x in law) or sum(law) != 1:` has three tests joined by `or`. `not law` is true for an empty list. `any(x < 0 for x in law)` is true if some entry is negative. `sum(law) != 1` is true if the entries do not add to exactly 1. If any of the three is true, the next line runs.
- `raise ValueError("invalid probability law")` stops the function with an error.
- `if len(p) != len(q): raise ValueError("different alphabets")` refuses two lists of different lengths.
- `h = sum(-float(x)*log(float(x)) for x in p if x > 0)` is the entropy in nats. `if x > 0` is the support rule: a zero entry never reaches `log`. For the law `(1, 0, 0)` the only term is `-1.0 * log(1.0)`, which is the float `-0.0`; printed with six places on its own it would show `-0.000000`, the minus-zero display warned about in the first snippet. Here it does not, because `sum` starts from the integer `0`, and `0 + (-0.0)` is `0.0` without a sign. That is why the "reverse direction" and "zero-zero skipped" rows print `0.000000`.
- `if any(x > 0 and y == 0 for x, y in zip(p, q)): return h, inf, inf` is the infinite branch. It comes *before* the two lines that take logarithms of `q`.
- `ce = sum(-float(x)*log(float(y)) for x, y in zip(p, q) if x > 0)` is the cross-entropy: weight `x` from `p`, logarithm of `y` from `q`, only where `x > 0`.
- `kl = sum(float(x)*(log(float(x))-log(float(y))) for x, y in zip(p, q) if x > 0)` is the divergence as a difference of logarithms.
- `return h, ce, kl` returns the three values as a **tuple**, an ordered group; the caller unpacks it with `h, ce, kl = information(p, q)`.
- `cases = {...}` is a **dictionary**: it maps each name (a piece of text) to a pair of lists. `for name, (p, q) in cases.items():` walks through the names and their pairs.
- `print(name, "H CE KL", *(f"{x:.6f}" for x in (h, ce, kl)))` prints the three values with six decimals; the `*` spreads the three formatted pieces into three separate arguments of `print`.
- The two `try` blocks show the two refusals: Python's own `log(0.0)` raises `ValueError`, and a list that sums to `3/4` is rejected by the function.

**In Python, line by line.** A traced copy of the function: the same decisions in the same order, with a printed line at each one. Plain Python.

<!-- run:072-18 -->
```python
from fractions import Fraction as F
from math import inf, log


def information_traced(p, q):
    """The lesson's function with one printed line per decision, so every branch is visible."""
    for law in (p, q):
        if not law or any(x < 0 for x in law) or sum(law) != 1:
            raise ValueError("invalid probability law")
    if len(p) != len(q):
        raise ValueError("different alphabets")
    h = 0.0
    for i, x in enumerate(p):
        if x > 0:
            h = h + -float(x) * log(float(x))
            print(f"  entropy: label {i} has p = {x}, adds {-float(x) * log(float(x)):.6f}")
        else:
            print(f"  entropy: label {i} has p = 0, skipped before any log is taken")
    for i, (x, y) in enumerate(zip(p, q)):
        if x > 0 and y == 0:
            print(f"  support check: label {i} has p = {x} > 0 and q = 0, so CE and KL are +inf; no log(0) is taken")
            return h, inf, inf
    print("  support check: q is positive wherever p is positive")
    ce = 0.0
    kl = 0.0
    for i, (x, y) in enumerate(zip(p, q)):
        if x > 0:
            ce = ce + -float(x) * log(float(y))
            kl = kl + float(x) * (log(float(x)) - log(float(y)))
            print(f"  label {i}: p = {x}, q = {y}, CE term {-float(x) * log(float(y)):.6f}, "
                  f"KL term {float(x) * (log(float(x)) - log(float(y))):+.6f}")
    return h, ce, kl


for name, p, q in (
    ("wasted support", [F(1, 2), F(1, 2), F(0)], [F(1, 4), F(1, 4), F(1, 2)]),
    ("missing support", [F(1, 2), F(1, 2), F(0)], [F(1), F(0), F(0)]),
):
    print(name)
    h, ce, kl = information_traced(p, q)
    print(f"  result: H = {h:.6f}, CE = {ce:.6f}, KL = {kl:.6f}")

print("exact tests that floats would get wrong:")
print("  F(7, 10) + F(2, 10) + F(1, 10) == 1:", F(7, 10) + F(2, 10) + F(1, 10) == 1)
print("  0.7 + 0.2 + 0.1 == 1.0             :", 0.7 + 0.2 + 0.1 == 1.0, " (the float sum is", repr(0.7 + 0.2 + 0.1) + ")")
```
<!-- out:072-18 -->
```text
wasted support
  entropy: label 0 has p = 1/2, adds 0.346574
  entropy: label 1 has p = 1/2, adds 0.346574
  entropy: label 2 has p = 0, skipped before any log is taken
  support check: q is positive wherever p is positive
  label 0: p = 1/2, q = 1/4, CE term 0.693147, KL term +0.346574
  label 1: p = 1/2, q = 1/4, CE term 0.693147, KL term +0.346574
  result: H = 0.693147, CE = 1.386294, KL = 0.693147
missing support
  entropy: label 0 has p = 1/2, adds 0.346574
  entropy: label 1 has p = 1/2, adds 0.346574
  entropy: label 2 has p = 0, skipped before any log is taken
  support check: label 1 has p = 1/2 > 0 and q = 0, so CE and KL are +inf; no log(0) is taken
  result: H = 0.693147, CE = inf, KL = inf
exact tests that floats would get wrong:
  F(7, 10) + F(2, 10) + F(1, 10) == 1: True
  0.7 + 0.2 + 0.1 == 1.0             : False  (the float sum is 0.9999999999999999)
```

Line by line (only what differs from the original):

- The entropy is computed in an explicit `for` loop so that each label can print either its contribution or the message "skipped before any log is taken".
- The support test is an explicit loop that prints which label triggers the infinite branch and then returns.
- The cross-entropy and divergence are accumulated in one loop that prints both terms for each label. The format `:+.6f` prints the sign of the KL term, so negative terms would be visible.
- The last two lines compare an exact sum of fractions with the same sum in floats.

Read the output. "Wasted support": label 2 is skipped in the entropy; the support test passes; each of the two supported labels adds `0.693147` to the cross-entropy and `+0.346574` to the divergence; the result is `H = 0.693147, CE = 1.386294, KL = 0.693147`, the original's second output row. "Missing support": the entropy is the same; the support test stops at label 1 (`p = 1/2 > 0` and `q = 0`) and returns infinity for both, the original's third row; no logarithm of `q` is ever taken. The last lines: the fractions `7/10 + 2/10 + 1/10` equal 1 exactly, and the floats `0.7 + 0.2 + 0.1` give `0.9999999999999999`, so an exact test `== 1.0` on floats would reject a valid distribution.

**Common mistake.** Reordering the two tests "to make the code shorter": computing `log(float(y))` for every label first and filtering afterwards. For the "missing support" case that calls `log(0.0)`, which raises `ValueError: math domain error` (the real message is in the output of the log-inequality snippet earlier in this lesson) before any filter runs. The repair is the order in the original: decide which labels count, then decide whether the answer is infinite, then take logarithms.

**Why a researcher cares.** Loss functions in real libraries make the same decisions, usually silently. PyTorch's `cross_entropy` takes logits and computes log-probabilities from them directly; lesson 073 builds that computation and shows how it avoids the logarithm of a stored zero. When you write a metric yourself (a divergence between two histograms of model outputs, for instance), these are the branches you must write, and the test cases in the dictionary above (direction, wasted mass, missing support, zero-zero) are the ones your tests should contain.

## Python: likelihood and an approaching boundary

Predict the rational likelihoods and the loss relation before executing.

```python
from fractions import Fraction as F
from math import log

counts = (3, 1, 0)
n = sum(counts)
q = (F(1,2), F(1,4), F(1,4))
empirical = tuple(F(c, n) for c in counts)
likelihood = F(1)
for prob, count in zip(q, counts):
    if count:
        likelihood *= prob**count
ce = -sum(float(p)*log(float(prob))
          for p, prob in zip(empirical, q) if p > 0)
print("empirical", *(str(p) for p in empirical))
print("ordered likelihood", likelihood)
print("negative log likelihood", f"{-log(float(likelihood)):.6f}")
print("n times cross entropy", f"{n*ce:.6f}")
mle_likelihood = empirical[0]**3 * empirical[1]
print("closed simplex likelihood", mle_likelihood)
for epsilon in (F(1,2), F(1,4), F(1,16)):
    # Direct binary family q=(1-epsilon,epsilon), target p=(1,0).
    gap = -log(float(1-epsilon))
    print("positive epsilon", str(epsilon), "loss gap", f"{gap:.6f}")
```

Expected output:

```text
empirical 3/4 1/4 0
ordered likelihood 1/32
negative log likelihood 3.465736
n times cross entropy 3.465736
closed simplex likelihood 27/256
positive epsilon 1/2 loss gap 0.693147
positive epsilon 1/4 loss gap 0.287682
positive epsilon 1/16 loss gap 0.064539
```

These finitely many positive gaps illustrate the exact proved limit. They neither prove the limit by sampling nor exhibit an attained finite-logit optimum.

### Step by step: the likelihood code, and a gap that shrinks and is never zero

The section above runs the worked record and then prints the loss gap `−ln(1−ε)` for three values of `ε`. The first half of that code was walked in the earlier part "from likelihood to the loss of a language model". This part reads the remaining lines and then pushes `ε` far smaller, to the point where floating-point arithmetic can no longer tell the gap from zero.

**Say it aloud.** Read `likelihood *= prob**count` as "likelihood gets likelihood times prob to the power count". `*=` is "multiply the name on the left by the value on the right and store the result". Read `gap = -log(float(1-epsilon))` as "gap gets minus the natural log of one minus epsilon". By meaning: "the extra loss of predicting `(1−ε, ε)` when the truth is `(1, 0)`".

**How to think about it.** Ask these questions in order.

1. *What is the exact claim?* For every `ε` with `0 < ε < 1` the gap `−ln(1−ε)` is positive, and it tends to 0 as `ε → 0+`. An infimum of 0 that no allowed `ε` reaches.
2. *How large is the gap for small `ε`?* Use the log inequality with `x = 1 − ε`: `ln(1−ε) ≤ −ε`, so the gap is at least `ε`. For small `ε` it is very close to `ε`.
3. *What can a computer show?* Finitely many values. They can illustrate the limit; they cannot prove it.
4. *What can a computer get wrong?* Near `ε = 10⁻¹⁷` the float `1.0 − ε` is stored as exactly `1.0`, and its logarithm is exactly `0.0`. The mathematics says "positive"; the naive computation says "zero".

The original code, the lines not yet walked:

- `counts = (3, 1, 0)` is a **tuple**: like a list, but it cannot be changed after it is made.
- `for prob, count in zip(q, counts): if count: likelihood *= prob**count` multiplies in `q_i^(n_i)` for each label with a positive count. `if count:` is true when `count` is not zero, so a label that was never observed contributes no factor, whatever its `q`.
- `mle_likelihood = empirical[0]**3 * empirical[1]` is `(3/4)³ × (1/4) = 27/256`.
- `for epsilon in (F(1,2), F(1,4), F(1,16)):` runs the last two lines for three exact values of `ε`; the line that starts with `#` is a comment.

**By hand, every step.** The three gaps of the original output.

1. `ε = 1/2`: `1 − ε = 1/2`; gap `= −ln(1/2) = ln 2 ≈ 0.693147`.
2. `ε = 1/4`: `1 − ε = 3/4`; gap `= −ln(3/4) = ln(4/3) = ln 4 − ln 3 ≈ 1.386294 − 1.098612 = 0.287682`.
3. `ε = 1/16`: `1 − ε = 15/16`; gap `= ln(16/15) = ln 16 − ln 15 ≈ 2.772589 − 2.708050 = 0.064539`.
4. Compare each with `ε`: `0.693147 ≥ 0.5`, `0.287682 ≥ 0.25`, `0.064539 ≥ 0.0625`. The gap is above `ε` each time and closer to it as `ε` shrinks, as question 2 predicted.

Check by a different route: the snippet below prints the gap for `ε = 10⁻¹, 10⁻², …`; for small `ε` it should read almost exactly `ε`.

**In Python, line by line.** Plain Python. Two ways to compute the gap: `-math.log(1.0 - eps)`, the direct formula, and `-math.log1p(-eps)`, where `math.log1p(x)` computes `ln(1 + x)` in a way that stays accurate when `x` is tiny.

<!-- run:072-19 -->
```python
import math
from fractions import Fraction as F

print("target p = (1, 0), prediction q = (1 - eps, eps): loss gap = -ln(1 - eps)")
print("   eps       1 - eps as a float      -log(1 - eps)       -log1p(-eps)     shown with 6 places")
for k in (1, 2, 4, 8, 12, 16, 17, 20):
    eps = 10.0 ** (-k)
    one_minus = 1.0 - eps
    naive = 0.0 - math.log(one_minus)
    careful = -math.log1p(-eps)
    print(f"  1e-{k:02d}   {one_minus!r:22}  {naive:18.12e}  {careful:18.12e}  {careful:.6f}")

eps = F(1, 10 ** 17)
print("exactly, 1 - 10^-17 < 1:", 1 - eps < 1)
print("as floats, 1.0 - 1e-17 == 1.0:", 1.0 - 1e-17 == 1.0)
```
<!-- out:072-19 -->
```text
target p = (1, 0), prediction q = (1 - eps, eps): loss gap = -ln(1 - eps)
   eps       1 - eps as a float      -log(1 - eps)       -log1p(-eps)     shown with 6 places
  1e-01   0.9                     1.053605156578e-01  1.053605156578e-01  0.105361
  1e-02   0.99                    1.005033585350e-02  1.005033585350e-02  0.010050
  1e-04   0.9999                  1.000050003333e-04  1.000050003334e-04  0.000100
  1e-08   0.99999999              1.000000010025e-08  1.000000005000e-08  0.000000
  1e-12   0.999999999999          9.999778782804e-13  1.000000000001e-12  0.000000
  1e-16   0.9999999999999999      1.110223024625e-16  1.000000000000e-16  0.000000
  1e-17   1.0                     0.000000000000e+00  1.000000000000e-17  0.000000
  1e-20   1.0                     0.000000000000e+00  1.000000000000e-20  0.000000
exactly, 1 - 10^-17 < 1: True
as floats, 1.0 - 1e-17 == 1.0: True
```

Line by line:

- `eps = 10.0 ** (-k)` is the float `10⁻ᵏ`.
- `one_minus = 1.0 - eps` is the float nearest to `1 − ε`.
- `naive = 0.0 - math.log(one_minus)` is the direct formula. (Written as `0.0 - …` so that a zero result prints without a minus sign.)
- `careful = -math.log1p(-eps)` never forms `1 − ε`, so it does not lose the small number.
- The last column prints the careful value with six decimals, as the lesson's displays do.
- `eps = F(1, 10 ** 17)` is the exact fraction `10⁻¹⁷`; `1 - eps < 1` is tested exactly. The last line makes the same test with floats.

Read the output. Down to `ε = 10⁻⁴` the two columns agree to about twelve digits. At `10⁻⁸` the naive column reads `1.000000010025e-08` and the careful one `1.000000005000e-08`: they differ in the ninth significant digit. At `10⁻¹²` the naive value is wrong in the fifth digit, at `10⁻¹⁶` it is wrong by 11 percent, and from `10⁻¹⁷` on it is exactly `0`. The careful column stays at `ε` (plus a tiny correction) on every row and is positive on every row. The six-decimal display shows `0.000000` from `10⁻⁸` on although the value is positive. The last two lines put the two facts side by side: exactly, `1 − 10⁻¹⁷ < 1` is `True`; as floats, `1.0 - 1e-17 == 1.0` is `True`.

**Common mistake.** Concluding "the loss reached zero" from a printed `0.000000` or from a float that compares equal to `0.0`. Two different effects produce it: a display rounded to six places, and a subtraction `1.0 - eps` that lost `eps`. Neither is an attained minimum. How to notice: print in scientific notation (`:.3e`) and compute small gaps with `log1p`. The repair in practice is to compute losses from log-probabilities and never from probabilities that have already been rounded to 1; lesson 073 does that.

**Why a researcher cares.** Training logs show losses with four or six decimals. With at least two classes, a classification loss printed as `0.0000` on the training set does not establish an exact one-hot prediction. Exact softmax with finite logits assigns positive probability to every class; floating-point computations can round small losses or probabilities to zero. A small one-hot loss requires a large correct-class logit relative to the other logits. The section "A minimum over probabilities can become an infimum over finite logits" above gives the exact statement, and [Transformer line by line 6, section 6.3](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md#63-why-the-code-uses-log-softmax) explains why the model code works with log-softmax and not with probabilities.

## Python: clipping changes the question

With p=(1/2,1/2,0) and q=(1,0,0), exact cross-entropy is infinite. Replacing q by a positive smoothed law gives finite values for a **different** prediction distribution. Renormalize the replacement to retain a probability law, and state what was changed.

```python
from fractions import Fraction as F
from math import log

p = (F(1,2), F(1,2), F(0))
q = (F(1), F(0), F(0))
print("original support mismatch", any(x > 0 and y == 0 for x, y in zip(p, q)))
for floor in (F(1,10), F(1,100)):
    replaced = tuple(max(y, floor) for y in q)
    total = sum(replaced)
    changed = tuple(y/total for y in replaced)
    ce = -sum(float(x)*log(float(y)) for x, y in zip(p, changed) if x > 0)
    print("floor", str(floor), "new law", *(str(y) for y in changed))
    print("changed cross entropy", f"{ce:.6f}")
```

Expected output:

```text
original support mismatch True
floor 1/10 new law 5/6 1/12 1/12
changed cross entropy 1.333614
floor 1/100 new law 50/51 1/102 1/102
changed cross entropy 2.322388
```

Without renormalization the floored coordinates would sum above one, so the original probability and Gibbs arguments would no longer apply as stated. Smoothing can be a deliberate modeling choice. It must not be described as computing the original infinite quantity accurately.

### Step by step: what clipping does when `q` gives zero to something that occurs

The section above takes a pair whose cross-entropy is infinite and shows that replacing the zeros by a small floor gives a finite number for a *different* distribution. This part works the first floor by hand and then shows the common shortcut, clipping without renormalising, on three clip values.

**Say it aloud.** Read `replaced = tuple(max(y, floor) for y in q)` as "replaced gets the tuple of the larger of y and floor, for each y in q". By meaning: "raise every entry that is below the floor up to the floor". Read `changed = tuple(y/total for y in replaced)` as "divide every entry by the total": **renormalise**, so the entries sum to 1 again. Say "the cross-entropy of the smoothed distribution is 1.33 nats". Do not say "the cross-entropy is about 1.33 nats": the cross-entropy of the original pair is infinite, and 1.33 is not an approximation of infinity.

**How to think about it.** Ask these questions in order.

1. *What is the exact answer for the original pair?* `p = (1/2, 1/2, 0)` and `q = (1, 0, 0)`. Label 2 has `p₂ = 1/2 > 0` and `q₂ = 0`. So `H(p,q) = +∞`.
2. *What does a floor change?* The prediction. After flooring and renormalising, `q` is a new distribution with no zeros. The finite number is the cross-entropy of `p` against that new distribution.
3. *Does the finite number tell you anything about the original?* Only this: it depends on the floor you chose, and it grows without limit as the floor shrinks. That growth is the trace of the infinity.
4. *Why renormalise?* Without it the floored entries sum to more than 1 and are not a probability distribution; Gibbs' inequality and everything built on it no longer apply.
5. *When is a floor legitimate?* When it is a stated modelling choice ("we predict with the smoothed distribution"). Not when it is described as a numerical detail.

**By hand, every step.** Floor `1/10`.

1. Floor each entry of `q = (1, 0, 0)`: `max(1, 1/10) = 1`, `max(0, 1/10) = 1/10`, `max(0, 1/10) = 1/10`. Result `(1, 1/10, 1/10)`.
2. Total: `1 + 1/10 + 1/10 = 12/10 = 6/5`. It is more than 1, so this is not yet a distribution.
3. Divide by the total: `1 ÷ 6/5 = 5/6`. `1/10 ÷ 6/5 = 1/10 × 5/6 = 5/60 = 1/12`. Twice. New distribution `(5/6, 1/12, 1/12)`.
4. Check: `5/6 + 1/12 + 1/12 = 10/12 + 1/12 + 1/12 = 12/12 = 1`.
5. Cross-entropy against `p = (1/2, 1/2, 0)`: `1/2 × (−ln(5/6)) + 1/2 × (−ln(1/12))`. The third label has weight 0.
6. `−ln(5/6) = ln(6/5) = ln 1.2 ≈ 0.1823216`. `−ln(1/12) = ln 12 ≈ 2.4849066`. (Seven places are kept: with six-place values, `1/2 × 2.484907 = 1.2424535`, and the six-place total would come out one off in the last place.)
7. `1/2 × 0.1823216 + 1/2 × 2.4849066 = 0.0911608 + 1.2424533 = 1.3336141 ≈ 1.333614` nats.

Check by a different route: combine the logarithms first. `1/2 (ln(6/5) + ln 12) = 1/2 ln(72/5) = 1/2 ln 14.4 ≈ 1/2 × 2.667228 = 1.333614`. The same, and it matches the section's printed value.

**In Python, line by line.** NumPy. The first loop is a common shortcut: `np.clip(q, floor, 1.0)` raises small entries to the floor and does *not* renormalise. The last lines redo the hand example.

<!-- run:072-20 -->
```python
import math

import numpy as np

p = np.array([0.5, 0.5, 0.0])
q = np.array([1.0, 0.0, 0.0])
keep = p > 0
print("exact answer: p is positive and q is zero on label 1, so H(p, q) = +infinity")

for floor in (1e-7, 1e-12, 1e-30):
    clipped = np.clip(q, floor, 1.0)
    loss = float(-(p[keep] * np.log(clipped[keep])).sum())
    print(f"clip at {floor:.0e}: clipped q = {clipped}, sum = {float(clipped.sum())!r}, 'loss' = {loss:.6f}")

print("the three 'losses' are 0.5 * ln(1 / floor):",
      [round(0.5 * math.log(1 / floor), 6) for floor in (1e-7, 1e-12, 1e-30)])

floor = 0.1
replaced = np.maximum(q, floor)
renormalised = replaced / replaced.sum()
loss = float(-(p[keep] * np.log(renormalised[keep])).sum())
print("floor 0.1 then renormalise:", np.round(renormalised, 6), " sum =", round(float(renormalised.sum()), 12),
      " cross-entropy of this new law =", round(loss, 6))
```
<!-- out:072-20 -->
```text
exact answer: p is positive and q is zero on label 1, so H(p, q) = +infinity
clip at 1e-07: clipped q = [1.e+00 1.e-07 1.e-07], sum = 1.0000002000000001, 'loss' = 8.059048
clip at 1e-12: clipped q = [1.e+00 1.e-12 1.e-12], sum = 1.0000000000020002, 'loss' = 13.815511
clip at 1e-30: clipped q = [1.e+00 1.e-30 1.e-30], sum = 1.0, 'loss' = 34.538776
the three 'losses' are 0.5 * ln(1 / floor): [8.059048, 13.815511, 34.538776]
floor 0.1 then renormalise: [0.833333 0.083333 0.083333]  sum = 1.0  cross-entropy of this new law = 1.333614
```

Line by line:

- `keep = p > 0` is the support mask of `p`.
- `clipped = np.clip(q, floor, 1.0)` limits every entry of `q` to the range from `floor` to 1: entries below `floor` become `floor`.
- `loss = float(-(p[keep] * np.log(clipped[keep])).sum())` is the cross-entropy formula applied to the clipped array.
- `float(clipped.sum())` shows what the clipped entries add up to.
- The list comprehension after the loop computes `0.5 × ln(1/floor)` for the three floors.
- `replaced = np.maximum(q, floor)` takes the larger of each entry and the floor; `renormalised = replaced / replaced.sum()` divides by the total.

Read the output. The three clip values give three different "losses": `8.059048`, `13.815511` and `34.538776`. Each is `0.5 × ln(1/floor)`, as the next line confirms: the number printed is a function of the clip value and of nothing else about the model. With the floors `1e-07` and `1e-12` the clipped entries sum to slightly more than 1 (`1.0000002000000001`, `1.0000000000020002`); with `1e-30` the excess is too small for a float to hold and the sum prints as `1.0`. The last line is the hand example: floor `0.1`, renormalised to `[0.833333, 0.083333, 0.083333]`, cross-entropy `1.333614`.

**Common mistake.** Writing `np.log(np.clip(q, 1e-12, 1.0))` "for numerical stability" and reporting the result as the cross-entropy. For the pair above this reports 13.8 nats where the true value is infinite, and a colleague who clips at `1e-7` reports 8.1 for the same model and data. The two of you now disagree by 5.8 nats about a quantity that neither of you computed. How to notice: change the clip value by a few orders of magnitude; if the metric moves, the clip is deciding the answer. The repair: test the support first and return `inf`; or, if smoothing is intended, renormalise and report the smoothing as part of the model.

**Why a researcher cares.** Evaluation code for language models meets this case whenever a model, a cache or a count-based baseline assigns zero probability to a token that occurs in the test set. The mathematically correct perplexity is then infinite. A finite reported number then means that some smoothing was applied, and, as the snippet shows, the choice of smoothing alone can move the number by several nats. The same reasoning is the positive case for label smoothing in training (the earlier part on logits): there the smoothing is applied to the *target*, on purpose, and the loss is reported as what it is. [Chapter 16 section 16.6](../../../tutorial/16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) shows the masked implementations used in the main tutorial.

## Translation practice

Translate “the model is uncertain” into a specified law and an entropy with a stated alphabet and log base. Translate “the prediction is impossible” into q_i=0 on an outcome with p_i>0 before concluding infinity. Translate “the loss is minimized” into the optimization domain and whether the minimum is attained. Translate “zero probability” into exact model support or a stored numerical value; those are different evidence claims.

Repair “every KL term is nonnegative”: only their complete sum is. Repair “matching q inside p's support gives zero KL”: it also requires all q mass to stay there. Repair “cross-entropy is q's entropy”: its expectation uses p. Repair “finite logits learn an exact one-hot distribution”: their probabilities are strictly positive in exact arithmetic. Repair “count likelihood always equals exp(−n CE)”: specify the ordered-record likelihood or include the count-vector combinatorial factor.

## Exercises

1. For one coordinate, state entropy, cross-entropy, and KL contributions in the four cases p_i>0/q_i>0, p_i>0/q_i=0, p_i=0/q_i>0, and p_i=q_i=0. Which expressions must never be evaluated as ordinary logarithms?
2. Prove ln x≤x−1 with equality exactly at one. Then use it to prove the zero extension of x ln x without evaluating ln0.
3. Give the complete Gibbs proof including q(supp p), and derive its equality condition on the whole alphabet. Why does summing q over only supported p outcomes require an inequality?
4. For p=(1/2,1/2,0), q=(1/4,1/4,1/2), compute H, CE, KL, q(S), and the normalized restriction. Derive the sharper support-mass decomposition in general.
5. For p=(1/2,1/2,0) and q=(1,0,0), compute both KL directions and both cross-entropies. Explain why their finite/infinite statuses differ.
6. Compute the entropy in bits of p=(1/2,1/4,1/4), its CE against the uniform three-label law, and its KL. Convert all three to nats and verify the decomposition.
7. For p=(3/4,1/4), q=(1/2,1/2), identify a negative local KL term, compute total KL exactly in logs, and prove the total is positive without relying on its decimal display.
8. Prove entropy's lower and upper bounds and all equality cases, including K=1. If p is uniform on three of five labels, which upper bound is attained?
9. Prove entropy concavity using the mixture-divergence identity. State equality for an interior mixture and for its endpoints. Give a case where the mixture entropy is below one input entropy.
10. Prove the CE identity in finite and support-mismatch cases. Explain why forming infinity minus infinity is neither needed nor allowed here.
11. Determine the unique minimizer of H(p,q) over the closed simplex. Characterize when it can be represented by finite logits, and all logits representing it when possible.
12. For a target with zeros, prove the positive-mixture approximation bound and identify which logits diverge. Does that bound say every local KL contribution is nonnegative?
13. For p=(1,0), q=(1−ε,ε), compute H, CE, and KL. Explain the difference between the attained ε=0 probability minimum and the infimum over 0<ε<1. What happens at ε=1?
14. For an ordered record with counts (3,1,0), calculate the empirical law, likelihood at q=(1/2,1/4,1/4), mean CE, optimum q, and optimum likelihood. How does the count-vector likelihood differ?
15. Prove −ln L=nH(p̂,q) with zero counts and zero predictions included. Identify the independence hypothesis and distinguish observed frequencies from unknown population weights.
16. Starting with q=(1,0,0), floor all entries at 1/10 and renormalize. For p=(1/2,1/2,0), calculate the new CE and explain why it is not an approximation certificate for the original infinite CE.
17. An implementation skips p_i=0 but converts an arbitrarily small positive rational q_i to float before taking its logarithm. Why can it still fail? Distinguish that range failure from exact q_i=0 and propose an explicit bounded teaching contract.
18. Design a finite verification set covering support direction, zero/zero, support mass, negative local terms, units, entropy extrema, boundary infimum, ordered/count likelihood, and clipping. What does a passing finite test not prove?

## Worked solutions

1. When both are positive, contributions are −p_i ln p_i, −p_i ln q_i, and p_i ln(p_i/q_i). With positive p and zero q, entropy stays finite and the other two are +∞. With zero p, all three contributions are zero for either q case. Never evaluate ln0, ln(0/0), or 0 times an infinite log. These zero contributions are the support definition; entropy's zero extension additionally has a proved limit.

2. For f=x−1−ln x, derivative 1−1/x is strictly negative below one and positive above one. MVT implies the unique minimum f(1)=0. With t=1/x≥1, ln t/t lies between zero and 2/√t by applying the inequality to √t. The upper bound tends to zero, so x ln x tends to zero from below and extends at x=0 with value zero. Its logarithm itself does not extend to a finite number there.

3. Missing q support gives infinite D. Otherwise use −ln(q_i/p_i)≥1−q_i/p_i on every supported i and multiply by p_i. Summing gives D≥1−q(S)≥0. Only q's whole-alphabet mass is one; its mass on S may be smaller. If D=0, each positive-weight log gap vanishes, giving q_i=p_i on S, and q(S)=1 leaves no outside mass. Thus q=p everywhere; the converse is immediate.

4. H=ln2, CE=ln4, D=ln2, q(S)=1/2, and r=(1/2,1/2) on S. For any supported positive q with s=q(S)>0, q_i=s r_i gives ln(p_i/q_i)=ln(p_i/r_i)−ln s. Weighted summation gives D(p∥q)=D(p∥r)−ln s because supported p weights sum to one. In this example r=p, so only the support-mass penalty remains. If some supported q_i=0, D is infinite; do not use a finite log expansion to avoid that branch.

5. D(p∥q)=H(p,q)=∞ because label two has positive p and zero q. Reversing, q only supports label one, so D(q∥p)=−ln(1/2)=ln2 and H(q,p)=ln2; H(q)=0. Every zero/zero coordinate is skipped. The requirement supp(first argument)⊆supp(second argument) holds only in the reversed direction.

6. H₂=3/2, CE₂=log₂3, D₂=log₂3−3/2. Multiplying by ln2 gives H=(3/2)ln2, CE=ln3, D=ln3−(3/2)ln2. H+D=ln3. Positivity follows from Gibbs with distinct p and q; the decimal bit gap is about 0.084963, a display of the exact log expression.

7. D=(3/4)ln(3/2)+(1/4)ln(1/2)=(3/4)ln3−ln2. The second term is negative. Gibbs equality requires p=q for a zero total; these laws differ, so D>0. One can also write 4D=ln(27/16)>0 because 27/16>1. Nonnegative total does not license dropping the negative term.

8. Each entropy term is nonnegative, and zero total forces each supported p_i=1, hence a point mass. Against uniform u, D(p∥u)=lnK−H≥0, with equality exactly at p=u. For K=1, H=0 and its sole law satisfies both equalities. Uniform on three of five labels has H=ln3 and attains the support-size ln3 bound, while it is strictly below ln5 and is not uniform on the listed five-label alphabet.

9. Since m=λp+(1−λ)r covers both supports, expanding λD(p∥m)+(1−λ)D(r∥m) gives H(m)−λH(p)−(1−λ)H(r). Gibbs makes it nonnegative. With 0<λ<1, equality forces both D values zero, hence p=r=m. At either endpoint the expression vanishes for arbitrary p,r. Mixing binary uniform p=(1/2,1/2) equally with r=(1,0) gives m=(3/4,1/4), whose entropy is below ln2 by the strict upper-bound equality case. It still exceeds the weighted average (ln2)/2 by strict concavity.

10. If q covers p support, expand ln(p_i/q_i)=ln p_i−ln q_i within the finite sum to get CE=H+D. Otherwise CE and D are ∞, H is finite, and the additive extended identity ∞=H+∞ is valid. No subtraction of infinite quantities establishes or interprets it. Finite H is ensured by a finite alphabet and the zero extension.

11. The identity gives H(p,q)≥H(p), equality exactly at q=p by Gibbs. Thus the closed-simplex minimizer is unique and exists even with zeros. Finite logits always give positive probabilities, so the minimizer is representable exactly when p has full support. If representable, normalization implies exp(z_i)=c' p_i for some c'>0, hence z_i=ln p_i+c with common c=ln c'. These and only these logits represent p.

12. Uniform u has every coordinate positive, so q_ε=(1−ε)p+εu is positive for ε>0. On supported p coordinates, q_ε,i≥(1−ε)p_i; monotonicity of ln yields ln(p_i/q_ε,i)≤−ln(1−ε). Weight and sum to get D≤−ln(1−ε), while Gibbs supplies D≥0. Both bounds approach zero. Off-support q_ε,i=ε/K tends to zero and its log tends to −∞; on-support logs approach ln p_i. Local terms can remain negative where q_ε exceeds p; only the total lower bound is used.

13. H=0, CE=D=−ln(1−ε). At ε=0 the probability law equals p and attains zero. For every 0<ε<1, CE is positive but tends to zero as ε→0+, giving an unattained infimum on that open interval. At ε=1, q=(0,1) misses the supported first label and CE/D are infinite. No finite binary logits produce either endpoint exactly.

14. Empirical p̂=(3/4,1/4,0), ordered L=1/32, negative log likelihood=5ln2, and average CE=(5/4)ln2. The unique probability optimum is q=p̂, with L=(3/4)³(1/4)=27/256. The count-vector likelihood multiplies by 4!/(3!1!0!)=4, giving 1/8 at the specified q and 27/64 at the optimum. Its negative log differs by −ln4, independent of q; its optimizer is unchanged.

15. In an iid categorical model, the ordered-label probability factors into ∏_j q_yj. Regroup equal labels to powers q_i^n_i. Zero counts contribute no factors or weighted log terms. Positive count with zero q makes likelihood zero and both −ln L and nCE infinite. Otherwise finite log laws give −ln L=−Σ n_i ln q_i=nCE. Independence is used for the model factorization; regrouping an observed average itself needs no independence. Empirical counts are data and need not equal the unknown population weights.

16. Floored weights are (1,1/10,1/10), total 6/5, so the new law is (5/6,1/12,1/12). CE is −(1/2)ln(5/6)−(1/2)ln(1/12)=(1/2)ln(72/5)≈1.333614. It is finite because the changed law covers p support. The original law misses label two and has infinite CE. A finite loss of another law is not a finite-error certificate for the infinite original value. Unnormalized floored weights would not be a probability law at all.

17. A positive exact rational can convert to stored float zero under extreme range, making log fail although the mathematical support is covered. Conversely exact q_i=0 with positive p is a defined infinite branch. Bound the teaching example's exact fractions so every positive converted input remains positive and every computed log/contribution remains finite; validate that conversion condition before evaluation. A general log-space contract is a separate numerical implementation, not a proof that every rational-to-float conversion preserves support.

18. Include the two directional missing-support examples, p=q with shared zeros, matched proportions with q(S)<1, the negative-term binary example, base-two/nat conversion, uniform and point-mass laws including K=1, boundary smoothing at positive ε and exact ε=0, ordered versus count-vector likelihood, and renormalized flooring. Check expected identities/equalities and explicit infinities, not merely whether the output is numeric. Passing finite cases does not prove the analytic theorems, statistical consistency, all-range numerical correctness, optimizer convergence, general-measure extensions, or a coding theorem. Those require their own assumptions and arguments.

### Step by step: the endpoint in worked solution 9

**A correction to the text above.** Worked solution 9 says "At either endpoint the expression vanishes". This is true for the entropy gap `H(m) − λH(p) − (1−λ)H(r)`, evaluated by direct substitution. The weighted-divergence identity was proved only for `0 < λ < 1`. For `p = (1,0)`, `r = (0,1)` and `λ = 0`, we have `m = r`. The entropy gap is `H(r) − H(r) = 0`, but substituting into the weighted-divergence side gives `0 D(p∥r) + D(r∥r) = 0 × ∞ + 0`, which is undefined under this lesson's convention. The endpoint `λ = 1` has the same issue with the roles reversed.

## Checkpoint

Before continuing, read a distribution pair aloud: specify the alphabet, support direction, and units; branch on positive p with zero q; compute weighted contributions; distinguish entropy from cross-entropy; explain why KL's total is nonnegative and when it is zero. Derive the ordered-record likelihood identity from a stated iid model, then state the optimization domain before calling its endpoint a minimum.

Use the browser mass-and-support lab to reverse the same pair, move mass outside the target support, and approach a zero-target boundary with positive smoothing. Predict the finite/infinite status and the equality cases before moving a control. Its bounded JavaScript evaluations display the mathematical relationships; they do not run the Python examples or establish general numerical range guarantees. The recorded example stdout (not included in public edition) accompanies the executable blocks above; the [course checker](../../tools/check_course.py) compares accepted examples against registered outputs in isolated processes and working directories. Mutual information, general-measure information theory, and the rest of the mathematical map remain separate obligations.

## Thinking like a researcher

### Questions to ask every time

When a distribution, an entropy, a cross-entropy, a KL divergence, a loss or a perplexity appears in a paper, in code or in a training log, ask these questions in this order.

1. **What is the alphabet?** Which outcomes are listed, and how many? (Tokens, characters, classes.) An entropy without its number of outcomes cannot be judged.
2. **Which unit?** Bits (base 2), nats (natural logarithm), or a perplexity (the exponential of the loss)? Per token, per character or per word?
3. **Which distribution supplies the weights, and which is inside the logarithm?** Say it aloud: "weights from the data, logarithm of the model." For a KL divergence: which direction?
4. **Is there an outcome with positive weight and zero prediction?** If yes, the cross-entropy and the divergence are infinite. If the reported number is finite, find the smoothing or the clip.
5. **What is the lower bound, and can this model approach it?** `H(p,q) ≥ H(p)`. Each one-hot target gives a zero lower bound; for at least two classes, exact finite-logit softmax never reaches zero. Zero is a batch infimum only if one model can make every observed target probability approach 1 at once. With `0 < ε < 1`, the mean smoothed-target entropy bounds the batch loss; equality requires one model to match every target simultaneously. A single unrestricted prediction can match a positive target with finite logits. The expected loss on fresh text is bounded by the population's conditional entropy; a finite held-out average can fall below it through sampling variation. At `K = 1` every loss here is 0.
6. **What is the uniform baseline?** Uniform prediction has loss `ln K` for `K` outcomes. It is a reference value, not an upper bound on loss or a diagnosis of an initialisation error.
7. **Which terms dominate the average?** The loss curve is steep near probability 0. Check whether a few badly predicted tokens carry most of the total.
8. **How was the average taken?** Over tokens, with padding excluded, summed in nats and exponentiated once? Or averaged per batch, or as a mean of perplexities?
9. **Is a printed zero exact?** For one-hot loss with at least two classes and exact finite-logit softmax, it cannot be. Print in scientific notation and check how the loss was computed.

### Where this lives in real systems

Each pointer below was opened on 2026-12-08 and says what the text above says it does.

- [Math 4A](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md), sections 4A.20 to 4A.29: the base-2 logarithm, the bits-nats conversion, surprise, entropy, cross-entropy, the check of one example against PyTorch, perplexity, and the logarithm of zero, each as one small unit with hand arithmetic.
- [Chapter 16](../../../tutorial/16_probability_and_information_theory.md), sections 16.4 to 16.7: maximum likelihood as cross-entropy minimisation on a small corpus, entropy with measured values for the paper's own text, the identity `CE = H + KL` with Gibbs' inequality and a random test, and perplexity with the unit problem.
- [Transformer line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), sections 6.2 to 6.7: softmax and log-softmax on the tiny model's logits, the cross-entropy of three positions compared with `F.cross_entropy`, `label_smoothed_loss` line by line, the three smoothing conventions, and the floor of the smoothed loss.
- `code/transformer.py`, lines 336 to 349: `label_smoothed_loss`. Line 342 takes the log-softmax of the logits, lines 345 and 346 build the smoothed target, line 347 is `loss = -(true_dist * logp).sum(dim=-1)` (the cross-entropy `H(t, q)` of each position), and lines 348 and 349 average over the positions that are not padding.
- `code/transformer_lbl/part6.py`, lines 88 to 109: `smoothed_target`, `pytorch_smoothed_target`, `cross_entropy_by_hand` and `smoothing_floor`, the two target conventions and the entropy of the target written out in plain Python.
- `code/train_gpu.py`, line 189: `loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())`, the mean negative log-probability of the correct token over all positions of a batch.
- The next lesson, [073](073_stable_log_sum_exp_softmax_and_log_loss.md), computes the same loss from logits without forming probabilities, and derives its gradient.

### A small investigation: which way does each direction of KL pull?

**Question.** A world distribution `p` on the outcomes 0 to 10 has two separate peaks, one at outcome 2 and one at outcome 8. A model `q` is restricted to a family with *one* peak: a bump with a centre and a width. No member of the family can equal `p`. Which bump is closest to `p`, when "closest" means the smallest `D(p∥q)`? Which, when it means the smallest `D(q∥p)`?

**Prediction, written before running.** `D(p∥q)` weights by `p`, so it charges heavily wherever `p` is large and `q` is small. A narrow bump on one peak would leave the other peak with almost no probability and pay a large price there. So the best `q` in this direction should be wide and centred between the peaks, near 5, covering both, even though it then puts mass in the valley where `p` is nearly zero. `D(q∥p)` weights by `q`, so it charges wherever `q` is large and `p` is small. A wide bump has mass in the valley and pays there. So the best `q` in this direction should be narrow and sit on one peak, ignoring the other.

**Method.** Build `p` as an equal mixture of two narrow bumps. Search a grid of centres `0, 0.25, …, 10` and widths `0.5, 0.625, …, 10`. For each bump compute both divergences. Report the minimiser of each.

**Criterion, decided before running.** The prediction is confirmed if the minimiser of `D(p∥q)` has its centre within 1 of the middle (5) and puts at least 0.3 of its mass on each side (outcomes 0 to 4 and outcomes 6 to 10), and the minimiser of `D(q∥p)` has its centre within 1 of a peak (2 or 8) and puts less than 0.05 of its mass on the far side. It is refuted if both directions pick the same bump or if the roles are reversed.

<!-- run:072-21 -->
```python
import math


def kl(a, b):
    return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)


def bump(centre, width, n=11):
    """A one-peaked law on the outcomes 0..n-1: weights exp(-(i - centre)^2 / (2 width^2)), normalised."""
    weights = [math.exp(-((i - centre) ** 2) / (2 * width ** 2)) for i in range(n)]
    total = sum(weights)
    return [w / total for w in weights]


# The world: two peaks, one at outcome 2 and one at outcome 8.
p = [0.5 * a + 0.5 * b for a, b in zip(bump(2, 0.7), bump(8, 0.7))]
print("p =", [round(x, 3) for x in p])

best_forward = None
best_reverse = None
for c in range(0, 41):                 # centres 0.00, 0.25, ..., 10.00
    for w in range(4, 81):             # widths 0.5, 0.625, ..., 10.0
        centre, width = c / 4, w / 8
        q = bump(centre, width)
        forward = kl(p, q)             # D(p || q): weights from the world
        reverse = kl(q, p)             # D(q || p): weights from the model
        if best_forward is None or forward < best_forward[0]:
            best_forward = (forward, centre, width, q)
        if best_reverse is None or reverse < best_reverse[0]:
            best_reverse = (reverse, centre, width, q)

for name, (value, centre, width, q) in (("smallest D(p || q)", best_forward), ("smallest D(q || p)", best_reverse)):
    print(f"{name}: {value:.4f} nats at centre {centre}, width {width}")
    print("   q =", [round(x, 3) for x in q])
    print(f"   mass q puts on outcomes 0 to 4: {sum(q[:5]):.3f};  on outcome 5 (the valley of p): {q[5]:.3f};  "
          f"on outcomes 6 to 10: {sum(q[6:]):.3f}")
```
<!-- out:072-21 -->
```text
p = [0.005, 0.103, 0.285, 0.103, 0.005, 0.0, 0.005, 0.103, 0.285, 0.103, 0.005]
smallest D(p || q): 0.6425 nats at centre 5.0, width 8.625
   q = [0.082, 0.087, 0.091, 0.094, 0.096, 0.097, 0.096, 0.094, 0.091, 0.087, 0.082]
   mass q puts on outcomes 0 to 4: 0.451;  on outcome 5 (the valley of p): 0.097;  on outcomes 6 to 10: 0.451
smallest D(q || p): 0.6980 nats at centre 2.0, width 0.75
   q = [0.015, 0.219, 0.532, 0.219, 0.015, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
   mass q puts on outcomes 0 to 4: 1.000;  on outcome 5 (the valley of p): 0.000;  on outcomes 6 to 10: 0.000
```

A note on the `0.0` entries in the output before the result. They are rounded displays, not zeros. In this search, `0 ≤ i ≤ 10`, centres lie between 0 and 10, and widths are at least 0.5. Thus every exponential argument lies between `−10²/(2 × 0.5²) = −200` and 0. Each weight is at least `exp(−200) ≈ 1.383897 × 10⁻⁸⁷`; the normalising sum is at most 11, so each normalised entry is at least approximately `1.258088 × 10⁻⁸⁸`. These bounds keep the weights and probabilities positive in this calculation, including the two bumps averaged to make `p`. The smallest entry of `p` is about `5.9 × 10⁻⁵`; that of the narrow fitted `q` is about `1.0 × 10⁻²⁵`. They print as `0.0` at three places. These numerical bounds justify omitting a `y == 0` guard here. Mathematical exponentials are positive for every finite real input, but Python's floating-point exponential can underflow: `math.exp(-1000.0)` returns `0.0`.

**Result.** The prediction is confirmed on both criteria. The minimiser of `D(p∥q)` is centred at 5.0 with width 8.625: an almost flat distribution with 0.451 of its mass on each side and 0.097 on outcome 5, where `p` is 0.000 to three decimals. The minimiser of `D(q∥p)` is centred at 2.0 with width 0.75: a narrow bump on the first peak with 0.000 of its mass on outcomes 6 to 10. (The bump centred at 8 gives the same value by symmetry; the search reports the first one it finds.) The two minimum values are `0.6425` and `0.6980` nats, both far from zero, because no one-peaked bump can match a two-peaked `p`.

**What would have changed my mind.** If the minimiser of `D(p∥q)` had been a narrow bump on one peak, the argument "weights from p punish missing mass" would be wrong. If the width of the best wide bump had landed on the largest width in the grid, the search range would have been too small to conclude anything; it did not (8.625 is inside the range up to 10). The result is for one `p`, one family and one grid; it shows the mechanism and does not prove a general theorem.

**Why this matters.** Maximum-likelihood training minimises `D(data ∥ model)`. In this one-bump family and grid, minimising `D(p∥q)` covers both peaks, while minimising `D(q∥p)` selects one peak. The target and the allowed family matter; the direction alone does not guarantee either shape.

A counterexample to a general reverse-KL claim uses `p = (0.49, 0.02, 0.49)` and `q(a) = (a, 0.2, 0.8−a)`, with `0 < a < 0.8`. No member equals `p`, because the middle coordinate is fixed at 0.2. Differentiate the reverse divergence: the first varying term gives `ln(a/0.49) + 1`, and the last gives `−ln((0.8−a)/0.49) − 1`. Their sum is `ln(a/(0.8−a))`. It is zero at `a = 0.4`; its derivative is `1/a + 1/(0.8−a) > 0`, so this is the unique minimum. The best law is `(0.4, 0.2, 0.4)`, which retains both peaks. The one-bump result is a result about that experiment.

### Say it in one minute

Speak this from memory, to a colleague, without notes.

"The surprise of an outcome with probability p is minus log p: zero if the outcome was certain, large if it was rare, and it adds up over independent outcomes. With log base two the unit is the bit, and one bit is one fair yes-or-no question; with the natural log the unit is the nat, and one bit is the natural log of two, about zero point six nine, nats. Entropy is the average surprise of a distribution under itself. It is zero for a certain outcome and at most log K for K outcomes, reached only by the uniform distribution. Cross-entropy is the average surprise when the world follows p and I predict with q: weights from p, logarithm of q. KL divergence is the difference: the extra surprise I pay for the wrong belief. Gibbs' inequality says that extra is never negative and is zero only when q equals p; the proof is that the natural log of x is at most x minus one: apply it to each ratio q over p, negate, weight by p, and sum. So cross-entropy equals entropy plus KL, and it has a floor, the entropy. KL has a direction: swapping the arguments can change the value, and if q gives zero probability to something that happens, the divergence is infinite. A language model's training loss is this cross-entropy with one-hot targets: at each position, minus the natural log of the probability given to the token that came next, averaged over positions. Perplexity is e to that loss: perplexity twenty means the geometric mean of the probabilities assigned to the observed tokens is one twentieth; it does not state the model's own entropy. With at least two classes and a smoothing amount strictly between zero and one, label smoothing replaces the one-hot target by a mixture with the uniform distribution, so for one freely chosen prediction the loss changes from an unattained zero infimum to an attained minimum at the smoothed target entropy. For a batch, one model must be able to match all targets simultaneously to attain their mean entropy."

## More practice, fully worked

Seven problems, from routine to hard. Work each one on paper before reading its solution.

### Problem 1 (by hand, routine)

For `p = (3/4, 1/4)` and `q = (1/2, 1/2)`, compute `H(p)`, `H(p,q)` and `D(p∥q)` in bits, then convert the divergence to nats. Use `log₂ 3 ≈ 1.584963`.

**Solution.**

1. Surprises under `p`: `−log₂(3/4) = log₂(4/3) = log₂ 4 − log₂ 3 ≈ 2 − 1.584963 = 0.415037` bits. `−log₂(1/4) = 2` bits. (Log of a quotient.)
2. Entropy: `3/4 × 0.415037 + 1/4 × 2 ≈ 0.311278 + 0.5 = 0.811278` bits. (Probability times surprise, summed.)
3. Surprises under `q`: both are `−log₂(1/2) = 1` bit.
4. Cross-entropy: `3/4 × 1 + 1/4 × 1 = 1` bit. (A weighted average of equal numbers.)
5. Divergence: `H(p,q) − H(p) ≈ 1 − 0.811278 = 0.188722` bits.
6. Check from the definition, term by term: `3/4 × log₂((3/4)/(1/2)) = 3/4 × log₂(3/2) ≈ 3/4 × 0.584963 ≈ 0.438722`. `1/4 × log₂((1/4)/(1/2)) = 1/4 × log₂(1/2) = −0.25`. Sum: `0.438722 − 0.25 = 0.188722` bits. The second term is negative, because `q` gives the second outcome more probability (1/2) than `p` does (1/4); the total is positive, as Gibbs requires.
7. In nats: `0.188722 × 0.693147 ≈ 0.130812` nats.

The entropy 0.811278 bits is the value the coin figure shows at `b = 0.75`, and the divergence equals `log₂ 2 − H(p) = 1 − 0.811278`, the distance of `p` below the uniform coin's entropy, as the section on entropy bounds proved.

### Problem 2 (find and repair the error)

A student is asked for `D(p∥q)` in bits with `p = (1/2, 1/4, 1/8, 1/8)` and `q = (1/8, 1/2, 1/8, 1/4)` and writes:

```text
cross-entropy = 1/8 × 1 + 1/2 × 2 + 1/8 × 3 + 1/4 × 3 = 2.25 bits
entropy of p  = 1.75 bits
D(p∥q) = 2.25 − 1.75 = 0.5 bits
```

Find the error, say what was computed instead, and give the correct value.

**Solution.**

1. Read the first line and identify each factor. The weights are `1/8, 1/2, 1/8, 1/4`: those are the entries of `q`. The surprises are `1, 2, 3, 3` bits: those are `−log₂` of `1/2, 1/4, 1/8, 1/8`, the entries of `p`.
2. So the line computes `Σ q_i (−log₂ p_i)`: weights from `q`, logarithm of `p`. That is `H(q,p)`, the cross-entropy with the roles reversed. The error is the swapped roles.
3. The correct cross-entropy takes weights from `p` and surprises from `q`. Surprises under `q`: `−log₂(1/8) = 3`, `−log₂(1/2) = 1`, `−log₂(1/8) = 3`, `−log₂(1/4) = 2`.
4. `H(p,q) = 1/2 × 3 + 1/4 × 1 + 1/8 × 3 + 1/8 × 2 = 12/8 + 2/8 + 3/8 + 2/8 = 19/8 = 2.375` bits.
5. `D(p∥q) = 2.375 − 1.75 = 0.625` bits.
6. What the student's 0.5 is: `H(q,p) − H(p)`. Here `q` is a rearrangement of the entries of `p`, so `H(q) = H(p) = 1.75`, and the student's number equals `H(q,p) − H(q) = D(q∥p) = 0.5` bits, the other direction. In general `H(q,p) − H(p)` is not a divergence at all.

How to catch it: say the roles aloud while writing the line. "Weights from p" would have exposed the `1/8` in the first product at once.

### Problem 3 (explain aloud)

A colleague says: "Our language model's loss on held-out text has stopped at 2.9 nats per token. Since cross-entropy can go to zero, the model must be badly under-trained." Explain aloud, in under a minute, what is wrong with this reasoning.

**Model answer.** "Gibbs' inequality bounds expected loss on fresh text by the population's conditional entropy: the next-token entropy at each context, averaged over contexts. That floor may be positive, but a finite held-out mean only estimates the expectation and can fall below the population entropy by sampling variation. Each one-hot target gives a zero lower bound, but a shared model may be unable to approach all these bounds at once, as the repeated-context example shows. These per-position bounds also do not imply zero expected loss on new text. A plateau at 2.9 nats alone therefore does not diagnose under-training or prove that the model has reached the population floor. I would compare stronger models on the same text, examine the training and held-out curves, and assess variation across held-out samples. For scale, 2.9 nats gives perplexity about 18: the same average log loss as assigning about one eighteenth to each observed token. This does not specify the model's predictive entropy."

(Check of the last number: `exp(2.9) ≈ 18.17`.)

**By hand, every step.** Fix a fair-coin population `p = (1/2, 1/2)` and a model `q = (0.9, 0.1)` before drawing one held-out label.

1. The population entropy is `H(p) = ln 2 ≈ 0.693147` nats.
2. If the first label is drawn, the measured loss is `−ln 0.9 ≈ 0.105361` nats, below that entropy.
3. Average over both possible draws instead: `H(p,q) = −(1/2)ln 0.9 − (1/2)ln 0.1 ≈ 1.203973` nats. This expectation obeys Gibbs' bound.

The following check also prints the confident-but-wrong perplexity example from the earlier part. The comparisons concern three different quantities: one observed loss, its population expectation, and a model's predictive entropy.

<!-- run:072-24 -->
```python
import math

p = [0.5, 0.5]
q = [0.9, 0.1]  # fixed before the held-out label is drawn
observed = 0
population_entropy = sum(-x * math.log(x) for x in p)
expected_loss = sum(-x * math.log(y) for x, y in zip(p, q))
sample_loss = -math.log(q[observed])
print(f"population entropy = {population_entropy:.6f} nats")
print(f"one held-out loss  = {sample_loss:.6f} nats")
print(f"expected loss     = {expected_loss:.6f} nats")
print("sample below entropy:", sample_loss < population_entropy)
print("expectation above entropy:", expected_loss >= population_entropy)

q = [0.05, 0.95]
observed_loss = -math.log(q[0])
predictive_entropy = sum(-x * math.log(x) for x in q)
print(f"confident but wrong: loss = {observed_loss:.6f}, perplexity = {math.exp(observed_loss):.6f}")
print(f"model's predictive entropy = {predictive_entropy:.6f} nats")
```
<!-- out:072-24 -->
```text
population entropy = 0.693147 nats
one held-out loss  = 0.105361 nats
expected loss     = 1.203973 nats
sample below entropy: True
expectation above entropy: True
confident but wrong: loss = 2.995732, perplexity = 20.000000
model's predictive entropy = 0.198515 nats
```

### Problem 4 (coding)

Write a function `kl_bits(p, q)` that takes two lists of exact fractions and returns `D(p∥q)` in bits. It must reject invalid inputs, return `0` contributions for labels with `p_i = 0`, and return infinity when some label has `p_i > 0` and `q_i = 0`. Write assertions that cover: the weather example (0.25 bits), wasted support mass, missing support in one direction and not in the other, a shared zero, and a pair with a negative term.

**Solution.**

<!-- run:072-22 -->
```python
import math
from fractions import Fraction as F


def kl_bits(p, q):
    """D(p || q) in bits for two exact laws on the same labels."""
    if len(p) != len(q):
        raise ValueError("different alphabets")
    if sum(p) != 1 or sum(q) != 1 or min(p) < 0 or min(q) < 0:
        raise ValueError("invalid probability law")
    total = 0.0
    for p_i, q_i in zip(p, q):
        if p_i == 0:
            continue                    # zero weight: no contribution, whatever q_i is
        if q_i == 0:
            return math.inf             # positive weight on an outcome q calls impossible
        total = total + float(p_i) * (math.log2(p_i) - math.log2(q_i))
    return total


half, quarter = F(1, 2), F(1, 4)
assert kl_bits([half, quarter, quarter], [quarter, quarter, half]) == 0.25
assert kl_bits([half, half, F(0)], [quarter, quarter, half]) == 1.0
assert kl_bits([half, half, F(0)], [F(1), F(0), F(0)]) == math.inf
assert kl_bits([F(1), F(0), F(0)], [half, half, F(0)]) == 1.0
assert kl_bits([F(1), F(0)], [F(1), F(0)]) == 0.0
assert kl_bits([F(3, 4), quarter], [half, half]) > 0
for bad in ([half, quarter], [F(3, 2), F(-1, 2)]):
    try:
        kl_bits(bad, [half, half])
    except ValueError as error:
        print("rejected:", error)
print("D((3/4, 1/4) || (1/2, 1/2)) =", round(kl_bits([F(3, 4), quarter], [half, half]), 6), "bits")
print("all six assertions passed")
```
<!-- out:072-22 -->
```text
rejected: invalid probability law
rejected: invalid probability law
D((3/4, 1/4) || (1/2, 1/2)) = 0.188722 bits
all six assertions passed
```

How it works, step by step.

1. The first `if` refuses two lists of different lengths. The second refuses a list that does not sum to exactly 1 or has a negative entry. Exact fractions make both tests exact.
2. In the loop, `if p_i == 0: continue` is the zero-weight rule; it comes first, so `q_i` is not examined for such a label.
3. `if q_i == 0: return math.inf` is the infinite branch; it comes before any logarithm.
4. `total + float(p_i) * (math.log2(p_i) - math.log2(q_i))` adds the term `p_i log₂(p_i/q_i)` as a difference of logarithms.
5. The assertions. An **assertion** (`assert condition`) stops the program with an error if the condition is false and does nothing if it is true. The first checks 0.25 bits for the weather example; the powers of 2 make the float result exact, so `==` is safe here. The second: `p = (1/2, 1/2, 0)` against `q = (1/4, 1/4, 1/2)` gives `1/2 × 1 + 1/2 × 1 = 1` bit. The third and fourth are the two directions of the missing-support pair: infinity one way, 1 bit the other. The fifth is a shared zero: 0. The sixth is Problem 1's pair, which has a negative term and a positive total.
6. The `for bad in (...)` loop feeds two invalid first arguments: a list that sums to `3/4`, and a list with a negative entry that still sums to 1. Both are rejected.

The output confirms it: two rejections, the value `0.188722` bits found by hand in Problem 1, and the message that all six assertions passed.

### Problem 5 (units and perplexity)

A model has a mean loss of 3.2 nats per token on a test set, where tokens are word pieces. The test set has on average 1.3 word pieces per word. (a) What is the loss in bits per token? (b) What is the perplexity per token? (c) What is the perplexity per word? (d) A second paper reports "perplexity 40" per word for another model on the same test set. Which model is better?

**Solution.**

1. (a) Divide by `ln 2`: `3.2 / ln 2 ≈ 3.2 / 0.69314718 ≈ 4.616624` bits per token. (Nats to bits. Eight places of `ln 2` are used: `3.2 / 0.693147 ≈ 4.6166253` would round to `4.616625`, one off in the last place.)
2. (b) `exp(3.2) ≈ 24.532530`. Perplexity about 24.5 per token.
3. (c) The loss of a whole word is the sum of the losses of its pieces, because the probability of the word is the product of the probabilities of its pieces and the logarithm turns the product into a sum. On average that is `1.3 × 3.2 = 4.16` nats per word. Perplexity per word: `exp(4.16) ≈ 64.071523`. About 64.1.
4. (d) Compare in the same unit. The second model has perplexity 40 per word; this one has 64.1 per word. The second model is better on this test set, although "24.5" looked smaller than "40".
5. Check of (c) by a different route: `(exp(3.2))^1.3 = exp(1.3 × 3.2) = exp(4.16) ≈ 64.071523`. Raising the per-token perplexity to the power "tokens per word" gives the per-word perplexity.

The lesson of the problem: a perplexity is `exp` of a loss *per unit of text*. Change the unit and the number changes, here from 24.5 to 64.1, with no change in the model.

### Problem 6 (connects to machine learning: the first loss you should see)

A language model has a vocabulary of `V = 37000` tokens. (a) What loss does it give when its initial logits are nearly equal, and why? (b) What would you inspect if its first loss is 15 nats? (c) Measure how the first loss depends on the spread of random initial logits.

**Solution.**

1. (a) If all logits are equal, softmax gives every token probability `1/V`. Every position then has loss `−ln(1/V) = ln V ≈ 10.5187` nats. Nearly equal logits give loss near this value. An untrained model need not have nearly equal logits; the baseline follows from uniform prediction, not from lack of training.
2. (b) A loss of 15 nats is above the uniform baseline. Inspect logit differences, target frequencies and the sum-versus-mean reduction. Large differences unrelated to the targets can cause this, but the loss alone does not identify the cause. A common shift of all logits cannot change the exact loss.
3. (c) The snippet draws random logits with a chosen spread (standard deviation) for 64 positions, with random targets, and computes the loss with NumPy.

<!-- run:072-23 -->
```python
import math

import numpy as np

V = 37000                               # vocabulary size
rng = np.random.default_rng(72)
targets = rng.integers(0, V, size=64)   # 64 positions, any correct tokens

for scale in (0.0, 0.01, 0.1, 1.0, 3.0):
    logits = scale * rng.standard_normal((64, V))
    log_probabilities = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    loss = float(-log_probabilities[np.arange(64), targets].mean())
    print(f"logit spread {scale:4.2f}: loss = {loss:8.4f} nats, loss - ln V = {loss - math.log(V):+.4f}, "
          f"perplexity = {math.exp(loss):10.1f}")
print(f"ln V = {math.log(V):.4f}")
```
<!-- out:072-23 -->
```text
logit spread 0.00: loss =  10.5187 nats, loss - ln V = +0.0000, perplexity =    37000.0
logit spread 0.01: loss =  10.5217 nats, loss - ln V = +0.0031, perplexity =    37113.7
logit spread 0.10: loss =  10.5357 nats, loss - ln V = +0.0170, perplexity =    37636.1
logit spread 1.00: loss =  11.0830 nats, loss - ln V = +0.5643, perplexity =    65056.9
logit spread 3.00: loss =  15.1747 nats, loss - ln V = +4.6561, perplexity =  3893161.7
ln V = 10.5187
```

4. Read the output. With spread 0 (all logits equal) the loss is exactly `ln V ≈ 10.5187` and the perplexity is exactly 37000. With spread 0.01 or 0.1 it is within 0.02 nats of `ln V`. With spread 1 the loss is 0.56 nats above `ln V`, and with spread 3 it is 4.66 nats above, 15.17 nats: the situation in part (b).
5. In this experiment, increasing the spread concentrates predictions on arbitrary tokens. The targets are sampled uniformly and independently of the logits, so the expected loss for any fixed prediction is `H(uniform, q) ≥ ln V` by Gibbs. A finite batch can fall below this expectation. With nonuniform target frequencies, the expected-loss optimum instead matches those frequencies. Absolute logit magnitude is irrelevant to exact softmax; differences determine its probabilities.

The habit to take away: before any long run, compute `ln V` and compare it with the first logged loss. [Chapter 16 section 16.5](../../../tutorial/16_probability_and_information_theory.md#165-entropy-the-average-surprise) records the same number, 10.5187 nats, as the loss of uniform guessing for this vocabulary size.

### Problem 7 (hard: what a perfectly trained label-smoothed model looks like)

A classifier with `K = 4` classes is trained with label smoothing `ε = 0.1` in PyTorch's convention, on data where the label is always determined by the input. Suppose training reaches the exact minimum of the smoothed loss on every example. (a) What probabilities does the model output? (b) What is its smoothed loss? (c) What is its plain (unsmoothed) loss and its perplexity? (d) What is its accuracy? (e) Repeat (a) to (c) for `V = 37000`.

**Solution.**

1. (a) The smoothed loss on one example is `H(t, q)`, with `t = (0.925, 0.025, 0.025, 0.025)` (correct class first). By the decomposition, `H(t,q) = H(t) + D(t∥q)`, and by Gibbs the divergence is zero only at `q = t`. All entries of `t` are positive, so finite logits `z_i = ln t_i + c` produce it. At the minimum the model outputs exactly `(0.925, 0.025, 0.025, 0.025)`.
2. (b) The smoothed loss is then `H(t) ≈ 0.348780` nats, computed step by step in the part on label smoothing.
3. (c) The plain loss uses the one-hot target, so it is `−ln q(correct) = −ln 0.925 ≈ 0.077962` nats. Perplexity: `exp(−ln 0.925) = 1/0.925 = 40/37 ≈ 1.081081`, rounded to six places. Exponentiating the already rounded loss `0.077962` instead would give `1.081082` at six places.
4. (d) The predicted class is the one with the largest probability, 0.925, which is the correct class on every example. Accuracy 100 percent.
5. (e) For `V = 37000`: the correct class gets `1 − 0.1 + 0.1/37000 = 0.9 + 0.1/37000 ≈ 0.9 + 0.0000027 = 0.9000027` (`0.1/37000 ≈ 0.0000027027` before rounding to seven places), each other class gets `0.1/37000 ≈ 0.0000027`. The smoothed loss at the minimum is the floor `1.376913` nats (printed by the label-smoothing snippet). The plain loss is `−ln 0.9000027 ≈ 0.105358` nats, and the perplexity is `1/0.9000027 ≈ 1.111108`.
6. Interpretation. A model that is right every time, trained to the exact optimum of the smoothed objective, has a plain loss of about 0.105 nats per token and a perplexity of about 1.11, not a loss of 0 and a perplexity of 1. If the model family permits scaling all these logits together, its plain loss can approach 0 as the scale grows: the correct-class logit is strictly largest on every example. This describes allowed predictions, not a guarantee about training. This is the arithmetic behind the Transformer paper's sentence that label smoothing "hurts perplexity, as the model learns to be more unsure". It says nothing about accuracy, which is 100 percent in both cases here.
7. Check by a different route: the gap between the smoothed loss and the plain loss at the optimum is `0.348780 − 0.077962 = 0.270818` nats for `K = 4`. Directly, it is the part of `H(t, t)` that comes from the wrong classes plus the difference of weights on the correct class: `3 × 0.025 × ln(1/0.025) − (1 − 0.925) × ln(1/0.925) ≈ 0.276666 − 0.005847 = 0.270819`. The two agree up to rounding of the six-digit addends.

## Notebook

The companion notebook is [`pq072_finite_entropy_cross_entropy_and_kl_divergence.ipynb`](../../../notebooks/prereq_steps/pq072_finite_entropy_cross_entropy_and_kl_divergence.ipynb), with its source in the file of the same name ending in `.py`. It is the workbench for this lesson and follows the same order: surprise and the two units, the log inequality, entropy and cross-entropy term by term, Gibbs' inequality on random pairs, the two directions of KL, the coin's entropy and mixtures, softmax and label smoothing, the batch loss computed three ways, and perplexity. Before each code cell a text cell says what the cell does, how to say it aloud and what to predict; after it a text cell says what to notice. Every value marked `# <- edit me` can be changed: the probabilities, the pair `p` and `q`, the mixing weight, the smoothing amount, the logits and targets of the batch. It redraws this lesson's figures from your numbers and ends with five "Try it" exercises with worked answers that run. It uses only the standard library, NumPy, Matplotlib and SymPy; the PyTorch check of this lesson is not repeated there.

## Sources

The original layer's claim-by-claim source record is in runs/prereq_steps_20261208/072_sources_checked.md (local/historical artifact omitted). The second-review disposition (local/historical artifact omitted) records the added calculations and the Python pages opened for this repair, with supporting quotations and the access date 2026-12-08. The third-review disposition (local/historical artifact omitted) records the shared-model and training counterexamples, git origins, and Python pages opened on 2026-12-09. Historical source entries below retain their original access records; only item 12 records new page checks in the third repair.

**Primary sources**

1. Claude E. Shannon, "A Mathematical Theory of Communication", *The Bell System Technical Journal* 27, pp. 379–423 and 623–656, July and October 1948; reprint with corrections at <https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf>, accessed 2026-12-08. Supports: the unit names ("If the base 2 is used the resulting units may be called binary digits, or more briefly bits, a word suggested by J. W. Tukey"; natural units for base `e`); the change of base ("Change from the base a to base b merely requires multiplication by log_b a"); the entropy `H = −K Σ p_i log p_i`; "H = 0 if and only if all the p_i but one are zero"; "For a given n, H is a maximum and equal to log n when all the p_i are equal"; Fig. 7, the entropy of two possibilities against `p`. Used in: surprise, bits and nats; the definitions; entropy bounds; the coin figure.
2. David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), chapter 2, the author's free copy at <https://www.inference.org.uk/itprnn/ps/22.40.pdf>, accessed 2026-12-08. Section 2.6: "The relative entropy or Kullback–Leibler divergence", equation (2.45); "Gibbs' inequality … with equality only if P = Q"; "the relative entropy is not symmetric under interchange of the distributions P and Q"; it "is not strictly a distance". Section 2.7: Jensen's inequality for a convex function, `E[f(x)] ≥ f(E[x])`, "rewritten for a concave function, with the direction of the inequality reversed". Used in: the name of the divergence; Gibbs' inequality; the Jensen route; asymmetry.
3. Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens and Zbigniew Wojna, "Rethinking the Inception Architecture for Computer Vision", 2015, <https://arxiv.org/pdf/1512.00567>, accessed 2026-12-08. Section 7: the label distribution is replaced by `q′(k|x) = (1 − ε) δ_{k,y} + ε u(k)`, "a mixture of the original ground-truth distribution … and the fixed distribution u(k)"; "we used the uniform distribution u(k) = 1/K"; the name "label-smoothing regularization". Used in: label smoothing.
4. *PyTorch 2.15 documentation*, `torch.nn.functional.cross_entropy`, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html>, and `torch.nn.CrossEntropyLoss`, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>, accessed 2026-12-08. Supports: the input is "Predicted unnormalized logits"; the default reduction is `'mean'`; with `label_smoothing`, "The targets become a mixture of the original ground truth and a uniform distribution as described in Rethinking the Inception Architecture for Computer Vision"; the loss is the negative logarithm of `exp(x_{n,y_n}) / Σ_c exp(x_{n,c})`. The numerical agreement with the hand calculations was confirmed by running PyTorch 2.15.0 here. Used in: label smoothing; the batch loss four ways.
5. *Python 3.13 documentation*, "math — Mathematical functions", <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Supports: `math.log` "With one argument, return the natural logarithm of x (to base e)"; `math.log2` "Return the base-2 logarithm of x. This is usually more accurate than log(x, 2)"; `math.log1p`: "The result is calculated in a way which is accurate for x near zero"; the implementation "will raise ValueError for invalid operations like sqrt(-1.0) or log(0.0)". The message text `math domain error` is from the run here. Used in: every plain-Python snippet.
6. *NumPy v2.5 Manual*, `numpy.log`, <https://numpy.org/doc/stable/reference/generated/numpy.log.html>, and `numpy.random.Generator.dirichlet`, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html>, accessed 2026-12-08. Supports: "Natural logarithm, element-wise"; the documented example in which the logarithm of 0 is `-inf`; "Draw samples from the Dirichlet distribution", returned with shape `(size, k)`. That `0 × (−inf)` gives `nan` and that each drawn row sums to 1 were confirmed by running NumPy 2.5.4 here. Used in: the NumPy snippets and the random test.
7. Ashish Vaswani and seven co-authors, "Attention Is All You Need", 2017 (arXiv:1706.03762), read from the text on disk at [`paper/attention_is_all_you_need.txt`](../../../paper/README.md) on 2026-12-08. Section 5.4: "we employed label smoothing of value ε_ls = 0.1. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score." Used in: label smoothing; Problem 7.
8. This repository, opened on 2026-12-08: `code/transformer.py` lines 336 to 349, `code/transformer_lbl/part6.py` lines 88 to 109, `code/train_gpu.py` line 189, and the three tutorial files linked above.

9. *Python 3.13 documentation*, [random](https://docs.python.org/3.13/library/random.html#random.random), accessed 2026-12-08: "`0.0 <= X < 1.0`" includes zero. Used in the positive-weight sampling contract.
10. *Python 3.13 language reference*, [binary arithmetic operations](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations), accessed 2026-12-08: "Division of integers yields a float". Used in the explanation of `1 / 3`.
11. *Python 3.13 tutorial*, [formatted string literals](https://docs.python.org/3.13/tutorial/inputoutput.html#formatted-string-literals), and library reference, [format specifications](https://docs.python.org/3.13/library/string.html#format-specification-mini-language), accessed 2026-12-08. The tutorial describes "writing expressions as `{expression}`"; the reference defines "Decimal Integer", "Fixed-point notation" and "right-aligned". Used in the first snippet's display explanation.

12. *Python 3.13 tutorial*, [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html), and [Formatted String Literals](https://docs.python.org/3.13/tutorial/inputoutput.html#formatted-string-literals), opened 2026-12-09. The floating-point page states the invariant `eval(repr(x)) == x` and says Python can "choose the shortest of these" decimal representations. The formatting page says "'!r' applies repr()". Used in the explanation after `072-13`: `repr` permits recovery of the stored float, without printing its exact decimal expansion.

**Secondary sources to expand with**

- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft, chapter 3 "N-gram Language Models", <https://web.stanford.edu/~jurafsky/slp3/3.pdf> (opened 2026-12-08): perplexity as "the inverse probability of the test set … normalized by the number of words", as a "weighted average branching factor", and as 2 raised to the cross-entropy. A second, slower treatment of perplexity with examples.
- Christopher Olah, "Visual Information Theory", posted 14 October 2015, <https://colah.github.io/posts/2015-09-Visual-Information/> (opened 2026-12-08): entropy, cross-entropy and KL divergence drawn as lengths of code words; the best set of pictures for why "Cross-entropy isn't symmetric".
- MacKay's book, chapters 4 to 6 (same site as primary source 2; these chapters were not opened here): the source coding theorem, which is the missing link between entropy in bits and the length of real codes that this lesson says it does not prove.
- Thomas M. Cover and Joy A. Thomas, *Elements of Information Theory*, 2nd edition (Wiley, 2006), chapter 2 (not opened here): the standard graduate reference for entropy, relative entropy, their inequalities and the log-sum inequality.
- [Chapter 16](../../../tutorial/16_probability_and_information_theory.md) of the main tutorial, sections 16.8 to 16.10: compression, sampling and calibration, the next uses of these quantities.

**Unverified**

- Solomon Kullback and Richard A. Leibler, "On Information and Sufficiency", *The Annals of Mathematical Statistics* 22(1), 1951, pp. 79–86. This is the paper the divergence is named after. A copy could not be opened on 2026-12-08: the Project Euclid pages and the JSTOR page returned access-challenge pages to the fetch tool, with no text. The bibliographic details above come from a search-result listing and were not checked against the paper, and no statement in this lesson relies on the paper's content. The name "Kullback–Leibler divergence" for the quantity defined here is confirmed by primary source 2.
- The remark in the section on mixing that the excess entropy of an averaged prediction "measures how much the members disagree" is this lesson's reading of the identity proved there, not a claim taken from a source.
