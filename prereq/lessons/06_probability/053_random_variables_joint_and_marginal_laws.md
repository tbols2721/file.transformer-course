# 053 Random variables joint and marginal laws

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lessons 051–052 and the earlier function and sequence lessons. We use probability spaces, event families, countable additivity, conditioning on positive-probability events, and independence. This lesson concentrates on variables with finite or countable ranges. Expected values begin in lesson 054; continuous densities require a later construction.

## Learning goals

Distinguish a random variable from an outcome, an observed value, and a probability distribution. Construct mass functions and cumulative distribution functions with correct endpoint conventions. Derive joint, marginal, and conditional laws, characterize independence by factorization, and calculate transformed-variable and sum distributions by grouping outcomes correctly.

## A random variable is a function on outcomes

A **real random variable** is a measurable map `X:Ω→ℝ`. The map assigns a real number to each outcome. “Measurable” requires every threshold inverse image `{ω:X(ω)≤t}` to be an event in the specified event family, for every real t. This requirement ensures that questions about the recorded value have probabilities. In a finite sample space with all subsets allowed as events, every real-valued map meets it automatically.

We write `{X≤t}` for that set of outcomes and `{X=x}` for `{ω:X(ω)=x}`. These are events, not equations asserting one fixed value of X. A value event is measurable because

```text
{X=x} = {X≤x} \ ∪_{n≥1}{X≤x−1/n}.
```

The union on the right is {X<x}, using the Archimedean property. Event-family closure therefore supplies every singleton-value event. When X has a countable range, any chosen group of its values also has an event inverse image: take the countable union of their singleton-value events. Thus our countable calculations never require assigning probabilities to an undeclared subset of Ω.

For two ordered coin observations, let X count heads. The map gives X(HH)=2, X(HT)=X(TH)=1, and X(TT)=0. The outcome HT, its recorded value one, the function X, and the event {X=1}={HT,TH} are different objects. Once an outcome is specified, the value is fixed; the function does not make a new random choice internally.

### Step by step: a random variable is a function on outcomes

This part takes the section above one idea at a time: what kind of object `X` is, what the curly-brace sets `{X=x}` and `{X≤t}` are, what "measurable" asks for, why the displayed identity for `{X=x}` holds, and why four things that sound alike (outcome, value, variable, event) are four different objects.

#### Idea 1: `X` is a function, and the randomness is in the outcome, not in `X`

**Say it aloud.** Read `X:Ω→ℝ` symbol by symbol as "X, from omega to the reals". Read it by meaning as "X is a rule that takes each outcome and gives back one real number". Read `X(ω)` as "X of omega": "the number that X gives for the outcome omega". Read `X(HT)=1` as "X of H T equals one": "for the outcome heads-then-tails, the recorded number is one". Do not say "X is a random number". A number is one fixed thing. `X` is a function, and it is as fixed as a table printed on paper. The only thing that is uncertain is which outcome occurs.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A function. Lesson 051 gave a sample space `Ω` (the set of all outcomes) and a probability for each event. A random variable adds one thing: a rule that turns an outcome into a number.
2. *What are its inputs and outputs?* The input is one outcome `ω` (the Greek letter omega, the usual name for one outcome). The output is one real number. The output can carry a unit: a count of heads, a time in seconds, a loss.
3. *What is fixed and what varies?* The rule `X` is fixed before anything is observed. The outcome varies from one observation to the next. The value `X(ω)` varies only because `ω` does.
4. *What is the smallest example?* One coin: `Ω={H,T}`, `X(H)=1`, `X(T)=0`. Two inputs, two outputs.
5. *What would break it?* A rule that gives two different numbers for the same outcome is not a function, so it is not a random variable. A rule that is undefined for some outcome is not one either.
6. *What is it not saying?* It does not say how likely anything is. The probabilities live on `Ω`. `X` alone carries no probabilities at all.

**By hand, every step.** Write the head-count variable for two ordered coin observations as a table. "Ordered" means first coin, then second coin, so `HT` and `TH` are different outcomes.

1. List the outcomes. First coin `H` or `T`, second coin `H` or `T`: `HH`, `HT`, `TH`, `TT`. There are `2 × 2 = 4`. (Multiplication rule for counting, lesson 019.)
2. Apply the rule "count the letter H" to `HH`: two letters H. So `X(HH)=2`. (Definition of `X`.)
3. Apply it to `HT`: one letter H. So `X(HT)=1`.
4. Apply it to `TH`: one letter H. So `X(TH)=1`.
5. Apply it to `TT`: no letter H. So `X(TT)=0`.
6. Collect the results in a table. This table is the random variable.

| outcome ω | HH | HT | TH | TT |
| --- | ---: | ---: | ---: | ---: |
| value X(ω) | 2 | 1 | 1 | 0 |

Check by a different route: the number of heads plus the number of tails is 2 for every outcome. The tails counts are 0, 1, 1, 2. The sums `2+0`, `1+1`, `1+1`, `0+2` are all 2. The table is consistent.

Notice what the table does not contain: a probability. The table would be the same for a fair coin and for a bent coin.

**Picture.** Look first at the left column of circles: these are the four outcomes, each with its probability `1/4` beside it. Then follow the arrows: each outcome has exactly one arrow leaving it, because a function gives one value per input. Two arrows arrive at the value 1; that is allowed (two inputs may share an output). The hatched circles and the solid arrows mark the outcomes that are sent to 1. Conclude two things: the arrows are the random variable, and the probability written beside each value on the right is the total probability of the circles whose arrows arrive there.

![Four circles for the outcomes HH, HT, TH and TT on the left, each joined by one arrow to one of the boxes 2, 1 and 0 on the right; the two outcomes HT and TH are hatched and both point to the box 1](../../figures/053_outcome_map.png)

#### Idea 2: `{X=x}` and `{X≤t}` are sets of outcomes

**Say it aloud.** Read `{X=1}` as "the event that X equals one". By meaning: "the set of all outcomes that X sends to one". Read `{ω:X(ω)=x}` symbol by symbol as "the set of omega such that X of omega equals x"; the colon reads "such that". Read `{X≤t}` as "the event that X is at most t". Do not read `{X=1}` as "X is one", as if it reported a fact. It is a set, and a set is neither true nor false. Read `P(X=1)` as "the probability that X equals one", which is short for `P({X=1})`: the probability of that set.

**How to think about it.**

1. *What kind of object is `{X=1}`?* A subset of `Ω`. An event, in the language of lesson 051.
2. *How do I find it?* Go through the outcomes one at a time. Keep an outcome when its value passes the test. This is the same filtering as a set-builder expression in lesson 009.
3. *What kind of object is `P(X=1)`?* A number between 0 and 1.
4. *What varies?* The test. `{X=1}`, `{X≤1}`, `{X≥1}` and `{X∈{0,2}}` are four different events built from the same function.
5. *What is the name for this?* The set of inputs that a function sends into a chosen set of outputs is called the **inverse image** (or **preimage**) of that set. `{X=1}` is the inverse image of `{1}`. `{X≤t}` is the inverse image of the interval `(−∞,t]`. Later sections of this lesson use the phrase.

**By hand, every step.** Find `{X=1}`, `{X≤1}` and their probabilities when the four outcomes are equally likely.

1. Test `HH`: `X(HH)=2`. Is `2=1`? No. Leave it out.
2. Test `HT`: `X(HT)=1`. Is `1=1`? Yes. Keep it.
3. Test `TH`: `X(TH)=1`. Yes. Keep it.
4. Test `TT`: `X(TT)=0`. Is `0=1`? No. Leave it out.
5. So `{X=1}={HT,TH}`. (Definition of the event.)
6. `P(X=1)=P({HT})+P({TH})`. (Additivity for disjoint events, lesson 051: two different single outcomes cannot both occur.)
7. `=1/4+1/4=2/4=1/2`. (Fraction addition; simplify.)
8. For `{X≤1}` the test is "is the value at most 1?". `HH`: `2≤1` is false. `HT`: `1≤1` is true. `TH`: true. `TT`: `0≤1` is true. So `{X≤1}={HT,TH,TT}`.
9. `P(X≤1)=1/4+1/4+1/4=3/4`. (Additivity.)

Check by a different route: `{X≤1}` and `{X=2}` are disjoint and together are all of `Ω`. So `P(X≤1)=1−P(X=2)=1−1/4=3/4`. (Complement rule, lesson 051.) The check agrees.

**In Python, line by line.** The snippet uses plain Python only. A dictionary (lesson 033) stores a function given by a table: the key is the input and the stored value is the output. `Fraction` (used since lesson 004) keeps the arithmetic exact.

<!-- run:053-01 -->
```python
from fractions import Fraction

weight = {"HH": Fraction(1, 4), "HT": Fraction(1, 4), "TH": Fraction(1, 4), "TT": Fraction(1, 4)}
X = {"HH": 2, "HT": 1, "TH": 1, "TT": 0}

print("X is a table with", len(X), "rows; X of HT is", X["HT"])

event_equal_1 = {w for w in X if X[w] == 1}
event_at_most_1 = {w for w in X if X[w] <= 1}
print("{X=1} =", sorted(event_equal_1))
print("{X<=1} =", sorted(event_at_most_1))

def prob(event):
    total = Fraction(0)
    for w in sorted(event):
        total = total + weight[w]
        print("   add the weight of", w, "-> running total", total)
    return total

print("P(X=1):")
p1 = prob(event_equal_1)
print("P(X<=1):")
p2 = prob(event_at_most_1)
print("P(X=1) =", p1, " P(X<=1) =", p2, " 1 - P(X=2) =", 1 - weight["HH"])
```
<!-- out:053-01 -->
```text
X is a table with 4 rows; X of HT is 1
{X=1} = ['HT', 'TH']
{X<=1} = ['HT', 'TH', 'TT']
P(X=1):
   add the weight of HT -> running total 1/4
   add the weight of TH -> running total 1/2
P(X<=1):
   add the weight of HT -> running total 1/4
   add the weight of TH -> running total 1/2
   add the weight of TT -> running total 3/4
P(X=1) = 1/2  P(X<=1) = 3/4  1 - P(X=2) = 3/4
```

- `weight = {...}` builds the probability model: each outcome's name is a key and its probability is the stored value. Say: "weight is a dictionary from outcomes to probabilities."
- `X = {...}` builds the random variable as a table. After this line `X["HT"]` holds `1`. Say: "X is a dictionary from outcomes to numbers." Notice that `weight` and `X` are two separate objects with the same keys. That separation is the point of the section.
- `{w for w in X if X[w] == 1}` is a set comprehension (lesson 033). It goes through every key `w` of `X` and keeps `w` when the test `X[w] == 1` is true. Say: "the set of w in X such that X of w equals one." This is the event `{X=1}`, written almost symbol for symbol.
- `sorted(event_equal_1)` returns the members as a list in alphabetical order. A set has no order, so sorting makes the printed line the same on every run.
- `def prob(event):` defines a function that adds the weights of the outcomes in an event. `total` starts at `Fraction(0)`; each pass of the loop adds one weight and prints the running total, so you can watch additivity happen.
- The last line prints the two probabilities and the complement-rule check `1 - weight["HH"]`.

**Common mistake.** Writing code in which the "variable" makes its own random choice each time it is used. The text says: "Once an outcome is specified, the value is fixed; the function does not make a new random choice internally." The snippet below writes it the wrong way and the right way. `random.Random(0)` is Python's random number generator started from the fixed seed 0, so the run is the same every time; `rng.choice(list)` picks one item of the list.

<!-- run:053-02 -->
```python
import random

rng = random.Random(0)
outcomes = ["HH", "HT", "TH", "TT"]

def X_wrong():
    return rng.choice(outcomes).count("H")

def X(outcome):
    return outcome.count("H")

wrong_agree = 0
right_agree = 0
for trial in range(1000):
    if X_wrong() == X_wrong():
        wrong_agree = wrong_agree + 1
    outcome = rng.choice(outcomes)
    if X(outcome) == X(outcome):
        right_agree = right_agree + 1

print("wrong version: X equalled itself in", wrong_agree, "of 1000 trials")
print("right version: X equalled itself in", right_agree, "of 1000 trials")
```
<!-- out:053-02 -->
```text
wrong version: X equalled itself in 369 of 1000 trials
right version: X equalled itself in 1000 of 1000 trials
```

In the wrong version, `X_wrong()` draws a new outcome every time it is called, so the expression "X equals X" is sometimes false. It was true in 369 of 1000 trials. That is near `3/8`, the chance that two independent draws give the same head count: `(1/4)(1/4)+(1/2)(1/2)+(1/4)(1/4)=1/16+4/16+1/16=6/16`. No mathematical object behaves like that. In the right version, one outcome is drawn once and stored in the name `outcome`; then `X(outcome)` is the same number however many times it is computed. How to notice the mistake: a quantity that should be exact (here, "X equals itself always") comes out as a fraction of the trials. The repair: draw the outcome once, then compute every variable from that one outcome. This matters as soon as two variables appear together: the joint behaviour of `X` and `Y` exists only because both are computed from the same outcome.

#### Idea 3: what "measurable" asks for

**Say it aloud.** Read "X is measurable" by meaning as "every question of the form 'is X at most t?' is an event that has a probability". Read `{ω:X(ω)≤t}` as "the set of omega such that X of omega is at most t".

**How to think about it.**

1. *Why is a condition needed at all?* Lesson 051 said that a probability model names an event family: the subsets of `Ω` that receive a probability. In some models not every subset is in the family. If `{X≤t}` were not in the family, `P(X≤t)` would be a symbol with no meaning.
2. *What does the condition ask?* For every real number `t`, the set `{X≤t}` must be in the event family. "For every" is a strong word: one threshold that fails is enough to make `X` not measurable.
3. *When is it automatic?* When `Ω` is finite and every subset is an event. Then `{X≤t}` is a subset, so it is an event. The two-coin model is of this kind. Every snippet in this lesson is of this kind.
4. *What is the smallest example where it fails?* Take the two coins but declare a smaller event family: only `∅`, `{HH,HT}`, `{TH,TT}` and `Ω`. This family can only tell what the first coin shows. The head count `X` has `{X≤0}={TT}`, and `{TT}` is not in the family. So in this reduced model the head count is not a random variable: the model cannot say how probable "no heads" is. The first-coin indicator `W` with `W(HH)=W(HT)=1`, `W(TH)=W(TT)=0` is measurable, because `{W≤t}` is `∅` for `t<0`, `{TH,TT}` for `0≤t<1`, and `Ω` for `t≥1`.
5. *What is it not saying?* It says nothing about `X` being continuous, bounded or simple to compute. It is a bookkeeping condition that links the function to the event family.

#### Idea 4: why `{X=x}` is an event, one step at a time

The section displays

```text
{X=x} = {X≤x} \ ∪_{n≥1}{X≤x−1/n}.
```

**Say it aloud.** Symbol by symbol: "the event X equals x equals the event X at most x, minus the union over n at least one of the events X at most x minus one over n". The backslash `\` is set difference, read "minus" or "without" (lesson 009). The large `∪` with `n≥1` under it is a union of infinitely many sets, one for each positive integer `n`. By meaning: "X equals x exactly when X is at most x but is not strictly below x".

**How to think about it.** The definition of measurable hands us only the events `{X≤t}`. We want `{X=x}`. The event family is closed under complements, countable unions and so also differences (lesson 051). So the plan is: build `{X=x}` out of threshold events using only those operations. The natural idea is "at most x, but not less than x". The set `{X<x}` is not itself a threshold event (it has `<`, not `≤`), so it has to be built as well. That is what the union does.

**By hand, every step.** The claim to show first: `∪_{n≥1}{X≤x−1/n}={X<x}`. Two sets are equal when each is inside the other (lesson 009), so there are two directions.

1. *Left inside right.* Take an outcome `ω` in the union. By the definition of a union, there is some positive integer `n` with `X(ω)≤x−1/n`.
2. Since `1/n>0`, `x−1/n<x`. (Subtracting a positive number makes a number smaller.)
3. So `X(ω)≤x−1/n<x`, which gives `X(ω)<x`. (Transitivity of order, lesson 003.) So `ω` is in `{X<x}`.
4. *Right inside left.* Take an outcome `ω` with `X(ω)<x`. Write `gap=x−X(ω)`. Then `gap>0`. (Definition of `<`.)
5. The **Archimedean property** of the real numbers says: for every positive real number, some positive integer is larger than it. Apply it to the positive number `1/gap`: there is a positive integer `n` with `n>1/gap`.
6. Multiply both sides of `n>1/gap` by the positive number `gap`, then divide both sides by the positive number `n`: `gap>1/n`. (Multiplying or dividing an inequality by a positive number keeps its direction, lesson 007.)
7. Substitute `gap=x−X(ω)`: `x−X(ω)>1/n`. Add `X(ω)` to both sides and subtract `1/n` from both sides: `x−1/n>X(ω)`. So `X(ω)≤x−1/n`.
8. So `ω` is in `{X≤x−1/n}` for that `n`, and therefore in the union. Both directions are done: the union equals `{X<x}`.
9. Now the main identity. `{X≤x}\{X<x}` is the set of outcomes with `X(ω)≤x` and not `X(ω)<x`. A number that is at most `x` and not below `x` equals `x`. (Trichotomy: exactly one of `<`, `=`, `>` holds.) So the difference is `{X=x}`.
10. Is the result an event? Each `{X≤x−1/n}` is an event (measurability, used once for each `n`). Their union over `n=1,2,3,…` is a countable union of events, so it is an event (closure under countable unions). `{X≤x}` is an event (measurability). A difference of two events is an event (closure). So `{X=x}` is an event.

Where each hypothesis was used: measurability in step 10 (twice); the Archimedean property in step 5; countable closure in step 10. Why a countable union was needed and not one set: no single `n` works for all outcomes at once in a general model, because `X(ω)` can be arbitrarily close to `x` from below.

Now the same identity with small concrete numbers: the two-coin head count and `x=1`.

1. `{X≤1}={HT,TH,TT}`. (Idea 2, step 8.)
2. `n=1`: `{X≤1−1/1}={X≤0}={TT}`.
3. `n=2`: `{X≤1−1/2}={X≤1/2}`. The values are 2, 1, 1, 0; only 0 is at most `1/2`. So this set is `{TT}`.
4. `n=3`: `{X≤2/3}={TT}`. For every larger `n` the threshold `1−1/n` is still below 1 and at least 0, so the set is `{TT}` again.
5. The union of all of them is `{TT}`. This is `{X<1}`, as the general argument said.
6. `{X≤1}\{TT}={HT,TH}`. This is `{X=1}`. The identity holds.

**In Python, line by line.** The snippet checks the concrete case for the first six values of `n` and prints each threshold.

<!-- run:053-03 -->
```python
from fractions import Fraction

X = {"HH": 2, "HT": 1, "TH": 1, "TT": 0}
x = 1

def at_most(t):
    return {w for w in X if X[w] <= t}

union = set()
for n in range(1, 7):
    threshold = x - Fraction(1, n)
    piece = at_most(threshold)
    union = union | piece
    print(f"n={n}: threshold {str(threshold):>3}, the event X<=threshold is {sorted(piece)}, union so far {sorted(union)}")

left = {w for w in X if X[w] == x}
right = at_most(x) - union
print("{X=1}                 =", sorted(left))
print("{X<=1} minus the union =", sorted(right))
print("equal:", left == right)
```
<!-- out:053-03 -->
```text
n=1: threshold   0, the event X<=threshold is ['TT'], union so far ['TT']
n=2: threshold 1/2, the event X<=threshold is ['TT'], union so far ['TT']
n=3: threshold 2/3, the event X<=threshold is ['TT'], union so far ['TT']
n=4: threshold 3/4, the event X<=threshold is ['TT'], union so far ['TT']
n=5: threshold 4/5, the event X<=threshold is ['TT'], union so far ['TT']
n=6: threshold 5/6, the event X<=threshold is ['TT'], union so far ['TT']
{X=1}                 = ['HT', 'TH']
{X<=1} minus the union = ['HT', 'TH']
equal: True
```

- `def at_most(t):` returns the threshold event `{X≤t}` as a Python set.
- `union = set()` starts with the empty set. Each pass computes one threshold `x - Fraction(1, n)`, builds the event for it, and joins it to `union` with `|`, the set-union operator (lesson 033).
- `at_most(x) - union` is the set difference: the members of the first set that are not in the second.
- The loop stops at `n=6`. A program cannot run through all positive integers. Here the union stops changing after `n=1`, and the by-hand argument (step 4) explains why it never changes again. The program shows the pattern; the argument proves it.

**Why a researcher cares.** In the main tutorial, [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) introduces a random variable as "a quantity whose value we are uncertain about" and names the central one: "the next token", written `Y_t`. This lesson gives the object behind that sentence. The outcome is a whole piece of text drawn from some source; `Y_t` is the function "read off the token at position t". The loss of a model on that text is another function of the same outcome, so the loss is a random variable too, and lesson 054 takes its mean. When this is misunderstood, the same mistake as in snippet 053-02 appears in research code: two quantities that should be computed from one sampled batch are computed from two different samples (for example, a loss from one batch and an accuracy from another), and then compared as if they described the same examples.

## A mass function describes a law rather than the variable itself

For a finite- or countably-valued X, its **probability mass function**, PMF, is `p_X(x)=P(X=x)`. It is nonnegative, and the disjoint value events partition Ω, so the probabilities over its range sum to one. Values outside the range have mass zero. The **discrete support** here means the values with strictly positive mass; the function's image may additionally contain values reached only by zero-probability outcomes. We are not using the broader topological meaning of support.

The **distribution**, or **law**, assigns a probability to each set of recorded values: `P_X(C)=P(X∈C)=Σ_{x∈C}p_X(x)`. In our countable-range setting only countably many values can contribute. The PMF therefore determines the law. It does not specify which original outcomes were mapped to each value or how X relates to another variable on the same space.

For a fair bit ω∈{0,1}, let X(ω)=ω and Y(ω)=1−ω. Both have masses 1/2 at zero and one, hence the same distribution. Nevertheless X and Y differ on every outcome and cannot both equal one. Replacing Y by X would preserve its individual distribution while changing their joint behavior. Equal laws do not identify equal random variables or independent variables.

### Step by step: a mass function describes a law, not the variable

This part slows down four things: how a PMF is built from the outcome weights by grouping, why its masses add to one, what "support" and "law" mean, and the example of two different variables with the same law.

#### Idea 1: build the PMF by collecting outcome weights

**Say it aloud.** Read `p_X(x)=P(X=x)` symbol by symbol as "p sub X of x equals the probability that X equals x". By meaning: "the total weight of the outcomes that X sends to the value x". The capital `X` in the subscript names the variable; the small `x` is a slot for one possible value. Read `p_X(1)=1/2` as "the mass of X at one is one half". PMF is said letter by letter, "P M F", or in full, "probability mass function". Do not say "the probability of X": a variable does not have one probability. Each of its values has a mass.

**How to think about it.**

1. *What kind of object is `p_X`?* A function. Its input is a real number `x` (a candidate value). Its output is a probability.
2. *How does it differ from `X`?* `X` takes outcomes and returns values. `p_X` takes values and returns probabilities. The picture in the previous part shows both: `X` is the arrows, and `p_X` is the column of numbers on the far right.
3. *What is the recipe?* For each value `x`: find the event `{X=x}`, add the weights of its outcomes.
4. *What must be true of the result?* Every mass is at least 0, and the masses add to 1.
5. *What is lost?* The names of the outcomes. From `p_X(1)=1/2` nobody can tell that the outcomes were `HT` and `TH`.

**By hand, every step.** Use a bent coin so that the weights are not all equal. Suppose heads has probability `1/3` on each of two independent tosses (independence of events: lesson 052). Find the PMF of the head count `X`.

1. `P({HH})=(1/3)(1/3)=1/9`. (Independent events: multiply, lesson 052.)
2. `P({HT})=(1/3)(2/3)=2/9`. (Tails has probability `1−1/3=2/3`.)
3. `P({TH})=(2/3)(1/3)=2/9`.
4. `P({TT})=(2/3)(2/3)=4/9`.
5. Check the model: `1/9+2/9+2/9+4/9=9/9=1`. (A probability model's weights total one.)
6. `{X=0}={TT}`, so `p_X(0)=4/9`. (Definition of the PMF.)
7. `{X=1}={HT,TH}`, so `p_X(1)=2/9+2/9=4/9`. (Additivity.)
8. `{X=2}={HH}`, so `p_X(2)=1/9`.
9. For any other number, for example `x=5` or `x=1/2`, the event `{X=x}` is empty, so `p_X(x)=P(∅)=0`.

Check by a different route: the masses must total one. `4/9+4/9+1/9=9/9=1`. They do.

Why the masses always total one (the general argument, slowly):

1. Every outcome `ω` has exactly one value `X(ω)`. (`X` is a function.)
2. So every outcome lies in exactly one of the events `{X=x}`. These events are pairwise disjoint and their union is `Ω`: they form a partition (lesson 052).
3. Additivity gives `Σ_x P(X=x)=P(Ω)`. (Finite additivity if there are finitely many values, countable additivity if countably many.)
4. `P(Ω)=1`. (Axiom.) So `Σ_x p_X(x)=1`.

**In Python, line by line.** The function `pmf_of` does the grouping for any weights and any variable.

<!-- run:053-04 -->
```python
from fractions import Fraction

third = Fraction(1, 3)
weight = {"HH": third * third, "HT": third * (1 - third), "TH": (1 - third) * third, "TT": (1 - third) * (1 - third)}
X = {w: w.count("H") for w in weight}

def pmf_of(variable, weight):
    pmf = {}
    for w in weight:
        value = variable[w]
        before = pmf.get(value, Fraction(0))
        pmf[value] = before + weight[w]
        print(f"   outcome {w}: weight {weight[w]}, value {value}, mass at {value} goes {before} -> {pmf[value]}")
    return pmf

p_X = pmf_of(X, weight)
for value in sorted(p_X):
    print("p_X(", value, ") =", p_X[value])
print("total mass:", sum(p_X.values()))
print("p_X(5) with .get:", p_X.get(5, Fraction(0)))
```
<!-- out:053-04 -->
```text
   outcome HH: weight 1/9, value 2, mass at 2 goes 0 -> 1/9
   outcome HT: weight 2/9, value 1, mass at 1 goes 0 -> 2/9
   outcome TH: weight 2/9, value 1, mass at 1 goes 2/9 -> 4/9
   outcome TT: weight 4/9, value 0, mass at 0 goes 0 -> 4/9
p_X( 0 ) = 4/9
p_X( 1 ) = 4/9
p_X( 2 ) = 1/9
total mass: 1
p_X(5) with .get: 0
```

- `X = {w: w.count("H") for w in weight}` is a dictionary comprehension: for every outcome `w`, store the number of letters H. After it, `X` is `{"HH": 2, "HT": 1, "TH": 1, "TT": 0}`.
- `pmf = {}` starts with an empty dictionary: no value has any mass yet.
- `pmf.get(value, Fraction(0))` looks up the mass collected so far at `value`. The second argument is what `get` returns when the key is not there yet. Say: "the mass at this value so far, or zero if none."
- `pmf[value] = before + weight[w]` adds this outcome's weight to its value's mass. The printed line shows the mass before and after, so the output is the by-hand grouping, one outcome per line.
- `sum(p_X.values())` adds all the masses. It prints `1`.
- `p_X.get(5, Fraction(0))` asks for the mass at a value outside the range and gets zero, which matches step 9.

**Common mistake.** Asking a PMF stored as a dictionary for a value it does not list, using square brackets.

<!-- run:053-05 -->
```python
from fractions import Fraction

p_X = {0: Fraction(4, 9), 1: Fraction(4, 9), 2: Fraction(1, 9)}
try:
    print(p_X[5])
except KeyError as error:
    print("error:", type(error).__name__, error)
print("repair:", p_X.get(5, Fraction(0)))
```
<!-- out:053-05 -->
```text
error: KeyError 5
repair: 0
```

The snippet uses the error-handling form taught in lesson 035 ("Catch the failure you can actually interpret"). `try:` runs the indented line below it. If that line raises a `KeyError`, Python skips the rest of the `try` block and runs the `except KeyError as error:` block, with the name `error` bound to the error object. `type(error).__name__` is the name of the error's type as text, here `KeyError`, and printing `error` itself prints its message, here the missing key `5`. Because the error is caught, the program goes on to the `repair:` line and ends normally. Say the `except` line as "if a KeyError happens, call it error and run this instead".

The mathematics says `p_X(5)=0`. The dictionary says "there is no key 5" and raises `KeyError`. The two are different statements: a mathematical PMF is defined for every real number, and a dictionary stores only the values with entries. The repair is `.get(5, Fraction(0))`. The lesson's own translation-practice program uses the same repair when it tests independence with `joint.get((x, y), F(0))`.

#### Idea 2: support, image, and the law

**Say it aloud.** Read `P_X(C)=P(X∈C)=Σ_{x∈C}p_X(x)` as "P sub X of C equals the probability that X lies in C, which equals the sum, over the values x in C, of the mass at x". By meaning: "to find the chance that the recorded value lands in a chosen set of values, add the masses of the values in that set". Read "the law of X" and "the distribution of X" as the same thing.

**How to think about it.**

1. *Three sets of values, from largest to smallest.* The real numbers `ℝ`: every number that could be asked about. The **image** of `X`: the numbers that are `X(ω)` for at least one outcome. The **discrete support**: the numbers whose mass is strictly positive.
2. *When do image and support differ?* When a value is reached by at least one outcome but its whole value event has probability zero. One zero-weight outcome is not enough: another outcome with positive weight may map to the same value. For example, give outcomes `a` and `b` weights 1 and 0. If `X(a)=X(b)=0`, then `p_X(0)=1+0=1`, so both image and support are `{0}`. If instead `X(b)=9`, the image is `{0,9}` and the support is `{0}`.
3. *What kind of object is the law `P_X`?* A function whose input is a set of values `C` and whose output is a probability. The PMF answers "how much mass at this one value?"; the law answers "how much mass in this set of values?". For countable ranges the law is computed from the PMF by adding, so the PMF "determines" the law.
4. *What is the law not?* It is not the variable. The next idea shows two different variables with one law.

**By hand, every step.** Add a fifth outcome `E` ("the coin lands on its edge") with weight 0 to the fair two-coin model, and let `X(E)=9`.

1. The image of `X` is `{0,1,2,9}`: the value 9 is taken at the outcome `E`.
2. `p_X(9)=P({E})=0`. (Definition of the PMF.)
3. The support is the set of values with positive mass: `{0,1,2}`. The value 9 is not in it.
4. Compute a law value: `P_X({1,2,9})=p_X(1)+p_X(2)+p_X(9)=1/2+1/4+0=3/4`. (Add the masses of the values in the set.)
5. Check by events: `{X∈{1,2,9}}={HT,TH,HH,E}`, with total weight `1/4+1/4+1/4+0=3/4`. Same answer.

#### Idea 3: equal laws do not make equal variables

**Say it aloud.** For variables with finite or countable ranges, the setting of this lesson, "X and Y have the same law" means "for every value, the mass of X there equals the mass of Y there". In general it means "for every set of values `C` whose inverse images are events, `P(X∈C)=P(Y∈C)`"; the two readings agree in the countable setting because there the law is computed from the masses by adding (Idea 2). They do not agree for variables with uncountably many values: a variable spread evenly over an interval, met in a later lesson, has mass 0 at every single number, so two such variables on different intervals have equal masses everywhere and different laws. "X equals Y" means "for every outcome, X of omega equals Y of omega". The first compares two columns of masses. The second compares two functions, outcome by outcome. Say "identically distributed" for the first, never "identical".

**How to think about it.** The fair-bit example has two outcomes, `0` and `1`, each of weight `1/2`. `X(ω)=ω` copies the outcome. `Y(ω)=1−ω` flips it. Ask: do they have the same masses? Do they ever agree? What would change if `Y` were replaced by `X` in a calculation that uses both?

**By hand, every step.**

1. `X(0)=0`, `X(1)=1`. So `p_X(0)=1/2`, `p_X(1)=1/2`.
2. `Y(0)=1−0=1`, `Y(1)=1−1=0`. So `{Y=0}={1}` and `{Y=1}={0}`; `p_Y(0)=1/2`, `p_Y(1)=1/2`.
3. The two PMFs are the same function. Same law.
4. Compare the variables at the outcome 0: `X(0)=0` and `Y(0)=1`. Different.
5. Compare at the outcome 1: `X(1)=1` and `Y(1)=0`. Different.
6. So `{X=Y}=∅` and `P(X=Y)=0`: they never agree.
7. `P(X=1 and Y=1)`: the event needs an outcome with `X=1` (only outcome 1) and `Y=1` (only outcome 0). No outcome does both. The probability is 0.
8. Replace `Y` by `X`: `P(X=1 and X=1)=P(X=1)=1/2`. The single laws did not change, and the answer changed from 0 to `1/2`.

**In Python, line by line.**

<!-- run:053-06 -->
```python
from fractions import Fraction

weight = {0: Fraction(1, 2), 1: Fraction(1, 2)}
X = {0: 0, 1: 1}
Y = {0: 1, 1: 0}

def pmf_of(variable):
    pmf = {}
    for w in weight:
        pmf[variable[w]] = pmf.get(variable[w], Fraction(0)) + weight[w]
    return dict(sorted(pmf.items()))

def prob(test):
    return sum((weight[w] for w in weight if test(w)), Fraction(0))

print("law of X:", {v: str(m) for v, m in pmf_of(X).items()})
print("law of Y:", {v: str(m) for v, m in pmf_of(Y).items()})
print("same law:", pmf_of(X) == pmf_of(Y))
print("same variable:", X == Y)
print("P(X = Y)        =", prob(lambda w: X[w] == Y[w]))
print("P(X = 1, Y = 1) =", prob(lambda w: X[w] == 1 and Y[w] == 1))
print("P(X = 1, X = 1) =", prob(lambda w: X[w] == 1 and X[w] == 1))
```
<!-- out:053-06 -->
```text
law of X: {0: '1/2', 1: '1/2'}
law of Y: {0: '1/2', 1: '1/2'}
same law: True
same variable: False
P(X = Y)        = 0
P(X = 1, Y = 1) = 0
P(X = 1, X = 1) = 1/2
```

- `pmf.items()` gives the dictionary's contents as (key, stored value) pairs. `dict(sorted(pmf.items()))` rebuilds the dictionary with its keys in increasing order, so two PMFs print the same way whichever outcome was met first.
- `def prob(test):` takes a function `test` that answers True or False for one outcome, and adds the weights of the outcomes that pass. `sum(..., Fraction(0))` starts the sum from an exact zero.
- `lambda w: X[w] == Y[w]` is a small unnamed function. The keyword `lambda` builds a function in one expression: the name before the colon is its input and the expression after the colon is what it returns. Here: "given w, answer whether X of w equals Y of w". It is the event `{X=Y}` written as a test.
- `pmf_of(X) == pmf_of(Y)` compares the two laws and prints `True`. `X == Y` compares the two tables and prints `False`.

**Picture.** Look again at the outcome-map figure above and imagine a second variable drawn with its own set of arrows from the same four circles. The masses on the right could come out the same while the arrows differ. A PMF records only the right-hand column. How two variables move together is in how their arrows share the circles, and that is what a joint table records later in this lesson.

**Why a researcher cares.** A dataset's label counts are a law: for example "half the examples are positive". Two models can both predict "positive" on half the examples (the same law for their predictions) while one agrees with the labels on every example and the other on none. Accuracy is a statement about a joint behaviour (prediction and label on the same example), so it cannot be read from the two separate laws. The same point is why a language model is judged on the probability it gives to the token that occurred at each position ([Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md)) and not on whether its overall word frequencies match the corpus: the unigram model in that section matches the frequencies exactly and still predicts poorly, because it ignores which word follows which.

#### Idea 4: a law is not a record of observations

**How to think about it.** The PMF is computed from the model. A record of observed values is something else: a list of numbers produced by drawing outcomes. Lesson 051 called the fraction of a record that falls in an event its empirical frequency. The snippet draws 20 and then 20,000 outcomes of the bent-coin model and compares frequencies with masses.

<!-- run:053-07 -->
```python
import random
from fractions import Fraction

outcomes = ["HH", "HT", "TH", "TT"]
weights = [Fraction(1, 9), Fraction(2, 9), Fraction(2, 9), Fraction(4, 9)]
p_X = {0: Fraction(4, 9), 1: Fraction(4, 9), 2: Fraction(1, 9)}

rng = random.Random(0)
for n in (20, 20000):
    record = [w.count("H") for w in rng.choices(outcomes, weights=[float(q) for q in weights], k=n)]
    print(f"{n} observed values; the first ten: {record[:10]}")
    for value in sorted(p_X):
        frequency = record.count(value) / n
        print(f"   value {value}: observed frequency {frequency:.4f}   model mass {float(p_X[value]):.4f}")
```
<!-- out:053-07 -->
```text
20 observed values; the first ten: [0, 0, 1, 1, 1, 1, 0, 1, 1, 0]
   value 0: observed frequency 0.5500   model mass 0.4444
   value 1: observed frequency 0.4500   model mass 0.4444
   value 2: observed frequency 0.0000   model mass 0.1111
20000 observed values; the first ten: [1, 0, 0, 0, 1, 2, 1, 0, 0, 0]
   value 0: observed frequency 0.4479   model mass 0.4444
   value 1: observed frequency 0.4394   model mass 0.4444
   value 2: observed frequency 0.1127   model mass 0.1111
```

- `rng.choices(outcomes, weights=..., k=n)` draws `n` outcomes, each chosen with the given weights, with replacement. It returns a list.
- `[w.count("H") for w in ...]` applies the variable to each drawn outcome. `record` is a list of observed values: plain numbers, not a function.
- `record.count(value) / n` is the empirical frequency of one value.

With 20 draws the value 2 did not appear at all, although its mass is `1/9`, and the frequency of the value 0 is `0.55` against a mass of about `0.44`. With 20,000 draws every frequency is within `0.006` of its mass. Neither record is the law. Why and how fast frequencies approach masses is the subject of lesson 058. Three objects are now on the table: the variable `X` (a function), an observed value such as the first entry of `record` (a number), and the law `p_X` (a function from values to masses).

## Countable sums may be regrouped because their terms are nonnegative

For nonnegative masses, a countable sum is the supremum of sums over finite selections of terms. This agrees with any enumeration's partial-sum limit: every finite selection is contained in a sufficiently long initial segment, and each initial segment is itself a finite selection. Probability totals bound these sums by one.

Suppose we group the terms into disjoint countably many groups. For any finite collection of groups, approximate each group's total by finite selections of its terms. Their combined finite sum is bounded by the original total. Let these approximations increase to the group totals, then increase the number of groups; this proves the grouped total is no larger than the original. Conversely, any finite selection of original terms occupies finitely many groups and is bounded by the grouped total. Taking its supremum gives the reverse inequality.

Thus nonnegative probability masses can be reordered and grouped without changing their total. This is the justification behind countable marginal sums and transformed laws. It is not permission to rearrange arbitrary signed series, where cancellation can require additional hypotheses. Pairs of countable indices can themselves be listed countably by increasing index sum, with finitely many pairs on each diagonal.

### Step by step: why nonnegative sums may be regrouped

The section proves one fact and uses it for the rest of the lesson: when all terms are nonnegative, a countable sum has the same total in every order and under every grouping. This part restates the fact, works a concrete case with exact fractions, slows the proof down, and then shows what goes wrong when terms have mixed signs.

#### Idea 1: what a countable sum of nonnegative terms is

**Say it aloud.** Read `Σ_{n≥1} a_n` as "the sum over n at least one of a sub n". By meaning, for nonnegative terms: "the smallest number that no finite partial collection of the terms can exceed". Read "supremum" as "least upper bound" (lesson 038 used the word): the supremum of a set of numbers is the smallest number that is at least as large as every member of the set.

**How to think about it.**

1. *What kind of object is the sum?* One number (or `+∞` if the finite sums grow without bound; for probability masses the total is at most 1, so that cannot happen here).
2. *Why is a definition needed?* Addition is an operation on two numbers, and by repetition on finitely many. Nobody can perform infinitely many additions. A countable sum is defined through finite sums.
3. *Two candidate definitions.* (a) List the terms in some order, form the partial sums of the first `N` terms, and take the limit as `N` grows (lesson 037). (b) Take every finite selection of terms, add each selection, and take the supremum of all those finite totals. Definition (b) never mentions an order.
4. *The section's first claim:* for nonnegative terms, (a) gives the same number as (b), whichever order is used in (a). So the order does not matter.
5. *What is fixed and what varies?* The terms are fixed. The order of listing and the grouping vary. The total does not.
6. *What would break it?* Negative terms. Idea 3 shows a sum whose total changes when its terms are reordered.

**By hand, every step.** Take the masses `a_n=2^(−n)` for `n=1,2,3,…`: `1/2`, `1/4`, `1/8`, `1/16`, and so on. This is the law `P(N=n)=2^(−n)` used in the lesson's exercise 11.

1. First partial sum: `1/2`.
2. Second: `1/2+1/4=3/4`.
3. Third: `3/4+1/8=7/8`.
4. Fourth: `7/8+1/16=15/16`.
5. Pattern: the sum of the first `N` terms is `1−2^(−N)`. Check for `N=4`: `1−1/16=15/16`. (This is the finite geometric sum of lesson 015 with first term `1/2` and ratio `1/2`: `(1/2)(1−(1/2)^N)/(1−1/2)=1−2^(−N)`.)
6. Every partial sum is below 1, and they come as close to 1 as we like: `1−2^(−N)` differs from 1 by `2^(−N)`, which is smaller than any given positive number once `N` is large enough. So the limit is 1. (Definition of a sequence limit, lesson 037.)
7. Now a finite selection that is not an initial segment: the terms with `n=2`, `n=5` and `n=3`. Total `1/4+1/32+1/8=8/32+1/32+4/32=13/32`.
8. This selection is contained in the first five terms. Those five total `1−1/32=31/32`. Since the left-out terms (`1/2` and `1/16`) are nonnegative, `13/32≤31/32`. (Removing nonnegative terms cannot raise a sum. Here nonnegativity is used.)
9. So every finite selection is at most some partial sum, which is at most 1; and the partial sums are themselves finite selections. Hence the supremum over finite selections is also 1.

Why (a) and (b) agree in general, with the reason for each step:

1. Let `S` be the supremum over all finite selections, and let `s_N` be the sum of the first `N` terms of some listing.
2. Each `s_N` is the total of one finite selection, so `s_N≤S`. (Definition of supremum as an upper bound.)
3. The `s_N` do not decrease as `N` grows, because each new term is nonnegative. (Nonnegativity used.) A nondecreasing sequence that is bounded above converges to its supremum (lesson 037). So the limit `L` exists and `L≤S`.
4. Take any finite selection. Its terms sit at finitely many positions of the listing. Let `M` be the largest of those positions. Then the selection is contained in the first `M` terms.
5. So the selection's total is at most `s_M` (the other terms among the first `M` are nonnegative; nonnegativity used again), and `s_M≤L`.
6. So `L` is an upper bound for every finite selection, which gives `S≤L`. (`S` is the least upper bound.)
7. From `L≤S` and `S≤L`: `L=S`. The listing was arbitrary, so every listing gives the same total `S`.

#### Idea 2: grouping

**Say it aloud.** "Group the terms into disjoint groups, total each group, then total the group totals: the answer is the original total." In symbols, if every index `n` belongs to exactly one group `G_1,G_2,…`, then `Σ_k (Σ_{n∈G_k} a_n) = Σ_n a_n`. Read the left side as "the sum over groups k of the sum over the indices n in group k of a sub n".

**How to think about it.** This is the statement that every later section of the lesson uses. A marginal mass `p_X(x)` is a group total (the group is one row of the joint table). The law of `g(X)` is a set of group totals (one group per output value). The claim "the marginal masses still add to one" is the grouping statement. Ask: what are the terms, what are the groups, and does every term lie in exactly one group?

**By hand, every step.** Group the masses `2^(−n)` by whether `n` is odd or even.

1. Odd group: `1/2+1/8+1/32+…`. First term `1/2`. Each term is the one before times `1/4`. (`(1/8)/(1/2)=1/4`.)
2. An infinite geometric series with first term `a` and ratio `r`, where `|r|<1`, totals `a/(1−r)`. (Lesson 015.) Here `(1/2)/(1−1/4)=(1/2)/(3/4)=(1/2)(4/3)=2/3`.
3. Even group: `1/4+1/16+1/64+…`. First term `1/4`, ratio `1/4`. Total `(1/4)/(3/4)=1/3`.
4. Total of the group totals: `2/3+1/3=1`. The original total was 1. They agree.

This is exercise 11's answer: `p_V(1)=2/3` for odd `N` and `p_V(0)=1/3` for even `N`.

The proof that grouping keeps the total, slowed down. Let `T` be the original total and `U` the total of the group totals. To show: `U≤T` and `T≤U`.

1. *`T≤U`.* Take any finite selection of original terms. Its terms lie in finitely many groups, say `K` of them. (Finitely many terms can touch only finitely many groups.)
2. Within each of those groups, the selected terms total at most the group's total. (Group total is a supremum over finite selections inside the group.)
3. So the selection totals at most the sum of those `K` group totals, which is at most `U`. (A finite selection of nonnegative group totals is at most their full total.)
4. So `U` is an upper bound for every finite selection of original terms, and `T`, the least upper bound, satisfies `T≤U`.
5. *`U≤T`.* Take any finite collection of groups, `K` of them, and any small positive number `ε` (epsilon).
6. In each of the `K` groups choose a finite selection of its terms whose total is within `ε/K` of the group total. (Possible because the group total is the supremum of such finite totals.)
7. Put the `K` selections together. The groups are disjoint, so no term is counted twice, and the result is one finite selection of original terms. Its total is at most `T`. (Disjointness of the groups is used here.)
8. So (sum of the `K` group totals) `−ε ≤ T`. This holds for every `ε>0`, so the sum of the `K` group totals is at most `T`. The two moves in this step, written out (call the sum of the `K` group totals `A`):
   - (a) By step 6, selection number `k` totals at least (group total `k`) `−ε/K`. Add these `K` inequalities: the combined selection totals at least `A − K·(ε/K) = A − ε`. (Adding inequalities that point the same way; `K·(ε/K)=ε`.) By step 7 the combined selection totals at most `T`. So `A − ε ≤ T`.
   - (b) Why `A − ε ≤ T` for every `ε>0` gives `A ≤ T`. Suppose instead `A > T`. Then `A − T > 0`, so `ε = (A − T)/2` is an allowed positive number. With it, `A − ε = A − (A − T)/2 = (A + T)/2`, and `(A + T)/2 > T` because `A > T`. That contradicts `A − ε ≤ T`. So `A > T` is impossible, and `A ≤ T`. (Proof by contradiction, lesson 010.) With numbers: if `A = 3/4` and `T = 1/2`, then `ε = 1/8` and `A − ε = 5/8 > 1/2`.
9. This holds for every finite collection of groups, so the supremum over such collections, `U`, is at most `T`.
10. From both parts, `U=T`.

Where each hypothesis was used: nonnegativity makes every total a supremum of finite totals (steps 2, 3, 6); disjointness prevents double counting (step 7).

The section's last sentence says that pairs of indices can be listed "by increasing index sum, with finitely many pairs on each diagonal". That is the listing a joint table needs when both variables have countably many values: number each variable's values `1, 2, 3, …` (the first value, the second value, and so on), so that a cell is a pair `(i,j)` of positive integers; then list the cells `(i,j)` with `i+j=2`, then those with `i+j=3`, then `i+j=4`, and so on. On the diagonal `i+j=d`, `i` runs from 1 to `d−1` and `j=d−i`, so the diagonal holds `d−1` pairs, a finite number, and every pair is reached after finitely many steps. (If the numbering starts at 0, the diagonals start at `i+j=0` and the diagonal `i+j=d` holds `d+1` pairs, still finite. The numbering must not run through all integers, negative ones included: then each diagonal would be infinite.)

**In Python, line by line.** The snippet adds the first 20 masses in three ways: in natural order, in a shuffled order, and grouped by odd and even. Then it lists pairs by diagonals.

<!-- run:053-08 -->
```python
import random
from fractions import Fraction

terms = {n: Fraction(1, 2**n) for n in range(1, 21)}

natural = sum(terms[n] for n in range(1, 21))
order = list(range(1, 21))
random.Random(0).shuffle(order)
shuffled = Fraction(0)
for n in order:
    shuffled = shuffled + terms[n]
odd = sum(terms[n] for n in terms if n % 2 == 1)
even = sum(terms[n] for n in terms if n % 2 == 0)

print("first five positions of the shuffled order:", order[:5])
print("natural order :", natural, "= 1 -", 1 - natural)
print("shuffled order:", shuffled)
print("odd group     :", odd, "=", float(odd))
print("even group    :", even, "=", float(even))
print("odd + even    :", odd + even, " equal to natural:", odd + even == natural)
print("limits: odd -> 2/3 =", float(Fraction(2, 3)), ", even -> 1/3 =", float(Fraction(1, 3)))

pairs = [(i, d - i) for d in range(2, 6) for i in range(1, d)]
print("pairs listed by diagonals:", pairs)
```
<!-- out:053-08 -->
```text
first five positions of the shuffled order: [11, 19, 17, 15, 1]
natural order : 1048575/1048576 = 1 - 1/1048576
shuffled order: 1048575/1048576
odd group     : 349525/524288 = 0.6666660308837891
even group    : 349525/1048576 = 0.33333301544189453
odd + even    : 1048575/1048576  equal to natural: True
limits: odd -> 2/3 = 0.6666666666666666 , even -> 1/3 = 0.1234567890053333
pairs listed by diagonals: [(1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (3, 1), (1, 4), (2, 3), (3, 2), (4, 1)]
```

- `terms = {n: Fraction(1, 2**n) for n in range(1, 21)}` stores the first 20 masses exactly. `2**n` is two to the power `n`.
- `random.Random(0).shuffle(order)` rearranges the list `order` in place, using a generator with the fixed seed 0.
- The loop adds the terms in the shuffled order. `shuffled` ends equal to `natural`: for a finite sum this is the commutative and associative laws; the proof above is what extends it to the infinite sum.
- `n % 2 == 1` is true for odd `n` (`%` is the remainder, lesson 002).
- The last comprehension has two `for` parts. The outer one sets the diagonal `d=2,3,4,5`; the inner one runs `i` from 1 to `d−1` and pairs it with `d−i`, so every pair on a diagonal has `i+j=d`.

The odd and even totals of 20 terms are not yet `2/3` and `1/3`; they are the finite sums, and the printed decimals show how close they are.

#### Idea 3: signed terms can change their total when reordered

**Common mistake.** Using "the order does not matter" for a series with positive and negative terms. The series `1−1/2+1/3−1/4+…` (the alternating harmonic series) converges to the natural logarithm of 2 (logarithms: lesson 014), about `0.6931`. Take the same terms and list them one positive term at a time followed by two negative terms: `1−1/2−1/4+1/3−1/6−1/8+1/5−1/10−1/12+…`. Every term of the original series appears exactly once. The snippet adds 300,000 terms of each listing with floating-point numbers (a `float` stores a rounded binary value, lesson 005; `math.fsum` adds a list of floats and avoids the loss of precision of a plain running total).

<!-- run:053-09 -->
```python
import math

n_terms = 300000
natural = [(-1) ** (k + 1) / k for k in range(1, n_terms + 1)]

rearranged = []
next_odd, next_even = 1, 2
while len(rearranged) < n_terms:
    rearranged.append(1 / next_odd)
    rearranged.append(-1 / next_even)
    rearranged.append(-1 / (next_even + 2))
    next_odd = next_odd + 2
    next_even = next_even + 4

print("first six terms, natural   :", [round(t, 4) for t in natural[:6]])
print("first six terms, rearranged:", [round(t, 4) for t in rearranged[:6]])
print(f"natural order sum   : {math.fsum(natural):.4f}   ln 2       = {math.log(2):.4f}")
print(f"rearranged order sum: {math.fsum(rearranged):.4f}   0.5 * ln 2 = {0.5 * math.log(2):.4f}")
```
<!-- out:053-09 -->
```text
first six terms, natural   : [1.0, -0.5, 0.3333, -0.25, 0.2, -0.1667]
first six terms, rearranged: [1.0, -0.5, -0.25, 0.3333, -0.1667, -0.125]
natural order sum   : 0.6931   ln 2       = 0.6931
rearranged order sum: 0.3466   0.5 * ln 2 = 0.3466
```

- `natural` holds the terms in their usual order: `(-1) ** (k + 1)` is `+1` for odd `k` and `−1` for even `k`.
- The `while` loop builds the rearranged list three terms at a time: the next unused positive term `1/next_odd`, then the next two unused negative terms. `next_odd` moves through 1, 3, 5, …; `next_even` moves through 2, 6, 10, …, and `next_even + 2` covers 4, 8, 12, ….
- `math.fsum(...)` adds each list. `math.log(2)` is the natural logarithm of 2.

The two listings use the same terms and reach different totals: about `0.6931` and about `0.3466`, half as much. Say precisely which objects contain the same terms: the two infinite series do. The two finite lists of 300,000 numbers do not. The natural list holds `(-1)^(k+1)/k` for `k` up to 300,000 (150,000 positive terms and 150,000 negative ones). The rearranged list holds the positive terms `1/1, 1/3, …, 1/199999` (100,000 of them) and the negative terms `−1/2, −1/4, …, −1/400000` (200,000 of them). So the finite sums do not contradict the commutative law of snippet 053-08: they add different numbers. Each finite sum is close to the total of its own infinite listing, and the two infinite listings have different totals. How to notice the trap in your own work: the terms have mixed signs, and the sum of their absolute values (`1+1/2+1/3+…`, the harmonic series) is infinite. The repair is a hypothesis, not a trick: reorder and regroup freely only when the terms are nonnegative, or when the sum of absolute values is finite. Lesson 054 names that second condition (an integrable variable). Probability masses are nonnegative, so every regrouping in this lesson is safe.

**By hand, every step.** The printed partial sums suggest the two limits; a finite run cannot prove them. Here is the missing limit argument.

1. Call the natural partial sum of `N` terms `H_N`. The finite geometric identity is `Σ_{j=0}^{N−1}(−x)^j = [1−(−x)^N]/(1+x)` for `0≤x≤1`. Integrate this finite sum from 0 to 1 (lessons 043–044): the left side gives `H_N`, and the right side gives `ln 2 − ∫₀¹ (−x)^N/(1+x) dx`. No infinite sum was moved through an integral.
2. The absolute value of the remaining integral is at most `∫₀¹ x^N dx=1/(N+1)`, because `1+x≥1`. This bound tends to zero. Therefore `H_N→ln 2`.
3. The rearrangement's block number `k` is `b_k=1/(2k−1)−1/(4k−2)−1/(4k)`. Since `4k−2=2(2k−1)`, subtracting its first two terms gives `1/[2(2k−1)]`. Since `4k=2(2k)`, the whole block is `b_k=(1/2)[1/(2k−1)−1/(2k)]`. For `k=1`, both sides are `1−1/2−1/4=1/4`.
4. Call the rearranged partial sum of `N` terms `R_N`. Add the first `m` complete blocks using finite addition: `R_{3m}=(1/2)H_{2m}`. Taking limits gives `R_{3m}→(1/2)ln 2`.
5. Partial sums can stop inside a block. The next two possibilities are `R_{3m+1}=R_{3m}+1/(2m+1)` and `R_{3m+2}=R_{3m}+1/(2m+1)−1/(4m+2)`. Their differences from `R_{3m}` tend to zero. Every partial sum is of one of these three forms, so the full sequence tends to `(1/2)ln 2`.

The proof uses identities between finite sums and then takes limits. It does not assume that arbitrary regrouping of a signed infinite series is safe.

**Why a researcher cares.** Every marginal, every conditional denominator and every transformed law in the rest of this lesson is a regrouped sum, and for finite tables regrouping is plain finite addition. The countable case matters for models with countably many values: the length of a generated sequence, a count of events, a token index in an unbounded vocabulary. The warning about signed sums returns in lesson 054 as the difference between a mean that exists and an expression of the form `∞−∞`, and it is why a heavy-tailed quantity (a loss with rare, very large values) can have a sample average that never settles.

## Cumulative probabilities specify their endpoint convention

The **cumulative distribution function**, CDF, is `F_X(t)=P(X≤t)`. It is nondecreasing and lies in [0,1], by event inclusion and probability bounds. In a discrete model it equals `Σ_{x≤t}p_X(x)`: the threshold includes mass exactly at t.

Under the four-uniform-coin-sequences model, the head count has masses 1/4,1/2,1/4 at 0,1,2. Its CDF is

```text
F_X(t)=0       if t<0,
       1/4    if 0≤t<1,
       3/4    if 1≤t<2,
       1      if t≥2.
```

This finite-valued CDF is a step function whose value at a jump includes the new mass. At one the CDF is 3/4, whereas P(X<1)=1/4. For a≤b,

```text
P(a<X≤b)=F_X(b)−F_X(a),
P(a≤X≤b)=F_X(b)−F_X(a)+p_X(a).
```

The second formula adds back the mass removed at a. Likewise P(X>t)=1−F_X(t), while P(X≥t)=1−F_X(t)+p_X(t). Endpoint choices change an answer when the endpoint carries mass.

### Step by step: cumulative probabilities and their endpoints

This part builds the CDF of the head count value by value, derives each interval formula from disjoint events, and shows the endpoint mistake with real numbers.

#### Idea 1: the CDF adds every mass at or below a threshold

**Say it aloud.** Read `F_X(t)=P(X≤t)` symbol by symbol as "F sub X of t equals the probability that X is at most t". By meaning: "the total mass sitting at values less than or equal to the threshold t". CDF is said "C D F" or "cumulative distribution function". Say "at most t" or "less than or equal to t" for `≤`. Do not say "less than t" for `≤`: that names a different event when `t` carries mass. Read `Σ_{x≤t}p_X(x)` as "the sum, over the values x at most t, of the mass at x".

**How to think about it.**

1. *What kind of object is `F_X`?* A function from real numbers to probabilities. Its input `t` is any real number, not only a value that `X` can take. `F_X(0.37)` and `F_X(−5)` are meaningful.
2. *What is fixed and what varies?* The law is fixed. The threshold `t` slides along the number line. As it slides right it passes more values and collects their masses.
3. *What shape must the graph have?* It never goes down (moving the threshold right can only add outcomes to the event). It stays between 0 and 1. For a variable with finitely many values it is flat between those values and jumps exactly at values with positive mass. In the earlier extension with `X(E)=9` and `P({E})=0`, the CDF is already 1 before reaching 9 and remains 1 there: its jump is `1−1=0`.
4. *Which value does it take exactly at a jump?* The higher one, because `≤` includes the endpoint. This single convention decides every formula below.
5. *What is the smallest example?* One coin with `X(H)=1`, `X(T)=0`, fair: `F(t)=0` for `t<0`, `1/2` for `0≤t<1`, `1` for `t≥1`.

**By hand, every step.** The fair two-coin head count has masses `p_X(0)=1/4`, `p_X(1)=1/2`, `p_X(2)=1/4`. Compute `F_X` at seven thresholds. At each one, list the values at most `t` and add their masses.

1. `t=−1`: no value among 0, 1, 2 is at most `−1`. `F_X(−1)=0`. (Empty sum.)
2. `t=0`: the value 0 is at most 0 (`0≤0` is true). `F_X(0)=1/4`.
3. `t=1/2`: only 0 is at most `1/2`. `F_X(1/2)=1/4`.
4. `t=1`: 0 and 1 are at most 1. `F_X(1)=1/4+1/2=3/4`.
5. `t=3/2`: 0 and 1. `F_X(3/2)=3/4`.
6. `t=2`: 0, 1 and 2. `F_X(2)=1/4+1/2+1/4=1`.
7. `t=3`: all three. `F_X(3)=1`.

Steps 2 to 3 and 4 to 5 show the flat pieces. Steps 1 to 2, 3 to 4 and 5 to 6 show the jumps. This reproduces the four-line formula in the section, and the answers to exercise 3.

Check by a different route: `P(X<1)` is the mass strictly below 1, which is only `p_X(0)=1/4`. And `F_X(1)=3/4`. Their difference, `3/4−1/4=1/2`, is `p_X(1)`: the mass at the endpoint itself.

**Picture.** Look at the left panel first: three stems, one at each value, with heights `1/4`, `1/2`, `1/4`. Then look at the right panel: the horizontal axis is the threshold `t` and the vertical axis is `F_X(t)`. Each flat piece ends at an open circle and the next begins at a filled circle directly above it. The filled circle marks the value the function takes at that threshold; the open circle marks a value it comes close to from the left and does not take. The height of each jump is written beside it and equals the stem at the same position on the left. Conclude: reading the jumps of the CDF recovers the PMF, and adding the stems from the left recovers the CDF.

![Left: three stems of height one quarter, one half and one quarter at the values 0, 1 and 2. Right: a staircase rising from 0 to one quarter, three quarters and 1, with a filled dot at the top of each jump and an open dot at the bottom](../../figures/053_pmf_cdf.png)

#### Idea 2: four kinds of interval, four formulas

**Say it aloud.** Read `P(a<X≤b)=F_X(b)−F_X(a)` as "the probability that X is greater than a and at most b equals F of b minus F of a". Say which ends are included: "open at a, closed at b". Read `P(a≤X≤b)=F_X(b)−F_X(a)+p_X(a)` as "closed at both ends: F of b minus F of a, plus the mass at a".

**How to think about it.** Every formula comes from one move: write an event as a union of disjoint pieces and use additivity. Ask for each interval: which threshold events contain it, and does the left endpoint belong to it or not?

**By hand, every step.** Derive the first formula. Assume `a≤b`.

1. Every outcome with `X≤b` has either `X≤a` or `a<X≤b`, and never both. So `{X≤b}={X≤a}∪{a<X≤b}`, a disjoint union. (Trichotomy applied to `X(ω)` and `a`; the hypothesis `a≤b` guarantees that `X≤a` implies `X≤b`.)
2. `P(X≤b)=P(X≤a)+P(a<X≤b)`. (Additivity for disjoint events.)
3. `F_X(b)=F_X(a)+P(a<X≤b)`. (Definition of the CDF, used twice.)
4. `P(a<X≤b)=F_X(b)−F_X(a)`. (Subtract `F_X(a)` from both sides.)

Derive the second.

5. `{a≤X≤b}={X=a}∪{a<X≤b}`, a disjoint union. (An outcome with `a≤X` has `X=a` or `a<X`, never both.)
6. `P(a≤X≤b)=p_X(a)+F_X(b)−F_X(a)`. (Additivity, then step 4.)

Derive the two tail formulas.

7. `{X>t}` is the complement of `{X≤t}`. So `P(X>t)=1−F_X(t)`. (Complement rule.)
8. `{X≥t}={X=t}∪{X>t}`, disjoint. So `P(X≥t)=p_X(t)+1−F_X(t)`. (Additivity, then step 7.)

Now with numbers, `a=1` and `b=2` in the head-count model (exercise 4).

9. `P(1<X≤2)=F_X(2)−F_X(1)=1−3/4=1/4`. Direct check: the only value above 1 and at most 2 is 2, and `p_X(2)=1/4`.
10. `P(1≤X≤2)=F_X(2)−F_X(1)+p_X(1)=1−3/4+1/2=3/4`. Direct check: values 1 and 2, masses `1/2+1/4=3/4`.
11. `P(X>1)=1−F_X(1)=1/4`. Direct check: value 2 only.
12. `P(X≥1)=1−F_X(1)+p_X(1)=1−3/4+1/2=3/4`. Direct check: values 1 and 2.

**In Python, line by line.** The snippet writes the CDF as a function and computes each interval probability twice: by the formula, and by adding masses directly.

<!-- run:053-10 -->
```python
from fractions import Fraction

p_X = {0: Fraction(1, 4), 1: Fraction(1, 2), 2: Fraction(1, 4)}

def F(t):
    total = Fraction(0)
    for x in p_X:
        if x <= t:
            total = total + p_X[x]
    return total

def mass(x):
    return p_X.get(x, Fraction(0))

for t in [-1, 0, Fraction(1, 2), 1, Fraction(3, 2), 2, 3]:
    print(f"F({str(t):>3}) = {F(t)}")

a, b = 1, 2
direct = lambda test: sum((p_X[x] for x in p_X if test(x)), Fraction(0))
print("P(a < X <= b):  formula", F(b) - F(a), "          direct", direct(lambda x: a < x <= b))
print("P(a <= X <= b): formula", F(b) - F(a) + mass(a), "          direct", direct(lambda x: a <= x <= b))
print("P(X > a):       formula", 1 - F(a), "          direct", direct(lambda x: x > a))
print("P(X >= a):      formula", 1 - F(a) + mass(a), "          direct", direct(lambda x: x >= a))
print("P(X < a):       formula", F(a) - mass(a), "          direct", direct(lambda x: x < a))
```
<!-- out:053-10 -->
```text
F( -1) = 0
F(  0) = 1/4
F(1/2) = 1/4
F(  1) = 3/4
F(3/2) = 3/4
F(  2) = 1
F(  3) = 1
P(a < X <= b):  formula 1/4           direct 1/4
P(a <= X <= b): formula 3/4           direct 3/4
P(X > a):       formula 1/4           direct 1/4
P(X >= a):      formula 3/4           direct 3/4
P(X < a):       formula 1/4           direct 1/4
```

- `def F(t):` goes through the values and adds the mass of each value that passes the test `x <= t`. The `<=` in this line is the endpoint convention of the whole section. Say: "F of t is the sum of the masses at values at most t."
- `def mass(x):` returns the mass at `x`, or zero when `x` is not a listed value.
- The loop prints `F` at the seven thresholds of the by-hand list. `Fraction(1, 2)` and `Fraction(3, 2)` are thresholds between values.
- `direct = lambda test: ...` builds a helper that adds the masses of the values passing any test. `a < x <= b` is a chained comparison: both parts must hold.
- Each of the last five lines prints the formula's answer and the direct answer. The last line is the formula `P(X<a)=F_X(a)−p_X(a)`: all the mass at or below `a`, minus the mass at `a` itself.

NumPy has a function for running totals. NumPy is the array library used across the main tutorial; lessons 061 to 064 of this course teach it properly. Here is the one function needed: `numpy.cumsum` returns the cumulative sums of an array, so the entry at position `k` is the sum of entries `0` to `k`.

<!-- run:053-11 -->
```python
import numpy as np

values = np.array([0, 1, 2])
masses = np.array([0.25, 0.5, 0.25])
cdf_at_values = np.cumsum(masses)
print("values        :", values)
print("masses        :", masses)
print("cumsum(masses):", cdf_at_values)

t = 1.5
how_many = np.searchsorted(values, t, side="right")
print("number of values <= 1.5:", how_many)
print("F(1.5) =", cdf_at_values[how_many - 1])
t = 1
print("values <= 1 with side='right':", np.searchsorted(values, t, side="right"),
      "  with side='left':", np.searchsorted(values, t, side="left"))
t = -1
how_many = np.searchsorted(values, t, side="right")
print("number of values <= -1:", how_many, "  cdf_at_values[how_many - 1] =", cdf_at_values[how_many - 1])
print("F(-1) with a guard:", cdf_at_values[how_many - 1] if how_many > 0 else 0.0)
```
<!-- out:053-11 -->
```text
values        : [0 1 2]
masses        : [0.25 0.5  0.25]
cumsum(masses): [0.25 0.75 1.  ]
number of values <= 1.5: 2
F(1.5) = 0.75
values <= 1 with side='right': 2   with side='left': 1
number of values <= -1: 0   cdf_at_values[how_many - 1] = 1.0
F(-1) with a guard: 0.0
```

- `np.array([...])` builds a NumPy array: a row of numbers of one type. `masses` holds floats here, not exact fractions.
- `np.cumsum(masses)` is `[0.25, 0.25+0.5, 0.25+0.5+0.25]`: the CDF at the three values.
- `np.searchsorted(values, t, side="right")` returns how many entries of the sorted array `values` are at most `t`. With `side="left"` it returns how many are strictly less than `t`. At `t=1` the two answers are 2 and 1: the keyword `side` is the endpoint convention, in code. `side="right"` matches `≤` and so matches the CDF.
- `cdf_at_values[how_many - 1]` reads the CDF from the array. If `how_many` values are at most `t`, the last of them sits at position `how_many - 1` (positions count from 0), and the cumulative sum stored there is the mass at or below `t`. Say: "the running total at the last value not above t." For `t=1.5`, `how_many` is 2 and position 1 holds `0.75`.
- The last three lines show where this formula breaks: a threshold below the smallest value. For `t=-1` no value is at most `t`, so `how_many` is 0 and the index is `-1`. A negative index counts from the end (lesson 033 gave the rule for lists; the printed `1.0` shows that this NumPy array follows it too), so `cdf_at_values[-1]` is the last entry, `1.0`, while `F(-1)=0`. No error is raised. The repair is the guard `... if how_many > 0 else 0.0`: when no value is at most `t`, the CDF is 0 (an empty sum).

**Common mistake.** Computing a closed interval with the open-closed formula. For `P(1≤X≤2)`, writing `F_X(2)−F_X(1)` gives `1/4`. The correct value is `3/4`. The subtraction removes all mass at or below 1, including the mass at 1 that the interval was supposed to keep. The first line of the interval output above is the wrong answer to this question and the second line is the right one. How to notice: check with a direct sum over the values in the interval. The error is as large as the mass at the endpoint, here `1/2`. It is zero only when the endpoint carries no mass, which is why the mistake goes unnoticed in examples where endpoints fall between values.

**Why a researcher cares.** Cumulative sums of a probability vector are how sampling is implemented and how nucleus (top-p) sampling picks its cut. [Chapter 16, section 16.9](../../../tutorial/16_probability_and_information_theory.md) keeps "the smallest prefix of the sorted tokens whose cumulative mass reaches p", and its code, [code/10_information_theory.py](../../../code/10_information_theory.py) lines 515 and 516, is `cum = np.cumsum(p6[order])` followed by `nkeep = int(np.searchsorted(cum, 0.75) + 1)`. Two separate choices hide in those two lines. The first is whether the token that crosses the threshold is kept or dropped: the `+ 1` keeps it. That is a design choice, not an endpoint convention, and changing it changes the count by one for every distribution: here `cum` is `[0.4, 0.65, 0.8, 0.9, 0.96, 1.0]`, `searchsorted` returns 2, and the code keeps 3 tokens where dropping the crossing token would keep 2, although no cumulative mass equals `0.75`. The second is what "reaches `p`" means: cumulative mass at least `p` (`side="left"`, the default used here) or strictly above `p` (`side="right"`). That is an endpoint convention of the kind in this section, and two implementations that differ on it keep different numbers of tokens exactly when a cumulative mass lands on `p`: for `cum = [0.4, 0.75, 0.9, 1.0]` and `p = 0.75`, `side="left"` gives `1 + 1 = 2` tokens and `side="right"` gives `2 + 1 = 3`.

## Monotone event limits prove the CDF continuity rules

If events A_n increase to A, write their disjoint increments as D₁=A₁ and D_n=A_n\A_{n−1}. Countable additivity gives `P(A)=Σ_n P(D_n)=lim_n P(A_n)`. This is **continuity of probability from below**. If A_n decrease to A, their complements increase to Aᶜ, so the complement rule gives `P(A_n)→P(A)`: continuity from above. All probabilities are finite, so no infinite subtraction occurs.

The events {X≤t+1/n} decrease to {X≤t}. Hence F_X(t+1/n)→F_X(t); monotonicity traps F_X(t+h) between these values for sufficiently small h>0. Thus every CDF is **right-continuous**. The events {X≤t−1/n} increase to {X<t}, so the left-hand limit, denoted F_X(t−), equals P(X<t). Therefore

```text
F_X(t)−F_X(t−)=P(X=t)=p_X(t).
```

Mass at a point is the CDF's jump there. Finally {X≤n} increase to Ω and {X≤−n} decrease to ∅, because X takes finite real values. Thus the CDF tends to one as t→∞ and zero as t→−∞. These event arguments apply to any real random variable satisfying the threshold measurability condition, not only our discrete examples. Countable support can produce infinitely many jumps, possibly with accumulating locations; a small finite step diagram need not show its whole structure.

### Step by step: monotone event limits and the continuity rules

The section proves two general facts about probabilities of growing and shrinking events, and from them three properties of every CDF: it is right-continuous, its jump at `t` equals the mass at `t`, and it runs from 0 at the far left to 1 at the far right. This part slows each proof down and runs the concrete cases with exact fractions.

#### Idea 1: events that increase, and continuity from below

**Say it aloud.** "The events A sub n increase to A" means two things at once: each event is contained in the next (`A_1⊆A_2⊆A_3⊆…`), and their union is `A`. Read `P(A)=lim_n P(A_n)` as "the probability of A equals the limit, as n grows, of the probability of A sub n". By meaning: "if an event is approached from inside by a growing chain of events, its probability is approached by their probabilities". The name is **continuity of probability from below**. Read `D_n=A_n\A_{n−1}` as "D sub n equals A sub n without A sub n minus one": "the outcomes that are new at step n".

**How to think about it.**

1. *What kind of statement is this?* A theorem about any probability model. Its hypothesis is "the events increase to `A`". Its conclusion is a limit of numbers.
2. *Why is it not automatic?* Finite additivity handles finitely many pieces. `A` is a union of infinitely many events. The only axiom that speaks about infinitely many events is countable additivity, and it needs the events to be disjoint. The `A_n` are nested, the opposite of disjoint. The proof's one idea is to cut the nested events into disjoint rings.
3. *What is the smallest example?* `P(N=n)=2^(−n)` for `n≥1` and `A_n={N≤n}`. The events grow: `{N≤1}⊆{N≤2}⊆…`. Every outcome has some finite `N`, so their union is `Ω`.
4. *What would break it?* Dropping countable additivity. With only finite additivity the conclusion can fail; this is why lesson 051 took the countable axiom.

**By hand, every step.** First the concrete case.

1. `P(A_1)=P(N≤1)=1/2`.
2. `P(A_2)=1/2+1/4=3/4`. `P(A_3)=7/8`. In general `P(A_n)=1−2^(−n)`. (Finite geometric sum, as in the regrouping part.)
3. The rings: `D_1=A_1={N=1}`, `D_2=A_2\A_1={N=2}`, `D_3={N=3}`, and `D_n={N=n}`. They are disjoint, and `P(D_n)=2^(−n)`.
4. `Σ_n P(D_n)=1/2+1/4+1/8+…=1=P(Ω)`. And `lim_n P(A_n)=lim_n (1−2^(−n))=1`. Both agree with `P(A)=P(Ω)=1`.

Now the proof in general.

1. *To show:* `P(A_n)→P(A)`. *May assume:* `A_1⊆A_2⊆…`, `∪_n A_n=A`, and the axioms of lesson 051.
2. Define `D_1=A_1` and `D_n=A_n\A_{n−1}` for `n≥2`. Each `D_n` is an event. (Closure of the event family under differences.)
3. The `D_n` are pairwise disjoint. Take `m<n`. An outcome in `D_n` is not in `A_{n−1}`. Since `m≤n−1`, `A_m⊆A_{n−1}`, so it is not in `A_m`, and `D_m⊆A_m`, so it is not in `D_m`. (The nesting hypothesis is used here.)
4. `A_n=D_1∪D_2∪…∪D_n`. An outcome of `A_n` first appears at some step `k≤n` (the smallest `k` with the outcome in `A_k`), and then it is in `D_k`. Conversely each `D_k⊆A_k⊆A_n`. (Nesting used again.)
5. By the same reasoning `A=∪_n D_n`: every outcome of `A` is in some `A_n`, hence in some `D_k`.
6. `P(A)=Σ_{n≥1} P(D_n)`. (Countable additivity, on the disjoint events `D_n`. This is the only place the countable axiom is used.)
7. A countable sum is the limit of its partial sums: `Σ_{n≥1} P(D_n)=lim_N Σ_{n=1}^N P(D_n)`. (Definition of an infinite series.)
8. `Σ_{n=1}^N P(D_n)=P(D_1∪…∪D_N)=P(A_N)`. (Finite additivity, then step 4.)
9. So `P(A)=lim_N P(A_N)`. Done.

#### Idea 2: events that decrease, and continuity from above

**Say it aloud.** "The events A sub n decrease to A" means `A_1⊇A_2⊇A_3⊇…` and their intersection is `A`. The conclusion is the same limit, `P(A_n)→P(A)`, and the name is **continuity from above**.

**By hand, every step.**

1. *May assume:* the `A_n` decrease to `A`. *To show:* `P(A_n)→P(A)`.
2. Take complements. If `A_n⊇A_{n+1}` then `A_nᶜ⊆A_{n+1}ᶜ`. (Complementing reverses inclusion, lesson 009.) So the complements increase.
3. The union of the complements is the complement of the intersection: `∪_n A_nᶜ=(∩_n A_n)ᶜ=Aᶜ`. (De Morgan's law for sets: an outcome is outside every `A_n`'s intersection exactly when it is outside at least one `A_n`. Lesson 009 gave the matching law for "not (P and Q)".)
4. So the `A_nᶜ` increase to `Aᶜ`, and Idea 1 gives `P(A_nᶜ)→P(Aᶜ)`.
5. `P(A_nᶜ)=1−P(A_n)` and `P(Aᶜ)=1−P(A)`. (Complement rule. Both are ordinary finite numbers, so the subtraction is allowed. The section's remark "no infinite subtraction occurs" is this point.)
6. So `1−P(A_n)→1−P(A)`, which gives `P(A_n)→P(A)`. (Limit laws, lesson 037.)

Concrete case: `B_n={N>n}` in the same model. `P(B_n)=2^(−n)`. The events shrink, and no outcome is in all of them (every outcome has a finite `N`), so they decrease to `∅`. And `2^(−n)→0=P(∅)`.

#### Idea 3: right-continuity, left limits and jumps

**Say it aloud.** Read `F_X(t+1/n)→F_X(t)` as "F of t plus one over n tends to F of t". "Right-continuous" means "approaching t from the right, the function's values approach its value at t". Read `F_X(t−)` as "F of t minus" or "the left limit of F at t": the number the function's values approach as the threshold comes up to `t` from below. It is not `F_X(−t)`. Read `F_X(t)−F_X(t−)=p_X(t)` as "the jump of the CDF at t equals the mass at t".

**How to think about it.**

1. *What kind of statement?* Three facts about the function `F_X`, each proved by choosing a chain of events and applying Idea 1 or Idea 2.
2. *Why from the right and not from the left?* Because of `≤`. The events `{X≤t+1/n}` shrink onto `{X≤t}`: an outcome is in all of them exactly when `X(ω)≤t+1/n` for every `n`, that is, when `X(ω)≤t`. Why "for every `n`" gives `X(ω)≤t`, in two directions. If `X(ω)≤t`, then `X(ω)≤t<t+1/n` for every `n`, because `1/n>0`. Conversely, suppose `X(ω)≤t+1/n` for every `n` and, to reach a contradiction, `X(ω)>t`. Write `gap=X(ω)−t`, a positive number. The Archimedean property gives a positive integer `n>1/gap`; multiplying by `gap` and dividing by `n` (both positive) gives `1/n<gap`. Then `t+1/n<t+gap=X(ω)`, so `X(ω)>t+1/n` for this `n`, which contradicts the assumption. So `X(ω)≤t`. (This is the argument of Idea 4 of the first part, steps 4 to 7, with the inequality on the other side of `t`.) The events `{X≤t−1/n}` grow, and their union is `{X<t}` (the union computed in the first part of this lesson with the Archimedean property). The endpoint `t` is in the first limit event and not in the second.
3. *What is the picture?* On the CDF figure above: coming from the right you slide down onto the filled dot; coming from the left you arrive at the open dot.

**By hand, every step.** The head-count CDF at `t=1`, where `F_X(1)=3/4`.

1. From the right: `F_X(1+1/n)` for `n=1`: `F_X(2)=1`. For `n=2`: `F_X(3/2)=3/4`. For `n=3`: `F_X(4/3)=3/4`. For every `n≥2` the threshold lies in `[1,2)`, so the value is `3/4`.
2. So `F_X(1+1/n)→3/4=F_X(1)`. Right-continuity holds at 1.
3. From the left: `F_X(1−1/n)` for `n=1`: `F_X(0)=1/4`. For `n=2`: `F_X(1/2)=1/4`. For every `n≥1` the threshold lies in `[0,1)`, so the value is `1/4`.
4. So `F_X(1−)=1/4`. This equals `P(X<1)`.
5. Jump: `F_X(1)−F_X(1−)=3/4−1/4=1/2=p_X(1)`.

The general proof of right-continuity, slowly.

1. `{X≤t+1/n}` decrease to `{X≤t}` (explained in question 2 above). Continuity from above gives `F_X(t+1/n)→F_X(t)`.
2. That covers thresholds of the special form `t+1/n`. For a general small `h>0`, choose `n` with `1/(n+1)<h≤1/n`. Monotonicity of `F_X` gives `F_X(t)≤F_X(t+h)≤F_X(t+1/n)`. (The section's word "traps".) How to choose `n`, and why it exists: "small" here means `0<h≤1`. Take `n=⌊1/h⌋`, the largest integer at most `1/h` (read "the floor of one over h"). Since `1/h≥1`, `n` is a positive integer, and by the definition of the floor `n≤1/h<n+1`. Taking reciprocals of these positive numbers reverses both inequalities: `1/(n+1)<h≤1/n`. Example: `h=2/7` gives `1/h=3.5`, `n=3`, and `1/4<2/7≤1/3`.
3. As `h→0`, `n→∞`, the right end tends to `F_X(t)` and the left end is `F_X(t)`. So `F_X(t+h)→F_X(t)`. (Squeeze argument, lesson 038.) Why `n→∞`: from `1/(n+1)<h` we get `n+1>1/h`, so `n>1/h−1`, and `1/h−1` grows without bound as `h` comes down to 0. Given any target `ε>0`, step 1 supplies an `N` with `F_X(t+1/n)−F_X(t)<ε` for all `n≥N`; every `h` with `0<h≤1/N` has `n=⌊1/h⌋≥N`, so `0≤F_X(t+h)−F_X(t)<ε`.

The far ends: `{X≤n}` increase to `Ω` because every outcome has a finite real value, which is at most some integer `n` (Archimedean property). So `F_X(n)→1`. `{X≤−n}` decrease to `∅` because no finite value is below every `−n`. So `F_X(−n)→0`.

**In Python, line by line.** The snippet uses a variable with infinitely many values that pile up toward 1: `P(N=n)=2^(−n)` and `X=1−1/N`, so `X` takes the values `0, 1/2, 2/3, 3/4, …` and never the value 1. This is the section's warning that "a small finite step diagram need not show its whole structure". The code keeps the first 60 values; the mass left out is `2^(−60)`, about `8.7×10^(−19)`.

<!-- run:053-12 -->
```python
from fractions import Fraction

head = {0: Fraction(1, 4), 1: Fraction(1, 2), 2: Fraction(1, 4)}
piled = {1 - Fraction(1, n): Fraction(1, 2**n) for n in range(1, 61)}

def F(pmf, t):
    return sum((m for x, m in pmf.items() if x <= t), Fraction(0))

print("head count at t = 1:")
for n in [1, 2, 3, 10, 1000]:
    step = Fraction(1, n)
    print(f"   n={n:>4}: F(1 + 1/n) = {F(head, 1 + step)}   F(1 - 1/n) = {F(head, 1 - step)}")
print("   F(1) =", F(head, 1), " left limit 1/4, jump", F(head, 1) - Fraction(1, 4), "= mass at 1")

print("piled-up values 1 - 1/N at t = 1/2 and t = 1:")
print("   F(1/2) =", F(piled, Fraction(1, 2)), "  F(1/2 - 1/1000) =", F(piled, Fraction(1, 2) - Fraction(1, 1000)),
      "  jump =", F(piled, Fraction(1, 2)) - F(piled, Fraction(1, 2) - Fraction(1, 1000)))
for n in [2, 4, 8, 16]:
    print(f"   F(1 - 1/{n}) = {F(piled, 1 - Fraction(1, n))} = {float(F(piled, 1 - Fraction(1, n))):.6f}")
print("   mass at exactly 1:", piled.get(Fraction(1), Fraction(0)))
```
<!-- out:053-12 -->
```text
head count at t = 1:
   n=   1: F(1 + 1/n) = 1   F(1 - 1/n) = 1/4
   n=   2: F(1 + 1/n) = 3/4   F(1 - 1/n) = 1/4
   n=   3: F(1 + 1/n) = 3/4   F(1 - 1/n) = 1/4
   n=  10: F(1 + 1/n) = 3/4   F(1 - 1/n) = 1/4
   n=1000: F(1 + 1/n) = 3/4   F(1 - 1/n) = 1/4
   F(1) = 3/4  left limit 1/4, jump 1/2 = mass at 1
piled-up values 1 - 1/N at t = 1/2 and t = 1:
   F(1/2) = 3/4   F(1/2 - 1/1000) = 1/2   jump = 1/4
   F(1 - 1/2) = 3/4 = 0.750000
   F(1 - 1/4) = 15/16 = 0.937500
   F(1 - 1/8) = 255/256 = 0.996094
   F(1 - 1/16) = 65535/65536 = 0.999985
   mass at exactly 1: 0
```

- `piled = {1 - Fraction(1, n): Fraction(1, 2**n) for n in range(1, 61)}` builds the PMF: the key is the value `1−1/n` and the stored number is its mass `2^(−n)`.
- `def F(pmf, t):` is the CDF of whichever PMF is passed in. The generator expression keeps the masses `m` whose value `x` passes `x <= t`.
- The first loop shows right-continuity and the left limit at `t=1` for the head count: the left column of values, `F(1 + 1/n)`, is `1` at `n=1` and settles at `3/4`, which is `F(1)`; the right column, `F(1 - 1/n)`, stays at `1/4`.
- For the piled-up variable, the jump at `1/2` is `1/4`, the mass of the value `1/2` (which is `1−1/2`, the case `N=2`).
- The last loop checks four values of `F(1−1/n)=1−2^(−n)`. To derive the formula for the infinite model, fix a positive integer `n` and test an outcome with value `N`. Start with `1−1/N≤1−1/n`. Subtract 1, then multiply by `−1`, reversing the inequality: `1/N≥1/n`. Multiply by the positive number `Nn`: `n≥N`. Thus exactly `N=1,…,n` pass the test. Their masses total `Σ_{N=1}^n 2^(−N)=1−2^(−n)` by the finite geometric sum proved earlier. As `n` grows this tends to 1. Every value of `X` is below 1, so `F(1−)=F(1)=1` and the mass at exactly 1 is zero. These last statements concern the infinite model; the code stores only its first 60 masses, though those suffice for every threshold printed in the loop.

**Common mistake.** Reading the left limit as the value. At a jump the CDF's value is the top of the step. A reader who takes `F_X(1)` from the bottom of the step uses `1/4` where `3/4` is correct and reports `P(X≤1)=1/4`, which is `P(X<1)`. How to notice: ask "does my number include the mass at the threshold itself?" and test with the smallest example. The repair is the filled-dot rule: the function's value at a jump is the filled dot.

**Why a researcher cares.** The two continuity facts are what make statements about limits of events legitimate, and they return in lesson 058 (laws of large numbers) and in every "with probability one" claim. On the practical side, the rule "jump equals mass" is how a discrete law is sampled from uniform random numbers: draw `u` uniformly between 0 and 1 and return the first value whose cumulative mass exceeds `u`; each value is returned with probability equal to its jump. Sampling a next token from a model's output distribution does this ([code/01_first_taste.py](../../../code/01_first_taste.py) line 123 calls `torch.multinomial(probs, 1, generator=g)` for it), and a hand-written sampler must state its boundary convention. For cumulative masses `(1/4,3/4,1)` on labels `(0,1,2)`, `u=1/2` returns label 1 under either `>` or `≥`. At `u=1/4`, the first cumulative mass strictly above `u` returns label 1, whereas the first at least `u` returns label 0. Changing this comparison affects draws at a cumulative boundary. Adding one to every returned index is a different error: that would shift every label. With an ideal continuous uniform draw, each exact boundary has probability zero, so these finitely many boundaries together have probability zero.

## A joint law retains how values occur together

For two finite- or countably-valued variables, define the **joint PMF** by `p_{X,Y}(x,y)=P(X=x,Y=y)`, where the comma inside P means intersection. The joint masses are nonnegative and sum to one over all value pairs. The **marginal PMFs** follow by grouping disjoint events:

```text
p_X(x)=Σ_y p_{X,Y}(x,y),
p_Y(y)=Σ_x p_{X,Y}(x,y).
```

Consider this joint model; each interior entry is a probability:

| X \ Y | 0 | 1 | 2 | p_X(x) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2/12 | 1/12 | 3/12 | 1/2 |
| 1 | 1/12 | 3/12 | 2/12 | 1/2 |
| p_Y(y) | 1/4 | 1/3 | 5/12 | 1 |

For example, P(X=1,Y=1)=1/4, but P(X=1)=1/2. Summing a row removes the distinction among Y values while retaining the specified X value. A marginal is not a conditional law: it adds masses without rescaling the selected row or column to one.

### Step by step: the joint table, written out in full

This part reads the six-cell table one cell at a time, computes each marginal as a row sum or a column sum with every addition shown, and separates three numbers that are often confused: a joint mass, a marginal mass and a conditional mass.

#### Idea 1: one cell of the table

**Say it aloud.** Read `p_{X,Y}(x,y)=P(X=x,Y=y)` symbol by symbol as "p sub X comma Y of x comma y equals the probability that X equals x and Y equals y". The comma inside `P(…)` is said "and". By meaning: "the weight of the outcomes for which the first recorded number is x and, on the same outcome, the second recorded number is y". Read `p_{X,Y}(1,1)=3/12` as "the joint mass at one, one is three twelfths". Do not say "the probability of X and Y"; say which values.

**How to think about it.**

1. *What kind of object is the joint PMF?* A function with two inputs (a value for `X` and a value for `Y`) and one output (a probability). With finitely many values it is a table: one row per `x`, one column per `y`.
2. *What is the event behind a cell?* `{X=x}∩{Y=y}`: the outcomes that pass both tests. Both variables are functions on the same `Ω`, read off the same outcome. That shared outcome is what makes "together" meaningful.
3. *What must be true of the table?* Each cell is at least 0. All cells together total 1, because the events `{X=x,Y=y}` for different pairs are disjoint and cover `Ω` (each outcome has one `x` and one `y`).
4. *What is fixed and what varies?* The table is fixed. A question picks cells: one cell (a joint mass), a whole row or column (a marginal), or any other group (for example, all cells with `x+y=2`).
5. *What is the smallest example?* Two values each: a 2-by-2 table with four cells.
6. *What is it not saying?* A cell is not a conditional probability. `3/12` is a share of everything, not a share of a row or of a column.

**By hand, every step.** Here is the lesson's table again with every cell over the common denominator 12. `X` takes the values 0 and 1 (rows). `Y` takes 0, 1 and 2 (columns).

| X \ Y | Y=0 | Y=1 | Y=2 |
| --- | ---: | ---: | ---: |
| X=0 | 2/12 | 1/12 | 3/12 |
| X=1 | 1/12 | 3/12 | 2/12 |

Read each cell aloud once:

1. `P(X=0,Y=0)=2/12=1/6`. "X is zero and Y is zero: two twelfths."
2. `P(X=0,Y=1)=1/12`.
3. `P(X=0,Y=2)=3/12=1/4`.
4. `P(X=1,Y=0)=1/12`.
5. `P(X=1,Y=1)=3/12=1/4`.
6. `P(X=1,Y=2)=2/12=1/6`.
7. Check that the table is a probability model: every entry is nonnegative, and `2+1+3+1+3+2=12`, so the total is `12/12=1`.

Keeping the denominator 12 everywhere makes every later sum an addition of whole-number numerators. Simplify at the end, not in the middle.

#### Idea 2: a marginal is a row sum or a column sum

**Say it aloud.** Read `p_X(x)=Σ_y p_{X,Y}(x,y)` as "p sub X of x equals the sum over y of the joint mass at x, y". By meaning: "to get the mass of X at x, fix the row x and add across all the columns". Read `p_Y(y)=Σ_x p_{X,Y}(x,y)` as "fix the column y and add down all the rows". The verb is **to marginalize**: "marginalize out Y" or "sum out Y" means add over the values of `Y`. The word "marginal" comes from the place the sums are written: the margin of the table.

**How to think about it.**

1. *Why does adding across a row give `P(X=x)`?* The event `{X=x}` splits according to what `Y` is: `{X=x}={X=x,Y=0}∪{X=x,Y=1}∪{X=x,Y=2}`. The pieces are disjoint (`Y` has one value per outcome) and together are all of `{X=x}` (`Y` has some value). Additivity turns the union into a sum. This is the total-probability calculation of lesson 052 with the partition `{Y=0}`, `{Y=1}`, `{Y=2}`.
2. *Which index is summed and which is kept?* The summed index disappears: `p_X(x)` has no `y` in it. The kept index stays free. Say "sum out y, keep x".
3. *What kind of object is the result?* A PMF of one variable. Its masses must total 1.
4. *What is lost?* The arrangement inside the row. After summing, `2/12, 1/12, 3/12` and `3/12, 3/12, 0` give the same `6/12`.

**By hand, every step.**

Row sums (sum out `y`, keep `x`):

1. `p_X(0)=P(X=0,Y=0)+P(X=0,Y=1)+P(X=0,Y=2)`. (Additivity over the partition by `Y`.)
2. `=2/12+1/12+3/12`. (Read the row `X=0`.)
3. `=(2+1+3)/12=6/12`. (Same denominator: add numerators.)
4. `=1/2`. (Divide numerator and denominator by 6.)
5. `p_X(1)=1/12+3/12+2/12=(1+3+2)/12=6/12=1/2`. (Row `X=1`, same steps.)

Column sums (sum out `x`, keep `y`):

6. `p_Y(0)=P(X=0,Y=0)+P(X=1,Y=0)=2/12+1/12=3/12=1/4`. (Column `Y=0`.)
7. `p_Y(1)=1/12+3/12=4/12=1/3`. (Column `Y=1`.)
8. `p_Y(2)=3/12+2/12=5/12`. (Column `Y=2`; 5 and 12 share no factor, so it stays.)

Checks by a different route:

9. The row sums total `6/12+6/12=12/12=1`.
10. The column sums total `3/12+4/12+5/12=12/12=1`.
11. Both totals are the grand total of the table, added in two different groupings: by rows, and by columns. They must agree with each other and with 1. This is the regrouping fact from earlier in the lesson, in its finite form.

The full table with its margins:

| X \ Y | Y=0 | Y=1 | Y=2 | p_X(x) (row sum) |
| --- | ---: | ---: | ---: | ---: |
| X=0 | 2/12 | 1/12 | 3/12 | 6/12 = 1/2 |
| X=1 | 1/12 | 3/12 | 2/12 | 6/12 = 1/2 |
| p_Y(y) (column sum) | 3/12 = 1/4 | 4/12 = 1/3 | 5/12 | 12/12 = 1 |

**Picture.** Look first at the six shaded cells: a darker cell holds more mass, and each cell also carries its fraction as text. Rows are values of `X`; columns are values of `Y`. Then look at the hatched column on the right: each hatched box is the sum of the row beside it, and that column is the law of `X`. Then the dotted row at the bottom: each dotted box is the sum of the column above it, and that row is the law of `Y`. The lone `1` in the corner is the total of either margin. Conclude: the margins are computed from the cells, and the cells cannot be read back from the margins.

![A heatmap of the two-by-three joint table with the fractions 2/12, 1/12, 3/12 and 1/12, 3/12, 2/12 in the cells, a hatched column of row sums one half and one half on the right, and a dotted row of column sums one quarter, one third and five twelfths at the bottom](../../figures/053_joint_heatmap.png)

**Moving picture.** [One joint table, margins and conditional laws](../../viz/pages/053_joint_table_margins_and_conditioning.html) The six cells begin as 2/12, 1/12, 3/12 and 1/12, 3/12, 2/12. Pick a row or column and divide by its mass; then blend toward the product of the margins while the margins stay fixed. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the picked row or column, rescaling and the blend, 2 questions to answer before you look, and a Python program that prints the same numbers. First add the margins by hand and compute (3/12) ÷ (4/12).

**In Python, line by line.** First plain Python with exact fractions. A key of the dictionary is a tuple `(x, y)`: an ordered pair (lesson 033).

<!-- run:053-13 -->
```python
from fractions import Fraction as F

joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}

print("total of all cells:", sum(joint.values()))

p_X = {}
p_Y = {}
for (x, y), mass in joint.items():
    p_X[x] = p_X.get(x, F(0)) + mass
    p_Y[y] = p_Y.get(y, F(0)) + mass
    print(f"cell (x={x}, y={y}) mass {str(mass):>4}: p_X[{x}] is now {str(p_X[x]):>4}, p_Y[{y}] is now {str(p_Y[y]):>4}")

print("p_X:", {x: str(m) for x, m in p_X.items()}, " total", sum(p_X.values()))
print("p_Y:", {y: str(m) for y, m in p_Y.items()}, " total", sum(p_Y.values()))
```
<!-- out:053-13 -->
```text
total of all cells: 1
cell (x=0, y=0) mass  1/6: p_X[0] is now  1/6, p_Y[0] is now  1/6
cell (x=0, y=1) mass 1/12: p_X[0] is now  1/4, p_Y[1] is now 1/12
cell (x=0, y=2) mass  1/4: p_X[0] is now  1/2, p_Y[2] is now  1/4
cell (x=1, y=0) mass 1/12: p_X[1] is now 1/12, p_Y[0] is now  1/4
cell (x=1, y=1) mass  1/4: p_X[1] is now  1/3, p_Y[1] is now  1/3
cell (x=1, y=2) mass  1/6: p_X[1] is now  1/2, p_Y[2] is now 5/12
p_X: {0: '1/2', 1: '1/2'}  total 1
p_Y: {0: '1/4', 1: '1/3', 2: '5/12'}  total 1
```

- `from fractions import Fraction as F` gives `Fraction` the short name `F`, as the lesson's own program does. Note that `F(2, 12)` is stored in lowest terms, so it prints as `1/6`.
- `for (x, y), mass in joint.items():` visits each cell once. `joint.items()` yields pairs (key, stored value); the key is itself a pair, and `(x, y)` unpacks it. Say: "for each cell, with its x, its y and its mass".
- `p_X[x] = p_X.get(x, F(0)) + mass` adds this cell's mass to the total for its row. `p_Y[y] = ...` adds the same mass to the total for its column. One cell contributes to exactly one row total and exactly one column total.
- The printed trace shows the two running totals after each cell. The last two lines print the finished marginals and their totals.

The same table as a NumPy array. A two-dimensional array has a **shape**, here `(2, 3)`: 2 rows and 3 columns. Its two directions are called **axes**: axis 0 runs down the rows (it indexes `x`), axis 1 runs across the columns (it indexes `y`). `array.sum(axis=k)` adds along axis `k`, so that axis disappears from the result.

<!-- run:053-14 -->
```python
import numpy as np

twelfths = np.array([[2, 1, 3],
                     [1, 3, 2]])
joint = twelfths / 12
print("shape:", joint.shape)
print(joint.round(4))
print("sum over axis 1 (across each row, y summed out)    -> p_X:", joint.sum(axis=1).round(4))
print("sum over axis 0 (down each column, x summed out)   -> p_Y:", joint.sum(axis=0).round(4))
print("shapes of the two results:", joint.sum(axis=1).shape, joint.sum(axis=0).shape)
print("in twelfths:", twelfths.sum(axis=1), twelfths.sum(axis=0), " grand total", twelfths.sum())
```
<!-- out:053-14 -->
```text
shape: (2, 3)
[[0.1667 0.0833 0.25  ]
 [0.0833 0.25   0.1667]]
sum over axis 1 (across each row, y summed out)    -> p_X: [0.5 0.5]
sum over axis 0 (down each column, x summed out)   -> p_Y: [0.25   0.3333 0.4167]
shapes of the two results: (2,) (3,)
in twelfths: [6 6] [3 4 5]  grand total 12
```

- `np.array([[2, 1, 3], [1, 3, 2]])` builds the array of numerators from a list of two rows. Dividing by 12 gives floats.
- `joint.sum(axis=1)` adds across the columns inside each row. The result has shape `(2,)`: one number per row. That is `p_X`. Say: "sum over axis one; the y axis is summed out."
- `joint.sum(axis=0)` adds down the rows inside each column. The result has shape `(3,)`: one number per column. That is `p_Y`.
- The shape of the answer tells you which variable is left. Two numbers: the variable with two values, `X`. Three numbers: `Y`.
- `.round(4)` rounds for display. The floats are approximations (`1/3` prints as `0.3333`); the last line repeats the sums in whole twelfths, which are exact.

**Common mistake.** Summing over the wrong axis and labelling the result with the wrong variable. Writing `p_X = joint.sum(axis=0)` gives the three numbers `0.25, 0.3333, 0.4167`, which are the masses of `Y`. NumPy raises no error: the result is a valid array that sums to one. How to notice: `X` has two values, so `p_X` must have shape `(2,)`. A result of shape `(3,)` is the law of the other variable. The repair is the rule in words: the axis named in `sum(axis=…)` is the variable that is summed out. When both variables have the same number of values the shapes agree and this check cannot help; then test on a table whose row sums and column sums are visibly different.

#### Idea 3: joint, marginal and conditional are three different numbers

**How to think about it.** Take the pair `(1,1)` and compute three things.

1. Joint mass: `P(X=1,Y=1)=3/12=1/4`. A share of all the mass.
2. Marginal mass: `P(X=1)=6/12=1/2`. The whole row `X=1`, as a share of all the mass.
3. Conditional mass: `P(Y=1|X=1)=(3/12)/(6/12)=1/2`, and `P(X=1|Y=1)=(3/12)/(4/12)=3/4`. A cell as a share of its row, or as a share of its column. The next section does these.

The section's sentence "A marginal is not a conditional law: it adds masses without rescaling" says that a marginal answers "how much mass is in this row?", and a conditional answers "inside this row, how is the mass divided?".

One more fact, with numbers: the margins do not determine the cells. The table below has the same row sums (`1/2`, `1/2`) and the same column sums (`1/4`, `1/3`, `5/12`) as the lesson's table, and different cells. Its cells are the products of the margins, written over 24.

| X \ Y | Y=0 | Y=1 | Y=2 | row sum |
| --- | ---: | ---: | ---: | ---: |
| X=0 | 3/24 | 4/24 | 5/24 | 12/24 |
| X=1 | 3/24 | 4/24 | 5/24 | 12/24 |
| column sum | 6/24 | 8/24 | 10/24 | 24/24 |

`6/24=1/4`, `8/24=1/3`, `10/24=5/12`. The lesson's table over 24 is `4, 2, 6` and `2, 6, 4`. Two different joint laws, one pair of marginals.

**Why a researcher cares.** A table of counts of (previous word, next word) pairs is a joint table before normalisation, and its two margins are word-frequency tables. Take the tiny corpus of the main tutorial's [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md): "the cat sat on the mat the cat ate the rat", 11 words, so 10 adjacent pairs.

![A seven-by-seven grid of counts of adjacent word pairs in the sentence the cat sat on the mat the cat ate the rat, with the row for the previous word the outlined, row sums on the right and column sums at the bottom](../../figures/053_bigram_table.png)

Look first at the outlined top row: when the previous word is "the", the next word is "cat" twice, "mat" once and "rat" once. The hatched column on the right holds the row sums: how often each word appears as a previous word. The dotted row at the bottom holds the column sums: how often each word appears as a next word. The corner `10` is the number of pairs.

<!-- run:053-15 -->
```python
from fractions import Fraction

words = "the cat sat on the mat the cat ate the rat".split()
pairs = list(zip(words[:-1], words[1:]))
print(len(words), "words,", len(pairs), "pairs; the first three pairs:", pairs[:3])

joint = {}
for pair in pairs:
    joint[pair] = joint.get(pair, Fraction(0)) + Fraction(1, len(pairs))

previous = {}
following = {}
for (a, b), mass in joint.items():
    previous[a] = previous.get(a, Fraction(0)) + mass
    following[b] = following.get(b, Fraction(0)) + mass

print("joint mass of (the, cat):", joint[("the", "cat")])
print("marginal of the previous word, at the:", previous["the"])
print("marginal of the next word, at the    :", following["the"])
print("marginal of the next word, at cat    :", following["cat"])
print("word frequency of the in the 11 words:", Fraction(words.count("the"), len(words)))
```
<!-- out:053-15 -->
```text
11 words, 10 pairs; the first three pairs: [('the', 'cat'), ('cat', 'sat'), ('sat', 'on')]
joint mass of (the, cat): 1/5
marginal of the previous word, at the: 2/5
marginal of the next word, at the    : 3/10
marginal of the next word, at cat    : 1/5
word frequency of the in the 11 words: 4/11
```

- `words[:-1]` is every word except the last; `words[1:]` is every word except the first. `zip` pairs them position by position, which gives each word with the word after it.
- The first loop gives each pair occurrence the mass `1/10`. A pair that occurs twice, such as `("the", "cat")`, ends with `2/10=1/5`.
- The second loop is the marginal computation of snippet 053-13, with words in place of numbers.

Three different numbers describe "the": `2/5` as a previous word (4 of 10 pairs), `3/10` as a next word (3 of 10 pairs), and `4/11` as a word of the text (4 of 11 words). They differ because the first word of the text is never a "next" word and the last word is never a "previous" word. Section 16.2 of that chapter computes `P(the, cat)` as `0.5 × 4/11 = 0.18` using the word frequency `4/11`; with the pair table the joint mass is `2/10 = 0.2`. Both are legitimate for their own denominators. In research, the question "out of what?" for a marginal (pairs, tokens, sentences, documents) is the question to settle before two reported frequencies are compared.

## Conditional laws divide a positive marginal

When p_Y(y)>0, the **conditional PMF** of X given Y=y is

```text
p_{X|Y=y}(x)=p_{X,Y}(x,y)/p_Y(y).
```

Its sum over x is one because the numerator's column sum equals the denominator. It describes the restricted population in that column. In the table, `P(X=1|Y=1)=(3/12)/(4/12)=3/4`. Conversely, `P(Y=1|X=1)=(3/12)/(6/12)=1/2`. The opposite conditions use different margins.

If p_Y(y)=0, all the corresponding joint masses are zero, but the displayed conditional ratio is undefined. Assigning an all-zero conditional PMF would fail normalization as well as misusing the ratio. Our formulas condition only on positive-probability value events.

### Step by step: conditional laws, by "pick the row or column, then renormalise"

This part computes both conditional laws of the table in two moves, checks that each totals one, shows why a zero-mass condition has no conditional law, and separates `P(X=1|Y=1)` from `P(Y=1|X=1)`.

#### Idea 1: pick, then renormalise

**Say it aloud.** Read `p_{X|Y=y}(x)=p_{X,Y}(x,y)/p_Y(y)` symbol by symbol as "p sub X given Y equals y, of x, equals the joint mass at x, y divided by the mass of Y at y". The vertical bar is said "given". By meaning: "among the outcomes where Y is y, the share for which X is x". Read `P(X=1|Y=1)=3/4` as "the probability that X equals one given that Y equals one is three quarters". Do not say "the probability of X equals one divided by Y equals one": the bar is not a division sign, and `Y=1` is not a number. To **renormalise** a list of nonnegative numbers is to divide each by their total so that the new list totals one.

**How to think about it.**

1. *What kind of object is `p_{X|Y=y}`?* For one fixed `y`, it is a PMF of `X`: a list of masses, one per value `x`, that totals one. There is one such PMF for each `y` with positive mass. So "the conditional law of X given Y" is a family of PMFs, one per column.
2. *What is fixed and what varies?* Inside one conditional PMF, `y` is fixed (it chose the column) and `x` varies (down the column).
3. *The two moves.* Pick: keep only the column `Y=y`; throw the other columns away. Renormalise: the kept masses total `p_Y(y)`, not 1; divide each by `p_Y(y)`.
4. *Why divide by the column total?* Lesson 052 defined `P(A|B)=P(A∩B)/P(B)` for `P(B)>0`. Here `A={X=x}` and `B={Y=y}`. The numerator `P(A∩B)` is the cell. The denominator `P(B)` is the column sum.
5. *What stays the same?* The ratios between the kept masses. Renormalising changes the scale, not the shape.
6. *What would break it?* A column whose total is zero. Idea 2.

**By hand, every step.** The conditional law of `X` given `Y=1`.

1. Pick the column `Y=1`: the cells are `P(X=0,Y=1)=1/12` and `P(X=1,Y=1)=3/12`.
2. Add them: `1/12+3/12=4/12`. This is `p_Y(1)=1/3`. (Column sum.)
3. Divide the first cell by the total: `(1/12)/(4/12)`. To divide by a fraction, multiply by its reciprocal (lesson 004): `(1/12)×(12/4)=12/48=1/4`. Shortcut that is safe when the denominators are equal: the twelfths cancel and the answer is `1/4`, numerator over numerator.
4. Divide the second cell by the total: `(3/12)/(4/12)=3/4`.
5. So `p_{X|Y=1}(0)=1/4` and `p_{X|Y=1}(1)=3/4`.
6. Check: `1/4+3/4=1`. A conditional PMF totals one.
7. Check the ratios: before, `1/12 : 3/12` is `1:3`; after, `1/4 : 3/4` is `1:3`. Kept.

The conditional law of `Y` given `X=1`.

1. Pick the row `X=1`: `1/12`, `3/12`, `2/12`.
2. Add: `(1+3+2)/12=6/12`. This is `p_X(1)=1/2`.
3. Divide each cell by `6/12`: `1/6`, `3/6=1/2`, `2/6=1/3`.
4. So `p_{Y|X=1}(0)=1/6`, `p_{Y|X=1}(1)=1/2`, `p_{Y|X=1}(2)=1/3`.
5. Check: `1/6+1/2+1/3=1/6+3/6+2/6=6/6=1`.

All five conditional laws of the table, done the same way (each row of these two small tables totals one):

| given | X=0 | X=1 |
| --- | ---: | ---: |
| Y=0 (column total 3/12) | 2/3 | 1/3 |
| Y=1 (column total 4/12) | 1/4 | 3/4 |
| Y=2 (column total 5/12) | 3/5 | 2/5 |

| given | Y=0 | Y=1 | Y=2 |
| --- | ---: | ---: | ---: |
| X=0 (row total 6/12) | 2/6 = 1/3 | 1/6 | 3/6 = 1/2 |
| X=1 (row total 6/12) | 1/6 | 3/6 = 1/2 | 2/6 = 1/3 |

Why a conditional PMF always totals one, in symbols:

1. `Σ_x p_{X|Y=y}(x)=Σ_x p_{X,Y}(x,y)/p_Y(y)`. (Definition.)
2. `=(1/p_Y(y))×Σ_x p_{X,Y}(x,y)`. (The denominator does not depend on `x`, so it is a common factor: distributive law.)
3. `=(1/p_Y(y))×p_Y(y)`. (The sum of a column is the marginal: previous section.)
4. `=1`. (A nonzero number times its reciprocal. `p_Y(y)>0` is used here.)

**Picture.** Read each row of panels from left to right. Top row: in the left panel the column `Y=1` is outlined (the pick). The middle panel shows the two picked masses as bars; they total `1/3`. The right panel shows the same two bars after dividing by `1/3`; they total 1. The taller bar is three times the shorter one in both panels: the shape is kept. Bottom row: the same three steps for the row `X=1`. The vertical axes of the bar panels all run from 0 to 1, so the change of scale is visible.

![Two rows of three panels. In each row the first panel shows the joint table with one column or one row outlined, the second shows the outlined masses as bars, and the third shows the same bars after division by their total](../../figures/053_conditional_slices.png)

**In Python, line by line.**

<!-- run:053-16 -->
```python
from fractions import Fraction as F

joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}

def x_given_y(joint, y):
    picked = {x: mass for (x, yy), mass in joint.items() if yy == y}
    total = sum(picked.values(), F(0))
    print(f"   picked column Y={y}: {[str(m) for m in picked.values()]}, total {total}")
    if total == 0:
        raise ValueError(f"cannot condition on Y={y}: its probability is zero")
    return {x: mass / total for x, mass in picked.items()}

def y_given_x(joint, x):
    picked = {y: mass for (xx, y), mass in joint.items() if xx == x}
    total = sum(picked.values(), F(0))
    print(f"   picked row X={x}: {[str(m) for m in picked.values()]}, total {total}")
    if total == 0:
        raise ValueError(f"cannot condition on X={x}: its probability is zero")
    return {y: mass / total for y, mass in picked.items()}

law = x_given_y(joint, 1)
print("p(x | Y=1):", {x: str(m) for x, m in law.items()}, " total", sum(law.values()))
law = y_given_x(joint, 1)
print("p(y | X=1):", {y: str(m) for y, m in law.items()}, " total", sum(law.values()))
try:
    x_given_y(joint, 5)
except ValueError as error:
    print("error:", type(error).__name__, "-", error)
```
<!-- out:053-16 -->
```text
   picked column Y=1: ['1/12', '1/4'], total 1/3
p(x | Y=1): {0: '1/4', 1: '3/4'}  total 1
   picked row X=1: ['1/12', '1/4', '1/6'], total 1/2
p(y | X=1): {0: '1/6', 1: '1/2', 2: '1/3'}  total 1
   picked column Y=5: [], total 0
error: ValueError - cannot condition on Y=5: its probability is zero
```

- `picked = {x: mass for (x, yy), mass in joint.items() if yy == y}` is the pick. It goes through every cell, keeps the cells whose column `yy` equals the requested `y`, and stores each kept mass under its `x`. Say: "the masses of the cells in column y, keyed by x."
- `total = sum(picked.values(), F(0))` is the column sum, `p_Y(y)`.
- `if total == 0: raise ValueError(...)` refuses to divide when the condition has probability zero. `raise` stops the function with an error that names the problem (lesson 035).
- `{x: mass / total for x, mass in picked.items()}` is the renormalisation: every kept mass divided by the total.
- `try: ... except ValueError as error:` runs the call that is expected to fail and prints the error's type and message, so the program still ends normally.

With `Y=5`, no cell is picked, the list is empty, the total is 0, and the function reports the problem; it does not return a list of zeros or raise a bare `ZeroDivisionError`.

With NumPy, the same two moves are one line each. `joint.sum(axis=1, keepdims=True)` computes the row sums and keeps them as a column of shape `(2, 1)`; dividing the `(2, 3)` array by that column divides each row by its own sum. Stretching the column across the three columns in this way is called **broadcasting** (lesson 062 teaches the rule).

<!-- run:053-17 -->
```python
import numpy as np

joint = np.array([[2, 1, 3],
                  [1, 3, 2]]) / 12
row_sums = joint.sum(axis=1, keepdims=True)
col_sums = joint.sum(axis=0, keepdims=True)
print("row sums, shape", row_sums.shape, ":", row_sums.ravel().round(4))
print("col sums, shape", col_sums.shape, ":", col_sums.ravel().round(4))

y_given_x = joint / row_sums
x_given_y = joint / col_sums
print("p(y | x): each ROW is one conditional law")
print(y_given_x.round(4), " row totals", y_given_x.sum(axis=1).round(4))
print("p(x | y): each COLUMN is one conditional law")
print(x_given_y.round(4), " column totals", x_given_y.sum(axis=0).round(4))
print("P(Y=1 | X=1) =", y_given_x[1, 1].round(4), "  P(X=1 | Y=1) =", x_given_y[1, 1].round(4))
```
<!-- out:053-17 -->
```text
row sums, shape (2, 1) : [0.5 0.5]
col sums, shape (1, 3) : [0.25   0.3333 0.4167]
p(y | x): each ROW is one conditional law
[[0.3333 0.1667 0.5   ]
 [0.1667 0.5    0.3333]]  row totals [1. 1.]
p(x | y): each COLUMN is one conditional law
[[0.6667 0.25   0.6   ]
 [0.3333 0.75   0.4   ]]  column totals [1. 1. 1.]
P(Y=1 | X=1) = 0.5   P(X=1 | Y=1) = 0.75
```

- `keepdims=True` keeps the summed axis as an axis of length one, so `row_sums` has shape `(2, 1)` (a column) and `col_sums` has shape `(1, 3)` (a row).
- `.ravel()` flattens an array to one dimension for printing.
- `joint / row_sums` divides entry `[i, j]` by the sum of row `i`. In the result each row totals one: row `i` is the law of `Y` given `X=i`.
- `joint / col_sums` divides entry `[i, j]` by the sum of column `j`. In the result each column totals one: column `j` is the law of `X` given `Y=j`.
- `y_given_x[1, 1]` reads row 1, column 1. Both arrays have a number at position `[1, 1]`, and the two numbers answer different questions: `0.5` and `0.75`.

#### Idea 2: a condition of probability zero has no conditional law

**How to think about it.** `Y=5` never occurs in this model, so `p_Y(5)=0` and every joint mass `p_{X,Y}(x,5)` is 0. The formula would read `0/0`. Ask what each possible "answer" would violate. A list of zeros does not total one, so it is not a PMF. Any other list would be an invention: the model contains no outcomes with `Y=5` from which to compute shares. The honest statement is "undefined", and the section restricts all its formulas to conditions of positive probability.

**Common mistake.** Dividing a picked column by the wrong margin. To get the law of `X` given `Y=1`, a reader picks the column `1/12, 3/12` and divides each cell by its row sum `6/12`, the number printed beside the cell in the margin. The results are `1/6` and `1/2`, which total `2/3`, not 1. How to notice: a conditional PMF must total one, so add it up. The repair: the divisor is the total of what you picked. Picked a column: divide by that column's sum. Picked a row: divide by that row's sum.

A second form of the same mistake is reversing the condition. `P(X=1|Y=1)=3/4` and `P(Y=1|X=1)=1/2` share the numerator `3/12` and differ in the denominator: `4/12` (the column) against `6/12` (the row). Lesson 052's inspection example made the same point with "probability of a defect given a flag" against "probability of a flag given a defect".

**Why a researcher cares.** A language model's output at one position is a conditional PMF: the law of the next token given the context. In a count-based model it is computed by exactly these two moves. [code/10_information_theory.py](../../../code/10_information_theory.py), lines 136 to 140, is the method `prob(self, ctx, c)` of the class `CharNGram`: `row = self.counts.get(tuple(ctx), None)` picks the row for the context, `tot = sum(row.values()) if row else 0` is the row sum, `cnt = row[c] if row else 0` is the cell count, and the returned value is `(cnt + self.alpha) / (tot + self.alpha * self.V)`: the cell divided by the row total, with a small constant `alpha` added to every count. That constant is there for the problem in Idea 2: a context never seen in the training text has row total zero, and without `alpha` its conditional law would be `0/0`. (For such a context `get` returns `None`; the two `if row else 0` tests turn that into `tot = 0` and `cnt = 0`. Without them, `None.values()` would raise `AttributeError`.) A neural model reaches the same kind of object by a different route: [Chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md) explains that softmax divides by a sum so that the outputs total one, which is a renormalisation. For the outlined row of the pair-count figure, the next-word law given "the" is `2/4`, `1/4`, `1/4` on "cat", "mat", "rat": the `P(cat | the) = 2/4 = 0.5` of section 16.2.

## Independence is equivalent to joint mass factorization

X and Y are **independent** when for every pair of value sets A,B, the events {X∈A} and {Y∈B} are independent. For finite or countable ranges, this is equivalent to

```text
p_{X,Y}(x,y)=p_X(x)p_Y(y)       for every pair x,y.
```

One direction follows by choosing singleton sets. Conversely, if the masses factor, the probability of X∈A and Y∈B is the sum of p_X(x)p_Y(y) over those pairs. For finite selections this factors into the product of the two finite marginal sums. Increasing the selections gives the product P(X∈A)P(Y∈B), using the nonnegative regrouping argument and the limit law for products. Every finite pair selection is contained in a finite rectangle of selected x and y values, so this procedure captures the entire joint sum.

In the table, p_{X,Y}(0,0)=1/6 while p_X(0)p_Y(0)=1/8, disproving independence. One failing pair suffices; checking only a few agreeing pairs does not prove the universal condition. When independence does hold, conditioning on any positive-mass Y value leaves X's entire PMF unchanged.

A finite collection X₁,…,Xₙ is **mutually independent** when, for every choice of one value set Aᵢ for each variable,

```text
P(X₁∈A₁,…,Xₙ∈Aₙ)=∏_{i=1}^n P(Xᵢ∈Aᵢ).
```

The comma means that all the displayed events occur together. Taking Aᵢ to be the entire range for variables outside a selected subcollection gives the same factorization for that subcollection, since those factors are one. Thus mutual independence includes every pair's independence, but pairwise independence alone need not give this full condition: use lesson 052's three-event counterexample and assign one when the corresponding event occurs and zero otherwise. These zero/one variables are called the events' **indicator variables**. For finite or countable ranges, mutual independence is equivalent to factorization of the joint PMF into all n marginal PMFs. Singleton choices prove necessity. For sufficiency, repeat the nonnegative regrouping argument above over finite rectangles with n coordinates, factor each finite sum, and increase the finite selections; every finite selection of tuples lies in such a rectangle. Only a finite number n of variables is being considered here.

### Step by step: independence as "the table equals the product of its margins"

This part tests the factorization in all six cells, builds the table that the margins would give if the variables were independent, slows down the proof that factorization of cells implies independence of every pair of events, and works the three-variable example in which every pair is independent and the three together are not.

**A correction to the text above.** The text defines independence "for every pair of value sets A,B" and mutual independence "for every choice of one value set Aᵢ". For a general real random variable this needs a qualification. Measurability, as defined in the first section, speaks only of thresholds `(−∞,t]`, and for an arbitrary set `A` of real numbers the set `{X∈A}` need not be in the event family, so `P(X∈A)` may have no meaning. The sets for which `{X∈A}` is guaranteed to be an event are the **Borel sets**: the smallest family of subsets of `ℝ` that contains every interval and is closed under complements and countable unions (that thresholds suffice to give all of them is a standard result of measure theory, not proved in this course). So the general definitions should read "for every pair of Borel sets `A,B`" and "for every choice of one Borel set `Aᵢ`". In this lesson's setting nothing changes: when `X` has a countable range, every set of values has an event inverse image (the first section's remark "any chosen group of its values also has an event inverse image"), so "every value set" is correct as written for the finite and countable variables used here.

#### Idea 1: the factorization test, cell by cell

**Say it aloud.** Read `p_{X,Y}(x,y)=p_X(x)p_Y(y) for every pair x,y` as "the joint mass at x, y equals the mass of X at x times the mass of Y at y, for every pair". By meaning: "each cell equals its row total times its column total". Say the words "for every pair" aloud each time; they are half of the statement. Say "X and Y are independent", not "X and Y are unrelated" or "X and Y are different": independence is a statement about a probability model, and it has this one exact meaning.

**How to think about it.**

1. *What kind of statement is independence?* A universal statement: something holds for all pairs of value sets `A`, `B`. To prove a universal statement, every case must be covered. To disprove it, one failing case is enough (lesson 010).
2. *What does the factorization form buy?* It replaces "all pairs of sets" by "all pairs of single values": for a 2-by-3 table, six checks.
3. *What is fixed and what varies?* The joint table is fixed, and the margins are computed from it. The cell `(x,y)` varies over the table.
4. *What is the smallest example?* Two independent fair coin tosses: every cell is `1/4=(1/2)(1/2)`.
5. *What would break it?* A single cell that differs from its row total times its column total.
6. *What is it not saying?* It does not say the two variables have the same law. It does not say they never take the same value. It says that knowing one changes nothing about the law of the other.

**By hand, every step.** Margins: `p_X(0)=p_X(1)=1/2`; `p_Y(0)=1/4`, `p_Y(1)=1/3`, `p_Y(2)=5/12`. Write everything over 24 so that cells and products can be compared as whole numbers.

1. Cell `(0,0)`: joint `2/12=4/24`. Product `(1/2)(1/4)=1/8=3/24`. `4≠3`. Fails.
2. Cell `(0,1)`: joint `1/12=2/24`. Product `(1/2)(1/3)=1/6=4/24`. Fails.
3. Cell `(0,2)`: joint `3/12=6/24`. Product `(1/2)(5/12)=5/24`. Fails.
4. Cell `(1,0)`: joint `1/12=2/24`. Product `3/24`. Fails.
5. Cell `(1,1)`: joint `3/12=6/24`. Product `4/24`. Fails.
6. Cell `(1,2)`: joint `2/12=4/24`. Product `5/24`. Fails.

Step 1 alone disproves independence; that is the section's argument and exercise 7. Steps 2 to 6 were not needed for the conclusion. They are written out so that the differences can be read: `+1, −2, +1` in the first row and `−1, +2, −1` in the second, in twenty-fourths.

Check by a different route: the differences must total zero along every row and down every column, because the joint table and the product table have the same margins. First row: `1−2+1=0`. Second row: `−1+2−1=0`. Columns: `1−1=0`, `−2+2=0`, `1−1=0`. They do.

A second check through conditioning: if `X` and `Y` were independent, the law of `X` given `Y=y` would be the same for every `y`. The previous part found `2/3, 1/3` given `Y=0`; `1/4, 3/4` given `Y=1`; `3/5, 2/5` given `Y=2`. Three different laws, none equal to the marginal `1/2, 1/2`. Dependent.

Why factorization makes conditioning do nothing, in symbols. Suppose every cell factors and `p_Y(y)>0`.

1. `p_{X|Y=y}(x)=p_{X,Y}(x,y)/p_Y(y)`. (Definition of the conditional PMF.)
2. `=p_X(x)p_Y(y)/p_Y(y)`. (Factorization hypothesis.)
3. `=p_X(x)`. (Cancel the nonzero factor `p_Y(y)`.)

So under independence every column, renormalised, is the same list: the marginal of `X`.

**Picture.** Look at the left panel: the lesson's joint table, written in twenty-fourths. Then the middle panel: the table whose cells are row total times column total. Its two rows are identical, because the row totals are equal. The right panel is left minus middle, with the sign written in each cell (purple shades for positive, orange for negative, and the sign is in the text). Conclude: independence would make the right panel all zeros; here no cell is zero.

![Three heatmaps side by side: the joint table in twenty-fourths, the product of its marginals in twenty-fourths, and their difference with a plus or minus sign written in every cell](../../figures/053_independence_compare.png)

**In Python, line by line.**

<!-- run:053-18 -->
```python
from fractions import Fraction as F

def margins(joint):
    p_X, p_Y = {}, {}
    for (x, y), mass in joint.items():
        p_X[x] = p_X.get(x, F(0)) + mass
        p_Y[y] = p_Y.get(y, F(0)) + mass
    return p_X, p_Y

def independent(joint, show=True):
    p_X, p_Y = margins(joint)
    all_equal = True
    for x in sorted(p_X):
        for y in sorted(p_Y):
            cell = joint.get((x, y), F(0))
            product = p_X[x] * p_Y[y]
            if show:
                print(f"   ({x},{y}): joint {str(cell):>4}   product {str(product):>4}   equal {cell == product}")
            all_equal = all_equal and (cell == product)
    return all_equal

lesson = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
          (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
print("lesson table:")
print("independent:", independent(lesson))

p_X, p_Y = margins(lesson)
product_table = {(x, y): p_X[x] * p_Y[y] for x in p_X for y in p_Y}
print("product-of-margins table:", {k: str(v) for k, v in product_table.items()})
print("same margins as the lesson table:", margins(product_table) == margins(lesson))
print("independent:", independent(product_table, show=False))
```
<!-- out:053-18 -->
```text
lesson table:
   (0,0): joint  1/6   product  1/8   equal False
   (0,1): joint 1/12   product  1/6   equal False
   (0,2): joint  1/4   product 5/24   equal False
   (1,0): joint 1/12   product  1/8   equal False
   (1,1): joint  1/4   product  1/6   equal False
   (1,2): joint  1/6   product 5/24   equal False
independent: False
product-of-margins table: {(0, 0): '1/8', (0, 1): '1/6', (0, 2): '5/24', (1, 0): '1/8', (1, 1): '1/6', (1, 2): '5/24'}
same margins as the lesson table: True
independent: True
```

- `margins(joint)` is the marginal computation from the previous part, returned as a pair of dictionaries.
- In `independent`, the two nested `for` loops visit every pair `(x, y)` of a value of `X` and a value of `Y`: all six.
- `joint.get((x, y), F(0))` reads the cell, or zero when the table has no entry for that pair. A missing cell is a cell of mass zero, and it must still equal the product, so it has to be tested.
- `all_equal = all_equal and (cell == product)` stays `True` only while every cell tested so far has matched. One mismatch makes it `False` for good. This is "for every pair" in code.
- `product_table = {(x, y): p_X[x] * p_Y[y] for x in p_X for y in p_Y}` builds the table that these margins would have under independence.
- The last lines confirm that the product table has the same margins and passes the test.

**Common mistake.** Checking some cells, finding agreement, and declaring independence. In the table below, with `X` in `{0,1}` and `Y` in `{0,1,2}`, the two cells in the middle column match their products, and the other four do not.

<!-- run:053-19 -->
```python
from fractions import Fraction as F

joint = {(0, 0): F(1, 4), (0, 1): F(1, 4), (0, 2): F(0),
         (1, 0): F(0),    (1, 1): F(1, 4), (1, 2): F(1, 4)}
p_X = {x: sum(m for (xx, y), m in joint.items() if xx == x) for x in (0, 1)}
p_Y = {y: sum(m for (x, yy), m in joint.items() if yy == y) for y in (0, 1, 2)}
print("p_X:", {k: str(v) for k, v in p_X.items()}, " p_Y:", {k: str(v) for k, v in p_Y.items()})

partial = all(joint[(x, 1)] == p_X[x] * p_Y[1] for x in (0, 1))
full = all(joint[(x, y)] == p_X[x] * p_Y[y] for x in (0, 1) for y in (0, 1, 2))
print("check only the column Y=1:", partial)
print("check every cell         :", full)
print("the cell (0,2): joint", joint[(0, 2)], " product", p_X[0] * p_Y[2])
```
<!-- out:053-19 -->
```text
p_X: {0: '1/2', 1: '1/2'}  p_Y: {0: '1/4', 1: '1/2', 2: '1/4'}
check only the column Y=1: True
check every cell         : False
the cell (0,2): joint 0  product 1/8
```

The partial check prints `True` and the full check prints `False`. The cell `(0,2)` has mass 0 while its margins are both positive: `X=0` and `Y=2` each occur, and never together. A zero cell with positive margins always disproves independence, and it is the quickest thing to look for in a table. The built-in function `all(...)` returns `True` only after every offered check succeeds; it stops at the first false check. The repair is to offer every cell to the test, so a failing cell cannot be omitted.

#### Idea 2: from factoring cells to factoring every pair of events

The definition of independence speaks of every pair of value sets `A` and `B`. The section proves that factoring the single cells is enough. Here is that proof for finite sets, with every step.

**By hand, every step.** *To show:* `P(X∈A,Y∈B)=P(X∈A)P(Y∈B)`. *May assume:* `p_{X,Y}(x,y)=p_X(x)p_Y(y)` for every pair.

1. `{X∈A,Y∈B}` is the disjoint union of the events `{X=x,Y=y}` over `x` in `A` and `y` in `B`. (Each outcome has one pair of values.)
2. `P(X∈A,Y∈B)=Σ_{x∈A}Σ_{y∈B}p_{X,Y}(x,y)`. (Additivity.)
3. `=Σ_{x∈A}Σ_{y∈B}p_X(x)p_Y(y)`. (The hypothesis, used once per cell.)
4. `=Σ_{x∈A}[p_X(x)Σ_{y∈B}p_Y(y)]`. (Inside the inner sum `p_X(x)` does not depend on `y`; factor it out: distributive law.)
5. `=[Σ_{x∈A}p_X(x)]×[Σ_{y∈B}p_Y(y)]`. (The bracket `Σ_{y∈B}p_Y(y)` does not depend on `x`; factor it out of the outer sum: distributive law again.)
6. `=P(X∈A)×P(Y∈B)`. (Definition of the law from the PMF, section on mass functions.)

Concrete instance with the product-of-margins table, `A={1}` and `B={1,2}`: the cells are `4/24` and `5/24`, total `9/24=3/8`. And `P(X=1)P(Y∈{1,2})=(1/2)(1/3+5/12)=(1/2)(9/12)=9/24`. Equal.

For countably infinite `A` or `B`, steps 2 to 5 are first done for finite parts of `A` and `B` and then the finite parts are enlarged. The section's remark that "every finite pair selection is contained in a finite rectangle" is what lets the nonnegative-regrouping fact apply: any finite set of cells sits inside some block (finitely many rows) × (finitely many columns), and for blocks the computation above is exact.

The enlarging, written out for countably infinite `A` and `B`:

1. List the members of `A` as `a_1, a_2, a_3, …` and those of `B` as `b_1, b_2, b_3, …`. (They are sets of values of a countable range, so they can be listed.)
2. For each `k`, let `A_k={a_1,…,a_k}` and `B_k={b_1,…,b_k}`: the first `k` members. These are finite, so steps 1 to 6 give `P(X∈A_k,Y∈B_k)=P(X∈A_k)P(Y∈B_k)`.
3. As `k` grows, the events `{X∈A_k}` increase, and their union is `{X∈A}`: an outcome whose `X` value is `a_i` is in `{X∈A_k}` for every `k≥i`. So `P(X∈A_k)→P(X∈A)`. (Continuity from below, proved in the section on monotone event limits.) In the same way `P(Y∈B_k)→P(Y∈B)`.
4. The events `{X∈A_k,Y∈B_k}` also increase, and their union is `{X∈A,Y∈B}`: an outcome with `X=a_i` and `Y=b_j` is in them for every `k≥i` and `k≥j`. So `P(X∈A_k,Y∈B_k)→P(X∈A,Y∈B)`. (Continuity from below again.)
5. The limit of a product of two convergent sequences is the product of their limits (limit laws, lesson 037). So the right side of step 2 tends to `P(X∈A)P(Y∈B)`.
6. Both sides of the equation in step 2 are the same number for every `k`, so their limits are equal: `P(X∈A,Y∈B)=P(X∈A)P(Y∈B)`.

Step 4 is where the "finite rectangle" remark is used: the cell `(a_i,b_j)` lies in the square block `A_k×B_k` as soon as `k` is at least `i` and `j`, so the blocks together cover every cell. If one of the sets is finite, use all of it in every `A_k` (or `B_k`) once `k` passes its size.

The other direction of the equivalence is immediate: if independence holds for all sets, take `A={x}` and `B={y}`.

#### Idea 3: three variables, pairwise independent and not mutually independent

**Say it aloud.** Read `P(X₁∈A₁,…,Xₙ∈Aₙ)=∏_{i=1}^n P(Xᵢ∈Aᵢ)` as "the probability that X one is in A one, and so on, and X n is in A n, equals the product, for i from one to n, of the probability that X i is in A i". `∏` is the capital Greek letter pi and means "multiply these together", as `Σ` means "add these together". "Mutually independent" means the product rule holds for the whole collection at once. "Pairwise independent" means it holds for each two.

**How to think about it.** An **indicator variable** of an event is the variable that is 1 on the outcomes in the event and 0 on the others. Take two independent fair coin tosses, and three events: `A` = "first coin is heads", `B` = "second coin is heads", `C` = "the two coins show the same face". Let `I_A`, `I_B`, `I_C` be their indicators. Ask: if I know any one indicator, does it change the law of any other one? If I know two of them, what do I know about the third?

**By hand, every step.**

1. The outcomes `HH`, `HT`, `TH`, `TT` each have weight `1/4`.
2. `(I_A,I_B,I_C)` at `HH` is `(1,1,1)`; at `HT` it is `(1,0,0)`; at `TH` it is `(0,1,0)`; at `TT` it is `(0,0,1)`.
3. Each indicator is 1 on two outcomes: `P(I_A=1)=P(I_B=1)=P(I_C=1)=2/4=1/2`.
4. Pair `(I_A,I_B)`: the four value pairs `(1,1)`, `(1,0)`, `(0,1)`, `(0,0)` occur at one outcome each, mass `1/4=(1/2)(1/2)`. Factorizes.
5. Pair `(I_A,I_C)`: the pairs are `(1,1)` at `HH`, `(1,0)` at `HT`, `(0,0)` at `TH`, `(0,1)` at `TT`. Each has mass `1/4`. Factorizes.
6. Pair `(I_B,I_C)`: `(1,1)`, `(0,0)`, `(1,0)`, `(0,1)`, one outcome each. Factorizes.
7. All three: `P(I_A=1,I_B=1,I_C=1)=P({HH})=1/4`. The product of the three marginals is `(1/2)(1/2)(1/2)=1/8`. `1/4≠1/8`. Not mutually independent.
8. Another view of step 7: `P(I_A=1,I_B=1,I_C=0)=0`, since two heads are the same face. The product would be `1/8`.

Any two of the three indicators determine the third, yet no single one says anything about another single one.

**In Python, line by line.**

<!-- run:053-20 -->
```python
from fractions import Fraction as F
from itertools import product

weight = {"HH": F(1, 4), "HT": F(1, 4), "TH": F(1, 4), "TT": F(1, 4)}
I_A = {w: int(w[0] == "H") for w in weight}
I_B = {w: int(w[1] == "H") for w in weight}
I_C = {w: int(w[0] == w[1]) for w in weight}
variables = {"I_A": I_A, "I_B": I_B, "I_C": I_C}

def prob(test):
    return sum((weight[w] for w in weight if test(w)), F(0))

for first, second in [("I_A", "I_B"), ("I_A", "I_C"), ("I_B", "I_C")]:
    U, V = variables[first], variables[second]
    ok = all(prob(lambda w: U[w] == u and V[w] == v) == prob(lambda w: U[w] == u) * prob(lambda w: V[w] == v)
             for u, v in product((0, 1), repeat=2))
    print(f"{first} and {second}: all four cells factor: {ok}")

triple = prob(lambda w: I_A[w] == 1 and I_B[w] == 1 and I_C[w] == 1)
print("P(I_A=1, I_B=1, I_C=1) =", triple, "  product of the three marginals =", F(1, 2) ** 3)
print("mutually independent:", all(
    prob(lambda w: (I_A[w], I_B[w], I_C[w]) == (a, b, c))
    == prob(lambda w: I_A[w] == a) * prob(lambda w: I_B[w] == b) * prob(lambda w: I_C[w] == c)
    for a, b, c in product((0, 1), repeat=3)))
```
<!-- out:053-20 -->
```text
I_A and I_B: all four cells factor: True
I_A and I_C: all four cells factor: True
I_B and I_C: all four cells factor: True
P(I_A=1, I_B=1, I_C=1) = 1/4   product of the three marginals = 1/8
mutually independent: False
```

- `int(w[0] == "H")` turns the test "the first letter is H" into 1 or 0. `w[0]` is the first character of the outcome's name and `w[1]` the second.
- `itertools.product((0, 1), repeat=2)` yields every pair of values from `(0, 1)`: `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`. With `repeat=3` it yields the eight triples. It is a library function for "every combination"; it has nothing to do with multiplying numbers.
- For each pair of variables, all four cell checks succeed, so `all` evaluates all four. For the triple, the generator offers eight cells, but `all` stops as soon as one check is false. Its first cell is `(0,0,0)`: none of the four outcomes gives that triple, so its joint mass is 0, while the product of its marginal masses is `(1/2)³=1/8`. That failure already disproves mutual independence; the other seven triple checks are not evaluated. The Python documentation's equivalent code says `if not element: return False` (primary source 18).

**Why a researcher cares.** Independence is the assumption most often made silently. Treating the tokens of a text as independent is the unigram model of [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md): its joint law is by construction the product of margins. The pair-count table of the previous parts shows how far that is from the text: `P(previous=the, next=cat)=2/10=20/100`, and the product of the margins is `(4/10)(2/10)=8/100`. The measured cost of ignoring this dependence is in section 16.7 of that chapter: on held-out characters the unigram model needs 5.0993 bits per character and the bigram model 4.1916. In experiments the same assumption hides in the phrase "independent samples": sentences from one document, or runs that share a random seed, may be dependent. An uncertainty calculation that assumes independence needs justification; ignoring dependence can either understate or overstate uncertainty, as the convolution section explains. The three-indicator example is the reason a check of pairs is not a check of the whole: features that look unrelated two at a time can determine each other three at a time.

## Functions of variables collect masses over inverse images

For a fixed function g on X's range, Z=g(X) means Z(ω)=g(X(ω)). Its **pushforward law**, the law after applying the map, is

```text
p_Z(z)=Σ over x with g(x)=z of p_X(x).
```

The inverse-image events are disjoint value events, so additivity proves the formula. The resulting range remains countable and its value events are measurable. A many-to-one map combines masses; it does not redistribute them equally among the remaining values.

For X taking −1,0,1 with masses 1/4,1/2,1/4, the square Z=X² has mass 1/2 at zero and 1/2 at one. Both −1 and one contribute to the latter. For a function of two variables, sum the joint masses over all pairs producing the requested value. In the table, X+Y=2 arises from (0,2) and (1,1), giving probability 1/2.

If X and Y are independent, then g(X) and h(Y) are independent: events involving these transformed variables are inverse-image value sets for X and Y, to which their independence applies. This does not make X independent of g(X); those two objects generally share information from the same outcome.

### Step by step: the law of a function of a variable

This part computes the law of `X²` and of `X+Y` by grouping, with every mass followed from its old value to its new one, and slows down the two claims at the end of the section: functions of independent variables are independent, and `X` is generally not independent of `g(X)`.

#### Idea 1: apply the function to the values, keep the masses, merge the collisions

**Say it aloud.** Read `Z=g(X)` as "Z equals g of X", meaning "Z is the variable that first records X and then applies g to the recorded value": `Z(ω)=g(X(ω))`. Read `p_Z(z)=Σ over x with g(x)=z of p_X(x)` as "the mass of Z at z is the sum of the masses of X at all the values x that g sends to z". The name **pushforward** says what happens to the masses: each mass is pushed along `g` from the old value to the new value. Do not say "apply g to the probabilities": `g` acts on values; masses are only carried and added.

**How to think about it.**

1. *What kind of object is `Z`?* A random variable: the composition of two functions, outcome → `X(ω)` → `g(X(ω))`.
2. *What is the recipe for its law?* Three moves. Relabel every value `x` as `g(x)`. Carry each mass with its value. Where two old values receive the same new label, add their masses.
3. *What is fixed and what varies?* The masses are fixed; none is created, destroyed or split. The labels change.
4. *When do masses merge?* When `g` sends two different values to one output: a **many-to-one** function. Squaring sends `−1` and `1` both to `1`.
5. *What is the smallest example?* A fair bit `X` and the constant function `g(x)=7`: both masses merge at 7, and `Z` has mass 1 there.
6. *What is it not saying?* It does not say the new values are equally likely, and it does not say each new value inherits "its share" of the total.

**By hand, every step.** `X` takes `−1`, `0`, `1` with masses `1/4`, `1/2`, `1/4`. Find the law of `Z=X²`.

1. Relabel `−1`: `(−1)²=1`. The mass `1/4` goes to the value 1.
2. Relabel `0`: `0²=0`. The mass `1/2` goes to the value 0.
3. Relabel `1`: `1²=1`. The mass `1/4` goes to the value 1.
4. Merge at the value 1: `1/4+1/4=1/2`. (Additivity: `{Z=1}={X=−1}∪{X=1}`, a disjoint union.)
5. So `p_Z(0)=1/2` and `p_Z(1)=1/2`.
6. Check: `1/2+1/2=1`. No mass was lost.

Exercise 8 by the same recipe: masses `1/2`, `1/4`, `1/8`, `1/8` at `−2`, `−1`, `1`, `2`.

1. `(−2)²=4`: mass `1/2` goes to 4. `(−1)²=1`: mass `1/4` goes to 1. `1²=1`: mass `1/8` goes to 1. `2²=4`: mass `1/8` goes to 4.
2. Merge at 1: `1/4+1/8=2/8+1/8=3/8`. Merge at 4: `1/2+1/8=4/8+1/8=5/8`.
3. Check: `3/8+5/8=1`.

#### Idea 2: a function of two variables groups cells of the joint table

**Say it aloud.** "The mass of X plus Y at s is the sum of the joint masses over all cells x, y with x plus y equal to s."

**How to think about it.** `S=X+Y` is a function of the pair `(X,Y)`. The masses to push forward are the cells of the joint table, not the margins. Each cell gets the label `x+y`; cells with the same label merge. In the table the cells with one label lie along a diagonal line from lower left to upper right. That direction comes from the table's layout: `X` grows down the rows and `Y` grows to the right along the columns, so moving one row down (`x` up by one) and one column left (`y` down by one) keeps `x+y` fixed. On ordinary axes, with `x` to the right and `y` upward, the same cells lie on a line from upper left to lower right.

**By hand, every step.** The law of `S=X+Y` for the lesson's table (exercise 9).

1. Label each cell with `x+y`: `(0,0)→0`, `(0,1)→1`, `(0,2)→2`, `(1,0)→1`, `(1,1)→2`, `(1,2)→3`.
2. `s=0`: only the cell `(0,0)`. `p_S(0)=2/12=1/6`.
3. `s=1`: cells `(0,1)` and `(1,0)`. `p_S(1)=1/12+1/12=2/12=1/6`.
4. `s=2`: cells `(0,2)` and `(1,1)`. `p_S(2)=3/12+3/12=6/12=1/2`.
5. `s=3`: only the cell `(1,2)`. `p_S(3)=2/12=1/6`.
6. Check: `2/12+2/12+6/12+2/12=12/12=1`. Every cell was used exactly once.

**Picture.** Look at the left panel: the six cells of the joint table, each with its mass and its label `x + y`. Cells with the same label share a colour and a hatch pattern, and they sit on one diagonal. In the right panel, each patterned bar is the total of one diagonal: `1/6`, `1/6`, `1/2`, `1/6`. (The white bars belong to the next section.) Conclude: the law of the sum is the joint table added along diagonals.

![Left: the six cells of the joint table, each labelled with its mass and with the value of x plus y, cells of equal sum sharing a hatch pattern. Right: a bar chart of the law of X plus Y with patterned bars one sixth, one sixth, one half and one sixth, beside white bars one eighth, seven twenty-fourths, three eighths and five twenty-fourths](../../figures/053_sum_diagonals.png)

**In Python, line by line.** One function serves both ideas: it takes a PMF (a dictionary from values to masses) and a function `g`, and returns the PMF of `g` applied to the value. For the sum, the "values" are the pairs `(x, y)`.

<!-- run:053-21 -->
```python
from fractions import Fraction as F

def pushforward(pmf, g):
    new = {}
    for value, mass in pmf.items():
        label = g(value)
        new[label] = new.get(label, F(0)) + mass
        print(f"   value {str(value):>6} with mass {str(mass):>4} -> label {label}; mass at {label} is now {new[label]}")
    return dict(sorted(new.items()))

p_X = {-1: F(1, 4), 0: F(1, 2), 1: F(1, 4)}
print("law of X squared:")
p_Z = pushforward(p_X, lambda x: x * x)
print({z: str(m) for z, m in p_Z.items()}, " total", sum(p_Z.values()))

joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
print("law of X + Y:")
p_S = pushforward(joint, lambda pair: pair[0] + pair[1])
print({s: str(m) for s, m in p_S.items()}, " total", sum(p_S.values()))
```
<!-- out:053-21 -->
```text
law of X squared:
   value     -1 with mass  1/4 -> label 1; mass at 1 is now 1/4
   value      0 with mass  1/2 -> label 0; mass at 0 is now 1/2
   value      1 with mass  1/4 -> label 1; mass at 1 is now 1/2
{0: '1/2', 1: '1/2'}  total 1
law of X + Y:
   value (0, 0) with mass  1/6 -> label 0; mass at 0 is now 1/6
   value (0, 1) with mass 1/12 -> label 1; mass at 1 is now 1/12
   value (0, 2) with mass  1/4 -> label 2; mass at 2 is now 1/4
   value (1, 0) with mass 1/12 -> label 1; mass at 1 is now 1/6
   value (1, 1) with mass  1/4 -> label 2; mass at 2 is now 1/2
   value (1, 2) with mass  1/6 -> label 3; mass at 3 is now 1/6
{0: '1/6', 1: '1/6', 2: '1/2', 3: '1/6'}  total 1
```

- `label = g(value)` applies the function to one value. For the square, `g` is `lambda x: x * x`. For the sum, `g` is `lambda pair: pair[0] + pair[1]`: it receives the pair `(x, y)` and adds its two entries.
- `new[label] = new.get(label, F(0)) + mass` carries the mass to its new label and merges it with whatever is already there.
- The trace prints one line per old value: where its mass went and the running total at that label.
- This is the same accumulation pattern as the marginal computation. A marginal is a pushforward too: the function is `lambda pair: pair[0]`, "keep x and forget y".

**Common mistake.** Listing the possible values of `g(X)` and giving them equal masses. For `X+Y` the possible sums are 0, 1, 2, 3, and the wrong law is `1/4` each. The true law is `1/6`, `1/6`, `1/2`, `1/6`: the sum 2 is three times as likely as each of the others. The lesson's translation-practice section asks for this repair: "possible labels do not specify their weights". How to notice: ask where each mass came from; a mass that cannot be traced to cells of the table was invented. A second form of the mistake is to compute the law of `X+Y` from the two margins as if the table were not needed; the next section shows that this gives `1/8` for the sum 0 in place of `1/6`.

#### Idea 3: functions of independent variables are independent; `X` and `g(X)` generally are not

**By hand, every step.** *To show:* if `X` and `Y` are independent then `g(X)` and `h(Y)` are independent. *May assume:* for all value sets `A'`, `B'`, `P(X∈A',Y∈B')=P(X∈A')P(Y∈B')`.

1. Take any sets `A` and `B` of output values. The event `{g(X)∈A}` is the set of outcomes whose `X` value is sent into `A` by `g`.
2. Let `A'` be the set of all `x` with `g(x)∈A` (the inverse image of `A` under `g`). Then `{g(X)∈A}={X∈A'}`: the same set of outcomes, described by a test on `X`. (Definition of inverse image.) Worked solution 12 writes this set as `g⁻¹(A)`, read "g inverse of A": `g⁻¹(A)={x : g(x)∈A}`. The notation names the inverse image of a set and does not require `g` to have an inverse function. For `g(x)=x²`, which has no inverse function on all of ℝ, `g⁻¹({1})={−1,1}` and `g⁻¹({−1})=∅`.
3. In the same way let `B'` be the set of `y` with `h(y)∈B`. Then `{h(Y)∈B}={Y∈B'}`.
4. `P(g(X)∈A,h(Y)∈B)=P(X∈A',Y∈B')`. (Steps 2 and 3.)
5. `=P(X∈A')P(Y∈B')`. (Independence of `X` and `Y`, applied to the sets `A'` and `B'`. This is where the hypothesis is used, and it is why the definition was stated for all sets and not only single values.)
6. `=P(g(X)∈A)P(h(Y)∈B)`. (Steps 2 and 3 again.)

Why the same argument fails for `X` and `g(X)`: in step 5 the two events would be `{X∈A'}` and `{X∈B'}`, two events about the same variable, and no hypothesis says those are independent. The counterexample in worked solution 12, slowly: a fair bit `X` and `g(x)=x`.

1. `P(X=1,g(X)=1)=P(X=1)=1/2`. (The two tests are the same test.)
2. `P(X=1)P(g(X)=1)=(1/2)(1/2)=1/4`.
3. `1/2≠1/4`. Not independent.

One exception shows that "generally" is the right word: if `g` is constant, `g(X)` is one fixed number, and a constant is independent of every variable (the event `{g(X)∈A}` is either `Ω` or `∅`).

**Why a researcher cares.** Most reported metrics are laws of functions of random variables. "Is the model's top prediction correct?" is the function `g(prediction, target) = 1 if they are equal, else 0`, applied to a joint law of predictions and targets; accuracy is the mass that this pushforward puts on 1. [Chapter 16, section 16.10](../../../tutorial/16_probability_and_information_theory.md) compares confidence with correctness in bins, which are groups of predictions with similar confidence. Confidence is the largest probability in the model output. Correctness also needs the true target: output `(3/4,1/4)` over classes `(0,1)` predicts class 0 with confidence `3/4`, but its correctness is 1 for target 0 and 0 for target 1. In [code/10_information_theory.py](../../../code/10_information_theory.py), function `expected_calibration_error`, `correct[m].mean()` and `conf[m].mean()` compute the accuracy and mean confidence within a bin. Calibration compares those two numbers; it does not measure dependence.

Two functions of the same outcome can be independent. For a concrete check, let the model always output `(3/4,1/4)`, and let the target be class 0 with probability `3/4`. Confidence `C=3/4` is constant, while correctness `A` has masses `P(A=1)=3/4` and `P(A=0)=1/4`. For either correctness value `a`, `P(C=3/4,A=a)=P(A=a)=1·P(A=a)`: every joint mass factors, so `C` and `A` are independent. Accuracy and confidence both equal `3/4`, so this model is calibrated. If its output changes to `(9/10,1/10)` with the same targets, confidence remains constant and independent of correctness, but the confidence–accuracy gap is `9/10−3/4=18/20−15/20=3/20`. Independence alone does not decide calibration.

Grouping tokens into classes (for example digits against letters) and reporting the mass of each class is a many-to-one pushforward; reporting "four classes, so a quarter each" would be the common mistake above.

## Finite convolution computes a sum under independence

For independent integer-valued X,Y with finite supports and S=X+Y, the value s occurs on the disjoint pairs (x,s−x). Hence

```text
p_S(s)=Σ_x p_X(x)p_Y(s−x).
```

This operation is **convolution** of the PMFs. Treat masses outside each support as zero. The finite sum follows first from grouping joint masses and then using independence. Without independence, the correct sum is instead `Σ_x p_{X,Y}(x,s−x)`; knowing only the two marginal PMFs is insufficient.

For independent fair zero/one variables, the sum has masses 1/4,1/2,1/4 at zero,one,two. Two different pairs contribute to the middle value. In our dependent table, the true probability of X+Y=0 is 1/6, while multiplying its marginal zero masses would give 1/8. The convolution shortcut would be solving a different joint model.

### Step by step: convolution, and when it is the wrong tool

This part derives the convolution formula in two steps, works two examples as small tables, runs it in plain Python and with `numpy.convolve`, and puts the convolution of the lesson's margins beside the true law of `X+Y` to show the size of the error when independence is assumed without cause.

#### Idea 1: the formula is "group by the sum", then "factor each cell"

**Say it aloud.** Read `p_S(s)=Σ_x p_X(x)p_Y(s−x)` as "the mass of S at s equals the sum over x of the mass of X at x times the mass of Y at s minus x". By meaning: "to get total s, X can be any x, and then Y must make up the difference s minus x; multiply the two masses and add over all the ways". The operation on the two PMFs is called their **convolution**; say "the PMF of the sum is the convolution of the two PMFs, when the variables are independent". Always say the last clause.

**How to think about it.**

1. *What kind of object is the result?* A PMF, of the variable `S=X+Y`.
2. *What are the inputs?* Two PMFs, and one hypothesis: independence.
3. *Where does the hypothesis enter?* In one place: replacing the joint cell `p_{X,Y}(x,s−x)` by the product `p_X(x)p_Y(s−x)`.
4. *What is fixed and what varies?* For one output value `s`, `s` is fixed and `x` runs over the values of `X`; the partner value `s−x` is then forced.
5. *What happens when `s−x` is not a value of `Y`?* Its mass is zero and the term vanishes. "Treat masses outside each support as zero."
6. *What would break it?* Dependence. Then the first step of the derivation is still right and the second is not.

**By hand, every step.** The derivation.

1. `{S=s}` is the disjoint union, over the values `x` of `X`, of the events `{X=x,Y=s−x}`. (If `X+Y=s` and `X=x`, then `Y=s−x`; different `x` give disjoint events.)
2. `p_S(s)=Σ_x p_{X,Y}(x,s−x)`. (Additivity. This is the diagonal sum of the previous section. No independence yet. This line is true for every joint law.)
3. `=Σ_x p_X(x)p_Y(s−x)`. (Factorization of each cell: independence, used here and only here.)

Example 1: two independent fair zero/one variables. `p_X(0)=p_X(1)=1/2`, and the same for `Y`.

1. `s=0`: `x=0` needs `y=0`: `(1/2)(1/2)=1/4`. `x=1` needs `y=−1`, which has mass 0. `p_S(0)=1/4`.
2. `s=1`: `x=0` needs `y=1`: `1/4`. `x=1` needs `y=0`: `1/4`. `p_S(1)=1/4+1/4=1/2`.
3. `s=2`: `x=0` needs `y=2`: mass 0. `x=1` needs `y=1`: `1/4`. `p_S(2)=1/4`.
4. Check: `1/4+1/2+1/4=1`. This is the two-coin head count again, as it should be: the head count is the sum of the two coins' indicators.

Example 2 (exercise 10): independent, `P(X=1)=1/3` and `P(Y=1)=1/2`. So `p_X(0)=2/3`, `p_X(1)=1/3`, `p_Y(0)=p_Y(1)=1/2`. The products form a table, and the law of the sum adds its diagonals:

| X \ Y | Y=0 (1/2) | Y=1 (1/2) |
| --- | ---: | ---: |
| X=0 (2/3) | (2/3)(1/2) = 2/6 | (2/3)(1/2) = 2/6 |
| X=1 (1/3) | (1/3)(1/2) = 1/6 | (1/3)(1/2) = 1/6 |

1. `s=0`: cell `(0,0)`: `2/6=1/3`.
2. `s=1`: cells `(0,1)` and `(1,0)`: `2/6+1/6=3/6=1/2`.
3. `s=2`: cell `(1,1)`: `1/6`.
4. Check: `2/6+3/6+1/6=6/6=1`.

**In Python, line by line.** First a plain double loop over exact fractions, then NumPy's built-in function.

<!-- run:053-22 -->
```python
from fractions import Fraction as F

import numpy as np

def convolve(p_X, p_Y):
    p_S = {}
    for x, mass_x in p_X.items():
        for y, mass_y in p_Y.items():
            s = x + y
            p_S[s] = p_S.get(s, F(0)) + mass_x * mass_y
            print(f"   x={x}, y={y}: sum {s}, add {mass_x} * {mass_y} = {mass_x * mass_y}; p_S[{s}] is now {p_S[s]}")
    return dict(sorted(p_S.items()))

p_X = {0: F(2, 3), 1: F(1, 3)}
p_Y = {0: F(1, 2), 1: F(1, 2)}
p_S = convolve(p_X, p_Y)
print("exact:", {s: str(m) for s, m in p_S.items()}, " total", sum(p_S.values()))

a = np.array([2 / 3, 1 / 3])
b = np.array([1 / 2, 1 / 2])
print("numpy.convolve:", np.convolve(a, b).round(4))
three = np.convolve(np.convolve(b, b), b)
print("sum of three independent fair bits:", three, " total", three.sum())
```
<!-- out:053-22 -->
```text
   x=0, y=0: sum 0, add 2/3 * 1/2 = 1/3; p_S[0] is now 1/3
   x=0, y=1: sum 1, add 2/3 * 1/2 = 1/3; p_S[1] is now 1/3
   x=1, y=0: sum 1, add 1/3 * 1/2 = 1/6; p_S[1] is now 1/2
   x=1, y=1: sum 2, add 1/3 * 1/2 = 1/6; p_S[2] is now 1/6
exact: {0: '1/3', 1: '1/2', 2: '1/6'}  total 1
numpy.convolve: [0.3333 0.5    0.1667]
sum of three independent fair bits: [0.125 0.375 0.375 0.125]  total 1.0
```

- The two nested loops visit every pair `(x, y)`, one cell of the product table at a time. `s = x + y` is the cell's label; `mass_x * mass_y` is the cell under independence.
- `p_S[s] = p_S.get(s, F(0)) + ...` merges the cells of one diagonal.
- `np.convolve(a, b)` takes two arrays in which position `k` holds the mass at the value `k`, and returns an array in which position `s` holds `Σ_k a[k]·b[s−k]`. For inputs of lengths 2 and 2 the output has length `2+2−1=3`: the sums 0, 1, 2.
- `np.convolve(np.convolve(b, b), b)` combines three copies of `b` with two convolutions: the inner one gives the two-toss law `0.25, 0.5, 0.25`, and the outer one convolves that with `b` once more. The result is the law of the number of heads in three independent fair tosses, `1/8, 3/8, 3/8, 1/8`. Lesson 056 studies this law (the binomial law).

`numpy.convolve` assumes the values are `0, 1, 2, …` in order. If a variable's values start elsewhere or have gaps, pad the array with zeros or use the dictionary version.

#### Idea 2: with dependence, use the joint table

**How to think about it.** Ask one question before convolving: "what tells me these two variables are independent?" If the sampling design makes them independent, or the joint masses have been verified to factor, convolve. Two separate draws alone do not establish this. Draw twice without replacement from a bag containing 0 and 1, choosing either remaining item uniformly: the outcomes `(0,1)` and `(1,0)` each have mass `1/2`, so `X+Y=1` always. Both margins are fair bits, but convolving them gives masses `1/4,1/2,1/4` at `0,1,2`, a different law. In general the two margins do not determine the sum law: joint tables with the same margins can have different diagonal sums.

**By hand, every step.** Convolve the margins of the lesson's table, `p_X=(1/2,1/2)` and `p_Y=(1/4,1/3,5/12)`, and compare with the true law `1/6, 1/6, 1/2, 1/6` found from the joint table. Work in twenty-fourths.

1. `s=0`: `p_X(0)p_Y(0)=(1/2)(1/4)=1/8=3/24`. True value `1/6=4/24`.
2. `s=1`: `p_X(0)p_Y(1)+p_X(1)p_Y(0)=1/6+1/8=4/24+3/24=7/24`. True value `1/6=4/24`.
3. `s=2`: `p_X(0)p_Y(2)+p_X(1)p_Y(1)=5/24+4/24=9/24=3/8`. True value `1/2=12/24`.
4. `s=3`: `p_X(1)p_Y(2)=5/24`. True value `1/6=4/24`.
5. Check: `3+7+9+5=24`, so the convolution totals 1. It is a valid PMF. It is the law of the sum for the product-of-margins table, a different model.

**Picture.** Return to the right panel of the figure in the previous part. For each value of the sum, the patterned bar is the true mass (the diagonal sum of the joint table) and the white bar is the convolution of the margins. At `s=2` the bars are `1/2` and `3/8`; at `s=1` they are `1/6` and `7/24`. Conclude: the white bars answer the question for a different joint table that has the same margins.

<!-- run:053-23 -->
```python
from fractions import Fraction as F

joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
p_X, p_Y, true_sum, convolved = {}, {}, {}, {}
for (x, y), mass in joint.items():
    p_X[x] = p_X.get(x, F(0)) + mass
    p_Y[y] = p_Y.get(y, F(0)) + mass
    true_sum[x + y] = true_sum.get(x + y, F(0)) + mass
for x in p_X:
    for y in p_Y:
        convolved[x + y] = convolved.get(x + y, F(0)) + p_X[x] * p_Y[y]

for s in sorted(true_sum):
    gap = true_sum[s] - convolved[s]
    print(f"s={s}: true {str(true_sum[s]):>4}   convolution of margins {str(convolved[s]):>5}   difference {gap}")
print("totals:", sum(true_sum.values()), sum(convolved.values()))
```
<!-- out:053-23 -->
```text
s=0: true  1/6   convolution of margins   1/8   difference 1/24
s=1: true  1/6   convolution of margins  7/24   difference -1/8
s=2: true  1/2   convolution of margins   3/8   difference 1/8
s=3: true  1/6   convolution of margins  5/24   difference -1/24
totals: 1 1
```

- The first loop computes, from the joint table, the two margins and the true law of the sum (diagonal sums).
- The second loop convolves the margins.
- The printed differences are `1/24`, `−1/8`, `1/8`, `−1/24`. They total zero, because both columns total one.

**Common mistake.** Convolving the margins of dependent variables. The wrong answers are the white bars: for example `P(X+Y=0)=1/8` where the truth is `1/6`, and `P(X+Y=2)=3/8` where the truth is `1/2`. Nothing in the computation signals an error: the result is nonnegative and totals one. How to notice: there is no internal check, so ask the independence question before computing. The repair: when a joint table is available, add its diagonals; when only margins are available, check whether they determine the joint law (for example, a constant variable does). In general they do not, so a sum law needs more information.

**Why a researcher cares.** Sums of random quantities appear in training: a loss summed over tokens, a gradient summed over examples, or a count of errors. Convolution gives a sum law under independence. Dependence between tokens can lead to dependence between their losses, but need not: if a model assigns probability `1/2` to either binary token in every context, every loss is the same number `−ln(1/2)=ln 2`. Constant variables are independent, even when the tokens are dependent. An uncertainty calculation that assumes independent losses therefore needs its own justification.

Ignoring dependence can err in either direction. Let `B` be a fair bit. With losses `L₁=B` and `L₂=1−B`, the average is `1/2` on every outcome: it has no spread. With `L₁=L₂=B`, the average is 0 or 1, each with probability `1/2`. If the two losses were independent fair bits instead, their average would have masses `1/4,1/2,1/4` at `0,1/2,1`. To compare their spread, use the **variance**, the probability-weighted squared distance from the mean (lesson 055 develops this). All three averages have mean `1/2`. The variances are respectively 0, `(1/2)(0−1/2)²+(1/2)(1−1/2)²=1/4`, and `(1/4)(0−1/2)²+(1/2)(1/2−1/2)²+(1/4)(1−1/2)²=1/8`. Thus the independence calculation gives too much uncertainty for the first pair and too little for the second. [Chapter 16](../../../tutorial/16_probability_and_information_theory.md) asks for several held-out documents and a paired comparison in its "Speak" follow-up: with deterministic counts, "the only variance is over text".

## Mental model

A random variable labels outcomes. Its law collects the probability weights carrying each label; a joint law retains two labels together. Marginalization adds across labels, conditioning selects and renormalizes, and a transformation groups labels again. The bookkeeping is exact, but individual laws can lose the dependence information needed for a later question.

## Speaking the language

Read p_X(x) as “the probability mass of X at x,” and F_X(t) as “the probability that X is at most t.” Read p_{X,Y}(x,y) as one joint mass. Distinguish “the variable X,” “its realized value,” “its PMF,” and “a conditional PMF given a positive-probability value event.” Say whether an interval includes its endpoints.

## Translation practice

Translate the six-cell joint table into exact rational weights. Predict both marginals, one conditional probability, the sum law, and the independence result before execution.

```python
from fractions import Fraction as F

joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
px, py, ps = {}, {}, {}
for (x, y), mass in joint.items():
    px[x] = px.get(x, F(0)) + mass
    py[y] = py.get(y, F(0)) + mass
    ps[x + y] = ps.get(x + y, F(0)) + mass
print("X", [(x, str(px[x])) for x in sorted(px)])
print("Y", [(y, str(py[y])) for y in sorted(py)])
print("P(X=1 | Y=1)", joint[(1, 1)] / py[1])
print("sum", [(s, str(ps[s])) for s in sorted(ps)])
print("independent", all(joint.get((x, y), F(0)) == px[x] * py[y]
                         for x in px for y in py))
```

Expected output:

```text
X [(0, '1/2'), (1, '1/2')]
Y [(0, '1/4'), (1, '1/3'), (2, '5/12')]
P(X=1 | Y=1) 3/4
sum [(0, '1/6'), (1, '1/6'), (2, '1/2'), (3, '1/6')]
independent False
```

Each dictionary accumulates masses for a different grouping; `.get(key,F(0))` supplies zero before the first contribution. Sorting controls display order rather than changing probabilities. Explain aloud why the sum law uses the joint entries directly. Repair “the possible sums are four values, so each has probability one quarter”: possible labels do not specify their weights.

## Exercises

1. Outcomes red,green,blue have weights 1/2,1/3,1/6. If X maps red and blue to zero and green to one, find its PMF.
2. A zero-weight fourth outcome is mapped to nine. Does that add nine to X's image, its discrete support, or both?
3. For the two-coin head count, give F_X(−1), F_X(0), F_X(1), F_X(3/2), and P(X<1).
4. In that model, compare P(1<X≤2) with P(1≤X≤2) using CDF values.
5. Find both marginal PMFs of the six-cell joint table by explicit row and column sums.
6. Find the conditional PMF of X given Y=1. What happens if one instead requests conditioning on Y=5?
7. Disprove independence in the table using one pair of values.
8. A variable has masses 1/2,1/4,1/8,1/8 at −2,−1,1,2. Find the law of its square.
9. Find the complete law of X+Y from the six-cell joint table.
10. Independent zero/one variables have P(X=1)=1/3 and P(Y=1)=1/2. Find the law of X+Y by convolution.
11. For N with P(N=n)=2^(−n), n≥1, let V be zero for even N and one for odd N. Find its PMF and F_V(1/2).
12. Prove that functions g(X),h(Y) of independent X,Y remain independent. Does the same argument make X independent of g(X)?

## Worked solutions

1. The zero mass is 1/2+1/6=2/3, and the one mass is 1/3. All other value masses are zero. The two original outcomes contributing to zero remain distinct outcomes.
2. Nine belongs to the image because an outcome is mapped there, but its mass is zero, so it is not in the discrete support as defined here. The distribution is unchanged.
3. The values are respectively 0,1/4,3/4,3/4, and 1/4. The CDF includes the mass at its threshold, whereas the last event excludes one.
4. The strict-left interval has probability F_X(2)−F_X(1)=1/4. Including one adds p_X(1)=1/2, giving 3/4.
5. Each row sums to 6/12=1/2. The columns sum to 3/12=1/4, 4/12=1/3, and 5/12. The totals of both marginal PMFs are one.
6. The Y=1 column has total 4/12, so the conditional masses at X=0 and X=1 are 1/4 and 3/4. Since P(Y=5)=0, the ordinary conditional PMF given Y=5 is undefined.
7. At (0,0), the joint mass is 1/6 but the product of marginals is (1/2)(1/4)=1/8. This violates the required factorization.
8. The square is one with mass 1/4+1/8=3/8 and four with mass 1/2+1/8=5/8. The two resulting values are not uniformly weighted.
9. The masses at 0,1,2,3 are 2/12,2/12,6/12,2/12, respectively: 1/6,1/6,1/2,1/6. Each is a sum over pairs with that total.
10. Sum zero has probability (2/3)(1/2)=1/3. Sum one has probability (1/3)(1/2)+(2/3)(1/2)=1/2. Sum two has probability (1/3)(1/2)=1/6. These add to one.
11. Even n have total mass 1/3 and odd n mass 2/3 by the geometric sums. Thus p_V(0)=1/3, p_V(1)=2/3, and F_V(1/2)=1/3. This is grouping a countable law into two values.
12. An event g(X)∈A is the event X∈g⁻¹(A), and similarly for h(Y). Independence of X,Y therefore factors their joint probability. For X and g(X), the two events concern the same variable, so that premise is absent. With a fair zero/one X and g the identity, P(X=1,g(X)=1)=1/2 rather than 1/4.

## Checkpoint

Define a random variable on a specified outcome space, then compute its law by collecting inverse-image weights. Preserve endpoint conventions in a CDF and explain its right continuity using monotone events. Recover marginals and positive-probability conditional laws from a joint table, test factorization, and distinguish a valid convolution from an unjustified independence assumption.

[Previous lesson](052_conditional_probability_bayes_and_independence.md) · [Next lesson](054_expectation_and_conditional_expectation.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a random quantity, a table of probabilities or a table of counts appears in a paper, a log or your own code.

1. **What is the outcome, and what are the variables?** Name the thing that is drawn once (a document, a batch, a seed, a pair of tokens). Name each variable as a function of it. Two variables computed from different draws have a joint law only if one model describes the draws together: its outcome is the pair of draws, and it must say how they are related. If the draws are independent, the joint law is the product of the two marginal laws (two independent fair coin tosses: each of the four cells is `1/4`). A joint law cannot be read off two records made from unrelated draws.
2. **Is this number a joint mass, a marginal mass or a conditional mass?** A share of everything, a share of everything after one variable is summed out, or a share inside one row or column.
3. **Out of what?** For a marginal or a frequency, name the denominator: pairs, tokens, sentences, documents.
4. **Given what, and is the condition's probability positive?** For a conditional, name the row or column that was picked and check that its total is not zero.
5. **Does it total one, and along which axis?** A joint table totals one over all cells. A table of conditional laws totals one along each row (or each column), not overall.
6. **Which variable was summed out?** In code: which axis. The shape of the result tells which variable remains.
7. **Is independence assumed anywhere?** A product of two marginals, a convolution, the word "independent" before "samples". Ask what justifies it. Look for a zero cell with positive margins.
8. **Do the endpoints carry mass?** For `≤` against `<` in a cumulative probability, check whether the threshold is a value with positive mass.
9. **Does a second route give the same answer?** Row sums and column sums both total one; a conditional law totals one; a pushforward keeps the total at one.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The next token as a random variable, and joint against conditional probability.** [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) of the main tutorial: "Random variable", "Joint and conditional probability" and the chain rule `P(y_1,…,y_T)=∏ P(y_t | y_<t)`, which writes a joint law of a whole sequence as a product of conditional laws.
- **A joint table of counts.** [code/10_information_theory.py](../../../code/10_information_theory.py), line 133: `self.counts[tuple(ids[i - k:i])][ids[i]] += 1`. Each (context, next character) pair adds one to its cell.
- **Pick the row, then renormalise.** The same file, lines 136 to 140, method `prob`: the row for the context, its total, and the cell divided by the total (with `alpha` added so that an unseen context does not give `0/0`).
- **A conditional law at every position of a Transformer.** [code/transformer.py](../../../code/transformer.py), line 342: `logp = logits.log_softmax(dim=-1).view(-1, V)`. `dim=-1` is the axis along which softmax makes each row total one: one conditional law over the `V` tokens for each position. `log_softmax` stores the logarithms of those probabilities, so the entries of `logp` are at most 0 and a row of `logp` does not total one; `exp(logp)` does, along `dim=-1`. [Chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md) explains softmax as a way of writing down such a law.
- **Cumulative sums with an endpoint.** [code/10_information_theory.py](../../../code/10_information_theory.py), lines 515 and 516: `np.cumsum` and `np.searchsorted` choose how many tokens top-p sampling keeps; [Chapter 16, section 16.9](../../../tutorial/16_probability_and_information_theory.md) then renormalises the kept tokens, which is conditioning on the event "the token is in the kept set".
- **Drawing a value from a conditional law.** [code/01_first_taste.py](../../../code/01_first_taste.py), line 123: `nxt = int(torch.multinomial(probs, 1, generator=g))`.
- **The cost of assuming independence.** [Chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md), the table "four character-level models on the same held-out text": unigram 5.0993 bits per character, bigram 4.1916.

### A small investigation

**Question.** If the two marginal laws are held fixed, how much can the law of `X+Y` still change?

**Prediction, written before running.** The margins leave freedom in the cells. Start from the product-of-margins table (cells in twenty-fourths: `3, 4, 5` in each row). Move a mass `t` around the four cells `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`: add `t` to `(0,0)` and `(1,1)`, subtract `t` from `(0,1)` and `(1,0)`. Each of the two rows and each of the two affected columns gains `t` once and loses `t` once, so all margins stay the same. The cell `(1,1)` is on the diagonal `x+y=2`, so `P(X+Y=2)` should change by exactly `t`: from `9/24` at `t=0` up to `9/24+3/24=12/24` at the largest allowed `t=3/24` and down to `6/24` at `t=−3/24`. (The limits come from keeping cells nonnegative: `(1,0)` holds `3/24`, and `(0,0)` holds `3/24`.) The variables should be independent only at `t=0`.

**Method.** Build the table for `t=−3/24, −2/24, …, 3/24` with exact fractions. For each: recompute both margins, compute `P(X+Y=2)`, and run the full factorization test.

**Criterion, decided before running.** The prediction is confirmed if (a) the margins equal `(1/2, 1/2)` and `(1/4, 1/3, 5/12)` for every `t`; (b) `P(X+Y=2)` equals `9/24+t` for every `t`; (c) the independence test is true at `t=0` and false at every other `t`. Any one failure refutes it.

<!-- run:053-24 -->
```python
from fractions import Fraction as F

p_X = {0: F(1, 2), 1: F(1, 2)}
p_Y = {0: F(1, 4), 1: F(1, 3), 2: F(5, 12)}

def table(t):
    joint = {(x, y): p_X[x] * p_Y[y] for x in p_X for y in p_Y}
    joint[(0, 0)] += t
    joint[(1, 1)] += t
    joint[(0, 1)] -= t
    joint[(1, 0)] -= t
    return joint

def margins(joint):
    mx = {x: sum(joint[(x, y)] for y in p_Y) for x in p_X}
    my = {y: sum(joint[(x, y)] for x in p_X) for y in p_Y}
    return mx, my

for k in range(-3, 4):
    t = F(k, 24)
    joint = table(t)
    assert min(joint.values()) >= 0
    mx, my = margins(joint)
    same_margins = (mx == p_X) and (my == p_Y)
    sum_is_2 = joint[(0, 2)] + joint[(1, 1)]
    independent = all(joint[(x, y)] == mx[x] * my[y] for x in p_X for y in p_Y)
    print(f"t = {k:>2}/24: margins unchanged {same_margins}   P(X+Y=2) = {sum_is_2 * 24}/24"
          f"   equals 9/24 + t: {sum_is_2 == F(9, 24) + t}   independent {independent}")
```
<!-- out:053-24 -->
```text
t = -3/24: margins unchanged True   P(X+Y=2) = 6/24   equals 9/24 + t: True   independent False
t = -2/24: margins unchanged True   P(X+Y=2) = 7/24   equals 9/24 + t: True   independent False
t = -1/24: margins unchanged True   P(X+Y=2) = 8/24   equals 9/24 + t: True   independent False
t =  0/24: margins unchanged True   P(X+Y=2) = 9/24   equals 9/24 + t: True   independent True
t =  1/24: margins unchanged True   P(X+Y=2) = 10/24   equals 9/24 + t: True   independent False
t =  2/24: margins unchanged True   P(X+Y=2) = 11/24   equals 9/24 + t: True   independent False
t =  3/24: margins unchanged True   P(X+Y=2) = 12/24   equals 9/24 + t: True   independent False
```

**Result.** All three parts of the criterion hold. The margins are unchanged in all seven rows. `P(X+Y=2)` runs from `6/24=1/4` to `12/24=1/2`, a factor of two, with the same two marginal laws. Independence holds in the row `t=0` and in no other.

**What would have changed my mind.** A row with changed margins would have shown that the "move `t` around a square" step was wrong. A constant `P(X+Y=2)` would refute the predicted change along this chosen family. It would not show that the margins determine the whole sum law. For example, compare tables with rows `(3,4,5)/24`, `(3,4,5)/24` and `(1,5,6)/24`, `(5,3,4)/24`. Both have row totals `(12,12)/24` and column totals `(6,8,10)/24`. Their sum laws at `0,1,2,3` are `(3,7,9,5)/24` and `(1,10,9,4)/24`: the mass at 2 stays `9/24` while the other masses change. What this investigation does not show: it explores only one direction of freedom.

**By hand, every step.** Why there are two independent directions of change for these fixed margins. Here "independent directions" means neither table of changes is a scalar multiple of the other; it is linear independence (lesson 025), not probabilistic independence.

1. Call the changes in the first row's first two cells `a` and `b`. To keep that row total fixed, its third change must be `−a−b`: then `a+b+(−a−b)=0`.
2. To keep each column total fixed, the second row must have the opposite changes: `−a`, `−b`, `a+b`. Its row total is also zero. Every possible change preserving the margins therefore has rows `(a,b,−a−b)` and `(−a,−b,a+b)`.
3. Let `D_01` have rows `(1,−1,0)`, `(−1,1,0)`, the direction used in the experiment. Let `D_12` have rows `(0,1,−1)`, `(0,−1,1)`, the corresponding move in columns 1 and 2. The general change is `a D_01 + (a+b) D_12`: its first row is `(a,−a+(a+b),−(a+b))=(a,b,−a−b)`.
4. These directions are linearly independent. In `u D_01+v D_12=0`, cell `(0,0)` forces `u=0`, and cell `(0,2)` forces `−v=0`. Thus `v=0` too. Two free parameters describe all changes; keeping every resulting cell nonnegative restricts the allowed parameters. The starting product table has positive cells, so small moves in either direction are allowed.
5. The lesson's table differs from the product table by rows `(1,−2,1)/24`, `(−1,2,−1)/24`. Set `a=1/24`, `b=−2/24`: this change is `(1/24)D_01−(1/24)D_12`. It uses both directions.

One boundary case matters: if `P(X=0)=1`, all joint cells outside row 0 must be zero, because their nonnegative row totals are zero. Each column sum then forces `p_{X,Y}(0,y)=p_Y(y)`. Here the margins do determine the joint law; if `Y` is a fair bit, its only positive cells are `(0,0)` and `(0,1)`, each of mass `1/2`. This is why the conclusion says "in general".

### Say it in one minute

"A random variable is a function: it takes the outcome of an experiment and returns a number. The randomness is in the outcome. Its law, given by a probability mass function, says how much probability sits at each value; I get it by adding the weights of the outcomes that map to that value. The law forgets which outcomes those were, so two different variables can share one law. The cumulative distribution function adds the masses at or below a threshold, endpoint included; its jump at a value is the mass there. For two variables on the same outcome I keep a joint table: one probability per pair of values, totalling one. A marginal is a row sum or a column sum; it forgets the other variable. A conditional law is one row or one column picked out and divided by its own total, and it only exists when that total is positive. The variables are independent when every cell equals its row total times its column total; one cell that fails disproves it. To get the law of a function, such as a sum, I relabel the cells and add the masses that land on the same label; I may multiply margins or convolve only when independence is justified. Marginal laws do not determine the joint law in general."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

A joint table has `P(X=0,Y=0)=1/10`, `P(X=0,Y=1)=3/10`, `P(X=1,Y=0)=2/10`, `P(X=1,Y=1)=4/10`. Find both marginals, the conditional law of `Y` given `X=0`, and decide whether `X` and `Y` are independent.

**Solution.**

1. Check the table: `1+3+2+4=10`, so the total is `10/10=1`.
2. `p_X(0)=1/10+3/10=4/10=2/5`. (Row `X=0`.)
3. `p_X(1)=2/10+4/10=6/10=3/5`. (Row `X=1`.) Check: `2/5+3/5=1`.
4. `p_Y(0)=1/10+2/10=3/10`. (Column `Y=0`.)
5. `p_Y(1)=3/10+4/10=7/10`. (Column `Y=1`.) Check: `3/10+7/10=1`.
6. Given `X=0`: pick the row `1/10, 3/10`; its total is `4/10`. Divide: `(1/10)/(4/10)=1/4` and `(3/10)/(4/10)=3/4`. Check: `1/4+3/4=1`.
7. Independence, cell `(0,0)`: joint `1/10=10/100`. Product `p_X(0)p_Y(0)=(4/10)(3/10)=12/100`. `10≠12`. Not independent.
8. Second route: given `X=1` the law of `Y` is `2/6=1/3` and `4/6=2/3`, which differs from `1/4, 3/4`. Under independence the two conditional laws would be equal.

### Problem 2 (by hand, cumulative probabilities)

`X` takes the values 1, 2, 3, 4 with masses `1/10`, `2/10`, `3/10`, `4/10`. Find `F_X(2.5)`, `P(2≤X≤3)`, `P(X>2)` and `P(2<X<4)`, each from CDF values, and check each by a direct sum.

**Solution.**

1. CDF at the values: `F_X(1)=1/10`, `F_X(2)=1/10+2/10=3/10`, `F_X(3)=3/10+3/10=6/10`, `F_X(4)=6/10+4/10=1`.
2. `F_X(2.5)`: the values at most 2.5 are 1 and 2. `F_X(2.5)=3/10`. (Flat between 2 and 3.)
3. `P(2≤X≤3)=F_X(3)−F_X(2)+p_X(2)=6/10−3/10+2/10=5/10=1/2`. (Closed at both ends: add back the mass at 2.) Direct: `p_X(2)+p_X(3)=2/10+3/10=5/10`.
4. `P(X>2)=1−F_X(2)=1−3/10=7/10`. Direct: `p_X(3)+p_X(4)=3/10+4/10=7/10`.
5. `P(2<X<4)`: open at both ends. Start from `P(2<X≤4)=F_X(4)−F_X(2)=1−3/10=7/10`, then remove the mass at the right endpoint: `7/10−p_X(4)=7/10−4/10=3/10`. Direct: the only value strictly between 2 and 4 is 3, with mass `3/10`.

### Problem 3 (find and repair the error)

A student wants `P(X=0|Y=2)` from the lesson's six-cell table and writes: "The cell is `3/12`. The margin next to it is `6/12`. So the answer is `(3/12)/(6/12)=1/2`." Find the error, say what the student computed, and give the correct answer.

**Solution.**

1. The condition is `Y=2`, so the picked set is the column `Y=2`: cells `3/12` and `2/12`.
2. The divisor must be the total of what was picked: `3/12+2/12=5/12=p_Y(2)`.
3. The student divided by `6/12`, which is the total of the row `X=0`, that is `p_X(0)`.
4. So the student computed `P(Y=2|X=0)=(3/12)/(6/12)=1/2`: the reversed conditional.
5. Correct: `P(X=0|Y=2)=(3/12)/(5/12)=3/5`.
6. Check: the other entry of the same conditional law is `P(X=1|Y=2)=(2/12)/(5/12)=2/5`, and `3/5+2/5=1`. With the student's divisor the two entries would be `1/2` and `1/3`, totalling `5/6`, which exposes the error.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing, why the two marginal laws of a pair of variables do not determine the probability that the two variables are equal. Use the fair bit.

**Model answer.** "Take one fair bit, and let X be the bit itself. X is zero or one, half each. Now I'll give you two different partners for X, both with that same half-half law. First partner: Y is a copy of X. Then X equals Y on every outcome, so the probability that they are equal is one. Second partner: Y is one minus X, the flipped bit. Its law is still half-half, but now X equals Y on no outcome, so the probability that they are equal is zero. In both cases the marginal laws are identical: half-half for X, half-half for Y. The answers are one and zero. So the margins cannot contain the answer. What does contain it is the joint table: in the first case all the mass is on the diagonal cells zero-zero and one-one, and in the second case it is all on the off-diagonal cells. If the partner were a separate fair coin, independent of X, the table would have a quarter in every cell and the answer would be a half. Three joint tables, one pair of margins, three answers."

### Problem 5 (coding)

Two fair dice are rolled. Let `L` be the smaller of the two numbers and `H` the larger (equal when the dice match). Write a program that builds the joint law of `(L,H)` from the 36 equally likely outcomes with exact fractions, prints both marginals, prints the conditional law of `L` given `H=4`, and tests independence.

**Solution.** Plan: loop over the 36 ordered rolls; for each, compute the pair `(min, max)`; add `1/36` to that pair's cell. Then reuse the marginal, conditional and independence code of this lesson.

<!-- run:053-25 -->
```python
from fractions import Fraction as F

joint = {}
for first in range(1, 7):
    for second in range(1, 7):
        pair = (min(first, second), max(first, second))
        joint[pair] = joint.get(pair, F(0)) + F(1, 36)

p_L, p_H = {}, {}
for (low, high), mass in joint.items():
    p_L[low] = p_L.get(low, F(0)) + mass
    p_H[high] = p_H.get(high, F(0)) + mass

print("cells with positive mass:", len(joint), " total:", sum(joint.values()))
print("p_L in 36ths:", [int(p_L[k] * 36) for k in range(1, 7)])
print("p_H in 36ths:", [int(p_H[k] * 36) for k in range(1, 7)])

picked = {low: mass for (low, high), mass in joint.items() if high == 4}
total = sum(picked.values())
print("column H=4 in 36ths:", {low: int(m * 36) for low, m in sorted(picked.items())}, " total", total)
print("law of L given H=4:", {low: str(m / total) for low, m in sorted(picked.items())})

independent = all(joint.get((low, high), F(0)) == p_L[low] * p_H[high] for low in p_L for high in p_H)
print("independent:", independent, "  cell (2,1): joint", joint.get((2, 1), F(0)), " product", p_L[2] * p_H[1])
```
<!-- out:053-25 -->
```text
cells with positive mass: 21  total: 1
p_L in 36ths: [11, 9, 7, 5, 3, 1]
p_H in 36ths: [1, 3, 5, 7, 9, 11]
column H=4 in 36ths: {1: 2, 2: 2, 3: 2, 4: 1}  total 7/36
law of L given H=4: {1: '2/7', 2: '2/7', 3: '2/7', 4: '1/7'}
independent: False   cell (2,1): joint 0  product 1/144
```

Reading the output. There are 21 cells with positive mass: 6 where the dice match (mass `1/36` each) and 15 where they differ (mass `2/36` each, because two ordered rolls give the same pair); `6+15×2=36`. The law of the smaller number is `11, 9, 7, 5, 3, 1` thirty-sixths and the law of the larger is the reverse. Given `H=4`, the picked column is `2, 2, 2, 1` thirty-sixths (the last is the roll 4-4), total `7/36`, so the conditional law is `2/7, 2/7, 2/7, 1/7`. The variables are dependent: the cell `(L=2, H=1)` has mass 0, since the smaller number cannot exceed the larger, while both margins are positive. That is the zero-cell test from the independence part.

### Problem 6 (connects to machine learning)

Use the corpus "the cat sat on the mat the cat ate the rat". (a) From the pair counts, find the next-word law given "cat". (b) A bigram model gives a sequence the probability of its first word's successors multiplied along the sequence: for "the cat sat" starting from a given "the", `P(cat | the) × P(sat | cat)`. Compute it. (c) Generate up to ten words from the model, starting at "the", for the seeds 0, 1, 2 and 3.

**Solution.**

1. Pairs whose previous word is "cat": `(cat, sat)` and `(cat, ate)`. Row total 2.
2. Renormalise: `P(sat | cat)=1/2`, `P(ate | cat)=1/2`. Check: total 1.
3. Pairs whose previous word is "the": `(the, cat)` twice, `(the, mat)`, `(the, rat)`. Row total 4. `P(cat | the)=2/4=1/2`.
4. `P(cat | the) × P(sat | cat)=(1/2)(1/2)=1/4`. This is the chain rule of [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) with each factor conditioned on one previous word only; that restriction is the bigram model's assumption, not a law of probability.

<!-- run:053-26 -->
```python
import random
from fractions import Fraction

words = "the cat sat on the mat the cat ate the rat".split()
counts = {}
for previous, following in zip(words[:-1], words[1:]):
    row = counts.setdefault(previous, {})
    row[following] = row.get(following, 0) + 1

def next_word_law(previous):
    row = counts[previous]
    total = sum(row.values())
    return {word: Fraction(count, total) for word, count in row.items()}

print("given cat:", {w: str(p) for w, p in next_word_law("cat").items()})
print("given the:", {w: str(p) for w, p in next_word_law("the").items()})
print("P(cat | the) * P(sat | cat) =", next_word_law("the")["cat"] * next_word_law("cat")["sat"])

for seed in (0, 1, 2, 3):
    rng = random.Random(seed)
    generated = ["the"]
    while len(generated) < 10 and generated[-1] in counts:
        law = next_word_law(generated[-1])
        choice = rng.choices(list(law), weights=[float(p) for p in law.values()], k=1)[0]
        generated.append(choice)
    print(f"seed {seed}: {len(generated):>2} words:", " ".join(generated))
print("words with no row (never a previous word):", sorted(set(words) - set(counts)))
```
<!-- out:053-26 -->
```text
given cat: {'sat': '1/2', 'ate': '1/2'}
given the: {'cat': '1/2', 'mat': '1/4', 'rat': '1/4'}
P(cat | the) * P(sat | cat) = 1/4
seed 0:  2 words: the rat
seed 1:  9 words: the cat ate the cat sat on the rat
seed 2:  2 words: the rat
seed 3: 10 words: the cat ate the mat the cat sat on the
words with no row (never a previous word): ['rat']
```

`counts.setdefault(previous, {})` returns the row for `previous`, creating an empty one the first time. `next_word_law` is "pick the row, renormalise". The generation loop draws each next word from the conditional law of the current word, and it must stop if it reaches a word that never appears as a previous word: "rat" has no row, so its conditional law is undefined (the zero-total case). The condition `generated[-1] in counts` guards against that; without it the program would raise `KeyError` when "rat" is drawn. With the seeds 0 and 2 the first draw is "rat" (probability `1/4`) and generation stops after two words. With the seed 1 it stops at "rat" after nine words. With the seed 3 it reaches ten words. Every generated pair of adjacent words is a pair that occurs in the corpus, because a pair of count zero has conditional mass zero.

### Problem 7 (hard: a countable law, grouped two ways)

`P(N=n)=2^(−n)` for `n=1,2,3,…`. Let `R` be the remainder of `N` on division by 3 (so `R` is 0, 1 or 2) and `V` be 1 when `N` is odd and 0 when `N` is even. (a) Find the law of `R`. (b) Are `R` and `V` independent?

**Solution.**

1. `R=1` when `n=1,4,7,…`: masses `1/2, 1/16, 1/128, …`. First term `1/2`; ratio `(1/16)/(1/2)=1/8`. Total `(1/2)/(1−1/8)=(1/2)/(7/8)=(1/2)(8/7)=4/7`. (Geometric series; grouping is allowed because the terms are nonnegative.)
2. `R=2` when `n=2,5,8,…`: first term `1/4`, ratio `1/8`. Total `(1/4)(8/7)=2/7`.
3. `R=0` when `n=3,6,9,…`: first term `1/8`, ratio `1/8`. Total `(1/8)(8/7)=1/7`.
4. Check: `4/7+2/7+1/7=7/7=1`.
5. From the regrouping part: `P(V=1)=2/3` and `P(V=0)=1/3`.
6. Test one cell. `{R=0,V=0}` is "`n` divisible by 3 and even", that is, divisible by 6: `n=6,12,18,…`. Masses `1/64, 1/4096, …`: first term `1/64`, ratio `1/64`. Total `(1/64)/(63/64)=1/63`.
7. Product of the margins: `P(R=0)P(V=0)=(1/7)(1/3)=1/21=3/63`.
8. `1/63≠3/63`. Not independent. One failing cell is enough.

A check by computer with the first 60 terms (the neglected mass is `2^(−60)`):

<!-- run:053-27 -->
```python
from fractions import Fraction as F

mass = {n: F(1, 2**n) for n in range(1, 61)}
p_R = {r: sum(m for n, m in mass.items() if n % 3 == r) for r in (0, 1, 2)}
cell = sum(m for n, m in mass.items() if n % 3 == 0 and n % 2 == 0)
p_V0 = sum(m for n, m in mass.items() if n % 2 == 0)
print("p_R (first 60 terms):", {r: round(float(m), 12) for r, m in p_R.items()})
print("limits 1/7, 4/7, 2/7:", round(1 / 7, 12), round(4 / 7, 12), round(2 / 7, 12))
print("P(R=0, V=0) =", round(float(cell), 12), "  1/63 =", round(1 / 63, 12))
print("P(R=0) P(V=0) =", round(float(p_R[0] * p_V0), 12), "  1/21 =", round(1 / 21, 12))
```
<!-- out:053-27 -->
```text
p_R (first 60 terms): {0: 0.142857142857, 1: 0.571428571429, 2: 0.285714285714}
limits 1/7, 4/7, 2/7: 0.142857142857 0.571428571429 0.285714285714
P(R=0, V=0) = 0.015873015873   1/63 = 0.015873015873
P(R=0) P(V=0) = 0.047619047619   1/21 = 0.047619047619
```

## Notebook

The companion notebook is [pq053_random_variables_joint_and_marginal_laws.ipynb](../../../notebooks/prereq_steps/pq053_random_variables_joint_and_marginal_laws.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the weights of the two-coin model, the six cells of the joint table, the value to condition on, the function to push forward, and the corpus for the pair-count table. The notebook draws this lesson's figures live from your numbers, adds an interactive-by-editing plot of how the law of `X+Y` moves while the margins stay fixed, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq053_random_variables_joint_and_marginal_laws.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Hossein Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* (online edition), section 3.1.3 "Probability Mass Function (PMF)", <https://www.probabilitycourse.com/chapter3/3_1_3_pmf.php>, accessed 2026-12-08. Defines the PMF as `P_X(x_k)=P(X=x_k)` and states that the masses lie between 0 and 1 and total one over the range. Used in "A mass function describes a law".
2. The same book, section 3.2.1 "Cumulative Distribution Function", <https://www.probabilitycourse.com/chapter3/3_2_1_cdf.php>, accessed 2026-12-08. Defines `F_X(x)=P(X≤x)` for all real `x`, states "The size of the jump at each point is equal to the probability at that point" and `P(a<X≤b)=F_X(b)−F_X(a)` for `a≤b`. Used in the two CDF sections.
3. The same book, section 5.1.1 "Joint Probability Mass Function (PMF)", <https://www.probabilitycourse.com/chapter5/5_1_1_joint_pmf.php>, accessed 2026-12-08. Defines `P_XY(x,y)=P(X=x,Y=y)` and gives the marginal PMFs as sums over the other variable's range. Used in "A joint law retains how values occur together".
4. The same book, section 5.1.3 "Conditioning and Independence", <https://www.probabilitycourse.com/chapter5/5_1_3_conditioning_independence.php>, accessed 2026-12-08. Defines the conditional PMF as the joint PMF divided by the marginal, and independence of discrete variables as `P_XY(x,y)=P_X(x)P_Y(y)` for all `x,y`. Used in the conditional-law and independence sections.
5. The same book, section 3.2.3 "Functions of Random Variables", <https://www.probabilitycourse.com/chapter3/3_2_3_functions_random_var.php>, accessed 2026-12-08. Gives `P_Y(y)=Σ_{x:g(x)=y}P_X(x)` for `Y=g(X)`. Used in "Functions of variables collect masses over inverse images".
6. The same book, section 1.3.2 "Probability", <https://www.probabilitycourse.com/chapter1/1_3_2_probability.php>, accessed 2026-12-08. States the three axioms, the third for countably many disjoint events. Used wherever additivity is named.
7. Wikipedia, "Measure (mathematics)", <https://en.wikipedia.org/wiki/Measure_(mathematics)>, accessed 2026-12-08. States continuity from below for increasing measurable sets and continuity from above for decreasing sets when at least one has finite measure. Used in "Monotone event limits" (a probability is a measure of total mass one, so the finiteness condition always holds).
8. Wikipedia, "Riemann series theorem", <https://en.wikipedia.org/wiki/Riemann_series_theorem>, accessed 2026-12-08. States that a conditionally convergent series can be rearranged to converge to any real number, and works the rearrangement `1 − 1/2 − 1/4 + 1/3 − 1/6 − 1/8 + …` of the alternating harmonic series, whose sum is half the original. Used in snippet 053-09.
9. Wikipedia, "Archimedean property", <https://en.wikipedia.org/wiki/Archimedean_property>, accessed 2026-12-08. States the axiom "Let x be any element of K. Then there exists a natural number n such that n > x" and that the real numbers are Archimedean. Used in the proof that `{X=x}` is an event.
10. Wikipedia, "Independence (probability theory)", <https://en.wikipedia.org/wiki/Independence_(probability_theory)>, accessed 2026-12-08. Defines pairwise and mutual independence and states "Mutual independence implies pairwise independence, but not the other way around." Used in the three-indicator example.
11. NumPy Developers, "`numpy.convolve`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.convolve.html>, accessed 2026-12-08. "Returns the discrete, linear convolution of two one-dimensional sequences"; the default mode `'full'` has output shape `(N+M-1,)`; and "the sum of two independent random variables is distributed according to the convolution of their individual distributions". Used in snippet 053-22.
12. NumPy Developers, "`numpy.sum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>, accessed 2026-12-08. Describes `axis` ("Axis or axes along which a sum is performed") and `keepdims` ("the axes which are reduced are left in the result as dimensions with size one"). Used in snippets 053-14 and 053-17.
13. NumPy Developers, "`numpy.cumsum`" and "`numpy.searchsorted`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html> and <https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html>, accessed 2026-12-08. "Return the cumulative sum of the elements along a given axis"; for a sorted array, `side='left'` returns `i` with `a[i-1] < v <= a[i]` and `side='right'` returns `i` with `a[i-1] <= v < a[i]`. Used in snippet 053-11.
14. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. `choices` returns "a k sized list of elements chosen from the population with replacement" with selections "made according to the relative weights"; `shuffle` shuffles "the sequence x in place"; a reused seed reproduces the sequence. Used in snippets 053-02, 053-07, 053-08 and 053-26.
15. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. `d[key]` "Raises a KeyError if key is not in the map"; `get` returns "the value for key if key is in the dictionary, else default"; `items()` returns the `(key, value)` pairs; `set | other` and `set - other`. Used in snippets 053-03, 053-04 and 053-05.
16. Python Software Foundation, "`fractions` — Rational numbers", "`itertools`" and "`math`", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, <https://docs.python.org/3.13/library/itertools.html>, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `Fraction` stores numerator and denominator in lowest terms; `itertools.product` is the "Cartesian product of the input iterables" with a `repeat` argument; `math.fsum` returns "an accurate floating-point sum" and `math.log` with one argument is the natural logarithm. Used across the snippets.
17. PyTorch Contributors, "`torch.nn.functional.log_softmax`", PyTorch documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.log_softmax.html>, accessed 2026-12-08. "Apply a softmax followed by a logarithm", "mathematically equivalent to log(softmax(x))", and `dim` is "A dimension along which log_softmax will be computed". Used in "Where this lives in real systems" for `logits.log_softmax(dim=-1)`.

18. Python Software Foundation, "Built-in Functions: `all`", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html#all>, accessed 2026-12-08. Its equivalent implementation says `if not element: return False`. Used in the explanations of snippets 053-19 and 053-20: a generator is consumed only until the first failed check.

**Secondary sources to expand with**

- Hossein Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes*, chapters 3 and 5, <https://www.probabilitycourse.com/>: the same definitions with many solved problems on joint tables, in a slower order than this lesson's original text.
- Wikipedia, "Riemann series theorem" (link above): the general statement behind the warning about signed series, with the history and a proof sketch.
- Wikipedia, "Independence (probability theory)" (link above): further examples separating pairwise from mutual independence, including one in which the triple product rule holds and no pair is independent.

**Unverified**

- The regrouping section now proves the alternating harmonic limit and the rearrangement's half-sized limit from finite sums and a remainder bound. Snippet 053-09 supplies numerical checks, not a proof of an infinite limit. Primary source 8 also states the two limits; it was reopened for this repair.

[Previous lesson](052_conditional_probability_bayes_and_independence.md) · [Next lesson](054_expectation_and_conditional_expectation.md) · [Course map](../../COURSE_MAP.md)
