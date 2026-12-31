# 052 Conditional probability Bayes and independence

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Conditional probability is drawn as "restrict the grid, then renormalise". Bayes' rule is built from a table of counts. Independence is tested on a table and then broken on purpose. The chain rule is worked on a toy language of three tokens with every conditional table printed, because a language model is a conditional probability table that is too large to write down, and `P(next token | context)` is one row of it. Every probability is first a count over a count in exact fractions, and each is checked by a simulation with a fixed seed and the sampling error stated. The yardstick for sampling error is the one from [lesson 051](051_sample_spaces_events_and_probability.md): for N trials that do not influence one another, a frequency typically differs from the probability p by about `√(p(1 − p)/N)`. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lesson 051 and the earlier set, fraction, and counting lessons. We use events, intersections, complements, partitions, and countable additivity. Every probability calculation below belongs to a specified model. Conditioning changes which outcomes contribute to a calculation; it does not by itself describe an intervention on a real system.

## Learning goals

Define conditioning with its positive-denominator requirement. Derive product, chain, total-probability, and Bayes rules. Interpret an inspection example with a small defect base rate. Distinguish disjointness from independence, pairwise from mutual independence, and conditional from unconditional independence. Explain why changing the conditioning event can create or remove an association.

## Conditioning retains an event and renormalizes its weight

For events A and B with P(B)>0, define **conditional probability** by

```text
P(A|B)=P(A∩B)/P(B).
```

Read this as “the probability of A given B.” The bar specifies the condition; it is not division notation. First retain the outcomes in B, then divide their original weights by the total retained weight. The numerator counts only retained outcomes also in A. Outcomes outside B receive zero conditional weight.

For a uniform six-face observation, let A mean even and B mean greater than three. Then B={4,5,6}, while A∩B={4,6}, so P(A|B)=2/3. The original probability P(A)=1/2 answers a different question. Conditional weights need not be uniform unless the original weights within the retained event were equal.

For a fixed B of positive probability, Q(A)=P(A|B) itself satisfies the probability axioms. Nonnegativity follows from P; Q(Ω)=P(B)/P(B)=1. For disjoint A_i, the intersections A_i∩B are disjoint, so countable additivity of P, followed by division by P(B), gives countable additivity of Q. We may therefore use complement and union identities within a conditional model, such as `P(Aᶜ|B)=1−P(A|B)`.

If P(B)=0, the ratio is undefined. Reporting zero would insert information the definition does not supply. A zero-probability event need not be the empty event, as lesson 051 explained. Later conditional constructions for continuous models require further definitions; they cannot be obtained by dividing zero by zero here.

### Step by step: conditioning as "restrict, then renormalise"

This part takes the section above one idea at a time: the two-step procedure behind the formula, why the result is again a probability model, why the direction of the bar matters, and what happens when the condition has probability zero.

#### Idea 1: restrict to B, then renormalise

To **renormalise** a list of nonnegative numbers with a positive total is to divide each by that total, so that the new total is one.

**Say it aloud.** Read `P(A|B) = P(A∩B)/P(B)` symbol by symbol as "P of A given B equals P of A intersect B, divided by P of B". Read it by meaning as "among the outcomes where B occurs, the share of weight where A also occurs". The vertical bar is read "given". Read `P(B) > 0` as "P of B is greater than zero"; it is the condition that makes the division possible. Do not read the bar as "divided by" or "over": `A|B` is not a fraction and not an event. Only the whole expression `P(A|B)` has a meaning. Do not say "the probability of A and B" for `P(A|B)`; that sentence names `P(A∩B)`.

**How to think about it.**

1. *What kind of object is `P(A|B)`?* A number between 0 and 1. It is a probability in a new model whose sample space has been cut down to B.
2. *What are the two steps?* Step one, restrict: keep the outcomes in B with their old weights and give every other outcome weight zero. Step two, renormalise: the kept weights now add to `P(B)`, not to 1, so divide each by `P(B)`.
3. *What is fixed and what varies?* B is fixed first; it decides who is kept. A can then be any event. One restriction answers `P(A|B)` for every A.
4. *Where does the formula come from?* After the two steps, the weight on A is the old weight of the kept outcomes that are in A, which is `P(A∩B)`, divided by `P(B)`.
5. *What would break it?* `P(B) = 0`. The kept outcomes have total weight zero, so there is no positive total by which to divide. B need not be empty: the `zero` model below keeps the outcome green, whose weight is zero.
6. *What is the smallest example?* One die, A = even, B = greater than three. It follows.
7. *What is it not saying?* It does not say B happened first, and it does not say B causes A. Conditioning selects outcomes inside a model. It is bookkeeping, not time and not mechanism.

**By hand, every step.** One six-faced die with weight `1/6` on each face. A is "even" and B is "greater than three".

1. `A = {2, 4, 6}` and `B = {4, 5, 6}`. (Translate the words into sets.)
2. Restrict: keep faces 4, 5, 6 with weight `1/6` each; faces 1, 2, 3 get weight 0. (Step one.)
3. Kept total: `1/6 + 1/6 + 1/6 = 3/6 = 1/2`. This is `P(B)`. (Definition of P, lesson 051.)
4. Renormalise: divide each kept weight by `1/2`. `(1/6) ÷ (1/2) = (1/6) × 2 = 2/6 = 1/3`. Faces 4, 5, 6 now have weight `1/3` each. (To divide by a fraction, multiply by its reciprocal, [lesson 004](../01_foundations/004_fractions.md).)
5. Check the new model: `1/3 + 1/3 + 1/3 = 1`, and the removed faces contribute 0. (Normalization.)
6. Collect the new weight on A. Of A's faces, 2 was removed, and 4 and 6 were kept: `0 + 1/3 + 1/3 = 2/3`.
7. So `P(A|B) = 2/3`.

Check by the formula. `A ∩ B = {4, 6}`, so `P(A∩B) = 2/6 = 1/3`. Then `P(A∩B)/P(B) = (1/3) ÷ (1/2) = 2/3`. Check by counting inside B: B has 3 faces of equal weight, and 2 of them are even, `2/3`. All three routes agree. Compare with `P(A) = 3/6 = 1/2`: learning that the face is above three raised the probability of "even" from one half to two thirds.

**In Python, line by line.** Plain Python with exact fractions. The snippet performs the two steps separately, so that the restricted weights and the renormalised weights can both be seen.

<!-- run:052-01 -->
```python
from fractions import Fraction

omega = [1, 2, 3, 4, 5, 6]
weight = {face: Fraction(1, 6) for face in omega}
A = [face for face in omega if face % 2 == 0]
B = [face for face in omega if face > 3]
print("A (even):", A, " B (greater than three):", B)

kept_total = Fraction(0)
for face in B:
    kept_total = kept_total + weight[face]
print("step 1, total weight kept, P(B) =", kept_total)

conditional = {}
for face in omega:
    if face in B:
        conditional[face] = weight[face] / kept_total
    else:
        conditional[face] = Fraction(0)
    print(f"  face {face}: old weight {weight[face]}, new weight {conditional[face]}")
print("step 2, new weights sum to", sum(conditional.values()))

answer = Fraction(0)
for face in A:
    answer = answer + conditional[face]
print("step 3, P(A | B) = total new weight in A =", answer)

both = [face for face in A if face in B]
print("definition: P(A and B) / P(B) =", Fraction(len(both), 6), "/", Fraction(len(B), 6), "=", Fraction(len(both), 6) / Fraction(len(B), 6))
print("for comparison, P(A) =", Fraction(len(A), 6))
```
<!-- out:052-01 -->
```text
A (even): [2, 4, 6]  B (greater than three): [4, 5, 6]
step 1, total weight kept, P(B) = 1/2
  face 1: old weight 1/6, new weight 0
  face 2: old weight 1/6, new weight 0
  face 3: old weight 1/6, new weight 0
  face 4: old weight 1/6, new weight 1/3
  face 5: old weight 1/6, new weight 1/3
  face 6: old weight 1/6, new weight 1/3
step 2, new weights sum to 1
step 3, P(A | B) = total new weight in A = 2/3
definition: P(A and B) / P(B) = 1/3 / 1/2 = 2/3
for comparison, P(A) = 1/2
```

- `weight = {face: Fraction(1, 6) for face in omega}` is the starting model: a dictionary from face to weight.
- `A = [face for face in omega if face % 2 == 0]` keeps the even faces; `%` is the remainder operator, and a remainder of 0 after dividing by 2 means even. `B` keeps the faces above three.
- The first loop adds the weights of B's faces into `kept_total`. It prints `1/2`. This is `P(B)`.
- The second loop builds the conditional model. For a face in B the new weight is `weight[face] / kept_total`; for any other face it is `Fraction(0)`. The printed lines show old and new weight for all six faces.
- `sum(conditional.values())` prints `1`: the new weights are a probability model.
- The third loop adds the new weights of A's faces: `2/3`.
- `both = [face for face in A if face in B]` is the intersection, `[4, 6]`. The next line evaluates the definition directly: `1/3 / 1/2 = 2/3`. The printed text `1/3 / 1/2` shows two fractions separated by a division sign.
- The last line prints `P(A) = 1/2` for comparison.

**Picture.** Read the three strips from top to bottom. In the top strip all six faces have weight `1/6`, and the hatched faces are A, the even ones. In the middle strip the faces outside B are greyed out with cross-hatching and carry weight 0; the kept faces still show `1/6`, so the strip's total is only `1/2`. In the bottom strip each kept weight has been divided by `1/2` and shows `1/3`. The answer is the total on the hatched faces of the bottom strip: `1/3 + 1/3 = 2/3`. Conclude that conditioning never moves weight between kept outcomes: all three keep equal weights, and their ratios to one another are unchanged. It removes some outcomes and scales the rest by one common factor.

![Three strips of six die faces. Top: every face has weight one sixth and the even faces are hatched. Middle: faces one, two and three are greyed out with weight zero. Bottom: faces four, five and six each have weight one third](../../figures/052_restrict_renormalise.png)

#### Idea 2: the conditional weights form a probability model, and they need not be uniform

**Say it aloud.** Read `Q(A) = P(A|B)` as "Q of A is defined as P of A given B". By meaning: "Q is the new probability function after conditioning on the fixed event B". Read `P(Aᶜ|B) = 1 − P(A|B)` as "the probability of not A given B equals one minus the probability of A given B". The complement applies to A, in front of the bar. The condition B stays the same on both sides. `P(A|Bᶜ)` is a different number, with a different retained group, and there is no rule connecting it to `1 − P(A|B)`.

**How to think about it.**

1. *What is being claimed?* That for a fixed B with `P(B) > 0`, the function Q satisfies the three axioms of lesson 051.
2. *Why does it matter?* Every rule derived from the axioms (complement, monotonicity, the union formula) then holds for conditional probabilities with the same condition, with no new proof.
3. *What stays fixed in such a rule?* Everything to the right of the bar.
4. *Do equal weights stay equal?* Only if they were equal inside B to begin with. With unequal weights, the kept outcomes keep their ratios.

**By hand, every step.** The proof that Q satisfies the axioms, slowed down. Assume `P(B) > 0`.

1. Axiom 1 for Q. `Q(A) = P(A∩B)/P(B)`. The numerator is at least 0 by axiom 1 for P. The denominator is positive by assumption. A nonnegative number divided by a positive number is nonnegative. So `Q(A) ≥ 0`.
2. Axiom 2 for Q. `Q(Ω) = P(Ω∩B)/P(B)`. Every outcome of B is in Ω, so `Ω∩B = B`. Hence `Q(Ω) = P(B)/P(B) = 1`. (A positive number divided by itself.)
3. Axiom 3 for Q. Let `A₁, A₂, …` be pairwise disjoint. The sets `A₁∩B, A₂∩B, …` are also pairwise disjoint: an outcome in two of them would be in two of the `Aᵢ`. Their union is `(∪ᵢ Aᵢ)∩B`. By axiom 3 for P, `P((∪ᵢ Aᵢ)∩B) = Σᵢ P(Aᵢ∩B)`. Divide both sides by `P(B)`: `Q(∪ᵢ Aᵢ) = Σᵢ Q(Aᵢ)`. (Dividing a sum by a number divides each term.)

Where the hypothesis `P(B) > 0` was used: in every step, as the reason the division is allowed.

Now numbers with unequal weights: the device model of lesson 051, red `1/2`, green `1/3`, blue `1/6`, conditioned on `B = {red, blue}`.

1. `P(B) = 1/2 + 1/6 = 3/6 + 1/6 = 4/6 = 2/3`.
2. `P(red|B) = (1/2) ÷ (2/3) = (1/2) × (3/2) = 3/4`.
3. `P(blue|B) = (1/6) ÷ (2/3) = (1/6) × (3/2) = 3/12 = 1/4`.
4. `P(green|B) = 0 ÷ (2/3) = 0`. (Green is not in B, so `{green}∩B = ∅`.)
5. Check: `3/4 + 1/4 + 0 = 1`. Check the ratio: before, red was `(1/2)/(1/6) = 3` times as heavy as blue; after, `(3/4)/(1/4) = 3` times. The ratio is unchanged.

#### Idea 3: the direction of the bar matters

**Say it aloud.** "P of A given B and P of B given A have the same numerator and different denominators." Name the retained group each time: "among the outcomes with a six, the share with a high sum" against "among the outcomes with a high sum, the share with a six".

**How to think about it.** Ask of any conditional probability: *who was kept?* The event after the bar. *Of those kept, who is counted?* The event before the bar. Exchanging the two events changes who is kept, so it changes the denominator.

**By hand, every step.** Two dice, 36 ordered pairs of weight `1/36`. Let S be "at least one six" (11 pairs) and H be "the sum is at least 10" (6 pairs). Lesson 051 counted `S ∩ H`: the 5 pairs `(4,6), (5,6), (6,4), (6,5), (6,6)`.

1. `P(H|S) = P(H∩S)/P(S) = (5/36) ÷ (11/36) = (5/36) × (36/11) = 5/11`. Keep the 11 pairs with a six; 5 of them have a high sum.
2. `P(S|H) = P(S∩H)/P(H) = (5/36) ÷ (6/36) = 5/6`. Keep the 6 pairs with a high sum; 5 of them contain a six.
3. `5/11 ≈ 0.45` and `5/6 ≈ 0.83`. Same numerator, different denominators, different answers.

**In Python, line by line.** Plain Python. The function `conditional` is the definition, with a refusal when the condition has probability zero.

<!-- run:052-02 -->
```python
from fractions import Fraction


def P(event, weights):
    return sum((weights[w] for w in event), Fraction(0))


def conditional(A, B, weights):
    """P(A | B) = P(A and B) / P(B); refuses a condition of probability zero."""
    p_b = P(B, weights)
    if p_b == 0:
        raise ValueError("P(B) = 0, so P(A | B) is undefined")
    return P(A & B, weights) / p_b


device = {"red": Fraction(1, 2), "green": Fraction(1, 3), "blue": Fraction(1, 6)}
B = {"red", "blue"}
print("unequal weights, condition on B = {red, blue}, P(B) =", P(B, device))
for colour in ["red", "green", "blue"]:
    print(f"  P({colour} | B) = {conditional({colour}, B, device)}")
print("  complement rule inside the condition:", conditional({"blue"}, B, device) == 1 - conditional({"red", "green"}, B, device))

dice = {(i, j): Fraction(1, 36) for i in range(1, 7) for j in range(1, 7)}
high = {w for w in dice if sum(w) >= 10}
six = {w for w in dice if 6 in w}
print("P(sum at least 10 | a six) =", conditional(high, six, dice))
print("P(a six | sum at least 10) =", conditional(six, high, dice))
print("P(sum at least 10) =", P(high, dice), " P(a six) =", P(six, dice))

zero = {"red": Fraction(1, 5), "green": Fraction(0), "blue": Fraction(4, 5)}
try:
    conditional({"red"}, {"green"}, zero)
except ValueError as error:
    print("condition {green} with weight 0 ->", type(error).__name__ + ":", error)
try:
    print(0 / 0)
except ZeroDivisionError as error:
    print("plain division 0 / 0 ->", type(error).__name__ + ":", error)
```
<!-- out:052-02 -->
```text
unequal weights, condition on B = {red, blue}, P(B) = 2/3
  P(red | B) = 3/4
  P(green | B) = 0
  P(blue | B) = 1/4
  complement rule inside the condition: True
P(sum at least 10 | a six) = 5/11
P(a six | sum at least 10) = 5/6
P(sum at least 10) = 1/6  P(a six) = 11/36
condition {green} with weight 0 -> ValueError: P(B) = 0, so P(A | B) is undefined
plain division 0 / 0 -> ZeroDivisionError: division by zero
```

- `P(event, weights)` adds the weights of the outcomes in the event. `sum(..., Fraction(0))` starts at an exact zero, so an empty event gives `0`.
- In `conditional`, `p_b = P(B, weights)` is the denominator. `if p_b == 0: raise ValueError(...)` refuses to divide. Otherwise the function returns `P(A & B, weights) / p_b`; `A & B` is the set intersection.
- The first block conditions the device model on `{red, blue}`. It prints `3/4`, `0` and `1/4`, the hand values. `{colour}` is the one-member event containing that colour.
- The line "complement rule inside the condition" tests `P(blue|B) = 1 − P(red or green|B)`. The complement of `{blue}` in the whole space is `{red, green}`; the condition B is the same on both sides. It prints `True`.
- `dice` is the uniform model on the 36 pairs, as a dictionary. `high` and `six` are the two events.
- The two conditional probabilities print as `5/11` and `5/6`. The unconditional ones are `1/6` and `11/36`. Conditioning on "a six" raised the probability of a high sum from `1/6` to `5/11`.
- The model `zero` gives green the weight 0. Conditioning on `{green}` raises the `ValueError` written in the function.
- The last block shows what Python does with `0 / 0` when nothing stands guard: `ZeroDivisionError: division by zero`.

**Picture.** Both panels show the same 36-cell grid, with the row for the first die and the column for the second. In each panel only the kept cells are coloured; the others are pale. On the left the condition is "a six": 11 coloured cells along the last row and last column. The striped green ones also have a high sum: 5 of 11. On the right the condition is "sum at least 10": 6 coloured cells in the corner. The striped green ones also contain a six: 5 of 6. The five green cells are the same cells in both panels. Conclude that the direction of conditioning chooses the denominator.

![Two six by six dice grids. Left: the eleven cells containing a six are coloured, five of them striped green. Right: the six cells with a sum of at least ten are coloured, five of them striped green](../../figures/052_two_conditions.png)

#### Idea 4: a condition of probability zero

**Say it aloud.** "If P of B is zero, P of A given B is undefined." Do not say "it is zero".

**How to think about it.** With `P(B) = 0`, the numerator `P(A∩B)` is also 0, because `A∩B ⊆ B` and monotonicity gives `P(A∩B) ≤ P(B) = 0`. The formula asks for `0/0`. Any number x satisfies `x × 0 = 0`, so no single value is singled out; the definition gives none. An event of probability zero need not be empty (lesson 051's model with a zero-weight outcome), so "the condition can never happen" is not available as an excuse to pick a value.

**Common mistake.** Reversing the condition: answering "what share of high-sum rolls contain a six?" with `P(H|S)`. The wrong answer is `5/11`; the right one is `P(S|H) = 5/6`. Both numbers are in the snippet's output. How to notice: say the sentence "among the ___, the share that ___" and check that the first blank is the event after the bar. The repair: write the retained group down before computing. A second mistake of the same family is returning 0 when the condition never occurs; the snippet shows the honest behaviour, an error.

**Why a researcher cares.** `P(next token | context)` is a conditional probability, and a count-based language model computes it by exactly these two steps. In [Neural Networks Foundations 4A, section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md), the mental model reads: "Make a table with one row per current token and one column per next token. Count pairs into it. Divide each row by its total." Choosing the row is the restriction; dividing by the row total is the renormalisation: [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), line 179, `probs[a][b] = counts[a][b] / row_total`. Sampling methods use the same operation. [Chapter 16, section 16.9](../../../tutorial/16_probability_and_information_theory.md) has a part titled "Top-k and top-p: truncate, then renormalize", and [code/10_information_theory.py](../../../code/10_information_theory.py), line 514, prints `topk / topk.sum()`. Top-k sampling is conditioning the model's next-token distribution on the event "the token is one of the k most probable"; that is why, as the chapter notes, it "does not change the *ratios* among the kept tokens". The direction of the bar is a daily hazard: "the model assigns high probability to this text given the label" and "the label is probable given this text" are different quantities, and mixing them up is the error that the inspection example later in this lesson measures.

## Product and chain rules follow by rearrangement

Multiplying the definition by its nonzero denominator gives

```text
P(A∩B)=P(A|B)P(B).
```

If P(A)>0 as well, the same intersection also equals P(B|A)P(A). The two conditional probabilities generally differ because their retained populations differ. Equality of the intersections does not make their denominators interchangeable.

For three events, provided P(A₁)>0 and P(A₁∩A₂)>0, repeated use of the product rule gives

```text
P(A₁∩A₂∩A₃)
 = P(A₁)P(A₂|A₁)P(A₃|A₁∩A₂).
```

The general **chain rule** multiplies each next event's probability conditional on all preceding events. Every conditioning prefix used must have positive probability. If a prefix has probability zero, the full intersection already has probability zero by monotonicity; do not continue multiplying undefined conditional factors.

As a worked example, draw twice without replacement from three red and two blue tokens, uniformly among remaining tokens at each draw. Let R₁ and R₂ mean red on the respective draws. Then P(R₁)=3/5 and P(R₂|R₁)=2/4, giving P(R₁∩R₂)=3/10. After a first blue, the second red probability is 3/4. The conditional probabilities account for the changing composition explicitly.

### Step by step: the product rule, the chain rule, and a toy language

This part derives the product rule, extends it to three events with the lesson's tokens, and then applies the chain rule to a language of three tokens in which every conditional table can be printed.

#### Idea 1: the product rule

**Say it aloud.** Read `P(A∩B) = P(A|B)P(B)` as "P of A intersect B equals P of A given B times P of B". By meaning: "to find the chance of both, take the chance of B, then take the share of that in which A also occurs". Read `P(A∩B) = P(B|A)P(A)` as the same sentence with the roles exchanged. Do not say "the probability of both is the product of the probabilities": that omits the condition, and it is true only for independent events, which come later in this lesson.

**How to think about it.**

1. *What kind of statement is it?* An identity: the definition of conditional probability with both sides multiplied by `P(B)`. It holds in every model where `P(B) > 0`.
2. *What is it for?* Building the probability of a **joint event** in stages, when each stage is easy to describe given the previous one. A joint event is two or more events occurring together, an intersection such as `A∩B`; its probability, such as `P(A∩B)`, is called a **joint probability**.
3. *Why are there two forms?* The intersection is symmetric, `A∩B = B∩A`, so either event may play the role of the condition. Use the form whose conditional probability you know.
4. *What is it not saying?* It does not say that `P(A|B)` and `P(B|A)` are equal; in general they are not. What is equal is their products with the unconditional probabilities: `P(A|B)P(B) = P(B|A)P(A)`, because both equal `P(A∩B)`. Dividing `P(A∩B)/P(B) = P(A∩B)/P(A)` shows exactly when the two conditional probabilities coincide: when `P(A) = P(B)`, or when `P(A∩B) = 0`. In the two-dice example above `P(S) = 11/36` and `P(H) = 6/36`, so `P(H|S) = 5/11` and `P(S|H) = 5/6` differ.

**By hand, every step.** Five tokens, three red and two blue. Draw two without replacement; at each draw every remaining token is equally likely. Give the tokens names, `r1, r2, r3, b1, b2`, so that outcomes can be listed.

1. An outcome is an ordered pair of two different tokens. There are `5 × 4 = 20` of them: 5 choices for the first, then 4 for the second. (Ordered choices without repetition, [lesson 019](../02_algebra/019_counting_and_combinatorics.md).)
2. Each has weight `1/20`. (The first draw is uniform over 5 and the second uniform over the remaining 4; the product rule of this section will confirm `1/5 × 1/4 = 1/20`.)
3. `R₁`, "first is red": 3 choices of a red first token, then 4 choices of any other token. `3 × 4 = 12` pairs. `P(R₁) = 12/20 = 3/5`.
4. `R₁∩R₂`, "both red": 3 choices of a red first token, then 2 remaining red tokens. `3 × 2 = 6` pairs. `P(R₁∩R₂) = 6/20 = 3/10`.
5. `P(R₂|R₁) = P(R₁∩R₂)/P(R₁) = (6/20) ÷ (12/20) = 6/12 = 1/2`. (Definition.) This matches the description of the experiment: after a red is removed, 2 of the 4 remaining tokens are red, `2/4`.
6. Product rule: `P(R₁) × P(R₂|R₁) = 3/5 × 1/2 = 3/10`. It equals step 4.

Check the other case from the section: after a first blue, 3 of the 4 remaining tokens are red, `P(R₂|B₁) = 3/4`. By counting: 2 choices of a blue first token, then 3 red: 6 pairs out of the `2 × 4 = 8` pairs that start with blue, `6/8 = 3/4`.

#### Idea 2: the chain rule for three events

**Say it aloud.** Read `P(A₁∩A₂∩A₃) = P(A₁)P(A₂|A₁)P(A₃|A₁∩A₂)` as "the probability of A one and A two and A three equals P of A one, times P of A two given A one, times P of A three given A one and A two". By meaning: "multiply, at each stage, the share of the survivors that continue". Each condition lists everything that came earlier in the product.

**How to think about it.**

1. *How is it derived?* Apply the product rule twice. First treat `A₁∩A₂` as one event C: `P(C∩A₃) = P(A₃|C)P(C)`. Then expand `P(C) = P(A₂|A₁)P(A₁)`.
2. *What must be positive?* Every event that appears after a bar: `P(A₁) > 0` and `P(A₁∩A₂) > 0`.
3. *What if a prefix has probability zero?* Then the whole intersection has probability zero by monotonicity, and the later conditional factors are undefined. Stop and report zero for the intersection; do not multiply an undefined factor.
4. *Does it assume the events are independent?* No. The conditions are there precisely so that no such assumption is needed.

**By hand, every step.** Three draws without replacement from the same five tokens: the probability that all three are red.

1. `P(R₁) = 3/5`. (3 red among 5.)
2. `P(R₂|R₁) = 2/4`. (After one red is gone: 2 red among 4.)
3. `P(R₃|R₁∩R₂) = 1/3`. (After two reds are gone: 1 red among 3.)
4. `P(R₁∩R₂∩R₃) = 3/5 × 2/4 × 1/3 = 6/60 = 1/10`. (Multiply numerators, `3 × 2 × 1 = 6`, and denominators, `5 × 4 × 3 = 60`.)

Check by counting. Ordered triples of different tokens: `5 × 4 × 3 = 60`. With a red first: `3 × 4 × 3 = 36`. With red first and second: `3 × 2 × 3 = 18`. All three red: `3 × 2 × 1 = 6`. So the probability is `6/60 = 1/10`. The counts kept at each stage, `60 → 36 → 18 → 6`, give the factors as ratios of neighbours: `36/60 = 3/5`, `18/36 = 1/2`, `6/18 = 1/3`. When the three ratios are multiplied, the 36 and the 18 cancel and `6/60` remains. That cancellation is the whole reason the chain rule is true.

**In Python, line by line.** Plain Python. `itertools.permutations(tokens, 2)` yields every ordered pair of two different items from the list, which is exactly an ordered draw without replacement.

<!-- run:052-03 -->
```python
from fractions import Fraction
from itertools import permutations

tokens = ["r1", "r2", "r3", "b1", "b2"]
pairs = list(permutations(tokens, 2))
print("ordered draws of two different tokens:", len(pairs), "for example", pairs[:3])


def P(event):
    return Fraction(len(event), len(pairs))


first_red = [d for d in pairs if d[0][0] == "r"]
both_red = [d for d in pairs if d[0][0] == "r" and d[1][0] == "r"]
print("first red:", len(first_red), "of", len(pairs), "->", P(first_red))
print("both red :", len(both_red), "of", len(pairs), "->", P(both_red))
print("P(second red | first red) =", Fraction(len(both_red), len(first_red)))
print("product rule: P(first red) * P(second red | first red) =", P(first_red) * Fraction(len(both_red), len(first_red)))

first_blue = [d for d in pairs if d[0][0] == "b"]
blue_then_red = [d for d in first_blue if d[1][0] == "r"]
print("P(second red | first blue) =", Fraction(len(blue_then_red), len(first_blue)))

triples = list(permutations(tokens, 3))
red1 = [d for d in triples if d[0][0] == "r"]
red12 = [d for d in red1 if d[1][0] == "r"]
red123 = [d for d in red12 if d[2][0] == "r"]
print("three draws:", len(triples), "ordered outcomes")
print("counts kept at each step:", len(triples), "->", len(red1), "->", len(red12), "->", len(red123))
factors = [Fraction(len(red1), len(triples)), Fraction(len(red12), len(red1)), Fraction(len(red123), len(red12))]
print("factors:", " * ".join(str(f) for f in factors), "=", factors[0] * factors[1] * factors[2])
print("direct count: P(red, red, red) =", Fraction(len(red123), len(triples)))
```
<!-- out:052-03 -->
```text
ordered draws of two different tokens: 20 for example [('r1', 'r2'), ('r1', 'r3'), ('r1', 'b1')]
first red: 12 of 20 -> 3/5
both red : 6 of 20 -> 3/10
P(second red | first red) = 1/2
product rule: P(first red) * P(second red | first red) = 3/10
P(second red | first blue) = 3/4
three draws: 60 ordered outcomes
counts kept at each step: 60 -> 36 -> 18 -> 6
factors: 3/5 * 1/2 * 1/3 = 1/10
direct count: P(red, red, red) = 1/10
```

- `tokens = ["r1", "r2", "r3", "b1", "b2"]` names the five tokens; the first letter of each name is its colour.
- `pairs = list(permutations(tokens, 2))` is the sample space for two draws: 20 ordered pairs.
- `first_red = [d for d in pairs if d[0][0] == "r"]` keeps the draws whose first token's name starts with r. `d[0]` is the first token and `d[0][0]` is its first letter.
- `P(event)` is count over count; valid because the 20 pairs are equally weighted.
- `Fraction(len(both_red), len(first_red))` is `P(R₂|R₁)` computed as a count within the retained group: 6 of 12, `1/2`. No division of probabilities is needed when the weights are equal: the two factors of `1/20` cancel.
- The product-rule line multiplies `3/5` by `1/2` and prints `3/10`, the same as the direct count.
- `blue_then_red` is filtered from `first_blue`, not from `pairs`: the restriction is done first.
- `triples = list(permutations(tokens, 3))` has 60 ordered outcomes. `red1`, `red12`, `red123` are successive restrictions, each filtered from the one before. The counts print as `60 -> 36 -> 18 -> 6`.
- `factors` holds the three ratios of neighbouring counts: `3/5`, `1/2`, `1/3`. Their product is `1/10`, equal to the direct count.

**Picture.** Read the tree from left to right. The dot is the bag before any draw. Each line is one possible draw: a solid line means a red token was drawn and a dashed line means a blue one. The label on a line is the probability of that draw given everything to its left, written with the count of tokens of that colour left over the count of tokens left. A path from the dot to the right edge is one outcome class, and the text at its end multiplies the labels along the path. The four products are `3/10, 3/10, 3/10, 1/10`; they add to 1. The title adds the two paths that end with a red second draw, which is the calculation of the next section.

![A probability tree. The first branching is into first red with probability three fifths and first blue with probability two fifths. Each branches again into red or blue with conditional probabilities out of four. The four leaf products are three tenths, three tenths, three tenths and one tenth](../../figures/052_token_tree.png)

#### Idea 3: the chain rule on a three-token toy language

A **language model** assigns a probability to every sequence of tokens. Here is a language small enough to hold in your head. Its vocabulary has three tokens: `la`, `di`, `da`. Every sentence has exactly three tokens. The model is declared by a corpus of 24 sentences: choosing one sentence uniformly from the corpus is the experiment.

| Sentence | Count |
| --- | ---: |
| la di da | 8 |
| la la la | 4 |
| la di di | 2 |
| di da da | 3 |
| di di da | 3 |
| da la di | 4 |
| Total | 24 |

There are `3 × 3 × 3 = 27` possible three-token sentences. Six occur; the other 21 have probability 0 in this model.

**Say it aloud.** Read `P(y₁, y₂, y₃) = P(y₁)P(y₂|y₁)P(y₃|y₁, y₂)` as "the probability of the sentence y one, y two, y three equals the probability of y one, times the probability of y two given y one, times the probability of y three given y one and y two". The commas inside P mean "and". By meaning: "the probability of a sentence is the product, over its positions, of the probability of the token at that position given all the tokens before it". Read `P(da | la di)` as "the probability that the next token is da, given that the sentence so far is la di". This is `P(next token | context)`: the context is the tokens so far.

**How to think about it.**

1. *What are the events?* `A₁` is "the first token is la", `A₂` is "the second token is di", `A₃` is "the third token is da". The sentence `la di da` is the intersection of the three.
2. *What is a row of a conditional table?* For one context, the list of `P(next token | context)` over the whole vocabulary. It is a probability model on the vocabulary: nonnegative entries that add to 1. The rows for contexts of the same length are grouped into one table: table 1 holds the row for the empty context, table 2 the rows for one-token contexts, table 3 the rows for two-token contexts.
3. *How many rows are there?* One for the empty context; one for each of the 3 possible first tokens; one for each of the `3 × 3 = 9` possible two-token contexts. `1 + 3 + 9 = 13` contexts, so 13 rows in the three tables, each row with 3 entries.
4. *How is one entry computed from the corpus?* Restrict to the sentences that begin with the context; among them, take the share that continue with the token. Count over count.
5. *What about a context that never occurs?* Its restricted group is empty, the condition has probability 0, and the row is undefined.
6. *What is this not?* It is not an assumption that tokens are independent of each other, and it is not an approximation. The chain rule is exact.

**By hand, every step.** First the rows on the path of the sentence `la di da`, then the product.

1. Sentences that begin with `la`: `la di da` (8), `la la la` (4), `la di di` (2). `8 + 4 + 2 = 14`. So `P(first = la) = 14/24 = 7/12`.
2. The same for the other first tokens: `di` begins `3 + 3 = 6` sentences, `6/24 = 1/4`; `da` begins 4, `4/24 = 1/6`. Check the first table: `7/12 + 3/12 + 2/12 = 12/12 = 1`.
3. Restrict to the 14 sentences that begin with `la`. Their second token is `di` in `8 + 2 = 10` and `la` in 4. So `P(second = di | first = la) = 10/14 = 5/7`, `P(la | la) = 4/14 = 2/7`, `P(da | la) = 0/14 = 0`. Check the row: `5/7 + 2/7 + 0 = 1`.
4. Restrict to the 10 sentences that begin with `la di`. Their third token is `da` in 8 and `di` in 2. So `P(da | la di) = 8/10 = 4/5`, `P(di | la di) = 2/10 = 1/5`, `P(la | la di) = 0`. Check: `4/5 + 1/5 + 0 = 1`.
5. Multiply along the sentence: `7/12 × 5/7 × 4/5`. First `7/12 × 5/7 = 35/84 = 5/12` (divide numerator and denominator by 7). Then `5/12 × 4/5 = 20/60 = 1/3` (divide by 20).
6. `P(la di da) = 1/3`.

Check by a different route: the sentence occurs 8 times in 24, and `8/24 = 1/3`. Check by cancellation, with the unreduced fractions: `14/24 × 10/14 × 8/10`. The 14s cancel and the 10s cancel, leaving `8/24`. Each factor's denominator is the previous factor's numerator, because "the sentences that reached this context" are counted once as survivors and once as the next retained group.

The snippet also computes the wrong product obtained by ignoring the conditions. Count its factors before reading the code. The first position is `la` in `8 + 4 + 2 = 14` sentences, giving `14/24 = 7/12`. The second position is `di` in `la di da` (8), `la di di` (2) and `di di da` (3): `8 + 2 + 3 = 13`, giving `13/24`. The third position is `da` in `la di da` (8), `di da da` (3) and `di di da` (3): `8 + 3 + 3 = 14`, giving `14/24 = 7/12`. Each count uses all 24 sentences, with no restriction on the earlier positions.

**In Python, line by line.** Plain Python with exact fractions. The corpus is a dictionary from a sentence, stored as a tuple of three tokens, to its count. The snippet prints all 13 rows, grouped into the three tables (the four rows whose context never occurs print as undefined), then multiplies along one sentence.

<!-- run:052-04 -->
```python
from fractions import Fraction

corpus = {
    ("la", "di", "da"): 8,
    ("la", "la", "la"): 4,
    ("la", "di", "di"): 2,
    ("di", "da", "da"): 3,
    ("di", "di", "da"): 3,
    ("da", "la", "di"): 4,
}
vocabulary = ["la", "di", "da"]
total = sum(corpus.values())
print("sentences in the corpus:", total)


def count(prefix):
    """How many corpus sentences begin with this prefix."""
    return sum(n for sentence, n in corpus.items() if sentence[:len(prefix)] == prefix)


def table(prefix):
    """P(next token | prefix) for each token, or None when the prefix never occurs."""
    seen = count(prefix)
    if seen == 0:
        return None
    return {token: Fraction(count(prefix + (token,)), seen) for token in vocabulary}


def show(prefix):
    row = table(prefix)
    name = " ".join(prefix) if prefix else "(start)"
    if row is None:
        print(f"  after {name:<7}: undefined, the prefix has probability 0")
    else:
        print(f"  after {name:<7}: " + "  ".join(f"{token} {str(row[token]):<5}" for token in vocabulary) + f"  (seen {count(prefix)})")


print("table 1, P(first token):")
show(())
print("table 2, P(second token | first token):")
for first in vocabulary:
    show((first,))
print("table 3, P(third token | first two tokens):")
for first in vocabulary:
    for second in vocabulary:
        show((first, second))

sentence = ("la", "di", "da")
probability = Fraction(1)
for position in range(3):
    prefix = sentence[:position]
    factor = table(prefix)[sentence[position]]
    probability = probability * factor
    print(f"factor {position + 1}: P({sentence[position]} | {' '.join(prefix) or 'start'}) = {factor}, running product {probability}")
print("chain rule: P(la di da) =", probability)
print("direct count:", Fraction(corpus[sentence], total))

position = [{token: Fraction(sum(n for s, n in corpus.items() if s[k] == token), total) for token in vocabulary} for k in range(3)]
wrong = position[0]["la"] * position[1]["di"] * position[2]["da"]
print("wrong, ignoring the conditions: P(1st = la) * P(2nd = di) * P(3rd = da) =",
      position[0]["la"], "*", position[1]["di"], "*", position[2]["da"], "=", wrong, "=", round(float(wrong), 4))
```
<!-- out:052-04 -->
```text
sentences in the corpus: 24
table 1, P(first token):
  after (start): la 7/12   di 1/4    da 1/6    (seen 24)
table 2, P(second token | first token):
  after la     : la 2/7    di 5/7    da 0      (seen 14)
  after di     : la 0      di 1/2    da 1/2    (seen 6)
  after da     : la 1      di 0      da 0      (seen 4)
table 3, P(third token | first two tokens):
  after la la  : la 1      di 0      da 0      (seen 4)
  after la di  : la 0      di 1/5    da 4/5    (seen 10)
  after la da  : undefined, the prefix has probability 0
  after di la  : undefined, the prefix has probability 0
  after di di  : la 0      di 0      da 1      (seen 3)
  after di da  : la 0      di 0      da 1      (seen 3)
  after da la  : la 0      di 1      da 0      (seen 4)
  after da di  : undefined, the prefix has probability 0
  after da da  : undefined, the prefix has probability 0
factor 1: P(la | start) = 7/12, running product 7/12
factor 2: P(di | la) = 5/7, running product 5/12
factor 3: P(da | la di) = 4/5, running product 1/3
chain rule: P(la di da) = 1/3
direct count: 1/3
wrong, ignoring the conditions: P(1st = la) * P(2nd = di) * P(3rd = da) = 7/12 * 13/24 * 7/12 = 637/3456 = 0.1843
```

- `corpus` maps each sentence to its count. A tuple of strings such as `("la", "di", "da")` is **hashable**, so it can be a dictionary key; a list of tokens cannot. A hash is an integer used to locate a key. A hashable object supports equality comparisons and has a hash that stays fixed during its lifetime; equal keys must have equal hashes. Immutability alone is not the rule: a tuple containing a list is not hashable. See the Python glossary in Sources.
- `count(prefix)` adds the counts of the sentences that begin with the given prefix. `sentence[:len(prefix)]` is the slice holding the first tokens of the sentence, as many as the prefix has. With the empty prefix `()` every sentence matches and the result is 24.
- `table(prefix)` is the restriction and renormalisation. `seen = count(prefix)` is the size of the retained group. If it is 0 the function returns `None`: the conditional table is undefined. Otherwise each token's entry is `count(prefix + (token,)) / seen`, a count over a count. `(token,)` is a tuple with one item; adding it to the prefix extends the context by one token.
- `show(prefix)` prints one row, with the number of sentences that reached that context.
- Table 1 has one row. Table 2 has three rows, one per first token. Table 3 has nine rows, one per pair of first two tokens. Four of the nine print as undefined: `la da`, `di la`, `da di` and `da da` never begin a sentence.
- Every defined row adds to 1. For example `after la di: la 0, di 1/5, da 4/5`.
- The loop over `position` multiplies the three factors for `la di da`. `sentence[:position]` is the context: empty, then `("la",)`, then `("la", "di")`. `' '.join(prefix) or 'start'` prints the context, or the word `start` when it is empty.
- The running product goes `7/12`, `5/12`, `1/3`, matching the hand steps. The direct count prints `1/3`.
- The last lines compute a wrong answer on purpose. `position[k][token]` is the probability that position k holds that token, ignoring the other positions. Multiplying `7/12 × 13/24 × 7/12` gives `637/3456 ≈ 0.1843`, far from `1/3`.

**Picture.** Read the tree from the dot on the left. Each column is one position in the sentence. Each line is labelled with a count over a count and its reduced fraction: how many sentences continue this way, over how many reached the parent. Only branches that occur in the corpus are drawn. The thick solid path is `la`, then `di`, then `da`; its three labels are `14/24`, `10/14` and `8/10`. The text at the right end of each path is the sentence and its probability. Conclude from the labels on the thick path that the product telescopes to `8/24`. "Telescopes" means that in `14/24 × 10/14 × 8/10` each numerator cancels the denominator of the next factor (14 with 14, 10 with 10), so the long product collapses, like the sections of a telescope sliding into one another, to the first denominator under the last numerator. Conclude also from the right-hand column that the six sentence probabilities, `8 + 2 + 4 + 3 + 3 + 4 = 24` twenty-fourths, add to 1.

![A tree of the six sentences of the toy language. Edges are labelled with conditional probabilities as counts over counts. The path la, di, da is drawn thick, with labels fourteen over twenty-four, ten over fourteen and eight over ten](../../figures/052_toy_language_tree.png)

**In Python, line by line.** A check by simulation, which is also how a language model writes text. To **generate** a sentence, draw the first token from table 1; then draw the second token from the row of table 2 for that first token; then draw the third from the row of table 3 for those two tokens. Each draw uses `rng.choices(population, weights=...)`, which returns a list of items chosen with chances proportional to the weights; `[0]` takes the one item out of the list. The tables are typed in from the output above.

<!-- run:052-11 -->
```python
import math
import random
from fractions import Fraction

vocabulary = ["la", "di", "da"]
first = {"la": Fraction(7, 12), "di": Fraction(1, 4), "da": Fraction(1, 6)}
second = {
    "la": {"la": Fraction(2, 7), "di": Fraction(5, 7), "da": Fraction(0)},
    "di": {"la": Fraction(0), "di": Fraction(1, 2), "da": Fraction(1, 2)},
    "da": {"la": Fraction(1), "di": Fraction(0), "da": Fraction(0)},
}
third = {
    ("la", "la"): {"la": Fraction(1), "di": Fraction(0), "da": Fraction(0)},
    ("la", "di"): {"la": Fraction(0), "di": Fraction(1, 5), "da": Fraction(4, 5)},
    ("di", "di"): {"la": Fraction(0), "di": Fraction(0), "da": Fraction(1)},
    ("di", "da"): {"la": Fraction(0), "di": Fraction(0), "da": Fraction(1)},
    ("da", "la"): {"la": Fraction(0), "di": Fraction(1), "da": Fraction(0)},
}


def draw(rng, row):
    """Pick one token with the probabilities in row."""
    return rng.choices(vocabulary, weights=[float(row[token]) for token in vocabulary])[0]


rng = random.Random(4)
samples = 12000
seen = {}
for sample in range(samples):
    t1 = draw(rng, first)
    t2 = draw(rng, second[t1])
    t3 = draw(rng, third[(t1, t2)])
    sentence = " ".join((t1, t2, t3))
    seen[sentence] = seen.get(sentence, 0) + 1
    if sample < 4:
        print("sample", sample, ":", sentence)

model = {"la di da": Fraction(1, 3), "la la la": Fraction(1, 6), "la di di": Fraction(1, 12),
         "di da da": Fraction(1, 8), "di di da": Fraction(1, 8), "da la di": Fraction(1, 6)}
print("distinct sentences generated:", len(seen))
for sentence in sorted(model, key=lambda s: -model[s]):
    p = float(model[sentence])
    frequency = seen.get(sentence, 0) / samples
    yardstick = math.sqrt(p * (1 - p) / samples)
    print(f"  {sentence}: frequency {frequency:.4f}  chain-rule probability {str(model[sentence]):>4} = {p:.4f}  error in yardsticks {(frequency - p) / yardstick:+.2f}")
```
<!-- out:052-11 -->
```text
sample 0 : la la la
sample 1 : la la la
sample 2 : da la di
sample 3 : la di da
distinct sentences generated: 6
  la di da: frequency 0.3342  chain-rule probability  1/3 = 0.3333  error in yardsticks +0.21
  la la la: frequency 0.1661  chain-rule probability  1/6 = 0.1667  error in yardsticks -0.17
  da la di: frequency 0.1673  chain-rule probability  1/6 = 0.1667  error in yardsticks +0.20
  di da da: frequency 0.1263  chain-rule probability  1/8 = 0.1250  error in yardsticks +0.41
  di di da: frequency 0.1234  chain-rule probability  1/8 = 0.1250  error in yardsticks -0.52
  la di di: frequency 0.0827  chain-rule probability 1/12 = 0.0833  error in yardsticks -0.26
```

- `first`, `second` and `third` are the three tables. `second["la"]` is the row for the context `la`. `third[("la", "di")]` is the row for the context `la di`. Only the five two-token contexts that occur are listed in `third`.
- `draw(rng, row)` picks one token. `weights=[float(row[token]) for token in vocabulary]` turns the exact fractions into floats, which `choices` accepts. A token with weight 0 is never picked.
- In the loop, `t1 = draw(rng, first)`, then `t2 = draw(rng, second[t1])`, then `t3 = draw(rng, third[(t1, t2)])`. Each draw is conditioned on what was drawn before it: this is the chain rule run forwards.
- The lookup `third[(t1, t2)]` never fails, although four contexts are missing from `third`. A missing context has probability 0, so the first two draws never produce it. The undefined rows are never needed.
- `seen[sentence] = seen.get(sentence, 0) + 1` counts each generated sentence.
- `model` holds the six sentence probabilities from the corpus counts: `8/24 = 1/3`, `4/24 = 1/6`, `2/24 = 1/12`, `3/24 = 1/8`, `3/24 = 1/8`, `4/24 = 1/6`.
- `sorted(model, key=lambda s: -model[s])` lists the six sentences from the most probable to the least. `key=` hands `sorted` a function to apply to each item; `sorted` then orders the items by the function's results instead of by the items themselves. `lambda s: -model[s]` is a one-line function: it takes a sentence `s` and returns minus its probability. `sorted` puts the smallest key first, and the smallest value of minus the probability belongs to the largest probability, so `la di da` (key `−1/3`) prints first. Say it aloud as "sort the sentences by minus their probability", which means "largest probability first".
- The output: 12,000 generated sentences contain exactly the six sentences of the corpus and no others. Each frequency is within about half a yardstick of its chain-rule probability; the largest miss is `−0.52` yardsticks.

So drawing one token at a time from the conditional tables reproduces the sentence probabilities given by the product. Generation in a neural language model is this loop with the table lookup replaced by a network: in [code/03_train_tiny_gpt.py](../../../code/03_train_tiny_gpt.py), line 85, `nxt = torch.multinomial(logits.softmax(-1), 1)` draws the next token from the row the network computed, and the next line appends it to the context.

**Common mistake.** Multiplying probabilities that are not conditioned on the earlier tokens. The last line of snippet 052-04, the snippet that printed the 13 rows, does it: the chance that the first token is `la` (`7/12`), times the chance that the second is `di` (`13/24`), times the chance that the third is `da` (`7/12`), which gives `0.1843`. The sentence's probability is `0.3333`. The wrong product treats the three positions as if they did not inform one another. How to notice: each factor after the first must have a bar, and everything earlier must stand after it. The repair: condition each factor on the full prefix. The opposite mistake also occurs: continuing to multiply after a prefix of probability zero, with an invented value for an undefined row.

**Why a researcher cares.** This is the calculation that defines a language model. [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) states the chain rule for a sequence and adds: "This is an identity, true for *any* distribution over sequences, not a modelling assumption." [Chapter 5, section 5.4](../../../tutorial/05_sequences_before_transformers.md) works the product `0.5 × 0.4 × 0.8 = 0.16` for the sequence `the cat <eos>` and says "We are **not assuming the tokens are independent**". The toy language shows why the table itself cannot be the model at realistic sizes. With 3 tokens and contexts of length two there are 9 rows in the last table. With V tokens and contexts of length n there are `V^n` rows: for a vocabulary of 50,000 tokens and a context of only two tokens that is `50,000² = 2,500,000,000` rows of 50,000 entries each, and most of those contexts never occur in any corpus, so their rows would be undefined. A neural language model replaces the table with a function that computes a row on demand, for any context, including contexts never seen. Everything else (the rows are probability models, a sentence's probability is the product of one entry per row) is unchanged. A researcher who reports "the probability the model assigns to this sentence" is reporting this product, and the loss used in training is built from the logarithm of each factor, which turns the product into a sum (Problem 6 below; lessons 072 and 073).

## Total probability combines disjoint cases

Let B₁,B₂,… be a finite or countable partition of Ω. Since A is the disjoint union of A∩B_i, additivity gives `P(A)=Σ_i P(A∩B_i)`. For every positive-probability cell, use the product rule:

```text
P(A)=Σ over i with P(B_i)>0 of P(A|B_i)P(B_i).
```

Zero-probability cells contribute zero intersection probability and are omitted; there is no need to invent their conditional probabilities. This is the **law of total probability**. Its weights are the probabilities of the cells, not equal weights unless the model makes the cells equally probable.

For the token example, the first-draw colors partition the sample space. Thus `P(R₂)=(2/4)(3/5)+(3/4)(2/5)=3/5`. Both draw positions have the same marginal red probability, although the draws are dependent. A **marginal probability** here means a probability before conditioning on the other event or partition cell. Equal marginal probabilities do not describe their intersection.

### Step by step: the law of total probability

This part slows down the law: where the sum comes from, what the weights are, and how to check the answer by listing outcomes and by simulation.

**Say it aloud.** Read `P(A) = Σ_i P(A∩B_i)` as "P of A equals the sum over i of P of A intersect B sub i", meaning "cut A along the cells of the partition and add the pieces". Read `P(A) = Σ_{i: P(B_i) > 0} P(A|B_i)P(B_i)` as "P of A equals the sum, over the cells of positive probability, of P of A given the cell, times P of the cell". The subscript `i: P(B_i) > 0` is read "over the i for which P of B sub i is positive". The first sum runs over every cell; this one leaves out the cells of probability zero, because `P(A|B_i)` is undefined for them. By meaning: "the overall probability of A is the weighted average of its probability in each case, with each case weighted by how likely that case is". A **marginal probability** is the probability of an event on its own, with no condition; `P(R₂)` is the marginal probability of a red second draw. Do not say "average the conditional probabilities" without the words "weighted by the probabilities of the cells".

**How to think about it.**

1. *What kind of object is the partition?* A list of events `B₁, B₂, …` that are pairwise disjoint and cover Ω (lesson 051). Every outcome is in exactly one cell.
2. *Why do the pieces `A∩B_i` add?* They are pairwise disjoint, because the cells are, and their union is A, because the cells cover everything. Additivity then applies.
3. *Where does each product come from?* The product rule, applied to one cell: `P(A∩B_i) = P(A|B_i)P(B_i)`.
4. *What are the weights of the average?* The cell probabilities `P(B_i)`. They are nonnegative and add to 1, so this is a weighted mean in the sense of [lesson 005](../01_foundations/005_ratios_percentages_and_units.md). Its value must lie between the smallest and the largest conditional probability.
5. *What about a cell of probability zero?* Its piece `A∩B_i` has probability zero by monotonicity. Leave it out; its conditional probability is undefined and is not needed.
6. *What is it not saying?* It does not say the cells are equally likely, and it does not say the events are independent.

**By hand, every step.** The marginal probability that the second token drawn is red.

1. Partition by the colour of the first draw: `R₁` (first red) and `B₁` (first blue). Every outcome has a first draw of exactly one colour. (A partition with two cells.)
2. `P(R₁) = 3/5` and `P(B₁) = 2/5`. Check: `3/5 + 2/5 = 1`.
3. `P(R₂|R₁) = 2/4` and `P(R₂|B₁) = 3/4`. (From the previous part.)
4. Piece for the first cell: `P(R₂|R₁)P(R₁) = 2/4 × 3/5 = 6/20 = 3/10`. (Product rule.)
5. Piece for the second cell: `P(R₂|B₁)P(B₁) = 3/4 × 2/5 = 6/20 = 3/10`. (Product rule.)
6. Add the pieces: `3/10 + 3/10 = 6/10 = 3/5`. (Additivity.)
7. `P(R₂) = 3/5`.

Check by counting the 20 ordered pairs. Second token red: choose the second token first, 3 red choices, then any of the 4 others as the first token: `3 × 4 = 12` pairs, `12/20 = 3/5`. Check the range: the two conditional probabilities are `2/4 = 0.5` and `3/4 = 0.75`, and `3/5 = 0.6` lies between them. Notice that `P(R₂) = P(R₁) = 3/5`: the second draw is red exactly as often as the first, although `P(R₂|R₁) = 1/2` differs from it. The draws are dependent, and their marginal probabilities are equal.

A second example, from the toy language of the previous part: the marginal probability that the second token of a sentence is `di`. Partition by the first token.

1. `P(di | la) × P(la) = 5/7 × 7/12 = 35/84 = 5/12`.
2. `P(di | di) × P(di) = 1/2 × 1/4 = 1/8`.
3. `P(di | da) × P(da) = 0 × 1/6 = 0`.
4. Common denominator 24: `5/12 = 10/24` and `1/8 = 3/24`. Sum: `10/24 + 3/24 + 0 = 13/24`.

Check by counting the corpus: the second token is `di` in `la di da` (8), `la di di` (2) and `di di da` (3), `8 + 2 + 3 = 13` of 24. This is the `13/24` that appeared in the wrong product on the last line of snippet 052-04.

**In Python, line by line.** Plain Python. The first half is the weighted sum with exact fractions. The second half simulates the two draws: `rng.shuffle(bag)` puts the five tokens in a random order, in place, and the first two positions of the shuffled list are the two draws.

<!-- run:052-05 -->
```python
import math
import random
from fractions import Fraction

cells = {"first red": Fraction(3, 5), "first blue": Fraction(2, 5)}
second_red_given = {"first red": Fraction(2, 4), "first blue": Fraction(3, 4)}

print("cells of the partition sum to", sum(cells.values()))
total = Fraction(0)
for cell in cells:
    piece = second_red_given[cell] * cells[cell]
    total = total + piece
    print(f"  {cell}: P(second red | {cell}) * P({cell}) = {second_red_given[cell]} * {cells[cell]} = {piece}")
print("P(second red) =", total)
print("equal-weight average of the two conditionals (wrong):", (second_red_given["first red"] + second_red_given["first blue"]) / 2)

rng = random.Random(52)
trials = 20000
second_red = 0
both_red = 0
for trial in range(trials):
    bag = ["r", "r", "r", "b", "b"]
    rng.shuffle(bag)
    if bag[1] == "r":
        second_red = second_red + 1
        if bag[0] == "r":
            both_red = both_red + 1
for name, hits, p in (("second red", second_red, 3 / 5), ("both red", both_red, 3 / 10)):
    yardstick = math.sqrt(p * (1 - p) / trials)
    print(f"simulated {name}: {hits / trials:.4f}  model {p:.4f}  error {hits / trials - p:+.4f}  yardstick {yardstick:.4f}")
```
<!-- out:052-05 -->
```text
cells of the partition sum to 1
  first red: P(second red | first red) * P(first red) = 1/2 * 3/5 = 3/10
  first blue: P(second red | first blue) * P(first blue) = 3/4 * 2/5 = 3/10
P(second red) = 3/5
equal-weight average of the two conditionals (wrong): 5/8
simulated second red: 0.5980  model 0.6000  error -0.0020  yardstick 0.0035
simulated both red: 0.2964  model 0.3000  error -0.0035  yardstick 0.0032
```

- `cells` holds the probabilities of the two cells; `second_red_given` holds the conditional probability of a red second draw in each cell.
- In the loop, `piece = second_red_given[cell] * cells[cell]` is one product, and `total = total + piece` accumulates the sum. The output shows both pieces equal to `3/10` and the total `3/5`.
- The next line computes the average with equal weights, `(1/2 + 3/4)/2 = 5/8`. Here it differs from the correct weighted value `3/5`; the cells are not equally likely, so equal weighting is not justified.
- `rng = random.Random(52)` fixes the seed. Each trial builds a fresh bag, shuffles it and looks at positions 0 and 1.
- `second_red` counts trials with a red second draw. `both_red` counts trials where the first is red as well; it is nested inside the first test, so it counts the intersection.
- The final loop compares each frequency with the model probability and prints the yardstick `√(p(1 − p)/N)` with `N = 20000`. For "second red" the error is `−0.0020` against a yardstick of `0.0035`. For "both red" it is `−0.0035` against `0.0032`, a little over one yardstick. Both are ordinary misses.

The picture for this section is the token tree drawn in the previous part: its title adds the two paths that end in a red second draw, `3/10 + 3/10 = 3/5`.

**Common mistake.** Averaging the conditional probabilities with equal weights. The snippet prints the result, `5/8`, where the correct value is `3/5`. The error is small here because the cell probabilities `3/5` and `2/5` are close to equal; with a rare cell it can be large if the conditional probabilities differ. How to notice: ask "how likely is each case?" If the cases are not equally likely, an unweighted average is not generally valid. It can still match by coincidence: if both conditional probabilities are `1/2`, then `3/5 × 1/2 + 2/5 × 1/2 = 3/10 + 2/10 = 1/2`, the same as their unweighted average. The repair: multiply each conditional probability by its cell's probability before adding. This is the pooled-rate idea of lesson 005 in probability notation.

**Why a researcher cares.** An overall event frequency, such as accuracy, is the population-weighted average of its within-group frequencies. This does not hold for every metric: applying a nonlinear operation after pooling can give a different result from averaging the group metrics. Overall accuracy on a test set is the sum, over categories of example, of the accuracy within the category times the share of examples in that category. If the mix of categories changes between the test set and real use, the overall number can change even though no conditional accuracy has moved. If every category has the same accuracy, changing their mix leaves overall accuracy unchanged. The same law explains the relation between the two simplest language models in the main tutorial: the unigram model of [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md) predicts a token from its overall frequency, and that frequency is, up to an edge effect, the bigram table's conditional probabilities averaged over all contexts with the context probabilities as weights. Stated exactly, for a text of L tokens and its `L − 1` neighbouring pairs: the frequency of a token among the next-token positions (every position but the first) equals `Σ_c P(next = w | current = c) × (share of the pairs whose current token is c)`, because each pair has exactly one current token, so the current tokens partition the pairs. The overall frequency counts all L positions, and it differs from the next-position frequency by at most `1/(L − 1)`: the first token is never a next token. In Problem 6's text `hello hell` (10 characters, 9 pairs), `h` has overall frequency `2/10` but next-position frequency `1/9`, and the weighted average of the table gives `1/9`. On a text of millions of tokens the difference is negligible. Summing a joint probability over the cases of something unobserved is called **marginalising**, and it is the standard move whenever a model has a hidden choice inside it.

## Bayes reverses the direction of conditioning

For P(A)>0 and a partition cell B_j of positive probability,

```text
P(B_j|A)
 = P(A|B_j)P(B_j) / Σ_i P(A|B_i)P(B_i),
```

where the denominator sum again omits zero-probability cells. This **Bayes rule** follows by writing P(B_j|A)=P(A∩B_j)/P(A), then substituting the product rule and total probability. It is not an additional probability axiom. A zero-probability B_j has posterior probability zero directly, without requiring P(A|B_j).

P(B_j) is a **prior** probability, before incorporating event A. P(B_j|A) is the **posterior**, after conditioning on A. The number P(A|B_j) is a **likelihood** for this observation under that case. Across different cases, likelihoods need not sum to one. The denominator P(A) normalizes the posterior probabilities over the partition.

### Step by step: Bayes' rule

This part derives the rule in three small steps, names its four ingredients, and works it on the tokens before the larger inspection example.

**Say it aloud.** Read `P(B_j|A) = P(A|B_j)P(B_j) / Σ_{i: P(B_i) > 0} P(A|B_i)P(B_i)` as "P of B sub j given A equals P of A given B sub j times P of B sub j, divided by the sum, over the cells of positive probability, of P of A given the cell times P of the cell". The lesson's text writes the sum as `Σ_i` and says beside it that zero-probability cells are omitted; the subscript `i: P(B_i) > 0` writes that omission into the formula. By meaning: "to find how likely case j is after seeing A, take case j's share of all the ways A could have happened". The **prior** `P(B_j)` is the probability of the case before A is taken into account. The **likelihood** `P(A|B_j)` is how probable the observation A is in that case. The **posterior** `P(B_j|A)` is the probability of the case after conditioning on A. The denominator `P(A)` is sometimes called the **evidence**; it is the total probability of the observation. Do not say "the likelihood of the case": the likelihood is a probability of the observation, computed under the case. Do not say "likelihoods are probabilities of the cases": across cases they need not add to 1.

**How to think about it.**

1. *What kind of statement is it?* A theorem derived from the definition of conditional probability, the product rule and total probability. It is not an extra axiom.
2. *What changes direction?* The known quantities have the case after the bar, `P(A|B_j)`. The wanted quantity has the case before the bar, `P(B_j|A)`.
3. *What is the numerator?* The joint probability `P(A∩B_j)`, written by the product rule: the weight of the outcomes where the case holds and the observation occurs.
4. *What is the denominator?* `P(A)`, written by total probability: the weight of all outcomes where the observation occurs.
5. *What must be positive?* `P(A)`, since we condition on A. A cell of probability zero contributes nothing to the sum and has posterior zero.
6. *What is it not saying?* Nothing about time order or cause. "Posterior" means "after conditioning", not "later".

**By hand, every step.** The derivation.

1. `P(B_j|A) = P(B_j∩A)/P(A)`. (Definition of conditional probability, with `P(A) > 0`.)
2. `P(B_j∩A) = P(A|B_j)P(B_j)`. (Product rule, with `P(B_j) > 0`.)
3. `P(A) = Σ_{i: P(B_i) > 0} P(A|B_i)P(B_i)`. (Law of total probability over the partition, cells of probability zero left out.)
4. Substitute steps 2 and 3 into step 1: `P(B_j|A) = P(A|B_j)P(B_j) / Σ_{i: P(B_i) > 0} P(A|B_i)P(B_i)`.

Now numbers. The second token drawn is red. What is the probability that the first was red?

1. Cells: `R₁` with prior `3/5`, and `B₁` with prior `2/5`.
2. Likelihoods of the observation "second red": `P(R₂|R₁) = 2/4`, `P(R₂|B₁) = 3/4`.
3. Joint weights: `2/4 × 3/5 = 3/10` and `3/4 × 2/5 = 3/10`. (Product rule.)
4. Evidence: `3/10 + 3/10 = 3/5`. (Total probability.)
5. Posterior of `R₁`: `(3/10) ÷ (3/5) = 3/10 × 5/3 = 15/30 = 1/2`.
6. Posterior of `B₁`: `(3/10) ÷ (3/5) = 1/2`.
7. Check: the posteriors add to `1/2 + 1/2 = 1`. The likelihoods add to `2/4 + 3/4 = 5/4`, which is not 1 and does not need to be.

Check by counting. Of the 20 ordered pairs, 12 have a red second token. Among those 12, the first token is red in `3 × 2 = 6` (a red second token, then one of the 2 other reds as the first). `6/12 = 1/2`.

Two things to notice. The prior of a red first draw was `3/5`; after learning that the second draw was red it is `1/2`. Learning about a later draw changed the probability of an earlier one. No signal travelled backwards in time: the condition selected, from all possible pairs, those with a red second token, and in that selected group a red first token is less common, because a red second token is more likely when a red was not used up first.

**In Python, line by line.** Plain Python: once by counting, once by the formula.

<!-- run:052-16 -->
```python
from fractions import Fraction
from itertools import permutations

tokens = ["r1", "r2", "r3", "b1", "b2"]
pairs = list(permutations(tokens, 2))
second_red = [d for d in pairs if d[1][0] == "r"]
first_red_too = [d for d in second_red if d[0][0] == "r"]
print("draws with second red:", len(second_red), " of those with first red:", len(first_red_too))
print("by counting, P(first red | second red) =", Fraction(len(first_red_too), len(second_red)))

prior = {"first red": Fraction(3, 5), "first blue": Fraction(2, 5)}
likelihood = {"first red": Fraction(2, 4), "first blue": Fraction(3, 4)}
joint = {cell: likelihood[cell] * prior[cell] for cell in prior}
evidence = sum(joint.values())
print("joint weights P(second red and cell):", {cell: str(value) for cell, value in joint.items()})
print("denominator P(second red) =", evidence)
for cell in prior:
    print(f"  P({cell} | second red) = {joint[cell]} / {evidence} = {joint[cell] / evidence}")
print("likelihoods add to", sum(likelihood.values()), " posteriors add to", sum(joint[cell] / evidence for cell in prior))
```
<!-- out:052-16 -->
```text
draws with second red: 12  of those with first red: 6
by counting, P(first red | second red) = 1/2
joint weights P(second red and cell): {'first red': '3/10', 'first blue': '3/10'}
denominator P(second red) = 3/5
  P(first red | second red) = 3/10 / 3/5 = 1/2
  P(first blue | second red) = 3/10 / 3/5 = 1/2
likelihoods add to 5/4  posteriors add to 1
```

- `second_red` restricts the 20 draws to those whose second token is red: 12. `first_red_too` restricts further: 6. Their ratio is the posterior by counting.
- `prior` and `likelihood` are dictionaries with the same two keys, one per cell.
- `joint = {cell: likelihood[cell] * prior[cell] for cell in prior}` is the numerator of Bayes' rule for every cell at once.
- `evidence = sum(joint.values())` is the denominator. It is the same for every cell.
- The loop divides each joint weight by the evidence. This is renormalisation again: the joint weights `3/10, 3/10` add to `3/5`, and dividing by `3/5` makes them add to 1.
- The last line prints the two totals: likelihoods `5/4`, posteriors `1`.

Bayes' rule is "restrict, then renormalise" seen from the side of the cases: the joint weights are the weights of the outcomes kept by the observation, sorted by case, and the division by the evidence rescales them to total one.

**Common mistake.** Reporting the likelihood as the posterior: "the probability that the first was red, given the second is red, is `P(R₂|R₁) = 2/4`". Here the two numbers happen to be equal (`1/2`), which hides the error; for the blue cell the likelihood is `3/4` and the posterior is `1/2`. A second form of the mistake is to forget the denominator and report the joint weight `3/10` as the posterior. How to notice: posteriors over all cells must add to 1; `3/10 + 3/10` does not, and `2/4 + 3/4` does not. The repair: compute the joint weight for every cell, add them, and divide.

**Why a researcher cares.** [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) states Bayes' rule and says where it appears around Transformers: older translation systems used the "noisy channel" form, a translation model times a language model, while the Transformer models the probability of the target given the source directly. The vocabulary of this section is everywhere in machine learning: a "prior over text", a "likelihood", a "posterior". Maximum likelihood training, the subject of section 16.4 of that chapter, chooses parameters to make the likelihood of the training text large. Confusing a likelihood with a posterior leads to a specific reasoning error: concluding that an explanation is probable because the data would be probable under it, without asking how probable the explanation was to begin with. The next section measures how large that error can be.

## A synthetic inspection example exposes the base rate

Imagine selecting one item uniformly from a synthetic population of 2,000 manufactured items. Let D mean defective and F mean flagged by an inspection rule. The model has these exact counts:

| Item condition | Flagged F | Not flagged Fᶜ | Total |
| --- | ---: | ---: | ---: |
| Defective D | 18 | 2 | 20 |
| Sound Dᶜ | 99 | 1,881 | 1,980 |
| Total | 117 | 1,883 | 2,000 |

The **base rate** of defects is P(D)=1/100. The rule flags nine tenths of defective items, P(F|D)=9/10, and one twentieth of sound items, P(F|Dᶜ)=1/20. These are declared synthetic model properties, not estimates of a real inspection process.

Total probability gives `P(F)=(9/10)(1/100)+(1/20)(99/100)=117/2000`. Bayes then gives `P(D|F)=(18/2000)/(117/2000)=2/13`. Although the flag captures most defects, most flagged items are sound: there are 99 sound flags versus 18 defective flags. The much larger sound population supplies that difference.

For a nonflagged item, `P(D|Fᶜ)=2/1883`, not zero. Neither conditional statement turns the flag into a perfect label. If the defect base rate instead were 1/2 while both conditional flag rates stayed the same, Bayes would give `P(D|F)=18/19`. Keeping those rates unchanged is an additional model assumption when changing the population. The posterior depends on the base rate as well as the rule's conditional behavior.

### Step by step: the inspection example and the base rate

This part reads the count table in both directions, computes every quantity as a count over a count, repeats the calculation with the formula, changes the base rate, and checks the model by simulation.

**Say it aloud.** Read `P(D|F)` as "the probability of defective given flagged", meaning "among the flagged items, the share that are defective". Read `P(F|D)` as "the probability of flagged given defective", meaning "among the defective items, the share that are flagged". The **base rate** `P(D)` is the share of defective items in the whole population, before any inspection. Say all three with their groups: "one percent of items are defective; ninety percent of defective items are flagged; about fifteen percent of flagged items are defective". Do not call any of these "the accuracy of the inspection": the word does not say which group is in the denominator.

**How to think about it.**

1. *What is the experiment?* Select one item uniformly from 2,000. The sample space is the items; each has weight `1/2000`.
2. *What are the two partitions?* By condition: defective D or sound `Dᶜ`. By inspection result: flagged F or not flagged `Fᶜ`. Every item is in one cell of each, so the four table cells partition the population.
3. *Which direction is known and which is wanted?* The inspection rule is described by its behaviour within each condition, `P(F|D)` and `P(F|Dᶜ)`: rows of the table. A person holding a flagged item wants `P(D|F)`: a column.
4. *What decides the answer?* Two counts: flagged defective items and flagged sound items. The second depends on how many sound items there are, which is the base rate at work.
5. *What is the smallest way to see it?* Count. 18 against 99.
6. *What is it not saying?* It does not say the rule is bad. Flagging raises the share of defective items from 1 in 100 to 2 in 13, which is more than fifteen times higher. It says the flag is evidence, not a verdict.

**By hand, every step.** Everything from the counts.

| Item condition | Flagged F | Not flagged Fᶜ | Total |
| --- | ---: | ---: | ---: |
| Defective D | 18 | 2 | 20 |
| Sound Dᶜ | 99 | 1,881 | 1,980 |
| Total | 117 | 1,883 | 2,000 |

1. Check the table's sums. Rows: `18 + 2 = 20` and `99 + 1881 = 1980`. Columns: `18 + 99 = 117` and `2 + 1881 = 1883`. Grand total: `20 + 1980 = 2000` and `117 + 1883 = 2000`.
2. Base rate: `P(D) = 20/2000 = 1/100`. (Row total over grand total.)
3. Read across the D row: `P(F|D) = 18/20 = 9/10`. (Restrict to the 20 defective items.)
4. Read across the `Dᶜ` row: `P(F|Dᶜ) = 99/1980 = 1/20`. (Restrict to the 1,980 sound items; `99 × 20 = 1980`.)
5. Read down the F column: `P(D|F) = 18/117`. Both numbers are divisible by 9: `18 ÷ 9 = 2` and `117 ÷ 9 = 13`. So `P(D|F) = 2/13 ≈ 0.154`. (Restrict to the 117 flagged items.)
6. In the same column: `P(Dᶜ|F) = 99/117 = 11/13 ≈ 0.846`. Check: `2/13 + 11/13 = 1`.
7. Read down the `Fᶜ` column: `P(D|Fᶜ) = 2/1883 ≈ 0.00106`. Not zero: two defective items were missed.

The same posterior with the formula, starting from the three declared numbers `P(D) = 1/100`, `P(F|D) = 9/10`, `P(F|Dᶜ) = 1/20`.

1. `P(Dᶜ) = 1 − 1/100 = 99/100`. (Complement.)
2. Numerator: `P(F|D)P(D) = 9/10 × 1/100 = 9/1000`.
3. Other piece: `P(F|Dᶜ)P(Dᶜ) = 1/20 × 99/100 = 99/2000`.
4. Evidence: common denominator 2000, `9/1000 = 18/2000`, so `P(F) = 18/2000 + 99/2000 = 117/2000`.
5. Posterior: `(18/2000) ÷ (117/2000) = 18/117 = 2/13`.

The fractions `18/2000` and `99/2000` are the table's counts divided by the population. The formula and the table are the same calculation.

Now change the base rate to `1/2` and keep the two rates of the rule.

1. Numerator: `9/10 × 1/2 = 9/20`.
2. Other piece: `1/20 × 1/2 = 1/40`.
3. Evidence: `9/20 = 18/40`, so `18/40 + 1/40 = 19/40`.
4. Posterior: `(18/40) ÷ (19/40) = 18/19 ≈ 0.947`.

The same rule gives a posterior of `2/13` at a base rate of `1/100` and `18/19` at a base rate of `1/2`.

**In Python, line by line.** Plain Python with exact fractions. The table is a dictionary whose keys are pairs (condition, inspection result).

<!-- run:052-06 -->
```python
from fractions import Fraction

counts = {
    ("defective", "flagged"): 18,
    ("defective", "not flagged"): 2,
    ("sound", "flagged"): 99,
    ("sound", "not flagged"): 1881,
}
population = sum(counts.values())
row = {c: sum(n for (cond, flag), n in counts.items() if cond == c) for c in ("defective", "sound")}
column = {f: sum(n for (cond, flag), n in counts.items() if flag == f) for f in ("flagged", "not flagged")}
print("population:", population, " row totals:", row, " column totals:", column)

print("read ACROSS a row (condition on the item's true state):")
print("  P(flagged | defective) =", Fraction(counts[("defective", "flagged")], row["defective"]))
print("  P(flagged | sound)     =", Fraction(counts[("sound", "flagged")], row["sound"]))
print("read DOWN a column (condition on what the inspection showed):")
print("  P(defective | flagged)     =", Fraction(counts[("defective", "flagged")], column["flagged"]))
print("  P(sound | flagged)         =", Fraction(counts[("sound", "flagged")], column["flagged"]))
print("  P(defective | not flagged) =", Fraction(counts[("defective", "not flagged")], column["not flagged"]))

prior = Fraction(row["defective"], population)
hit = Fraction(9, 10)
false_alarm = Fraction(1, 20)
numerator = hit * prior
evidence = hit * prior + false_alarm * (1 - prior)
print("Bayes by formula:")
print("  prior P(D) =", prior)
print("  numerator P(F | D) P(D) =", numerator)
print("  denominator P(F) =", numerator, "+", false_alarm * (1 - prior), "=", evidence)
print("  posterior P(D | F) =", numerator / evidence)

print("same two rates, different base rates:")
for base in [Fraction(1, 1000), Fraction(1, 100), Fraction(1, 19), Fraction(1, 10), Fraction(1, 2)]:
    posterior = hit * base / (hit * base + false_alarm * (1 - base))
    print(f"  base rate {str(base):>6}: P(D | F) = {str(posterior):>7} = {float(posterior):.4f}")
```
<!-- out:052-06 -->
```text
population: 2000  row totals: {'defective': 20, 'sound': 1980}  column totals: {'flagged': 117, 'not flagged': 1883}
read ACROSS a row (condition on the item's true state):
  P(flagged | defective) = 9/10
  P(flagged | sound)     = 1/20
read DOWN a column (condition on what the inspection showed):
  P(defective | flagged)     = 2/13
  P(sound | flagged)         = 11/13
  P(defective | not flagged) = 2/1883
Bayes by formula:
  prior P(D) = 1/100
  numerator P(F | D) P(D) = 9/1000
  denominator P(F) = 9/1000 + 99/2000 = 117/2000
  posterior P(D | F) = 2/13
same two rates, different base rates:
  base rate 1/1000: P(D | F) =   2/113 = 0.0177
  base rate  1/100: P(D | F) =    2/13 = 0.1538
  base rate   1/19: P(D | F) =     1/2 = 0.5000
  base rate   1/10: P(D | F) =     2/3 = 0.6667
  base rate    1/2: P(D | F) =   18/19 = 0.9474
```

- `counts` holds the four cells. `population = sum(counts.values())` is 2000.
- `row = {...}` computes the two row totals: for each condition `c`, add the counts whose key has that condition. `(cond, flag), n` unpacks a key and its count. `column` does the same for the two inspection results.
- The "ACROSS" lines divide a cell by its row total: the retained group is a condition.
- The "DOWN" lines divide a cell by its column total: the retained group is an inspection result. The numerator `counts[("defective", "flagged")]`, 18, is the same in `P(flagged | defective)` and `P(defective | flagged)`; the denominators are 20 and 117.
- The "Bayes by formula" block starts from `prior`, `hit` and `false_alarm`, and prints the numerator `9/1000`, the evidence `117/2000` and the posterior `2/13`.
- The final loop keeps `hit` and `false_alarm` fixed and varies the base rate. The posterior runs from `2/113` (base rate `1/1000`) through `2/13`, `1/2` (base rate `1/19`) and `2/3` to `18/19`.

**Picture.** Look first at the large panel. Every one of the 2,000 items is one mark. The first 18 marks, squares, are defective and flagged. The next 2, crosses, are defective and missed. The 99 triangles are sound items that were flagged. The 1,881 small dots are sound and not flagged. Each kind has its own shape as well as its own colour. The grid has 40 rows of 50 marks. The 20 defective items fill two fifths of the top row (20 of its 50 marks; the other 30 are triangles) and only one percent of the whole grid (20 of 2,000). Now look at the bar below: it lines up only the flagged items, 18 defective against 99 sound. Conclude from the bar that most flags are false alarms, and from the panel why: there are so many sound items that even one in twenty of them outnumbers nearly all of the defective ones.

![Top: two thousand marks in a grid, of which eighteen are squares for flagged defective items, two are crosses for missed defective items, ninety-nine are triangles for flagged sound items, and the rest are small dots. Bottom: a bar of the one hundred seventeen flagged items split into eighteen defective and ninety-nine sound](../../figures/052_base_rate_grid.png)

**Moving picture.** [Bayes as areas of a square](../../viz/pages/052_bayes_as_areas.html) The unit square uses P(D) = 1/100, P(F|D) = 9/10 and P(F|Dᶜ) = 1/20. Its flagged areas are 18/2000 and 99/2000, so the defective share among flags is 2/13. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the base rate and both conditional flag rates, 2 questions to answer before you look, and a Python program that prints the same numbers. First multiply each column width by its conditional height and add the two flagged areas by hand.

**Picture.** The second figure shows how the posterior depends on the base rate when the rule's two rates are held fixed. The horizontal axis is the base rate on a logarithmic scale, from one in ten thousand to one. The vertical axis is `P(D|F)`. The solid curve is the posterior; the dotted curve is the base rate itself, for comparison. Three points are marked with different shapes: the circle at base rate `1/100` (posterior `2/13`), the square at `1/19` (posterior exactly `1/2`), the triangle at `1/2` (posterior `18/19`). Conclude that the curve lies above the dotted line at every base rate strictly between 0 and 1, so a flag raises the probability of a defect whenever both defective and sound items exist. The two curves meet at the right edge, base rate 1, where every item is defective and a flag has nothing left to add. Near the left edge both curves are close to zero and look close together, yet the posterior there is about 18 times the base rate: at base rate `1/10000` it is `2/1113 ≈ 0.0018`. Conclude also that the posterior is below one half whenever the base rate is below `1/19`.

![A curve of the posterior probability of a defect given a flag against the base rate on a logarithmic axis, rising from near zero to one, with marked points at base rates one hundredth, one nineteenth and one half](../../figures/052_posterior_curve.png)

**By hand, every step.** Why the solid curve lies above the dotted one, for a base rate b with `0 < b < 1`.

1. `P(D|F) = (9/10)b / ((9/10)b + (1/20)(1 − b))`. (Bayes' rule with the two rates of the rule.)
2. Multiply numerator and denominator by 20: `P(D|F) = 18b / (18b + 1 − b)`. (Multiplying top and bottom by the same nonzero number leaves a fraction unchanged.)
3. Collect the b terms in the denominator: `P(D|F) = 18b / (17b + 1)`.
4. Divide by b, which is positive: `P(D|F)/b = 18/(17b + 1)`.
5. For `b < 1`, `17b + 1 < 18`, so `18/(17b + 1) > 1`. (A positive number divided by something smaller than itself gives more than 1.) Hence `P(D|F) > b`.
6. At `b = 1`: `18/18 = 1`, so `P(D|F) = 1 = b`, the meeting point. At `b = 0` both are 0.

Check at `b = 1/100`: `18 × (1/100) / (17/100 + 1) = (18/100) / (117/100) = 18/117 = 2/13`, the posterior found above. As b shrinks toward 0, `18/(17b + 1)` grows toward 18: the "about 18 times" of the Picture paragraph.

**In Python, line by line.** A simulation of the model, in plain Python. Each simulated item is defective with probability `1/100`; a defective item is flagged with probability `9/10` and a sound one with probability `1/20`. The comparison `rng.random() < q` is true with probability q, because `rng.random()` returns a float from 0.0 up to but not including 1.0.

<!-- run:052-07 -->
```python
import math
import random

rng = random.Random(2052)
items = 200000
flagged = 0
flagged_defective = 0
defective = 0
for item in range(items):
    is_defective = rng.random() < 1 / 100
    if is_defective:
        is_flagged = rng.random() < 9 / 10
    else:
        is_flagged = rng.random() < 1 / 20
    defective = defective + is_defective
    flagged = flagged + is_flagged
    flagged_defective = flagged_defective + (is_defective and is_flagged)

print("items:", items, " defective:", defective, " flagged:", flagged, " flagged and defective:", flagged_defective)
for name, hits, n, p in (
    ("P(defective)", defective, items, 1 / 100),
    ("P(flagged)", flagged, items, 117 / 2000),
    ("P(defective | flagged)", flagged_defective, flagged, 2 / 13),
):
    yardstick = math.sqrt(p * (1 - p) / n)
    error = hits / n - p
    print(f"{name:<23} N={n:>6}  frequency {hits / n:.5f}  model {p:.5f}  error {error:+.5f}  yardstick {yardstick:.5f}  ratio {error / yardstick:+.2f}")
```
<!-- out:052-07 -->
```text
items: 200000  defective: 1924  flagged: 11796  flagged and defective: 1738
P(defective)            N=200000  frequency 0.00962  model 0.01000  error -0.00038  yardstick 0.00022  ratio -1.71
P(flagged)              N=200000  frequency 0.05898  model 0.05850  error +0.00048  yardstick 0.00052  ratio +0.91
P(defective | flagged)  N= 11796  frequency 0.14734  model 0.15385  error -0.00651  yardstick 0.00332  ratio -1.96
```

- `is_defective = rng.random() < 1 / 100` decides the item's condition.
- The `if` chooses which flag rate applies. This is the product rule as a procedure: first the case, then the observation given the case.
- `defective = defective + is_defective` adds 1 when the value is `True` and 0 when it is `False`; Python treats `True` as 1 in arithmetic.
- `flagged_defective` counts the intersection.
- The final loop makes three comparisons. For the first two, N is the number of items, 200,000. For the third, the conditional frequency, N is the number of flagged items, 11,796: a conditional frequency is a frequency inside the retained group, so its sampling error is governed by the size of that group.
- The results: 1,924 defective items where the model expects 2,000 on average; 11,796 flagged where it expects 11,700; and 1,738 of the flagged defective, a frequency of `0.14734` against the model's `2/13 ≈ 0.15385`.
- The errors are `−1.71`, `+0.91` and `−1.96` yardsticks.

The third miss is close to two yardsticks. Is that a warning? Three comparisons were made in one run. Lesson 051's investigation found between 383 and 391 of 400 frequencies inside two yardsticks, so a miss of two yardsticks or more turned up in 9 to 17 comparisons out of 400 there, a few in a hundred, and with three comparisons the chance that at least one is that large is at most three times the chance for one (the union bound of lesson 051). The three comparisons are also linked: this run happened to draw few defective items, and that one fluctuation pulls both the first and the third frequency down. The run gives no strong reason to question the model. A miss of five yardsticks would call for checking the implementation and further independent runs; even a large miss can occur under the stated model, so it would not prove a mismatch.

**Common mistake.** Reading the row rate as the column rate: "the rule flags 90 percent of defective items, so a flagged item is defective with probability 90 percent". The wrong answer is `0.9`; the answer is `2/13 ≈ 0.154`. The output of snippet 052-06 shows both under their own names. How to notice: say the retained group aloud. "Of the defective items" and "of the flagged items" are different groups with different sizes, 20 and 117. The repair: build the count table, even an invented one with a convenient population, and read the column.

**Why a researcher cares.** The two directions have standard names in evaluation. For a detector, `P(F|D)` is its **recall** (the share of true cases it finds) and `P(D|F)` is its **precision** (the share of its detections that are true cases). [Chapter 42](../../../tutorial/42_evaluation.md) uses precision and recall when it explains the chrF metric. Recall is a property of the detector alone under this model; precision also depends on the base rate. A classifier evaluated on a balanced test set, where half the examples are positive, and then used where one example in a hundred is positive, keeps its recall and loses most of its precision: with this section's rates, from `18/19` to `2/13`. Reporting one number called "accuracy" hides which of these was measured. [Chapter 16, section 16.10](../../../tutorial/16_probability_and_information_theory.md) defines a calibrated model by a conditional statement of the column kind: among all the predictions it made with a given confidence, that same fraction were correct.

## Independence is a probability factorization

Events A and B are **independent** if `P(A∩B)=P(A)P(B)`. This definition is symmetric and remains meaningful when one event has zero probability. In fact every zero-probability event is independent of every event: its intersections also have zero probability by monotonicity.

When P(B)>0, independence is equivalent to P(A|B)=P(A), by division. It means that this conditioning leaves that event probability unchanged. It does not mean that the events are disjoint. Disjoint events of positive probability cannot be independent: their intersection is zero while their probability product is positive.

Independence also passes to complements. For example,

```text
P(A∩Bᶜ)=P(A)−P(A∩B)
         =P(A)(1−P(B))=P(A)P(Bᶜ).
```

Exchanging A and B and applying this argument again handles either or both complements. Conversely, matching marginal probabilities alone proves no independence. In the token example, the joint red probability 3/10 differs from (3/5)²=9/25.

### Step by step: independence

This part tests the definition on a grid of outcomes, proves the complement property with each step named, builds a small table that is independent and then breaks it by moving one item.

**Say it aloud.** Read `P(A∩B) = P(A)P(B)` as "P of A intersect B equals P of A times P of B". By meaning: "the share of outcomes in both events is the share in A multiplied by the share in B". When `P(B) > 0`, the same statement is `P(A|B) = P(A)`: "restricting to B leaves the probability of A unchanged". Say "A and B are independent". Do not say "A and B are independent, so they cannot happen together": that describes disjoint events, and disjoint events of positive probability are never independent.

**How to think about it.**

1. *What kind of statement is it?* An equation between three numbers of one model. It is either true or false for a given pair of events. It is a property of the weights, not of the sets alone.
2. *How is it tested?* Compute `P(A)`, `P(B)` and `P(A∩B)` separately. Multiply the first two. Compare.
3. *Why is the definition written as a product and not as `P(A|B) = P(A)`?* The product form needs no division, so it also covers events of probability zero, and it is symmetric in A and B.
4. *What does it look like on a table?* When `0 < P(B) < 1`, so that both columns have positive probability, the share of A inside the column B equals the share of A inside the column "not B", and both equal the overall share of A. If `P(B)` is 0 or 1, the zero-weight column's share of A is undefined (`0/0`). The product test always works. When `P(B) = 1`, the conditional test `P(A|B) = P(A)` also works: `P(A∩Bᶜ) = 0`, so `P(A∩B) = P(A)` and `P(A|B) = P(A)/1 = P(A)`. When `P(B) = 0`, condition instead on `Bᶜ`, whose probability is 1.
5. *What would break it?* Moving any weight so that A becomes more common inside B than outside it.
6. *What is it not saying?* It is not saying the events have nothing to do with each other physically. "The first die is even" and "the sum is seven" both involve the first die, and they are independent.

**By hand, every step.** Two dice, uniform over the 36 ordered pairs. Let A be "the first die is even".

1. `|A| = 3 × 6 = 18` (3 even first faces, 6 second faces). `P(A) = 18/36 = 1/2`.
2. Let B be "the sum is 7": 6 pairs, `P(B) = 6/36 = 1/6`.
3. `A∩B`: pairs with an even first face and sum 7: `(2,5), (4,3), (6,1)`. 3 pairs. `P(A∩B) = 3/36 = 1/12`.
4. `P(A)P(B) = 1/2 × 1/6 = 1/12`. Equal to step 3. A and B are independent.
5. As a conditional probability: `P(A|B) = 3/6 = 1/2 = P(A)`. Among the six pairs that sum to 7, exactly half have an even first face.

Now let B′ be "the sum is 8". Read `B′` as "B prime". The prime mark only gives a second event a name related to the first; it is not a complement (that is `Bᶜ`) and not a derivative.

1. Pairs with sum 8: `(2,6), (3,5), (4,4), (5,3), (6,2)`. 5 pairs. `P(B′) = 5/36`.
2. `A∩B′`: even first face: `(2,6), (4,4), (6,2)`. 3 pairs. `P(A∩B′) = 3/36 = 1/12`.
3. `P(A)P(B′) = 1/2 × 5/36 = 5/72`.
4. Compare with a common denominator 72: `1/12 = 6/72`, and `6/72 ≠ 5/72`. A and B′ are not independent.
5. As a conditional probability: `P(A|B′) = 3/5`, which is not `1/2`. Knowing the sum is 8 makes an even first face more likely.

The complement property, slowed down. Claim: if A and B are independent, then A and `Bᶜ` are independent.

1. `A = (A∩B) ∪ (A∩Bᶜ)`, two disjoint pieces. (Every outcome of A is in B or not in B.)
2. `P(A) = P(A∩B) + P(A∩Bᶜ)`. (Additivity.)
3. `P(A∩Bᶜ) = P(A) − P(A∩B)`. (Subtract `P(A∩B)` from both sides.)
4. `= P(A) − P(A)P(B)`. (Independence of A and B. This is the only place the hypothesis is used.)
5. `= P(A)(1 − P(B))`. (Factor out `P(A)`; distributive law.)
6. `= P(A)P(Bᶜ)`. (Complement rule.)

Check with the dice: `Bᶜ` is "the sum is not 7", 30 pairs. `A∩Bᶜ` has `18 − 3 = 15` pairs, `15/36 = 5/12`. And `P(A)P(Bᶜ) = 1/2 × 5/6 = 5/12`.

A table built to be independent, then broken. Take 12 equally likely items. Make A hold for one third of them and B for one quarter, with the cell counts `A∩B: 1`, `A∩Bᶜ: 3`, `Aᶜ∩B: 2`, `Aᶜ∩Bᶜ: 6`.

1. `P(A) = (1 + 3)/12 = 4/12 = 1/3`. `P(B) = (1 + 2)/12 = 3/12 = 1/4`.
2. `P(A)P(B) = 1/3 × 1/4 = 1/12`. `P(A∩B) = 1/12`. Independent.
3. Move one item from the cell `Aᶜ∩Bᶜ` to the cell `A∩B`. New counts: 2, 3, 2, 5.
4. `P(A) = (2 + 3)/12 = 5/12`. `P(B) = (2 + 2)/12 = 4/12 = 1/3`.
5. `P(A)P(B) = 5/12 × 1/3 = 5/36`. `P(A∩B) = 2/12 = 1/6 = 6/36`. Not equal. One moved item broke independence.

**In Python, line by line.** Plain Python. The function `report` applies the test to any two events on the dice grid.

<!-- run:052-08 -->
```python
from fractions import Fraction

dice = [(i, j) for i in range(1, 7) for j in range(1, 7)]


def P(event):
    return Fraction(len(event), len(dice))


def report(name_a, A, name_b, B):
    both = [w for w in A if w in B]
    print(f"{name_a} and {name_b}:")
    print(f"  P(A) = {P(A)}, P(B) = {P(B)}, P(A)P(B) = {P(A) * P(B)}, P(A and B) = {P(both)}")
    print(f"  P(A | B) = {Fraction(len(both), len(B))}   independent: {P(both) == P(A) * P(B)}")


first_even = [w for w in dice if w[0] % 2 == 0]
sum_seven = [w for w in dice if sum(w) == 7]
sum_eight = [w for w in dice if sum(w) == 8]
sum_two = [w for w in dice if sum(w) == 2]
report("first die even", first_even, "sum is 7", sum_seven)
report("first die even", first_even, "sum is 8", sum_eight)
report("sum is 2", sum_two, "sum is 7", sum_seven)

print("a 2 by 2 count table built to be independent, then broken:")
table = {("A", "B"): 1, ("A", "not B"): 3, ("not A", "B"): 2, ("not A", "not B"): 6}
for label in ("as built", "after moving one item"):
    n = sum(table.values())
    p_a = Fraction(table[("A", "B")] + table[("A", "not B")], n)
    p_b = Fraction(table[("A", "B")] + table[("not A", "B")], n)
    p_ab = Fraction(table[("A", "B")], n)
    print(f"  {label}: counts {list(table.values())}  P(A) = {p_a}, P(B) = {p_b}, P(A)P(B) = {p_a * p_b}, P(A and B) = {p_ab}, independent: {p_ab == p_a * p_b}")
    table[("A", "B")] += 1
    table[("not A", "not B")] -= 1
```
<!-- out:052-08 -->
```text
first die even and sum is 7:
  P(A) = 1/2, P(B) = 1/6, P(A)P(B) = 1/12, P(A and B) = 1/12
  P(A | B) = 1/2   independent: True
first die even and sum is 8:
  P(A) = 1/2, P(B) = 5/36, P(A)P(B) = 5/72, P(A and B) = 1/12
  P(A | B) = 3/5   independent: False
sum is 2 and sum is 7:
  P(A) = 1/36, P(B) = 1/6, P(A)P(B) = 1/216, P(A and B) = 0
  P(A | B) = 0   independent: False
a 2 by 2 count table built to be independent, then broken:
  as built: counts [1, 3, 2, 6]  P(A) = 1/3, P(B) = 1/4, P(A)P(B) = 1/12, P(A and B) = 1/12, independent: True
  after moving one item: counts [2, 3, 2, 5]  P(A) = 5/12, P(B) = 1/3, P(A)P(B) = 5/36, P(A and B) = 1/6, independent: False
```

- `dice` is the list of 36 pairs; `P(event)` is count over count.
- In `report`, `both = [w for w in A if w in B]` is the intersection. The function prints the three probabilities and the product, then `P(A | B)` as a count inside B, then the result of the comparison `P(both) == P(A) * P(B)`. With `Fraction` values this comparison is exact.
- First call: `1/12` equals `1/12`; `P(A | B) = 1/2`; independent.
- Second call: `P(A)P(B) = 5/72` and `P(A and B) = 1/12`; `P(A | B) = 3/5`; not independent.
- Third call: "sum is 2" and "sum is 7" cannot both occur. `P(A and B) = 0`, while the product is `1/216`. Disjoint events of positive probability are not independent: learning that the sum is 7 makes "the sum is 2" impossible, which is as strong a dependence as there can be.
- The last block builds the 2 by 2 table. The loop body runs twice. On the first pass it prints the table as built: `independent: True`. Then `table[("A", "B")] += 1` and `table[("not A", "not B")] -= 1` move one item. On the second pass the counts are `[2, 3, 2, 5]` and the test prints `False`.

**Picture.** Each square has area 1, the total probability. The vertical line splits it into the column where B occurs and the column where B does not; the width of a column is its probability. Inside each column the hatched part is where A occurs, and its height is the conditional probability of A in that column. Each rectangle is labelled with its event and its area. The dashed line marks the overall `P(A)`. In the left square the hatched height is `1/3` in both columns, level with the dashed line: `P(A|B) = P(A|Bᶜ) = P(A)`, so A and B are independent. In the right square, after one item has moved, the hatched height is `1/2` in column B and `3/8` in column "not B": a step. Conclude that independence is "level hatching", and any step is dependence.

![Two unit squares divided into a column for B and a column for not B, with the lower part of each column hatched for A. Left: the hatched height is one third in both columns. Right: the hatched height is one half in the B column and three eighths in the other](../../figures/052_independence_tables.png)

**Common mistake.** Treating "disjoint" and "independent" as the same word. The third block of the output is the counterexample: `P(A and B) = 0` against a product of `1/216`. A second mistake: concluding independence from equal marginals. In the token model `P(R₁) = P(R₂) = 3/5`, yet `P(R₁∩R₂) = 3/10` while `3/5 × 3/5 = 9/25`; in fiftieths, `15/50` against `18/50`. How to notice either: independence requires the three numbers `P(A)`, `P(B)`, `P(A∩B)`; a claim that used fewer has not tested it. The repair: compute the intersection separately and compare with the product.

**Why a researcher cares.** Two uses pull in opposite directions. First, independence is an assumption behind the sampling-error yardstick used here: "trials that do not influence one another" in lesson 051 meant independent trials. Examples drawn from one document, or augmented copies of one image, can have dependent outcomes. Positive dependence, where successes tend to occur together, can make the independent-trial yardstick too small; negative dependence, where one success makes another less likely, can make it too large. For example, draw both tokens from a bag with one red and one blue without replacement. The red frequency is always `1/2`, so its sampling spread is zero, whereas the independent-trial formula gives `√((1/2)(1/2)/2) = √(1/8) ≈ 0.3536` (four decimal places). Second, language is the opposite of independent, and that is why language models work. The "Think" part of [Chapter 16, section 16.1](../../../tutorial/16_probability_and_information_theory.md) contrasts predicting from the preceding letters with "treating each letter as an independent draw". If tokens were independent, `P(next | context)` would equal `P(next)` for every context, every row of the conditional table would be the same row, and context would be worth nothing. The amount by which the rows differ is what a model learns.

## Pairwise independence can miss a collective relation

A finite collection A₁,…,A_m is **mutually independent** when every subcollection has intersection probability equal to the product of its probabilities. The condition for a single event is automatic; every subset containing at least two events must be checked. An infinite collection is called mutually independent when every finite subcollection satisfies this rule. We are not asserting an unrestricted infinite-product formula.

**Pairwise independence** checks only the two-event subcollections. Consider two independent fair bits, with outcomes 00,01,10,11 each weighted 1/4. Let A mean first bit one, B mean second bit one, and C mean the bits differ. Each event has probability 1/2. Their pairwise intersections are respectively {11}, {10}, and {01}, each with probability 1/4. Thus all pairs are independent.

But A∩B∩C is empty: two one bits do not differ. Its probability zero differs from the product 1/8. Hence the collection is not mutually independent. Two-at-a-time checks can miss a relation involving all three events.

### Step by step: pairwise against mutual independence

This part lists every subcollection that mutual independence requires, checks each for the two-bit example, and shows the one that fails.

**Say it aloud.** "A, B and C are mutually independent when every subcollection of two or more of them factorizes: P of A and B equals P of A times P of B, and the same for A and C, for B and C, and for all three together." "Pairwise independent" means only the two-at-a-time equations hold. Say "pairwise independent but not mutually independent" for the example. Do not say "independent" for a collection of three or more events without saying which kind.

**How to think about it.**

1. *How many equations does mutual independence need?* One for each subcollection with at least two events. Among m events there are `2^m` subcollections in all (each event is in or out); remove the empty one and the m single ones: `2^m − m − 1`. For three events: `8 − 3 − 1 = 4`.
2. *Which are they for three events?* `{A,B}`, `{A,C}`, `{B,C}` and `{A,B,C}`.
3. *Can the pair equations imply the triple one?* No. The example satisfies three and fails the fourth.
4. *What is the mechanism of the failure?* Any two of the events determine the third. Knowing one tells you nothing about another; knowing two tells you everything about the last.
5. *What is it not saying?* It does not say pairwise checks are useless. It says they cannot certify a collection.

**By hand, every step.** Two bits; outcomes `00, 01, 10, 11`, each of weight `1/4`. A is "the first bit is 1", B is "the second bit is 1", C is "the bits differ".

1. `A = {10, 11}`, `B = {01, 11}`, `C = {01, 10}`. Each has 2 outcomes: `P = 2/4 = 1/2`.
2. `A∩B = {11}`: `P = 1/4`. Product: `1/2 × 1/2 = 1/4`. Equal.
3. `A∩C = {10}`: `P = 1/4`. Product `1/4`. Equal.
4. `B∩C = {01}`: `P = 1/4`. Product `1/4`. Equal.
5. `A∩B∩C`: an outcome with first bit 1, second bit 1 and different bits. `11` has equal bits. No outcome qualifies: `A∩B∩C = ∅`, `P = 0`.
6. Product of all three: `1/2 × 1/2 × 1/2 = 1/8`. `0 ≠ 1/8`. The triple equation fails.

Check the mechanism: given A and B (the outcome is `11`), C is certainly false. Given A and C (the outcome is `10`), B is certainly false. `P(C | A∩B) = 0`, while `P(C) = 1/2`.

**In Python, line by line.** Plain Python. `combinations(names, size)` yields every subcollection of the given size, so the loop visits the three pairs and then the one triple.

<!-- run:052-09 -->
```python
from fractions import Fraction
from itertools import combinations

omega = ["00", "01", "10", "11"]
events = {
    "A": {w for w in omega if w[0] == "1"},
    "B": {w for w in omega if w[1] == "1"},
    "C": {w for w in omega if w[0] != w[1]},
}


def P(event):
    return Fraction(len(event), len(omega))


for name in events:
    print(f"{name} = {sorted(events[name])}, P = {P(events[name])}")

all_ok = True
for size in (2, 3):
    for names in combinations(sorted(events), size):
        intersection = set(omega)
        product = Fraction(1)
        for name in names:
            intersection = intersection & events[name]
            product = product * P(events[name])
        ok = P(intersection) == product
        all_ok = all_ok and ok
        print(f"{' and '.join(names)}: intersection {sorted(intersection)}, P = {P(intersection)}, product = {product}, factorizes: {ok}")
print("mutually independent:", all_ok)
```
<!-- out:052-09 -->
```text
A = ['10', '11'], P = 1/2
B = ['01', '11'], P = 1/2
C = ['01', '10'], P = 1/2
A and B: intersection ['11'], P = 1/4, product = 1/4, factorizes: True
A and C: intersection ['10'], P = 1/4, product = 1/4, factorizes: True
B and C: intersection ['01'], P = 1/4, product = 1/4, factorizes: True
A and B and C: intersection [], P = 0, product = 1/8, factorizes: False
mutually independent: False
```

- `events` maps each name to its set of outcomes. `w[0] != w[1]` is true when the two characters of the outcome differ.
- The first loop prints each event and its probability, `1/2`.
- `for size in (2, 3):` and `for names in combinations(sorted(events), size):` visit `('A','B')`, `('A','C')`, `('B','C')`, then `('A','B','C')`: four subcollections.
- Inside, `intersection` starts as the whole space and is cut down by each event with `&`; `product` starts at 1 and is multiplied by each probability.
- `ok = P(intersection) == product` is the factorization test for that subcollection. `all_ok = all_ok and ok` stays `True` only if every test passes.
- The three pairs print `factorizes: True`. The triple prints an empty intersection, probability 0, product `1/8`, `factorizes: False`.
- The verdict: `mutually independent: False`.

**Why a researcher cares.** The event C is "exactly one of the two bits is 1", the exclusive-or of the bits, usually written XOR. [Neural Networks Foundations 1, section 1.1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md), "Perceptron and XOR", is about the same function. The probability statement of this section explains what makes it hard: the target C is independent of each input bit taken alone, so no analysis that looks at one input at a time, or at pairs of quantities, can detect that C is completely determined by the inputs together. When an interpretability or feature-selection method reports "this feature is unrelated to the output" on the basis of a one-at-a-time measure, pairwise independence is all that has been shown.

## Conditional independence depends on what is retained

For a positive-probability event C, A and B are **conditionally independent given C** when

```text
P(A∩B|C)=P(A|C)P(B|C).
```

This is ordinary independence in the conditional model Q. Saying the events are conditionally independent given a partition means this equality holds separately in every positive-probability cell. It does not assert unconditional independence after the cells are mixed together.

For example, select one of two production lines with equal probability. Within the first line, two checks A,B are independent and each passes with probability 1/5; within the second, they are independent and each passes with probability 4/5. The unconditional pass probability for each check is 1/2. But total probability gives

```text
P(A∩B)=(1/2)(1/25)+(1/2)(16/25)=17/50,
```

which differs from 1/4. Independence inside each group has not survived mixing. These conditional specifications define a valid finite model by assigning product weights within each line and then weighting each line by 1/2.

Conditioning can also destroy independence. In the two-bit example, A and B are independent before selection. Given C, the retained outcomes are 01 and 10 with equal weights. Now P(A|C)=P(B|C)=1/2 but P(A∩B|C)=0. Selecting outcomes using information involving both bits introduced an association.

These are mathematical statements about joint weights and selected subsets. They do not establish what an intervention on a check, line, or bit would cause. A causal claim requires an additional model of interventions and mechanisms; replacing it with a conditional probability reverses neither time nor causal direction.

### Step by step: conditional independence

This part works the two-line example from its weights, shows why mixing the lines creates dependence, then shows the reverse effect, where conditioning destroys independence.

**Say it aloud.** Read `P(A∩B|C) = P(A|C)P(B|C)` as "P of A and B given C equals P of A given C times P of B given C". By meaning: "inside the group where C holds, A and B are independent". Say "A and B are conditionally independent given C". Do not shorten this to "A and B are independent": the statement is about the restricted model only. Independence given C neither implies nor is implied by independence without the condition.

**How to think about it.**

1. *What kind of statement is it?* Ordinary independence, tested in the model `Q(E) = P(E|C)` from the first section of this lesson, where E stands for any event. The same model is often written `Q(·) = P(·|C)`: the dot marks the empty slot into which an event is put. Here the dot is not multiplication.
2. *How is it tested?* Restrict to C, renormalise, then run the usual three-number test.
3. *What does "given a partition" mean?* The test passes separately inside every cell of positive probability.
4. *Why can mixing create dependence?* When the cells differ, observing A tells you which cell you are probably in, and the cell tells you about B. The information flows through the cell.
5. *Why can conditioning destroy independence?* A condition that uses both A and B can remove combinations unevenly enough to break factorization. Using both events does not guarantee this effect; test independence again after restricting.
6. *What is it not saying?* None of this is about cause. A passing first check does not make the second check pass. It is evidence about the line.

**By hand, every step.** Two production lines, each chosen with probability `1/2`. Given line 1, checks A and B each pass with probability `1/5`, independently. Given line 2, each passes with probability `4/5`, independently.

1. Marginal for A, by total probability: `P(A) = 1/2 × 1/5 + 1/2 × 4/5 = 1/10 + 4/10 = 5/10 = 1/2`. By the same sum `P(B) = 1/2`.
2. Inside line 1, independence gives `P(A∩B | line 1) = 1/5 × 1/5 = 1/25`.
3. Inside line 2: `P(A∩B | line 2) = 4/5 × 4/5 = 16/25`.
4. Joint, by total probability: `P(A∩B) = 1/2 × 1/25 + 1/2 × 16/25 = 1/50 + 16/50 = 17/50`.
5. Product of the marginals: `1/2 × 1/2 = 1/4`. In hundredths, `1/4 = 25/100` and `17/50 = 34/100`. Not equal: A and B are dependent once the lines are mixed.
6. `P(B|A) = P(A∩B)/P(A) = (17/50) ÷ (1/2) = 34/50 = 17/25 = 0.68`. Higher than `P(B) = 0.5`.

Why the rise? Follow the information through the line.

1. Posterior of line 2 after A passes, by Bayes: `P(line 2 | A) = (4/5 × 1/2)/(1/2) = 4/5`. A pass is evidence for the better line. Then `P(line 1 | A) = 1/5`.
2. Given the line, B does not depend on A. So `P(B|A) = P(B | line 2)P(line 2 | A) + P(B | line 1)P(line 1 | A) = 4/5 × 4/5 + 1/5 × 1/5 = 16/25 + 1/25 = 17/25`. (Total probability inside the model conditioned on A; the conditional independence is used to replace `P(B | line, A)` by `P(B | line)`.)
3. The same `17/25`.

Step 2 uses two facts that the definitions above give but do not state. Here they are, slowed down. Write C for one line, so `P(C) = 1/2 > 0`, and note `P(A∩C) > 0`. The comma in `P(B | line, A)` means "and": it is `P(B | line ∩ A)`, the probability of B among the outcomes where that line was chosen and A passed.

*Fact 1: conditional independence given C means that, once C is known, A tells nothing more about B.* To show: `P(B | A∩C) = P(B|C)`.

1. `P(B | A∩C) = P(A∩B∩C) / P(A∩C)`. (Definition of conditional probability, with `P(A∩C) > 0`.)
2. `P(A∩B∩C) = P(A∩B | C)P(C)`. (Product rule, with the event `A∩B` in front of the bar.)
3. `P(A∩C) = P(A|C)P(C)`. (Product rule.)
4. `P(B | A∩C) = P(A∩B | C)P(C) / (P(A|C)P(C)) = P(A∩B | C) / P(A|C)`. (Substitute steps 2 and 3; cancel the positive number `P(C)`.)
5. `= P(A|C)P(B|C) / P(A|C)`. (Conditional independence given C. This is the only place the hypothesis is used.)
6. `= P(B|C)`. (Cancel the positive number `P(A|C)`.)

With the numbers of line 2: `P(A∩B∩line 2) = 1/2 × 16/25 = 8/25` and `P(A∩line 2) = 1/2 × 4/5 = 2/5`, so `P(B | A∩line 2) = (8/25) ÷ (2/5) = 8/25 × 5/2 = 40/50 = 4/5 = P(B | line 2)`.

*Fact 2: conditioning the conditional model on a second event is conditioning on both events.* In the model `Q(E) = P(E|A)`, total probability over the partition {line 1, line 2} gives `Q(B) = Q(B | line 2)Q(line 2) + Q(B | line 1)Q(line 1)`. Each `Q(B | line)` is `Q(B ∩ line)/Q(line) = [P(B∩line∩A)/P(A)] ÷ [P(line∩A)/P(A)] = P(B∩line∩A)/P(line∩A) = P(B | line ∩ A)`: the two factors `1/P(A)` cancel. So `P(B|A) = P(B | line 2 ∩ A)P(line 2 | A) + P(B | line 1 ∩ A)P(line 1 | A)`. Fact 1 then replaces each `P(B | line ∩ A)` by `P(B | line)`, which is step 2.

The reverse effect, with the two bits. Before conditioning, A ("first bit is 1") and B ("second bit is 1") are independent: `1/4 = 1/2 × 1/2`. Condition on C, "the bits differ".

1. Restrict to `C = {01, 10}`, each with new weight `1/2`.
2. `P(A|C)`: of the two kept outcomes, `10` has first bit 1. `1/2`.
3. `P(B|C)`: `01` has second bit 1. `1/2`.
4. `P(A∩B|C)`: neither kept outcome is `11`. `0`.
5. `P(A|C)P(B|C) = 1/4 ≠ 0`. Given C, A and B are dependent; in fact each is the opposite of the other.

**In Python, line by line.** Plain Python. The first half builds the full model of the two lines: 8 outcomes of the form (line, A passes?, B passes?), each with its weight. The function `P` takes a yes-or-no test on an outcome and adds the weights of the outcomes that pass it.

<!-- run:052-10 -->
```python
from fractions import Fraction
from itertools import product

pass_rate = {"line 1": Fraction(1, 5), "line 2": Fraction(4, 5)}
weights = {}
for line in pass_rate:
    for a, b in product([True, False], repeat=2):
        p_a = pass_rate[line] if a else 1 - pass_rate[line]
        p_b = pass_rate[line] if b else 1 - pass_rate[line]
        weights[(line, a, b)] = Fraction(1, 2) * p_a * p_b
print("outcomes:", len(weights), " total weight:", sum(weights.values()))


def P(test):
    return sum((w for outcome, w in weights.items() if test(outcome)), Fraction(0))


for line in pass_rate:
    p_line = P(lambda o: o[0] == line)
    a = P(lambda o: o[0] == line and o[1]) / p_line
    b = P(lambda o: o[0] == line and o[2]) / p_line
    ab = P(lambda o: o[0] == line and o[1] and o[2]) / p_line
    print(f"given {line}: P(A) = {a}, P(B) = {b}, product = {a * b}, P(A and B) = {ab}, independent: {ab == a * b}")

a = P(lambda o: o[1])
b = P(lambda o: o[2])
ab = P(lambda o: o[1] and o[2])
print(f"lines mixed: P(A) = {a}, P(B) = {b}, product = {a * b}, P(A and B) = {ab}, independent: {ab == a * b}")
print("P(B | A) =", ab / a, " compared with P(B) =", b)
print("P(line 2 | A) =", P(lambda o: o[0] == "line 2" and o[1]) / a)

bits = ["00", "01", "10", "11"]
C = [w for w in bits if w[0] != w[1]]
a_given_c = Fraction(len([w for w in C if w[0] == "1"]), len(C))
b_given_c = Fraction(len([w for w in C if w[1] == "1"]), len(C))
ab_given_c = Fraction(len([w for w in C if w == "11"]), len(C))
print(f"two bits given 'they differ': P(A|C) = {a_given_c}, P(B|C) = {b_given_c}, product = {a_given_c * b_given_c}, P(A and B|C) = {ab_given_c}")
```
<!-- out:052-10 -->
```text
outcomes: 8  total weight: 1
given line 1: P(A) = 1/5, P(B) = 1/5, product = 1/25, P(A and B) = 1/25, independent: True
given line 2: P(A) = 4/5, P(B) = 4/5, product = 16/25, P(A and B) = 16/25, independent: True
lines mixed: P(A) = 1/2, P(B) = 1/2, product = 1/4, P(A and B) = 17/50, independent: False
P(B | A) = 17/25  compared with P(B) = 1/2
P(line 2 | A) = 4/5
two bits given 'they differ': P(A|C) = 1/2, P(B|C) = 1/2, product = 1/4, P(A and B|C) = 0
```

- `for a, b in product([True, False], repeat=2):` runs over the four combinations of pass and fail.
- `p_a = pass_rate[line] if a else 1 - pass_rate[line]` is the probability, within that line, of the recorded result of check A: the pass rate if it passed, its complement if it failed.
- `weights[(line, a, b)] = Fraction(1, 2) * p_a * p_b` is the chain rule: the line, then A given the line, then B given the line, with B's factor not depending on A. That last point is the conditional independence, built into the weights.
- The check line prints 8 outcomes with total weight 1.
- `P(test)` adds the weights of the outcomes for which `test(outcome)` is true. `o[0]` is the line, `o[1]` is whether A passed, `o[2]` whether B passed.
- The loop over lines divides by `p_line` to condition on the line, and prints the test inside each line: `1/25 = 1/25` and `16/25 = 16/25`, independent in both.
- The "lines mixed" line prints `P(A) = 1/2`, `P(B) = 1/2`, product `1/4`, `P(A and B) = 17/50`, `independent: False`.
- The next two lines print `P(B | A) = 17/25` and `P(line 2 | A) = 4/5`, the two numbers of the hand explanation.
- The last block is the two-bit example: `1/2`, `1/2`, product `1/4`, and a conditional joint probability of `0`.

**Picture.** Three unit squares of the kind used for independence: column widths are `P(B)` and `P(not B)`, and the hatched height in each column is the conditional probability of A in that column. The left square is the model given line 1: narrow B column, low hatching, level across both columns at `1/5`. The middle square is the model given line 2: wide B column, high hatching, level at `4/5`. The right square is the half-and-half mixture: the hatching is at `17/25` in the B column and `8/25` in the other. Those two heights come from the mixed model's numbers: in the B column, `P(A∩B)/P(B) = (17/50) ÷ (1/2) = 34/50 = 17/25`; in the other column, `P(A∩Bᶜ) = P(A) − P(A∩B) = 1/2 − 17/50 = 25/50 − 17/50 = 8/50 = 4/25` and `P(Bᶜ) = 1/2`, so the height is `(4/25) ÷ (1/2) = 8/25`. For these two lines, mixing gives a stepped picture: independence inside each group does not guarantee independence after mixing.

![Three unit squares. Left, given line one: hatched height one fifth in both columns. Middle, given line two: hatched height four fifths in both columns. Right, lines mixed: hatched height seventeen twenty-fifths in the B column and eight twenty-fifths in the other](../../figures/052_mixture.png)

**Common mistake.** Carrying an independence claim across a change of condition. Two forms. Pooling: "A and B are independent in each group, so they are independent overall". The output shows `17/50` against `1/4`. Selecting: "A and B are independent overall, so they are independent among the selected cases". The output shows `0` against `1/4`. How to notice: each independence statement has a condition, possibly the empty one; when the condition in the conclusion differs from the condition in the premise, the claim needs a new check. The repair: recompute the three numbers in the model you are making the claim about.

**Why a researcher cares.** Some sequence models, such as bigram models, simplify the full conditional distribution by imposing a conditional independence assumption. The full-prefix toy language above can already be computed without that simplification. A bigram model, in the words of [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md), "predicts the next token from the current token alone; it ignores everything earlier". In this lesson's language: it assumes the next token is conditionally independent of all earlier tokens given the current one, and replaces the chain-rule factor `P(y_t | y_1, …, y_{t−1})` by `P(y_t | y_{t−1})`. That is a modelling assumption, unlike the chain rule itself, and it is false for real text. A Transformer makes no such assumption inside its context window. The two effects of this section also govern how experimental results are read. Mixing groups can create association: if two measures both tend to be higher on an easy dataset than on a hard one, pooling can make them related even when they are independent within each dataset. Selecting runs with a filter that depends on two quantities can also create an association; test independence again within the selected group. It need not create one: for two independent fair dice, keep only pairs where both faces exceed 3. The nine retained pairs are equally likely. The probability of each die being 6 is `3/9 = 1/3`, and the probability of both being 6 is `1/9 = (1/3)(1/3)`, so those events remain independent. Neither association says what would happen if you intervened on one quantity; that question needs a causal model, which conditional probability does not supply.

## Mental model

Conditioning keeps a subset and rescales its total weight to one. Bayes describes the same retained weights from the opposite bookkeeping direction. Independence means a particular rescaling leaves another event's probability unchanged. The picture does not justify the original weights, identify a causal mechanism, or guarantee the same relation under a different selection rule.

## Speaking the language

Read P(D|F) as “probability of a defect given a flag,” meaning the defect fraction within the flagged population. Read P(F|D) using the opposite retained group. Say “positive-probability condition,” “partition-weighted total,” “pairwise independent,” and “independent within each group.” Avoid describing all of these different quantities as one unspecified accuracy.

## Translation practice

“Among flagged items, what fraction are defective?” becomes the flagged-defect count divided by the total flag count. Predict the exact fractions before executing the synthetic table calculation.

```python
from fractions import Fraction as F

totals = {"defective": 20, "sound": 1980}
flags = {"defective": 18, "sound": 99}
population = sum(totals.values())
flagged = sum(flags.values())
prior = F(totals["defective"], population)
detection = F(flags["defective"], totals["defective"])
false_flag = F(flags["sound"], totals["sound"])
posterior = F(flags["defective"], flagged)
bayes = detection * prior / (detection * prior + false_flag * (1 - prior))
print("P(flag)", F(flagged, population))
print("P(defect | flag)", posterior)
print("P(flag | defect)", detection)
print("P(defect | no flag)", F(2, population - flagged))
print("Bayes agrees", bayes == posterior)
```

Expected output:

```text
P(flag) 117/2000
P(defect | flag) 2/13
P(flag | defect) 9/10
P(defect | no flag) 2/1883
Bayes agrees True
```

Dictionary values are counts; `Fraction` turns their ratios into exact rational probabilities. The equality compares two calculations under one model. Explain aloud why the denominators differ and what would fail if the flag count were zero. Repair “a 90-percent defect flag rate makes 90 percent of flags defects”: the condition has been reversed without using the base rate.

## Exercises

1. In a uniform six-face model, find P(even | face at most four) and P(face at most four | even).
2. If P(B)=0, why is P(A|B) not defined by the ratio? Must B be empty?
3. In the three-red, two-blue drawing model, find the probability of red then blue without replacement.
4. Use total probability to recover the second-draw red probability from the two first-draw colors.
5. In the inspection table, find P(sound | flag). Which retained population gives its denominator?
6. Keeping conditional flag rates 9/10 and 1/20, replace the defect base rate by 1/2 and compute P(defect | flag).
7. If independent A,B have probabilities 2/5 and 3/4, find P(A∩B), P(A∩Bᶜ), and P(A∪B).
8. Can disjoint events with probabilities 1/3 and 1/4 be independent? Justify without dividing by an event probability.
9. Verify the two-bit example's pairwise intersections and explain the failure of mutual independence.
10. In that example, compute P(A∩B|C) and compare it with P(A|C)P(B|C).
11. For the two-line mixture, calculate the marginal probability of A and the joint probability of both checks passing. Explain the failure of unconditional independence.
12. A report says “after conditioning on B, A became more likely; therefore B causes A.” What mathematical statement was observed, and what additional conclusion is unsupported?

## Worked solutions

1. Given at most four, the retained faces are 1,2,3,4 and two are even, giving 1/2. Given even, the retained faces are 2,4,6 and two are at most four, giving 2/3. The conditions select different denominators.
2. The numerator is also zero by monotonicity, producing an undefined 0/0 ratio. A nonempty event can consist of zero-weight outcomes, so zero probability does not logically imply emptiness.
3. The first red probability is 3/5. After it, two of the four remaining tokens are blue, so the joint probability is (3/5)(2/4)=3/10.
4. The weighted sum is (2/4)(3/5)+(3/4)(2/5)=3/5. The conditional fractions have different remaining-token compositions.
5. There are 99 sound flags among 117 total flags, giving 99/117=11/13. The denominator counts flagged items, not all sound items.
6. Bayes gives `(9/10)(1/2)/[(9/10)(1/2)+(1/20)(1/2)]=18/19`. This answer explicitly assumes the conditional flag rates remain fixed in the changed population.
7. Independence gives 3/10 for the intersection and (2/5)(1/4)=1/10 for A∩Bᶜ. The union is 2/5+3/4−3/10=17/20.
8. No. Their intersection has probability zero, but the product of their probabilities is 1/12. The factorization required for independence fails.
9. A∩B={11}, A∩C={10}, and B∩C={01}, each with probability 1/4=(1/2)². The triple intersection is empty, while mutual independence would require 1/8.
10. The conditional joint probability is zero. Each conditional marginal is 1/2, giving product 1/4. Thus conditioning on differing bits destroys the original A,B independence.
11. The marginal is (1/2)(1/5)+(1/2)(4/5)=1/2. The joint is (1/2)(1/25)+(1/2)(16/25)=17/50, greater than 1/4. Conditional independence within both lines does not imply independence in their mixture.
12. The observed/model statement is P(A|B)>P(A), with P(B)>0. It describes association after selection. It does not establish the effect of intervening to make B occur; that causal interpretation needs additional assumptions and evidence.

## Checkpoint

Derive Bayes from the conditional definition and a partition, then interpret every denominator in the inspection example. Produce a pairwise-but-not-mutually-independent collection and a selection that destroys independence. State which conditioning events have positive probability and distinguish the model's associations from causal conclusions.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a conditional probability, a "given", an "among" or an independence claim appears in a paper, a log or your own code.

1. **Who was kept?** Name the event after the bar in words: "among the flagged items", "given the context `la di`". Is its probability positive?
2. **Of those kept, who is counted?** Name the event before the bar.
3. **Which direction do I have, and which do I want?** `P(observation | case)` or `P(case | observation)`? If they differ, where is the base rate?
4. **Can I build a count table?** Invent a convenient population, fill the cells, and read the row or the column.
5. **Is a product being taken?** Then is each factor conditioned on everything before it? If a factor has no condition, what independence assumption justified removing it?
6. **Is an average over cases being taken?** Then what are the weights, and do they match the population I care about?
7. **Is independence claimed?** Under which condition? Was the intersection computed separately and compared with the product? For three or more events: pairwise or mutual?
8. **Is a conditional frequency reported?** Then N is the size of the retained group. How large is `√(p(1 − p)/N)` with that N?
9. **Is anyone reading a conditional probability as a cause?** Conditioning selects; it does not intervene.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **A conditional table built by restricting and renormalising.** [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), lines 176 to 179: for each current character, the row of counts is divided by `row_total`. Line 180 prints `P(next | 'l')`.
- **Generation as repeated conditional draws.** The same file, line 193: `out += random.choices(chars, weights=[row[b] for b in chars])[0]`, with `row = probs[out[-1]]` on line 192. The row is chosen by the last character produced.
- **The same loop with a network in place of the table.** [code/03_train_tiny_gpt.py](../../../code/03_train_tiny_gpt.py), line 85: `nxt = torch.multinomial(logits.softmax(-1), 1)`.
- **Truncate, then renormalise.** [code/10_information_theory.py](../../../code/10_information_theory.py), line 514: `topk / topk.sum()`. Top-k sampling conditions the next-token distribution on the event "one of the k most probable tokens".
- **The chain rule for a sequence.** [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md) and [Chapter 5, section 5.4](../../../tutorial/05_sequences_before_transformers.md), which multiplies `0.5 × 0.4 × 0.8` for `the cat <eos>`.
- **Reading `P(next = o | current = l) = 1/3`.** [Neural Networks Foundations 4A, section 4A.1](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md): "The bar means 'given that'."
- **Greedy choice against the most probable sequence.** Chapter 16, section 16.9, "Greedy is not 'the most likely sequence'": a two-step example in which `P(A) = 0.6 > P(B) = 0.4`, yet the most probable sequence starts with B because `0.4 × 0.9 = 0.36 > 0.6 × 0.5 = 0.30`. That is the product rule deciding between paths of a tree.

### A small investigation

**Question.** With the inspection rule's two rates held fixed (`P(F|D) = 9/10`, `P(F|Dᶜ) = 1/20`), at which base rate does a flagged item become as likely to be defective as sound?

**Prediction, written before running.** Call the base rate b. The posterior is `1/2` when the two joint weights are equal: `9/10 × b = 1/20 × (1 − b)`. Multiply both sides by 20: `18b = 1 − b`. Add b to both sides: `19b = 1`. So `b = 1/19`. Below `1/19` the posterior should be below one half, and above it, above. In a count table at that base rate the flagged defective items and the flagged sound items should be equal in number. As a control: if the false-alarm rate is 0, no sound item is ever flagged, so the posterior should be exactly 1 at every positive base rate.

**Method.** Evaluate the posterior with exact fractions at base rates `1/n` for several n around 19. Build the count table for a population of 3,800 at base rate `1/19`. Evaluate the control. Then simulate 100,000 items at base rate `1/19` with a fixed seed and measure the share of flagged items that are defective.

**Criterion, decided before running.** The exact checks are (a) the posterior is exactly `1/2` at `1/19`, below it for every listed n above 19 and above it for every listed n below 19; (b) the two flagged counts in the table are equal; (c) every control value is exactly 1. A failure of these checks calls for reviewing the algebra and code. Separately, the simulation passes the chosen acceptance check if (d) its share differs from `0.5` by less than two yardsticks, with N equal to the number of flagged items. Failure of (d) triggers an implementation check and further independent runs; sampling variation can fail this check under the stated model, so it does not refute the exact Bayes calculation.

<!-- run:052-12 -->
```python
import math
import random
from fractions import Fraction

hit = Fraction(9, 10)
false_alarm = Fraction(1, 20)


def posterior(base, false_rate=false_alarm):
    return hit * base / (hit * base + false_rate * (1 - base))


print("base rate 1/n, posterior P(D | F):")
crossing = None
for n in [100, 50, 30, 25, 20, 19, 18, 15, 10]:
    value = posterior(Fraction(1, n))
    side = "below 1/2" if value < Fraction(1, 2) else ("equal to 1/2" if value == Fraction(1, 2) else "above 1/2")
    print(f"  1/{n:<3} -> {str(value):>7} = {float(value):.4f}  {side}")
    if value == Fraction(1, 2):
        crossing = n
print("posterior is exactly 1/2 at base rate 1/" + str(crossing))

population = 3800
defective = population // 19
sound = population - defective
print("count table at that base rate:", defective, "defective ->", defective * 9 // 10, "flagged;", sound, "sound ->", sound // 20, "flagged")

print("control, false-alarm rate 0:", [str(posterior(Fraction(1, n), Fraction(0))) for n in (1000, 100, 19, 2)])

rng = random.Random(19)
flagged = 0
flagged_defective = 0
for item in range(100000):
    is_defective = rng.random() < 1 / 19
    is_flagged = rng.random() < (9 / 10 if is_defective else 1 / 20)
    flagged = flagged + is_flagged
    flagged_defective = flagged_defective + (is_defective and is_flagged)
frequency = flagged_defective / flagged
yardstick = math.sqrt(0.5 * 0.5 / flagged)
print(f"simulation at base rate 1/19: {flagged} flagged, {flagged_defective} of them defective, frequency {frequency:.4f}, error {frequency - 0.5:+.4f}, yardstick {yardstick:.4f}")
```
<!-- out:052-12 -->
```text
base rate 1/n, posterior P(D | F):
  1/100 ->    2/13 = 0.1538  below 1/2
  1/50  ->   18/67 = 0.2687  below 1/2
  1/30  ->   18/47 = 0.3830  below 1/2
  1/25  ->     3/7 = 0.4286  below 1/2
  1/20  ->   18/37 = 0.4865  below 1/2
  1/19  ->     1/2 = 0.5000  equal to 1/2
  1/18  ->   18/35 = 0.5143  above 1/2
  1/15  ->    9/16 = 0.5625  above 1/2
  1/10  ->     2/3 = 0.6667  above 1/2
posterior is exactly 1/2 at base rate 1/19
count table at that base rate: 200 defective -> 180 flagged; 3600 sound -> 180 flagged
control, false-alarm rate 0: ['1', '1', '1', '1']
simulation at base rate 1/19: 9522 flagged, 4713 of them defective, frequency 0.4950, error -0.0050, yardstick 0.0051
```

**Result.** All four parts hold. (a) The posterior is `18/37` at `1/20`, exactly `1/2` at `1/19`, and `18/35` at `1/18`; the listed values rise steadily through one half. (b) At a population of 3,800 there are 200 defective items, of which 180 are flagged, and 3,600 sound items, of which 180 are flagged. (c) The control prints `1` four times. (d) The simulation flagged 9,522 items, 4,713 of them defective: a share of `0.4950`, an error of `−0.0050` against a yardstick of `0.0051`, which is about one yardstick.

**What would have changed my mind.** A crossing at a different base rate would have meant an algebra error or a wrong formula. A control value below 1 would have meant the code was not computing Bayes' rule. A simulated share beyond the chosen cutoff would trigger an implementation check and further independent runs. Even a miss of five yardsticks would not by itself prove that the simulation and formula describe different models. Changing only the seed in snippet 052-12 from 19 to 84 gives 9,522 flags and 4,642 defective flags, about `−2.44` yardsticks from one half, with the same model: the two-yardstick check can fail through sampling variation. What this investigation does not show: that the two rates stay fixed when the base rate changes in a real process. That is an assumption of the model, stated in the lesson's original text, and nothing computed here tests it.

### Say it in one minute

"A conditional probability, P of A given B, is what I get when I keep only the outcomes in B and rescale their weights to add to one: it is the weight of A and B together divided by the weight of B, and it needs B to have positive probability. Multiplying back gives the product rule, and repeating it gives the chain rule: the probability of several things together is the first one's probability, times the second given the first, times the third given the first two. That is exactly how a language model scores a sentence, one conditional factor per token, with no independence assumed. If I split the world into cases, the total probability of an event is the sum over cases of its probability in the case times the probability of the case. Bayes' rule puts those together to reverse a condition: the posterior of a case is its joint weight divided by the total over all cases. The base rate matters: a rule that flags ninety percent of defects and five percent of sound items gives only two in thirteen when defects are one in a hundred. Two events are independent when the probability of both equals the product of their probabilities, which is not the same as being disjoint. Three events can be independent in pairs and not together. And independence depends on the condition: it can hold inside each group and fail when groups are mixed, or hold overall and fail after selecting. None of this says anything about cause."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Two dice, uniform over the 36 ordered pairs. Let A be "the sum is at least 9" and B be "the first die shows 5". Find `P(A|B)` and `P(B|A)`. Are A and B independent?

**Worked solution.**

1. B: the pairs `(5,1), (5,2), (5,3), (5,4), (5,5), (5,6)`. `|B| = 6`.
2. Among those, the sum is at least 9 when the second die is at least 4: `(5,4), (5,5), (5,6)`. `|A∩B| = 3`.
3. `P(A|B) = 3/6 = 1/2`. (Restrict to B's 6 pairs; count those in A.)
4. A: the numbers of pairs with sums 9, 10, 11, 12 are 4, 3, 2, 1 (lesson 051). `|A| = 4 + 3 + 2 + 1 = 10`.
5. `P(B|A) = 3/10`. (Restrict to A's 10 pairs; 3 of them have a first die of 5.)
6. Independence test: `P(A) = 10/36 = 5/18`, `P(B) = 6/36 = 1/6`, product `5/108`. `P(A∩B) = 3/36 = 1/12 = 9/108`. `9/108 ≠ 5/108`. Not independent.

Check with the formula: `P(A|B) = P(A∩B)/P(B) = (3/36) ÷ (6/36) = 1/2`. Check the sense of the dependence: `P(A|B) = 1/2` is larger than `P(A) = 5/18 ≈ 0.28`. A first die of 5 makes a high sum more likely, as it should.

### Problem 2 (by hand, Bayes from a count table)

A mail filter is described by two rates: it flags `9/10` of unwanted messages and `1/20` of wanted messages. In a batch of 1,000 messages, 200 are unwanted. Build the count table. Among flagged messages, what share are unwanted? Among messages that were not flagged, what share are unwanted? Then obtain the first answer from Bayes' formula.

**Worked solution.**

1. Unwanted: 200. Wanted: `1000 − 200 = 800`.
2. Unwanted and flagged: `9/10 × 200 = 180`. Unwanted and not flagged: `200 − 180 = 20`.
3. Wanted and flagged: `1/20 × 800 = 40`. Wanted and not flagged: `800 − 40 = 760`.
4. Column totals: flagged `180 + 40 = 220`; not flagged `20 + 760 = 780`. Check: `220 + 780 = 1000`.

| | Flagged | Not flagged | Total |
| --- | ---: | ---: | ---: |
| Unwanted | 180 | 20 | 200 |
| Wanted | 40 | 760 | 800 |
| Total | 220 | 780 | 1,000 |

5. `P(unwanted | flagged) = 180/220 = 9/11 ≈ 0.818`. (Read down the flagged column; divide both numbers by 20.)
6. `P(unwanted | not flagged) = 20/780 = 1/39 ≈ 0.026`. (Read down the other column; divide both by 20.)
7. By the formula, with base rate `200/1000 = 1/5`: numerator `9/10 × 1/5 = 9/50`; other piece `1/20 × 4/5 = 4/100 = 2/50`; evidence `9/50 + 2/50 = 11/50`; posterior `(9/50) ÷ (11/50) = 9/11`.

The rates are the same as the lesson's inspection rule. At a base rate of `1/5` the posterior is `9/11`; at `1/100` it was `2/13`. The rule did not change; the population did.

### Problem 3 (find and repair the error)

A deck has 52 cards, of which 4 are aces. Two cards are drawn without replacement, each remaining card equally likely at each draw. A solution reads: "The probability of an ace is 4/52 on each draw, so the probability of two aces is 4/52 × 4/52 = 1/169." Find what is wrong and give the correct value.

**Worked solution.**

1. The product rule is `P(A₁∩A₂) = P(A₁)P(A₂|A₁)`. The second factor must be conditioned on the first draw being an ace.
2. The solution used `P(A₂) = 4/52` in place of `P(A₂|A₁)`. The statement "the probability of an ace is 4/52 on each draw" is true of the marginal probabilities (by the same argument that gave `P(R₂) = P(R₁)` for the tokens). It is the wrong factor for the product.
3. After an ace is removed, 3 aces remain among 51 cards: `P(A₂|A₁) = 3/51 = 1/17`.
4. `P(A₁∩A₂) = 4/52 × 3/51 = 1/13 × 1/17 = 1/221`.
5. Check by counting ordered pairs: `4 × 3 = 12` ordered pairs of two different aces among `52 × 51 = 2652` ordered pairs of different cards. `12/2652 = 1/221`.

The wrong value `1/169` is the correct answer to a different experiment: drawing with replacement, where the first card is put back and the two draws are independent. The repair is one word in the problem statement, "without", carried into the second factor. `1/221 ≈ 0.0045` is smaller than `1/169 ≈ 0.0059`, as expected: taking one ace out makes a second ace less likely.

### Problem 4 (explain aloud)

Without writing, explain to a colleague why the probability a language model assigns to a sentence is a product of one factor per token, and whether that product assumes anything. Speak for about forty seconds. Then compare with the model answer.

**Model answer.** "A sentence is several things being true at once: the first token is this, and the second token is that, and so on. The probability of several events together can always be built in stages: the probability of the first, times the probability of the second given the first, times the probability of the third given the first two. Each stage keeps the survivors of the previous one and asks what share of them continue. In counts you can see it cancel: fourteen of twenty-four sentences start with la, ten of those fourteen continue with di, eight of those ten end with da, and the product is eight over twenty-four. So the product is an identity, the chain rule. It assumes nothing about the language and in particular it does not assume the tokens are independent; the conditions are what make it exact. The assumptions come in when a model simplifies a factor, for instance a bigram model conditions only on the previous token. A language model is a way of producing each factor, the probability of the next token given the context, and the sentence probability is those factors multiplied."

Check your spoken answer against five points: it said "given" for every factor after the first; it said the rule is exact; it said independence is not assumed; it gave a reason (survivors, or cancelling counts); it said where assumptions do enter.

### Problem 5 (coding)

Write a function `bayes_posterior(prior, likelihood)` that takes two dictionaries over the same cells, `P(cell)` and `P(observation | cell)`, and returns the posterior for every cell together with the probability of the observation. It must refuse a prior that is not a probability model, a likelihood outside the range 0 to 1, and an observation of probability zero. Use it on three machines that produce `1/2`, `3/10` and `1/5` of a factory's output with defect rates `1/100`, `1/50` and `1/20`: a defective item is found; which machine made it?

**Worked solution.** By hand first. Joint weights: `1/100 × 1/2 = 1/200 = 5/1000`; `1/50 × 3/10 = 3/500 = 6/1000`; `1/20 × 1/5 = 1/100 = 10/1000`. Evidence: `5/1000 + 6/1000 + 10/1000 = 21/1000`. Posteriors: `5/21`, `6/21 = 2/7`, `10/21`. Check: `5/21 + 6/21 + 10/21 = 1`.

<!-- run:052-13 -->
```python
from fractions import Fraction


def bayes_posterior(prior, likelihood):
    """Posterior over the cells of a partition, given P(cell) and P(observation | cell)."""
    if set(prior) != set(likelihood):
        raise ValueError("prior and likelihood must name the same cells")
    if any(p < 0 for p in prior.values()) or sum(prior.values()) != 1:
        raise ValueError(f"the prior is not a probability model (total {sum(prior.values())})")
    if any(not 0 <= value <= 1 for value in likelihood.values()):
        raise ValueError("each likelihood must be between 0 and 1")
    joint = {cell: likelihood[cell] * prior[cell] for cell in prior if prior[cell] > 0}
    evidence = sum(joint.values())
    if evidence == 0:
        raise ValueError("the observation has probability 0, so the posterior is undefined")
    result = {cell: joint.get(cell, Fraction(0)) / evidence for cell in prior}
    return result, evidence


prior = {"machine 1": Fraction(1, 2), "machine 2": Fraction(3, 10), "machine 3": Fraction(1, 5)}
defect_rate = {"machine 1": Fraction(1, 100), "machine 2": Fraction(1, 50), "machine 3": Fraction(1, 20)}
post, evidence = bayes_posterior(prior, defect_rate)
print("P(defect) =", evidence)
for cell in prior:
    print(f"  {cell}: prior {str(prior[cell]):>4}  likelihood {str(defect_rate[cell]):>5}  joint {str(defect_rate[cell] * prior[cell]):>5}  posterior {post[cell]}")
print("likelihoods sum to", sum(defect_rate.values()), " posteriors sum to", sum(post.values()))

tests = {
    "prior sums to 9/10": ({"x": Fraction(1, 2), "y": Fraction(2, 5)}, {"x": Fraction(1, 2), "y": Fraction(1, 2)}),
    "observation impossible": ({"x": Fraction(1, 2), "y": Fraction(1, 2)}, {"x": Fraction(0), "y": Fraction(0)}),
    "a likelihood of 3/2": ({"x": Fraction(1, 2), "y": Fraction(1, 2)}, {"x": Fraction(3, 2), "y": Fraction(1, 2)}),
}
for name, (bad_prior, bad_likelihood) in tests.items():
    try:
        bayes_posterior(bad_prior, bad_likelihood)
    except ValueError as error:
        print(f"{name} -> {type(error).__name__}: {error}")
```
<!-- out:052-13 -->
```text
P(defect) = 21/1000
  machine 1: prior  1/2  likelihood 1/100  joint 1/200  posterior 5/21
  machine 2: prior 3/10  likelihood  1/50  joint 3/500  posterior 2/7
  machine 3: prior  1/5  likelihood  1/20  joint 1/100  posterior 10/21
likelihoods sum to 2/25  posteriors sum to 1
prior sums to 9/10 -> ValueError: the prior is not a probability model (total 9/10)
observation impossible -> ValueError: the observation has probability 0, so the posterior is undefined
a likelihood of 3/2 -> ValueError: each likelihood must be between 0 and 1
```

- The first three `if` statements validate the inputs and raise `ValueError` with a message that names the problem. `not 0 <= value <= 1` is true when the value lies outside the range.
- `joint = {cell: likelihood[cell] * prior[cell] for cell in prior if prior[cell] > 0}` computes the numerators, leaving out cells of prior zero: their conditional probabilities are not used in the result. The function still demands one for them: the checks above run first, so every cell of `prior`, including a cell of prior zero, must appear in `likelihood` with a number between 0 and 1. Leaving such a cell out raises the `ValueError` about naming the same cells, and giving it `None` raises a `TypeError` from the comparison `0 <= value`. Any number between 0 and 1 passes the check and does not change the result.
- `evidence = sum(joint.values())` is the total probability of the observation. If it is 0, conditioning on the observation is undefined, and the function refuses.
- `result = {cell: joint.get(cell, Fraction(0)) / evidence for cell in prior}` renormalises. A cell that was left out gets posterior 0.
- The output reproduces the hand values. Machine 3 makes only one fifth of the output and is the most probable source of a defective item, `10/21`, because its defect rate is five times machine 1's.
- The line with the two sums shows `2/25` for the likelihoods and `1` for the posteriors. Likelihoods are not a probability model over the cells.
- The three bad inputs produce the three refusals.

### Problem 6 (connects to machine learning)

Build the bigram table `P(next character | current character)` from the text `hello hell`. Under the bigram model, find the probability of the continuation of `h` into each of the prefixes `hell`, `hello`, `helo` and `hole`, showing each factor. Each string prescribes how many characters to score; no stopping event is included. For each prefix with positive probability, compute `−ln` of the probability and compare it with the sum of `−ln` of the factors. Finally, count the rows a full conditional table needs for a vocabulary of V tokens and a context of n tokens, for three sizes.

**Worked solution.** By hand first. The nine pairs of neighbouring characters in the text are h→e, e→l, l→l, l→o, o→space, space→h, h→e, e→l, l→l. Restrict to each current character and renormalise: after `h` always `e` (2 of 2); after `e` always `l` (2 of 2); after `l`, `l` twice and `o` once (`2/3`, `1/3`); after `o` always a space; after a space always `h`. For `hello`: `P(e|h) × P(l|e) × P(l|l) × P(o|l) = 1 × 1 × 2/3 × 1/3 = 2/9`. The **natural logarithm** `ln` ([lesson 014](../02_algebra/014_exponentials_and_logarithms.md)) turns a product into a sum: `ln(xy) = ln x + ln y`. So `−ln(2/9) = −ln(1) − ln(1) − ln(2/3) − ln(1/3) = 0 + 0 + ln(3/2) + ln 3`.

<!-- run:052-14 -->
```python
import math
from fractions import Fraction

text = "hello hell"
chars = sorted(set(text))
counts = {a: {b: 0 for b in chars} for a in chars}
for i in range(len(text) - 1):
    counts[text[i]][text[i + 1]] += 1

table = {}
for a in chars:
    row_total = sum(counts[a].values())
    table[a] = {b: Fraction(counts[a][b], row_total) for b in chars}
print("P(next | current), one row per current character:")
print("         " + "  ".join(f"{b!r:>5}" for b in chars))
for a in chars:
    print(f"  {a!r:>5}  " + "  ".join(f"{str(table[a][b]):>5}" for b in chars) + f"   row sum {sum(table[a].values())}")


def continuation(word):
    """P(rest of the word | its first character) under the bigram table, with each factor shown."""
    probability = Fraction(1)
    for previous, current in zip(word, word[1:]):
        factor = table[previous][current]
        probability = probability * factor
        print(f"    P({current!r} | {previous!r}) = {factor}, running product {probability}")
    return probability


for word in ["hell", "hello", "helo", "hole"]:
    print(f"  {word}:")
    p = continuation(word)
    if p > 0:
        logs = [-math.log(table[a][b]) for a, b in zip(word, word[1:])]
        print(f"    probability {p}, -ln(probability) = {-math.log(p):.4f}, sum of -ln(factor) = {sum(logs):.4f}")
    else:
        print(f"    probability {p}: at least one factor is 0, so the product is 0")

for vocabulary_size, context in [(3, 2), (5, 1), (50000, 2)]:
    print(f"rows in a full table: {vocabulary_size} tokens, context of {context} -> {vocabulary_size ** context} rows of {vocabulary_size} entries")
```
<!-- out:052-14 -->
```text
P(next | current), one row per current character:
           ' '    'e'    'h'    'l'    'o'
    ' '      0      0      1      0      0   row sum 1
    'e'      0      0      0      1      0   row sum 1
    'h'      0      1      0      0      0   row sum 1
    'l'      0      0      0    2/3    1/3   row sum 1
    'o'      1      0      0      0      0   row sum 1
  hell:
    P('e' | 'h') = 1, running product 1
    P('l' | 'e') = 1, running product 1
    P('l' | 'l') = 2/3, running product 2/3
    probability 2/3, -ln(probability) = 0.4055, sum of -ln(factor) = 0.4055
  hello:
    P('e' | 'h') = 1, running product 1
    P('l' | 'e') = 1, running product 1
    P('l' | 'l') = 2/3, running product 2/3
    P('o' | 'l') = 1/3, running product 2/9
    probability 2/9, -ln(probability) = 1.5041, sum of -ln(factor) = 1.5041
  helo:
    P('e' | 'h') = 1, running product 1
    P('l' | 'e') = 1, running product 1
    P('o' | 'l') = 1/3, running product 1/3
    probability 1/3, -ln(probability) = 1.0986, sum of -ln(factor) = 1.0986
  hole:
    P('o' | 'h') = 0, running product 0
    P('l' | 'o') = 0, running product 0
    P('e' | 'l') = 0, running product 0
    probability 0: at least one factor is 0, so the product is 0
rows in a full table: 3 tokens, context of 2 -> 9 rows of 3 entries
rows in a full table: 5 tokens, context of 1 -> 5 rows of 5 entries
rows in a full table: 50000 tokens, context of 2 -> 2500000000 rows of 50000 entries
```

- `counts = {a: {b: 0 for b in chars} for a in chars}` makes a table of zeros with one row per current character and one column per next character.
- The loop over `i` adds 1 to the cell for each neighbouring pair.
- `table[a] = {b: Fraction(counts[a][b], row_total) for b in chars}` divides each row by its total: restrict to the current character, then renormalise. The printed table shows every row adding to 1. `{b!r:>5}` prints the character with its quotation marks, right-aligned, so that the space is visible as `' '`.
- `continuation(word)` multiplies one stored transition factor per neighbouring pair. `zip(word, word[1:])` pairs each character with the next one. Although the variable is called `word`, the calculation scores only a prefix of the specified length.
- Given a starting `h`, the prefix `hell` has probability `2/3`; `hello` has `2/9`; `helo` has `1/3`; `hole` has 0, because `P(o|h) = 0`. These are not disjoint completed-word events: every sequence starting with `hello` also starts with `hell`. Their probabilities sum to `2/3 + 2/9 + 1/3 + 0 = 11/9`, which is allowed for overlapping events. A completed-word probability would also need an explicit stopping rule or an end token.
- For `hole`, the first factor makes the prefix `ho` have probability zero. Later full-prefix conditionals such as `P(l|ho)` are undefined by the ratio definition. The code instead looks up the stored bigram rows for `o` and `l`; these rows were learned from positive counts of outgoing pairs in the corpus, so they remain defined. Multiplying their entries keeps the running product zero. This does not assign a conditional probability to the impossible full prefix, and it does not contradict the earlier instruction to stop when a full-prefix table row is undefined.
- For the prefixes with positive probability, `-math.log(p)` and the sum of `-math.log(factor)` print the same value: `0.4055`, `1.5041`, `1.0986`. `math.log` with one argument is the natural logarithm.
- The last loop prints `V ** n` rows: 9 for the toy language, 5 for this bigram table, and 2,500,000,000 for 50,000 tokens with a context of two.

Four things to take from the output. First, the factor for a pair uses only the previous character: the bigram model has replaced `P(next | everything so far)` by `P(next | previous)`, a conditional independence assumption. The chain rule is exact; this replacement is the modelling step. Second, `ln(3/2) ≈ 0.4055` and `ln 3 ≈ 1.0986` (four decimal places) are the per-pair costs used in [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md). The negative log probability of a continuation is the sum of its per-token costs. That section's training loss averages the costs over the predicted tokens: [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), line 187, divides `total` by `len(text) - 1`. In `hello hell`, six of the nine pairs cost zero, two cost `ln(3/2)` and one costs `ln 3`. The total is `2 ln(3/2) + ln 3 ≈ 1.909542505`; dividing the unrounded total by 9 gives `≈ 0.212171389` per predicted character (both shown to nine decimal places), printed there as `0.2122`. Third, a single zero factor makes the whole product zero, and `−ln 0` is not a finite number; this is why a model must not assign probability zero to anything that can occur. Fourth, the `hello` score `2/9` is conditional on starting with `h` and describes a prefix of five characters, with no probability of stopping. Always name the condition, the scored length and any stopping event.

### Problem 7 (hard: a condition produced by a rule)

A prize is behind one of three doors, each with probability `1/3`. A player picks door 1. A host who knows where the prize is then opens one of the other two doors, always one without the prize; if both of the other doors are empty, the host opens door 2 or door 3 with probability `1/2` each. The host opens door 3. What is the probability that the prize is behind door 2?

**Worked solution.** The tempting answer is `1/2`: "two doors remain, so they are equally likely". The count of remaining possibilities is not their weights (lesson 051). Define the outcomes fully and use the chain rule.

1. An outcome is a pair (door with the prize, door the host opens).
2. Prize behind 1 (probability `1/3`): the host may open 2 or 3, each with probability `1/2`. Outcomes `(1,2)` and `(1,3)`, each with weight `1/3 × 1/2 = 1/6`. (Product rule.)
3. Prize behind 2 (probability `1/3`): the host cannot open door 1 (the player's) or door 2 (the prize), so opens 3 with probability 1. Outcome `(2,3)`, weight `1/3 × 1 = 1/3`.
4. Prize behind 3 (probability `1/3`): the host must open 2. Outcome `(3,2)`, weight `1/3`.
5. Check: `1/6 + 1/6 + 1/3 + 1/3 = 1`.
6. Condition on "the host opens 3": keep `(1,3)` with weight `1/6` and `(2,3)` with weight `1/3`. Kept total: `1/6 + 2/6 = 3/6 = 1/2`.
7. Renormalise: `(1/6) ÷ (1/2) = 1/3` and `(1/3) ÷ (1/2) = 2/3`.
8. `P(prize behind 2 | host opens 3) = 2/3`, and `P(prize behind 1 | host opens 3) = 1/3`.

In Bayes' terms: the priors of the three cases are equal, and the likelihoods of the observation "host opens 3" are `1/2`, `1` and `0`. The observation is twice as probable when the prize is behind door 2 as when it is behind door 1, so the posterior is twice as large.

The snippet below uses the names from the usual telling of this puzzle, in which the prize is a car, each empty door hides a goat, and after the host opens a door the player may switch to the other closed door. So `car` is the door with the prize, `goats_host_may_open` lists the empty doors the host is allowed to open, and "switching won" means the prize was behind door 2, the door the player would switch to after the host opens door 3.

<!-- run:052-15 -->
```python
import math
import random
from fractions import Fraction

weights = {}
for car in (1, 2, 3):
    goats_host_may_open = [door for door in (2, 3) if door != car]
    for opened in goats_host_may_open:
        weights[(car, opened)] = Fraction(1, 3) * Fraction(1, len(goats_host_may_open))
for outcome in sorted(weights):
    print(f"car behind {outcome[0]}, host opens {outcome[1]}: weight {weights[outcome]}")
print("total weight:", sum(weights.values()))


def P(test):
    return sum((w for outcome, w in weights.items() if test(outcome)), Fraction(0))


opened_3 = P(lambda o: o[1] == 3)
print("P(host opens 3) =", opened_3)
print("P(car behind 1 | host opens 3) =", P(lambda o: o[1] == 3 and o[0] == 1) / opened_3)
print("P(car behind 2 | host opens 3) =", P(lambda o: o[1] == 3 and o[0] == 2) / opened_3)

rng = random.Random(3)
kept = 0
switch_wins = 0
for game in range(30000):
    car = rng.randint(1, 3)
    opened = rng.choice([door for door in (2, 3) if door != car])
    if opened == 3:
        kept = kept + 1
        switch_wins = switch_wins + (car == 2)
p = 2 / 3
yardstick = math.sqrt(p * (1 - p) / kept)
print(f"simulation: host opened 3 in {kept} of 30000 games; switching won {switch_wins} of those")
print(f"frequency {switch_wins / kept:.4f}, model {p:.4f}, error {switch_wins / kept - p:+.4f}, yardstick {yardstick:.4f}")
```
<!-- out:052-15 -->
```text
car behind 1, host opens 2: weight 1/6
car behind 1, host opens 3: weight 1/6
car behind 2, host opens 3: weight 1/3
car behind 3, host opens 2: weight 1/3
total weight: 1
P(host opens 3) = 1/2
P(car behind 1 | host opens 3) = 1/3
P(car behind 2 | host opens 3) = 2/3
simulation: host opened 3 in 15206 of 30000 games; switching won 10090 of those
frequency 0.6636, model 0.6667, error -0.0031, yardstick 0.0038
```

- The nested loops build the four outcomes. `goats_host_may_open` lists the doors the host is allowed to open: door 2 or 3, excluding the prize door. Its length is 2 when the prize is behind door 1 and 1 otherwise, and the weight uses `Fraction(1, len(...))` for the host's choice.
- `P(test)` adds the weights of the outcomes that pass a test.
- The two conditional probabilities print as `1/3` and `2/3`.
- The simulation plays 30,000 games. `rng.choice([...])` picks the host's door among the allowed ones. Only games in which the host opened door 3 are kept: 15,206 of them. Among those, the prize was behind door 2 in 10,090.
- The frequency is `0.6636` against the model's `0.6667`: an error of `−0.0031`, less than one yardstick (`0.0038`). The yardstick uses the 15,206 kept games as N, because this is a conditional frequency.

Why the tempting answer fails: the condition "the host opens door 3" is not the same event as "the prize is not behind door 3". The second would keep the cases "prize behind 1" and "prize behind 2" with their full, equal weights and give `1/2`. The first keeps all of "prize behind 2" and only half of "prize behind 1", because when the prize is behind door 1 the host opens door 3 only half the time. What you condition on is what you observed, including the rule that produced the observation. The same care is needed with data: an example that reached your dataset was selected by some process, and the condition is "was selected", not the property you happen to see.

## Notebook

The companion notebook is [pq052_conditional_probability_bayes_and_independence.ipynb](../../../notebooks/prereq_steps/pq052_conditional_probability_bayes_and_independence.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the condition on a die, the numbers of red and blue tokens, the corpus of the toy language and the sentence to score, the four counts of the inspection table, the base rate and the two rates of the rule, the cells of a 2 by 2 table, the pass rates of the two lines, and the seed and size of each simulation. The notebook draws this lesson's figures live from your numbers, adds a plot of the posterior against the base rate that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq052_conditional_probability_bayes_and_independence.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin, "A Neural Probabilistic Language Model", *Journal of Machine Learning Research* 3 (2003), pages 1137–1155, <https://www.jmlr.org/papers/v3/bengio03a.html>, accessed 2026-12-08. The abstract states: "A goal of statistical language modeling is to learn the joint probability function of sequences of words in a language. This is intrinsically difficult because of the curse of dimensionality". Used for the statement in "Step by step: the product rule, the chain rule, and a toy language" that a table over all contexts is too large to write down. Only the abstract page was read.
2. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States that `choices` returns "a k sized list of elements chosen from the population with replacement" and that "if a weights sequence is specified, selections are made according to the relative weights"; that `shuffle` will "shuffle the sequence x in place"; that `random()` returns a float "in the range `0.0 <= X < 1.0`"; that `randint(a, b)` includes both ends. Used in snippets 052-05, 052-07, 052-11, 052-12 and 052-15.
3. Python Software Foundation, "`itertools` — Functions creating iterators for efficient looping", Python 3.13 documentation, <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. States that `permutations` returns "successive r length permutations of elements from the iterable", with elements "treated as unique based on their position"; describes `product` and `combinations`. Used in snippets 052-03, 052-09, 052-10 and 052-16.
4. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States the `Fraction(numerator, denominator)` constructor. Used in every snippet with exact arithmetic.
5. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States of `math.log`: "With one argument, return the natural logarithm of x (to base e)." Used in snippet 052-14.
6. Wikipedia, "Conditional probability", <https://en.wikipedia.org/wiki/Conditional_probability>, accessed 2026-12-08. Gives the definition `P(A|B) = P(A∩B)/P(B)` for `P(B) > 0`, states that otherwise "according to the definition, P(A∣B) is undefined", and warns that "in general, it cannot be assumed that P(A|B) ≈ P(B|A)". Used in "Step by step: conditioning as 'restrict, then renormalise'". An encyclopedia page standing in for a textbook statement.
7. Wikipedia, "Chain rule (probability)", <https://en.wikipedia.org/wiki/Chain_rule_(probability)>, accessed 2026-12-08. States that the rule, also called the general product rule, "describes how to calculate the probability of the intersection of, not necessarily independent, events". Used for the remark that the chain rule assumes no independence.
8. Wikipedia, "Bayes' theorem", <https://en.wikipedia.org/wiki/Bayes%27_theorem>, accessed 2026-12-08. States the theorem `P(A|B) = P(B|A)P(A)/P(B)` "where A and B are events and P(B)≠0", and that it is named after Thomas Bayes, whose essay was published in 1763 after his death, edited by Richard Price. Used in "Step by step: Bayes' rule".
9. Wikipedia, "Population proportion", <https://en.wikipedia.org/wiki/Population_proportion>, accessed 2026-12-08. Gives the standard deviation of a sample proportion as `√(P(1 − P)/n)`. Used for the sampling-error yardstick in every simulation, as in lesson 051.

10. Python Software Foundation, "Glossary: hashable", Python 3.13 documentation, <https://docs.python.org/3.13/glossary.html#term-hashable>, accessed 2026-12-08. A hashable object "has a hash value which never changes"; the entry distinguishes hashability from immutability and explains its use for dictionary keys. Used in the explanation of `corpus` after snippet 052-04. Opened for this second review.

**Secondary sources to expand with**

- Grant Sanderson (3Blue1Brown), "Bayes theorem, the geometry of changing beliefs", <https://www.3blue1brown.com/lessons/bayes-theorem>: a visual lesson that draws Bayes' rule as areas of a unit square and says "when you see evidence, the space of possibilities gets restricted". It is the same restrict-and-renormalise picture as this lesson's, with a different example (a librarian or a farmer).
- Wikipedia, "Base rate fallacy", <https://en.wikipedia.org/wiki/Base_rate_fallacy>: names the mistake measured in the inspection example and describes the case "where there are more false positive test results than true positives".
- Charles M. Grinstead and J. Laurie Snell, *Introductory Probability*, LibreTexts edition, <https://stats.libretexts.org/Bookshelves/Probability_Theory/Introductory_Probability_(Grinstead_and_Snell)>: chapter 4, "Conditional Probability", for more worked problems on conditioning, Bayes' rule and independence. Only the contents page was opened; the chapter title is what was confirmed.
- Main tutorial, [Chapter 16](../../../tutorial/16_probability_and_information_theory.md) and [Neural Networks Foundations 4A](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md): where the chain rule, conditional tables and sampling of this lesson become a trained language model.

**Unverified**

- The body of the Bengio et al. paper was not opened; only its abstract page was read, and only the abstract is quoted.
- The terms "recall" and "precision" are used with the meanings given in the text; the lesson points to Chapter 42's use of them and does not cite an outside definition.
- "A vocabulary of 50,000 tokens" in the table-size calculation is a round number chosen for the arithmetic, not a statement about a particular model.

[Previous lesson](051_sample_spaces_events_and_probability.md) · [Next lesson](053_random_variables_joint_and_marginal_laws.md) · [Course map](../../COURSE_MAP.md)
