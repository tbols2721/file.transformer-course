# 051 Sample spaces events and probability

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Every sample space that is small is listed in full and counted. Every probability is first a count over a count in exact fractions. Each exact answer is then checked by a simulation with a fixed seed, and the size of the sampling error is stated beside it. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete sets and logic in lesson 009, sums and geometric series in 015, counting in 019, fractions, and limits of sequences in 037. Python lessons 032–033 supply the loops, sets, and comprehensions used in the example. Calculus is not needed for finite outcome spaces. This lesson introduces probability as a mathematical model; it does not assume that a real device or dataset automatically satisfies that model.

## Learning goals

Specify outcomes before assigning probabilities. Distinguish an outcome, an event, and an observed frequency. Construct and validate finite probability models, derive complement and union identities from their assumptions, and enumerate a small experiment exactly. Identify when “equally likely” is a modeling assumption and why changing how outcomes are described can change counting arguments.

## Define the experiment before counting

An **outcome** is one complete result at the resolution chosen for an experiment. The **sample space** Ω, read “omega,” is the set of possible outcomes in that model. An **event** is a set of outcomes. The event occurs when the realized outcome belongs to that set.

For two ordered coin observations, choose Ω={HH,HT,TH,TT}. The outcome HT records heads first and tails second. The event “exactly one head” is {HT,TH}. It is one event containing two outcomes. If we instead record only the number of heads, the possible recorded values are {0,1,2}. These three values are not automatically equally likely. Under the four-equally-likely-sequences model their probabilities are 1/4, 1/2, and 1/4.

The order in “ordered observations” is part of the definition, even if the same physical coin is used twice. If the experiment stops at the first head, its outcome descriptions differ from an experiment that always makes two observations. Counting before specifying the stopping rule can solve the wrong problem.

Events inherit the set operations from lesson 009. A∩B means both events occur, A∪B means at least one occurs, and Aᶜ=Ω\A means A does not occur. The empty event ∅ never occurs within the model; Ω always occurs. Two events are **disjoint**, or mutually exclusive, when A∩B=∅. A **partition** is a collection of nonempty disjoint events whose union is Ω: it sorts every outcome into exactly one group.

For example, in the two-coin space, “first observation is heads” and “second observation is heads” are not disjoint: both occur at HH. Disjointness is a set relation. **Independence**, introduced next, is a different relation involving probabilities; do not use the words as synonyms.

### Step by step: define the experiment before counting

This part takes the section above one idea at a time: what an outcome, a sample space and an event are; why the level of detail you record changes the answer; and how the set operations of [lesson 009](../02_algebra/009_sets_intervals_and_logic.md) become statements about events.

#### Idea 1: outcome, sample space, event

**Say it aloud.** Read `Ω = {HH, HT, TH, TT}` symbol by symbol as "omega equals the set containing H H, H T, T H and T T". Read it by meaning as "the experiment has exactly four possible results, and here is the complete list". Read `HT ∈ Ω` as "H T is an element of omega", meaning "heads then tails is one of the possible results". Read `A = {HT, TH}` as "A is the set containing H T and T H", meaning "A is the event that exactly one flip shows heads". Say "the event A occurs" when the result that happened is a member of A. Do not say "the event HT": `HT` is an outcome. The event that contains only it is `{HT}`, with braces, and it is a set with one member. Do not say "the outcome exactly one head": that phrase describes two outcomes at once, so it names an event.

**How to think about it.** Ask these questions in order, before any number appears.

1. *What is the experiment, as a procedure?* "Observe a coin twice, in order, and write down both faces." A procedure has a start, a rule for stopping, and a rule for what gets written down.
2. *What kind of object is an outcome?* One complete written record of one run of the procedure. Here it is a string of two letters. It is not a number and not a probability.
3. *What kind of object is the sample space?* A set: the collection of every record the procedure could produce. It is fixed before the experiment runs.
4. *What kind of object is an event?* Also a set: a part of the sample space chosen by a yes-or-no question about the record. "Is there exactly one H?" picks out `{HT, TH}`.
5. *What varies and what is fixed?* The sample space and the events are fixed. The realized outcome varies from run to run.
6. *What is the smallest example?* One coin flip: `Ω = {H, T}`. It has four events: `∅`, `{H}`, `{T}` and `{H, T}`.
7. *What is it not saying?* Nothing here says how likely any outcome is. A sample space is a list of possibilities. The weights come in the next section.

**By hand, every step.** Build the sample space for two ordered coin observations and the event "exactly one head".

1. The first observation has 2 possible faces: H or T. (Definition of the experiment.)
2. For each first face, the second observation has 2 possible faces. (Definition of the experiment.)
3. The number of ordered records is `2 × 2 = 4`. (Product rule for ordered choices, [lesson 019](../02_algebra/019_counting_and_combinatorics.md).)
4. List them in a fixed order so that none is missed. Hold the first face at H and run through the second: `HH`, `HT`. Then hold the first face at T: `TH`, `TT`. (Systematic listing.)
5. Check the list against the count from step 3: four records, all different. So `Ω = {HH, HT, TH, TT}`.
6. Apply the question "is there exactly one H?" to each record. `HH`: two H, no. `HT`: one H, yes. `TH`: one H, yes. `TT`: zero H, no.
7. Collect the records that answered yes: `A = {HT, TH}`. The event has 2 outcomes.
8. Suppose the run produced `HT`. Is `HT` in `A`? Yes. So the event A occurred. Is `HT` in `{TT}`? No. So the event "no heads" did not occur.

Check by a different route. Sort the four records by their number of heads instead: zero heads `{TT}`, one head `{HT, TH}`, two heads `{HH}`. The group sizes are `1 + 2 + 1 = 4`, which is the whole sample space, and the middle group is the same set A.

**In Python, line by line.** The snippet uses plain Python only: lists, two `for` loops and the `in` test from [lesson 032](../04_python/032_control_flow_and_invariants.md) and [lesson 033](../04_python/033_collections_mutation_and_copying.md).

<!-- run:051-01 -->
```python
faces = ["H", "T"]
omega = []
for first in faces:
    for second in faces:
        omega.append(first + second)
print("sample space:", omega)
print("number of outcomes:", len(omega))

exactly_one_head = []
for outcome in omega:
    if outcome.count("H") == 1:
        exactly_one_head.append(outcome)
print("event 'exactly one head':", exactly_one_head)
print("outcomes in the event:", len(exactly_one_head))

realized = "HT"
print("realized outcome:", realized)
print("did 'exactly one head' occur?", realized in exactly_one_head)
print("did 'no heads' occur?", realized in ["TT"])
```
<!-- out:051-01 -->
```text
sample space: ['HH', 'HT', 'TH', 'TT']
number of outcomes: 4
event 'exactly one head': ['HT', 'TH']
outcomes in the event: 2
realized outcome: HT
did 'exactly one head' occur? True
did 'no heads' occur? False
```

- `faces = ["H", "T"]` makes a list of the two possible faces. Say: "faces is the list H, T."
- `omega = []` makes an empty list that will hold the outcomes. A list is used here, not a set, so that the outcomes print in the order they were built.
- `for first in faces:` runs the indented block twice, with `first` equal to `"H"` and then `"T"`. Say: "for each possible first face."
- `for second in faces:` runs inside the first loop, so its block runs `2 × 2 = 4` times. This is the product rule as code.
- `omega.append(first + second)` joins the two letters into one string and adds it to the list. After the loops, `omega` holds `['HH', 'HT', 'TH', 'TT']`.
- `len(omega)` counts the outcomes: 4.
- `exactly_one_head = []` starts the event as an empty list.
- `for outcome in omega:` visits every outcome once. `outcome.count("H")` counts how many times the letter H appears in that string. The `if` keeps the outcome when the count equals 1. Say: "keep each outcome whose number of heads is one."
- `realized = "HT"` stands for the result of one run. Nothing random happens in this snippet; the realized outcome is typed in.
- `realized in exactly_one_head` is a membership test. It is the code form of "the event occurred". It prints `True`.
- `realized in ["TT"]` tests the event "no heads", the one-member event `{TT}`. It prints `False`.

**Picture.** Look first at the left panel. Each of the four cells is one outcome: the row says what the first observation was and the column says what the second was. The two hatched cells are the event "exactly one head". An event is a set of cells; "the event occurred" means "the run landed in a hatched cell". Now look at the right panel. The same four outcomes are stacked by their number of heads. The horizontal axis is the recorded value (0, 1 or 2 heads) and the vertical axis counts outcomes. The middle stack has two outcomes and the outer stacks have one each. Conclude that the three recorded values do not have equal sizes, so under equal weights on the four cells they are not equally likely.

![Left: a two by two grid of the outcomes HH, HT, TH and TT with HT and TH hatched. Right: the same outcomes stacked by number of heads, with stack heights one, two and one](../../figures/051_two_coin_grid.png)

#### Idea 2: the resolution and the stopping rule are part of the experiment

The **resolution** of an experiment is how much detail one record keeps. "Both faces in order" is a finer resolution than "the number of heads".

**Say it aloud.** "Under the four-equally-likely-sequences model, the probability of zero heads is one quarter, of one head is one half, and of two heads is one quarter." By meaning: "each of the four ordered records has the same weight, and the record 'one head' collects two of them."

**How to think about it.** Ask: *if I wrote down less, which of my old outcomes would become the same record?* `HT` and `TH` both become "1". Two old outcomes merge into one new one, so the new one carries twice the weight. Then ask: *does the procedure always make the same number of observations?* If it can stop early, the records have different lengths and must be listed again from the start.

**By hand, every step.** First the grouping by head count, then a different stopping rule.

1. Assume each of the 4 ordered records has weight `1/4`. (The uniform model; the next sections justify the phrase.)
2. "0 heads" collects `{TT}`: weight `1/4`. (One record.)
3. "1 head" collects `{HT, TH}`: weight `1/4 + 1/4 = 2/4 = 1/2`. (Add the weights of the merged records.)
4. "2 heads" collects `{HH}`: weight `1/4`.
5. Check: `1/4 + 1/2 + 1/4 = 1/4 + 2/4 + 1/4 = 4/4 = 1`. The total weight is unchanged by grouping.

Now change the procedure: "observe the coin until the first head appears, but make at most two observations".

1. If the first observation is H, stop. The record is `H`. (Stopping rule.)
2. If the first observation is T, observe once more. The record is `TH` or `TT`. (Stopping rule.)
3. The sample space is `{H, TH, TT}`: three records of different lengths.
4. Relate it to the two-observation experiment: the records `HH` and `HT` there both begin with H, and both would have stopped at `H` here. So the new record `H` collects the weight of both: `1/4 + 1/4 = 1/2`. The records `TH` and `TT` keep `1/4` each.
5. Check: `1/2 + 1/4 + 1/4 = 1`.

So this three-outcome sample space has weights `1/2, 1/4, 1/4`, not `1/3` each. The number of outcomes alone never tells you their weights.

**Common mistake.** Counting the recorded values instead of the outcomes behind them: "the number of heads is 0, 1 or 2, so each has probability 1/3". The wrong answer for "exactly one head" is `1/3`; the answer under the four-sequence model is `1/2`. The output of the next snippet shows the three group sizes 1, 2, 1. To notice the mistake, ask what was merged to produce each recorded value. The repair is to return to the finest outcomes whose weights you can justify, and add.

#### Idea 3: set operations on events, disjoint events and partitions

**Say it aloud.** Read `A ∩ B` as "A intersect B", meaning "both A and B occur". Read `A ∪ B` as "A union B", meaning "at least one of A and B occurs", which includes the case that both do. Read `Aᶜ` as "A complement", meaning "A does not occur". Read `Ω \ A` as "omega without A"; it is the same set as `Aᶜ`. Read `A ∩ B = ∅` as "A intersect B is empty", meaning "A and B cannot both occur; they are disjoint". Do not read "or" as "one or the other but not both": in mathematics `A ∪ B` always includes the overlap.

**How to think about it.**

1. *What kind of object does each operation return?* A set of outcomes, so again an event. Operations on events give events.
2. *How do I test a claim about events?* List the members. `A ∩ B` is the list of outcomes that are on both lists.
3. *What is a partition?* A way of cutting the sample space into pieces so that every outcome is in exactly one piece. Two things must be checked: the pieces cover everything, and no two pieces share an outcome. A third: no piece is empty.
4. *What is disjointness not?* It is not independence. Disjointness is about membership: do the two sets share an outcome? It needs no weights at all. Independence, in [lesson 052](052_conditional_probability_bayes_and_independence.md), is a statement about weights.

**By hand, every step.** Let A be "the first observation is heads" and B be "the second observation is heads".

1. `A = {HH, HT}`. (Keep the records whose first letter is H.)
2. `B = {HH, TH}`. (Keep the records whose second letter is H.)
3. `A ∩ B = {HH}`. (The only record on both lists.)
4. `A ∪ B = {HH, HT, TH}`. (Every record on at least one list, each written once.)
5. `Aᶜ = Ω \ A = {TH, TT}`. (Remove A's records from Ω.)
6. Are A and B disjoint? `A ∩ B = {HH}` is not empty, so no.
7. Is `{ {TT}, {HT, TH}, {HH} }` a partition of Ω? Cover: the union is `{TT, HT, TH, HH} = Ω`, yes. Disjoint: no record appears in two pieces, yes. Nonempty: each piece has a member, yes. It is a partition.

Check by counting. Here `|S|`, for a set S, is its **cardinality**, the number of members, as in [lesson 009](../02_algebra/009_sets_intervals_and_logic.md); it is not an absolute value. `|A ∪ B| = 3` and `|A| + |B| − |A ∩ B| = 2 + 2 − 1 = 3`. The same correction for the overlap returns in a later section.

**In Python, line by line.** This snippet uses Python sets, whose operators `&`, `|` and `-` are intersection, union and difference. It also uses `itertools.product` from the standard library. `product("HT", repeat=2)` produces every ordered pair of letters from `"HT"`: it does what the two nested loops of the previous snippet did. Everything is still plain Python with exact fractions; no NumPy.

<!-- run:051-02 -->
```python
from fractions import Fraction
from itertools import product

omega = {first + second for first, second in product("HT", repeat=2)}
first_heads = {w for w in omega if w[0] == "H"}
second_heads = {w for w in omega if w[1] == "H"}
print("omega            ", sorted(omega))
print("first is heads   ", sorted(first_heads))
print("second is heads  ", sorted(second_heads))
print("both       (A & B)", sorted(first_heads & second_heads))
print("at least one (A | B)", sorted(first_heads | second_heads))
print("not A  (omega - A)", sorted(omega - first_heads))
print("A and B disjoint?", first_heads & second_heads == set())

groups = {0: set(), 1: set(), 2: set()}
for w in omega:
    groups[w.count("H")].add(w)
covered = set()
sizes = 0
for heads in sorted(groups):
    cell = groups[heads]
    covered = covered | cell
    sizes = sizes + len(cell)
    print(heads, "heads:", sorted(cell), " size", len(cell), " probability", Fraction(len(cell), len(omega)))
print("cells cover omega:", covered == omega)
print("no outcome is in two cells:", sizes == len(omega))
```
<!-- out:051-02 -->
```text
omega             ['HH', 'HT', 'TH', 'TT']
first is heads    ['HH', 'HT']
second is heads   ['HH', 'TH']
both       (A & B) ['HH']
at least one (A | B) ['HH', 'HT', 'TH']
not A  (omega - A) ['TH', 'TT']
A and B disjoint? False
0 heads: ['TT']  size 1  probability 1/4
1 heads: ['HT', 'TH']  size 2  probability 1/2
2 heads: ['HH']  size 1  probability 1/4
cells cover omega: True
no outcome is in two cells: True
```

- `from fractions import Fraction` makes exact fractions available ([lesson 004](../01_foundations/004_fractions.md)).
- `from itertools import product` makes `product` available. The Python documentation describes it as "roughly equivalent to nested for-loops".
- `omega = {first + second for first, second in product("HT", repeat=2)}` is a set comprehension. `product("HT", repeat=2)` yields the pairs `('H','H')`, `('H','T')`, `('T','H')`, `('T','T')`; each is unpacked into `first` and `second` and joined. `omega` holds the four strings as a set.
- `first_heads = {w for w in omega if w[0] == "H"}` keeps the outcomes whose letter at position 0 is H. Say: "the set of w in omega such that the first letter of w is H."
- `sorted(omega)` returns a list in alphabetical order. A set has no order of its own, and the order in which Python shows a set of strings can differ between runs. Sorting before printing makes the output the same every time.
- `first_heads & second_heads` is the intersection; `first_heads | second_heads` is the union; `omega - first_heads` is the complement of the first event inside omega.
- `first_heads & second_heads == set()` asks whether the intersection is the empty set. Python writes the empty set as `set()`, because `{}` is an empty dictionary. It prints `False`: the events are not disjoint.
- `groups = {0: set(), 1: set(), 2: set()}` prepares one empty set for each possible head count.
- `groups[w.count("H")].add(w)` puts each outcome into the set for its head count.
- Inside the last loop, `covered = covered | cell` grows the union of the cells seen so far, and `sizes = sizes + len(cell)` adds up the cell sizes.
- `Fraction(len(cell), len(omega))` is the count of the cell over the count of the sample space: `1/4`, `1/2`, `1/4`. `Fraction(2, 4)` prints as `1/2` because fractions are stored in lowest terms.
- `covered == omega` checks that the cells cover the sample space. `sizes == len(omega)` checks that no outcome was counted twice, but only together with the first check (and with every cell made of outcomes of omega, as here): once all 4 outcomes are covered, a shared outcome would push the sizes above 4. Alone it proves nothing. The cells `{HH}`, `{HH, HT}`, `{TH}` have sizes adding to `1 + 2 + 1 = 4`, yet HH is in two cells and TT is in none; their union has 3 members, so `covered == omega` would print `False` for them. A check of overlap that does not lean on coverage is `sizes == len(covered)`: the sizes add to the size of the union exactly when no outcome is in two cells.

**Why a researcher cares.** A language model's sample space for one prediction is its vocabulary, and an outcome is one token. Changing the tokenizer changes the resolution of the experiment: the same text is a different number of outcomes when a token is a character than when a token is a piece of a word. [Neural Networks Foundations 4A, section 4A.1](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) defines a token as "one piece of text that the model treats as a single unit" and uses one character per token; [Chapter 14](../../../tutorial/14_tokenization_from_scratch.md) builds word-piece tokens. [Chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md) has a part named "The unit problem: per token, per character, per word": a perplexity reported per token cannot be compared with one reported per character until the resolution is made the same. When a paper compares two models with different tokenizers on a per-token number, the two numbers are about different sample spaces, and the comparison is wrong before any arithmetic starts.

## Finite probability models assign weights to outcomes

For a nonempty finite Ω, assign a weight p(ω) to every outcome satisfying

```text
p(ω) ≥ 0 for every ω∈Ω,
Σ over ω∈Ω of p(ω) = 1.
```

Define the probability of an event A by P(A)=Σ_{ω∈A}p(ω). Thus P maps sets to numbers, while p assigns individual weights. For a singleton event {ω}, P({ω})=p(ω). Normalization to one makes probabilities comparable across descriptions and ensures the whole space has probability one.

Zero weights are allowed. A listed outcome of zero probability is not logically absent from the sample space. On a finite space, a zero-probability event can contain only zero-weight outcomes. On infinite spaces the relation between individual outcomes and event probabilities needs greater care.

Consider a device model with outcomes {red,green,blue} and weights 1/2, 1/3, 1/6. The weights sum to one. The event “red or blue” has probability 2/3. Giving all three outcomes weight 1/2 would fail normalization; a negative weight would fail nonnegativity even if the total happened to be one. A program should reject such an invalid model rather than silently call its output a probability.

The assignment of weights is an assumption to justify from symmetry, a scientific mechanism, data, or some other declared basis. The arithmetic cannot establish that a real device follows it. A model may be mathematically valid and empirically inaccurate.

### Step by step: finite probability models

This part slows down four things: the two different letters `p` and `P`, the two conditions on the weights, the sum that defines the probability of an event, and what a program should do with an invalid model.

#### Idea 1: weights on outcomes, probabilities of events

**Say it aloud.** Read `p(ω) ≥ 0 for every ω ∈ Ω` as "p of omega is greater than or equal to zero for every omega in capital omega", meaning "no outcome has a negative weight". Here lower-case `ω` is one outcome and capital `Ω` is the set of all of them. Read `Σ over ω∈Ω of p(ω) = 1` as "the sum over all outcomes omega in capital omega of p of omega equals one", meaning "the weights of all the outcomes add up to exactly one". Read `P(A) = Σ_{ω∈A} p(ω)` as "capital P of A equals the sum, over the outcomes omega in A, of p of omega", meaning "the probability of an event is the total weight of its members". Read `P({ω}) = p(ω)` as "the probability of the one-member event containing omega equals the weight of omega". Do not write `P(ω)` for an outcome without braces unless a text says it is using that shortcut: `P` takes a set.

**How to think about it.**

1. *What kind of object is `p`?* A function from outcomes to numbers. Its input is one outcome. Its output is that outcome's weight.
2. *What kind of object is `P`?* A function from events to numbers. Its input is a set of outcomes. Its output is the total weight in that set.
3. *What are the units?* None. A weight is a share of a total of one, like the shares of [lesson 005](../01_foundations/005_ratios_percentages_and_units.md).
4. *What is fixed and what varies?* The model fixes `p`. The event A varies: one model answers the question "what is P(A)?" for every event.
5. *What would break it?* A negative weight, or weights that do not add to one. Then the numbers are not a probability model and no formula in this lesson applies to them.
6. *What is the smallest example?* One outcome with weight 1. Then `P(Ω) = 1` and `P(∅) = 0`, and that is the whole model.
7. *What is it not saying?* It does not say the weights are right about the world. "Red has weight 1/2" is an assumption that data or a mechanism must support.
8. *What about a weight of zero?* It is allowed. The outcome stays on the list; it contributes nothing to any sum.

**By hand, every step.** Check the device model with outcomes red, green, blue and weights `1/2, 1/3, 1/6`, then find P(red or blue).

1. Nonnegativity: `1/2 ≥ 0`, `1/3 ≥ 0`, `1/6 ≥ 0`. All three hold. (First condition.)
2. To add the weights, write them with a common denominator. The denominators are 2, 3 and 6, and 6 is a multiple of each. (Common denominator, lesson 004.)
3. `1/2 = 3/6`. (Multiply numerator and denominator by 3.)
4. `1/3 = 2/6`. (Multiply numerator and denominator by 2.)
5. `1/6 = 1/6`. (Already in sixths.)
6. `3/6 + 2/6 + 1/6 = 6/6 = 1`. Normalization holds. (Second condition.)
7. The event "red or blue" is the set `{red, blue}`. (Translate the words into a set.)
8. `P({red, blue}) = p(red) + p(blue)`. (Definition of P.)
9. `= 3/6 + 1/6 = 4/6`. (Steps 3 and 5.)
10. `= 2/3`. (Divide numerator and denominator by 2.)

Check by a different route. The only outcome not in the event is green, with weight `1/3`. The total is 1, so the event must hold `1 − 1/3 = 2/3`. The two routes agree.

Now the two invalid proposals. All weights `1/2`: `1/2 + 1/2 + 1/2 = 3/2`, which is not 1, so normalization fails. Weights `3/4, 1/2, −1/4`: the sum is `3/4 + 2/4 − 1/4 = 4/4 = 1`, so normalization holds, but `−1/4 < 0`, so nonnegativity fails. Both conditions must be checked; neither implies the other.

**In Python, line by line.** Plain Python with exact fractions. A dictionary maps each outcome to its weight. The function `check_model` refuses an invalid model by raising an error ([lesson 035](../04_python/035_errors_modules_and_testing.md)); the loop at the end catches each error and prints its type and message.

<!-- run:051-03 -->
```python
from fractions import Fraction


def check_model(weights):
    """Return the weights if they form a finite probability model; raise ValueError otherwise."""
    if len(weights) == 0:
        raise ValueError("the sample space is empty")
    for outcome, weight in weights.items():
        if weight < 0:
            raise ValueError(f"the weight of {outcome} is negative: {weight}")
    total = sum(weights.values())
    if total != 1:
        raise ValueError(f"the weights sum to {total}, not 1")
    return weights


def prob(event, weights):
    """P(event): add the weights of the outcomes in the event, showing each addition."""
    total = Fraction(0)
    for outcome in event:
        total = total + weights[outcome]
        print(f"    add p({outcome}) = {weights[outcome]}, running total {total}")
    return total


device = check_model({"red": Fraction(1, 2), "green": Fraction(1, 3), "blue": Fraction(1, 6)})
print("valid model, total weight", sum(device.values()))
print("P(red or blue):")
print("    result", prob(["red", "blue"], device))
print("P(green):")
print("    result", prob(["green"], device))
print("P(empty event):")
print("    result", prob([], device))

bad_models = {
    "all one half": {"red": Fraction(1, 2), "green": Fraction(1, 2), "blue": Fraction(1, 2)},
    "one negative": {"red": Fraction(3, 4), "green": Fraction(1, 2), "blue": Fraction(-1, 4)},
    "no outcomes": {},
}
for name, weights in bad_models.items():
    try:
        check_model(weights)
        print(name, "-> accepted")
    except ValueError as error:
        print(f"{name} -> {type(error).__name__}: {error}")
```
<!-- out:051-03 -->
```text
valid model, total weight 1
P(red or blue):
    add p(red) = 1/2, running total 1/2
    add p(blue) = 1/6, running total 2/3
    result 2/3
P(green):
    add p(green) = 1/3, running total 1/3
    result 1/3
P(empty event):
    result 0
all one half -> ValueError: the weights sum to 3/2, not 1
one negative -> ValueError: the weight of blue is negative: -1/4
no outcomes -> ValueError: the sample space is empty
```

- `def check_model(weights):` defines a function whose input is a dictionary from outcome to weight.
- `if len(weights) == 0:` refuses an empty sample space. The lesson's definition requires a nonempty Ω: with no outcomes the weights cannot add to one.
- `for outcome, weight in weights.items():` visits each pair of an outcome and its weight. `if weight < 0:` raises a `ValueError` that names the outcome and the bad weight.
- `total = sum(weights.values())` adds all the weights. With `Fraction` values this sum is exact.
- `if total != 1:` raises a `ValueError` that shows the total it found. Say: "if the total is not one, refuse."
- `return weights` hands the model back when both conditions hold, so the call can be used in an assignment.
- `def prob(event, weights):` computes `P(event)`. `total = Fraction(0)` starts the running total at an exact zero. The loop adds the weight of each member and prints the running total, so each addition of the hand calculation is visible.
- `device = check_model({...})` builds the lesson's model and checks it in one line. `Fraction(1, 2)` is the exact number one half.
- `prob(["red", "blue"], device)` prints the two additions and returns `2/3`. Python evaluates the call first, so the "add" lines appear before the "result" line.
- `prob([], device)` is the empty event. The loop body never runs, and the result is the starting value `0`. The probability of the empty event is zero because there is nothing to add.
- In the last loop, `try:` attempts the check and `except ValueError as error:` catches the refusal. `type(error).__name__` is the text `ValueError`. The first bad model fails on its total, `3/2`. The second fails on its negative weight before the total is ever looked at. The third fails for being empty.

**Picture.** Look first at the whole bar: its length is 1, the total weight. It is cut into three pieces whose lengths are the weights, and the ticks under it mark sixths, so red covers three sixths, green two and blue one. The hatched pieces are the members of the event "red or blue". The probability of the event is the total hatched length, `3/6 + 1/6 = 4/6 = 2/3`. The pieces of an event do not have to touch. Conclude that an event's probability is found by collecting weight, piece by piece.

![A bar of length one cut into red with weight one half, green with weight one third and blue with weight one sixth; the red and blue pieces are hatched and the title gives their total as two thirds](../../figures/051_weight_bar.png)

**Common mistake.** Testing normalization with `==` on floats. A **float** is Python's built-in approximate number type; it stores the nearest binary fraction to the decimal you typed. Ten weights of `0.1` are a valid model on paper, since ten tenths make one. The snippet adds them one at a time.

<!-- run:051-04 -->
```python
import math
from fractions import Fraction

running = 0.0
for step in range(10):
    running = running + 0.1
print("ten floats 0.1 added one at a time:", running)
print("is that total == 1?", running == 1)
print("math.isclose(total, 1.0)?", math.isclose(running, 1.0))
print("built-in sum of the same ten floats:", sum([0.1] * 10))

exact_total = Fraction(0)
for step in range(10):
    exact_total = exact_total + Fraction(1, 10)
print("ten exact tenths added one at a time:", exact_total)
print("is that total == 1?", exact_total == 1)

print("what the float 0.1 stores, exactly:", Fraction(0.1))
print("stored value minus one tenth:", Fraction(0.1) - Fraction(1, 10))
```
<!-- out:051-04 -->
```text
ten floats 0.1 added one at a time: 0.9999999999999999
is that total == 1? False
math.isclose(total, 1.0)? True
built-in sum of the same ten floats: 1.0
ten exact tenths added one at a time: 1
is that total == 1? True
what the float 0.1 stores, exactly: 3602879701896397/36028797018963968
stored value minus one tenth: 1/180143985094819840
```

- `running = running + 0.1` adds the float `0.1` ten times. The result prints as `0.9999999999999999`, and `running == 1` is `False`. A validity check written as `total == 1` would reject this valid model.
- `math.isclose(running, 1.0)` asks whether the two values agree to about nine significant digits (its default tolerance). It prints `True`. This is the right test for floats.
- `sum([0.1] * 10)` prints `1.0`. Since Python 3.12 the built-in `sum` adds floats with what its documentation calls "an algorithm that gives higher accuracy", so it can give a more accurate total than the loop. The same ten numbers gave two different totals. Do not rely on either being exact.
- With `Fraction(1, 10)` the ten additions give exactly `1`, and `== 1` is `True`.
- `Fraction(0.1)` shows what the float stores: a fraction with a denominator that is a power of two. The last line shows it is larger than one tenth by `1/180143985094819840`. Each stored value is close to one tenth, and the ten additions each round their result; the rounded results end below one.

How to notice the mistake: a model that "should" pass fails only for some numbers of outcomes. The repair: use `Fraction` when the weights are exact ratios, and `math.isclose` with a stated tolerance when they are floats.

**Why a researcher cares.** The last step of a language model turns a list of real numbers, one per token, into a finite probability model on the vocabulary: every entry nonnegative, total one. In this repository that step is the last line of `softmax` in [code/10_information_theory.py](../../../code/10_information_theory.py), line 67: `return e / e.sum()`. Dividing by the total is what enforces normalization. [Chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md) is titled "Softmax is a way of writing down a categorical distribution"; "categorical distribution" is that chapter's name for a finite probability model on a list of categories. The count table of [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) does the same with counts: [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), line 179, is `probs[a][b] = counts[a][b] / row_total`. Zero weights matter in practice. A count-based model gives weight zero to every pair it never saw, and the "Think" part of section 16.1 in Chapter 16 introduces add-α smoothing, which adds a small count to every possibility, for exactly that reason. If you forget that a zero weight is a claim ("this can never happen") and not an absence of information, the model's score on new text can become infinite.

## Axioms separate probability rules from a particular model

In a general probability model, some declared family of subsets of Ω is the family of events. It contains Ω and is closed under complements and countable unions; such a family is a **sigma-algebra**. “Countable union” means a union indexed by positive integers, possibly with only finitely many nonempty sets. This closure also gives intersections using complements and De Morgan's law.

For finite Ω we use all subsets, so there is no issue about which sets qualify as events. In infinite continuous spaces one does not automatically assign probabilities consistently to every conceivable subset. Constructing their event families and measures belongs to the later measure-theory track.

Probability obeys three axioms on its event family:

1. P(A)≥0 for every event A.
2. P(Ω)=1.
3. For pairwise disjoint events A₁,A₂,…, P(∪ᵢ Aᵢ)=Σᵢ P(Aᵢ).

The last axiom is **countable additivity**. The series of nonnegative terms is the limit of its partial sums. These are model axioms, not a consequence of running many experiments. The finite weight construction above satisfies them: disjoint events count each outcome at most once, and only finitely many can contain an outcome when Ω is finite.

To establish P(∅)=0 directly, apply countable additivity to A₁=Ω and Aᵢ=∅ for i≥2. All those events are pairwise disjoint. If P(∅)>0, the series is larger than one (and diverges); this contradicts P(Ω)=1. Nonnegativity leaves P(∅)=0. Taking only finitely many nonempty events then proves ordinary finite additivity.

The axioms prescribe how event probabilities fit together. They do not choose a unique probability assignment for every sample space. The same three-outcome space can support many different valid weight triples.

### Step by step: the axioms

This part slows down three things: what the "family of events" is when Ω is finite, what each axiom says, and the short proof that the empty event has probability zero.

#### Idea 1: on a finite space, every subset is an event

**Say it aloud.** Read "sigma-algebra" as written: "sigma algebra". By meaning: "the collection of sets that are allowed to have a probability; it contains the whole space, and it is closed under 'not' and under 'or' of a list of events". "Closed under complements" means: if A is in the collection, so is `Aᶜ`. Read `∪ᵢ Aᵢ` as "the union over i of A sub i", meaning "the event that at least one of the listed events occurs".

**How to think about it.**

1. *What kind of object is the event family?* A set whose members are themselves sets of outcomes.
2. *How big is it when Ω is finite?* Each outcome is either in a subset or not: 2 choices per outcome. With n outcomes there are `2 × 2 × … × 2 = 2^n` subsets (product rule, lesson 019). With 3 outcomes there are `2^3 = 8` events.
3. *Why is a family needed at all?* For finite Ω it is not: every subset gets a probability by adding weights. The definition exists for continuous spaces, where assigning a probability to every subset consistently is not always possible. That is for a later course.
4. *What is "countable"?* A list is countable when its members can be numbered first, second, third and so on, with or without an end. A countable union is a union of such a list.

**By hand, every step.** List all 8 events of `Ω = {red, green, blue}` with weights `1/2, 1/3, 1/6`, by size.

1. Size 0: `∅`. `P(∅) = 0` (an empty sum).
2. Size 1: `{red}` has `1/2`; `{green}` has `1/3`; `{blue}` has `1/6`.
3. Size 2: `{red, green}` has `1/2 + 1/3 = 3/6 + 2/6 = 5/6`. `{red, blue}` has `3/6 + 1/6 = 4/6 = 2/3`. `{green, blue}` has `2/6 + 1/6 = 3/6 = 1/2`.
4. Size 3: `{red, green, blue} = Ω` has `6/6 = 1`.
5. Count: `1 + 3 + 3 + 1 = 8 = 2^3` events. (The counts 1, 3, 3, 1 are the numbers of ways to choose 0, 1, 2, 3 items from 3, lesson 019.)

Check: each event and its complement must add to 1. `{red}` with `{green, blue}`: `1/2 + 1/2 = 1`. `{green}` with `{red, blue}`: `1/3 + 2/3 = 1`. `{blue}` with `{red, green}`: `1/6 + 5/6 = 1`. `∅` with `Ω`: `0 + 1 = 1`.

#### Idea 2: the three axioms

**Say it aloud.** Axiom 1, `P(A) ≥ 0`: "P of A is at least zero, for every event A". Axiom 2, `P(Ω) = 1`: "P of omega equals one", meaning "something on the list certainly happens". Axiom 3, `P(∪ᵢ Aᵢ) = Σᵢ P(Aᵢ)` for pairwise disjoint events: "the probability of the union equals the sum of the probabilities, when no two of the events share an outcome". "Pairwise disjoint" means every pair of events on the list is disjoint. Do not drop the condition when you say axiom 3. "Probabilities add" is false in general; "probabilities of disjoint events add" is the axiom.

**How to think about it.**

1. *What kind of statement is an axiom?* A rule that every probability model must satisfy by definition. It is not a measured fact and not a theorem.
2. *What do the axioms fix, and what do they leave free?* They fix how the probabilities of different events must fit together. They do not fix any weights. The snippet below checks two different weight assignments on the same three outcomes; both pass.
3. *Where does the finite-weights construction use each condition?* Nonnegative weights give axiom 1, because a sum of nonnegative numbers is nonnegative. Weights that add to one give axiom 2. Axiom 3 holds because when events are disjoint each outcome's weight appears in the sum for at most one of them, so adding the event totals adds each weight exactly once.
4. *What is it not saying?* The axioms say nothing about frequencies in repeated experiments. The link between a model probability and an observed frequency is a theorem proved later (lesson 058), under assumptions.

**By hand, every step.** The proof that `P(∅) = 0`, slowed down.

What is to be shown: `P(∅) = 0`. What may be assumed: the three axioms, and nothing else.

1. Choose the list of events `A₁ = Ω`, `A₂ = ∅`, `A₃ = ∅`, and so on: the whole space once, then the empty event forever. (A choice; any list of events is allowed.)
2. The list is pairwise disjoint. `Ω ∩ ∅ = ∅` and `∅ ∩ ∅ = ∅`: the empty set shares no outcome with any set, including itself. (Definition of disjoint.)
3. The union of the list is `Ω ∪ ∅ ∪ ∅ ∪ … = Ω`. (Adding nothing to a set does not change it.)
4. Apply axiom 3 to this list: `P(Ω) = P(Ω) + P(∅) + P(∅) + …`. (Axiom 3; it is allowed by step 2.)
5. By axiom 2 the left side is 1, and the first term on the right is 1: `1 = 1 + P(∅) + P(∅) + …`.
6. Write `x = P(∅)`. By axiom 1, `x ≥ 0`. (Axiom 1.)
7. Suppose `x > 0`. Then after N copies the right side is at least `1 + N·x`, which grows past every bound as N grows. A series whose partial sums grow without bound has no finite sum, so it cannot equal 1. That contradicts step 5. (Partial sums, [lesson 015](../02_algebra/015_sequences_sums_and_recurrences.md).)
8. So `x > 0` is impossible. With step 6, `x = 0`. That is `P(∅) = 0`.

Where each hypothesis was used: axiom 3 in step 4, axiom 2 in step 5, axiom 1 in steps 6 and 8. A concrete check of step 7: if `P(∅)` were `1/100`, then 200 copies alone would add `200 × 1/100 = 2` to the right side.

Finite additivity now follows. For two disjoint events A and B, take the list `A, B, ∅, ∅, …`. It is pairwise disjoint and its union is `A ∪ B`. Axiom 3 gives `P(A ∪ B) = P(A) + P(B) + 0 + 0 + … = P(A) + P(B)`.

**In Python, line by line.** The snippet lists every event of a three-outcome space and tests the axioms on all of them. `itertools.combinations(outcomes, size)` yields every way to choose `size` items from the list, each choice once, as a tuple. It does not sort anything: the Python documentation says the tuples "are emitted in lexicographic order according to the order of the input *iterable*. If the input *iterable* is sorted, the output tuples will be produced in sorted order." Here the input is sorted, because `check_axioms` sets `outcomes = sorted(weights)`. With the unsorted list `["red", "green", "blue"]`, the pairs come out as `('red', 'green')`, `('red', 'blue')`, `('green', 'blue')`. A `frozenset` is a set that cannot be changed after it is made, and it supports the same `&` and `|` operators. This snippet would work the same with ordinary sets: a list can hold sets, and `==`, `&` and `|` work on them (the snippet run with `set` in place of `frozenset` prints the same output). What a frozenset adds is that it is **hashable** ([lesson 033](../04_python/033_collections_mutation_and_copying.md)): the documentation says it "can therefore be used as a dictionary key or as an element of another set", while an ordinary set "cannot be used as either a dictionary key or as an element of another set". So a collection of events stored as a set of sets, or a dictionary keyed by events, needs frozensets.

<!-- run:051-05 -->
```python
from fractions import Fraction
from itertools import combinations


def all_events(outcomes):
    """Every subset of the outcomes, as a frozenset: the empty event up to the whole space."""
    events = []
    for size in range(len(outcomes) + 1):
        for chosen in combinations(outcomes, size):
            events.append(frozenset(chosen))
    return events


def check_axioms(weights):
    outcomes = sorted(weights)
    events = all_events(outcomes)

    def P(event):
        return sum((weights[w] for w in event), Fraction(0))

    print("weights:", {w: str(weights[w]) for w in outcomes})
    for event in events:
        print(f"  P({sorted(event)}) = {P(event)}")
    print("  number of events:", len(events))
    print("  axiom 1, every P(A) >= 0:", all(P(a) >= 0 for a in events))
    print("  axiom 2, P(omega) = 1:", P(frozenset(outcomes)) == 1)
    pairs = [(a, b) for a in events for b in events if not (a & b)]
    print("  disjoint pairs checked:", len(pairs))
    print("  axiom 3 for two events, P(A | B) = P(A) + P(B):", all(P(a | b) == P(a) + P(b) for a, b in pairs))
    print("  consequence, P(empty) = 0:", P(frozenset()) == 0)


check_axioms({"red": Fraction(1, 2), "green": Fraction(1, 3), "blue": Fraction(1, 6)})
check_axioms({"red": Fraction(1, 5), "green": Fraction(0), "blue": Fraction(4, 5)})

half = Fraction(1, 2)
print("misuse on overlapping events {red, green} and {green, blue}:")
print("  P(first) + P(second) =", Fraction(5, 6) + half, " but P(union) =", Fraction(1, 2) + Fraction(1, 3) + Fraction(1, 6))
```
<!-- out:051-05 -->
```text
weights: {'blue': '1/6', 'green': '1/3', 'red': '1/2'}
  P([]) = 0
  P(['blue']) = 1/6
  P(['green']) = 1/3
  P(['red']) = 1/2
  P(['blue', 'green']) = 1/2
  P(['blue', 'red']) = 2/3
  P(['green', 'red']) = 5/6
  P(['blue', 'green', 'red']) = 1
  number of events: 8
  axiom 1, every P(A) >= 0: True
  axiom 2, P(omega) = 1: True
  disjoint pairs checked: 27
  axiom 3 for two events, P(A | B) = P(A) + P(B): True
  consequence, P(empty) = 0: True
weights: {'blue': '4/5', 'green': '0', 'red': '1/5'}
  P([]) = 0
  P(['blue']) = 4/5
  P(['green']) = 0
  P(['red']) = 1/5
  P(['blue', 'green']) = 4/5
  P(['blue', 'red']) = 1
  P(['green', 'red']) = 1/5
  P(['blue', 'green', 'red']) = 1
  number of events: 8
  axiom 1, every P(A) >= 0: True
  axiom 2, P(omega) = 1: True
  disjoint pairs checked: 27
  axiom 3 for two events, P(A | B) = P(A) + P(B): True
  consequence, P(empty) = 0: True
misuse on overlapping events {red, green} and {green, blue}:
  P(first) + P(second) = 4/3  but P(union) = 1
```

- `all_events` loops over sizes 0, 1, 2, 3. For each size, `combinations` yields the subsets of that size, and each is stored as a `frozenset`. The result has `1 + 3 + 3 + 1 = 8` members.
- Inside `check_axioms`, the inner function `P(event)` adds the weights of the event's members. `sum(..., Fraction(0))` starts the sum at an exact zero, so the empty event returns `Fraction(0)` and prints as `0`.
- The first loop prints the probability of each of the 8 events. Compare the first block of output with the hand list above: the eight values agree.
- `all(P(a) >= 0 for a in events)` is `True` only if every event passes. It is axiom 1 tested on all 8 events.
- `P(frozenset(outcomes)) == 1` is axiom 2.
- `pairs = [(a, b) for a in events for b in events if not (a & b)]` collects every ordered pair of events with an empty intersection. `not (a & b)` is `True` when the intersection is empty, because an empty set counts as false in Python. There are 27 such pairs.
- `all(P(a | b) == P(a) + P(b) for a, b in pairs)` tests additivity on all 27 disjoint pairs.
- The second call uses the weights `1/5, 0, 4/5`. Every check passes again. The axioms are satisfied by both models, so they do not select one. In the second model the event `['green']` has probability 0 and is not empty.
- The last two lines misuse additivity on purpose. `{red, green}` and `{green, blue}` share green. Their probabilities add to `5/6 + 1/2 = 4/3`, but their union is the whole space, with probability 1.

Why 27 disjoint pairs? For an ordered pair of disjoint events, each outcome has three choices: in the first event, in the second, or in neither. Three outcomes give `3 × 3 × 3 = 27` (product rule). The count from the code and the count from the argument agree.

**Common mistake.** Adding event probabilities without checking the weight of the overlap. The snippet's last line shows the result: `4/3`, a number above 1, for an event whose probability is 1. How to notice it: a "probability" above 1 is the alarm, but the mistake also happens silently when the wrong total stays below 1. Before adding, always ask "can both happen in one run?". If they can, the events are not disjoint and axiom 3 does not apply. The repair is the overlap correction two sections below.

**Why a researcher cares.** The axioms are the contract between a model and every formula used on it. The cross-entropy loss, perplexity and sampling in [Chapter 16](../../../tutorial/16_probability_and_information_theory.md) all assume that the model's output is a probability model on the vocabulary. Section 16.11 of that chapter is "A note on attention weights: not probabilities about the data": attention weights are nonnegative and sum to one, so they pass the arithmetic test, but in the chapter's words "nothing was ever sampled from that distribution": no experiment is defined whose outcomes they describe. Passing the axioms makes a list of numbers a valid probability model of *something*; it does not say of what. A researcher asks both questions: does it satisfy the axioms, and what is the experiment?

## Derive complement monotonicity and difference rules

Because Ω is the disjoint union of A and Aᶜ, finite additivity gives

```text
P(Aᶜ) = 1−P(A).
```

Nonnegativity of both terms proves 0≤P(A)≤1. If A⊆B, then B is the disjoint union of A and B\A. Therefore

```text
P(B) = P(A)+P(B\A) ≥ P(A).
```

This property is **monotonicity**: adding possible outcomes cannot reduce an event's probability. It also gives P(B\A)=P(B)−P(A) when A⊆B. Without that inclusion, subtracting probabilities need not represent the probability of a set difference. In general A decomposes into A\B and A∩B, so P(A\B)=P(A)−P(A∩B).

Probabilities outside [0,1] signal an invalid model, arithmetic error, or a quantity mislabeled as probability. A difference between two probabilities can be negative; the rule constrains probabilities themselves, not every expression involving them.

### Step by step: complement, monotonicity and difference

This part takes each rule of the section in turn. Every rule has the same proof shape: cut an event into disjoint pieces, then add. The examples use the 36 ordered pairs of two six-faced dice with weight `1/36` each, so every probability is a count of cells over 36. (The uniform-pair model is examined two sections below; here it is a declared model.)

#### Idea 1: the complement rule and the bound 0 ≤ P(A) ≤ 1

**Say it aloud.** Read `P(Aᶜ) = 1 − P(A)` as "P of A complement equals one minus P of A", meaning "the chance that A does not happen is whatever is left of the total after A's share is removed". Read `0 ≤ P(A) ≤ 1` as "P of A is between zero and one, inclusive".

**How to think about it.**

1. *What two pieces is the space cut into?* A and everything else. Every outcome is in exactly one of them.
2. *Why may I add?* The pieces are disjoint (an outcome cannot be both in A and not in A), so axiom 3 in its finite form applies.
3. *When is the rule useful?* When "not A" is easier to count than A. "At least one six" is awkward; "no six at all" is one product.
4. *What is it not saying?* It does not say `P(A) = 1/2` or that A and `Aᶜ` are equally likely. It only fixes their sum.

**By hand, every step.** The general derivation, then numbers. Let B be "the sum is at least 10".

1. `A ∪ Aᶜ = Ω`. (Every outcome is in A or not in A.)
2. `A ∩ Aᶜ = ∅`. (No outcome is both.)
3. `P(Ω) = P(A) + P(Aᶜ)`. (Finite additivity, allowed by step 2, applied to the union in step 1.)
4. `1 = P(A) + P(Aᶜ)`. (Axiom 2 on the left.)
5. `P(Aᶜ) = 1 − P(A)`. (Subtract `P(A)` from both sides.)
6. `P(Aᶜ) ≥ 0`, so `1 − P(A) ≥ 0`, so `P(A) ≤ 1`. (Axiom 1 for the event `Aᶜ`, then add `P(A)` to both sides.) With axiom 1 for A itself: `0 ≤ P(A) ≤ 1`.

Numbers: the pairs with sum at least 10 are `(4,6), (5,5), (5,6), (6,4), (6,5), (6,6)`: 6 pairs. So `P(B) = 6/36 = 1/6`, and `P(Bᶜ) = 1 − 1/6 = 5/6`. Check by counting directly: `36 − 6 = 30` pairs have a sum below 10, and `30/36 = 5/6`.

#### Idea 2: a subset guarantees monotonicity and the short difference rule

**Say it aloud.** Read `A ⊆ B` as "A is a subset of B", meaning "whenever A occurs, B occurs too". Read `B \ A` as "B without A" or "B minus A", meaning "B occurs and A does not". Read `P(B) = P(A) + P(B \ A) ≥ P(A)` as "P of B equals P of A plus P of B without A, which is at least P of A". Read `P(A \ B) = P(A) − P(A ∩ B)` as "the probability of A without B equals P of A minus the probability of both". Do not read `P(B \ A)` as "P of B minus P of A": the backslash is an operation on sets. That subtraction is valid if A is inside B; more generally, it is valid exactly when `P(A \ B) = 0`, meaning "the part of A outside B has no weight".

**How to think about it.**

1. *What kind of statement is `A ⊆ B`?* A relation between two sets: true or false. It needs no weights.
2. *What two pieces is B cut into?* The part that is A, and the rest of B.
3. *Where is the subset hypothesis used?* In saying "the part of B that is A" is all of A. If A sticks out of B, that part is only `A ∩ B`, and the rule must use `P(A ∩ B)`.
4. *What would break the simple subtraction?* Positive total weight in the part of A outside B. Then `P(B) − P(A)` subtracts weight that was never in B, and the result can even be negative. An outcome of weight zero outside B does not change the subtraction.

Why is zero outside weight the exact condition? Split A into disjoint pieces: `P(A) = P(A ∩ B) + P(A \ B)`. The general difference rule is `P(B \ A) = P(B) − P(A ∩ B)`. Substituting the first equality into `P(B) − P(A)` gives `P(B \ A) − P(A \ B)`. This equals `P(B \ A)` exactly when `P(A \ B) = 0`. For the second colour model above, let `A = {red, green}` and `B = {red}`. A is not inside B, but the extra outcome green has weight 0. Both `P(B \ A) = P(∅) = 0` and `P(B) − P(A) = 1/5 − 1/5 = 0`.

**By hand, every step.** Let A be "the sum is at least 11" and B be "the sum is at least 10".

1. `A = {(5,6), (6,5), (6,6)}`, 3 pairs. `B` has the 6 pairs listed above.
2. Every pair of A is in B, since a sum of at least 11 is also at least 10. So `A ⊆ B`.
3. `B = A ∪ (B \ A)` and the two pieces are disjoint. (Cut B into its A part and the rest.)
4. `P(B) = P(A) + P(B \ A)`. (Finite additivity.)
5. `P(B \ A) ≥ 0`, so `P(B) ≥ P(A)`. (Axiom 1.) In numbers: `6/36 ≥ 3/36`.
6. `P(B \ A) = P(B) − P(A) = 6/36 − 3/36 = 3/36 = 1/12`. (Subtract `P(A)` in step 4.)

Check by listing: `B \ A = {(4,6), (5,5), (6,4)}`, 3 pairs, and `3/36 = 1/12`.

Now drop the subset hypothesis. Let C be "at least one die shows six". C has 11 pairs: six with a first die of 6, six with a second die of 6, and `(6,6)` counted in both, so `6 + 6 − 1 = 11`.

1. Is `C ⊆ B`? No: `(1,6)` contains a six, so it belongs to C, but its sum is `1 + 6 = 7 < 10`, so it is outside B. Its positive weight would be subtracted even though it was never in B.
2. `B \ C = {(5,5)}`: 1 pair. So `P(B \ C) = 1/36`.
3. The subtraction `P(B) − P(C) = 6/36 − 11/36 = −5/36` is negative. It is not the probability of any event.
4. The general rule: `B = (B \ C) ∪ (B ∩ C)`, disjoint pieces, so `P(B \ C) = P(B) − P(B ∩ C)`. Here `B ∩ C` is B without `(5,5)`: 5 pairs. `6/36 − 5/36 = 1/36`. It agrees with step 2.

**In Python, line by line.** Plain Python sets and exact fractions. The operator `<=` between two sets is the subset test.

<!-- run:051-06 -->
```python
from fractions import Fraction

omega = {(first, second) for first in range(1, 7) for second in range(1, 7)}


def P(event):
    return Fraction(len(event), len(omega))


A = {w for w in omega if sum(w) >= 11}
B = {w for w in omega if sum(w) >= 10}
C = {w for w in omega if 6 in w}

print("A = sum at least 11:", sorted(A))
print("B = sum at least 10:", sorted(B))
print("P(A) =", P(A), " P(B) =", P(B), " P(C) =", P(C))

print("complement: P(not B) =", P(omega - B), " and 1 - P(B) =", 1 - P(B))
print("A is a subset of B:", A <= B)
print("monotone: P(A) <= P(B):", P(A) <= P(B))
print("B without A:", sorted(B - A))
print("P(B without A) =", P(B - A), " and P(B) - P(A) =", P(B) - P(A))

print("C is a subset of B:", C <= B)
print("B without C:", sorted(B - C))
print("true P(B without C) =", P(B - C))
print("wrong rule P(B) - P(C) =", P(B) - P(C))
print("right rule P(B) - P(B and C) =", P(B) - P(B & C))
```
<!-- out:051-06 -->
```text
A = sum at least 11: [(5, 6), (6, 5), (6, 6)]
B = sum at least 10: [(4, 6), (5, 5), (5, 6), (6, 4), (6, 5), (6, 6)]
P(A) = 1/12  P(B) = 1/6  P(C) = 11/36
complement: P(not B) = 5/6  and 1 - P(B) = 5/6
A is a subset of B: True
monotone: P(A) <= P(B): True
B without A: [(4, 6), (5, 5), (6, 4)]
P(B without A) = 1/12  and P(B) - P(A) = 1/12
C is a subset of B: False
B without C: [(5, 5)]
true P(B without C) = 1/36
wrong rule P(B) - P(C) = -5/36
right rule P(B) - P(B and C) = 1/36
```

- `omega = {(first, second) for first in range(1, 7) for second in range(1, 7)}` builds the 36 ordered pairs as tuples. `range(1, 7)` yields 1 through 6: a range stops before its end value.
- `def P(event): return Fraction(len(event), len(omega))` is the uniform model: the count of the event over the count of the space. This function is correct only because every pair has the same weight.
- `A = {w for w in omega if sum(w) >= 11}` keeps the pairs whose two faces add to at least 11. `sum(w)` adds the two numbers of the tuple.
- `C = {w for w in omega if 6 in w}` keeps the pairs that contain a 6 in either position.
- `omega - B` is the complement of B. The output shows `P(not B)` and `1 - P(B)` are both `5/6`.
- `A <= B` prints `True`: A is a subset of B. `P(A) <= P(B)` is the comparison of two fractions; the same symbol means "subset" between sets and "less than or equal" between numbers.
- `B - A` is the set difference. Its probability `1/12` equals `P(B) - P(A)`.
- `C <= B` prints `False`: subtracting all of C would remove some positive weight outside B. The next lines show the true value `1/36`, the wrong subtraction `-5/36`, and the correct rule `P(B) - P(B & C) = 1/36`.

**Picture.** Look at the left panel first. Each small square is one ordered pair; the row is the first die and the column is the second. The six dotted squares in the lower right corner are B. Everything else, 30 squares, is "not B". In the middle panel the three cross-hatched squares are A; they lie inside B, and the three squares of B that remain dotted are `B \ A`. In the right panel the blue striped squares are C alone, the cross-hatched ones are in both B and C, and one dotted square, `(5,5)`, is in B alone. Conclude from the right panel that C is not inside B and B is not inside C, so neither probability may be subtracted from the other to get a difference.

![Three six by six grids of dice pairs. Left: six cells marked B in the lower right corner. Middle: three of those cells marked A, the other three marked B. Right: eleven cells of the last row and last column marked C, five of them also in B, and the single cell five-five marked B only](../../figures/051_set_rules.png)

**Common mistake.** Writing `P(B \ C) = P(B) − P(C)` without checking that C is inside B. The snippet prints the result: `-5/36`. A negative value announces itself. The dangerous case is when the wrong subtraction happens to be positive; for example `P(C) − P(B) = 11/36 − 6/36 = 5/36`, while the true `P(C \ B)` is `6/36`, because only 5 of B's 6 pairs are in C. How to notice: before subtracting, test the subset relation. The repair: always subtract the intersection, `P(A \ B) = P(A) − P(A ∩ B)`; when `B ⊆ A` the intersection is B and the short form returns.

**Why a researcher cares.** "Accuracy is one minus the error rate" is the complement rule applied to the event "the prediction is correct". [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md), "What are we measuring, and how uncertain is it?", treats such a rate as a measurement on sampled items. Monotonicity is the check behind every "at least as often" claim: if every example a model gets right under a strict scoring rule is also right under a lenient rule, the strict score cannot be higher. When a results table shows a strict metric above its lenient version, monotonicity says there is a bug in the scoring code or the two numbers were computed on different sets of examples. The difference rule is how you compute "right under the lenient rule but wrong under the strict one", and containment guarantees that plain subtraction is valid.

## Overlapping events need an overlap correction

Split A∪B into the disjoint pieces A\B, A∩B, and B\A. Applying finite additivity to those pieces and to each original event gives

```text
P(A∪B) = P(A)+P(B)−P(A∩B).
```

Adding P(A)+P(B) counted their intersection twice. The subtraction corrects the double count. If the events are disjoint, the intersection has probability zero and the simpler sum rule applies. The converse need not hold when the intersection contains zero-weight outcomes: zero intersection probability is weaker than an empty intersection.

Since intersection probabilities are nonnegative,

```text
P(A∪B) ≤ P(A)+P(B).
```

Applying this inequality repeatedly yields the finite **union bound** P(∪_{i=1}^m A_i)≤Σ_{i=1}^m P(A_i). It needs no assumption of independence and can be loose. Combine it with the upper bound one when the sum exceeds one. For example, knowing ten events each have probability at most 1/100 only gives an upper bound 1/10 on at least one occurring; it does not determine the actual probability.

The overlap also has a lower bound. Since P(A∪B)≤1, the identity gives P(A∩B)≥P(A)+P(B)−1. Together with monotonicity,

```text
max(0,P(A)+P(B)−1) ≤ P(A∩B) ≤ min(P(A),P(B)).
```

**A term for the text below.** A **marginal probability** here is the probability of one event taken by itself, `P(A)` or `P(B)`, as opposed to a probability involving both, such as `P(A ∩ B)`.

If P(A)=3/4 and P(B)=2/3, their overlap must be at least 5/12 and at most 2/3. The two marginal probabilities alone do not specify an exact overlap.

### Step by step: the overlap correction

This part derives the union formula with every piece named, checks it by counting dice pairs, and then slows down the three inequalities at the end of the section.

#### Idea 1: the union of two overlapping events

**Say it aloud.** Read `P(A ∪ B) = P(A) + P(B) − P(A ∩ B)` as "P of A union B equals P of A plus P of B minus P of A intersect B". By meaning: "the chance that at least one occurs is the sum of the two chances, minus the chance of both, which the sum counted twice". This formula is often called inclusion–exclusion for two events. Do not say "the probability of A or B is the probability of A plus the probability of B": that sentence needs the condition `P(A ∩ B) = 0`. Disjoint events guarantee this condition, but a nonempty intersection can also have zero weight.

**How to think about it.**

1. *Which disjoint pieces make up the union?* Three: A only (`A \ B`), both (`A ∩ B`), and B only (`B \ A`). Every outcome of the union is in exactly one.
2. *Which pieces make up A?* A only, and both. *Which make up B?* B only, and both.
3. *What does `P(A) + P(B)` count?* A only, both, B only, and both again. The piece "both" appears twice.
4. *What is the repair?* Subtract one copy of "both".
5. *What is the smallest example?* The two-coin events from the first section: `|A ∪ B| = 3` and `2 + 2 − 1 = 3`.

**By hand, every step.** The derivation in symbols, then with the dice. Let A be "at least one six" and B be "the sum is at least 10".

1. `A ∪ B = (A \ B) ∪ (A ∩ B) ∪ (B \ A)`, three pairwise disjoint pieces. (Sort each outcome of the union by which of A and B it belongs to.)
2. `P(A ∪ B) = P(A \ B) + P(A ∩ B) + P(B \ A)`. (Finite additivity on step 1.)
3. `P(A) = P(A \ B) + P(A ∩ B)`. (A is the disjoint union of its two pieces.)
4. `P(B) = P(B \ A) + P(A ∩ B)`. (The same for B.)
5. Add steps 3 and 4: `P(A) + P(B) = P(A \ B) + P(B \ A) + 2·P(A ∩ B)`.
6. Compare with step 2: the right side of step 5 is `P(A ∪ B) + P(A ∩ B)`. So `P(A) + P(B) = P(A ∪ B) + P(A ∩ B)`.
7. Subtract `P(A ∩ B)` from both sides: `P(A ∪ B) = P(A) + P(B) − P(A ∩ B)`.

With the dice:

1. `|A| = 11` (found in the previous part). `|B| = 6`.
2. `A ∩ B`: the pairs of B that contain a six are `(4,6), (5,6), (6,4), (6,5), (6,6)`. That is 5 pairs.
3. A only: `11 − 5 = 6` pairs. B only: `6 − 5 = 1` pair, `(5,5)`.
4. Union by pieces: `6 + 5 + 1 = 12` pairs.
5. Union by the formula: `11 + 6 − 5 = 12` pairs. The two agree.
6. `P(A ∪ B) = 12/36 = 1/3`. In fractions throughout: `11/36 + 6/36 − 5/36 = 12/36 = 1/3`.

Check by a different route: the complement. "Neither" means no six and a sum below 10. There are `5 × 5 = 25` pairs with no six, and one of them, `(5,5)`, has a sum of 10. So `25 − 1 = 24` pairs are in neither event, and `36 − 24 = 12` are in the union.

These are the numbers printed by the code in the original "Translation practice" section of this lesson (`A 11`, `B 6`, `both 5`, `either 12`).

Check the zero-weight boundary too. In the second colour model of snippet 051-05, let `A = {red, green}` and `B = {green, blue}`. Their intersection is `{green}`, which is nonempty but has probability 0. Their union is the whole space, so `P(A ∪ B) = 1 = 1/5 + 4/5 = P(A) + P(B)`. The union formula says a plain sum is exact when the overlap has zero probability, even if it contains an outcome.

**Picture.** Look first at the legend under the grid: four kinds of cell, each with its own colour and its own hatch pattern, and a count beside each. Blue stripes are A only (6 cells: a six, but a sum below 10). Green cross-hatching is both (5 cells). Orange dots are B only (1 cell). Plain cells are neither (24). Now count along the last row and the last column: that is all of A, 11 cells, and the corner cell `(6,6)` belongs to both the row and the column, which is why A has 11 cells and not 12. The title carries the arithmetic. Conclude that the green cells are the ones that `|A| + |B|` counts twice.

![The six by six grid of dice pairs. Cells with a six and a sum below ten are striped blue, cells with a six and a sum of at least ten are cross-hatched green, the cell five-five is dotted orange, and the remaining twenty-four cells are plain](../../figures/051_dice_events.png)

**Moving picture.** [Events as regions of a sample space](../../viz/pages/051_events_as_regions.html) Count the 36 equally likely dice pairs and remove the 5 overlap cells counted twice in 11 + 6. Then follow a fixed trial record whose frequency changes while P(at least one six) stays 11/36. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a trial-count slider, 2 questions to answer before you look, and a Python program that prints the same numbers. Count the cells in each event and in their intersection before adding their probabilities.

#### Idea 2: three inequalities that need no further information

**Say it aloud.** Read `P(A ∪ B) ≤ P(A) + P(B)` as "the probability of the union is at most the sum of the probabilities". This is the **union bound**. Read `max(0, P(A) + P(B) − 1) ≤ P(A ∩ B) ≤ min(P(A), P(B))` as "the probability of both lies between the larger of zero and P of A plus P of B minus one, and the smaller of P of A and P of B". Here `max` picks the larger of its two inputs and `min` the smaller. By meaning: "two events that together claim more than the whole must overlap by at least the excess; and an overlap can never be larger than either event". Read the original text's last sentence about "the two marginal probabilities" as "knowing `P(A)` and `P(B)` alone does not fix `P(A ∩ B)`".

**How to think about it.**

1. *What kind of statement is a bound?* An inequality that holds whatever the overlap is. It gives a range, not a value.
2. *Why is the union bound true?* The formula subtracts `P(A ∩ B)`, which is nonnegative. Dropping a subtraction of a nonnegative number can only make the right side larger or leave it equal.
3. *Why the lower bound on the overlap?* Rearrange the formula: `P(A ∩ B) = P(A) + P(B) − P(A ∪ B)`. The union is at most 1, so the overlap is at least `P(A) + P(B) − 1`. It is also at least 0. Take whichever is larger.
4. *Why the upper bound?* `A ∩ B` is a subset of A and of B, so monotonicity gives `P(A ∩ B) ≤ P(A)` and `P(A ∩ B) ≤ P(B)`.
5. *What is it not saying?* It does not say what the overlap is. Every value in the range is possible for some pair of events. The union bound uses no independence and no other assumption.

**By hand, every step.** `P(A) = 3/4` and `P(B) = 2/3`.

1. Common denominator 12: `3/4 = 9/12` and `2/3 = 8/12`.
2. `P(A) + P(B) − 1 = 9/12 + 8/12 − 12/12 = 5/12`. (Add, then subtract.)
3. `max(0, 5/12) = 5/12`. (5/12 is positive.) This is the lower bound.
4. `min(9/12, 8/12) = 8/12 = 2/3`. This is the upper bound.
5. So `5/12 ≤ P(A ∩ B) ≤ 2/3`.

Check by building examples. Take 12 equally likely outcomes; A is 9 of them and B is 8 of them. The 3 outcomes outside A can hold at most 3 of B's 8, so at least 5 of B's outcomes are inside A: overlap at least `5/12`. If all 8 of B's outcomes are inside A, the overlap is `8/12 = 2/3`. The snippet below tries every possible B and finds overlaps of exactly 5, 6, 7 and 8 outcomes, and no others.

The union bound with ten events: if each of ten events has probability at most `1/100`, then `P(at least one) ≤ 10 × 1/100 = 1/10`. How small can the actual value be? With "at most `1/100`" it can be 0: ten copies of the empty event satisfy the condition, and their union is empty. If each event has probability exactly `1/100`, the value lies between `1/100` and `1/10`. It is at least `1/100` by monotonicity, because the union contains `A₁`. It equals `1/100` when all ten are the same event, and `1/10` when they are pairwise disjoint.

**In Python, line by line.** Plain Python. The first half counts the dice pieces. The second half tries all `495` ways to choose 8 outcomes out of 12 for B (`combinations` from the standard library) and records how large the overlap with a fixed A is.

<!-- run:051-07 -->
```python
from fractions import Fraction
from itertools import combinations

omega = {(first, second) for first in range(1, 7) for second in range(1, 7)}
A = {w for w in omega if 6 in w}
B = {w for w in omega if sum(w) >= 10}

only_a, both, only_b = A - B, A & B, B - A
print("sizes: A", len(A), " B", len(B))
print("pieces: A only", len(only_a), " both", len(both), " B only", len(only_b))
print("union counted directly:", len(A | B))
print("three pieces added:", len(only_a) + len(both) + len(only_b))
print("|A| + |B| counts 'both' twice:", len(A) + len(B))
print("|A| + |B| - |both|:", len(A) + len(B) - len(both))
print("P(A or B) =", Fraction(len(A | B), 36), " union bound P(A) + P(B) =", Fraction(len(A) + len(B), 36))

print("How large can an overlap be? 12 equally likely outcomes, |A| = 9, |B| = 8.")
space = range(12)
a = set(range(9))
overlap_sizes = {}
for chosen in combinations(space, 8):
    size = len(a & set(chosen))
    overlap_sizes[size] = overlap_sizes.get(size, 0) + 1
for size in sorted(overlap_sizes):
    print(f"  overlap of {size} outcomes, probability {Fraction(size, 12)}: {overlap_sizes[size]} choices of B")
print("lower bound max(0, 3/4 + 2/3 - 1) =", max(Fraction(0), Fraction(3, 4) + Fraction(2, 3) - 1))
print("upper bound min(3/4, 2/3) =", min(Fraction(3, 4), Fraction(2, 3)))
```
<!-- out:051-07 -->
```text
sizes: A 11  B 6
pieces: A only 6  both 5  B only 1
union counted directly: 12
three pieces added: 12
|A| + |B| counts 'both' twice: 17
|A| + |B| - |both|: 12
P(A or B) = 1/3  union bound P(A) + P(B) = 17/36
How large can an overlap be? 12 equally likely outcomes, |A| = 9, |B| = 8.
  overlap of 5 outcomes, probability 5/12: 126 choices of B
  overlap of 6 outcomes, probability 1/2: 252 choices of B
  overlap of 7 outcomes, probability 7/12: 108 choices of B
  overlap of 8 outcomes, probability 2/3: 9 choices of B
lower bound max(0, 3/4 + 2/3 - 1) = 5/12
upper bound min(3/4, 2/3) = 2/3
```

- `only_a, both, only_b = A - B, A & B, B - A` computes the three disjoint pieces and gives each a name in one statement.
- `len(A | B)` counts the union directly: 12. The next line adds the three pieces: 12.
- `len(A) + len(B)` is 17. It is too large by exactly the 5 pairs in `both`.
- The line with `Fraction` prints `P(A or B) = 1/3` and the union bound `17/36`. The bound holds (`1/3 = 12/36 ≤ 17/36`) and is not tight.
- `space = range(12)` stands for 12 equally likely outcomes named 0 to 11. `a = set(range(9))` is an event with 9 of them.
- `for chosen in combinations(space, 8):` visits each of the 495 possible events B with 8 outcomes. `len(a & set(chosen))` is the size of the overlap.
- `overlap_sizes[size] = overlap_sizes.get(size, 0) + 1` counts how many choices of B give each overlap size. `dict.get(key, 0)` returns the stored count, or 0 if the key is new.
- The output lists four overlap sizes, 5 to 8, with probabilities `5/12` to `2/3`. The counts `126 + 252 + 108 + 9 = 495` account for every choice.
- The last two lines compute the bounds from the formulas: `5/12` and `2/3`. They match the smallest and largest overlaps found by trying everything.

**Common mistake.** Adding the probabilities of two events that can both happen. Here it gives `11/36 + 6/36 = 17/36` for "at least one six or a sum of at least 10"; the correct value is `12/36`. The snippet prints both numbers. How to notice: list one outcome that is in both events; `(6,6)` is. Here that outcome has positive weight, so a plain sum is too large. In general, the sum is too large exactly when the intersection has positive probability. The repair is to subtract `P(A ∩ B)`, or to compute the complement.

**Why a researcher cares.** The union bound is how a guarantee about one thing becomes a guarantee about many things at once. [Lesson 074](../09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) uses it to bound the chance that *any* hypothesis in a finite class has a misleading training error, by adding the chances for each hypothesis. The same reasoning applies when you evaluate many checkpoints or many hyperparameter settings on one test set: if each comparison has a small chance of a misleading result, the chance that at least one is misleading is at most the sum, and that sum grows with the number of comparisons. A researcher who forgets this reports the best of fifty runs as if it were the only run. The overlap bounds answer a different practical question: if model X is right on 75 percent of a test set and model Y on two thirds, they must both be right on at least five twelfths of it, and nothing more can be said without the per-example results.

## Uniform counting works only at the declared resolution

A finite probability model is **uniform** when all N=|Ω| outcomes have the same weight. Normalization forces that weight to be 1/N, giving P(A)=|A|/|Ω|. The symbol |A| here counts elements; it is not an absolute value of an event. Uniformity is an additional assumption, not a synonym for uncertainty.

For two distinguishable six-faced dice, take ordered outcomes (i,j) with i,j∈{1,…,6}. In the uniform-pair model all 36 outcomes have weight 1/36. The six ordered outcomes summing to seven give probability 1/6. The single ordered outcome summing to two gives probability 1/36. Although the possible sums are 2 through 12, the eleven sums are not equally weighted.

Why 36 equally likely pairs? It is the joint model specified here. The statement that each die alone has six equally likely faces would not establish it. For example, a device could always return two matching faces with probabilities 1/6 each. Each individual face observation would then be uniform, but only the six diagonal pairs would have positive weight. Independence will provide one way to justify the uniform-pair model in the next lesson.

Grouping a sample space induces probabilities by summing its weights. More formally, if a map r sends each original outcome ω to a recorded value r(ω), then the probability of recorded value z is P({ω:r(ω)=z}). Equal weights before grouping become equal weights afterward only when the groups have equal total weight. This map will later become a random variable; for now its inverse image simply identifies which outcomes produced a recorded value.

### Step by step: uniform counting, grouping, and the first simulation

This part slows down the formula `P(A) = |A|/|Ω|`, shows what grouping does to equal weights, builds the counterexample with matching faces, and then checks an exact answer by simulation for the first time.

#### Idea 1: equal weights turn probability into counting

**Say it aloud.** Read `N = |Ω|` as "N equals the size of omega", the number of outcomes. Read `P(A) = |A|/|Ω|` as "P of A equals the size of A over the size of omega", meaning "the number of outcomes in the event divided by the number of outcomes in all". The bars here mean "number of elements". Do not read `|A|` as "the absolute value of A": an event is a set, and a set has no absolute value. Say "uniform over the 36 ordered pairs", naming what the equal weights are on. "Uniform" alone is incomplete.

**How to think about it.**

1. *What is being assumed?* That every one of the N outcomes has the same weight. This is a statement about the model, to be justified by a symmetry or a mechanism, or declared.
2. *What does normalization force?* If each weight is `w` and there are N of them, `N·w = 1`, so `w = 1/N`.
3. *What does P(A) become?* A sum of `|A|` copies of `1/N`, which is `|A|/N`.
4. *What would break it?* Unequal weights. Then counting outcomes gives a wrong answer, and you must add weights instead.
5. *What is it not saying?* "I do not know which outcome will occur" does not make the outcomes equally likely. Uncertainty and uniformity are different things.

**By hand, every step.** The probability that two dice sum to seven, in the uniform-pair model.

1. `|Ω| = 6 × 6 = 36` ordered pairs. (Product rule.)
2. Each pair has weight `1/36`. (Uniform model and normalization.)
3. List the pairs `(i, j)` with `i + j = 7`. Let i run from 1 to 6 and solve for j: `(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)`. For each i there is exactly one j, and it is between 1 and 6. (Systematic listing.)
4. `|A| = 6`.
5. `P(A) = 6/36`. (Count over count.)
6. `= 1/6`. (Divide numerator and denominator by 6.)

The same listing for every sum. For a sum `s` from 2 to 7, i can be 1 up to `s − 1`: that is `s − 1` pairs. For a sum from 8 to 12, i can be `s − 6` up to 6: that is `13 − s` pairs. So the counts are `1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1`.

Check: `1+2+3+4+5+6 = 21` and `5+4+3+2+1 = 15`, and `21 + 15 = 36`. Every pair has been assigned to exactly one sum.

#### Idea 2: grouping adds weights; uniformity depends on group totals

**Say it aloud.** Read `P({ω : r(ω) = z})` as "the probability of the set of outcomes omega such that r of omega equals z". By meaning: "the total weight of all the outcomes that get recorded as z". The colon inside the braces is read "such that". The function `r` is the recording rule; for the dice sum, `r((i, j)) = i + j`.

**How to think about it.**

1. *What kind of object is `r`?* A function from outcomes to recorded values. It can send several outcomes to the same value.
2. *What is `{ω : r(ω) = z}`?* An event: the set of all outcomes that `r` sends to `z`. It is called the inverse image of `z`.
3. *How do I get the probability of a recorded value?* Add the weights of its inverse image.
4. *When do equal weights stay equal?* Only when every group has the same total weight. For the sum of two dice the groups have 1 to 6 pairs, so they do not.
5. *What is this not saying?* A recorded value is not "less real" than an outcome. It is a coarser description of the same experiment, with weights that must be computed, not assumed.

**By hand, every step.** The model with matching faces, from the section: weight `1/6` on each of `(1,1), (2,2), …, (6,6)` and weight 0 on the other 30 pairs.

1. Valid model? All weights are nonnegative, and `6 × 1/6 + 30 × 0 = 1`. Yes.
2. Probability that the first die shows 3: add the weights of the six pairs `(3,1), …, (3,6)`. Only `(3,3)` has positive weight. Total: `1/6`. The same holds for every face, so the first die alone is uniform.
3. Probability that the second die shows 3: add the weights of `(1,3), …, (6,3)`. Only `(3,3)` counts. Total: `1/6`. The second die alone is uniform too.
4. Probability of equal faces: the six diagonal pairs, `6 × 1/6 = 1`. In the uniform-pair model it is `6 × 1/36 = 1/6`.
5. Probability of a sum of seven: none of `(1,6), …, (6,1)` is on the diagonal, so the total is `0`. In the uniform-pair model it is `1/6`.

So two models agree on each die by itself and disagree completely on the pair. The behaviour of each part does not determine the behaviour of the whole.

**In Python, line by line.** Plain Python with exact fractions. The function `grouped` is the recording rule made into code. A `lambda` is a short function written in place: `lambda w: w[0] + w[1]` takes a pair `w` and returns the sum of its two entries.

<!-- run:051-08 -->
```python
from fractions import Fraction

omega = [(first, second) for first in range(1, 7) for second in range(1, 7)]
uniform = {w: Fraction(1, 36) for w in omega}
diagonal = {w: (Fraction(1, 6) if w[0] == w[1] else Fraction(0)) for w in omega}


def grouped(weights, record):
    """Add the weight of every outcome to the group named by record(outcome)."""
    groups = {}
    for outcome, weight in weights.items():
        value = record(outcome)
        groups[value] = groups.get(value, Fraction(0)) + weight
    return groups


sums = grouped(uniform, lambda w: w[0] + w[1])
print("uniform pairs, grouped by sum:")
for value in sorted(sums):
    count = int(sums[value] * 36)
    print(f"  sum {value:>2}: {count} pairs  {'#' * count:<6}  probability {sums[value]}")
print("  total", sum(sums.values()), " groups", len(sums), " equal weights would be", Fraction(1, len(sums)))

for name, model in (("uniform pairs", uniform), ("diagonal pairs", diagonal)):
    first = grouped(model, lambda w: w[0])
    second = grouped(model, lambda w: w[1])
    equal = grouped(model, lambda w: w[0] == w[1])
    seven = grouped(model, lambda w: w[0] + w[1] == 7)
    print(name)
    print("  first face :", [str(first[f]) for f in range(1, 7)])
    print("  second face:", [str(second[f]) for f in range(1, 7)])
    print("  P(equal faces) =", equal.get(True, Fraction(0)), "  P(sum is 7) =", seven.get(True, Fraction(0)))
```
<!-- out:051-08 -->
```text
uniform pairs, grouped by sum:
  sum  2: 1 pairs  #       probability 1/36
  sum  3: 2 pairs  ##      probability 1/18
  sum  4: 3 pairs  ###     probability 1/12
  sum  5: 4 pairs  ####    probability 1/9
  sum  6: 5 pairs  #####   probability 5/36
  sum  7: 6 pairs  ######  probability 1/6
  sum  8: 5 pairs  #####   probability 5/36
  sum  9: 4 pairs  ####    probability 1/9
  sum 10: 3 pairs  ###     probability 1/12
  sum 11: 2 pairs  ##      probability 1/18
  sum 12: 1 pairs  #       probability 1/36
  total 1  groups 11  equal weights would be 1/11
uniform pairs
  first face : ['1/6', '1/6', '1/6', '1/6', '1/6', '1/6']
  second face: ['1/6', '1/6', '1/6', '1/6', '1/6', '1/6']
  P(equal faces) = 1/6   P(sum is 7) = 1/6
diagonal pairs
  first face : ['1/6', '1/6', '1/6', '1/6', '1/6', '1/6']
  second face: ['1/6', '1/6', '1/6', '1/6', '1/6', '1/6']
  P(equal faces) = 1   P(sum is 7) = 0
```

- `omega = [...]` is the list of 36 pairs. `uniform = {w: Fraction(1, 36) for w in omega}` is a dictionary giving every pair the weight `1/36`.
- `diagonal = {w: (Fraction(1, 6) if w[0] == w[1] else Fraction(0)) for w in omega}` gives weight `1/6` to a pair when its two entries are equal and 0 otherwise. The form `x if condition else y` is an expression that picks one of two values.
- In `grouped`, `value = record(outcome)` applies the recording rule. `groups[value] = groups.get(value, Fraction(0)) + weight` adds the outcome's weight to the running total of its group.
- `sums = grouped(uniform, lambda w: w[0] + w[1])` groups the uniform model by the sum of the faces.
- In the print loop, `count = int(sums[value] * 36)` turns the probability back into a number of pairs, and `'#' * count` draws that many marks. The fractions print in lowest terms: `2/36` appears as `1/18`, `3/36` as `1/12`, `4/36` as `1/9`, `6/36` as `1/6`.
- The line after the loop prints the total (1), the number of groups (11) and what equal weights on the groups would be (`1/11`). No group has that weight.
- The last loop groups each model four more ways: by first face, by second face, and by two yes-or-no questions. `equal.get(True, Fraction(0))` reads the weight of the group where the answer was yes, or 0 if no outcome landed there.
- Both models print six `1/6` values for each single die. They differ in the last line: equal faces `1/6` against `1`, and a sum of seven `1/6` against `0`.

**Picture.** Look at the left panel first. It is the same 36-cell grid, but each cell now shows its sum. The six hatched cells on the diagonal from lower left to upper right all show 7. Each other diagonal in that direction holds one sum, and the diagonals get shorter toward the corners. The right panel counts the cells for each sum: the horizontal axis is the sum and the vertical axis is the number of pairs, with the probability written above each bar. The dashed line shows the height that every bar would need to have if the eleven sums were equally likely. Only the bars for 4 and 10 come close, and none equals it. Conclude that the unequal bars are a consequence of equal cells, not a contradiction of them.

![Left: the six by six dice grid with each cell labelled by its sum and the six cells summing to seven hatched. Right: a bar chart of the number of pairs for each sum from two to twelve, rising from one to six and falling back to one, with a dashed line at the height one eleventh of thirty-six](../../figures/051_dice_sums.png)

**Common mistake.** "There are eleven possible sums, so each has probability 1/11." The snippet prints both numbers: `equal weights would be 1/11`, while the model gives a sum of seven `1/6` and a sum of two `1/36`. The wrong answer for seven is too small by a factor of `(1/6)/(1/11) = 11/6`. How to notice: ask whether the things you counted are outcomes with justified equal weights, or labels on groups of outcomes. The repair: go down to the level where the weights are known, and add.

#### Idea 3: checking an exact answer by simulation

A **simulation** runs the experiment many times inside the computer and counts how often the event occurs. Python's `random` module produces numbers that behave like random draws but come from a fixed calculation, started from a number called the **seed**. The same seed gives the same sequence every time, on every run. Such numbers are called **pseudo-random**. Fixing the seed makes a simulation repeatable: you and this lesson get the same output.

A simulation does not return the model probability. It returns a frequency in one record, and the frequency misses the probability by a **sampling error**. To judge whether a miss is ordinary or a sign of a bug, you need a yardstick for the size of ordinary misses. This lesson uses the following one, stated here and derived later.

> For N trials that do not influence one another, each with probability p for the event, the frequency typically differs from p by about `√(p(1 − p)/N)`.

Lesson 056 derives the `p(1 − p)` for one trial and lesson 058 derives the division by `√N`. Until then, treat it as a measuring tool whose behaviour you can test: the investigation near the end of this lesson measures it and finds that 383 to 391 of every 400 simulated frequencies land within two yardsticks of p.

**Say it aloud.** Read `√(p(1 − p)/N)` as "the square root of the whole fraction: p times the quantity one minus p, all divided by N". The square root covers N too. Do not say "the square root of p times one minus p, over N": that is heard as `√(p(1 − p))/N`, with N outside the root. That expression would make four times as many trials divide the yardstick by 4, when the true yardstick is divided by `√4 = 2` (for `p = 1/6`: 0.001964 at `N = 36000` and 0.000982 at `N = 144000`). By meaning: "the typical size of the gap between a frequency from N trials and the probability". Say "the simulated frequency is 0.16522; the model probability is 0.16667; the difference is 0.74 yardsticks". Do not say "the simulation proves the probability is one sixth": a simulation can expose a wrong answer, and it can fail to expose one; it proves nothing exactly.

**How to think about it.**

1. *What is random and what is fixed?* With a fixed seed, nothing is random: the program is an ordinary calculation. The seed selects which pseudo-random record you get.
2. *What are the units?* The frequency and the yardstick are both shares, with no unit.
3. *How does the yardstick change with N?* N is under a square root, so four times as many trials halve it. One hundred times as many trials divide it by ten.
4. *How do I read the result?* For `N ≥ 1` and `0 < p < 1`, divide the error by the yardstick. A value between −2 and 2 is ordinary. For these dice simulations with many expected successes and failures, a value of 5 or more in size, in either direction (at least 5 or at most −5), is strong evidence that the exact answer, the simulation code or the model is wrong. It is not proof, because a correct simulation can produce a large miss, very rarely. A frequency of 0.15 against `p = 1/6` with a yardstick of 0.00196 is `(0.15 − 0.16667)/0.00196 ≈ −8.5` yardsticks: as alarming as +8.5.
5. *What happens at the boundary?* If `p = 0` or `p = 1`, the yardstick is 0. Division by it is undefined, even when the error is also 0. Under these models the frequency equals p with probability one, so compare it with p directly. A nonzero error then points to a wrong model or an implementation problem. With `N = 0`, neither a frequency nor this yardstick is defined.
6. *What would break the yardstick?* Trials that influence each other, or a p that changes from trial to trial.

**By hand, every step.** The yardstick for `p = 1/6` and `N = 36000`.

1. `1 − p = 5/6`. (Complement.)
2. `p(1 − p) = 1/6 × 5/6 = 5/36`. (Multiply numerators and denominators.)
3. `p(1 − p)/N = (5/36)/36000 = 5/1296000 = 1/259200`. (Divide by N; then divide numerator and denominator by 5.)
4. `√(1/259200) = 1/√259200`. Since `509² = 259081` and `510² = 260100`, the root of 259200 is a little above 509. So the yardstick is a little below `1/509 ≈ 0.001965`. (Square root, [lesson 006](../01_foundations/006_powers_roots_and_scale.md).) The snippet prints `0.00196`.
5. Expected number of sevens if the frequency were exactly p: `36000 × 1/6 = 6000`. One yardstick in counts is `36000 × 0.00196 ≈ 71` sevens. So counts between about `6000 − 142` and `6000 + 142` are ordinary.

**In Python, line by line.** Plain Python first. `random.Random(seed)` makes a generator object with its own seed; `rng.randint(1, 6)` returns a whole number from 1 to 6 with both ends included.

<!-- run:051-09 -->
```python
import math
import random
from fractions import Fraction

rng = random.Random(20261208)
trials = 36000
sevens = 0
for trial in range(trials):
    first = rng.randint(1, 6)
    second = rng.randint(1, 6)
    if first + second == 7:
        sevens = sevens + 1
    if trial < 5:
        print("trial", trial, "rolled", (first, second), "sum", first + second)

exact = Fraction(6, 36)
frequency = Fraction(sevens, trials)
p = float(exact)
yardstick = math.sqrt(p * (1 - p) / trials)
error = float(frequency) - p
print("sevens:", sevens, "of", trials)
print("frequency:", frequency, "=", round(float(frequency), 5))
print("model probability:", exact, "=", round(p, 5))
print("error (frequency - probability):", round(error, 5))
print("typical sampling error sqrt(p(1-p)/N):", round(yardstick, 5))
print("error measured in yardsticks:", round(error / yardstick, 2))
```
<!-- out:051-09 -->
```text
trial 0 rolled (5, 2) sum 7
trial 1 rolled (6, 1) sum 7
trial 2 rolled (5, 6) sum 11
trial 3 rolled (3, 3) sum 6
trial 4 rolled (1, 5) sum 6
sevens: 5948 of 36000
frequency: 1487/9000 = 0.16522
model probability: 1/6 = 0.16667
error (frequency - probability): -0.00144
typical sampling error sqrt(p(1-p)/N): 0.00196
error measured in yardsticks: -0.74
```

- `rng = random.Random(20261208)` creates the generator and fixes its seed. Say: "r n g is a random generator seeded with the number 20261208."
- `trials = 36000` is N. `sevens = 0` starts the count.
- `for trial in range(trials):` runs the experiment 36000 times. Each pass draws `first` and `second` separately.
- `if first + second == 7:` tests the event; `sevens = sevens + 1` counts it.
- `if trial < 5:` prints the first five rolls so you can see individual outcomes. The first two happen to be sevens.
- `exact = Fraction(6, 36)` is the count-over-count answer; it prints as `1/6`.
- `frequency = Fraction(sevens, trials)` is also a count over a count, but of a different kind: occurrences in the record over the length of the record. It prints as `1487/9000`, which is `5948/36000` in lowest terms.
- `yardstick = math.sqrt(p * (1 - p) / trials)` is the formula above with floats. It prints `0.00196`.
- `error = float(frequency) - p` is `−0.00144`: the simulation saw slightly fewer sevens than the model's share. `5948` is 52 fewer than 6000.
- `error / yardstick` is `−0.74`. The miss is less than one yardstick. The simulation is consistent with `1/6`. It would also be consistent with nearby values such as `0.165`; it does not single out `1/6`.

The same experiment in NumPy. NumPy is the array library taught in [lesson 061](../07_scientific_python/061_array_storage_shapes_strides_and_indexing.md); an **array** is a block of numbers of one type on which an operation can be applied to every entry at once. The loop disappears: all 36000 pairs are drawn in one call.

<!-- run:051-10 -->
```python
import numpy as np

rng = np.random.default_rng(20261208)
trials = 36000
rolls = rng.integers(1, 7, size=(trials, 2))
print("shape of rolls:", rolls.shape)
print("first three rows:")
print(rolls[:3])
totals = rolls.sum(axis=1)
print("first three sums:", totals[:3])
is_seven = totals == 7
print("first three tests:", is_seven[:3])
frequency = is_seven.mean()
p = 1 / 6
yardstick = np.sqrt(p * (1 - p) / trials)
print("sevens:", int(is_seven.sum()), "of", trials)
print("frequency:", round(float(frequency), 5), " model:", round(p, 5))
print("error in yardsticks:", round(float((frequency - p) / yardstick), 2))
```
<!-- out:051-10 -->
```text
shape of rolls: (36000, 2)
first three rows:
[[3 6]
 [6 3]
 [3 2]]
first three sums: [9 9 5]
first three tests: [False False False]
sevens: 5899 of 36000
frequency: 0.16386  model: 0.16667
error in yardsticks: -1.43
```

- `rng = np.random.default_rng(20261208)` creates NumPy's generator with the same seed number. It is a different algorithm from Python's `random`, so the same seed gives different rolls.
- `rolls = rng.integers(1, 7, size=(trials, 2))` draws an array with 36000 rows and 2 columns of whole numbers from 1 to 6. Here the upper end, 7, is excluded. This is the opposite convention from `random.randint(1, 6)`, where 6 is included. Writing `rng.integers(1, 6, ...)` would silently simulate five-faced dice.
- `rolls.shape` is `(36000, 2)`: rows, then columns. `rolls[:3]` is the first three rows.
- `totals = rolls.sum(axis=1)` adds across each row, giving one sum per roll. `axis=1` means "add along the columns direction, within each row".
- `is_seven = totals == 7` compares every entry with 7 at once and gives an array of `True` and `False`.
- `is_seven.mean()` is the frequency: NumPy treats `True` as 1 and `False` as 0, so the mean is the count of `True` divided by the length.
- The result is 5899 sevens, a frequency of `0.16386`, an error of `−1.43` yardsticks. It is a different record from the plain-Python one, and also within two yardsticks.

Two records, two different frequencies, both ordinary. That is what a correct exact answer looks like under simulation.

**Why a researcher cares.** Three separate uses. First, "the parts do not determine the whole" is the reason a language model needs context: the overall frequency of each token (the unigram model of [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md)) does not determine how often tokens follow one another (the bigram table of [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md)), in the same way that two uniform dice do not determine the pair. Second, grouping is what happens whenever a metric is reported at a coarser level than the model's outcomes, such as per word when the model predicts pieces of words. Third, seeds: [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), line 189, sets `random.seed(0)` before sampling text, so that the sample printed in the tutorial can be reproduced. A change between seeds does not by itself invalidate a result. For two independent records of N trials with the same event probability p, the yardstick for their frequency difference is `√(2p(1 − p)/N)`. Read it as "the square root of twice p times one minus p, all divided by N". Both frequencies fluctuate, so the squared yardsticks add; lessons 055 and 058 derive that rule. For `p = 1/2` and `N = 100`, one record's yardstick is `0.05`, and the difference's yardstick is `√0.005 ≈ 0.07071`. Frequencies `0.44` and `0.56` each miss p by `0.06`, or `1.2` single-record yardsticks. Their gap is `0.12`: `2.4` single-record yardsticks, but only about `1.70` yardsticks for the difference. Even a gap beyond two of the latter can occur by chance. State which records and source of variation the error scale describes; changing a training seed can change the model itself, so this fixed-p trial formula does not measure all training variability.

## Infinite spaces expose a limitation of uniform counting

There is no uniform probability assignment on all positive integers that gives every singleton the same probability c. If c>0, choose an integer n>1/c; finite additivity would give probability nc>1 to {1,…,n}. If c=0, countable additivity would give probability zero to the union of all singletons, contradicting total probability one. Nonnegativity excludes negative c.

A nonuniform countable model is possible: p(n)=2^{−n} for n=1,2,… sums to one by the geometric series. The probability of an even positive integer is Σ_{k≥1}2^{−2k}=1/3. This is a probability model on integers, not a uniform random integer from an unlimited list.

To justify that construction, define P(A) as the limit of the sum of 2^{−n} over members of A among the first N integers. Those partial sums increase and are bounded by one, so lesson 037 guarantees the limit. It is nonnegative and assigns one to the whole space. For disjoint sets A_i with union B, any finite collection satisfies Σ_{i=1}^J P(A_i)≤P(B): finite sums commute with these limits and their union is contained in B. Letting J increase gives Σ_i P(A_i)≤P(B). In the other direction, the finitely many members of B among 1,…,N occur in finitely many of the A_i. Their combined weight is therefore at most Σ_i P(A_i). Let N increase to get the reverse inequality. This proves countable additivity for this explicit model, without constructing general continuous measures.

In later continuous models, each individual point can have probability zero while an interval has positive probability. There is no contradiction with the countable axiom: an interval is not a countable union of singletons. Constructing such measures, and proving the relevant uncountability facts, is deferred. Finite counting formulas cannot be applied by replacing N with an undefined “number of real points.”

### Step by step: infinite sample spaces

This part slows down three arguments: why no equal weight works on all positive integers, why the weights `1/2, 1/4, 1/8, …` do work, and how the probability of "even" is a limit. The proof of countable additivity for this model is then restated with each inequality explained.

#### Idea 1: no uniform weight on the positive integers

**Say it aloud.** "There is no probability model on the positive integers in which every integer has the same weight c." By cases: "if c is positive, enough integers together weigh more than one; if c is zero, all of them together weigh zero; c cannot be negative".

**How to think about it.**

1. *What kind of statement is this?* An impossibility: no choice of c satisfies the axioms. It is proved by checking every possible c.
2. *What are the cases?* A real number c is negative, zero or positive. Axiom 1 removes the negative case.
3. *Which axiom defeats each remaining case?* Positive c: finite additivity and the bound `P ≤ 1`. Zero c: countable additivity and `P(Ω) = 1`.
4. *What is it not saying?* It does not say there is no probability model on the integers. It says there is no *uniform* one. "Pick a positive integer at random" has no meaning until non-equal weights are given.

**By hand, every step.**

1. Suppose every singleton `{n}` has probability c. (Assumption to be tested.)
2. Case `c > 0`. Take a concrete value first: `c = 1/1000`. Choose `n = 1001`, which is larger than `1/c = 1000`. (A choice.)
3. The event `{1, 2, …, 1001}` is a disjoint union of 1001 singletons, so its probability is `1001 × 1/1000 = 1001/1000`. (Finite additivity.)
4. `1001/1000 > 1`, which contradicts `P(A) ≤ 1`. (The bound from the complement rule.)
5. In general, for any `c > 0` choose an integer `n > 1/c`. Then `n·c > 1`. The same contradiction follows. (Multiply both sides of `n > 1/c` by the positive number c.)
6. Case `c = 0`. The whole space is the countable disjoint union of all singletons, so `P(Ω) = 0 + 0 + 0 + … = 0`. (Countable additivity; a sum of zeros has every partial sum equal to 0.)
7. That contradicts `P(Ω) = 1`. (Axiom 2.)
8. Case `c < 0` contradicts axiom 1. All three cases fail, so no such c exists.

Notice which form of additivity each case needed. The positive case needed only finitely many events. The zero case needed infinitely many, and it is the reason the third axiom is stated for countable lists.

#### Idea 2: a valid model with unequal weights

**Say it aloud.** Read `p(n) = 2^{−n}` as "p of n equals two to the power minus n", meaning "one over two to the n: a half, a quarter, an eighth, and so on". Read `Σ_{k≥1} 2^{−2k} = 1/3` as "the sum over k from one upward of two to the minus two k equals one third", meaning "the weights of the even integers, a quarter plus a sixteenth plus a sixty-fourth and so on, add up to one third".

**How to think about it.**

1. *What kind of object is an infinite sum?* A limit: the number that the finite partial sums approach (lesson 015 and [lesson 037](../05_calculus/037_real_numbers_sequences_and_completeness.md)). No one adds infinitely many terms.
2. *How do I check normalization?* Find a formula for the partial sum and see what it approaches.
3. *What is fixed and what varies?* The weights are fixed. The stopping point N of the partial sum varies and grows.
4. *What is the smallest check?* The first few partial sums: `1/2`, `3/4`, `7/8`. Each one covers half of what was missing.
5. *What is it not saying?* It is not a uniform model. Small integers are far more likely than large ones: the integers 1, 2 and 3 together hold `7/8` of the weight.

**By hand, every step.** Normalization.

1. Partial sum after 1 term: `1/2`. Missing from 1: `1/2`.
2. After 2 terms: `1/2 + 1/4 = 2/4 + 1/4 = 3/4`. Missing: `1/4`.
3. After 3 terms: `3/4 + 1/8 = 6/8 + 1/8 = 7/8`. Missing: `1/8`.
4. Pattern: after N terms the missing part is `1/2^N`, so the partial sum is `1 − 1/2^N`. (Each new term is half of the missing part, so the missing part halves each time. This is the geometric sum of lesson 015 with first term `1/2` and ratio `1/2`.)
5. As N grows, `1/2^N` approaches 0, so the partial sums approach 1. The infinite sum is 1. (Definition of an infinite sum as the limit of partial sums.)

The probability of an even integer.

1. The even integers are `n = 2k` for `k = 1, 2, 3, …`. Their weights are `2^{−2}, 2^{−4}, 2^{−6}, … = 1/4, 1/16, 1/64, …`.
2. Each weight is the previous one times `1/4`. So this is a geometric series with first term `a = 1/4` and ratio `r = 1/4`.
3. For `|r| < 1` the sum of a geometric series is `a/(1 − r)`. (Lesson 015.)
4. `1 − r = 3/4`. So the sum is `(1/4)/(3/4) = 1/4 × 4/3 = 1/3`.

Check by a different route. Pair each even integer `2k` with the odd integer immediately before it, `2k − 1`. The odd one has weight `2^{−(2k−1)} = 2 × 2^{−2k}`: twice the weight of its even partner. So `P(odd) = 2 × P(even)`. Every integer is odd or even, so `P(odd) + P(even) = 1`, which gives `3 × P(even) = 1` and `P(even) = 1/3`, `P(odd) = 2/3`.

**In Python, line by line.** Plain Python with exact fractions. The operator `**` is "to the power".

<!-- run:051-11 -->
```python
from fractions import Fraction

c = Fraction(1, 1000)
n = 1001
print("equal weight c =", c, "on each of the first", n, "integers gives total", n * c, "which is above 1:", n * c > 1)

print("weights p(n) = 1/2^n, partial sums:")
total = Fraction(0)
for n in range(1, 11):
    weight = Fraction(1, 2 ** n)
    total = total + weight
    print(f"  n={n:>2}  weight {str(weight):>6}  partial sum {str(total):>9}  missing {1 - total}")

print("even integers only, partial sums:")
even_total = Fraction(0)
for k in range(1, 7):
    even_total = even_total + Fraction(1, 2 ** (2 * k))
    print(f"  up to n={2 * k:>2}  partial sum {str(even_total):>9} = {float(even_total):.6f}  below 1/3 by {Fraction(1, 3) - even_total}")
```
<!-- out:051-11 -->
```text
equal weight c = 1/1000 on each of the first 1001 integers gives total 1001/1000 which is above 1: True
weights p(n) = 1/2^n, partial sums:
  n= 1  weight    1/2  partial sum       1/2  missing 1/2
  n= 2  weight    1/4  partial sum       3/4  missing 1/4
  n= 3  weight    1/8  partial sum       7/8  missing 1/8
  n= 4  weight   1/16  partial sum     15/16  missing 1/16
  n= 5  weight   1/32  partial sum     31/32  missing 1/32
  n= 6  weight   1/64  partial sum     63/64  missing 1/64
  n= 7  weight  1/128  partial sum   127/128  missing 1/128
  n= 8  weight  1/256  partial sum   255/256  missing 1/256
  n= 9  weight  1/512  partial sum   511/512  missing 1/512
  n=10  weight 1/1024  partial sum 1023/1024  missing 1/1024
even integers only, partial sums:
  up to n= 2  partial sum       1/4 = 0.250000  below 1/3 by 1/12
  up to n= 4  partial sum      5/16 = 0.312500  below 1/3 by 1/48
  up to n= 6  partial sum     21/64 = 0.328125  below 1/3 by 1/192
  up to n= 8  partial sum    85/256 = 0.332031  below 1/3 by 1/768
  up to n=10  partial sum  341/1024 = 0.333008  below 1/3 by 1/3072
  up to n=12  partial sum 1365/4096 = 0.333252  below 1/3 by 1/12288
```

- The first two lines test the positive case of the impossibility argument with `c = 1/1000` and `n = 1001`: the total `1001/1000` is above 1.
- `weight = Fraction(1, 2 ** n)` is `1/2^n`, exactly. `total = total + weight` is the partial sum.
- `1 - total` is the missing part. The output shows it equal to the weight added on the same line, every time: `1/2`, `1/4`, …, `1/1024`. That is the pattern of step 4.
- In the second loop, `Fraction(1, 2 ** (2 * k))` is the weight of the even integer `2k`. The partial sums are `1/4`, `5/16`, `21/64`, and so on.
- `float(even_total)` shows the decimal: `0.25`, `0.3125`, `0.328125`, approaching `0.333…`.
- `Fraction(1, 3) - even_total` is how far below one third each partial sum is: `1/12`, `1/48`, `1/192`. Each gap is a quarter of the one before. The partial sums rise toward `1/3` and stay below it.
- The `:>6` and `:>9` inside the f-strings right-align the text in a column of that width, so the table lines up.

**Picture.** Look at the top strip first. It is a bar of length 1. The piece for `n = 1` covers half of it, the piece for `n = 2` half of the rest, and so on; each piece is labelled with its integer and its weight until the pieces become too narrow to label. The dotted sliver at the right end is what remains uncovered after seven pieces, `1/128`. Hatched pieces are the even integers. The bottom panel plots, against the number k of even weights added, the partial sum of those weights. The dashed line is at `1/3`. Conclude two things: the whole bar is used up in the limit, and the hatched share approaches one third of it, although infinitely many integers are even and infinitely many are odd. "Half the integers are even" is a statement about counting, and counting is not this model's rule.

![Top: a unit bar cut into pieces of length one half, one quarter, one eighth and so on, with the even-numbered pieces hatched. Bottom: partial sums of the even-numbered weights rising from one quarter toward a dashed line at one third](../../figures/051_geometric_bar.png)

#### Idea 3: the proof of countable additivity for this model, slowed down

What is to be shown: if `A₁, A₂, …` are pairwise disjoint sets of positive integers and B is their union, then `P(B) = Σᵢ P(Aᵢ)`.

What may be assumed: the definition `P(A) = ` the limit, as N grows, of the sum of `2^{−n}` over the members of A that are at most N; and the facts about limits from lesson 037. Write `P_N(A)` for that finite sum up to N. It only adds finitely many numbers.

1. `P_N(A)` never decreases as N grows (each new term is nonnegative) and never exceeds 1 (it is part of the sum for the whole space). A sequence that never decreases and is bounded above has a limit. So `P(A)` exists for every set A. (Monotone convergence of sequences, lesson 037.)
2. For a finite number J of the sets and a fixed N: `P_N(A₁) + … + P_N(A_J) ≤ P_N(B)`. (The sets are disjoint, so no integer's weight is added twice on the left; they are all inside B, so every weight on the left also appears on the right.)
3. Let N grow in step 2. A finite sum of sequences that have limits has the sum of the limits as its limit, and `≤` is kept in the limit. So `P(A₁) + … + P(A_J) ≤ P(B)`. (Limit laws, lesson 037.)
4. Step 3 holds for every J. The partial sums of `Σᵢ P(Aᵢ)` are therefore all at most `P(B)`, so the infinite sum is at most `P(B)`: `Σᵢ P(Aᵢ) ≤ P(B)`. (A limit of numbers that are all at most `P(B)` is at most `P(B)`.)
5. Now the other direction. Fix N. The members of B that are at most N are finitely many integers. Each belongs to some `Aᵢ`. So finitely many of the sets, say `A₁, …, A_J`, contain all of them. (B is the union of the sets; a finite list of integers needs only finitely many of them.) How J is chosen: for each of these integers pick one index i with the integer in `Aᵢ`; if the list is nonempty, J is its largest index. If B has no member at most N, there is no index to pick: take `J = 1`. Then `P_N(B) = 0`, so the first inequality of step 6 holds by nonnegativity. Then the first J sets `A₁, …, A_J` include every set that was picked, together with possibly some sets that were not picked. The extra sets do no harm in step 6, because their terms are nonnegative. Example: if the integers up to N lie in `A₂` and `A₅`, take `J = 5`; the list `A₁, …, A₅` also contains `A₁`, `A₃` and `A₄`.
6. Hence `P_N(B) ≤ P_N(A₁) + … + P_N(A_J) ≤ P(A₁) + … + P(A_J) ≤ Σᵢ P(Aᵢ)`. (First: every weight in `P_N(B)` appears in one of the terms. Second: a finite sum up to N is at most its limit. Third: dropping the remaining nonnegative terms can only lower a sum.)
7. Let N grow in step 6: `P(B) ≤ Σᵢ P(Aᵢ)`. (The right side does not depend on N.)
8. Steps 4 and 7 together give `P(B) = Σᵢ P(Aᵢ)`.

Where each hypothesis was used: disjointness in step 2 (no double counting); "B is the union" in steps 2 and 5; nonnegative weights in steps 1 and 6. A small case to make step 5 concrete: let `Aᵢ = {i}` for every i, so B is all positive integers. For `N = 3`, the members of B up to 3 are 1, 2, 3, and the three sets `A₁, A₂, A₃` contain them: `P_3(B) = 1/2 + 1/4 + 1/8 = 7/8`.

**Common mistake.** Using counting language on this model: "half of the positive integers are even, so P(even) = 1/2". The snippet's partial sums never pass `0.3334`; the exact value is `1/3`. The mistake comes from applying `|A|/|Ω|` where `|Ω|` is not a number. How to notice: the phrase "half of" needs a finite total to be half of. The repair: use the weights. The same warning applies to continuous spaces: "the number of real points in an interval" is not a quantity that can go in a denominator.

**Why a researcher cares.** A language model's finite completed token sequences form a countable set. Their probabilities add to one only if the generator eventually emits an end-of-sequence token (EOS) with probability one. In [Chapter 5, section 5.4](../../../tutorial/05_sequences_before_transformers.md), the `<eos>` draw closes the sequence `the cat <eos>`. Including that token in the vocabulary does not by itself guarantee eventual stopping.

For this section's simple model, each step stops with probability `1/2` and continues with probability `1/2`, whatever came before. Define length n to count every draw **including the final EOS**, so `n ≥ 1`. Length n requires `n − 1` continuations followed by one stop. The multiplication rule of lesson 052 gives `(1/2)^(n−1) × 1/2 = 2^(−n)`. The chance of continuing past N draws is `2^(−N)`, which tends to zero, so this model does stop with probability one. The partial-sum table says `7/8` of records finish by draw 3. If length instead counts only tokens **before** EOS, call it m: `m = n − 1 ≥ 0`, and its weight is `2^(−(m+1))`.

**By hand, every step.** A positive chance of stopping at every step is not enough.

1. At draw `k ≥ 1`, if generation has reached that draw, assign EOS probability `1/(k + 1)^2` and assign the remaining probability to the token `a`.
2. The continuation probability is `1 − 1/(k + 1)^2 = k(k + 2)/(k + 1)^2`.
3. To continue past N draws, multiply those probabilities along the path of N copies of `a`. Write each factor as `[k/(k + 1)] × [(k + 2)/(k + 1)]`. The first factors cancel to `1/(N + 1)`; the second cancel to `(N + 2)/2`.
4. Thus the probability of continuing past N is `(N + 2)/(2(N + 1)) = 1/2 + 1/(2(N + 1))`, which tends to `1/2`.
5. The probability of a finite completion by draw N is its complement. As N grows, these completion probabilities tend to `1/2`. Equivalently, the probabilities of all finite sequences `EOS`, `a EOS`, `a a EOS`, and so on sum to `1/2`. The remaining half belongs to continuing forever.

**In Python, line by line.** Exact fractions check the finite products against the formula. The limit follows from step 4, not from a finite run.

<!-- run:051-17 -->
```python
from fractions import Fraction

survive = Fraction(1)
for k in range(1, 7):
    stop = Fraction(1, (k + 1) ** 2)
    survive = survive * (1 - stop)
    formula = Fraction(k + 2, 2 * (k + 1))
    print(f"draw {k}: continue past it {survive}, finish by it {1 - survive}, formula agrees {survive == formula}")
```
<!-- out:051-17 -->
```text
draw 1: continue past it 3/4, finish by it 1/4, formula agrees True
draw 2: continue past it 2/3, finish by it 1/3, formula agrees True
draw 3: continue past it 5/8, finish by it 3/8, formula agrees True
draw 4: continue past it 3/5, finish by it 2/5, formula agrees True
draw 5: continue past it 7/12, finish by it 5/12, formula agrees True
draw 6: continue past it 4/7, finish by it 3/7, formula agrees True
```

- `survive` starts at 1: no draws have occurred yet. Each multiplication keeps the share that continues through the next draw.
- `stop` is the stopping probability at that draw, conditional on reaching it. Say: "one divided by the square of the quantity k plus one."
- `formula` checks the cancellation in step 3; `1 - survive` gives the weight of all completed sequences so far.

A sampling loop with a maximum length must specify what it records at the cap. Keeping unfinished prefixes as a separate outcome preserves their weight; discarding them loses that weight unless the retained outcomes are renormalized. State this stopping rule before reporting probabilities of completed text.

## Observed frequency is a statistic of a finite record

Given N≥1 observed outcomes, the **empirical frequency** of event A is the number of observations in A divided by N. If a coin model assigns probability 1/2 to heads and a record of ten flips contains seven heads, the frequency is 7/10. It is a summary of that record, not a logical contradiction of the model.

Even a perfectly implemented simulator produces one finite record. Repeating trials does not deterministically force its frequency to equal the model probability. Later laws of large numbers will explain convergence under stated sampling assumptions, and statistical inference will quantify evidence about model fit. Those results are not supplied merely by counting a particular record.

For any fixed nonempty finite record, assigning each observed outcome its relative count gives a valid empirical finite probability distribution: counts are nonnegative and sum to N. That construction can summarize the data without establishing that future observations follow the same probabilities. For N=0, the frequency ratio is undefined; silently reporting zero would confuse absence of data with observed absence of an event.

### Step by step: observed frequency

This part separates three numbers that are easy to confuse: the probability a model assigns, the frequency in one record, and the frequency you would see in a different record. It then turns a record into an empirical distribution and looks at the empty record.

#### Idea 1: a frequency belongs to a record

**Say it aloud.** "The empirical frequency of heads in this record of ten flips is seven tenths." Name the record every time. By meaning: "seven of the ten recorded outcomes are in the event". A **statistic** is any number computed from a record of data; a frequency is one. Do not say "the probability of heads is seven tenths" when you mean the frequency in a record, and do not say "the frequency is one half" when you mean the model's probability.

**How to think about it.**

1. *What kind of object is a frequency?* A number computed from data: a count of occurrences divided by the number of observations. It has the form of a probability (it is between 0 and 1) and a different meaning.
2. *What is fixed and what varies?* The model probability is fixed by the model. The frequency changes when the record changes: another ten flips give another frequency.
3. *Which values can it take?* With N observations, only `0/N, 1/N, …, N/N`. With ten flips a frequency of exactly `0.55` cannot occur.
4. *Does a frequency of 7/10 contradict a model that says 1/2?* Compare the miss with the yardstick. It does not, as the calculation below shows.
5. *What would break it?* `N = 0`. Then there is no record to summarize and the ratio is undefined.
6. *What is it not saying?* It says nothing about the next observation unless a model connects past and future observations.

**By hand, every step.** A record of ten flips with seven heads, against a model that assigns heads `1/2`.

1. Frequency: `7/10`. (Count of heads over count of flips.)
2. Error: `7/10 − 1/2 = 7/10 − 5/10 = 2/10 = 1/5 = 0.2`. (Common denominator 10.)
3. Yardstick: `p(1 − p)/N = (1/2 × 1/2)/10 = (1/4)/10 = 1/40 = 0.025`. (Multiply, then divide by N.)
4. `√0.025`: since `0.158² = 0.024964` and `0.159² = 0.025281`, the root is between 0.158 and 0.159. Take `0.158`. (Square root by bracketing.)
5. Error in yardsticks: `0.2/0.158 ≈ 1.27`. (Division.)
6. A miss of 1.27 yardsticks is ordinary. The record does not contradict the model.

Check by a different route: count records. Under a model where all `2^10 = 1024` head-tail sequences of length ten are equally likely, the number with exactly 7 heads is the number of ways to choose which 7 of the 10 positions are heads: `(10 × 9 × 8)/(3 × 2 × 1) = 120` (lesson 019; choosing the 7 head positions is the same as choosing the 3 tail positions). So the probability of exactly seven heads is `120/1024 = 15/128 ≈ 0.117`. About one record in nine has exactly seven heads. Such a record is not rare.

**In Python, line by line.** Plain Python. `rng.choice("HT")` picks one of the two letters; `rng.random()` returns a float from 0.0 up to, but not including, 1.0, so `rng.random() < p` is true with probability p. The seed 7 was chosen so that the first ten flips contain seven heads, matching the section's example; with most seeds they would not.

<!-- run:051-12 -->
```python
import math
import random
from fractions import Fraction

rng = random.Random(7)
record = [rng.choice("HT") for flip in range(10)]
heads = record.count("H")
print("record:", "".join(record))
print("heads:", heads, "of", len(record), " frequency", Fraction(heads, len(record)))

print("longer records from the same generator:")
p = 0.5
for size in [10, 100, 1000, 10000, 100000]:
    count = sum(1 for flip in range(size) if rng.random() < p)
    frequency = count / size
    yardstick = math.sqrt(p * (1 - p) / size)
    print(f"  N={size:>6}  heads {count:>5}  frequency {frequency:.5f}  error {frequency - p:+.5f}  yardstick {yardstick:.5f}")

colours = ["red", "red", "blue", "green", "red", "blue"]
empirical = {}
for colour in colours:
    empirical[colour] = empirical.get(colour, 0) + Fraction(1, len(colours))
print("empirical distribution:", {colour: str(weight) for colour, weight in sorted(empirical.items())})
print("its weights sum to", sum(empirical.values()))

empty = []
try:
    print(Fraction(empty.count("H"), len(empty)))
except ZeroDivisionError as error:
    print("empty record ->", type(error).__name__ + ":", error)
```
<!-- out:051-12 -->
```text
record: THTHHHTHHH
heads: 7 of 10  frequency 7/10
longer records from the same generator:
  N=    10  heads     5  frequency 0.50000  error +0.00000  yardstick 0.15811
  N=   100  heads    54  frequency 0.54000  error +0.04000  yardstick 0.05000
  N=  1000  heads   520  frequency 0.52000  error +0.02000  yardstick 0.01581
  N= 10000  heads  5037  frequency 0.50370  error +0.00370  yardstick 0.00500
  N=100000  heads 49923  frequency 0.49923  error -0.00077  yardstick 0.00158
empirical distribution: {'blue': '1/3', 'green': '1/6', 'red': '1/2'}
its weights sum to 1
empty record -> ZeroDivisionError: Fraction(0, 0)
```

- `record = [rng.choice("HT") for flip in range(10)]` builds a list of ten letters. `"".join(record)` glues them into one string for printing: `THTHHHTHHH`.
- `record.count("H")` is 7. `Fraction(heads, len(record))` is `7/10`.
- The loop makes five new records of increasing length from the same generator. Each row is a different record; the generator continues where it stopped.
- `count = sum(1 for flip in range(size) if rng.random() < p)` adds 1 for every flip that lands in the event.
- `f"{frequency - p:+.5f}"` prints the error with its sign. The errors are `+0.00000`, `+0.04000`, `+0.02000`, `+0.00370`, `−0.00077`. They do not shrink steadily: the record of 10 happens to hit `0.5` exactly, and the record of 100 misses by `0.04`.
- Compare each error with the yardstick in the same row: `0.04` against `0.05`, `0.02` against `0.01581`, `0.0037` against `0.005`, `0.00077` against `0.00158`. Every miss is below 1.3 yardsticks. The yardstick shrinks by a factor of about 3.16, which is `√10`, each time N grows tenfold.
- `colours` is a small record of six observations. The loop adds `1/6` to an outcome's weight each time it appears. The result is `red 1/2, blue 1/3, green 1/6`, and the weights sum to 1.
- The last block divides by the length of an empty record. `Fraction(0, 0)` raises `ZeroDivisionError`, and the snippet prints the error's type and message. Python refuses to invent a frequency.

**Picture.** Look first at the horizontal dotted line: the model probability, `0.5`. The three wandering curves are three records, made with three seeds; each curve shows the frequency of heads in the first N flips of its record as N grows. The horizontal axis is N on a logarithmic scale, so each step to the right multiplies N by ten. The curves are drawn in different colours and different line styles. The grey band is the model probability plus and minus two yardsticks. On the left, with few observations, the curves are far apart and far from `0.5`. On the right they are close to each other and to `0.5`, and still not equal to it. Conclude that the band narrows like `1/√N`, that the curves mostly stay inside it, and that no finite N makes a frequency equal to the probability by necessity.

![Three running-frequency curves for simulated coin records plotted against the number of flips on a logarithmic axis, with a grey band around one half that narrows as the number of flips grows](../../figures/051_frequency_paths.png)

#### Idea 2: a record defines an empirical distribution

**Say it aloud.** "The empirical distribution of this record gives each outcome its relative count." By meaning: "pretend that the experiment is 'pick one observation from this record, each with equal weight'; the resulting weights are the relative counts".

**How to think about it.**

1. *Is it a valid finite probability model?* Check the two conditions. Counts are nonnegative, so relative counts are. The counts add to N, so the relative counts add to `N/N = 1`. Yes, for every nonempty record.
2. *What is it a model of?* The record. It describes the data you have.
3. *What does it give to an outcome that never appeared?* Weight zero. That is a fact about the record, not evidence that the outcome is impossible.
4. *What is it not?* It is not the model that produced the data, and it is not a prediction, until an argument connects them.

**By hand, every step.** The record `red, red, blue, green, red, blue`.

1. `N = 6`.
2. Counts: red 3, blue 2, green 1. Check: `3 + 2 + 1 = 6`.
3. Relative counts: red `3/6 = 1/2`, blue `2/6 = 1/3`, green `1/6`.
4. Sum: `3/6 + 2/6 + 1/6 = 6/6 = 1`. A valid model.

Compare with the device model of the earlier section, which had red `1/2`, green `1/3`, blue `1/6`. The record's distribution has blue and green exchanged. A record of six observations from that device could look like this; six observations cannot settle which model is right.

**Common mistake.** Reporting a frequency of 0 for an empty record. A function written as `count / max(N, 1)` or `0 if N == 0 else count / N` returns `0` for no data, and a reader takes it to mean "the event was looked for and never seen". The snippet's last line shows what the honest calculation does: `ZeroDivisionError: Fraction(0, 0)`. How to notice: a table with a rate of exactly 0.0 next to a count of 0 observations. The repair: report "no observations" as its own value (in Python, raise an error or return `None`), and always print N beside a frequency.

**Why a researcher cares.** An accuracy in an evaluation table is a frequency in a finite record: correct answers over questions asked. Other metrics need their own interpretation. For example, mean squared error averages squared prediction errors: errors 1 and 3 give `(1² + 3²)/2 = 5`, which cannot be a frequency.

[Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) is about how uncertain such a measurement is. The yardstick gives the scale: with 1000 test questions and an accuracy near one half, one yardstick is `√(0.25/1000) ≈ 0.016`, so a one-percentage-point gap is smaller than one single-model yardstick. For two independent test sets of that size with both probabilities near one half, the difference has yardstick `√(0.25/1000 + 0.25/1000) ≈ 0.022`. This gap alone is weak evidence of a population ranking. Overall accuracies on a shared set leave out information needed to judge the gap.

On one shared test set the per-question results carry more information, because the questions both models get right, or both get wrong, cancel. What matters is the questions on which the two models disagree. Example: model X gets 510 questions right and model Y gets 500, all of them among X's 510. They disagree on 10 questions, and X wins all 10. Assume the test questions are sampled independently and, conditional on disagreement, either model is equally likely to win each question. Under this model the ten winner labels are independent fair coin flips. All `2^10 = 1024` win-loss sequences are equally likely, and only 2 are one-sided (all X or all Y). That probability is `2/1024 = 1/512 ≈ 0.002`, rounded to three decimal places. This gap is unlikely under those assumptions. Equal accuracy alone does not establish independence: if all ten winner labels copy one fair coin, each label is fair, yet all ten agree with probability `1/2 + 1/2 = 1`. Chapter 42's **paired bootstrap**, in the same section, is the tool for this per-question comparison.

Count-based language models are empirical distributions: the bigram table of [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) divides counts by a row total, exactly as the snippet divides by N. A row for a context that never occurred has `N = 0`, and code that fills such a row with zeros has made the mistake described above.

## Mental model

Think of a unit total weight distributed among possible outcomes. An event collects the weights of its members. This picture makes complements, disjoint sums, and overlap corrections concrete. The picture does not justify the weights assigned to a real system, establish independence, or turn finite frequencies into exact population probabilities. In continuous spaces, individual outcomes cannot be treated as a finite collection of weight-carrying tokens.

## Speaking the language

Read P(A∩B) as “the probability that A and B both occur.” Read P(A∪B) as “the probability that at least one of A or B occurs,” including the case where both occur. Say “uniform over ordered pairs,” “an event containing six outcomes,” and “an observed frequency in this record.” Distinguish a set of outcomes, its probability, and the number of times it appeared.

## Translation practice

In the uniform 36-pair dice model, let A mean at least one six, and B mean the sum is at least ten. Translating the event descriptions into predicates produces sets that can be inspected directly. Predict their cardinalities and probabilities before running.

```python
from fractions import Fraction

outcomes = {(first, second)
            for first in range(1, 7) for second in range(1, 7)}
a = {pair for pair in outcomes if 6 in pair}
b = {pair for pair in outcomes if sum(pair) >= 10}
for name, event in (("A", a), ("B", b), ("both", a & b),
                    ("either", a | b), ("not A", outcomes - a)):
    print(name, len(event), Fraction(len(event), len(outcomes)))
print("union identity", len(a | b) == len(a) + len(b) - len(a & b))
```

Expected output:

```text
A 11 11/36
B 6 1/6
both 5 5/36
either 12 1/3
not A 25 25/36
union identity True
```

The comprehension generates all ordered pairs exactly once. Set intersection `&`, union `|`, and difference `-` implement event operations. Sets have no required iteration order, but these outputs use only their cardinalities, so that order cannot change the printed answers. The computation is exact enumeration, not random simulation. Repair “the code proves two real dice are independent”: it checks the consequences of the specified uniform-pair model, not how physical dice behave.

## Exercises

1. Write the sample space for three ordered coin observations. List the event of exactly two heads. Under uniform sequence weights, find its probability.
2. A three-outcome model proposes weights 1/2, 1/3, and 1/4. Is it valid? If the first two weights are fixed, what must the third be?
3. In the red/green/blue model with weights 1/2,1/3,1/6, find the probability of not green and of red or green.
4. Derive monotonicity from disjoint additivity. If A⊆B, P(A)=1/5 and P(B)=3/5, find P(B\A).
5. If P(A)=3/5, P(B)=1/2 and P(A∩B)=1/5, find P(A∪B), P(A\B), and the probability that neither occurs.
6. Given only P(A)=4/5 and P(B)=7/10, bound the possible overlap. Can A and B be disjoint?
7. Ten events each have probability at most 1/100. What bound follows for their union? Which independence assumption was used?
8. In the uniform ordered-dice model, count outcomes summing to four and outcomes whose maximum face is four. Find their probabilities.
9. Construct a model in which each of two six-face observations is uniform but the pair is not uniform over 36 outcomes. What is the probability of equal faces in your model?
10. Why is “one of the eleven possible dice sums, so probability 1/11” invalid for the uniform-pair model?
11. For p(n)=2^{−n} on positive integers, find the probabilities of n≤3 and of odd n. Explain why these probabilities do not use uniform counting.
12. A record of 20 binary outcomes contains 13 successes. State its success frequency. Does it establish that the next outcome has success probability 13/20? What frequency can be computed from an empty record?

## Worked solutions

1. The space is {HHH,HHT,HTH,HTT,THH,THT,TTH,TTT}. Exactly two heads gives {HHT,HTH,THH}, three of eight equally weighted sequences, hence 3/8. These are sequence outcomes. The four possible head counts 0,1,2,3 are not equally likely under these weights.
2. The proposed sum is 13/12, so it is invalid. With the first two weights fixed, the remaining weight must be 1−1/2−1/3=1/6, which is nonnegative and produces a normalized model.
3. Not green has probability 1−1/3=2/3. Red or green consists of disjoint outcomes and has probability 1/2+1/3=5/6.
4. Write B=A∪(B\A), a disjoint union. Nonnegative probabilities imply P(B)≥P(A), and subtraction gives P(B\A)=3/5−1/5=2/5.
5. The union is 3/5+1/2−1/5=9/10. The event A without B has probability 3/5−1/5=2/5. Neither is the union's complement, with probability 1/10.
6. The overlap lies between max(0,4/5+7/10−1)=1/2 and min(4/5,7/10)=7/10. It has positive probability, so the events cannot be disjoint.
7. The union probability is at most 10/100=1/10. No independence was used; the bound follows from nonnegative overlaps and repeated finite union bounds. It can be much smaller if the events overlap heavily.
8. Sum four has outcomes (1,3),(2,2),(3,1), so probability 3/36=1/12. Maximum four means both faces are at most four, excluding pairs with both at most three. There are 4²−3²=7 such outcomes, giving 7/36.
9. Put weight 1/6 on each of (1,1),…,(6,6) and zero on all other pairs. Each individual coordinate is uniform because its specified face appears in exactly one positive-weight pair. Equal faces occur with probability one, showing how different this joint model is from the 36-uniform-pair model.
10. The map from ordered pairs to sums has unequal group sizes. Sum two has one pair and sum seven has six. Uniformity of the original pairs therefore induces unequal sum probabilities. Counting possible recorded values does not establish equal weights on those values.
11. P(n≤3)=1/2+1/4+1/8=7/8. The odd-weight series is (1/2)(1+1/4+1/16+…)=2/3, also the complement of the even probability 1/3. Individual integer weights depend on n, so cardinality ratios are not the rule.
12. The empirical success frequency is 13/20. It summarizes the record but does not establish a future probability without a model relating past and future observations and an inference argument. An empty record has N=0, so no empirical success-frequency ratio is defined.

**Worked solution 8, slowed down.** The count `4² − 3² = 7` in one step at a time.

1. "The maximum face is 4" means the larger of the two faces equals 4.
2. That holds exactly when both faces are at most 4 and not both are at most 3. (If both are at most 4 and one of them is 4, the larger is 4; if both are at most 3, the larger is at most 3.)
3. Pairs with both faces at most 4: 4 choices for the first die times 4 for the second, `4 × 4 = 4² = 16`. (Product rule for ordered choices, lesson 019.)
4. Pairs with both faces at most 3: `3 × 3 = 3² = 9`. Every one of them is also among the 16, because a face at most 3 is at most 4.
5. Removing a subset removes its count: `16 − 9 = 7`. (The 7 pairs are the complement of the 9 inside the 16.)
6. Check by listing: `(1,4), (2,4), (3,4), (4,4), (4,3), (4,2), (4,1)`, seven pairs. The probability is `7/36`.

## Checkpoint

Specify an experiment, its sample space, and its probability weights before calculating an event probability. Derive the complement and overlapping-union rules, enumerate a finite event exactly, and explain why grouping outcomes can destroy uniformity. State which facts follow from the probability axioms, which depend on the chosen model, and which summarize observed data. Conditional probability, independence, random variables, sampling theorems, and statistical inference follow in later lessons.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a probability appears in a paper, a log or your own code.

1. **What is the experiment, as a procedure?** When does it start, when does it stop, and what is written down?
2. **What is one outcome, and can I list or count all of them?** If the space is small, list it in code and count it.
3. **What is the event, as a set of outcomes?** Turn the words into a yes-or-no test on one outcome.
4. **Where do the weights come from?** A symmetry, a mechanism, data, or a declaration? Are they nonnegative, and do they add to one?
5. **Am I adding probabilities?** Then are the events disjoint? If not, where is the overlap subtracted?
6. **Am I counting?** Then are the things I count equally weighted, or are they groups of unequal size?
7. **Is this number a probability in a model or a frequency in a record?** If a frequency: how many observations, and how large is `√(p(1 − p)/N)`?
8. **Does a second route agree?** The complement, a direct listing, or a simulation with a fixed seed.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Normalization of a model's output.** [code/10_information_theory.py](../../../code/10_information_theory.py), line 67: `return e / e.sum()`. The division by the total makes the outputs a finite probability model on the vocabulary.
- **Counts turned into weights.** [code/nn/pretrain_steps.py](../../../code/nn/pretrain_steps.py), lines 176 to 179: each row of counts is divided by `row_total`. This is an empirical distribution, one per context.
- **A fixed seed before sampling.** The same file, line 189: `random.seed(0)`.
- **Sampling one outcome from a finite model.** [code/03_train_tiny_gpt.py](../../../code/03_train_tiny_gpt.py), line 85: `nxt = torch.multinomial(logits.softmax(-1), 1)` draws one token according to the weights.
- **The definition of a prediction as a list of probabilities.** [Neural Networks Foundations 4A, section 4A.1](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md): "A prediction is a list of probabilities, one per possible token, that add up to 1."
- **The probability ideas the main tutorial needs.** [Chapter 16, section 16.2](../../../tutorial/16_probability_and_information_theory.md), "Probability refresher, at the depth we need". This lesson and the next supply what that refresher assumes.
- **A valid-looking distribution that is not about data.** Chapter 16, section 16.11, on attention weights.

### A small investigation

**Question.** The lesson used `√(p(1 − p)/N)` as the typical size of a sampling error without deriving it. Does it describe what simulations do?

**Prediction, written before running.** For the event "two dice sum to seven" (`p = 1/6`), repeat a simulation of N rolls 400 times and measure the root-mean-square error: square each error, average the squares, take the square root. If the yardstick is right, this value should be close to `√(p(1 − p)/N)` at every N, and it should halve each time N is multiplied by four. Most of the 400 frequencies should land within two yardsticks of p.

**Method.** N takes the values 100, 400, 1600 and 6400. One generator with seed 2026 supplies all rolls. For each N: 400 repeats, each giving one frequency.

**Criterion, decided before running.** The prediction is confirmed if (a) the ratio of the measured value to the yardstick is between 0.9 and 1.1 at every N, (b) each fourfold step in N multiplies the measured value by a factor between 0.45 and 0.55, and (c) at least 360 of the 400 frequencies (90 percent) are within two yardsticks at every N. Any one failure refutes it.

<!-- run:051-13 -->
```python
import math
import random

p = 1 / 6
repeats = 400
rng = random.Random(2026)
print("     N   rms error   sqrt(p(1-p)/N)   rms/yardstick   rms/previous   within 2 yardsticks")
previous = None
for trials in [100, 400, 1600, 6400]:
    yardstick = math.sqrt(p * (1 - p) / trials)
    squared = 0.0
    close = 0
    for repeat in range(repeats):
        hits = 0
        for trial in range(trials):
            if rng.randint(1, 6) + rng.randint(1, 6) == 7:
                hits = hits + 1
        error = hits / trials - p
        squared = squared + error ** 2
        if abs(error) <= 2 * yardstick:
            close = close + 1
    rms = math.sqrt(squared / repeats)
    step = "  -  " if previous is None else f"{rms / previous:.3f}"
    print(f"{trials:>6}   {rms:.5f}     {yardstick:.5f}          {rms / yardstick:.3f}          {step}         {close} of {repeats}")
    previous = rms
```
<!-- out:051-13 -->
```text
     N   rms error   sqrt(p(1-p)/N)   rms/yardstick   rms/previous   within 2 yardsticks
   100   0.03593     0.03727          0.964            -           391 of 400
   400   0.01849     0.01863          0.992          0.515         386 of 400
  1600   0.00876     0.00932          0.941          0.474         391 of 400
  6400   0.00462     0.00466          0.992          0.527         383 of 400
```

**Result.** All three parts of the criterion hold. (a) The ratios are 0.964, 0.992, 0.941 and 0.992. (b) The step factors are 0.515, 0.474 and 0.527. (c) The counts within two yardsticks are 391, 386, 391 and 383 of 400. The yardstick describes these simulations to within about 6 percent, and the error halves when N is quadrupled.

**What would have changed my mind.** Ratios far from 1 at every N would have meant the formula was wrong or was being applied to trials that are not alike. A step factor near 0.25 would have meant the error falls like `1/N`, and a factor near 1 would have meant more data does not help; either would contradict the `1/√N` law. What this investigation does not show: it does not derive the formula, it tests one value of p, and its own measured values carry sampling error, since they come from 400 repeats. The derivation is in lessons 056 and 058.

**What the coverage count means.** The statement that most simulated frequencies land within two yardsticks rests on this lesson's own investigation (383 to 391 of 400). At fixed N and p, the exact long-run share over repeated independent records comes from adding the probabilities of the success counts inside the band. Those counts have the **binomial distribution**, the model for the number of successes in N independent trials with common success probability p (lesson 056). A **normal approximation** uses a continuous bell-shaped curve to estimate that share when both `Np` and `N(1 − p)` are sufficiently large; more repetitions at a fixed N do not make that approximation exact. For `N = 1`, `p = 1/6`, the squared yardstick is `5/36`. Frequency 0 is inside two yardsticks because its squared error `1/36` is at most `4 × 5/36 = 20/36`. Frequency 1 is outside because its squared error is `25/36`. The probability that one record is inside is therefore `P(no success) = 5/6`. More repetitions estimate this fixed probability; they do not change it or force every finite batch to have exactly that share. The general normal approximation is not derived in this lesson.

### Say it in one minute

"Before I compute a probability I say what the experiment is: the procedure, when it stops and what gets written down. One complete record is an outcome, and the set of all possible records is the sample space. An event is a set of outcomes, picked out by a yes-or-no question. A finite probability model puts a nonnegative weight on every outcome, with the weights adding to one, and the probability of an event is the total weight of its members. Three axioms hold for every model: probabilities are nonnegative, the whole space has probability one, and probabilities of disjoint events add. From those I get the complement rule, monotonicity, and the union formula, which subtracts the overlap because adding counts it twice. If all outcomes have equal weight, probability is a count over a count, but that is an assumption. Grouping preserves uniformity exactly when the groups have equal total weight. The uniform dice-pair model has thirty-six equally likely pairs and eleven unequally likely sums. On an infinite list there is no uniform model at all, though unequal weights such as one half, one quarter, one eighth work. Finally, an empirical frequency summarizes one finite record. For independent trials with the same event probability p, its error has a yardstick: the square root of the whole fraction p times one minus p, all over N. I report N with it."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

A coin is observed three times in order. Under equal weights on the ordered sequences, find the probability of at least two heads. Then find the probability of at most one head.

**Worked solution.**

1. Each observation has 2 faces, so there are `2 × 2 × 2 = 8` ordered sequences. (Product rule.)
2. List them, holding the first face and running through the others: `HHH, HHT, HTH, HTT, THH, THT, TTH, TTT`. Eight sequences, all different.
3. Each has weight `1/8`. (Uniform model.)
4. "At least two heads" means two or three heads. Test each: `HHH` (3, yes), `HHT` (2, yes), `HTH` (2, yes), `HTT` (1, no), `THH` (2, yes), `THT` (1, no), `TTH` (1, no), `TTT` (0, no).
5. The event is `{HHH, HHT, HTH, THH}`: 4 sequences.
6. `P = 4/8 = 1/2`.
7. "At most one head" is the complement of "at least two heads": a sequence has either at most one head or at least two. So its probability is `1 − 1/2 = 1/2`. (Complement rule.)

Check by listing the complement: `{HTT, THT, TTH, TTT}`, 4 sequences, `4/8 = 1/2`. Second check by symmetry: exchanging the letters H and T turns "at least two heads" into "at least two tails", which is "at most one head"; the exchange maps the sample space onto itself and keeps the equal weights, so the two events have the same probability, and they add to 1.

### Problem 2 (by hand, a model with unequal weights)

A model has four outcomes a, b, c, d. Three weights are given: `p(a) = 1/4`, `p(b) = 1/3`, `p(c) = 1/6`. Find `p(d)`. Then find `P({a, c})` and `P(not b)`.

**Worked solution.**

1. Common denominator for 4, 3 and 6: 12. `1/4 = 3/12`, `1/3 = 4/12`, `1/6 = 2/12`.
2. Sum of the three given weights: `3/12 + 4/12 + 2/12 = 9/12`.
3. Normalization requires the total to be `12/12`, so `p(d) = 12/12 − 9/12 = 3/12 = 1/4`.
4. Check nonnegativity: `1/4 ≥ 0`. The model is valid.
5. `P({a, c}) = 3/12 + 2/12 = 5/12`. (Definition of P.)
6. `P(not b) = 1 − p(b) = 1 − 4/12 = 8/12 = 2/3`. (Complement rule.)

Check step 6 directly: "not b" is `{a, c, d}`, with total `3/12 + 2/12 + 3/12 = 8/12 = 2/3`.

### Problem 3 (find and repair the error)

A report says: "Event A has probability 7/10 and event B has probability 6/10. They are mutually exclusive, so the probability that at least one occurs is 7/10 + 6/10 = 13/10." Find what is wrong and state what can be said.

**Worked solution.**

1. The result `13/10` is greater than 1. No event has a probability above 1, so something is wrong. (Bound `P ≤ 1`.)
2. The addition used the rule for disjoint events. Test the claim of disjointness with the lower bound on an overlap: `P(A ∩ B) ≥ P(A) + P(B) − 1 = 7/10 + 6/10 − 10/10 = 3/10`.
3. The overlap has probability at least `3/10`, which is positive. Events with a positive-probability overlap share at least one outcome, so A and B are not disjoint. The phrase "mutually exclusive" is the error.
4. The upper bound: `P(A ∩ B) ≤ min(7/10, 6/10) = 6/10`.
5. With the union formula, `P(A ∪ B) = 13/10 − P(A ∩ B)`. As the overlap ranges from `3/10` to `6/10`, the union ranges from `10/10 = 1` down to `7/10`.

A correct sentence: "A has probability 7/10 and B has probability 6/10. They must overlap with probability at least 3/10. The probability that at least one occurs is between 7/10 and 1; finding it needs the probability that both occur."

### Problem 4 (explain aloud)

Without writing, explain to a colleague the difference between an outcome, an event, a probability and a frequency, using two dice. Speak for about forty seconds. Then compare with the model answer.

**Model answer.** "I roll two dice and write down both faces in order. One outcome is one such record, for example four then three. The sample space is all thirty-six records. An event is a set of records: 'the sum is seven' is the set of six records one-six, two-five, three-four, four-three, five-two and six-one. The event occurs if the record I rolled is in that set. A probability is a number that a model assigns to an event; in the model where all thirty-six records have equal weight, the event has probability six over thirty-six, which is one sixth. A frequency is a number I compute from data: if I roll thirty-six thousand times and see five thousand nine hundred forty-eight sevens, the frequency is that count over thirty-six thousand, about 0.165. The probability belongs to the model and does not change. The frequency belongs to that record and would be different in another record, with a single-record error yardstick of about two thousandths at this record length."

Check your spoken answer against five points: it said what a record is; it gave the event as a set, with members; it named the model when giving the probability; it named the record when giving the frequency; it said the frequency varies between records.

### Problem 5 (coding)

Write a function `event_probability(outcomes, predicate)` that returns the exact probability of an event in a uniform model, given the list of outcomes and a yes-or-no function. It must refuse an empty sample space. Use it to find the probability of at least one six in four rolls of a die, check the answer by the complement rule, and check it by simulation with the sampling error stated.

**Worked solution.** By hand first. There are `6 × 6 × 6 × 6 = 1296` ordered records of four rolls. "No six" means each roll is one of 5 faces: `5 × 5 × 5 × 5 = 625` records. So `P(no six) = 625/1296` and `P(at least one six) = 1 − 625/1296 = 671/1296`. As a decimal, `671/1296 ≈ 0.5177`: slightly better than an even chance.

<!-- run:051-14 -->
```python
import random
from fractions import Fraction
from itertools import product


def event_probability(outcomes, predicate):
    """Exact P(event) in a uniform model: count the outcomes where predicate is true."""
    outcomes = list(outcomes)
    if len(outcomes) == 0:
        raise ValueError("the sample space is empty")
    favourable = sum(1 for outcome in outcomes if predicate(outcome))
    return Fraction(favourable, len(outcomes))


four_rolls = list(product(range(1, 7), repeat=4))
print("outcomes:", len(four_rolls), " first:", four_rolls[0], " last:", four_rolls[-1])
no_six = event_probability(four_rolls, lambda rolls: 6 not in rolls)
some_six = event_probability(four_rolls, lambda rolls: 6 in rolls)
print("P(no six) =", no_six, " = (5/6)^4:", no_six == Fraction(5, 6) ** 4)
print("P(at least one six) =", some_six, "=", round(float(some_six), 5))
print("complement rule agrees:", some_six == 1 - no_six)

rng = random.Random(7)
trials = 20000
hits = sum(1 for trial in range(trials) if 6 in [rng.randint(1, 6) for roll in range(4)])
p = float(some_six)
yardstick = (p * (1 - p) / trials) ** 0.5
print("simulated frequency:", hits / trials, " error", round(hits / trials - p, 5), " yardstick", round(yardstick, 5))

try:
    event_probability([], lambda outcome: True)
except ValueError as error:
    print("empty space ->", type(error).__name__ + ":", error)
```
<!-- out:051-14 -->
```text
outcomes: 1296  first: (1, 1, 1, 1)  last: (6, 6, 6, 6)
P(no six) = 625/1296  = (5/6)^4: True
P(at least one six) = 671/1296 = 0.51775
complement rule agrees: True
simulated frequency: 0.5143  error -0.00345  yardstick 0.00353
empty space -> ValueError: the sample space is empty
```

- `outcomes = list(outcomes)` makes a list so that the outcomes can be counted with `len` even if the caller passed a generator. "Generator" here is a different thing from the random-number generator `rng` of the earlier snippets. It means a Python object that hands out its items one at a time, such as a generator expression `(w for w in ...)` or the object returned by `product(...)`. Such an object has no `len`: `len(product(range(2), repeat=2))` raises `TypeError: object of type 'itertools.product' has no len()`. It can also be gone through only once: `list` of it gives 4 items the first time and 0 the second. Copying it into a list first fixes both problems.
- `favourable = sum(1 for outcome in outcomes if predicate(outcome))` counts the outcomes for which the test is true.
- `product(range(1, 7), repeat=4)` yields all 1296 records in order, from `(1, 1, 1, 1)` to `(6, 6, 6, 6)`.
- `lambda rolls: 6 not in rolls` is the test "no six"; `lambda rolls: 6 in rolls` is "at least one six".
- `no_six == Fraction(5, 6) ** 4` confirms that `625/1296` equals `(5/6)^4`, since `5^4 = 625` and `6^4 = 1296`.
- The simulation rolls four dice 20000 times with seed 7. `[rng.randint(1, 6) for roll in range(4)]` is one record of four rolls.
- The frequency is `0.5143`, the error `−0.00345` and the yardstick `0.00353`. The miss is a little under one yardstick, so the simulation is consistent with `671/1296`.
- The last block shows the refusal: `ValueError: the sample space is empty`.

A tempting wrong answer is `4 × 1/6 = 2/3`, from adding the probability of a six on each roll. That is the union bound: it is an upper limit, valid but not equal, because the four events "six on roll k" overlap. The exact value `0.5177` is below `0.6667`, as the bound requires.

### Problem 6 (connects to machine learning)

In the text `hello hell`, look at every position where the current character is `l` and a next character exists. Treat "the next character" as the experiment. Build the empirical distribution over the text's vocabulary, check that it is a finite probability model, and find the probability that the next character is a vowel. Which listed outcomes have weight zero, and what does that weight mean?

**Worked solution.** By hand first. Number the positions from 0: `h0 e1 l2 l3 o4 (space)5 h6 e7 l8 l9`. The character `l` is at positions 2, 3, 8 and 9. Position 9 is last and has no next character. The next characters are: after position 2, `l`; after position 3, `o`; after position 8, `l`. The record of followers is `l, o, l`, with `N = 3`. Relative counts: `l` has `2/3`, `o` has `1/3`. The vocabulary of the text is the five characters space, `e`, `h`, `l`, `o`; the other three get `0/3 = 0`. Check: `0 + 0 + 0 + 2/3 + 1/3 = 1`. The vowels in the vocabulary are `e` and `o`, so `P(vowel) = 0 + 1/3 = 1/3`.

<!-- run:051-15 -->
```python
from fractions import Fraction

text = "hello hell"
followers = []
for i in range(len(text) - 1):
    if text[i] == "l":
        followers.append(text[i + 1])
print("tokens that follow 'l':", followers)

vocabulary = sorted(set(text))
print("vocabulary (the sample space):", vocabulary)
model = {token: Fraction(followers.count(token), len(followers)) for token in vocabulary}
for token in vocabulary:
    print(f"  p(next = {token!r}) = {model[token]}")
print("nonnegative:", all(weight >= 0 for weight in model.values()), " total:", sum(model.values()))

vowels = {token for token in vocabulary if token in "aeiou"}
print("event 'next token is a vowel':", sorted(vowels))
print("P(vowel) =", sum(model[token] for token in vowels))
print("P(not a vowel) =", 1 - sum(model[token] for token in vowels))
zero_weight = sorted(token for token in vocabulary if model[token] == 0)
print("listed outcomes with zero weight:", zero_weight)
```
<!-- out:051-15 -->
```text
tokens that follow 'l': ['l', 'o', 'l']
vocabulary (the sample space): [' ', 'e', 'h', 'l', 'o']
  p(next = ' ') = 0
  p(next = 'e') = 0
  p(next = 'h') = 0
  p(next = 'l') = 2/3
  p(next = 'o') = 1/3
nonnegative: True  total: 1
event 'next token is a vowel': ['e', 'o']
P(vowel) = 1/3
P(not a vowel) = 2/3
listed outcomes with zero weight: [' ', 'e', 'h']
```

- `for i in range(len(text) - 1):` visits positions 0 to 8, every position that has a next character.
- `if text[i] == "l": followers.append(text[i + 1])` records the next character whenever the current one is `l`.
- `vocabulary = sorted(set(text))` is the sample space: the distinct characters of the text, in sorted order. The space sorts first.
- `model = {token: Fraction(followers.count(token), len(followers)) for token in vocabulary}` is the empirical distribution: count over count, for every token in the vocabulary, including those with count 0.
- In `f"  p(next = {token!r}) = {model[token]}"`, the `!r` inside the braces formats the value with `repr` instead of `str`, so a string is printed with its quotes. That is what makes the space visible in the output as `' '`; with plain `{token}` the line would read `p(next =  ) = 0`.
- The check line confirms nonnegative weights and a total of 1.
- `vowels` is an event: a set of outcomes. `sum(model[token] for token in vowels)` is its probability, `1/3`. The complement, `2/3`, is the probability of "not a vowel".
- The last line lists the outcomes with weight zero: the space, `e` and `h`.

This is the row for `l` of the bigram table in [section 4A.5](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md), where the tutorial reads it as `P(next = o | current = l) = 1/3`. The vertical bar is the subject of lesson 052. The zero weights say only that `l` was never followed by a space, `e` or `h` in these three observations. They are a summary of a record with `N = 3`. As a prediction about other English text, "after l, never e" is false ("left", "smile"), and a model that keeps the zero would assign such text probability zero.

### Problem 7 (hard: three overlapping events)

Three dice are rolled and recorded in order, with equal weights on the ordered triples. Find the probability that at least two of the three faces are equal. Do it two ways: by the complement, and by extending the overlap correction to three events.

**Worked solution.** *Route 1, the complement.*

1. `|Ω| = 6 × 6 × 6 = 216`.
2. The complement of "at least two equal" is "all three different".
3. Count the triples with all faces different: 6 choices for the first face, 5 for the second (anything but the first), 4 for the third. `6 × 5 × 4 = 120`. (Ordered choices without repetition, lesson 019.)
4. `P(all different) = 120/216 = 5/9`. (Divide numerator and denominator by 24.)
5. `P(at least two equal) = 1 − 5/9 = 4/9`. In counts: `216 − 120 = 96` triples, and `96/216 = 4/9`.

*Route 2, three events.* Let A be "first equals second", B be "second equals third", C be "first equals third". The event wanted is `A ∪ B ∪ C`.

1. First derive the three-event formula from the two-event one. Treat `A ∪ B` as one event D. Then `P(D ∪ C) = P(D) + P(C) − P(D ∩ C)`. (Two-event formula.)
2. `P(D) = P(A) + P(B) − P(A ∩ B)`. (Two-event formula again.)
3. `D ∩ C = (A ∩ C) ∪ (B ∩ C)`: an outcome in C and in "A or B" is in "A and C" or in "B and C". (Distributive law for sets, lesson 009.)
4. `P(D ∩ C) = P(A ∩ C) + P(B ∩ C) − P(A ∩ B ∩ C)`. (Two-event formula applied to the two sets in step 3; their intersection is `A ∩ B ∩ C`.)
5. Substitute steps 2 and 4 into step 1: `P(A ∪ B ∪ C) = P(A) + P(B) + P(C) − P(A ∩ B) − P(A ∩ C) − P(B ∩ C) + P(A ∩ B ∩ C)`.
6. Count A: the first two faces are equal (6 choices for the shared face) and the third is free (6 choices). `|A| = 36`. By the same count `|B| = |C| = 36`.
7. Count `A ∩ B`: first equals second and second equals third, so all three are equal: 6 triples. `A ∩ C` and `B ∩ C` also force all three equal: 6 each. `A ∩ B ∩ C`: all three equal, 6.
8. `|A ∪ B ∪ C| = 36 + 36 + 36 − 6 − 6 − 6 + 6 = 96`.
9. `P = 96/216 = 4/9`. Both routes agree.

<!-- run:051-16 -->
```python
from fractions import Fraction
from itertools import product

omega = list(product(range(1, 7), repeat=3))
all_different = [w for w in omega if len(set(w)) == 3]
some_equal = [w for w in omega if len(set(w)) < 3]
print("outcomes:", len(omega))
print("all three different:", len(all_different), " = 6 * 5 * 4:", len(all_different) == 6 * 5 * 4)
print("at least two equal:", len(some_equal), " probability", Fraction(len(some_equal), len(omega)))
print("complement rule:", 1 - Fraction(len(all_different), len(omega)))

A = {w for w in omega if w[0] == w[1]}
B = {w for w in omega if w[1] == w[2]}
C = {w for w in omega if w[0] == w[2]}
print("sizes:", len(A), len(B), len(C), " pair overlaps:", len(A & B), len(A & C), len(B & C), " triple:", len(A & B & C))
print("inclusion-exclusion:", len(A) + len(B) + len(C) - len(A & B) - len(A & C) - len(B & C) + len(A & B & C))
print("union counted directly:", len(A | B | C))
print("sum of the three probabilities (union bound):", Fraction(len(A) + len(B) + len(C), len(omega)))
```
<!-- out:051-16 -->
```text
outcomes: 216
all three different: 120  = 6 * 5 * 4: True
at least two equal: 96  probability 4/9
complement rule: 4/9
sizes: 36 36 36  pair overlaps: 6 6 6  triple: 6
inclusion-exclusion: 96
union counted directly: 96
sum of the three probabilities (union bound): 1/2
```

- `omega = list(product(range(1, 7), repeat=3))` lists the 216 ordered triples.
- `set(w)` turns a triple into a set, and a set keeps each value once: `set((2, 5, 2))` is `{2, 5}`, of size 2, while `set((1, 2, 3))` has size 3. So `len(set(w)) == 3` means "all three faces are different", and `len(set(w)) < 3` means "at least two faces are equal". Say: "the number of distinct faces in w is three."
- `A`, `B`, `C` are the three events of Route 2, built with set comprehensions; `&` and `|` are intersection and union.

The snippet confirms each count: 216 outcomes, 120 with all faces different, 96 with at least two equal, the three event sizes of 36, the overlaps of 6, and the total 96 by both the formula and a direct union. Its last line prints the union bound, `(36 + 36 + 36)/216 = 1/2`. The bound holds, `4/9 ≤ 1/2`, and it is not far off here because the overlaps are small.

What to take from the hard part: any pair of the three equalities forces the third, so every pairwise intersection is the same set as the triple intersection. Subtracting three copies of it and adding one back leaves a net subtraction of two copies. The triples with all faces equal were counted three times in `36 + 36 + 36` and must be counted once.

## Notebook

The companion notebook is [pq051_sample_spaces_events_and_probability.ipynb](../../../notebooks/prereq_steps/pq051_sample_spaces_events_and_probability.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the number of coin observations, the weights of the device model, the two dice events, the recording rule for grouping, the seed and the number of trials of each simulation, and the stopping probability of the infinite model. The notebook draws this lesson's figures live from your numbers, adds a plot of simulated error against the number of trials that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq051_sample_spaces_events_and_probability.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States that "Python uses the Mersenne Twister as the core generator", that it is "completely deterministic", that `randint(a, b)` returns "a random integer N such that `a <= N <= b`", that `random()` returns a float "in the range `0.0 <= X < 1.0`", and that `choice` returns "a random element from the non-empty sequence". Used in "Step by step: uniform counting, grouping, and the first simulation", "Step by step: observed frequency", the investigation and Problem 5.
2. Python Software Foundation, "`itertools` — Functions creating iterators for efficient looping", Python 3.13 documentation, <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. Describes `product` as the "Cartesian product of the input iterables", "roughly equivalent to nested for-loops", with the `repeat` argument; and `combinations` as returning "r length subsequences of elements from the input iterable", and that "The combination tuples are emitted in lexicographic order according to the order of the input *iterable*. If the input *iterable* is sorted, the output tuples will be produced in sorted order." Used in snippets 051-02, 051-05, 051-07, 051-14 and 051-16.
3. Python Software Foundation, "Built-in Functions: `sum`", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html#sum>, accessed 2026-12-08. States "Changed in version 3.12: Summation of floats switched to an algorithm that gives higher accuracy and better commutativity on most builds." Used for the two different float totals in snippet 051-04.
4. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `isclose` returns "`True` if the values a and b are close to each other" and that "the default tolerance is `1e-09`, which assures that the two values are the same within about 9 decimal digits". Used in snippet 051-04.
5. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States the `Fraction(numerator, denominator)` constructor, that a zero denominator raises `ZeroDivisionError`, and that a `Fraction` built from a float takes the float's exact stored value ("`Fraction(1.1)` does not return `Fraction(11, 10)`"). Used in every snippet that builds a `Fraction`, and for the error in snippet 051-12.
6. Python Software Foundation, "Built-in Types: Set Types — `set`, `frozenset`", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html#set-types-set-frozenset>, accessed 2026-12-08. States that "a set object is an unordered collection of distinct hashable objects", that `frozenset` "is immutable and hashable", and defines `<=`, `|`, `&` and `-`. Used in snippets 051-02, 051-05, 051-06 and 051-07. Also: a set "has no hash value and cannot be used as either a dictionary key or as an element of another set", while a frozenset "can therefore be used as a dictionary key or as an element of another set"; used in the explanation before snippet 051-05.
7. NumPy Developers, "`numpy.random.Generator.integers`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html>, accessed 2026-12-08. States "Return random integers from low (inclusive) to high (exclusive)". Used in snippet 051-10 and its warning about the excluded upper end.
8. Wikipedia, "Probability axioms", <https://en.wikipedia.org/wiki/Probability_axioms>, accessed 2026-12-08. States that the axioms were "introduced by Russian mathematician Andrey Kolmogorov in 1933", lists non-negativity, unit measure and sigma-additivity, and derives monotonicity, `P(∅) = 0`, the complement rule and the bound `0 ≤ P(E) ≤ 1`. It cites Kolmogorov, *Foundations of the Theory of Probability* (Chelsea, New York, 1950; original 1933). This is an encyclopedia page standing in for the book, which was not opened; see "Unverified". Used in "Step by step: the axioms".
9. Wikipedia, "Population proportion", <https://en.wikipedia.org/wiki/Population_proportion>, accessed 2026-12-08. Gives the standard deviation of the sampling distribution of a sample proportion as `√(P(1 − P)/n)`, under a simple random sample with independent observations. Used for the yardstick in "Step by step: uniform counting, grouping, and the first simulation" and everywhere after it. The course's own derivation is in lessons 056 and 058.

10. NIST/SEMATECH, *e-Handbook of Statistical Methods*, "Binomial Distribution", <https://www.itl.nist.gov/div898/handbook/eda/section3/eda366i.htm>, accessed 2026-12-08. Gives the probability mass function and the "probability of observing x successes in N trials", with fixed p. Used for the exact success-count calculation after the investigation.

11. University of Chicago, *Introduction to Data Science*, "10.4. Binomial Distribution", section "Normal Approximation to the Binomial Distribution", <https://ds1.datascience.uchicago.edu/11/4/binomial.html>, accessed 2026-12-08. Says the number of trials must be "sufficiently large" and checks both `np` and `n(1 − p)`. Used for the distinction between exact binomial coverage and its normal approximation after the investigation.

**Secondary sources to expand with**

- Charles M. Grinstead and J. Laurie Snell, *Introductory Probability*, LibreTexts edition, <https://stats.libretexts.org/Bookshelves/Probability_Theory/Introductory_Probability_(Grinstead_and_Snell)>: a free textbook whose chapter 1, "Discrete Probability Distributions", covers sample spaces, events and simulation with many worked examples, and whose chapter 8 is the law of large numbers.
- Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", <https://docs.python.org/3.13/tutorial/floatingpoint.html>: why `0.1` is not stored exactly. It shows the same two facts as snippet 051-04: ten values of `0.1` added one at a time do not equal `1.0`, while `sum([0.1] * 10) == 1.0` is `True`; and the stored value of `0.1` is `3602879701896397/36028797018963968`.
- Main tutorial, [Chapter 16](../../../tutorial/16_probability_and_information_theory.md): where these definitions are used for language models, from the categorical distribution to perplexity and sampling.

**Unverified**

- Kolmogorov's 1933 book itself was not opened. The attribution and date rest on the encyclopedia page in item 8.
- The general normal approximation is not derived here. The finite-count example after the investigation checks one boundary case; it does not prove that approximation.

[Previous lesson](../05_calculus/050_differential_equations_and_euler_error.md) · [Next lesson](052_conditional_probability_bayes_and_independence.md) · [Course map](../../COURSE_MAP.md)
