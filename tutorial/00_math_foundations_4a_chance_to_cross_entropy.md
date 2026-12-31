# Math 4A: From a chance to cross-entropy, one idea at a time

> **Level:** 101. Assumes counting, fractions, decimals, percent, the ordinary mean, powers and negative powers from [Arithmetic 1A](00_math_foundations_1a_arithmetic.md), and running one command in a terminal. Logarithms are taught here from the beginning; no earlier knowledge of them is needed.
> **Goal:** Count outcomes and compute exact probabilities in Python; simulate chance with a fixed seed; then turn scores into probabilities and measure a prediction with surprise, entropy, cross-entropy and perplexity, saying every step aloud.
> **Code:** [chance_steps.py](../code/math/chance_steps.py) and [tests](../code/math/test_math_chance_steps.py). · notebook: [notebooks/nb00m_4a_chance_to_cross_entropy.ipynb](../notebooks/nb00m_4a_chance_to_cross_entropy.ipynb)
> **Time:** Ten to fifteen short sittings, two or three units each, with paper beside you (my estimate).

This lesson is the slow bridge into [Math Foundations 4: Probability, statistics and information](00_math_foundations_4_probability_statistics_information.md). Math 4 starts with formal definitions and moves fast. Here we take one idea per unit and build each one from counting. When you finish, Math 4's items on events, counting, conditioning, Bayes' rule, independence, expectation, variance, sampling, entropy and cross-entropy will read as a second, more formal pass over things you can already do.

The route ends at the loss that trains every language model in this program. A language model gives a probability to each possible next word. Training pushes up the probability of the word that actually came next. The number that measures this is cross-entropy. To understand it you need four things in order: what a probability is, how scores become probabilities, what a logarithm is, and what "surprise" means. This lesson builds them in that order.

**How each unit is built.** Every unit has the same seven parts, in the same order:

1. **Plain words.** The idea in everyday language, before any symbol.
2. **Say it aloud.** Exactly how to speak the idea, the notation and the Python.
3. **How to think.** The questions to ask yourself, in order, when you meet this kind of problem.
4. **Worked by hand.** A small example with every step written out. Do it on paper too.
5. **Python, line by line.** A short program that uses plain loops first. Each line is explained. You predict the output, then run it. The real output is pasted under a **[run here]** label.
6. **Common mistake.** A tempting error and how to catch it.
7. **Check yourself.** One question with a worked solution. Write your answer before you open the solution.

**How to run the programs.** Open a terminal in the repository folder. Each unit's program is stored inside [chance_steps.py](../code/math/chance_steps.py). The command under each program runs exactly that program and prints its output. You can also type the program into a file yourself; it gives the same output. Run every command from the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit outcomes
```

```text
coin outcomes: ['heads', 'tails']
number of coin outcomes: 2
die outcomes: [1, 2, 3, 4, 5, 6]
number of die outcomes: 6
```

`OMP_NUM_THREADS=4` requests four threads by default for OpenMP parallel regions, the parts of a program that use OpenMP to run work in parallel. It is not a limit on every thread the process may create ([OpenMP 5.0: `OMP_NUM_THREADS`](https://www.openmp.org/spec-html/5.0/openmpse50.html) [from docs]). `.venv/bin/python` is the project's Python. `-B` stops Python from writing cache files ([command line: `-B`](https://docs.python.org/3.13/using/cmdline.html#cmdoption-B) [from docs]). `--unit outcomes` chooses the program of unit 4A.1. `--unit all` runs every unit in order. Nothing in this lesson downloads data or writes files, except the experiment in the 🔬 Do block, which you save yourself.

**What Python you need.** [Arithmetic 1A](00_math_foundations_1a_arithmetic.md) used `print`, lists, `len` and `Fraction`. This lesson introduces each new piece of Python (a loop, an `if`, a dictionary, a seed) at the moment it first appears, and explains it there. The [Python primer](00_primer_python.md) gives more practice if you want it.

**Exact and stored numbers.** Most probabilities in this lesson are kept as exact fractions with `fractions.Fraction`, as in [1A unit 12](00_math_foundations_1a_arithmetic.md#fraction-meaning). Later units use ordinary decimal numbers ("floats"), which a computer stores approximately ([1A unit 31](00_math_foundations_1a_arithmetic.md#represented)). Unit 4A.30 returns to what that approximation does to probability checks.

**Logarithms.** Units 4A.20 and 4A.21 teach the minimum you need about logarithms, in small steps. A full lesson on powers and logarithms is [Math 1D: Exponents and logarithms](00_math_foundations_1d_exponents_and_logarithms.md); read it alongside this one if you want more practice.

> **Mental model:** With equally likely outcomes, probability is counting, then dividing. Every later idea in this lesson, up to the training loss, is a count, a share, an average or a logarithm of a share.

## Reading route

Counting chance

- [4A.1 An experiment, an outcome, the list of all outcomes](#u-outcomes)
- [4A.2 Counting two dice with nested loops](#u-two-dice)
- [4A.3 An event is a collection of outcomes](#u-events)
- [4A.4 Probability as favourable over total](#u-probability)
- [4A.5 Two rules every probability obeys](#u-rules)
- [4A.6 "Not", "and", "or", and the double-counting mistake](#u-not-or-and)

Simulating chance

- [4A.7 Simulation: relative frequency approaches probability](#u-simulation)
- [4A.8 What a seed is, and why this program fixes it](#u-seed)

Information that changes the count

- [4A.9 Conditional probability from a count table](#u-conditional)
- [4A.10 Independence: knowing one does not change the other](#u-independence)
- [4A.11 Bayes' rule by counting 10 000 people](#u-bayes)

Distributions and averages

- [4A.12 A probability distribution is a table that sums to 1](#u-distribution)
- [4A.13 Unequal probabilities and `random.choices`](#u-weighted)
- [4A.14 Expected value is a long-run average](#u-expected-value)
- [4A.15 Variance and standard deviation: typical distance from the average](#u-variance)

From scores to a next word

- [4A.16 The number e and the exp function](#u-exp)
- [4A.17 Softmax: turning scores into probabilities](#u-softmax)
- [4A.18 Temperature](#u-temperature)
- [4A.19 Sampling the next word](#u-next-token)

From probability to loss

- [4A.20 The base-2 logarithm: counting doublings](#u-log2)
- [4A.21 The natural logarithm and the bits-nats conversion](#u-ln)
- [4A.22 Surprise, in bits](#u-surprise)
- [4A.23 Entropy: average surprise](#u-entropy)
- [4A.24 Cross-entropy: surprise when your belief is wrong](#u-cross-entropy)
- [4A.25 Checking one example against PyTorch](#u-torch-check)
- [4A.26 Why training minimises cross-entropy](#u-training-loss)
- [4A.27 Perplexity: the effective number of choices](#u-perplexity)

Pitfalls

- [4A.28 Probabilities that do not sum to 1](#u-check-total)
- [4A.29 The logarithm of zero](#u-log-zero)
- [4A.30 Float sums such as 0.1 + 0.2](#u-float-sums)

The fourth classic pitfall, confusing $P(A\mid B)$ with $P(B\mid A)$, is taught inside units 4A.9 and 4A.11, where the numbers show it directly.

## 🔬 Do: how fast does a simulated frequency close in on a probability?

Read this block now, write your prediction, and run the experiment after unit 4A.8. The units in between show one simulation; do not use them to revise your prediction.

**Question.** Roll two fair, independent dice many times in simulation. Here independent means that knowing one result does not change the chances for the other. Count how often the sum is 7, and divide by the number of rolls. That fraction is the relative frequency. Its distance from the exact probability $1/6$ is the error. If you roll 100 times as often, by what factor does the typical error shrink?

**Hypotheses.** (H1) The error shrinks in proportion to the number of rolls: 100 times the rolls gives one hundredth of the error. (H2) The error shrinks more slowly: 100 times the rolls gives about one tenth of the error. (H3) The error does not keep shrinking.

**Prediction: ____** (write it in your log before continuing). Write two numbers: the shrink factor from 1 000 rolls to 100 000 rolls, and the mean error at 100 000 rolls.

**Design.** The variable you change is the number of rolls: 10, 100, 1 000, 10 000 and 100 000. You keep fixed the dice (fair and independent), the event ("sum is 7") and the random-number generator. The metric is the absolute error, $\lvert\text{relative frequency}-1/6\rvert$, where the bars mean "distance from zero, ignoring the sign". The variance source is the seed: five seeds, 0 to 4, give five independent runs at each size. Each cell of the table restarts the stream from its seed. So within one seed the runs are nested: the 1 000-roll run begins with the same 100 rolls as the 100-roll run. The comparison across seeds is what supplies independent repeats. Report the mean error over the five seeds, and the smallest and largest error as the spread.

**[run here]** (under two seconds on a laptop CPU)

```bash
mkdir -p work/day0/math_foundations_4a_chance_to_cross_entropy
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --experiment --seeds 0 1 2 3 4 | tee work/day0/math_foundations_4a_chance_to_cross_entropy/frequency_error.txt
```

`mkdir -p` creates your lesson folder under `work/` if it does not exist. `tee` prints the table and also saves it to the file named after it.

**Analysis.** Divide the mean error at 1 000 rolls by the mean error at 100 000 rolls. That is your measured shrink factor. Compare it with 100 (H1) and 10 (H2). Look at the spread: if one seed is far from the others, say so instead of hiding it.

**What would change your mind.** If the mean error at 100 000 rolls is not clearly smaller than at 1 000 rolls, H3 survives for this generator; check the program before you doubt the mathematics. A measured factor between 5 and 20 counts as evidence for H2 over H1. A factor near 100 would refute H2. Five seeds are few: if your factor lands outside 5 to 20, run `--seeds 5 6 7 8 9` and report both sets.

**What this does not show.** A table of five seeds is evidence, not proof. The proof that the frequency settles is the law of large numbers ([Math 4 item 19](00_math_foundations_4_probability_statistics_information.md#lln)). The reason for the factor is the square-root law in [Math 4 item 20](00_math_foundations_4_probability_statistics_information.md#clt).

<details><summary>Author's reference results [run here]. Open only after you have scored your prediction.</summary>

Seeds 0 to 4 (summary lines of the table; the full output is in the evidence folder):

```
trials  mean_abs_error  min      max      mean_error_x_sqrt(trials)
    10  0.12667         0.03333  0.23333  0.401
   100  0.03067         0.00667  0.05333  0.307
  1000  0.00893         0.00133  0.02567  0.282
 10000  0.00257         0.00077  0.00543  0.257
100000  0.00165         0.00046  0.00369  0.522
```

The measured factor from 1 000 to 100 000 rolls is $0.00893/0.00165\approx5.4$. Seed 0 dominates the last row: its error at 100 000 rolls is 0.00369, while the other four seeds are between 0.00046 and 0.00164. A second set, seeds 5 to 9, gave mean errors 0.01080 and 0.00092 at the same two sizes, a factor of about 11.7. Both sets fall in the 5 to 20 band, so they favour H2 over H1. The last column, error times the square root of the number of rolls, stays within a factor of about two (0.26 to 0.52) while the number of rolls grows ten-thousandfold. Under H2 that column would stay level apart from luck; under H1 it would fall a hundredfold. Evidence: `runs/math_chance_20261208/experiment_seeds0-4.txt` and `experiment_seeds5-9.txt`.

</details>

<a id="u-outcomes"></a>
## 4A.1 An experiment, an outcome, the list of all outcomes

> **Mental model:** List every way the action can end, once each. Everything later counts entries of this list.

**Plain words.** An **experiment** is an action whose result you cannot know in advance, but whose possible results you can list. Tossing a coin is an experiment. Rolling a die is an experiment. An **outcome** is one possible result of the experiment: "heads" is one outcome of a coin toss; "4" is one outcome of a die roll. The **sample space** is the list of all outcomes of an experiment. A good sample space has two properties. First, it is complete: every result that can happen is on the list. Second, it has no overlap: each result that happens matches exactly one entry.

**Say it aloud.** "The experiment is one roll of a die. Its outcomes are one, two, three, four, five and six. The sample space is the list one to six. It has six outcomes." Mathematicians write the sample space with the Greek capital letter $\Omega$. We say "omega". So $\Omega=\{1,2,3,4,5,6\}$ is read "omega is the set containing one, two, three, four, five, six". The curly braces mean "the collection of these items".

**How to think.**

1. What exactly is the action? One coin? One die? Two dice?
2. What does one result look like? A word, a number, a pair of numbers?
3. Have I listed every possible result?
4. Does any real result match two entries, or none? If so, the list is wrong.

**Worked by hand.** A coin toss: the results are heads and tails. The coin landing on its edge is ignored in this model; we say so explicitly instead of pretending it cannot happen. The sample space is {heads, tails}, with 2 outcomes. A die roll: the face that lands on top shows 1, 2, 3, 4, 5 or 6. The sample space is {1, 2, 3, 4, 5, 6}, with 6 outcomes. Notice that "even" is not an outcome of a die roll. "Even" describes several outcomes at once (2, 4 and 6). Unit 4A.3 gives that kind of description its own name.

**Python, line by line.** Unit `outcomes`:

```python
coin = ["heads", "tails"]
die = [1, 2, 3, 4, 5, 6]
print("coin outcomes:", coin)
print("number of coin outcomes:", len(coin))
print("die outcomes:", die)
print("number of die outcomes:", len(die))
```

- Line 1 makes a **list** named `coin`. A list holds items in order between square brackets, separated by commas. The quotation marks make each item a piece of text, called a **string**.
- Line 2 makes a list named `die` that holds six whole numbers.
- Line 3 prints a label (the text in quotes) and then the list. `print` separates its items with one space.
- Line 4 prints `len(coin)`. `len` counts the items in a list.
- Lines 5 and 6 do the same for the die.

**Predict first.** Write the four lines you expect to see. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit outcomes
```

```text
coin outcomes: ['heads', 'tails']
number of coin outcomes: 2
die outcomes: [1, 2, 3, 4, 5, 6]
number of die outcomes: 6
```

Python prints strings inside single quotes, even though we typed double quotes. Both quote styles make the same string.

**Common mistake.** Listing a description instead of outcomes, for example writing the die's sample space as ["odd", "even", "six"]. The outcome 6 then matches both "even" and "six": the list overlaps. Catch it by taking each real result and asking "how many entries does this match?" The answer must be exactly one.

**Check yourself.** A spinner has four equal sectors coloured red, green, blue and yellow. Write its sample space as a Python list, and say how many outcomes it has. Is "not red" an outcome?

<details><summary>Worked solution: open after your attempt</summary>

`spinner = ["red", "green", "blue", "yellow"]`; `len(spinner)` is 4. "Not red" is not an outcome: it describes three outcomes at once (green, blue, yellow). The list stays complete and has no overlap: every spin lands on exactly one colour.

</details>

Next: [4A.2 Counting two dice with nested loops](#u-two-dice).

<a id="u-two-dice"></a>
## 4A.2 Counting two dice with nested loops

> **Mental model:** Two fair, independent dice are a grid of six rows and six columns. Each cell is one equally likely outcome.

**Plain words.** Now the experiment is rolling two dice: a first die and a second die. Throughout the dice examples, assume both dice are **fair** (each face has the same chance) and their results are **independent** (learning either result does not change the chances for the other). These are two separate assumptions; unit 4A.10 checks independence numerically. One outcome is a pair of numbers: what the first die shows, and what the second die shows. To list every pair, take each value of the first die, and for each one, go through every value of the second die. Counting by listing makes the count trustworthy, because you can see every item.

**Say it aloud.** "An outcome is the ordered pair first comma second. One comma two means the first die shows one and the second die shows two. Two comma one is a different outcome." In Python we say "for first in range one to seven, for second in range one to seven, append the pair".

**How to think.**

1. How many parts does one outcome have? Here, two.
2. Does order matter? Paint the first die red and the second blue. Red 1 with blue 2 is a different physical result from red 2 with blue 1. So order matters.
3. How many choices for the first part? Six. For each of those, how many for the second? Six.
4. So the count is six groups of six: $6\times6=36$ ([1A unit 6](00_math_foundations_1a_arithmetic.md#multiplication) on equal groups).

**Worked by hand.** Start with first = 1. The pairs are (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6): six pairs. Then first = 2 gives (2, 1) to (2, 6): six more. Continue to first = 6. You have six rows of six, so 36 pairs. The last pair you write is (6, 6).

**Python, line by line.** Unit `two-dice`:

```python
outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
print("first six:", outcomes[:6])
print("last one:", outcomes[-1])
print("number of outcomes:", len(outcomes))
```

- Line 1 makes an empty list named `outcomes`. We will fill it.
- Line 2 starts a **for loop**. `range(1, 7)` produces the whole numbers from 1 up to, but not including, 7: that is 1, 2, 3, 4, 5, 6. The loop sets `first` to each of these in turn and runs the indented lines below it each time. The colon at the end of the line starts the indented block.
- Line 3 is a loop inside the first loop: a **nested loop**. For each value of `first`, it sets `second` to 1, 2, ..., 6 in turn.
- Line 4 runs once for every combination. `(first, second)` is a **tuple**: a fixed pair of values in round brackets. `outcomes.append(...)` adds it to the end of the list. The indentation (four spaces per level) tells Python which lines belong to which loop.
- Line 5 prints `outcomes[:6]`, a **slice**: the items from the start up to, but not including, position 6. Python counts positions from 0, so these are the first six items.
- Line 6 prints `outcomes[-1]`. A negative position counts from the end; `-1` is the last item.
- Line 7 prints the count.

**Predict first.** Which six pairs come first? What is the last pair? What is the count? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit two-dice
```

```text
first six: [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6)]
last one: (6, 6)
number of outcomes: 36
```

The inner loop finishes all six values of `second` before the outer loop moves `first` from 1 to 2. That is why the first six pairs all start with 1.

**Common mistake.** Treating (1, 2) and (2, 1) as the same outcome and counting 21 "unordered" results instead of 36. Those 21 results are not equally likely: "a 1 and a 2" can happen two ways, but "two 1s" only one way. Unit 4A.4 needs equally likely outcomes, so keep the order. Catch it by painting the dice different colours in your head.

**Check yourself.** Three coins are tossed. Using nested loops in your head, how many outcomes are there, and what are the first three in the order the loops produce them (with `["H", "T"]` as the list for each coin)?

<details><summary>Worked solution: open after your attempt</summary>

Each coin has 2 outcomes, so there are $2\times2\times2=8$ ordered triples. Three nested loops over `["H", "T"]` produce ("H", "H", "H"), then ("H", "H", "T"), then ("H", "T", "H"). The innermost loop changes fastest.

</details>

Next: [4A.3 An event is a collection of outcomes](#u-events).

<a id="u-events"></a>
## 4A.3 An event is a collection of outcomes

> **Mental model:** An event is a yes-or-no test applied to every outcome; the event is the pile of outcomes that pass.

**Plain words.** An **event** is a collection of outcomes that you pick out by a description. "The sum of the two dice is 7" is an event. It collects every pair whose numbers add to 7. We say the event **happens** when the outcome that actually occurs is in the collection. A single outcome can be an event too, and so can the empty collection (an event that never happens) and the whole sample space (an event that always happens).

**Say it aloud.** "Let A be the event 'the sum is 7'. A is the set of pairs one-six, two-five, three-four, four-three, five-two, six-one. A happens if the roll is one of these." In symbols, $A=\{(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)\}$, read "A is the set containing one-six, two-five, ...". Mathematicians call a collection taken from the sample space a **subset**.

**How to think.**

1. What is the sample space? (Here, the 36 pairs from 4A.2.)
2. What is the description? Turn it into a yes-or-no test on one outcome: "does first plus second equal 7?"
3. Go through every outcome and keep the ones that pass the test.
4. Count what you kept.

**Worked by hand.** Go through first = 1 to 6. For first = 1, the second die must be 6, because $1+6=7$. For first = 2, it must be 5. Continue: (3, 4), (4, 3), (5, 2), (6, 1). Each value of the first die has exactly one partner, so the event has 6 outcomes.

**Python, line by line.** Unit `events`:

```python
outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
sum_is_7 = []
for first, second in outcomes:
    if first + second == 7:
        sum_is_7.append((first, second))
print("event 'sum is 7':", sum_is_7)
print("outcomes in the event:", len(sum_is_7))
```

- Lines 1 to 4 rebuild the 36 outcomes, exactly as in 4A.2. Each program in this lesson stands alone, so it builds what it needs.
- Line 5 makes an empty list for the event.
- Line 6 loops over the outcomes. Each item is a pair, and `for first, second in outcomes` **unpacks** the pair: it puts the pair's first number in `first` and its second number in `second`.
- Line 7 is an **if statement**. `==` asks "are these equal?" and gives `True` or `False`. One `=` stores a value; two `==` compare values. The indented line below runs only when the answer is `True`.
- Line 8 keeps the pair.
- Lines 9 and 10 print the event and its size.

**Predict first.** Write the six pairs in the order the loop finds them. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit events
```

```text
event 'sum is 7': [(1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)]
outcomes in the event: 6
```

**Common mistake.** Confusing an event with a single outcome, for example saying "7 is an outcome of two dice". The outcomes are pairs; 7 is a property that six of them share. Catch it by asking "what does one entry of my sample space look like?" and checking that the event holds entries of that same kind.

**Check yourself.** List the event "both dice show the same number" and count it. Then change line 7 of the program so it finds this event.

<details><summary>Worked solution: open after your attempt</summary>

The event is {(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)}, with 6 outcomes. Line 7 becomes `if first == second:`.

</details>

Next: [4A.4 Probability as favourable over total](#u-probability).

<a id="u-probability"></a>
## 4A.4 Probability as favourable over total

> **Mental model:** With equally likely outcomes, probability is a share of a count: the event's pile over the whole list.

**Plain words.** A **probability** is a number that says how much of the certainty belongs to an event. When every outcome in the sample space is **equally likely**, the probability of an event is the number of outcomes in the event divided by the number of outcomes in the sample space. The outcomes in the event are called **favourable**; the word means "the ones we are counting", not "the good ones".

**Say it aloud.** $P(A)=\dfrac{\text{number of outcomes in }A}{\text{number of outcomes in }\Omega}$ is read "P of A equals the number of outcomes in A divided by the number of outcomes in omega". $P(A)$ is read "the probability of A" or "P of A". For our event: "P of sum is seven equals six over thirty-six, which is one sixth".

**How to think.**

1. Are the outcomes equally likely? For fair, independent dice and ordered pairs, yes: each pair has probability $\tfrac16\times\tfrac16=\tfrac1{36}$. If not, this formula does not apply (unit 4A.12 handles unequal outcomes).
2. Count the total: the size of the sample space.
3. Count the favourable outcomes: the size of the event.
4. Divide, and keep the result as an exact fraction. Simplify it ([1A unit 13](00_math_foundations_1a_arithmetic.md#equivalent)).

**Worked by hand.** Favourable: 6 pairs (from 4A.3). Total: 36 pairs (from 4A.2). $P(\text{sum is }7)=6/36$. Divide top and bottom by 6: $6/36=1/6$. As a decimal, $1/6=0.1666\ldots$, with the 6 repeating forever.

**Python, line by line.** Unit `probability`:

```python
from fractions import Fraction
outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
favourable = 0
for first, second in outcomes:
    if first + second == 7:
        favourable = favourable + 1
p = Fraction(favourable, len(outcomes))
print("favourable:", favourable, "total:", len(outcomes))
print("P(sum is 7) =", p)
print("as a decimal:", float(p))
```

- Line 1 brings in `Fraction` from Python's `fractions` module. A **module** is a file of ready-made tools; `from ... import ...` makes one tool available by name.
- Lines 2 to 5 build the 36 outcomes.
- Line 6 starts a counter at zero. This time we count instead of keeping a list.
- Lines 7 to 9 add one to the counter for each pair whose sum is 7. `favourable = favourable + 1` means "compute the old value plus one, then store it back under the same name".
- Line 10 makes the exact fraction favourable over total. `Fraction` simplifies automatically ([`fractions`](https://docs.python.org/3.13/library/fractions.html) [from docs]).
- Line 13 converts the fraction to a stored decimal number with `float`.

**Predict first.** What will `Fraction(6, 36)` print? How many digits will the decimal show? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit probability
```

```text
favourable: 6 total: 36
P(sum is 7) = 1/6
as a decimal: 0.16666666666666666
```

The exact value is 1/6. The decimal stops after 17 digits and ends in 6 rather than 7, because the computer stores a nearby value it can represent, not the endless decimal.

**Common mistake.** Using the possible *sums* as the sample space. The sums 2, 3, ..., 12 are 11 values, so you might say $P(\text{sum is }7)=1/11$. That is wrong, because the sums are not equally likely: a sum of 2 needs (1, 1), one way, while a sum of 7 has six ways. The formula needs equally likely outcomes. Catch it by asking "can I name a physical reason each entry is as likely as any other?" For ordered pairs of fair, independent dice you can; for sums you cannot.

**Check yourself.** Find $P(\text{sum is }10)$ for two fair dice, by hand and as a `Fraction`.

<details><summary>Worked solution: open after your attempt</summary>

The favourable pairs are (4, 6), (5, 5) and (6, 4): three of them. $P=3/36=1/12$. In Python, `Fraction(3, 36)` prints `1/12`.

</details>

Next: [4A.5 Two rules every probability obeys](#u-rules).

<a id="u-rules"></a>
## 4A.5 Two rules every probability obeys

> **Mental model:** Certainty is one unit, shared out among the outcomes with nothing lost and nothing added.

**Plain words.** Two rules hold for every probability. First, a probability lies between 0 and 1, including both ends. 0 means the event never happens; 1 means it always happens. Second, if you add the probabilities of all the outcomes in the sample space, you get exactly 1. The certainty that something happens is shared out among the outcomes, with nothing missing and nothing extra. When you compute probabilities, check both rules. A failure means a counting mistake.

**Say it aloud.** $0\le P(A)\le1$ is read "zero is less than or equal to P of A, which is less than or equal to one". The sum rule is written $\sum_{\omega\in\Omega}P(\omega)=1$. The symbol $\sum$ is the Greek capital sigma and means "add up". Read the whole line as "the sum, over every outcome omega in the sample space, of P of omega, equals one". The symbol $\in$ means "is a member of".

**How to think.**

1. Is every computed probability at least 0 and at most 1? A favourable count can never exceed the total count, so a fraction above 1 means you counted wrongly.
2. Do the probabilities of all outcomes add to exactly 1? Use exact fractions so the check is exact.
3. If either check fails, look for an outcome counted twice or left out.

**Worked by hand.** A fair die has 6 equally likely outcomes, so each has probability $1/6$. Each value $1/6$ lies between 0 and 1. The sum is $1/6+1/6+1/6+1/6+1/6+1/6=6/6=1$.

**Python, line by line.** Unit `rules`:

```python
from fractions import Fraction
die = [1, 2, 3, 4, 5, 6]
total = Fraction(0)
for face in die:
    p = Fraction(1, len(die))
    print(f"P({face}) = {p}   between 0 and 1: {0 <= p <= 1}")
    total = total + p
print("sum of all six probabilities:", total)
```

- Line 3 starts a running total at the exact fraction zero.
- Line 4 loops over the six faces.
- Line 5 gives each face the probability 1 over 6.
- Line 6 prints an **f-string**. The `f` before the opening quote tells Python to replace each part in curly braces with its value. `{face}` becomes the face number, `{p}` becomes the fraction, and `{0 <= p <= 1}` becomes `True` or `False`. Python reads `0 <= p <= 1` as "0 is at most p, and p is at most 1".
- Line 7 adds this face's probability to the total.
- Line 8 prints the final total.

**Predict first.** What will the last line print, `1`, `1/1` or `6/6`? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit rules
```

```text
P(1) = 1/6   between 0 and 1: True
P(2) = 1/6   between 0 and 1: True
P(3) = 1/6   between 0 and 1: True
P(4) = 1/6   between 0 and 1: True
P(5) = 1/6   between 0 and 1: True
P(6) = 1/6   between 0 and 1: True
sum of all six probabilities: 1
```

`Fraction` simplifies $6/6$ to the whole number 1 and prints it as `1`.

**Common mistake.** Checking the sum rule over events that overlap. The events "even" ($1/2$) and "greater than 3" ($1/2$) and "1" ($1/6$) add to more than 1, but that is not a failure of the rule: the rule is about the outcomes, each listed once. Catch it by checking that the items you add do not share any outcome and together cover the sample space.

**Check yourself.** Someone describes a loaded die with probabilities 1/6, 1/6, 1/6, 1/6, 1/6 for faces 1 to 5 and 1/3 for face 6. Is this a valid set of probabilities?

<details><summary>Worked solution: open after your attempt</summary>

Every value lies between 0 and 1, so the first rule passes. The sum is $5/6+1/3=5/6+2/6=7/6$, which is more than 1, so the second rule fails. The description is not a valid probability model. If face 6 really has probability $1/3$, the other five faces must share the remaining $2/3$, for example $2/15$ each.

</details>

Next: [4A.6 "Not", "and", "or", and the double-counting mistake](#u-not-or-and).

<a id="u-not-or-and"></a>
## 4A.6 "Not", "and", "or", and the double-counting mistake

> **Mental model:** "Or" puts two piles together. Any outcome in both piles must be counted once, not twice.

**Plain words.** Three words build new events from old ones. "Not A" collects every outcome that is not in A. "A and B" collects the outcomes that are in both A and B. "A or B" collects the outcomes that are in A, or in B, or in both; in probability, "or" always includes "both". Each new event is still a collection of outcomes, so you can count it.

**Say it aloud.** Take two dice. Let A be "the first die shows 6" and B be "the second die shows 6". The symbols are: $A^c$ (read "A complement" or "not A"), $A\cap B$ (read "A and B"; the symbol is called "intersection"), and $A\cup B$ (read "A or B"; the symbol is called "union"). The two rules to say aloud are: "P of not A equals one minus P of A", and "P of A or B equals P of A plus P of B minus P of A and B".

**How to think.**

1. For "not": count the outcomes outside A, or use $1-P(A)$, because A and not-A together cover the sample space without overlap.
2. For "and": count outcomes that pass both tests.
3. For "or": count outcomes that pass at least one test. If you add the two counts instead, ask "did I count any outcome twice?" The outcomes in both events were counted once in A and once in B.
4. So subtract the overlap once: $P(A\cup B)=P(A)+P(B)-P(A\cap B)$.

**Worked by hand.** A holds the 6 pairs (6, 1) to (6, 6), so $P(A)=6/36=1/6$. B holds (1, 6) to (6, 6), so $P(B)=1/6$. Not A holds the other $36-6=30$ pairs: $30/36=5/6=1-1/6$. A and B holds only (6, 6): $1/36$. A or B: list A's 6 pairs, then B's pairs that are not already listed: (1, 6), (2, 6), (3, 6), (4, 6), (5, 6). That gives $6+5=11$ pairs, so $11/36$. Adding the counts gives $6+6=12$, which counts (6, 6) twice. The rule repairs it: $6/36+6/36-1/36=11/36$.

**Python, line by line.** Unit `not-or-and`:

```python
from fractions import Fraction
outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
a = 0
b = 0
both = 0
either = 0
for first, second in outcomes:
    if first == 6:
        a = a + 1
    if second == 6:
        b = b + 1
    if first == 6 and second == 6:
        both = both + 1
    if first == 6 or second == 6:
        either = either + 1
n = len(outcomes)
print("P(A) =", Fraction(a, n), "  P(B) =", Fraction(b, n))
print("P(not A) =", 1 - Fraction(a, n))
print("P(A and B) =", Fraction(both, n))
print("P(A or B), counted:", Fraction(either, n))
print("wrong: P(A) + P(B) =", Fraction(a + b, n))
print("right: P(A) + P(B) - P(A and B) =", Fraction(a + b - both, n))
```

- Lines 6 to 9 start four counters at zero, one per event.
- Lines 11 to 18 test each pair four times. Python's `and` is `True` only when both sides are `True`. Python's `or` is `True` when at least one side is `True`, including both. So Python's words match the probability meanings exactly.
- Line 19 stores the total count, 36, in `n`.
- Line 21 uses the "not" rule: one minus P(A).
- The last two lines compare the double-counted sum with the corrected one.

**Predict first.** Write all six printed values as fractions in lowest terms. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit not-or-and
```

```text
P(A) = 1/6   P(B) = 1/6
P(not A) = 5/6
P(A and B) = 1/36
P(A or B), counted: 11/36
wrong: P(A) + P(B) = 1/3
right: P(A) + P(B) - P(A and B) = 11/36
```

The wrong line prints `1/3` because $12/36$ simplifies to $1/3$.

**Common mistake.** Adding $P(A)+P(B)$ for "A or B" when the events overlap. This is the double-counting mistake. Simple addition is correct only when A and B share no outcome; such events are called **disjoint**. Catch it by asking "can both happen at once?" If yes, subtract the overlap.

**Check yourself.** Let C be "the sum is 7" and D be "the first die shows 1". Find $P(C\cup D)$ by the rule, and check it by counting.

<details><summary>Worked solution: open after your attempt</summary>

$P(C)=6/36$ and $P(D)=6/36$. The overlap is the pair (1, 6), so $P(C\cap D)=1/36$. The rule gives $6/36+6/36-1/36=11/36$. Counting: D's six pairs (1, 1) to (1, 6), plus C's pairs not already listed, (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), make 11 pairs.

</details>

Next: [4A.7 Simulation: relative frequency approaches probability](#u-simulation).

<a id="u-simulation"></a>
## 4A.7 Simulation: relative frequency approaches probability

> **Mental model:** A probability is a property of the model; a relative frequency is a measurement that wobbles around it.

**Plain words.** A **simulation** lets the computer perform an experiment many times, using numbers that behave like chance. After each batch you count how often the event happened. The count of times it happened is the number of **hits**; hits divided by the number of **trials** (repetitions) is the **relative frequency**. A probability is a fixed number from the model. A relative frequency is a measurement from a finite run. As the number of trials grows, the relative frequency tends to settle near the probability. It may equal the probability at some trial counts, but it need not stay equal or move closer at every step.

**Say it aloud.** "In ten thousand simulated rolls, the sum was seven in one thousand seven hundred twenty-five of them. The relative frequency is one thousand seven hundred twenty-five over ten thousand, which is zero point one seven two five. The probability is one sixth, about zero point one six six seven." In Python: "random dot randint one comma six gives a whole number from one to six, each equally likely."

**How to think.**

1. Which experiment and which event am I simulating?
2. How do I make one trial? Here: two calls to `random.randint(1, 6)`.
3. How many trials? More trials give a steadier frequency but take longer.
4. After the run, compare the frequency with the exact probability, and ask how large a difference is normal for this many trials. The 🔬 Do block measures that.

**Worked by hand.** You cannot roll 100 000 times by hand, but you can do the arithmetic of one row. Suppose 10 trials give 4 hits. The relative frequency is $4/10=0.4$. That is far from $1/6\approx0.1667$, and that is normal: with 10 trials, one extra hit moves the frequency by $1/10$. With 100 000 trials, one extra hit moves it by only $1/100\,000$.

**Python, line by line.** Unit `simulation`:

```python
import random
random.seed(0)
for trials in [10, 100, 1000, 10000, 100000]:
    hits = 0
    for _ in range(trials):
        first = random.randint(1, 6)
        second = random.randint(1, 6)
        if first + second == 7:
            hits = hits + 1
    print(f"{trials:>6} trials: {hits:>5} hits, relative frequency {hits / trials:.4f}")
print(f"exact probability 1/6 ≈ {1 / 6:.4f}")
```

- Line 1 imports Python's `random` module, its tools for chance.
- Line 2 fixes the **seed** to 0. Unit 4A.8 explains seeds; for now, it makes this program print the same numbers every time.
- Line 3 loops over five run sizes.
- Line 4 resets the hit counter for each run size.
- Line 5 repeats the inner block `trials` times. The name `_` is a convention for "a loop variable I do not use".
- Lines 6 and 7 roll two simulated dice. `random.randint(1, 6)` returns 1, 2, 3, 4, 5 or 6, including both ends, each equally likely ([`random.randint`](https://docs.python.org/3.13/library/random.html#random.randint) [from docs]).
- Lines 8 and 9 count a hit when the sum is 7.
- Line 10 prints one row. Inside the braces, `:>6` means "right-align in a space 6 characters wide", which lines the numbers up in a column. `:.4f` means "show 4 digits after the decimal point".
- Line 11 prints the exact probability to the same 4 digits.

The five run sizes share one stream of random numbers: the 100-trial run continues where the 10-trial run stopped. That is fine here; the Do block instead restarts the stream from the seed for each size.

**Predict first.** Which row do you expect to be closest to 0.1667? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit simulation
```

```text
    10 trials:     4 hits, relative frequency 0.4000
   100 trials:    19 hits, relative frequency 0.1900
  1000 trials:   163 hits, relative frequency 0.1630
 10000 trials:  1725 hits, relative frequency 0.1725
100000 trials: 17031 hits, relative frequency 0.1703
exact probability 1/6 ≈ 0.1667
```

Read the table aloud row by row. The 10-trial frequency is off by more than 0.2. By 1 000 trials the error is below 0.01: $\lvert0.1630-0.1667\rvert\approx0.0037$. The 10 000-trial row is further away (error about 0.0058) than the 1 000-trial row. The 100 000-trial row (error about 0.0036, on the high side) is barely closer than the 1 000-trial row. Closer is a tendency over many runs, not a promise for every row of one run. The figure shows three seeds: each running frequency wanders early and then stays near 1/6. Its horizontal axis uses a logarithmic scale: equal distances represent equal multiplication factors. The distance from 10 to 100 rolls equals the distance from 100 to 1 000 rolls; each step multiplies the count by ten.

![Running relative frequency of a sum of 7 for three seeds, settling near the dashed line at 1/6 as the number of rolls grows from 10 to 100 000 on a log scale](figures/math4a_frequency.png)

**Common mistake.** Treating a simulated frequency as the exact probability, for example reporting "P(sum is 7) = 0.1703". The simulation estimates; the count of 4A.4 gives the exact value $1/6$. Catch it by always printing the exact value beside the estimate when you know it, and by running more than one seed when you do not.

**Check yourself.** A run of 1 000 trials gives 163 hits. What is the relative frequency, and what is its distance from $1/6$, to four decimal places?

<details><summary>Worked solution: open after your attempt</summary>

$163/1000=0.163$. The distance is $1/6-0.163=11/3000\approx0.0037$ (rounded to four decimal places). The frequency is below the probability, so the signed difference is negative, but the distance is positive.

</details>

Next: [4A.8 What a seed is, and why this program fixes it](#u-seed).

<a id="u-seed"></a>
## 4A.8 What a seed is, and why this program fixes it

> **Mental model:** A seed is the starting page of a long, fixed book of numbers. Same page, same numbers.

**Plain words.** A computer does not roll dice. It runs a fixed rule, a **pseudo-random number generator**, that produces a long sequence of numbers. The sequence passes many statistical tests for randomness, but it is completely determined by its starting value. That starting value is the **seed**. The same seed always gives the same sequence. A different seed gives a different sequence. This program fixes every seed so that the output you see when you run a unit matches the output pasted in this lesson, and so that the tests can check it.

**Say it aloud.** "random dot seed forty-two sets the generator's starting point to forty-two. After that, the next eight rolls are always six, one, one, six, three, two, two, two." And the research sentence: "I fixed the seed so the run is reproducible; I ran several seeds so I can see how much the result varies."

**How to think.**

1. Do I want the same numbers every time (to debug, to check, to publish a transcript)? Then fix the seed.
2. Do I want to know how much a result depends on luck? Then repeat with several different seeds and report the spread.
3. Never choose a seed because it gives the answer you like. That hides the variation.

**Worked by hand.** There is nothing to compute by hand; the point is a prediction. Before running the program below, decide: will the two seed-42 lines be equal? Will the seed-7 line equal them?

**Python, line by line.** Unit `seed`:

```python
import random
for seed in [42, 42, 7]:
    random.seed(seed)
    rolls = []
    for _ in range(8):
        rolls.append(random.randint(1, 6))
    print("seed", seed, "->", rolls)
```

- Line 2 loops over three seeds: 42, then 42 again, then 7.
- Line 3 restarts the generator from that seed.
- Lines 4 to 6 collect eight simulated die rolls in a list.
- Line 7 prints the seed and its rolls.

**Predict first.** Which lines will be identical? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit seed
```

```text
seed 42 -> [6, 1, 1, 6, 3, 2, 2, 2]
seed 42 -> [6, 1, 1, 6, 3, 2, 2, 2]
seed 7 -> [3, 2, 4, 6, 1, 1, 5, 1]
```

The two seed-42 lines are identical because the generator restarted from the same point. These exact numbers come from Python's built-in generator (checked on Python 3.13); another programming language, or another library such as NumPy, gives different numbers for the same seed. Python's generator is the Mersenne Twister ([`random`](https://docs.python.org/3.13/library/random.html) [from docs]). NumPy's default generator is PCG64 ([NumPy `Generator`](https://numpy.org/doc/stable/reference/random/generator.html) [from docs]).

**Common mistake.** Seeding inside the trial loop, for example calling `random.seed(0)` before every roll. Every roll then restarts the sequence and returns the same value, so a "simulation" of 1 000 rolls is one roll repeated 1 000 times. Catch it by printing the first few simulated values and checking they vary.

**Check yourself.** You run the 4A.7 program twice with `random.seed(0)` and get identical tables. Then you change only the seed to 1. Which numbers in the table will change, and which will not?

<details><summary>Worked solution: open after your attempt</summary>

The hits and relative frequencies will change, because the stream of simulated rolls is different. The trial counts (10 to 100 000) and the exact line (0.1667) will not change, because they do not depend on the random numbers. The frequencies for seed 1 will still settle near 1/6 as the trials grow.

</details>

Next: [4A.9 Conditional probability from a count table](#u-conditional).

<a id="u-conditional"></a>
## 4A.9 Conditional probability from a count table

> **Mental model:** Conditioning throws away every outcome outside the condition and recounts inside what remains.

**Plain words.** Sometimes you learn something before you ask a probability question. A **conditional probability** answers "how likely is A, now that I know B happened?" Knowing B shrinks the world: only the outcomes in B are still possible. When elementary outcomes are equally likely and B is nonempty, count inside B only: divide the count in both A and B by the count in B. In general, add probabilities instead of counting outcomes: $P(A\mid B)=P(A\cap B)/P(B)$, provided $P(B)>0$. This rule is undefined when the condition has probability zero.

**Say it aloud.** $P(A\mid B)$ is read "P of A given B". The vertical bar means "given". For equally likely outcomes with a nonempty B, the count rule is $P(A\mid B)=\dfrac{\text{count}(A\text{ and }B)}{\text{count}(B)}$, read "P of A given B equals the count of A and B divided by the count of B". The general rule reads "P of A given B equals P of A and B divided by P of B". Always say which group is the new whole: "among the students who studied, ...".

**How to think.**

1. What do I know? That is the condition, B. It comes after the bar.
2. Restrict to B. Find B's row or column in the table. Its positive total is the new denominator; if it is zero, stop.
3. Inside B, count the outcomes where A also holds. That is the numerator.
4. Divide. Then say the answer aloud starting with "among ...".

**Worked by hand.** A class of 100 students took a test. Choose one student uniformly, so each student has the same chance of being chosen. Some studied and some skipped studying. Here is the two-way count table:

| | passed | failed | row total |
|---|---:|---:|---:|
| studied | 40 | 10 | 50 |
| skipped | 20 | 30 | 50 |
| column total | 60 | 40 | 100 |

Read it aloud row by row. "Row one: of the 50 students who studied, 40 passed and 10 failed. Row two: of the 50 who skipped, 20 passed and 30 failed. Bottom row: 60 passed and 40 failed, 100 students in all."

Now the questions. Without any condition, $P(\text{passed})=60/100=3/5$. Given that a student studied, restrict to row one: $P(\text{passed}\mid\text{studied})=40/50=4/5$. Given that a student skipped, restrict to row two: $P(\text{passed}\mid\text{skipped})=20/50=2/5$. Reverse the question. Given that a student passed, restrict to the "passed" column: $P(\text{studied}\mid\text{passed})=40/60=2/3$.

**Python, line by line.** Unit `conditional`:

```python
from fractions import Fraction
studied_passed, studied_failed = 40, 10
skipped_passed, skipped_failed = 20, 30
studied = studied_passed + studied_failed
passed = studied_passed + skipped_passed
everyone = studied + skipped_passed + skipped_failed
print("P(passed) =", Fraction(passed, everyone))
print("P(passed | studied) =", Fraction(studied_passed, studied))
print("P(passed | skipped) =", Fraction(skipped_passed, skipped_passed + skipped_failed))
print("P(studied | passed) =", Fraction(studied_passed, passed))
```

- Lines 2 and 3 store the four cells of the table. `a, b = 40, 10` stores two values at once: 40 in `a`, 10 in `b`.
- Line 4 is the row total for "studied". Line 5 is the column total for "passed". Line 6 is everyone.
- Each print divides a cell by the total of the group we restricted to.

**Predict first.** Write all four fractions in lowest terms. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit conditional
```

```text
P(passed) = 3/5
P(passed | studied) = 4/5
P(passed | skipped) = 2/5
P(studied | passed) = 2/3
```

**Common mistake.** Confusing $P(A\mid B)$ with $P(B\mid A)$. Here $P(\text{passed}\mid\text{studied})=4/5$ but $P(\text{studied}\mid\text{passed})=2/3$. They share the same numerator, 40, but divide by different groups: 50 students who studied versus 60 who passed. Catch it by saying the "among ..." sentence aloud: "among those who studied" and "among those who passed" are different groups. Unit 4A.11 shows how large the difference can get.

**Check yourself.** Using the same table, find $P(\text{failed}\mid\text{skipped})$ and $P(\text{skipped}\mid\text{failed})$, and say each aloud as an "among" sentence.

<details><summary>Worked solution: open after your attempt</summary>

"Among the 50 who skipped, 30 failed": $30/50=3/5$. "Among the 40 who failed, 30 skipped": $30/40=3/4$. Same numerator, different denominators, different answers.

</details>

Next: [4A.10 Independence: knowing one does not change the other](#u-independence).

<a id="u-independence"></a>
## 4A.10 Independence: knowing one does not change the other

> **Mental model:** Independent means the extra information leaves the share unchanged.

**Plain words.** Two events are **independent** when knowing that one happened does not change the probability of the other. Our model assigns equal probability to all ordered pairs of dice results. In this model, "first die shows 6" tells you nothing about "second die shows 6". Fairness of each die alone would not establish this: two fair results could always match if both reported the same roll. Studying and passing in 4A.9 are not independent: learning that a student studied raised the chance of passing from 3/5 to 4/5.

**Say it aloud.** "For P of A greater than zero, A and B are independent when P of B given A equals P of B." In symbols, $P(B\mid A)=P(B)$. The equivalent product rule is $P(A\cap B)=P(A)\,P(B)$, read "P of A and B equals P of A times P of B". The product rule also defines independence when $P(A)=0$, where the conditional expression is undefined.

**How to think.**

1. Compute $P(B)$ in the whole sample space.
2. Restrict to A and compute $P(B\mid A)$.
3. Equal? Independent. Different? Dependent, and the direction of the change tells you how A informs B.
4. Do not decide independence from the story alone when you have the counts. Check the numbers.

**Worked by hand.** In the 36 pairs, "second is 6" holds for 6 pairs, so $P(B)=6/36=1/6$. Restrict to "first is 6": six pairs, (6, 1) to (6, 6). Of these, only (6, 6) has second = 6, so $P(B\mid A)=1/6$. Equal, so independent. The product form agrees: $P(A\cap B)=1/36=(1/6)(1/6)$. For the students, $P(\text{passed})=3/5$ but $P(\text{passed}\mid\text{studied})=4/5$, so those events are dependent.

**Python, line by line.** Unit `independence`:

```python
from fractions import Fraction
outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
first_is_6 = 0
both_6 = 0
second_is_6 = 0
for first, second in outcomes:
    if second == 6:
        second_is_6 = second_is_6 + 1
    if first == 6:
        first_is_6 = first_is_6 + 1
        if second == 6:
            both_6 = both_6 + 1
print("P(second is 6) =", Fraction(second_is_6, len(outcomes)))
print("P(second is 6 | first is 6) =", Fraction(both_6, first_is_6))
```

- Lines 10 and 11 count "second is 6" over all 36 pairs.
- Lines 12 to 15 restrict to "first is 6": the inner `if` runs only inside that group, so `both_6` counts "second is 6" among the pairs where the first die is 6.
- The last line divides by the size of the restricted group, `first_is_6`, not by 36.

**Predict first.** Will the two printed values be equal? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit independence
```

```text
P(second is 6) = 1/6
P(second is 6 | first is 6) = 1/6
```

**Common mistake.** Confusing independent with disjoint. "First is 6" and "first is 1" are disjoint: they cannot both happen. They are strongly dependent: if the first die shows 6, the probability that it shows 1 drops from 1/6 to 0. Catch it by computing $P(B\mid A)$; for disjoint events with positive probability it is always 0, never $P(B)$.

**Check yourself.** For two dice, let E be "first is even" and F be "the sum is 7". Are E and F independent? Compute $P(F)$ and $P(F\mid E)$.

<details><summary>Worked solution: open after your attempt</summary>

$P(F)=6/36=1/6$. Restrict to "first is even": 18 pairs (first = 2, 4 or 6, each with six partners). Among them, the sum is 7 for (2, 5), (4, 3) and (6, 1): 3 pairs. $P(F\mid E)=3/18=1/6$. Equal, so E and F are independent, even though both involve the first die.

</details>

Next: [4A.11 Bayes' rule by counting 10 000 people](#u-bayes).

<a id="u-bayes"></a>
## 4A.11 Bayes' rule by counting 10 000 people

> **Mental model:** Count a whole crowd through the test, then look only at the positives. The large healthy group supplies most of them.

**Plain words.** **Bayes' rule** turns a conditional probability around: from "how often does the test catch the condition?" to "how likely is the condition, given a positive test?" The safest way to do it is to imagine a concrete crowd of people and count them through the test. A formula comes afterwards, as a shorthand for the same counting.

This is a stipulated example, not a claim about any real test. One person in 100 has a rare condition. The test is positive for 90 of every 100 people who have the condition. It is also positive for 5 of every 100 people who do not; those are **false positives**. A person tests positive. How likely is it that they have the condition?

**Say it aloud.** "The test is positive for ninety percent of people who have the condition: P of positive given condition is nine tenths. We want the reverse: P of condition given positive." Bayes' rule is

$$P(C\mid +)=\frac{P(+\mid C)\,P(C)}{P(+)},$$

read "P of C given positive equals P of positive given C, times P of C, divided by P of positive". $P(C)$, the probability before the test, is called the **prior**.

**How to think.**

1. Pick a crowd size that makes every count a whole number. 10 000 people works here.
2. Split the crowd by the condition: how many have it, how many are healthy?
3. Push each group through the test: how many test positive in each group?
4. Restrict to the positive tests. That group is the new whole. Count how many of them have the condition.
5. Divide. Then compare with the number you started from, $P(+\mid C)$.

**Worked by hand.** Of 10 000 people, $1/100$ have the condition: 100 people. The other 9 900 are healthy. Of the 100 with the condition, $90/100$ test positive: 90 true positives. Of the 9 900 healthy people, $5/100$ test positive: $9900\times5/100=495$ false positives. Total positive tests: $90+495=585$. Among those 585, 90 have the condition: $P(C\mid +)=90/585$. Divide top and bottom by 45: $90/585=2/13\approx0.1538$. A positive test raises the chance from 1 in 100 to about 15 in 100. It is still much more likely that this person is healthy, because the healthy group is so large that its 5 % false positives outnumber the true positives.

The count table makes the formula visible. Divide every count by 10 000. The numerator 90/10 000 is $P(+\mid C)P(C)=(9/10)(1/100)$. The denominator 585/10 000 is $P(+)$, which adds both ways of testing positive: $(9/10)(1/100)+(5/100)(99/100)$.

**Python, line by line.** Unit `bayes`:

```python
from fractions import Fraction
people = 10000
have = people * 1 // 100
healthy = people - have
true_positive = have * 90 // 100
false_positive = healthy * 5 // 100
positive = true_positive + false_positive
print("have the condition:", have, "  healthy:", healthy)
print("positive tests:", true_positive, "+", false_positive, "=", positive)
p = Fraction(true_positive, positive)
print("P(condition | positive) =", p, "≈", round(float(p), 4))
print("P(positive | condition) =", Fraction(true_positive, have))
prior = Fraction(1, 100)
hit = Fraction(90, 100)
false_alarm = Fraction(5, 100)
print("formula gives:", hit * prior / (hit * prior + false_alarm * (1 - prior)))
```

- Line 3 uses `//`, whole-number division ([1A unit 7](00_math_foundations_1a_arithmetic.md#division)). `10000 * 1 // 100` is 100. It is exact here because every count divides evenly.
- Lines 4 to 7 follow the worked steps: healthy, true positives, false positives, all positives.
- Line 11 rounds the decimal to 4 places with `round(..., 4)`.
- Lines 13 to 16 compute the same answer with the formula, using exact fractions. The denominator adds the two ways to test positive.

**Predict first.** Write the counts 100, 9 900, 90, 495 and 585 on paper, then predict both conditional probabilities. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit bayes
```

```text
have the condition: 100   healthy: 9900
positive tests: 90 + 495 = 585
P(condition | positive) = 2/13 ≈ 0.1538
P(positive | condition) = 9/10
formula gives: 2/13
```

Counting and the formula agree exactly. [Math 4 item 4](00_math_foundations_4_probability_statistics_information.md#bayes) uses the same three rates with a crowd of 2 000 and also gets $2/13$; the crowd size cancels.

**Common mistake.** Reading $P(+\mid C)=9/10$ as "a positive test means a 90 % chance of the condition". That swaps the two sides of the bar, as in 4A.9. Here the swap turns about 15 % into 90 %. Catch it by naming the group after the bar in an "among" sentence: "among people with the condition, 90 % test positive" is not "among people who test positive, 90 % have the condition".

**Check yourself.** Keep the same test, but make the condition more common: 1 person in 10 has it. Count through 10 000 people and find $P(C\mid +)$.

<details><summary>Worked solution: open after your attempt</summary>

1 000 have the condition and 9 000 are healthy. True positives: $1000\times90/100=900$. False positives: $9000\times5/100=450$. Positives: $900+450=1350$. $P(C\mid +)=900/1350=2/3$. The same test is far more convincing when the condition is common, because the prior changed.

</details>

Next: [4A.12 A probability distribution is a table that sums to 1](#u-distribution).

<a id="u-distribution"></a>
## 4A.12 A probability distribution is a table that sums to 1

> **Mental model:** A distribution is a complete price list for uncertainty: every value gets a share, and the shares total one.

**Plain words.** A **probability distribution** is a table that gives every possible value a probability, with all probabilities between 0 and 1 and a total of exactly 1. The values need not be equally likely. The sum of two dice is a good first example. The 36 pairs are equally likely, but the sums are not: a sum of 7 can happen six ways, while a sum of 2 can happen only one way.

**Say it aloud.** "The distribution of the sum: two has probability one thirty-sixth, three has one eighteenth, ..., seven has one sixth, ..., twelve has one thirty-sixth. The table sums to one." When you read a row, say both parts: the value and its probability.

**How to think.**

1. What are the possible values? Here, the sums 2 to 12.
2. For each value, how many equally likely outcomes produce it? Divide by the total.
3. Check the two rules from 4A.5: each entry between 0 and 1, and a total of 1.

**Worked by hand.** Count the pairs for each sum. Sum 2: (1, 1), one way. Sum 3: (1, 2), (2, 1), two ways. The counts rise by one up to sum 7 (six ways) and then fall by one down to sum 12 (one way). The counts are 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1. Their total is 36, so the probabilities $1/36, 2/36,\ldots,1/36$ add to $36/36=1$.

**Python, line by line.** Unit `distribution`:

```python
from fractions import Fraction
counts = {}
for first in range(1, 7):
    for second in range(1, 7):
        s = first + second
        counts[s] = counts.get(s, 0) + 1
total = Fraction(0)
for s in sorted(counts):
    p = Fraction(counts[s], 36)
    total = total + p
    print(f"sum {s:>2}: {counts[s]} of 36 outcomes  P = {p}")
print("table total:", total)
```

- Line 2 makes an empty **dictionary**. A dictionary stores pairs of a **key** and a **value**: here, key = a sum, value = how many pairs give that sum. Curly braces with nothing inside make an empty dictionary.
- Line 6 updates the count for sum `s`. `counts.get(s, 0)` looks up the current count for `s`, or gives 0 if `s` is not in the dictionary yet. Adding one and storing it back with `counts[s] = ...` records one more pair.
- Line 8 loops over the keys in increasing order: `sorted` sorts them.
- Line 9 turns each count into an exact probability.
- Line 11 prints each row; `{s:>2}` right-aligns the sum in two characters.

**Predict first.** `Fraction` simplifies. What will it print for $2/36$ and $3/36$? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit distribution
```

```text
sum  2: 1 of 36 outcomes  P = 1/36
sum  3: 2 of 36 outcomes  P = 1/18
sum  4: 3 of 36 outcomes  P = 1/12
sum  5: 4 of 36 outcomes  P = 1/9
sum  6: 5 of 36 outcomes  P = 5/36
sum  7: 6 of 36 outcomes  P = 1/6
sum  8: 5 of 36 outcomes  P = 5/36
sum  9: 4 of 36 outcomes  P = 1/9
sum 10: 3 of 36 outcomes  P = 1/12
sum 11: 2 of 36 outcomes  P = 1/18
sum 12: 1 of 36 outcomes  P = 1/36
table total: 1
```

**Common mistake.** Forgetting a value, so the table sums to less than 1, or listing a value twice, so it sums to more. Catch it by always printing the total, as the last line does. With exact fractions the total must print `1`; with floats, see 4A.28 and 4A.30.

**Check yourself.** From the table, find $P(\text{sum is at least }10)$.

<details><summary>Worked solution: open after your attempt</summary>

"At least 10" means 10, 11 or 12. These values are different rows, so the events share no outcome and their probabilities add: $3/36+2/36+1/36=6/36=1/6$.

</details>

Next: [4A.13 Unequal probabilities and `random.choices`](#u-weighted).

<a id="u-weighted"></a>
## 4A.13 Unequal probabilities and `random.choices`

> **Mental model:** Weights set how often each item comes up; a draw is a weighted spin of a wheel.

**Plain words.** Many experiments do not have equally likely outcomes. A simple weather model might say: sunny with probability 0.6, cloudy 0.3, rain 0.1. You cannot get these probabilities by assigning weather labels to the six faces of one fair-die roll. Repeated rolls with a rule that discards some results and tries again can do it, but Python handles weights directly. Python's `random.choices` draws from a list where each item has its own **weight**. Items with larger weights come up more often, in proportion to their weights.

**Say it aloud.** "random dot choices of weather, with weights point six, point three, point one, k equals ten, draws ten days, each one sunny with probability point six, cloudy point three, rain point one." The draws are made **with replacement**: drawing "sunny" once does not use it up.

**How to think.**

1. List the outcomes and their probabilities. Check they sum to 1.
2. Draw many times with `random.choices`.
3. Count each outcome's frequency and compare it with its weight, as in 4A.7.

**Worked by hand.** In 100 000 simulated days, you expect about $0.6\times100\,000=60\,000$ sunny days, 30 000 cloudy and 10 000 rainy. The exact numbers will differ a little, as the frequencies in 4A.7 did.

**Python, line by line.** Unit `weighted`:

```python
import random
weather = ["sunny", "cloudy", "rain"]
weights = [0.6, 0.3, 0.1]
random.seed(0)
print("ten days:", random.choices(weather, weights=weights, k=10))
days = random.choices(weather, weights=weights, k=100000)
for name, w in zip(weather, weights):
    print(f"{name:>6}: weight {w}  frequency {days.count(name) / len(days):.4f}")
```

- Line 5 draws 10 items. `weights=weights` passes our list of weights; `k=10` sets how many draws. The result is a list.
- Line 6 draws 100 000 more and keeps them in `days`.
- Line 7 uses `zip`, which walks through two lists side by side: first ("sunny", 0.6), then ("cloudy", 0.3), then ("rain", 0.1).
- Line 8 uses `days.count(name)`, which counts how many items of the list equal `name`. Dividing by the length gives the frequency.

**Predict first.** Roughly how many of the ten days will be sunny? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit weighted
```

```text
ten days: ['cloudy', 'cloudy', 'sunny', 'sunny', 'sunny', 'sunny', 'cloudy', 'sunny', 'sunny', 'sunny']
 sunny: weight 0.6  frequency 0.6007
cloudy: weight 0.3  frequency 0.2991
  rain: weight 0.1  frequency 0.1002
```

Seven of the ten days are sunny and none is rainy. That is ordinary luck for 10 draws. Over 100 000 draws each frequency is within 0.001 of its weight.

**Common mistake.** Assuming the weights must already sum to 1. `random.choices` divides each weight by their total, so weights `[6, 3, 1]` give the same probabilities as `[0.6, 0.3, 0.1]` (the documentation calls them relative weights: [`random.choices`](https://docs.python.org/3.13/library/random.html#random.choices) [from docs]). That convenience can hide a broken table: weights that sum to 1.1 run without complaint. Catch it by checking the sum yourself before you call it a probability distribution (4A.28).

**Check yourself.** A bag holds 3 red balls and 1 blue ball. You draw one, note its colour and put it back. Write the `random.choices` call that simulates 20 such draws, and say the probability of blue.

<details><summary>Worked solution: open after your attempt</summary>

`random.choices(["red", "blue"], weights=[3, 1], k=20)`. The probability of blue is $1/(3+1)=1/4$. Putting the ball back is what "with replacement" means, so `choices` is the right tool.

</details>

Next: [4A.14 Expected value is a long-run average](#u-expected-value).

<a id="u-expected-value"></a>
## 4A.14 Expected value is a long-run average

> **Mental model:** The expected value is the balance point of the distribution: the long-run average, not a likely single result.

**Plain words.** The **expected value** of a number that comes from chance is the average you would get over a very long run of repetitions. You compute it by multiplying each possible value by its probability and adding the results. It is a weighted mean ([1A unit 23](00_math_foundations_1a_arithmetic.md#weighted)) where the weights are probabilities. The expected value need not be a value that can actually happen.

**Say it aloud.** $E[X]=\sum_x x\,P(X=x)$ is read "E of X equals the sum, over every value x, of x times P of X equals x". $X$ is the name of the number that comes from chance, here "the face of one die roll". Such a name is called a **random variable**. For one fair die: "E of the roll equals one times one sixth, plus two times one sixth, and so on up to six times one sixth, which is seven halves, three point five".

**How to think.**

1. List the possible values and their probabilities. Check the probabilities sum to 1.
2. Multiply each value by its probability.
3. Add the products.
4. Check by simulation: the average of many simulated values should come out near the expected value.

**Worked by hand.** $E[\text{roll}]=1\cdot\tfrac16+2\cdot\tfrac16+3\cdot\tfrac16+4\cdot\tfrac16+5\cdot\tfrac16+6\cdot\tfrac16=\tfrac{1+2+3+4+5+6}{6}=\tfrac{21}{6}=\tfrac72=3.5$. No die shows 3.5. It is the long-run average, not a likely single roll.

**Python, line by line.** Unit `expected-value`:

```python
from fractions import Fraction
import random
expected = Fraction(0)
for face in range(1, 7):
    expected = expected + face * Fraction(1, 6)
print("formula: E[roll] =", expected, "=", float(expected))
random.seed(0)
for n in [10, 1000, 100000]:
    total = 0
    for _ in range(n):
        total = total + random.randint(1, 6)
    print(f"average of {n:>6} simulated rolls: {total / n:.4f}")
```

- Lines 3 to 5 add value times probability for each face, exactly.
- Lines 7 to 12 simulate. For each run size `n`, they add up `n` simulated rolls and divide by `n` to get the average.

**Predict first.** Which simulated average will be closest to 3.5? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit expected-value
```

```text
formula: E[roll] = 7/2 = 3.5
average of     10 simulated rolls: 3.5000
average of   1000 simulated rolls: 3.4450
average of 100000 simulated rolls: 3.4894
```

The 10-roll average landed exactly on 3.5. That is luck: the ten rolls happened to add to 35. Ten rolls can easily average 2.8 or 4.1. The long runs are the evidence that 3.5 is the long-run average, and even 100 000 rolls give 3.4894, not 3.5000.

**Common mistake.** Averaging the possible values without their probabilities when they are not equally likely. For the weather model with values "rainfall in mm" 0, 0, 10 for sunny, cloudy, rain, the plain average of the three values is $10/3$ mm, but the expected rainfall is $0\times0.6+0\times0.3+10\times0.1=1$ mm. Catch it by asking "did every term get multiplied by its probability?"

**Check yourself.** A game pays 6 points if a die shows 6 and 0 points otherwise. What is the expected payout per roll?

<details><summary>Worked solution: open after your attempt</summary>

$E=6\times\tfrac16+0\times\tfrac56=1$ point. Over many rolls you average 1 point per roll, though no single roll pays exactly 1.

</details>

Next: [4A.15 Variance and standard deviation: typical distance from the average](#u-variance).

<a id="u-variance"></a>
## 4A.15 Variance and standard deviation: typical distance from the average

> **Mental model:** Variance averages squared distances from the balance point; the standard deviation brings that back to the original units.

**Plain words.** Two experiments can have the same expected value but spread out differently. A die whose faces read 3, 3, 3, 4, 4, 4 is less spread out than a fair die, though both average 3.5. **Variance** measures spread: for each value, take its distance from the expected value, square it, weight it by its probability, and add. Squaring makes every distance positive and counts large distances heavily. The **standard deviation** is the square root of the variance. It is back in the units of the values, so you can read it as a typical size of the distance from the average.

**Say it aloud.** $\operatorname{Var}(X)=\sum_x (x-\mu)^2\,P(X=x)$ is read "the variance of X equals the sum, over every value x, of x minus mu, squared, times P of X equals x". The Greek letter $\mu$, "mu", stands for the expected value $E[X]$. The standard deviation $\sigma=\sqrt{\operatorname{Var}(X)}$ is read "sigma equals the square root of the variance".

**How to think.**

1. Compute the expected value $\mu$ first (4A.14).
2. For each value, compute the distance $x-\mu$. It is negative below the average.
3. Square it. Multiply by its probability. Add.
4. Take the square root to get back to the original units.

**Worked by hand.** For a fair die, $\mu=7/2$. The distances are $-5/2,-3/2,-1/2,1/2,3/2,5/2$. Their squares are $25/4, 9/4, 1/4, 1/4, 9/4, 25/4$, which add to $70/4$. Each has probability $1/6$, so $\operatorname{Var}=\tfrac{70}{4}\cdot\tfrac16=\tfrac{70}{24}=\tfrac{35}{12}\approx2.9167$. The standard deviation is $\sqrt{35/12}\approx1.708$ ([1A unit 27](00_math_foundations_1a_arithmetic.md#roots) on square roots).

**Python, line by line.** Unit `variance`:

```python
from fractions import Fraction
import math
mean = Fraction(7, 2)
variance = Fraction(0)
for face in range(1, 7):
    distance = face - mean
    variance = variance + distance * distance * Fraction(1, 6)
    print(f"face {face}: distance {distance}, squared {distance * distance}")
print("variance =", variance, "≈", float(variance))
print("standard deviation =", math.sqrt(variance))
```

- Line 3 stores the expected value from 4A.14.
- Line 6 computes the signed distance of this face from the mean.
- Line 7 adds the squared distance times the probability.
- Line 10 uses `math.sqrt`, the square root from Python's `math` module. It turns the fraction into a float first.

**Predict first.** Which faces have the largest squared distance? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit variance
```

```text
face 1: distance -5/2, squared 25/4
face 2: distance -3/2, squared 9/4
face 3: distance -1/2, squared 1/4
face 4: distance 1/2, squared 1/4
face 5: distance 3/2, squared 9/4
face 6: distance 5/2, squared 25/4
variance = 35/12 ≈ 2.9166666666666665
standard deviation = 1.707825127659933
```

The standard deviation, about 1.71, is a typical size of the distance. It is not exactly the average distance: the plain average of the distances' sizes is $(5/2+3/2+1/2+1/2+3/2+5/2)/6=3/2$. Squaring gives the far faces more say, so $\sigma$ is a little larger.

**Common mistake.** Forgetting to square, so the positive and negative distances cancel: $\sum(x-\mu)P(X=x)$ is always 0, whatever the spread. Catch it by remembering that a measure of spread of 0 for a fair die cannot be right; only a die that always shows the same face has no spread.

**Check yourself.** A coin pays 1 point for heads and 0 for tails. Find its expected value, variance and standard deviation.

<details><summary>Worked solution: open after your attempt</summary>

$\mu=1\cdot\tfrac12+0\cdot\tfrac12=\tfrac12$. Both distances have size $\tfrac12$, so both squares are $\tfrac14$. $\operatorname{Var}=\tfrac14\cdot\tfrac12+\tfrac14\cdot\tfrac12=\tfrac14$. $\sigma=\sqrt{1/4}=\tfrac12$. Here every value is exactly $\tfrac12$ from the mean, so the typical distance is exactly $\tfrac12$.

</details>

Next: [4A.16 The number e and the exp function](#u-exp).

<a id="u-exp"></a>
## 4A.16 The number e and the exp function

> **Mental model:** exp turns any number into a positive number and keeps the order: bigger in, bigger out.

**Plain words.** The next units turn scores into probabilities. They need one new tool: the **exponential function**, written $\exp$. It is built on a special number, **e**, which is about 2.718. $\exp(x)$ means $e$ raised to the power $x$, written $e^x$. You already know powers with whole-number and negative exponents from [1A units 25 and 26](00_math_foundations_1a_arithmetic.md#powers): $e^2=e\times e$, $e^0=1$, $e^{-1}=1/e$. For an exponent between whole numbers, such as 0.1, mathematics defines $e^{0.1}$ so that the rule $e^{a}\times e^{b}=e^{a+b}$ keeps working. Ten factors of $e^{0.1}$ must multiply to $e$: $(e^{0.1})^{10}=e^{10\times0.1}=e^1=e$. So $e^{0.1}$ is the positive tenth root of $e$. Its value lies between $e^0=1$ and $e^1\approx2.718$. Two facts matter most here: $\exp(x)$ is always positive, and a larger $x$ always gives a larger $\exp(x)$.

**Say it aloud.** $\exp(x)=e^x$ is read "exp of x equals e to the x". In Python, `math.exp(2)` is "math dot exp of two", and `math.e` is "math dot e". Why this number? $e$ is the base for which growth and its rate match; [Math 1D](00_math_foundations_1d_exponents_and_logarithms.md) explains where it comes from. In this lesson you only need its two facts above and the power rules.

**How to think.**

1. Is the exponent a whole number? Then $\exp(x)$ is repeated multiplication by $e$, or division by $e$ if negative.
2. Is it zero? Then the answer is 1.
3. Otherwise, use `math.exp` and check the answer lies between the neighbouring whole-number powers.
4. In exact mathematics, $\exp$ never gives zero or a negative number. Computer arithmetic can round a tiny positive result to zero; unit 4A.29 explains how training code avoids taking its logarithm.

**Worked by hand.** Using $e\approx2.718$, the hand product is $2.718\times2.718=7.387524\approx7.388$ to three decimal places. Keeping more digits of $e$ gives $\exp(2)=e\times e\approx7.389$, as the program shows. $\exp(0)=1$. $\exp(-1)=1/e\approx1/2.718\approx0.368$. $\exp(0.1)$ lies between 1 and 2.718, close to 1 because 0.1 is close to 0.

**Python, line by line.** Unit `exp`:

```python
import math
print("e =", math.e)
print("math.exp(1) =", math.exp(1))
print("math.exp(2) =", math.exp(2), "  e * e =", math.e * math.e)
print("math.exp(0) =", math.exp(0))
print("math.exp(-1) =", math.exp(-1), "  1 / e =", 1 / math.e)
print("math.exp(0.1) =", math.exp(0.1))
print("math.exp(-30) =", math.exp(-30))
```

- `math.e` is the stored value of $e$. `math.exp(x)` computes $e^x$.
- Each line compares `math.exp` with what the power rules predict.
- The last line shows that a very negative exponent gives a tiny positive number for this input.

**Predict first.** Will `math.exp(2)` and `math.e * math.e` print exactly the same digits? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit exp
```

```text
e = 2.718281828459045
math.exp(1) = 2.718281828459045
math.exp(2) = 7.38905609893065   e * e = 7.3890560989306495
math.exp(0) = 1.0
math.exp(-1) = 0.36787944117144233   1 / e = 0.36787944117144233
math.exp(0.1) = 1.1051709180756477
math.exp(-30) = 9.357622968840175e-14
```

`math.exp(2)` and `math.e * math.e` agree to 15 significant digits and differ in the last digit or two. Both are stored approximations; each rounding happened in a different place ([1A unit 31](00_math_foundations_1a_arithmetic.md#represented)). `9.357622968840175e-14` is scientific notation ([1A unit 29](00_math_foundations_1a_arithmetic.md#scientific)): about 0.00000000000009358, tiny but positive.

**Common mistake.** Reading `math.exp(2)` as "2 times e" or as "e times 2". It is $e$ multiplied by itself: $e^2\approx7.389$, while $2e\approx5.437$. Catch it by checking $\exp(0)$: if your reading gives 0 instead of 1, it is wrong.

**Check yourself.** Without a computer, put these in order from smallest to largest: $\exp(-2)$, $\exp(0)$, $\exp(0.5)$, $\exp(1)$. Which of them, if any, is negative?

<details><summary>Worked solution: open after your attempt</summary>

A larger exponent gives a larger value, so the order is $\exp(-2)<\exp(0)<\exp(0.5)<\exp(1)$, roughly $0.135<1<1.65<2.718$. None is negative: $\exp$ is always positive.

</details>

Next: [4A.17 Softmax: turning scores into probabilities](#u-softmax).

<a id="u-softmax"></a>
## 4A.17 Softmax: turning scores into probabilities

> **Mental model:** Softmax is exponentiate, add, divide. Only the gaps between scores matter.

**Plain words.** A language model does not output probabilities directly. For each possible next word it outputs a **score**, any number, positive or negative. Scores are not probabilities: they can be negative and they need not sum to 1. The Transformer paper uses this design: a linear layer and then softmax give the next-token probabilities ([paper text](../paper/README.md), Section 3.4). **Softmax** turns a list of scores into a probability distribution in three steps. Step 1: apply $\exp$ to every score, which makes every number positive and keeps the order. Step 2: add these positive numbers. Step 3: divide each one by the sum, which makes them add to 1. The largest score gets the largest probability.

**Say it aloud.** $\operatorname{softmax}(s)_i=\dfrac{\exp(s_i)}{\sum_j\exp(s_j)}$ is read "softmax of s, entry i, equals exp of s i divided by the sum over j of exp of s j". Here $s$ is the list of scores and $s_i$, "s sub i", is entry number $i$. In words: "exponentiate, add, divide".

**How to think.**

1. Step 1: compute $\exp$ of each score.
2. Step 2: add them.
3. Step 3: divide each by the sum.
4. Check: all results between 0 and 1, total 1, and the order matches the order of the scores.

**Worked by hand.** Scores $2.0, 1.0, 0.1$. Step 1: $\exp(2.0)\approx7.3891$, $\exp(1.0)\approx2.7183$, $\exp(0.1)\approx1.1052$. Step 2: $7.3891+2.7183+1.1052=11.2126$. The exact sum, before rounding the parts, is $11.2125$ to four places; rounding each part first can shift the last digit. Step 3: $7.3891/11.2125\approx0.6590$, $2.7183/11.2125\approx0.2424$, $1.1052/11.2125\approx0.0986$. These add to $1.0000$.

**Python, line by line.** Unit `softmax`:

```python
import math
scores = [2.0, 1.0, 0.1]
exps = []
for s in scores:
    e = math.exp(s)
    exps.append(e)
    print(f"step 1: exp({s}) ≈ {e:.4f}")
total = sum(exps)
print(f"step 2: sum ≈ {total:.4f}")
probs = []
for e in exps:
    probs.append(e / total)
    print(f"step 3: {e:.4f} / {total:.4f} ≈ {e / total:.4f}")
print("the probabilities add to", sum(probs))
```

- Lines 4 to 7 are step 1. Each score's exponential is stored in the list `exps` and printed to 4 decimal places.
- Line 8 is step 2. `sum` adds every item of a list.
- Lines 11 to 13 are step 3. Each exponential is divided by the total.
- Line 14 checks the sum rule.

**Predict first.** Which word gets more than half the probability? Will the last line print exactly `1.0`? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit softmax
```

```text
step 1: exp(2.0) ≈ 7.3891
step 1: exp(1.0) ≈ 2.7183
step 1: exp(0.1) ≈ 1.1052
step 2: sum ≈ 11.2125
step 3: 7.3891 / 11.2125 ≈ 0.6590
step 3: 2.7183 / 11.2125 ≈ 0.2424
step 3: 1.1052 / 11.2125 ≈ 0.0986
the probabilities add to 1.0
```

One more fact explains why exp is used. The ratio of two softmax probabilities is $\exp(s_i)/\exp(s_j)=\exp(s_i-s_j)$. So only the *differences* between scores matter. A gap of 1 in score means a factor of $e\approx2.718$ in probability: using unrounded probabilities, the ratio is $e$. Dividing the displayed rounded probabilities gives $0.6590/0.2424\approx2.719$ to three decimal places.

**Common mistake.** Dividing the raw scores by their sum instead: $2.0/3.1$, $1.0/3.1$, $0.1/3.1$. This is not a general replacement for softmax: it can divide by zero, produce negative probabilities, or reverse the score ranking. With scores $1$ and $-1$ the sum is 0. With scores $-1$ and $-2$, division gives $1/3$ and $2/3$, so the lower score gets more probability. Equal negative scores do give equal probabilities; one successful case does not make the rule work for arbitrary scores.

**Check yourself.** Add 1 to every score: $3.0, 2.0, 1.1$. Without running anything, what does softmax give? Why?

<details><summary>Worked solution: open after your attempt</summary>

The same probabilities, 0.6590, 0.2424 and 0.0986. Each exponential is multiplied by the same factor, because $\exp(s+1)=e\cdot\exp(s)$. The sum is multiplied by $e$ too, so the factor cancels in every division. This matches the rule above: only differences between scores matter, and adding 1 to every score leaves the differences unchanged.

</details>

Next: [4A.18 Temperature](#u-temperature).

<a id="u-temperature"></a>
## 4A.18 Temperature

> **Mental model:** Temperature rescales the gaps between scores: small T stretches them, large T shrinks them.

**Plain words.** **Temperature** is a positive number $T$ that controls how sharp a softmax distribution is. Divide every score by $T$ before softmax. A small $T$ (below 1) stretches the gaps between scores, which concentrates probability on the highest scores. It need not make the top probability nearly one: the gaps relative to $T$ matter. As positive $T$ approaches zero, a unique highest score approaches probability 1; tied highest scores share the limiting probability equally. If all scores are equal, they stay equally probable for every positive $T$. As $T$ grows without limit, the probabilities approach equal shares. A finite $T$ must be large relative to the score gaps to make them nearly equal. $T=1$ leaves the scores unchanged. Language-model tools use temperature to make generated text more predictable (low $T$) or more varied (high $T$). The source for the softmax with temperature is Hinton, Vinyals and Dean (2015), Section 2 ([arXiv:1503.02531](https://arxiv.org/abs/1503.02531)).

**Say it aloud.** $\operatorname{softmax}(s/T)$ is read "softmax of s over T". "For the scores two, one and point one, at temperature one quarter, the top word gets about ninety-eight percent. At temperature ten, the three words get about thirty-seven, thirty-three and thirty percent."

**How to think.**

1. Divide each score by $T$. The gaps between scores are divided by $T$ too.
2. Apply softmax as in 4A.17.
3. Predict the direction before computing: smaller $T$, bigger gaps, sharper; larger $T$, smaller gaps, flatter.
4. $T$ must be positive. $T=0$ would divide by zero; a negative $T$ would reverse the order of the scores.

**Worked by hand.** At $T=0.5$ the scores $2.0, 1.0, 0.1$ become $4.0, 2.0, 0.2$. The gap between the top two grows from 1 to 2, so their probability ratio grows from $e$ to $e^2\approx7.39$. At $T=2$ the scores become $1.0, 0.5, 0.05$; the top gap shrinks to $0.5$, a ratio of $e^{0.5}\approx1.65$.

**Python, line by line.** Unit `temperature`:

```python
import math
scores = [2.0, 1.0, 0.1]
for t in [0.25, 0.5, 1.0, 2.0, 10.0]:
    exps = []
    for s in scores:
        exps.append(math.exp(s / t))
    total = sum(exps)
    row = ""
    for e in exps:
        row = row + f"{e / total:8.4f}"
    print(f"T = {t:>5}: {row}")
```

- Line 3 loops over five temperatures.
- Lines 4 to 7 are softmax steps 1 and 2 on the divided scores.
- Lines 8 to 10 build one line of text. `row = ""` starts with empty text; `+` joins pieces of text end to end. `{e / total:8.4f}` writes each probability 8 characters wide with 4 decimals.
- Line 11 prints the temperature and its three probabilities.

**Predict first.** At $T=10$, will the first probability be above or below 0.4? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit temperature
```

```text
T =  0.25:   0.9815  0.0180  0.0005
T =   0.5:   0.8638  0.1169  0.0193
T =   1.0:   0.6590  0.2424  0.0986
T =   2.0:   0.5017  0.3043  0.1940
T =  10.0:   0.3661  0.3312  0.3027
```

Read the table down each column. The first column falls from 0.98 to 0.37 as $T$ rises; the last column rises from 0.0005 to 0.30. Each row still sums to 1 (up to the rounding of the display). The $T=1.0$ row repeats 4A.17. As $T$ grows without limit, every row approaches $1/3, 1/3, 1/3$.

![Bar chart of the three softmax probabilities at five temperatures: at T = 0.25 the top score has almost all the probability, and at T = 10 the three bars are nearly equal](figures/math4a_temperature.png)

**Common mistake.** Multiplying by $T$ instead of dividing. Then a high temperature sharpens and a low one flattens, the reverse of the convention. Catch it by checking one known row: for this table's scores, at $T=10$ the probabilities are close to equal. A score gap much larger than 10 would still give very unequal probabilities.

**Check yourself.** Two scores, $1.0$ and $0.0$. At $T=1$ the probability ratio of the first to the second is $e\approx2.718$. What is the ratio at $T=0.5$, and at $T=2$?

<details><summary>Worked solution: open after your attempt</summary>

Dividing by $T$ makes the gap $1/T$. The ratio is $\exp(1/T)$. At $T=0.5$: $\exp(2)\approx7.389$. At $T=2$: $\exp(0.5)\approx1.649$.

</details>

Next: [4A.19 Sampling the next word](#u-next-token).

<a id="u-next-token"></a>
## 4A.19 Sampling the next word

> **Mental model:** A language model hands you a weighted wheel of next words; sampling spins it, greedy reads off the biggest slice.

**Plain words.** A language model works with a fixed list of words it knows, its **vocabulary**. (Real models use pieces of words called **tokens**; a word is enough for this lesson.) At each step it produces a probability distribution over the vocabulary: one probability per word, summing to 1. To choose the next word, the program can **sample**: draw one word at random with those probabilities, exactly as in 4A.13. Or it can take the **greedy** choice: always the word with the largest probability. Sampling gives varied text; greedy gives the same text every time.

**Say it aloud.** "The vocabulary has five words: the, cat, sat, on, mat. The model gives them probabilities point four, point two five, point one five, point one two, point zero eight. Sampling draws 'the' forty percent of the time. Greedy always picks 'the'."

**How to think.**

1. Check that the probabilities form a distribution: each between 0 and 1, total 1.
2. To sample, use `random.choices` with the probabilities as weights.
3. To check the sampler, draw many times and compare frequencies with probabilities.
4. To be greedy, find the largest probability and its word.

**Worked by hand.** In 10 000 draws, expect about $0.40\times10\,000=4\,000$ draws of "the", 2 500 of "cat", 1 500 of "sat", 1 200 of "on" and 800 of "mat". The total is $4000+2500+1500+1200+800=10\,000$, as it must be.

**Python, line by line.** Unit `next-token`:

```python
import random
vocab = ["the", "cat", "sat", "on", "mat"]
probs = [0.40, 0.25, 0.15, 0.12, 0.08]
print("probabilities add to", sum(probs))
random.seed(0)
print("five samples:", random.choices(vocab, weights=probs, k=5))
draws = random.choices(vocab, weights=probs, k=10000)
for word, p in zip(vocab, probs):
    print(f"{word:>4}: p = {p:.2f}  frequency in 10000 draws = {draws.count(word) / 10000:.4f}")
print("greedy choice:", vocab[probs.index(max(probs))])
```

- Line 4 checks the sum rule.
- Line 6 samples five next words, independently.
- Lines 7 to 9 draw 10 000 words and compare each word's frequency with its probability.
- Line 10 finds the greedy choice. `max(probs)` is the largest probability, 0.40. `probs.index(0.40)` is its position, 0. `vocab[0]` is the word at that position.

**Predict first.** Which word will greedy choose? Will "mat" appear among the five samples? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit next-token
```

```text
probabilities add to 1.0
five samples: ['on', 'sat', 'cat', 'the', 'cat']
 the: p = 0.40  frequency in 10000 draws = 0.3951
 cat: p = 0.25  frequency in 10000 draws = 0.2534
 sat: p = 0.15  frequency in 10000 draws = 0.1509
  on: p = 0.12  frequency in 10000 draws = 0.1228
 mat: p = 0.08  frequency in 10000 draws = 0.0778
greedy choice: the
```

The five samples are just five independent draws, so they do not form a sentence. A real model recomputes the distribution after each chosen word, using the words so far. [Math 4 item 21](00_math_foundations_4_probability_statistics_information.md#sampling) and [Chapter 10](10_training_and_inference.md) describe those decoding methods.

**Common mistake.** Thinking the most probable word is the one sampling usually picks. Here "the" has probability 0.40, so sampling picks something else 60 % of the time. Catch it by computing $1-p_{\max}$ before you predict.

**Check yourself.** Suppose these five probabilities came from softmax of five scores. Divide those scores by $T=0.5$ and apply softmax again. Will greedy choice change? Will the frequency of "the" in sampling go up or down?

<details><summary>Worked solution: open after your attempt</summary>

Greedy choice does not change: dividing scores by a positive $T$ keeps their order, so "the" stays on top. Lower temperature sharpens the distribution (4A.18), so the probability and the sampling frequency of "the" go up.

</details>

Next: [4A.20 The base-2 logarithm: counting doublings](#u-log2).

<a id="u-log2"></a>
## 4A.20 The base-2 logarithm: counting doublings

> **Mental model:** log base 2 counts doublings (or halvings, with a minus sign). Multiplying numbers adds their logs.

**Plain words.** The **base-2 logarithm** of a positive number $x$ answers one question: "to what power must I raise 2 to get $x$?" Since $2^3=8$, the base-2 logarithm of 8 is 3. For whole powers of 2 it counts doublings: starting from 1, you double three times to reach 8 ($1\to2\to4\to8$). For numbers between 0 and 1 it counts halvings, with a minus sign: $2^{-3}=1/8$ ([1A unit 26](00_math_foundations_1a_arithmetic.md#zero-negative-power)), so the base-2 logarithm of $1/8$ is $-3$. Numbers that are not whole powers of 2 still have a logarithm, which lies between the exponents of the neighbouring whole-number powers of 2. Zero and negative numbers have no logarithm, because no power of 2 is zero or negative.

**Say it aloud.** $\log_2 8=3$ is read "log base two of eight equals three". It means exactly the same as $2^3=8$, read "two to the three equals eight". In Python, `math.log2(8)` is "math dot log two of eight".

The one rule you need: multiplying numbers adds their logarithms, $\log_2(a\times b)=\log_2 a+\log_2 b$, read "log two of a times b equals log two of a plus log two of b". The reason comes from powers ([1A unit 25](00_math_foundations_1a_arithmetic.md#powers)): $2^m\times2^n=2^{m+n}$, so multiplying powers of 2 adds their exponents. One consequence follows straight away. $\log_2(1/x)=-\log_2 x$, read "log two of one over x equals minus log two of x", because $x\times(1/x)=1$ and $\log_2 1=0$.

**How to think.**

1. Is $x$ positive? If not, stop: the logarithm is undefined.
2. Is $x$ a whole power of 2? Then count doublings (for $x\ge1$) or halvings with a minus sign (for $x<1$).
3. Otherwise, find the two neighbouring powers of 2 and place the answer between their exponents. Then use `math.log2` for an approximation.
4. Check by undoing: $2^{\log_2 x}$ should give back $x$.

**Worked by hand.** $\log_2 1=0$, because $2^0=1$: no doublings. $\log_2 8=3$. $\log_2(1/8)=-3$: three halvings from 1, so minus three. $\log_2 0.3$: since $2^{-2}=0.25$ and $2^{-1}=0.5$, and 0.3 lies between them, $\log_2 0.3$ lies between $-2$ and $-1$. The program below gives a stored approximation. The rule: $\log_2(2\times4)=\log_2 2+\log_2 4=1+2=3=\log_2 8$.

**Python, line by line.** Unit `log2`:

```python
import math
value = 1
doublings = 0
while value < 8:
    value = value * 2
    doublings = doublings + 1
print("doublings from 1 to 8:", doublings)
print("math.log2(8) =", math.log2(8))
print("math.log2(1) =", math.log2(1))
print("math.log2(1/8) =", math.log2(1 / 8))
print("math.log2(0.3) =", math.log2(0.3))
print("2 ** math.log2(0.3) =", 2 ** math.log2(0.3))
print("math.log2(2 * 4) =", math.log2(2 * 4), "= math.log2(2) + math.log2(4) =", math.log2(2) + math.log2(4))
```

- Lines 2 to 6 count doublings with a **while loop**: it repeats its indented block as long as its condition, `value < 8`, is `True`. Each pass doubles `value` and adds one to the count. When `value` reaches 8 the condition is `False` and the loop stops.
- Lines 8 to 11 ask `math.log2` the same questions as the worked example.
- Line 12 undoes the logarithm. In Python `**` means "to the power of", so `2 ** math.log2(0.3)` is $2^{\log_2 0.3}$.
- Line 13 checks the multiplication rule.

**Predict first.** What sign will `math.log2(0.3)` have, and between which two whole numbers will it fall? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit log2
```

```text
doublings from 1 to 8: 3
math.log2(8) = 3.0
math.log2(1) = 0.0
math.log2(1/8) = -3.0
math.log2(0.3) = -1.7369655941662063
2 ** math.log2(0.3) = 0.3
math.log2(2 * 4) = 3.0 = math.log2(2) + math.log2(4) = 3.0
```

`math.log2` returns a float, so 3 prints as `3.0`. The logarithm of 0.3 is about $-1.737$, between $-2$ and $-1$ as predicted.

**Common mistake.** Thinking the logarithm of a number below 1 is a small positive number. Every probability below 1 has a *negative* logarithm, because you must halve 1 to get below 1. That is why surprise in 4A.22 has a minus sign in front, to make it positive. Catch it by checking the sign against "is $x$ above or below 1?"

**Check yourself.** Find $\log_2 32$, $\log_2(1/4)$ and $\log_2(32\times\tfrac14)$ by hand, and check the multiplication rule.

<details><summary>Worked solution: open after your attempt</summary>

$2^5=32$, so $\log_2 32=5$. $2^{-2}=1/4$, so $\log_2(1/4)=-2$. $32\times\tfrac14=8$ and $\log_2 8=3$. The rule gives $5+(-2)=3$, which matches.

</details>

Next: [4A.21 The natural logarithm and the bits-nats conversion](#u-ln).

<a id="u-ln"></a>
## 4A.21 The natural logarithm and the bits-nats conversion

> **Mental model:** Natural log counts in powers of e. Bits and nats measure the same thing on two rulers that differ by ln 2.

**Plain words.** The **natural logarithm** asks the same question with base $e$ (4A.16) instead of 2: "to what power must I raise $e$ to get $x$?" It undoes $\exp$: if $y=\exp(x)$ then $\ln y=x$. Information measured with $\log_2$ comes in **bits**. Information measured with $\ln$ comes in **nats**. PyTorch and most training code use $\ln$, so their losses are in nats. The two units differ by a fixed factor: one bit is $\ln 2\approx0.693$ nats.

**Say it aloud.** $\ln x$ is read "natural log of x" or "L N of x". In Python it is `math.log(x)`, with no base given. The conversion rules are $\ln x=\log_2 x\times\ln2$, read "natural log of x equals log two of x times natural log of two", and $\log_2x=\ln x/\ln2$.

Why the conversion holds: $x=2^{\log_2x}$ by the meaning of $\log_2$. Also $2=e^{\ln2}$ by the meaning of $\ln$. Substitute the second into the first: $x=(e^{\ln2})^{\log_2x}=e^{\ln2\times\log_2x}$, using the power rule $(a^m)^n=a^{m\times n}$. So the power of $e$ that gives $x$ is $\ln2\times\log_2x$, which is exactly what $\ln x$ means.

**How to think.**

1. Which base does this formula or library use? $\log_2$ means bits; $\ln$ means nats.
2. To turn nats into bits, divide by $\ln2$. To turn bits into nats, multiply by $\ln2$.
3. Check with a known value: $\log_2 8=3$ bits should be $3\times0.693\approx2.079$ nats.

**Worked by hand.** $\ln e=1$, because $e^1=e$. $\ln1=0$, because $e^0=1$. $\ln8=\log_28\times\ln2=3\ln2\approx3\times0.69314718=2.07944154\approx2.0794$, rounded to four decimal places. If you instead keep only $0.6931$ for $\ln2$, the hand product is $3\times0.6931=2.0793$. Going back, $2.0793/0.6931=3$.

**Python, line by line.** Unit `ln`:

```python
import math
print("math.log(math.e) =", math.log(math.e))
print("math.log(1) =", math.log(1))
print("math.log(8) =", math.log(8))
print("math.log(2) =", math.log(2))
print("math.log(8) / math.log(2) =", math.log(8) / math.log(2))
print("math.log2(8) * math.log(2) =", math.log2(8) * math.log(2))
print("math.exp(math.log(0.3)) =", math.exp(math.log(0.3)))
```

- `math.log(x)` with one argument is the natural logarithm ([`math.log`](https://docs.python.org/3.13/library/math.html#math.log) [from docs]).
- Line 6 converts $\ln 8$ to bits; line 7 converts $\log_2 8$ to nats.
- Line 8 checks that $\exp$ undoes $\ln$.

**Predict first.** What will line 6 print? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit ln
```

```text
math.log(math.e) = 1.0
math.log(1) = 0.0
math.log(8) = 2.0794415416798357
math.log(2) = 0.6931471805599453
math.log(8) / math.log(2) = 3.0
math.log2(8) * math.log(2) = 2.0794415416798357
math.exp(math.log(0.3)) = 0.3
```

**Common mistake.** Reading `math.log(x)` as base 10, as many calculators do. In Python, `math.log(x)` is base $e$, `math.log2(x)` is base 2 and `math.log10(x)` is base 10. Catch it by testing `math.log(math.e)`: it must print `1.0`.

**Check yourself.** A loss is reported as 1.3863 nats. How many bits is that? (Use $\ln2\approx0.6931$.)

<details><summary>Worked solution: open after your attempt</summary>

Divide by $\ln2$: $1.3863/0.6931\approx2.000$ bits. In fact $1.3863\approx\ln4$, and $\log_24=2$.

</details>

Next: [4A.22 Surprise, in bits](#u-surprise).

<a id="u-surprise"></a>
## 4A.22 Surprise, in bits

> **Mental model:** Surprise in bits is how many heads in a row from a fair coin would be just as unlikely. Halve the probability, add one bit.

**Plain words.** How surprised should you be when an outcome happens? A certain outcome should give no surprise. A rare outcome should give a lot. And for two independent events, the surprise of seeing both should be the surprise of the first plus the surprise of the second. One formula has all three properties: the **surprise** of an outcome with probability $p$ is $\log_2(1/p)$, measured in bits. Certain ($p=1$): $\log_21=0$. Rarer (smaller $p$): $1/p$ is larger, so the surprise is larger. Independent events: their probabilities multiply (4A.10), and the logarithm turns multiplication into addition (4A.20), so their surprises add.

**Say it aloud.** $\text{surprise}(p)=\log_2\dfrac1p=-\log_2p$ is read "surprise of p equals log two of one over p, which equals minus log two of p". The two forms are equal by the consequence in 4A.20. "An outcome with probability one quarter carries two bits of surprise." One bit is the surprise of one fair-coin outcome. $n$ bits is as surprising as $n$ heads in a row from a fair coin.

**How to think.**

1. Find the probability $p$ of the outcome that actually happened. It must satisfy $0<p\le1$.
2. Compute $1/p$, then its base-2 logarithm.
3. Sanity check: halving $p$ should add exactly one bit.

**Worked by hand.** $p=1$: $\log_21=0$ bits. $p=1/2$: $\log_22=1$ bit. $p=1/4$: $\log_24=2$ bits. $p=1/8$: 3 bits. Each halving adds one bit. $p=0.01$: $\log_2100$ lies between $\log_264=6$ and $\log_2128=7$. Two fair, independent coins both heads: $p=\tfrac12\times\tfrac12=\tfrac14$, surprise 2 bits, which is $1+1$.

**Python, line by line.** Unit `surprise`:

```python
import math
for p in [1, 0.5, 0.25, 0.125, 0.01]:
    print(f"p = {p:<6} surprise = log2(1/p) = {math.log2(1 / p):.4f} bits")
print("two fair coins both heads:", math.log2(1 / (0.5 * 0.5)), "bits")
```

- Line 2 loops over five probabilities.
- Line 3 prints each surprise. `{p:<6}` left-aligns `p` in six characters, so the columns line up.
- Line 4 checks that independent surprises add.

**Predict first.** Write all five surprises to one decimal place. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit surprise
```

```text
p = 1      surprise = log2(1/p) = 0.0000 bits
p = 0.5    surprise = log2(1/p) = 1.0000 bits
p = 0.25   surprise = log2(1/p) = 2.0000 bits
p = 0.125  surprise = log2(1/p) = 3.0000 bits
p = 0.01   surprise = log2(1/p) = 6.6439 bits
two fair coins both heads: 2.0 bits
```

**Common mistake.** Forgetting the minus sign in $-\log_2p$ and reporting a negative surprise. $\log_20.25=-2$, so the surprise is $-(-2)=2$. Catch it by checking the sign: surprise is never negative. The form $\log_2(1/p)$ used in the code avoids the problem.

**Check yourself.** An outcome has probability $1/32$. What is its surprise? If a second, independent outcome has probability $1/2$, what is the surprise of seeing both?

<details><summary>Worked solution: open after your attempt</summary>

$\log_232=5$ bits. The second outcome carries 1 bit. Together: $\log_2\big(1/(\tfrac1{32}\cdot\tfrac12)\big)=\log_264=6$ bits $=5+1$.

</details>

Next: [4A.23 Entropy: average surprise](#u-entropy).

<a id="u-entropy"></a>
## 4A.23 Entropy: average surprise

> **Mental model:** Entropy is the surprise you should expect on average before you look.

**Plain words.** Before an outcome happens, you cannot know your surprise, but you can compute its expected value (4A.14). The expected surprise of a distribution is its **entropy**. It measures how uncertain the distribution is. A certain outcome has entropy 0. A distribution that spreads probability evenly over many outcomes has high entropy.

**Say it aloud.** $H(p)=\sum_ip_i\log_2\dfrac1{p_i}$ is read "H of p equals the sum over i of p i times log two of one over p i". Say it as "probability times surprise, added up". $H$ is the usual letter for entropy; Shannon's 1948 paper defines the quantity with this letter ([Sources](#sources), item 11). Outcomes with $p_i=0$ never happen; they contribute nothing and are skipped (4A.29 explains why we skip rather than compute).

**How to think.**

1. Check $p$ is a distribution (4A.5).
2. For each outcome, compute its surprise $\log_2(1/p_i)$.
3. Multiply each surprise by its probability.
4. Add. The answer is in bits.

**Worked by hand.** Take three outcomes with $p=(\tfrac12,\tfrac14,\tfrac14)$. Surprises: 1, 2 and 2 bits. Weighted: $\tfrac12\times1=0.5$, $\tfrac14\times2=0.5$, $\tfrac14\times2=0.5$. Entropy: $0.5+0.5+0.5=1.5$ bits. Compare the uniform distribution over three outcomes: every surprise is $\log_23\approx1.585$, so the average is also $\log_23\approx1.585$ bits. For three outcomes no distribution has a larger entropy than the uniform one; [Math 4 item 30](00_math_foundations_4_probability_statistics_information.md#max_entropy) proves it.

**Python, line by line.** Unit `entropy`:

```python
import math
p = [0.5, 0.25, 0.25]
h = 0.0
for pi in p:
    s = math.log2(1 / pi)
    h = h + pi * s
    print(f"p = {pi}: surprise {s} bits, weighted {pi * s}")
print("entropy H(p) =", h, "bits")
u = [1 / 3, 1 / 3, 1 / 3]
hu = 0.0
for ui in u:
    hu = hu + ui * math.log2(1 / ui)
print("uniform over 3:", hu, "bits")
```

- Lines 3 to 7 add probability times surprise, printing each term.
- Lines 9 to 12 repeat the calculation for the uniform distribution.

**Predict first.** Is the uniform entropy larger or smaller than 1.5 bits? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit entropy
```

```text
p = 0.5: surprise 1.0 bits, weighted 0.5
p = 0.25: surprise 2.0 bits, weighted 0.5
p = 0.25: surprise 2.0 bits, weighted 0.5
entropy H(p) = 1.5 bits
uniform over 3: 1.5849625007211559 bits
```

**Common mistake.** Adding the surprises without weighting them: $1+2+2=5$ bits. That is not an average. Catch it by checking the bounds: the entropy can never exceed the largest surprise, here 2 bits.

**Check yourself.** Find the entropy of a fair coin and of a fair four-sided die.

<details><summary>Worked solution: open after your attempt</summary>

Fair coin: each outcome has surprise 1 bit, so $H=\tfrac12\cdot1+\tfrac12\cdot1=1$ bit. Fair four-sided die: each surprise is $\log_24=2$ bits, so $H=4\times\tfrac14\times2=2$ bits.

</details>

Next: [4A.24 Cross-entropy: surprise when your belief is wrong](#u-cross-entropy).

<a id="u-cross-entropy"></a>
## 4A.24 Cross-entropy: surprise when your belief is wrong

> **Mental model:** Cross-entropy pays the surprise of your belief at the frequencies of the world. A wrong belief always costs extra.

**Plain words.** Suppose the world produces outcomes with probabilities $p$, but you believe the probabilities are $q$. Each time an outcome happens, your surprise is computed from *your* belief: $\log_2(1/q_i)$. But how often each outcome happens is decided by the *world*: $p_i$. The average surprise you actually experience is the **cross-entropy** of $q$ relative to $p$. If your belief is right ($q=p$), it equals the entropy. If your belief is wrong, it is larger. The extra amount is the cost of believing the wrong probabilities.

**Say it aloud.** $H(p,q)=\sum_ip_i\log_2\dfrac1{q_i}$ is read "H of p comma q equals the sum over i of p i times log two of one over q i". Say it as "the world's probability times my surprise, added up". The order matters: the world $p$ is outside the logarithm and the belief $q$ is inside.

**How to think.**

1. Which list is the world ($p$) and which is the belief ($q$)? Write them in two labelled rows.
2. For each outcome, compute the surprise from $q$: $\log_2(1/q_i)$.
3. Weight each surprise by $p_i$, the world's probability, and add.
4. Compare with $H(p)$. The cross-entropy should never be smaller; [Math 4 item 28](00_math_foundations_4_probability_statistics_information.md#kl) proves this, and that equality needs $q=p$.

**Worked by hand.** World $p=(\tfrac12,\tfrac14,\tfrac14)$. Belief $q=(\tfrac14,\tfrac14,\tfrac12)$. Surprises from the belief: $\log_24=2$, $\log_24=2$, $\log_22=1$ bits. Weighted by the world: $\tfrac12\times2=1$, $\tfrac14\times2=0.5$, $\tfrac14\times1=0.25$. Cross-entropy: $1+0.5+0.25=1.75$ bits. The entropy of the world, from 4A.23, is 1.5 bits. The wrong belief costs $1.75-1.5=0.25$ extra bits per outcome. This extra cost has its own name, the **KL divergence**, which Math 4 item 28 develops.

**Python, line by line.** Unit `cross-entropy`:

```python
import math
p = [0.5, 0.25, 0.25]
q = [0.25, 0.25, 0.5]
ce = 0.0
h = 0.0
for pi, qi in zip(p, q):
    ce = ce + pi * math.log2(1 / qi)
    h = h + pi * math.log2(1 / pi)
    print(f"world {pi}, belief {qi}: surprise {math.log2(1 / qi)} bits, weighted {pi * math.log2(1 / qi)}")
print("cross-entropy H(p, q) =", ce, "bits")
print("entropy H(p) =", h, "bits")
print("extra cost of the wrong belief =", ce - h, "bits")
```

- Line 6 walks through the world and the belief side by side with `zip`.
- Line 7 adds world probability times belief surprise.
- Line 8 adds world probability times world surprise, the entropy, for comparison.

**Predict first.** Write the three weighted terms before running. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit cross-entropy
```

```text
world 0.5, belief 0.25: surprise 2.0 bits, weighted 1.0
world 0.25, belief 0.25: surprise 2.0 bits, weighted 0.5
world 0.25, belief 0.5: surprise 1.0 bits, weighted 0.25
cross-entropy H(p, q) = 1.75 bits
entropy H(p) = 1.5 bits
extra cost of the wrong belief = 0.25 bits
```

The largest term comes from the first outcome: the world makes it happen half the time, but the belief gives it only a quarter.

**Common mistake.** Swapping the roles of $p$ and $q$. In this example the swap happens to give the same 1.75 bits, which can hide the mistake. In general it does not. With world $p=(\tfrac12,\tfrac12)$ and belief $q=(0.9,0.1)$, $H(p,q)=\tfrac12\log_2\tfrac1{0.9}+\tfrac12\log_2 10\approx1.737$ bits, while the swapped $H(q,p)=0.9\times1+0.1\times1=1$ bit. Catch it by labelling the rows "world" and "belief" before computing.

**Check yourself.** World $p=(1,0,0)$: the first outcome always happens. Belief $q=(\tfrac12,\tfrac14,\tfrac14)$. Find $H(p,q)$.

<details><summary>Worked solution: open after your attempt</summary>

Only the first term has a nonzero world probability: $1\times\log_2(1/\tfrac12)=1$ bit. The other two terms are multiplied by 0. So $H(p,q)=1$ bit, which is just the surprise of the outcome that happened. The next unit uses exactly this shape.

</details>

Next: [4A.25 Checking one example against PyTorch](#u-torch-check).

<a id="u-torch-check"></a>
## 4A.25 Checking one example against PyTorch

> **Mental model:** With a one-hot target, cross-entropy is minus the log of the probability given to the correct answer.

**Plain words.** For one observed position in a text, the training **target** puts 1 on the word that actually came next and 0 on every other word. This target is called **one-hot**. It records one observation; it does not say the true next-word distribution is certain. Other continuations can occur after the same context. With a one-hot target, the cross-entropy sum keeps only one term, as in the last check: the surprise of the actual word under the model's belief. PyTorch's `torch.nn.functional.cross_entropy` computes this. It takes the model's raw scores and computes the negative log-softmax for the target, so its answer is in nats. This equals minus the natural log of its softmax probability mathematically; unit 4A.29 explains why the implementation computes log-probabilities directly.

**Say it aloud.** "With a one-hot target on word t, the cross-entropy is minus log of q t: minus the natural log of the probability the model gave the correct word." In symbols, $\text{loss}=-\ln q_t$, where $q=\operatorname{softmax}(s)$ and $t$ is the position of the correct word. "Divide by ln two to get bits."

**How to think.**

1. Turn the scores into probabilities with softmax (4A.17).
2. Pick out the probability of the correct word, $q_t$.
3. The loss in nats is $-\ln q_t=\ln(1/q_t)$.
4. Check against PyTorch. Convert to bits only if you need to compare with a bit-valued number.

**Worked by hand.** Scores $2.0, 1.0, 0.1$, correct word at position 0 (Python counts from 0). From 4A.17, $q_0\approx0.6590$. Using this rounded probability gives loss $\approx\ln(1/0.6590)\approx0.417$ nats. In bits, $0.417/0.6931\approx0.602$.

**Python, line by line.** Unit `torch-check`:

```python
import math
import torch
import torch.nn.functional as F
scores = [2.0, 1.0, 0.1]
target = 0
total = 0.0
for s in scores:
    total = total + math.exp(s)
p_target = math.exp(scores[target]) / total
loss = -math.log(p_target)
print("by hand: p =", round(p_target, 6), " loss =", round(loss, 6), "nats")
logits = torch.tensor([scores])
labels = torch.tensor([target])
print("torch loss =", round(F.cross_entropy(logits, labels).item(), 6), "nats")
print("in bits:", round(loss / math.log(2), 6))
```

- Lines 2 and 3 import PyTorch and its functional module under the short name `F`.
- Lines 6 to 9 are softmax by hand, but only the correct word's probability is kept.
- Line 10 is the loss in nats, $-\ln q_t$.
- Line 12 makes a **tensor**, PyTorch's array type, with shape (1, 3): one example, three scores. PyTorch calls raw scores **logits**.
- Line 13 makes the label tensor with shape (1,): one correct position.
- Line 14 calls `F.cross_entropy`, which computes the negative log-softmax and averages over the examples (here only one) ([`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) [from docs]). `.item()` turns a one-number tensor into a Python float.
- Values are rounded to 6 decimals because PyTorch stores these numbers in 32-bit floats ([`torch.Tensor`](https://docs.pytorch.org/docs/2.15/tensors.html) [from docs]), which keep about 7 significant digits.

**Predict first.** Will the two losses agree to 6 decimal places? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit torch-check
```

```text
by hand: p = 0.659001  loss = 0.41703 nats
torch loss = 0.41703 nats
in bits: 0.601647
```

The hand loop and PyTorch agree. The training loss you will see in later chapters is this number, averaged over every position in a batch.

**Common mistake.** Passing probabilities to `F.cross_entropy` instead of raw scores. It treats its input as scores, so probabilities would be transformed by another softmax and the loss would be wrong without any error message. Catch it by checking one example by hand, as here.

**Check yourself.** With the same scores, the correct word is at position 2 (score 0.1). Using 4A.17's probabilities, estimate the loss in nats and in bits.

<details><summary>Worked solution: open after your attempt</summary>

$q_2\approx0.0986$. Using this rounded probability gives loss $\approx\ln(1/0.0986)\approx2.32$ nats. Using these rounded inputs gives $2.32/0.6931\approx3.35$ bits, rounded to two decimal places. Keeping the unrounded softmax probability gives about $2.317030$ nats and $3.342768$ bits, which rounds to $3.34$ bits. The last digit differs because the first calculation rounded its inputs early. The loss is much larger because the model gave the correct word a small probability.

</details>

Next: [4A.26 Why training minimises cross-entropy](#u-training-loss).

<a id="u-training-loss"></a>
## 4A.26 Why training minimises cross-entropy

> **Mental model:** Training lowers the model's average surprise at real text by raising the probability of what actually came next.

**Plain words.** Training a language model means adjusting it so its loss goes down. With cross-entropy as the loss, going down means giving more probability to the word that actually came next. The loss is 0 only when the model gives the correct word probability 1. As that probability falls towards 0, the loss grows without limit, so a confident wrong prediction costs a lot. Take every place in a large text where the same context occurs, and average the loss over them. That average is the cross-entropy between the frequencies of the words that follow this context and the model's beliefs for this context. By the inequality in 4A.24, it is smallest when the model's probabilities match those frequencies.

**Say it aloud.** "If the model puts nought point nine on the correct word, the loss is about nought point one nats. At one hundredth, the loss is about four point six nats." Each tenfold drop in the correct word's probability adds the same amount, $\ln10\approx2.303$ nats, because $\ln(10/p)=\ln10+\ln(1/p)$.

**How to think.**

1. Find the probability the model gave the correct word.
2. The loss is $\ln(1/p)$ nats, or $\log_2(1/p)$ bits.
3. For this one observed target, increasing $p$ lowers its loss. Across repeated contexts with different observed targets, training balances those terms to match the observed frequencies.

**Worked by hand.** $p=0.5$: $\ln2\approx0.6931$ nats, exactly 1 bit. $p=0.1$: $\ln10\approx2.3026$ nats. $p=0.01$: $\ln100=2\ln10\approx4.6052$ nats. $p=0.9$: $\ln(1/0.9)\approx0.1054$ nats.

**Python, line by line.** Unit `training-loss`:

```python
import math
for p_correct in [0.9, 0.5, 0.1, 0.01]:
    loss = -math.log(p_correct)
    bits = loss / math.log(2)
    print(f"p(correct) = {p_correct:<4}  loss = {loss:.4f} nats ≈ {bits:.4f} bits")
```

- Line 3 is the loss in nats. Line 4 converts it to bits.

**Predict first.** Which row will show exactly 1 bit? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit training-loss
```

```text
p(correct) = 0.9   loss = 0.1054 nats ≈ 0.1520 bits
p(correct) = 0.5   loss = 0.6931 nats ≈ 1.0000 bits
p(correct) = 0.1   loss = 2.3026 nats ≈ 3.3219 bits
p(correct) = 0.01  loss = 4.6052 nats ≈ 6.6439 bits
```

The losses in bits are the surprises from 4A.22: training lowers the model's average surprise at the real text.

**Common mistake.** Judging a model only by whether its top word is correct. Two models that both rank the correct word first can have very different losses: 0.9 on the correct word gives 0.1054 nats, while 0.4 gives about 0.92 nats. Cross-entropy rewards how much probability reaches the correct word, not just the ranking. Catch it by reporting the loss beside any accuracy number.

**Check yourself.** A model improves from giving the correct word 0.01 to giving it 0.1. By how much does its loss fall, in nats? Is that more, less or the same as improving from 0.1 to 1?

<details><summary>Worked solution: open after your attempt</summary>

The exact fall is $\ln100-\ln10=\ln10\approx2.3026$ nats, rounded to four decimal places. Subtracting the displayed rounded values also gives $4.6052-2.3026=2.3026$. Improving from 0.1 to 1 lowers the loss by $\ln10-\ln1=\ln10$ too. Each tenfold increase in the correct word's probability lowers the loss by the same amount.

</details>

Next: [4A.27 Perplexity: the effective number of choices](#u-perplexity).

<a id="u-perplexity"></a>
## 4A.27 Perplexity: the effective number of choices

> **Mental model:** Perplexity turns an average loss back into a count: the number of equally likely choices with the same loss.

**Plain words.** A loss of 2.3026 nats is hard to picture. **Perplexity** turns it into a count. It is $\exp$ of the average loss in nats. Think of a model that spreads its probability evenly over $k$ words, the correct one included. It gives the correct word $1/k$, so its loss is $\ln k$ and its perplexity is $\exp(\ln k)=k$. So perplexity is the **effective number of equally likely choices**: a perplexity of 10 means the model has the same average loss on the evaluated text as a uniform guess among 10 words that include each correct answer. It does not measure uncertainty in the model's own distribution. A confident wrong model can have high perplexity, even above its vocabulary size.

**Say it aloud.** $\text{perplexity}=\exp(\bar L)$ is read "perplexity equals exp of L bar", where $\bar L$, "L bar", is the average loss in nats. With bits, use $2^{\bar L_{\text{bits}}}$ instead; it gives the same number. "A uniform model over a vocabulary of size V has loss ln V and perplexity V."

**How to think.**

1. Average the per-word losses, in nats.
2. Apply $\exp$.
3. Check the uniform case: a vocabulary of $V$ words and a uniform model must give perplexity $V$.
4. Compare on the same evaluated text: perplexity below $V$ beats the uniform baseline; perplexity above $V$ does worse.

**Worked by hand.** One word at $p=0.1$: loss $\ln10$, perplexity $\exp(\ln10)=10$. At three separate prediction positions, the model gives the observed correct word probability $0.5$, $0.25$ and $0.125$, respectively. Each comes from its own full distribution over the vocabulary; these three selected entries need not add to 1. Their losses $\ln2$, $\ln4$, $\ln8$. Their average is $(\ln2+\ln4+\ln8)/3=\ln(2\cdot4\cdot8)/3=\ln64/3=\ln4$, using the multiplication rule from 4A.20, which holds for $\ln$ as for $\log_2$. Perplexity $=4$. Uniform over the five words of 4A.19: loss $\ln5\approx1.6094$, perplexity 5.

**Python, line by line.** Unit `perplexity`:

```python
import math
for p_correct in [0.9, 0.5, 0.1, 0.01]:
    loss = -math.log(p_correct)
    print(f"p(correct) = {p_correct:<4}  loss = {loss:.4f}  perplexity = {math.exp(loss):.4f}")
losses = [-math.log(0.5), -math.log(0.25), -math.log(0.125)]
average = sum(losses) / len(losses)
print("three tokens: average loss", round(average, 4), " perplexity", round(math.exp(average), 4))
V = 5
uniform_loss = -math.log(1 / V)
print("uniform over 5: loss", round(uniform_loss, 4), " ln 5 =", round(math.log(V), 4), " perplexity", round(math.exp(uniform_loss), 4))
```

- Lines 2 to 4 turn single losses into perplexities.
- Lines 5 to 7 average three losses first, then apply $\exp$.
- Lines 8 to 10 check the uniform case: loss $\ln V$, perplexity $V$.

**Predict first.** What is the perplexity for $p=0.01$? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit perplexity
```

```text
p(correct) = 0.9   loss = 0.1054  perplexity = 1.1111
p(correct) = 0.5   loss = 0.6931  perplexity = 2.0000
p(correct) = 0.1   loss = 2.3026  perplexity = 10.0000
p(correct) = 0.01  loss = 4.6052  perplexity = 100.0000
three tokens: average loss 1.3863  perplexity 4.0
uniform over 5: loss 1.6094  ln 5 = 1.6094  perplexity 5.0
```

For a single word, perplexity is just $1/p$. For several words it is the average of the losses that gets exponentiated, not the average of the $1/p$ values: $(2+4+8)/3\approx4.67$ is not 4.

**Common mistake.** Exponentiating a loss in bits with $\exp$, or a loss in nats with $2^x$. A loss of 1 bit has perplexity $2^1=2$, but $\exp(1)\approx2.718$ is wrong. Catch it by running the uniform check in the same units as your loss.

**Check yourself.** A model uses a vocabulary of 50 000 tokens. What loss, in nats, would a uniform model have? A trained model reaches perplexity 20. Is it better or worse than uniform, and what is its average loss?

<details><summary>Worked solution: open after your attempt</summary>

Uniform loss $=\ln50\,000\approx10.82$ nats, perplexity 50 000. On the evaluated text, perplexity 20 means lower average loss than the uniform model over 50 000 tokens. It has the same average loss as uniform guesses among 20 choices containing each correct token; this does not imply equally uncertain predictions. Its loss is $\ln20\approx3.00$ nats.

</details>

Next: [4A.28 Probabilities that do not sum to 1](#u-check-total).

<a id="u-check-total"></a>
## 4A.28 Probabilities that do not sum to 1

> **Mental model:** A table that does not total one is a bug report, not a distribution.

**Plain words.** A table of probabilities that does not sum to 1 is not a distribution, and every calculation built on it is wrong: expected values, entropies, cross-entropies. With floats you cannot test "equals 1" exactly, because stored decimals carry tiny errors (4A.30). Test "close to 1" instead, with `math.isclose`. If the total is clearly wrong, find the mistake in the table; do not just divide by the total and move on.

**Say it aloud.** "The weather table totals one point one. That is not close to one, so the table is broken." `math.isclose(total, 1.0)` is read "is total close to one point oh". It allows a relative difference of about one part in a billion by default ([`math.isclose`](https://docs.python.org/3.13/library/math.html#math.isclose) [from docs]).

**How to think.**

1. Add the probabilities.
2. Compare with 1 using `math.isclose` for floats, or `==` for exact fractions.
3. If the check fails, ask where the error is: an outcome listed twice, a mistyped value, a missing outcome.
4. Divide by the total only when the numbers were meant as relative weights (as in `random.choices`, 4A.13, or softmax step 3, 4A.17), not when they were meant as probabilities.

**Worked by hand.** $0.5+0.3+0.3=1.1$. The table claims more certainty than exists. Perhaps rain should be 0.2, or sunny 0.4; the table alone cannot tell you which. A correct table, $0.6+0.3+0.1=1.0$, passes.

**Python, line by line.** Unit `check-total`:

```python
import math
table = {"sunny": 0.5, "cloudy": 0.3, "rain": 0.3}
total = sum(table.values())
print("total:", total)
print("equal to 1.0?", total == 1.0)
print("close to 1.0?", math.isclose(total, 1.0))
good = {"sunny": 0.6, "cloudy": 0.3, "rain": 0.1}
print("good table total:", sum(good.values()), " close to 1.0?", math.isclose(sum(good.values()), 1.0))
```

- Line 2 stores the broken table as a dictionary from outcome to probability.
- Line 3 adds its values. `table.values()` gives the probabilities without the names.
- Lines 5 and 6 compare exactly and approximately.

**Predict first.** Will the bad table be "close to 1.0"? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit check-total
```

```text
total: 1.1
equal to 1.0? False
close to 1.0? False
good table total: 1.0  close to 1.0? True
```

**Common mistake.** Repairing a broken table by dividing by its total without finding the error. The result sums to 1, so it looks valid, but every entry has shifted: sunny becomes $0.5/1.1\approx0.455$. Catch it by asking where the numbers came from before rescaling them.

**Check yourself.** A model prints the five probabilities 0.40, 0.25, 0.15, 0.12, 0.10. Is this a distribution? What would you check first?

<details><summary>Worked solution: open after your attempt</summary>

The total is $0.40+0.25+0.15+0.12+0.10=1.02$, which is not close to 1, so it is not a distribution. Compare with the table in 4A.19: the last value should probably be 0.08. Check how the numbers were produced (for example, whether softmax step 3 was skipped or a value was mistyped) before using them.

</details>

Next: [4A.29 The logarithm of zero](#u-log-zero).

<a id="u-log-zero"></a>
## 4A.29 The logarithm of zero

> **Mental model:** No power reaches zero, so the log of zero does not exist; guard it and say how.

**Plain words.** The logarithm of 0 does not exist: no power of 2 or of $e$ equals 0 (4A.20). So if a model gives the correct word probability exactly 0, its surprise and loss are infinite. Python's `math.log` refuses with an error. PyTorch returns minus infinity, which then spreads through every later calculation. One way to display a finite loss is a **clamp**: replace any probability below a tiny number $\varepsilon$ (epsilon) by $\varepsilon$ before taking the logarithm. This modifies the loss. For training, use a loss computed directly from scores, as explained below.

**Say it aloud.** "The log of zero is undefined; math dot log raises a math domain error." "Clamp p to at least epsilon: max of p and epsilon." $\varepsilon$ is the Greek letter epsilon, a common name for a tiny positive number.

**How to think.**

1. Can any probability here be exactly 0? Hand-made tables, rounding and counting can all produce zeros.
2. If the zero belongs to the world $p$ in an entropy or cross-entropy sum, skip that term: it is multiplied by 0 (4A.23).
3. If the zero belongs to the belief $q$ at an outcome that happens, the true loss is infinite. Either report that, or clamp and say so.
4. For training with finite scores, compute the loss from scores, as `F.cross_entropy` does. Its stable **log-softmax** computes log-probabilities directly, without first storing tiny probabilities that can round to zero. Let $m$ be the largest score. It computes $\ln q_i=(s_i-m)-\ln\sum_j\exp(s_j-m)$. Read this as "score i minus the largest score, minus the log of the sum of exponentials of shifted scores". Every shifted score is nonpositive and at least one is zero, so the sum includes $\exp(0)=1$. A tiny exponential term can round to zero without forcing the target log-probability to minus infinity.

**Worked by hand.** With $\varepsilon=10^{-12}$, a probability of 0 is treated as $10^{-12}$. The loss becomes $\ln(10^{12})=12\ln10\approx12\times2.3026\approx27.63$ nats. That is finite, but for every $p<\varepsilon$ the loss is the same constant, $-\ln\varepsilon$. Changing $p$ within that interval does not change the loss. Its derivative (slope), $dL/dp$, is zero there, so this clamped loss gives no training signal to raise that probability. Use cross-entropy from scores for training.

Here is the real error, with no protection:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c "import math; print(math.log(0))"
```

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import math; print(math.log(0))
                       ~~~~~~~~^^^
ValueError: math domain error
```

Read a traceback from the bottom up. The last line names the error, `ValueError`, and the message, `math domain error`: 0 is outside the inputs the logarithm accepts. The lines above it show where the error happened.

**Python, line by line.** Unit `log-zero`:

```python
import math
import torch
try:
    math.log(0)
except ValueError as error:
    print("math.log(0) raised ValueError:", error)
print("torch.log(0) =", torch.log(torch.tensor(0.0)).item())
p = 0.0
eps = 1e-12
print("clamped loss:", -math.log(max(p, eps)))
probs = torch.tensor([0.7, 0.3, 0.0])
print("torch clamp:", torch.log(torch.clamp(probs, min=eps)))
```

- Lines 3 to 6 use **try** and **except**. Python runs the `try` block. If it raises a `ValueError`, Python jumps to the `except` block instead of stopping, and stores the error in the name `error`.
- Line 7 asks PyTorch for the logarithm of a zero tensor.
- Line 9 sets $\varepsilon=10^{-12}$; `1e-12` is scientific notation for it.
- Line 10 clamps one probability with `max`, which returns the larger of its arguments.
- Lines 11 and 12 clamp a whole tensor with `torch.clamp(..., min=eps)`.

**Predict first.** What will PyTorch return for the logarithm of 0? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit log-zero
```

```text
math.log(0) raised ValueError: math domain error
torch.log(0) = -inf
clamped loss: 27.631021115928547
torch clamp: tensor([ -0.3567,  -1.2040, -27.6310])
```

`-inf` is minus infinity. The clamped logarithms of 0.7 and 0.3 are unchanged, shown to four decimal places as $-0.3567$ and $-1.2040$; only the zero entry was replaced.

**Common mistake.** Clamping silently. A clamp caps each outcome's loss at $-\ln\varepsilon$. Clamping entries separately need not preserve their sum: here $0.7+0.3+10^{-12}=1.000000000001$. So this is a modified loss, not automatically the cross-entropy of another normalized model. Dividing the clamped entries by their new total would make a distribution, but would also change the loss again. A report should state which calculation it uses. Catch it by searching your code for every clamp and checking that each has a stated reason.

**Check yourself.** In $H(p,q)$ with world $p=(0.5,0.5,0)$ and belief $q=(0.5,0.25,0.25)$, which terms need a logarithm? Is there a log-of-zero problem?

<details><summary>Worked solution: open after your attempt</summary>

Only terms with $p_i>0$ count: the first two. Their surprises use $q_1=0.5$ and $q_2=0.25$, both positive. The third term has $p_3=0$ and is skipped. No logarithm of zero is needed. $H(p,q)=0.5\times1+0.5\times2=1.5$ bits.

</details>

Next: [4A.30 Float sums such as 0.1 + 0.2](#u-float-sums).

<a id="u-float-sums"></a>
## 4A.30 Float sums such as 0.1 + 0.2

> **Mental model:** Floats are close neighbours of decimals, not the decimals themselves. Compare them with a tolerance.

**Plain words.** A float stores a number in binary with a fixed number of digits. Most decimals, such as 0.1, have no exact binary form, so the computer stores the nearest value it can ([1A unit 31](00_math_foundations_1a_arithmetic.md#represented); [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html) [from docs]). Adding stored values can then miss the exact answer by a tiny amount. For probabilities this matters in one place: a check such as `total == 1.0` can fail for a perfectly good table. Use exact `Fraction` values when you need exact answers, and `math.isclose` when you compare floats.

**Say it aloud.** "Nought point one plus nought point two prints nought point three followed by many zeros and a four. It is not equal to nought point three, but it is close to it."

**How to think.**

1. Are these numbers exact fractions or stored floats?
2. For exact arithmetic, use `Fraction`.
3. For floats, never compare with `==` after arithmetic. Use `math.isclose`.
4. Expect tiny differences in the last digits; treat a difference in the second or third decimal place as a real error.

**Worked by hand.** In exact arithmetic, $\tfrac1{10}+\tfrac2{10}=\tfrac3{10}$ and ten copies of $\tfrac1{10}$ make 1. The floats nearest to 0.1, 0.2 and 0.3 are not exactly these fractions, so the stored sums can differ from the stored 0.3 and 1.0 in the last digit.

**Python, line by line.** Unit `float-sums`:

```python
from fractions import Fraction
import math
print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(math.isclose(0.1 + 0.2, 0.3))
print(Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))
total = 0.0
for _ in range(10):
    total = total + 0.1
print("ten 0.1s added in a loop:", total, "  equal to 1.0?", total == 1.0)
print("close to 1.0?", math.isclose(total, 1.0))
print("sum() of ten 0.1s:", sum([0.1] * 10))
```

- Lines 3 to 5 show the stored sum, the failed exact comparison and the passing approximate comparison.
- Line 6 does the same sum with exact fractions.
- Lines 7 to 9 add 0.1 ten times in a loop, as a probability check might.
- Line 12 uses `sum` on a list of ten 0.1s. `[0.1] * 10` makes a list holding 0.1 ten times.

**Predict first.** Will the loop total equal 1.0? Will `sum()` give the same total as the loop? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit float-sums
```

```text
0.30000000000000004
False
True
True
ten 0.1s added in a loop: 0.9999999999999999   equal to 1.0? False
close to 1.0? True
sum() of ten 0.1s: 1.0
```

The loop total misses 1.0 in the last digit. Python's built-in `sum` gives exactly 1.0 here because, since Python 3.12, it uses a more careful addition method for floats that tracks the rounding error ([`sum`](https://docs.python.org/3.13/library/functions.html#sum); [What's New in Python 3.12](https://docs.python.org/3.13/whatsnew/3.12.html#other-language-changes) [from docs]). Do not rely on that: other code, such as NumPy or a hand loop, adds differently ([`numpy.sum`, Notes](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) [from docs]). `math.isclose` gives the right verdict either way.

**Common mistake.** Writing a test such as `assert sum(probs) == 1.0` for float probabilities. It passes or fails depending on the order and method of addition. Catch it by using `math.isclose(sum(probs), 1.0)`, or by keeping the probabilities as fractions.

**Check yourself.** Is `0.1 * 3 == 0.3` true in Python? What would you write instead to test that the two are equal up to rounding?

<details><summary>Worked solution: open after your attempt</summary>

It is `False`: `0.1 * 3` gives `0.30000000000000004`, the same stored value as `0.1 + 0.2`. Write `math.isclose(0.1 * 3, 0.3)`, which is `True`, or compare `Fraction(1, 10) * 3 == Fraction(3, 10)` exactly.

</details>

Next: [📓 Act: record what you measured and what you can explain](#act).

<a id="act"></a>
## 📓 Act: record what you measured and what you can explain

Write a log entry in `work/day0/math_foundations_4a_chance_to_cross_entropy/log.md`, using the [research log format](../code/research/research_log_template.md). Record:

- **Date** and **question**: the Do block's question, in your own words.
- **Prediction**: the shrink factor and the mean error at 100 000 rolls, exactly as you wrote them before running.
- **Result**: your measured factor, the mean error at 100 000 rolls, and the spread (smallest and largest error) at each size.
- **Prediction score**: write `Prediction score: hit`, `near` or `miss`. Hit: your factor was within a factor of 2 of the measured one. Near: right direction (error shrank) but further off. Miss: you predicted no shrinking, or growth.
- **Surprise**: one sentence on anything you did not expect, such as a seed that stayed far from 1/6.
- **Next**: one experiment you would run next.

Then write three sentences, aloud first and then in `work/day0/math_foundations_4a_chance_to_cross_entropy/abstract.md`, that use the words of this lesson precisely: one about a conditional probability (name the group after the bar), one about cross-entropy (name the world and the belief), and one about perplexity (name the units of the loss you exponentiated).

**Done when** this prints PASS (it fails until you have run the experiment and scored your prediction):

```bash
test -s work/day0/math_foundations_4a_chance_to_cross_entropy/frequency_error.txt && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/math_foundations_4a_chance_to_cross_entropy/log.md && echo "math4a done-when: PASS"
```

**Submit for critique.** Render the fixed [critique prompt](../code/research/critique_prompt.md) with your files and paste it, with the [research rubric](../code/research/rubric.md), into Claude or Codex. Ask it to check, separately, whether your prediction was recorded before the result, whether your analysis separates evidence (five seeds) from proof, and whether your three sentences use the terms correctly. Record what you accept, what you dispute with evidence, and your next step.

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math_foundations_4a_chance_to_cross_entropy/log.md ABSTRACT=work/day0/math_foundations_4a_chance_to_cross_entropy/abstract.md RAW=work/day0/math_foundations_4a_chance_to_cross_entropy/frequency_error.txt RESULTS=work/day0/math_foundations_4a_chance_to_cross_entropy/frequency_error.txt > work/day0/math_foundations_4a_chance_to_cross_entropy/critique_prompt.txt
```

Open questions this lesson leaves:

- Why does the error shrink like one over the square root of the number of trials? [Math 4 items 19 and 20](00_math_foundations_4_probability_statistics_information.md#lln) prove it.
- Why is cross-entropy never smaller than entropy? [Math 4 item 28](00_math_foundations_4_probability_statistics_information.md#kl) proves Gibbs' inequality ([Sources](#sources), item 14, states it).
- How does the gradient of the cross-entropy loss with respect to the scores come out as "probability minus target"? [Math 4 item 27](00_math_foundations_4_probability_statistics_information.md#cross_entropy) and [Chapter 16](16_probability_and_information_theory.md) derive it.

## ✅ Check yourself

These questions mix the units. Answer each on paper before opening its solution.

1. Three fair, independent coins are tossed. What is the probability of at least one head? Use "not".
2. In a group of 1 000 emails, 100 are spam. A filter flags 95 of the spam emails and 45 of the others. A flagged email arrives. What is the probability it is spam?
3. A model gives scores $1.0, 1.0, 1.0$ to three words. What does softmax give, what is the loss in nats if the first word is correct, and what is the perplexity?
4. World $p=(0.75,0.25)$, belief $q=(0.5,0.5)$. Find $H(p,q)$ in bits.
5. A loss is 2 bits per word. What is the perplexity? Convert the loss to nats.

<details><summary>Worked solutions: open after your attempts</summary>

1. There are $2^3=8$ equally likely outcomes. "No head" is only (T, T, T), so $P(\text{no head})=1/8$. "At least one head" is "not no head": $1-1/8=7/8$.
2. Restrict to the flagged emails: $95+45=140$. Among them, 95 are spam. $P(\text{spam}\mid\text{flagged})=95/140=19/28\approx0.68$. The group after the bar is "flagged", not "spam".
3. Equal scores give equal probabilities: $1/3$ each. Loss $=\ln3\approx1.0986$ nats. Perplexity $=\exp(\ln3)=3$: three equally likely choices, as the uniform check predicts.
4. Each belief surprise is $\log_22=1$ bit, so $H(p,q)=0.75\times1+0.25\times1=1$ bit, whatever $p$ is.
5. Perplexity $=2^2=4$. In nats, $2\times\ln2\approx1.386$; and $\exp(1.386)\approx4$ gives the same perplexity.

</details>

## Return routes

Continue with [Math 4](00_math_foundations_4_probability_statistics_information.md). Its items 1 to 6 ([events](00_math_foundations_4_probability_statistics_information.md#events), [counting](00_math_foundations_4_probability_statistics_information.md#counting), [conditioning](00_math_foundations_4_probability_statistics_information.md#conditional), [Bayes](00_math_foundations_4_probability_statistics_information.md#bayes), [independence](00_math_foundations_4_probability_statistics_information.md#independence), [random variables](00_math_foundations_4_probability_statistics_information.md#random_variables)) formalise units 4A.1 to 4A.12. Items 9 and 11 ([expectation](00_math_foundations_4_probability_statistics_information.md#expectation), [variance](00_math_foundations_4_probability_statistics_information.md#variance)) formalise 4A.14 and 4A.15. Items 26, 27 and 30 ([entropy](00_math_foundations_4_probability_statistics_information.md#entropy), [cross-entropy](00_math_foundations_4_probability_statistics_information.md#cross_entropy), [softmax](00_math_foundations_4_probability_statistics_information.md#max_entropy)) formalise 4A.17 to 4A.27. For logarithms in more depth, read [Math 1D](00_math_foundations_1d_exponents_and_logarithms.md). For how these ideas train a Transformer, read [Chapter 2](02_math_from_zero.md) and then [Chapter 16](16_probability_and_information_theory.md).

<a id="sources"></a>
## Sources

All URLs were opened on 2026-12-08 (accessed 2026-12-08). The Python pages are the 3.13 documentation, because the project runs Python 3.13.5. The PyTorch pages are the 2.15 documentation, because the project runs PyTorch 2.15.0. The NumPy pages are the v2.5 manual. Every number printed by a program in this lesson comes from the program, not from these sources.

**Primary sources**

1. *The Python Standard Library: `random`*, Python Software Foundation, <https://docs.python.org/3.13/library/random.html>. Used for: the Mersenne Twister core generator, which is deterministic and extensively tested; reuse of a seed; `randint` includes both ends; `choices` draws with replacement by relative weights (Do block, 4A.7, 4A.8, 4A.13, 4A.19).
2. *The Python Standard Library: `math`*, Python Software Foundation, <https://docs.python.org/3.13/library/math.html>. Used for: `log` with one argument is the natural logarithm; `log2`, `log10`, `exp`, `e`, `sqrt`; return values are floats; `isclose` and its default relative tolerance `1e-09`; `ValueError` for `log(0.0)` (4A.15, 4A.16, 4A.20, 4A.21, 4A.28, 4A.29).
3. *The Python Standard Library: `fractions`*, Python Software Foundation, <https://docs.python.org/3.13/library/fractions.html>. Used for: a `Fraction` is kept in lowest terms (4A.4 to 4A.15, 4A.30).
4. *The Python Standard Library: Built-in Functions*, <https://docs.python.org/3.13/library/functions.html>, and *What's New in Python 3.12*, <https://docs.python.org/3.13/whatsnew/3.12.html>, Python Software Foundation. Used for: `print`, `len`, `sorted`, `zip`, `max`, `round`, `float`; the change of `sum` for floats in Python 3.12 (Neumaier summation) (4A.1, 4A.11 to 4A.13, 4A.17, 4A.30).
5. *The Python Tutorial*, Python Software Foundation: [An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html) (quotes, positions from 0, negative positions, slices, `**`, `/` and `//`; 4A.1, 4A.2, 4A.11, 4A.20); [Errors and Exceptions](https://docs.python.org/3.13/tutorial/errors.html) (the last line of a traceback, `try` and `except`; 4A.29); [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html) (binary fractions, 0.1 has no exact binary form, `math.isclose`, `fractions`; 4A.4, 4A.16, 4A.28, 4A.30).
6. *The Python Language and Library Reference*, Python Software Foundation: [Built-in Types](https://docs.python.org/3.13/library/stdtypes.html) (`range` excludes its stop value, chained comparisons, `and` and `or`, slices, `count`, `append`, `dict.get`, `dict.values`; 4A.2, 4A.5, 4A.6, 4A.12, 4A.13, 4A.28); [Format Specification Mini-Language](https://docs.python.org/3.13/library/string.html) (`<`, `>`, width, `.4f`; 4A.7, 4A.18, 4A.22); [Lexical analysis](https://docs.python.org/3.13/reference/lexical_analysis.html) (f-strings; `_` for an unused variable; 4A.5, 4A.7); [Command line and environment](https://docs.python.org/3.13/using/cmdline.html) (`-B`, `-c`; the run instructions, 4A.29).
7. *NumPy v2.5 Manual*, NumPy Developers: [Random `Generator`](https://numpy.org/doc/stable/reference/random/generator.html) (the default bit generator is PCG64; Python's `random` uses the Mersenne Twister; 4A.8); [`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) (partial pairwise summation; 4A.30).
8. *PyTorch 2.15 documentation*, The PyTorch Foundation: [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) and [`torch.nn.functional.cross_entropy`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html) (the input holds unnormalized logits; the formula is the log of a softmax; the default reduction is the mean; 4A.21, 4A.25, 4A.29); [`torch.log`](https://docs.pytorch.org/docs/2.15/generated/torch.log.html) (natural logarithm; 4A.21, 4A.29); [`torch.clamp`](https://docs.pytorch.org/docs/2.15/generated/torch.clamp.html) (4A.29); [`torch.Tensor`](https://docs.pytorch.org/docs/2.15/tensors.html) (the default type is `torch.float32`; `item()`; 4A.25).
9. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762v7, 2023 (first version 2017). Read in the repository copy, [paper/attention_is_all_you_need.txt](../paper/README.md). Section 3.4: a linear layer and softmax give the next-token probabilities. Section 5.1: the vocabulary holds tokens, not whole words (4A.17, 4A.19).
10. Geoffrey Hinton, Oriol Vinyals and Jeff Dean, "Distilling the Knowledge in a Neural Network", arXiv:1503.02531, 2015, <https://arxiv.org/abs/1503.02531> (PDF: <https://arxiv.org/pdf/1503.02531>). Section 2: the softmax with a temperature $T$; $T$ is normally 1 and a higher $T$ gives a softer distribution (4A.18).
11. C. E. Shannon, "A Mathematical Theory of Communication", *The Bell System Technical Journal*, vol. 27, pp. 379–423 and 623–656, 1948; corrected reprint, <https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf>. Used for: the bit as the base-2 unit (a word that Shannon credits to J. W. Tukey); the entropy $H=-\sum p_i\log p_i$; $H=0$ only for a certain outcome; $H$ is largest when all $p_i$ are equal (4A.22, 4A.23).
12. David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *ACM Computing Surveys*, March 1991; reprint, <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html>. Used for: IEEE 754 single precision has a 24-bit significand and double precision has 53 bits. The "about 7 significant digits" of 4A.25 is $24\times\log_{10}2\approx7.2$ (4A.25, 4A.30).
13. *OpenMP Application Programming Interface, Version 5.0*, OpenMP Architecture Review Board, November 2018, <https://www.openmp.org/spec-html/5.0/openmpse50.html> (`OMP_NUM_THREADS`). `man tee` and `man mkdir`, GNU coreutils 9.7, local pages (`tee`; `mkdir -p`; the Do block).
14. David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), <https://www.inference.org.uk/mackay/itila/book.html>; full text, <https://www.inference.org.uk/itprnn/book.pdf>. Section 2.4: the Shannon information content $\log_2(1/P(x))$ in bits (this lesson's "surprise") and entropy as its average. Section 2.6: the Kullback–Leibler divergence and Gibbs' inequality, $D_{KL}(P\|Q)\ge0$ with equality only if $P=Q$. The book also names the nat as the unit for natural logarithms (4A.21 to 4A.24, the Act block).
15. Charles M. Grinstead and J. Laurie Snell, *Introduction to Probability*, 2nd edition (American Mathematical Society, 2003; free version of 4 July 2006), <https://math.dartmouth.edu/~prob/prob/prob.pdf>. Used for: sample space and random variable (Section 1.2); independence and Bayes' formula (Chapter 4); expected value and variance (Chapter 6); the Law of Large Numbers (Chapter 8) and the Central Limit Theorem (Chapter 9) (Do block, 4A.1 to 4A.15).
16. Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft of 19 August 2026, <https://web.stanford.edu/~jurafsky/slp3/>. [Chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf): perplexity as the inverse probability of the text, normalized by the number of words; perplexity as a weighted average branching factor; perplexity $=2^{H}$; the cross-entropy is never below the entropy. [Chapter 7](https://web.stanford.edu/~jurafsky/slp3/7.pdf): temperature sampling divides the scores by a temperature before the softmax (4A.18, 4A.19, 4A.24, 4A.27).

**Secondary sources to expand with**

- Grinstead and Snell, *Introduction to Probability* (item 15): a free first university text. It adds simulation exercises, counting methods and proofs for units 4A.1 to 4A.15.
- MacKay, *Information Theory, Inference, and Learning Algorithms* (item 14), Chapters 2 and 4: it adds worked exercises on entropy and shows why the information content measures compressed length.
- Jurafsky and Martin, *Speech and Language Processing* (item 16), Chapters 3 and 7: it adds how perplexity is used to evaluate real language models, and the top-k and top-p sampling methods.
- Thomas M. Cover and Joy A. Thomas, *Elements of Information Theory*, 2nd edition (Wiley, 2006), ISBN 978-0-471-24195-9, <https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959>: the standard graduate text. It adds full proofs for entropy, relative entropy and cross-entropy. Only the publisher's page was opened today, not the book text.
- Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic" (item 12): it adds the rounding rules behind 4A.30.

**Unverified claims**

- The original paper for the KL divergence (S. Kullback and R. A. Leibler, "On Information and Sufficiency", *The Annals of Mathematical Statistics*, 1951) could not be opened today; the Project Euclid page returned no content. The lesson uses only the name, which item 14 supports.
- The online GNU coreutils manual returned HTTP 429 today. The `tee` and `mkdir -p` sentences were checked against the local manual pages only.
- The exact rolls for seeds 42 and 7 (4A.8) and the other seeded outputs were produced on Python 3.13.5. The `random` documentation guarantees a stable sequence across versions only for `random.random()`, so another Python version can print other rolls (unverified on other versions).
- "Language-model tools use temperature" (4A.18) is supported by items 10 and 16. No product documentation was opened.

Next: [Math Foundations 4: Probability, statistics and information →](00_math_foundations_4_probability_statistics_information.md)
