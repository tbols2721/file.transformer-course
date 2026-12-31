# Math 4B: Statistics for experiments, one idea at a time

> **Level:** 101. Assumes [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md): probability as a share, a seed, simulation, expected value, variance and standard deviation of a known distribution. Assumes square roots from [Arithmetic 1A](00_math_foundations_1a_arithmetic.md#roots) and running one command in a terminal.
> **Goal:** Take two lists of scores from two training methods and say honestly whether one beat the other: compute a mean, a standard deviation, a standard error, a confidence interval, a paired comparison and an exact test in plain Python, and write one results sentence with a number, an interval, n and the test used.
> **Code:** [stats_steps.py](../code/math/stats_steps.py) and [tests](../code/math/test_math_stats_steps.py). · notebook: [notebooks/nb00m_4b_statistics_for_experiments.ipynb](../notebooks/nb00m_4b_statistics_for_experiments.ipynb)
> **Time:** Eight to twelve short sittings, two units each, with paper beside you (my estimate).

[Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) ended with a loss for one prediction. A real experiment gives you many numbers: one score per training run, or one right-or-wrong mark per test question. This lesson teaches what to do with those numbers. It is the slow bridge into three chapters that move fast: [Chapter 42](42_evaluation.md) (standard errors, bootstrap and Wilson intervals for an evaluation), [Chapter 47](47_how_research_works.md) (seeds and paired comparisons in a real learning-rate study) and [Chapter 63](63_evaluating_research_claims.md) (sign test, McNemar's test, Bonferroni, Holm, effect size and power). The definitions, the symbols and several worked numbers here are the same as theirs, so those chapters will read as a second pass.

One small experiment runs through the whole lesson. Two training methods, A and B, are each run eight times. Each run is scored on the same 200 test questions. Unit 4B.1 runs it for real on your machine. Every later unit asks one more question of those sixteen numbers. The last unit writes the sentence that reports them. Then unit 4B.20 does something a single small study cannot do: it runs 3 200 more seeds and shows how much the first eight overstated the result.

**How each unit is built.** Every unit has the same seven parts, in the same order as in Math 4A:

1. **Plain words.** The idea in everyday language, before any symbol.
2. **Say it aloud.** Exactly how to speak the idea, the notation and the Python.
3. **How to think.** The questions to ask yourself, in order.
4. **Worked by hand.** A small example with every step written out. Do it on paper too.
5. **Python, line by line.** Plain loops first, then the standard library, then NumPy or SciPy as a cross-check. You predict the output, then run it. The real output is pasted under a **[run here]** label.
6. **Common mistake.** A tempting error and how to catch it.
7. **Check yourself.** One question with a worked solution. Write your answer before you open the solution.

**How to run the programs.** Open a terminal in the repository folder. Each unit's program is stored inside [stats_steps.py](../code/math/stats_steps.py). The command under each program runs exactly that program:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit mean
```

`OMP_NUM_THREADS=4` limits the processor threads. `.venv/bin/python` is the project's Python. `-B` stops Python from writing cache files. `--unit mean` chooses the program of unit 4B.2; `--unit all` runs every unit in order, in about two seconds. Nothing in this lesson downloads data or writes files, except the experiment in the 🔬 Do block, which you save yourself.

**Labels.** **[run here]** marks output produced on a laptop CPU by the command shown. **[from docs]** marks a statement about how a Python, NumPy or SciPy function behaves; the link goes to the official page that says so. I opened every linked page on 2026-12-08. The python.org pages describe Python 3.15.3; this project runs Python 3.13.5, and every such statement was also checked by running the code here. The full list is in [Sources](#sources).

**Two sets of numbers.** The hand examples use five small invented scores, 70, 74, 68, 77 and 71, so that the arithmetic stays short. The Python examples use the real scores that unit 4B.1 measures. When a number comes from a simulation, the text says so and gives the seed.

> **Mental model:** One number from one run is a draw from a spread of possible numbers. Statistics is the craft of estimating that spread from the few draws you have, and of refusing to claim more than the spread allows.

## Reading route

One list of numbers

- [4B.1 A measurement, and why repeating it gives a different number](#u-measurement)
- [4B.2 The mean, by hand and in a loop](#u-mean)
- [4B.3 Deviation: how far each number is from the mean](#u-deviation)
- [4B.4 Variance and standard deviation of a list](#u-variance)
- [4B.5 Dividing by n or by n − 1, shown by simulation](#u-n-minus-1)

How sure is the mean?

- [4B.6 The standard error of the mean, and why it shrinks like 1/√n](#u-standard-error)
- [4B.7 A confidence interval: what the 95% means](#u-interval)
- [4B.8 Checking coverage by simulation](#u-coverage)

Right-or-wrong data

- [4B.9 A proportion: accuracy as k correct out of n](#u-proportion)
- [4B.10 Near 0 and 1 the normal interval fails; the Wilson interval](#u-wilson)

Resampling

- [4B.11 The bootstrap by hand with five numbers](#u-bootstrap-hand)
- [4B.12 The bootstrap in a loop, and the percentile interval](#u-bootstrap)

Comparing two methods

- [4B.13 Paired and unpaired comparisons](#u-paired)
- [4B.14 A hypothesis test in plain words: the exact sign test](#u-sign-test)
- [4B.15 McNemar's test: two models on the same questions](#u-mcnemar)
- [4B.16 What p < 0.05 does not mean](#u-p-meaning)

Many tests, small effects, few seeds

- [4B.17 Many tests: the chance of a false alarm, and Bonferroni](#u-family)
- [4B.18 Holm's method, line by line](#u-holm)
- [4B.19 Effect size is not significance](#u-effect-size)
- [4B.20 Power: how many seeds are enough](#u-power)
- [4B.21 One honest results sentence](#u-sentence)

## 🔬 Do: does the "95%" interval really contain the truth 95% of the time?

Read this block now, write your prediction, and run the experiment after unit 4B.8. Unit 4B.8 shows one sample size; do not use it to revise your prediction.

**Question.** A common recipe for an error bar is "mean plus or minus 1.96 standard errors". It is called a 95% interval. Suppose you only have n runs. For n = 3, 5, 10, 30 and 100, in what share of repeated experiments does that interval contain the true mean?

**Hypotheses.** (H1) The recipe delivers its label: about 95% at every n. (H2) The recipe is too narrow when n is small: the share is clearly below 95% for small n and approaches 95% as n grows. (H3) The recipe is too wide when n is small: the share is above 95%.

**Prediction: ____** (write it in your log before continuing). Write two numbers: the share for n = 3 and the share for n = 30.

**Design.** The variable you change is n, the number of runs in one experiment. You keep fixed the world the runs come from (a normal distribution with true mean 70 and standard deviation 5, drawn by `random.gauss`), the recipe (mean ± 1.96 × standard error) and the number of simulated experiments per cell (4 000). The metric is coverage: the share of the 4 000 intervals that contain 70. The variance source is the simulation seed: five seeds, 0 to 4, give five independent estimates of each coverage. Report the mean coverage over the five seeds, and the smallest and largest as the spread.

**[run here]** (under one second on a laptop CPU)

```bash
mkdir -p work/day0/math_foundations_4b_statistics_for_experiments
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --experiment --seeds 0 1 2 3 4 | tee work/day0/math_foundations_4b_statistics_for_experiments/coverage.txt
```

`mkdir -p` creates your lesson folder under `work/` if it does not exist. `tee` prints the table and also saves it to the file named after it.

**Analysis.** Read the summary rows. For each n, compare the mean coverage with 0.95. Then look at the spread: if the largest coverage over five seeds is still below 0.95, the shortfall is not seed luck.

**What would change your mind.** If the coverage at n = 3 is within one point of 0.95 (between 0.94 and 0.96), H2 is wrong for this recipe and H1 survives. If any row is above 0.96, H3 has support. If the five seeds at one n disagree by more than two points, the simulation is too small to decide; raise the number of experiments before you conclude.

**What this does not show.** The simulated runs are normal and independent. Real scores can be skewed, can share a lucky data split, or can come from seeds that were chosen after looking. The table measures one recipe in one clean world. The reason for the shortfall, and its standard repair, are in unit 4B.8.

<details><summary>Author's reference results [run here]. Open only after you have scored your prediction.</summary>

Seeds 0 to 4 (summary rows; the full output is in the evidence folder):

```
  n  mean_coverage  min     max     target
  3  0.8094         0.8043  0.8135  0.9500
  5  0.8794         0.8762  0.8845  0.9500
 10  0.9178         0.9130  0.9247  0.9500
 30  0.9384         0.9330  0.9427  0.9500
100  0.9456         0.9413  0.9520  0.9500
```

With three runs, the "95%" interval contained the true mean in about 81% of experiments, and all five seeds agree to within one point. The coverage rises towards 0.95 as n grows, which is H2. At n = 100 the spread (0.9413 to 0.9520) includes 0.95. Evidence: `runs/math_stats_20261208/experiment_seeds0-4.txt`.

</details>

<a id="u-measurement"></a>
## 4B.1 A measurement, and why repeating it gives a different number

> **Mental model:** A training run is a recipe plus a seed. Same recipe, different seed, different score.

**Plain words.** A **measurement** is one number you get by doing a fixed procedure once. Here the procedure is: train a small model, then count how many of 200 test questions it answers correctly. A training procedure makes random choices: where the weights start, and in what order it sees the training examples. A **seed** is the whole number that fixes those choices ([Math 4A unit 8](00_math_foundations_4a_chance_to_cross_entropy.md#u-seed)). The same seed gives the same choices and so the same score. A different seed gives different choices and, usually, a different score. Nothing about the method changed. The spread of scores across seeds is called **seed-to-seed variation**. One score from one seed cannot tell you how large that variation is.

**Say it aloud.** "Seed 0 scored 132 of 200." Say the seed, the count and the total. Do not say "the method scores 66%" from one run; say "one run of the method scored 66%".

**How to think.**

1. What exactly was done once? (One training run, one count on 200 questions.)
2. What in it is random? (Starting weights and example order. Here the data are fixed.)
3. What fixes the randomness? (The seed.)
4. If I repeat with the same seed, do I get the same number? If not, something else is random, and I must find it before going on.
5. If I repeat with other seeds, how far apart are the numbers? The rest of the lesson answers this with one number, the standard deviation.

**Worked by hand.** You cannot train a model by hand in a sitting, but you can do the bookkeeping. Suppose five runs of one method score 70, 74, 68, 77 and 71 questions right out of 100. Smallest: 68. Largest: 77. Range: $77-68=9$ questions. No single one of these five is "the" score of the method. These five numbers are the hand example for the next six units.

**Python, line by line.** The model is a perceptron: it keeps three weights, computes `w[0] * x + w[1] * y + w[2]` for a point, and answers by the sign of that number (Rosenblatt 1958, in [Sources](#sources)). You do not need to understand the model to follow the lesson. You need to see where the seed enters. Unit `measurement`:

```python
import random

def make_points(count, seed):
    rng = random.Random(seed)
    points = []
    for _ in range(count):
        x = rng.uniform(-1, 1)
        y = rng.uniform(-1, 1)
        label = 1 if x + y > 0 else -1
        if rng.random() < 0.15:
            label = -label
        points.append((x, y, label))
    return points

def train_and_test(seed, tail, train_points, test_points):
    rng = random.Random(seed)
    w = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)]
    order = list(range(len(train_points)))
    rng.shuffle(order)
    history = []
    for i in order:
        x, y, label = train_points[i]
        if (w[0] * x + w[1] * y + w[2]) * label <= 0:
            w = [w[0] + 0.5 * label * x, w[1] + 0.5 * label * y, w[2] + 0.5 * label]
        history.append(w)
    w = [0.0, 0.0, 0.0]
    for old in history[-tail:]:
        w = [w[0] + old[0] / tail, w[1] + old[1] / tail, w[2] + old[2] / tail]
    correct = 0
    for x, y, label in test_points:
        if (w[0] * x + w[1] * y + w[2]) * label > 0:
            correct = correct + 1
    return correct

train_points = make_points(200, 2026)
test_points = make_points(200, 1208)
for seed in [0, 1, 2, 3, 4, 5, 6, 7, 0]:
    correct = train_and_test(seed, 10, train_points, test_points)
    print(f"seed {seed}: {correct} of {len(test_points)} correct = {correct / len(test_points):.3f}")
```

- `make_points(count, seed)` builds a list of labelled points. The true rule is "label 1 if `x + y > 0`, else −1". Then 15 points in 100, on average, get the wrong label on purpose (`rng.random() < 0.15`), so a predictor that knows the clean rule has expected accuracy 85% on fresh labelled questions. Each label is flipped independently. A finite test score can still be 100%; memorizing a fixed labelled set is a different task.
- `random.Random(seed)` makes a private random-number generator that starts from `seed`. Two generators with the same seed give the same numbers, and separate generators do not share state. ([`random.Random`](https://docs.python.org/3/library/random.html#random.Random) [from docs])
- `rng.uniform(-1, 1)` returns a random decimal number between −1 and 1. ([`random.uniform`](https://docs.python.org/3/library/random.html#random.uniform) [from docs]) `rng.random()` returns one between 0 and 1, never 1 itself. ([`random.random`](https://docs.python.org/3/library/random.html#random.random) [from docs])
- In `train_and_test`, the seed does two things: `w = [rng.uniform(-1, 1), ...]` sets the three starting weights, and `rng.shuffle(order)` puts the training examples in a random order, in place. ([`random.shuffle`](https://docs.python.org/3/library/random.html#random.shuffle) [from docs])
- The `for i in order` loop is the training. When the model's answer has the wrong sign (`... * label <= 0`), the weights move towards the right answer. `history.append(w)` remembers the weights after every example.
- `history[-tail:]` is the last `tail` entries of the list. The loop under it averages them. Method A uses `tail = 10`. Method B, from unit 4B.13 on, uses `tail = 20`. That is the only difference between the methods.
- The last loop counts the test points whose answer has the right sign.
- The two data sets use fixed seeds, 2026 and 1208, so every run trains on the same 200 points and is tested on the same 200 questions. Only the training seed changes.
- The seed list ends with a second `0`. That line is the check in step 4 above.

**Predict first.** Will the two `seed 0` lines be identical? Will any two different seeds give the same count? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit measurement
```

```text
seed 0: 132 of 200 correct = 0.660
seed 1: 133 of 200 correct = 0.665
seed 2: 115 of 200 correct = 0.575
seed 3: 152 of 200 correct = 0.760
seed 4: 144 of 200 correct = 0.720
seed 5: 93 of 200 correct = 0.465
seed 6: 149 of 200 correct = 0.745
seed 7: 111 of 200 correct = 0.555
seed 0: 132 of 200 correct = 0.660
```

The two `seed 0` lines agree: the procedure is reproducible. Python promises this across versions only for the basic `random()` method: it "will continue to produce the same sequence when the compatible seeder is given the same seed". ([`Notes on Reproducibility`](https://docs.python.org/3/library/random.html#notes-on-reproducibility) [from docs]) Other methods, such as `shuffle`, may change between Python versions, so write the Python version beside the seed when you record a run. These outputs come from Python 3.13.5. The eight different seeds give eight different counts, from 93 to 152 of 200. That is a range of 59 questions, or 29.5 accuracy points, from the seed alone. The eight counts, `[132, 133, 115, 152, 144, 93, 149, 111]`, are the data for the units that follow.

Published work shows the same thing at full scale. Bouthillier and co-authors measured that "variance due to data sampling, parameter initialization and hyperparameter choice impact markedly the results" of machine-learning benchmarks (2021, in [Sources](#sources)). Reimers and Gurevych concluded that "reporting a single performance score is insufficient to compare non-deterministic approaches" (2017).

**Common mistake.** Running once and reporting the number as the method's score. Catch it by asking: "what would this number be with seed 1?" If you cannot answer, you have one draw, not a result. A second mistake is repeating with the same seed and calling the identical numbers "stable". They are identical because nothing random changed.

**Check yourself.** A colleague reports "method X: 152 of 200" from the table above, because seed 3 was the best run. What is wrong, and what should be reported instead?

<details><summary>Worked solution: open after your attempt</summary>

Seed 3 is the largest of eight draws. Choosing the best seed after looking reports the luck of the draw as if it were the method. The other seven runs of the same method scored between 93 and 149. Report all eight counts, or their mean with a measure of spread and the number of seeds (units 4B.2 to 4B.7). If one number must be shown, it is the mean, 128.625 of 200, not the maximum.

</details>

Next: [4B.2 The mean, by hand and in a loop](#u-mean).

<a id="u-mean"></a>
## 4B.2 The mean, by hand and in a loop

> **Mental model:** The mean is the total shared out equally: add everything, divide by how many.

**Plain words.** The **mean** of a list of numbers is their sum divided by how many numbers there are. If every run had scored the same and the total stayed the same, each would have scored the mean. The count of numbers is called **n**. The mean of a list you measured is called the **sample mean**, because your runs are a sample: a few draws out of all the runs you could have made.

**Say it aloud.** $\bar x=\dfrac{x_1+x_2+\cdots+x_n}{n}$ is read "x bar equals x one plus x two, and so on up to x n, all divided by n". The bar over the x means "the mean of the x values". The short form $\bar x=\frac1n\sum_{i=1}^{n}x_i$ is read "x bar equals one over n times the sum, for i from one to n, of x i". In Python, `total / n` is read "total divided by n".

**How to think.**

1. How many numbers are there? That is n. Count them; do not guess.
2. Add them. Keep a running total and check it once.
3. Divide the total by n.
4. Sanity check: the mean must lie between the smallest and the largest number.
5. Keep the unit. A mean of counts out of 200 is still "questions out of 200".

**Worked by hand.** Scores 70, 74, 68, 77, 71. Count: $n=5$. Running total: $70$; $70+74=144$; $144+68=212$; $212+77=289$; $289+71=360$. Mean: $360/5=72$. Check: 72 lies between 68 and 77.

**Python, line by line.** Unit `mean`:

```python
import statistics
import numpy as np
scores = [132, 133, 115, 152, 144, 93, 149, 111]
total = 0
for score in scores:
    total = total + score
    print("add", score, "-> running total", total)
n = len(scores)
mean = total / n
print("n =", n, " total =", total, " mean =", mean)
print("statistics.mean:", statistics.mean(scores))
print("statistics.fmean:", statistics.fmean(scores))
print("numpy:", np.mean(scores))
print("as a share of 200 questions:", mean / 200)
```

- `total = 0` starts the running total at zero.
- The `for` loop takes each score in turn and adds it. The `print` inside the loop shows the running total, as you wrote it by hand.
- `len(scores)` counts the entries. `total / n` divides.
- `statistics.mean(scores)` does the same job. It returns "the sample arithmetic mean of data". ([`statistics.mean`](https://docs.python.org/3/library/statistics.html#statistics.mean) [from docs])
- `statistics.fmean(scores)` first converts the data to floats; it "runs faster than the mean() function and it always returns a float". ([`statistics.fmean`](https://docs.python.org/3/library/statistics.html#statistics.fmean) [from docs])
- `np.mean(scores)` is NumPy's version: "Compute the arithmetic mean along the specified axis." ([`numpy.mean`](https://numpy.org/doc/stable/reference/generated/numpy.mean.html) [from docs])
- The last line divides by 200 to turn "questions right" into a share.

**Predict first.** The eight scores are 132, 133, 115, 152, 144, 93, 149, 111. Estimate the mean by eye before you add. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit mean
```

```text
add 132 -> running total 132
add 133 -> running total 265
add 115 -> running total 380
add 152 -> running total 532
add 144 -> running total 676
add 93 -> running total 769
add 149 -> running total 918
add 111 -> running total 1029
n = 8  total = 1029  mean = 128.625
statistics.mean: 128.625
statistics.fmean: 128.625
numpy: 128.625
as a share of 200 questions: 0.643125
```

All four routes give 128.625 questions, which is 64.3% of 200. No run scored 128.625; the mean is a summary, not a run.

**Common mistake.** Dividing by the wrong count, for example by 200 (the number of questions) instead of 8 (the number of runs). Catch it with step 4: $1029/200\approx5.1$ is far below the smallest score, 93, so it cannot be the mean of the scores.

**Check yourself.** Four runs score 64, 70, 61 and 69. Find n, the total and the mean, and do the sanity check.

<details><summary>Worked solution: open after your attempt</summary>

$n=4$. Total: $64+70=134$; $134+61=195$; $195+69=264$. Mean: $264/4=66$. Check: 66 lies between 61 and 70.

</details>

Next: [4B.3 Deviation: how far each number is from the mean](#u-deviation).

<a id="u-deviation"></a>
## 4B.3 Deviation: how far each number is from the mean

> **Mental model:** A deviation is a signed distance from the mean. The deviations of any list add to zero.

**Plain words.** The **deviation** of a number is that number minus the mean of its list. It is positive when the number is above the mean and negative when it is below. Deviations tell you how the numbers are scattered around their centre. They have one fixed property: added together, they give exactly zero. The amounts above the mean and the amounts below it balance. That is what "the mean is the balance point" says.

**Say it aloud.** $d_i=x_i-\bar x$ is read "d i equals x i minus x bar": the deviation of the i-th number is that number minus the mean. "Seed 5 is 35.6 questions below the mean."

**How to think.**

1. Compute the mean first.
2. Subtract the mean from each number. Keep the sign.
3. Add the deviations. If the sum is not zero (or a tiny rounding amount), the mean or a subtraction is wrong.

**Worked by hand.** Scores 70, 74, 68, 77, 71, mean 72. Deviations: $70-72=-2$; $74-72=2$; $68-72=-4$; $77-72=5$; $71-72=-1$. Sum: $-2+2-4+5-1=0$. Why always zero: the sum of the deviations is (sum of the numbers) minus (n times the mean), and n times the mean is the sum of the numbers. Here $360-5\times72=0$.

**Python, line by line.** Unit `deviation`:

```python
scores = [132, 133, 115, 152, 144, 93, 149, 111]
mean = sum(scores) / len(scores)
total = 0.0
for score in scores:
    deviation = score - mean
    total = total + deviation
    side = "above" if deviation > 0 else "below"
    print(f"{score} - {mean} = {deviation:+.3f}  ({side} the mean)")
print("sum of the deviations:", total)
```

- `sum(scores)` adds the list; you wrote that loop yourself in unit 4B.2, so the built-in is used from now on.
- `deviation = score - mean` is the signed distance.
- `"above" if deviation > 0 else "below"` picks one of two words. It is an `if` written on one line.
- `{deviation:+.3f}` prints the number with a sign and three decimals.

**Predict first.** Which seed has the largest deviation in size, and is it positive or negative? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit deviation
```

```text
132 - 128.625 = +3.375  (above the mean)
133 - 128.625 = +4.375  (above the mean)
115 - 128.625 = -13.625  (below the mean)
152 - 128.625 = +23.375  (above the mean)
144 - 128.625 = +15.375  (above the mean)
93 - 128.625 = -35.625  (below the mean)
149 - 128.625 = +20.375  (above the mean)
111 - 128.625 = -17.625  (below the mean)
sum of the deviations: 0.0
```

Five runs are above the mean and three are below. The three below are further away, and the balance is exact: the sum is 0.0.

**Common mistake.** Using the sum of the deviations, or their mean, as a measure of spread. It is zero for every list, however scattered. Catch it by trying a list that is clearly spread out, such as 0 and 100: mean 50, deviations −50 and 50, sum 0. To measure spread, the signs must go. The next unit removes them by squaring.

**Check yourself.** Four runs score 64, 70, 61 and 69 (mean 66, from the last check). Find the four deviations and confirm their sum.

<details><summary>Worked solution: open after your attempt</summary>

$64-66=-2$; $70-66=4$; $61-66=-5$; $69-66=3$. Sum: $-2+4-5+3=0$.

</details>

Next: [4B.4 Variance and standard deviation of a list](#u-variance).

<a id="u-variance"></a>
## 4B.4 Variance and standard deviation of a list

> **Mental model:** Square the deviations, average them, take the square root. The result is a typical distance from the mean, in the original units.

**Plain words.** [Math 4A unit 15](00_math_foundations_4a_chance_to_cross_entropy.md#u-variance) found the variance of a die from its known probabilities. Here there are no known probabilities, only a list of measured numbers. The recipe is the same in spirit. Square each deviation, so that every term is positive. Add the squares. Divide by a count to get a kind of average: the **variance**. Take the square root to return to the original units: the **standard deviation**, written **SD**. There are two choices of count. Dividing by n gives the variance *of this list*. Dividing by n − 1 gives an estimate of the variance *of the wider population the list was drawn from*. Unit 4B.5 shows why they differ. For experiments you almost always want the second, called the **sample variance**, and its square root, the **sample standard deviation**. Both need at least two observations, $n\ge2$: with one observation, the divisor n − 1 is zero.

**Say it aloud.** $s^2=\dfrac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2$ is read "s squared equals one over n minus one, times the sum of the squared deviations". $s=\sqrt{s^2}$ is read "s, the sample standard deviation, is the square root of the sample variance". When you report it: "the standard deviation across eight seeds was 20.7 questions".

**How to think.**

1. Mean first, then deviations (units 4B.2 and 4B.3).
2. Square each deviation. A square is never negative.
3. Add the squares. This is the **sum of squared deviations**.
4. Decide the divisor: n − 1 if the list is a sample and you want to describe the wider population; n if the list is the entire population.
5. Take the square root. Check the size: the SD should be smaller than the range and larger than zero unless all numbers are equal.

**Worked by hand.** Scores 70, 74, 68, 77, 71. Deviations: −2, 2, −4, 5, −1. Squares: 4, 4, 16, 25, 1. Sum of squares: $4+4+16+25+1=50$. Divide by $n=5$: variance 10, SD $\sqrt{10}\approx3.162$. Divide by $n-1=4$: sample variance 12.5, sample SD $\sqrt{12.5}\approx3.536$. Check: both are below the range, 9.

**Python, line by line.** Unit `variance`:

```python
import math
import statistics
import numpy as np
scores = [132, 133, 115, 152, 144, 93, 149, 111]
n = len(scores)
mean = sum(scores) / n
sum_of_squares = 0.0
for score in scores:
    deviation = score - mean
    sum_of_squares = sum_of_squares + deviation * deviation
print("sum of squared deviations:", sum_of_squares)
print("divide by n     =", n, "->", sum_of_squares / n, " SD", round(math.sqrt(sum_of_squares / n), 3))
print("divide by n - 1 =", n - 1, "->", round(sum_of_squares / (n - 1), 3), " SD", round(math.sqrt(sum_of_squares / (n - 1)), 3))
print("statistics.pvariance, pstdev:", statistics.pvariance(scores), round(statistics.pstdev(scores), 3))
print("statistics.variance, stdev:  ", round(statistics.variance(scores), 3), round(statistics.stdev(scores), 3))
print("numpy ddof=0, ddof=1:", np.var(scores), round(float(np.var(scores, ddof=1)), 3))
```

- The loop adds `deviation * deviation`, the square, to a running sum.
- `math.sqrt` returns the square root. ([`math.sqrt`](https://docs.python.org/3/library/math.html#math.sqrt) [from docs])
- `round(x, 3)` shows three decimals. It rounds for display only; the stored value is unchanged.
- `statistics.pvariance` returns "the population variance", the divide-by-n version, and `statistics.pstdev` its square root. ([`statistics.pvariance`](https://docs.python.org/3/library/statistics.html#statistics.pvariance) [from docs])
- `statistics.variance` returns "the sample variance s² with Bessel's correction, also known as variance with N-1 degrees of freedom", and `statistics.stdev` its square root. ([`statistics.variance`](https://docs.python.org/3/library/statistics.html#statistics.variance) [from docs]) "Bessel's correction" is the name for dividing by n − 1.
- NumPy uses one function with a switch: "the divisor used in the calculation is N - ddof", and "By default ddof is zero". ([`numpy.var`](https://numpy.org/doc/stable/reference/generated/numpy.var.html) [from docs]) So `np.var(x)` divides by n and `np.var(x, ddof=1)` divides by n − 1.

**Predict first.** Will the divide-by-n − 1 variance be larger or smaller than the divide-by-n one? By what factor, with n = 8? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit variance
```

```text
sum of squared deviations: 2993.875
divide by n     = 8 -> 374.234375  SD 19.345
divide by n - 1 = 7 -> 427.696  SD 20.681
statistics.pvariance, pstdev: 374.234375 19.345
statistics.variance, stdev:   427.696 20.681
numpy ddof=0, ddof=1: 374.234375 427.696
```

The loop, the `statistics` module and NumPy agree. The sample SD is 20.681 questions, about 10.3 accuracy points. Read it as: "a typical run of method A lands about 21 questions from the mean of the runs".

**Common mistake.** Calling `np.std(scores)` and reporting it as the sample standard deviation. NumPy's default divides by n, and `statistics.stdev` divides by n − 1, so the two libraries disagree unless you pass `ddof=1`. Catch it by testing any function on the list `[0, 2]`: divide-by-n gives SD 1.0, divide-by-(n − 1) gives $\sqrt2\approx1.414$.

**Check yourself.** Four runs score 64, 70, 61, 69 (deviations −2, 4, −5, 3). Find the sum of squared deviations, both variances and the sample SD.

<details><summary>Worked solution: open after your attempt</summary>

Squares: 4, 16, 25, 9. Sum: 54. Divide by 4: variance 13.5. Divide by 3: sample variance 18. Sample SD: $\sqrt{18}\approx4.243$.

</details>

Next: [4B.5 Dividing by n or by n − 1, shown by simulation](#u-n-minus-1).

<a id="u-n-minus-1"></a>
## 4B.5 Dividing by n or by n − 1, shown by simulation

> **Mental model:** A sample hugs its own mean more closely than it hugs the true mean. Dividing by n − 1 repays exactly that shortfall, on average.

**Plain words.** You want the variance of the **population**: all the runs you could ever make. You only have a sample. You do not know the true mean, so you measure deviations from the sample mean instead. But the sample mean is the point that sits closest to these particular numbers; it was computed from them. Deviations measured from it are, on average, a little too small. So the sum of squares is a little too small, and dividing it by n gives a variance that is too small on average. Dividing by the smaller number n − 1 makes the answer larger by just the right amount. An estimate that is right on average is called **unbiased**. This unit shows the claim two ways: by listing every possible sample of a tiny population, and by simulation.

**Say it aloud.** "Dividing by n underestimates the population variance by the factor n minus one over n. Dividing by n minus one is unbiased." For n = 5: "four fifths".

**How to think.**

1. Is my list the whole population, or a sample from something larger? Eight seeds out of all possible seeds is a sample.
2. If it is a sample, I measured deviations from the sample mean. Unit 4B.3 showed that these deviations sum to zero. Once n − 1 deviations are known, the last must equal minus their sum. That is why only n − 1 deviations can vary freely: estimating the mean has spent one piece of information. Divide by n − 1.
3. How much does it matter? The two answers differ by the factor n/(n − 1). For n = 3 that is 1.5. For n = 100 it is 1.01. It matters most when runs are few, which is common when each run is expensive.

**Worked by hand.** A tiny population: a coin that shows 0 or 2, each with probability one half. Its true mean is 1. Its true variance is $\tfrac12(0-1)^2+\tfrac12(2-1)^2=1$. Draw a sample of $n=2$. There are four equally likely samples. For each, find the sample mean, the sum of squared deviations from that mean, and both variances:

| sample | sample mean | sum of squares | divide by n = 2 | divide by n − 1 = 1 |
|---|---|---|---|---|
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 2 | 1 | $1+1=2$ | 1 | 2 |
| 2, 0 | 1 | $1+1=2$ | 1 | 2 |
| 2, 2 | 2 | 0 | 0 | 0 |

Average of the divide-by-n column: $(0+1+1+0)/4=0.5$. That is half the true variance: the factor $(n-1)/n=1/2$. Average of the divide-by-(n − 1) column: $(0+2+2+0)/4=1$. That equals the true variance. No single sample gives the right answer, but the second column is right on average.

**Python, line by line.** Unit `n-minus-1`:

```python
import random
random.seed(0)
true_variance = 5.0 * 5.0
n = 5
experiments = 20000
total_n = 0.0
total_n_minus_1 = 0.0
for _ in range(experiments):
    sample = []
    for _ in range(n):
        sample.append(random.gauss(70, 5))
    mean = sum(sample) / n
    sum_of_squares = 0.0
    for value in sample:
        sum_of_squares = sum_of_squares + (value - mean) ** 2
    total_n = total_n + sum_of_squares / n
    total_n_minus_1 = total_n_minus_1 + sum_of_squares / (n - 1)
print("true variance:", true_variance)
print("average of 'divide by n':    ", round(total_n / experiments, 2))
print("average of 'divide by n - 1':", round(total_n_minus_1 / experiments, 2))
print("(n - 1) / n times the true variance:", (n - 1) / n * true_variance)
```

- `random.seed(0)` fixes the stream of random numbers, so your output matches the one below. ([`random.seed`](https://docs.python.org/3/library/random.html#random.seed) [from docs])
- `random.gauss(70, 5)` draws one number from a normal (bell-shaped) distribution: "mu is the mean, and sigma is the standard deviation". ([`random.gauss`](https://docs.python.org/3/library/random.html#random.gauss) [from docs]) So the true variance is $5\times5=25$.
- The inner loop draws a sample of five numbers. The next lines compute that sample's mean and sum of squares, as in unit 4B.4. `** 2` means "squared".
- `total_n` and `total_n_minus_1` add up the two kinds of variance over 20 000 samples. Dividing by `experiments` gives their averages.

**Predict first.** The true variance is 25 and n = 5. What will the average of the divide-by-n variances be? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit n-minus-1
```

```text
true variance: 25.0
average of 'divide by n':     19.9
average of 'divide by n - 1': 24.88
(n - 1) / n times the true variance: 20.0
```

Dividing by n averages 19.9, close to $\tfrac45\times25=20$. Dividing by n − 1 averages 24.88, close to 25. The simulation is evidence; the table above is a complete count for one tiny case; the general proof is in [Math 4 item 22](00_math_foundations_4_probability_statistics_information.md#estimation).

One caution. The sample *variance* is unbiased, but its square root, the sample SD, is still a little low on average. NumPy's documentation says of the n − 1 version: "The resulting estimate of the standard deviation is still biased, but less than it would have been without the correction." ([`numpy.std`](https://numpy.org/doc/stable/reference/generated/numpy.std.html) [from docs]) The convention is to use it anyway and say that you did.

**Common mistake.** Believing that n − 1 makes each sample's variance correct. It does not: in the table, the n − 1 column reads 0, 2, 2, 0 when the truth is 1. "Unbiased" is a statement about the average over many samples. Catch the confusion by asking "right for this sample, or right on average?".

**Check yourself.** With n = 3 runs, your divide-by-n variance is 8. What is the divide-by-(n − 1) variance of the same data? By what factor does dividing by n underestimate, on average?

<details><summary>Worked solution: open after your attempt</summary>

The sum of squares is $8\times3=24$. Dividing by $n-1=2$ gives 12. On average, dividing by n gives $(n-1)/n=2/3$ of the population variance, so it underestimates by one third.

</details>

Next: [4B.6 The standard error of the mean](#u-standard-error).

<a id="u-standard-error"></a>
## 4B.6 The standard error of the mean, and why it shrinks like 1/√n

> **Mental model:** The SD says how much one run wobbles. The standard error says how much the mean of n runs wobbles. It is the SD divided by the square root of n.

**Plain words.** If you repeated the *whole* eight-run experiment with eight fresh seeds, you would get a different mean. So the mean is itself a number with a spread. The standard deviation of that spread is called the **standard error of the mean**, written **SE**. The mean of several runs wobbles less than a single run, because high and low runs partly cancel. For independent runs the rule is exact: the SE equals the SD of one run divided by $\sqrt n$. **Independent** means that knowing one run's result tells you nothing about another's ([Math 4A unit 10](00_math_foundations_4a_chance_to_cross_entropy.md#u-independence)); runs with different seeds and nothing else shared are treated as independent. In practice you do not know the true SD, so you put the sample SD, $s$, in its place.

**Say it aloud.** $\mathrm{SE}=\dfrac{s}{\sqrt n}$ is read "the standard error equals s over the square root of n". Report: "mean 128.6, standard error 7.3, n equals 8". Never say only "plus or minus 7.3": say which quantity the 7.3 is.

**How to think.**

1. Which spread am I describing: single runs (SD) or the mean of n runs (SE)?
2. Are the runs independent? If they share something random (the same lucky data split, say), the rule gives an SE that is too small.
3. Compute $s$, divide by $\sqrt n$.
4. To halve the SE I need four times the runs, because $\sqrt4=2$. To cut it tenfold I need a hundred times the runs.

**Worked by hand.** First the reason, in three steps. Call the variance of one run $\sigma^2$ ("sigma squared").

- *Step 1: variances of independent quantities add.* Take the coin from unit 4B.5 (values 0 or 2, variance 1). The sum of two independent tosses is 0, 2, 2 or 4, equally likely. Its mean is 2. Its variance is $\tfrac14\big((0-2)^2+0+0+(4-2)^2\big)=\tfrac14(4+4)=2=1+1$. So the sum of n independent runs has variance $n\sigma^2$. (The general statement is [Math 4 item 12](00_math_foundations_4_probability_statistics_information.md#covariance).)
- *Step 2: dividing a quantity by n divides its variance by $n^2$.* Dividing every value by n divides every deviation by n, so every squared deviation by $n^2$.
- *Step 3: the mean is the sum divided by n.* Its variance is $n\sigma^2/n^2=\sigma^2/n$. Its standard deviation is the square root: $\sigma/\sqrt n$.

Check with the coin: the means of the four samples in unit 4B.5 are 0, 1, 1, 2. Their variance is $\tfrac14(1+0+0+1)=\tfrac12=\sigma^2/n=1/2$.

Now the numbers. Scores 70, 74, 68, 77, 71 have $s\approx3.536$ and $n=5$. $\sqrt5\approx2.236$. $\mathrm{SE}=\sqrt{12.5/5}\approx1.581$ questions.

**Python, line by line.** Unit `standard-error`:

```python
import math
import random
import statistics
random.seed(0)
sigma = 5.0
print(" n   SD of 5000 sample means   sigma / sqrt(n)")
for n in [4, 16, 64, 256]:
    means = []
    for _ in range(5000):
        total = 0.0
        for _ in range(n):
            total = total + random.gauss(70, sigma)
        means.append(total / n)
    print(f"{n:>3}   {statistics.pstdev(means):.3f}                     {sigma / math.sqrt(n):.3f}")
scores = [132, 133, 115, 152, 144, 93, 149, 111]
se = statistics.stdev(scores) / math.sqrt(len(scores))
print("standard error of the mean of the eight runs:", round(se, 3))
```

- For each n, the middle loop runs 5 000 pretend experiments. Each draws n numbers with true SD 5 and stores their mean.
- `statistics.pstdev(means)` is the standard deviation of those 5 000 means: the measured wobble of the mean. ([`statistics.pstdev`](https://docs.python.org/3/library/statistics.html#statistics.pstdev) [from docs])
- `sigma / math.sqrt(n)` is the rule's prediction.
- The last three lines apply the rule to the eight real scores, with the sample SD in place of the unknown true SD.

**Predict first.** From n = 4 to n = 16 the number of runs quadruples. What happens to the SD of the means? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit standard-error
```

```text
 n   SD of 5000 sample means   sigma / sqrt(n)
  4   2.476                     2.500
 16   1.266                     1.250
 64   0.626                     0.625
256   0.308                     0.312
standard error of the mean of the eight runs: 7.312
```

The measured values are close to the predictions, with simulation error. The predicted wobble halves each time n quadruples; the measured wobble only approximately follows that rule. For the eight real runs, the SE is $s/\sqrt8\approx7.312$ questions, rounded to three decimal places from the unrounded sample SD. This is the same square-root law that Math 4A's Do block measured for a frequency.

**Common mistake.** Reporting the SE and calling it the SD, or the reverse. They answer different questions and differ by the factor $\sqrt n$. An SE makes results look tighter the more runs you add; an SD does not shrink with n. Catch it by writing the name beside every "±". A second mistake: counting things that are not independent. Two hundred test questions scored by *one* trained model are not 200 independent training runs.

**Check yourself.** Four runs have sample SD 4.243 (from the last check in unit 4B.4). Find the SE of their mean. How many runs would give half that SE, if the SD stays the same?

<details><summary>Worked solution: open after your attempt</summary>

Using the unrounded SD, $\mathrm{SE}=\sqrt{18}/\sqrt4\approx2.121$, to three decimal places. Half of that needs $\sqrt n$ twice as large, so n four times as large: 16 runs.

</details>

Next: [4B.7 A confidence interval: what the 95% means](#u-interval).

<a id="u-interval"></a>
## 4B.7 A confidence interval: what the 95% means

> **Mental model:** A confidence interval is a net thrown by a fixed recipe. "95%" describes how often the recipe's net catches the truth, over many throws. It does not describe this one net.

**Plain words.** The **true mean** is the mean you would get from endlessly many runs. You cannot measure it. A **confidence interval** is a range computed from your sample by a fixed recipe, designed so that, if you repeated the whole experiment many times and built a range each time, a stated share of those ranges would contain the true mean. That share is the **confidence level**; 95% is the usual choice. The common recipe is: mean, plus and minus a multiplier times the standard error. For 95% the multiplier from the normal (bell) curve is 1.96. It is used because the mean of many independent runs is distributed close to a normal curve (the central limit theorem, [Math 4 item 20](00_math_foundations_4_probability_statistics_information.md#clt)), and in a normal curve 95% of the area lies within 1.96 standard deviations of the centre. This recipe is called the **normal-approximation interval**.

What the 95% means, in exact words: *"If I repeated this whole experiment many times, and each time built an interval by this recipe, about 95% of those intervals would contain the true mean."*

What it does **not** mean:

- Not "there is a 95% probability that the true mean lies between 114.3 and 143.0". Once computed, this interval either contains the true mean or it does not. NIST's handbook says it this way: "The interval computed from a given sample either contains the true mean or it does not. Instead, the level of confidence is associated with the method of calculating the interval" (NIST/SEMATECH e-Handbook §1.3.5.2, in [Sources](#sources)).
- Not "95% of runs fall inside the interval". The interval is about the mean, not about single runs. Five of the eight runs of unit 4B.1 lie outside it.
- Not "the next experiment's mean has a 95% chance of falling inside it".

The idea of an interval judged by the long-run success of its recipe is Neyman's (1937, in [Sources](#sources)).

**Say it aloud.** $\bar x\pm1.96\,\mathrm{SE}$ is read "x bar plus or minus one point nine six standard errors". Report: "mean 128.6 of 200, 95% confidence interval 114.3 to 143.0, normal approximation, n equals 8 seeds". Name the recipe; the next unit shows that it matters.

**How to think.**

1. What quantity is the interval about? (The true mean over seeds, for this data and this method.)
2. What are the mean and the SE? (Units 4B.2 and 4B.6.)
3. Which multiplier, and why? (1.96 for the normal approximation at 95%.)
4. Half-width = multiplier × SE. Lower end = mean − half-width. Upper end = mean + half-width.
5. Say the sentence in exact words before you write it down.

**Worked by hand.** Scores 70, 74, 68, 77, 71: mean 72, SE 1.581. Half-width: $1.96\times1.581\approx3.10$. Interval: $72-3.10=68.90$ to $72+3.10=75.10$.

**Python, line by line.** Unit `interval`:

```python
import math
import statistics
from statistics import NormalDist
scores = [132, 133, 115, 152, 144, 93, 149, 111]
n = len(scores)
mean = statistics.fmean(scores)
sd = statistics.stdev(scores)
se = sd / math.sqrt(n)
z = NormalDist().inv_cdf(0.975)
half_width = z * se
print("mean =", mean, " SD =", round(sd, 3), " SE =", round(se, 3))
print("z for 95% =", round(z, 4))
print("half-width = z * SE =", round(half_width, 2))
print("interval:", round(mean - half_width, 2), "to", round(mean + half_width, 2))
print("as a share of 200:", round((mean - half_width) / 200, 3), "to", round((mean + half_width) / 200, 3))
```

- `NormalDist()` is the standard normal curve, with mean 0 and standard deviation 1. ([`statistics.NormalDist`](https://docs.python.org/3/library/statistics.html#statistics.NormalDist) [from docs])
- `.inv_cdf(0.975)` "finds the value x of the random variable X such that the probability of the variable being less than or equal to that value equals the given probability p". ([`statistics.NormalDist.inv_cdf`](https://docs.python.org/3/library/statistics.html#statistics.NormalDist.inv_cdf) [from docs]) Why 0.975 and not 0.95: a 95% middle leaves 5% outside, split into 2.5% in each tail. The point with 97.5% below it has 2.5% above it.
- The remaining lines are step 4.

**Predict first.** The mean is 128.625 and the SE is 7.312. Roughly how wide will the interval be? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit interval
```

```text
mean = 128.625  SD = 20.681  SE = 7.312
z for 95% = 1.96
half-width = z * SE = 14.33
interval: 114.29 to 142.96
as a share of 200: 0.571 to 0.715
```

The interval is 114.29 to 142.96 questions, or 57.1% to 71.5% accuracy. It is wide: with eight runs that scatter this much, the mean is known only to within about seven points either way.

**Common mistake.** Saying "we are 95% sure the true value is in this range" as a statement of probability about this one range. Catch it by rewording until the sentence is about the recipe and repeated experiments. A second mistake: showing error bars without saying whether they are SD, SE or a 95% interval. For n = 8 these three are 20.7, 7.3 and 14.3 on each side.

**Check yourself.** Four runs: mean 66, SE 2.121. Build the normal-approximation 95% interval and state in exact words what the 95% refers to.

<details><summary>Worked solution: open after your attempt</summary>

Half-width: $1.96\times2.121\approx4.16$. Interval: 61.84 to 70.16. "If I repeated the four-run experiment many times and built an interval this way each time, about 95% of the intervals would contain the true mean." (Unit 4B.8 shows that with only four runs this recipe delivers less than its label.)

</details>

Next: [4B.8 Checking coverage by simulation](#u-coverage).

<a id="u-coverage"></a>
## 4B.8 Checking coverage by simulation

> **Mental model:** An interval recipe makes a promise about repeated experiments. A simulation can repeat the experiment ten thousand times and count whether the promise holds.

**Plain words.** The **coverage** of an interval recipe is the share of repeated experiments in which its interval contains the true value. A recipe labelled 95% should have coverage 0.95. You cannot check this with real runs, because you never know the true mean. In a simulation you choose the true mean yourself, so you can count. The count shows a fact that matters for every small experiment: with few runs, "mean ± 1.96 SE" covers less often than 95%. The reason is that the SE is itself computed from the sample, through $s$. With few runs, $s$ is often too small by luck, the interval comes out too short, and it misses. The repair is a larger multiplier, taken from **Student's t distribution** instead of the normal curve. The multiplier depends on n − 1, called the **degrees of freedom**: the same n − 1 as in unit 4B.5. The t distribution was published by W. S. Gosset under the name "Student" (1908, in [Sources](#sources)); NIST's handbook gives the interval as the mean plus or minus $t\,s/\sqrt N$ (§1.3.5.2).

| runs n | degrees of freedom n − 1 | 95% multiplier |
|---|---|---|
| 3 | 2 | 4.303 |
| 5 | 4 | 2.776 |
| 8 | 7 | 2.365 |
| 30 | 29 | 2.045 |
| very many | very many | 1.960 |

The multipliers in this table come from `scipy.stats.t.ppf(0.975, n - 1)`, run here. The t interval is exact when single runs follow a normal curve, and a good approximation in many other cases; it is still an assumption, and you should name it.

**Say it aloud.** "With eight runs I use the t multiplier for seven degrees of freedom, two point three six five, not one point nine six." "The coverage of the z interval at n equals 8 was about ninety-one percent."

**How to think.**

1. What is the true value in this simulation? (I set it: 70.)
2. One experiment: draw n numbers, build the interval, ask "does it contain 70?".
3. Repeat many times. Coverage = (number of yes) / (number of experiments).
4. Compare with the label. Below the label means the recipe is too narrow.
5. For my real data: is n small (below about 30)? Then use the t multiplier.

**Worked by hand.** Scores 70, 74, 68, 77, 71: mean 72, SE 1.581, $n=5$, so 4 degrees of freedom and multiplier 2.776. Half-width: $2.776\times1.581\approx4.39$. The t interval is $72-4.39=67.61$ to $72+4.39=76.39$. The z interval in unit 4B.7 was 68.90 to 75.10. The t interval is wider by the factor $2.776/1.96\approx1.42$.

**Python, line by line.** Unit `coverage`:

```python
import math
import random
import statistics
from scipy import stats
random.seed(0)
true_mean = 70.0
for n, multiplier, name in [(8, 1.96, "z = 1.960"),
                            (8, stats.t.ppf(0.975, 7), "t = 2.365"),
                            (100, 1.96, "z = 1.960")]:
    covered = 0
    experiments = 10000
    for _ in range(experiments):
        sample = [random.gauss(true_mean, 5) for _ in range(n)]
        mean = statistics.fmean(sample)
        se = statistics.stdev(sample) / math.sqrt(n)
        if mean - multiplier * se <= true_mean <= mean + multiplier * se:
            covered = covered + 1
    print(f"n = {n:>3}, {name}: {covered} of {experiments} intervals contain the true mean = {covered / experiments:.3f}")
```

- The outer loop tries three recipes: n = 8 with 1.96, n = 8 with the t multiplier, and n = 100 with 1.96.
- `stats.t.ppf(0.975, 7)` is SciPy's Student t: `ppf` is the "Percent point function (inverse of cdf — percentiles)", so this is the point with 97.5% of a 7-degree t curve below it. ([`scipy.stats.t`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html) [from docs])
- `[random.gauss(true_mean, 5) for _ in range(n)]` is a **list comprehension**: a loop written inside square brackets that builds a list. It draws the n runs of one pretend experiment.
- The `if` line asks whether the interval, from `mean - multiplier * se` to `mean + multiplier * se`, contains the truth.

**Predict first.** For n = 8 with multiplier 1.96, guess the coverage. Is it above or below 0.95? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit coverage
```

```text
n =   8, z = 1.960: 9090 of 10000 intervals contain the true mean = 0.909
n =   8, t = 2.365: 9523 of 10000 intervals contain the true mean = 0.952
n = 100, z = 1.960: 9474 of 10000 intervals contain the true mean = 0.947
```

With eight runs, the 1.96 recipe covered the truth in 9 090 of 10 000 experiments: 90.9%, not 95%. One "95%" interval in eleven missed, instead of one in twenty. The t multiplier restored the promise: 95.2%. With 100 runs the two multipliers are nearly equal and 1.96 gives 94.7%. The 🔬 Do block repeats this for five sample sizes and five seeds.

*Is 90.9% seed luck?* No, and for normal data you can say so without a simulation. The interval $\bar x\pm1.96\,s/\sqrt n$ contains the true mean $\mu$ exactly when $|\bar x-\mu|\le1.96\,s/\sqrt n$. Divide both sides by $s/\sqrt n$: the condition is $|T|\le1.96$, where $T=(\bar x-\mu)/(s/\sqrt n)$ ("the distance of the sample mean from the truth, counted in estimated standard errors"). For independent normal runs, $T$ follows Student's t distribution with $n-1$ degrees of freedom; that is the result Gosset published. So the coverage of the 1.96 recipe is the share of that t curve between −1.96 and 1.96. SciPy gives it as `1 - 2 * stats.t.sf(1.96, n - 1)` (`sf` is the upper-tail area): 0.8109 for n = 3, 0.8784 for n = 5, 0.9092 for n = 8, 0.9403 for n = 30 and 0.9472 for n = 100 (computed for this review; `runs/review_20261208/review-new4/check_stats_a.txt`). The simulated 0.909 above and the Do block's reference table agree with these to the second decimal. The same argument shows why the t multiplier repairs the recipe: the exact t quantile leaves 95% of the 7-degree t curve between its negative and positive values; 2.365 is that quantile rounded to three decimal places.

![One hundred simulated eight-run experiments. Each vertical bar is one interval, mean plus or minus 1.96 standard errors. Six bars, drawn in red, do not cross the dashed line at the true mean 70.](figures/math4b_coverage.png)

The figure shows 100 such intervals (seed 0). Each bar is one experiment's net. Six of the hundred miss the line. A bar misses when its centre (the sample mean) landed far from 70, or when it is short because $s$ came out small by luck, or both.

So for the real eight runs of method A, the honest interval is $128.625\pm2.365\times7.312$: 111.3 to 145.9 questions.

**Common mistake.** Using 1.96 (or "±2 SE") with three or five seeds. Catch it by looking up the t multiplier whenever n is below 30. With three seeds the multiplier is 4.303, more than twice 1.96.

**Check yourself.** Four runs: mean 66, SE 2.121. The 95% t multiplier for 3 degrees of freedom is 3.182. Build the t interval and compare its width with the z interval 61.84 to 70.16.

<details><summary>Worked solution: open after your attempt</summary>

Half-width: $3.182\times2.121\approx6.75$. Interval: 59.25 to 72.75. Its width is 13.5; the z interval's width is 8.32. The z interval is too narrow for four runs by the factor $3.182/1.96\approx1.62$.

</details>

Next: [4B.9 A proportion: accuracy as k correct out of n](#u-proportion).

<a id="u-proportion"></a>
## 4B.9 A proportion: accuracy as k correct out of n

> **Mental model:** Accuracy is the mean of a list of ones and zeros. Its standard error needs only the accuracy itself and the number of questions.

**Plain words.** Until now the numbers were scores of whole runs, and the uncertainty came from the seed. Now look inside one run. A single trained model answers n test questions. Mark each answer 1 if right and 0 if wrong. The **proportion** correct, also called the accuracy, is the number right, k, divided by n. It is the mean of the list of ones and zeros. The uncertainty here has a different source: the test questions are a sample from all the questions you could have asked. A different sample of 200 questions would give a slightly different accuracy for the same model. For a list of ones and zeros the variance has a short form. If the share of ones is $\hat p$ ("p hat"), the divide-by-n variance is exactly $\hat p(1-\hat p)$. For independent questions with the same true probability p of a right answer, the true variance of one mark is p(1 − p). Replacing the unknown p with the observed $\hat p$ gives the **plug-in estimate** of the standard error, $\sqrt{\hat p(1-\hat p)/n}$. This is the formula in [Chapter 42](42_evaluation.md), section "Accuracy, standard error and a worked example".

This uses the divide-by-n variance of the marks. If we instead use the sample variance from unit 4B.4, it is $s^2=n\hat p(1-\hat p)/(n-1)$, and $s/\sqrt n=\sqrt{\hat p(1-\hat p)/(n-1)}$ for n ≥ 2. These are different SE estimates; this unit uses the plug-in version throughout. Correcting the variance does not make its square root unbiased (unit 4B.5).

In this unit, n is the number of *questions*, not the number of seeds. Always say which.

**Say it aloud.** $\hat p=k/n$ is read "p hat equals k over n": the hat means "estimated from the sample". $\mathrm{SE}=\sqrt{\hat p(1-\hat p)/n}$ is read "the standard error is the square root of p hat times one minus p hat, over n". "132 of 200, 66%, standard error 3.3 points."

**How to think.**

1. What is one unit here? (One test question, answered by one fixed model.)
2. k right out of n: $\hat p=k/n$.
3. Variance of a 0/1 list: $\hat p(1-\hat p)$. It is largest, 0.25, at $\hat p=0.5$, and zero at 0 or 1.
4. SE: divide by n, take the square root.
5. Normal interval: $\hat p\pm1.96\,\mathrm{SE}$. Then check that both ends are between 0 and 1. If not, go to unit 4B.10.
6. Which uncertainty is this? Question sampling only. It says nothing about what another seed would do.

**Worked by hand.** The example of [Chapter 42](42_evaluation.md): 50 right out of 100. $\hat p=50/100=0.5$. Variance: $0.5\times0.5=0.25$. Divide by n: $0.25/100=0.0025$. Square root: $\mathrm{SE}=0.05$, five accuracy points. Half-width: $1.96\times0.05=0.098$. Interval: 0.402 to 0.598. Why the variance is $\hat p(1-\hat p)$: with a share $\hat p$ of ones, the mean is $\hat p$. Each one has deviation $1-\hat p$; each zero has deviation $-\hat p$. The average squared deviation is $\hat p(1-\hat p)^2+(1-\hat p)\hat p^2=\hat p(1-\hat p)\big((1-\hat p)+\hat p\big)=\hat p(1-\hat p)$.

**Python, line by line.** Unit `proportion`:

```python
import math
import statistics
k = 132
n = 200
p_hat = k / n
answers = [1] * k + [0] * (n - k)
print("p_hat = k / n =", p_hat)
print("mean of the 0/1 list:", statistics.fmean(answers))
print("variance of the 0/1 list:", round(statistics.pvariance(answers), 6), " p_hat * (1 - p_hat):", round(p_hat * (1 - p_hat), 6))
se = math.sqrt(p_hat * (1 - p_hat) / n)
print("SE = sqrt(p_hat * (1 - p_hat) / n) =", round(se, 4))
low = p_hat - 1.96 * se
high = p_hat + 1.96 * se
print("normal 95% interval:", round(low, 3), "to", round(high, 3))
print("in questions out of 200:", round(low * n, 1), "to", round(high * n, 1))
```

- `[1] * k + [0] * (n - k)` builds the list of marks: k ones followed by n − k zeros. The order does not matter for a mean or a variance.
- `statistics.fmean(answers)` shows that the accuracy is a mean.
- `statistics.pvariance(answers)` is the divide-by-n variance of the marks; the line prints it beside $\hat p(1-\hat p)$.
- The last lines are steps 4 and 5, then the interval converted back to questions.

**Predict first.** Seed 0 of method A scored 132 of 200. Guess the standard error in accuracy points. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit proportion
```

```text
p_hat = k / n = 0.66
mean of the 0/1 list: 0.66
variance of the 0/1 list: 0.2244  p_hat * (1 - p_hat): 0.2244
SE = sqrt(p_hat * (1 - p_hat) / n) = 0.0335
normal 95% interval: 0.594 to 0.726
in questions out of 200: 118.9 to 145.1
```

The seed-0 model's accuracy is 0.66 with standard error 0.0335: about 3.3 points from question sampling. Compare with unit 4B.4: the standard deviation across *seeds* was 20.7 questions, about 10.3 points. In this experiment the seed moves the score about three times as much as the choice of questions does. A complete report needs both sources named.

**Common mistake.** Treating the question-sampling SE as the whole uncertainty. "66% ± 3.3" from one seed hides the ten-point seed-to-seed spread. Catch it by asking "what was resampled: questions, seeds or both?". A second mistake: using this formula on a number that is not a mean of independent 0/1 marks. [Chapter 63](63_evaluating_research_claims.md) warns that you cannot apply it to a BLEU score, and that tokens in one sentence are not independent items.

**Check yourself.** A model answers 90 of 100 questions correctly. Find $\hat p$, the SE and the normal 95% interval.

<details><summary>Worked solution: open after your attempt</summary>

$\hat p=0.9$. Variance: $0.9\times0.1=0.09$. $0.09/100=0.0009$. $\mathrm{SE}=\sqrt{0.0009}=0.03$. Half-width: $1.96\times0.03=0.0588$. Interval: 0.8412 to 0.9588. The SE is smaller than at $\hat p=0.5$ (0.05), because the marks are less mixed.

</details>

Next: [4B.10 Near 0 and 1 the normal interval fails; the Wilson interval](#u-wilson).

<a id="u-wilson"></a>
## 4B.10 Near 0 and 1 the normal interval fails; the Wilson interval

> **Mental model:** The normal interval trusts $\hat p$ twice: as the centre and inside the standard error. Near 0 or 1 that trust breaks. Wilson's interval asks instead which true accuracies are compatible with what you saw.

**Plain words.** The normal interval of unit 4B.9 fails in three visible ways when the accuracy is near 0 or 1, or when n is small. First, it can stick out past 1 or below 0, which no accuracy can do. Second, when every answer is right (or every answer is wrong), $\hat p(1-\hat p)=0$, so the interval has width zero: it claims perfect certainty from, say, 20 questions. Third, its coverage can be far below its label. The **Wilson interval** repairs all three. It was published by Edwin B. Wilson in 1927. NIST's handbook presents it as "the Wilson method for calculating confidence intervals for proportions (introduced by Wilson (1927), recommended by Brown, Cai and DasGupta (2001) and Agresti and Coull (1998))" (§7.2.4.1). Brown, Cai and DasGupta's study of the normal interval's "erratic behavior" recommends "the Wilson interval or the equal-tailed Jeffreys prior interval for small n". All four works are in [Sources](#sources). [Chapter 42](42_evaluation.md) uses the same formula in `wilson_ci`.

The idea. The normal interval computes the SE at $\hat p$. Wilson's interval asks a different question: for which true accuracies $p$ would my observed $\hat p$ be within $z$ standard errors, *with the standard error computed at that* $p$? Written out, that is every $p$ with $|\hat p-p|\le z\sqrt{p(1-p)/n}$. Solving this for $p$ (it is a quadratic equation; [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) covers them) gives a centre and a half-width:

$$\text{centre}=\frac{\hat p+\dfrac{z^2}{2n}}{1+\dfrac{z^2}{n}},\qquad \text{half-width}=\frac{z}{1+\dfrac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.$$

*Where the two formulas come from, step by step.* The boundary of the set is where the two sides are equal: $|\hat p-p|=z\sqrt{p(1-p)/n}$.

1. Square both sides, which removes the absolute value and the root: $(\hat p-p)^2=\dfrac{z^2}{n}\,p(1-p)$.
2. Multiply out. Left: $\hat p^2-2\hat p\,p+p^2$. Right: $\dfrac{z^2}{n}p-\dfrac{z^2}{n}p^2$.
3. Move everything to the left and collect by powers of the unknown $p$: $\left(1+\dfrac{z^2}{n}\right)p^2-\left(2\hat p+\dfrac{z^2}{n}\right)p+\hat p^2=0$. This has the form $ap^2+bp+c=0$ with $a=1+\dfrac{z^2}{n}$, $b=-\left(2\hat p+\dfrac{z^2}{n}\right)$ and $c=\hat p^2$.
4. The quadratic formula gives the two solutions $p=\dfrac{-b\pm\sqrt{b^2-4ac}}{2a}$. The first part, $\dfrac{-b}{2a}=\dfrac{2\hat p+z^2/n}{2(1+z^2/n)}=\dfrac{\hat p+z^2/(2n)}{1+z^2/n}$, is the centre.
5. Under the root: $b^2-4ac=4\hat p^2+\dfrac{4\hat p z^2}{n}+\dfrac{z^4}{n^2}-4\hat p^2-\dfrac{4\hat p^2z^2}{n}=4z^2\left(\dfrac{\hat p(1-\hat p)}{n}+\dfrac{z^2}{4n^2}\right)$. The two $4\hat p^2$ terms cancel, and $\hat p-\hat p^2=\hat p(1-\hat p)$.
6. Its square root is $2z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}$. Divided by $2a$, the 2 cancels and the half-width formula appears.

The two solutions are the two ends of the interval; every $p$ between them satisfies the inequality. A numeric check for 19 of 20 (my own, `runs/review_20261208/review-new4/check_stats_c.txt`): the two roots of the quadratic are 0.7639 and 0.9911, the Wilson ends printed below.

**Say it aloud.** "The Wilson centre is p hat plus z squared over two n, all over one plus z squared over n." "The centre is pulled from p hat towards one half." "19 of 20: Wilson 95% interval 76% to 99%."

**How to think.**

1. Is $\hat p$ near 0 or 1, or is n small? Then do not use the normal interval. (Wilson is the better default everywhere; it is not perfect, as the note after the output says.)
2. Compute three small pieces first: $z^2$, $z^2/n$, and the denominator $1+z^2/n$.
3. Centre: add $z^2/(2n)$ to $\hat p$, divide by the denominator. Notice it moves towards 0.5.
4. Half-width: inside the root, the usual $\hat p(1-\hat p)/n$ plus the extra $z^2/(4n^2)$. The extra term keeps the width above zero even when $\hat p$ is 0 or 1.
5. Interval: centre ± half-width. Both ends always lie between 0 and 1.

**Worked by hand.** 50 right out of 100, $z=1.96$ ([Chapter 42](42_evaluation.md)'s example, so you can compare).

- $z^2=1.96\times1.96=3.8416$.
- $z^2/n=3.8416/100=0.038416$. Denominator: $1.038416$.
- Centre: $\hat p+z^2/(2n)=0.5+0.019208=0.519208$; divided by $1.038416$ gives $0.5$. (At $\hat p=0.5$ the centre does not move.)
- Inside the root: $\hat p(1-\hat p)/n=0.0025$; $z^2/(4n^2)=3.8416/40000=0.00009604$; sum $0.00259604$.
- Root: $\sqrt{0.00259604}\approx0.050951$. Times $z$: $0.099865$. Divided by the denominator: $0.09617$.
- Interval: $0.5-0.09617\approx0.4038$ to $0.5+0.09617\approx0.5962$ (rounded to four decimal places).

Chapter 42 prints `"wilson": [0.4038315303659956, 0.5961684696340044]` for the same input; it uses $z=1.959964$ instead of 1.96, which changes the fifth decimal.

**Python, line by line.** Unit `wilson`:

```python
import math
from scipy import stats
z = 1.96

def normal_interval(k, n):
    p_hat = k / n
    half = z * math.sqrt(p_hat * (1 - p_hat) / n)
    return p_hat - half, p_hat + half

def wilson_interval(k, n):
    p_hat = k / n
    denominator = 1 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)

for k, n in [(50, 100), (132, 200), (19, 20), (20, 20), (0, 20)]:
    n_low, n_high = normal_interval(k, n)
    w_low, w_high = wilson_interval(k, n)
    print(f"{k:>3} of {n:>3}: normal {n_low:.4f} to {n_high:.4f}   Wilson {w_low:.4f} to {w_high:.4f}")

for name, interval in [("normal", normal_interval), ("Wilson", wilson_interval)]:
    coverage = 0.0
    for k in range(21):
        low, high = interval(k, 20)
        if low <= 0.95 <= high:
            coverage = coverage + math.comb(20, k) * 0.95 ** k * 0.05 ** (20 - k)
    print(f"true accuracy 0.95, n = 20: the {name} interval contains 0.95 with probability {coverage:.4f}")

check = stats.binomtest(19, 20).proportion_ci(confidence_level=0.95, method="wilson")
print("scipy Wilson for 19 of 20:", round(check.low, 4), "to", round(check.high, 4))
```

- `def normal_interval(k, n):` defines a **function**: a named recipe you can call with different inputs. `return` hands back two numbers, the lower and upper ends.
- `wilson_interval` follows steps 2 to 5 exactly. `max(0.0, ...)` and `min(1.0, ...)` only remove float rounding of the size $10^{-17}$ at the ends; the formula itself never leaves the range 0 to 1.
- The first loop prints both intervals for five results.
- The second loop computes coverage *exactly*, with no simulation. Suppose the true accuracy is 0.95 and there are 20 questions. The count k can be 0 to 20. `math.comb(20, k)` is the "number of ways to choose k items from n items without repetition and without order" ([`math.comb`](https://docs.python.org/3/library/math.html#math.comb) [from docs]), so `math.comb(20, k) * 0.95 ** k * 0.05 ** (20 - k)` is the probability of exactly k right (the binomial distribution, [Math 4 item 16](00_math_foundations_4_probability_statistics_information.md#binomial)). The loop adds the probabilities of every k whose interval contains 0.95.
- The last two lines ask SciPy for the same interval: `proportion_ci(method="wilson")` is "Wilson's method, without continuity correction". ([`BinomTestResult.proportion_ci`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) [from docs])

**Predict first.** For 20 right out of 20, what will the normal interval be? Can it be true that the model's accuracy is known exactly? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit wilson
```

```text
 50 of 100: normal 0.4020 to 0.5980   Wilson 0.4038 to 0.5962
132 of 200: normal 0.5943 to 0.7257   Wilson 0.5919 to 0.7221
 19 of  20: normal 0.8545 to 1.0455   Wilson 0.7639 to 0.9911
 20 of  20: normal 1.0000 to 1.0000   Wilson 0.8389 to 1.0000
  0 of  20: normal 0.0000 to 0.0000   Wilson 0.0000 to 0.1611
true accuracy 0.95, n = 20: the normal interval contains 0.95 with probability 0.6389
true accuracy 0.95, n = 20: the Wilson interval contains 0.95 with probability 0.9245
scipy Wilson for 19 of 20: 0.7639 to 0.9911
```

Read the rows. At 50 of 100 and 132 of 200 the two intervals nearly agree. At 19 of 20 the normal interval ends at 1.0455, an accuracy of 104.55%: impossible. At 20 of 20 and 0 of 20 it has zero width. The Wilson interval for 20 of 20 is 0.839 to 1: "all 20 right" is compatible with a true accuracy as low as 84%. The coverage lines are the strongest evidence. With true accuracy 0.95 and 20 questions, the "95%" normal interval contains the truth with probability 0.6389. Wilson's contains it with probability 0.9245. Neither is exactly 0.95, because counts are whole numbers and coverage moves in jumps; Wilson's is close and the normal interval is not.

Do not read 0.9245 as "Wilson always covers at about 92%". It is the coverage at one true accuracy, 0.95, with n = 20. Coverage depends on the true accuracy, which you never know. The same exact count at other true accuracies with n = 20 gives 0.9568 for Wilson and 0.8760 for the normal interval at 0.90, and 0.9586 for both at 0.50. Scanning true accuracies from 0.001 to 0.999, Wilson's lowest coverage is 0.852 at n = 20 (when the true accuracy is within one point of 0 or 1) and 0.920 at n = 200 (computed for this review; `runs/review_20261208/review-new4/check_stats_a.txt` and `check_stats_b.txt`). So "95%" is a label that Wilson's recipe meets on average and misses by a few points in places, and the normal recipe misses badly near the ends. Brown, Cai and DasGupta's paper is the full map of these ups and downs.

**Common mistake.** Reporting "100% (20/20)" or "0 errors" with no interval, or with a zero-width one. Catch it by computing the Wilson interval whenever $k=0$ or $k=n$; if your tool prints a width of zero, the tool used the normal interval.

**Check yourself.** A model gets 9 of 10 right. The program gives the normal interval 0.714 to 1.086 and the Wilson interval 0.596 to 0.982. Give two reasons to prefer the second, then compute the Wilson centre by hand with $z=1.96$.

<details><summary>Worked solution: open after your attempt</summary>

First, the normal interval's upper end is above 1, which is impossible. Second, with 10 questions and $\hat p$ near 1, its coverage is unreliable (this unit's exact count shows it for n = 20). Centre: $z^2/n=0.38416$, denominator $1.38416$; $\hat p+z^2/(2n)=0.9+0.19208=1.09208$; $1.09208/1.38416\approx0.789$. The centre moved from 0.9 towards 0.5, to 0.789; that is the midpoint of 0.596 and 0.982.

</details>

Next: [4B.11 The bootstrap by hand with five numbers](#u-bootstrap-hand).

<a id="u-bootstrap-hand"></a>
## 4B.11 The bootstrap by hand with five numbers

> **Mental model:** You cannot rerun the experiment a thousand times. You can pretend your sample is the population and draw from it a thousand times.

**Plain words.** The standard error asks: "how much would my mean change if I repeated the whole experiment?" Formulas answered that for a mean and for a proportion. The **bootstrap** answers it for any statistic, with no formula, by imitation. Treat your list of numbers as a stand-in for the population. Draw a new list of the same length from it **with replacement**: after each draw, the number goes back, so it can be drawn again. The new list is a **resample**. Some original numbers appear twice or more; others are missing. Compute the statistic (here, the mean) on the resample. Do it many times. The spread of the resampled means imitates the spread you would see across repeated experiments. Bradley Efron introduced the method (1979, in [Sources](#sources)).

**Say it aloud.** "Resample with replacement, same size, recompute, repeat." "With replacement" means "put it back before drawing again".

**How to think.**

1. What is the unit that was sampled? (Here: one run. The resample draws whole runs.)
2. Draw n units with replacement, where n is the size of the original list. Not fewer, not more.
3. Compute the same statistic on the resample.
4. Repeat. This unit does three by hand; unit 4B.12 does ten thousand.

**Worked by hand.** Write 70, 74, 68, 77 and 71 on five cards, in positions 0, 1, 2, 3, 4. Shuffle, draw one, write its number down, **put it back**, and repeat until you have five numbers. To let you check against the program, here are the positions that Python draws with seed 0:

- Resample 1: positions 3, 3, 0, 2, 4 → 77, 77, 70, 68, 71. Sum 363. Mean $363/5=72.6$. The card 77 came up twice; 74 never.
- Resample 2: positions 3, 3, 2, 3, 2 → 77, 77, 68, 77, 68. Sum 367. Mean 73.4.
- Resample 3: positions 4, 1, 4, 1, 2 → 71, 74, 71, 74, 68. Sum 358. Mean 71.6.

The original mean is 72. The three resampled means, 72.6, 73.4 and 71.6, scatter around it. There are $5^5=3125$ possible ordered resamples of five cards; three is only a first look.

**Python, line by line.** Unit `bootstrap-hand`:

```python
import random
data = [70, 74, 68, 77, 71]
print("original:", data, "mean", sum(data) / len(data))
random.seed(0)
for draw in range(1, 4):
    resample = []
    positions = []
    for _ in range(len(data)):
        position = random.randrange(len(data))
        positions.append(position)
        resample.append(data[position])
    print(f"resample {draw}: positions {positions} -> {resample} mean {sum(resample) / len(resample)}")
```

- `random.randrange(len(data))` returns "a randomly selected element from range(start, stop, step)"; with one argument, 5, that is one of the positions 0, 1, 2, 3, 4. ([`random.randrange`](https://docs.python.org/3/library/random.html#random.randrange) [from docs])
- `data[position]` reads the card at that position. Nothing is removed from `data`, so the same position can come up again: that is "with replacement".
- The inner loop runs `len(data)` times, so the resample has the same size as the original.

**Predict first.** In a resample of five cards, is it likely that all five different cards appear? (There are $5\times4\times3\times2\times1=120$ such orderings out of 3125.) Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit bootstrap-hand
```

```text
original: [70, 74, 68, 77, 71] mean 72.0
resample 1: positions [3, 3, 0, 2, 4] -> [77, 77, 70, 68, 71] mean 72.6
resample 2: positions [3, 3, 2, 3, 2] -> [77, 77, 68, 77, 68] mean 73.4
resample 3: positions [4, 1, 4, 1, 2] -> [71, 74, 71, 74, 68] mean 71.6
```

None of the three resamples contains all five cards, which is typical: only $120/3125\approx3.8\%$ do.

**Common mistake.** Drawing *without* replacement. Then every resample is the original list in a new order, and every resampled mean is exactly 72: zero spread. Python has both tools: `random.sample` is "used for random sampling without replacement" and `random.choices` returns elements "chosen from the population with replacement". ([`random.choices`](https://docs.python.org/3/library/random.html#random.choices) [from docs]) Print the resampled positions as well as their means. If the means are all equal, inspect the resamples and the sampling call: sampling without replacement forces equal means, but correct sampling with replacement can also give equal means by chance.

**Check yourself.** Positions 1, 1, 1, 0, 4 are drawn from the cards 70, 74, 68, 77, 71. Write the resample and its mean. Could a resampled mean ever be above 77 or below 68?

<details><summary>Worked solution: open after your attempt</summary>

Resample: 74, 74, 74, 70, 71. Sum 363, mean 72.6. No: every resample contains only original numbers, so its mean lies between the smallest, 68, and the largest, 77. This is a real limit of the bootstrap: it cannot imagine values beyond the ones you observed.

</details>

Next: [4B.12 The bootstrap in a loop, and the percentile interval](#u-bootstrap).

<a id="u-bootstrap"></a>
## 4B.12 The bootstrap in a loop, and the percentile interval

> **Mental model:** Make ten thousand resampled means, sort them, cut 2.5% off each end. What is left is the percentile interval.

**Plain words.** Repeat the resampling of unit 4B.11 many times and keep every resampled mean. Sort them. A **percentile** is a position in a sorted list, counted in hundredths: the 2.5th percentile has 2.5% of the values below it. The **bootstrap percentile interval** at 95% runs from the 2.5th percentile to the 97.5th percentile of the resampled means. This lesson uses one finite-list convention: with 10 000 resamples, cut the 250 smallest and the 250 largest, and read the two ends of what remains. Other conventions interpolate between neighbouring values. [Chapter 42](42_evaluation.md) reports its intervals this way ("nominal 95% coverage, 10,000 resamples and seed zero"), and [Chapter 63](63_evaluating_research_claims.md) uses the same 2.5th and 97.5th percentiles.

**Say it aloud.** "Ten thousand resamples, seed zero, 95% percentile interval 114.9 to 141.3." Say the number of resamples, the seed and the kind of interval.

**How to think.**

1. What is resampled? Units that were independently sampled: here, the eight runs.
2. How many resamples? Enough that the ends are stable; 10 000 is the convention in this program.
3. Sort the resampled statistics.
4. How many to cut from each end? $0.025\times10\,000=250$.
5. The interval is from the 251st value to the 9 750th.
6. Fix and report the seed, so that the interval can be reproduced.

**Worked by hand.** A small version you can check. Suppose 40 resampled means have been sorted. Cut $0.025\times40=1$ value from each end. The interval runs from the 2nd smallest to the 39th. In Python's counting from zero, those are positions 1 and 38: `means[1]` and `means[40 - 1 - 1]`. With 10 000 resamples the same rule gives positions 250 and $10\,000-250-1=9749$.

**Python, line by line.** Unit `bootstrap`:

```python
import random
import statistics
import numpy as np
scores = [132, 133, 115, 152, 144, 93, 149, 111]
n = len(scores)
random.seed(0)
resamples = 10000
means = []
for _ in range(resamples):
    resample = random.choices(scores, k=n)
    means.append(sum(resample) / n)
means.sort()
cut = int(0.025 * resamples)
low = means[cut]
high = means[resamples - cut - 1]
print("mean of the data:", statistics.fmean(scores))
print("smallest and largest resampled mean:", means[0], means[-1])
print("values cut from each end:", cut)
print("bootstrap 95% percentile interval:", low, "to", high)
print("SD of the resampled means:", round(statistics.pstdev(means), 3))
rng = np.random.default_rng(0)
numpy_means = rng.choice(scores, size=(resamples, n)).mean(axis=1)
print("numpy percentile interval:", np.percentile(numpy_means, [2.5, 97.5]))
```

- `random.choices(scores, k=n)` returns "a k sized list of elements chosen from the population with replacement": one whole resample in one call. ([`random.choices`](https://docs.python.org/3/library/random.html#random.choices) [from docs]) It replaces the inner loop of unit 4B.11.
- `means.sort()` sorts the list in place, smallest first.
- `cut = int(0.025 * resamples)` is 250. `means[cut]` is the 251st value; `means[resamples - cut - 1]` is the 9 750th.
- `statistics.pstdev(means)` is the standard deviation of the resampled means: the bootstrap's estimate of the standard error.
- The last three lines also bootstrap the mean in NumPy, but use a different percentile convention. `np.random.default_rng(0)` constructs "a new Generator with the default BitGenerator (PCG64)". ([`Random Generator`](https://numpy.org/doc/stable/reference/random/generator.html) [from docs]) `rng.choice(scores, size=(resamples, n))` draws a table of 10 000 rows and 8 columns with replacement: the `replace` option's "default is True, meaning that a value of a can be selected multiple times". ([`numpy.random.Generator.choice`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html) [from docs]) `.mean(axis=1)` takes the mean of each row. `np.percentile` computes "the q-th percentile of the data". ([`numpy.percentile`](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html) [from docs]) NumPy's default percentile method is `linear`: it interpolates between neighbouring values, while our hand rule selects retained values. For the same sorted list `list(range(40))`, our rule gives [1, 38], while NumPy gives [0.975, 38.025]. The two generators also make different resamples. These are two separate reasons the intervals can differ.

**Predict first.** The formula in unit 4B.6 gave SE 7.312. Will the bootstrap's SD of resampled means be larger, smaller or about equal? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit bootstrap
```

```text
mean of the data: 128.625
smallest and largest resampled mean: 103.5 149.875
values cut from each end: 250
bootstrap 95% percentile interval: 114.875 to 141.25
SD of the resampled means: 6.79
numpy percentile interval: [114.875 141.375]
```

The plain-Python interval is 114.875 to 141.25 and NumPy's is 114.875 to 141.375: the same to within one step of the possible means. The bootstrap's standard error is 6.79, a little below the formula's 7.312. The reason is unit 4B.5 again: resampling from the eight numbers reproduces their divide-by-n spread, $19.345/\sqrt8\approx6.84$, not the n − 1 one.

Three intervals for the same eight runs now sit side by side:

| recipe | interval (questions of 200) | width |
|---|---|---|
| normal, z = 1.96 (unit 4B.7) | 114.3 to 143.0 | 28.7 |
| bootstrap percentile (this unit) | 114.9 to 141.3 | 26.4 |
| Student t, 7 degrees of freedom (unit 4B.8) | 111.3 to 145.9 | 34.6 |

Unit 4B.8 measured that the z recipe is too narrow at n = 8. The percentile bootstrap is narrower still here. That it also covers too rarely at n = 8 is expected from its narrower width. The lesson's own programs do not measure it; a separate check written for the review of this lesson did: with eight normal runs per experiment (true mean 70, SD 5), 4 000 simulated experiments and 2 000 resamples each, the percentile interval contained 70 in 89.4% of experiments (NumPy seed 123; the standard error of that share is about 0.5 points; `runs/review_20261208/review-new4/check_stats_a.txt`). That is below the z recipe's 90.9% and well below the label. One seed, one clean world: read it as "about 89 to 90%", not as a constant. With eight values, prefer the t interval for a mean. The bootstrap earns its place with more units (hundreds of test questions, as in Chapter 42) and with statistics that have no simple formula.

**Common mistake.** Resampling the wrong unit. If you have 8 runs of 200 questions and you pool all 1 600 marks into one list and resample marks, you treat 1 600 marks as independent. They are not: marks from one run share that run's seed luck. Catch it by asking "what did I independently sample?" and resampling that. [Chapter 42](42_evaluation.md) names this the resampling unit.

**Check yourself.** You make 2 000 resampled means and sort them. How many do you cut from each end for a 95% percentile interval, and which two positions (counting from zero) are the ends?

<details><summary>Worked solution: open after your attempt</summary>

$0.025\times2000=50$ from each end. Lower end: position 50 (the 51st value). Upper end: position $2000-50-1=1949$ (the 1 950th value). Between them, inclusive, lie 1 900 values: 95% of 2 000.

</details>

Next: [4B.13 Paired and unpaired comparisons](#u-paired).

<a id="u-paired"></a>
## 4B.13 Paired and unpaired comparisons

> **Mental model:** If both methods ran on the same seeds, subtract within each seed first. The shared luck of the seed cancels in the subtraction.

**Plain words.** Now method B enters. B is method A with one change (it averages the last 20 weight vectors instead of the last 10). Each method was run with seeds 0 to 7. There are two ways to compare the two lists. The **unpaired** way treats them as two separate, independent groups: compare the two means, and judge the gap against the scatter inside each group. The **paired** way uses the fact that run i of A and run i of B share a seed, so they share starting weights and example order. Compute one **difference** per seed, B minus A. Then study that single list of differences with the tools of units 4B.2 to 4B.8. Pairing matters when the shared thing moves both scores together: a bad seed is bad for both methods. That shared movement inflates the scatter inside each group, and hides a real gap from the unpaired comparison. In the differences it cancels. [Chapter 47](47_how_research_works.md) pairs initialization and batch order across learning rates for this reason, and [Chapter 63](63_evaluating_research_claims.md) defines a paired comparison as one that "aligns outcomes on the same experimental units".

The sign convention in this lesson is the one in Chapter 63: new method minus baseline, here B − A. A positive difference means B scored higher.

**Say it aloud.** $d_i=b_i-a_i$ is read "d i equals b i minus a i". $\bar d$ is "d bar", the mean difference. "The mean paired difference was 11.75 questions, B minus A."

**How to think.**

1. Do the two lists share units: same seeds, same questions, same data splits? If yes, pair. If the runs have nothing in common, you cannot pair.
2. Line the lists up by the shared unit. Check the alignment by identifier (seed 3 with seed 3), not by position alone.
3. Subtract in a fixed direction and say which.
4. Mean, SD and SE of the differences; t interval with n − 1 degrees of freedom.
5. Does the interval for the mean difference contain 0? If yes, "no difference" is compatible with the data.

**Worked by hand.** Three seeds, invented numbers. A scores 60, 70, 80. B scores 62, 73, 81.

*Unpaired.* Mean of A: 70. Mean of B: $216/3=72$. Gap: 2. Sample variance of A: deviations −10, 0, 10, squares 100, 0, 100, sum 200, divided by 2: 100. Sample variance of B: deviations −10, 1, 9, squares 100, 1, 81, sum 182, divided by 2: 91. For independent groups, the variances of the two means add (step 1 of unit 4B.6): the SE of the gap is $\sqrt{100/3+91/3}=\sqrt{191/3}\approx7.98$ (rounded to two decimal places). The gap of 2 is a quarter of one standard error. Nothing to see.

*Paired.* Differences: $62-60=2$, $73-70=3$, $81-80=1$. Mean: 2. Deviations: 0, 1, −1; squares 0, 1, 1; sum 2; divided by 2: variance 1, SD 1. SE: $1/\sqrt3\approx0.577$. The same gap of 2 is now about 3.5 standard errors. The seeds differ from each other by tens of points, and B is ahead by a steady one to three points on every seed. The unpaired comparison buries those few points under the tens.

*Why the subtraction helps, in one formula.* Unit 4B.6 said that variances of **independent** quantities add. When two quantities move together, a correction appears. The **covariance** of two paired lists measures that shared movement: multiply the two deviations of each pair, add the products, divide by n − 1 ([Math 4 item 12](00_math_foundations_4_probability_statistics_information.md#covariance)). The rule for a difference is

$$s_d^2=s_a^2+s_b^2-2\,s_{ab},$$

read "the variance of the differences equals the variance of A plus the variance of B minus twice their covariance". Check it on the three seeds. Deviations of A: −10, 0, 10. Deviations of B: −10, 1, 9. Products: $(-10)(-10)=100$, $0\times1=0$, $10\times9=90$; sum 190; divided by 2: covariance 95. Then $100+91-2\times95=1$, the variance of the differences found above. The unpaired formula used $100+91=191$: it left out the $-2\times95$, because it assumed there was no shared movement. That is the whole difference between the two standard errors, 7.98 and 0.577.

Two things follow. If the covariance is positive (a good seed is good for both methods), pairing shrinks the variance, and the larger the covariance, the more. If the covariance is zero or negative, pairing gains nothing, and it even costs a little: the paired t multiplier uses n − 1 degrees of freedom where the unpaired comparison has more. So pairing is not a trick that always helps. It helps when the shared unit really moves both scores, and you can check by computing the covariance.

**Python, line by line.** Unit `paired`:

```python
import math
import statistics
from scipy import stats
a = [132, 133, 115, 152, 144, 93, 149, 111]
b = [140, 137, 132, 155, 147, 129, 156, 127]
n = len(a)
gap = statistics.fmean(b) - statistics.fmean(a)
print("mean of A:", statistics.fmean(a), " mean of B:", statistics.fmean(b), " gap:", gap)

se_unpaired = math.sqrt(statistics.variance(a) / n + statistics.variance(b) / n)
print("UNPAIRED  SD of A:", round(statistics.stdev(a), 2), " SD of B:", round(statistics.stdev(b), 2))
print("UNPAIRED  SE of the gap:", round(se_unpaired, 2), " gap / SE:", round(gap / se_unpaired, 2))
print("UNPAIRED  95% interval:", round(gap - 1.96 * se_unpaired, 1), "to", round(gap + 1.96 * se_unpaired, 1))

differences = []
for score_a, score_b in zip(a, b):
    differences.append(score_b - score_a)
print("PAIRED    differences B - A:", differences)
se_paired = statistics.stdev(differences) / math.sqrt(n)
t = stats.t.ppf(0.975, n - 1)
print("PAIRED    SD of the differences:", round(statistics.stdev(differences), 2))
print("PAIRED    SE of the mean difference:", round(se_paired, 2), " mean / SE:", round(gap / se_paired, 2))
print(f"PAIRED    95% interval (t = {t:.3f}):", round(gap - t * se_paired, 1), "to", round(gap + t * se_paired, 1))
print("scipy p-values: unpaired", round(stats.ttest_ind(b, a, equal_var=False).pvalue, 3),
      " paired", round(stats.ttest_rel(b, a).pvalue, 3))
```

- `a` holds method A's eight scores from unit 4B.1. `b` holds method B's scores for the same seeds, in the same order.
- `se_unpaired` is the formula for independent groups: each group's sample variance divided by its n, added, then the square root.
- `zip(a, b)` walks the two lists side by side, "producing tuples with an item from each one". ([`zip`](https://docs.python.org/3/library/functions.html#zip) [from docs]) The loop subtracts within each seed.
- `stats.t.ppf(0.975, n - 1)` is the t multiplier for 7 degrees of freedom, 2.365 (unit 4B.8).
- The unpaired interval uses 1.96. That is generous to the unpaired comparison (unit 4B.8: 1.96 is too small at n = 8), and it still fails to find the gap.
- The last line is a cross-check with SciPy's standard tests. `ttest_ind(..., equal_var=False)` is the test "for the means of two independent samples" in Welch's form, which "does not assume equal population variance". ([`scipy.stats.ttest_ind`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) [from docs]) `ttest_rel` is "the t-test on TWO RELATED samples". ([`scipy.stats.ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) [from docs]) Their p-values are explained in unit 4B.14.

**Predict first.** Look at `a` and `b`. In how many of the eight seeds is B higher? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit paired
```

```text
mean of A: 128.625  mean of B: 140.375  gap: 11.75
UNPAIRED  SD of A: 20.68  SD of B: 11.29
UNPAIRED  SE of the gap: 8.33  gap / SE: 1.41
UNPAIRED  95% interval: -4.6 to 28.1
PAIRED    differences B - A: [8, 4, 17, 3, 3, 36, 7, 16]
PAIRED    SD of the differences: 11.23
PAIRED    SE of the mean difference: 3.97  mean / SE: 2.96
PAIRED    95% interval (t = 2.365): 2.4 to 21.1
scipy p-values: unpaired 0.186  paired 0.021
```

The gap is 11.75 questions (5.9 accuracy points). Unpaired, its standard error is 8.33, the gap is 1.41 standard errors, and the interval −4.6 to 28.1 contains 0. Paired, the differences are all positive, their standard error is 3.97, the gap is 2.96 standard errors, and the t interval 2.4 to 21.1 does not contain 0. Same sixteen numbers; the pairing is the whole difference.

The formula from the hand example accounts for it exactly if we keep the values before rounding. The sample variances are $23951/56$ (A) and $7135/56$ (B), and the covariance is $12009/56$. Their decimal values, rounded to one decimal place, are 427.7, 127.4 and 214.4. Unpaired: $s_a^2+s_b^2=15543/28$, so the SE is $\sqrt{(15543/28)/8}\approx8.33$. Paired: $s_d^2=(23951+7135-2\times12009)/56=1767/14\approx126.2$, so the SE is $\sqrt{(1767/14)/8}\approx3.97$. Round the variance to one decimal place and the SEs to two only at the end. Subtracting the already rounded values instead gives $555.1-2\times214.4=126.3$, a different approximation. The covariance divided by the two standard deviations, $s_{ab}/(s_a s_b)\approx0.92$, is the **correlation** between the methods across seeds: their scores move strongly together (checked with exact fractions in the arithmetic record (local/historical artifact omitted)).

![Scores of method A on the left and method B on the right. A grey line joins the two runs that share a seed. All eight lines rise from left to right, although the two columns of dots overlap heavily.](figures/math4b_seeds.png)

The figure shows why. The two columns of dots overlap: that is what the unpaired comparison sees. Every line rises: that is what the paired comparison sees.

A disclosure. The settings of this small experiment were chosen by the author, after trying 42 settings in three rounds, because seeds 0 to 7 gave a clear case for teaching. Units 4B.17 and 4B.20 return to what that choice did to the numbers. Do not skip them.

**Common mistake.** Comparing two methods by checking whether their separate error bars overlap. Overlapping bars from runs that share seeds say nothing about the paired difference; here the A and B intervals overlap heavily and the paired interval excludes 0. Catch it by always computing the interval *of the differences*. The opposite mistake: pairing lists that were not run on shared units, for example by sorting both lists first. Sorting invents a pairing that never happened.

**Check yourself.** Four seeds. A: 50, 60, 70, 80. B: 53, 62, 74, 83. Compute the paired differences, their mean, their sample SD and the SE of the mean difference.

<details><summary>Worked solution: open after your attempt</summary>

Differences B − A: 3, 2, 4, 3. Mean: $12/4=3$. Deviations: 0, −1, 1, 0. Squares: 0, 1, 1, 0; sum 2; divided by $n-1=3$: variance 0.667; SD $\approx0.816$. SE: $\sqrt{2/3}/\sqrt4\approx0.408$, using the unrounded SD and rounding the SE to three decimal places. The mean difference is more than seven standard errors from 0, although each list spans 30 points.

</details>

Next: [4B.14 A hypothesis test in plain words: the exact sign test](#u-sign-test).

<a id="u-sign-test"></a>
## 4B.14 A hypothesis test in plain words: the exact sign test

> **Mental model:** Assume there is no difference. Count how often pure chance would then produce a result at least as lopsided as yours. That share is the p-value.

**Plain words.** A **hypothesis test** is an argument in four steps. (1) State a **null hypothesis**: a precise "nothing is going on" claim, chosen so that you can compute probabilities under it. (2) Choose a **test statistic**: one number computed from the data that would be extreme if the null were false. (3) Compute the **p-value**. (4) Compare it with a threshold fixed in advance.

The **p-value** is defined exactly as follows: *the probability, computed assuming the null hypothesis and the test's assumptions are true, of a test statistic at least as extreme as the one observed.* It agrees with the definitions in [Chapter 63](63_evaluating_research_claims.md) and [Chapter 47](47_how_research_works.md). A small p-value says: "if nothing were going on, a result like mine would be rare". It is a statement about the data under the null. Unit 4B.16 lists what it is not.

The simplest test for paired data is the **sign test**. It uses only the sign of each paired difference. Null hypothesis: each nonzero difference is equally likely to be positive or negative, like a fair coin, and the pairs are independent. Test statistic: the number of positive differences. Differences that are exactly zero (ties) are left out and reported. "At least as extreme" is counted in both directions (a **two-sided** test): a split as lopsided as yours in favour of B, or equally lopsided in favour of A. The test is old and standard; Dixon and Mood's 1946 paper is the usual reference (in [Sources](#sources)).

To count, you need the number of ways to get k positives among n pairs. That number is the **binomial coefficient**, written $\binom{n}{k}$.

**Say it aloud.** $\binom{8}{2}$ is read "eight choose two": the number of ways to choose which 2 of 8 pairs are the negative ones. "B was higher in 8 of 8 seeds; exact two-sided sign test, p equals 0.0078." Say "exact", "two-sided" and the counts.

**How to think.**

1. What is the null? (Plus and minus equally likely for every pair.)
2. How many nonzero differences, n? How many plus, how many minus? Take the smaller count, m.
3. Under the null every one of the $2^n$ sign patterns is equally likely.
4. Count the patterns with at most m of the rarer sign: $\binom n0+\binom n1+\cdots+\binom nm$.
5. Double it (two-sided), divide by $2^n$, and cap the result at 1.
6. Compare with the threshold you fixed before looking, usually 0.05.

**Worked by hand.** *Binomial coefficients for n = 8.* $\binom80=1$: one pattern with no minus. $\binom81=8$: the single minus can be in any of 8 places. $\binom82=\dfrac{8\times7}{2}=28$: 8 places for the first minus, 7 for the second, divided by 2 because the order of choosing does not matter. The full row is 1, 8, 28, 56, 70, 56, 28, 8, 1, and it adds to $2^8=256$.

*All eight positive.* $m=0$. Patterns at least as lopsided on this side: 1. Doubled: 2 (all plus, or all minus). $p=2/256=0.0078125$.

*Six positive, two negative* (the interaction contrast in [Chapter 63](63_evaluating_research_claims.md)). $m=2$. Patterns with at most two minus: $1+8+28=37$. Doubled: 74. $p=74/256=0.2890625$. Chapter 63 prints the same number.

*Five seeds, all positive.* $n=5$, $2^5=32$, $p=2/32=0.0625$. This is above 0.05. With five pairs, the sign test cannot give a p-value below 0.0625, however clear the result. With fewer than six pairs, do not plan a two-sided sign test at the 0.05 threshold.

**Python, line by line.** Unit `sign-test`:

```python
import math
from scipy import stats
n = 8
total = 2 ** n
print("k  ways C(8,k)  probability")
for k in range(n + 1):
    print(f"{k}  {math.comb(n, k):>4}         {math.comb(n, k)}/{total} = {math.comb(n, k) / total:.7f}")

def sign_test(plus, minus):
    n = plus + minus
    smaller = min(plus, minus)
    ways = 0
    for k in range(smaller + 1):
        ways = ways + math.comb(n, k)
    return min(1.0, 2 * ways / 2 ** n)

print("8 plus, 0 minus: p =", sign_test(8, 0))
print("6 plus, 2 minus: p =", sign_test(6, 2))
print("5 plus, 0 minus: p =", sign_test(5, 0))
print("scipy, 8 of 8:", stats.binomtest(8, 8, 0.5).pvalue, " 6 of 8:", stats.binomtest(6, 8, 0.5).pvalue)
```

- `2 ** n` is two to the power n, the number of sign patterns.
- `math.comb(n, k)` is $\binom nk$, the "number of ways to choose k items from n items without repetition and without order". ([`math.comb`](https://docs.python.org/3/library/math.html#math.comb) [from docs]) (Python 3.15's page lists `math.comb` as an alias kept for compatibility; it works in every version from 3.8.)
- The first loop prints the whole distribution of "number of plus signs" under the null.
- `sign_test(plus, minus)` follows steps 2 to 5. `min(1.0, ...)` is the cap in step 5.
- The last line cross-checks with SciPy's `binomtest`, which performs "a test that the probability of success is p", two-sided by default. ([`scipy.stats.binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) [from docs])

**Predict first.** Under the null, which number of plus signs among 8 is the most likely, and what is its probability? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit sign-test
```

```text
k  ways C(8,k)  probability
0     1         1/256 = 0.0039062
1     8         8/256 = 0.0312500
2    28         28/256 = 0.1093750
3    56         56/256 = 0.2187500
4    70         70/256 = 0.2734375
5    56         56/256 = 0.2187500
6    28         28/256 = 0.1093750
7     8         8/256 = 0.0312500
8     1         1/256 = 0.0039062
8 plus, 0 minus: p = 0.0078125
6 plus, 2 minus: p = 0.2890625
5 plus, 0 minus: p = 0.0625
scipy, 8 of 8: 0.0078125  6 of 8: 0.2890625
```

Four plus signs is the most likely outcome under the null, with probability 70/256, about 0.27. All eight has probability 1/256. For methods A and B, all eight differences were positive, so $p=0.0078$: if B were no better than A, a clean sweep either way would happen in fewer than 1 experiment in 100. SciPy agrees to every digit.

What the sign test ignores: the sizes of the differences. A win by 3 questions and a win by 36 count the same. That makes it safe (no normal-curve assumption) and blunt (it wastes information). The paired t interval in unit 4B.13 uses the sizes and needs the extra assumption.

**Common mistake.** Deciding the direction after seeing the data and then halving the p-value ("one-sided"). Unless the direction was fixed and written down beforehand, use the two-sided value. A second mistake: counting ties as wins for the favoured method. Catch both by writing the counts: plus, minus, ties.

**Check yourself.** Ten seeds; B is higher in nine, lower in one, no ties. Compute the exact two-sided sign-test p-value.

<details><summary>Worked solution: open after your attempt</summary>

$n=10$, $2^{10}=1024$, $m=1$. Patterns with at most one minus: $\binom{10}0+\binom{10}1=1+10=11$. Doubled: 22. $p=22/1024\approx0.0215$. It is below 0.05.

</details>

Next: [4B.15 McNemar's test: two models on the same questions](#u-mcnemar).

<a id="u-mcnemar"></a>
## 4B.15 McNemar's test: two models on the same questions

> **Mental model:** When two models answer the same questions, only the questions they disagree on can tell them apart. McNemar's test is the sign test on those questions.

**Plain words.** Units 4B.13 and 4B.14 paired on seeds. You can also pair on **questions**: two trained models, each marked right or wrong on the same n questions. Sort the questions into four groups: both right, only A right, only B right, both wrong. The questions where both are right or both are wrong do not favour either model. The **discordant** questions (the ones where exactly one model is right) carry the comparison. **McNemar's test** has this null hypothesis: on a discordant question, either model is equally likely to be the one that is right. Under that null, the number of "only B right" questions among the discordant ones behaves like fair coin tosses, which is the sign test again. The test is named after Quinn McNemar's 1947 note (in [Sources](#sources)). The exact binomial form used here is the one in [Chapter 63](63_evaluating_research_claims.md). Dietterich's 1998 study of tests for comparing classifiers found that, for algorithms that can be executed only once, McNemar's test is "the only test with acceptable type I error" (a type I error is a false alarm, unit 4B.16).

**Say it aloud.** "Of 200 questions, 24 were discordant: 16 only B right, 8 only A right. Exact McNemar test, two-sided, p equals 0.15."

**How to think.**

1. Are these the same questions for both models, matched by question identifier? If not, this test does not apply.
2. Fill the four-group table. Check that the four counts add to n.
3. Check the accuracies: A's is (both right + only A)/n, B's is (both right + only B)/n. Their difference is (only B − only A)/n.
4. Take the two discordant counts and run the sign test on them.
5. Say what was compared: these two trained models, on this question set. Not the two training methods in general.

**Worked by hand.** The teaching table of [Chapter 63](63_evaluating_research_claims.md) (synthetic data, as that chapter labels it): 20 questions; both right 10, only B right 8, only A right 2, both wrong 0. A's accuracy: $(10+2)/20=0.60$. B's: $(10+8)/20=0.90$. Difference: 0.30. Discordant: $8+2=10$. Sign test with $n=10$, $m=2$: patterns with at most two of the rarer kind: $\binom{10}0+\binom{10}1+\binom{10}2=1+10+45=56$. Doubled: 112. $p=112/1024=0.109375$. A thirty-point gap, and the p-value is above 0.05, because only ten questions carry any evidence.

**Python, line by line.** Unit `mcnemar`:

```python
import math

def mcnemar_exact(only_a, only_b):
    n = only_a + only_b
    smaller = min(only_a, only_b)
    ways = 0
    for k in range(smaller + 1):
        ways = ways + math.comb(n, k)
    return min(1.0, 2 * ways / 2 ** n)

both_right, only_a, only_b, both_wrong = 10, 2, 8, 0
items = both_right + only_a + only_b + both_wrong
print("teaching table:", items, "items; A right on", both_right + only_a, " B right on", both_right + only_b)
print("discordant items:", only_a + only_b, " p =", mcnemar_exact(only_a, only_b))

both_right, only_a, only_b, both_wrong = 124, 8, 16, 52
items = both_right + only_a + only_b + both_wrong
print("seed-0 table:", items, "items; A right on", both_right + only_a, " B right on", both_right + only_b)
print("discordant items:", only_a + only_b, " p =", round(mcnemar_exact(only_a, only_b), 4))
```

- `mcnemar_exact` is the function `sign_test` of unit 4B.14 with its inputs renamed.
- `both_right, only_a, only_b, both_wrong = 10, 2, 8, 0` assigns four names at once.
- The second table is real: it is the seed-0 models of methods A and B from this lesson, compared question by question on the 200 test questions. The script's function `agreement_table(0)` produces it, and the tests check it.

**Predict first.** At seed 0, A scored 132 and B scored 140, a gap of 8 questions. With 24 discordant questions split 16 to 8, will p be below 0.05? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit mcnemar
```

```text
teaching table: 20 items; A right on 12  B right on 18
discordant items: 10  p = 0.109375
seed-0 table: 200 items; A right on 132  B right on 140
discordant items: 24  p = 0.1516
```

For the seed-0 pair, $p=0.15$. On this one pair of trained models, the 200 questions do not establish that B's model is better. That does not conflict with the sign test over seeds in unit 4B.14. The two tests ask different questions. McNemar's test here asks: "is *this* B model better than *this* A model on questions like these?" The sign test over seeds asked: "does method B tend to beat method A when both are trained from the same seed?" Say which question your test answers.

*The other form you will meet in papers.* McNemar's test is often reported as a chi-square statistic instead of an exact binomial p-value: $(b-c)^2/(b+c)$, where $b$ and $c$ are the two discordant counts, compared with a chi-square curve with one degree of freedom; some authors subtract 1 from $|b-c|$ before squaring (a "continuity correction"). These are large-sample approximations of the exact count used here. For the seed-0 table, $(16-8)^2/24\approx2.67$ gives $p=0.10$, and $(|16-8|-1)^2/24\approx2.04$ gives $p=0.15$, against the exact 0.1516 (computed with `scipy.stats.chi2.sf`; `runs/review_20261208/review-new4/check_stats_c.txt`). With few discordant questions, use the exact form and say "exact". When you read "McNemar's test" in a paper, find out which form was used before you compare p-values.

**Common mistake.** Testing the two accuracies as if they came from separate question sets (an unpaired comparison of 0.66 and 0.70, each with its own standard error). That throws away the pairing, as in unit 4B.13. Catch it by asking for the four-group table; if you only have two accuracies, you cannot run McNemar's test and you need the per-question marks.

**Check yourself.** Two models answer the same 100 questions. Both right: 70. Only A right: 3. Only B right: 12. Both wrong: 15. Find both accuracies and set up the exact test (which n, which m).

<details><summary>Worked solution: open after your attempt</summary>

A: $(70+3)/100=0.73$. B: $(70+12)/100=0.82$. Discordant: $3+12=15$, so $n=15$ and $m=3$. Patterns with at most 3: $\binom{15}0+\binom{15}1+\binom{15}2+\binom{15}3=1+15+105+455=576$. Doubled: 1152. $p=1152/2^{15}=1152/32768\approx0.035$.

</details>

Next: [4B.16 What p < 0.05 does not mean](#u-p-meaning).

<a id="u-p-meaning"></a>
## 4B.16 What p < 0.05 does not mean

> **Mental model:** A p-value answers "how surprising is this data if nothing is going on?". It does not answer "how likely is it that nothing is going on?".

**Plain words.** The threshold fixed before the test is called the **significance level**, written $\alpha$ ("alpha"); 0.05 is the convention. A result with $p<\alpha$ is called **statistically significant**. A **false alarm** (the textbook name is **type I error**) is a significant result when the null hypothesis is in fact true. The threshold has exactly one guarantee: when the null is true and the assumptions hold, false alarms happen in at most a share $\alpha$ of experiments. Everything else people read into "p < 0.05" is not in the definition. In particular, $p<0.05$ does **not** mean:

1. *"There is a 95% chance the effect is real."* The p-value is computed assuming the null is true; it cannot also be the probability that the null is true. The American Statistical Association's 2016 statement says: "P-values do not measure the probability that the studied hypothesis is true, or the probability that the data were produced by random chance alone."
2. *"The effect is large or important."* The same statement: "A p-value, or statistical significance, does not measure the size of an effect or the importance of a result." Unit 4B.19 shows a tiny effect with a tiny p-value.
3. *"The result will repeat."* Unit 4B.20 reruns this lesson's own significant result.
4. *And p ≥ 0.05 does not mean "there is no effect".* It means this experiment could not tell. Unit 4B.15's thirty-point gap had $p=0.11$.

How many significant results are false alarms depends on something the p-value never sees: how often the ideas you test are true in the first place. This unit shows it by simulating 10 000 studies.

**Say it aloud.** "p less than 0.05 means: if the null were true, data this extreme would occur less than 5% of the time." Then stop. Do not add "so we are 95% sure".

**How to think.**

1. What is the null, and what does the p-value assume? (That the null is true.)
2. Before the test: how plausible was the effect? How many other things were tried?
3. Is the effect large enough to matter? (Look at the size and its interval, not at p.)
4. How much power did the study have (unit 4B.20)? A significant result from a weak study is more likely to be a false alarm or an overestimate.
5. Then write the result with the counts, the size, the interval and the exact p, and let the reader judge.

**Worked by hand.** A study uses the sign test with 20 pairs. Counting as in unit 4B.14, a result is significant at 0.05 when the rarer sign appears 5 times or fewer: $2\times(1+20+190+1140+4845+15504)/2^{20}=43400/1048576\approx0.0414$, and the next split (6 to 14) gives 0.115. So under the null the false-alarm rate of this test is 4.14%: at most 5%, as promised.

Now suppose a lab tests 1 000 ideas. Assume 100 of them are real effects and 900 are nothing. Assume the study detects a real effect 62% of the time (that share is its power; the program below measures it). Expected significant results from the 900 nulls: $900\times0.0414=37.26$, about 37. From the 100 real effects: $100\times0.62=62$. Total: $99.26$, about 99. Share of significant results that are false alarms: $37.26/99.26\approx0.375$, so about 38%. (If you round to whole studies first, $37/99\approx0.374$; keep the unrounded numbers until the last step.) Every one of those 99 had $p<0.05$, and more than a third of them are nothing. The 10% share of real effects is an assumption of this example, not a fact about any lab. Change it and the answer changes: that is the point.

**Python, line by line.** Unit `p-meaning`:

```python
import math
import random

def sign_test(plus, minus):
    n = plus + minus
    ways = 0
    for k in range(min(plus, minus) + 1):
        ways = ways + math.comb(n, k)
    return min(1.0, 2 * ways / 2 ** n)

def one_study(chance_of_plus, pairs=20):
    plus = 0
    for _ in range(pairs):
        if random.random() < chance_of_plus:
            plus = plus + 1
    return sign_test(plus, pairs - plus)

random.seed(0)
false_alarms = 0
for _ in range(9000):
    if one_study(0.5) < 0.05:
        false_alarms = false_alarms + 1
detections = 0
for _ in range(1000):
    if one_study(0.75) < 0.05:
        detections = detections + 1
print("9000 studies of nothing:      ", false_alarms, "gave p < 0.05 =", round(false_alarms / 9000, 4))
print("1000 studies of a real effect:", detections, "gave p < 0.05 =", round(detections / 1000, 4))
significant = false_alarms + detections
print("all studies with p < 0.05:", significant)
print("share of those where nothing was there:", round(false_alarms / significant, 3))
```

- `one_study(chance_of_plus)` simulates one study of 20 pairs. Each pair's difference is positive with the given chance. `random.random() < chance_of_plus` is true with exactly that probability. The function returns the study's sign-test p-value.
- The first loop runs 9 000 studies where the null is true (`0.5`: plus and minus equally likely) and counts how many are significant anyway.
- The second loop runs 1 000 studies of a real effect (plus has chance 0.75) and counts how many are detected. The ratio 9 000 to 1 000 is the hand example's 900 to 100, ten times over.
- The last lines pool every significant study and ask what share came from the nulls.

**Predict first.** Of all the simulated studies with $p<0.05$, what share do you expect to be studies of nothing: about 5%, or much more? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit p-meaning
```

```text
9000 studies of nothing:       385 gave p < 0.05 = 0.0428
1000 studies of a real effect: 610 gave p < 0.05 = 0.61
all studies with p < 0.05: 995
share of those where nothing was there: 0.387
```

385 of the 9 000 null studies were significant: 4.3%, close to the exact 4.14% and below 5%. The guarantee held. 610 of the 1 000 real-effect studies were detected. So 995 studies had $p<0.05$, and 38.7% of them were studies of nothing. "p < 0.05" was true of every one.

**Common mistake.** Writing "significant (p < 0.05)" and nothing else. Catch it with a checklist: is the exact p-value given? The effect size? An interval? n? The number of comparisons tried? If any is missing, the reader cannot tell a discovery from a false alarm.

**Check yourself.** Keep the test of this unit (false-alarm rate 0.0414, power 0.62). Now assume half of the 1 000 ideas are real. What share of significant results are false alarms?

<details><summary>Worked solution: open after your attempt</summary>

From 500 nulls: $500\times0.0414\approx21$. From 500 real effects: $500\times0.62=310$. Share of false alarms: $21/331\approx0.06$. The same test and the same threshold give 6% instead of 38%, only because more of the tested ideas were true.

</details>

Next: [4B.17 Many tests: the chance of a false alarm, and Bonferroni](#u-family).

<a id="u-family"></a>
## 4B.17 Many tests: the chance of a false alarm, and Bonferroni

> **Mental model:** Each test is a lottery ticket for a false alarm. Buy enough tickets and you will win one.

**Plain words.** A valid test at level $\alpha=0.05$ has a false-alarm probability of **at most** 5% when its null is true. If you run many tests (many metrics, many pairs of models, many settings) and report whichever is significant, the chance that *at least one* is a false alarm is much higher. The set of tests you run to support one conclusion is called a **family**, and the chance of at least one false alarm in it is the **family-wise error rate**. For m independent tests with true nulls and the same actual false-alarm probability r, it is $1-(1-r)^m$: one minus the chance that all m stay quiet. Substituting the level $\alpha$ gives an upper bound; equality holds when each actual probability equals $\alpha$. The **Bonferroni correction** keeps the whole family’s false-alarm probability at **at most** 5%: test each hypothesis at $\alpha/m$ instead of $\alpha$. Equivalently, multiply each p-value by m (capping at 1) and compare with $\alpha$; the multiplied value is called the **adjusted p-value**. The usual reference in statistics is Dunn (1961, in [Sources](#sources)).

**Say it aloud.** $1-(1-\alpha)^m$ is read "one minus, one minus alpha to the power m". "Three tests, Bonferroni-adjusted: 0.03, 0.12 and 0.09; only the first is below 0.05."

**How to think.**

1. How many tests did I run, or could I have run, for this conclusion? Count the ones that were not reported too. That is m.
2. For independent true-null tests, $1-(1-\alpha)^m$ is an upper bound; it is exact if each test’s actual false-alarm probability is $\alpha$.
3. Bonferroni: multiply each p by m, cap at 1.
4. Compare each adjusted p with $\alpha$.
5. Report both the raw and the adjusted values, and m.

**Worked by hand.** *The chance.* Assume each test’s actual false-alarm probability is exactly 0.05. Then one test stays quiet with probability 0.95. Three independent tests all stay quiet with probability $0.95\times0.95\times0.95=0.857375$ (independent events multiply, [Math 4A unit 10](00_math_foundations_4a_chance_to_cross_entropy.md#u-independence)). At least one false alarm: $1-0.857375=0.142625$, about 14%.

*Why Bonferroni works.* The chance that at least one of m events happens is never more than the sum of their separate chances (adding can only double-count, [Math 4A unit 6](00_math_foundations_4a_chance_to_cross_entropy.md#u-not-or-and)). If each test has false-alarm chance at most $\alpha/m$, the sum is at most $m\times\alpha/m=\alpha$. This argument does not need the tests to be independent.

*The correction.* The fixture of [Chapter 63](63_evaluating_research_claims.md): p-values 0.01, 0.04, 0.03, so $m=3$. Multiply by 3: 0.03, 0.12, 0.09. Compare with 0.05: only the first is still significant. Chapter 63 prints the same three numbers.

**Python, line by line.** The table assumes independent tests whose actual false-alarm probability equals `alpha`, exactly 0.05. Unit `family`:

```python
alpha = 0.05
print(" m   chance of at least one false alarm")
for m in [1, 3, 5, 10, 20, 100]:
    none = 1.0
    for _ in range(m):
        none = none * (1 - alpha)
    print(f"{m:>3}   {1 - none:.4f}")

p_values = [0.01, 0.04, 0.03]
m = len(p_values)
print("Bonferroni threshold: alpha / m =", round(alpha / m, 4))
for p in p_values:
    adjusted = min(1.0, p * m)
    verdict = "reject" if adjusted < alpha else "keep"
    print(f"p = {p}: times {m} = {adjusted:.2f} -> {verdict} the null")
```

- The inner loop multiplies `none` by 0.95 once per test: the chance that no test raises a false alarm. `1 - none` is the chance of at least one.
- `min(1.0, p * m)` is the Bonferroni-adjusted p-value with its cap.
- `"reject" if adjusted < alpha else "keep"` words the decision. To **reject the null** is the standard phrase for "call the result significant".

**Predict first.** With 20 independent true-null tests whose actual false-alarm probability is 0.05 each, is at least one false alarm more likely than not? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit family
```

```text
 m   chance of at least one false alarm
  1   0.0500
  3   0.1426
  5   0.2262
 10   0.4013
 20   0.6415
100   0.9941
Bonferroni threshold: alpha / m = 0.0167
p = 0.01: times 3 = 0.03 -> reject the null
p = 0.04: times 3 = 0.12 -> keep the null
p = 0.03: times 3 = 0.09 -> keep the null
```

Under those assumptions, with 20 tests the chance is about 64%; with 100 it is about 99%. The eight-pair sign test has a smaller actual rate: only the two clean sweeps reject under the null, so $r=2/256=0.0078125$. Twenty independent copies have family-wise probability $1-(1-2/256)^{20}\approx0.1452$, rounded to four decimal places. Now consider the selection in this lesson. The author tried 42 settings of the toy experiment before choosing the one shown in unit 4B.13. The first loop's formula gives $1-0.95^{42}\approx0.88$ for 42 independent tests with actual false-alarm probability 0.05 each. Those 42 looks were not formal tests and were not independent, so 0.88 is not their exact false-alarm chance. But the direction is certain: a result picked as the clearest of 42 is less convincing than its own p-value says. Unit 4B.20 measures by how much.

**Common mistake.** Counting only the tests in the final table. The family includes every comparison that could have been reported if it had come out well: other metrics, other checkpoints, other sets of seeds, other subsets. Catch it by writing the list of comparisons *before* running them. [Chapter 63](63_evaluating_research_claims.md) calls this registering the analysis.

**Check yourself.** You compare a new model with a baseline on 5 benchmarks and get p-values 0.008, 0.02, 0.04, 0.3, 0.6. What is the chance of at least one false alarm among 5 independent true-null tests whose actual false-alarm probability is exactly 0.05 each? Which results survive Bonferroni?

<details><summary>Worked solution: open after your attempt</summary>

$1-0.95^5=0.2262190625\approx0.2262$, rounded to four decimal places, about 23% (the table's row for m = 5). Adjusted p-values: 0.04, 0.10, 0.20, 1.0 (1.5 capped), 1.0 (3.0 capped). Only the first, 0.04, is below 0.05. Equivalently, the threshold is $0.05/5=0.01$ and only 0.008 is below it.

</details>

Next: [4B.18 Holm's method, line by line](#u-holm).

<a id="u-holm"></a>
## 4B.18 Holm's method, line by line

> **Mental model:** Bonferroni charges every p-value the full price m. Holm charges the smallest p-value m, the next one m − 1, and so on, and never lets a later result look better than an earlier one.

**Plain words.** Bonferroni is safe but strict: it can hide real effects. **Holm's method** controls the same family-wise error rate and rejects everything Bonferroni rejects, and sometimes more. It works in order. Sort the p-values from smallest to largest. Multiply the smallest by m, the second smallest by m − 1, the third by m − 2, and so on down to 1. Then make the list **monotonic**: going down the sorted list, each adjusted value must be at least as large as the one before it, so replace any value by the largest seen so far. Cap at 1. Report the adjusted values in the original order of the tests. The method is Sture Holm's (1979, in [Sources](#sources)); [Chapter 63](63_evaluating_research_claims.md) registers it for its family of three sign tests.

**Say it aloud.** "Holm-adjusted p-values 0.03, 0.06, 0.06, in the original order." "Sort, multiply by a shrinking count, keep the running maximum."

**How to think.**

1. Write the p-values with their original positions, so that you can put them back.
2. Sort by p, smallest first.
3. Multiply: rank 1 by m, rank 2 by m − 1, …, last rank by 1. Cap at 1.
4. Running maximum down the sorted list.
5. Return each adjusted value to its original position; compare with $\alpha$.

**Worked by hand.** P-values in original order: 0.01, 0.04, 0.03 ($m=3$). Sorted: 0.01 (position 0), 0.03 (position 2), 0.04 (position 1).

- Rank 1: $0.01\times3=0.03$. Largest so far: 0.03.
- Rank 2: $0.03\times2=0.06$. Largest so far: 0.06.
- Rank 3: $0.04\times1=0.04$. This is below the previous 0.06, so it is raised to 0.06. Largest so far: 0.06.

Back in original order: 0.03, 0.06, 0.06. Chapter 63 prints `[0.03, 0.06, 0.06]`. Why raise the last one: without the rule, the test with the *larger* raw p-value (0.04) would end with a *smaller* adjusted value (0.04) than the test with raw p 0.03 (adjusted 0.06). The order of the evidence would flip.

**Python, line by line.** Unit `holm`:

```python
alpha = 0.05
p_values = [0.01, 0.04, 0.03]
m = len(p_values)
order = sorted(range(m), key=lambda i: p_values[i])
print("positions from smallest p to largest:", order)
adjusted = [0.0] * m
running_max = 0.0
for rank, i in enumerate(order):
    multiplier = m - rank
    product = min(1.0, p_values[i] * multiplier)
    running_max = max(running_max, product)
    adjusted[i] = running_max
    print(f"rank {rank + 1}: p = {p_values[i]} times {multiplier} = {product:.2f}; largest so far {running_max:.2f}")
for p, value in zip(p_values, adjusted):
    verdict = "reject" if value < alpha else "keep"
    print(f"p = {p}: Holm-adjusted {value:.2f} -> {verdict} the null")
```

- `sorted(range(m), key=lambda i: p_values[i])` returns the *positions* 0, 1, 2 arranged by the p-value at each position. `sorted` returns "a new sorted list from the items in iterable". ([`sorted`](https://docs.python.org/3/library/functions.html#sorted) [from docs]) `lambda i: p_values[i]` is a tiny unnamed function: "given position i, use the p-value there as the sort key".
- `enumerate(order)` gives each position together with its rank, counting from 0.
- `multiplier = m - rank` is m for the first, m − 1 for the second, and so on.
- `running_max = max(running_max, product)` is step 4. `adjusted[i] = running_max` puts the value back at its original position (step 5).

**Predict first.** Bonferroni gave 0.03, 0.12, 0.09 for these p-values. Will any Holm-adjusted value be larger than its Bonferroni value? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit holm
```

```text
positions from smallest p to largest: [0, 2, 1]
rank 1: p = 0.01 times 3 = 0.03; largest so far 0.03
rank 2: p = 0.03 times 2 = 0.06; largest so far 0.06
rank 3: p = 0.04 times 1 = 0.04; largest so far 0.06
p = 0.01: Holm-adjusted 0.03 -> reject the null
p = 0.04: Holm-adjusted 0.06 -> keep the null
p = 0.03: Holm-adjusted 0.06 -> keep the null
```

No Holm value exceeds its Bonferroni value (0.03 ≤ 0.03, 0.06 ≤ 0.12, 0.06 ≤ 0.09). Here both methods reject only the first test. In the Check below they differ.

**Common mistake.** Multiplying in the original order instead of the sorted order, or forgetting the running maximum. Catch it with this fixture: the answer must be 0.03, 0.06, 0.06, and a missing running maximum gives 0.03, 0.04, 0.06 instead.

**Check yourself.** P-values 0.004, 0.03, 0.02 in original order. Compute the Bonferroni-adjusted and Holm-adjusted values. Which tests does each method reject at 0.05?

<details><summary>Worked solution: open after your attempt</summary>

Bonferroni: multiply by 3: 0.012, 0.09, 0.06. Rejects only the first. Holm: sorted 0.004, 0.02, 0.03. Rank 1: $0.004\times3=0.012$. Rank 2: $0.02\times2=0.04$. Rank 3: $0.03\times1=0.03$, raised to 0.04. Original order: 0.012, 0.04, 0.04. All three are below 0.05, so Holm rejects all three. Same family-wise guarantee, two more results kept.

</details>

Next: [4B.19 Effect size is not significance](#u-effect-size).

<a id="u-effect-size"></a>
## 4B.19 Effect size is not significance

> **Mental model:** The effect size says how big. The p-value says how surprising under "no effect". Enough data makes any nonzero effect surprising; too little hides a large one.

**Plain words.** An **effect size** is the magnitude of a difference, stated with its unit: "5.9 accuracy points", "0.03 nats per character". It is the answer to "how much better?". Significance is the answer to a different question: "could chance alone explain this?". The two come apart in both directions. With a very large test set, a difference too small to matter gets a tiny p-value. With a very small one, a large difference gets a large p-value (unit 4B.15: thirty points, $p=0.11$). So a result needs both numbers, and the effect size comes first. Sometimes it helps to express a paired effect in units of its own scatter: the mean difference divided by the standard deviation of the differences. [Chapter 63](63_evaluating_research_claims.md) writes this **standardised effect** as $d_z=\bar d/s_d$. Jacob Cohen's book (1988, in [Sources](#sources)) is the standard reference for standardised effect sizes.

**Say it aloud.** "B minus A was 5.9 points; standardised, d z equals 1.05." "The gap of half a point is significant at n equals 100 000 items. That does not make half a point important."

**How to think.**

1. What is the difference, in the metric's own unit? Is that amount worth anything in practice?
2. How uncertain is it? (Interval.)
3. Only then: what does the test say?
4. If p is tiny: is the effect also big enough to care about?
5. If p is large: is the interval wide enough to still contain effects you would care about? Then the study is inconclusive, not negative.

**Worked by hand.** Suppose two models have **observed** accuracies 0.700 and 0.705 on independent sets of n questions: a gap of half a point. We hold this observed gap fixed to show how its p-value changes with n. The counts are 700 versus 705 out of 1 000, or 70 000 versus 70 500 out of 100 000. These are hypothetical observations, not guaranteed outcomes from stated true accuracies. The estimated standard error of the gap adds the two estimated variances (units 4B.9 and 4B.13): $\sqrt{0.7\times0.3/n+0.705\times0.295/n}=\sqrt{0.417975/n}$.

- $n=1000$: $\sqrt{0.000417975}\approx0.0204$. The gap 0.005 is 0.24 standard errors. Invisible.
- $n=100\,000$: $\sqrt{0.00000417975}\approx0.00204$. The gap is 2.45 standard errors. Significant.

The observed gap did not change in this comparison. Only n changed.

**Python, line by line.** Unit `effect-size`:

```python
import math
import statistics
from statistics import NormalDist
a = [132, 133, 115, 152, 144, 93, 149, 111]
b = [140, 137, 132, 155, 147, 129, 156, 127]
differences = [score_b - score_a for score_a, score_b in zip(a, b)]
mean_difference = statistics.fmean(differences)
print("effect in questions:", mean_difference, " in accuracy points:", round(100 * mean_difference / 200, 2))
print("standardised effect d_z = mean / SD of differences:", round(mean_difference / statistics.stdev(differences), 2))

p_a = 0.700
p_b = 0.705
print("  items n   gap     SE of gap   z      two-sided p")
for n in [1000, 100000, 10000000]:
    se = math.sqrt(p_a * (1 - p_a) / n + p_b * (1 - p_b) / n)
    z = (p_b - p_a) / se
    p_value = 2 * (1 - NormalDist().cdf(z))
    print(f"{n:>9}   {p_b - p_a:.3f}   {se:.5f}     {z:>5.2f}  {p_value:.4f}")
```

- `[score_b - score_a for score_a, score_b in zip(a, b)]` builds the list of paired differences in one line (a list comprehension, unit 4B.8).
- The next lines print the effect in three units: questions, accuracy points and $d_z$.
- The table's loop computes, for each n, the standard error of the gap, the ratio `z` of gap to standard error, and a two-sided p-value from the normal curve. `NormalDist().cdf(z)` is "the probability that a random variable X will be less than or equal to x" ([`statistics.NormalDist.cdf`](https://docs.python.org/3/library/statistics.html#statistics.NormalDist.cdf) [from docs]), so `1 - cdf(z)` is the upper tail and doubling it counts both tails.

**Predict first.** At which n in the table does the half-point gap first reach $p<0.05$? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit effect-size
```

```text
effect in questions: 11.75  in accuracy points: 5.88
standardised effect d_z = mean / SD of differences: 1.05
  items n   gap     SE of gap   z      two-sided p
     1000   0.005   0.02044      0.24  0.8068
   100000   0.005   0.00204      2.45  0.0145
 10000000   0.005   0.00020     24.46  0.0000
```

For A and B the effect is 11.75 questions, 5.88 points, and $d_z=1.05$: the mean difference is about one standard deviation of the differences. In the table, the same half-point gap has $p=0.81$ with a thousand questions, $p=0.014$ with a hundred thousand and a p-value that prints as zero with ten million.

**Common mistake.** Ranking results by p-value, or writing "highly significant" to mean "large". Catch it by deleting the p-value from your sentence and reading what remains: if no size and no unit are left, the sentence says nothing about how much.

**Check yourself.** A paper reports "our method is significantly better (p < 0.001)" on a test set of two million items, with accuracies 91.20% and 91.26%. State the effect size, and say what you would ask the authors.

<details><summary>Worked solution: open after your attempt</summary>

The effect is $91.26-91.20=0.06$ accuracy points. With two million items very small gaps reach significance, so the p-value carries little. Do the arithmetic of this unit to see how small. Unpaired, the standard error of the gap is $\sqrt{0.9120\times0.0880/2\,000\,000+0.9126\times0.0874/2\,000\,000}\approx0.00028$, and the gap 0.0006 is 2.1 standard errors: $p\approx0.03$. That is not below 0.001. So the reported p-value cannot come from an unpaired test on these two accuracies; it needs a paired test on the same items (unit 4B.15), where the two models disagree on few items. That gives you your first question: which test was used? Then ask: is 0.06 points larger than the seed-to-seed standard deviation of either method (unit 4B.4)? Was the comparison paired on items? How many other comparisons were run? Does 0.06 points matter for any use?

</details>

Next: [4B.20 Power: how many seeds are enough](#u-power).

<a id="u-power"></a>
## 4B.20 Power: how many seeds are enough

> **Mental model:** Power is the chance that your experiment notices an effect that is really there. An underpowered experiment mostly misses. Selecting only its significant results can exaggerate the effect.

**Plain words.** The **power** of a test is the probability that it gives a significant result when a stated real effect exists. [Chapter 63](63_evaluating_research_claims.md) puts it as "the probability a specified test rejects under a specified alternative". Power depends on five things: the size of the effect, the scatter of the data, the number of units (seeds or questions), the significance level and the choice of test. More units generally improve power, but power need not increase at every sample size for a discrete exact test. The worked solution below shows why. You can compute power with formulas for simple cases. You can always estimate it by simulation: generate many experiments in which the effect is real, run your test on each, and count the share that come out significant. This unit does better than a simulation of pretend data: it trains methods A and B on 3 200 fresh seeds, groups the seeds into studies of 8, 16, 32 and 64, and counts.

Low power has a second cost. In a noisy study, unusually large estimated effects are more likely to reach significance. Selecting only those results can overstate the effect’s size. Gelman and Carlin describe this: "In noisy, small-sample settings, statistically significant results can often be misleading", and they name "the factor by which the magnitude of an effect might be overestimated" the exaggeration ratio (2014, in [Sources](#sources)). Card and co-authors found that "underpowered experiments are common in the NLP literature" (2020).

**Say it aloud.** "With 8 seeds, the power of the sign test to detect this effect was 4%." "The study was underpowered."

**How to think.**

1. Which effect do I want to be able to detect? State its size before running.
2. Which test, which threshold?
3. Simulate (or rerun) many studies of size n in which the effect is real. Count the significant share. That is the power at n.
4. Increase n until the power is acceptable; 0.8 is a common target (a convention, not a law).
5. If I cannot afford that n, say so, and report the result as a pilot.

**Worked by hand.** A case you can count. Suppose that in truth B beats A in 3 seeds out of 4, with no ties, and the study uses 8 seeds and the two-sided sign test at 0.05. From unit 4B.14, the only significant outcomes with 8 pairs are all plus or all minus ($p\approx0.0078$, rounded to four decimal places); seven to one gives $p=18/256\approx0.07$. The chance of all eight plus is $0.75^8=(3/4)^8=6561/65536\approx0.100$. The chance of all eight minus is $0.25^8\approx0.00002$. So the power is about 0.10: this study would detect a real three-in-four advantage one time in ten.

**Python, line by line.** Unit `power`:

```python
import math
import sys
sys.path.insert(0, "code/math")
from stats_steps import make_points, train_and_test

def sign_test(plus, minus):
    n = plus + minus
    if n == 0:
        return 1.0
    ways = 0
    for k in range(min(plus, minus) + 1):
        ways = ways + math.comb(n, k)
    return min(1.0, 2 * ways / 2 ** n)

train_points = make_points(200, 2026)
test_points = make_points(200, 1208)
differences = []
for seed in range(1000, 4200):
    score_a = train_and_test(seed, 10, train_points, test_points)
    score_b = train_and_test(seed, 20, train_points, test_points)
    differences.append(score_b - score_a)
wins = sum(1 for d in differences if d > 0)
ties = sum(1 for d in differences if d == 0)
losses = sum(1 for d in differences if d < 0)
print("3200 fresh seeds: B higher in", wins, " tied in", ties, " lower in", losses)
print("mean difference:", round(sum(differences) / len(differences), 2), "questions")
print("seeds per study   studies   studies with p < 0.05   power")
for n in [8, 16, 32, 64]:
    studies = len(differences) // n
    significant = 0
    for s in range(studies):
        group = differences[s * n:(s + 1) * n]
        plus = sum(1 for d in group if d > 0)
        minus = sum(1 for d in group if d < 0)
        if sign_test(plus, minus) < 0.05:
            significant = significant + 1
    print(f"{n:>15}   {studies:>7}   {significant:>21}   {significant / studies:.2f}")
```

- `sys.path.insert(0, "code/math")` tells Python where to look for the lesson's script, and `from stats_steps import ...` loads the two training functions of unit 4B.1 from it, so that they are not printed again. Run the command from the repository root.
- The first loop trains A (`tail` 10) and B (`tail` 20) on seeds 1000 to 4199 and stores the 3 200 paired differences. None of these seeds was used earlier in the lesson.
- `sum(1 for d in differences if d > 0)` counts the positive differences: it adds a 1 for every `d` that passes the `if`.
- `len(differences) // n` uses `//`, whole-number division: 3 200 seeds make 400 studies of 8.
- `differences[s * n:(s + 1) * n]` is a **slice**: the block of n differences belonging to study number s.
- A study counts toward two-sided power whenever the sign test gives $p<0.05$, in either direction. A significant result favouring A still rejects the null; it does not support B’s advantage. Ties are dropped, as in unit 4B.14, so a study with seven wins and one tie is tested as 7 to 0.

**Predict first.** In unit 4B.13, B beat A in 8 of 8 seeds. On 3 200 fresh seeds, in what share do you expect B to be higher? What share of fresh 8-seed studies will be significant? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit power
```

```text
3200 fresh seeds: B higher in 1925  tied in 204  lower in 1071
mean difference: 3.25 questions
seeds per study   studies   studies with p < 0.05   power
              8       400                      16   0.04
             16       200                      26   0.13
             32       100                      28   0.28
             64        50                      27   0.54
```

Read this output slowly; it is the most important one in the lesson.

- *The effect is real.* Over 3 200 fresh seeds B is higher in 1 925, tied in 204 and lower in 1 071. Among the 2 996 untied seeds that is 64%, not 100%.
- *The effect is smaller than the first eight seeds said.* The mean difference is 3.25 questions (1.6 accuracy points). Seeds 0 to 7 gave 11.75 questions (5.9 points): 3.6 times too large. The first study's t interval, 2.4 to 21.1, does contain 3.25, near its lower end.
- *Eight seeds had almost no power.* Only 16 of 400 fresh 8-seed studies were significant: power 0.04. With 64 seeds per study the power is 0.54, measured on only 50 studies, so that figure is itself rough (its standard error, from unit 4B.9, is about 0.07).

So the clean sweep in seeds 0 to 7 was a rare draw. It was shown to you because the author searched 42 settings for a clear teaching case (unit 4B.17). The lesson's own headline result is therefore an example of the exaggeration that Gelman and Carlin describe: right in direction, 3.6 times too large in size. The statistics in units 4B.13 and 4B.14 were computed correctly. What they could not see was the selection that happened before them.

**Common mistake.** Planning the number of seeds from the effect seen in a small pilot. A small pilot gives an uncertain effect estimate. If the pilot or setting was selected because its estimated effect was large or significant, the estimate can be biased upward and the plan too small. Small sample size alone does not cause upward bias. [Chapter 63](63_evaluating_research_claims.md) warns against "observed power" for the same reason. Catch it by planning for the smallest effect you would care about, not the effect you happened to see.

**Check yourself.** Using the worked example's truth (B wins 3 seeds in 4, no ties), find the power of the two-sided sign test at 0.05 with 6 seeds. Which outcomes are significant with 6 pairs?

<details><summary>Worked solution: open after your attempt</summary>

With 6 pairs, $2^6=64$. All six one way: $p=2/64=0.03125$, significant. Five to one: $2\times(1+6)/64=0.21875$, not significant. So only a clean sweep counts. Power: $0.75^6+0.25^6=729/4096+1/4096\approx0.178$. More seeds can give *less* power when the test is this coarse: 8 seeds gave 0.10 above, because 8 of 8 is harder to reach than 6 of 6 and 7 of 8 is not yet significant. Check the possible outcomes, not just n.

</details>

Next: [4B.21 One honest results sentence](#u-sentence).

<a id="u-sentence"></a>
## 4B.21 One honest results sentence

> **Mental model:** A results sentence is a small table in words: what was compared, the size, the uncertainty, n, the test, and what was not controlled.

**Plain words.** A reader who sees only one sentence of your work should be able to reconstruct what you measured and how sure you are. The sentence needs seven parts. (1) What was compared, and in which direction. (2) The **number**: the effect size with its unit. (3) The **interval**, with its level and its recipe. (4) **n**, and n of what: seeds, questions or both. (5) The **test**, named exactly, with its p-value as a number. (6) How many comparisons were made and any correction. (7) The limits: what was fixed, what was chosen after looking. Leave any of these out and the reader must guess, and readers guess in your favour less often than you hope.

**Say it aloud.** Read the finished sentence aloud once. Every number in it should have a unit or a name attached when spoken: "five point nine accuracy points", "n equals eight seeds", "exact two-sided sign test".

**How to think.**

1. Direction and unit: "B minus A, in accuracy points".
2. Size: the mean paired difference.
3. Interval: t interval of the differences, because n is small (unit 4B.8).
4. n: 8 seeds; 200 questions per run.
5. Test: exact two-sided sign test on the seed differences; p as a number.
6. Comparisons: one test here; say so. Say what else was tried.
7. Limits: one training set, one test set, settings chosen after a search.

**Worked by hand.** Convert the paired numbers of unit 4B.13 from questions to accuracy points by dividing by 200 and multiplying by 100, that is, by dividing by 2. Mean difference: $11.75/2=5.875$, rounded to 5.9 points. Standard error: $3.972/2=1.986$. Half-width: $2.365\times1.986\approx4.70$. Interval: $5.875-4.70\approx1.2$ to $5.875+4.70\approx10.6$ points (one decimal place). Sign test: 8 of 8, $p=2/256\approx0.0078$ (four decimal places).

**Python, line by line.** Unit `sentence`:

```python
import math
import statistics
a = [132, 133, 115, 152, 144, 93, 149, 111]
b = [140, 137, 132, 155, 147, 129, 156, 127]
n = len(a)
questions = 200
differences = [score_b - score_a for score_a, score_b in zip(a, b)]
mean_points = 100 * statistics.fmean(differences) / questions
se_points = 100 * statistics.stdev(differences) / math.sqrt(n) / questions
t = 2.365
low = mean_points - t * se_points
high = mean_points + t * se_points
plus = sum(1 for d in differences if d > 0)
minus = sum(1 for d in differences if d < 0)
ways = 0
for k in range(min(plus, minus) + 1):
    ways = ways + math.comb(plus + minus, k)
p_value = min(1.0, 2 * ways / 2 ** (plus + minus))
print(f"Method B scored {mean_points:.1f} accuracy points above method A")
print(f"(mean paired difference over n = {n} training seeds, {questions} test questions each;")
print(f"95% t interval {low:.1f} to {high:.1f} points; B higher in {plus} of {plus + minus} seeds,")
print(f"exact two-sided sign test p = {p_value:.4f}; one test, no correction).")
```

- `mean_points` and `se_points` convert to accuracy points in the same line that computes them.
- `t = 2.365` is the multiplier for 7 degrees of freedom from the table in unit 4B.8.
- The loop and `p_value` repeat the sign test of unit 4B.14 without a function.
- The four `print` lines build the sentence from the computed values with f-strings, so the sentence cannot drift from the numbers. `:.1f` prints one decimal; `:.4f` prints four.

**Predict first.** Which of the seven parts are missing from the sentence the program prints? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit sentence
```

```text
Method B scored 5.9 accuracy points above method A
(mean paired difference over n = 8 training seeds, 200 test questions each;
95% t interval 1.2 to 10.6 points; B higher in 8 of 8 seeds,
exact two-sided sign test p = 0.0078; one test, no correction).
```

That sentence has parts 1 to 6. It is accurate, and it is still not honest enough, because part 7 is missing. With what unit 4B.20 measured, the full version reads:

> Method B (average of the last 20 weight vectors) scored 5.9 accuracy points above method A (last 10) on seeds 0 to 7 (mean paired difference, n = 8 training seeds, 200 test questions each, one training set and one test set; 95% t interval 1.2 to 10.6 points; B higher in 8 of 8 seeds, exact two-sided sign test p = 0.0078). The settings were chosen after trying 42, so this estimate is biased upward. On 3 200 fresh seeds the mean difference was 1.6 points, and B was higher in 1 925, tied in 204 and lower in 1 071.

The second and third sentences change the reader's conclusion more than any statistic in the first.

**Common mistake.** "B outperforms A (66.0% vs 70.0%)". Which seed? How many? What interval? What test? Catch it by checking the seven parts one by one. A shorter mistake with the same cause: a "±" with no name. Write "± 2.0 (SE)" or "95% CI 1.2 to 10.6", never a bare ±.

**Check yourself.** Rewrite this claim so that it has parts 1 to 6, using numbers from this lesson: "Model A gets 66% on our benchmark."

<details><summary>Worked solution: open after your attempt</summary>

Two honest versions, depending on what is meant. One model, question uncertainty: "The seed-0 model of method A answered 132 of 200 test questions correctly (66.0%; Wilson 95% interval 59.2% to 72.2%, n = 200 questions, one training seed)." The method, seed uncertainty: "Method A averaged 64.3% over n = 8 training seeds (128.6 of 200 questions; standard deviation across seeds 10.3 points; 95% t interval for the mean 55.7% to 73.0%)." No comparison is made, so there is no test to name; say that too if a reader might assume one.

</details>

Next: the [📓 Act block](#act), then [Chapter 42](42_evaluation.md).

<a id="act"></a>
## 📓 Act: record what you measured and what you can say

Write a log entry in `work/day0/math_foundations_4b_statistics_for_experiments/log.md`, using the [research log format](../code/research/research_log_template.md). Record:

- **Date** and **question**: the Do block's question, in your own words.
- **Prediction**: the coverage at n = 3 and at n = 30, exactly as you wrote them before running.
- **Result**: your measured mean coverage at each n, with the smallest and largest over the five seeds.
- **Prediction score**: write `Prediction score: hit`, `near` or `miss`. Hit: both predictions within 2 points of the measured coverage. Near: right direction (below 95% at small n, rising with n) but further off. Miss: you predicted 95% or more at n = 3.
- **Surprise**: one sentence on anything you did not expect.
- **Next**: one experiment you would run next, for example the same table with the t multiplier.

Then write, aloud first and then in `work/day0/math_foundations_4b_statistics_for_experiments/abstract.md`, one results sentence with all seven parts of unit 4B.21 for a comparison of your own. If you have none yet, use fresh seeds 8 to 15 for both methods:

1. Create your own `work/day0/math_foundations_4b_statistics_for_experiments/code/` folder if needed. Copy the full Python block from unit 4B.1 into `fresh_seeds.py` inside that folder.
2. Replace `[0, 1, 2, 3, 4, 5, 6, 7, 0]` with `range(8, 16)`. Keep the training and test data seeds unchanged.
3. Run it from the repository root with `OMP_NUM_THREADS=4 .venv/bin/python -B work/day0/math_foundations_4b_statistics_for_experiments/code/fresh_seeds.py`. The `10` in `train_and_test(seed, 10, train_points, test_points)` gives method A. Save those scores by seed.
4. Change only that `10` to `20`, rerun for method B, and pair the scores by seed.

The lesson CLI's `--seeds` option controls only the coverage experiment; it does not change the measurement snippet's training seeds or `tail`.

**Done when** this prints PASS (it fails until you have run the experiment and scored your prediction):

```bash
test -s work/day0/math_foundations_4b_statistics_for_experiments/coverage.txt && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/math_foundations_4b_statistics_for_experiments/log.md && echo "math4b done-when: PASS"
```

**Submit for critique.** Render the fixed [critique prompt](../code/research/critique_prompt.md) with your files and paste it, with the [research rubric](../code/research/rubric.md), into Claude or Codex. Ask it to check, separately, whether your prediction was recorded before the result, whether your results sentence names the interval recipe, n and the test, and whether any wording claims more than the interval allows. Record what you accept, what you dispute with evidence, and your next step.

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math_foundations_4b_statistics_for_experiments/log.md ABSTRACT=work/day0/math_foundations_4b_statistics_for_experiments/abstract.md RAW=work/day0/math_foundations_4b_statistics_for_experiments/coverage.txt RESULTS=work/day0/math_foundations_4b_statistics_for_experiments/coverage.txt > work/day0/math_foundations_4b_statistics_for_experiments/critique_prompt.txt
```

Open questions this lesson leaves:

- Why is the mean of many runs close to a normal curve at all? [Math 4 item 20](00_math_foundations_4_probability_statistics_information.md#clt) states the central limit theorem and its conditions.
- How do tests, intervals and the bootstrap fit one framework? [Math 4 item 25](00_math_foundations_4_probability_statistics_information.md#inference) and [item 34](00_math_foundations_4_probability_statistics_information.md#experiments).
- How do you put an interval on a real benchmark score and compare two decision rules on the same questions? [Chapter 42](42_evaluation.md) does it on 200 ARC questions.
- How many items does a five-point gap need? Chapter 58, [Building evals from scratch](58_building_evals_from_scratch.md), computes it.

## ✅ Check yourself

These questions mix the units. Answer each on paper before opening its solution.

1. Three seeds score 80, 86 and 83. Find the mean, the sample SD, the SE and the 95% t interval (multiplier 4.303 for 2 degrees of freedom).
2. A model answers 0 of 20 questions wrongly, that is, 20 of 20 right. A colleague writes "100% accuracy". What interval do you report, and why not the normal one?
3. Methods A and B share 10 seeds. B is higher in 7, lower in 1, and 2 are ties. Run the exact two-sided sign test.
4. You ran 4 tests and got p-values 0.01, 0.02, 0.03, 0.04. Give the Bonferroni and Holm adjusted values.
5. Say in exact words what a 95% confidence interval promises and what a p-value of 0.03 means.

<details><summary>Worked solutions: open after your attempts</summary>

1. Mean: $249/3=83$. Deviations: −3, 3, 0. Squares: 9, 9, 0; sum 18; divided by 2: variance 9; SD 3. SE: $3/\sqrt3\approx1.732$. Half-width: $4.303\times1.732\approx7.45$. Interval: 75.55 to 90.45. With three seeds the interval is wide; the z recipe would have claimed $\pm3.39$.
2. The Wilson interval, 0.839 to 1.000 (unit 4B.10's table). The normal interval is 1.000 to 1.000, a claim of certainty from 20 questions, because $\hat p(1-\hat p)=0$.
3. Drop the ties and report them. $n=8$, plus 7, minus 1, $m=1$. Patterns: $1+8=9$; doubled 18; $p=18/256\approx0.0703$. Not below 0.05. Report "7 higher, 1 lower, 2 ties; exact two-sided sign test p = 0.070".
4. Bonferroni: 0.04, 0.08, 0.12, 0.16. Holm: sorted already; $0.01\times4=0.04$; $0.02\times3=0.06$; $0.03\times2=0.06$; $0.04\times1=0.04$ raised to 0.06. Holm: 0.04, 0.06, 0.06, 0.06. Both reject only the first at 0.05.
5. Interval: "if the whole experiment were repeated many times and an interval built this way each time, about 95% of those intervals would contain the true value". p-value: "if the null hypothesis and the test's assumptions were true, a result at least this extreme would occur in 3% of experiments". Neither sentence gives the probability that a hypothesis is true.

</details>

## Return routes

Continue with the chapters this lesson prepares. [Chapter 42](42_evaluation.md) applies units 4B.9 to 4B.13 to a language-model evaluation: the standard error of an accuracy, the Wilson interval, the bootstrap, and a paired bootstrap on 200 questions. [Chapter 47](47_how_research_works.md) runs a paired learning-rate comparison over seeds and reports a prediction that failed. [Chapter 63](63_evaluating_research_claims.md) applies units 4B.14 to 4B.20 to a registered study: exact McNemar and sign tests, Bonferroni and Holm, effect sizes and a power simulation. For the formal theory behind this lesson, read [Math 4](00_math_foundations_4_probability_statistics_information.md): items 19 and 20 ([law of large numbers](00_math_foundations_4_probability_statistics_information.md#lln), [central limit theorem](00_math_foundations_4_probability_statistics_information.md#clt)), item 22 ([estimation, bias and n − 1](00_math_foundations_4_probability_statistics_information.md#estimation)), item 25 ([tests, confidence intervals and bootstrap](00_math_foundations_4_probability_statistics_information.md#inference)) and item 34 ([statistics of experiments](00_math_foundations_4_probability_statistics_information.md#experiments)). The lesson before this one is [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md).

<a id="sources"></a>
## Sources

Every page below was opened on 2026-12-08. For journals whose own pages refused automated access, the publisher-deposited Crossref record for the DOI (`https://api.crossref.org/works/<DOI>`) was opened instead of the DOI link itself, and the entry says so. `runs/math_stats_20261208/sources_checked.md` lists each URL with the claim it supports and the phrase found on the page.

**Primary sources**

Official documentation (the python.org pages describe Python 3.15.3; NumPy pages, NumPy 2.5; SciPy pages, SciPy 1.18.0):

1. Python Software Foundation, *statistics — Mathematical statistics functions*. <https://docs.python.org/3/library/statistics.html>. `mean`, `fmean`, `pvariance`, `variance`, `pstdev`, `stdev`, `NormalDist`, `inv_cdf`, `cdf`. Units 4B.2, 4B.4, 4B.6, 4B.7, 4B.9, 4B.19.
2. Python Software Foundation, *random — Generate pseudo-random numbers*. <https://docs.python.org/3/library/random.html>. `seed`, `Random`, `random`, `uniform`, `gauss`, `shuffle`, `randrange`, `choices`, `sample`, "Notes on Reproducibility". Units 4B.1, 4B.5, 4B.11, 4B.12.
3. Python Software Foundation, *math — Mathematical functions*. <https://docs.python.org/3/library/math.html>. `sqrt`, `comb`. Units 4B.4, 4B.10, 4B.14.
4. Python Software Foundation, *Built-in Functions*. <https://docs.python.org/3/library/functions.html>. `zip`, `sorted`. Units 4B.13, 4B.18.
5. NumPy Developers, *NumPy reference*, pages [`numpy.mean`](https://numpy.org/doc/stable/reference/generated/numpy.mean.html), [`numpy.var`](https://numpy.org/doc/stable/reference/generated/numpy.var.html), [`numpy.std`](https://numpy.org/doc/stable/reference/generated/numpy.std.html), [`numpy.percentile`](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html), [*Random Generator*](https://numpy.org/doc/stable/reference/random/generator.html) and [`Generator.choice`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html). Units 4B.2, 4B.4, 4B.5, 4B.12.
6. The SciPy community, *SciPy API reference*, pages [`scipy.stats.t`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html), [`scipy.stats.binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html), [`BinomTestResult.proportion_ci`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html), [`scipy.stats.ttest_ind`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) and [`scipy.stats.ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html). Units 4B.8, 4B.10, 4B.13, 4B.14. SciPy's `proportion_ci` page itself cites Wilson (1927).

Original papers:

7. E. B. Wilson (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association* 22(158), 209–212. <https://doi.org/10.1080/01621459.1927.10502953> (Crossref record opened). Unit 4B.10.
8. J. Neyman (1937). "Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability." *Philosophical Transactions of the Royal Society of London, Series A* 236(767), 333–380. <https://doi.org/10.1098/rsta.1937.0005> (Crossref record opened). Unit 4B.7.
9. Student (1908). "The Probable Error of a Mean." *Biometrika* 6(1), 1–25. <https://doi.org/10.1093/biomet/6.1.1> (Oxford University Press page opened). Unit 4B.8.
10. B. Efron (1979). "Bootstrap Methods: Another Look at the Jackknife." *The Annals of Statistics* 7(1), 1–26. <https://doi.org/10.1214/aos/1176344552> (Crossref record opened). Units 4B.11, 4B.12.
11. W. J. Dixon and A. M. Mood (1946). "The Statistical Sign Test." *Journal of the American Statistical Association* 41(236), 557–566. <https://doi.org/10.1080/01621459.1946.10501898> (Crossref record opened). Unit 4B.14.
12. Q. McNemar (1947). "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages." *Psychometrika* 12(2), 153–157. <https://doi.org/10.1007/BF02295996> (Crossref record opened). Unit 4B.15.
13. T. G. Dietterich (1998). "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms." *Neural Computation* 10(7), 1895–1923. <https://doi.org/10.1162/089976698300017197> (Crossref record with abstract opened). Unit 4B.15.
14. R. L. Wasserstein and N. A. Lazar (2016). "The ASA Statement on p-Values: Context, Process, and Purpose." *The American Statistician* 70(2), 129–133. <https://doi.org/10.1080/00031305.2016.1154108> (Crossref record opened). The two principles quoted in unit 4B.16 were read in the American Statistical Association's release of 7 March 2016: <https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf>.
15. O. J. Dunn (1961). "Multiple Comparisons among Means." *Journal of the American Statistical Association* 56(293), 52–64. <https://doi.org/10.1080/01621459.1961.10482090> (Crossref record opened). Unit 4B.17.
16. S. Holm (1979). "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics* 6(2), 65–70. Index record opened: <https://api.openalex.org/works/W2121044470>; the article is on JSTOR as stable item 4615733, which would not open. Unit 4B.18. See "Unverified claims" below.
17. A. Gelman and J. Carlin (2014). "Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors." *Perspectives on Psychological Science* 9(6), 641–651. <https://doi.org/10.1177/1745691614551642>; authors' copy read: <https://sites.stat.columbia.edu/gelman/research/published/retropower_final.pdf>. Unit 4B.20.
18. X. Bouthillier and 16 co-authors (2021). "Accounting for Variance in Machine Learning Benchmarks." *Proceedings of Machine Learning and Systems* 3 (MLSys 2021). <https://arxiv.org/abs/2103.03098>. Unit 4B.1.
19. N. Reimers and I. Gurevych (2017). "Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging." EMNLP 2017. <https://arxiv.org/abs/1707.09861>. Unit 4B.1.
20. D. Card, P. Henderson, U. Khandelwal, R. Jia, K. Mahowald and D. Jurafsky (2020). "With Little Power Comes Great Responsibility." EMNLP 2020, 9263–9274. <https://arxiv.org/abs/2010.06595>. Unit 4B.20.
21. F. Rosenblatt (1958). "The perceptron: A probabilistic model for information storage and organization in the brain." *Psychological Review* 65(6), 386–408. <https://doi.org/10.1037/h0042519> (Crossref record opened). Unit 4B.1.

**Secondary sources to expand with**

- NIST/SEMATECH *e-Handbook of Statistical Methods*, <https://doi.org/10.18434/M32189>. Free and authoritative. §1.3.5.2 "Confidence Limits for the Mean" (<https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm>) gives the t interval and the interpretation quoted in unit 4B.7; §1.3.5.6 "Measures of Scale" (<https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm>) the n − 1 variance; §7.2.4.1 (<https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm>) the Wilson interval with its formula.
- L. D. Brown, T. T. Cai and A. DasGupta (2001). "Interval Estimation for a Binomial Proportion." *Statistical Science* 16(2), 101–133. <https://doi.org/10.1214/ss/1009213286> (Crossref record with abstract opened). The standard study of why the normal interval for a proportion fails and what to use instead.
- A. Agresti and B. A. Coull (1998). "Approximate is Better than 'Exact' for Interval Estimation of Binomial Proportions." *The American Statistician* 52(2), 119–126. <https://doi.org/10.1080/00031305.1998.10480550> (Crossref record opened). A short, readable case for Wilson-type intervals.
- D. Diez, M. Çetinkaya-Rundel and C. Barr, *OpenIntro Statistics*, 4th edition. <https://www.openintro.org/book/os/>. A free first textbook: means, intervals, tests and power with many exercises.
- L. Wasserman (2004). *All of Statistics: A Concise Course in Statistical Inference*. Springer. <https://doi.org/10.1007/978-0-387-21736-9>. The compact second textbook: proofs of what this lesson shows by simulation.
- B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall/CRC. <https://doi.org/10.1201/9780429246593>. The publisher's record gives 1994; SciPy's documentation cites the book as 1993. The full treatment of bootstrap intervals, including better ones than the percentile interval.
- J. Cohen (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd edition. Routledge. <https://doi.org/10.4324/9780203771587>. The reference for effect sizes and power tables.
- R. Dror, G. Baumer, S. Shlomov and R. Reichart (2018). "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing." ACL 2018, 1383–1392. <https://aclanthology.org/P18-1128/>. Which test fits which NLP metric.
- P. Koehn (2004). "Statistical Significance Tests for Machine Translation Evaluation." EMNLP 2004, 388–395. <https://aclanthology.org/W04-3250/>. Bootstrap resampling for a metric (BLEU) that is not a mean of item scores.
- P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup and D. Meger (2018). "Deep Reinforcement Learning that Matters." AAAI 2018. <https://arxiv.org/abs/1709.06560>. Seed variation large enough to reverse conclusions.
- R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville and M. G. Bellemare (2021). "Deep Reinforcement Learning at the Edge of the Statistical Precipice." NeurIPS 2021. <https://arxiv.org/abs/2108.13264>. Interval estimates when only a few runs are affordable.
- E. Miller (2024). "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations." <https://arxiv.org/abs/2411.00640>. Standard errors, paired differences and experiment planning for language-model evaluations.

**Unverified claims**

- Holm (1979): JSTOR's page would not open and the article has no Crossref DOI. The title, author, journal, volume, pages and year were confirmed only in the OpenAlex index record linked above; the issue number 2 and the JSTOR item number were seen only in search results. The statement in unit 4B.18 that Holm's method keeps the family-wise guarantee and rejects everything Bonferroni rejects is standard textbook material; I did not read it in the paper. The second half is visible in the arithmetic: Holm's multipliers are never larger than m.
- McNemar (1947) and Dixon and Mood (1946): bibliographic details are confirmed; I could not open the papers' text, so this lesson attributes only the tests' names to them. The exact binomial calculation in units 4B.14 and 4B.15 is verified here by counting and against `scipy.stats.binomtest`.
- Wasserstein and Lazar (2016): Crossref records the title as "The ASA Statement on p-Values"; a search listing of the journal page shows "The ASA's Statement". The article page could not be opened to settle it.
- Unit 4B.12: that the percentile bootstrap interval covers too rarely with eight values is not measured by `stats_steps.py`. The 89.4% quoted there comes from one reviewer's simulation (normal data only, one seed), stored in `runs/review_20261208/review-new4/`; it is not covered by the lesson's tests.
- Unit 4B.8: that the t interval is "a good approximation in many other cases" than normal data is a common textbook statement (my estimate of its scope); only the normal case was simulated here.

Next: [Chapter 42: Evaluation: how do you know a model is good? →](42_evaluation.md)
