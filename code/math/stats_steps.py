#!/usr/bin/env python3
"""Math 4B: statistics for experiments, one idea at a time.

Companion script for tutorial/00_math_foundations_4b_statistics_for_experiments.md.

EXAMPLES holds the exact Python snippets printed in the lesson, one per unit. The
CLI runs a snippet in a fresh namespace and prints exactly what the lesson pastes.
The typed functions below compute the same quantities a second way, so the tests
can cross-check every quoted number. Nothing here reads or executes Markdown,
and importing this module writes nothing to disk.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit mean
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --unit all
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --experiment --seeds 0 1 2 3 4
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/stats_steps.py --figures DIR   # author only
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
from pathlib import Path
import random
from statistics import NormalDist
from typing import Sequence

# ---------------------------------------------------------------------------
# The lesson's snippets. Each string is printed verbatim in the lesson.
# ---------------------------------------------------------------------------

_TRAIN = """import random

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

"""

_AB = """a = [132, 133, 115, 152, 144, 93, 149, 111]
b = [140, 137, 132, 155, 147, 129, 156, 127]
"""

EXAMPLES: dict[str, str] = {
    "measurement": _TRAIN + """train_points = make_points(200, 2026)
test_points = make_points(200, 1208)
for seed in [0, 1, 2, 3, 4, 5, 6, 7, 0]:
    correct = train_and_test(seed, 10, train_points, test_points)
    print(f"seed {seed}: {correct} of {len(test_points)} correct = {correct / len(test_points):.3f}")""",

    "mean": """import statistics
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
print("as a share of 200 questions:", mean / 200)""",

    "deviation": """scores = [132, 133, 115, 152, 144, 93, 149, 111]
mean = sum(scores) / len(scores)
total = 0.0
for score in scores:
    deviation = score - mean
    total = total + deviation
    side = "above" if deviation > 0 else "below"
    print(f"{score} - {mean} = {deviation:+.3f}  ({side} the mean)")
print("sum of the deviations:", total)""",

    "variance": """import math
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
print("numpy ddof=0, ddof=1:", np.var(scores), round(float(np.var(scores, ddof=1)), 3))""",

    "n-minus-1": """import random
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
print("(n - 1) / n times the true variance:", (n - 1) / n * true_variance)""",

    "standard-error": """import math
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
print("standard error of the mean of the eight runs:", round(se, 3))""",

    "interval": """import math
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
print("as a share of 200:", round((mean - half_width) / 200, 3), "to", round((mean + half_width) / 200, 3))""",

    "coverage": """import math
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
    print(f"n = {n:>3}, {name}: {covered} of {experiments} intervals contain the true mean = {covered / experiments:.3f}")""",

    "proportion": """import math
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
print("in questions out of 200:", round(low * n, 1), "to", round(high * n, 1))""",

    "wilson": """import math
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
print("scipy Wilson for 19 of 20:", round(check.low, 4), "to", round(check.high, 4))""",

    "bootstrap-hand": """import random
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
    print(f"resample {draw}: positions {positions} -> {resample} mean {sum(resample) / len(resample)}")""",

    "bootstrap": """import random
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
print("numpy percentile interval:", np.percentile(numpy_means, [2.5, 97.5]))""",

    "paired": "import math\nimport statistics\nfrom scipy import stats\n" + _AB + """n = len(a)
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
      " paired", round(stats.ttest_rel(b, a).pvalue, 3))""",

    "sign-test": """import math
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
print("scipy, 8 of 8:", stats.binomtest(8, 8, 0.5).pvalue, " 6 of 8:", stats.binomtest(6, 8, 0.5).pvalue)""",

    "mcnemar": """import math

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
print("discordant items:", only_a + only_b, " p =", round(mcnemar_exact(only_a, only_b), 4))""",

    "p-meaning": """import math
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
print("share of those where nothing was there:", round(false_alarms / significant, 3))""",

    "family": """alpha = 0.05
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
    print(f"p = {p}: times {m} = {adjusted:.2f} -> {verdict} the null")""",

    "holm": """alpha = 0.05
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
    print(f"p = {p}: Holm-adjusted {value:.2f} -> {verdict} the null")""",

    "effect-size": "import math\nimport statistics\nfrom statistics import NormalDist\n" + _AB + """differences = [score_b - score_a for score_a, score_b in zip(a, b)]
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
    print(f"{n:>9}   {p_b - p_a:.3f}   {se:.5f}     {z:>5.2f}  {p_value:.4f}")""",

    "power": """import math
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
    print(f"{n:>15}   {studies:>7}   {significant:>21}   {significant / studies:.2f}")""",

    "sentence": "import math\nimport statistics\n" + _AB + """n = len(a)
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
print(f"exact two-sided sign test p = {p_value:.4f}; one test, no correction).")""",
}

UNITS: list[str] = list(EXAMPLES)


def run_unit(name: str) -> str:
    """Run one lesson snippet in a fresh namespace and return what it printed."""
    if name not in EXAMPLES:
        raise KeyError(f"unknown unit {name!r}; choose one of {', '.join(UNITS)}")
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(EXAMPLES[name], f"stats:{name}", "exec"), {"__name__": f"stats_{name}"})
    return capture.getvalue()


# ---------------------------------------------------------------------------
# Typed reference functions: a second route to every quoted number.
# ---------------------------------------------------------------------------

Point = tuple[float, float, int]
TRAIN_SEED = 2026
TEST_SEED = 1208
TAIL_A = 10
TAIL_B = 20
Z95 = NormalDist().inv_cdf(0.975)


def make_points(count: int, seed: int, noise: float = 0.15) -> list[Point]:
    """`count` labelled points in the square; label is the side of x + y = 0, flipped with chance `noise`."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if not 0 <= noise <= 1:
        raise ValueError("noise must be between 0 and 1")
    rng = random.Random(seed)
    points: list[Point] = []
    for _ in range(count):
        x = rng.uniform(-1, 1)
        y = rng.uniform(-1, 1)
        label = 1 if x + y > 0 else -1
        if rng.random() < noise:
            label = -label
        points.append((x, y, label))
    return points


def item_results(seed: int, tail: int, train_points: Sequence[Point],
                 test_points: Sequence[Point]) -> list[int]:
    """Train a perceptron once (seed sets the starting weights and the order), average the
    last `tail` weight vectors, and return 1 (right) or 0 (wrong) for every test point."""
    if tail < 1 or tail > len(train_points):
        raise ValueError("tail must be between 1 and the number of training points")
    rng = random.Random(seed)
    w = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)]
    order = list(range(len(train_points)))
    rng.shuffle(order)
    history: list[list[float]] = []
    for i in order:
        x, y, label = train_points[i]
        if (w[0] * x + w[1] * y + w[2]) * label <= 0:
            w = [w[0] + 0.5 * label * x, w[1] + 0.5 * label * y, w[2] + 0.5 * label]
        history.append(w)
    w = [0.0, 0.0, 0.0]
    for old in history[-tail:]:
        w = [w[0] + old[0] / tail, w[1] + old[1] / tail, w[2] + old[2] / tail]
    return [1 if (w[0] * x + w[1] * y + w[2]) * label > 0 else 0 for x, y, label in test_points]


def train_and_test(seed: int, tail: int, train_points: Sequence[Point],
                   test_points: Sequence[Point]) -> int:
    """Number of test points answered correctly by one training run."""
    return sum(item_results(seed, tail, train_points, test_points))


def lesson_scores(seeds: Sequence[int] = tuple(range(8))) -> tuple[list[int], list[int]]:
    """Scores of method A (tail 10) and method B (tail 20) on the lesson's data."""
    train_points = make_points(200, TRAIN_SEED)
    test_points = make_points(200, TEST_SEED)
    a = [train_and_test(s, TAIL_A, train_points, test_points) for s in seeds]
    b = [train_and_test(s, TAIL_B, train_points, test_points) for s in seeds]
    return a, b


def agreement_table(seed: int = 0) -> tuple[int, int, int, int]:
    """(both right, only A right, only B right, both wrong) for one seed."""
    train_points = make_points(200, TRAIN_SEED)
    test_points = make_points(200, TEST_SEED)
    ra = item_results(seed, TAIL_A, train_points, test_points)
    rb = item_results(seed, TAIL_B, train_points, test_points)
    both = sum(1 for x, y in zip(ra, rb) if x and y)
    only_a = sum(1 for x, y in zip(ra, rb) if x and not y)
    only_b = sum(1 for x, y in zip(ra, rb) if y and not x)
    neither = sum(1 for x, y in zip(ra, rb) if not x and not y)
    return both, only_a, only_b, neither


def _need(values: Sequence[float], minimum: int) -> None:
    if len(values) < minimum:
        raise ValueError(f"need at least {minimum} value(s), got {len(values)}")


def mean(values: Sequence[float]) -> float:
    """Sum divided by count."""
    _need(values, 1)
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


def deviations(values: Sequence[float]) -> list[float]:
    """Each value minus the mean."""
    m = mean(values)
    return [v - m for v in values]


def variance(values: Sequence[float], ddof: int = 1) -> float:
    """Sum of squared deviations divided by (n - ddof). ddof=0: divide by n; ddof=1: by n - 1."""
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    _need(values, ddof + 1)
    total = 0.0
    for d in deviations(values):
        total += d * d
    return total / (len(values) - ddof)


def std(values: Sequence[float], ddof: int = 1) -> float:
    """Square root of the variance."""
    return math.sqrt(variance(values, ddof))


def standard_error(values: Sequence[float]) -> float:
    """Sample standard deviation divided by the square root of n."""
    return std(values, 1) / math.sqrt(len(values))


def mean_interval(values: Sequence[float], multiplier: float = Z95) -> tuple[float, float]:
    """mean ± multiplier × standard error."""
    if multiplier <= 0:
        raise ValueError("multiplier must be positive")
    m, se = mean(values), standard_error(values)
    return m - multiplier * se, m + multiplier * se


def _check_counts(k: int, n: int) -> None:
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need n >= 1 and 0 <= k <= n")


def proportion_se(k: int, n: int) -> float:
    """sqrt(p(1-p)/n) with p = k/n."""
    _check_counts(k, n)
    p = k / n
    return math.sqrt(p * (1 - p) / n)


def normal_proportion_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The normal-approximation ("Wald") interval p ± z × SE. It can leave [0, 1]."""
    half = z * proportion_se(k, n)
    return k / n - half, k / n + half


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson (1927) score interval for a proportion."""
    _check_counts(k, n)
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_probability(k: int, n: int, p: float) -> float:
    """Chance of exactly k successes in n independent tries, each with chance p."""
    _check_counts(k, n)
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def exact_coverage(n: int, p: float, method: str, z: float = 1.96) -> float:
    """Probability that the interval built from a Binomial(n, p) count contains p."""
    interval = {"normal": normal_proportion_interval, "wilson": wilson_interval}.get(method)
    if interval is None:
        raise ValueError("method must be 'normal' or 'wilson'")
    total = 0.0
    for k in range(n + 1):
        low, high = interval(k, n, z)
        if low <= p <= high:
            total += binomial_probability(k, n, p)
    return total


def bootstrap_means(values: Sequence[float], resamples: int, seed: int) -> list[float]:
    """Sorted means of `resamples` resamples drawn with replacement (random.choices stream)."""
    _need(values, 1)
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    rng = random.Random(seed)
    n = len(values)
    return sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))


def percentile_interval(sorted_values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    """Cut int((1 - confidence)/2 × B) values from each end of a sorted list."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    _need(sorted_values, 1)
    cut = int((1 - confidence) / 2 * len(sorted_values) + 1e-9)
    return sorted_values[cut], sorted_values[len(sorted_values) - cut - 1]


def unpaired_se(a: Sequence[float], b: Sequence[float]) -> float:
    """Standard error of mean(b) - mean(a) when the two lists are independent."""
    return math.sqrt(variance(a) / len(a) + variance(b) / len(b))


def paired_differences(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """b[i] - a[i]; the lists must line up item by item."""
    if len(a) != len(b):
        raise ValueError("paired lists must have the same length")
    return [y - x for x, y in zip(a, b)]


def sign_test_p(plus: int, minus: int) -> float:
    """Exact two-sided sign test: chance, if plus and minus are equally likely, of a split
    at least as lopsided as the one seen. Ties are left out before calling."""
    if plus < 0 or minus < 0:
        raise ValueError("counts must not be negative")
    n = plus + minus
    if n == 0:
        return 1.0
    ways = sum(math.comb(n, k) for k in range(min(plus, minus) + 1))
    return min(1.0, 2 * ways / 2 ** n)


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """Exact McNemar test: the sign test on the discordant items."""
    return sign_test_p(only_b, only_a)


def family_false_alarm(alpha: float, m: int) -> float:
    """Independent true-null tests: exact if each actual error rate is alpha.

    If alpha is only the tests' level (an upper bound), this is an upper bound.
    """
    if not 0 < alpha < 1 or m < 1:
        raise ValueError("need 0 < alpha < 1 and m >= 1")
    return 1 - (1 - alpha) ** m


def _check_p_values(p_values: Sequence[float]) -> None:
    _need(p_values, 1)
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be between 0 and 1")


def bonferroni(p_values: Sequence[float]) -> list[float]:
    """Each p-value times the number of tests, capped at 1."""
    _check_p_values(p_values)
    return [min(1.0, p * len(p_values)) for p in p_values]


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, in the original order."""
    _check_p_values(p_values)
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: p_values[j])):
        running = max(running, min(1.0, p_values[i] * (m - rank)))
        adjusted[i] = running
    return adjusted


def cohens_dz(differences: Sequence[float]) -> float:
    """Mean paired difference divided by the SD of the differences."""
    sd = std(differences)
    if sd == 0:
        raise ValueError("all differences are equal; d_z is undefined")
    return mean(differences) / sd


def two_proportion_z(p_a: float, p_b: float, n: int) -> tuple[float, float]:
    """(z, two-sided p) for two independent accuracies measured on n items each."""
    if n < 1 or not (0 < p_a < 1 and 0 < p_b < 1):
        raise ValueError("need n >= 1 and accuracies strictly between 0 and 1")
    se = math.sqrt(p_a * (1 - p_a) / n + p_b * (1 - p_b) / n)
    z = (p_b - p_a) / se
    return z, 2 * (1 - NormalDist().cdf(abs(z)))


def coverage(n: int, multiplier: float, experiments: int, seed: int,
             true_mean: float = 70.0, sigma: float = 5.0) -> float:
    """Share of `experiments` intervals mean ± multiplier × SE that contain the true mean."""
    if n < 2 or experiments < 1:
        raise ValueError("need n >= 2 and experiments >= 1")
    rng = random.Random(seed)
    covered = 0
    for _ in range(experiments):
        sample = [rng.gauss(true_mean, sigma) for _ in range(n)]
        low, high = mean_interval(sample, multiplier)
        covered += low <= true_mean <= high
    return covered / experiments


def experiment(seeds: Sequence[int], sizes: Sequence[int] = (3, 5, 10, 30, 100),
               experiments: int = 4000) -> str:
    """The Do block's table: coverage of the 'mean ± 1.96 SE' interval by sample size."""
    if not seeds:
        raise ValueError("give at least one seed")
    lines = ["seed    n  coverage_of_1.96_interval"]
    by_size: dict[int, list[float]] = {n: [] for n in sizes}
    for seed in seeds:
        for n in sizes:
            c = coverage(n, 1.96, experiments, seed)
            by_size[n].append(c)
            lines.append(f"{seed:>4}  {n:>3}  {c:.4f}")
    lines.append("")
    lines.append("  n  mean_coverage  min     max     target")
    for n in sizes:
        cs = by_size[n]
        lines.append(f"{n:>3}  {sum(cs) / len(cs):.4f}         {min(cs):.4f}  {max(cs):.4f}  0.9500")
    return "\n".join(lines) + "\n"


def make_figures(directory: Path) -> list[Path]:
    """Write math4b_seeds.png and math4b_coverage.png (author use only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    if "work" in directory.resolve().parts:
        raise ValueError("figures are author material; they never go under work/")
    directory.mkdir(parents=True, exist_ok=True)
    out = []

    a, b = lesson_scores()
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=110)
    for seed, (x, y) in enumerate(zip(a, b)):
        ax.plot([0, 1], [x, y], color="0.6", lw=1, zorder=1)
        ax.annotate(f"seed {seed}", (0, x), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7)
    ax.scatter([0] * 8, a, color="tab:blue", zorder=2, label="method A")
    ax.scatter([1] * 8, b, color="tab:orange", zorder=2, label="method B")
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], ["method A (average last 10)", "method B (average last 20)"])
    ax.set_ylabel("test questions right, out of 200")
    ax.set_title("Same seed, two methods: every line goes up")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path = directory / "math4b_seeds.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)

    rng = random.Random(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=110)
    misses = 0
    for i in range(100):
        sample = [rng.gauss(70.0, 5.0) for _ in range(8)]
        low, high = mean_interval(sample, 1.96)
        hit = low <= 70.0 <= high
        misses += not hit
        ax.plot([i, i], [low, high], color="0.55" if hit else "tab:red", lw=1.2)
    ax.axhline(70.0, color="black", ls="--", lw=1)
    ax.set_xlabel("simulated experiment number (8 runs each)")
    ax.set_ylabel("interval: mean ± 1.96 SE")
    ax.set_title(f"100 intervals; {misses} (red) miss the true mean 70")
    fig.tight_layout()
    path = directory / "math4b_coverage.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Math 4B lesson snippets and experiment.")
    parser.add_argument("--unit", choices=[*UNITS, "all"], help="run one lesson snippet, or all of them")
    parser.add_argument("--experiment", action="store_true", help="coverage table for the Do block")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--figures", type=Path, help="author only: write the two PNG figures here")
    args = parser.parse_args(argv)
    if args.figures:
        for path in make_figures(args.figures):
            print(path)
        return 0
    if args.experiment:
        print(experiment(args.seeds), end="")
        return 0
    if args.unit is None:
        parser.error("choose --unit NAME, --unit all, or --experiment")
    names = UNITS if args.unit == "all" else [args.unit]
    for name in names:
        if args.unit == "all":
            print(f"[{name}]")
        print(run_unit(name), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
