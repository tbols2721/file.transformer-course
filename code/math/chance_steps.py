#!/usr/bin/env python3
"""Math 4A: from a chance to cross-entropy, one idea at a time.

Companion script for tutorial/00_math_foundations_4a_chance_to_cross_entropy.md.

EXAMPLES holds the exact Python snippets printed in the lesson, one per unit. The
CLI runs a snippet in a fresh namespace and prints exactly what the lesson pastes.
The typed functions below compute the same quantities a second way, so the tests
can cross-check every quoted number. Nothing here reads or executes Markdown,
and importing this module writes nothing to disk.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit two-dice
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --unit all
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --experiment --seeds 0 1 2 3 4
    OMP_NUM_THREADS=4 .venv/bin/python -B code/math/chance_steps.py --figures DIR   # author only
"""
from __future__ import annotations

import argparse
import contextlib
from fractions import Fraction
import io
import math
from pathlib import Path
import random
from typing import Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# The lesson's snippets. Each string is printed verbatim in the lesson.
# ---------------------------------------------------------------------------

_DICE = """outcomes = []
for first in range(1, 7):
    for second in range(1, 7):
        outcomes.append((first, second))
"""

EXAMPLES: dict[str, str] = {
    "outcomes": """coin = ["heads", "tails"]
die = [1, 2, 3, 4, 5, 6]
print("coin outcomes:", coin)
print("number of coin outcomes:", len(coin))
print("die outcomes:", die)
print("number of die outcomes:", len(die))""",

    "two-dice": _DICE + """print("first six:", outcomes[:6])
print("last one:", outcomes[-1])
print("number of outcomes:", len(outcomes))""",

    "events": _DICE + """sum_is_7 = []
for first, second in outcomes:
    if first + second == 7:
        sum_is_7.append((first, second))
print("event 'sum is 7':", sum_is_7)
print("outcomes in the event:", len(sum_is_7))""",

    "probability": "from fractions import Fraction\n" + _DICE + """favourable = 0
for first, second in outcomes:
    if first + second == 7:
        favourable = favourable + 1
p = Fraction(favourable, len(outcomes))
print("favourable:", favourable, "total:", len(outcomes))
print("P(sum is 7) =", p)
print("as a decimal:", float(p))""",

    "rules": """from fractions import Fraction
die = [1, 2, 3, 4, 5, 6]
total = Fraction(0)
for face in die:
    p = Fraction(1, len(die))
    print(f"P({face}) = {p}   between 0 and 1: {0 <= p <= 1}")
    total = total + p
print("sum of all six probabilities:", total)""",

    "not-or-and": "from fractions import Fraction\n" + _DICE + """a = 0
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
print("right: P(A) + P(B) - P(A and B) =", Fraction(a + b - both, n))""",

    "simulation": """import random
random.seed(0)
for trials in [10, 100, 1000, 10000, 100000]:
    hits = 0
    for _ in range(trials):
        first = random.randint(1, 6)
        second = random.randint(1, 6)
        if first + second == 7:
            hits = hits + 1
    print(f"{trials:>6} trials: {hits:>5} hits, relative frequency {hits / trials:.4f}")
print(f"exact probability 1/6 ≈ {1 / 6:.4f}")""",

    "seed": """import random
for seed in [42, 42, 7]:
    random.seed(seed)
    rolls = []
    for _ in range(8):
        rolls.append(random.randint(1, 6))
    print("seed", seed, "->", rolls)""",

    "conditional": """from fractions import Fraction
studied_passed, studied_failed = 40, 10
skipped_passed, skipped_failed = 20, 30
studied = studied_passed + studied_failed
passed = studied_passed + skipped_passed
everyone = studied + skipped_passed + skipped_failed
print("P(passed) =", Fraction(passed, everyone))
print("P(passed | studied) =", Fraction(studied_passed, studied))
print("P(passed | skipped) =", Fraction(skipped_passed, skipped_passed + skipped_failed))
print("P(studied | passed) =", Fraction(studied_passed, passed))""",

    "independence": "from fractions import Fraction\n" + _DICE + """first_is_6 = 0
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
print("P(second is 6 | first is 6) =", Fraction(both_6, first_is_6))""",

    "bayes": """from fractions import Fraction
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
print("formula gives:", hit * prior / (hit * prior + false_alarm * (1 - prior)))""",

    "distribution": """from fractions import Fraction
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
print("table total:", total)""",

    "weighted": """import random
weather = ["sunny", "cloudy", "rain"]
weights = [0.6, 0.3, 0.1]
random.seed(0)
print("ten days:", random.choices(weather, weights=weights, k=10))
days = random.choices(weather, weights=weights, k=100000)
for name, w in zip(weather, weights):
    print(f"{name:>6}: weight {w}  frequency {days.count(name) / len(days):.4f}")""",

    "expected-value": """from fractions import Fraction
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
    print(f"average of {n:>6} simulated rolls: {total / n:.4f}")""",

    "variance": """from fractions import Fraction
import math
mean = Fraction(7, 2)
variance = Fraction(0)
for face in range(1, 7):
    distance = face - mean
    variance = variance + distance * distance * Fraction(1, 6)
    print(f"face {face}: distance {distance}, squared {distance * distance}")
print("variance =", variance, "≈", float(variance))
print("standard deviation =", math.sqrt(variance))""",

    "exp": """import math
print("e =", math.e)
print("math.exp(1) =", math.exp(1))
print("math.exp(2) =", math.exp(2), "  e * e =", math.e * math.e)
print("math.exp(0) =", math.exp(0))
print("math.exp(-1) =", math.exp(-1), "  1 / e =", 1 / math.e)
print("math.exp(0.1) =", math.exp(0.1))
print("math.exp(-30) =", math.exp(-30))""",

    "softmax": """import math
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
print("the probabilities add to", sum(probs))""",

    "temperature": """import math
scores = [2.0, 1.0, 0.1]
for t in [0.25, 0.5, 1.0, 2.0, 10.0]:
    exps = []
    for s in scores:
        exps.append(math.exp(s / t))
    total = sum(exps)
    row = ""
    for e in exps:
        row = row + f"{e / total:8.4f}"
    print(f"T = {t:>5}: {row}")""",

    "next-token": """import random
vocab = ["the", "cat", "sat", "on", "mat"]
probs = [0.40, 0.25, 0.15, 0.12, 0.08]
print("probabilities add to", sum(probs))
random.seed(0)
print("five samples:", random.choices(vocab, weights=probs, k=5))
draws = random.choices(vocab, weights=probs, k=10000)
for word, p in zip(vocab, probs):
    print(f"{word:>4}: p = {p:.2f}  frequency in 10000 draws = {draws.count(word) / 10000:.4f}")
print("greedy choice:", vocab[probs.index(max(probs))])""",

    "log2": """import math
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
print("math.log2(2 * 4) =", math.log2(2 * 4), "= math.log2(2) + math.log2(4) =", math.log2(2) + math.log2(4))""",

    "ln": """import math
print("math.log(math.e) =", math.log(math.e))
print("math.log(1) =", math.log(1))
print("math.log(8) =", math.log(8))
print("math.log(2) =", math.log(2))
print("math.log(8) / math.log(2) =", math.log(8) / math.log(2))
print("math.log2(8) * math.log(2) =", math.log2(8) * math.log(2))
print("math.exp(math.log(0.3)) =", math.exp(math.log(0.3)))""",

    "surprise": """import math
for p in [1, 0.5, 0.25, 0.125, 0.01]:
    print(f"p = {p:<6} surprise = log2(1/p) = {math.log2(1 / p):.4f} bits")
print("two fair coins both heads:", math.log2(1 / (0.5 * 0.5)), "bits")""",

    "entropy": """import math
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
print("uniform over 3:", hu, "bits")""",

    "cross-entropy": """import math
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
print("extra cost of the wrong belief =", ce - h, "bits")""",

    "torch-check": """import math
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
print("in bits:", round(loss / math.log(2), 6))""",

    "training-loss": """import math
for p_correct in [0.9, 0.5, 0.1, 0.01]:
    loss = -math.log(p_correct)
    bits = loss / math.log(2)
    print(f"p(correct) = {p_correct:<4}  loss = {loss:.4f} nats ≈ {bits:.4f} bits")""",

    "perplexity": """import math
for p_correct in [0.9, 0.5, 0.1, 0.01]:
    loss = -math.log(p_correct)
    print(f"p(correct) = {p_correct:<4}  loss = {loss:.4f}  perplexity = {math.exp(loss):.4f}")
losses = [-math.log(0.5), -math.log(0.25), -math.log(0.125)]
average = sum(losses) / len(losses)
print("three tokens: average loss", round(average, 4), " perplexity", round(math.exp(average), 4))
V = 5
uniform_loss = -math.log(1 / V)
print("uniform over 5: loss", round(uniform_loss, 4), " ln 5 =", round(math.log(V), 4), " perplexity", round(math.exp(uniform_loss), 4))""",

    "check-total": """import math
table = {"sunny": 0.5, "cloudy": 0.3, "rain": 0.3}
total = sum(table.values())
print("total:", total)
print("equal to 1.0?", total == 1.0)
print("close to 1.0?", math.isclose(total, 1.0))
good = {"sunny": 0.6, "cloudy": 0.3, "rain": 0.1}
print("good table total:", sum(good.values()), " close to 1.0?", math.isclose(sum(good.values()), 1.0))""",

    "log-zero": """import math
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
print("torch clamp:", torch.log(torch.clamp(probs, min=eps)))""",

    "float-sums": """from fractions import Fraction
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
print("sum() of ten 0.1s:", sum([0.1] * 10))""",
}

UNITS: list[str] = list(EXAMPLES)


def run_unit(name: str) -> str:
    """Run one lesson snippet in a fresh namespace and return what it printed."""
    if name not in EXAMPLES:
        raise KeyError(f"unknown unit {name!r}; choose one of {', '.join(UNITS)}")
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(EXAMPLES[name], f"chance:{name}", "exec"), {"__name__": f"chance_{name}"})
    return capture.getvalue()


# ---------------------------------------------------------------------------
# Typed reference functions: a second route to every quoted number.
# ---------------------------------------------------------------------------

Outcome = tuple[int, int]


def two_dice_outcomes() -> list[Outcome]:
    """All 36 ordered (first, second) results of rolling two six-sided dice."""
    return [(a, b) for a in range(1, 7) for b in range(1, 7)]


def event(outcomes: Iterable[Outcome], keep: Callable[[Outcome], bool]) -> list[Outcome]:
    """The outcomes for which ``keep`` is true, in their original order."""
    return [o for o in outcomes if keep(o)]


def probability(favourable: Sequence[object], outcomes: Sequence[object]) -> Fraction:
    """Favourable count over total count, for equally likely outcomes."""
    if len(outcomes) == 0:
        raise ValueError("the list of all outcomes is empty; probability is undefined")
    if len(favourable) > len(outcomes):
        raise ValueError("an event cannot hold more outcomes than the whole list")
    return Fraction(len(favourable), len(outcomes))


def sum_distribution() -> dict[int, Fraction]:
    """Probability of each total from 2 to 12 when two fair dice are rolled."""
    counts: dict[int, int] = {}
    for a, b in two_dice_outcomes():
        counts[a + b] = counts.get(a + b, 0) + 1
    return {s: Fraction(c, 36) for s, c in sorted(counts.items())}


def frequency_table(seed: int, trial_counts: Sequence[int]) -> list[tuple[int, int, float]]:
    """(trials, hits, relative frequency) of 'sum is 7', one shared seeded stream.

    Uses ``random.Random(seed)``, which produces the same stream as
    ``random.seed(seed)`` followed by calls on the module-level functions.
    """
    rng = random.Random(seed)
    rows = []
    for trials in trial_counts:
        if trials <= 0:
            raise ValueError("trial counts must be positive")
        hits = sum(1 for _ in range(trials) if rng.randint(1, 6) + rng.randint(1, 6) == 7)
        rows.append((trials, hits, hits / trials))
    return rows


def bayes_by_counting(people: int, prevalence: Fraction, sensitivity: Fraction,
                      false_positive_rate: Fraction) -> dict[str, int | Fraction]:
    """Count a population through a test; return the cells and both conditionals."""
    for name, value in [("prevalence", prevalence), ("sensitivity", sensitivity),
                        ("false_positive_rate", false_positive_rate)]:
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must lie between 0 and 1")
    have = people * prevalence
    healthy = people - have
    tp = have * sensitivity
    fp = healthy * false_positive_rate
    for cell in (have, tp, fp):
        if Fraction(cell).denominator != 1:
            raise ValueError("choose a population size that makes every count whole")
    positive = tp + fp
    if positive == 0:
        raise ValueError("no positive tests; P(condition | positive) is undefined")
    return {"have": int(have), "healthy": int(healthy), "true_positive": int(tp),
            "false_positive": int(fp), "positive": int(positive),
            "p_condition_given_positive": Fraction(tp) / Fraction(positive),
            "p_positive_given_condition": sensitivity}


def check_distribution(probs: Sequence[float | Fraction]) -> None:
    """Raise ValueError unless every entry is in [0, 1] and the entries sum to 1."""
    if len(probs) == 0:
        raise ValueError("a distribution needs at least one outcome")
    if any(p < 0 or p > 1 for p in probs):
        raise ValueError("every probability must lie between 0 and 1")
    total = sum(probs)
    ok = total == 1 if all(isinstance(p, Fraction) for p in probs) else math.isclose(total, 1.0)
    if not ok:
        raise ValueError(f"probabilities must sum to 1, got {total}")


def expected_value(values: Sequence[float | Fraction], probs: Sequence[float | Fraction]) -> float | Fraction:
    """Sum of value times probability."""
    if len(values) != len(probs):
        raise ValueError("values and probabilities must have the same length")
    check_distribution(probs)
    return sum(v * p for v, p in zip(values, probs))


def variance(values: Sequence[float | Fraction], probs: Sequence[float | Fraction]) -> float | Fraction:
    """Probability-weighted average squared distance from the expected value."""
    mu = expected_value(values, probs)
    return sum((v - mu) ** 2 * p for v, p in zip(values, probs))


def softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """exp(score / T) for each score, divided by their sum.

    Subtracting the largest score first leaves the result unchanged and avoids
    overflow; the lesson's loop omits that step because its scores are small.
    """
    if len(scores) == 0:
        raise ValueError("softmax needs at least one score")
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    top = max(scores)
    exps = [math.exp((s - top) / temperature) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def surprise_bits(p: float) -> float:
    """log2(1/p): the surprise of an outcome with probability p, in bits."""
    if not 0 < p <= 1:
        raise ValueError("surprise needs 0 < p <= 1; an impossible outcome has no finite surprise")
    return math.log2(1 / p)


def entropy_bits(p: Sequence[float]) -> float:
    """Average surprise under p; outcomes with p = 0 contribute nothing."""
    check_distribution(p)
    return sum(pi * surprise_bits(pi) for pi in p if pi > 0)


def cross_entropy_bits(p: Sequence[float], q: Sequence[float]) -> float:
    """Average surprise under belief q when outcomes follow p; infinite if q misses p's support."""
    if len(p) != len(q):
        raise ValueError("p and q must list the same outcomes")
    check_distribution(p)
    check_distribution(q)
    total = 0.0
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            return math.inf
        total += pi * surprise_bits(qi)
    return total


def nats_to_bits(nats: float) -> float:
    """Divide by ln 2."""
    return nats / math.log(2)


def perplexity(loss_nats: float) -> float:
    """exp(average loss in nats): the effective number of equally likely choices."""
    if loss_nats < 0:
        raise ValueError("a cross-entropy loss cannot be negative")
    return math.exp(loss_nats)


# ---------------------------------------------------------------------------
# The Do-block experiment and the optional author figures.
# ---------------------------------------------------------------------------

EXPERIMENT_TRIALS = (10, 100, 1000, 10000, 100000)


def experiment(seeds: Sequence[int], trial_counts: Sequence[int] = EXPERIMENT_TRIALS) -> str:
    """Table of |relative frequency - 1/6| for 'sum is 7', one row per seed and size.

    Each (seed, size) cell restarts ``random.Random(seed)``, so the result does not
    depend on the order in which sizes are run. Within one seed the runs are nested
    (the larger run begins with the smaller run's rolls); seeds give independent repeats.
    """
    if not seeds:
        raise ValueError("give at least one seed")
    exact = 1 / 6
    lines = ["seed  trials  frequency  abs_error"]
    by_size: dict[int, list[float]] = {n: [] for n in trial_counts}
    for seed in seeds:
        for n in trial_counts:
            (_, _, freq), = frequency_table(seed, [n])
            err = abs(freq - exact)
            by_size[n].append(err)
            lines.append(f"{seed:>4}  {n:>6}  {freq:.5f}    {err:.5f}")
    lines.append("")
    lines.append("trials  mean_abs_error  min      max      mean_error_x_sqrt(trials)")
    for n in trial_counts:
        errs = by_size[n]
        mean = sum(errs) / len(errs)
        lines.append(f"{n:>6}  {mean:.5f}         {min(errs):.5f}  {max(errs):.5f}  {mean * math.sqrt(n):.3f}")
    return "\n".join(lines) + "\n"


def make_figures(directory: Path) -> list[Path]:
    """Write math4a_frequency.png and math4a_temperature.png (author use only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    if "work" in directory.resolve().parts:
        raise ValueError("figures are author material; they never go under work/")
    directory.mkdir(parents=True, exist_ok=True)
    out = []

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=110)
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        hits, xs, ys = 0, [], []
        for i in range(1, 100001):
            hits += rng.randint(1, 6) + rng.randint(1, 6) == 7
            if i >= 10 and (i < 100 or i % 50 == 0):
                xs.append(i)
                ys.append(hits / i)
        ax.plot(xs, ys, lw=1.2, label=f"seed {seed}")
    ax.axhline(1 / 6, color="black", ls="--", lw=1, label="exact 1/6")
    ax.set_xscale("log")
    ax.set_xlabel("number of simulated rolls of two dice (log scale)")
    ax.set_ylabel("running frequency of 'sum is 7'")
    ax.set_title("Relative frequency settles near the probability")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = directory / "math4a_frequency.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=110)
    temps = [0.25, 0.5, 1.0, 2.0, 10.0]
    names = ["score 2.0", "score 1.0", "score 0.1"]
    width = 0.25
    for k, name in enumerate(names):
        ax.bar([i + (k - 1) * width for i in range(len(temps))],
               [softmax([2.0, 1.0, 0.1], t)[k] for t in temps], width, label=name)
    ax.set_xticks(range(len(temps)), [f"T = {t}" for t in temps])
    ax.set_ylabel("softmax probability")
    ax.set_ylim(0, 1)
    ax.set_title("Low temperature sharpens, high temperature flattens")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = directory / "math4a_temperature.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Math 4A lesson snippets and experiment.")
    parser.add_argument("--unit", choices=[*UNITS, "all"], help="run one lesson snippet, or all of them")
    parser.add_argument("--experiment", action="store_true", help="frequency-error table for the Do block")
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
