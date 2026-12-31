#!/usr/bin/env python3
"""Math 1D: exponents, roots and logarithms, one idea at a time.

Every subcommand prints one transcript quoted in
tutorial/00_math_foundations_1d_exponents_and_logarithms.md. The functions are
small, typed and documented so a reader can rebuild each one from a blank file.

Importing this module has no side effects. Only the ``figures`` subcommand
writes files, and only into the directory given with ``--out-dir``.

Usage (repository root):
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py pattern
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py doubling
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py growth
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py compound
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py logtable
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py underflow
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py loss
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py experiment
    OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py figures --out-dir DIR
"""
from __future__ import annotations

import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Sequence

#: Half of the smallest positive float (2**-1074). An exact positive product at
#: or below this size rounds to 0.0 if rounded once under round-half-to-even.
HALF_SMALLEST_SUBNORMAL_LOG2 = -1075

#: The probabilities used in the underflow demonstration: one group of four,
#: repeated 100 times, so 400 factors whose group product is 0.0003.
UNDERFLOW_GROUP = (0.1, 0.2, 0.05, 0.3)


# --------------------------------------------------------------------------- powers
def power_by_loop(base: int | Fraction, exponent: int) -> int | Fraction:
    """Return ``base ** exponent`` by repeated multiplication or division.

    A positive exponent multiplies ``exponent`` copies of the base, starting
    from 1. Exponent 0 multiplies no copies and returns the starting 1. A
    negative exponent starts from 1 and divides by the base ``-exponent``
    times, using exact fractions so no rounding occurs.
    """
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise TypeError("power_by_loop needs a whole-number exponent")
    if exponent < 0 and base == 0:
        raise ZeroDivisionError("0 to a negative power would divide by zero")
    result: int | Fraction = 1
    if exponent >= 0:
        for _ in range(exponent):
            result = result * base
        return result
    result = Fraction(1)
    for _ in range(-exponent):
        result = result / base
    return result


def pattern_rows(base: int, high: int, low: int) -> list[tuple[int, Fraction]]:
    """Start at ``base**high`` and divide by ``base`` once per step down to ``low``.

    The rows show why exponent 0 gives 1 and a negative exponent gives a
    reciprocal: each step down in the exponent divides by the base.
    """
    if base == 0:
        raise ZeroDivisionError("the pattern divides by the base, so the base cannot be 0")
    if low > high:
        raise ValueError("low must not exceed high")
    value = Fraction(base) ** high
    rows = [(high, value)]
    for exponent in range(high - 1, low - 1, -1):
        value = value / base
        rows.append((exponent, value))
    return rows


def doubling_rows(steps: int) -> list[tuple[int, int, Fraction]]:
    """Return (step, doubled, halved) for a loop that doubles 1 and halves 2**steps."""
    up, down = 1, Fraction(2 ** steps)
    rows = [(0, up, down)]
    for step in range(1, steps + 1):
        up = up * 2
        down = down / 2
        rows.append((step, up, down))
    return rows


def growth_rows(ns: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Return (n, 10*n, n**2, 2**n) for each n: linear, quadratic, exponential."""
    return [(n, 10 * n, n ** 2, 2 ** n) for n in ns]


def first_n_where_exponential_stays_ahead(other, limit: int = 200) -> int:
    """Smallest n such that 2**m > other(m) for every m from n up to ``limit``.

    This is a finite check over 1..limit, not a proof for every n.
    """
    answer = None
    for n in range(limit, 0, -1):
        if 2 ** n > other(n):
            answer = n
        else:
            break
    if answer is None:
        raise ValueError("2**n is not ahead at the limit")
    return answer


# --------------------------------------------------------------------------- the number e
def compound_rows(ns: Sequence[int]) -> list[tuple[int, float, float, float]]:
    """Return (n, stored offset, n * stored offset, (1 + 1/n)**n) in float arithmetic.

    The stored offset is ``(1 + 1/n) - 1`` as the computer holds it. When it
    differs from the exact 1/n, the result drifts away from e.
    """
    rows = []
    for n in ns:
        base = 1 + 1 / n
        offset = base - 1
        rows.append((n, offset, n * offset, base ** n))
    return rows


# --------------------------------------------------------------------------- logarithms
def power_table(base: float, exponents: Sequence[int]) -> list[tuple[int, float]]:
    """Return (k, base**k) for each whole-number exponent k."""
    return [(k, base ** k) for k in exponents]


def log_by_table(base: float, y: float, decimals: int) -> tuple[Fraction, list[tuple[Fraction, float]]]:
    """Find log_base(y) one decimal digit at a time, by asking "which exponent?".

    Start from the largest whole number k with base**k <= y. Then, for each
    decimal place, keep adding one step (1/10, then 1/100, ...) while the power
    stays at or below y. Returns the estimate (rounded down to ``decimals``
    places) and the trace of accepted exponents with their powers.
    Needs base > 1 and y >= 1, which keeps the walk upward.
    """
    if base <= 1:
        raise ValueError("log_by_table walks upward, so it needs base > 1")
    if y < 1:
        raise ValueError("log_by_table needs y >= 1; use 1/y and negate for 0 < y < 1")
    x = Fraction(0)
    while base ** float(x + 1) <= y:
        x += 1
    trace = [(x, base ** float(x))]
    for place in range(1, decimals + 1):
        step = Fraction(1, 10 ** place)
        while base ** float(x + step) <= y:
            x += step
        trace.append((x, base ** float(x)))
    return x, trace


def running_product(probs: Sequence[float]) -> list[float]:
    """Return the running product after each factor, left to right, in float arithmetic."""
    out, product = [], 1.0
    for p in probs:
        product = product * p
        out.append(product)
    return out


def sum_of_logs(probs: Sequence[float]) -> float:
    """Return the sum of natural logs, the log of the product without forming the product."""
    total = 0.0
    for p in probs:
        if p <= 0:
            raise ValueError("every probability must be positive to take its log")
        total = total + math.log(p)
    return total


def underflow_count(p: float, cap: int = 20000) -> tuple[int | None, float]:
    """Multiply 1.0 by p repeatedly; return (factors until the product is 0.0, last product).

    Returns (None, product) if the product has not reached 0.0 after ``cap``
    factors. For p > 0.5 the product can stick at a tiny nonzero value,
    because rounding returns it to the same float.
    """
    if not 0 < p < 1:
        raise ValueError("p must lie strictly between 0 and 1")
    product, k = 1.0, 0
    while product != 0.0:
        if k == cap:
            return None, product
        product = product * p
        k += 1
    return k, product


def predicted_underflow_count(p: float) -> int:
    """Predict the first zero if exact p**k is rounded only once, using logarithms.

    This is a baseline, not a guarantee for a loop that rounds each product.

    p**k <= 2**-1075 is the same as k * log(p) <= -1075 * log(2). Dividing by the
    negative log(p) flips the inequality: k >= 1075 * log(2) / log(1/p).
    """
    if not 0 < p < 1:
        raise ValueError("p must lie strictly between 0 and 1")
    bound = -HALF_SMALLEST_SUBNORMAL_LOG2 * math.log(2) / -math.log(p)
    # The 1e-9 guard stops a float quotient such as 1075.0000000000002 (exactly
    # 1075 for p = 0.5) from being pushed up to the next whole number.
    return math.ceil(bound - 1e-9)


def neg_log_rows(ps: Sequence[float]) -> list[tuple[float, float, float, float]]:
    """Return (p, -ln p, -log2 p, exp(-ln p)) for each probability p."""
    rows = []
    for p in ps:
        nats = -math.log(p)
        rows.append((p, nats, -math.log2(p), math.exp(nats)))
    return rows


# --------------------------------------------------------------------------- transcripts
def _frac(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def show_pattern() -> str:
    lines = []
    for base, high, low in ((2, 4, -3), (10, 3, -3)):
        lines.append(f"base {base}: each step down divides by {base}")
        for exponent, value in pattern_rows(base, high, low):
            lines.append(f"  {base}**{exponent:<3} = {_frac(value)}")
    return "\n".join(lines) + "\n"


def show_doubling() -> str:
    lines = ["step  doubling from 1  halving from 1024"]
    for step, up, down in doubling_rows(10):
        lines.append(f"{step:>4}  {up:>15}  {_frac(down):>17}")
    return "\n".join(lines) + "\n"


GROWTH_NS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 30, 40, 50, 64)


def show_growth() -> str:
    lines = [f"{'n':>3}  {'10*n':>5}  {'n**2':>5}  {'2**n':>22}"]
    for n, lin, quad, exp in growth_rows(GROWTH_NS):
        lines.append(f"{n:>3}  {lin:>5}  {quad:>5}  {exp:>22,}")
    lines.append("2**n stays ahead of n**2 from n = "
                 f"{first_n_where_exponential_stays_ahead(lambda m: m * m)}"
                 " (checked up to n = 200)")
    lines.append("2**n stays ahead of 10*n from n = "
                 f"{first_n_where_exponential_stays_ahead(lambda m: 10 * m)}"
                 " (checked up to n = 200)")
    return "\n".join(lines) + "\n"


COMPOUND_NS = (1, 2, 10, 100, 1000, 10 ** 6, 10 ** 9, 10 ** 12, 10 ** 15, 10 ** 16)


def show_compound() -> str:
    lines = [f"{'n':>17}  {'stored (1+1/n)-1':>22}  {'n*offset':>18}  {'(1+1/n)**n':>18}"]
    for n, offset, scaled, value in compound_rows(COMPOUND_NS):
        lines.append(f"{n:>17}  {offset!r:>22}  {scaled!r:>18}  {value!r:>18}")
    lines.append(f"math.e = {math.e!r}")
    return "\n".join(lines) + "\n"


def show_logtable() -> str:
    lines = []
    for label, base, y in (("2", 2.0, 10.0), ("10", 10.0, 2.0), ("e", math.e, 10.0)):
        if base == 10.0:
            table = power_table(base, range(-1, 2))
        else:
            table = power_table(base, range(0, 5))
        lines.append(f"Which exponent of {label} gives {y:g}?")
        lines.append("  table: " + ", ".join(f"{label}**{k} = {v:.4g}" for k, v in table))
        if y >= 1 and base ** 0 <= y:
            estimate, trace = log_by_table(base, y, 3)
            for place, (x, power) in enumerate(trace):
                lines.append(f"  {label}**{float(x):<6.{place}f} = {power:.6f}  (still <= {y:g})")
            lines.append(f"  so log_{label}({y:g}) is between {float(estimate):g} and "
                         f"{float(estimate + Fraction(1, 1000)):g}")
    lines.append(f"math.log2(10)  = {math.log2(10)!r}")
    lines.append(f"math.log10(2)  = {math.log10(2)!r}")
    lines.append(f"math.log(10)   = {math.log(10)!r}")
    return "\n".join(lines) + "\n"


def show_underflow() -> str:
    probs = list(UNDERFLOW_GROUP) * 100
    products = running_product(probs)
    lines = [f"{len(probs)} probabilities; one group of four multiplies to "
             f"{UNDERFLOW_GROUP[0] * UNDERFLOW_GROUP[1] * UNDERFLOW_GROUP[2] * UNDERFLOW_GROUP[3]!r}"]
    for k in (4, 8, 100, 200, 300, 340, 360, 364, 368, 400):
        lines.append(f"  product of the first {k:>3}: {products[k - 1]!r}")
    first_zero = next(i for i, v in enumerate(products, 1) if v == 0.0)
    lines.append(f"first factor count where the product is 0.0: {first_zero}")
    total = sum_of_logs(probs)
    lines.append(f"sum of natural logs:  {total!r}")
    log10_total = total / math.log(10)
    exponent = math.floor(log10_total)
    lines.append(f"same sum in base 10: {log10_total!r}")
    lines.append(f"so the true product is about {10 ** (log10_total - exponent):.4f}e{exponent}")
    return "\n".join(lines) + "\n"


LOSS_PS = (0.9, 0.5, 0.1, 0.01)


def show_loss() -> str:
    lines = [f"{'p':>5}  {'-ln p (nats)':>13}  {'-log2 p (bits)':>15}  {'exp(-ln p)':>11}"]
    for p, nats, bits, ppl in neg_log_rows(LOSS_PS):
        lines.append(f"{p:>5}  {nats:>13.4f}  {bits:>15.4f}  {ppl:>11.4f}")
    return "\n".join(lines) + "\n"


EXPERIMENT_PS = (0.5, 0.3, 0.1, 0.01, 0.001, 0.6, 0.9)


def show_experiment(ps: Sequence[float]) -> str:
    lines = [f"{'p':>6}  {'predicted k':>11}  {'observed k':>10}  result"]
    for p in ps:
        predicted = predicted_underflow_count(p)
        observed, last = underflow_count(p)
        if observed is None:
            if last * p == last:
                lines.append(f"{p:>6g}  {predicted:>11}  {'never':>10}  stuck at {last!r} after 20000 factors")
            else:
                lines.append(f"{p:>6g}  {predicted:>11}  {'>20000':>10}  "
                             f"not zero after 20000 factors; still decreasing (last {last!r})")
        else:
            verdict = "match" if observed == predicted else f"off by {observed - predicted:+d}"
            lines.append(f"{p:>6g}  {predicted:>11}  {observed:>10}  {verdict}")
    return "\n".join(lines) + "\n"


def make_figures(out_dir: Path) -> list[Path]:
    """Write math1d_growth.png into ``out_dir``: 10n, n**2, 2**n on linear and log axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ns = list(range(0, 21))
    series = [("10*n (linear)", [10 * n for n in ns], "#1f77b4", "-"),
              ("n**2 (quadratic)", [n * n for n in ns], "#ff7f0e", "--"),
              ("2**n (exponential)", [2 ** n for n in ns], "#2ca02c", "-.")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=100)
    for ax, scale in zip(axes, ("linear", "log")):
        for label, ys, colour, style in series:
            xs = ns if scale == "linear" else ns[1:]
            ys = ys if scale == "linear" else ys[1:]
            ax.plot(xs, ys, style, color=colour, label=label, marker="o", markersize=3)
        ax.set_yscale(scale)
        ax.set_xlabel("n")
        ax.set_title(f"{scale} y-axis")
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel("value")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = out_dir / "math1d_growth.png"
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return [path]


SHOW = {
    "pattern": show_pattern,
    "doubling": show_doubling,
    "growth": show_growth,
    "compound": show_compound,
    "logtable": show_logtable,
    "underflow": show_underflow,
    "loss": show_loss,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in SHOW:
        sub.add_parser(name)
    exp = sub.add_parser("experiment", help="predict and count factors until a float product is 0.0")
    exp.add_argument("--p", type=float, nargs="+", default=list(EXPERIMENT_PS))
    fig = sub.add_parser("figures", help="write the lesson figure")
    fig.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in SHOW:
        sys.stdout.write(SHOW[args.command]())
    elif args.command == "experiment":
        sys.stdout.write(show_experiment(args.p))
    else:
        for path in make_figures(args.out_dir):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
