"""f063.py -- figures for prereq lesson 063 (floating point, rounding and error).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
"""
from __future__ import annotations

import math
import struct
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _bits(x: float) -> str:
    return format(int.from_bytes(struct.pack(">d", x), "big"), "064b")


def _bit_fields(plt, path: Path, values=(1.0, 0.1)) -> Path:
    """The 64 bits of each value as boxes: 1 sign bit, 11 exponent bits, 52 fraction bits."""
    fig, axes = plt.subplots(len(values), 1, figsize=(13, 2.5 * len(values) + 0.6))
    if len(values) == 1:
        axes = [axes]
    for ax, x in zip(axes, values):
        bits = _bits(x)
        for i, bit in enumerate(bits):
            if i == 0:
                colour, hatch = RED, "xx"
            elif i < 12:
                colour, hatch = ORANGE, "//"
            else:
                colour, hatch = BLUE, ""
            ax.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=colour, edgecolor="black", hatch=hatch,
                                       alpha=0.45, linewidth=0.6))
            ax.text(i + 0.5, 0.5, bit, ha="center", va="center", fontsize=8.5, fontweight="bold")
        E = int(bits[1:12], 2)
        k = int(bits[12:], 2)
        ax.text(-0.3, 0.5, "sign bit", ha="right", va="center", fontsize=10, color=RED)
        ax.text(1.0, 1.2, f"11 exponent bits: E = {E}, e = E - 1023 = {E - 1023}", ha="left", va="bottom",
                fontsize=10)
        ax.text(38, 1.2, f"52 fraction bits: k = {k}", ha="center", va="bottom", fontsize=10, color=BLUE)
        for pos, label in [(0, "63"), (1, "62"), (11, "52"), (12, "51"), (63, "0")]:
            ax.text(pos + 0.5, -0.15, label, ha="center", va="top", fontsize=8, color=GREY)
        ax.text(-0.3, -0.15, "bit number", ha="right", va="top", fontsize=8, color=GREY)
        ax.set_xlim(-5.5, 64.5)
        ax.set_ylim(-0.7, 2.0)
        ax.axis("off")
        ax.set_title(f"x = {x!r}    value = (-1)^{bits[0]} x (1 + k / 2^52) x 2^{E - 1023}    hex {x.hex()}",
                     fontsize=11, loc="left")
    fig.suptitle("A binary64 float is 64 bits in three fields: sign (crossed), exponent (striped), fraction (plain)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _toy_number_line(plt, path: Path, fraction_bits: int = 2) -> Path:
    """Every positive value of a toy float format on one number line; the gap doubles at each power of two."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    colours = [BLUE, ORANGE, GREEN, PURPLE]
    markers = ["o", "s", "^", "D"]
    count = 2 ** fraction_bits
    for idx, e in enumerate(range(-1, 3)):
        values = [(1 + Fraction(k, count)) * Fraction(2) ** e for k in range(count)]
        xs = [float(v) for v in values]
        ax.plot(xs, [0] * len(xs), linestyle="none", marker=markers[idx], markersize=10, color=colours[idx],
                label=f"e = {e}: gap {Fraction(2) ** (e - fraction_bits)}", zorder=3)
        ax.axvline(2.0 ** e, color=GREY, linestyle=":", linewidth=1)
        ax.text(2.0 ** e, 0.62 if idx % 2 else 1.0, f"2^{e} = {Fraction(2) ** e}", ha="center", va="bottom",
                fontsize=10, color=GREY, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        mid = (xs[0] + xs[1]) / 2
        if e >= 0:
            ax.annotate("", xy=(xs[0], -0.3), xytext=(xs[1], -0.3), arrowprops=dict(arrowstyle="<->", color="black"))
            ax.text(mid, -0.38, f"gap {Fraction(2) ** (e - fraction_bits)}", ha="center", va="top", fontsize=10)
    ax.axvline(8.0, color=GREY, linestyle=":", linewidth=1)
    ax.text(8.0, 0.62, "2^3 = 8\n(not in the toy\nformat: overflow)", ha="right", va="bottom", fontsize=9, color=GREY)
    ax.hlines(0, 0, 8.2, color="black", linewidth=1)
    ax.plot([0], [0], marker="|", markersize=16, color="black")
    ax.text(0, -0.38, "0", ha="center", va="top", fontsize=10)
    ax.set_xlim(-0.3, 8.4)
    ax.set_ylim(-1.0, 1.5)
    ax.set_yticks([])
    ax.set_xlabel("value on the real number line")
    ax.set_title(f"Toy format (1 + k/{count}) x 2^e: {count} values per binade, and the gap doubles at each power of two",
                 fontsize=12)
    ax.legend(loc="upper center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.22))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FORMATS = [  # name, significand bits p, smallest normal exponent, largest exponent, colour, line style
    ("binary64 (float64)", 53, -1022, 1023, BLUE, "-"),
    ("binary32 (float32)", 24, -126, 127, ORANGE, "--"),
    ("binary16 (float16)", 11, -14, 15, GREEN, "-."),
    ("bfloat16", 8, -126, 127, RED, ":"),
]


def _spacing_vs_magnitude(plt, path: Path, lo_exp: int = -20, hi_exp: int = 60) -> Path:
    """Gap to the next float against magnitude, for four formats, on log-log axes (a staircase)."""
    fig, ax = plt.subplots(figsize=(10.5, 6))
    for name, p, emin, emax, colour, style in FORMATS:
        xs, ys = [], []
        for e in range(max(lo_exp, emin), min(hi_exp, emax) + 1):
            gap = 2.0 ** (e - (p - 1))
            xs += [2.0 ** e, 2.0 ** (e + 1)]
            ys += [gap, gap]
        ax.plot(xs, ys, color=colour, linestyle=style, linewidth=2, label=f"{name}: gap = 2^(e - {p - 1})")
        if emax < hi_exp:
            ax.plot([2.0 ** (emax + 1)], [2.0 ** (emax - (p - 1))], marker="x", color=colour, markersize=10,
                    markeredgewidth=2)
            ax.annotate(f"{name.split()[0]} ends here\n(largest finite value is below 2^{emax + 1})",
                        xy=(2.0 ** (emax + 1), 2.0 ** (emax - (p - 1))), xytext=(2.0 ** 30, 2.0 ** -45),
                        fontsize=9, arrowprops=dict(arrowstyle="->", color=colour), color="black")
    ax.axhline(1.0, color=GREY, linewidth=1, linestyle=":")
    ax.text(2.0 ** lo_exp * 1.5, 1.8, "gap = 1: above this line\nsome whole numbers are skipped", fontsize=9,
            color="black")
    for name, p, emin, emax, colour, style in FORMATS:
        if p - 1 <= hi_exp:
            ax.plot([2.0 ** (p - 1)], [1.0], marker="o", color=colour, markersize=7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks([2.0 ** k for k in range(lo_exp, hi_exp + 1, 10)])
    ax.set_yticks([2.0 ** k for k in range(-70, 41, 10)])
    ax.set_xlabel("magnitude of x (log scale, base 2)")
    ax.set_ylabel("gap from x to the next larger float (log scale, base 2)")
    ax.set_title("The gap between neighbouring floats grows in proportion to the magnitude:\n"
                 "a staircase that doubles at every power of two; fewer significand bits lift the whole staircase",
                 fontsize=12)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _ties_to_even(plt, path: Path) -> Path:
    """Floats just above 1.0, the midpoints between them, and where exact values round."""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    grid = [0, 2, 4, 6]                         # 1 + 0u, 1 + 2u, 1 + 4u, 1 + 6u  (u = 2^-53)
    last_bits = ["0 (even)", "1 (odd)", "0 (even)", "1 (odd)"]
    ax.hlines(0, -0.6, 6.6, color="black", linewidth=1.2)
    for g, bit in zip(grid, last_bits):
        even = g % 4 == 0
        ax.plot([g], [0], marker="o" if even else "s", markersize=13, color=BLUE if even else ORANGE, zorder=3)
        ax.text(g, -0.32, "1" if g == 0 else f"1 + {g}u", ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(g, -0.62, f"last bit {bit}", ha="center", va="top", fontsize=9, color=BLUE if even else "#8a5a00")
    for mid in (1, 3, 5):
        ax.vlines(mid, -0.18, 0.18, color=GREY, linestyle="--", linewidth=1.2)
        ax.text(mid, 0.22, "midpoint\n1 + " + ("u" if mid == 1 else f"{mid}u"), ha="center", va="bottom", fontsize=9,
                color=GREY)
    arrows = [(1.0, 0, "tie: to even", RED, 1.05), (3.0, 4, "tie: to even", RED, 1.05), (5.0, 4, "tie: to even", RED, 1.05),
              (1.35, 2, "nearer to 1 + 2u", GREEN, 1.65), (2.6, 2, "nearer to 1 + 2u", GREEN, 1.65)]
    for start, end, label, colour, height in arrows:
        ax.annotate("", xy=(end, 0.08), xytext=(start, height - 0.1),
                    arrowprops=dict(arrowstyle="->", color=colour, linewidth=1.8,
                                    linestyle="-" if colour == RED else "--"))
        ax.plot([start], [height - 0.1], marker="o", color=colour, markersize=6)
    ax.text(1.0, 1.02, "exact 1 + u", ha="center", va="bottom", fontsize=9, color=RED)
    ax.text(3.0, 1.02, "exact 1 + 3u", ha="center", va="bottom", fontsize=9, color=RED)
    ax.text(5.0, 1.02, "exact 1 + 5u", ha="center", va="bottom", fontsize=9, color=RED)
    ax.text(2.0, 1.62, "exact 1 + 1.35u and 1 + 2.6u (not ties)", ha="center", va="bottom", fontsize=9, color=GREEN)
    ax.set_xlim(-0.9, 6.9)
    ax.set_ylim(-1.0, 2.1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("exact real value, in steps of u = 2^-53 above 1 (circles and squares are the floats; gap = 2u)")
    ax.set_title("Round to nearest, ties to even: an exact midpoint goes to the neighbour whose last fraction bit is 0",
                 fontsize=12)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _cancellation(plt, path: Path) -> Path:
    """Relative error of sqrt(1+x)-1 computed two ways, against x, on log-log axes."""
    getcontext().prec = 60
    xs, direct_err, rational_err = [], [], []
    for i in range(0, 161):
        x = 10.0 ** (-2 - i * 0.1)
        true = (Decimal(1) + Decimal(x)).sqrt() - Decimal(1)
        direct = math.sqrt(1.0 + x) - 1.0
        rational = x / (math.sqrt(1.0 + x) + 1.0)
        xs.append(x)
        direct_err.append(float(abs(Decimal(direct) - true) / true))
        rational_err.append(float(abs(Decimal(rational) - true) / true))
    floor = 1e-20
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(xs, [max(v, floor) for v in direct_err], color=RED, marker="o", markersize=3.5, linestyle="-",
            linewidth=1, label="direct: sqrt(1 + x) - 1  (subtracts two nearly equal numbers)")
    ax.plot(xs, [max(v, floor) for v in rational_err], color=BLUE, marker="s", markersize=3.5, linestyle="--",
            linewidth=1, label="rationalized: x / (sqrt(1 + x) + 1)  (no subtraction)")
    u = 2.0 ** -53
    ax.axhline(u, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(1e-17, u * 5, "unit roundoff u = 2^-53", fontsize=9, color=GREY, ha="right")
    ax.plot(xs, [min(1.0, 2 * u / x) for x in xs], color=GREY, linestyle="-.", linewidth=1.2,
            label="scale guide 2u / x, capped at 1")
    ax.axvline(2 * u, color=ORANGE, linestyle="--", linewidth=1.2)
    ax.text(2 * u * 1.8, 1e-9, "x = 2u = 2^-52:\nat and below this x,\nsqrt(1 + x) rounds to 1",
            ha="right", fontsize=9, color="#8a5a00")
    ax.annotate("direct result is exactly 0:\nrelative error 1 (100 percent)", xy=(1e-17, 1.0), xytext=(3e-10, 1e-11),
                fontsize=9, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(floor, 10)
    ax.invert_xaxis()
    ax.set_xlabel("x (log scale; x gets smaller to the right)")
    ax.set_ylabel("relative error (reference evaluated at 60-digit precision)")
    ax.set_title("Catastrophic cancellation: the same function, two formulas.\n"
                 "Direct error grows as x shrinks; rationalized error stays near u or below",
                 fontsize=12)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sum_error(plt, path: Path, addend: float = 0.1, largest_power: int = 6) -> Path:
    """Error of adding one float n times in a loop, against n, with math.fsum and the proved bound."""
    stored = Fraction(addend)
    u = Fraction(1, 2 ** 53)
    checkpoints = sorted({int(round(10 ** (p / 4))) for p in range(4, 4 * largest_power + 1)})
    ns, loop_err, fsum_err, bound = [], [], [], []
    total, done = 0.0, 0
    for n in checkpoints:
        while done < n:
            total += addend
            done += 1
        exact = n * stored
        ns.append(n)
        loop_err.append(float(abs(Fraction(total) - exact)))
        fsum_err.append(float(abs(Fraction(math.fsum([addend] * n)) - exact)))
        m = n - 1
        bound.append(float(m * u / (1 - m * u) * abs(exact)))
    floor = 1e-18
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(ns, bound, color=GREY, linestyle="-.", linewidth=1.8, label="proved bound: gamma_(n-1) x (sum of |x_i|)")
    ax.plot(ns, [max(v, floor) for v in loop_err], color=RED, marker="o", markersize=5, linestyle="-", linewidth=1,
            label="loop: total += x, n times")
    ax.plot(ns, [max(v, floor) for v in fsum_err], color=BLUE, marker="s", markersize=5, linestyle="--", linewidth=1,
            label="math.fsum of the same n values")
    ax.plot(ns, [float(n * stored) * 2.0 ** -53 for n in ns], color=GREEN, linestyle=":", linewidth=1.8,
            label="u x (exact sum): bound for one final rounding in the normal range")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"n, the number of copies of the float {addend!r} that are added (log scale)")
    ax.set_ylabel("absolute error against the exact sum of the stored inputs (log scale)")
    ax.set_title("Accumulated rounding error in a long sum.\n"
                 "On these inputs the loop accumulates error; fsum agrees with rounding the exact sum once",
                 fontsize=12)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exp_overflow(plt, path: Path) -> Path:
    """exp(x) against x with the largest finite value of three formats; and the shifted terms that stay in range."""
    limits = [("float64", 1.7976931348623157e308, BLUE, "-"), ("float32", 3.4028234663852886e38, ORANGE, "--"),
              ("float16", 65504.0, GREEN, "-.")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2))
    xs = [i * 2.0 for i in range(0, 376)]
    left.plot(xs, [x / math.log(10) for x in xs], color="black", linewidth=2, label="log10 of exp(x)  (a straight line)")
    for name, top, colour, style in limits:
        crossing = math.log(top)
        left.axhline(math.log10(top), color=colour, linestyle=style, linewidth=1.5)
        left.plot([crossing], [math.log10(top)], marker="x", markersize=11, markeredgewidth=2.5, color=colour)
        left.text(140, math.log10(top) + 6, f"{name} max: about 10^{math.log10(top):.1f};"
                  f" crossing near x = {crossing:.2f}", fontsize=9, color="black")
    left.set_xlabel("x")
    left.set_ylabel("log10 of exp(x)")
    left.set_ylim(-10, 345)
    left.set_title("exp(x) passes the largest finite value at a modest x", fontsize=11)
    left.legend(loc="center right", fontsize=9)
    left.grid(True, alpha=0.3)

    scores = [1000.0, 1001.0, 1002.0]
    shifted = [s - max(scores) for s in scores]
    values = [math.exp(s) for s in shifted]
    bars = right.bar(range(3), values, color=[BLUE, ORANGE, GREEN], edgecolor="black")
    for bar, hatch in zip(bars, ["//", "..", "xx"]):
        bar.set_hatch(hatch)
    for i, (s, sh, v) in enumerate(zip(scores, shifted, values)):
        right.text(i, v + 0.03, f"exp({sh:.0f}) = {v:.4f}", ha="center", fontsize=10)
    right.set_xticks(range(3))
    right.set_xticklabels([f"score {s:.0f}\nshifted {sh:.0f}" for s, sh in zip(scores, shifted)])
    right.set_ylim(0, 1.25)
    right.set_ylabel("exp(score - largest score)")
    right.set_title("The repair: subtract the largest score first.\nEvery exponential is then between 0 and 1",
                    fontsize=11)
    fig.suptitle("Overflow in exp, and the log-sum-exp shift: log(sum exp(z_i)) = m + log(sum exp(z_i - m)), m = max z_i",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _bit_fields(plt, outdir / "063_bit_fields.png"),
        _toy_number_line(plt, outdir / "063_toy_number_line.png"),
        _spacing_vs_magnitude(plt, outdir / "063_spacing_vs_magnitude.png"),
        _ties_to_even(plt, outdir / "063_ties_to_even.png"),
        _cancellation(plt, outdir / "063_cancellation.png"),
        _sum_error(plt, outdir / "063_sum_error.png"),
        _exp_overflow(plt, outdir / "063_exp_overflow.png"),
    ]
