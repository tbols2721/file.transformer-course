"""f005.py -- figures for prereq lesson 005 (ratios, percentages and measurement units).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape or a text label.
"""
from __future__ import annotations

from fractions import Fraction
from math import isqrt
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def _decimal_zoom(plt, path: Path, value: float = 2.375) -> Path:
    """Three number lines; each one magnifies one tenth of the line above it."""
    exact = Fraction(str(value))
    thousandths = exact * 1000
    if not 0 <= exact < 10 or thousandths.denominator != 1:
        raise ValueError("use a value from 0.000 to 9.999 with at most three decimal places")
    digits = int(thousandths)
    ones, tenths, hundredths, last = digits // 1000, digits // 100 % 10, digits // 10 % 10, digits % 10
    tenth_start = Fraction(digits // 100, 10)
    hundredth_start = Fraction(digits // 10, 100)
    shown = f"{exact:.3f}"
    value = float(exact)
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.6))
    levels = [(ones, ones + 1, Fraction(1, 10), 1, "ones cut into tenths"),
              (tenth_start, tenth_start + Fraction(1, 10), Fraction(1, 100), 2, "one tenth cut into hundredths"),
              (hundredth_start, hundredth_start + Fraction(1, 100), Fraction(1, 1000), 3, "one hundredth cut into thousandths")]
    for ax, (lo, hi, step, places, label) in zip(axes, levels):
        ax.hlines(0, lo, hi, color="black", linewidth=1.5)
        for k in range(11):
            x = lo + k * step
            ax.vlines(x, -0.25, 0.25, color="black", linewidth=1)
            ax.text(x, -0.75, f"{x:.{places}f}", ha="center", va="top", fontsize=10)
        ax.plot([value], [0], marker="v", markersize=13, color=RED, zorder=3)
        ax.text(value, 0.55, shown, ha="center", va="bottom", fontsize=11, color=RED, fontweight="bold")
        ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(label, fontsize=11, loc="left")
    axes[0].axvspan(float(tenth_start), float(tenth_start + Fraction(1, 10)), color=ORANGE, alpha=0.35)
    axes[1].axvspan(float(hundredth_start), float(hundredth_start + Fraction(1, 100)), color=ORANGE, alpha=0.35)
    axes[2].set_xlabel(f"position on the number line (the triangle marks {shown} on every line)", fontsize=11)
    decomposition = " + ".join(f"{digit} {place}{'s' if digit != 1 else ''}"
                               for digit, place in [(ones, "one"), (tenths, "tenth"),
                                                    (hundredths, "hundredth"), (last, "thousandth")])
    fig.suptitle(f"{shown} = {decomposition}: each digit is one zoom", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _ratio_bar(plt, path: Path, red: int = 3, blue: int = 2) -> Path:
    """A bar of red + blue equal parts: part-to-part ratio against part-to-whole fraction."""
    total = red + blue
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k in range(total):
        is_red = k < red
        ax.add_patch(plt.Rectangle((k, 0), 1, 1, facecolor=RED if is_red else BLUE, edgecolor="black",
                                   hatch="//" if is_red else "..", alpha=0.75))
        ax.text(k + 0.5, 0.5, "red" if is_red else "blue", ha="center", va="center", fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.annotate("", xy=(0, 1.25), xytext=(red, 1.25), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(red / 2, 1.33, f"{red} red parts", ha="center", va="bottom", fontsize=11)
    ax.annotate("", xy=(red, 1.25), xytext=(total, 1.25), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(red + blue / 2, 1.33, f"{blue} blue parts", ha="center", va="bottom", fontsize=11)
    ax.annotate("", xy=(0, -0.25), xytext=(total, -0.25), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(total / 2, -0.33, f"{total} parts in the whole", ha="center", va="top", fontsize=11)
    ax.text(total + 0.25, 1.0, f"red to blue = {red}:{blue}\n(part compared with part)", fontsize=11, va="center")
    ax.text(total + 0.25, 0.15, f"red share = {red}/{total}\nblue share = {blue}/{total}\n(part compared with whole)",
            fontsize=11, va="center")
    ax.set_xlim(-0.2, total + 3.4)
    ax.set_ylim(-0.9, 1.9)
    ax.axis("off")
    ax.set_title(f"The same bar gives the ratio {red}:{blue} and the fraction {red}/{total}: the denominator differs",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _percent_grid(plt, path: Path, correct: int = 18, total: int = 24) -> Path:
    """Left: correct of total. Right: complete hundredths, with any omitted fraction labelled."""
    if not isinstance(correct, int) or not isinstance(total, int) or not 0 <= correct <= total or total <= 0:
        raise ValueError("use integer counts with 0 <= correct <= total and total > 0")
    share = Fraction(correct, total)
    per_hundred = share * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    cols = max(6, isqrt(total - 1) + 1)
    rows = -(-total // cols)
    for k in range(total):
        r, c = divmod(k, cols)
        on = k < correct
        a.add_patch(plt.Rectangle((c, rows - 1 - r), 0.92, 0.92, facecolor=GREEN if on else "white",
                                  edgecolor="black", hatch="//" if on else ""))
    a.set_xlim(-0.3, cols + 0.3)
    a.set_ylim(-0.3, rows + 0.3)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title(f"{correct} of {total} questions correct\n(hatched = correct)", fontsize=11)
    n_on = int(per_hundred)
    omitted = per_hundred - n_on
    for k in range(100):
        r, c = divmod(k, 10)
        on = k < n_on
        b.add_patch(plt.Rectangle((c, 9 - r), 0.92, 0.92, facecolor=GREEN if on else "white",
                                  edgecolor="black", hatch="//" if on else ""))
    b.set_xlim(-0.3, 10.3)
    b.set_ylim(-0.3, 10.3)
    b.set_aspect("equal")
    b.axis("off")
    if omitted:
        b.set_title(f"{n_on} complete hundredths shown;\n{omitted} of another square is omitted", fontsize=11)
        fig.suptitle(f"{correct}/{total} of the questions = ({n_on} + {omitted})%\n"
                     f"The grid shades only {n_on} complete hundredths", fontsize=12)
    else:
        b.set_title(f"The same share rescaled to 100 squares:\n{n_on} of 100 = {n_on} percent", fontsize=11)
        fig.suptitle(f"Percent means per hundred: {correct}/{total} = {share.numerator}/{share.denominator}"
                     f" = {n_on}/100", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _change_two_ways(plt, path: Path, old: float = 60.0, new: float = 75.0) -> Path:
    """Signed changes in accuracy and error, with their separate starting values."""
    old_exact, new_exact = Fraction(old), Fraction(new)
    old, new = float(old_exact), float(new_exact)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar([0], [old], width=0.55, color=BLUE, edgecolor="black", hatch="..", label="accuracy (correct)")
    ax.bar([0], [100 - old], width=0.55, bottom=[old], color="white", edgecolor="black", hatch="xx",
           label="error (wrong)")
    ax.bar([1], [new], width=0.55, color=BLUE, edgecolor="black", hatch="..")
    ax.bar([1], [100 - new], width=0.55, bottom=[new], color="white", edgecolor="black", hatch="xx")
    ax.text(0, max(3, old / 2), f"{old:.0f}%", ha="center", va="center", fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.text(1, max(3, new / 2), f"{new:.0f}%", ha="center", va="center", fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.text(0, old + (100 - old) / 2, f"{100 - old:.0f}%", ha="center", va="center", fontsize=12,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.text(1, new + (100 - new) / 2, f"{100 - new:.0f}%", ha="center", va="center", fontsize=12,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.hlines([old], 0.28, 1.75, color=GREY, linestyle="--", linewidth=1)
    ax.hlines([new], 1.28, 1.75, color=GREY, linestyle="--", linewidth=1)
    ax.annotate("", xy=(1.6, new), xytext=(1.6, old), arrowprops=dict(arrowstyle="<->", color=RED, linewidth=2))
    diff = new_exact - old_exact
    error_diff = -diff
    accuracy_change = diff / old_exact
    error_change = error_diff / (100 - old_exact)
    accuracy_relation = "=" if Fraction(f"{accuracy_change * 100:.1f}") == accuracy_change * 100 else "≈"
    error_relation = "=" if Fraction(f"{error_change * 100:.1f}") == error_change * 100 else "≈"
    lines = [
        f"difference = {new:.0f} - {old:.0f} = {diff:.0f} percentage points",
        f"relative accuracy change: {diff:.0f}/{old:.0f} {accuracy_relation} {accuracy_change:.1%}",
        f"relative error change: {error_diff:.0f}/{100 - old:.0f} {error_relation} {error_change:.1%}",
    ]
    # Keep every line inside the axes and above the legend, including endpoint edits.
    center = min(max((old + new) / 2, 35), 90)
    ax.text(1.85, center + 9, lines[0], fontsize=11, va="center", color=RED)
    ax.text(1.85, center, lines[1], fontsize=11, va="center")
    ax.text(1.85, center - 9, lines[2], fontsize=11, va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["old", "new"], fontsize=12)
    ax.set_xlim(-0.5, 5.3)
    ax.set_ylim(0, 108)
    ax.set_ylabel("percent of all questions", fontsize=11)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_title("One pair of results, three ways to report its change", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _weighted_balance(plt, path: Path, groups=((9, 10, "A"), (30, 100, "B"))) -> Path:
    """Group accuracies as weights on a beam; the pooled rate is the balance point."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    rates = [Fraction(c, n) for c, n, _ in groups]
    sizes = [n for _, n, _ in groups]
    pooled = Fraction(sum(c for c, _, _ in groups), sum(sizes))
    equal = sum(rates) / len(rates)
    ax.hlines(0, 0, 1, color="black", linewidth=2)
    close_groups = len(groups) == 2 and abs(rates[0] - rates[1]) < Fraction(1, 5)
    for i, ((c, n, name), rate) in enumerate(zip(groups, rates)):
        side = 0.06 * (n ** 0.5) / (max(sizes) ** 0.5) + 0.02
        height = side * 6
        ax.add_patch(plt.Rectangle((rate - side / 2, 0.02), side, height, facecolor=BLUE, edgecolor="black",
                                   hatch="..", alpha=0.8))
        relation = "=" if Fraction(f"{rate * 100:.0f}") == rate * 100 else "≈"
        label = f"group {name}\n{c} of {n} {relation} {rate:.0%}\nweight {n}"
        if close_groups:
            ax.annotate(label, xy=(float(rate), 0.02 + height), xytext=(0.2 + 0.6 * i, 0.56),
                        ha="center", va="bottom", fontsize=10, arrowprops=dict(arrowstyle="-", color=GREY))
        else:
            ax.text(rate, 0.02 + height + 0.04, label, ha="center", va="bottom", fontsize=10)
    ax.plot([pooled], [-0.05], marker="^", markersize=18, color=RED)
    close_means = abs(pooled - equal) < Fraction(1, 5)
    equal_y = -0.13 if close_means else -0.05
    relation = "=" if Fraction(f"{pooled:.4f}") == pooled else "≈"
    pooled_label = f"pooled = balance point\n{sum(c for c, _, _ in groups)}/{sum(sizes)} {relation} {pooled:.4f}"
    ax.plot([equal], [equal_y], marker="s", markersize=11, color=ORANGE, markeredgecolor="black")
    relation = "=" if Fraction(f"{equal:.2f}") == equal else "≈"
    midpoint = "(midpoint) " if len(groups) == 2 else ""
    equal_label = f"equal-group average\n{midpoint}{relation} {equal:.2f}"
    if close_means:
        for x, y, text_x, label, colour in [(pooled, -0.05, 0.25, pooled_label, RED),
                                           (equal, equal_y, 0.75, equal_label, "black")]:
            ax.annotate(label, xy=(float(x), y), xytext=(text_x, -0.24), ha="center", va="top",
                        fontsize=10, color=colour, arrowprops=dict(arrowstyle="-", color=colour))
    else:
        ax.text(pooled, -0.17, pooled_label, ha="center", va="top", fontsize=10, color=RED)
        ax.text(equal, -0.17, equal_label, ha="center", va="top", fontsize=10)
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.48, 0.9)
    ax.set_yticks([])
    ax.set_xticks([k / 10 for k in range(11)])
    ax.set_xlabel("accuracy (fraction correct)", fontsize=11)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("A weighted mean is a balance point: the heavy group pulls it; the midpoint ignores weight",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rates_timeline(plt, path: Path, runs=((10, 1), (10, 9))) -> Path:
    """Records as dots on a time axis: run rates against the pooled rate."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    start = 0.0
    colours = [BLUE, ORANGE]
    markers = ["o", "s"]
    for i, (records, seconds) in enumerate(runs):
        xs = [start + (k + 0.5) * seconds / records for k in range(records)]
        ax.plot(xs, [0] * records, linestyle="none", marker=markers[i], markersize=9, color=colours[i],
                markeredgecolor="black")
        ax.axvspan(start, start + seconds, color=colours[i], alpha=0.12)
        rate = Fraction(records, seconds)
        relation = "=" if Fraction(f"{float(rate):.3g}") == rate else "≈"
        ax.annotate(f"run {i + 1}: {records} records in {seconds} s\n{relation} {float(rate):.3g} records/s",
                    xy=(start + seconds / 2, 0.15), xytext=(0.25 + 0.5 * i, 0.76),
                    textcoords="axes fraction", ha="center", va="bottom", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=GREY))
        start += seconds
    total_r = sum(r for r, _ in runs)
    total_s = sum(s for _, s in runs)
    mean_rate = sum(Fraction(r, s) for r, s in runs) / len(runs)
    pooled = Fraction(total_r, total_s)
    relation = "=" if Fraction(f"{pooled:.3g}") == pooled else "≈"
    mean_relation = "=" if Fraction(f"{mean_rate:.3g}") == mean_rate else "≈"
    ax.text(total_s / 2, -0.55,
            f"pooled: {total_r} records / {total_s} s {relation} {pooled:.3g} records/s\n"
            f"average of the run rates {mean_relation} {mean_rate:.3g} records/s", ha="center", va="top", fontsize=11)
    ax.set_xlim(-0.3, total_s + 0.3)
    ax.set_ylim(-1.3, 1.7)
    ax.set_yticks([])
    if total_s <= 20:
        ax.set_xticks(range(total_s + 1))
    ax.set_xlabel("time in seconds (each marker is one record; circles = run 1, squares = run 2)", fontsize=11)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("Total throughput is total records divided by total elapsed time", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _prefix_gap(plt, path: Path) -> Path:
    """How much larger each binary unit is than the decimal unit with the similar name."""
    names = [("kB", "KiB"), ("MB", "MiB"), ("GB", "GiB"), ("TB", "TiB")]
    gaps = []
    for k in range(1, 5):
        gaps.append(float(Fraction(1024 ** k, 1000 ** k) - 1) * 100)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(range(4), gaps, color=BLUE, edgecolor="black", hatch="//", width=0.6)
    for k, (bar, gap) in enumerate(zip(bars, gaps)):
        ax.text(bar.get_x() + bar.get_width() / 2, gap + 0.2, f"{gap:.2f}%", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"1 {b} against 1 {d}\n({k + 1} factor{'s' if k else ''} of 1024/1000)"
                        for k, (d, b) in enumerate(names)], fontsize=10)
    ax.set_ylabel("how much larger the binary unit is (percent)", fontsize=11)
    ax.set_ylim(0, 12)
    ax.set_title("The decimal/binary prefix gap grows: 2.4% at kilo, nearly 10% at tera", fontsize=12)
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
        _decimal_zoom(plt, outdir / "005_decimal_zoom.png"),
        _ratio_bar(plt, outdir / "005_ratio_bar.png"),
        _percent_grid(plt, outdir / "005_percent_grid.png"),
        _change_two_ways(plt, outdir / "005_change_two_ways.png"),
        _weighted_balance(plt, outdir / "005_weighted_balance.png"),
        _rates_timeline(plt, outdir / "005_rates_timeline.png"),
        _prefix_gap(plt, outdir / "005_prefix_gap.png"),
    ]


if __name__ == "__main__":
    import sys

    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(p)
