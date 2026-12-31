"""f004.py -- figures for prereq lesson 004 (fractions and rational numbers).

Each `fig_...` function builds one Matplotlib figure and returns it, so the companion notebook can call it
with other numbers. `make(outdir)` draws every figure of the lesson with the lesson's numbers and saves it.
Importing this file does nothing.

Colours are from the Okabe-Ito colour-blind-safe set. No fact is carried by colour alone: shaded parts also
carry a hatch pattern or a written label.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
GREY = "#555555"
LIGHT_BLUE = "#9ecae9"
LIGHT_ORANGE = "#f6d48f"
LIGHT_GREEN = "#9fdcc8"


def _plt():
    """Import pyplot with whatever backend is active (the notebook's inline one, or Agg set by make)."""
    import matplotlib.pyplot as plt
    return plt


def _bar(ax, y, parts, shaded, face=LIGHT_BLUE, hatch="", height=0.6, x0=0.0, width=1.0, start=0):
    """A bar of the given width cut into `parts` equal pieces; pieces start..start+shaded-1 are filled."""
    plt = _plt()
    piece = width / parts
    for i in range(parts):
        filled = start <= i < start + shaded
        ax.add_patch(plt.Rectangle((x0 + i * piece, y), piece, height,
                                   facecolor=face if filled else "white", edgecolor="black",
                                   hatch=hatch if filled else "", lw=1.0))


def _clean(ax):
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def fig_part_and_quotient(n=3, d=4):
    """Two meanings of n/d, with every whole drawn at the same scale (positive integer n and d)."""
    if not isinstance(n, int) or not isinstance(d, int) or n <= 0 or d <= 0:
        raise ValueError("n and d must be positive integers")
    plt = _plt()
    top_rows = (n + d - 1) // d
    fig, ax = plt.subplots(figsize=(10.5, 0.85 * (top_rows + n) + 3.0))
    ax.text(0, 1.35, f"Meaning 1: {n} parts, each 1/{d} of one whole", fontsize=13, fontweight="bold")
    for row in range(top_rows):
        y = -row
        _bar(ax, y, d, min(d, n - row * d), hatch="//")
        for i in range(d):
            ax.text((i + 0.5) / d, y + 0.3, f"1/{d}", ha="center", va="center", fontsize=12,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(1.04, y + 0.3, f"whole {row + 1}", va="center", fontsize=11)
    ax.annotate("", xy=(1, 0.88), xytext=(0, 0.88), arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax.text(0.5, 0.94, "one whole: the same width and height for EVERY bar", ha="center", fontsize=11)

    heading_y = -top_rows - 0.2
    ax.text(0, heading_y, f"Meaning 2: {n} wholes shared equally among {d} people", fontsize=13, fontweight="bold")
    for k in range(n):
        y = heading_y - 1.1 - k
        _bar(ax, y, d, 1, hatch="//")
        ax.text(1.04, y + 0.3, f"whole object {k + 1}", va="center", fontsize=11)
        for j in range(d):
            label = chr(ord("A") + j) if j < 26 else str(j + 1)
            ax.text((j + 0.5) / d, y + 0.3, label, ha="center", va="center", fontsize=12,
                    fontweight="bold" if j == 0 else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(0, y - 0.35,
            f"Person A receives {n} pieces of size 1/{d}: {n} ÷ {d} = {n}/{d} of one object.\n"
            "The upper and lower groups have equal total hatched area.",
            va="top", fontsize=12, color=BLUE)
    ax.set_xlim(-0.04, 1.42)
    ax.set_ylim(y - 1.05, 1.7)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_number_line_fractions(values=(Fraction(-3, 4), Fraction(3, 4), Fraction(5, 4)), lo=-1, hi=2):
    """Fractions as points on the number line, with every 1/d tick shown."""
    plt = _plt()
    values = [Fraction(v) for v in values]
    d = 1
    for v in values:
        d = math.lcm(d, v.denominator)
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.annotate("", xy=(hi + 0.25, 0), xytext=(lo - 0.25, 0), arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    for k in range(lo * d, hi * d + 1):
        x = k / d
        whole = k % d == 0
        ax.plot([x, x], [-0.1 if whole else -0.05, 0.1 if whole else 0.05], color="black", lw=1.5 if whole else 0.8)
        label = str(k // d) if whole else f"{k}/{d}"
        ax.text(x, -0.16, label, ha="center", va="top", fontsize=11 if whole else 8.5,
                fontweight="bold" if whole else "normal", color="black" if whole else GREY)
    styles = [(RED, "s"), (BLUE, "o"), (GREEN, "^"), (ORANGE, "D")]
    for i, v in enumerate(values):
        colour, marker = styles[i % len(styles)]
        ax.plot([float(v)], [0], marker=marker, color=colour, markersize=13, zorder=5)
        whole, rest = divmod(v.numerator, v.denominator)
        text = f"{v.numerator}/{v.denominator}"
        if v.denominator != 1 and (v > 1 or v < 0):
            text += f" = {whole} + {rest}/{v.denominator}"
        ax.annotate(text, xy=(float(v), 0.08), xytext=(float(v), 0.42 + 0.0 * i), ha="center", fontsize=12,
                    color=colour, arrowprops=dict(arrowstyle="-", color=colour, lw=1))
    ax.set_xlim(lo - 0.35, hi + 0.35)
    ax.set_ylim(-0.5, 0.75)
    ax.axis("off")
    ax.set_title(f"Fractions are points on the number line: each unit is cut into {d} equal steps", fontsize=13)
    fig.tight_layout()
    return fig


def fig_equivalent(n=3, d=4, ks=(1, 2, 3, 6)):
    """The same amount written with smaller and smaller parts: n/d = (n k)/(d k)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 1.25 * len(ks) + 1.5))
    for row, k in enumerate(ks):
        y = -row * 1.0
        _bar(ax, y, d * k, n * k, hatch="//")
        note = "the original parts" if k == 1 else f"each original part cut into {k}"
        ax.text(1.03, y + 0.3, f"{n * k}/{d * k} = ({n} × {k})/({d} × {k}):  {note}",
                ha="left", va="center", fontsize=11.5)
    top = 0.6
    bottom = -(len(ks) - 1) * 1.0
    ax.plot([n / d, n / d], [bottom - 0.12, top + 0.12], color=RED, lw=2, ls="--")
    ax.text(n / d, top + 0.16, "the shaded length ends at the same place in every row", ha="center", va="bottom",
            fontsize=11, color=RED)
    ax.set_xlim(-0.03, 1.95)
    ax.set_ylim(bottom - 0.3, top + 0.55)
    ax.axis("off")
    ax.set_title("Equivalent fractions: more, smaller parts; the same amount", fontsize=13)
    fig.tight_layout()
    return fig


def fig_compare(a=(2, 3), b=(3, 4)):
    """Compare two fractions by rewriting both with a common denominator."""
    plt = _plt()
    (an, ad), (bn, bd) = a, b
    common = math.lcm(ad, bd)
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    part_note = ("same part size: the counts can already be compared" if ad == bd else
                 "its own parts: a different size, so the counts cannot be compared")
    rows = [
        (3.3, ad, an, LIGHT_BLUE, "//", f"{an}/{ad}", "its own parts"),
        (2.3, bd, bn, LIGHT_ORANGE, "\\\\", f"{bn}/{bd}", part_note),
        (0.9, common, an * common // ad, LIGHT_BLUE, "//", f"{an * common // ad}/{common}",
         f"= {an}/{ad}, each part cut into {common // ad}"),
        (-0.1, common, bn * common // bd, LIGHT_ORANGE, "\\\\", f"{bn * common // bd}/{common}",
         f"= {bn}/{bd}, each part cut into {common // bd}"),
    ]
    for y, parts, shaded, face, hatch, label, note in rows:
        _bar(ax, y, parts, shaded, face=face, hatch=hatch)
        ax.text(-0.03, y + 0.3, label, ha="right", va="center", fontsize=14, fontweight="bold")
        ax.text(1.03, y + 0.3, note, ha="left", va="center", fontsize=10.5)
    left, right = Fraction(an, ad), Fraction(bn, bd)
    sign = "<" if left < right else (">" if left > right else "=")
    ax.text(0.5, 1.82, f"same part size (1/{common}): now compare the counts", ha="center", fontsize=12, color=GREEN)
    ax.text(0.5, -0.55,
            f"{an * common // ad} {sign} {bn * common // bd},  so  {an}/{ad} {sign} {bn}/{bd}",
            ha="center", va="top", fontsize=14)
    for value, colour in ((left, BLUE), (right, RED)):
        ax.plot([float(value), float(value)], [-0.1, 1.5], color=colour, lw=1.5, ls="--")
    ax.set_xlim(-0.2, 2.05)
    ax.set_ylim(-1.1, 4.3)
    ax.axis("off")
    ax.set_title("Comparing fractions: first make the parts the same size", fontsize=13)
    fig.tight_layout()
    return fig


def fig_add(a=(1, 2), b=(1, 3)):
    """Add two fractions on one bar after rewriting both with a common denominator."""
    plt = _plt()
    (an, ad), (bn, bd) = a, b
    common = math.lcm(ad, bd)
    a2, b2 = an * common // ad, bn * common // bd
    total = Fraction(an, ad) + Fraction(bn, bd)
    wrong = Fraction(an + bn, ad + bd)
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    _bar(ax, 4.0, ad, an, face=LIGHT_BLUE, hatch="//")
    ax.text(-0.03, 4.3, f"{an}/{ad}", ha="right", va="center", fontsize=14, fontweight="bold")
    _bar(ax, 3.0, bd, bn, face=LIGHT_ORANGE, hatch="\\\\")
    ax.text(-0.03, 3.3, f"{bn}/{bd}", ha="right", va="center", fontsize=14, fontweight="bold")
    part_note = ("same part size:\nthe counts can already be added" if ad == bd else
                 "different part sizes:\nthe counts cannot be added yet")
    ax.text(1.03, 3.8, part_note, ha="left", va="center", fontsize=10.5)
    _bar(ax, 1.7, common, a2, face=LIGHT_BLUE, hatch="//")
    ax.text(-0.03, 2.0, f"{a2}/{common}", ha="right", va="center", fontsize=14, fontweight="bold")
    _bar(ax, 0.7, common, b2, face=LIGHT_ORANGE, hatch="\\\\")
    ax.text(-0.03, 1.0, f"{b2}/{common}", ha="right", va="center", fontsize=14, fontweight="bold")
    ax.text(1.03, 1.5, f"both rewritten in parts of size 1/{common}", ha="left", va="center", fontsize=10.5)
    for i in range(max(common, a2 + b2)):
        if i < a2:
            face, hatch = LIGHT_BLUE, "//"
        elif i < a2 + b2:
            face, hatch = LIGHT_ORANGE, "\\\\"
        else:
            face, hatch = "white", ""
        ax.add_patch(plt.Rectangle((i / common, -0.6), 1 / common, 0.6, facecolor=face, edgecolor="black",
                                   hatch=hatch, lw=1.0))
    ax.text(-0.03, -0.3, "sum", ha="right", va="center", fontsize=13, fontweight="bold")
    sum_end = max(1.0, float(total))
    ax.text(sum_end + 0.03, -0.3, f"{a2} + {b2} = {a2 + b2} parts of size 1/{common}:\n{a2 + b2}/{common}"
            + (f" = {total.numerator}/{total.denominator}" if total.denominator != common else ""),
            ha="left", va="center", fontsize=12)
    ax.plot([float(wrong), float(wrong)], [-0.75, 0.15], color=RED, lw=2, ls="--")
    left, right = Fraction(an, ad), Fraction(bn, bd)
    position = (f"equal to both numbers added, {left}" if left == right else
                f"less than {max(left, right)}, the larger of the two numbers added")
    ax.annotate(f"the wrong rule \"add tops, add bottoms\" gives {wrong.numerator}/{wrong.denominator},\n"
                f"which lies here: {position}",
                xy=(float(wrong), -0.75), xytext=(0.02, -1.55), fontsize=10.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlim(-0.2, sum_end + 0.75)
    ax.set_ylim(-1.9, 4.9)
    ax.axis("off")
    ax.set_title("Adding fractions: same-size parts first, then add the counts", fontsize=13)
    fig.tight_layout()
    return fig


def fig_area(a=(1, 2), b=(3, 4)):
    """The product (an/ad) x (bn/bd) as the doubly shaded part of a unit square."""
    plt = _plt()
    (an, ad), (bn, bd) = a, b
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    for i in range(bd):
        for j in range(ad):
            in_cols = i < bn
            in_rows = j < an
            if in_cols and in_rows:
                face, hatch = LIGHT_GREEN, "xx"
            elif in_cols:
                face, hatch = LIGHT_BLUE, ""
            else:
                face, hatch = "white", ""
            ax.add_patch(plt.Rectangle((i / bd, 1 - (j + 1) / ad), 1 / bd, 1 / ad, facecolor=face,
                                       edgecolor="black", hatch=hatch, lw=1.0))
    ax.annotate("", xy=(bn / bd, 1.05), xytext=(0, 1.05), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
    ax.text(bn / bd / 2, 1.08, f"{bn} of {bd} columns: {bn}/{bd} of the width", ha="center", va="bottom", fontsize=12,
            color=BLUE)
    ax.annotate("", xy=(-0.05, 1 - an / ad), xytext=(-0.05, 1), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2))
    ax.text(-0.08, 1 - an / ad / 2, f"{an} of {ad} rows:\n{an}/{ad} of the height", ha="right", va="center",
            fontsize=12, color=GREEN)
    product = Fraction(an * bn, ad * bd)
    ax.text(0.5, -0.06,
            f"cells in the square: {ad} × {bd} = {ad * bd}     cells shaded twice (cross-hatched): {an} × {bn} = {an * bn}\n"
            f"({an}/{ad}) × ({bn}/{bd}) = {an * bn}/{ad * bd}"
            + (f" = {product.numerator}/{product.denominator}" if product.denominator != ad * bd else ""),
            ha="center", va="top", fontsize=12.5)
    ax.set_xlim(-0.5, 1.1)
    ax.set_ylim(-0.3, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Multiplying fractions: a part of a part is an area", fontsize=13)
    fig.tight_layout()
    return fig


def fig_divide(a=(3, 4), b=(1, 2)):
    """(an/ad) / (bn/bd) as 'how many pieces of length b fit into a length a?'."""
    plt = _plt()
    A, B = Fraction(*a), Fraction(*b)
    q = A / B
    common = math.lcm(A.denominator, B.denominator)
    # Include the entire outline of the last partly filled divisor-sized piece.
    hi = max(1, math.ceil(A), math.ceil(math.ceil(q) * B))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.annotate("", xy=(hi + 0.08, 0), xytext=(-0.08, 0), arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    for k in range(hi * common + 1):
        x = k / common
        whole = k % common == 0
        ax.plot([x, x], [-0.06, 0.06], color="black", lw=1.5 if whole else 0.8)
        if whole or hi * common <= 16:
            ax.text(x, -0.12, str(k // common) if whole else f"{k}/{common}", ha="center", va="top",
                    fontsize=11 if whole else 9.5)
    ax.add_patch(plt.Rectangle((0, 0.75), float(A), 0.3, facecolor=LIGHT_BLUE, edgecolor="black", hatch="//"))
    ax.text(float(A) / 2, 1.1, f"the amount to be measured: {A.numerator}/{A.denominator}", ha="center", va="bottom",
            fontsize=12, color=BLUE)
    full = math.floor(q)
    x = Fraction(0)
    for i in range(full):
        ax.add_patch(plt.Rectangle((float(x), 0.25), float(B), 0.3, facecolor=LIGHT_ORANGE, edgecolor="black"))
        ax.text(float(x + B / 2), 0.4, f"one whole {B.numerator}/{B.denominator}", ha="center", va="center",
                fontsize=10.5)
        x += B
    rest = q - full
    if rest:
        ax.add_patch(plt.Rectangle((float(x), 0.25), float(B * rest), 0.3, facecolor=LIGHT_ORANGE,
                                   edgecolor="black", hatch=".."))
        ax.add_patch(plt.Rectangle((float(x), 0.25), float(B), 0.3, facecolor="none", edgecolor=GREY, ls="--"))
        ax.text(float(x + B * rest / 2), 0.4, f"{rest.numerator}/{rest.denominator} of one", ha="center",
                va="center", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.plot([float(A), float(A)], [0, 1.05], color=RED, lw=1.5, ls="--")
    mixed = f"{full} + {rest.numerator}/{rest.denominator}" if rest and full else str(q)
    ax.text(hi / 2, -0.42,
            f"pieces of length {B.numerator}/{B.denominator} that fit: {mixed}, so "
            f"({A.numerator}/{A.denominator}) ÷ ({B.numerator}/{B.denominator}) = {q.numerator}/{q.denominator}",
            ha="center", va="top", fontsize=13)
    ax.set_xlim(-0.15, hi + 0.15)
    ax.set_ylim(-0.75, 1.4)
    ax.axis("off")
    ax.set_title("Dividing by a fraction: how many pieces of that size fit?", fontsize=13)
    fig.tight_layout()
    return fig


def float_drift(step=Fraction(1, 10), n=1000):
    """Exact error of adding float(step) n times, compared with the exact rational sum: a list of (k, error)."""
    total = 0.0
    x = float(step)
    out = []
    for k in range(1, n + 1):
        total = total + x
        out.append((k, abs(Fraction(total) - k * step)))
    return out


def fig_float_drift(step=Fraction(1, 10), n=1000):
    """Error against the number of additions, when the decimal-point value of `step` is added repeatedly."""
    plt = _plt()
    data = float_drift(step, n)
    ks = [k for k, e in data if e > 0]
    errs = [float(e) for k, e in data if e > 0]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(ks, errs, ".", color=BLUE, markersize=4, label=f"|float sum − exact k × {step}|")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"k = how many times the float nearest to {step} has been added (log scale)", fontsize=11)
    ax.set_ylabel("absolute error of the running sum (log scale)", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title(f"The float sum of {step} drifts away from the exact value; the Fraction sum has error 0 at every step",
                 fontsize=11.5)
    fig.tight_layout()
    return fig


def fig_dataset_split(total=120, parts=((1, 2, "training"), (1, 3, "validation")), rest_name="test"):
    """One bar for the whole dataset, split into the named fractions and the remainder."""
    plt = _plt()
    fracs = [(Fraction(n, d), name) for n, d, name in parts]
    used = sum(f for f, _ in fracs)
    fracs.append((1 - used, rest_name))
    common = 1
    for f, _ in fracs:
        common = math.lcm(common, f.denominator)
    faces = [(LIGHT_BLUE, "//"), (LIGHT_ORANGE, "\\\\"), (LIGHT_GREEN, "..")]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = Fraction(0)
    for i, (f, name) in enumerate(fracs):
        face, hatch = faces[i % len(faces)]
        ax.add_patch(plt.Rectangle((float(x), 0), float(f), 0.6, facecolor=face, edgecolor="black", hatch=hatch))
        count = f * total
        count_text = str(count.numerator) if count.denominator == 1 else f"{count.numerator}/{count.denominator}"
        ax.text(float(x + f / 2), 0.3,
                f"{name}\n{f.numerator}/{f.denominator}"
                + (f" = {f.numerator * common // f.denominator}/{common}" if f.denominator != common else "")
                + f"\n{count_text} records",
                ha="center", va="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none", pad=2))
        x += f
    for k in range(common + 1):
        ax.plot([k / common, k / common], [-0.07, 0], color="black", lw=1)
        if k % max(1, math.ceil(common / 12)) == 0 or k == common:
            ax.text(k / common, -0.1, f"{k}/{common}", ha="center", va="top", fontsize=9.5)
    ax.text(0.5, 0.72, f"the whole: {total} records = {common}/{common}", ha="center", va="bottom", fontsize=12)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.35, 0.95)
    ax.axis("off")
    ax.set_title("A dataset split: the fractions of one whole must add to 1, and the counts to the total",
                 fontsize=12.5)
    fig.tight_layout()
    return fig


FIGURES = {
    "004_part_and_quotient.png": fig_part_and_quotient,
    "004_number_line_fractions.png": fig_number_line_fractions,
    "004_equivalent_fractions.png": fig_equivalent,
    "004_comparing.png": fig_compare,
    "004_adding.png": fig_add,
    "004_multiplying_area.png": fig_area,
    "004_dividing.png": fig_divide,
    "004_float_drift.png": fig_float_drift,
    "004_dataset_split.png": fig_dataset_split,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 004 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    plt = _plt()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES.items():
        fig = draw()
        path = outdir / name
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
