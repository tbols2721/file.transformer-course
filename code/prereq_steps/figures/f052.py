"""f052.py -- figures for prereq lesson 052 (conditional probability, Bayes and independence).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape or a text label.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
LIGHT = "#F2F2F2"
DARK = "#BBBBBB"


def _label(ax, x, y, text, fontsize=11, weight="normal", color="black"):
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=color,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def _blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _restrict_renormalise(plt, path: Path, kept=(4, 5, 6)) -> Path:
    """One die: keep the faces in B, set the others to zero, divide the kept weights by P(B)."""
    kept = tuple(kept)
    p_b = Fraction(len(kept), 6)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6))
    rows = [
        ("Before: six faces, weight 1/6 each. Hatched: A = even.  P(A) = 3/6 = 1/2",
         lambda f: (ORANGE if f % 2 == 0 else LIGHT, "//" if f % 2 == 0 else None, "1/6", 1.0)),
        (f"Step 1, restrict: keep B = {set(kept)}; faces outside B get weight 0.  Kept total P(B) = {p_b}",
         lambda f: ((ORANGE if f % 2 == 0 else LIGHT, "//" if f % 2 == 0 else None, "1/6", 1.0) if f in kept
                    else (DARK, "xx", "0", 1.0))),
        (f"Step 2, renormalise: divide each kept weight by {p_b}.  New weights sum to 1",
         lambda f: ((ORANGE if f % 2 == 0 else LIGHT, "//" if f % 2 == 0 else None,
                     str(Fraction(1, 6) / p_b), 1.0) if f in kept else (DARK, "xx", "0", 1.0))),
    ]
    for ax, (title, rule) in zip(axes, rows):
        for face in range(1, 7):
            colour, hatch, text, _ = rule(face)
            ax.add_patch(plt.Rectangle((face - 1, 0), 1, 1, facecolor=colour, edgecolor="black", hatch=hatch))
            _label(ax, face - 0.5, 0.62, f"face {face}", fontsize=11)
            _label(ax, face - 0.5, 0.28, f"weight {text}", fontsize=11, weight="bold")
        ax.set_xlim(-0.05, 6.05)
        ax.set_ylim(-0.05, 1.05)
        _blank(ax)
        ax.set_title(title, fontsize=11, loc="left")
    even_kept = [f for f in kept if f % 2 == 0]
    answer = Fraction(len(even_kept), len(kept)) if kept else None
    axes[2].set_xlabel(f"P(A | B) = total new weight on the hatched faces = {answer}.  "
                       "Cross-hatched grey faces were removed by the condition", fontsize=11)
    fig.suptitle("Conditioning = restrict to B, then renormalise", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _two_conditions(plt, path: Path, threshold: int = 10) -> Path:
    """The dice grid restricted two ways: to 'a six' and to 'sum at least threshold'."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))

    def in_six(i, j):
        return 6 in (i, j)

    def in_high(i, j):
        return i + j >= threshold

    specs = [("a six", in_six, f"sum at least {threshold}", in_high),
             (f"sum at least {threshold}", in_high, "a six", in_six)]
    for ax, (cond_name, cond, event_name, event) in zip(axes, specs):
        kept = hit = 0
        for i in range(1, 7):
            for j in range(1, 7):
                if cond(i, j):
                    kept += 1
                    if event(i, j):
                        hit += 1
                        face, hatch = GREEN, "//"
                    else:
                        face, hatch = ORANGE, ".."
                    ax.add_patch(plt.Rectangle((j - 1, i - 1), 1, 1, facecolor=face, edgecolor="black", hatch=hatch,
                                               linewidth=1.6))
                    _label(ax, j - 0.5, i - 0.5, f"({i},{j})", fontsize=9)
                else:
                    ax.add_patch(plt.Rectangle((j - 1, i - 1), 1, 1, facecolor="white", edgecolor=DARK, linewidth=0.8))
                    ax.text(j - 0.5, i - 0.5, f"({i},{j})", ha="center", va="center", fontsize=8, color=DARK)
        ax.set_xlim(0, 6)
        ax.set_ylim(6, 0)
        ax.set_xticks([k + 0.5 for k in range(6)])
        ax.set_xticklabels([str(k) for k in range(1, 7)])
        ax.set_yticks([k + 0.5 for k in range(6)])
        ax.set_yticklabels([str(k) for k in range(1, 7)])
        ax.set_xlabel("second die")
        ax.set_ylabel("first die")
        ax.set_aspect("equal")
        ax.tick_params(length=0)
        if kept == 0:
            value = "undefined"
        elif Fraction(hit, kept).denominator == kept:
            value = f"{hit}/{kept}"
        else:
            value = f"{hit}/{kept} = {Fraction(hit, kept)}"
        ax.set_title(f"Condition on '{cond_name}': keep {kept} cells (coloured).\n"
                     f"Striped green = also '{event_name}': {hit}.   P({event_name} | {cond_name}) = {value}",
                     fontsize=10.5)
    fig.suptitle("The same overlap, two different retained groups, two different answers", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _token_tree(plt, path: Path, red: int = 3, blue: int = 2) -> Path:
    """A probability tree for two draws without replacement from red and blue tokens."""
    total = red + blue
    fig, ax = plt.subplots(figsize=(11, 6))
    root = (0.5, 3.0)
    level1 = {"R": (4.0, 4.6), "B": (4.0, 1.4)}
    p1 = {"R": Fraction(red, total), "B": Fraction(blue, total)}
    leaves = {("R", "R"): 5.5, ("R", "B"): 3.7, ("B", "R"): 2.3, ("B", "B"): 0.5}
    n2 = {("R", "R"): red - 1, ("R", "B"): blue, ("B", "R"): red, ("B", "B"): blue - 1}   # tokens of that colour left
    p2 = {key: Fraction(n, total - 1) for key, n in n2.items()}
    styles = {"R": ("-", RED), "B": ("--", BLUE)}
    for first, (x1, y1) in level1.items():
        ls, colour = styles[first]
        ax.plot([root[0], x1], [root[1], y1], linestyle=ls, color=colour, linewidth=2)
        _label(ax, (root[0] + x1) / 2, (root[1] + y1) / 2, f"P({first}1) = {red if first == 'R' else blue}/{total}", fontsize=11)
        _label(ax, x1, y1, "first red" if first == "R" else "first blue", fontsize=11, weight="bold")
    for (first, second), y2 in leaves.items():
        x1, y1 = level1[first]
        ls, colour = styles[second]
        ax.plot([x1 + 0.55, 7.6], [y1, y2], linestyle=ls, color=colour, linewidth=2)
        f = p2[(first, second)]
        _label(ax, (x1 + 0.55 + 7.6) / 2, (y1 + y2) / 2, f"P({second}2 | {first}1) = {n2[(first, second)]}/{total - 1}", fontsize=10.5)
        joint = p1[first] * f
        name = ("red" if first == "R" else "blue") + ", " + ("red" if second == "R" else "blue")
        ax.text(7.75, y2, f"{name}:  {red if first == 'R' else blue}/{total} x {n2[(first, second)]}/{total - 1} = {joint}",
                ha="left", va="center", fontsize=11)
    ax.plot([root[0]], [root[1]], marker="o", color="black", markersize=8)
    ax.text(root[0], root[1] - 0.45, f"{red} red, {blue} blue", ha="center", fontsize=11)
    ax.set_xlim(-0.2, 11.6)
    ax.set_ylim(-0.3, 6.3)
    _blank(ax)
    second_red = p1["R"] * p2[("R", "R")] + p1["B"] * p2[("B", "R")]
    ax.set_title("Product rule along each path; total probability adds the paths that end in red:\n"
                 f"P(R2) = {p1['R'] * p2[('R', 'R')]} + {p1['B'] * p2[('B', 'R')]} = {second_red}"
                 "     (solid line = red drawn, dashed line = blue drawn)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _toy_language_tree(plt, path: Path) -> Path:
    """The six sentences of the toy corpus as a tree, each edge labelled with its conditional probability."""
    corpus = {("la", "di", "da"): 8, ("la", "la", "la"): 4, ("la", "di", "di"): 2,
              ("di", "da", "da"): 3, ("di", "di", "da"): 3, ("da", "la", "di"): 4}
    total = sum(corpus.values())

    def count(prefix):
        return sum(n for s, n in corpus.items() if s[:len(prefix)] == prefix)

    fig, ax = plt.subplots(figsize=(12.5, 7))
    order = [("la", "di", "da"), ("la", "di", "di"), ("la", "la", "la"), ("di", "da", "da"), ("di", "di", "da"),
             ("da", "la", "di")]
    y_leaf = {s: 6 - k for k, s in enumerate(order)}
    xs = [0.4, 3.2, 6.4, 9.6]

    def y_of(prefix):
        ys = [y_leaf[s] for s in order if s[:len(prefix)] == prefix]
        return sum(ys) / len(ys)

    drawn = set()
    highlight = ("la", "di", "da")
    for s in order:
        for depth in range(1, 4):
            prefix = s[:depth]
            if prefix in drawn:
                continue
            drawn.add(prefix)
            parent = prefix[:-1]
            x0, y0 = xs[depth - 1], (y_of(parent) if parent else 3.5)
            x1, y1 = xs[depth], y_of(prefix)
            on_path = prefix == highlight[:depth]
            ax.plot([x0 + (0.45 if depth > 1 else 0.0), x1 - 0.45], [y0, y1], color=RED if on_path else GREY,
                    linewidth=3 if on_path else 1.5, linestyle="-" if on_path else "--")
            f = Fraction(count(prefix), count(parent) if parent else total)
            _label(ax, (x0 + x1) / 2 + 0.1, (y0 + y1) / 2, f"{count(prefix)}/{count(parent) if parent else total} = {f}",
                   fontsize=10, weight="bold" if on_path else "normal")
            _label(ax, x1, y1, prefix[-1], fontsize=13, weight="bold" if on_path else "normal")
    for s in order:
        ax.text(xs[3] + 0.7, y_leaf[s], f"{' '.join(s)}:  {corpus[s]}/{total} = {Fraction(corpus[s], total)}", ha="left",
                va="center", fontsize=11, fontweight="bold" if s == highlight else "normal")
    ax.plot([xs[0]], [3.5], marker="o", color="black", markersize=8)
    ax.text(xs[0], 3.05, "start\n(24 sentences)", ha="center", va="top", fontsize=10)
    for depth, name in enumerate(["first token", "second token | first", "third token | first two"], start=1):
        ax.text(xs[depth], 6.75, name, ha="center", fontsize=11)
    ax.set_xlim(-0.3, 13.6)
    ax.set_ylim(0.4, 7.1)
    _blank(ax)
    ax.set_title("Chain rule on the toy language. Thick solid path:  P(la di da) = 14/24 x 10/14 x 8/10 = 8/24 = 1/3\n"
                 "Each edge: (sentences that continue this way) / (sentences that reached the parent)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _base_rate_grid(plt, path: Path, defective_flagged=18, defective_missed=2, sound_flagged=99,
                    sound_passed=1881) -> Path:
    """Every item as one small square, then the flagged items alone: the base-rate picture."""
    counts = [("defective, flagged", defective_flagged, RED, "s"), ("defective, not flagged", defective_missed, "black", "X"),
              ("sound, flagged", sound_flagged, ORANGE, "^"), ("sound, not flagged", sound_passed, DARK, ".")]
    total = sum(n for _, n, _, _ in counts)
    cols = 50
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.5, 8.6), gridspec_kw={"height_ratios": [3.4, 1]})
    index = 0
    for name, n, colour, marker in counts:
        xs = [(index + k) % cols for k in range(n)]
        ys = [(index + k) // cols for k in range(n)]
        top.scatter(xs, ys, marker=marker, color=colour, s=26 if marker != "." else 10, label=f"{name}: {n}",
                    edgecolors="black" if marker in ("s", "^") else None, linewidths=0.4)
        index += n
    top.set_xlim(-1, cols)
    top.set_ylim((total + cols - 1) // cols, -1)
    top.set_xticks([])
    top.set_yticks([])
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=10, frameon=False, markerscale=1.6)
    flagged = defective_flagged + sound_flagged
    defective = defective_flagged + defective_missed
    top.set_title(f"All {total} items, one mark each. Defective: {defective} (base rate {Fraction(defective, total)}). "
                  f"Flagged: {flagged}", fontsize=11)

    bottom.add_patch(plt.Rectangle((0, 0), defective_flagged, 1, facecolor=RED, edgecolor="black", hatch="//"))
    bottom.add_patch(plt.Rectangle((defective_flagged, 0), sound_flagged, 1, facecolor=ORANGE, edgecolor="black", hatch=".."))
    _label(bottom, defective_flagged / 2, 0.5, f"{defective_flagged}\ndefective", fontsize=10, weight="bold")
    _label(bottom, defective_flagged + sound_flagged / 2, 0.5, f"{sound_flagged} sound", fontsize=11, weight="bold")
    bottom.set_xlim(0, max(flagged, 1))
    bottom.set_ylim(0, 1)
    bottom.set_yticks([])
    bottom.set_xlabel("flagged items, lined up (count)")
    post = Fraction(defective_flagged, flagged) if flagged else "undefined"
    bottom.set_title(f"Restrict to the {flagged} flagged items, then renormalise:  "
                     f"P(defective | flagged) = {defective_flagged}/{flagged} = {post}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _posterior_curve(plt, path: Path, hit=Fraction(9, 10), false_alarm=Fraction(1, 20)) -> Path:
    """P(defective | flagged) against the base rate, with the two flag rates held fixed."""
    import numpy as np

    hit, false_alarm = Fraction(hit), Fraction(false_alarm)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    base = np.logspace(-4, 0, 400)
    post = float(hit) * base / (float(hit) * base + float(false_alarm) * (1 - base))
    ax.plot(base, post, color=BLUE, linewidth=2, label=f"P(D | F) with P(F | D) = {hit}, P(F | not D) = {false_alarm}")
    ax.plot(base, base, color=GREY, linestyle=":", linewidth=1.5, label="the base rate itself, P(D)")
    half = false_alarm / (hit + false_alarm)
    marks = [(Fraction(1, 100), "o"), (half, "s"), (Fraction(1, 2), "^")]
    for b, marker in marks:
        value = hit * b / (hit * b + false_alarm * (1 - b))
        ax.plot([float(b)], [float(value)], marker=marker, color=RED, markersize=10, linestyle="none")
        ax.annotate(f"base rate {b}\nposterior {value}", xy=(float(b), float(value)),
                    xytext=(float(b) * 0.16, min(float(value) + 0.10, 0.9)), fontsize=10,
                    arrowprops=dict(arrowstyle="->", color="black"))
    ax.axhline(0.5, color=GREY, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("base rate P(D) (logarithmic scale)")
    ax.set_ylabel("posterior P(D | F)")
    ax.set_ylim(0, 1.02)
    ax.set_title("The same inspection rule gives very different posteriors at different base rates", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _mosaic(ax, plt, p_b, p_a_given_b, p_a_given_not_b, title, name_a="A", name_b="B"):
    """A unit square: column widths are P(B) and P(not B); the hatched height in each column is P(A | column)."""
    p_b, pab, panb = Fraction(p_b), Fraction(p_a_given_b), Fraction(p_a_given_not_b)
    columns = [(0, p_b, pab, name_b), (p_b, 1 - p_b, panb, "not " + name_b)]
    for left, width, height, name in columns:
        if width == 0:
            continue
        ax.add_patch(plt.Rectangle((float(left), 0), float(width), float(height), facecolor=ORANGE, edgecolor="black",
                                   hatch="//"))
        ax.add_patch(plt.Rectangle((float(left), float(height)), float(width), float(1 - height), facecolor=LIGHT,
                                   edgecolor="black"))
        if height > 0:
            _label(ax, float(left + width / 2), float(height) / 2, f"{name_a} and {name}\n{height * width}", fontsize=9.5)
        if height < 1:
            _label(ax, float(left + width / 2), float(height + (1 - height) / 2), f"not {name_a} and {name}\n{(1 - height) * width}",
                   fontsize=9.5)
        ax.text(float(left + width / 2), -0.06, f"{name}: {width}", ha="center", va="top", fontsize=10)
    p_a = pab * p_b + panb * (1 - p_b)
    ax.plot([0, 1], [float(p_a), float(p_a)], color=RED, linestyle="--", linewidth=1.5)
    ax.text(1.03, float(p_a), f"dashed:\nP({name_a}) = {p_a}", color=RED, va="center", ha="left", fontsize=9.5)
    ax.set_xlim(0, 1.32)
    ax.set_ylim(-0.16, 1.02)
    ax.set_aspect("equal")
    _blank(ax)
    ax.set_title(title, fontsize=10.5)


def _independence_tables(plt, path: Path) -> Path:
    """An independent 2 by 2 table and the same table after one item is moved."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    _mosaic(axes[0], plt, Fraction(1, 4), Fraction(1, 3), Fraction(1, 3),
            "Independent (counts 1, 3, 2, 6 of 12):\nthe hatched height is 1/3 in both columns")
    _mosaic(axes[1], plt, Fraction(1, 3), Fraction(1, 2), Fraction(3, 8),
            "Broken (counts 2, 3, 2, 5 of 12):\nhatched height 1/2 in column B, 3/8 in column not B")
    fig.suptitle("Independence on a table: P(A | B) = P(A | not B) = P(A). Area = probability; hatched = A occurs",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _mixture(plt, path: Path, rate_1=Fraction(1, 5), rate_2=Fraction(4, 5)) -> Path:
    """Two lines, each with independent checks; mixing can make the checks dependent."""
    r1, r2 = Fraction(rate_1), Fraction(rate_2)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    _mosaic(axes[0], plt, r1, r1, r1, f"Given line 1: each check passes with probability {r1}.\nLevel heights: independent")
    _mosaic(axes[1], plt, r2, r2, r2, f"Given line 2: each check passes with probability {r2}.\nLevel heights: independent")
    half = Fraction(1, 2)
    p_b = half * r1 + half * r2
    p_ab = half * r1 * r1 + half * r2 * r2
    p_a_given_b = p_ab / p_b
    p_a_given_not_b = (p_b - p_ab) / (1 - p_b)
    verdict = "Level heights: independent" if p_ab == p_b * p_b else "Stepped heights: dependent"
    _mosaic(axes[2], plt, p_b, p_a_given_b, p_a_given_not_b,
            f"Lines mixed half and half: P(A | B) = {p_a_given_b},\nP(A | not B) = {p_a_given_not_b}. {verdict}")
    fig.suptitle("Independent checks within each line can become dependent after mixing "
                 "(A = first check passes, B = second check passes)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 052 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _restrict_renormalise(plt, outdir / "052_restrict_renormalise.png"),
        _two_conditions(plt, outdir / "052_two_conditions.png"),
        _token_tree(plt, outdir / "052_token_tree.png"),
        _toy_language_tree(plt, outdir / "052_toy_language_tree.png"),
        _base_rate_grid(plt, outdir / "052_base_rate_grid.png"),
        _posterior_curve(plt, outdir / "052_posterior_curve.png"),
        _independence_tables(plt, outdir / "052_independence_tables.png"),
        _mixture(plt, outdir / "052_mixture.png"),
    ]
