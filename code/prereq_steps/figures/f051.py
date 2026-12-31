"""f051.py -- figures for prereq lesson 051 (sample spaces, events and probability).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape or a text label.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
LIGHT = "#F2F2F2"


def _cell(ax, plt, col, row, text, face=LIGHT, hatch=None, fontsize=11, weight="normal"):
    """One square of a grid with its label on a white patch so that hatching never hides the text."""
    ax.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=face, edgecolor="black", hatch=hatch, linewidth=1))
    ax.text(col + 0.5, row + 0.5, text, ha="center", va="center", fontsize=fontsize, fontweight=weight,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def _dice_axes(ax, title):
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
    ax.set_title(title, fontsize=11)


def _two_coin_grid(plt, path: Path) -> Path:
    """The four ordered outcomes as a 2 by 2 grid, one event shaded, and the grouping by head count."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4))
    faces = "HT"
    for r, first in enumerate(faces):
        for c, second in enumerate(faces):
            outcome = first + second
            inside = outcome.count("H") == 1
            _cell(left, plt, c, r, outcome, face=ORANGE if inside else LIGHT, hatch="//" if inside else None,
                  fontsize=16, weight="bold" if inside else "normal")
    left.set_xlim(0, 2)
    left.set_ylim(2, 0)
    left.set_xticks([0.5, 1.5])
    left.set_xticklabels(["second is H", "second is T"])
    left.set_yticks([0.5, 1.5])
    left.set_yticklabels(["first is H", "first is T"])
    left.set_aspect("equal")
    left.tick_params(length=0)
    left.set_title("Sample space: 4 outcomes, one per cell.\nHatched cells: the event 'exactly one head'", fontsize=11)

    groups = {0: ["TT"], 1: ["HT", "TH"], 2: ["HH"]}
    for heads, members in groups.items():
        for level, outcome in enumerate(members):
            face, hatch = (ORANGE, "//") if heads == 1 else (LIGHT, None)
            right.add_patch(plt.Rectangle((heads - 0.4, level), 0.8, 1, facecolor=face, edgecolor="black", hatch=hatch))
            right.text(heads, level + 0.5, outcome, ha="center", va="center", fontsize=14,
                       bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        right.text(heads, len(members) + 0.12, f"{len(members)}/4", ha="center", va="bottom", fontsize=13)
    right.set_xlim(-0.7, 2.7)
    right.set_ylim(0, 2.7)
    right.set_xticks([0, 1, 2])
    right.set_yticks([0, 1, 2])
    right.set_xlabel("recorded value: number of heads")
    right.set_ylabel("number of outcomes in the group")
    right.set_title("Grouping by head count: 3 values,\nnot equally likely (1/4, 2/4, 1/4)", fontsize=11)
    fig.suptitle("An outcome is one cell; an event is a set of cells; grouping cells changes the weights", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _weight_bar(plt, path: Path, weights=(("red", 1, 2), ("green", 1, 3), ("blue", 1, 6)),
                event=("red", "blue")) -> Path:
    """A bar of total length one cut into the outcome weights; the event's pieces are hatched."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    left = Fraction(0)
    collected = Fraction(0)
    for name, num, den in weights:
        w = Fraction(num, den)
        inside = name in event
        ax.add_patch(plt.Rectangle((float(left), 0), float(w), 1, facecolor=ORANGE if inside else LIGHT,
                                   edgecolor="black", hatch="//" if inside else None, linewidth=1.5))
        ax.text(float(left + w / 2), 0.5, f"{name}\np = {w}", ha="center", va="center", fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        if inside:
            collected += w
        left += w
    for k in range(7):
        ax.vlines(k / 6, -0.12, 0, color="black", linewidth=1)
        ax.text(k / 6, -0.16, str(Fraction(k, 6)), ha="center", va="top", fontsize=10)
    ax.set_xlim(-0.03, max(1.03, float(left) + 0.03))
    ax.set_ylim(-0.5, 1.25)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("weight (the whole bar has length 1; ticks every 1/6)", labelpad=18)
    names = " or ".join(event)
    ax.set_title(f"The total weight is {left}. Hatched pieces: the event '{names}', P = {collected}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dice_events(plt, path: Path, threshold: int = 10) -> Path:
    """The 36 ordered pairs; A = at least one six, B = sum at least threshold, with the overlap marked."""
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    counts = {"A only": 0, "both": 0, "B only": 0, "neither": 0}
    for i in range(1, 7):
        for j in range(1, 7):
            in_a = 6 in (i, j)
            in_b = i + j >= threshold
            if in_a and in_b:
                face, hatch, key = GREEN, "xx", "both"
            elif in_a:
                face, hatch, key = BLUE, "//", "A only"
            elif in_b:
                face, hatch, key = ORANGE, "..", "B only"
            else:
                face, hatch, key = LIGHT, None, "neither"
            counts[key] += 1
            _cell(ax, plt, j - 1, i - 1, f"({i},{j})", face=face, hatch=hatch, fontsize=9)
    _dice_axes(ax, "")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, hatch="//", edgecolor="black",
                      label=f"A only (a six, sum below {threshold}): {counts['A only']}"),
        plt.Rectangle((0, 0), 1, 1, facecolor=GREEN, hatch="xx", edgecolor="black",
                      label=f"A and B: {counts['both']}"),
        plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, hatch="..", edgecolor="black",
                      label=f"B only (sum at least {threshold}, no six): {counts['B only']}"),
        plt.Rectangle((0, 0), 1, 1, facecolor=LIGHT, edgecolor="black", label=f"neither: {counts['neither']}"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=10, frameon=False)
    a = counts["A only"] + counts["both"]
    b = counts["B only"] + counts["both"]
    union = a + b - counts["both"]
    ax.set_title(f"|A| = {a}, |B| = {b}, |A and B| = {counts['both']}:  |A or B| = {a} + {b} - {counts['both']} = {union}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _set_rules(plt, path: Path) -> Path:
    """Three small dice grids: a complement, a subset with its difference, and a difference without a subset."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    panels = [
        ("Complement: B = sum at least 10 (6 cells),\nnot B = the other 30 cells",
         lambda i, j: (ORANGE, "..", "B") if i + j >= 10 else (LIGHT, None, "")),
        ("Subset: A = sum at least 11 (3 cells) inside B.\nB without A = 6 - 3 = 3 cells",
         lambda i, j: (GREEN, "xx", "A") if i + j >= 11 else ((ORANGE, "..", "B") if i + j >= 10 else (LIGHT, None, ""))),
        ("No subset: C = at least one six (11 cells).\nB without C = 1 cell, not 6 - 11",
         lambda i, j: ((GREEN, "xx", "B,C") if (i + j >= 10 and 6 in (i, j)) else
                       (ORANGE, "..", "B") if i + j >= 10 else
                       (BLUE, "//", "C") if 6 in (i, j) else (LIGHT, None, ""))),
    ]
    for ax, (title, rule) in zip(axes, panels):
        for i in range(1, 7):
            for j in range(1, 7):
                face, hatch, label = rule(i, j)
                _cell(ax, plt, j - 1, i - 1, label, face=face, hatch=hatch, fontsize=9)
        _dice_axes(ax, title)
    fig.suptitle("Each cell has weight 1/36, so every rule here is a statement about counting cells", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dice_sums(plt, path: Path, highlight: int = 7) -> Path:
    """Left: each ordered pair labelled by its sum. Right: how many pairs give each sum."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    counts = {}
    for i in range(1, 7):
        for j in range(1, 7):
            s = i + j
            counts[s] = counts.get(s, 0) + 1
            hit = s == highlight
            _cell(left, plt, j - 1, i - 1, str(s), face=ORANGE if hit else LIGHT, hatch="//" if hit else None,
                  fontsize=12, weight="bold" if hit else "normal")
    _dice_axes(left, f"36 equally weighted pairs, each labelled by its sum.\nHatched: the {counts.get(highlight, 0)} pairs with sum {highlight}")
    sums = sorted(counts)
    bars = right.bar(sums, [counts[s] for s in sums], color=[ORANGE if s == highlight else GREY for s in sums],
                     edgecolor="black")
    for bar, s in zip(bars, sums):
        if s == highlight:
            bar.set_hatch("//")
        right.text(s, counts[s] + 0.42, f"{counts[s]}/36", ha="center", va="bottom", fontsize=10,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
    right.axhline(36 / 11, color=RED, linestyle="--", linewidth=1.5,
                  label="dashed line: what 'eleven equally likely sums'\nwould give every sum (1/11 = 3.27 pairs' worth)")
    right.legend(loc="upper left", fontsize=9, frameon=False)
    right.set_xticks(sums)
    right.set_ylim(0, 8.2)
    right.set_xlabel("recorded value: the sum of the two faces")
    right.set_ylabel("number of pairs in the group (each pair weighs 1/36)")
    right.set_title("Grouping by sum: 11 values with unequal weights", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _geometric_bar(plt, path: Path, terms: int = 7) -> Path:
    """The weights 1/2, 1/4, 1/8, ... as pieces of a unit bar; even-numbered pieces are hatched."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 5.4), gridspec_kw={"height_ratios": [1, 1.25]})
    left = 0.0
    for n in range(1, terms + 1):
        w = 0.5 ** n
        even = n % 2 == 0
        top.add_patch(plt.Rectangle((left, 0), w, 1, facecolor=ORANGE if even else LIGHT, edgecolor="black",
                                    hatch="//" if even else None))
        if w > 0.05:
            top.text(left + w / 2, 0.5, f"n = {n}\n1/{2 ** n}", ha="center", va="center", fontsize=11,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        left += w
    top.add_patch(plt.Rectangle((left, 0), 1 - left, 1, facecolor="white", edgecolor="black", linestyle=":"))
    top.annotate(f"after {terms} pieces the\nuncovered part is 1/{2 ** terms}", xy=(1 - (1 - left) / 2, 1.0), xytext=(0.80, 1.5),
                 ha="center", fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    top.set_xlim(-0.01, 1.01)
    top.set_ylim(0, 2.1)
    top.set_yticks([])
    top.set_xticks([0, 0.5, 0.75, 0.875, 1.0])
    top.set_xticklabels(["0", "1/2", "3/4", "7/8", "1"])
    top.set_xlabel("total weight covered so far (partial sum)")
    top.set_title("p(n) = 1/2^n: each piece is half of what is left. Hatched: even n", fontsize=11)
    for side in ("top", "right", "left"):
        top.spines[side].set_visible(False)

    ks = list(range(1, 9))
    partial = []
    total = Fraction(0)
    for k in ks:
        total += Fraction(1, 4 ** k)
        partial.append(float(total))
    bottom.plot(ks, partial, marker="o", color=BLUE, label="sum of the first k even-numbered weights")
    bottom.axhline(1 / 3, color=RED, linestyle="--", label="1/3 (the limit)")
    for k, value in zip(ks[:3], partial[:3]):
        bottom.annotate(f"{Fraction(value).limit_denominator(100)}", xy=(k, value), xytext=(k + 0.15, value - 0.012),
                        fontsize=10)
    bottom.set_xlabel("k = how many even-numbered weights are added (n = 2, 4, ..., 2k)")
    bottom.set_ylabel("partial sum")
    bottom.set_ylim(0.225, 0.345)
    bottom.set_title("P(even) is a limit: the partial sums rise toward 1/3 and never pass it", fontsize=11)
    bottom.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _frequency_paths(plt, path: Path, p: float = 0.5, seeds=(1, 2, 3), flips: int = 10000) -> Path:
    """Running frequency of an event of probability p in several simulated records, with the 2-yardstick band."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    styles = ["-", "--", "-."]
    colours = [BLUE, ORANGE, GREEN]
    for k, seed in enumerate(seeds):
        rng = random.Random(seed)
        hits = 0
        xs, ys = [], []
        for n in range(1, flips + 1):
            hits += rng.random() < p
            xs.append(n)
            ys.append(hits / n)
        ax.plot(xs, ys, linestyle=styles[k % 3], color=colours[k % 3], linewidth=1.4, label=f"record with seed {seed}")
    ns = [n for n in range(1, flips + 1)]
    upper = [min(1.0, p + 2 * math.sqrt(p * (1 - p) / n)) for n in ns]
    lower = [max(0.0, p - 2 * math.sqrt(p * (1 - p) / n)) for n in ns]
    ax.fill_between(ns, lower, upper, color=GREY, alpha=0.22, label="p plus or minus 2 * sqrt(p(1-p)/N)")
    ax.axhline(p, color="black", linewidth=1, linestyle=":", label=f"model probability p = {p:g}")
    ax.set_xscale("log")
    ax.set_xlabel("N = number of observations so far (logarithmic scale)")
    ax.set_ylabel("frequency of the event in the first N observations")
    ax.set_ylim(0, 1)
    ax.set_title("A frequency is a property of a record: different records, different paths.\n"
                 "The band of typical error narrows like 1/sqrt(N); it never becomes zero", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 051 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _two_coin_grid(plt, outdir / "051_two_coin_grid.png"),
        _weight_bar(plt, outdir / "051_weight_bar.png"),
        _set_rules(plt, outdir / "051_set_rules.png"),
        _dice_events(plt, outdir / "051_dice_events.png"),
        _dice_sums(plt, outdir / "051_dice_sums.png"),
        _geometric_bar(plt, outdir / "051_geometric_bar.png"),
        _frequency_paths(plt, outdir / "051_frequency_paths.png"),
    ]
