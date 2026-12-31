"""f019.py -- figures for prereq lesson 019, Counting and combinatorics (step-by-step layer, 2026-12-08).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Importing this file
does nothing else. Each fig_* function takes the pyplot module and the numbers of its picture and returns
the figure, so the companion notebook can redraw a picture with the reader's numbers. Colours are the Okabe-Ito colour-blind-safe set; every distinction that a colour
carries is also carried by a hatch, a marker, a label or a position.
"""
from __future__ import annotations

import math
from itertools import permutations, product
from pathlib import Path

BLUE, ORANGE, GREEN, VERMILION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#666666"
SKY, YELLOW = "#56B4E9", "#F0E442"


def _tree(ax, first, second_for, title, crossed=()):
    """Draw a two-level decision tree. second_for maps each first choice to its list of second choices."""
    leaves = [(f, s) for f in first for s in second_for[f]]
    n_leaves = len(leaves)
    y_leaf = {leaf: n_leaves - 1 - i for i, leaf in enumerate(leaves)}
    ax.plot(0, (n_leaves - 1) / 2, "o", color="black", ms=7)
    ax.text(-0.05, (n_leaves - 1) / 2, "start", ha="right", va="center", fontsize=10)
    number = 0
    for f in first:
        ys = [y_leaf[(f, s)] for s in second_for[f]]
        y_mid = sum(ys) / len(ys)
        ax.plot([0, 1], [(n_leaves - 1) / 2, y_mid], "-", color=BLUE, lw=1.8)
        ax.plot(1, y_mid, "s", color=BLUE, ms=8)
        above = y_mid >= (n_leaves - 1) / 2
        ax.text(0.93, y_mid + (0.22 if above else -0.22), f, ha="right", va="bottom" if above else "top",
                fontsize=10, color=BLUE)
        for s in second_for[f]:
            y = y_leaf[(f, s)]
            dead = (f, s) in crossed
            ax.plot([1, 2], [y_mid, y], "--" if dead else "-", color=GREY if dead else ORANGE, lw=1.8)
            ax.plot(2, y, "x" if dead else "o", color=GREY if dead else ORANGE, ms=8, mew=2)
            if dead:
                ax.text(2.08, y, f"{f}{s}   not allowed", ha="left", va="center", fontsize=10, color=GREY)
            else:
                number += 1
                ax.text(2.08, y, f"{number}.  {f}, {s}", ha="left", va="center", fontsize=10)
    ax.set_xlim(-0.45, 3.3)
    ax.set_ylim(-0.8, n_leaves - 0.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["before any choice", "after choice 1", "after choice 2"], fontsize=9)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=11)


def fig_decision_tree(plt):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    shirts = ["red shirt", "blue shirt", "green shirt"]
    _tree(axes[0], shirts, {s: ["cap", "beanie"] for s in shirts},
          "Every branch splits in 2:\n3 x 2 = 6 outfits (multiplication rule)")
    _tree(axes[1], shirts, {"red shirt": ["cap", "beanie"], "blue shirt": ["cap"],
                            "green shirt": ["cap", "beanie"]},
          "Branches split unequally:\n2 + 1 + 2 = 5 outfits (add the branch counts)")
    for ax in axes:
        ax.set_xlabel("stage of the decision (read left to right); one leaf = one outcome")
    fig.suptitle("A decision tree: count the leaves, not the branches", fontsize=12)
    fig.tight_layout()
    return fig


def fig_replacement(plt, letters=("A", "B", "C")):
    letters = list(letters)
    n = len(letters)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, max(4.0, 0.52 * n * n + 0.9)))
    _tree(axes[0], letters, {a: letters for a in letters},
          f"With replacement: {n} x {n} = {n}^2 = {n * n} strings")
    _tree(axes[1], letters, {a: letters for a in letters},
          f"Without replacement: {n} x {n - 1} = P({n},2) = {n * (n - 1)} strings",
          crossed={(a, a) for a in letters})
    for ax in axes:
        ax.set_xlabel("position being filled (read left to right)")
    fig.suptitle("Strings of length 2 over the symbols " + ", ".join(letters) + ": reuse allowed (left) and forbidden (right)",
                 fontsize=12)
    fig.tight_layout()
    return fig


def fig_ordered_unordered(plt, people=("A", "B", "C", "D", "E")):
    from matplotlib.patches import Rectangle
    people = list(people)
    n = len(people)
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    for i in range(n):          # row: first chosen
        for j in range(n):      # column: second chosen
            y = n - 1 - i
            if i == j:
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor="#DDDDDD", edgecolor="black", hatch="xx"))
                ax.text(j + 0.5, y + 0.5, "same\nperson", ha="center", va="center", fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            elif i < j:
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor=SKY, edgecolor="black"))
                ax.text(j + 0.5, y + 0.6, f"{people[i]}{people[j]}", ha="center", va="center", fontsize=13,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
                ax.text(j + 0.5, y + 0.25, "{%s,%s}" % (people[i], people[j]), ha="center", va="center",
                        fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
            else:
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor=YELLOW, edgecolor="black", hatch="//"))
                ax.text(j + 0.5, y + 0.6, f"{people[i]}{people[j]}", ha="center", va="center", fontsize=13,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
                ax.text(j + 0.5, y + 0.25, "{%s,%s}" % (people[j], people[i]), ha="center", va="center",
                        fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks([k + 0.5 for k in range(n)])
    ax.set_xticklabels(people)
    ax.set_yticks([n - 1 - k + 0.5 for k in range(n)])
    ax.set_yticklabels(people)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("second person chosen")
    ax.set_ylabel("first person chosen")
    ax.set_aspect("equal")
    ax.set_title(f"{n * (n - 1)} ordered pairs (plain + striped cells) describe {n * (n - 1) // 2} unordered pairs:\n"
                 "each striped cell names the same set as its mirror image across the diagonal",
                 fontsize=11, pad=34)
    fig.text(0.5, 0.02, f"plain blue: {n * (n - 1) // 2} cells, one per subset      striped yellow: the same subsets again"
             "      crossed grey: not allowed (no reuse)", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_pascal(plt, rows=7, n_mark=5, k_mark=2):
    """Rows 0..rows-1 of the triangle; the entry C(n_mark, k_mark) and its two parents are marked.
    Needs 1 <= k_mark <= n_mark - 1 and n_mark <= rows - 1 <= 9."""
    from matplotlib.patches import FancyArrowPatch
    assert 1 <= k_mark <= n_mark - 1 and n_mark <= rows - 1 <= 9
    child, left, right = (n_mark, k_mark), (n_mark - 1, k_mark - 1), (n_mark - 1, k_mark)
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    pos = {}
    for n in range(rows):
        for k in range(n + 1):
            x, y = k - n / 2, -n
            pos[(n, k)] = (x, y)
            special = (n, k) in {child, left, right}
            face = {child: ORANGE, left: SKY, right: SKY}.get((n, k), "white")
            ax.text(x, y, str(math.comb(n, k)), ha="center", va="center", fontsize=14,
                    fontweight="bold" if special else "normal",
                    bbox=dict(boxstyle="circle,pad=0.35", facecolor=face, edgecolor="black",
                              lw=2.2 if special else 0.8))
        ax.text(-rows / 2 - 1.9, -n, f"n = {n}", ha="right", va="center", fontsize=10)
    for parent in [left, right]:
        (x0, y0), (x1, y1) = pos[parent], pos[child]
        ax.add_patch(FancyArrowPatch((x0 + 0.12 * (x1 - x0), y0 - 0.33), (x1 - 0.12 * (x1 - x0), y1 + 0.33),
                                     arrowstyle="-|>", mutation_scale=18, color=VERMILION, lw=2))
    cl, cr, cc = math.comb(*left), math.comb(*right), math.comb(*child)
    side = rows / 2 + 0.1
    ax.annotate(f"C({left[0]},{left[1]}) = {cl}\nsubsets that\ninclude the last item", xy=pos[left],
                xytext=(-side, -left[0] + 1.4), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=GREY))
    ax.annotate(f"C({right[0]},{right[1]}) = {cr}\nsubsets that\nexclude the last item", xy=pos[right],
                xytext=(side, -right[0] + 1.4), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=GREY))
    ax.text(0, -rows + 0.1, f"C({child[0]},{child[1]}) = {cl} + {cr} = {cc}", fontsize=11, ha="center",
            bbox=dict(facecolor=ORANGE, alpha=0.35, edgecolor="none"))
    ax.text(0, 0.75, "position k in a row counts from 0 on the left", ha="center", fontsize=9)
    ax.set_xlim(-rows / 2 - 2.8, rows / 2 + 2.1)
    ax.set_ylim(-rows - 0.3, 1.1)
    ax.axis("off")
    ax.set_title(f"Pascal's triangle, rows n = 0 to {rows - 1}: every inner entry is the sum of the two entries above it",
                 fontsize=11)
    fig.tight_layout()
    return fig


def fig_binomial_square(plt, a=3, b=2):
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    parts = [((0, b), a, a, SKY, "", f"a x a = a²\n{a} x {a} = {a * a}"),
             ((a, b), b, a, YELLOW, "//", f"a x b\n{a} x {b} = {a * b}"),
             ((0, 0), a, b, YELLOW, "\\\\", f"b x a\n{b} x {a} = {a * b}"),
             ((a, 0), b, b, ORANGE, "..", f"b x b = b²\n{b} x {b} = {b * b}")]
    for (x, y), w, h, colour, hatch, label in parts:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=colour, edgecolor="black", hatch=hatch, lw=1.5, alpha=0.85))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlim(-0.2, a + b + 0.2)
    ax.set_ylim(-0.2, a + b + 0.2)
    ax.set_xticks([0, a, a + b])
    ax.set_yticks([0, b, a + b])
    ax.set_xlabel(f"width: a = {a} units, then b = {b} units")
    ax.set_ylabel(f"height: b = {b} units (bottom), then a = {a} units (top)")
    ax.set_aspect("equal")
    ax.set_title(f"(a + b)² as an area: a² + 2ab + b², here {a * a} + {a * b} + {a * b} + {b * b} = {(a + b) ** 2} = {a + b}²\n"
                 "the two striped rectangles are the middle term 2ab that 'a² + b²' forgets", fontsize=10.5)
    fig.tight_layout()
    return fig


def fig_bits(plt, n=5, at_most=2):
    """Bars of C(n,k); the bars with k <= at_most are striped. Enumerates 2**n strings, so keep n <= 16."""
    ks = list(range(n + 1))
    counts = [math.comb(n, k) for k in ks]
    enumerated = [sum(1 for bits in product("01", repeat=n) if bits.count("1") == k) for k in ks]
    assert counts == enumerated
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for k, c in zip(ks, counts):
        low = k <= at_most
        ax.bar(k, c, color=SKY if low else ORANGE, edgecolor="black", hatch="//" if low else "")
        ax.text(k, c * 1.02 + 0.02 * max(counts), f"C({n},{k}) = {c}" if n <= 7 else str(c), ha="center", fontsize=10 if n <= 7 else 8)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=SKY, edgecolor="black", hatch="//", label=f"at most {at_most} ones: {sum(counts[:at_most + 1])} strings"),
               Patch(facecolor=ORANGE, edgecolor="black", label=f"at least {at_most + 1} ones: {sum(counts[at_most + 1:])} strings")]
    ax.annotate("the only string\nwith no ones: " + "0" * n, xy=(0, 1 + 0.08 * max(counts)),
                xytext=(0.15, 0.62 * max(counts)), fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xticks(ks)
    ax.set_xlabel("k = number of ones in the string")
    ax.set_ylabel(f"number of {n}-bit strings with exactly k ones")
    ax.set_ylim(0, 1.35 * max(counts))
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    ax.set_title(f"All 2^{n} = {2 ** n} bit strings of length {n}, sorted by how many ones they contain", fontsize=11)
    fig.tight_layout()
    return fig


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    assert len(list(permutations("ABCDE", 2))) == 20
    jobs = [("019_decision_tree.png", fig_decision_tree), ("019_replacement_trees.png", fig_replacement),
            ("019_ordered_vs_unordered.png", fig_ordered_unordered), ("019_pascal_triangle.png", fig_pascal),
            ("019_binomial_square.png", fig_binomial_square), ("019_bit_strings_by_ones.png", fig_bits)]
    paths = []
    for name, draw in jobs:
        fig = draw(plt)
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
