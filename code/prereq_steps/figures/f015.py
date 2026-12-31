"""f015.py -- figures for prereq lesson 015 (sequences, sums and recurrences).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. All numbers are computed here with exact fractions
and converted to floats only for plotting.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"      # Okabe-Ito colour-blind-safe palette
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
GREY = "#555555"


def _index_and_terms(plt, outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    idx = [0, 1, 2, 3]
    arith = [3 + 2 * n for n in idx]
    geom = [80 / 2**n for n in idx]
    ax = axes[0]
    ax.vlines(idx, 0, arith, color=BLUE, linewidth=2)
    ax.plot(idx, arith, "o", color=BLUE, markersize=9)
    for n, v in zip(idx, arith):
        ax.annotate(f"$a_{n}={v}$", (n, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11)
    for n in idx[:-1]:
        ax.annotate("", xy=(n + 1, arith[n + 1]), xytext=(n, arith[n]),
                    arrowprops=dict(arrowstyle="->", color=GREY, linestyle="--"))
        ax.text(n + 0.5, arith[n] + 0.2, "+2", color=GREY, ha="center", va="top", fontsize=11)
    ax.set_title("Arithmetic: add 2 each step\n$a_n = 3 + 2n$", fontsize=12)
    ax.set_xlabel("index n (which term)", fontsize=11)
    ax.set_ylabel("term $a_n$ (the value)", fontsize=11)
    ax.set_xticks(idx)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylim(0, 11.5)
    ax = axes[1]
    ax.vlines(idx, 0, geom, color=VERMILION, linewidth=2)
    ax.plot(idx, geom, "s", color=VERMILION, markersize=9)
    for n, v in zip(idx, geom):
        ax.annotate(f"$a_{n}={v:g}$", (n, v), textcoords="offset points", xytext=(8, 6), ha="left", fontsize=11)
    for n in idx[:-1]:
        ax.annotate("", xy=(n + 1, geom[n + 1]), xytext=(n, geom[n]),
                    arrowprops=dict(arrowstyle="->", color=GREY, linestyle="--"))
        ax.text(n + 0.42, (geom[n] + geom[n + 1]) / 2 - 3, "×1/2", color=GREY, ha="right", va="top", fontsize=11)
    ax.set_title("Geometric: multiply by 1/2 each step\n$a_n = 80\\,(1/2)^n$", fontsize=12)
    ax.set_xlabel("index n (which term)", fontsize=11)
    ax.set_ylabel("term $a_n$ (the value)", fontsize=11)
    ax.set_xticks(idx)
    ax.set_xlim(-0.5, 3.9)
    ax.set_ylim(0, 95)
    fig.suptitle("A sequence is a set of separate points: one value for each index", fontsize=13)
    fig.tight_layout()
    path = outdir / "015_index_and_terms.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _arithmetic_pairing(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    forward = [3, 5, 7, 9]
    backward = forward[::-1]
    for row, (f, b) in enumerate(zip(forward, backward)):
        y = 3 - row
        ax.add_patch(Rectangle((0, y), f, 0.8, facecolor=BLUE, edgecolor="black"))
        ax.add_patch(Rectangle((f, y), b, 0.8, facecolor=ORANGE, edgecolor="black", hatch="//"))
        ax.text(f / 2, y + 0.4, str(f), ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        ax.text(f + b / 2, y + 0.4, str(b), ha="center", va="center", color="black", fontsize=13, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(12.3, y + 0.4, f"{f} + {b} = 12", ha="left", va="center", fontsize=12)
    for x in range(1, 12):
        ax.plot([x, x], [0, 3.8], color="white", linewidth=0.4, alpha=0.6)
    ax.set_xlim(-0.3, 17)
    ax.set_ylim(-0.9, 4.3)
    ax.set_yticks([3.4, 2.4, 1.4, 0.4])
    ax.set_yticklabels(["row 1", "row 2", "row 3", "row 4"], fontsize=11)
    ax.set_xticks(range(0, 13, 2))
    ax.set_xlabel("length of the row (units)", fontsize=11)
    ax.set_ylabel("one row per term (n = 4 rows)", fontsize=11)
    ax.text(6, -0.55, "plain blue = the sum forward (3, 5, 7, 9)      hatched orange = the same sum backward (9, 7, 5, 3)",
            ha="center", va="center", fontsize=10)
    ax.set_title("Two copies of 3 + 5 + 7 + 9 fill a 4 by 12 rectangle: 2S = 4 × 12 = 48, so S = 24", fontsize=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = outdir / "015_arithmetic_pairing.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _geometric_bar(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(10, 3.4))
    terms = [80, 40, 20, 10]
    colours = [BLUE, GREEN, ORANGE, VERMILION]
    hatches = ["", "..", "//", "xx"]
    left = 0
    for i, (t, c, h) in enumerate(zip(terms, colours, hatches)):
        ax.add_patch(Rectangle((left, 0), t, 1, facecolor=c, edgecolor="black", hatch=h))
        ax.text(left + t / 2, 1.18, f"{t}", ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.text(left + t / 2, -0.2, f"term {i}", ha="center", va="top", fontsize=10)
        left += t
    ax.add_patch(Rectangle((150, 0), 10, 1, facecolor="white", edgecolor="black", linestyle="--"))
    ax.text(155, 1.18, "10", ha="center", va="bottom", fontsize=13)
    ax.text(155, -0.2, "not yet\nadded", ha="center", va="top", fontsize=10)
    ax.annotate("", xy=(0, 1.75), xytext=(150, 1.75), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(75, 1.82, "four terms add to 150", ha="center", va="bottom", fontsize=11)
    ax.axvline(160, color="black", linewidth=2)
    ax.text(160.8, 0.5, "160 =\nthe limit", ha="left", va="center", fontsize=11)
    ax.set_xlim(-2, 178)
    ax.set_ylim(-0.75, 2.3)
    ax.set_yticks([])
    ax.set_xticks([0, 80, 120, 140, 150, 160])
    ax.set_xlabel("running total after each term", fontsize=11)
    ax.set_title("Each term fills half of the gap that is left: the gap after n terms is 160 × (1/2)$^n$", fontsize=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = outdir / "015_geometric_bar.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _partial(a, r, count):
    out, total, term = [], Fraction(0), Fraction(a)
    for _ in range(count):
        total += term
        term = r * term
        out.append(float(total))
    return out


def _partial_sums(plt, outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    count = 10
    ns = list(range(1, count + 1))
    cases = [
        (80, Fraction(1, 2), 160.0, "a = 80, r = 1/2\nrises toward 160, never passes it", BLUE, "o"),
        (1, Fraction(-1, 2), 2 / 3, "a = 1, r = −1/2\nalternates around 2/3, gap halves", GREEN, "s"),
        (1, Fraction(-1), None, "a = 1, r = −1\nalternates 1, 0, 1, 0: no limit", VERMILION, "D"),
    ]
    for ax, (a, r, limit, title, colour, marker) in zip(axes, cases):
        sums = _partial(a, r, count)
        ax.plot(ns, sums, marker=marker, color=colour, linestyle=":", markersize=7, label="partial sum $S_n$")
        if limit is not None:
            ax.axhline(limit, color="black", linestyle="--", linewidth=1.5, label=f"limit = {limit:.4g}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("n = number of terms added", fontsize=11)
        ax.set_ylabel("partial sum $S_n$", fontsize=11)
        ax.set_xticks(ns)
        ax.legend(fontsize=9, loc="lower right" if limit == 160.0 else "upper right")
    axes[2].set_ylim(-0.4, 1.9)
    fig.suptitle("An infinite sum is the value the partial sums approach, if there is one", fontsize=13)
    fig.tight_layout()
    path = outdir / "015_partial_sums.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _fixed_point(plt, outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ns = list(range(0, 7))
    ax = axes[0]
    for x0, colour, marker in [(Fraction(0), BLUE, "o"), (Fraction(8), ORANGE, "s")]:
        xs, x = [], x0
        for _ in ns:
            xs.append(float(x))
            x = x / 2 + 2
        ax.plot(ns, xs, marker=marker, color=colour, linestyle=":", markersize=7, label=f"start $x_0$ = {x0}")
    ax.axhline(4, color="black", linestyle="--", linewidth=1.5, label="fixed point x* = 4")
    ax.set_title("r = 1/2: the gap to 4 halves each step\n$x_{n+1} = x_n/2 + 2$ (attracting)", fontsize=11)
    ax.set_xlabel("step n", fontsize=11)
    ax.set_ylabel("value $x_n$", fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax = axes[1]
    for x0, colour, marker in [(Fraction(-99, 100), BLUE, "o"), (Fraction(-101, 100), ORANGE, "s")]:
        xs, x = [], x0
        for _ in ns:
            xs.append(float(x))
            x = 2 * x + 1
        ax.plot(ns, xs, marker=marker, color=colour, linestyle=":", markersize=7, label=f"start $x_0$ = {float(x0)}")
    ax.axhline(-1, color="black", linestyle="--", linewidth=1.5, label="fixed point x* = −1")
    ax.set_title("r = 2: the gap to −1 doubles each step\n$x_{n+1} = 2x_n + 1$ (repelling)", fontsize=11)
    ax.set_xlabel("step n", fontsize=11)
    ax.set_ylabel("value $x_n$", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("A fixed point exists in both pictures; only |r| < 1 pulls nearby values toward it", fontsize=13)
    fig.tight_layout()
    path = outdir / "015_fixed_point.png"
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
        _index_and_terms(plt, outdir),
        _arithmetic_pairing(plt, outdir),
        _geometric_bar(plt, outdir),
        _partial_sums(plt, outdir),
        _fixed_point(plt, outdir),
    ]


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
