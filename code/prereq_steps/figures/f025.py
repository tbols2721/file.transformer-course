"""f025.py -- figures for prereq lesson 025 (vector spaces, bases, rank and nullspace).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
GREY = "#555555"


def _arrow(ax, start, end, colour, style="-", width=2.2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _plane_axes(ax, lim):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("x (first component)")
    ax.set_ylabel("y (second component)")


def subspace_or_not(plt, outdir: Path) -> Path:
    """Three subsets of the plane: one subspace and two that fail a different test each."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.0))
    xs = [-4, 4]

    ax = axes[0]
    _plane_axes(ax, 7)
    ax.plot(xs, [2 * x for x in xs], color=BLUE, lw=2.5, label="the set: y = 2x")
    _arrow(ax, (0, 0), (1, 2), GREEN)
    _arrow(ax, (0, 0), (3, 6), ORANGE, style="--")
    _arrow(ax, (0, 0), (-1, -2), RED, style=":")
    ax.plot([0], [0], "o", color="black", ms=8, zorder=5)
    ax.text(1.3, 1.6, "u = (1, 2)", color=GREEN, fontsize=11)
    ax.text(3.2, 5.2, "v = (3, 6)", color="#8a5f00", fontsize=11)
    ax.text(-6.6, -3.2, "2u − v = (−1, −2)\nstill on the line", color=RED, fontsize=11)
    ax.text(0.4, -1.2, "zero is in the set", fontsize=10)
    ax.set_title("y = 2x: a subspace\n(zero inside, closed under au + bv)", fontsize=12)

    ax = axes[1]
    _plane_axes(ax, 7)
    ax.plot(xs, [2 * x + 1 for x in xs], color=BLUE, lw=2.5)
    ax.plot([0], [0], "x", color=RED, ms=12, mew=3, zorder=5)
    _arrow(ax, (0, 0), (0, 1), GREEN)
    _arrow(ax, (0, 0), (1, 3), ORANGE, style="--")
    _arrow(ax, (0, 0), (1, 4), RED, style=":")
    ax.text(-3.4, 0.9, "u = (0, 1)", color=GREEN, fontsize=11)
    ax.text(1.4, 2.4, "v = (1, 3)", color="#8a5f00", fontsize=11)
    ax.text(-6.6, 4.4, "u + v = (1, 4)\noff the line", color=RED, fontsize=11)
    ax.plot([1], [4], "o", color=RED, ms=7, zorder=6)
    ax.text(0.5, -1.4, "zero is NOT in the set", color=RED, fontsize=10)
    ax.set_title("y = 2x + 1: not a subspace\n(misses zero, sums leave the line)", fontsize=12)

    ax = axes[2]
    _plane_axes(ax, 7)
    ax.fill([0, 7, 7, 0], [0, 0, 7, 7], color=BLUE, alpha=0.25, hatch="//", edgecolor=BLUE,
            label="the set")
    ax.plot([0], [0], "o", color="black", ms=8, zorder=5)
    _arrow(ax, (0, 0), (2, 3), GREEN)
    _arrow(ax, (0, 0), (-2, -3), RED, style=":")
    ax.text(2.3, 3.0, "u = (2, 3)\ninside", color=GREEN, fontsize=11)
    ax.text(-6.6, -4.6, "(−1)u = (−2, −3)\noutside", color=RED, fontsize=11)
    ax.text(0.4, -1.2, "zero is in the set", fontsize=10)
    ax.set_title("first quadrant (x ≥ 0, y ≥ 0): not a subspace\n(has zero, but −1 times u leaves)",
                 fontsize=12)

    fig.suptitle("A subspace must pass every test: contain zero AND stay closed under every au + bv",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    path = outdir / "025_subspace_or_not.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def span_plane(plt, outdir: Path) -> Path:
    """The span of (1,0,1) and (0,1,1) is the plane z = x + y; one point on it and one off it."""
    import numpy as np
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    g = np.linspace(-2.5, 2.5, 11)
    X, Y = np.meshgrid(g, g)
    ax.plot_surface(X, Y, X + Y, color=BLUE, alpha=0.22, edgecolor="#7fa8c9", lw=0.4)
    ax.quiver(0, 0, 0, 1, 0, 1, color=GREEN, lw=3, arrow_length_ratio=0.15)
    ax.quiver(0, 0, 0, 0, 1, 1, color=ORANGE, lw=3, arrow_length_ratio=0.15)
    ax.text(1.05, 0, 1.25, "v₁ = (1, 0, 1)", color=GREEN, fontsize=11)
    ax.text(0, 1.1, 1.3, "v₂ = (0, 1, 1)", color="#8a5f00", fontsize=11)
    ax.scatter([2], [-1], [1], color=GREEN, s=80, marker="o", depthshade=False)
    ax.text(2.5, -1.6, 1.9, "(2, −1, 1) = 2v₁ − v₂\non the plane", color="black", fontsize=10)
    ax.scatter([2], [-1], [0], color=RED, s=90, marker="X", depthshade=False)
    ax.plot([2, 2], [-1, -1], [0, 1], color=RED, ls="--", lw=2)
    ax.text(2.1, -1, -0.9, "(2, −1, 0)\noff the plane:\n0 ≠ 2 + (−1)", color=RED, fontsize=10)
    ax.scatter([0], [0], [0], color="black", s=40)
    ax.text(0.1, -0.4, -0.5, "0", fontsize=11)
    ax.set_xlabel("x (first component)")
    ax.set_ylabel("y (second component)")
    ax.set_zlabel("z (third component)")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_zlim(-5, 5)
    ax.view_init(elev=18, azim=-62)
    ax.set_title("span{v₁, v₂} is the plane z = x + y through zero:\n"
                 "a 2-dimensional subspace inside 3-dimensional space", fontsize=12)
    fig.tight_layout()
    path = outdir / "025_span_plane.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def basis_coordinates(plt, outdir: Path) -> Path:
    """The same vector (4, 2) reached by two bases: 4e1 + 2e2 and 3p + 1q."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))

    ax = axes[0]
    _plane_axes(ax, 5.5)
    ax.set_xlim(-1.5, 5.5)
    ax.set_ylim(-2.5, 4.5)
    _arrow(ax, (0, 0), (1, 0), GREEN, width=3.5)
    _arrow(ax, (0, 0), (0, 1), ORANGE, width=3.5)
    _arrow(ax, (0, 0), (4, 0), GREEN, style="--")
    _arrow(ax, (4, 0), (4, 2), ORANGE, style="--")
    _arrow(ax, (0, 0), (4, 2), "black", width=2.8)
    ax.text(0.2, -0.45, "e₁ = (1, 0)", color=GREEN, fontsize=11)
    ax.text(-1.4, 1.1, "e₂ = (0, 1)", color="#8a5f00", fontsize=11)
    ax.text(1.8, -0.45, "4 e₁", color=GREEN, fontsize=12)
    ax.text(4.1, 0.9, "2 e₂", color="#8a5f00", fontsize=12)
    ax.text(1.6, 1.5, "x = (4, 2)", fontsize=12)
    ax.set_title("standard basis e₁, e₂:  x = 4e₁ + 2e₂\ncoordinate list (4, 2)", fontsize=12)

    ax = axes[1]
    _plane_axes(ax, 5.5)
    ax.set_xlim(-1.5, 5.5)
    ax.set_ylim(-2.5, 4.5)
    for k in range(-6, 8):                       # grid lines of the p, q basis
        ax.plot([k - 8, k + 8], [-k - 8, -k + 8], color="#c7d9e8", lw=0.7, zorder=0)
        ax.plot([k - 8, k + 8], [k + 8, k - 8], color="#f1dcae", lw=0.7, zorder=0)
    _arrow(ax, (0, 0), (1, 1), GREEN, width=3.5)
    _arrow(ax, (0, 0), (1, -1), ORANGE, width=3.5)
    _arrow(ax, (0, 0), (3, 3), GREEN, style="--")
    _arrow(ax, (3, 3), (4, 2), ORANGE, style="--")
    _arrow(ax, (0, 0), (4, 2), "black", width=2.8)
    ax.text(-1.3, 0.9, "p = (1, 1)", color=GREEN, fontsize=11)
    ax.text(1.1, -1.4, "q = (1, −1)", color="#8a5f00", fontsize=11)
    ax.text(1.2, 2.2, "3 p", color=GREEN, fontsize=12)
    ax.text(3.7, 2.7, "1 q", color="#8a5f00", fontsize=12)
    ax.text(2.6, 0.7, "x = (4, 2)", fontsize=12)
    ax.set_title("basis p, q:  the same x = 3p + 1q\ncoordinate list (3, 1)", fontsize=12)

    fig.suptitle("One vector, two bases, two coordinate lists: "
                 "solid arrows are the basis vectors, dashed arrows are the steps", fontsize=13)
    fig.tight_layout()
    path = outdir / "025_basis_coordinates.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _grid(ax, rows, title, pivot_cols, note):
    n_rows, n_cols = len(rows), len(rows[0])
    for i in range(n_rows):
        for j in range(n_cols):
            is_pivot = j in pivot_cols
            ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (j, n_rows - 1 - i), 1, 1, facecolor="#cfe5f5" if is_pivot else "white",
                edgecolor="black", lw=1.2, hatch="//" if is_pivot else None))
            ax.text(j + 0.5, n_rows - 1 - i + 0.5, str(rows[i][j]), ha="center", va="center",
                    fontsize=18, fontweight="bold" if is_pivot else "normal")
    for j in range(n_cols):
        ax.text(j + 0.5, n_rows + 0.15, f"column {j + 1}", ha="center", va="bottom", fontsize=11)
        ax.text(j + 0.5, -0.2, "pivot" if j in pivot_cols else "free", ha="center", va="top",
                fontsize=11, color=BLUE if j in pivot_cols else RED)
    ax.set_xlim(-0.2, n_cols + 0.2)
    ax.set_ylim(-1.7, n_rows + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    ax.text(n_cols / 2, -0.9, note, ha="center", va="top", fontsize=11)


def pivot_columns(plt, outdir: Path) -> Path:
    """A and its reduced form side by side: same pivot positions, different column spaces."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    _grid(axes[0], [[1, 0, 1], [0, 1, 1], [1, 1, 2]], "original A", {0, 1},
          "basis of col(A): columns 1 and 2 of A,\n(1, 0, 1) and (0, 1, 1): the plane z = x + y")
    _grid(axes[1], [[1, 0, 1], [0, 1, 1], [0, 0, 0]], "reduced form R (after row operations)", {0, 1},
          "columns 1 and 2 of R are (1, 0, 0) and (0, 1, 0):\nthe plane z = 0, a DIFFERENT subspace")
    fig.suptitle("Row reduction keeps the pivot POSITIONS and the relation column 3 = column 1 + column 2,\n"
                 "but it moves the column space: take the basis from the original A", fontsize=13)
    fig.tight_layout()
    path = outdir / "025_pivot_columns.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def solution_lines(plt, outdir: Path) -> Path:
    """For the one-row matrix A = [1 2]: the nullspace line and its translates, the solution sets."""
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    _plane_axes(ax, 6)
    xs = [-6, 6]
    styles = {0: ("-", BLUE, 3.0), 4: ("--", ORANGE, 2.4), -6: (":", GREEN, 2.6)}
    for b, (ls, colour, lw) in styles.items():
        label = "x + 2y = 0: the nullspace (through zero)" if b == 0 else f"x + 2y = {b}: solutions of Ax = {b}"
        ax.plot(xs, [(b - x) / 2 for x in xs], ls=ls, color=colour, lw=lw, label=label)
    ax.plot([0], [0], "o", color="black", ms=8, zorder=5)
    _arrow(ax, (0, 0), (-2, 1), BLUE, width=3)
    ax.text(-4.6, 0.15, "null vector\nv = (−2, 1)", color=BLUE, fontsize=11)
    ax.plot([4], [0], "s", color="black", ms=9, zorder=6)
    ax.text(4.15, 0.25, "x_p = (4, 0)", fontsize=11)
    _arrow(ax, (4, 0), (2, 1), RED, width=2.6)
    _arrow(ax, (2, 1), (0, 2), RED, width=2.6)
    ax.plot([2, 0], [1, 2], "o", color=RED, ms=7, zorder=6)
    ax.text(2.15, 1.25, "x_p + v = (2, 1)", color=RED, fontsize=11)
    ax.text(0.2, 2.3, "x_p + 2v = (0, 2)", color=RED, fontsize=11)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
    ax.set_title("A = [1 2] maps (x, y) to x + 2y. Every solution set of Ax = b is the\n"
                 "nullspace line moved over: one particular solution plus any null vector",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "025_solution_lines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def rank_nullity_bars(plt, outdir: Path) -> Path:
    """Rank and nullity stacked for five matrices: the total is always the number of columns n."""
    cases = [("[[1,0,1],\n[0,1,1]]\n2×3", 2, 1), ("[1 2 3]\n1×3", 1, 2),
             ("3×4 example\n(section above)", 2, 2), ("[[1,2],\n[2,4]]\n2×2", 1, 1),
             ("identity\n3×3", 3, 0)]
    fig, ax = plt.subplots(figsize=(11, 6))
    xs = range(len(cases))
    ranks = [c[1] for c in cases]
    nulls = [c[2] for c in cases]
    ax.bar(xs, ranks, color=BLUE, edgecolor="black", label="rank = number of pivot columns")
    ax.bar(xs, nulls, bottom=ranks, color=ORANGE, edgecolor="black", hatch="//",
           label="nullity = number of free columns")
    for x, r, k in zip(xs, ranks, nulls):
        ax.text(x, r / 2, f"rank {r}", ha="center", va="center", color="white", fontsize=12,
                fontweight="bold")
        if k:
            ax.text(x, r + k / 2, f"nullity {k}", ha="center", va="center", fontsize=12,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(x, r + k + 0.08, f"n = {r + k} columns", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([c[0] for c in cases], fontsize=10)
    ax.set_ylabel("count of columns (input directions)")
    ax.set_xlabel("matrix (rows × columns)")
    ax.set_ylim(0, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.legend(loc="upper right", fontsize=10)
    ax.set_title("rank + nullity = n, the number of COLUMNS (input width), not the number of rows m\n"
                 "(the two agree only when m = n, as for the last two matrices)",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "025_rank_nullity_bars.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches  # noqa: F401  (used by _grid)
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [subspace_or_not(plt, outdir), span_plane(plt, outdir), basis_coordinates(plt, outdir),
            pivot_columns(plt, outdir), solution_lines(plt, outdir), rank_nullity_bars(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
