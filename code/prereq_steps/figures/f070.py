"""f070.py -- figures for prereq lesson 070 (bidiagonal reduction, Jacobi rotations and a numerical SVD).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"


def _arrow(ax, start, end, colour, style="-", width=2.4):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=18))


def _plane(ax, lim_x, lim_y, xlabel, ylabel):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(*lim_x)
    ax.set_ylim(*lim_y)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def bidiagonal_steps(plt, outdir: Path) -> Path:
    """The six stages of the lesson's 3-by-3 reduction as grids of numbers."""
    stages = [
        ("A", [[3, 0, 5], [4, 5, 0], [0, 0, 5]], []),
        ("after H₁ (left):\ncolumn 1 cleared below the diagonal", [[-5, -4, -3], [0, 3, -4], [0, 0, 5]], [(1, 0)]),
        ("after K₁ (right):\nrow 1 cleared beyond the superdiagonal", [[-5, 5, 0], [0, 0, -5], [0, -3, 4]], [(0, 2)]),
        ("after H₂ (left):\ncolumn 2 cleared below the diagonal", [[-5, 5, 0], [0, -3, 4], [0, 0, -5]], [(2, 1)]),
        ("after K₂ (right):\ncolumn 3 changes sign", [[-5, 5, 0], [0, -3, -4], [0, 0, 5]], []),
        ("after H₃ (left): row 3 changes sign.\nThis is B: upper bidiagonal", [[-5, 5, 0], [0, -3, -4], [0, 0, -5]], []),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4))
    for ax, (title, grid, new_zeros) in zip(axes.ravel(), stages):
        for i in range(3):
            for j in range(3):
                value = grid[i][j]
                on_band = (j == i) or (j == i + 1)
                if (i, j) in new_zeros:
                    face, hatch = "#bfe5d6", "//"
                elif value == 0:
                    face, hatch = "#eeeeee", None
                elif on_band:
                    face, hatch = "#cfe3f3", None
                else:
                    face, hatch = "#fbe3c0", ".."
                ax.add_patch(plt.Rectangle((j, 2 - i), 1, 1, facecolor=face, edgecolor="black", lw=1.2, hatch=hatch))
                ax.text(j + 0.5, 2 - i + 0.5, str(value), ha="center", va="center", fontsize=20,
                        fontweight="bold" if value != 0 else "normal", color="black" if value != 0 else GREY)
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5, 2.5])
        ax.set_xticklabels(["column 1", "column 2", "column 3"])
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels(["row 3", "row 2", "row 1"])
        ax.set_title(title, fontsize=12)
    fig.suptitle("Bidiagonal reduction of the lesson's matrix, one orthogonal transformation at a time.\n"
                 "Blue: on the diagonal or superdiagonal. Dotted orange: nonzero elsewhere (still to clear). "
                 "Hatched green: a zero made by this step. Grey: zero.", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = outdir / "070_bidiagonal_steps.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def givens_rotation(plt, outdir: Path) -> Path:
    """Rotating the vector (3, 4) clockwise by its own angle puts it on the first axis."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(9, 7.4))
    _plane(ax, (-0.8, 6.2), (-0.8, 5.0), "first component", "second component")
    theta = math.atan2(4, 3)
    arc = np.linspace(0, theta, 60)
    ax.plot(5 * np.cos(arc), 5 * np.sin(arc), color=GREY, lw=1.5, ls=":")
    ax.plot(1.2 * np.cos(arc), 1.2 * np.sin(arc), color=RED, lw=2.5)
    ax.text(1.35, 0.45, "θ = atan2(4, 3)\n≈ 53.13°", color=RED, fontsize=13)
    _arrow(ax, (0, 0), (3, 4), BLUE)
    _arrow(ax, (0, 0), (5, 0), GREEN, style="--")
    ax.text(3.1, 4.1, "x = (3, 4), length 5", color=BLUE, fontsize=13)
    ax.text(3.3, -0.55, "G x = (5, 0): second entry is 0", color=GREEN, fontsize=13)
    ax.plot([3, 3], [0, 4], color=BLUE, lw=1, ls=":")
    ax.text(3.08, 1.8, "4", color=BLUE, fontsize=12)
    ax.text(1.4, -0.38, "3", color=BLUE, fontsize=12)
    ax.annotate("", xy=(4.75, 1.55), xytext=(3.55, 3.5),
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.8, connectionstyle="arc3,rad=-0.25"))
    ax.text(4.55, 2.8, "rotate clockwise\nby θ", color=GREY, fontsize=12)
    ax.set_title("A Givens rotation G = [[c, s], [−s, c]] with c = 3/5, s = 4/5\n"
                 "turns (3, 4) onto the first axis: the length stays 5, the second entry becomes 0", fontsize=13)
    fig.tight_layout()
    path = outdir / "070_givens_rotation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def jacobi_pair(plt, outdir: Path) -> Path:
    """Two columns before and after one Jacobi rotation: a slanted pair becomes a perpendicular pair."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    a, b = (3.0, -2.4), (4.0, 1.8)
    na, nb = math.hypot(*a), math.hypot(*b)
    angle = math.degrees(math.acos((a[0] * b[0] + a[1] * b[1]) / (na * nb)))

    ax = axes[0]
    _plane(ax, (-1.0, 6.0), (-3.6, 3.0), "first output component", "second output component")
    _arrow(ax, (0, 0), a, BLUE)
    _arrow(ax, (0, 0), b, ORANGE, style="--")
    ax.text(2.0, -2.95, f"a = (3, −2.4)\nlength {na:.3f}", color=BLUE, fontsize=12.5)
    ax.text(3.2, 2.1, f"b = (4, 1.8)\nlength {nb:.3f}", color="#8a5f00", fontsize=12.5)
    ax.text(1.15, -0.3, f"{angle:.1f}°", color=RED, fontsize=13)
    ax.set_title("Before: the two columns of A\na·b = 7.68, not perpendicular", fontsize=13)

    ax = axes[1]
    _plane(ax, (-1.0, 6.0), (-3.6, 3.0), "first output component", "second output component")
    _arrow(ax, (0, 0), (0, -3), BLUE)
    _arrow(ax, (0, 0), (5, 0), ORANGE, style="--")
    ax.add_patch(plt.Rectangle((0, -0.35), 0.35, 0.35, fill=False, edgecolor=RED, lw=2))
    ax.text(0.5, -0.95, "90°", color=RED, fontsize=13)
    ax.text(0.2, -3.1, "a′ = 0.8a − 0.6b = (0, −3)\nlength 3", color=BLUE, fontsize=12.5)
    ax.text(2.2, 0.35, "b′ = 0.6a + 0.8b = (5, 0)\nlength 5", color="#8a5f00", fontsize=12.5)
    ax.set_title("After the rotation with c = 4/5, s = 3/5\n"
                 "a′·b′ = 0: perpendicular; the lengths 5 and 3 are the singular values", fontsize=13)

    fig.suptitle("One Jacobi rotation mixes two columns so that they become perpendicular. "
                 f"Squared lengths before: {na * na:.2f} + {nb * nb:.2f} = 34; after: 9 + 25 = 34.", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = outdir / "070_jacobi_pair.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _jacobi_history():
    """Energy after each maximal-pivot rotation and off-norm after each cyclic sweep, 4-by-3 example."""
    import numpy as np
    A = np.array([[4.0, 0.0, 2.0], [1.0, 3.0, 0.0], [0.0, 1.0, 1.0], [2.0, 1.0, 3.0]])

    def rotate(C, p, q):
        alpha, beta, gamma = C[:, p] @ C[:, p], C[:, q] @ C[:, q], C[:, p] @ C[:, q]
        if gamma == 0.0:
            return
        d = (beta - alpha) / 2.0
        t = math.copysign(1.0, d) * gamma / (abs(d) + math.hypot(d, gamma)) if d != 0.0 else 1.0
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        C[:, [p, q]] = C[:, [p, q]] @ np.array([[c, s], [-s, c]])

    def energy(C):
        G = C.T @ C
        return float(sum(G[i, j] ** 2 for i in range(3) for j in range(3) if i != j))

    C = A.copy()
    energies = [energy(C)]
    for _ in range(6):
        G = C.T @ C
        pairs = [(abs(G[p, q]), p, q) for p in range(3) for q in range(p + 1, 3)]
        _, p, q = max(pairs, key=lambda item: item[0])
        rotate(C, p, q)
        energies.append(energy(C))
    C = A.copy()
    sweeps = [math.sqrt(energy(C))]
    for _ in range(3):
        for p in range(2):
            for q in range(p + 1, 3):
                rotate(C, p, q)
        sweeps.append(math.sqrt(max(energy(C), 0.0)))
    return energies, sweeps


def energy_decay(plt, outdir: Path) -> Path:
    """Off-diagonal energy per rotation against the proved bound, and off-norm per cyclic sweep."""
    energies, sweeps = _jacobi_history()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))

    ax = axes[0]
    ks = list(range(len(energies)))
    bound = [energies[0] * (2 / 3) ** k for k in ks]
    ax.semilogy(ks, energies, "o-", color=BLUE, ms=9, lw=2, label="measured energy after k rotations")
    ax.semilogy(ks, bound, "s--", color=RED, ms=7, lw=2, mfc="none", label="proved bound (2/3)ᵏ · E₀  (n = 3)")
    for k, e in zip(ks, energies):
        if k < 2:
            ax.text(k + 0.1, e / 40, f"{e:.1e}", fontsize=10, color=BLUE)
        else:
            ax.text(k + 0.12, e * 6, f"{e:.1e}", fontsize=10, color=BLUE)
    ax.set_xlabel("k, number of rotations (largest pair each time)")
    ax.set_ylabel("off-diagonal energy Σ over i≠j of g_ij² (log scale)")
    ax.set_title("Maximal-pivot rule: energy starts at the bound,\nthen falls far below it in this example", fontsize=13)
    ax.set_ylim(1e-28, 1e5)
    ax.set_xlim(-0.3, 6.8)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=11)

    ax = axes[1]
    floor = 1e-15
    shown = [max(v, floor) for v in sweeps]
    ax.semilogy(range(len(sweeps)), shown, "o-", color=GREEN, ms=10, lw=2)
    for k, (v, s) in enumerate(zip(sweeps, shown)):
        label = f"{v:.2e}" if v > 1e-12 else "rounding level\n(below 1e-12)"
        ax.text(k + 0.08, s * 3, label, fontsize=10.5, color=GREEN)
    ax.set_xticks(range(len(sweeps)))
    ax.set_xlim(-0.3, len(sweeps) + 0.1)
    ax.set_ylim(1e-17, 1e4)
    ax.set_xlabel("number of complete sweeps (one sweep = every pair once)")
    ax.set_ylabel("off-diagonal norm h = √energy (log scale)")
    ax.set_title("Cyclic sweeps: each sweep removes\nmore digits than the one before", fontsize=13)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)

    fig.suptitle("One-sided Jacobi on the 4-by-3 matrix [[4,0,2],[1,3,0],[0,1,1],[2,1,3]]: "
                 "how fast the columns become perpendicular", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "070_energy_decay.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def wide_barrier(plt, outdir: Path) -> Path:
    """Three unit vectors in a plane cannot be pairwise perpendicular: the best case and a histogram."""
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))

    ax = axes[0]
    _plane(ax, (-1.5, 1.5), (-1.5, 1.5), "first output component", "second output component")
    circle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(circle), np.sin(circle), color="#bbbbbb", lw=1)
    styles = [(0, BLUE, "-", "z₁ (0°)"), (120, ORANGE, "--", "z₂ (120°)"), (240, GREEN, ":", "z₃ (240°)")]
    for deg, colour, ls, name in styles:
        x, y = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        _arrow(ax, (0, 0), (x, y), colour, style=ls, width=3)
        ax.text(x * 1.22 - 0.22 + (0.12 if deg == 0 else 0), y * 1.22 - 0.04 + (0.1 if deg == 0 else 0), name, color=colour if colour != ORANGE else "#8a5f00", fontsize=13)
    ax.set_title("Three unit vectors in a plane, 120° apart:\nevery pair has dot product cos 120° = −1/2", fontsize=13)

    ax = axes[1]
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, size=(100000, 3))
    c01 = np.abs(np.cos(theta[:, 0] - theta[:, 1]))
    c02 = np.abs(np.cos(theta[:, 0] - theta[:, 2]))
    c12 = np.abs(np.cos(theta[:, 1] - theta[:, 2]))
    worst = np.maximum(np.maximum(c01, c02), c12)
    ax.hist(worst, bins=np.linspace(0.4, 1.0, 61), color=BLUE, edgecolor="black", lw=0.3)
    ax.axvline(0.5, color=RED, lw=2.5, ls="--")
    ax.text(0.405, ax.get_ylim()[1] * 0.80, "no triple\nfalls here", color=RED, fontsize=12)
    ax.text(0.515, ax.get_ylim()[1] * 0.93, "barrier 1/2", color=RED, fontsize=12)
    ax.set_xlabel("largest |cosine| among the three pairs")
    ax.set_ylabel("number of random triples (out of 100000)")
    ax.set_title("100000 random triples of unit vectors in the plane:\nthe largest pairwise |cosine| is never below 1/2", fontsize=13)

    fig.suptitle("The barrier for m = 2 output dimensions and n = 3 nonzero columns: "
                 "√((n−m)/(m(n−1))) = 1/2", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "070_wide_barrier.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [bidiagonal_steps(plt, outdir), givens_rotation(plt, outdir), jacobi_pair(plt, outdir),
            energy_decay(plt, outdir), wide_barrier(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
