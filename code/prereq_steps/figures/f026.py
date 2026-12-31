"""f026.py -- figures for prereq lesson 026 (determinants, eigenvalues and changes of basis).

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
BROWN = "#8a5f00"


def _arrow(ax, start, end, colour, style="-", width=2.2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _plane(ax, xlim, ylim, xlabel="x (first component)", ylabel="y (second component)"):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _image_of_square(ax, col1, col2, title, note, hatch):
    """Draw the parallelogram with edges col1 (image of e1) and col2 (image of e2)."""
    corners = [(0, 0), col1, (col1[0] + col2[0], col1[1] + col2[1]), col2]
    ax.fill([c[0] for c in corners], [c[1] for c in corners], color=BLUE, alpha=0.22, hatch=hatch,
            edgecolor=BLUE)
    _arrow(ax, (0, 0), col1, GREEN, width=3)
    _arrow(ax, (0, 0), col2, ORANGE, style="--", width=3)
    ax.plot([0], [0], "o", color="black", ms=6)
    ax.set_title(title, fontsize=11.5)
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=10.5,
            bbox=dict(facecolor="white", edgecolor="#999999", pad=3))


def area_and_orientation(plt, outdir: Path) -> Path:
    """The unit square and its images under three matrices: area 6, area 1 flipped, area 0."""
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 5.6))
    lim = ((-2.6, 4.2), (-1.2, 4.6))
    for ax in axes:
        _plane(ax, *lim)
    _image_of_square(axes[0], (1, 0), (0, 1), "identity: the unit square",
                     "first column (1, 0): solid\nsecond column (0, 1): dashed\ndet = 1·1 − 0·0 = 1\narea 1", "//")
    _image_of_square(axes[1], (2, 0), (1, 3), "A = [[2, 1], [0, 3]]",
                     "columns (2, 0) and (1, 3)\ndet = 2·3 − 1·0 = 6\narea 6 = base 2 × height 3\nsame turning direction", "//")
    axes[1].plot([1, 1], [0, 3], color="black", ls=":", lw=1.5)
    axes[1].text(1.08, 1.3, "height 3", fontsize=10)
    axes[1].text(0.7, -0.75, "base 2", fontsize=10)
    _image_of_square(axes[2], (-1, 0), (0, 1), "reflection [[−1, 0], [0, 1]]",
                     "columns (−1, 0) and (0, 1)\ndet = (−1)·1 − 0·0 = −1\narea 1, turning reversed", "\\\\")
    _image_of_square(axes[3], (1, 2), (2, 4), "singular [[1, 2], [2, 4]]",
                     "columns (1, 2) and (2, 4)\ndet = 1·4 − 2·2 = 0\narea 0: both on one line", "//")
    axes[3].plot([-1, 2.2], [-2, 4.4], color="#888888", lw=1, ls=":")
    fig.suptitle("The determinant is the signed area of the image of the unit square: "
                 "solid arrow = image of e₁ (first column), dashed arrow = image of e₂ (second column)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path = outdir / "026_area_and_orientation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def same_det_different_shape(plt, outdir: Path) -> Path:
    """Two matrices with determinant 0.25: one scales evenly, one squeezes a direction."""
    import numpy as np
    theta = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    cases = [(np.array([[0.5, 0.0], [0.0, 0.5]]), "0.5·I = [[0.5, 0], [0, 0.5]]\ndet = 0.25, every direction scaled by 0.5\nlargest scale / smallest scale = 1"),
             (np.array([[2.5, 0.0], [0.0, 0.1]]), "[[2.5, 0], [0, 0.1]]\ndet = 0.25, scales 2.5 and 0.1\nlargest scale / smallest scale = 25")]
    for ax, (M, title) in zip(axes, cases):
        _plane(ax, (-2.8, 2.8), (-2.8, 2.8))
        ax.plot(circle[0], circle[1], color="#777777", ls="--", lw=1.6, label="unit circle (inputs)")
        image = M @ circle
        ax.fill(image[0], image[1], color=BLUE, alpha=0.3, hatch="//", edgecolor=BLUE,
                label="its image (outputs), area 0.25·π")
        ax.plot(image[0], image[1], color=BLUE, lw=2)
        ax.set_title(title, fontsize=11.5)
        ax.legend(loc="upper right", fontsize=9.5)
    fig.suptitle("Same determinant, different sensitivity: the determinant multiplies the scales "
                 "together and hides their ratio", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path = outdir / "026_same_det_different_shape.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def eigen_directions(plt, outdir: Path) -> Path:
    """Inputs on a circle and their outputs under A = [[2,1],[1,2]]: two lines keep their direction."""
    fig, ax = plt.subplots(figsize=(8.8, 8.4))
    _plane(ax, (-3.6, 3.6), (-3.6, 3.6))
    for s, colour, ls, label in [(1, GREEN, "-", "eigen-line of λ = 3: multiples of (1, 1)"),
                                 (-1, PURPLE, "-.", "eigen-line of λ = 1: multiples of (1, −1)")]:
        ax.plot([-3.6, 3.6], [-3.6 * s, 3.6 * s], color=colour, ls=ls, lw=1.6, label=label, zorder=1)
    r = 1 / math.sqrt(2)
    inputs = [((r, r), True), ((r, -r), True), ((1, 0), False), ((0, 1), False),
              ((-0.5, 0.866), False), ((-0.966, -0.259), False)]
    first = {True: True, False: True}
    for (x, y), is_eigen in inputs:
        ox, oy = 2 * x + y, x + 2 * y
        _arrow(ax, (0, 0), (ox, oy), RED if not is_eigen else BLUE, width=2.6)
        _arrow(ax, (0, 0), (x, y), "black", style=":", width=2.0)
        first[is_eigen] = False
    ax.plot([], [], color="black", ls=":", lw=2, label="input v (dotted, length 1)")
    ax.plot([], [], color=BLUE, lw=2.6, label="output Av on the same line as v: v is an eigenvector")
    ax.plot([], [], color=RED, lw=2.6, label="output Av turned away from v: not an eigenvector")
    ax.text(2.2, 1.75, "A(1,1)/√2\n= 3·(1,1)/√2", color=BLUE, fontsize=10.5)
    ax.text(0.95, -0.62, "A(1,−1)/√2\n= 1·(1,−1)/√2", color=BLUE, fontsize=10.5)
    ax.text(2.05, 0.75, "A(1, 0) = (2, 1)", color=RED, fontsize=10.5)
    ax.text(0.15, 2.25, "A(0, 1) = (1, 2)", color=RED, fontsize=10.5)
    ax.legend(loc="lower left", fontsize=9.5, framealpha=0.95)
    ax.set_title("A = [[2, 1], [1, 2]]: most inputs are turned; inputs on two special lines are only scaled",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "026_eigen_directions.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def characteristic_polynomials(plt, outdir: Path) -> Path:
    """Three characteristic polynomials: two crossings, one touching, no real root."""
    import numpy as np
    lam = np.linspace(-1.5, 4.5, 400)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.axhline(0, color="black", lw=1)
    ax.plot(lam, (2 - lam) ** 2 - 1, color=BLUE, lw=2.6, label="A = [[2,1],[1,2]]:  (2 − λ)² − 1,  roots 1 and 3")
    ax.plot(lam, (1 - lam) ** 2, color=ORANGE, lw=2.6, ls="--", label="J = [[1,1],[0,1]]:  (1 − λ)²,  double root 1")
    ax.plot(lam, lam ** 2 + 1, color=RED, lw=2.6, ls=":", label="R = [[0,−1],[1,0]]:  λ² + 1,  no real root")
    ax.plot([1, 3], [0, 0], "o", color=BLUE, ms=11, zorder=5)
    ax.plot([1], [0], "s", color=ORANGE, ms=7, zorder=6)
    ax.annotate("λ = 3", xy=(3, 0), xytext=(3.45, -1.6), fontsize=11, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.annotate("λ = 1 (crossing for A,\ntouching for J)", xy=(1, 0), xytext=(1.15, -2.3), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("lowest point of λ² + 1 is 1:\nthe curve never reaches 0", xy=(0, 1), xytext=(-1.45, -1.7),
                fontsize=11, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_ylim(-2.5, 8)
    ax.set_xlim(-1.5, 4.5)
    ax.set_xlabel("λ (the candidate eigenvalue)")
    ax.set_ylabel("det(A − λI)  (value of the characteristic polynomial)")
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper center", fontsize=10.5)
    ax.set_title("Real eigenvalues are where the characteristic polynomial equals zero", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "026_characteristic_polynomials.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def eigenbasis_route(plt, outdir: Path) -> Path:
    """x = (4,2), Ax and A²x split into the two eigen-directions: one part triples, one stays."""
    fig, ax = plt.subplots(figsize=(12, 9.2))
    _plane(ax, (-2, 43), (-4, 31))
    ax.plot([-2, 31], [-2, 31], color=GREEN, lw=1.2, label="direction (1, 1), eigenvalue 3")
    ax.plot([-2, 4], [2, -4], color=PURPLE, lw=1.2, ls="-.", label="direction (1, −1), eigenvalue 1")
    points = [((4, 2), 3, "x = (4, 2)\n= 3·(1,1) + 1·(1,−1)"),
              ((10, 8), 9, "Ax = (10, 8)\n= 9·(1,1) + 1·(1,−1)"),
              ((28, 26), 27, "A²x = (28, 26)\n= 27·(1,1) + 1·(1,−1)")]
    markers = ["o", "s", "D"]
    for (pt, along, text), marker in zip(points, markers):
        _arrow(ax, (0, 0), (along, along), GREEN, style="--", width=1.6)
        _arrow(ax, (along, along), pt, PURPLE, width=2.6)
        ax.plot([pt[0]], [pt[1]], marker, color="black", ms=9, zorder=6)
        ax.text(pt[0] + 1.3, pt[1] - 0.2, text, fontsize=10.5, va="center")
    ax.plot([], [], color=GREEN, ls="--", lw=1.6, label="part along (1, 1): coordinates 3, 9, 27, i.e. 3·(1, 1), 9·(1, 1), 27·(1, 1) (×3 each step)")
    ax.plot([], [], color=PURPLE, lw=2.6, label="part along (1, −1): always 1·(1, −1) (×1 each step)")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("In the eigenvector basis each application of A = [[2,1],[1,2]] only rescales\n"
                 "the two coordinates: (3, 1) → (9, 1) → (27, 1)", fontsize=12)
    fig.tight_layout()
    path = outdir / "026_eigenbasis_route.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def shear_and_rotation(plt, outdir: Path) -> Path:
    """Powers of the shear J move (0,1) sideways by one each time; the quarter turn R has no fixed line."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    _plane(ax, (-1, 6.5), (-1.5, 3))
    for k in range(6):
        _arrow(ax, (0, 0), (k, 1), BLUE if k else "black", style="-" if k else ":", width=2)
        ax.text(k - 0.12, 1.18, f"k={k}", fontsize=10.5)
    _arrow(ax, (0, 0), (1, 0), GREEN, width=4)
    ax.text(0.2, -0.6, "(1, 0): the only eigen-direction,\nJ(1, 0) = (1, 0)", color=GREEN, fontsize=10.5)
    ax.text(1.6, 2.1, "Jᵏ(0, 1) = (k, 1): grows by one step each time,\nalthough both eigenvalues equal 1",
            fontsize=10.5, color=BLUE)
    ax.set_title("shear J = [[1, 1], [0, 1]]: one eigen-line, not diagonalizable", fontsize=12)

    ax = axes[1]
    _plane(ax, (-1.8, 1.8), (-1.8, 1.8))
    turns = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    styles = [":", "-", "--", "-."]
    colours = ["black", BLUE, ORANGE, RED]
    names = ["v = (1, 0)", "Rv = (0, 1)", "R²v = (−1, 0)", "R³v = (0, −1)"]
    offsets = [(0.55, 0.1), (0.08, 1.15), (-1.7, 0.1), (0.08, -1.25)]
    for pt, ls, colour, name, off in zip(turns, styles, colours, names, offsets):
        _arrow(ax, (0, 0), pt, colour, style=ls, width=2.6)
        ax.text(off[0], off[1], name, color=colour, fontsize=11)
    ax.text(-1.7, -1.7, "every nonzero v is turned by 90°:\nno real v stays on its own line", fontsize=10.5)
    ax.set_title("quarter turn R = [[0, −1], [1, 0]]: no real eigenvector (eigenvalues ±i)", fontsize=12)

    fig.suptitle("Two ways to lack a real eigenvector basis: too few eigen-directions (left), none at all (right)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path = outdir / "026_shear_and_rotation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [area_and_orientation(plt, outdir), same_det_different_shape(plt, outdir),
            eigen_directions(plt, outdir), characteristic_polynomials(plt, outdir),
            eigenbasis_route(plt, outdir), shear_and_rotation(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
