"""f028.py -- figures for prereq lesson 028 (symmetric matrices, quadratic forms and the SVD).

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


def _plane_axes(ax, lim, xlabel="first component", ylabel="second component"):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _circle(n=361):
    return [(math.cos(2 * math.pi * i / (n - 1)), math.sin(2 * math.pi * i / (n - 1))) for i in range(n)]


def quadratic_forms(plt, outdir: Path) -> Path:
    """Level curves of x^T S x for a positive definite, a positive semidefinite and an indefinite S."""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0))
    grid = np.linspace(-2.2, 2.2, 221)
    X1, X2 = np.meshgrid(grid, grid)
    cases = [
        ("S = [[2, 1], [1, 2]]\nq = 2x₁² + 2x₁x₂ + 2x₂²\npositive definite: q > 0 except at 0",
         2 * X1 ** 2 + 2 * X1 * X2 + 2 * X2 ** 2, [1, 3, 6, 10]),
        ("S = [[1, 1], [1, 1]]\nq = (x₁ + x₂)²\npositive semidefinite: q = 0 on a whole line",
         (X1 + X2) ** 2, [0.25, 1, 4, 9]),
        ("S = diag(1, −1)\nq = x₁² − x₂²\nindefinite: both signs occur",
         X1 ** 2 - X2 ** 2, [-3, -1, 1, 3]),
    ]
    for ax, (title, Z, levels) in zip(axes, cases):
        _plane_axes(ax, 2.2, "x₁", "x₂")
        neg = [lv for lv in levels if lv < 0]
        pos = [lv for lv in levels if lv > 0]
        if pos:
            cs = ax.contour(X1, X2, Z, levels=pos, colors=BLUE, linewidths=1.8, linestyles="solid")
            ax.clabel(cs, fmt=lambda v: f"q = {v:g}", fontsize=10)
        if neg:
            cs = ax.contour(X1, X2, Z, levels=neg, colors=RED, linewidths=1.8, linestyles="dashed")
            ax.clabel(cs, fmt=lambda v: f"q = {v:g}", fontsize=10)
        ax.set_title(title, fontsize=12)
    axes[0].plot([0], [0], "o", color="black", ms=8)
    axes[0].text(0.12, -0.3, "q = 0 only here", fontsize=10, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    axes[1].plot([-2.2, 2.2], [2.2, -2.2], color=RED, lw=3.0, linestyle="-.")
    axes[1].text(-2.1, -1.95, "dash-dot line: q = 0\non x₂ = −x₁, direction (1, −1)", color=RED, fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED))
    axes[2].plot([-2.2, 2.2], [-2.2, 2.2], color=GREY, lw=2.0, linestyle=":")
    axes[2].plot([-2.2, 2.2], [2.2, -2.2], color=GREY, lw=2.0, linestyle=":")
    axes[2].plot([], [], color=BLUE, lw=1.8, label="solid: q > 0")
    axes[2].plot([], [], color=RED, lw=1.8, linestyle="dashed", label="dashed: q < 0")
    axes[2].plot([], [], color=GREY, lw=2.0, linestyle=":", label="dotted: q = 0")
    axes[2].legend(loc="center", fontsize=10, framealpha=1.0)
    fig.suptitle("Level curves of the quadratic form q(x) = xᵀSx: closed ellipses, parallel lines, or hyperbolas", fontsize=13)
    fig.tight_layout()
    path = outdir / "028_quadratic_forms.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def symmetric_circle(plt, outdir: Path) -> Path:
    """S = [[2,1],[1,2]] sends the unit circle to an ellipse whose axes are the eigenvector lines."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.9), layout="constrained")
    s = 1 / math.sqrt(2)
    q1, q2 = (s, s), (-s, s)
    x = (1.0, 0.0)
    Sx = (2.0, 1.0)
    pts = _circle()

    ax = axes[0]
    _plane_axes(ax, 3.4)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=GREY, lw=1.6, label="unit circle (all inputs of length 1)")
    ax.plot([-3.4, 3.4], [-3.4, 3.4], color=BLUE, lw=0.8, linestyle=":")
    ax.plot([-3.4, 3.4], [3.4, -3.4], color=RED, lw=0.8, linestyle=":")
    _arrow(ax, (0, 0), q1, BLUE)
    _arrow(ax, (0, 0), q2, RED)
    _arrow(ax, (0, 0), x, GREEN, style="--")
    ax.text(0.85, 0.55, "q₁ = (1, 1)/√2", color=BLUE, fontsize=12, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.text(-2.45, 0.78, "q₂ = (−1, 1)/√2", color=RED, fontsize=12)
    ax.text(0.45, -0.32, "x = (1, 0)", color=GREEN, fontsize=12)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Before: three unit vectors.\nThe dotted lines are the two eigenvector directions", fontsize=12)

    ax = axes[1]
    _plane_axes(ax, 3.4)
    img = [(2 * p[0] + p[1], p[0] + 2 * p[1]) for p in pts]
    ax.plot([p[0] for p in img], [p[1] for p in img], color=GREY, lw=1.6, label="image of the unit circle: an ellipse")
    ax.plot([-3.4, 3.4], [-3.4, 3.4], color=BLUE, lw=0.8, linestyle=":")
    ax.plot([-3.4, 3.4], [3.4, -3.4], color=RED, lw=0.8, linestyle=":")
    _arrow(ax, (0, 0), (3 * q1[0], 3 * q1[1]), BLUE)
    _arrow(ax, (0, 0), q2, RED)
    _arrow(ax, (0, 0), Sx, GREEN, style="--")
    ax.text(-0.9, 2.75, "Sq₁ = 3q₁\n(same line, 3 times longer)", color=BLUE, fontsize=11,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.text(-3.3, 0.85, "Sq₂ = 1·q₂\n(unchanged)", color=RED, fontsize=11)
    ax.text(3.3, -0.45, "Sx = (2, 1)\n(turned: x is not\nan eigenvector)", color=GREEN, fontsize=11, ha="right",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("After applying S = [[2, 1], [1, 2]].\nThe ellipse's axes lie on the eigenvector lines; half-lengths 3 and 1", fontsize=12)

    path = outdir / "028_symmetric_circle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def svd_unit_circle(plt, outdir: Path) -> Path:
    """A = [[3,0],[4,5]] = U Sigma V^T acting on the unit circle in three stages."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.9))
    s = 1 / math.sqrt(2)
    v1, v2 = (s, s), (-s, s)
    t = 1 / math.sqrt(10)
    u1, u2 = (t, 3 * t), (-3 * t, t)
    s1, s2 = 3 * math.sqrt(5), math.sqrt(5)
    pts = _circle()
    x = (1.0, 0.0)                                   # a third vector to follow through the stages

    def vt(p):                                       # V^T p: coordinates of p along v1 and v2
        return (v1[0] * p[0] + v1[1] * p[1], v2[0] * p[0] + v2[1] * p[1])

    def sig(p):
        return (s1 * p[0], s2 * p[1])

    def um(p):                                       # U p = p[0] u1 + p[1] u2
        return (p[0] * u1[0] + p[1] * u2[0], p[0] * u1[1] + p[1] * u2[1])

    stages = [lambda p: p, vt, lambda p: sig(vt(p)), lambda p: um(sig(vt(p)))]
    titles = ["Start: the unit circle,\nwith the input directions v₁ and v₂",
              "After Vᵀ: a rotation by 45° clockwise.\nv₁, v₂ now lie on the coordinate axes",
              "After Σ: stretch axis 1 by σ₁ = 3√5 ≈ 6.71,\naxis 2 by σ₂ = √5 ≈ 2.24",
              "After U: a rotation by about 71.6° anticlockwise.\nThis is Ax: the axes are σ₁u₁ and σ₂u₂"]
    labels = [("v₁", "v₂", "x = (1, 0)"), ("Vᵀv₁ = (1, 0)", "Vᵀv₂ = (0, 1)", "Vᵀx"),
              ("σ₁(1, 0)", "σ₂(0, 1)", "ΣVᵀx"), ("Av₁ = σ₁u₁", "Av₂ = σ₂u₂", "Ax = (3, 4)")]
    lims = [1.9, 1.9, 7.4, 7.4]
    positions = [[(0.78, 0.8, "left"), (-0.72, 0.85, "right"), (1.05, -0.3, "left")],
                 [(0.95, 0.12, "right"), (0.08, 1.1, "left"), (0.78, -0.95, "left")],
                 [(6.6, 0.5, "right"), (0.3, 2.6, "left"), (4.9, -2.6, "center")],
                 [(2.5, 6.5, "left"), (-2.3, 1.1, "right"), (3.25, 4.2, "left")]]
    for ax, f, title, lab, lim, pos in zip(axes, stages, titles, labels, lims, positions):
        _plane_axes(ax, lim)
        img = [f(p) for p in pts]
        ax.plot([p[0] for p in img], [p[1] for p in img], color=GREY, lw=1.6)
        a, b, c = f(v1), f(v2), f(x)
        _arrow(ax, (0, 0), a, BLUE)
        _arrow(ax, (0, 0), b, RED, style="--")
        _arrow(ax, (0, 0), c, GREEN, style=":", width=2.0)
        for (px, py, align), text, colour in zip(pos, lab, [BLUE, RED, GREEN]):
            ax.text(px, py, text, color=colour, fontsize=12, ha=align,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        ax.set_title(title, fontsize=12)
    fig.suptitle("What the SVD of A = [[3, 0], [4, 5]] does to the unit circle: rotate (Vᵀ), stretch (Σ), rotate (U). "
                 "Solid blue: v₁'s path; dashed red: v₂'s; dotted green: x = (1, 0)", fontsize=13)
    fig.tight_layout()
    path = outdir / "028_svd_unit_circle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def pseudoinverse_choice(plt, outdir: Path) -> Path:
    """Parameter space for A = [[1,1],[1,1],[0,0]], y = (2,4,5): all minimizers, and the shortest one."""
    fig, ax = plt.subplots(figsize=(8.6, 8.0))
    _plane_axes(ax, 4.2, "θ₁", "θ₂")
    ax.plot([-1.2, 4.2], [4.2, -1.2], color=BLUE, lw=2.6, label="all least-squares minimizers: θ₁ + θ₂ = 3")
    ax.plot([-4.2, 4.2], [4.2, -4.2], color=RED, lw=1.6, linestyle="--", label="nullspace of A: multiples of (1, −1)")
    ax.plot([-4.2, 4.2], [-4.2, 4.2], color=GREEN, lw=1.2, linestyle=":", label="row space of A: multiples of (1, 1)")
    r = 3 / math.sqrt(2)
    pts = _circle()
    ax.plot([r * p[0] for p in pts], [r * p[1] for p in pts], color=GREY, lw=1.2, linestyle="-.",
            label="circle of radius 3/√2 ≈ 2.12 around the origin")
    _arrow(ax, (0, 0), (1.5, 1.5), GREEN)
    ax.plot([1.5], [1.5], "o", color=GREEN, ms=11, zorder=5)
    ax.text(1.62, 1.62, "θ* = A⁺y = (3/2, 3/2)\nshortest minimizer", color=GREEN, fontsize=12)
    for point, name in [((3, 0), "(3, 0)"), ((0.5, 2.5), "(1/2, 5/2)"), ((4, -1), "(4, −1)")]:
        ax.plot([point[0]], [point[1]], "s", color=BLUE, ms=8, zorder=5)
        ax.text(point[0] + 0.12, point[1] + 0.12, name, color=BLUE, fontsize=11)
    _arrow(ax, (1.5, 1.5), (3, 0), RED, style="--", width=1.6)
    ax.text(2.55, 0.55, "+ t(1, −1):\nsame output,\nlonger θ", color=RED, fontsize=10)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Every point of the solid line gives the same fitted output (3, 3, 0).\n"
                 "The pseudoinverse returns the one nearest the origin", fontsize=12)
    fig.tight_layout()
    path = outdir / "028_pseudoinverse_choice.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def low_rank_error(plt, outdir: Path) -> Path:
    """Rank-one approximation error against the direction of the column space; and tail sums of sigma^2."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0))

    ax = axes[0]
    degrees = [i / 4 for i in range(0, 721)]
    errors = []
    for d in degrees:
        phi = math.radians(d)
        c, s = math.cos(phi), math.sin(phi)
        # ||P A||_F^2 for A = [[3,0],[4,5]], P = q q^T: sum over columns of (q . column)^2
        captured = (3 * c + 4 * s) ** 2 + (5 * s) ** 2
        errors.append(50 - captured)
    ax.plot(degrees, errors, color=BLUE, lw=2.4, label="squared error of the best rank-1 B\nwhose column space is span{(cos φ, sin φ)}")
    ax.axhline(5, color=RED, lw=1.8, linestyle="--", label="σ₂² = 5: the bound no rank-1 matrix beats")
    ax.axhline(45, color=GREY, lw=1.2, linestyle=":", label="σ₁² = 45: the worst choice of direction")
    best = math.degrees(math.atan2(3, 1))
    ax.plot([best], [5], "o", color=GREEN, ms=11, zorder=5)
    ax.annotate("φ = 71.57° (direction of u₁):\nerror exactly 5", xy=(best, 5), xytext=(100, 6.8),
                fontsize=11, arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([best + 90], [45], "s", color=ORANGE, ms=9, zorder=5)
    ax.annotate("direction of u₂:\nerror 45", xy=(best + 90, 45), xytext=(105, 51), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 72)
    ax.set_xlabel("φ in degrees: the direction of B's column space")
    ax.set_ylabel("‖A − B‖_F², squared Frobenius error")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("A = [[3, 0], [4, 5]]: every rank-1 approximation has error ≥ σ₂²,\nand the truncated SVD reaches it", fontsize=12)

    ax = axes[1]
    sigmas = [5, 2, 1]
    squares = [x * x for x in sigmas]
    ks = [0, 1, 2, 3]
    tails = [sum(squares[k:]) for k in ks]
    bars = ax.bar(ks, tails, color=[RED, ORANGE, BLUE, GREY], edgecolor="black", width=0.6,
                  hatch=None)
    for bar, hatch in zip(bars, ["//", "\\\\", "..", ""]):
        bar.set_hatch(hatch)
    notes = ["25 + 4 + 1 = 30", "4 + 1 = 5", "1", "0 (empty sum)"]
    for k, tail, note in zip(ks, tails, notes):
        ax.text(k, tail + 0.7, f"{note}\nerror √{tail} ≈ {math.sqrt(tail):.2f}" if tail else f"{note}\nerror 0", ha="center", fontsize=11)
    ax.set_xticks(ks, [f"k = {k}" for k in ks])
    ax.set_ylim(0, 36)
    ax.set_xlabel("number of singular directions kept")
    ax.set_ylabel("squared Frobenius error = sum of the discarded σᵢ²")
    ax.grid(True, axis="y", color="#dddddd", lw=0.6)
    ax.set_title("Singular values 5, 2, 1: what is lost after keeping k directions.\nMost of the squared size sits in the first direction", fontsize=12)

    fig.tight_layout()
    path = outdir / "028_low_rank_error.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [quadratic_forms(plt, outdir), symmetric_circle(plt, outdir), svd_unit_circle(plt, outdir),
            pseudoinverse_choice(plt, outdir), low_rank_error(plt, outdir)]


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for made in make(target):
        print("wrote", made.relative_to(target.parent.parent))
