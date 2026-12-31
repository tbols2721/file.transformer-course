"""f069.py -- figures for prereq lesson 069 (singular-value perturbations and uncertainty-aware rank).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"


def _arrow(ax, start, end, colour, style="-", width=2.2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def circle_to_ellipse(plt, outdir: Path) -> Path:
    """The unit circle and its image under A = [[3, 0], [4, 5]]: the semi-axes are the singular values."""
    import numpy as np
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    U, s, Vt = np.linalg.svd(A)
    theta = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    image = A @ circle

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.0))
    ax = axes[0]
    ax.plot(circle[0], circle[1], color=GREY, lw=2)
    v1, v2 = Vt[0] * np.sign(Vt[0, 0]), Vt[1] * np.sign(Vt[1, 1])
    _arrow(ax, (0, 0), tuple(v1), BLUE)
    _arrow(ax, (0, 0), tuple(v2), ORANGE, style="--")
    ax.text(v1[0] + 0.08, v1[1] + 0.05, "v₁ = (1, 1)/√2\n(45°)", color=BLUE, fontsize=12)
    ax.text(v2[0] - 0.95, v2[1] + 0.08, "v₂ = (−1, 1)/√2\n(135°)", color="#8a5f00", fontsize=12)
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 1.7)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("x₁ (first input component)")
    ax.set_ylabel("x₂ (second input component)")
    ax.set_title("Inputs: every unit vector x (length 1)", fontsize=13)

    ax = axes[1]
    ax.plot(image[0], image[1], color=GREY, lw=2)
    y1, y2 = A @ v1, A @ v2
    _arrow(ax, (0, 0), tuple(y1), BLUE)
    _arrow(ax, (0, 0), tuple(y2), ORANGE, style="--")
    ax.text(y1[0] - 5.4, y1[1] - 0.4, f"A v₁, length σ₁ = 3√5 ≈ {s[0]:.3f}\n(the longest output)",
            color=BLUE, fontsize=12)
    ax.text(-7.2, -2.6, f"A v₂, length σ₂ = √5 ≈ {s[1]:.3f}\n(the shortest output)",
            color="#8a5f00", fontsize=12)
    ax.set_xlim(-7.5, 7.5)
    ax.set_ylim(-7.5, 7.5)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("y₁ (first output component)")
    ax.set_ylabel("y₂ (second output component)")
    ax.set_title("Outputs: the points A x, an ellipse", fontsize=13)

    fig.suptitle("A = [[3, 0], [4, 5]] sends the unit circle to an ellipse; "
                 "its longest and shortest radii are the singular values", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = outdir / "069_circle_to_ellipse.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def minmax_planes(plt, outdir: Path) -> Path:
    """For 5000 random planes: the largest and the smallest stretch of diag(5, 2, 0) inside the plane."""
    import numpy as np
    A = np.diag([5.0, 2.0, 0.0])
    rng = np.random.default_rng(0)
    maxes, mins = [], []
    for _ in range(5000):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 2)))
        s = np.linalg.svd(A @ Q, compute_uv=False)
        maxes.append(s[0])
        mins.append(s[-1])

    fig, ax = plt.subplots(figsize=(11, 6))
    bins = np.linspace(0, 5, 51)
    ax.hist(mins, bins=bins, color=ORANGE, alpha=0.85, edgecolor="black", lw=0.4, hatch="//",
            label="smallest stretch inside the plane (min over unit x in the plane)")
    ax.hist(maxes, bins=bins, color=BLUE, alpha=0.75, edgecolor="black", lw=0.4,
            label="largest stretch inside the plane (max over unit x in the plane)")
    ax.axvline(2.0, color=RED, lw=2.5, ls="--")
    ax.text(2.06, ax.get_ylim()[1] * 0.80, "σ₂ = 2\nevery 'max' is at or right of this line;\n"
            "every 'min' is at or left of it", color=RED, fontsize=12)
    ax.set_xlabel("stretch ‖Ax‖ for a unit vector x")
    ax.set_ylabel("number of planes (out of 5000)")
    ax.set_title("A = diag(5, 2, 0), 5000 random 2-dimensional subspaces of ℝ³:\n"
                 "σ₂ is the smallest possible 'max' and the largest possible 'min'", fontsize=13)
    ax.legend(loc="upper right", fontsize=10.5)
    fig.tight_layout()
    path = outdir / "069_minmax_planes.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def weyl_scatter(plt, outdir: Path) -> Path:
    """Largest singular-value shift against the operator norm of the perturbation, 20000 random cases."""
    import numpy as np
    rng = np.random.default_rng(69)
    bounds, shifts = [], []
    for _ in range(20000):
        m = int(rng.integers(2, 7))
        n = int(rng.integers(2, 7))
        A = rng.normal(size=(m, n))
        E = rng.normal(size=(m, n)) * 10.0 ** rng.uniform(-6, 0)
        sA = np.linalg.svd(A, compute_uv=False)
        sB = np.linalg.svd(A + E, compute_uv=False)
        bounds.append(np.linalg.norm(E, 2))
        shifts.append(np.max(np.abs(sB - sA)))
    bounds, shifts = np.array(bounds), np.array(shifts)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    ax = axes[0]
    ax.loglog(bounds, shifts, ".", color=BLUE, ms=2.5, alpha=0.5, label="one random case (A, E)")
    line = np.array([bounds.min() * 0.5, bounds.max() * 2])
    ax.loglog(line, line, color=RED, lw=2.5, ls="--", label="shift = ‖E‖₂ (Weyl's bound)")
    ax.fill_between(line, line, line[-1] * 10, color=RED, alpha=0.08)
    ax.text(3e-6, 0.4, "forbidden region:\nshift larger than ‖E‖₂", color=RED, fontsize=12)
    ax.set_ylim(line[0] * 0.02, line[-1] * 2)
    ax.set_xlabel("‖E‖₂, operator norm of the perturbation (log scale)")
    ax.set_ylabel("largest shift max over k of |σ_k(A+E) − σ_k(A)| (log scale)")
    ax.set_title("Every one of 20000 points lies on or below the line", fontsize=13)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=11)

    ax = axes[1]
    ratio = shifts / bounds
    ax.hist(ratio, bins=np.linspace(0, 1.05, 43), color=BLUE, edgecolor="black", lw=0.4)
    ax.axvline(1.0, color=RED, lw=2.5, ls="--")
    ax.text(0.80, ax.get_ylim()[1] * 0.90, "bound:\nratio = 1", color=RED, fontsize=12, ha="center")
    ax.annotate(f"largest observed\nratio = {ratio.max():.6f}", xy=(ratio.max(), 20), xytext=(0.62, ax.get_ylim()[1] * 0.45),
                arrowprops=dict(arrowstyle="->", color="black"), fontsize=12)
    ax.set_xlabel("largest shift divided by ‖E‖₂")
    ax.set_ylabel("number of cases (out of 20000)")
    ax.set_title("The ratio shift / ‖E‖₂ never passes 1", fontsize=13)
    fig.suptitle("Weyl's inequality for singular values, tested on random matrices of 2 to 6 rows and columns",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "069_weyl_scatter.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def spectrum_threshold(plt, outdir: Path) -> Path:
    """Singular values of a rounded width-3 product plus noise, with four thresholds drawn."""
    import numpy as np
    rng = np.random.default_rng(5)
    A_true = rng.normal(size=(8, 3)) @ rng.normal(size=(3, 6))
    noise = 1e-6 * rng.normal(size=(8, 6))
    B = A_true + noise
    s = np.linalg.svd(B, compute_uv=False)
    tol = s.max() * 8 * np.finfo(float).eps

    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    idx = np.arange(1, 7)
    ax.semilogy(idx, s, "o-", color=BLUE, ms=11, lw=1.5, label="singular values of the observed matrix B")
    for i, v in zip(idx, s):
        ax.text(i + 0.1, v * 1.6, f"{v:.2e}", fontsize=10.5, color=BLUE)
    styles = [(1e-3, RED, "--", "δ = 1e-3: count above = 3"),
              (1e-7, GREEN, "-.", "δ = 1e-7: count above = 6"),
              (5.0, PURPLE, ":", "δ = 5: count above = 1"),
              (tol, GREY, (0, (5, 1, 1, 1)), f"NumPy default tol = {tol:.1e}: count above = 6")]
    for value, colour, ls, label in styles:
        ax.axhline(value, color=colour, lw=2.2, ls=ls, label=label)
    ax.axhspan(4.335e-07 * 0.6, 2.551e-06 * 1.6, color=ORANGE, alpha=0.15)
    ax.text(1.1, 3.0e-6, "generated noise: ‖noise‖₂ ≈ 3.9e-6\nsmall scales also include arithmetic rounding",
            fontsize=11, color="#8a5f00", va="bottom")
    ax.set_xticks(idx)
    ax.set_xlim(0.6, 7.2)
    ax.set_ylim(1e-16, 1e3)
    ax.set_xlabel("index k of the singular value (1 = largest)")
    ax.set_ylabel("singular value σ_k(B) (log scale)")
    ax.set_title("A rounded width-3 product plus noise (entry standard deviation 1e-6):\n"
                 "the numerical rank counts points above the chosen threshold", fontsize=13)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.27), fontsize=10.5)
    fig.tight_layout()
    path = outdir / "069_spectrum_threshold.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def intervals(plt, outdir: Path) -> Path:
    """Uncertainty intervals for the three singular values of diag(5, 1/5, 1/1000) with budget 1/100."""
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.2))
    delta = 0.01
    rows = [(5.0, "σ₁(B) = 5", (4.97, 5.03)), (0.2, "σ₂(B) = 0.2", (0.17, 0.23)),
            (0.001, "σ₃(B) = 0.001", (-0.006, 0.024))]
    for ax, (value, name, (lo_x, hi_x)) in zip(axes, rows):
        low, high = max(0.0, value - delta), value + delta
        certified = value > delta
        colour = GREEN if certified else RED
        ax.plot([low, high], [0, 0], color=colour, lw=9, solid_capstyle="butt", alpha=0.7)
        ax.plot([value], [0], "o", color="black", ms=10, zorder=5)
        ax.plot([low, high], [0, 0], "|", color="black", ms=26, mew=2.5)
        if value > 0.01:
            ax.text(value, 0.42, f"observed {name}", ha="center", fontsize=11.5)
        else:
            ax.annotate(f"observed {name}", xy=(value, 0.08), xytext=(0.004, 0.55), fontsize=11.5,
                        arrowprops=dict(arrowstyle="->", color="black"))
        ax.text(low, -0.62, f"{low:g}", ha="center", fontsize=11.5)
        ax.text(high, -0.62, f"{high:g}", ha="center", fontsize=11.5)
        if lo_x < 0:
            ax.axvline(0, color="black", lw=1.5, ls="--")
            ax.text(0.013, -0.3, "zero is inside the interval:\nthis scale could be 0", color=RED, fontsize=11.5,
                    ha="left")
            ax.axvspan(lo_x, 0, color="#bbbbbb", alpha=0.5, hatch="xx")
            ax.text(-0.003, -0.62, "impossible\n(negative)", ha="center", fontsize=10, color=GREY)
        verdict = "lower end > 0: certified nonzero" if certified else "lower end = 0: NOT certified nonzero"
        ax.set_title(f"{name}:  true value lies in [{low:g}, {high:g}];  {verdict}", fontsize=12, color=colour)
        ax.set_xlim(lo_x, hi_x)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.set_xlabel("possible true singular value")
    fig.suptitle("Budget δ = 0.01 around B = diag(5, 0.2, 0.001): each interval is [max(0, σ − δ), σ + δ]. "
                 "Each panel has its own scale.", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "069_intervals.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def qr_diagonals(plt, outdir: Path) -> Path:
    """For B_t = [[t, 1], [0, t]]: unpivoted and pivoted second QR diagonal against sigma_2, as t shrinks."""
    import numpy as np
    t = 10.0 ** np.linspace(-6, 0, 61)
    sigma1 = (np.sqrt(1 + 4 * t * t) + 1) / 2
    sigma2 = t * t / sigma1
    unpivoted = t
    pivoted = t * t / np.sqrt(1 + t * t)

    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.loglog(t, unpivoted, color=RED, lw=2.5, ls="--", label="unpivoted QR: second diagonal size = t")
    ax.loglog(t, sigma2, color=BLUE, lw=5, alpha=0.45, label="σ₂(B_t), the true distance to rank 1")
    ax.loglog(t[::6], pivoted[::6], "s", color=GREEN, ms=8, mfc="none", mew=2,
              label="column-pivoted QR: second diagonal size = t²/√(1+t²)")
    ax.axhline(1e-4, color=GREY, lw=1.8, ls=":")
    ax.text(1.3e-6, 1.6e-4, "a budget δ = 1e-4", color=GREY, fontsize=11.5)
    ax.plot([1e-3], [1e-3], "o", color=RED, ms=11)
    ax.plot([1e-3], [1e-6], "o", color=BLUE, ms=11)
    ax.annotate("t = 1e-3: unpivoted diagonal 1e-3\n(above δ: 'looks like rank 2')", xy=(1e-3, 1e-3),
                xytext=(1.5e-6, 2e-2), arrowprops=dict(arrowstyle="->", color=RED), fontsize=11.5, color=RED)
    ax.annotate("t = 1e-3: σ₂ ≈ 1e-6\n(below δ: a rank-1 matrix\nis within budget)", xy=(1e-3, 1e-6),
                xytext=(1.3e-6, 1.5e-8), arrowprops=dict(arrowstyle="->", color=BLUE), fontsize=11.5, color=BLUE)
    ax.set_xlabel("t (log scale)")
    ax.set_ylabel("size (log scale)")
    ax.set_title("B_t = [[t, 1], [0, t]]: the unpivoted-to-σ₂ ratio is σ₁/t (about 1/t for small t);\n"
                 "after a column pivot the second diagonal tracks σ₂ in this family", fontsize=13)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    path = outdir / "069_qr_diagonals.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [circle_to_ellipse(plt, outdir), minmax_planes(plt, outdir), weyl_scatter(plt, outdir),
            spectrum_threshold(plt, outdir), intervals(plt, outdir), qr_diagonals(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
