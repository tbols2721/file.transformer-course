"""f027.py -- figures for prereq lesson 027 (orthogonality, least squares and QR).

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


def _plane_axes(ax, lo, hi):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("first component")
    ax.set_ylabel("second component")


def projection_line(plt, outdir: Path) -> Path:
    """y = (3, 1) projected onto the line spanned by (1, 1), and the squared distance to every point of the line."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))

    ax = axes[0]
    _plane_axes(ax, -0.6, 4.6)
    ax.plot([-0.6, 4.6], [-0.6, 4.6], color=GREY, lw=1.6, label="the subspace S = span{(1, 1)}")
    _arrow(ax, (0, 0), (3, 1), BLUE)
    _arrow(ax, (0, 0), (2, 2), GREEN)
    _arrow(ax, (2, 2), (3, 1), RED, style="--")
    for z in [(1, 1), (3, 3)]:
        ax.plot([z[0], 3], [z[1], 1], color=ORANGE, lw=1.6, linestyle=":")
        ax.plot([z[0]], [z[1]], "s", color=ORANGE, ms=8)
    # the right-angle mark at p
    s = 0.22
    d1 = (1 / math.sqrt(2), 1 / math.sqrt(2))
    d2 = (1 / math.sqrt(2), -1 / math.sqrt(2))
    corner = [(2 + s * d1[0], 2 + s * d1[1]), (2 + s * d1[0] + s * d2[0], 2 + s * d1[1] + s * d2[1]),
              (2 + s * d2[0], 2 + s * d2[1])]
    ax.plot([c[0] for c in corner], [c[1] for c in corner], color="black", lw=1.2)
    ax.text(3.08, 0.78, "y = (3, 1)", color=BLUE, fontsize=12)
    ax.text(1.05, 2.3, "p = (2, 2)\nprojection", color=GREEN, fontsize=12, ha="center")
    ax.text(3.1, 1.5, "e = y − p = (1, −1)\nresidual, length √2", color=RED, fontsize=11)
    ax.text(0.2, 1.25, "z = (1, 1)", color="#8a5f00", fontsize=11)
    ax.text(3.15, 2.72, "z = (3, 3)", color="#8a5f00", fontsize=11)
    ax.text(1.55, 0.25, "dotted: distance 2 from\neach other candidate z", color="#8a5f00", fontsize=10)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("The residual meets the line at a right angle,\nand p is closer to y than any other point z of the line",
                 fontsize=12)

    ax = axes[1]
    ts = [i / 50 for i in range(-10, 211)]
    total = [(3 - t) ** 2 + (1 - t) ** 2 for t in ts]
    ax.plot(ts, total, color=BLUE, lw=2.4, label="‖y − z‖² for z = t·(1, 1)")
    ax.axhline(2, color=RED, lw=1.8, linestyle="--", label="‖e‖² = 2: the part no z can remove")
    ax.fill_between(ts, [2] * len(ts), total, color=ORANGE, alpha=0.25, label="‖p − z‖² = 2(t − 2)²: the avoidable part")
    ax.plot([2], [2], "o", color=GREEN, ms=11, zorder=5)
    ax.annotate("minimum at t = 2\n(z = p), value 2", xy=(2, 2), xytext=(2.0, 5.2), ha="center", fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    for t in [1, 3]:
        ax.plot([t], [4], "s", color=ORANGE, ms=8, zorder=5)
        ax.text(t + (0.12 if t == 1 else -0.12), 3.9, f"t = {t}: 2 + 2 = 4", ha="left" if t == 1 else "right",
                fontsize=10, color="#8a5f00")
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(0, 11)
    ax.set_xlabel("t, the multiple of (1, 1) chosen as the candidate z")
    ax.set_ylabel("squared distance from y to z")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(loc="upper center", fontsize=10)
    ax.set_title("Pythagoras splits the squared distance:\n‖y − z‖² = ‖e‖² + ‖p − z‖²", fontsize=12)

    fig.tight_layout()
    path = outdir / "027_projection_line.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def projection_matrix_shapes(plt, outdir: Path) -> Path:
    """Q^T Q is the small identity; Q Q^T is a larger matrix that is not the identity."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [2, 2, 3]})
    s2, s3 = "1/√3", "1/√2"
    q_text = [[s2, "−" + s3], [s2, "0"], [s2, s3]]
    q_val = [[0.577, -0.707], [0.577, 0.0], [0.577, 0.707]]
    qtq_text = [["1", "0"], ["0", "1"]]
    qtq_val = [[1, 0], [0, 1]]
    p_text = [["5/6", "1/3", "−1/6"], ["1/3", "1/3", "1/3"], ["−1/6", "1/3", "5/6"]]
    p_val = [[5 / 6, 1 / 3, -1 / 6], [1 / 3, 1 / 3, 1 / 3], [-1 / 6, 1 / 3, 5 / 6]]
    panels = [(q_val, q_text, "Q: 3 rows, 2 columns\n(orthonormal columns q₁, q₂)"),
              (qtq_val, qtq_text, "QᵀQ: 2-by-2\nthe identity I₂"),
              (p_val, p_text, "QQᵀ: 3-by-3, NOT the identity\nit is the projection matrix P")]
    for ax, (vals, texts, title) in zip(axes, panels):
        rows, cols = len(vals), len(vals[0])
        ax.imshow(vals, cmap="PuOr", vmin=-1, vmax=1)
        for i in range(rows):
            for j in range(cols):
                ax.text(j, i, texts[i][j], ha="center", va="center", fontsize=15,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        ax.set_xticks(range(cols), [f"col {j + 1}" for j in range(cols)])
        ax.set_yticks(range(rows), [f"row {i + 1}" for i in range(rows)])
        ax.set_xticks([x - 0.5 for x in range(1, cols)], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, rows)], minor=True)
        ax.grid(which="minor", color="black", lw=1.2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title, fontsize=12)
    fig.suptitle("Same Q, two products, two shapes: the entries are written in every cell (colour repeats the number)",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "027_projection_matrix_shapes.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def line_fit_two_views(plt, outdir: Path) -> Path:
    """The three-observation fit seen as a line through data and as a projection onto a plane in R^3."""
    fig = plt.figure(figsize=(15, 6.6))

    ax = fig.add_subplot(1, 2, 1)
    xs = [0, 1, 2]
    ys = [1, 2, 2]
    alpha, beta = 7 / 6, 1 / 2
    fitted = [alpha + beta * x for x in xs]
    ax.plot([-0.4, 2.4], [alpha + beta * -0.4, alpha + beta * 2.4], color=GREEN, lw=2.4,
            label="fitted line ŷ = 7/6 + (1/2)x")
    ax.plot(xs, ys, "o", color=BLUE, ms=11, label="observed targets y", zorder=5)
    ax.plot(xs, fitted, "D", color=GREEN, ms=8, label="fitted values ŷ", zorder=5)
    labels = ["−1/6", "+1/3", "−1/6"]
    for x, y, f, lab in zip(xs, ys, fitted, labels):
        ax.plot([x, x], [f, y], color=RED, lw=2.4, linestyle="--")
        if x == 1:
            ax.text(x - 0.06, (y + f) / 2, f"residual {lab}", color=RED, fontsize=11, va="center", ha="right")
        else:
            ax.text(x + 0.06, (y + f) / 2, f"residual {lab}", color=RED, fontsize=11, va="center")
    ax.plot([], [], color=RED, lw=2.4, linestyle="--", label="residual y − ŷ (vertical gap)")
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylim(0.5, 2.7)
    ax.set_xlabel("input x")
    ax.set_ylabel("target y")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_title("Data view: three points, one line.\nThe residuals are vertical gaps; they sum to zero", fontsize=12)

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    # the plane col(A) = { s(1,1,1) + t(-1,0,1) }, drawn as a grid of lines so that it does not hide the arrows
    for k in range(9):
        s_val = 0.0 + 2.4 * k / 8
        ax.plot([s_val + 1.0, s_val - 1.0], [s_val, s_val], [s_val - 1.0, s_val + 1.0], color=ORANGE, lw=1.0, alpha=0.8)
        t_val = -1.0 + 2.0 * k / 8
        ax.plot([0.0 - t_val, 2.4 - t_val], [0.0, 2.4], [0.0 + t_val, 2.4 + t_val], color=ORANGE, lw=1.0, alpha=0.8)
    ax.plot([], [], [], color=ORANGE, lw=1.0, label="grid: the plane col(A), all vectors Aθ")
    y = (1, 2, 2)
    p = (7 / 6, 5 / 3, 13 / 6)
    ax.plot([0, 1], [0, 1], [0, 1], color=GREY, lw=2.4, label="column 1 = (1, 1, 1)")
    ax.plot([0, 0], [0, 1], [0, 2], color=GREY, lw=2.4, linestyle="-.", label="column 2 = (0, 1, 2)")
    ax.plot([0, p[0]], [0, p[1]], [0, p[2]], color=GREEN, lw=2.6, linestyle="--",
            label="p = Aθ = (7/6, 5/3, 13/6), in the plane")
    ax.plot([0, y[0]], [0, y[1]], [0, y[2]], color=BLUE, lw=2.6, label="y = (1, 2, 2), off the plane")
    ax.plot([p[0], y[0]], [p[1], y[1]], [p[2], y[2]], color=RED, lw=3.6, linestyle=":",
            label="r = y − p = (−1/6, 1/3, −1/6), perpendicular to the plane")
    ax.scatter([y[0]], [y[1]], [y[2]], color=BLUE, s=80, marker="o")
    ax.scatter([p[0]], [p[1]], [p[2]], color=GREEN, s=80, marker="D")
    ax.text(y[0] - 0.1, y[1] + 0.12, y[2] + 0.1, "y", color=BLUE, fontsize=14)
    ax.text(p[0] + 0.12, p[1] - 0.2, p[2] + 0.0, "p", color=GREEN, fontsize=14)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 2.6)
    ax.set_zlim(-0.4, 2.8)
    ax.set_xlabel("component 1 (row x = 0)")
    ax.set_ylabel("component 2 (row x = 1)")
    ax.set_zlabel("component 3 (row x = 2)")
    ax.view_init(elev=24, azim=28)
    ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(-0.12, 1.0))
    ax.set_title("Column view: the same numbers as one vector in ℝ³.\np is the point of the plane col(A) nearest to y",
                 fontsize=12)

    fig.tight_layout()
    path = outdir / "027_line_fit_two_views.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def gram_schmidt_steps(plt, outdir: Path) -> Path:
    """Gram-Schmidt on a1 = (3, 1), a2 = (1, 2) in three panels."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.9))
    a1, a2 = (3.0, 1.0), (1.0, 2.0)
    n1 = math.sqrt(10)
    q1 = (a1[0] / n1, a1[1] / n1)
    c = q1[0] * a2[0] + q1[1] * a2[1]
    proj = (c * q1[0], c * q1[1])
    u2 = (a2[0] - proj[0], a2[1] - proj[1])
    n2 = math.sqrt(u2[0] ** 2 + u2[1] ** 2)
    q2 = (u2[0] / n2, u2[1] / n2)

    ax = axes[0]
    _plane_axes(ax, -1.2, 3.6)
    _arrow(ax, (0, 0), a1, BLUE)
    _arrow(ax, (0, 0), a2, ORANGE)
    ax.text(2.25, 0.45, "a₁ = (3, 1)", color=BLUE, fontsize=12)
    ax.text(0.2, 2.15, "a₂ = (1, 2)", color="#8a5f00", fontsize=12)
    ax.text(-1.05, -0.9, "a₁ · a₂ = 5, not zero:\nthe columns are independent\nbut not orthogonal", fontsize=10)
    ax.set_title("Step 0: the given columns", fontsize=12)

    ax = axes[1]
    _plane_axes(ax, -1.2, 3.6)
    ax.plot([-1.2 * 3, 3.6], [-1.2, 1.2], color=GREY, lw=1.0, linestyle=":")
    _arrow(ax, (0, 0), a1, BLUE, width=1.6)
    _arrow(ax, (0, 0), a2, ORANGE)
    _arrow(ax, (0, 0), proj, GREEN, style="--")
    _arrow(ax, proj, a2, RED, style="-.")
    _arrow(ax, (0, 0), u2, RED)
    ax.text(1.25, 0.05, "(q₁·a₂)q₁ = (3/2, 1/2)\nthe part of a₂ along a₁", color=GREEN, fontsize=10)
    ax.text(-1.15, 1.75, "u₂ = a₂ − (q₁·a₂)q₁\n= (−1/2, 3/2)", color=RED, fontsize=11)
    ax.text(1.35, 1.5, "same arrow,\nmoved", color=RED, fontsize=10)
    ax.set_title("Step 1: subtract from a₂ its projection onto q₁.\nWhat is left, u₂, is perpendicular to a₁", fontsize=12)

    ax = axes[2]
    _plane_axes(ax, -1.6, 1.6)
    circle_t = [2 * math.pi * i / 200 for i in range(201)]
    ax.plot([math.cos(t) for t in circle_t], [math.sin(t) for t in circle_t], color=GREY, lw=1.0, linestyle=":",
            label="unit circle (length one)")
    _arrow(ax, (0, 0), q1, BLUE)
    _arrow(ax, (0, 0), q2, RED)
    ax.text(0.45, -0.22, "q₁ = (3, 1)/√10", color=BLUE, fontsize=12)
    ax.text(-1.5, 1.08, "q₂ = (−1, 3)/√10", color=RED, fontsize=12)
    s = 0.14
    corner = [(s * q1[0], s * q1[1]), (s * q1[0] + s * q2[0], s * q1[1] + s * q2[1]), (s * q2[0], s * q2[1])]
    ax.plot([p[0] for p in corner], [p[1] for p in corner], color="black", lw=1.2)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Step 2: divide each by its length.\nq₁ and q₂ are orthonormal and span the same plane", fontsize=12)

    fig.tight_layout()
    path = outdir / "027_gram_schmidt_steps.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def orthogonality_loss(plt, outdir: Path) -> Path:
    """Loss of orthogonality of three QR methods on a matrix with nearly parallel columns."""
    import numpy as np

    def cgs(A):
        Q = np.zeros_like(A)
        for j in range(A.shape[1]):
            u = A[:, j].copy()
            for i in range(j):
                u = u - (Q[:, i] @ A[:, j]) * Q[:, i]
            Q[:, j] = u / np.linalg.norm(u)
        return Q

    def mgs(A):
        Q = np.zeros_like(A)
        for j in range(A.shape[1]):
            u = A[:, j].copy()
            for i in range(j):
                u = u - (Q[:, i] @ u) * Q[:, i]
            Q[:, j] = u / np.linalg.norm(u)
        return Q

    def worst(Q):
        G = Q.T @ Q
        return max(float(np.max(np.abs(G - np.diag(np.diag(G))))), 1e-17)

    eps_values = [10.0 ** (-k) for k in range(1, 9)]
    rows = {"classical Gram–Schmidt": [], "modified Gram–Schmidt": [], "Householder (np.linalg.qr)": []}
    for eps in eps_values:
        A = np.array([[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]])
        rows["classical Gram–Schmidt"].append(worst(cgs(A)))
        rows["modified Gram–Schmidt"].append(worst(mgs(A)))
        rows["Householder (np.linalg.qr)"].append(worst(np.linalg.qr(A)[0]))

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    styles = {"classical Gram–Schmidt": (RED, "o", "-"), "modified Gram–Schmidt": (BLUE, "s", "--"),
              "Householder (np.linalg.qr)": (GREEN, "^", ":")}
    for name, values in rows.items():
        colour, marker, line = styles[name]
        ax.loglog(eps_values, values, marker=marker, linestyle=line, color=colour, lw=2.2, ms=9, label=name)
    ax.axhline(1.1e-16, color=GREY, lw=1.0)
    ax.text(6e-2, 2.2e-16, "grey line: rounding unit of a float, about 1.1e−16", fontsize=10, color=GREY)
    ax.invert_xaxis()
    ax.set_ylim(1e-17, 10)
    ax.set_xlabel("ε: how far the three columns are from parallel (smaller = closer to parallel)")
    ax.set_ylabel("largest |qᵢ · qⱼ| for i ≠ j   (0 = exactly orthogonal)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="center left", fontsize=11)
    ax.set_title("The same exact formula, three algorithms, three accuracies.\n"
                 "Classical Gram–Schmidt loses orthogonality as the columns get closer to parallel", fontsize=12)
    fig.tight_layout()
    path = outdir / "027_orthogonality_loss.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [projection_line(plt, outdir), projection_matrix_shapes(plt, outdir), line_fit_two_views(plt, outdir),
            gram_schmidt_steps(plt, outdir), orthogonality_loss(plt, outdir)]


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for made in make(target):
        print("wrote", made.relative_to(target.parent.parent))
