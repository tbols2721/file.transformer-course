"""f047.py -- figures for prereq lesson 047 (Hessians, extrema and the spectral theorem).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def _eigen(S):
    """Eigenvalues (largest first) and unit eigenvectors of a symmetric 2 x 2 matrix, as plain lists."""
    import numpy as np

    values, vectors = np.linalg.eigh(np.array(S, dtype=float))
    order = [1, 0]
    out = []
    for i in order:
        v = vectors[:, i]
        if v[0] < 0 or (abs(v[0]) < 1e-12 and v[1] < 0):
            v = -v
        out.append((float(values[i]), (float(v[0]), float(v[1]))))
    return out


def _arrows(ax, S, length=1.0, labels=True, fontsize=10):
    """Draw the two eigen-directions of S from the origin: solid for the larger eigenvalue, dashed for the smaller."""
    styles = [("-", RED), ("--", BLUE)]
    for (value, v), (style, colour) in zip(_eigen(S), styles):
        ax.annotate("", xy=(length * v[0], length * v[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.4, linestyle=style,
                                    mutation_scale=16), zorder=5)
        if labels:
            shown = round(value, 6) + 0.0
            ax.text(1.14 * length * v[0], 1.14 * length * v[1], f"λ = {shown:g}", color=colour, fontsize=fontsize,
                    fontweight="bold", ha="center", va="center", zorder=6,
                    bbox=dict(facecolor="white", edgecolor=colour, pad=1.5, linewidth=0.8))
    ax.plot([0], [0], "o", color="black", markersize=6, zorder=7)


def _rectangle_quotient(plt, path: Path) -> Path:
    """The four-value quotient: corner signs, the two routes of differences, and shrinking rectangles."""
    from fractions import Fraction

    def g(x, y):
        return x**2 * y**3

    def quotient(h, k):
        a, b = Fraction(1), Fraction(2)
        return (g(a + h, b + k) - g(a + h, b) - g(a, b + k) + g(a, b)) / (h * k)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    ax = axes[0]
    a, b, h, k = 1.0, 2.0, 0.5, 1.0
    ax.add_patch(plt.Rectangle((a, b), h, k, facecolor="#f2f2f2", edgecolor="black", linewidth=1.5))
    corners = [((a, b), "+", "g(1, 2) = 8", (-0.05, -0.12), "right"),
               ((a + h, b), "−", "g(3/2, 2) = 18", (0.05, -0.12), "left"),
               ((a, b + k), "−", "g(1, 3) = 27", (-0.05, 0.12), "right"),
               ((a + h, b + k), "+", "g(3/2, 3) = 243/4", (0.05, 0.12), "left")]
    for (x, y), sign, label, (dx, dy), ha in corners:
        ax.plot([x], [y], "o", color="black", markersize=9, zorder=4)
        ax.text(x + dx, y + dy, f"{sign}  {label}", fontsize=12, ha=ha, va="center", fontweight="bold")
    # route one: difference along x first (top edge minus bottom edge), solid
    for yy in (b + 0.06, b + k - 0.06):
        ax.annotate("", xy=(a + h - 0.03, yy), xytext=(a + 0.03, yy),
                    arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=2.2))
    ax.text(a + h / 2, b + k - 0.14, "route one: x first", color=RED, fontsize=10.5, ha="center", fontweight="bold")
    # route two: difference along y first (right edge minus left edge), dashed
    for xx in (a + 0.04, a + h - 0.04):
        ax.annotate("", xy=(xx, b + k - 0.2), xytext=(xx, b + 0.14),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=2.2, linestyle="--"))
    ax.text(a + h / 2, b + 0.27, "route two:\ny first", color=BLUE, fontsize=10.5, ha="center", fontweight="bold")
    xi, eta = 1.25, math.sqrt(19 / 3)
    ax.plot([xi], [eta], "s", color=GREEN, markersize=10, zorder=5)
    ax.annotate("(ξ, η) = (1.25, 2.517):\na mixed partial here\nequals Q = 47.5", xy=(xi, eta), xytext=(1.62, 2.5),
                fontsize=10.5, ha="left", va="center", arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0.5, 2.3)
    ax.set_ylim(1.6, 3.4)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("Numerator of Q: corner values with signs +, −, −, +\n(g = x²y³, base point (1, 2), h = 1/2, k = 1)",
                 fontsize=11.5)

    ax = axes[1]
    sizes = [(Fraction(1, 2), Fraction(1)), (Fraction(1, 4), Fraction(1, 2)), (Fraction(1, 8), Fraction(1, 4)),
             (Fraction(1, 16), Fraction(1, 8))]
    hatches = ["", "//", "..", "xx"]
    for row, ((hh, kk), hatch) in enumerate(zip(sizes, hatches)):
        ax.add_patch(plt.Rectangle((1, 2), float(hh), float(kk), facecolor="none", edgecolor="black",
                                   linewidth=1.3, hatch=hatch))
        label_y = 3.0 - 0.22 * row
        ax.annotate(f"h = {hh}, k = {kk}:  Q = {float(quotient(hh, kk)):.3f}", xy=(1 + float(hh), 2 + float(kk)),
                    xytext=(1.62, label_y), fontsize=11, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.9))
    ax.plot([1], [2], "o", color="black", markersize=9, zorder=4)
    ax.text(0.98, 1.95, "base point (1, 2)\nlimit of Q = g_xy(1, 2) = 24", fontsize=11, ha="left", va="top")
    ax.set_xlim(0.9, 2.55)
    ax.set_ylim(1.75, 3.15)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("Shrinking the rectangle: Q moves toward 24", fontsize=11.5)
    fig.suptitle("The four-value quotient is one number read in two orders", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sphere_max(plt, path: Path, S=((6, 2), (2, 6))) -> Path:
    """The quadratic form on the unit circle: radial segments, and the value against the angle."""
    import numpy as np

    S = np.array(S, dtype=float)
    theta = np.linspace(0, 2 * np.pi, 721)
    x = np.stack([np.cos(theta), np.sin(theta)])
    q = np.einsum("ik,ij,jk->k", x, S, x)
    bound = float(np.abs(S).sum())
    top = float(q.max())
    low = float(q.min())
    i_top = int(np.argmax(q[:361]))
    i_low = int(np.argmin(q[:361]))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    ax.plot(np.cos(theta), np.sin(theta), color="black", linewidth=1.5)
    scale = 0.9 / max(abs(top), abs(low), 1e-9)
    for i in range(0, 720, 15):
        c, s = math.cos(theta[i]), math.sin(theta[i])
        length = scale * q[i]
        ax.plot([c, c * (1 + length)], [s, s * (1 + length)], color=GREY, linewidth=1.3)
    for i, colour, marker, name in ((i_top, RED, "o", "largest"), (i_low, BLUE, "s", "smallest")):
        c, s = math.cos(theta[i]), math.sin(theta[i])
        length = scale * q[i]
        ax.plot([c, c * (1 + length)], [s, s * (1 + length)], color=colour, linewidth=3)
        ax.plot([c], [s], marker, color=colour, markersize=10, zorder=5)
        ax.text(c * (1 + length) * 1.2, s * (1 + length) * 1.2, f"{name}\nq = {q[i]:.3g}", color=colour,
                fontsize=11, ha="center", va="center", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_xlabel("x₁", fontsize=12)
    ax.set_ylabel("x₂", fontsize=12)
    ax.set_title("Unit circle; segment length shows q(x) = xᵀSx", fontsize=11.5)

    ax = axes[1]
    degrees = np.degrees(theta[:361])
    ax.plot(degrees, q[:361], color="black", linewidth=2, label="q on the unit circle")
    ax.axhline(bound, color=GREY, linestyle="--", linewidth=1.5)
    ax.text(178, bound, f"entry bound Σ|S_ij| = {bound:g}  (true, loose)", fontsize=10.5, ha="right", va="bottom",
            color="black")
    ax.axhline(top, color=RED, linestyle=":", linewidth=1.8)
    ax.text(178, top, f"supremum M = {top:.3g}", fontsize=10.5, ha="right", va="bottom", color=RED)
    ax.plot([degrees[i_top]], [q[i_top]], "o", color=RED, markersize=11, zorder=5)
    ax.annotate(f"attained at {degrees[i_top]:.0f}°", xy=(degrees[i_top], q[i_top]),
                xytext=(degrees[i_top] + 12, q[i_top] + 0.13 * (bound - low + 1)), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([degrees[i_low]], [q[i_low]], "s", color=BLUE, markersize=10, zorder=5)
    ax.annotate(f"minimum {q[i_low]:.3g} at {degrees[i_low]:.0f}°", xy=(degrees[i_low], q[i_low]),
                xytext=(degrees[i_low] - 75, q[i_low] - 0.12 * (bound - low + 1)), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0, 180)
    ax.set_ylim(min(0.0, low - 2.5), bound + 0.12 * (bound - low + 1))
    ax.set_xticks(range(0, 181, 45))
    ax.set_xlabel("angle θ of the unit vector (cos θ, sin θ), in degrees", fontsize=12)
    ax.set_ylabel("q = xᵀSx", fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_title("A bound is not a maximum: 16 is never reached, 8 is", fontsize=11.5)
    fig.suptitle(f"S = [[{S[0, 0]:g}, {S[0, 1]:g}], [{S[1, 0]:g}, {S[1, 1]:g}]]: the largest value of xᵀSx on the unit "
                 "circle is attained at a specific direction", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _eigen_axes(plt, path: Path, S=((6, 2), (2, 6))) -> Path:
    """Level curves of (1/2) h^T S h in the original coordinates and in eigenvector coordinates."""
    import numpy as np

    S = np.array(S, dtype=float)
    pairs = _eigen(S)
    grid = np.linspace(-1.5, 1.5, 301)
    X, Y = np.meshgrid(grid, grid)
    F = 0.5 * (S[0, 0] * X**2 + 2 * S[0, 1] * X * Y + S[1, 1] * Y**2)
    top = float(np.abs(F).max())
    levels = [top * f for f in (0.03, 0.1, 0.22, 0.4, 0.62)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0))
    ax = axes[0]
    cs = ax.contour(X, Y, F, levels=levels, colors="black", linewidths=1.1)
    ax.clabel(cs, fmt="%.2g", fontsize=9)
    _arrows(ax, S, length=1.0, fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("Original coordinates: the ellipses are tilted\n(solid arrow: larger eigenvalue; dashed: smaller)",
                 fontsize=11.5)
    ax = axes[1]
    G = 0.5 * (pairs[0][0] * X**2 + pairs[1][0] * Y**2)
    cs = ax.contour(X, Y, G, levels=levels, colors="black", linewidths=1.1)
    ax.clabel(cs, fmt="%.2g", fontsize=9)
    for (value, _), (style, colour), v in zip(pairs, [("-", RED), ("--", BLUE)], [(1, 0), (0, 1)]):
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.4,
                                                              linestyle=style, mutation_scale=16), zorder=5)
        ax.text(1.16 * v[0], 1.16 * v[1], f"λ = {round(value, 6) + 0.0:g}", color=colour, fontsize=11,
                fontweight="bold", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor=colour, pad=1.5, linewidth=0.8), zorder=6)
    ax.plot([0], [0], "o", color="black", markersize=6, zorder=7)
    ax.set_aspect("equal")
    ax.set_xlabel("z₁ (coordinate along the solid arrow)", fontsize=12)
    ax.set_ylabel("z₂ (coordinate along the dashed arrow)", fontsize=12)
    ax.set_title(f"Eigenvector coordinates: no cross term\nvalue = ½({pairs[0][0]:g}·z₁² + {pairs[1][0]:g}·z₂²)",
                 fontsize=11.5)
    fig.suptitle("The eigenvectors of a symmetric matrix are the axes of its level curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _taylor_error(plt, path: Path, direction=(1.0, 1.0)) -> Path:
    """Error of the first- and second-order Taylor models of x^2 y^3 at (1, 2) against the increment length."""
    def g(x, y):
        return x**2 * y**3

    a = (1.0, 2.0)
    grad = (16.0, 12.0)
    H = ((16.0, 24.0), (24.0, 12.0))
    size = math.hypot(*direction)
    unit = (direction[0] / size, direction[1] / size)
    lengths, e1, e2 = [], [], []
    for i in range(9):
        length = 0.4 / 2**i
        h = (length * unit[0], length * unit[1])
        linear = grad[0] * h[0] + grad[1] * h[1]
        quad = 0.5 * (H[0][0] * h[0] ** 2 + 2 * H[0][1] * h[0] * h[1] + H[1][1] * h[1] ** 2)
        exact = g(a[0] + h[0], a[1] + h[1])
        lengths.append(length)
        e1.append(abs(exact - (g(*a) + linear)))
        e2.append(abs(exact - (g(*a) + linear + quad)))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.loglog(lengths, e1, "o-", color=RED, markersize=8, linewidth=1.5, label="first-order model: f(a) + ∇f(a)ᵀh")
    ax.loglog(lengths, e2, "s--", color=BLUE, markersize=8, linewidth=1.5,
              label="second-order model: adds ½ hᵀHh")
    ax.loglog(lengths, [e1[0] * (x / lengths[0]) ** 2 * 2.2 for x in lengths], ":", color=GREY, linewidth=1.5,
              label="guide lines: slope 2 (upper) and slope 3 (lower)")
    ax.loglog(lengths, [e2[0] * (x / lengths[0]) ** 3 * 0.45 for x in lengths], ":", color=GREY, linewidth=1.5)
    ax.text(lengths[6], e1[6] * 0.035, "slope 2:\nhalve ‖h‖, error ÷ 4", fontsize=11, ha="center", color=RED)
    ax.text(lengths[4] * 1.5, e2[4] * 0.03, "slope 3:\nhalve ‖h‖, error ÷ 8", fontsize=11, ha="center", color=BLUE)
    ax.set_xlabel("length of the increment ‖h‖ (logarithmic scale)", fontsize=12)
    ax.set_ylabel("absolute error of the model (logarithmic scale)", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10.5, loc="upper left")
    ax.set_title("Taylor models of x²y³ at (1, 2): the second-order model's error shrinks faster", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _shape_panel(ax, S, title, np, extent=1.5):
    S = np.array(S, dtype=float)
    grid = np.linspace(-extent, extent, 301)
    X, Y = np.meshgrid(grid, grid)
    F = 0.5 * (S[0, 0] * X**2 + 2 * S[0, 1] * X * Y + S[1, 1] * Y**2)
    lo, hi = float(F.min()), float(F.max())
    positive = [hi * f for f in (0.04, 0.14, 0.3, 0.52, 0.8)] if hi > 1e-9 else []
    negative = [lo * f for f in (0.8, 0.45, 0.15)] if lo < -1e-9 else []
    if positive:
        cs = ax.contour(X, Y, F, levels=positive, colors="black", linewidths=1.1, linestyles="solid")
        ax.clabel(cs, fmt="%.2g", fontsize=8.5)
    if negative:
        cs = ax.contour(X, Y, F, levels=negative, colors=GREY, linewidths=1.1, linestyles="dashdot")
        ax.clabel(cs, fmt="%.2g", fontsize=8.5)
        ax.contour(X, Y, F, levels=[0.0], colors="black", linewidths=1.3, linestyles="dotted")
    _arrows(ax, S, length=0.95, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title(title, fontsize=11)


def _three_shapes(plt, path: Path, matrices=None) -> Path:
    """Bowl, saddle and trough as contour plots with the Hessian's eigen-directions marked."""
    import numpy as np

    if matrices is None:
        matrices = [(((6, 2), (2, 6)), "Bowl: 3x² + 2xy + 3y²\nboth eigenvalues positive: strict minimum"),
                    (((2, 4), (4, 2)), "Saddle: x² + 4xy + y²\nopposite signs (dash-dot curves: negative values)"),
                    (((2, 2), (2, 2)), "Trough: (x + y)²\none zero eigenvalue: not decided by the test")]
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.2 * len(matrices), 5.9))
    if len(matrices) == 1:
        axes = [axes]
    for ax, (S, title) in zip(axes, matrices):
        _shape_panel(ax, S, title, np)
    fig.suptitle("Level curves near a critical point (black dot). Solid arrow: larger eigenvalue; dashed arrow: smaller",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _inconclusive(plt, path: Path) -> Path:
    """x^4 + y^2 and -x^4 + y^2: the same Hessian diag(0, 2) at the origin, different verdicts."""
    import numpy as np

    grid = np.linspace(-1.2, 1.2, 401)
    X, Y = np.meshgrid(grid, grid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.0))
    for ax, sign, title in ((axes[0], 1.0, "x⁴ + y²: closed curves, a strict minimum"),
                            (axes[1], -1.0, "−x⁴ + y²: a saddle (hatched: negative values)")):
        F = sign * X**4 + Y**2
        cs = ax.contour(X, Y, F, levels=[0.02, 0.1, 0.3, 0.7, 1.3], colors="black", linewidths=1.1)
        ax.clabel(cs, fmt="%.2g", fontsize=9)
        if sign < 0:
            ax.contourf(X, Y, F, levels=[-10, 0], colors=["#dddddd"], hatches=["//"], alpha=0.6)
            ax.contour(X, Y, F, levels=[0.0], colors="black", linewidths=2.6)
            cs2 = ax.contour(X, Y, F, levels=[-1.2, -0.5, -0.1], colors=GREY, linewidths=1.1, linestyles="dashdot")
            ax.clabel(cs2, fmt="%.2g", fontsize=9)
            ax.text(0.62, 0.86, "thick curve:\nvalue 0", fontsize=10, ha="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.annotate("", xy=(0.8, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=2.4,
                                                                    linestyle="--", mutation_scale=16), zorder=5)
        ax.text(0.5, -0.11, "λ = 0", color=BLUE, fontsize=11, fontweight="bold", ha="center",
                bbox=dict(facecolor="white", edgecolor=BLUE, pad=1.5, linewidth=0.8), zorder=6)
        ax.annotate("", xy=(0, 0.8), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=2.4,
                                                                    mutation_scale=16), zorder=5)
        ax.text(0.17, 0.62, "λ = 2", color=RED, fontsize=11, fontweight="bold", ha="center",
                bbox=dict(facecolor="white", edgecolor=RED, pad=1.5, linewidth=0.8), zorder=6)
        ax.plot([0], [0], "o", color="black", markersize=7, zorder=7)
        ax.set_aspect("equal")
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("y", fontsize=12)
        ax.set_title(title, fontsize=11.5)
    fig.suptitle("Same semidefinite Hessian diag(0, 2) at the origin: the test cannot distinguish these two functions",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 047 into outdir and return the paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _rectangle_quotient(plt, outdir / "047_rectangle_quotient.png"),
        _sphere_max(plt, outdir / "047_sphere_max.png"),
        _eigen_axes(plt, outdir / "047_eigen_axes.png"),
        _taylor_error(plt, outdir / "047_taylor_error.png"),
        _three_shapes(plt, outdir / "047_three_shapes.png"),
        _inconclusive(plt, outdir / "047_inconclusive.png"),
    ]
