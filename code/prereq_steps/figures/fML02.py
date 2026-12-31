"""Figures for the step-by-step layer of lesson ML02 (linear regression with QR).

Run as a script to write the PNG files into prereq/figures/:

    OMP_NUM_THREADS=4 .venv/bin/python code/prereq_steps/figures/fML02.py

make(outdir) draws every figure into the folder it is given and returns the paths.
Every number drawn is computed here, from the lesson's own small data sets.
"""
from pathlib import Path

import numpy as np

BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
BLACK, GREY, SKY, YELLOW = "#000000", "#888888", "#56B4E9", "#E69F00"

X5 = np.array([0.0, 1.0, 2.0, 3.0, 4.0])      # the five-point data set
Y5 = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
X3 = np.array([0.0, 1.0, 2.0])                # the accepted hand fixture
Y3 = np.array([1.0, 2.0, 2.0])


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def fig_five_points(path):
    """Left: five points, the least-squares line and the vertical residuals.
    Right: contours of SSE(a, b) with the minimum (7/5, 4/5) marked."""
    import matplotlib.pyplot as plt
    a, b = 7 / 5, 4 / 5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    xs = np.linspace(-0.3, 4.3, 50)
    ax1.plot(xs, a + b * xs, color=BLUE, linewidth=2, label="fitted line 7/5 + (4/5) x")
    for xi, yi in zip(X5, Y5):
        fi = a + b * xi
        ax1.plot([xi, xi], [fi, yi], color=ORANGE, linewidth=2)
        ax1.annotate(f"r = {yi - fi:+.1f}", (xi, (fi + yi) / 2), xytext=(6, 0),
                     textcoords="offset points", va="center", color=ORANGE, fontsize=9)
    ax1.scatter(X5, Y5, color=BLACK, zorder=3, label="observed (x, y)")
    ax1.plot([], [], color=ORANGE, linewidth=2, label="residual r = y - fitted")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title("Least squares makes the sum of the squared\norange lengths as small as possible: SSE = 18/5")
    ax1.legend(loc="upper left", fontsize=9)

    aa, bb = np.meshgrid(np.linspace(-0.6, 3.4, 241), np.linspace(-0.1, 1.7, 241))
    sse = ((Y5[None, None, :] - aa[..., None] - bb[..., None] * X5[None, None, :]) ** 2).sum(axis=-1)
    levels = [3.6 + 0.4, 5, 7, 10, 15, 22, 32]
    cs = ax2.contour(aa, bb, sse, levels=levels, colors=GREY)
    ax2.clabel(cs, fmt="%g", fontsize=8)
    ax2.plot(a, b, "o", color=BLUE, markersize=8, label="minimum (a, b) = (7/5, 4/5), SSE = 18/5")
    ax2.plot(1, 0, "s", color=ORANGE, markersize=7, label="(1, 0): gradient (-20, -56)")
    ax2.annotate("", xy=(1 + 20 / 56 * 0.6, 0.6), xytext=(1, 0),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=1.8))
    ax2.set_xlabel("intercept a")
    ax2.set_ylabel("slope b")
    ax2.set_title("SSE(a, b) is a bowl; its lowest point solves\nthe normal equations (arrow: minus the gradient)")
    ax2.legend(loc="upper right", fontsize=8.5)
    return _finish(fig, path)


def fig_residual_geometry(path):
    """Left, 3-D: the plane spanned by the columns (1,1,1) and (0,1,2), the target y = (1,2,2),
    its projection (7/6, 5/3, 13/6) and the residual. Right: the same plane seen edge-on."""
    import matplotlib.pyplot as plt
    a1, a2 = np.array([1.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0])
    y = Y3
    p = np.array([7 / 6, 5 / 3, 13 / 6])
    r = y - p
    fig = plt.figure(figsize=(13.5, 5.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    s, t = np.meshgrid(np.linspace(-0.4, 2.2, 8), np.linspace(-0.3, 1.3, 8))
    plane = s[..., None] * a1 + t[..., None] * a2
    ax.plot_surface(plane[..., 0], plane[..., 1], plane[..., 2], color=SKY, alpha=0.25, edgecolor="none")
    o = np.zeros(3)
    for v, c, name in ((a1, GREEN, "column of ones a1 = (1, 1, 1)"), (a2, PURPLE, "column x  a2 = (0, 1, 2)"),
                       (y, BLACK, "target y = (1, 2, 2)"), (p, BLUE, "fitted A theta = (7/6, 5/3, 13/6)")):
        ax.quiver(*o, *v, color=c, arrow_length_ratio=0.08, linewidth=2, label=name)
    ax.plot(*zip(p, y), color=ORANGE, linewidth=4, label="residual r = (-1/6, 1/3, -1/6)")
    ax.set_xlabel("row 1")
    ax.set_ylabel("row 2")
    ax.set_zlabel("row 3")
    ax.view_init(elev=18, azim=-62)
    ax.set_title("Each axis is one observation; the blue plane holds\nevery output a + b x the model can make", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    u = p / np.linalg.norm(p)                    # unit vector along the fitted output, inside the plane
    n = r / np.linalg.norm(r)                    # unit normal of the plane
    ax2.axhline(0, color=SKY, linewidth=6, alpha=0.6, label="the plane, seen edge-on")
    for v, c, name in ((p, BLUE, "fitted"), (y, BLACK, "y")):
        ax2.annotate("", xy=(v @ u, v @ n), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, linewidth=2))
    ax2.plot([p @ u, y @ u], [p @ n, y @ n], color=ORANGE, linewidth=4)
    ax2.plot([p @ u - 0.12, p @ u - 0.12, p @ u], [0, 0.04, 0.04], color=ORANGE)
    ax2.text(p @ u / 2, -0.07, f"fitted, length {np.linalg.norm(p):.4f}", color=BLUE, ha="center", va="top")
    ax2.text(y @ u / 2 - 0.25, (y @ n) / 2 + 0.05, f"y, length 3", color=BLACK, ha="right")
    ax2.text(p @ u + 0.05, (y @ n) / 2, f"r, length sqrt(1/6) ≈ {np.linalg.norm(r):.4f}", color=ORANGE, va="center")
    ax2.text(0.1, -0.32, "a1 . r = -1/6 + 1/3 - 1/6 = 0\na2 . r = 0 + 1/3 - 2/6 = 0\n"
             "Pythagoras: 9 = 53/6 + 1/6", fontsize=9.5, va="top")
    ax2.set_xlim(-0.1, 3.4)
    ax2.set_ylim(-0.7, 0.75)
    ax2.set_aspect("equal")
    ax2.set_xlabel("coordinate along the fitted vector")
    ax2.set_ylabel("along the residual", labelpad=2)
    ax2.set_title("Seen edge-on, the residual is the perpendicular\nfrom y down to the plane", fontsize=10)
    ax2.legend(loc="upper left", fontsize=8.5)
    return _finish(fig, path)


def fig_gram_schmidt(path):
    """The plane of a1 and a2, drawn in the orthonormal coordinates (q1, q2) that Gram-Schmidt builds:
    a1 = sqrt(3) q1, a2 = sqrt(3) q1 + sqrt(2) q2."""
    import matplotlib.pyplot as plt
    r11, r12, r22 = np.sqrt(3), np.sqrt(3), np.sqrt(2)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    arrow = dict(width=0.012, length_includes_head=True, head_width=0.07)
    ax.arrow(0, 0, r11, 0, color=GREEN, **arrow)
    ax.text(r11 / 2, -0.17, "a1, length ||a1|| = sqrt(3) = r11", color=GREEN, ha="center")
    ax.arrow(0, 0, 1, 0, color=BLACK, width=0.02, length_includes_head=True, head_width=0.09)
    ax.text(0.5, 0.08, "q1 = a1 / sqrt(3)", ha="center")
    ax.arrow(0, 0, r12, r22, color=PURPLE, **arrow)
    ax.text(r12 / 2 - 0.15, r22 / 2 + 0.1, "a2", color=PURPLE, ha="right")
    ax.plot([r12, r12], [0, r22], color=ORANGE, linestyle="--", linewidth=2)
    ax.text(r12 + 0.06, r22 / 2, "v2 = a2 - r12 q1 = (-1, 0, 1)\nlength r22 = sqrt(2)", color=ORANGE, va="center")
    ax.arrow(0, 0, 0, 1, color=BLACK, width=0.02, length_includes_head=True, head_width=0.09)
    ax.text(0.06, 1.02, "q2 = v2 / sqrt(2)", va="bottom")
    ax.plot([r12 - 0.12, r12 - 0.12, r12], [0, 0.12, 0.12], color=ORANGE, linewidth=1.2)
    ax.annotate("r12 q1 = (1, 1, 1): the part of a2\nalong q1; r12 = q1 . a2 = sqrt(3)", xy=(r12, 0), xytext=(1.9, -0.55),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=9)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-0.75, 1.8)
    ax.set_aspect("equal")
    ax.set_xlabel("coordinate along q1")
    ax.set_ylabel("coordinate along q2")
    ax.set_title("Gram-Schmidt on A = [a1 a2]: subtract from a2 its shadow on q1,\n"
                 "then rescale. R = [[sqrt(3), sqrt(3)], [0, sqrt(2)]] holds the lengths")
    return _finish(fig, path)


def conditioning_table(shifts=None, m=20):
    """Relative coefficient error with float64 or float32 input/result storage.
    NumPy 2.5.4 QR and solves compute internally in float64; matrix products
    use the selected array dtype. Targets 1 + 2 x for the design [1, c + t],
    t evenly spaced in [0, 1], round during generation and conversion.
    """
    if shifts is None:
        shifts = np.geomspace(1.0, 1e5, 26)
    theta = np.array([1.0, 2.0])
    t = np.linspace(0.0, 1.0, m)
    rows = []
    for c in shifts:
        A = np.column_stack([np.ones(m), c + t])
        y = A @ theta
        entry = {"cond": float(np.linalg.cond(A))}
        for dtype in (np.float64, np.float32):
            Ad, yd = A.astype(dtype), y.astype(dtype)
            Q, R = np.linalg.qr(Ad)
            for name, est in (("NE", np.linalg.solve(Ad.T @ Ad, Ad.T @ yd)), ("QR", np.linalg.solve(R, Q.T @ yd))):
                err = np.linalg.norm(est.astype(np.float64) - theta) / np.linalg.norm(theta)
                entry[f"{name}{np.dtype(dtype).itemsize * 8}"] = max(float(err), 1e-18)
        rows.append(entry)
    return rows


def fig_conditioning(path):
    import matplotlib.pyplot as plt
    rows = conditioning_table()
    k = np.array([r["cond"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, bits in zip(axes, (64, 32)):
        eps = float(np.finfo(np.float64 if bits == 64 else np.float32).eps)
        ax.loglog(k, [r[f"NE{bits}"] for r in rows], "o-", color=ORANGE, label="normal equations")
        ax.loglog(k, [r[f"QR{bits}"] for r in rows], "s-", color=BLUE, label="QR")
        ax.loglog(k, eps * k ** 2, ":", color=ORANGE, label="eps * cond(A)^2")
        ax.loglog(k, eps * k, ":", color=BLUE, label="eps * cond(A)")
        ax.axhline(1, color=GREY, linewidth=1)
        ax.set_ylim(1e-18, 1e6)
        ax.set_xlabel("cond(A), condition number of the design")
        ax.set_title(f"float{bits} input/result storage: eps = {eps:.2e}\nNumPy QR and solves compute in float64", fontsize=10)
        ax.legend(fontsize=8.5, loc="upper left")
    axes[0].set_ylabel("relative error of the coefficients")
    fig.suptitle("Targets generated from a line before rounding: QR is more accurate at these sampled points\n"
                 "Dotted lines are guides, not universal bounds; errors below 1e-18 drawn at 1e-18", fontsize=10)
    return _finish(fig, path)


def fig_r_squared(path):
    """Left: deviations from the mean (TSS) against residuals from the line (SSE) for the fixture.
    Right: training R^2 when pure-noise columns are added to the five-point design."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ybar, a, b = 5 / 3, 7 / 6, 1 / 2
    off = 0.06
    for xi, yi in zip(X3, Y3):
        ax1.plot([xi - off, xi - off], [ybar, yi], color=GREY, linewidth=3)
        ax1.plot([xi + off, xi + off], [a + b * xi, yi], color=ORANGE, linewidth=3)
    ax1.axhline(ybar, color=GREY, linestyle="--", label="mean 5/3: TSS = 2/3")
    xs = np.linspace(-0.3, 2.3, 20)
    ax1.plot(xs, a + b * xs, color=BLUE, label="line 7/6 + x/2: SSE = 1/6")
    ax1.scatter(X3, Y3, color=BLACK, zorder=3)
    ax1.plot([], [], color=GREY, linewidth=3, label="y - mean")
    ax1.plot([], [], color=ORANGE, linewidth=3, label="y - fitted")
    ax1.set_title("R^2 = 1 - SSE/TSS = 1 - (1/6)/(2/3) = 3/4")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(fontsize=8.5, loc="upper left")

    rng = np.random.default_rng(0)
    A = np.column_stack([np.ones(5), X5])
    junk = rng.standard_normal((5, 3))
    values = []
    for k in range(4):
        design = np.column_stack([A, junk[:, :k]])   # same nested designs as ML02-08
        theta = np.linalg.lstsq(design, Y5, rcond=None)[0]
        values.append(1 - np.sum((Y5 - design @ theta) ** 2) / np.sum((Y5 - Y5.mean()) ** 2))
    ax2.bar(range(4), values, color=[BLUE, YELLOW, YELLOW, YELLOW])
    for k, v in enumerate(values):
        ax2.text(k, v + 0.02, f"{v:.3f}", ha="center")
    ax2.set_xticks(range(4), ["line", "+1 noise col", "+2 noise cols", "+3 noise cols"])
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("training R^2")
    ax2.set_title("Nested designs: added noise can improve training R^2;\nhere 5 independent columns fit 5 rows exactly")
    return _finish(fig, path)


def fig_rank_deficient(path):
    """SSE(a, b) for x = [1, 1, 1], y = [1, 2, 2]: a valley whose floor is the line a + b = 5/3."""
    import matplotlib.pyplot as plt
    aa, bb = np.meshgrid(np.linspace(-1, 3, 201), np.linspace(-1, 3, 201))
    sse = ((Y3[None, None, :] - aa[..., None] - bb[..., None]) ** 2).sum(axis=-1)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cs = ax.contour(aa, bb, sse, levels=[0.8, 1.5, 3, 6, 12, 20], colors=GREY)
    ax.clabel(cs, fmt="%g", fontsize=8)
    ax.plot([-1, 3], [5 / 3 + 1, 5 / 3 - 3], color=BLUE, linewidth=2.5, label="every point has SSE = 2/3: a + b = 5/3")
    for (a, b), mark in (((5 / 3, 0), "o"), ((2 / 3, 1), "s"), ((0, 5 / 3), "^")):
        ax.plot(a, b, mark, color=ORANGE, markersize=8)
        ax.annotate(f"({a:.3g}, {b:.3g})", (a, b), xytext=(8, 6), textcoords="offset points", color=ORANGE)
    ax.annotate("", xy=(-0.1, 1.4), xytext=(-0.6, 1.9), arrowprops=dict(arrowstyle="<->", color=PURPLE, linewidth=1.8))
    ax.text(-0.95, -0.95, "purple arrow: the null-space direction (1, -1);\nmoving along it does not change the loss", color=PURPLE, fontsize=9, bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_xlabel("intercept a")
    ax.set_ylabel("slope b")
    ax.set_aspect("equal")
    ax.set_title("x = [1, 1, 1]: the bowl becomes a valley.\nThe fit is unique; the parameters are not")
    ax.legend(loc="upper right", fontsize=8.5)
    return _finish(fig, path)


FIGURES = {
    "ML02_five_points.png": fig_five_points,
    "ML02_residual_geometry.png": fig_residual_geometry,
    "ML02_r_squared.png": fig_r_squared,
    "ML02_gram_schmidt.png": fig_gram_schmidt,
    "ML02_conditioning.png": fig_conditioning,
    "ML02_rank_deficient.png": fig_rank_deficient,
}


def make(outdir):
    import matplotlib
    matplotlib.use("Agg")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(outdir / name) for name, draw in FIGURES.items()]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
