"""f045.py -- figures for prereq lesson 045 (multivariable derivatives, gradients and Jacobians).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
Each drawing function takes (plt, path, **settings) so the companion notebook can redraw a figure
with the reader's own numbers.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _f(x, y):
    """The lesson's first scalar function, x^2 y + 3 y."""
    return x * x * y + 3 * y


def _q(x, y):
    """The lesson's quadratic objective, (x - 1)^2 + 2 (y + 2)^2."""
    return (x - 1) ** 2 + 2 * (y + 2) ** 2


def _ball_and_directions(plt, path: Path, point=(2.0, 1.0), radius=0.6) -> Path:
    """Contours of f, the base point, a ball around it and eight equal perturbations."""
    import numpy as np
    xs = np.linspace(point[0] - 1.5, point[0] + 1.5, 201)
    ys = np.linspace(point[1] - 1.5, point[1] + 1.5, 201)
    X, Y = np.meshgrid(xs, ys)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    cs = ax.contour(X, Y, _f(X, Y), levels=12, colors=GREY, linewidths=1.0)
    ax.clabel(cs, fmt="%.0f", fontsize=9)
    circle = plt.Circle(point, radius, fill=False, linestyle="--", color=BLUE, linewidth=1.8)
    ax.add_patch(circle)
    for k in range(8):
        theta = k * math.pi / 4
        dx, dy = 0.8 * radius * math.cos(theta), 0.8 * radius * math.sin(theta)
        ax.annotate("", xy=(point[0] + dx, point[1] + dy), xytext=point,
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=2))
    ax.plot([point[0]], [point[1]], "o", color="black", markersize=9, zorder=5)
    ax.annotate(f"a = ({point[0]:g}, {point[1]:g})", xy=point, xytext=(point[0] - 1.4, point[1] - 0.8),
                fontsize=11, arrowprops=dict(arrowstyle="-", color="black", linewidth=0.8),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(point[0] + radius * 0.75, point[1] - radius * 0.95, "edge of a ball\naround a (dashed)",
            color=BLUE, fontsize=10, ha="left", va="top")
    ax.set_xlabel("first input x", fontsize=11)
    ax.set_ylabel("second input y", fontsize=11)
    ax.set_aspect("equal")
    ax.set_title("From one point the input can change in many directions (arrows);\n"
                 "grey lines join inputs with equal output f = x²y + 3y", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _slices(plt, path: Path, point=(2.0, 1.0)) -> Path:
    """The two coordinate slices of f through a point, each with its tangent line."""
    import numpy as np
    px, py = point
    fx, fy = 2 * px * py, px * px + 3
    value = _f(px, py)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    ax = axes[0]
    xs = np.linspace(px - 1.5, px + 1.5, 201)
    ys = np.linspace(py - 1.5, py + 1.5, 201)
    X, Y = np.meshgrid(xs, ys)
    cs = ax.contour(X, Y, _f(X, Y), levels=10, colors=GREY, linewidths=0.9)
    ax.clabel(cs, fmt="%.0f", fontsize=8)
    ax.plot(xs, [py] * len(xs), "-", color=BLUE, linewidth=2.5, label=f"x-slice: y held at {py:g}")
    ax.plot([px] * len(ys), ys, "--", color=RED, linewidth=2.5, label=f"y-slice: x held at {px:g}")
    ax.plot([px], [py], "o", color="black", markersize=8, zorder=5)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title("two slices through the point", fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax = axes[1]
    ax.plot(xs, _f(xs, py), "-", color=BLUE, linewidth=2.5, label="the x-slice f(x, %g)" % py)
    ax.plot(xs, value + fx * (xs - px), ":", color="black", linewidth=2, label=f"tangent, slope {fx:g}")
    ax.plot([px], [value], "o", color="black", markersize=8, zorder=5)
    ax.set_xlabel("x (y is held fixed)", fontsize=11)
    ax.set_ylabel("output f", fontsize=11)
    ax.set_title(f"slope of the x-slice = ∂f/∂x = {fx:g}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.plot(ys, _f(px, ys), "--", color=RED, linewidth=2.5, label="the y-slice f(%g, y)" % px)
    ax.plot(ys, value + fy * (ys - py), ":", color="black", linewidth=2, label=f"tangent, slope {fy:g}")
    ax.plot([py], [value], "o", color="black", markersize=8, zorder=5)
    ax.set_xlabel("y (x is held fixed)", fontsize=11)
    ax.set_ylabel("output f", fontsize=11)
    ax.set_title(f"slope of the y-slice = ∂f/∂y = {fy:g}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.suptitle("A partial derivative is the slope of a one-input slice of f = x²y + 3y", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _jacobian_grid(plt, path: Path, point=(2.0, 3.0, 1.0)) -> Path:
    """The Jacobian of P(x,y,z) = (xy + z, y z^2) as a table: rows are outputs, columns are inputs."""
    x, y, z = point
    entries = [[y, x, 1.0], [0.0, z * z, 2 * y * z]]
    formulas = [["y", "x", "1"], ["0", "z²", "2yz"]]
    inputs = ["x", "y", "z"]
    outputs = ["P₁ = xy + z", "P₂ = yz²"]
    hatches = ["//", "..", "xx"]
    colours = [BLUE, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i in range(2):
        for j in range(3):
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=colours[j], alpha=0.30,
                                       edgecolor="black", hatch=hatches[j], linewidth=1.5))
            ax.text(j + 0.5, 1 - i + 0.60, f"{entries[i][j]:g}", ha="center", va="center", fontsize=22,
                    bbox=dict(facecolor="white", edgecolor="none", pad=2))
            ax.text(j + 0.5, 1 - i + 0.20, f"∂P{i + 1}/∂{inputs[j]} = {formulas[i][j]}", ha="center",
                    va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for j in range(3):
        ax.text(j + 0.5, 2.15, f"input {inputs[j]}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(j + 0.5, -0.12, f"nudge {inputs[j]} only:\nfills column {j + 1}", ha="center", va="top",
                fontsize=10)
        ax.annotate("", xy=(j + 0.5, -0.02), xytext=(j + 0.5, -0.10),
                    arrowprops=dict(arrowstyle="-", color="black"))
    for i in range(2):
        ax.text(-0.08, 1 - i + 0.5, f"output {outputs[i]}", ha="right", va="center", fontsize=12,
                fontweight="bold")
    ax.text(3.15, 1.0, "2 rows\n(outputs)", ha="left", va="center", fontsize=11)
    ax.text(1.5, 2.55, "3 columns (inputs)", ha="center", va="bottom", fontsize=11)
    ax.set_xlim(-1.9, 4.1)
    ax.set_ylim(-0.75, 3.0)
    ax.axis("off")
    ax.set_title(f"The Jacobian of P at ({x:g}, {y:g}, {z:g}): outputs by inputs, here 2 by 3", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _remainder_orders(plt, path: Path, direction=(1.0, 1.0), point=(2.0, 1.0)) -> Path:
    """Size of the linear prediction and of the remainder against the length of h, on log-log axes."""
    from fractions import Fraction
    px, py = Fraction(point[0]), Fraction(point[1])
    A = (2 * px * py, px * px + 3)
    norm_v = math.hypot(direction[0], direction[1])
    vx, vy = Fraction(direction[0]), Fraction(direction[1])
    lengths, linear, remainder = [], [], []
    for k in range(1, 7):
        t = Fraction(1, 10 ** k)
        h = (t * vx, t * vy)
        actual = _f(px + h[0], py + h[1]) - _f(px, py)
        predicted = A[0] * h[0] + A[1] * h[1]
        lengths.append(float(t) * norm_v)
        linear.append(abs(float(predicted)))
        remainder.append(abs(float(actual - predicted)))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.loglog(lengths, linear, "o-", color=BLUE, linewidth=2, markersize=8,
              label="size of the linear prediction |Ah|  (slope 1)")
    ax.loglog(lengths, remainder, "s--", color=RED, linewidth=2, markersize=8,
              label="size of the remainder |r(h)|")
    ax.set_xlabel("length of the input change, ‖h‖", fontsize=11)
    ax.set_ylabel("size of the output change", fontsize=11)
    ax.grid(which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.annotate("ten times smaller ‖h‖:\nprediction ten times smaller", xy=(lengths[3], linear[3]),
                xytext=(lengths[5] * 0.9, linear[3] * 6), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE))
    if remainder[2] > 0 and remainder[3] > 0:
        reduction = remainder[2] / remainder[3]
        ax.annotate(f"ten times smaller ‖h‖:\nremainder ≈ {reduction:.3g} times smaller",
                    xy=(lengths[3], remainder[3]),
                    xytext=(lengths[3] * 2.5, remainder[3] * 0.004), fontsize=9, color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_title("The remainder shrinks faster than the linear prediction\n"
                 f"f = x²y + 3y at ({point[0]:g}, {point[1]:g}), h along ({direction[0]:g}, {direction[1]:g})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _counterexamples(plt, path: Path) -> Path:
    """xy/(x^2+y^2) near the origin, and the directional slopes of x^3/(x^2+y^2) against a linear model."""
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    ax = axes[0]
    xs = np.linspace(-1, 1, 400)
    X, Y = np.meshgrid(xs, xs)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = X * Y / (X * X + Y * Y)
    image = ax.imshow(Z, extent=(-1, 1, -1, 1), origin="lower", cmap="gray", vmin=-0.5, vmax=0.5)
    fig.colorbar(image, ax=ax, fraction=0.046, label="output value")
    ax.plot([-1, 1], [0, 0], "-", color=BLUE, linewidth=2.5)
    ax.plot([0, 0], [-1, 1], "-", color=BLUE, linewidth=2.5)
    ax.plot([-1, 1], [-1, 1], "--", color=ORANGE, linewidth=2.5)
    ax.plot([-1, 1], [1, -1], ":", color=RED, linewidth=3)
    box = dict(facecolor="white", edgecolor="black", pad=2)
    ax.text(0.62, 0.0, "axes: 0", color=BLUE, fontsize=10, ha="center", va="center", bbox=box)
    ax.text(0.62, 0.62, "diagonal: 1/2", color="black", fontsize=10, ha="center", va="center", bbox=box)
    ax.text(0.62, -0.62, "other diagonal: −1/2", color="black", fontsize=10, ha="center", va="center", bbox=box)
    ax.plot([0], [0], "o", color="black", markersize=8)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title("xy/(x²+y²): a different value arrives at the origin\nalong each line, so it is not continuous there",
                 fontsize=11)
    ax = axes[1]
    degrees = np.linspace(0, 360, 361)
    theta = np.radians(degrees)
    ax.plot(degrees, np.cos(theta) ** 3, "-", color=BLUE, linewidth=2.5,
            label="true slope of x³/(x²+y²) along the direction: cos³θ")
    ax.plot(degrees, np.cos(theta), "--", color=RED, linewidth=2.5,
            label="linear model from the two partials [1 0]: cos θ")
    marks = np.array([0, 90, 180, 270, 360])
    ax.plot(marks, np.cos(np.radians(marks)), "o", color="black", markersize=9, zorder=5,
            label="axis directions: the only places they agree")
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("direction angle θ in degrees", fontsize=11)
    ax.set_ylabel("slope at the origin in that direction", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_ylim(-1.25, 1.75)
    ax.legend(fontsize=9, loc="upper center")
    ax.set_title("x³/(x²+y²): a slope exists in every direction,\nbut the slopes do not form a linear map",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _staircase(plt, path: Path, point=(2.0, 1.0), h=(0.5, 0.25)) -> Path:
    """The coordinate-by-coordinate path from a to a + h with a mean-value point on each leg."""
    px, py = point
    h1, h2 = h
    z1 = (px + h1, py)
    z2 = (px + h1, py + h2)
    leg1 = _f(*z1) - _f(px, py)
    c1 = (leg1 / h1 / (2 * py), py) if h1 != 0 and py != 0 else (px, py)
    c2 = (z1[0], py + h2 / 2)
    fig, ax = plt.subplots(figsize=(8, 5.8))
    ax.plot([px, z1[0]], [py, z1[1]], "-", color=BLUE, linewidth=4, label="leg 1: only x changes")
    ax.plot([z1[0], z2[0]], [z1[1], z2[1]], "-", color=RED, linewidth=4, label="leg 2: only y changes")
    ax.annotate("", xy=z2, xytext=point, arrowprops=dict(arrowstyle="->", color=GREY, linestyle="--",
                                                         linewidth=1.8))
    ax.plot([px], [py], "o", color="black", markersize=11, zorder=5)
    ax.plot([z2[0]], [z2[1]], "o", markerfacecolor="white", markeredgecolor="black", markersize=11, zorder=5)
    ax.plot([z1[0]], [z1[1]], "D", color=GREY, markersize=7, zorder=5)
    ax.plot([c1[0]], [c1[1]], "s", color=BLUE, markersize=11, markeredgecolor="black", zorder=6)
    ax.plot([c2[0]], [c2[1]], "s", color=RED, markersize=11, markeredgecolor="black", zorder=6)
    pad_x, pad_y = 0.35 * abs(h1) + 0.05, 0.45 * abs(h2) + 0.05
    ax.text(px, py - 0.35 * pad_y, f"a = z₀ = ({px:g}, {py:g})", ha="center", va="top", fontsize=10)
    ax.text(z1[0] + 0.1 * pad_x, z1[1] - 0.35 * pad_y, f"z₁ = ({z1[0]:g}, {z1[1]:g})", ha="center", va="top",
            fontsize=10)
    ax.text(z2[0], z2[1] + 0.35 * pad_y, f"a + h = z₂ = ({z2[0]:g}, {z2[1]:g})", ha="center", va="bottom",
            fontsize=10)
    ax.text(c1[0], c1[1] + 0.35 * pad_y, f"c₁ = ({c1[0]:g}, {c1[1]:g})", ha="center", va="bottom",
            fontsize=10, color=BLUE)
    ax.text(c2[0] - 0.12 * pad_x, c2[1], f"c₂ = ({c2[0]:g}, {c2[1]:g})", ha="right", va="center",
            fontsize=10, color=RED)
    ax.text((px + z2[0]) / 2 - 0.25 * pad_x, (py + z2[1]) / 2 + 0.3 * pad_y, "direct change h\n(dashed)",
            ha="right", va="bottom", fontsize=10, color=GREY)
    ax.set_xlim(min(px, z2[0]) - pad_x, max(px, z2[0]) + pad_x)
    ax.set_ylim(min(py, z2[1]) - 1.6 * pad_y, max(py, z2[1]) + 1.6 * pad_y)
    ax.set_xlabel("first input x", fontsize=11)
    ax.set_ylabel("second input y", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("Change one coordinate at a time: the total change of f is the sum of two\n"
                 "one-variable changes; squares mark the mean-value points", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _circle_to_ellipse(plt, path: Path, point=(2.0, 3.0), radii=(0.5, 0.1)) -> Path:
    """Images of a circle of input changes under F and under its linear model, first two outputs."""
    import numpy as np
    px, py = point
    J = np.array([[2 * px, 1.0], [py, px]])
    base = np.array([px * px + py, px * py])
    theta = np.linspace(0, 2 * math.pi, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for ax, radius in zip(axes, radii):
        h = radius * np.vstack([np.cos(theta), np.sin(theta)])
        linear = base[:, None] + J @ h
        x, y = px + h[0], py + h[1]
        true = np.vstack([x * x + y, x * y])
        ax.plot(linear[0], linear[1], "--", color=RED, linewidth=2.5, label="linear model F(a) + J h (an ellipse)")
        ax.plot(true[0], true[1], "-", color=BLUE, linewidth=2, label="true map F(a + h)")
        ax.plot([base[0]], [base[1]], "o", color="black", markersize=8, zorder=5, label="F(a)")
        ax.set_xlabel("first output F₁ = x² + y", fontsize=11)
        ax.set_ylabel("second output F₂ = xy", fontsize=11)
        ax.set_title(f"circle of input changes with radius {radius:g}", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("The Jacobian sends a small circle of input changes to an ellipse of output changes;\n"
                 "the true map agrees more closely as the circle shrinks", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _gradient_contours(plt, path: Path, point=(3.0, -1.0)) -> Path:
    """Contours of the quadratic objective, the gradient at a point, and slope against direction."""
    import numpy as np
    px, py = point
    gx, gy = 2 * (px - 1), 4 * (py + 2)
    glen = math.hypot(gx, gy)
    value = _q(px, py)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    ax = axes[0]
    xs = np.linspace(-3.5, 5.5, 301)
    ys = np.linspace(-6, 2, 301)
    X, Y = np.meshgrid(xs, ys)
    levels = sorted(set([1, 3, 6, 10, 16, 24, 34]) - {round(value, 6)})
    cs = ax.contour(X, Y, _q(X, Y), levels=levels, colors=GREY, linewidths=0.9)
    ax.clabel(cs, fmt="%.0f", fontsize=8)
    if value > 0:
        ax.contour(X, Y, _q(X, Y), levels=[value], colors="black", linewidths=2.2)
    ax.plot([1], [-2], "x", color="black", markersize=11, markeredgewidth=2.5)
    ax.text(0.75, -2.0, "minimum", ha="right", va="center", fontsize=9)
    scale = 0.25
    if glen > 0:
        ax.annotate("", xy=(px + scale * gx, py + scale * gy), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.8))
        ax.annotate("", xy=(px - scale * gx, py - scale * gy), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.8, linestyle="--"))
        tx, ty = -gy / glen, gx / glen
        ax.plot([px - 1.6 * tx, px + 1.6 * tx], [py - 1.6 * ty, py + 1.6 * ty], ":", color=GREEN, linewidth=2.8)
        ax.text(px + scale * gx + 0.2, py + scale * gy + 0.2, f"gradient ({gx:g}, {gy:g})\n(drawn at 1/4 length)",
                color=RED, fontsize=9, ha="left", va="bottom")
        ax.text(px - scale * gx + 0.25, py - scale * gy - 0.3, "steepest descent\n(dashed)", color=BLUE,
                fontsize=9, ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.text(px + 1.6 * tx, py + 1.6 * ty + 0.1, "tangent to the contour:\nslope 0 (dotted)", color=GREEN,
                fontsize=9, ha="center", va="bottom")
    ax.plot([px], [py], "o", color="black", markersize=9, zorder=5)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_aspect("equal")
    ax.set_title(f"the gradient crosses the contour f = {value:g} (thick) at a right angle", fontsize=11)
    ax = axes[1]
    degrees = np.linspace(0, 360, 361)
    theta = np.radians(degrees)
    slope = gx * np.cos(theta) + gy * np.sin(theta)
    ax.plot(degrees, slope, "-", color="black", linewidth=2.2)
    ax.axhline(0, color=GREY, linewidth=0.8)
    if glen > 0:
        peak = math.degrees(math.atan2(gy, gx)) % 360
        low = (peak + 180) % 360
        ax.plot([peak], [glen], "^", color=RED, markersize=12, label=f"steepest ascent: {glen:.3f} at {peak:.0f}°")
        ax.plot([low], [-glen], "v", color=BLUE, markersize=12, label=f"steepest descent: {-glen:.3f} at {low:.0f}°")
        zeros = [(peak + 90) % 360, (peak + 270) % 360]
        ax.plot(zeros, [0, 0], "s", color=GREEN, markersize=10, label="tangent to the contour: slope 0")
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("direction angle θ in degrees (unit direction (cos θ, sin θ))", fontsize=11)
    ax.set_ylabel("slope of f in that direction, ∇f · v", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title("slope against direction is a cosine wave set by one vector", fontsize=11)
    fig.suptitle(f"f = (x − 1)² + 2(y + 2)² at ({px:g}, {py:g}): one gradient vector gives the slope in every direction",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _units_change_direction(plt, path: Path, factor=100.0, point=(3.0, -1.0)) -> Path:
    """Steepest descent of the same objective with the first input in two different units."""
    import numpy as np
    px, py = point
    gx, gy = 2 * (px - 1), 4 * (py + 2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    half = 2.2
    ax = axes[0]
    xs = np.linspace(px - half, px + half, 241)
    ys = np.linspace(py - half, py + half, 241)
    X, Y = np.meshgrid(xs, ys)
    ax.contour(X, Y, _q(X, Y), levels=[1, 3, 6, 10, 16], colors=GREY, linewidths=0.9)
    n = math.hypot(gx, gy)
    ax.annotate("", xy=(px - 1.5 * gx / n, py - 1.5 * gy / n), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.8))
    ax.plot([px], [py], "o", color="black", markersize=9, zorder=5)
    ax.set_xlabel("x in metres", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_aspect("equal")
    ax.set_title(f"x in metres: gradient ({gx:g}, {gy:g})", fontsize=11)
    ax = axes[1]
    us = np.linspace(px * factor - half, px * factor + half, 241)
    U, Y2 = np.meshgrid(us, ys)
    ax.contour(U, Y2, _q(U / factor, Y2), levels=[1, 3, 6, 10, 16], colors=GREY, linewidths=0.9)
    gu = gx / factor
    n2 = math.hypot(gu, gy)
    ax.annotate("", xy=(px * factor - 1.5 * gu / n2, py - 1.5 * gy / n2), xytext=(px * factor, py),
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.8, linestyle="--"))
    ax.plot([px * factor], [py], "o", color="black", markersize=9, zorder=5)
    ax.set_xlabel(f"u = {factor:g} x  (x in centimetres when the factor is 100)", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False)
    ax.set_title(f"x rescaled by {factor:g}: gradient ({gu:g}, {gy:g})", fontsize=11)
    ax = axes[2]
    ax.contour(X, Y, _q(X, Y), levels=[1, 3, 6, 10, 16], colors=GREY, linewidths=0.9)
    back = (gu / factor, gy)
    n3 = math.hypot(*back)
    ax.annotate("", xy=(px - 1.5 * gx / n, py - 1.5 * gy / n), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.8))
    ax.annotate("", xy=(px - 1.5 * back[0] / n3, py - 1.5 * back[1] / n3), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.8, linestyle="--"))
    ax.plot([px], [py], "o", color="black", markersize=9, zorder=5)
    ax.plot([], [], "-", color=BLUE, linewidth=2.8, label="steepest descent in metre coordinates (solid)")
    ax.plot([], [], "--", color=RED, linewidth=2.8, label="steepest descent in the rescaled coordinates (dashed)")
    ax.legend(fontsize=8.5, loc="upper center")
    ax.set_xlabel("x in metres", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_aspect("equal")
    ax.set_title("both directions in the metre plane", fontsize=11)
    fig.suptitle("The same function at the same physical point: changing an input's unit changes "
                 "which direction is steepest", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 045 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _ball_and_directions(plt, outdir / "045_ball_and_directions.png"),
        _slices(plt, outdir / "045_slices.png"),
        _jacobian_grid(plt, outdir / "045_jacobian_grid.png"),
        _remainder_orders(plt, outdir / "045_remainder_orders.png"),
        _counterexamples(plt, outdir / "045_counterexamples.png"),
        _staircase(plt, outdir / "045_staircase.png"),
        _circle_to_ellipse(plt, outdir / "045_circle_to_ellipse.png"),
        _gradient_contours(plt, outdir / "045_gradient_contours.png"),
        _units_change_direction(plt, outdir / "045_units_change_direction.png"),
    ]
