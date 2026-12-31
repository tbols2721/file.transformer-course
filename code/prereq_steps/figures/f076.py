"""f076.py -- figures for prereq lesson 076 (power, inverse and Rayleigh quotient iteration).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.

Every drawing function takes its numbers as arguments with the lesson's values as defaults, so the
companion notebook can call the same code with numbers the reader has changed.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"

A2 = ((2.0, 1.0), (1.0, 2.0))          # the lesson's 2 by 2 matrix: eigenvalues 3 and 1


def _matvec(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]


def _unit(x):
    n = math.sqrt(sum(v * v for v in x))
    return [v / n for v in x]


def power_directions(plt, outdir: Path, matrix=A2, start=(1.0, 0.0), steps=4) -> Path:
    """Unit vectors x_0 ... x_steps of power iteration drawn as arrows, with the two eigen-directions."""
    import numpy as np

    values, vectors = np.linalg.eigh(np.array(matrix))
    order = np.argsort(-np.abs(values))
    top, other = vectors[:, order[0]], vectors[:, order[1]]
    if top[0] + top[1] < 0:
        top = -top
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.plot([-1.35 * top[0], 1.35 * top[0]], [-1.35 * top[1], 1.35 * top[1]], "--", color=GREY, lw=1.6,
            label=f"top eigen-direction (eigenvalue {values[order[0]]:.3g})")
    ax.plot([-1.35 * other[0], 1.35 * other[0]], [-1.35 * other[1], 1.35 * other[1]], ":", color=GREY, lw=1.6,
            label=f"other eigen-direction (eigenvalue {values[order[1]]:.3g})")
    circle = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 361)]
    ax.plot([c[0] for c in circle], [c[1] for c in circle], color="#bbbbbb", lw=1.0)
    colours = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]
    styles = ["-", "--", "-.", ":", "-", "--"]
    x = _unit(list(start))
    for k in range(steps + 1):
        angle = math.degrees(math.atan2(x[1], x[0]))
        colour = colours[k % len(colours)]
        ax.annotate("", xy=(x[0], x[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.4, linestyle=styles[k % len(styles)],
                                    shrinkA=0, shrinkB=0, mutation_scale=18))
        ax.plot([], [], color=colour, lw=2.4, linestyle=styles[k % len(styles)],
                label=f"x_{k}: angle {angle:.2f} degrees")
        radius = 1.12 + 0.10 * max(0, k - 2)          # push late labels outward so they do not overlap
        ax.text(radius * x[0], radius * x[1], f"k={k}", color=colour, fontsize=12, ha="center", va="center",
                fontweight="bold")
        x = _unit(_matvec(matrix, x))
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.75, 1.35)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("first component")
    ax.set_ylabel("second component")
    ax.legend(loc="lower right", fontsize=10.5)
    ax.set_title("Each multiplication by A turns the unit vector toward the top eigen-direction;\n"
                 "the remaining angle shrinks by about the same factor every step", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "076_power_directions.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _tangents_3x3(steps):
    """Exact-coordinate tangents for the lesson's 3 by 3 matrix (eigenvalues 5, 3, 1), start e1."""
    c = [Fraction(2, 3), Fraction(-2, 3), Fraction(1, 3)]
    lam = [5, 3, 1]
    out = []
    for k in range(steps + 1):
        coords = [c[j] * lam[j] ** k for j in range(3)]
        out.append(math.sqrt(float(coords[1] ** 2 + coords[2] ** 2)) / float(abs(coords[0])))
    return out


def error_ratio_log(plt, outdir: Path, steps=10) -> Path:
    """Tangent of the angle to the top eigenvector against the step, on a log axis, with the predicted line."""
    ks = list(range(steps + 1))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

    ax = axes[0]
    x = [1.0, 0.0]
    measured = []
    for k in ks:
        measured.append(abs(x[0] - x[1]) / abs(x[0] + x[1]))
        x = _unit(_matvec(A2, x))
    ax.semilogy(ks, [(1 / 3) ** k for k in ks], "-", color=GREY, lw=1.8, label="predicted: t_0 (1/3)^k")
    ax.semilogy(ks, measured, "o", color=BLUE, ms=9, label="measured tangent t_k")
    ax.set_title("2 by 2, eigenvalues 3 and 1:\nthe measured points lie on the predicted line", fontsize=12)

    ax = axes[1]
    measured = _tangents_3x3(steps)
    ax.semilogy(ks, [measured[0] * 0.6 ** k for k in ks], "-", color=GREY, lw=1.8,
                label="upper bound: t_0 (3/5)^k")
    ax.semilogy(ks, measured, "s", color=RED, ms=8, label="measured tangent t_k")
    ax.set_title("3 by 3, eigenvalues 5, 3 and 1:\nbelow the bound, then parallel to it (bound slope log10(3/5))",
                 fontsize=12)
    for ax in axes:
        ax.set_xlabel("step k (number of multiplications by A)")
        ax.set_ylabel("tangent of the angle to the top eigenvector (log scale)")
        ax.set_xticks(ks)
        ax.grid(True, which="both", color="#dddddd", lw=0.6)
        ax.legend(loc="upper right", fontsize=11)
    fig.suptitle("On a log axis a constant shrink factor per step is a straight line; "
                 "its base-10 log slope is log10(q), where q is the shrink factor", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "076_error_ratio_log.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def missing_component_trace(steps=56, turn=0.3):
    """Float power iteration started on the eigenvector for 1 of a matrix with eigenvalues 3 and 1."""
    c, s = math.cos(turn), math.sin(turn)
    B = [[3 * c * c + s * s, 2 * c * s], [2 * c * s, 3 * s * s + c * c]]
    x = [-s, c]
    rhos, alongs = [], []
    for _ in range(steps + 1):
        y = _matvec(B, x)
        rhos.append((x[0] * y[0] + x[1] * y[1]) / (x[0] * x[0] + x[1] * x[1]))
        alongs.append(abs(x[0] * c + x[1] * s))
        x = _unit(y)
    return rhos, alongs


def failure_cases(plt, outdir: Path) -> Path:
    """Left: a missing top component, exact and in floats. Right: equal sizes against a small gap."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8))
    rhos, alongs = missing_component_trace()
    ks = list(range(len(rhos)))

    ax = axes[0]
    ax.plot(ks, rhos, "o-", color=RED, ms=4, lw=1.4, label="floats")
    ax.plot(ks, [1.0] * len(ks), "--", color=BLUE, lw=2.0, label="exact arithmetic")
    ax.axhline(3.0, color=GREY, lw=1.0, ls=":")
    ax.text(1, 2.86, "top eigenvalue 3", color=GREY, fontsize=10.5)
    ax.set_xlabel("step k")
    ax.set_ylabel("Rayleigh quotient")
    ax.set_title("Start with no top component:\nexact stays at eigenvalue 1; floats leave after about 30 steps",
                 fontsize=11.5)
    ax.legend(loc="center left", fontsize=10)
    ax.grid(True, color="#dddddd", lw=0.6)

    ax = axes[1]
    positive = [(k, a) for k, a in zip(ks, alongs) if a > 0]
    ax.semilogy([p[0] for p in positive], [p[1] for p in positive], "o", color=RED, ms=4,
                label="floats: size of the top component")
    k0, a0 = positive[2]
    ax.semilogy([k for k in ks if k >= k0 and a0 * 3.0 ** (k - k0) <= 1.0],
                [a0 * 3.0 ** (k - k0) for k in ks if k >= k0 and a0 * 3.0 ** (k - k0) <= 1.0],
                "-", color=GREY, lw=1.5, label="growth by the factor 3 per step")
    ax.set_xlabel("step k")
    ax.set_ylabel("|top component of x_k| (log scale)")
    ax.set_title("Why: rounding plants a component near 1e-16,\nand every step multiplies it by 3",
                 fontsize=11.5)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, which="both", color="#dddddd", lw=0.6)

    ax = axes[2]
    for q, colour, marker, label in ((-1.0, RED, "o", "diag(1, −1): equal sizes, never settles"),
                                     (-0.9, BLUE, "s", "diag(1, −0.9): ratio 0.9, settles slowly")):
        x = _unit([1.0, 1.0])
        angles = []
        for _ in range(31):
            angles.append(math.degrees(math.atan2(x[1], x[0])))
            x = _unit([x[0], q * x[1]])
        ax.plot(range(31), angles, marker + "-", color=colour, ms=5, lw=1.0, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(-95, 55)
    ax.set_xlabel("step k")
    ax.set_ylabel("angle of x_k from the first axis (degrees)")
    ax.set_title("Eigenvalues 1 and -1: this start alternates for ever.\nA small gap: the swing dies out slowly",
                 fontsize=11.5)
    ax.legend(loc="lower center", fontsize=10)
    ax.grid(True, color="#dddddd", lw=0.6)
    fig.tight_layout()
    path = outdir / "076_failure_cases.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def rayleigh_squared(plt, outdir: Path, steps=8) -> Path:
    """The line error t_k and the eigenvalue error 3 - rho_k on one log axis: the second falls twice as fast."""
    ks = list(range(steps + 1))
    x = [Fraction(1), Fraction(0)]
    tangents, errors = [], []
    for _ in ks:
        Ax = [2 * x[0] + x[1], x[0] + 2 * x[1]]
        rho = (x[0] * Ax[0] + x[1] * Ax[1]) / (x[0] * x[0] + x[1] * x[1])
        tangents.append(float(abs(x[0] - x[1]) / (x[0] + x[1])))
        errors.append(float(3 - rho))
        x = Ax
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.semilogy(ks, tangents, "o-", color=BLUE, ms=8, lw=1.6, label="direction error: tangent t_k = (1/3)^k")
    ax.semilogy(ks, errors, "s--", color=RED, ms=8, lw=1.6, label="eigenvalue error: 3 − Rayleigh quotient")
    ax.semilogy(ks, [2 * t * t for t in tangents], ":", color=GREY, lw=1.8, label="2 t_k² (the bound D t², D = 2)")
    ax.set_xlabel("step k")
    ax.set_ylabel("error (log scale)")
    ax.set_xticks(ks)
    ax.grid(True, which="both", color="#dddddd", lw=0.6)
    ax.legend(loc="lower left", fontsize=11)
    ax.set_title("The Rayleigh quotient's error is about the SQUARE of the direction error:\n"
                 "its line on the log axis is twice as steep", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "076_rayleigh_squared.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def three_method_errors(start=(3, 1), shift=Fraction(11, 4), steps=8):
    """Exact tangents to the line through (1, 1) for power, fixed-shift inverse and Rayleigh quotient iteration.

    The matrix is [[2, 1], [1, 2]]. Rayleigh quotient iteration stops when its tangent is below 1e-60.
    """
    def tangent(v):
        return abs(v[0] - v[1]) / abs(v[0] + v[1])

    def solve(sig, v):
        a, b = 2 - sig, Fraction(1)
        det = a * a - b * b
        return [(a * v[0] - b * v[1]) / det, (-b * v[0] + a * v[1]) / det]

    x0 = [Fraction(start[0]), Fraction(start[1])]
    power, inverse, rqi = [], [], []
    p, i, r = list(x0), list(x0), list(x0)
    for _ in range(steps + 1):
        power.append(float(tangent(p)))
        inverse.append(float(tangent(i)))
        p = [2 * p[0] + p[1], p[0] + 2 * p[1]]
        i = solve(shift, i)
    for _ in range(steps + 1):
        t = tangent(r)
        rqi.append(float(t))
        if t < Fraction(1, 10 ** 60) or t == 0:
            break
        rho = (r[0] * (2 * r[0] + r[1]) + r[1] * (r[0] + 2 * r[1])) / (r[0] * r[0] + r[1] * r[1])
        if (2 - rho) ** 2 == 1:
            break
        r = solve(rho, r)
    return power, inverse, rqi


def three_methods(plt, outdir: Path, start=(3, 1), shift=Fraction(11, 4), steps=8) -> Path:
    """Error against step for the three iterations on one log axis."""
    power, inverse, rqi = three_method_errors(start, shift, steps)
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.semilogy(range(len(power)), power, "o-", color=BLUE, ms=8, lw=1.6,
                label="power iteration: ×1/3 per step (straight line)")
    ax.semilogy(range(len(inverse)), inverse, "s--", color=ORANGE, ms=8, lw=1.6,
                label=f"inverse iteration, fixed shift {float(shift):g}: ×1/7 per step (steeper straight line)")
    shown = [(k, t) for k, t in enumerate(rqi) if t > 1e-30]
    ax.semilogy([p[0] for p in shown], [p[1] for p in shown], "^-.", color=RED, ms=10, lw=1.6,
                label="Rayleigh quotient iteration: error is CUBED each step (curves downward)")
    ax.axhline(2.2e-16, color=GREY, lw=1.2, ls=":")
    ax.text(len(power) - 1, 5e-16, "machine epsilon near 1 ≈ 2.2e-16 (reference, not an error floor)", color=GREY, fontsize=10.5,
            ha="right")
    ax.set_ylim(1e-30, 3)
    ax.set_xlabel("step k")
    ax.set_ylabel("tangent of the angle to the top eigenvector (log scale)")
    ax.set_xticks(range(len(power)))
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="lower left", fontsize=10.5)
    ax.set_title("Same matrix, same start (3, 1): two straight lines and one curve.\n"
                 "The RQI curve uses exact fractions; the dotted line is a scale reference",
                 fontsize=12.5)
    fig.tight_layout()
    path = outdir / "076_three_methods.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def lr_stability(plt, outdir: Path, factors=(0.9, 1.0, 1.05), steps=40) -> Path:
    """Gradient descent on f(w) = 1/2 w^T H w with H = [[2, 1], [1, 2]] at steps near 2 / lambda_max."""
    lam_max = 3.0
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    styles = [("o-", BLUE), ("s--", ORANGE), ("^-.", RED), ("d:", GREEN)]
    for (style, colour), factor in zip(styles, factors):
        lr = factor * 2.0 / lam_max
        w = [1.0, 0.5]
        losses = []
        for _ in range(steps + 1):
            Hw = _matvec(A2, w)
            losses.append(0.5 * (w[0] * Hw[0] + w[1] * Hw[1]))
            w = [w[0] - lr * Hw[0], w[1] - lr * Hw[1]]
        ax.semilogy(range(steps + 1), losses, style, color=colour, ms=5, lw=1.3,
                    label=f"learning rate = {factor:g} × 2/λ_max = {lr:.4f}")
    ax.set_xlabel("gradient-descent step")
    ax.set_ylabel("loss f(w) (log scale)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="lower left", fontsize=11)
    ax.set_title("Positive-definite quadratic: 0 < learning rate < 2/λ_max contracts every direction;\n"
                 "below it the loss falls, at it the loss stalls, above it the loss grows", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "076_lr_stability.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [power_directions(plt, outdir), error_ratio_log(plt, outdir), failure_cases(plt, outdir),
            rayleigh_squared(plt, outdir), three_methods(plt, outdir), lr_stability(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
