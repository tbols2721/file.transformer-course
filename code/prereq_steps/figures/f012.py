"""f012.py -- figures for prereq lesson 012 (simultaneous equations and identifiability).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
series also differs by line style or marker, so no information is carried by colour alone.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, RED, BLACK, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#000000", "#666666"


def solve_2x2(a, b, r, c, d, s):
    """Exact solution of ax + by = r, cx + dy = s when ad - bc is not zero."""
    det = Fraction(a) * d - Fraction(b) * c
    return (Fraction(r) * d - Fraction(b) * s) / det, (Fraction(a) * s - Fraction(c) * r) / det


def amplification_rows():
    """(gap e, |change in y| / original unscaled delta, determinant, determinant after scaling both equations by 1000).

    System: x + y = 2 and x + (1 + e) y = 2 + e; the second right side is then raised by delta = 1/1000.
    """
    delta = Fraction(1, 1000)
    rows = []
    for k in range(0, 7):
        e = Fraction(1, 10**k)
        _, y0 = solve_2x2(1, 1, 2, 1, 1 + e, 2 + e)
        _, y1 = solve_2x2(1, 1, 2, 1, 1 + e, 2 + e + delta)
        _, y1_scaled = solve_2x2(1000, 1000, 2000, 1000, 1000 * (1 + e), 1000 * (2 + e + delta))
        det = 1 * (1 + e) - 1 * 1
        rows.append((e, abs(y1 - y0) / delta, det, det * 1000 * 1000, abs(y1_scaled - y0) / delta))
    return rows


def _line_y(a, b, r, xs):
    """y values of the line ax + by = r (b must not be zero)."""
    return (r - a * xs) / b


def _two_lines(plt, np, outdir: Path) -> Path:
    xs = np.linspace(-0.5, 7.5, 50)
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.plot(xs, _line_y(1, 1, 7, xs), color=BLUE, linewidth=2.5, label="x + y = 7")
    ax.plot(xs, _line_y(2, 1, 11, xs), color=ORANGE, linewidth=2.5, linestyle="--", label="2x + y = 11")
    ax.plot([4], [3], "o", color=RED, markersize=13, markeredgecolor=BLACK, zorder=5)
    ax.plot([2], [5], "s", color=GREEN, markersize=11, markeredgecolor=BLACK, zorder=5)
    ax.annotate("(4, 3): on both lines\n4 + 3 = 7 and 8 + 3 = 11\nthe solution of the system", (4, 3), xytext=(4.6, 5.2), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("(2, 5): on the solid line only\n2 + 5 = 7 but 4 + 5 = 9, not 11", (2, 5), xytext=(-0.3, 1.2), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(-0.5, 9)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_xticks(range(0, 8))
    ax.set_yticks(range(0, 10))
    ax.grid(True, alpha=0.3)
    ax.set_title("Each equation is a line; the solution of the system is the shared point", fontsize=12)
    ax.legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    path = outdir / "012_two_lines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _elimination(plt, np, outdir: Path) -> Path:
    xs = np.linspace(-0.5, 7.5, 50)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    ax = axes[0]
    ax.plot(xs, _line_y(1, 1, 7, xs), color=BLUE, linewidth=2.5, label="first: x + y = 7")
    ax.plot(xs, _line_y(2, 1, 11, xs), color=ORANGE, linewidth=2.5, linestyle="--", label="second: 2x + y = 11")
    ax.set_title("Before: the original system", fontsize=12)
    ax = axes[1]
    ax.plot(xs, _line_y(1, 1, 7, xs), color=BLUE, linewidth=2.5, label="first, kept: x + y = 7")
    ax.plot([4, 4], [-0.5, 9], color=GREEN, linewidth=2.5, linestyle=":", label="new second = second − first: x = 4")
    ax.plot(xs, _line_y(2, 1, 11, xs), color=ORANGE, linewidth=1.2, linestyle="--", alpha=0.5, label="old second (replaced)")
    ax.set_title("After: one line was replaced, the shared point was not moved", fontsize=12)
    for ax in axes:
        ax.plot([4], [3], "o", color=RED, markersize=13, markeredgecolor=BLACK, zorder=5, label="solution (4, 3)")
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 9)
        ax.set_xlabel("x", fontsize=12)
        ax.set_xticks(range(0, 8))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc="upper right")
    axes[0].set_ylabel("y", fontsize=12)
    fig.tight_layout()
    path = outdir / "012_elimination.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _three_cases(plt, np, outdir: Path) -> Path:
    xs = np.linspace(-1, 5, 50)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True)
    cases = [
        ("One solution\nx + y = 3 and x − y = 1  (D = −2)", (1, -1, 1), "x − y = 1"),
        ("Infinitely many solutions\nx + y = 3 and 2x + 2y = 6  (D = 0)", (2, 2, 6), "2x + 2y = 6 (the same line)"),
        ("No solution\nx + y = 3 and 2x + 2y = 7  (D = 0)", (2, 2, 7), "2x + 2y = 7 (parallel)"),
    ]
    for ax, (title, (c, d, s), label) in zip(axes, cases):
        ax.plot(xs, _line_y(1, 1, 3, xs), color=BLUE, linewidth=5, alpha=0.55, label="x + y = 3")
        ax.plot(xs, _line_y(c, d, s, xs), color=ORANGE, linewidth=2, linestyle="--", label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-1, 5)
        ax.set_ylim(-1.5, 5)
        ax.set_xlabel("x", fontsize=12)
        ax.grid(True, alpha=0.3)
    axes[0].plot([2], [1], "o", color=RED, markersize=12, markeredgecolor=BLACK, zorder=5, label="the one shared point (2, 1)")
    axes[1].plot([0, 1.5, 3], [3, 1.5, 0], "o", color=RED, markersize=9, markeredgecolor=BLACK, zorder=5,
                 label="three of the shared points (t, 3 − t)")
    axes[2].annotate("the gap never closes:\nno shared point", (2.2, 1.05), xytext=(-0.8, -1.1), fontsize=10,
                     arrowprops=dict(arrowstyle="->", color=BLACK))
    for ax in axes:
        ax.legend(fontsize=9, loc="upper right")
    axes[0].set_ylabel("y", fontsize=12)
    fig.suptitle("Two equations in two unknowns: the three possible outcomes", fontsize=13)
    fig.tight_layout()
    path = outdir / "012_three_cases.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sensitivity(plt, np, outdir: Path) -> Path:
    """The same shift of one right side moves the shared point a little (left) or a lot (right)."""
    xs = np.linspace(-1, 3, 50)
    shift = Fraction(1, 5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    systems = [
        ("Different directions: x + y = 2 and x − y = 0", (1, -1, Fraction(0)), "x − y = 0", "x − y = 0.2"),
        ("Nearly the same direction: x + y = 2 and x + 1.2y = 2.2", (1, Fraction(6, 5), Fraction(11, 5)), "x + 1.2y = 2.2", "x + 1.2y = 2.4"),
    ]
    for ax, (title, (c, d, s), label, label_shifted) in zip(axes, systems):
        before = solve_2x2(1, 1, 2, c, d, s)
        after = solve_2x2(1, 1, 2, c, d, s + shift)
        ax.plot(xs, _line_y(1, 1, 2, xs), color=BLUE, linewidth=2.5, label="x + y = 2 (not changed)")
        ax.plot(xs, _line_y(float(c), float(d), float(s), xs), color=ORANGE, linewidth=2.2, linestyle="--", label=label)
        ax.plot(xs, _line_y(float(c), float(d), float(s + shift), xs), color=GREEN, linewidth=2.2, linestyle=":",
                label=label_shifted + " (right side + 0.2)")
        ax.plot([float(before[0])], [float(before[1])], "o", color=RED, markersize=12, markeredgecolor=BLACK, zorder=5,
                label=f"solution before: ({float(before[0]):g}, {float(before[1]):g})")
        ax.plot([float(after[0])], [float(after[1])], "s", color=BLACK, markersize=10, markerfacecolor="white",
                markeredgewidth=2, zorder=5, label=f"solution after: ({float(after[0]):g}, {float(after[1]):g})")
        ax.annotate("", xy=(float(after[0]), float(after[1])), xytext=(float(before[0]), float(before[1])),
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=2))
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-1, 3)
        ax.set_ylim(-1, 3.6)
        ax.set_xlabel("x", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")
    axes[0].set_ylabel("y", fontsize=12)
    fig.suptitle("The same change of 0.2 in one right side: a small move or a large move of the solution", fontsize=12)
    fig.tight_layout()
    path = outdir / "012_sensitivity.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _amplification(plt, np, outdir: Path) -> Path:
    rows = amplification_rows()
    gaps = [float(r[0]) for r in rows]
    amp = [float(r[1]) for r in rows]
    amp_scaled = [float(r[4]) for r in rows]
    det = [float(r[2]) for r in rows]
    det_scaled = [float(r[3]) for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    ax1.loglog(gaps, amp, "o", color=BLUE, markersize=13, markerfacecolor="none", markeredgewidth=2,
               label="equations as written")
    ax1.loglog(gaps, amp_scaled, "x", color=RED, markersize=9, markeredgewidth=2, label="both equations multiplied by 1000")
    ax1.loglog(gaps, [1 / g for g in gaps], color=GREY, linestyle=":", linewidth=1.5, label="the line 1/e")
    ax1.invert_xaxis()
    ax1.set_xlabel("gap e between the two y coefficients (shrinks to the right)", fontsize=11)
    ax1.set_ylabel("change in y / original unscaled change δ", fontsize=11)
    ax1.set_title("Response per original measurement unit\ndoes not change when equations are rescaled", fontsize=11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=10, loc="upper left")
    ax2.loglog(gaps, det, "o", color=BLUE, markersize=13, markerfacecolor="none", markeredgewidth=2, label="D, equations as written")
    ax2.loglog(gaps, det_scaled, "x", color=RED, markersize=9, markeredgewidth=2, label="D, both equations multiplied by 1000")
    ax2.invert_xaxis()
    ax2.set_xlabel("gap e between the two y coefficients (shrinks to the right)", fontsize=11)
    ax2.set_ylabel("determinant D = ad − bc", fontsize=11)
    ax2.set_title("The determinant changes by a factor of 1,000,000\nwhen the equations are rescaled", fontsize=11)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    path = outdir / "012_amplification.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [f(plt, np, outdir) for f in (_two_lines, _elimination, _three_cases, _sensitivity, _amplification)]
