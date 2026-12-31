"""f017.py -- figures for prereq lesson 017 (trigonometry and radians), step-by-step layer.

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
series also differs by line style or marker, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, RED, GREEN, GREY = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#555555"


def _circle(ax, radius=1.0, **kw):
    import numpy as np
    t = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(radius * np.cos(t), radius * np.sin(t), **kw)


def _axes(ax, lim):
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.axvline(0.0, color=GREY, lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")


def radian_arc(plt, np, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.6))
    r = 2.0
    _circle(a, r, color=GREY, lw=1.2)
    _axes(a, 2.9)
    t = np.linspace(0.0, 1.0, 60)
    a.plot(r * np.cos(t), r * np.sin(t), color=RED, lw=5, solid_capstyle="butt", label="arc of length s = r")
    a.plot([0, r], [0, 0], color=BLUE, lw=3, label="radius r")
    a.plot([0, r * math.cos(1.0)], [0, r * math.sin(1.0)], color=BLUE, lw=3, ls="--", label="radius r, turned")
    tt = np.linspace(0.0, 1.0, 30)
    a.plot(0.6 * np.cos(tt), 0.6 * np.sin(tt), color="black", lw=1.5)
    a.text(0.72, 0.30, "θ = s/r = 1 radian\n(about 57.3 degrees)", fontsize=11)
    a.text(1.0, -0.28, "r", color=BLUE, fontsize=14)
    a.text(2.02, 1.05, "s = r", color=RED, fontsize=14)
    a.set_title("One radian: the arc is as long as the radius", fontsize=12)
    a.set_xlabel("horizontal position (same length unit as r)")
    a.set_ylabel("vertical position")
    a.legend(loc="lower left", fontsize=9)

    _circle(b, 1.0, color=GREY, lw=1.2)
    _axes(b, 1.75)
    marks = [(0, "0"), (30, "π/6"), (45, "π/4"), (60, "π/3"), (90, "π/2"), (120, "2π/3"), (150, "5π/6"),
             (180, "π"), (210, "7π/6"), (270, "3π/2"), (330, "11π/6")]
    for deg, name in marks:
        th = math.radians(deg)
        x, y = math.cos(th), math.sin(th)
        b.plot([0, x], [0, y], color=BLUE, lw=0.8)
        b.plot([x], [y], marker="o", color=BLUE, ms=6)
        b.text(1.36 * x, 1.30 * y, f"{deg}°\n{name}", ha="center", va="center", fontsize=10)
    b.set_title("The same turns named in degrees and in radians\n(full turn = 360° = 2π radians)", fontsize=12)
    b.set_xlabel("horizontal position on a circle of radius 1")
    b.set_ylabel("vertical position")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def unit_circle(plt, np, path):
    fig, ax = plt.subplots(figsize=(7.4, 7.4))
    _circle(ax, 1.0, color=GREY, lw=1.4)
    _axes(ax, 1.45)
    th = 2.0
    x, y = math.cos(th), math.sin(th)
    ax.plot([0, x], [0, y], color="black", lw=2)
    ax.plot([0, x], [0, 0], color=BLUE, lw=5, solid_capstyle="butt", label=f"cos θ = {x:.4f} (horizontal coordinate)")
    ax.plot([x, x], [0, y], color=ORANGE, lw=5, ls=(0, (3, 1)), label=f"sin θ = {y:.4f} (vertical coordinate)")
    ax.plot([x], [y], marker="o", color="black", ms=9)
    ax.plot([1], [0], marker="s", color=GREEN, ms=9, label="start point (1, 0)")
    tt = np.linspace(0.0, th, 60)
    ax.plot(0.3 * np.cos(tt), 0.3 * np.sin(tt), color=RED, lw=2)
    ax.text(0.17, 0.33, "θ = 2 radians", color=RED, fontsize=12)
    ax.text(x - 0.12, y + 0.08, "(cos θ, sin θ)", fontsize=12, ha="center")
    ax.text(-0.17, 0.52, "length 1", fontsize=11, rotation=-65)
    for (qx, qy, name) in [(0.95, 1.15, "quadrant I\ncos +, sin +"), (-0.95, 1.15, "quadrant II\ncos −, sin +"),
                           (-0.95, -1.15, "quadrant III\ncos −, sin −"), (0.95, -1.15, "quadrant IV\ncos +, sin −")]:
        ax.text(qx, qy, name, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", ec=GREY))
    ax.set_title("An angle picks a point on the unit circle;\ncosine and sine are its two coordinates", fontsize=12)
    ax.set_xlabel("horizontal coordinate x")
    ax.set_ylabel("vertical coordinate y")
    ax.legend(loc="lower center", fontsize=9, bbox_to_anchor=(0.5, 0.22))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def special_triangles(plt, np, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.4))
    h = math.sqrt(3.0)
    a.plot([0, 2, 1, 0], [0, 0, h, 0], color=GREY, lw=1.5, ls=":")
    a.plot([1, 2, 1, 1], [0, 0, h, 0], color=BLUE, lw=3)
    a.plot([1, 1], [0, h], color=RED, lw=3, ls="--")
    a.text(1.5, -0.16, "1", fontsize=14, ha="center")
    a.text(0.5, -0.16, "1", fontsize=14, ha="center", color=GREY)
    a.text(1.62, 0.95, "2", fontsize=14)
    a.text(0.28, 0.95, "2", fontsize=14, color=GREY)
    a.text(0.62, 0.55, "√3", fontsize=14, color=RED)
    a.text(1.62, 0.07, "60° = π/3", fontsize=11)
    a.text(1.07, 1.12, "30°\n= π/6", fontsize=11)
    a.plot([1, 1.12, 1.12], [0.12, 0.12, 0], color="black", lw=1)
    a.set_xlim(-0.3, 2.6)
    a.set_ylim(-0.4, 2.0)
    a.set_aspect("equal")
    a.set_title("Half of an equilateral triangle of side 2:\nsides 1, √3, 2 and angles 30°, 60°, 90°", fontsize=12)
    a.set_xlabel("horizontal length")
    a.set_ylabel("vertical length")

    b.plot([0, 1, 1, 0], [0, 0, 1, 0], color=BLUE, lw=3)
    b.plot([0, 1, 1], [0, 0, 1], color=BLUE, lw=3)
    b.plot([0, 0, 1], [0, 1, 1], color=GREY, lw=1.5, ls=":")
    b.text(0.5, -0.1, "1", fontsize=14, ha="center")
    b.text(1.04, 0.5, "1", fontsize=14)
    b.text(0.36, 0.56, "√2", fontsize=14)
    b.text(0.17, 0.035, "45° = π/4", fontsize=11)
    b.text(0.80, 0.70, "45°", fontsize=11)
    b.plot([0.92, 0.92, 1], [0, 0.08, 0.08], color="black", lw=1)
    b.set_xlim(-0.25, 1.5)
    b.set_ylim(-0.25, 1.25)
    b.set_aspect("equal")
    b.set_title("Half of a square of side 1:\nsides 1, 1, √2 and angles 45°, 45°, 90°", fontsize=12)
    b.set_xlabel("horizontal length")
    b.set_ylabel("vertical length")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _arrow(ax, x0, y0, x1, y1, color, ls="-", lw=2.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=18))


def angle_addition(plt, np, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 6.0))
    al = 0.6
    _circle(a, 1.0, color=GREY, lw=1.0)
    _axes(a, 1.5)
    _arrow(a, 0, 0, 1, 0, GREY, ls=":")
    _arrow(a, 0, 0, 0, 1, GREY, ls=":")
    _arrow(a, 0, 0, math.cos(al), math.sin(al), BLUE)
    _arrow(a, 0, 0, -math.sin(al), math.cos(al), ORANGE, ls="--")
    a.text(1.03, -0.13, "(1, 0)", fontsize=11, color=GREY)
    a.text(0.04, 1.05, "(0, 1)", fontsize=11, color=GREY)
    a.text(math.cos(al) - 0.02, math.sin(al) + 0.08, "(cos α, sin α)", fontsize=11, color=BLUE)
    a.text(-math.sin(al) - 0.75, math.cos(al) + 0.07, "(−sin α, cos α)", fontsize=11, color=ORANGE)
    tt = np.linspace(0, al, 30)
    a.plot(0.4 * np.cos(tt), 0.4 * np.sin(tt), color=RED, lw=2)
    a.text(0.43, 0.10, "α", color=RED, fontsize=14)
    tt2 = np.linspace(math.pi / 2, math.pi / 2 + al, 30)
    a.plot(0.4 * np.cos(tt2), 0.4 * np.sin(tt2), color=RED, lw=2)
    a.text(-0.17, 0.45, "α", color=RED, fontsize=14)
    a.set_title("Turning by α sends the two unit directions here\n(solid: old horizontal; dashed: old vertical)", fontsize=12)
    a.set_xlabel("horizontal coordinate")
    a.set_ylabel("vertical coordinate")

    be = 0.5
    _circle(b, 1.0, color=GREY, lw=1.0)
    _axes(b, 1.5)
    _arrow(b, 0, 0, 1, 0, GREY, ls=":")
    _arrow(b, 0, 0, math.cos(be), math.sin(be), GREEN, ls="--")
    _arrow(b, 0, 0, math.cos(al + be), math.sin(al + be), BLUE)
    b.text(math.cos(be) + 0.03, math.sin(be) - 0.02, "(cos β, sin β)", fontsize=11, color=GREEN)
    b.text(math.cos(al + be) - 0.25, math.sin(al + be) + 0.07, "(cos(α+β), sin(α+β))", fontsize=11, color=BLUE)
    t1 = np.linspace(0, be, 30)
    b.plot(0.45 * np.cos(t1), 0.45 * np.sin(t1), color=GREEN, lw=2)
    b.text(0.48, 0.08, "β", color=GREEN, fontsize=14)
    t2 = np.linspace(be, al + be, 30)
    b.plot(0.6 * np.cos(t2), 0.6 * np.sin(t2), color=RED, lw=2)
    b.text(0.44, 0.50, "α", color=RED, fontsize=14)
    b.set_title("Turn by β (dashed), then by α (solid):\nthe result is one turn by α + β", fontsize=12)
    b.set_xlabel("horizontal coordinate")
    b.set_ylabel("vertical coordinate")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def arcsin_branch(plt, np, path):
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    t = np.linspace(-2 * np.pi, 3 * np.pi, 1200)
    ax.plot(t, np.sin(t), color=GREY, lw=1.5, label="sin θ for all θ")
    tr = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax.plot(tr, np.sin(tr), color=BLUE, lw=5, label="sin θ restricted to [−π/2, π/2] (one-to-one)")
    ax.axhline(0.5, color=RED, lw=1.5, ls="--", label="height 1/2")
    sols = []
    for k in (-1, 0, 1):
        sols += [math.pi / 6 + 2 * k * math.pi, 5 * math.pi / 6 + 2 * k * math.pi]
    others = [s for s in sols if abs(s - math.pi / 6) > 1e-9]
    ax.plot(others, [0.5] * len(others), ls="none", marker="o", mfc="white", mec=RED, mew=2, ms=10,
            label="other angles with sine 1/2")
    ax.plot([math.pi / 6], [0.5], ls="none", marker="*", color=RED, ms=20, label="arcsin(1/2) = π/6, the principal angle")
    ax.axvspan(-np.pi / 2, np.pi / 2, color=BLUE, alpha=0.08)
    ticks = [-2 * np.pi, -3 * np.pi / 2, -np.pi, -np.pi / 2, 0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi, 5 * np.pi / 2, 3 * np.pi]
    names = ["−2π", "−3π/2", "−π", "−π/2", "0", "π/2", "π", "3π/2", "2π", "5π/2", "3π"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(-1.3, 1.95)
    ax.set_xlabel("angle θ in radians")
    ax.set_ylabel("sin θ")
    ax.set_title("Many angles share the sine 1/2; arcsine returns only the one in [−π/2, π/2]", fontsize=12)
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def wave_parameters(plt, np, path):
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    t = np.linspace(0.0, 3.0, 1200)
    f = 3 * np.sin(2 * np.pi * t) + 1
    ax.plot(t, f, color=BLUE, lw=2.5, label="f(t) = 3 sin(2πt) + 1")
    ax.axhline(1.0, color=GREY, lw=1.5, ls="--", label="center c = 1")
    ax.axhline(4.0, color=GREY, lw=0.8, ls=":")
    ax.axhline(-2.0, color=GREY, lw=0.8, ls=":")
    ti = np.arange(0, 4)
    ax.plot(ti, 3 * np.sin(2 * np.pi * ti) + 1, ls="none", marker="s", color=RED, ms=10,
            label="samples at whole seconds: all equal 1")
    ax.annotate("", xy=(0.25, 4.0), xytext=(0.25, 1.0), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
    ax.text(0.30, 2.3, "amplitude |A| = 3", color="black", fontsize=11,
            bbox=dict(boxstyle="round", fc="white", ec=GREY))
    ax.annotate("", xy=(1.25, 4.35), xytext=(0.25, 4.35), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2))
    ax.text(0.42, 4.5, "period T = 2π/|ω| = 1 second", fontsize=11)
    ax.text(3.03, 3.9, "top 4", fontsize=10)
    ax.text(3.03, -2.1, "bottom −2", fontsize=10)
    ax.set_xlim(-0.1, 3.45)
    ax.set_ylim(-2.8, 5.4)
    ax.set_xlabel("time t in seconds")
    ax.set_ylabel("f(t)")
    ax.set_title("Amplitude, center and period of one wave; whole-second samples hide the oscillation", fontsize=12)
    ax.legend(loc="lower left", fontsize=9, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def positional_pairs(plt, np, path):
    """The (sin, cos) pairs of the tiny positional table (D = 4) as points on the unit circle."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.3), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    div = np.exp(np.arange(0, 4, 2) * (-math.log(10000.0) / 4))
    for j, ax in enumerate(axes[:2]):
        _circle(ax, 1.0, color=GREY, lw=1.0)
        _axes(ax, 1.4)
        for p in range(8):
            ang = p * div[j]
            s, c = math.sin(ang), math.cos(ang)
            ax.plot([0, s], [0, c], color=BLUE, lw=0.8)
            ax.plot([s], [c], marker="o", color=BLUE, ms=7)
            if j == 0:
                ax.text(1.18 * s, 1.18 * c, str(p), ha="center", va="center", fontsize=11)
        if j == 1:
            ax.text(0.10, 1.12, "positions 0 to 7\n(0.01 radian apart)", fontsize=10, ha="center")
        ax.set_xlabel(f"column {2 * j}: sin(pos × {div[j]:g})")
        ax.set_ylabel(f"column {2 * j + 1}: cos(pos × {div[j]:g})")
        ax.set_title(f"Pair {j}: one step turns the point by {div[j]:g} radian", fontsize=11)
    ax = axes[2]
    pos = np.arange(0, 16)
    fine = np.linspace(0, 15, 600)
    ax.plot(fine, np.sin(fine * div[0]), color=BLUE, lw=1.2)
    ax.plot(pos, np.sin(pos * div[0]), ls="none", marker="o", color=BLUE, ms=6, label="column 0: sin(pos)")
    ax.plot(fine, np.sin(fine * div[1]), color=RED, lw=1.2, ls="--")
    ax.plot(pos, np.sin(pos * div[1]), ls="none", marker="s", color=RED, ms=6, label="column 2: sin(pos/100)")
    ax.set_xlabel("position pos (whole numbers are the table rows)")
    ax.set_ylabel("value stored in the table")
    ax.set_title("The same two sine columns as waves along the position axis", fontsize=11)
    ax.set_ylim(-1.6, 1.15)
    ax.legend(loc="lower left", fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.suptitle("The positional table of code/transformer.py (D = 4): each (sin, cos) pair is a point on the unit circle",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("017_radian_arc.png", radian_arc),
        ("017_unit_circle.png", unit_circle),
        ("017_special_triangles.png", special_triangles),
        ("017_angle_addition.png", angle_addition),
        ("017_arcsin_branch.png", arcsin_branch),
        ("017_wave_parameters.png", wave_parameters),
        ("017_positional_pairs.png", positional_pairs),
    ]
    paths = []
    for name, fn in jobs:
        path = outdir / name
        fn(plt, np, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
