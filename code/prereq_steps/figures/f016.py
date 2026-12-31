"""f016.py -- figures for prereq lesson 016 (geometry, distance and similarity).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"      # Okabe-Ito colour-blind-safe palette
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
SKY = "#56B4E9"
GREY = "#555555"


def _area_grid(plt, outdir: Path) -> Path:
    from matplotlib.patches import Polygon, Rectangle
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), layout="constrained")
    ax = axes[0]
    n = 0
    for row in range(3):
        for col in range(4):
            n += 1
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=SKY, edgecolor="black"))
            ax.text(col + 0.5, row + 0.5, str(n), ha="center", va="center", fontsize=12)
    ax.plot([0, 4, 4, 0, 0], [0, 0, 3, 3, 0], color=VERMILION, linewidth=4)
    ax.text(2, -0.35, "4 cm", ha="center", va="top", fontsize=12, color=VERMILION)
    ax.text(4.15, 1.5, "3 cm", ha="left", va="center", fontsize=12, color=VERMILION)
    ax.text(2, 3.2, "4 cm", ha="center", va="bottom", fontsize=12, color=VERMILION)
    ax.text(-0.15, 1.5, "3 cm", ha="right", va="center", fontsize=12, color=VERMILION)
    ax.set_xlim(-1, 5.2)
    ax.set_ylim(-1, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal position (cm)", fontsize=11)
    ax.set_ylabel("vertical position (cm)", fontsize=11)
    ax.set_title("Area counts squares: 12 cm²\nPerimeter measures the thick boundary: 14 cm", fontsize=11)
    ax = axes[1]
    tri = [(1, 0), (7, 0), (0, 4)]
    copy = [(7, 0), (0, 4), (6, 4)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=SKY, edgecolor="black", linewidth=1.5))
    ax.add_patch(Polygon(copy, closed=True, facecolor="white", edgecolor="black", linewidth=1.5, hatch="//"))
    ax.plot([0, 0], [0, 4], color=VERMILION, linestyle="--", linewidth=2.5)
    ax.plot([0, 1], [0, 0], color=GREY, linestyle=":", linewidth=1.5)
    ax.plot([0, 0.3, 0.3], [0.3, 0.3, 0], color=VERMILION, linewidth=1.2)
    ax.text(-0.2, 2, "height h = 4\n(perpendicular\nto the base line)", ha="right", va="center", fontsize=10, color=VERMILION)
    ax.text(4, -0.3, "base b = 6", ha="center", va="top", fontsize=11)
    ax.text(2.7, 1.2, "triangle", ha="center", va="center", fontsize=11)
    ax.text(4.4, 2.9, "second copy", ha="center", va="center", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(-3.6, 7.6)
    ax.set_ylim(-1.2, 4.8)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal position (units)", fontsize=11)
    ax.set_ylabel("vertical position (units)", fontsize=11)
    ax.set_title("Two congruent triangles make a parallelogram of area b × h = 24,\nso one triangle has area b × h / 2 = 12", fontsize=11)
    path = outdir / "016_area_grid.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _scaling(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(10, 4.2))
    left = 0.0
    for s, colour, hatch in [(1, BLUE, ""), (2, GREEN, ".."), (3, ORANGE, "//")]:
        for i in range(s):
            for j in range(s):
                ax.add_patch(Rectangle((left + i, j), 1, 1, facecolor=colour, edgecolor="black", hatch=hatch, alpha=0.85))
        ax.text(left + s / 2, -0.25, f"scale s = {s}\nside {s}", ha="center", va="top", fontsize=11)
        ax.text(left + s / 2, s + 0.15, f"area {s * s} = {s}²\nperimeter {4 * s}", ha="center", va="bottom", fontsize=11)
        left += s + 1.5
    ax.set_xlim(-0.5, left - 1)
    ax.set_ylim(-1.3, 4.3)
    ax.set_aspect("equal")
    ax.set_xlabel("length (units)", fontsize=11)
    ax.set_ylabel("length (units)", fontsize=11)
    ax.set_title("Scale every length by s: the perimeter is multiplied by s, the area by s²", fontsize=12)
    fig.tight_layout()
    path = outdir / "016_scaling.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pythagoras(plt, outdir: Path) -> Path:
    from matplotlib.patches import Polygon
    a, b = 3, 4
    side = a + b
    A, B, C, D = (0, 0), (side, 0), (side, side), (0, side)
    P, Q, R, S = (a, 0), (side, a), (side - a, side), (0, side - a)
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    for tri in ([A, P, S], [P, B, Q], [Q, C, R], [R, D, S]):
        ax.add_patch(Polygon(tri, closed=True, facecolor=SKY, edgecolor="black", linewidth=1.5, hatch=".."))
    ax.add_patch(Polygon([P, Q, R, S], closed=True, facecolor=ORANGE, edgecolor="black", linewidth=2, alpha=0.8))
    for name, (x, y), off in [("A", A, (-0.3, -0.3)), ("B", B, (0.3, -0.3)), ("C", C, (0.3, 0.3)), ("D", D, (-0.3, 0.3)),
                              ("P", P, (0, -0.35)), ("Q", Q, (0.35, 0)), ("R", R, (0, 0.35)), ("S", S, (-0.35, 0))]:
        ax.text(x + off[0], y + off[1], name, ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(a / 2, -0.35, "a = 3", ha="center", va="center", fontsize=11)
    ax.text(a + b / 2 + 0.4, -0.35, "b = 4", ha="center", va="center", fontsize=11)
    ax.text(side + 0.45, a / 2 - 0.3, "a = 3", ha="center", va="center", fontsize=11, rotation=90)
    ax.text(side + 0.45, a + b / 2 + 0.3, "b = 4", ha="center", va="center", fontsize=11, rotation=90)
    ax.text(side / 2, side / 2, "central square\narea c² = 25", ha="center", va="center", fontsize=12)
    ax.text((P[0] + Q[0]) / 2 - 0.35, (P[1] + Q[1]) / 2 + 0.35, "c = 5", ha="center", va="center", fontsize=11, rotation=36.87)
    ax.text(1.0, 1.1, "ab/2\n= 6", ha="center", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(side - 1.2, 1.0, "6", ha="center", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(side - 1.0, side - 1.2, "6", ha="center", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(1.2, side - 1.0, "6", ha="center", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(-0.9, side + 0.9)
    ax.set_ylim(-0.9, side + 0.9)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal position (units)", fontsize=11)
    ax.set_ylabel("vertical position (units)", fontsize=11)
    ax.set_title("Outer square 49 = four triangles 24 + central square 25\nso c² = a² + b²", fontsize=12)
    fig.tight_layout()
    path = outdir / "016_pythagoras_square.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _distance(plt, outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    P, Q = (-1, 2), (2, 6)
    corner = (2, 2)
    ax.plot([P[0], corner[0]], [P[1], corner[1]], color=BLUE, linewidth=2.5, linestyle="--")
    ax.plot([corner[0], Q[0]], [corner[1], Q[1]], color=GREEN, linewidth=2.5, linestyle=":")
    ax.annotate("", xy=Q, xytext=P, arrowprops=dict(arrowstyle="->", color=VERMILION, linewidth=2.5))
    ax.plot([1.75, 1.75, 2], [2, 2.25, 2.25], color="black", linewidth=1)
    ax.plot(*P, "o", color="black", markersize=9)
    ax.plot(*Q, "o", color="black", markersize=9)
    ax.plot(0.5, 4, "s", color=GREY, markersize=8)
    ax.text(P[0] - 0.2, P[1], "P = (−1, 2)", ha="right", va="center", fontsize=12)
    ax.text(Q[0] + 0.15, Q[1] + 0.2, "Q = (2, 6)", ha="left", va="bottom", fontsize=12)
    ax.text(0.5, 1.7, "Δx = 2 − (−1) = 3", ha="center", va="top", fontsize=12, color=BLUE)
    ax.text(2.15, 4, "Δy = 6 − 2 = 4", ha="left", va="center", fontsize=12, color=GREEN)
    ax.text(-0.25, 4.5, "distance\n√(3² + 4²) = 5", ha="right", va="center", fontsize=12, color=VERMILION)
    ax.text(0.7, 3.9, "midpoint\n(1/2, 4)", ha="left", va="top", fontsize=10, color=GREY)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-3.2, 5.2)
    ax.set_ylim(-0.8, 7.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("The horizontal and vertical changes are the legs;\nthe distance is the hypotenuse", fontsize=12)
    fig.tight_layout()
    path = outdir / "016_distance_triangle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _circle(plt, outdir: Path) -> Path:
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(7, 6.6))
    h, k, r = 2, -1, 5
    ax.add_patch(Circle((h, k), r, facecolor=SKY, edgecolor="none", alpha=0.35))
    ax.add_patch(Circle((h, k), r, facecolor="none", edgecolor=BLUE, linewidth=2.5))
    ax.plot(h, k, "P", color="black", markersize=11)
    ax.text(h - 0.2, k - 0.3, "centre (2, −1)\ninside the disk,\nnot on the circle", ha="right", va="top", fontsize=10)
    ax.plot([h, 5], [k, 3], color=GREY, linewidth=1.5)
    ax.text(3.2, 1.25, "r = 5", ha="right", va="bottom", fontsize=11, color=GREY)
    ax.plot([h, 5, 5], [k, k, 3], color=GREY, linewidth=1, linestyle=":")
    ax.text(3.5, -1.25, "3", ha="center", va="top", fontsize=10, color=GREY)
    ax.text(5.15, 1.2, "4", ha="left", va="center", fontsize=10, color=GREY)
    ax.plot([5, 5], [3, -5], "o", color=GREEN, markersize=10)
    ax.text(5.15, 3.7, "(5, 3) on", ha="left", va="bottom", fontsize=11)
    ax.text(5.3, -5.2, "(5, −5) on", ha="left", va="top", fontsize=11)
    ax.axvline(5, color=GREEN, linestyle="--", linewidth=1)
    ax.plot(0, 0, "s", color=ORANGE, markersize=10)
    ax.text(-0.2, 0.25, "(0, 0) inside", ha="right", va="bottom", fontsize=11)
    ax.plot(6, 3, "X", color=VERMILION, markersize=11)
    ax.text(6.4, 2.9, "(6, 3) outside", ha="left", va="center", fontsize=11)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-4.5, 10.5)
    ax.set_ylim(-7.2, 5.8)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("Circle: every point at distance 5 from (2, −1).\nThe line x = 5 meets it twice, so it is not a graph y = f(x)", fontsize=11)
    fig.tight_layout()
    path = outdir / "016_circle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _units(plt, outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    q = (1.70, 10.0)
    recs = {"A": (1.60, 10.2), "B": (1.72, 10.9), "C": (1.95, 10.1)}
    markers = {"A": "o", "B": "s", "C": "D"}
    colours = {"A": BLUE, "B": GREEN, "C": ORANGE}
    for ax, factor, unit, nearest in [(axes[0], 1.0, "m", "A"), (axes[1], 100.0, "cm", "B")]:
        qx = q[0] * factor
        for name, (hgt, t) in recs.items():
            x = hgt * factor
            d = math.hypot(x - qx, t - q[1])
            ax.plot([qx, x], [q[1], t], color=GREY, linewidth=3 if name == nearest else 1,
                    linestyle="-" if name == nearest else ":")
            ax.plot(x, t, markers[name], color=colours[name], markersize=11)
            if unit == "m":
                offset, align = (10, 8), "left"
            else:
                offset, align = {"A": (0, 16), "B": (0, 46), "C": (0, 16)}[name], "center"
            ax.annotate(f"{name}: distance {d:.3g}" + ("  (nearest)" if name == nearest else ""),
                        (x, t), textcoords="offset points", xytext=offset, ha=align, fontsize=10,
                        arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.8) if offset[1] > 30 else None)
        ax.plot(qx, q[1], "*", color="black", markersize=16)
        ax.annotate("query", (qx, q[1]), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"height ({unit})", fontsize=11)
        ax.set_ylabel("time (s)", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Height in {unit}: the nearest record is {nearest}", fontsize=12)
        ax.margins(0.35)
    fig.suptitle("The same three records and the same query; only the unit of height changed", fontsize=13)
    fig.tight_layout()
    path = outdir / "016_units_nearest.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _area_grid(plt, outdir),
        _scaling(plt, outdir),
        _pythagoras(plt, outdir),
        _distance(plt, outdir),
        _circle(plt, outdir),
        _units(plt, outdir),
    ]


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
