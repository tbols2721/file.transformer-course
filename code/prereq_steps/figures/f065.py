"""f065.py -- figures for prereq lesson 065 (determinants from multilinearity).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style, a marker shape or a text label.
"""
from __future__ import annotations

from itertools import permutations
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _det2(u, v):
    return u[0] * v[1] - v[0] * u[1]


def _arrow(ax, start, end, colour, label=None, style="-", offset=(0.0, 0.0), size=11):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.2, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))
    if label:
        ax.text(end[0] + offset[0], end[1] + offset[1], label, color=colour, fontsize=size, fontweight="bold",
                ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def _frame(ax, lo, hi, xlabel="x (first coordinate)", ylabel="y (second coordinate)"):
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)


def _parallelograms(plt, path: Path, cases=None) -> Path:
    """One panel per pair of columns: the parallelogram they span, its signed area and its turning sense."""
    if cases is None:
        cases = [((3, 1), (1, 2)), ((1, 2), (3, 1)), ((2, 1), (4, 2)), ((1, 0), (0, 1))]
    fig, axes = plt.subplots(1, len(cases), figsize=(4.1 * len(cases), 4.9))
    if len(cases) == 1:
        axes = [axes]
    for ax, (u, v) in zip(axes, cases):
        d = _det2(u, v)
        corner = (u[0] + v[0], u[1] + v[1])
        if d > 0:
            face, hatch, word = BLUE, "//", "counter-clockwise from a1 to a2"
        elif d < 0:
            face, hatch, word = ORANGE, "xx", "clockwise from a1 to a2: flipped"
        else:
            face, hatch, word = GREY, "", "flat: a1 and a2 on one line"
        ax.add_patch(plt.Polygon([(0, 0), u, corner, v], closed=True, facecolor=face, alpha=0.30,
                                 edgecolor=face, hatch=hatch, linewidth=1.5))
        if d == 0:
            ax.plot([0, corner[0]], [0, corner[1]], color=GREY, linewidth=7, alpha=0.35, solid_capstyle="round")
        _arrow(ax, (0, 0), u, RED, "a1", offset=(0.25, -0.30))
        _arrow(ax, (0, 0), v, GREEN, "a2", style="--", offset=(-0.30, 0.25))
        xs = [0, u[0], v[0], corner[0]]
        ys = [0, u[1], v[1], corner[1]]
        lo = (min(xs) - 1.0, min(ys) - 1.0)
        hi = (max(max(xs), max(ys)) + 1.0, max(max(xs), max(ys)) + 1.0)
        _frame(ax, lo, hi)
        ax.set_title(f"a1 = {tuple(u)}, a2 = {tuple(v)}\ndet = {u[0]}*{v[1]} - {v[0]}*{u[1]} = {d}\n{word}",
                     fontsize=10)
    fig.suptitle("The determinant of [a1, a2] is the signed area of the parallelogram on a1 (solid) and a2 (dashed)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _inversions(plt, path: Path, p=(3, 1, 4, 2)) -> Path:
    """Positions on the top row, values on the bottom row; each crossing of two lines is one inversion."""
    n = len(p)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    styles = ["-", "--", "-.", ":"]
    colours = [BLUE, RED, GREEN, PURPLE, ORANGE, GREY]
    for j in range(n):
        ax.plot([j + 1, p[j]], [1, 0], linestyle=styles[j % 4], color=colours[j % 6], linewidth=2.5)
        ax.plot([j + 1], [1], marker="o", markersize=22, color="white", markeredgecolor="black", zorder=3)
        ax.text(j + 1, 1, f"{j + 1}", ha="center", va="center", fontsize=12, zorder=4)
        ax.plot([j + 1], [0], marker="s", markersize=22, color="white", markeredgecolor="black", zorder=3)
        ax.text(j + 1, 0, f"{j + 1}", ha="center", va="center", fontsize=12, zorder=4)
    count = 0
    for j in range(n):
        for k in range(j + 1, n):
            if p[j] > p[k]:
                count += 1
                # the two segments run from (j+1, 1) to (p[j], 0) and from (k+1, 1) to (p[k], 0)
                t = (k - j) / ((k - j) + (p[j] - p[k]))
                x = (j + 1) + t * (p[j] - (j + 1))
                y = 1 - t
                ax.plot([x], [y], marker="*", markersize=20, color=ORANGE, markeredgecolor="black", zorder=5)
                ax.text(x + 0.16, y + 0.04, f"({p[j]},{p[k]})", fontsize=10, va="center")
    ax.text(0.45, 1, "position j", ha="right", va="center", fontsize=11)
    ax.text(0.45, 0, "value p(j)", ha="right", va="center", fontsize=11)
    ax.set_xlim(-0.6, n + 0.9)
    ax.set_ylim(-0.35, 1.35)
    ax.axis("off")
    ax.set_title(f"p = {tuple(p)}: each crossing (star) is one inversion; {count} crossings, so sgn(p) = {(-1) ** count:+d}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _column_rules(plt, path: Path, u=(3, 1), v=(1, 2), t=2, s=1) -> Path:
    """Three column operations on one parallelogram: scale one column, add inside one column, shear."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.4))
    d = _det2(u, v)

    def para(ax, a, b, face, hatch, alpha=0.30, origin=(0, 0)):
        pts = [origin, (origin[0] + a[0], origin[1] + a[1]),
               (origin[0] + a[0] + b[0], origin[1] + a[1] + b[1]), (origin[0] + b[0], origin[1] + b[1])]
        ax.add_patch(plt.Polygon(pts, closed=True, facecolor=face, alpha=alpha, edgecolor=face, hatch=hatch,
                                 linewidth=1.5))

    ax = axes[0]
    tu = (t * u[0], t * u[1])
    para(ax, tu, v, ORANGE, "..")
    para(ax, u, v, BLUE, "//")
    _arrow(ax, (0, 0), tu, ORANGE, f"{t}*a1", offset=(0.1, -0.45))
    _arrow(ax, (0, 0), u, RED, "a1", offset=(-0.2, -0.45))
    _arrow(ax, (0, 0), v, GREEN, "a2", style="--", offset=(-0.4, 0.2))
    _frame(ax, (-1, -1), (max(tu[0] + v[0], tu[1] + v[1]) + 1,) * 2)
    ax.set_title(f"Scale ONE column by {t}:\nthe area is multiplied by {t}\n"
                 f"det(a1, a2) = {d} (striped)\ndet({t}*a1, a2) = {_det2(tu, v)} (striped and dotted together)", fontsize=10)

    ax = axes[1]
    w = (1, -1)
    uw = (u[0] + w[0], u[1] + w[1])
    para(ax, u, v, BLUE, "//")
    para(ax, w, v, ORANGE, "..", origin=u)
    ax.add_patch(plt.Polygon([(0, 0), uw, (uw[0] + v[0], uw[1] + v[1]), v], closed=True, fill=False,
                             edgecolor="black", linewidth=2.2, linestyle="-"))
    _arrow(ax, (0, 0), u, RED, "u", offset=(-0.9, 0.05))
    _arrow(ax, u, uw, PURPLE, "w", style="-.", offset=(0.3, 0.45))
    _arrow(ax, (0, 0), uw, "black", "u+w", offset=(-1.0, -0.4))
    _arrow(ax, (0, 0), v, GREEN, "a2", style="--", offset=(-0.4, 0.1))
    _frame(ax, (-1, -1.5), (6.5, 6.0))
    ax.set_title(f"Add inside ONE column:\nthe signed areas add\n"
                 f"det(u, a2) = {_det2(u, v)} (striped) plus det(w, a2) = {_det2(w, v)} (dotted)\n"
                 f"equals det(u+w, a2) = {_det2(uw, v)} (thick outline)", fontsize=10)

    ax = axes[2]
    sheared = (v[0] + s * u[0], v[1] + s * u[1])
    para(ax, u, sheared, ORANGE, "..")
    para(ax, u, v, BLUE, "//")
    _arrow(ax, (0, 0), u, RED, "a1", offset=(0.1, -0.45))
    _arrow(ax, (0, 0), v, GREEN, "a2", style="--", offset=(-0.45, 0.1))
    _arrow(ax, (0, 0), sheared, PURPLE, f"a2 + {s}*a1", style="-.", offset=(-0.2, 0.45))
    ax.plot([v[0] - 2 * u[0], v[0] + 3 * u[0]], [v[1] - 2 * u[1], v[1] + 3 * u[1]], color=GREY, linewidth=1.2,
            linestyle=":")
    _frame(ax, (-1, -1), (max(sheared[0] + u[0], sheared[1] + u[1]) + 1,) * 2)
    ax.set_title(f"Add a multiple of a1 to a2: a shear, the area stays\n"
                 f"det(a1, a2) = {d} (striped)\ndet(a1, a2 + {s}*a1) = {_det2(u, sheared)} (dotted)\n"
                 "same base a1, same height: the tip slides along the dotted line", fontsize=10)

    fig.suptitle("Three column operations and what each does to the signed area", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _permutation_terms(plt, path: Path, matrix=None) -> Path:
    """Six copies of a 3-by-3 matrix; each marks one entry per column and per row, with the sign of that choice."""
    if matrix is None:
        matrix = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
    n = 3
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8.2))
    total = 0
    for ax, p in zip(axes.ravel(), permutations(range(n))):
        inv = sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n))
        sign = (-1) ** inv
        product = 1
        for j in range(n):
            product *= matrix[p[j]][j]
        total += sign * product
        for i in range(n):
            for j in range(n):
                chosen = p[j] == i
                face = (BLUE if sign > 0 else ORANGE) if chosen else "white"
                ax.add_patch(plt.Rectangle((j, n - 1 - i), 1, 1, facecolor=face, alpha=0.45 if chosen else 1.0,
                                           edgecolor="black", hatch=("//" if sign > 0 else "xx") if chosen else ""))
                ax.text(j + 0.5, n - 1 - i + 0.5, f"{matrix[i][j]}", ha="center", va="center", fontsize=15,
                        fontweight="bold" if chosen else "normal",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if chosen else None)
        ax.set_xlim(-0.05, n + 0.05)
        ax.set_ylim(-0.05, n + 0.05)
        ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5, 2.5])
        ax.set_xticklabels(["column 1", "column 2", "column 3"], fontsize=9)
        ax.set_yticks([2.5, 1.5, 0.5])
        ax.set_yticklabels(["row 1", "row 2", "row 3"], fontsize=9)
        ax.tick_params(length=0)
        factors = " * ".join(f"({matrix[p[j]][j]})" for j in range(n))
        ax.set_title(f"p = {tuple(r + 1 for r in p)}: {inv} inversion{'s' if inv != 1 else ''}, sign {sign:+d}\n"
                     f"{'+' if sign > 0 else '-'} {factors} = {sign * product:+d}", fontsize=11)
    fig.suptitle("The six terms of a 3-by-3 determinant: one entry from every column and every row.\n"
                 f"Striped = sign +1, crossed = sign -1.  Sum of the six terms: {total}", fontsize=12)
    fig.tight_layout(h_pad=3.0)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _flat_volume(plt, path: Path, columns=None, flat_third=None) -> Path:
    """Two boxes spanned by three columns in space: independent columns (a volume) and dependent columns (flat)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if columns is None:
        columns = [(2, 1, -2), (-1, 4, 5), (3, 0, 1)]
    a1, a2, a3 = columns
    if flat_third is None:
        flat_third = tuple(2 * x - y for x, y in zip(a1, a2))

    def det3(c1, c2, c3):
        m = [list(r) for r in zip(c1, c2, c3)]
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

    def add(*vs):
        return tuple(sum(c) for c in zip(*vs))

    fig = plt.figure(figsize=(12.5, 6.0))
    for index, (third, name) in enumerate([(a3, "independent columns"), (flat_third, "a3 = 2*a1 - a2: dependent columns")]):
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        o = (0, 0, 0)
        faces = [[o, a1, add(a1, a2), a2], [third, add(third, a1), add(third, a1, a2), add(third, a2)],
                 [o, a1, add(a1, third), third], [a2, add(a2, a1), add(a2, a1, third), add(a2, third)],
                 [o, a2, add(a2, third), third], [a1, add(a1, a2), add(a1, a2, third), add(a1, third)]]
        ax.add_collection3d(Poly3DCollection(faces, facecolor=BLUE if index == 0 else GREY, alpha=0.18,
                                             edgecolor="black", linewidth=0.8))
        for vec, colour, label, style in [(a1, RED, "a1", "-"), (a2, GREEN, "a2", "--"), (third, PURPLE, "a3", "-.")]:
            ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=colour, linewidth=3, linestyle=style,
                    label=f"{label} = {tuple(vec)}")
            ax.scatter([vec[0]], [vec[1]], [vec[2]], color=colour, s=40, marker="o")
            ax.text(vec[0], vec[1], vec[2] + 0.5, label, color=colour, fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", fontsize=9)
        pts = [o, a1, a2, third, add(a1, a2), add(a1, third), add(a2, third), add(a1, a2, third)]
        for axis, setter in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            values = [q[axis] for q in pts]
            setter(min(values) - 0.5, max(values) + 0.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=18 if index == 0 else 37, azim=-58 if index == 0 else 214)
        d = det3(a1, a2, third)
        ax.set_title(f"{name}\ndet = {d}: " + ("a box with volume" if d != 0 else "all eight corners lie in one plane, volume 0"),
                     fontsize=11)
    fig.suptitle("Three columns span a slanted box. The determinant is its signed volume; dependent columns flatten it.\n"
                 "(The right box is viewed almost along its own plane, so it shows as a thin sliver.)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _change_of_variables(plt, path: Path, matrix=((2.0, 1.0), (0.0, 1.5)), points=1500, seed=0) -> Path:
    """Left: samples z and one small square. Right: x = A z, and the square's image, |det A| times larger."""
    import numpy as np

    A = np.array(matrix, dtype=float)
    d = float(np.linalg.det(A))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((points, 2))
    x = z @ A.T
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    image = square @ A.T
    inside = (z[:, 0] >= 0) & (z[:, 0] < 1) & (z[:, 1] >= 0) & (z[:, 1] < 1)
    limit = 6.5
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    for ax, pts, shape, name in [(axes[0], z, square, "z: samples of the base density"),
                                 (axes[1], x, image, "x = A z: the same samples after the map")]:
        ax.scatter(pts[~inside, 0], pts[~inside, 1], s=5, color=GREY, alpha=0.45, marker="o")
        ax.scatter(pts[inside, 0], pts[inside, 1], s=16, color=RED, marker="^", label=f"the {int(inside.sum())} samples that start in the square")
        ax.add_patch(plt.Polygon(shape, closed=True, facecolor=ORANGE, alpha=0.30, edgecolor="black", hatch="//",
                                 linewidth=1.8))
        _frame(ax, (-limit, -limit), (limit, limit), "first coordinate", "second coordinate")
        ax.set_title(name, fontsize=11)
        ax.legend(loc="lower left", fontsize=9)
    axes[0].text(0.5, 1.35, "area 1", ha="center", fontsize=11, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
    centre = image.mean(axis=0)
    axes[1].text(centre[0], centre[1] + 1.6, f"area |det A| = {abs(d):.3g}", ha="center", fontsize=11, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
    fig.suptitle(f"The same samples cover {abs(d):.3g} times the area after the map, so the density is divided by "
                 f"|det A| = {abs(d):.3g}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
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
        _inversions(plt, outdir / "065_inversions.png"),
        _parallelograms(plt, outdir / "065_parallelograms.png"),
        _column_rules(plt, outdir / "065_column_rules.png"),
        _permutation_terms(plt, outdir / "065_permutation_terms.png"),
        _flat_volume(plt, outdir / "065_flat_volume.png"),
        _change_of_variables(plt, outdir / "065_change_of_variables.png"),
    ]


if __name__ == "__main__":
    for made in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(made)
