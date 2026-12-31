"""f020.py -- figures for prereq lesson 020, Graphs and growth of algorithms (step-by-step layer, 2026-12-08).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Importing this file
does nothing else. Each fig_* function takes the pyplot module and the numbers of its picture and returns
the figure, so the companion notebook can redraw a picture with the reader's numbers. Colours are the
Okabe-Ito colour-blind-safe set; every distinction that a colour carries is also carried by a line
style, a marker, a hatch, a label or a position.
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

BLUE, ORANGE, GREEN, VERMILION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#666666"
SKY, YELLOW, PURPLE = "#56B4E9", "#F0E442", "#CC79A7"


def _circle_positions(names):
    n = len(names)
    return {v: (math.cos(math.pi / 2 - 2 * math.pi * i / n), math.sin(math.pi / 2 - 2 * math.pi * i / n))
            for i, v in enumerate(names)}


def _draw_graph(ax, pos, edges, title, show_degree=True, edge_colour=BLUE, highlight=(), label_at=None,
                xlim=None, ylim=None):
    """Draw vertices and edges. label_at maps a vertex to the (dx, dy) offset of its 'degree' label; by
    default the label is put on the side away from the vertex's neighbours."""
    label_at = label_at or {}
    degree = {v: 0 for v in pos}
    neighbours = {v: [] for v in pos}
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
        neighbours[u].append(v)
        neighbours[v].append(u)
        hot = (u, v) in highlight or (v, u) in highlight
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], "--" if hot else "-",
                color=VERMILION if hot else edge_colour, lw=3 if hot else 2.2, zorder=1)
    for v, (x, y) in pos.items():
        ax.plot(x, y, "o", ms=30, mfc="white", mec="black", mew=1.8, zorder=2)
        ax.text(x, y, v, ha="center", va="center", fontsize=13, zorder=3)
        if show_degree:
            if v in label_at:
                dx, dy = label_at[v]
            else:
                if neighbours[v]:
                    cx = sum(pos[w][0] for w in neighbours[v]) / len(neighbours[v])
                    cy = sum(pos[w][1] for w in neighbours[v]) / len(neighbours[v])
                    ux, uy = x - cx, y - cy
                else:
                    ux, uy = 0.0, -1.0
                norm = math.hypot(ux, uy)
                if norm < 1e-9:
                    ux, uy, norm = 0.0, -1.0, 1.0
                dx, dy = 0.5 * ux / norm, 0.42 * uy / norm
            ax.text(x + dx, y + dy, f"degree {degree[v]}", ha="center", va="center", fontsize=9, color=GREY)
    xs = [q[0] for q in pos.values()]
    ys = [q[1] for q in pos.values()]
    ax.set_xlim(*(xlim or (min(xs) - 0.95, max(xs) + 0.95)))
    ax.set_ylim(*(ylim or (min(ys) - 0.8, max(ys) + 0.8)))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10.5)
    return degree


def fig_path_and_complete(plt, n_complete=4):
    """Left: the lesson's path A-B-C-D with degrees. Right: the complete graph on n_complete vertices."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    pos = {"A": (0, 0.35), "B": (1, -0.35), "C": (2, 0.35), "D": (3, -0.35)}
    edges = [("A", "B"), ("B", "C"), ("C", "D")]
    degree = _draw_graph(axes[0], {k: (x * 0.9 - 1.35, y) for k, (x, y) in pos.items()}, edges, "",
                         label_at={"A": (0, 0.42), "B": (0, -0.42), "C": (0, 0.42), "D": (0, -0.42)},
                         xlim=(-2.3, 2.3), ylim=(-1.75, 1.75))
    total = sum(degree.values())
    axes[0].set_title(f"V = {{A, B, C, D}},  E = {{{{A,B}}, {{B,C}}, {{C,D}}}}\n"
                      f"degrees 1 + 2 + 2 + 1 = {total} = 2 x {len(edges)} edges", fontsize=10.5)
    names = [chr(ord("A") + i) for i in range(n_complete)]
    full = list(combinations(names, 2))
    _draw_graph(axes[1], _circle_positions(names), full,
                f"Complete graph on {n_complete} vertices: every pair is joined\n"
                f"C({n_complete},2) = {n_complete} x {n_complete - 1} / 2 = {len(full)} edges, "
                f"every degree is {n_complete - 1}", edge_colour=GREEN, xlim=(-2.3, 2.3), ylim=(-1.75, 1.75))
    fig.suptitle("A graph is a set of vertices (circles) and a set of edges (lines); "
                 "each edge adds 1 to the degree at both of its ends", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def fig_tree_or_not(plt):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    lim = dict(xlim=(-2.1, 2.1), ylim=(-1.75, 1.75))
    star = {"A": (0, 0), "B": (-0.95, 0.85), "C": (0.95, 0.85), "D": (0, -1.05)}
    _draw_graph(axes[0], star, [("A", "B"), ("A", "C"), ("A", "D")],
                "A tree: connected, no cycle\n4 vertices, 3 = 4 - 1 edges", label_at={"A": (0.62, -0.05)}, **lim)
    tri = {"A": (-1.45, -0.7), "B": (-0.55, 0.85), "C": (0.35, -0.7), "D": (1.45, 0.2)}
    _draw_graph(axes[1], tri, [("A", "B"), ("B", "C"), ("A", "C")],
                "NOT a tree: 4 vertices, 3 edges,\nbut a cycle A-B-C-A, and D is cut off",
                highlight=[("A", "B"), ("B", "C"), ("A", "C")],
                label_at={"A": (0, -0.45), "B": (0, 0.45), "C": (0, -0.45), "D": (0, -0.45)}, **lim)
    path = {"A": (-1.5, 0.35), "B": (-0.5, -0.35), "C": (0.5, 0.35), "D": (1.5, -0.35)}
    _draw_graph(axes[2], path, [("A", "B"), ("C", "D")],
                "NOT a tree: the path with edge B-C removed\n2 edges, two separate pieces, no cycle",
                label_at={"A": (0, 0.45), "B": (0, -0.45), "C": (0, 0.45), "D": (0, -0.45)}, **lim)
    axes[2].plot([-0.5, 0.5], [-0.35, 0.35], ":", color=GREY, lw=1.8, zorder=0)
    axes[2].text(-0.35, 1.0, "edge B-C removed (dotted)", ha="center", va="bottom", fontsize=9, color=GREY)
    fig.suptitle("Tree = connected AND no cycle. Having n - 1 edges is a consequence, not a test "
                 "(dashed red: the cycle)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def fig_dag_orders(plt):
    from matplotlib.patches import FancyArrowPatch
    edges = [("data", "loss"), ("parameters", "loss"), ("loss", "update")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.6), gridspec_kw={"height_ratios": [1.25, 1]})
    gs = axes[0, 0].get_gridspec()
    for ax in axes[0, :]:
        ax.remove()
    top = fig.add_subplot(gs[0, :])

    def node(ax, x, y, name):
        ax.text(x, y, name, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="black", lw=1.5), zorder=3)

    def arrow(ax, p, q, colour=BLUE, style="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=colour, lw=2,
                                     linestyle=style, connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=30, shrinkB=30, zorder=2))

    pos = {"data": (0, 1), "parameters": (0, -1), "loss": (2.6, 0), "update": (5.2, 0)}
    for name, (x, y) in pos.items():
        node(top, x, y, name)
    for u, v in edges:
        arrow(top, pos[u], pos[v])
    top.text(0, 1.75, "incoming edges: 0", ha="center", fontsize=9, color=GREY)
    top.text(0, -1.8, "incoming edges: 0", ha="center", fontsize=9, color=GREY)
    top.text(2.6, 0.8, "incoming edges: 2", ha="center", fontsize=9, color=GREY)
    top.text(5.2, 0.8, "incoming edges: 1", ha="center", fontsize=9, color=GREY)
    top.set_xlim(-1.5, 6.7)
    top.set_ylim(-2.2, 2.2)
    top.axis("off")
    top.set_title("The dependency graph: an arrow u -> v means 'u must be completed before v'", fontsize=10.5)

    def row(ax, order, title):
        x = {name: 1.9 * i for i, name in enumerate(order)}
        for name in order:
            node(ax, x[name], 0, name)
        bad = 0
        for k, (u, v) in enumerate(edges):
            forward = x[u] < x[v]
            bad += not forward
            adjacent = abs(x[u] - x[v]) < 2.0
            rad = 0.0 if adjacent else (-0.45 if forward else 0.45)
            arrow(ax, (x[u], 0), (x[v], 0), colour=BLUE if forward else VERMILION,
                  style="-" if forward else "--", rad=rad)
        ax.set_xlim(-1.2, 1.9 * (len(order) - 1) + 1.2)
        ax.set_ylim(-1.5, 1.6)
        ax.axis("off")
        ax.set_title(title + ("\nevery arrow points right: valid" if bad == 0
                              else f"\n{bad} dashed red arrow points left: NOT valid"), fontsize=10)

    row(axes[1, 0], ["parameters", "data", "loss", "update"], "Order [parameters, data, loss, update]")
    row(axes[1, 1], ["data", "loss", "parameters", "update"], "Order [data, loss, parameters, update]")
    fig.suptitle("A topological order writes the vertices in a row so that every arrow points forward",
                 fontsize=11.5)
    fig.tight_layout()
    return fig


def fig_growth(plt, n_max=24):
    ns = list(range(1, n_max + 1))
    curves = [
        ("log2 n  (comparison curve)", [math.log2(n) if n > 1 else None for n in ns], GREY, ":", "v"),
        ("n  (one visit per item)", [n for n in ns], BLUE, "-", "o"),
        ("n(n-1)/2  (unordered pairs)", [n * (n - 1) // 2 if n > 1 else None for n in ns], GREEN, "--", "^"),
        ("n^2  (ordered pairs)", [n * n for n in ns], ORANGE, "-.", "s"),
        ("2^n  (subsets)", [2**n for n in ns], VERMILION, "-", "D"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for label, ys, colour, style, marker in curves:
        pts = [(n, y) for n, y in zip(ns, ys) if y is not None and y > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, color=colour, marker=marker, ms=5, lw=1.8,
                label=label)
    ax.set_yscale("log")
    ax.set_xlabel("n = number of items")
    ax.set_ylabel("curve value (logarithmic scale:\neach gridline is 10 times the one below)")
    ax.set_title(f"Growth curves for n = 1 to {n_max}: at n = {n_max}, n^2 = {n_max**2:,} and 2^n = {2**n_max:,}",
                 fontsize=11)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_big_o(plt, n_max=10, slope=20):
    """Left: T(n) = 3n^2 + 2n + 7 between 3n^2 and 12n^2. Right: n^2 against slope*n; they cross at n = slope."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    ns = list(range(1, n_max + 1))
    T = [3 * n * n + 2 * n + 7 for n in ns]
    ax = axes[0]
    ax.fill_between(ns, [3 * n * n for n in ns], [12 * n * n for n in ns], color=SKY, alpha=0.25,
                    label="between the two bounds")
    ax.plot(ns, [12 * n * n for n in ns], "--", color=VERMILION, marker="v", label="upper bound 12 n^2  (C = 12)")
    ax.plot(ns, T, "-", color="black", marker="o", label="T(n) = 3n^2 + 2n + 7")
    ax.plot(ns, [3 * n * n for n in ns], ":", color=BLUE, marker="^", label="lower bound 3 n^2  (c = 3)")
    ax.annotate("at n = 1 the upper bound\nis met exactly: T(1) = 12", xy=(1, 12), xytext=(2.2, 0.55 * 12 * n_max**2),
                fontsize=9, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("n")
    ax.set_ylabel("operation count")
    ax.set_title("T(n) stays between 3n^2 and 12n^2 for every n >= 1:\nT(n) = Theta(n^2)", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0.0, 0.84))
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ms = list(range(0, 2 * slope + 1))
    ax.plot(ms, [m * m for m in ms], "-", color="black", lw=2, label="n^2")
    ax.plot(ms, [slope * m for m in ms], "--", color=VERMILION, lw=2, label=f"C n with C = {slope}")
    ax.plot(slope, slope * slope, "o", ms=10, mfc="none", mec=BLUE, mew=2)
    ax.annotate(f"they meet at n = C = {slope};\nfor every larger n, n^2 is above C n",
                xy=(slope, slope * slope), xytext=(0.08 * slope, 2.9 * slope * slope), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("n")
    ax.set_ylabel("value")
    ax.set_title("n^2 is NOT O(n): whatever C is chosen,\nn^2 passes the line C n as soon as n > C", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_matrix_vs_list(plt, names=("A", "B", "C", "D"), edges=(("A", "B"), ("B", "C"), ("C", "D"))):
    from matplotlib.patches import Rectangle
    names = list(names)
    n = len(names)
    index = {v: i for i, v in enumerate(names)}
    neighbours = {v: [] for v in names}
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.75 * n + 2.6))
    ax = axes[0]
    for i, u in enumerate(names):
        for j, v in enumerate(names):
            one = v in neighbours[u]
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, facecolor=ORANGE if one else "white",
                                   edgecolor="black", hatch="//" if one else ""))
            ax.text(j + 0.5, n - 1 - i + 0.5, "1" if one else "0", ha="center", va="center", fontsize=13,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if one else None)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks([k + 0.5 for k in range(n)])
    ax.set_xticklabels(names)
    ax.set_yticks([n - 1 - k + 0.5 for k in range(n)])
    ax.set_yticklabels(names)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("column: second vertex")
    ax.set_ylabel("row: first vertex")
    ax.set_aspect("equal")
    ones = 2 * len(edges)
    ax.set_title(f"Adjacency matrix: n x n = {n * n} entries reserved,\n{ones} of them are 1 (each edge twice), "
                 f"{n * n - ones} are 0", fontsize=10.5, pad=30)

    ax = axes[1]
    for i, u in enumerate(names):
        y = n - 1 - i
        ax.add_patch(Rectangle((0, y + 0.15), 1, 0.7, facecolor=SKY, edgecolor="black"))
        ax.text(0.5, y + 0.5, u, ha="center", va="center", fontsize=13)
        ax.text(1.35, y + 0.5, ":", ha="center", va="center", fontsize=13)
        for k, v in enumerate(neighbours[u]):
            ax.add_patch(Rectangle((1.8 + 1.1 * k, y + 0.15), 1, 0.7, facecolor=ORANGE, edgecolor="black",
                                   hatch="//"))
            ax.text(2.3 + 1.1 * k, y + 0.5, v, ha="center", va="center", fontsize=13,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        if not neighbours[u]:
            ax.text(2.3, y + 0.5, "(empty list)", ha="left", va="center", fontsize=9, color=GREY)
    widest = max(len(v) for v in neighbours.values())
    ax.set_xlim(-0.3, max(1.8 + 1.1 * widest + 0.3, 5.5))
    ax.set_ylim(-0.1, n + 0.1)
    ax.axis("off")
    ax.set_title(f"Adjacency list: n = {n} vertex slots (plain blue)\n+ 2m = {ones} neighbour entries (striped) "
                 f"= {n + ones} entries;\nnothing is stored for an absent edge", fontsize=10.5)
    fig.suptitle("Two ways to store the same graph", fontsize=11.5)
    fig.tight_layout()
    return fig


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("020_path_and_complete_graph.png", fig_path_and_complete), ("020_tree_or_not.png", fig_tree_or_not),
            ("020_dag_orders.png", fig_dag_orders), ("020_growth_curves.png", fig_growth),
            ("020_big_o_bounds.png", fig_big_o), ("020_matrix_vs_list.png", fig_matrix_vs_list)]
    paths = []
    for name, draw in jobs:
        fig = draw(plt)
        path = outdir / name
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
