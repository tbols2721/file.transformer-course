"""fDOC01.py -- figures for prereq/documents/01_automatic_differentiation/TUTORIAL.md (step-by-step layer).

make(outdir) draws every figure of the walkthrough into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every line or
marker also differs by shape or style and carries a text label, so no information is carried by
colour alone. All numbers are computed here from the survey's function f(x1,x2)=ln(x1)+x1*x2-sin(x2).
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")


def f(x1, x2):
    return math.log(x1) + x1 * x2 - math.sin(x2)


# ----------------------------------------------------------------------------------------------
def fig_fd_error(plt, path):
    """Error of forward and central differences against h (the survey's Figure 3, for our f)."""
    exact = 5.5
    hs = [10.0 ** (-k / 4) for k in range(4, 53)]          # 1e-1 .. 1e-13, four per decade
    fwd = [abs((f(2 + h, 5) - f(2, 5)) / h - exact) for h in hs]
    cen = [abs((f(2 + h, 5) - f(2 - h, 5)) / (2 * h) - exact) for h in hs]
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ax.loglog(hs, fwd, "s-", color=BLUE, ms=5, lw=1.4, label="forward difference (f(x+h)−f(x))/h")
    ax.loglog(hs, cen, "o-", color=ORANGE, ms=5, lw=1.4, label="central difference (f(x+h)−f(x−h))/(2h)")
    guide = [1e-14 / h for h in hs]                         # round-off: about eps*|f|/h
    ax.loglog(hs, guide, "--", color=GREY, lw=1.2, label="round-off guide ≈ 10⁻¹⁴ / h (slope −1)")
    t1 = [h / 8 for h in hs]
    t2 = [h * h / 24 for h in hs]
    ax.loglog(hs, t1, ":", color=BLUE, lw=1.5, label="truncation h/8 (slope 1)")
    ax.loglog(hs, t2, ":", color=ORANGE, lw=1.8, label="truncation h²/24 (slope 2)")
    ax.axhline(math.ulp(5.5), color=GREY, lw=1.0, ls=(0, (1, 3)))
    ax.text(2e-13, math.ulp(5.5) * 1.6, "AD: equal to the formula's float (shown at the float spacing near 5.5)",
            fontsize=9.5, color=BLACK)
    ax.annotate("best central step\nh = 1e-5, error 3e-11", xy=(1e-5, 3.06e-11), xytext=(1e-8, 3e-14),
                fontsize=10, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("best forward step\nnear h = 1e-7, error 2e-8", xy=(1e-7, 2.45e-8), xytext=(1e-11, 3e-6),
                fontsize=10, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlim(2e-14, 0.3)
    ax.set_ylim(1e-16, 1e1)
    ax.set_xlabel("step h (log scale; smaller steps to the left)", fontsize=11)
    ax.set_ylabel("absolute error of the estimate of ∂f/∂x₁ at (2,5)", fontsize=11)
    ax.set_title("Finite differences have a best step: truncation error on the right, round-off on the left",
                 fontsize=12)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def _box(ax, xy, w, h, text, face="#ffffff", edge=BLACK, size=10, lw=1.4, style="round,pad=0.02"):
    from matplotlib.patches import FancyBboxPatch
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style, facecolor=face,
                                edgecolor=edge, linewidth=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


def _arrow(ax, start, end, color=BLACK, lw=1.6, style="-|>", ls="-", rad=0.0, scale=14):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
                                mutation_scale=scale))


NODES = {  # label: (x, y, text)
    "v-1": (1.0, 4.0, "v₋₁ = x₁\n= 2"),
    "v0": (1.0, 1.0, "v₀ = x₂\n= 5"),
    "v1": (4.2, 5.0, "v₁ = ln v₋₁\n≈ 0.693147"),
    "v2": (4.2, 2.5, "v₂ = v₋₁ × v₀\n= 10"),
    "v3": (4.2, 0.0, "v₃ = sin v₀\n≈ −0.958924"),
    "v4": (7.4, 3.75, "v₄ = v₁ + v₂\n≈ 10.693147"),
    "v5": (10.6, 2.0, "v₅ = v₄ − v₃\n≈ 11.652071"),
}
EDGES = [("v-1", "v1"), ("v-1", "v2"), ("v0", "v2"), ("v0", "v3"), ("v1", "v4"), ("v2", "v4"),
         ("v4", "v5"), ("v3", "v5")]
BW, BH = 2.3, 1.05


def _edge_points(a, b):
    (xa, ya, _), (xb, yb, _) = NODES[a], NODES[b]
    dx, dy = xb - xa, yb - ya
    # leave the right side of a, enter the left side of b
    return (xa + BW / 2, ya + 0.25 * dy / max(abs(dy), 1e-9) * min(abs(dy), 0.3)), (xb - BW / 2, yb)


def fig_graph(plt, path):
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    ax.set_xlim(-0.4, 12.0)
    ax.set_ylim(-1.0, 6.0)
    ax.axis("off")
    ax.set_title("The evaluation trace of f(x₁,x₂) = ln x₁ + x₁x₂ − sin x₂ at (2,5), drawn as a graph\n"
                 "an arrow A → B means 'B reads A'; the two inputs are each read twice (thick arrows)",
                 fontsize=12)
    faces = {"v-1": "#e8f1f8", "v0": "#e8f1f8", "v5": "#fdebd9"}
    for label, (x, y, text) in NODES.items():
        _box(ax, (x, y), BW, BH, text, face=faces.get(label, "#ffffff"), size=10.5)
    for a, b in EDGES:
        s, e = _edge_points(a, b)
        thick = a in ("v-1", "v0")
        _arrow(ax, s, e, color=BLUE if thick else BLACK, lw=3.0 if thick else 1.5)
    ax.text(1.0, 5.2, "inputs", ha="center", fontsize=11, color=BLUE)
    ax.text(10.6, 3.0, "output y", ha="center", fontsize=11, color=ORANGE)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _table(ax, rows, col_x, col_w, top, row_h, header, highlight=None, head_face="#eeeeee"):
    from matplotlib.patches import Rectangle
    y = top
    for j, text in enumerate(header):
        ax.add_patch(Rectangle((col_x[j], y - row_h), col_w[j], row_h, facecolor=head_face,
                               edgecolor=BLACK, lw=1.0))
        ax.text(col_x[j] + col_w[j] / 2, y - row_h / 2, text, ha="center", va="center", fontsize=10.5,
                weight="bold")
    for i, row in enumerate(rows):
        y = top - (i + 1) * row_h
        for j, text in enumerate(row):
            face = "#ffffff"
            lw = 1.0
            if highlight and (i, j) in highlight:
                face, lw = highlight[(i, j)], 2.6
            ax.add_patch(Rectangle((col_x[j], y - row_h), col_w[j], row_h, facecolor=face,
                                   edgecolor=BLACK, lw=lw))
            ax.text(col_x[j] + col_w[j] / 2, y - row_h / 2, text, ha="center", va="center", fontsize=10.5)


def fig_forward_table(plt, path):
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.5, 8.4)
    ax.axis("off")
    ax.set_title("Forward mode at (2,5), seed (ẋ₁, ẋ₂) = (1, 0): each row computes its value and its tangent "
                 "together", fontsize=12)
    header = ["row", "primal rule", "primal", "tangent rule", "tangent"]
    rows = [["v₋₁", "x₁", "2", "seed ẋ₁", "1"],
            ["v₀", "x₂", "5", "seed ẋ₂", "0"],
            ["v₁", "ln v₋₁", "0.693147", "v̇₋₁ / v₋₁ = 1/2", "0.5"],
            ["v₂", "v₋₁ × v₀", "10", "v̇₋₁·v₀ + v₋₁·v̇₀ = 1·5 + 2·0", "5"],
            ["v₃", "sin v₀", "−0.958924", "v̇₀ · cos v₀ = 0 · cos 5", "0"],
            ["v₄", "v₁ + v₂", "10.693147", "v̇₁ + v̇₂ = 0.5 + 5", "5.5"],
            ["v₅", "v₄ − v₃", "11.652071", "v̇₄ − v̇₃ = 5.5 − 0", "5.5"]]
    col_w = [0.9, 1.6, 1.6, 4.2, 1.3]
    col_x = [1.6]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + w)
    _table(ax, rows, col_x, col_w, 7.9, 0.95, header, highlight={(6, 4): "#fdebd9"})
    _arrow(ax, (0.8, 6.9), (0.8, 0.6), color=BLUE, lw=3.0, scale=22)
    ax.text(0.45, 3.75, "computed top to bottom,\nprimal and tangent in lockstep", rotation=90, ha="center",
            va="center", fontsize=10, color=BLUE)
    ax.text(col_x[4] + col_w[4] / 2, -0.25, "= ∂f/∂x₁ (2,5)", ha="center", fontsize=11, color=ORANGE)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_dual_tangent(plt, path):
    import numpy as np
    xs = np.linspace(1.0, 3.2, 200)
    g = np.log(xs) + 5 * xs - math.sin(5)
    g2 = f(2, 5)
    h = 0.8
    sec = (f(2 + h, 5) - g2) / h
    tangent = g2 + 5.5 * (xs - 2)
    secant = g2 + sec * (xs - 2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    a1.plot(xs, g, color=BLACK, lw=2.2, label="g(x₁) = f(x₁, 5)")
    a1.plot(xs, tangent, color=ORANGE, lw=1.8, label="tangent line, slope 5.5 (the ε slot)")
    a1.plot(xs, secant, "--", color=BLUE, lw=1.6, label=f"secant through x₁ = 2 and 2.8, slope {sec:.3f}")
    a1.plot([2], [g2], "o", color=ORANGE, ms=9, zorder=5)
    a1.plot([2 + h], [f(2 + h, 5)], "s", color=BLUE, ms=8, zorder=5)
    a1.annotate("dual number 11.652 + 5.5ε:\npoint = primal slot, slope = ε slot", xy=(2, g2),
                xytext=(2.15, 8.0), fontsize=10, arrowprops=dict(arrowstyle="->"))
    a1.set_xlabel("x₁ (with x₂ held at 5)", fontsize=11)
    a1.set_ylabel("value of f", fontsize=11)
    a1.set_title("The curve and the two lines look alike at this scale", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(loc="upper left", fontsize=9.5)
    a2.axhline(0, color=ORANGE, lw=1.8, label="tangent line (zero gap by construction)")
    a2.plot(xs, g - tangent, color=BLACK, lw=2.2, label="curve minus tangent: touches 0 at x₁ = 2, flat there")
    a2.plot(xs, secant - tangent, "--", color=BLUE, lw=1.8,
            label=f"secant minus tangent: slope {sec - 5.5:.3f}, crosses 0 with a nonzero slope")
    a2.plot([2], [0], "o", color=ORANGE, ms=9, zorder=5)
    a2.plot([2 + h], [f(2 + h, 5) - (g2 + 5.5 * h)], "s", color=BLUE, ms=8, zorder=5)
    a2.text(1.05, -0.13, "ε is not a step on this axis: the dual\ncalculation uses no second point",
            fontsize=10, color=GREY)
    a2.set_xlabel("x₁ (with x₂ held at 5)", fontsize=11)
    a2.set_ylabel("vertical gap from the tangent line", fontsize=11)
    a2.set_title("Zoom: subtract the tangent line from everything", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(loc="lower right", fontsize=9)
    fig.suptitle("A dual number stores a value and the slope of the tangent, not the slope of a secant",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_direction(plt, path):
    import numpy as np
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.6))
    X1, X2 = np.meshgrid(np.linspace(1.2, 2.8, 200), np.linspace(4.2, 5.8, 200))
    Z = np.log(X1) + X1 * X2 - np.sin(X2)
    cs = a1.contour(X1, X2, Z, levels=np.arange(7, 18, 1.0), colors=GREY, linewidths=1.0)
    a1.clabel(cs, fmt="%g", fontsize=8)
    a1.plot([2], [5], "o", color=BLACK, ms=7)
    g = (5.5, 2 - math.cos(5))
    s = 0.12
    a1.annotate("", xy=(2 + s * g[0], 5 + s * g[1]), xytext=(2, 5),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.6, mutation_scale=16))
    a1.text(2 + s * g[0] + 0.02, 5 + s * g[1] + 0.05, "gradient (5.5, 1.716)\nlength 5.76 (drawn ×0.12)",
            color=ORANGE, fontsize=9.5)
    d = (2, -3)
    s2 = 0.15
    a1.annotate("", xy=(2 + s2 * d[0], 5 + s2 * d[1]), xytext=(2, 5),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, ls="--", mutation_scale=16))
    a1.text(2 + s2 * d[0] + 0.03, 5 + s2 * d[1] - 0.05, "direction d = (2, −3)\nlength √13 (drawn ×0.15)",
            color=BLUE, fontsize=9.5)
    a1.set_aspect("equal")
    a1.set_xlabel("x₁", fontsize=11)
    a1.set_ylabel("x₂", fontsize=11)
    a1.set_title("Contour lines of f near (2,5)", fontsize=11.5)
    ts = np.linspace(-0.15, 0.15, 200)
    vals = np.log(2 + 2 * ts) + (2 + 2 * ts) * (5 - 3 * ts) - np.sin(5 - 3 * ts)
    slope = 5 + 3 * math.cos(5)
    a2.plot(ts, vals, color=BLACK, lw=2.2, label="f(2 + 2t, 5 − 3t)")
    a2.plot(ts, f(2, 5) + slope * ts, "--", color=BLUE, lw=1.8,
            label=f"tangent at t = 0: slope {slope:.3f} per unit of t")
    a2.plot([0], [f(2, 5)], "o", color=BLACK, ms=7)
    a2.text(-0.145, f(2, 5) + 0.55, f"per unit distance: {slope:.3f} / √13 ≈ {slope / math.sqrt(13):.3f}",
            fontsize=10)
    a2.set_xlabel("t (position along the path (2,5) + t·(2,−3))", fontsize=11)
    a2.set_ylabel("value of f", fontsize=11)
    a2.set_title("f along the seeded path; the tangent is the JVP", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(loc="lower right", fontsize=9.5)
    fig.suptitle("A forward seed chooses a straight path; the tangent is the slope of f along it", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_tape(plt, path):
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(-0.3, 14.3)
    ax.set_ylim(-1.7, 7.4)
    ax.axis("off")
    ax.set_title("A tape: written left to right by the forward pass, read right to left by the backward pass",
                 fontsize=12.5)
    recs = [("0  v₋₁", "2", "(input)"), ("1  v₀", "5", "(input)"), ("2  v₁", "0.693", "← 0 : 1/2"),
            ("3  v₂", "10", "← 0 : 5\n← 1 : 2"), ("4  v₃", "−0.959", "← 1 : cos 5"),
            ("5  v₄", "10.693", "← 2 : 1\n← 3 : 1"), ("6  v₅", "11.652", "← 5 : 1\n← 4 : −1")]
    w, top = 1.95, 5.2
    xs = [0.2 + i * 2.0 for i in range(7)]
    for x, (lab, val, par) in zip(xs, recs):
        ax.add_patch(Rectangle((x, top - 2.4), w, 2.4, facecolor="#f4f4f4", edgecolor=BLACK, lw=1.3))
        ax.text(x + w / 2, top - 0.35, "record " + lab, ha="center", fontsize=9.5, weight="bold")
        ax.text(x + w / 2, top - 0.85, "value " + val, ha="center", fontsize=9.5)
        ax.text(x + w / 2, top - 1.65, par, ha="center", va="center", fontsize=9.2, color=PURPLE)
    ax.text(7.0, top - 2.75, "each link '← p : c' = parent record p and the local partial c, computed during "
            "the forward pass", ha="center", fontsize=9.5, color=PURPLE)
    _arrow(ax, (0.3, 6.6), (13.9, 6.6), color=BLUE, lw=2.6, scale=20)
    ax.text(7.0, 6.85, "forward pass: append one record per operation", ha="center", fontsize=10.5, color=BLUE)
    adj = ["5.5", "1.716", "1", "1", "−1", "1", "1 (seed)"]
    ybox = 0.0
    for x, a in zip(xs, adj):
        ax.add_patch(Rectangle((x + 0.25, ybox - 0.45), w - 0.5, 0.9, facecolor="#fdebd9", edgecolor=BLACK, lw=1.2))
        ax.text(x + w / 2, ybox, a, ha="center", va="center", fontsize=10)
    ax.text(-0.25, ybox, "adjoints", ha="right", va="center", fontsize=10, color=ORANGE)
    _arrow(ax, (13.9, -0.95), (0.3, -0.95), color=ORANGE, lw=2.6, scale=20)
    ax.text(7.0, -1.45, "backward pass: visit records 6, 5, …, 0; add adjoint[child] × partial into "
            "adjoint[parent]", ha="center", fontsize=10.5, color=ORANGE)
    links = [(2, 0), (3, 0), (3, 1), (4, 1), (5, 2), (5, 3), (6, 5), (6, 4)]
    for child, parent in links:
        sx = xs[child] + w / 2 - 0.15
        ex = xs[parent] + w / 2 + 0.15
        _arrow(ax, (sx, 0.5), (ex, 0.5), color=GREY, lw=1.1, rad=0.35, scale=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_reverse_table(plt, path):
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(-0.4, 12.0)
    ax.set_ylim(-1.2, 6.2)
    ax.axis("off")
    ax.set_title("Reverse mode at (2,5), seed v̄₅ = 1: adjoints flow from the output back to the inputs\n"
                 "circled numbers give the order of the eight updates; two arrivals at a node add",
                 fontsize=12)
    adj = {"v-1": "x̄₁ = v̄₋₁\n= 5 + 1/2 = 5.5", "v0": "x̄₂ = v̄₀\n= −cos 5 + 2 ≈ 1.716",
           "v1": "v̄₁ = 1", "v2": "v̄₂ = 1", "v3": "v̄₃ = −1", "v4": "v̄₄ = 1", "v5": "v̄₅ = 1 (seed)"}
    for label, (x, y, _) in NODES.items():
        face = "#fdebd9" if label in ("v-1", "v0") else "#ffffff"
        _box(ax, (x, y), 2.5 if label in ("v-1", "v0") else BW, BH, adj[label], face=face, size=10)
    rev = [("v5", "v4", "×1", 1), ("v5", "v3", "×(−1)", 2), ("v4", "v1", "×1", 3), ("v4", "v2", "×1", 4),
           ("v3", "v0", "×cos 5", 5), ("v2", "v-1", "×5", 6), ("v2", "v0", "×2", 7), ("v1", "v-1", "×1/2", 8)]
    for child, parent, lab, k in rev:
        (xc, yc, _), (xp, yp, _) = NODES[child], NODES[parent]
        wp = 2.5 if parent in ("v-1", "v0") else BW
        s, e = (xc - BW / 2, yc), (xp + wp / 2, yp)
        _arrow(ax, s, e, color=ORANGE, lw=2.0)
        mx, my = (s[0] + e[0]) / 2, (s[1] + e[1]) / 2
        ax.text(mx, my + 0.22, lab, ha="center", fontsize=9.5, color=BLACK,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none"))
        ax.text(mx, my - 0.25, str(k), ha="center", va="center", fontsize=9, color="white",
                bbox=dict(boxstyle="circle,pad=0.2", facecolor=BLUE, edgecolor="none"))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_jvp_vjp(plt, path):
    from matplotlib.patches import Rectangle
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.4))
    J = [[5, 2], [4, 1]]
    for ax, mode in ((a1, "jvp"), (a2, "vjp")):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        for i in range(2):
            for j in range(2):
                hl = (mode == "jvp")
                face = ["#e8f1f8", "#fdebd9"][j] if hl else ["#e8f1f8", "#fdebd9"][i]
                ax.add_patch(Rectangle((3 + 1.4 * j, 4.6 - 1.4 * i), 1.4, 1.4, facecolor=face, edgecolor=BLACK))
                ax.text(3.7 + 1.4 * j, 5.3 - 1.4 * i, str(J[i][j]), ha="center", va="center", fontsize=15)
        ax.text(1.8, 4.6, "J =", fontsize=15, va="center")
    a1.set_title("J d: forward mode, one pass, seed d on the inputs", fontsize=11.5)
    a1.text(3.7, 6.45, "× 1", ha="center", fontsize=12, color=BLUE)
    a1.text(5.1, 6.45, "× (−1)", ha="center", fontsize=12, color=ORANGE)
    a1.text(4.4, 7.2, "d = (1, −1): one weight per column (per input)", ha="center", fontsize=10.5)
    a1.text(4.4, 2.3, "J d = 1·(5, 4) + (−1)·(2, 1) = (3, 3)", ha="center", fontsize=12)
    a1.text(4.4, 1.4, "a combination of the columns of J", ha="center", fontsize=10.5, color=GREY)
    a2.set_title("Jᵀ w: reverse mode, one pass, seed w on the outputs", fontsize=11.5)
    a2.text(6.2, 5.3, "× 1", va="center", fontsize=12, color=BLUE)
    a2.text(6.2, 3.9, "× 2", va="center", fontsize=12, color=ORANGE)
    a2.text(4.4, 7.2, "w = (1, 2): one weight per row (per output)", ha="center", fontsize=10.5)
    a2.text(4.4, 2.3, "Jᵀ w = 1·(5, 2) + 2·(4, 1) = (13, 4)", ha="center", fontsize=12)
    a2.text(4.4, 1.4, "a combination of the rows of J", ha="center", fontsize=10.5, color=GREY)
    fig.suptitle("F(x₁,x₂) = (x₁x₂, x₁² + x₂) at (2,5). Check: w·(J d) = 1·3 + 2·3 = 9 = (Jᵀw)·d = 13 − 4",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_pass_count(plt, path):
    import numpy as np
    k = np.logspace(0, 6, 50)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.4))
    a1.loglog(k, k, "s-", color=BLUE, ms=4, markevery=6, label="forward mode: n passes")
    a1.loglog(k, 2 * k, "^-", color=GREY, ms=5, markevery=6, label="central differences: 2n evaluations")
    a1.loglog(k, np.ones_like(k), "o-", color=ORANGE, ms=5, markevery=6, label="reverse mode: 1 pass")
    a1.axvline(1e6, color=BLACK, ls=":", lw=1.2)
    a1.text(9e5, 3, "n = 10⁶\n(a small\nlanguage model)", ha="right", fontsize=9.5)
    a1.set_xlabel("number of inputs n (one output, m = 1)", fontsize=11)
    a1.set_ylabel("passes for the full Jacobian", fontsize=11)
    a1.set_title("A training loss: many inputs, one output", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(loc="upper left", fontsize=9.5)
    a2.loglog(k, k, "o-", color=ORANGE, ms=5, markevery=6, label="reverse mode: m passes")
    a2.loglog(k, np.ones_like(k), "s-", color=BLUE, ms=4, markevery=6, label="forward mode: 1 pass")
    a2.set_xlabel("number of outputs m (one input, n = 1)", fontsize=11)
    a2.set_ylabel("passes for the full Jacobian", fontsize=11)
    a2.set_title("A curve or a sensitivity study: one input, many outputs", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(loc="upper left", fontsize=9.5)
    fig.suptitle("Forward mode pays per input, reverse mode per output (each pass costs a few evaluations)",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_branch(plt, path):
    import numpy as np
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.4))
    t = np.linspace(-1, 1, 401)
    P = np.where(t >= 0, t * t, -t)
    a1.plot(t, P, color=BLACK, lw=2.2, label="P(t) = t² if t ≥ 0 else −t")
    a1.plot([-0.45, 0], [0.45, 0], "--", color=BLUE, lw=2.4, label="slope from the left: −1")
    a1.plot([0, 0.5], [0, 0], "-.", color=ORANGE, lw=2.4, label="slope from the right: 0 (AD returns this)")
    a1.plot([0], [0], "o", color=BLACK, ms=7)
    a1.set_xlabel("t", fontsize=11)
    a1.set_ylabel("P(t)", fontsize=11)
    a1.set_title("P has a corner at 0: no derivative, AD reports 0", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(loc="upper center", fontsize=9.5)
    a2.plot(t, np.sin(t), color=BLACK, lw=2.2, label="Q(t) = sin t for every t")
    a2.plot([-0.5, 0.5], [-0.5, 0.5], "--", color=BLUE, lw=2.0, label="true tangent at 0: slope 1")
    a2.plot([-0.4, 0.4], [0, 0], "-.", color=ORANGE, lw=2.4, label="AD on the branch t == 0: slope 0")
    a2.plot([0], [0], "o", mfc="white", mec=ORANGE, mew=2, ms=10)
    a2.annotate("branch 't == 0' returns\nthe constant 0 here", xy=(0, 0), xytext=(0.25, -0.6), fontsize=10,
                arrowprops=dict(arrowstyle="->"))
    a2.set_xlabel("t", fontsize=11)
    a2.set_ylabel("Q(t)", fontsize=11)
    a2.set_title("Q is smooth, but its branch at 0 is unstable: AD reports 0, not 1", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(loc="upper left", fontsize=9.5)
    fig.suptitle("AD differentiates the branch that ran, not the function", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_tolerance(plt, path):
    import numpy as np
    s = np.logspace(-1, 2, 100)
    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    ax.loglog(s, 1e-8 + 1e-7 * s, "-", color=BLUE, lw=2.0, label="FD allowance: atol 1e-8 + rtol 1e-7 × size")
    ax.loglog(s, 1e-12 + 1e-12 * s, "--", color=GREEN, lw=2.0, label="AD allowance: atol 1e-12 + rtol 1e-12 × size")
    ax.loglog(s, np.full_like(s, 5e-4), "-.", color=ORANGE, lw=2.0, label="three-decimal display: 5e-4")
    pts = [(5.851, 8.88e-16, "AD vs formula (mixed tangent)", "o", GREEN),
           (5.5, 6.66e-11, "FD vs formula, x₁", "s", BLUE), (1.716, 2.16e-11, "FD vs formula, x₂", "s", BLUE),
           (11.652, 7.15e-5, "display 11.652 vs float", "^", ORANGE),
           (1.716, 3.38e-4, "display 1.716 vs float", "^", ORANGE)]
    for x, y, lab, m, c in pts:
        ax.plot([x], [y], m, color=c, ms=9, mec=BLACK)
        ax.text(x * 1.12, y * 0.45, lab, fontsize=9.5)
    ax.set_xlim(0.1, 100)
    ax.set_ylim(1e-17, 1e-2)
    ax.set_xlabel("size of the numbers compared, max(|a|, |b|)", fontsize=11)
    ax.set_ylabel("gap |a − b|  or  allowance", fontsize=11)
    ax.set_title("Each pair of routes has its own allowance; a point below a line passes that test", fontsize=12)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
FIGURES = {
    "DOC01_fd_error.png": fig_fd_error,
    "DOC01_graph.png": fig_graph,
    "DOC01_forward_table.png": fig_forward_table,
    "DOC01_dual_tangent.png": fig_dual_tangent,
    "DOC01_direction.png": fig_direction,
    "DOC01_tape.png": fig_tape,
    "DOC01_reverse_table.png": fig_reverse_table,
    "DOC01_jvp_vjp.png": fig_jvp_vjp,
    "DOC01_pass_count.png": fig_pass_count,
    "DOC01_branch.png": fig_branch,
    "DOC01_tolerance.png": fig_tolerance,
}


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES.items():
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(out):
        print(p.name)
