"""fNN01.py -- figures for prereq neural-network chapter 01 (neurons and representations).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set. Target 0 is always
a circle and target 1 is always a triangle, lines differ by style and carry text labels, so no
information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
XOR_T = (0, 1, 1, 0)
AND_T = (0, 0, 0, 1)


def _arrow(ax, tail, tip, color, style="-", width=2.4):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _label(ax, xy, text, color=BLACK, size=10, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def _points(ax, pts, targets, size=120):
    """Target 0: blue circle. Target 1: orange triangle."""
    for (x, y), t in zip(pts, targets):
        if t == 1:
            ax.scatter([x], [y], marker="^", s=size * 1.2, color=ORANGE, edgecolor=BLACK, zorder=5)
        else:
            ax.scatter([x], [y], marker="o", s=size, color=BLUE, edgecolor=BLACK, zorder=5)


def _legend_points(ax, loc="upper right", size=9):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=BLUE, markeredgecolor=BLACK, linestyle="", markersize=9,
                      label="target 0 (circle)"),
               Line2D([], [], marker="^", color=ORANGE, markeredgecolor=BLACK, linestyle="", markersize=10,
                      label="target 1 (triangle)")]
    ax.legend(handles=handles, loc=loc, fontsize=size, framealpha=0.95)


def _boundary(ax, w1, w2, b, lim, color=BLACK, style="-", shade=True, label=None):
    """Draw w1*x1 + w2*x2 + b = 0 inside the square [lim0, lim1]^2 and shade the side where a >= 0."""
    import numpy as np
    lo, hi = lim
    g = np.linspace(lo, hi, 201)
    xx, yy = np.meshgrid(g, g)
    a = w1 * xx + w2 * yy + b
    if shade:
        ax.contourf(xx, yy, a, levels=[0, 1e9], colors=["#fde9d9"], alpha=0.8)
    ax.contour(xx, yy, a, levels=[0], colors=[color], linestyles=[style], linewidths=2.0)
    if label:
        ax.plot([], [], color=color, linestyle=style, linewidth=2.0, label=label)


def fig_neuron_by_hand(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("One neuron, x = (2, −1), w = (3, 4), b = 1: multiply, add, add the bias, activate",
                 fontsize=11)

    def box(x, y, text, face, w=2.0, h=0.9, size=11):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, facecolor=face, edgecolor=BLACK, linewidth=1.2))
        ax.text(x, y, text, ha="center", va="center", fontsize=size)

    box(1.2, 5.5, "x₁ = 2", "#e8f1f8")
    box(1.2, 3.5, "x₂ = −1", "#e8f1f8")
    box(1.2, 1.3, "bias b = 1", "#eeeeee")
    box(4.5, 5.5, "w₁x₁ = 3·2 = 6", "#fdebd9", w=3.1, size=10)
    box(4.5, 3.5, "w₂x₂ = 4·(−1) = −4", "#fdebd9", w=3.1, size=10)
    box(8.0, 3.5, "a = 6 + (−4) + 1\n= 3", "#e3f4ee", w=2.6, h=1.5, size=10)
    box(11.2, 3.5, "h = φ(a)\n= max(0, 3) = 3", "#f6e6f0", w=2.4, h=1.5, size=10)
    for tail, tip in (((2.2, 5.5), (2.95, 5.5)), ((2.2, 3.5), (2.95, 3.5)), ((6.05, 5.5), (6.9, 4.25)),
                      ((6.05, 3.5), (6.7, 3.5)), ((2.2, 1.3), (6.9, 2.9)), ((9.3, 3.5), (10.0, 3.5))):
        _arrow(ax, tail, tip, BLACK, width=1.5)
    ax.text(2.55, 5.85, "×3", fontsize=10, ha="center")
    ax.text(2.55, 3.85, "×4", fontsize=10, ha="center")
    ax.text(8.0, 5.1, "preactivation", fontsize=10, ha="center", color=GREEN)
    ax.text(11.2, 5.1, "activation (output)", fontsize=10, ha="center", color=PURPLE)
    ax.text(4.4, 6.5, "weighted inputs", fontsize=10, ha="center", color=ORANGE)
    ax.text(1.2, 6.5, "inputs (data)", fontsize=10, ha="center", color=BLUE)

    a = [t / 10 for t in range(-50, 91)]
    bx.plot(a, [max(0.0, t) for t in a], color=PURPLE, linewidth=2.4, label="ReLU: h = max(0, a)")
    bx.plot(a, a, color=GREY, linewidth=1.4, linestyle="--", label="identity: h = a")
    for name, val, dx, dy in (("A", 3, -1.2, 1.0), ("B", -3, -0.6, 0.9), ("C", 8, -0.3, -1.1), ("D", 0, 1.5, -1.0),
                              ("E", -1, -0.4, 2.3)):
        bx.scatter([val], [max(0, val)], s=70, color=ORANGE, edgecolor=BLACK, zorder=5)
        text = f"{name}: a = {val}\nh = {max(0, val)}".replace("-", "−")
        bx.annotate(text, xy=(val, max(0, val)), xytext=(val + dx, max(0, val) + dy), fontsize=9, ha="center",
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    bx.axhline(0, color=BLACK, linewidth=0.8)
    bx.axvline(0, color=BLACK, linewidth=0.8)
    bx.set_xlabel("preactivation a", fontsize=11)
    bx.set_ylabel("output h", fontsize=11)
    bx.set_title("The five hand inputs on the ReLU graph:\nnegative a gives 0, positive a passes through",
                 fontsize=11)
    bx.grid(True, color="#dddddd")
    bx.set_ylim(-2.5, 9.5)
    bx.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_constant_model_loss(plt, path):
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    th = [t / 50 for t in range(0, 401)]
    ax.plot(th, [(t - 2) ** 2 + (t - 6) ** 2 for t in th], color=BLUE, linewidth=2.4,
            label="total loss (θ−2)² + (θ−6)² = 2(θ−4)² + 8")
    ax.plot(th, [(t - 2) ** 2 for t in th], color=GREY, linewidth=1.3, linestyle="--", label="loss on y = 2: (θ−2)²")
    ax.plot(th, [(t - 6) ** 2 for t in th], color=GREY, linewidth=1.3, linestyle=":", label="loss on y = 6: (θ−6)²")
    ax.scatter([4], [8], s=110, color=ORANGE, edgecolor=BLACK, zorder=5)
    _label(ax, (4, 4.6), "lowest point: θ = 4, loss 8", size=10)
    for t in (2, 3, 5, 6):
        v = (t - 2) ** 2 + (t - 6) ** 2
        ax.scatter([t], [v], s=45, color=BLUE, edgecolor=BLACK, zorder=5)
        _label(ax, (t, v + 2.6), f"θ={t}: {v}", size=9)
    ax.set_xlabel("parameter θ (the one number the constant model predicts)", fontsize=11)
    ax.set_ylabel("squared loss", fontsize=11)
    ax.set_title("Learning as choosing a parameter: the loss is a function of θ, lowest at θ = 4", fontsize=11)
    ax.set_ylim(0, 42)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_decision_boundary(plt, path):
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    lim = (-4.5, 5.5)
    _boundary(ax, 3, 4, 1, lim)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd")
    ax.axhline(0, color=BLACK, linewidth=0.8)
    ax.axvline(0, color=BLACK, linewidth=0.8)
    _arrow(ax, (1, -1), (4, 3), ORANGE)
    _label(ax, (4.25, 3.45), "w = (3, 4)", color=ORANGE, size=11)
    _arrow(ax, (1, -1), (-3, 2), GREEN, style="--", width=2.0)
    _label(ax, (-3.2, 2.5), "along the line:\n(−4, 3)", color=GREEN, size=10)
    # right-angle mark at (1,-1) between unit directions (0.6,0.8) and (-0.8,0.6)
    s = 0.35
    p1 = (1 + s * 0.6, -1 + s * 0.8)
    p2 = (p1[0] - s * 0.8, p1[1] + s * 0.6)
    p3 = (1 - s * 0.8, -1 + s * 0.6)
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=BLACK, linewidth=1.3)
    pts = (("A", (2, -1), 3), ("B", (0, -1), -3), ("C", (1, 1), 8), ("D", (-1, 0.5), 0), ("E", (-2, 1), -1))
    for name, (x, y), a in pts:
        marker = "^" if a >= 0 else "o"
        ax.scatter([x], [y], marker=marker, s=110, color=ORANGE if a >= 0 else BLUE, edgecolor=BLACK, zorder=6)
        dx, dy = {"A": (0.25, -0.55), "B": (-0.2, -0.55), "C": (0.3, 0.5), "D": (-0.2, 0.55), "E": (-0.6, -0.5)}[name]
        _label(ax, (x + dx, y + dy), f"{name}: a = {a}".replace("-", "−"), size=10)
    _label(ax, (2.6, -3.4), "boundary a = 0:\n3x₁ + 4x₂ + 1 = 0\nx₂ = −(3/4)x₁ − 1/4", size=10)
    _label(ax, (2.4, 4.8), "shaded side: a ≥ 0, predict 1", size=10)
    _label(ax, (-2.6, -3.6), "white side: a < 0,\npredict 0", size=10)
    ax.set_xlabel("first input x₁", fontsize=11)
    ax.set_ylabel("second input x₂", fontsize=11)
    ax.set_title("The decision boundary of one neuron is a line, and the weight vector w\n"
                 "is perpendicular to it and points to the side where a is positive", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_weight_bias_grid(plt, path):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2))
    cases = (((1, 2, -2), "start: w = (1, 2), b = −2"),
             ((3, 2, -2), "w₁ raised 1 → 3:\nthe line turns, steeper"),
             ((1, -2, -2), "w₂ sign flipped 2 → −2:\nthe line turns, the positive side moves below"),
             ((1, 2, 0), "b raised −2 → 0:\nsame tilt, the line slides through (0, 0)"),
             ((1, 2, -4), "b lowered −2 → −4:\nsame tilt, the line slides away along w"),
             ((3, 6, -6), "all three multiplied by 3:\nthe SAME line, a three times as large"))
    lim = (-3.5, 4.5)
    for ax, ((w1, w2, b), title) in zip(axes.ravel(), cases):
        _boundary(ax, w1, w2, b, lim)
        if (w1, w2, b) != (1, 2, -2):
            _boundary(ax, 1, 2, -2, lim, color=GREY, style=":", shade=False)
        # a point on the line: closest to the origin, -b*w/|w|^2
        n2 = w1 * w1 + w2 * w2
        px, py = -b * w1 / n2, -b * w2 / n2
        scale = 1.0 if n2 < 20 else 1 / 3
        _arrow(ax, (px, py), (px + w1 * scale, py + w2 * scale), ORANGE)
        _label(ax, (px + w1 * scale + 0.1, py + w2 * scale + 0.45 * (1 if w2 > 0 else -1)),
               "w" if scale == 1.0 else "w (drawn at 1/3 length)", color=ORANGE, size=10)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.grid(True, color="#dddddd")
        ax.axhline(0, color=BLACK, linewidth=0.8)
        ax.axvline(0, color=BLACK, linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x₁", fontsize=10)
        ax.set_ylabel("x₂", fontsize=10)
        ax.text(-3.3, -3.25, f"a = {w1}x₁ + ({w2})x₂ + ({b})".replace("-", "−"), fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    fig.suptitle("What each parameter does to the boundary (solid: this panel; dotted grey: the start; shaded: a ≥ 0)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xor_no_line(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 6.0))
    lim = (-0.6, 1.9)
    _boundary(ax, 1, 1, -1.5, lim)
    _points(ax, CORNERS, AND_T)
    for (x, y), s in zip(CORNERS, ("a = −1.5", "a = −0.5", "a = −0.5", "a = 0.5")):
        _label(ax, (x, y - 0.17), s, size=9)
    ax.set_title("AND: one line works.  a = x₁ + x₂ − 1.5,\nonly (1, 1) is on the shaded side a ≥ 0", fontsize=11)
    _legend_points(ax, loc="upper left")
    tries = (((1, 1, -0.5), "-", "x₁ + x₂ − 0.5 ≥ 0: 3 of 4 right, (1,1) wrong"),
             ((-1, -1, 1.5), "--", "−x₁ − x₂ + 1.5 ≥ 0: 3 of 4 right, (0,0) wrong"),
             ((1, -1, -0.5), ":", "x₁ − x₂ − 0.5 ≥ 0: 3 of 4 right, (0,1) wrong"))
    for (w1, w2, b), style, text in tries:
        _boundary(bx, w1, w2, b, lim, style=style, shade=False, label=text)
    _points(bx, CORNERS, XOR_T)
    bx.legend(loc="upper center", fontsize=8.5, bbox_to_anchor=(0.5, -0.12), framealpha=0.95)
    bx.set_title("XOR: the two triangles sit on one diagonal, the two circles\non the other. Every line tried "
                 "gets at most 3 of 4 right", fontsize=11)
    for a_ in (ax, bx):
        a_.set_xlim(*lim)
        a_.set_ylim(*lim)
        a_.set_aspect("equal")
        a_.set_xticks([0, 1])
        a_.set_yticks([0, 1])
        a_.grid(True, color="#dddddd")
        a_.set_xlabel("first input x₁", fontsize=11)
        a_.set_ylabel("second input x₂", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _hidden_panels(plt, path, hidden, out, title_right, hlabel, lim_h, note_xy, annotate):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 7.4))
    _points(ax, CORNERS, XOR_T)
    for (x, y) in CORNERS:
        _label(ax, (x, y - 0.17), f"({x}, {y})", size=10)
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(-0.6, 1.9)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("first input x₁", fontsize=11)
    ax.set_ylabel("second input x₂", fontsize=11)
    ax.set_title("Input space: no single line separates\ntriangles (target 1) from circles (target 0)", fontsize=11)
    _legend_points(ax, loc="upper center")
    _boundary(bx, out[0], out[1], out[2], lim_h)
    _points(bx, [hidden(x) for x in CORNERS], XOR_T)
    annotate(bx)
    bx.set_xlim(*lim_h)
    bx.set_ylim(*lim_h)
    bx.set_xlabel(hlabel[0], fontsize=11)
    bx.set_ylabel(hlabel[1], fontsize=11)
    bx.set_title(title_right, fontsize=11)
    _label(bx, note_xy, "shaded: output score ≥ 0,\npredict 1", size=9)
    for a_ in (ax, bx):
        a_.set_aspect("equal")
        a_.grid(True, color="#dddddd")
        a_.axhline(0, color=BLACK, linewidth=0.8)
        a_.axvline(0, color=BLACK, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xor_hidden_relu(plt, path):
    def hidden(x):
        return (max(0, x[0] - x[1]), max(0, x[1] - x[0]))

    def annotate(bx):
        _label(bx, (0.0, -0.22), "(0,0) and (1,1)\nboth land on (0, 0)", size=9)
        _label(bx, (1.0, -0.17), "(1,0) lands on (1, 0)", size=9)
        _label(bx, (0.32, 1.12), "(0,1) lands on (0, 1)", size=9)
        _label(bx, (0.95, 0.75), "line h₁ + h₂ − 0.5 = 0", size=9)

    _hidden_panels(plt, path, hidden, (1, 1, -0.5),
                   "Hidden space (ReLU features): the same four examples,\nnow one line separates them",
                   ("hidden feature h₁ = max(0, x₁ − x₂)", "hidden feature h₂ = max(0, x₂ − x₁)"),
                   (-0.6, 1.9), (1.3, 1.6), annotate)


def fig_xor_hidden_tanh(plt, path):
    def hidden(x):
        s = x[0] + x[1]
        return (math.tanh(s - 0.5), math.tanh(s - 1.5))

    def annotate(bx):
        _label(bx, (-0.46, -1.1), "(0,0) lands on\n(−0.462, −0.905)", size=9)
        _label(bx, (0.47, -0.72), "(0,1) and (1,0) both\nland on (0.462, −0.462)", size=9)
        _label(bx, (0.62, 0.68), "(1,1) lands on\n(0.905, 0.462)", size=9)
        _label(bx, (-0.55, 0.42), "line 4h₁ − 4h₂ − 2.7 = 0", size=9)

    _hidden_panels(plt, path, hidden, (4, -4, -2.7),
                   "Hidden space (tanh features): the two triangles coincide,\nand one line cuts them from both circles",
                   ("hidden feature h₁ = tanh(x₁ + x₂ − 0.5)", "hidden feature h₂ = tanh(x₁ + x₂ − 1.5)"),
                   (-1.4, 1.4), (0.75, -1.15), annotate)


def fig_tanh_sigmoid(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    t = [k / 20 for k in range(-100, 101)]
    ax.plot(t, [math.tanh(u) for u in t], color=BLUE, linewidth=2.4, label="tanh(a)")
    ax.plot(t, [max(0.0, u) for u in t], color=GREY, linewidth=1.3, linestyle="--", label="ReLU(a), for comparison")
    for u, dx, dy in ((-1.5, -1.0, -0.22), (-0.5, 1.5, -0.2), (0.5, 1.3, -0.22), (1.5, 0.2, -0.3)):
        ax.scatter([u], [math.tanh(u)], s=60, color=ORANGE, edgecolor=BLACK, zorder=5)
        _label(ax, (u + dx, math.tanh(u) + dy), f"tanh({u}) = {math.tanh(u):.3f}".replace("-", "−"), size=9)
    ax.axhline(1, color=GREY, linewidth=0.8, linestyle=":")
    ax.axhline(-1, color=GREY, linewidth=0.8, linestyle=":")
    ax.set_ylim(-1.5, 2.0)
    ax.set_xlabel("preactivation a", fontsize=11)
    ax.set_ylabel("hidden value h", fontsize=11)
    ax.set_title("tanh: smooth, zero at zero, always between −1 and 1\n(dotted lines: never reached)", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    bx.plot(t, [1 / (1 + math.exp(-u)) for u in t], color=PURPLE, linewidth=2.4, label="sigmoid: p = 1/(1+e^(−z))")
    for u, dx, dy in ((-0.927876, -2.2, 0.08), (0.0, -1.3, 0.09), (0.996937, 1.9, -0.09)):
        p = 1 / (1 + math.exp(-u))
        bx.scatter([u], [p], s=60, color=ORANGE, edgecolor=BLACK, zorder=5)
        _label(bx, (u + dx, p + dy), f"z = {u:.3f}\np = {p:.3f}".replace("-", "−"), size=9)
    bx.axhline(0.5, color=BLACK, linewidth=0.9, linestyle="--")
    _label(bx, (-3.6, 0.55), "threshold p = 1/2", size=9)
    bx.axhline(1, color=GREY, linewidth=0.8, linestyle=":")
    bx.axhline(0, color=GREY, linewidth=0.8, linestyle=":")
    bx.set_ylim(-0.1, 1.1)
    bx.set_xlabel("logit z", fontsize=11)
    bx.set_ylabel("p", fontsize=11)
    bx.set_title("sigmoid: turns any logit into a number between 0 and 1;\nz ≥ 0 exactly when p ≥ 1/2", fontsize=11)
    bx.legend(loc="upper left", fontsize=9)
    for a_ in (ax, bx):
        a_.grid(True, color="#dddddd")
        a_.axvline(0, color=BLACK, linewidth=0.8)
    ax.axhline(0, color=BLACK, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = (("NN01_neuron_by_hand.png", fig_neuron_by_hand),
           ("NN01_constant_model_loss.png", fig_constant_model_loss),
           ("NN01_decision_boundary.png", fig_decision_boundary),
           ("NN01_weight_bias_grid.png", fig_weight_bias_grid),
           ("NN01_xor_no_line.png", fig_xor_no_line),
           ("NN01_xor_hidden_relu.png", fig_xor_hidden_relu),
           ("NN01_tanh_sigmoid.png", fig_tanh_sigmoid),
           ("NN01_xor_hidden_tanh.png", fig_xor_hidden_tanh))


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in FIGURES:
        path = outdir / name
        draw(plt, path)
        made.append(path)
    return made


if __name__ == "__main__":
    import sys
    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
