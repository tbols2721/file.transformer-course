"""fNN02.py -- figures for prereq neural-network chapter 02 (gradients and backpropagation).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; curves also differ
by line style and marker and carry text labels, so no information is carried by colour alone.

The worked network (two inputs, two tanh hidden units, one sigmoid output) and its example are the ones
of the chapter: x = (2, -1), y = 0, W = [[0.5, 0.2], [-0.3, 0.4]], b = (0.1, -0.2), v = (0.6, -0.5), c = 0.3.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"

X = (2.0, -1.0)
Y = 0.0
PARAMS = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]   # W11 W12 W21 W22 b1 b2 v1 v2 c
NAMES = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]


def forward(p, x=X, y=Y):
    a1 = p[4] + p[0] * x[0] + p[1] * x[1]
    a2 = p[5] + p[2] * x[0] + p[3] * x[1]
    h1, h2 = math.tanh(a1), math.tanh(a2)
    z = p[8] + p[6] * h1 + p[7] * h2
    prob = 1.0 / (1.0 + math.exp(-z))
    loss = max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))
    return {"a1": a1, "a2": a2, "h1": h1, "h2": h2, "z": z, "p": prob, "loss": loss}


def gradient(p, x=X, y=Y):
    f = forward(p, x, y)
    delta = f["p"] - y
    d1 = delta * p[6] * (1 - f["h1"] ** 2)
    d2 = delta * p[7] * (1 - f["h2"] ** 2)
    return [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * f["h1"], delta * f["h2"], delta]


def _label(ax, xy, text, color=BLACK, size=10, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def fig_secant_tangent(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    xs = [k / 50 for k in range(100, 226)]
    ax.plot(xs, [t * t for t in xs], color=BLUE, linewidth=2.4, label="f(x) = x²")
    for eps, style, color in ((1.0, "--", ORANGE), (0.5, "-.", PURPLE)):
        slope = 6 + eps
        ax.plot(xs, [9 + slope * (t - 3) for t in xs], color=color, linestyle=style, linewidth=1.6,
                label=f"secant through x = 3 and x = {3 + eps:g}: slope {slope:g}")
        ax.scatter([3 + eps], [(3 + eps) ** 2], color=color, edgecolor=BLACK, s=55, zorder=5)
    ax.plot(xs, [9 + 6 * (t - 3) for t in xs], color=BLACK, linewidth=1.6, label="tangent at x = 3: slope 6")
    ax.scatter([3], [9], color=BLACK, s=70, zorder=6)
    _label(ax, (2.72, 10.6), "(3, 9)", size=10)
    ax.set_xlabel("input x", fontsize=11)
    ax.set_ylabel("output f(x)", fontsize=11)
    ax.set_title("Secant slopes [f(3+ε) − f(3)]/ε = 6 + ε\napproach the tangent slope 6 as ε shrinks", fontsize=11)
    ax.set_ylim(2, 21)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper left", fontsize=9)
    eps_list = [1, 0.5, 0.25, 0.1, 0.01, -0.01, -0.1, -0.25, -0.5, -1]
    bx.scatter(eps_list, [6 + e for e in eps_list], color=ORANGE, edgecolor=BLACK, s=60, zorder=5,
               label="difference quotient at ε (never evaluated at ε = 0)")
    bx.plot([-1.1, 1.1], [4.9, 7.1], color=GREY, linewidth=1.2, linestyle="--", label="the line 6 + ε")
    bx.scatter([0], [6], facecolor="white", edgecolor=BLACK, s=110, zorder=6, label="limit value 6 (open circle: ε = 0 is excluded)")
    bx.axhline(6, color=BLACK, linewidth=0.8, linestyle=":")
    bx.set_xlabel("step ε", fontsize=11)
    bx.set_ylabel("difference quotient", fontsize=11)
    bx.set_title("The quotient as a function of the step:\nfrom both sides it approaches 6", fontsize=11)
    bx.grid(True, color="#dddddd")
    bx.legend(loc="upper left", fontsize=8.5)
    bx.set_ylim(4.6, 8.2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_step_size(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    etas = [k / 400 for k in range(0, 101)]
    ax.plot(etas, [(30 * e - 3) ** 2 for e in etas], color=BLUE, linewidth=2.4)
    for e, text, dx, dy in ((0.0, "η = 0: loss 9\n(start)", 0.03, 1.6), (0.05, "η = 0.05: loss 2.25", 0.045, 2.5),
                            (0.1, "η = 0.1: loss 0", 0.0, 2.2), (0.2, "η = 0.2: loss 9\n(no gain)", -0.03, 2.2),
                            (0.25, "η = 0.25: loss 20.25\n(worse than the start)", -0.055, 0.0)):
        ax.scatter([e], [(30 * e - 3) ** 2], color=ORANGE, edgecolor=BLACK, s=60, zorder=5)
        _label(ax, (e + dx, (30 * e - 3) ** 2 + dy), text, size=9)
    ax.plot(etas[:21], [9 - 180 * e for e in etas[:21]], color=GREY, linestyle="--", linewidth=1.4)
    _label(ax, (0.03, -0.4), "first-order prediction\n9 − 180η (dashed)", size=9)
    ax.set_xlabel("learning rate η", fontsize=11)
    ax.set_ylabel("loss after one step", fontsize=11)
    ax.set_title("One-weight model: loss after one gradient step, (30η − 3)².\nη = 0.5 gives 144, far above this frame", fontsize=11)
    ax.set_ylim(-2.5, 23)
    ax.grid(True, color="#dddddd")

    g = gradient(PARAMS)
    g2 = sum(t * t for t in g)
    start = forward(PARAMS)["loss"]
    etas2 = [k / 20 for k in range(0, 241)]
    losses = [forward([p - e * gi for p, gi in zip(PARAMS, g)])["loss"] for e in etas2]
    bx.plot(etas2, losses, color=BLUE, linewidth=2.4)
    bx.axhline(start, color=BLACK, linewidth=0.9, linestyle=":")
    _label(bx, (9.5, start + 0.13), f"starting loss {start:.4f}", size=9)
    bx.plot([0, 1.0], [start, start - g2 * 1.0], color=GREY, linestyle="--", linewidth=1.4)
    _label(bx, (6.8, 0.6), "first-order prediction:\nthe dashed line at the left", size=9)
    for e, dx, dy in ((0.5, 1.9, 0.12), (2.0, 1.2, -0.2), (5.0, 1.6, -0.12), (10.0, -1.5, 0.15)):
        val = forward([p - e * gi for p, gi in zip(PARAMS, g)])["loss"]
        bx.scatter([e], [val], color=ORANGE, edgecolor=BLACK, s=60, zorder=5)
        _label(bx, (e + dx, val + dy), f"η = {e:g}: {val:.4f}", size=9)
    bx.set_xlabel("learning rate η", fontsize=11)
    bx.set_ylabel("loss after one step", fontsize=11)
    bx.set_title("The chapter's 2-2-1 network: loss after one step along −gradient.\nSmall η lowers the loss; large η raises it", fontsize=11)
    bx.set_ylim(0, 4.2)
    bx.grid(True, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bce_curves(plt, path):
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ps = [k / 1000 for k in range(5, 996)]
    ax.plot(ps, [-math.log(p) for p in ps], color=BLUE, linewidth=2.4, label="target y = 1: loss −ln p")
    ax.plot(ps, [-math.log(1 - p) for p in ps], color=ORANGE, linewidth=2.4, linestyle="--",
            label="target y = 0: loss −ln(1 − p)")
    marks = ((0.5, -math.log(0.5), "p = 0.5: 0.693\n(either target)", -0.27, 0.12, "o"),
             (0.9, -math.log(0.9), "p = 0.9, y = 1: 0.105", -0.17, 0.45, "s"),
             (0.9, -math.log(0.1), "p = 0.9, y = 0: 2.303", -0.2, 0.35, "^"),
             (0.758890, -math.log(1 - 0.758890), "the chapter's example\np = 0.759, y = 0: 1.423", -0.24, 0.55, "D"))
    for p, val, text, dx, dy, m in marks:
        ax.scatter([p], [val], color=GREEN, edgecolor=BLACK, s=70, zorder=5, marker=m)
        _label(ax, (p + dx, val + dy), text, size=9)
    ax.set_xlabel("p = probability the model assigns to class one", fontsize=11)
    ax.set_ylabel("binary cross-entropy loss", fontsize=11)
    ax.set_title("Binary cross-entropy: small when p is on the target's side,\nunbounded as a confident prediction goes wrong",
                 fontsize=11)
    ax.set_ylim(0, 5.3)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_slopes(plt, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    t = [k / 20 for k in range(-120, 121)]
    sig = [1 / (1 + math.exp(-u)) for u in t]
    ax.plot(t, sig, color=PURPLE, linewidth=2.2, label="sigmoid p = σ(z)")
    ax.plot(t, [s * (1 - s) for s in sig], color=ORANGE, linewidth=2.2, linestyle="--", label="its slope p(1 − p)")
    z0 = forward(PARAMS)["z"]
    p0 = forward(PARAMS)["p"]
    ax.scatter([z0, z0], [p0, p0 * (1 - p0)], color=GREEN, edgecolor=BLACK, s=60, zorder=5)
    _label(ax, (z0 + 2.2, p0 - 0.07), f"z = {z0:.3f}: p = {p0:.3f}", size=9)
    _label(ax, (z0 + 2.3, p0 * (1 - p0) + 0.06), f"slope = {p0 * (1 - p0):.3f}", size=9)
    _label(ax, (-3.9, 0.31), "largest slope 1/4 at z = 0", size=9)
    ax.set_xlabel("logit z", fontsize=11)
    ax.set_title("Sigmoid and its slope: the slope is at most 1/4\nand nearly 0 far from z = 0 (saturation)", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    bx.plot(t, [math.tanh(u) for u in t], color=BLUE, linewidth=2.2, label="tanh(a)")
    bx.plot(t, [1 - math.tanh(u) ** 2 for u in t], color=ORANGE, linewidth=2.2, linestyle="--", label="its slope 1 − tanh²(a)")
    f = forward(PARAMS)
    for name, a, h, dx, dy in (("a₁", f["a1"], f["h1"], 2.4, 0.14), ("a₂", f["a2"], f["h2"], -2.6, 0.12)):
        bx.scatter([a], [1 - h * h], color=GREEN, edgecolor=BLACK, s=60, zorder=5)
        _label(bx, (a + dx, 1 - h * h + dy), f"{name} = {a:g}: slope {1 - h * h:.3f}".replace("-", "−"), size=9)
    bx.set_xlabel("preactivation a", fontsize=11)
    bx.set_title("tanh and its slope: the slope is 1 at a = 0\nand nearly 0 where tanh is flat", fontsize=11)
    bx.legend(loc="upper left", fontsize=9)
    for a_ in (ax, bx):
        a_.grid(True, color="#dddddd")
        a_.axhline(0, color=BLACK, linewidth=0.8)
        a_.axvline(0, color=BLACK, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_graph(plt, path):
    f = forward(PARAMS)
    g = gradient(PARAMS)
    delta = f["p"] - Y
    bar = {"loss": 1.0, "p": 1.0 / (1.0 - f["p"]), "z": delta, "h1": delta * PARAMS[6], "h2": delta * PARAMS[7],
           "a1": g[4], "a2": g[5],
           "x1": g[4] * PARAMS[0] + g[5] * PARAMS[2], "x2": g[4] * PARAMS[1] + g[5] * PARAMS[3]}
    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    ax.set_title("The 2-2-1 network as a graph. In each box: the forward value (computed left to right) and the adjoint\n"
                 "∂ℓ/∂(that value) (computed right to left). On each arrow: the local derivative of the arrow's head with "
                 "respect to its tail", fontsize=11)
    pos = {"x1": (1.0, 5.6), "x2": (1.0, 2.2), "a1": (4.0, 5.6), "a2": (4.0, 2.2), "h1": (7.2, 5.6), "h2": (7.2, 2.2),
           "z": (10.0, 3.9), "p": (12.3, 3.9), "loss": (14.6, 3.9)}
    val = {"x1": X[0], "x2": X[1], **f}
    show = {"x1": "x₁", "x2": "x₂", "a1": "a₁", "a2": "a₂", "h1": "h₁", "h2": "h₂", "z": "z", "p": "p", "loss": "ℓ"}
    face = {"x1": "#e8f1f8", "x2": "#e8f1f8", "a1": "#e3f4ee", "a2": "#e3f4ee", "h1": "#f6e6f0", "h2": "#f6e6f0",
            "z": "#e3f4ee", "p": "#f6e6f0", "loss": "#fdebd9"}
    w, h = 1.7, 1.15
    for k, (cx, cy) in pos.items():
        ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=face[k], edgecolor=BLACK, linewidth=1.2))
        ax.text(cx, cy + 0.3, show[k], ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(cx, cy, f"value {val[k]:.6f}".replace("-", "−"), ha="center", va="center", fontsize=9, color=BLUE)
        ax.text(cx, cy - 0.32, f"adjoint {bar[k]:.6f}".replace("-", "−"), ha="center", va="center", fontsize=9, color=ORANGE)

    def edge(a, b, text, off=(0, 0.22), shrink=0.0):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        sx, ex = x0 + w / 2, x1 - w / 2
        sy = y0 + (y1 - y0) * 0.0
        ey = y1 + (y0 - y1) * shrink
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=14))
        t_ = 0.5
        ax.text(sx + (ex - sx) * t_ + off[0], sy + (ey - sy) * t_ + off[1], text, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9))

    edge("x1", "a1", "W₁₁ = 0.5")
    edge("x1", "a2", "W₂₁ = −0.3", off=(-0.75, 0.75), shrink=0.12)
    edge("x2", "a1", "W₁₂ = 0.2", off=(-0.75, -0.75), shrink=0.12)
    edge("x2", "a2", "W₂₂ = 0.4", off=(0, -0.22))
    edge("a1", "h1", f"1 − h₁²\n= {1 - f['h1'] ** 2:.6f}", off=(0, 0.38))
    edge("a2", "h2", f"1 − h₂²\n= {1 - f['h2'] ** 2:.6f}", off=(0, -0.38))
    edge("h1", "z", "v₁ = 0.6", off=(0.35, 0.3), shrink=0.1)
    edge("h2", "z", "v₂ = −0.5", off=(0.35, -0.3), shrink=0.1)
    edge("z", "p", f"p(1 − p)\n= {f['p'] * (1 - f['p']):.6f}", off=(0, 0.95))
    edge("p", "loss", f"1/(1 − p)\n= {1 / (1 - f['p']):.6f}", off=(0, 0.95))
    ax.text(4.0, 7.0, "b₁ = 0.1 enters a₁ with local derivative 1:  ∂ℓ/∂b₁ = adjoint of a₁\n"
                      "W₁ₖ enters a₁ with local derivative xₖ:  ∂ℓ/∂W₁ₖ = (adjoint of a₁)·xₖ", fontsize=9, ha="center",
            va="center", color=GREY)
    ax.text(4.0, 0.8, "b₂ = −0.2 enters a₂ with local derivative 1:  ∂ℓ/∂b₂ = adjoint of a₂\n"
                      "W₂ₖ enters a₂ with local derivative xₖ:  ∂ℓ/∂W₂ₖ = (adjoint of a₂)·xₖ", fontsize=9, ha="center",
            va="center", color=GREY)
    ax.text(11.2, 6.3, "c = 0.3 enters z with local derivative 1:  ∂ℓ/∂c = adjoint of z\n"
                      "vⱼ enters z with local derivative hⱼ:  ∂ℓ/∂vⱼ = (adjoint of z)·hⱼ", fontsize=9, ha="center",
            va="center", color=GREY)
    ax.text(11.8, 1.5, "blue: forward value        orange: adjoint (target y = 0)\n"
                       "adjoint of a tail = Σ over its outgoing arrows of\n(adjoint of the head) × (number on the arrow)",
            fontsize=9.5, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor=GREY))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fd_errors():
    """Largest absolute error over the nine parameters, for central and forward differences, per step size."""
    exact = gradient(PARAMS)
    base = forward(PARAMS)["loss"]
    rows = []
    for k in range(1, 14):
        eps = 10.0 ** (-k)
        worst_c = worst_f = 0.0
        for i in range(9):
            up = list(PARAMS)
            dn = list(PARAMS)
            up[i] += eps
            dn[i] -= eps
            lu, ld = forward(up)["loss"], forward(dn)["loss"]
            worst_c = max(worst_c, abs((lu - ld) / (2 * eps) - exact[i]))
            worst_f = max(worst_f, abs((lu - base) / eps - exact[i]))
        rows.append((eps, worst_c, worst_f))
    return rows


def fig_fd_error(plt, path):
    rows = fd_errors()
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    eps = [r[0] for r in rows]
    ax.loglog(eps, [r[1] for r in rows], marker="o", color=BLUE, linewidth=2, label="central difference [L(θ+ε·e_r) − L(θ−ε·e_r)]/(2ε)")
    ax.loglog(eps, [r[2] for r in rows], marker="s", color=ORANGE, linewidth=2, linestyle="--",
              label="forward difference [L(θ+ε·e_r) − L(θ)]/ε")
    ax.axvline(1e-6, color=BLACK, linewidth=0.9, linestyle=":")
    ax.text(1.4e-6, 2e-3, "ε = 10⁻⁶\n(the laboratory's\nstandard step)", fontsize=9, va="center")
    ax.text(3e-3, 2e-10, "too large:\nthe curve bends\n(truncation error)", fontsize=9, ha="center")
    ax.text(3e-12, 2e-10, "too small:\nsubtraction of nearly\nequal floats\n(rounding error)", fontsize=9, ha="center")
    ax.set_xlabel("step size ε (logarithmic axis)", fontsize=11)
    ax.set_ylabel("largest |numerical − backprop| over the 9 parameters", fontsize=11)
    ax.set_title("Finite-difference error against step size for the chapter's network:\n"
                 "smallest in the middle, worse at both ends", fontsize=11)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(loc="upper center", fontsize=9)
    ax.set_ylim(1e-13, 1e0)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = (("NN02_secant_tangent.png", fig_secant_tangent),
           ("NN02_step_size.png", fig_step_size),
           ("NN02_bce_curves.png", fig_bce_curves),
           ("NN02_slopes.png", fig_slopes),
           ("NN02_graph.png", fig_graph),
           ("NN02_fd_error.png", fig_fd_error))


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
