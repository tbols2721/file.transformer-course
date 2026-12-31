"""fNN14.py -- figures for prereq chapter NN14 (sequence networks and temporal gradients).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every coloured
element also carries a text label, a marker or a line style, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"


def _box(ax, xy, w, h, text, face="white", edge=BLACK, size=11, lw=1.4):
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Rectangle((xy[0] - w / 2, xy[1] - h / 2), w, h, facecolor=face, edgecolor=edge, linewidth=lw,
                               zorder=3))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=size, zorder=4)


def _arrow(ax, tail, tip, color=BLACK, style="-", lw=1.8, text=None, offset=(0, 0), size=10):
    ax.annotate("", xy=tip, xytext=tail, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=style, shrinkA=0, shrinkB=0,
                                mutation_scale=15))
    if text:
        ax.text((tail[0] + tip[0]) / 2 + offset[0], (tail[1] + tip[1]) / 2 + offset[1], text, color=color,
                fontsize=size, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9), zorder=5)


def scalar_bptt(x=(1.0, 0.5, -1.0), w_x=1.0, w_h=0.5, b=0.0, h0=0.0, direct=(0.0, 1.0, 2.0)):
    """Forward and reverse for the scalar tanh cell; returns a dict of per-step lists (index 0 is time 1)."""
    h = [h0]
    for v in x:
        h.append(math.tanh(v * w_x + h[-1] * w_h + b))
    T = len(x)
    g, zbar, cwh, sent = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
    future = 0.0
    for t in range(T, 0, -1):
        g[t - 1] = direct[t - 1] + future
        zbar[t - 1] = g[t - 1] * (1 - h[t] ** 2)
        cwh[t - 1] = h[t - 1] * zbar[t - 1]
        sent[t - 1] = zbar[t - 1] * w_h
        future = sent[t - 1]
    return dict(h=h, g=g, zbar=zbar, cwh=cwh, sent=sent, direct=list(direct), x=list(x))


def fig_unrolled(plt, path, steps=3):
    """The recurrent cell drawn once with a loop, and unrolled over time with the same weights in every copy."""
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(-1.2, 4.6 + 2.6 * steps)
    ax.set_ylim(-1.3, 4.3)
    ax.axis("off")
    ax.set_title("One recurrent cell, drawn folded (left) and unrolled over time (right).\n"
                 "Every unrolled copy uses the SAME three parameters W_x, W_h, b", fontsize=12.5)
    # folded
    _box(ax, (0.6, 2.0), 1.5, 0.9, "tanh cell\nW_x, W_h, b", face="#fde3cf")
    _box(ax, (0.6, 0.0), 1.0, 0.7, "x_t", face="#eeeeee")
    _arrow(ax, (0.6, 0.35), (0.6, 1.55), color=BLUE, text="W_x", offset=(0.42, 0))
    # Keep the feedback path outside the cell so its opaque box cannot hide it.
    ax.plot([1.35, 1.7, 1.7, -0.5, -0.5], [2.0, 2.0, 3.15, 3.15, 2.0],
            color=ORANGE, linestyle="--", linewidth=1.8, zorder=2)
    _arrow(ax, (-0.5, 2.0), (-0.15, 2.0), color=ORANGE, style="--")
    ax.text(0.6, 3.55, "h, fed back through W_h", color=ORANGE, fontsize=10, ha="center")
    ax.text(2.35, 2.0, "=", fontsize=22, ha="center", va="center")
    # unrolled
    x0 = 3.6
    _box(ax, (x0, 2.0), 1.0, 0.7, "h_0", face="#eeeeee")
    for t in range(1, steps + 1):
        cx = x0 + 2.6 * t
        _box(ax, (cx, 2.0), 1.5, 0.9, f"tanh cell\nh_{t}", face="#fde3cf")
        _box(ax, (cx, 0.0), 1.0, 0.7, f"x_{t}", face="#eeeeee")
        _arrow(ax, (cx, 0.35), (cx, 1.55), color=BLUE, text="W_x", offset=(0.42, 0))
        left = x0 + 2.6 * (t - 1) + (0.5 if t == 1 else 0.75)
        _arrow(ax, (left, 2.0), (cx - 0.75, 2.0), color=ORANGE, style="--", text="W_h", offset=(0, 0.3))
        ax.text(cx, 2.75, "+ b", fontsize=10, color=GREEN, ha="center")
        ax.text(cx, -0.75, f"time {t}", fontsize=10, color=GREY, ha="center")
    ax.text(x0 + 1.3 * (steps + 1), 3.55, "solid blue arrows: the one matrix W_x      dashed orange arrows: the one matrix W_h"
            "      + b: the one bias", fontsize=10, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bptt(plt, path, **settings):
    """Forward values and reverse adjoints of the three-step scalar example, with the shared-weight sum."""
    r = scalar_bptt(**settings)
    T = len(r["x"])
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    ax.set_xlim(-1.5, 3.2 * T + 4.6)
    ax.set_ylim(-3.4, 4.6)
    ax.axis("off")
    ax.set_title("Backpropagation through time on three steps: forward values (black, left to right),\n"
                 "adjoints (orange, right to left), and one contribution to dW_h per step (green)", fontsize=12.5)
    _box(ax, (0, 1.5), 1.3, 0.9, f"h_0\n{r['h'][0]:.4f}", face="#eeeeee")
    for t in range(1, T + 1):
        cx = 3.2 * t
        _box(ax, (cx, 1.5), 1.7, 1.0, f"h_{t} = tanh(z_{t})\n≈ {r['h'][t]:.4f}", face="#fde3cf")
        _arrow(ax, (cx - 3.2 + (0.65 if t == 1 else 0.85), 1.75), (cx - 0.85, 1.75), text="× W_h", offset=(0, 0.25))
        _box(ax, (cx, 3.6), 1.9, 0.7, f"direct seed {r['direct'][t - 1]:g}", face="#d6ebf7", size=10)
        _arrow(ax, (cx, 3.25), (cx, 2.0), color=ORANGE, style="--")
        tail = (cx - 0.85, 1.2)
        tip = (cx - 3.2 + (0.65 if t == 1 else 0.85), 1.2)
        _arrow(ax, tail, tip, color=ORANGE, style="--", text=f"sends {r['sent'][t - 1]:.4f}", offset=(0, -0.28))
        ax.text(cx, 0.35, f"total g_{t} ≈ {r['g'][t - 1]:.4f}\nz̄_{t} = g_{t}·(1 − h_{t}²) ≈ {r['zbar'][t - 1]:.4f}",
                fontsize=9.5, color=ORANGE, ha="center", va="center")
        _box(ax, (cx, -1.6), 2.5, 0.9, f"h_{t - 1} · z̄_{t}\n≈ {r['cwh'][t - 1]:.4f}", face="#e3f4ee", edge=GREEN, size=10)
        _arrow(ax, (cx, -0.25), (cx, -1.15), color=GREEN)
    total = sum(r["cwh"])
    _box(ax, (3.2 * T + 3.2, -1.6), 2.0, 0.9, f"dW_h = sum\n≈ {total:.4f}", face="#e3f4ee", edge=GREEN, size=11, lw=2.4)
    for t in range(1, T + 1):
        ax.text(3.2 * t + (1.6 if t < T else 1.72), -1.6, "+" if t < T else "=", fontsize=14, ha="center", va="center", color=GREEN)
    ax.text(3.2 * (T + 1) / 2, -2.9, "Shared W_h: add all three contributions BEFORE rounding. Values displayed to four decimal places.",
            fontsize=11, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def jacobian_norms(scales=(0.9, 1.0, 1.1), H=8, T=50, seed=0):
    """For each scale: sigma_max^t, the product norm along a small-state path, and along an input-driven path."""
    import numpy as np
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(H, H)))
    W_in = rng.normal(size=(H, H)) * 0.3
    inputs = rng.normal(size=(T, H))
    direction = rng.normal(size=H)
    out = {}
    for scale in scales:
        W = scale * Q
        curves = {}
        for name, drive in (("small", 0.0), ("driven", 1.0)):
            P = np.eye(H)
            h = 1e-3 * direction
            norms = []
            for t in range(T):
                h = np.tanh(drive * (inputs[t] @ W_in) + h @ W)
                P = P @ (W * (1 - h ** 2))
                norms.append(np.linalg.norm(P, 2))
            curves[name] = norms
        curves["bound"] = [scale ** t for t in range(1, T + 1)]
        out[scale] = curves
    return out


def fig_jacobian_norms(plt, path, scales=(0.9, 1.0, 1.1), T=50):
    """Norm of the product of step Jacobians against the number of steps, log axis, three weight scales."""
    data = jacobian_norms(scales=scales, T=T)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    styles = [(BLUE, "o", "-"), (BLACK, "s", "-"), (ORANGE, "^", "-"), (GREEN, "D", "-"), (PURPLE, "v", "-")]
    steps = list(range(1, T + 1))
    for ax, key, title in ((axes[0], "small", "W = scale × Q, Q orthogonal; states near zero:\nnorm stays close to the bound scale^t"),
                           (axes[1], "driven", "States pushed around by inputs: tanh slope < 1,\nevery curve falls below its dotted bound")):
        for (scale, curves), (c, m, ls) in zip(data.items(), styles):
            ax.semilogy(steps, curves[key], color=c, marker=m, markevery=7, linestyle=ls, linewidth=2,
                        label=f"σ_max = {scale:g}: measured")
            ax.semilogy(steps, curves["bound"], color=c, linestyle=":", linewidth=1.3,
                        label=f"σ_max = {scale:g}: bound σ_max^t")
        ax.set_xlabel("number of time steps t between the two states", fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.grid(True, which="major", color="#dddddd")
    axes[0].set_ylabel("2-norm of the product of t step Jacobians (log scale)", fontsize=11)
    axes[0].legend(fontsize=9, loc="lower left")
    axes[0].set_ylim(1e-12, 1e4)
    fig.suptitle("Temporal Jacobian products: σ_max < 1 forces decay; σ_max = 1 need not preserve length; σ_max > 1 allows growth",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def clipping_runs(T=50, h0=1.0, target=2.0, w=1.2, lr=0.001, steps=400, clip=1.0):
    """Loss histories for the scalar recurrence h_T = w^T h0 with and without clipping the gradient to `clip`."""
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("threshold must be finite and positive")
    runs = {}
    for name, c in (("no clipping", None), (f"clipped to norm {clip:g}", clip)):
        wt, losses = w, []
        for _ in range(steps):
            try:
                hT = (wt ** T) * h0
                L = 0.5 * (hT - target) ** 2
                g = (hT - target) * T * (wt ** (T - 1)) * h0
            except OverflowError:
                losses.append(float("inf"))
                break
            losses.append(L)
            if c is not None and abs(g) >= c:
                g = c / abs(g) * g
            wt = wt - lr * g
        runs[name] = losses
    return runs


def fig_clipping(plt, path, g=(3.0, 4.0), threshold=1.0):
    """Left: a gradient vector and its clipped version. Right: training with and without clipping."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    norm = math.hypot(*g)
    factor = threshold / norm if norm >= threshold else 1.0
    clipped = (g[0] * factor, g[1] * factor)
    lim = max(norm, threshold) * 1.15
    circle = plt.Circle((0, 0), threshold, fill=False, edgecolor=GREY, linestyle="--", linewidth=1.5)
    ax.add_patch(circle)
    ax.annotate("", xy=g, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.4, mutation_scale=18))
    ax.annotate("", xy=clipped, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3.2, mutation_scale=18))
    ax.text(g[0], g[1] + 0.12 * lim / 5, f"gradient ({g[0]:g}, {g[1]:g})\nnorm {norm:g}", color=ORANGE, fontsize=11,
            ha="center", va="bottom")
    ax.text(clipped[0] + 0.25 * lim / 5, clipped[1] - 0.1 * lim / 5, f"clipped ({clipped[0]:.2g}, {clipped[1]:.2g})\nnorm {math.hypot(*clipped):g}",
            color=BLUE, fontsize=11, ha="left", va="top")
    ax.text(-threshold * 0.72, -threshold * 0.95, f"circle of radius\nthreshold = {threshold:g}", color=GREY, fontsize=10, ha="center", va="top")
    ax.set_xlim(-lim * 0.45, lim)
    ax.set_ylim(-lim * 0.45, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color=BLACK, linewidth=0.8)
    ax.axvline(0, color=BLACK, linewidth=0.8)
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("first gradient component", fontsize=11)
    ax.set_ylabel("second gradient component", fontsize=11)
    ax.set_title("Clipping by norm: same direction, length cut to the threshold", fontsize=11.5)
    ax = axes[1]
    runs = clipping_runs()
    for (name, losses), (c, m, ls) in zip(runs.items(), ((ORANGE, "x", "--"), (BLUE, "o", "-"))):
        finite = [v for v in losses if math.isfinite(v)]
        ax.semilogy(range(len(finite)), [max(v, 1e-12) for v in finite], color=c, marker=m, markevery=40, linestyle=ls,
                    linewidth=2, markersize=8, label=name)
        if len(finite) < len(losses):
            ax.plot([len(finite) - 1], [finite[-1]], marker="X", markersize=15, color=c, linestyle="none", zorder=5)
            ax.annotate("no clipping: after ONE step\nw = −3.4 million and the\nloss overflows", xy=(len(finite) - 1, finite[-1]),
                        xytext=(120, finite[-1] / 30), fontsize=10, color=c, arrowprops=dict(arrowstyle="->", color=c))
    ax.set_xlabel("update step", fontsize=11)
    ax.set_ylabel("loss (log scale)", fontsize=11)
    ax.set_title("An exploding case: h_50 = w^50, start w = 1.2, learning rate 0.001", fontsize=11.5)
    ax.set_ylim(1e-6, 1e9)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_lstm(plt, path, gates=(0.5, 0.9, 0.99, 1.0), T=50):
    """Left: the LSTM cell with its cell-state route on top. Right: f^t for several forget-gate values."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    ax.set_xlim(-0.6, 10.6)
    ax.set_ylim(-0.9, 6.6)
    ax.axis("off")
    ax.set_title("One LSTM step. Top line: the cell state, changed only by × f and + i·g", fontsize=11.5)
    # cell-state line
    _arrow(ax, (0.0, 5.3), (2.4, 5.3), color=ORANGE, lw=2.6)
    _arrow(ax, (3.2, 5.3), (5.6, 5.3), color=ORANGE, lw=2.6)
    _arrow(ax, (6.4, 5.3), (10.2, 5.3), color=ORANGE, lw=2.6)
    ax.text(0.0, 5.75, "c_prev", fontsize=11, color=ORANGE, ha="left")
    ax.text(10.2, 5.75, "c", fontsize=11, color=ORANGE, ha="right")
    _box(ax, (2.8, 5.3), 0.8, 0.8, "×", face="#fde3cf", size=15)
    _box(ax, (6.0, 5.3), 0.8, 0.8, "+", face="#fde3cf", size=15)
    # gates
    for cx, name, fn in ((2.8, "f", "σ"), (4.5, "i", "σ"), (6.2, "g", "tanh"), (8.4, "o", "σ")):
        _box(ax, (cx, 2.2), 1.45, 0.9, f"{name} = {fn}(q_{name})", face="#d6ebf7", size=8.6)
        _arrow(ax, (cx, 0.5), (cx, 1.75), color=BLUE)
    _arrow(ax, (2.8, 2.65), (2.8, 4.9), color=BLUE, text="forget gate", offset=(-0.95, 0))
    _box(ax, (5.3, 3.8), 0.8, 0.7, "×", face="#fde3cf", size=14)
    _arrow(ax, (4.5, 2.65), (5.05, 3.45), color=BLUE)
    _arrow(ax, (6.2, 2.65), (5.55, 3.45), color=BLUE)
    _arrow(ax, (5.55, 4.15), (5.9, 4.9), color=BLUE, text="i·g", offset=(0.45, -0.05))
    _box(ax, (8.4, 3.8), 0.8, 0.7, "×", face="#fde3cf", size=14)
    _arrow(ax, (8.4, 2.65), (8.4, 3.45), color=BLUE, text="output gate", offset=(1.05, 0))
    _box(ax, (7.3, 4.55), 0.95, 0.6, "tanh", face="white", size=10)
    _arrow(ax, (7.3, 5.3), (7.3, 4.85), color=ORANGE)
    _arrow(ax, (7.6, 4.3), (8.1, 4.05), color=ORANGE)
    _arrow(ax, (8.8, 3.8), (10.2, 3.8), color=BLACK, lw=2.2)
    ax.text(10.2, 4.1, "h", fontsize=11, ha="right")
    ax.plot([0.0, 9.2], [0.5, 0.5], color=BLUE, linewidth=1.8)
    ax.text(0.0, 0.05, "x and h_prev feed every gate:  q_a = x W_a + h_prev U_a + b_a", fontsize=10, color=BLUE, ha="left")
    ax.text(5.2, -0.6, "c = f ⊙ c_prev + i ⊙ g          h = o ⊙ tanh(c)", fontsize=11, ha="center")
    ax = axes[1]
    styles = [(PURPLE, "v", ":"), (BLUE, "o", "--"), (GREEN, "D", "-."), (BLACK, "s", "-")]
    steps = list(range(0, T + 1))
    for f, (c, m, ls) in zip(gates, styles):
        ax.semilogy(steps, [max(f ** t, 1e-18) for t in steps], color=c, marker=m, markevery=10, linestyle=ls, linewidth=2,
                    label=f"f = {f:g}:  f^{T} = {f ** T:.2e}")
    ax.set_xlabel("number of steps t", fontsize=11)
    ax.set_ylabel("direct cell route  f^t  (log scale)", fontsize=11)
    ax.set_title("The direct route c_prev → c multiplies by f at each step", fontsize=11.5)
    ax.set_ylim(1e-17, 10)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def path_influence(lengths=(2, 4, 8, 16, 32, 64), d=16, draws=7, scale=0.9):
    """Median influence of the first input on the last output: tanh RNN against one self-attention layer."""
    import numpy as np
    rnn, att = [], []
    for n in lengths:
        r_vals, a_vals = [], []
        for k in range(draws):
            rng = np.random.default_rng(1000 * n + k)
            x = rng.normal(size=(n, d))
            Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
            W_h = scale * Q
            W_x = rng.normal(size=(d, d)) / np.sqrt(d)
            W_q, W_k, W_v = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
            h = np.zeros(d)
            J = None
            for t in range(n):
                h = np.tanh(x[t] @ W_x + h @ W_h)
                slope = 1 - h ** 2
                J = W_x * slope if t == 0 else J @ (W_h * slope)
            r_vals.append(np.linalg.norm(J))
            q = x[-1] @ W_q
            scores = (x @ W_k) @ q / np.sqrt(d)
            a = np.exp(scores - scores.max())
            a = a / a.sum()
            values = x @ W_v
            out = a @ values
            jac = a[0] * W_v + np.outer(W_k @ q / np.sqrt(d), a[0] * (values[0] - out))
            a_vals.append(np.linalg.norm(jac))
        rnn.append(float(np.median(r_vals)))
        att.append(float(np.median(a_vals)))
    return list(lengths), rnn, att


def fig_path_length(plt, path, lengths=(2, 4, 8, 16, 32, 64), scale=0.9):
    """Left: the path from the first input to the last output in both architectures. Right: measured influence."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    ax.set_xlim(-0.8, 9.6)
    ax.set_ylim(-0.8, 7.4)
    ax.axis("off")
    ax.set_title("From the first input to the last output (n = 5 drawn)", fontsize=11.5)
    n = 5
    ax.text(-0.6, 7.0, "Recurrent network: n steps, one after another", fontsize=11, ha="left")
    for t in range(n):
        cx = 0.4 + 2.1 * t
        _box(ax, (cx, 4.2), 0.95, 0.6, f"x_{t + 1}", face="#eeeeee", size=10)
        _box(ax, (cx, 5.9), 0.95, 0.6, f"h_{t + 1}", face="#fde3cf", size=10)
        on_path = t == 0
        _arrow(ax, (cx, 4.5), (cx, 5.6), color=ORANGE if on_path else GREY, lw=2.6 if on_path else 1.0)
        if t < n - 1:
            _arrow(ax, (cx + 0.48, 5.9), (cx + 1.62, 5.9), color=ORANGE, lw=2.6, text=f"step {t + 2}", offset=(0, 0.3), size=9)
    ax.text(0.4 - 0.75, 5.05, "step 1", color=ORANGE, fontsize=9, ha="center")
    ax.text(-0.6, 3.0, "Self-attention layer: one step", fontsize=11, ha="left")
    for t in range(n):
        cx = 0.4 + 2.1 * t
        _box(ax, (cx, 0.0), 0.95, 0.6, f"x_{t + 1}", face="#eeeeee", size=10)
        _box(ax, (cx, 2.0), 0.95, 0.6, f"out_{t + 1}", face="#d6ebf7", size=10)
        if t == 0:
            _arrow(ax, (cx + 0.2, 0.3), (0.4 + 2.1 * (n - 1) - 0.3, 1.7), color=ORANGE, lw=2.6, text="step 1", offset=(0, 0.3), size=9)
        else:
            _arrow(ax, (cx, 0.3), (0.4 + 2.1 * (n - 1), 1.7), color=GREY, lw=1.0, style=":")
    ax = axes[1]
    ns, rnn, att = path_influence(lengths=lengths, scale=scale)
    ax.loglog(ns, rnn, color=ORANGE, marker="s", linestyle="--", linewidth=2, markersize=8, label="tanh RNN (σ_max = %g): n steps" % scale)
    ax.loglog(ns, att, color=BLUE, marker="o", linestyle="-", linewidth=2, markersize=8, label="one self-attention layer: 1 step")
    ax.loglog(ns, [att[0] * ns[0] / v for v in ns], color=GREY, linestyle=":", linewidth=1.5, label="reference: proportional to 1/n")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(v) for v in ns])
    ax.minorticks_off()
    ax.set_xticks(ns)
    ax.set_xticklabels([str(v) for v in ns])
    ax.set_xlabel("sequence length n (log scale)", fontsize=11)
    ax.set_ylabel("Frobenius norm of d(last output)/d(first input) (log scale)", fontsize=11)
    ax.set_title("Measured influence of the first input on the last output", fontsize=11.5)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = [("NN14_unrolled.png", fig_unrolled), ("NN14_bptt.png", fig_bptt), ("NN14_jacobian_norms.png", fig_jacobian_norms),
           ("NN14_clipping.png", fig_clipping), ("NN14_lstm.png", fig_lstm), ("NN14_path_length.png", fig_path_length)]


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
