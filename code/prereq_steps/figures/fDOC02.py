"""fDOC02.py -- figures for prereq/documents/02_adam/TUTORIAL.md (step-by-step layer).

make(outdir) draws every figure of the walkthrough into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every line or
marker also differs by shape or style and carries a text label, so no information is carried by
colour alone. Every number is computed here with the update lines of Kingma and Ba's Algorithm 1.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")


def adam_path(grad, theta0, steps, alpha, beta1=0.9, beta2=0.999, eps=1e-8):
    """Run Algorithm 1 from theta0 (a list) with grad(theta) -> list; return the list of thetas."""
    theta = list(theta0)
    m = [0.0] * len(theta)
    v = [0.0] * len(theta)
    path = [list(theta)]
    for t in range(1, steps + 1):
        g = grad(theta)
        for j in range(len(theta)):
            m[j] = beta1 * m[j] + (1 - beta1) * g[j]
            v[j] = beta2 * v[j] + (1 - beta2) * g[j] * g[j]
            theta[j] -= alpha * (m[j] / (1 - beta1 ** t)) / (math.sqrt(v[j] / (1 - beta2 ** t)) + eps)
        path.append(list(theta))
    return path


# ----------------------------------------------------------------------------------------------
def fig_ema_weights(plt, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    beta, t = 0.9, 20
    ages = list(range(t))
    weights = [(1 - beta) * beta ** k for k in ages]
    a1.bar(ages, weights, color=BLUE, edgecolor=BLACK, label="weight of the value of age k: 0.1 × 0.9^k")
    a1.bar([t + 1.5], [beta ** t], color=GREY, edgecolor=BLACK, hatch="//",
           label=f"weight left on r₀ = 0: 0.9²⁰ = {beta ** t:.3f}")
    a1.set_xticks(list(range(0, t, 4)) + [t + 1.5])
    a1.set_xticklabels([str(k) for k in range(0, t, 4)] + ["r₀"])
    a1.set_xlabel("age k of a value (steps ago)", fontsize=11)
    a1.set_ylabel("weight in r₂₀", fontsize=11)
    a1.set_title("β = 0.9 at step t = 20", fontsize=11.5)
    a1.legend(fontsize=9.5)
    ts = list(range(1, 61))
    for b, style, col in [(0.5, "o-", ORANGE), (0.9, "s-", BLUE), (0.99, "^-", GREEN)]:
        a2.plot(ts, [1 - b ** k for k in ts], style, color=col, ms=4, markevery=5, label=f"β = {b}: 1 − β^t")
    a2.axhline(1.0, color=GREY, ls=":", lw=1.0)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("total weight on observed values", fontsize=11)
    a2.set_title("How fast the average reaches the data's scale", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9.5, loc="lower right")
    fig.suptitle("An exponential moving average: weight by age, and the weight still on the starting zero",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bias_correction(plt, path):
    g, b1, b2, eps = 0.4, 0.9, 0.999, 1e-8
    steps = 200
    m = v = 0.0
    rows = []
    for t in range(1, steps + 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        rows.append((t, m / g, v / (g * g), mh / g, vh / (g * g), (m / (math.sqrt(v) + eps)),
                     mh / (math.sqrt(vh) + eps)))
    ts = [r[0] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    a1.plot(ts, [r[1] for r in rows], "-", color=BLUE, lw=2, label="m_t / 0.4 (raw first moment)")
    a1.plot(ts, [r[2] for r in rows], "--", color=ORANGE, lw=2, label="v_t / 0.16 (raw second moment)")
    a1.plot(ts, [r[3] for r in rows], "o", color=BLUE, ms=3, markevery=8, label="m̂_t / 0.4 (corrected)")
    a1.plot(ts, [r[4] for r in rows], "s", color=ORANGE, ms=3, markevery=8, label="v̂_t / 0.16 (corrected)")
    a1.set_ylim(0, 1.1)
    a1.set_xlabel("step t", fontsize=11)
    a1.set_ylabel("estimate ÷ true value (1 = correct)", fontsize=11)
    a1.set_title("Constant gradient 0.4, β₁ = 0.9, β₂ = 0.999", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(fontsize=9.5, loc="center right")
    a2.plot(ts, [r[5] for r in rows], "-", color=PURPLE, lw=2, label="uncorrected: α m_t / (√v_t + ε)")
    a2.plot(ts, [r[6] for r in rows], "--", color=GREEN, lw=2, label="corrected: α m̂_t / (√v̂_t + ε)")
    peak = max(rows, key=lambda r: r[5])
    a2.annotate(f"peak {peak[5]:.2f}α at t = {peak[0]}", xy=(peak[0], peak[5]), xytext=(60, 5.2),
                fontsize=10, arrowprops=dict(arrowstyle="->"))
    a2.annotate("t = 1: 3.16α", xy=(1, rows[0][5]), xytext=(25, 2.2), fontsize=10,
                arrowprops=dict(arrowstyle="->"))
    a2.set_ylim(0, 7.5)
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("step size ÷ α", fontsize=11)
    a2.set_title("Step size with and without the correction", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9.5, loc="upper right")
    fig.suptitle("The bias correction removes the weight on the zero start; without it early steps are too large",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_moment_vs_variance(plt, path):
    cases = [("always 2", [2.0, 2.0]), ("1 or 3", [1.0, 3.0]), ("−1 or 5", [-1.0, 5.0])]
    fig, ax = plt.subplots(figsize=(10.0, 5.5))
    width = 0.25
    for i, (label, vals) in enumerate(cases):
        mean = sum(vals) / 2
        raw = sum(x * x for x in vals) / 2
        sd = math.sqrt(raw - mean * mean)
        ax.bar(i - width, mean, width, color=BLUE, edgecolor=BLACK, label="mean E[G]" if i == 0 else None)
        ax.bar(i, math.sqrt(raw), width, color=ORANGE, edgecolor=BLACK, hatch="..",
               label="√E[G²] (population root moment)" if i == 0 else None)
        ax.bar(i + width, sd, width, color=GREY, edgecolor=BLACK, hatch="//",
               label="standard deviation √Var(G)" if i == 0 else None)
        ax.text(i, -0.55, f"ratio E[G]/√E[G²] = {mean / math.sqrt(raw):.2f}", ha="center", fontsize=10.5)
        if sd == 0:
            ax.text(i + width, 0.12, "0", ha="center", fontsize=11)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"G equally likely {c[0]}" if c[0] != "always 2" else "G always 2" for c in cases],
                       fontsize=10.5)
    ax.set_ylim(-0.8, 4.0)
    ax.axhline(0, color=BLACK, lw=0.8)
    ax.set_ylabel("value", fontsize=11)
    ax.set_title("Same mean 2: more variance raises √E[G²] and lowers E[G]/√E[G²]",
                 fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def worst_case_ratio(b1, b2, t):
    """Max over nonzero histories, eps=0; 0<=b1<1, 0<b2<1, t>=1.

    The positive second-moment weights make the Cauchy-Schwarz divisions valid.
    """
    s = 0.0
    for k in range(t):
        w = (1 - b1) * b1 ** k / (1 - b1 ** t)
        u = (1 - b2) * b2 ** k / (1 - b2 ** t)
        s += w * w / u
    return math.sqrt(s)


def fig_step_size(plt, path):
    eps = 1e-8
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    ss = [10.0 ** (k / 8) for k in range(-96, 1)]
    a1.semilogx(ss, [s / (s + eps) for s in ss], "-", color=BLUE, lw=2, label="ε outside: s / (s + ε)")
    a1.semilogx(ss, [s / math.sqrt(s * s + eps) for s in ss], "--", color=ORANGE, lw=2,
                label="ε inside: s / √(s² + ε)")
    a1.plot([1e-8], [0.5], "o", color=BLUE, ms=8)
    a1.plot([1e-4], [1 / math.sqrt(2)], "s", color=ORANGE, ms=8)
    a1.text(1.5e-8, 0.45, "s = ε: half a step", fontsize=10)
    a1.text(1.5e-4, 0.64, "s = √ε = 10⁻⁴: 0.707", fontsize=10)
    a1.set_xlabel("steady gradient size s (ε = 10⁻⁸)", fontsize=11)
    a1.set_ylabel("step size ÷ α", fontsize=11)
    a1.set_title("Where ε matters", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(fontsize=10, loc="upper left")
    ts = sorted(set([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000, 3000]))
    for (b1, b2), style, col in [((0.9, 0.999), "o-", PURPLE), ((0.9, 0.99), "s-", GREEN), ((0.9, 0.9), "^-", BLACK)]:
        a2.semilogx(ts, [worst_case_ratio(b1, b2, t) for t in ts], style, color=col, ms=5,
                    label=f"β₁ = {b1}, β₂ = {b2}: exact worst case")
    a2.axhline(0.1 / math.sqrt(0.001), color=PURPLE, ls=":", lw=1.4)
    a2.text(1.1, 3.35, "paper's bound for (0.9, 0.999): 3.16", fontsize=9.5, color=PURPLE)
    a2.axhline(1.0, color=GREEN, ls=":", lw=1.4)
    a2.text(1.1, 1.12, "paper's bound for the other two: 1", fontsize=9.5, color=GREEN)
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("largest possible step ÷ α (ε = 0)", fontsize=11)
    a2.set_title("The step-size bound: exact worst case over all histories", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9.5, loc="upper left")
    fig.suptitle("Adam's step: about α for steady gradients far above ε, but neither always α nor bounded by α",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIXTURE_GRADS = [[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.5, -0.5, 0.0], [1.0, 1.0, 1.0], [-2.0, 0.0, 1.0]]


def fixture_trace():
    """The hand fixture: theta0=[1,-2,3], beta1=beta2=1/2, alpha=1/10, eps=1/2."""
    theta, m, v = [1.0, -2.0, 3.0], [0.0] * 3, [0.0] * 3
    cells, thetas = [], [list(theta)]
    for t, g in enumerate(FIXTURE_GRADS, start=1):
        row = []
        for j in range(3):
            m[j] = 0.5 * m[j] + 0.5 * g[j]
            v[j] = 0.5 * v[j] + 0.5 * g[j] * g[j]
            c = 1 - 0.5 ** t
            upd = 0.1 * (m[j] / c) / (math.sqrt(v[j] / c) + 0.5)
            theta[j] -= upd
            row.append((m[j], v[j], upd))
        cells.append(row)
        thetas.append(list(theta))
    return cells, thetas


def fig_fixture_grid(plt, path):
    from matplotlib.patches import Rectangle
    cells, thetas = fixture_trace()
    fig = plt.figure(figsize=(12.0, 7.0))
    ax = fig.add_axes([0.05, 0.42, 0.9, 0.5])
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title("Hand fixture, five steps: each coordinate keeps its own m and v (β₁ = β₂ = 1/2, α = 0.1, ε = 0.5)",
                 fontsize=12)
    for t in range(5):
        ax.text(1.5 + t, 3.75, f"step {t + 1}\ng = {FIXTURE_GRADS[t]}", ha="center", va="center", fontsize=9)
    for j in range(3):
        ax.text(0.5, 2.7 - j, f"coordinate {j + 1}", ha="center", va="center", fontsize=10.5, weight="bold")
        for t in range(5):
            mm, vv, uu = cells[t][j]
            face = "#ffffff"
            if j == 0 and t == 1:
                face = "#fdebd9"
            if j == 2 and t < 3:
                face = "#e6e6e6"
            ax.add_patch(Rectangle((1.05 + t, 2.25 - j), 0.9, 0.9, facecolor=face, edgecolor=BLACK, lw=1.0))
            ax.text(1.5 + t, 2.7 - j, f"m = {mm:.4g}\nv = {vv:.4g}\nupdate = {uu:.4g}", ha="center",
                    va="center", fontsize=9)
    ax.text(3.0, -0.25, "shaded cell: m cancels to 0, no move.  Grey cells: zero gradient so far, m = v = 0, and ε keeps the update at 0 (not 0/0)",
            ha="center", fontsize=9.5, color=GREY)
    a2 = fig.add_axes([0.1, 0.07, 0.85, 0.28])
    ts = list(range(6))
    for j, (style, col) in enumerate([("o-", BLUE), ("s-", ORANGE), ("^-", GREEN)]):
        a2.plot(ts, [th[j] - thetas[0][j] for th in thetas], style, color=col,
                label=f"coordinate {j + 1}: θ_t − θ₀")
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("change from θ₀", fontsize=10)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9, loc="lower left", ncol=3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def adamw_runs(steps=500):
    """Two weights with mean-zero random loss gradients of scale 10 and 0.01; decay lambda = 0.1."""
    alpha, b1, b2, eps, lam = 0.01, 0.9, 0.999, 1e-8, 0.1
    rng = random.Random(0)
    signs = [rng.choice((-1.0, 1.0)) for _ in range(steps)]
    scales = [10.0, 0.01]
    out = {}
    for kind in ("none", "Adam+L2", "AdamW"):
        theta, m, v = [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]
        hist = [list(theta)]
        for t in range(1, steps + 1):
            for j in range(2):
                g = scales[j] * signs[t - 1]
                if kind == "Adam+L2":
                    g = g + lam * theta[j]
                elif kind == "AdamW":
                    theta[j] -= alpha * lam * theta[j]
                m[j] = b1 * m[j] + (1 - b1) * g
                v[j] = b2 * v[j] + (1 - b2) * g * g
                theta[j] -= alpha * (m[j] / (1 - b1 ** t)) / (math.sqrt(v[j] / (1 - b2 ** t)) + eps)
            hist.append(list(theta))
        out[kind] = hist
    return out


def fig_adamw(plt, path):
    runs = adamw_runs()
    ts = list(range(len(runs["none"])))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, kind in zip(axes, ("Adam+L2", "AdamW")):
        ax.plot(ts, [h[0] for h in runs["none"]], ":", color=GREY, lw=1.5, label="no decay (both weights)")
        ax.plot(ts, [h[0] for h in runs[kind]], "-", color=BLUE, lw=2,
                label="weight A (loss gradients ±10)")
        ax.plot(ts, [h[1] for h in runs[kind]], "--", color=ORANGE, lw=2,
                label="weight B (loss gradients ±0.01)")
        ax.set_xlabel("step t", fontsize=11)
        ax.set_title("Adam with an L2 penalty (λθ added to g)" if kind == "Adam+L2"
                     else "AdamW (θ shrunk by αλ each step)", fontsize=11.5)
        ax.grid(True, color="#dddddd")
        ax.legend(fontsize=9.5, loc="lower left")
    axes[0].set_ylabel("weight θ", fontsize=11)
    fig.suptitle("Same random loss gradients, same λ = 0.1, α = 0.01: L2 decays the small-gradient weight far more",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


BOWL_C = (1.0, 25.0)
BOWL_START = (-4.0, 1.5)


def bowl_paths(steps=100):
    c = BOWL_C
    grad = lambda p: [c[0] * p[0], c[1] * p[1]]
    gd = [list(BOWL_START)]
    for _ in range(steps):
        p = gd[-1]
        gd.append([p[0] - 0.075 * c[0] * p[0], p[1] - 0.075 * c[1] * p[1]])
    mom = [list(BOWL_START)]
    vel = [0.0, 0.0]
    for _ in range(steps):
        p = mom[-1]
        g = grad(p)
        vel = [0.9 * vel[0] + g[0], 0.9 * vel[1] + g[1]]
        mom.append([p[0] - 0.02 * vel[0], p[1] - 0.02 * vel[1]])
    adam = adam_path(grad, BOWL_START, steps, alpha=0.2)
    return {"gradient descent, η = 0.075": gd, "momentum, η = 0.02, β = 0.9": mom, "Adam, α = 0.2": adam}


def fig_bowl_paths(plt, path):
    import numpy as np
    paths = bowl_paths()
    f = lambda p: 0.5 * (BOWL_C[0] * p[0] ** 2 + BOWL_C[1] * p[1] ** 2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1.4, 1]})
    X, Y = np.meshgrid(np.linspace(-4.5, 1.0, 300), np.linspace(-2.0, 2.0, 300))
    Z = 0.5 * (BOWL_C[0] * X ** 2 + BOWL_C[1] * Y ** 2)
    a1.contour(X, Y, Z, levels=[0.25, 1, 2.5, 5, 10, 20, 36.125, 60], colors=GREY, linewidths=0.9)
    styles = [("o-", BLUE), ("s-", ORANGE), ("^-", GREEN)]
    for (name, pts), (st, col) in zip(paths.items(), styles):
        pts30 = pts[:31]
        a1.plot([p[0] for p in pts30], [p[1] for p in pts30], st, color=col, ms=3.5, lw=1.2, label=name)
        a2.semilogy(range(len(pts)), [max(f(p), 1e-12) for p in pts], st, color=col, ms=3, markevery=5,
                    lw=1.2, label=name)
    a1.plot([0], [0], "*", color=BLACK, ms=12)
    a1.plot([BOWL_START[0]], [BOWL_START[1]], "o", color=BLACK, ms=7)
    a1.text(BOWL_START[0] + 0.05, BOWL_START[1] + 0.12, "start (−4, 1.5)", fontsize=9.5)
    a1.set_aspect("equal")
    a1.set_xlabel("x", fontsize=11)
    a1.set_ylabel("y", fontsize=11)
    a1.set_title("f(x, y) = ½(x² + 25y²): first 30 steps", fontsize=11.5)
    a1.legend(fontsize=9, loc="lower right")
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("loss f (log scale)", fontsize=11)
    a2.set_title("Loss against step: the curves cross", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def reddi_runs(T=3000, C=3.0, alpha=0.5):
    beta2 = 1 / (1 + C * C)
    out = {}
    for method in ("Adam (Reddi et al.'s form)", "Algorithm 1 + projection", "AMSGrad", "projected GD"):
        x, v, vmax, regret = 0.0, 0.0, 0.0, 0.0
        xs, avg = [], []
        for t in range(1, T + 1):
            g = C if t % 3 == 1 else -1.0
            regret += g * x + g
            v = beta2 * v + (1 - beta2) * g * g
            vmax = max(vmax, v)
            step = alpha / math.sqrt(t)
            if method.startswith("Adam"):
                x -= step * g / math.sqrt(v)
            elif method.startswith("Algorithm"):
                x -= step * g / (math.sqrt(v / (1 - beta2 ** t)) + 1e-8)
            elif method == "AMSGrad":
                x -= step * g / math.sqrt(vmax)
            else:
                x -= step * g
            x = max(-1.0, min(1.0, x))
            xs.append(x)
            avg.append(regret / t)
        out[method] = (xs, avg)
    return out


def fig_reddi(plt, path):
    runs = reddi_runs()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    styles = [("-", BLUE, 2.2), ("--", PURPLE, 1.6), ("-.", GREEN, 2.0), (":", ORANGE, 2.2)]
    for (name, (xs, avg)), (ls, col, lw) in zip(runs.items(), styles):
        ts = range(1, len(xs) + 1)
        a1.semilogx(ts, xs, ls, color=col, lw=lw, label=name)
        a2.semilogx(ts, avg, ls, color=col, lw=lw, label=name)
    a1.axhline(-1, color=GREY, lw=0.8)
    a1.axhline(1, color=GREY, lw=0.8)
    a1.text(1.2, -1.16, "best point x = −1", fontsize=9.5)
    a1.text(1.2, 0.9, "worst point x = +1", fontsize=9.5)
    a1.set_ylim(-1.22, 1.1)
    a1.set_xlabel("step t", fontsize=11)
    a1.set_ylabel("x_t", fontsize=11)
    a1.set_title("Where each method goes (C = 3, β₂ = 0.1, β₁ = 0)", fontsize=11.5)
    a1.grid(True, color="#dddddd")
    a1.legend(fontsize=9, loc="center right")
    a2.axhline(2 / 3, color=GREY, ls=":", lw=1.2)
    a2.text(1.2, 0.69, "2/3", fontsize=10)
    a2.set_xlabel("step t", fontsize=11)
    a2.set_ylabel("average regret R_t / t", fontsize=11)
    a2.set_title("Average regret (Theorem 1's quantity)", fontsize=11.5)
    a2.grid(True, color="#dddddd")
    a2.legend(fontsize=9, loc="upper right")
    fig.suptitle("Reddi, Kale and Kumar's counterexample: Adam returns to +1 at cycle ends", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "DOC02_ema_weights.png": fig_ema_weights,
    "DOC02_bias_correction.png": fig_bias_correction,
    "DOC02_moment_vs_variance.png": fig_moment_vs_variance,
    "DOC02_step_size.png": fig_step_size,
    "DOC02_fixture_grid.png": fig_fixture_grid,
    "DOC02_adamw.png": fig_adamw,
    "DOC02_bowl_paths.png": fig_bowl_paths,
    "DOC02_reddi.png": fig_reddi,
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
