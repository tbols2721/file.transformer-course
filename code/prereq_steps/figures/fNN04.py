"""fNN04.py -- figures for neural-network chapter 04 (gradient audits and numerical failures).

make(outdir) draws every figure of the chapter into outdir and returns the paths. Importing this file does
nothing. Colours are the Okabe-Ito colour-blind-safe set; every series also differs by line style and marker,
and is labelled in words, so no information is carried by colour alone.

Every curve is recomputed here from the same formulas as the chapter's snippets (NN04-02, NN04-03, NN04-06,
NN04-12, NN04-14); nothing is copied from a printed table.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"

T0 = 0.7
EXACT = float(-2 * Fraction(7, 10) / (1 + Fraction(7, 10) ** 2) ** 2)        # f'(0.7) for f(t) = 1/(1+t^2)
THIRD = 24 * 0.7 * (1 - 0.49) / 1.49 ** 4                                      # f'''(0.7)
STEPS64 = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)
STEPS32 = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def f(t):
    return 1.0 / (1.0 + t * t)


def v_curve(np, dtype, steps):
    """Relative error of the central difference of f at 0.7, every operation done in dtype."""
    t, one, two = dtype(T0), dtype(1.0), dtype(2.0)
    errors = []
    for h in steps:
        h = dtype(h)
        estimate = (one / (one + (t + h) * (t + h)) - one / (one + (t - h) * (t - h))) / (two * h)
        errors.append(abs(float(estimate) - EXACT) / abs(EXACT))
    return errors


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def saturation_runs(steps=20000):
    """Parameter w after each update for squared error on the probability and cross-entropy on the logit."""
    runs = {}
    for name in ("squared", "cross-entropy"):
        w, path = 10.0, []
        for _ in range(steps + 1):
            path.append(w)
            p = sigmoid(w)
            w -= 2 * p * p * (1 - p) if name == "squared" else p
        runs[name] = path
    return runs


def layer_norms(np, gain, n=64, depth=50, seed=0):
    """Gradient norm after each layer of the backward pass through depth random linear layers."""
    rng = np.random.default_rng(seed)
    base = [rng.normal(size=(n, n)) / np.sqrt(n) for _ in range(depth)]
    g = rng.normal(size=n)
    g = g / np.linalg.norm(g)
    norms = [1.0]
    for W in reversed(base):
        g = (gain * W).T @ g
        norms.append(float(np.linalg.norm(g)))
    return norms


def fig_forward_central(plt, np, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    t = np.linspace(0.5, 1.6, 200)
    h = 0.4
    left.plot(t, 1 / t, color=BLACK, lw=2.5, label="f(t) = 1/t")
    left.plot(t, 1 - (t - 1), color=BLUE, lw=1.8, label="tangent at t = 1, slope −1")
    central = (1 / (1 + h) - 1 / (1 - h)) / (2 * h)
    forward = (1 / (1 + h) - 1) / h
    left.plot(t, 1 / (1 - h) + central * (t - (1 - h)), color=ORANGE, ls="--", lw=1.8,
              label=f"central secant, slope {central:.2f}")
    left.plot(t, 1 + forward * (t - 1), color=GREEN, ls=":", lw=2.4, label=f"forward secant, slope {forward:.2f}")
    left.plot([1 - h, 1, 1 + h], [1 / (1 - h), 1, 1 / (1 + h)], "s", color=BLACK, ms=7)
    for x, name in ((1 - h, "t − h"), (1, "t"), (1 + h, "t + h")):
        left.annotate(name, (x, 1 / x), textcoords="offset points", xytext=(6, 8))
    left.set_xlabel("t")
    left.set_ylabel("f(t)")
    left.set_title("Secants and the tangent (h = 0.4)")
    left.legend(fontsize=9)

    steps = [Fraction(1, k) for k in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)]
    fwd = [abs(float((1 / (1 + s) - 1) / s + 1)) for s in steps]
    cen = [abs(float((1 / (1 + s) - 1 / (1 - s)) / (2 * s) + 1)) for s in steps]
    hs = [float(s) for s in steps]
    right.loglog(hs, fwd, "s-", color=GREEN, label="forward (slope → 1 as h → 0)")
    right.loglog(hs, cen, "o--", color=ORANGE, label="central (slope → 2 as h → 0)")
    right.loglog(hs, hs, ":", color=GREY, label="h and h² for reference")
    right.loglog(hs, [x * x for x in hs], ":", color=GREY)
    right.set_xlabel("step h (log scale)")
    right.set_ylabel("absolute error (log scale)")
    right.set_title("Truncation error in exact arithmetic, f = 1/t at t = 1")
    right.grid(True, which="major", alpha=0.3)
    right.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_v_curve(plt, np, path):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    e64 = v_curve(np, np.float64, STEPS64)
    e32 = v_curve(np, np.float32, STEPS32)
    ax.loglog(STEPS64, e64, "o-", color=BLUE, label="float64, measured")
    ax.loglog(STEPS32, e32, "s--", color=ORANGE, label="float32, measured")
    hs = np.logspace(-12, -1, 50)
    ax.loglog(hs, THIRD / 6 * hs**2 / abs(EXACT), ":", color=BLACK, label="truncation model (|f‴|/6)h², slope 2")
    for eps, colour, name in ((float(np.finfo(np.float64).eps), BLUE, "float64"),
                              (float(np.finfo(np.float32).eps), ORANGE, "float32")):
        ax.loglog(hs, eps * f(T0) / hs / abs(EXACT), ":", color=colour, lw=1.2)
        best = (3 * eps * f(T0) / THIRD) ** (1 / 3)
        ax.axvline(best, color=colour, lw=0.9, ls="-.")
        ax.text(best * 1.25, 3e-1, f"predicted best step\n{name}: {best:.1e}", fontsize=8, va="top")
    ax.text(1.5e-10, 2e-1, "dotted, slope −1:\nrounding model ε|f|/h, float32", fontsize=8, color=BLACK)
    ax.text(1.5e-12, 2e-3, "dotted, slope −1:\nrounding model ε|f|/h, float64", fontsize=8, color=BLACK)
    ax.set_ylim(1e-18 ** 0.72, 1.0)
    ax.set_xlabel("step h (log scale)")
    ax.set_ylabel("relative error of the central difference (log scale)")
    ax.set_title("Truncation against rounding: f(t) = 1/(1+t²) at t = 0.7")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_kink(plt, np, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    h, point = 1.0, 0.2                                   # in units of the step: h = 1e-4, t = 2e-5
    t = np.linspace(-1.6, 1.6, 300)
    left.plot(t, np.maximum(t, 0), color=BLACK, lw=2.5, label="ReLU")
    left.plot([point - h, point + h], [0, point + h], "s--", color=ORANGE, ms=8, label="stencil points and secant")
    left.plot([point], [point], "o", color=BLUE, ms=9, label="point being checked")
    left.plot([0], [0], "x", color=BLACK, ms=10, mew=2)
    left.annotate("kink at t = 0", (0, 0), textcoords="offset points", xytext=(-55, 14), ha="center")
    left.text(-0.75, 0.52, "secant slope 0.6", color=BLACK)
    left.text(0.75, 0.55, "true slope 1", color=BLACK)
    left.set_xlabel("t, in units of the step h = 1e-4")
    left.set_ylabel("ReLU(t), in units of h")
    left.set_title("A stencil that straddles the kink")
    left.legend(fontsize=9, loc="upper left")

    estimate = (np.maximum(t + h, 0) - np.maximum(t - h, 0)) / (2 * h)
    right.axvspan(-h, h, color=GREY, alpha=0.2)
    right.plot(t, estimate, color=ORANGE, lw=2.2, label="central difference")
    right.plot(t, (t > 0).astype(float), color=BLUE, ls="--", lw=1.8, label="true derivative (not defined at 0)")
    right.text(0, 1.08, "false-alarm band:\n|t| < h", ha="center", fontsize=9)
    right.set_ylim(-0.1, 1.3)
    right.set_xlabel("position t of the checked point, in units of h")
    right.set_ylabel("slope")
    right.set_title("What the check returns near the kink")
    right.legend(fontsize=9, loc="center left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_sigmoid_saturation(plt, np, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    z = np.linspace(-12, 12, 400)
    p = 1 / (1 + np.exp(-z))
    left.axvspan(-12, -6, color=GREY, alpha=0.2)
    left.axvspan(6, 12, color=GREY, alpha=0.2)
    left.plot(z, p, color=BLUE, lw=2.2, label="sigmoid p")
    left.plot(z, p * (1 - p), color=ORANGE, ls="--", lw=2.2, label="slope p(1 − p)")
    left.plot([0], [0.25], "o", color=BLACK)
    left.annotate("largest slope 0.25", (0, 0.25), textcoords="offset points", xytext=(8, 6))
    left.text(-9, 0.5, "saturated", ha="center")
    left.text(9, 0.5, "saturated", ha="center")
    left.set_xlabel("logit z")
    left.set_title("The sigmoid and its slope")
    left.legend(fontsize=9, loc="upper left")

    runs = saturation_runs()
    marks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    updates = np.arange(1, 20001)
    right.semilogx(updates, runs["squared"][1:], color=ORANGE, ls="--", lw=1.8)
    right.semilogx(marks, [runs["squared"][m] for m in marks], "s", color=ORANGE,
                   label="squared error on the probability")
    right.semilogx(updates, runs["cross-entropy"][1:], color=BLUE, lw=1.8)
    right.semilogx(marks, [runs["cross-entropy"][m] for m in marks], "o", color=BLUE,
                   label="cross-entropy on the logit")
    right.axhline(0, color=GREY, lw=0.8)
    right.set_xlabel("update number (log scale)")
    right.set_ylabel("parameter w (target needs w < 0)")
    right.set_title("Starting confidently wrong at w = 10")
    right.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_layer_norms(plt, np, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    passes = np.arange(0, 51)
    for gain, colour, style, marker in ((1.5, ORANGE, "-", "^"), (1.0, BLUE, "--", "o"), (0.5, GREEN, ":", "s")):
        norms = layer_norms(np, gain)
        ax.semilogy(passes, norms, style, marker=marker, markevery=5, color=colour, lw=1.8,
                    label=f"gain {gain}: norm at the input end {norms[-1]:.1e}")
    ax.axhline(1.0, color=GREY, lw=0.8)
    ax.set_xticks(range(0, 51, 10))
    ax.set_xticklabels([str(50 - k) for k in range(0, 51, 10)])
    ax.set_xlabel("layer reached by the backward pass (50 = output end, 0 = input end)")
    ax.set_ylabel("gradient norm (log scale)")
    ax.set_title("Gradient norm layer by layer through 50 random linear layers")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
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
    paths = []
    for name, draw in (("forward_central", fig_forward_central), ("v_curve", fig_v_curve), ("kink", fig_kink),
                       ("sigmoid_saturation", fig_sigmoid_saturation), ("layer_norms", fig_layer_norms)):
        path = outdir / f"NN04_{name}.png"
        draw(plt, np, path)
        paths.append(path)
    return paths
