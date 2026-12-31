"""fNN08.py -- figures for prereq/research/neural_networks/08_initialization_and_signal_propagation.md.

make(outdir) draws every figure of the chapter's step-by-step layer into outdir and returns the paths.
Importing this file does nothing. Every number drawn is recomputed here with the same seeds and the same
code as the chapter's snippets. Colours are the Okabe-Ito colour-blind-safe set; series also differ by
marker and line style and carry text labels, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
STYLES = [(BLUE, "o", "-"), (BLACK, "s", "--"), (ORANGE, "^", ":")]
CASES = {
    "tanh": [(0.25, "n·v_W = 1/4 (too small)"), (1.0, "n·v_W = 1 (Glorot)"), (4.0, "n·v_W = 4 (too large)")],
    "relu": [(1.0, "n·v_W = 1 (Glorot: too small for ReLU)"), (2.0, "n·v_W = 2 (He)"), (4.0, "n·v_W = 4 (too large)")],
}


def propagate(act, n_times_v, depth=30, width=256, batch=256, seed=0):
    """Forward RMS of the activations after each layer, and backward RMS of dL/dH at each layer.

    Weights are normal with variance n_times_v / width; no biases. The reverse pass starts from a
    standard-normal sensitivity at the last layer. Returns (forward, backward), each of length depth + 1;
    forward[l] is the RMS after l layers, backward[l] is the RMS of the sensitivity at the output of layer l.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    H = rng.standard_normal((batch, width))
    weights, pre, forward = [], [], [math.sqrt((H ** 2).mean())]
    for _ in range(depth):
        W = rng.standard_normal((width, width)) * math.sqrt(n_times_v / width)
        Z = H @ W
        H = np.tanh(Z) if act == "tanh" else np.maximum(Z, 0)
        weights.append(W)
        pre.append(Z)
        forward.append(math.sqrt((H ** 2).mean()))
    dH = rng.standard_normal((batch, width))
    backward = [math.sqrt((dH ** 2).mean())]
    for layer in reversed(range(depth)):
        slope = 1 - np.tanh(pre[layer]) ** 2 if act == "tanh" else (pre[layer] > 0).astype(float)
        dH = (dH * slope) @ weights[layer].T
        backward.append(math.sqrt((dH ** 2).mean()))
    return forward, backward[::-1]


def _fan_in(plt, path):
    import numpy as np

    rng = np.random.default_rng(0)
    sizes = [4, 16, 64, 256, 1024]
    fixed, scaled = [], []
    for n in sizes:
        H = rng.standard_normal((4000, n))
        fixed.append((((rng.standard_normal((4000, n)) * 0.1) * H).sum(axis=1) ** 2).mean())
        scaled.append((((rng.standard_normal((4000, n)) / math.sqrt(n)) * H).sum(axis=1) ** 2).mean())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    axes[0].plot(sizes, [n * 0.01 for n in sizes], color=BLACK, label="n · v_W · q_H  (v_W = 0.01, q_H = 1)")
    axes[0].plot(sizes, fixed, linestyle="none", marker="o", color=BLUE, markersize=8, label="measured")
    axes[0].set_title("Weight variance held at 0.01")
    axes[1].plot(sizes, [1.0] * len(sizes), color=BLACK, label="n · v_W · q_H = 1  (v_W = 1/n)")
    axes[1].plot(sizes, scaled, linestyle="none", marker="s", color=ORANGE, markersize=8, label="measured")
    axes[1].set_ylim(0.1, 10)
    axes[1].set_title("Weight variance set to 1/n (fan-in rule)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("fan-in n (logarithmic scale)")
        ax.set_ylabel("second moment of one unit's output")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _uniform(plt, path):
    import numpy as np

    a = 1.0
    sd = a / math.sqrt(3)
    u = np.linspace(-1.6, 1.6, 801)
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot([-1.6, -a, -a, a, a, 1.6], [0, 0, 0.5, 0.5, 0, 0], color=BLUE, linewidth=2.2,
            label="uniform on [−a, a]: height 1/(2a)")
    ax.plot(u, np.exp(-u * u / (2 * sd * sd)) / (sd * math.sqrt(2 * math.pi)), color=ORANGE, linestyle="--",
            linewidth=2, label="normal with the same variance a²/3")
    for x, text, side in ((a, " bound a", "left"), (-a, "−a ", "right")):
        ax.axvline(x, color=BLACK, linewidth=1)
        ax.text(x, 0.73, text, ha=side, va="bottom")
    for x, text, side in ((sd, "a/√3 ", "right"), (-sd, " −a/√3", "left")):
        ax.axvline(x, color=GREY, linestyle=":", linewidth=1.5)
        ax.text(x, 0.73, text, ha=side, va="bottom", color=GREY)
    ax.set_ylim(0, 0.82)
    ax.set_xlabel("weight value u, in units of a")
    ax.set_ylabel("probability density")
    ax.set_title("A bound is not a standard deviation: a/√3 ≈ 0.577 a")
    ax.legend(loc="lower center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _thirty(plt, path, which):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, act in zip(axes, ("tanh", "relu")):
        for (factor, label), (colour, marker, line) in zip(CASES[act], STYLES):
            forward, backward = propagate(act, factor)
            values = forward if which == "forward" else backward
            ax.plot(range(len(values)), values, color=colour, marker=marker, linestyle=line, markersize=4,
                    markevery=3, label=label)
        ax.axhline(1.0, color=GREY, linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title("tanh" if act == "tanh" else "ReLU")
        ax.set_xlabel("layer (0 = input, 30 = last)")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(loc="lower left" if which == "forward" else "lower right", fontsize=8.5)
    if which == "forward":
        axes[0].set_ylabel("RMS of the activations (logarithmic scale)")
        fig.suptitle("Forward: size of the signal after each of 30 layers (width 256)")
    else:
        axes[0].set_ylabel("RMS of the sensitivity dL/dH (logarithmic scale)")
        fig.suptitle("Backward: size of the sensitivity, started at layer 30 and sent toward layer 0")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _singular(plt, path):
    import numpy as np

    rng = np.random.default_rng(0)
    n = 64
    product = np.eye(n)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    styles = {1: (BLUE, "-"), 5: (BLACK, "--"), 30: (ORANGE, ":")}
    for depth in range(1, 31):
        product = (rng.standard_normal((n, n)) / math.sqrt(n)) @ product
        if depth in styles:
            s = np.linalg.svd(product, compute_uv=False)
            colour, line = styles[depth]
            ax.plot(range(1, n + 1), s, color=colour, linestyle=line, linewidth=2,
                    label=f"product of {depth} {'matrix' if depth == 1 else 'matrices'}: mean squared gain {(s ** 2).mean():.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("index of the singular value (largest first)")
    ax.set_ylabel("singular value (logarithmic scale)")
    ax.set_title("Singular values of a product of 64×64 matrices with n·v_W = 1")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("NN08_fan_in_rule.png", lambda p: _fan_in(plt, p)),
        ("NN08_uniform_bound.png", lambda p: _uniform(plt, p)),
        ("NN08_forward_30_layers.png", lambda p: _thirty(plt, p, "forward")),
        ("NN08_backward_30_layers.png", lambda p: _thirty(plt, p, "backward")),
        ("NN08_singular_values_depth.png", lambda p: _singular(plt, p)),
    ]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(path)
        paths.append(path)
    return paths
