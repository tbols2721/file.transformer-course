"""fDOC05.py -- figures for the document walkthrough prereq/documents/05_initialization/TUTORIAL.md
(Glorot and Bengio 2010; He, Zhang, Ren and Sun 2015: initialization and signal propagation).

make(outdir) draws every figure of the tutorial into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every line also has
its own marker or line style and a text label, so no information is carried by colour alone.
Run as a script, it writes the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")

SCALE_STYLE = {   # name -> (colour, line style, marker)
    "too small (std 0.01)": (PURPLE, ":", "v"),
    "Glorot 2/(n+n)": (BLUE, "-", "o"),
    "He 2/n": (GREEN, "--", "s"),
    "too large (std 0.2)": (ORANGE, "-.", "^"),
}


def _depth_runs():
    """The 30-layer measurement of snippet DOC05-16, every layer kept."""
    import numpy as np
    n, B, L = 256, 512, 30
    variances = {"too small (std 0.01)": 0.01 ** 2, "Glorot 2/(n+n)": 2 / (n + n),
                 "He 2/n": 2 / n, "too large (std 0.2)": 0.2 ** 2}
    acts = {"tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
            "ReLU": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float))}
    out = {}
    for act_name, (f, fprime) in acts.items():
        for scale_name, v in variances.items():
            rng = np.random.default_rng(0)
            a = np.sqrt(3 * v)
            Ws = [rng.uniform(-a, a, (n, n)) for _ in range(L)]
            H = rng.standard_normal((B, n))
            Zs, fwd = [], []
            for W in Ws:
                Z = H @ W
                H = f(Z)
                Zs.append(Z)
                fwd.append(float(H.std()))
            dH = rng.standard_normal((B, n))
            bwd = [0.0] * L
            for l in range(L - 1, -1, -1):
                dZ = dH * fprime(Zs[l])
                bwd[l] = float(dZ.std())
                dH = dZ @ Ws[l].T
            out[(act_name, scale_name)] = (fwd, bwd)
    return out


def fig_gain_powers(plt, path):
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    L = list(range(0, 31))
    styles = [(0.5, PURPLE, ":", "v"), (0.9, BLUE, "-", "o"), (1.0, BLACK, "-", None),
              (1.1, GREEN, "--", "s"), (1.5, ORANGE, "-.", "^")]
    for beta, col, ls, mk in styles:
        ys = [beta ** k for k in L]
        ax.plot(L, ys, color=col, linestyle=ls, marker=mk, markevery=5, linewidth=2.2, markersize=7)
        ax.annotate(f"β = {beta}", xy=(30, ys[-1]), xytext=(31, ys[-1]), fontsize=11, color=col,
                    va="center")
    ax.set_yscale("log")
    ax.set_xlim(0, 35)
    ax.set_xlabel("depth L (number of layers)", fontsize=12)
    ax.set_ylabel("total gain β^L (log scale)", fontsize=12)
    ax.set_title("A constant per-layer gain β compounds: β^L is a straight line on a log axis", fontsize=12)
    ax.grid(True, which="major", color="#dddddd")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_variance_sum(plt, path):
    weights = [Fraction(-1, 2), Fraction(1, 2)]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, (title, inputs, col, hatch) in zip(axes, (
            ("centered inputs H in {-1, 1}", [-1, 1], BLUE, ""),
            ("shifted inputs H in {0, 2}", [0, 2], ORANGE, "//"))):
        counts = {}
        for w1, w2 in itertools.product(weights, repeat=2):
            for h1, h2 in itertools.product(inputs, repeat=2):
                z = w1 * h1 + w2 * h2
                counts[z] = counts.get(z, 0) + 1
        zs = sorted(counts)
        mean = sum(z * c for z, c in counts.items()) / 16
        var = sum((z - mean) ** 2 * c for z, c in counts.items()) / 16
        q = Fraction(sum(h * h for h in inputs), 2)
        ax.bar([float(z) for z in zs], [counts[z] for z in zs], width=0.6, color=col, edgecolor=BLACK,
               hatch=hatch)
        for z in zs:
            ax.text(float(z), counts[z] + 0.15, str(counts[z]), ha="center", fontsize=11)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(0, 9.5)
        ax.set_xlabel("value of Z = W1 H1 + W2 H2", fontsize=11)
        ax.set_title(f"{title}\nVar(Z) = {var},  n v E[H²] = 2·(1/4)·{q} = {2 * Fraction(1, 4) * q}",
                     fontsize=11)
        ax.grid(True, axis="y", color="#dddddd")
    axes[0].set_ylabel("number of the 16 equally likely outcomes", fontsize=11)
    fig.suptitle("Same weights, same input variance (1): the output spread follows the input SECOND moment",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_uniform_bound(plt, path):
    import math
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    cases = (("Glorot eq. (16), 16 → 16: a = √3/4, Var = 1/16", math.sqrt(3) / 4, BLUE, SKY, "√3/4 ≈ 0.433", "= 0.25"),
             ("Glorot eq. (1), n = 16: a = 1/4, Var = 1/48", 0.25, ORANGE, "#F5C6A5", "1/4 = 0.25", "≈ 0.144"))
    for ax, (title, a, line_col, fill_col, a_txt, sd_txt) in zip(axes, cases):
        sd = a / math.sqrt(3)
        h = 1 / (2 * a)
        ax.fill_between([-a, a], [h, h], color=fill_col, alpha=0.6)
        ax.plot([-0.6, -a, -a, a, a, 0.6], [0, 0, h, h, 0, 0], color=line_col, linewidth=2.4)
        for x in (-a, a):
            ax.axvline(x, color=BLACK, linewidth=1.8)
        for x in (-sd, sd):
            ax.axvline(x, color=GREEN, linewidth=1.8, linestyle="--")
        ax.text(a - 0.015, 2.27, f"bound a = {a_txt}", fontsize=10.5, ha="right")
        ax.text(-a - 0.015, 2.27, "−a", fontsize=10.5, ha="right")
        ax.text(sd + 0.015, 0.25, f"one std\na/√3 {sd_txt}", fontsize=10.5, color=GREEN)
        ax.text(0, h + 0.07, f"density 1/(2a) = {h:.3f}", fontsize=10.5, color=line_col, ha="center")
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(0, 2.4)
        ax.set_xlabel("weight value w", fontsize=11)
        ax.set_title(title, fontsize=11.5)
    axes[0].set_ylabel("probability density", fontsize=11)
    fig.suptitle("A uniform law's bound a is √3 times its standard deviation: Var = a²/3", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_fan_factors(plt, path):
    n_in = 32
    n_out = [8, 12, 16, 24, 32, 48, 64, 96, 128]
    rules = [("v = 1/n_in (forward only)", lambda o: 1 / n_in, GREEN, "--", "s"),
             ("v = 1/n_out (backward only)", lambda o: 1 / o, ORANGE, "-.", "^"),
             ("Glorot v = 2/(n_in + n_out)", lambda o: 2 / (n_in + o), BLUE, "-", "o")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    for ax, (title, which) in zip(axes, (("forward factor n_in · v", "f"), ("backward factor n_out · v", "b"))):
        for name, rule, col, ls, mk in rules:
            ys = [(n_in if which == "f" else o) * rule(o) for o in n_out]
            ax.plot(n_out, ys, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7, label=name)
        ax.axhline(1, color=GREY, linewidth=1.0)
        ax.axvline(n_in, color=GREY, linewidth=1.0, linestyle=":")
        ax.text(n_in * 1.04, 3.2, "n_out = n_in = 32", fontsize=10, color=GREY)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(n_out[::2])
        ax.set_xticklabels([str(o) for o in n_out[::2]])
        ax.set_yticks([0.25, 0.5, 1, 2, 4])
        ax.set_yticklabels(["1/4", "1/2", "1", "2", "4"])
        ax.set_xlabel("output width n_out (input width n_in = 32)", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, color="#eeeeee")
    axes[0].set_ylabel("per-coordinate second-moment factor", fontsize=11)
    axes[0].legend(fontsize=9.5, loc="lower left")
    fig.suptitle("At a change of width no single variance keeps both factors at 1; Glorot's compromise splits the error",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_linear_depth(plt, path):
    import numpy as np
    n, B, L = 128, 256, 30
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, (title, v) in zip(axes, (("Glorot eq. (1): n Var[W] = 1/3", 1 / (3 * n)),
                                     ("Glorot eq. (16): n Var[W] = 1", 1 / n))):
        rng = np.random.default_rng(0)
        a = np.sqrt(3 * v)
        Ws = [rng.uniform(-a, a, (n, n)) for _ in range(L)]
        H = [rng.standard_normal((B, n))]
        for W in Ws:
            H.append(H[-1] @ W)
        G = [None] * (L + 1)
        G[L] = rng.standard_normal((B, n))
        for l in range(L - 1, -1, -1):
            G[l] = G[l + 1] @ Ws[l].T
        maps = list(range(1, L + 1))
        act = [np.mean(H[l] ** 2) for l in range(L)]
        adj = [np.mean(G[l + 1] ** 2) for l in range(L)]
        wg = [np.mean(np.mean(H[l] ** 2, axis=1) * np.mean(G[l + 1] ** 2, axis=1)) for l in range(L)]
        ax.plot(maps, act, color=BLUE, marker="o", markevery=3, linewidth=2.2, label="activation E[H²] entering the map")
        ax.plot(maps, adj, color=ORANGE, marker="^", markevery=3, linestyle="-.", linewidth=2.2,
                label="back-propagated gradient E[G²] leaving the map")
        ax.plot(maps, wg, color=GREEN, marker="s", markevery=3, linestyle="--", linewidth=2.2,
                label="single-example weight gradient E[dW²]")
        ax.set_yscale("log")
        ax.set_xlabel("map index (1 = nearest the input)", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, color="#eeeeee")
    axes[0].set_ylabel("second moment (log scale)", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, fontsize=10, loc="lower center")
    fig.suptitle("30-map linear network, width 128: weight gradients are flat across layers even when signals vanish",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_depth_30_layers(plt, path):
    runs = _depth_runs()
    layers = list(range(1, 31))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    for col_i, act in enumerate(("tanh", "ReLU")):
        for row_i, (what, idx) in enumerate((("activations H_l", 0), ("back-propagated gradient dΨ/dZ_l", 1))):
            ax = axes[row_i][col_i]
            for scale_name, (colr, ls, mk) in SCALE_STYLE.items():
                ys = runs[(act, scale_name)][idx]
                ax.plot(layers, ys, color=colr, linestyle=ls, marker=mk, markevery=3, linewidth=2.0,
                        markersize=6, label=scale_name)
            ax.set_yscale("log")
            ax.set_title(f"{act}: standard deviation of {what}", fontsize=11.5)
            ax.set_xlabel("layer l (1 = nearest the input)", fontsize=10.5)
            ax.set_ylabel("standard deviation (log scale)", fontsize=10.5)
            ax.grid(True, color="#eeeeee")
    axes[0][0].legend(fontsize=9.5, loc="lower left")
    fig.suptitle("30 layers, width 256, uniform weights: He's 2/n holds ReLU steady; Glorot's suits tanh",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_relu_second_moment(plt, path):
    import numpy as np
    y = np.linspace(-4, 4, 801)
    p = np.exp(-y ** 2 / 2) / np.sqrt(2 * np.pi)
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    ax.plot(y, p, color=GREY, linewidth=1.6, linestyle="--", label="density p(y) of Y (standard normal)")
    ax.plot(y, y ** 2 * p, color=BLUE, linewidth=2.4, label="y² p(y): its area is E[Y²] = 1")
    pos = y >= 0
    ax.fill_between(y[pos], (y ** 2 * p)[pos], color=GREEN, alpha=0.45, hatch="//",
                    label="kept by ReLU: area = 1/2 = E[max(0, Y)²]")
    ax.fill_between(y[~pos], (y ** 2 * p)[~pos], facecolor="none", edgecolor=ORANGE, hatch="..", linewidth=0.0,
                    label="set to zero by ReLU: mirror image, area 1/2")
    ax.axvline(0, color=BLACK, linewidth=1.2)
    ax.text(1.35, 0.30, "area 1/2", fontsize=12, color=GREEN)
    ax.text(-2.15, 0.30, "area 1/2 → 0", fontsize=12, color=ORANGE)
    ax.set_xlabel("value y of the pre-activation Y", fontsize=12)
    ax.set_ylabel("height", fontsize=12)
    ax.set_ylim(0, 0.55)
    ax.set_title("He et al.'s factor ½: ReLU keeps one of two mirror-image halves of E[Y²]", fontsize=12)
    ax.legend(fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def jacobian_singular_values():
    """Mean singular value of each layer Jacobian diag(tanh'(s)) W^T, the small investigation's run."""
    import numpy as np
    n, L = 500, 5
    out = {}
    for name, bound in (("eq. (1)", 1 / np.sqrt(n)), ("eq. (16)", np.sqrt(6 / (2 * n)))):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(n)
        means = []
        for _ in range(L):
            W = rng.uniform(-bound, bound, (n, n))
            s = x @ W
            J = (1 - np.tanh(s) ** 2)[:, None] * W.T
            means.append(float(np.linalg.svd(J, compute_uv=False).mean()))
            x = np.tanh(s)
        out[name] = means
    return out


def fig_jacobian_singular(plt, path):
    res = jacobian_singular_values()
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    layers = [1, 2, 3, 4, 5]
    ax.plot(layers, res["eq. (16)"], color=BLUE, marker="o", linewidth=2.2, markersize=8,
            label="normalized initialization, eq. (16)")
    ax.plot(layers, res["eq. (1)"], color=ORANGE, marker="^", linestyle="-.", linewidth=2.2, markersize=8,
            label="standard initialization, eq. (1)")
    ax.axhline(0.8, color=BLUE, linestyle=":", linewidth=1.4)
    ax.axhline(0.5, color=ORANGE, linestyle=":", linewidth=1.4)
    ax.text(5.08, 0.805, "paper: ≈ 0.8", va="bottom", fontsize=10.5, color=BLUE)
    ax.text(5.08, 0.505, "paper: ≈ 0.5", va="bottom", fontsize=10.5, color=ORANGE)
    ax.set_xlim(0.8, 5.9)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks(layers)
    ax.set_xlabel("layer i of a 5-layer tanh network, width 500", fontsize=11)
    ax.set_ylabel("mean singular value of J_i = ∂z^(i+1)/∂z^i", fontsize=11)
    ax.set_title("Toy tanh initialization: mean Jacobian singular value per layer", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "DOC05_gain_powers.png": fig_gain_powers,
    "DOC05_variance_sum.png": fig_variance_sum,
    "DOC05_uniform_bound.png": fig_uniform_bound,
    "DOC05_fan_factors.png": fig_fan_factors,
    "DOC05_linear_depth.png": fig_linear_depth,
    "DOC05_depth_30_layers.png": fig_depth_30_layers,
    "DOC05_relu_second_moment.png": fig_relu_second_moment,
    "DOC05_jacobian_singular.png": fig_jacobian_singular,
}


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in FIGURES.items():
        path = outdir / name
        draw(plt, path)
        made.append(path)
    return made


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
