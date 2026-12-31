"""fNN03.py -- figures for neural-network chapter 03 (building, testing and training a network).

make(outdir) draws every figure of the chapter into outdir and returns the paths. Importing this file does
nothing. Colours are the Okabe-Ito colour-blind-safe set; every series also differs by line style, marker or
hatching, and cells carry their text, so no information is carried by colour alone.

The network code below is the block used by the chapter's snippets (it mirrors
prereq/research/neural_networks/from_scratch/network.py); the class Net with switchable bugs is the one of
snippet NN03-08, so the bug-detection picture is recomputed, not copied.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, YELLOW = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000",
                                                    "#777777", "#F0E442")
SKY = "#56B4E9"

import math
import random

XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def binary_loss(z, y):
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def initialize(d, h, seed):
    rng = random.Random(seed)
    weights = [rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)]
    output = [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)]
    return weights + [0.0] * h + output + [0.0]


def forward(p, d, h, x):
    hidden = []
    for j in range(h):
        a = p[d * h + j]
        for k in range(d):
            a += p[j * d + k] * x[k]
        hidden.append(math.tanh(a))
    z = p[-1]
    for j in range(h):
        z += p[d * h + h + j] * hidden[j]
    return hidden, z


def loss_and_gradients(p, d, h, examples):
    gradient = [0.0] * len(p)
    loss = 0.0
    for x, y in examples:
        hidden, z = forward(p, d, h, x)
        loss += binary_loss(z, y)
        delta = sigmoid(z) - y
        gradient[-1] += delta
        for j in range(h):
            out = d * h + h + j
            gradient[out] += delta * hidden[j]
            hidden_delta = delta * p[out] * (1 - hidden[j] ** 2)
            gradient[d * h + j] += hidden_delta
            for k in range(d):
                gradient[j * d + k] += hidden_delta * x[k]
    n = len(examples)
    return loss / n, [g / n for g in gradient]


def train_curve(p, rate, steps):
    """Loss before each update and after the last one; also the mean of 1 - h*h at the same moments."""
    losses, slopes = [], []
    for step in range(steps + 1):
        loss, gradient = loss_and_gradients(p, 2, 4, XOR)
        losses.append(loss)
        values = [1 - h * h for x, _ in XOR for h in forward(p, 2, 4, x)[0]]
        slopes.append(sum(values) / len(values))
        if step == steps:
            break
        p = [value - rate * g for value, g in zip(p, gradient)]
    return losses, slopes


def bug_matrix():
    """Rows: planted bugs; columns: tests; True where the test caught the bug (snippet NN03-08)."""
    import numpy as np

    namespace = {"math": math, "np": np}
    exec(_BUG_CODE, namespace)
    table = []
    for bug in namespace["BUGS"]:
        row = []
        for test in namespace["TESTS"]:
            try:
                with np.errstate(all="ignore"):
                    test(bug)
                row.append(False)
            except (AssertionError, ValueError):
                row.append(True)
        table.append(row)
    return namespace["BUGS"], [t.__name__[5:] for t in namespace["TESTS"]], table


_BUG_CODE = r'''
LN2 = math.log(2.0)


class Net:
    """The network of the previous snippet with five switchable bugs. bug=None is the correct code."""

    def __init__(self, d, h, seed=0, bug=None):
        rng = np.random.default_rng(seed)
        self.p = {"W": rng.uniform(-1, 1, (h, d)) / math.sqrt(d), "b": np.zeros(h),
                  "v": rng.uniform(-1, 1, h) / math.sqrt(h), "c": np.zeros(())}
        self.g = {name: np.zeros_like(value) for name, value in self.p.items()}
        self.bug = bug

    def forward(self, X):
        swapped = self.bug in ("transposed weight", "transposed everywhere")
        W = self.p["W"] if swapped else self.p["W"].T                              # planted bug 4
        H = np.tanh(X @ W + self.p["b"])
        return H, H @ self.p["v"] + self.p["c"]

    def loss(self, X, y):
        z = self.forward(X)[1]
        each = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(each.sum() if self.bug == "loss summed" else each.mean())     # planted bug 5

    def backward(self, X, y):
        H, z = self.forward(X)
        prob = 1.0 / (1.0 + np.exp(-z))
        delta = (y - prob if self.bug == "wrong sign" else prob - y) / len(y)      # planted bug 1
        hidden = np.outer(delta, self.p["v"]) * (1.0 - H**2)
        self.g["c"] += delta.sum()
        self.g["v"] += H.T @ delta
        self.g["b"] += hidden.sum(axis=0)
        self.g["W"] += X.T @ hidden if self.bug == "transposed everywhere" else hidden.T @ X

    def zero_grad(self):
        for value in self.g.values():
            value[...] = 0.0

    def step(self, rate):
        for name in self.p:
            self.p[name][...] = self.p[name] - rate * self.g[name]

    def train_step(self, X, y, rate):
        if self.bug != "missing zero_grad":                                        # planted bug 2
            self.zero_grad()
        self.backward(X, y)
        self.step(rate)
        if self.bug == "update applied twice":                                     # planted bug 3
            self.step(rate)


def data(n, d, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), (np.arange(n) % 2).astype(float)


def gradient_errors(net, X, y):
    """Absolute and relative difference between backward() and central differences, worst entry."""
    net.zero_grad()
    net.backward(X, y)
    worst_abs = worst_rel = 0.0
    for name in net.p:
        flat = net.p[name].reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-5
            plus = net.loss(X, y)
            flat[i] = old - 1e-5
            minus = net.loss(X, y)
            flat[i] = old
            numeric = (plus - minus) / 2e-5
            analytic = net.g[name].reshape(-1)[i]
            worst_abs = max(worst_abs, abs(numeric - analytic))
            worst_rel = max(worst_rel, abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12))
    return worst_abs, worst_rel


def test_shapes(bug):
    net = Net(2, 3, bug=bug)
    X, y = data(5, 2)
    H, z = net.forward(X)
    assert H.shape == (5, 3) and z.shape == (5,), f"hidden {H.shape}, logits {z.shape}"
    net.backward(X, y)
    for name in net.p:
        assert net.g[name].shape == net.p[name].shape, f"gradient of {name} has shape {net.g[name].shape}"


def test_hand(bug):
    net = Net(2, 2, bug=bug)
    net.p = {"W": np.array([[1.0, -1.0], [0.5, 2.0]]), "b": np.zeros(2), "v": np.array([2.0, -1.0]),
             "c": np.array(0.3)}
    z = net.forward(np.array([[1.0, 0.0]]))[1][0]
    by_hand = 2.0 * math.tanh(1.0) - 1.0 * math.tanh(0.5) + 0.3
    assert abs(z - by_hand) < 1e-12, f"logit {z:.6f}, by hand {by_hand:.6f}"


def test_init(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    first = net.loss(X, y)
    assert abs(first - LN2) < 0.1, f"initial loss {first:.4f}, expected near {LN2:.4f}"


def test_gradcheck(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for completed in (0, 1):
        if completed:
            net.train_step(X, y, 0.1)
        worst = gradient_errors(net, X, y)[1]
        assert worst < 1e-6, f"worst relative error {worst:.3g}"


def test_update(bug):
    net, ref = Net(3, 3, bug=bug), Net(3, 3, bug=bug)
    X, y = data(8, 3)
    for number in (1, 2):
        ref.zero_grad()
        ref.backward(X, y)
        ref.p = {name: np.array(ref.p[name] - 0.1 * ref.g[name]) for name in ref.p}
        net.train_step(X, y, 0.1)
        for name in net.p:
            assert np.allclose(net.p[name], ref.p[name], rtol=0, atol=1e-12), \
                f"after step {number}, {name} is not old - rate*gradient"


def test_small(bug):
    net = Net(3, 3, bug=bug)
    X, y = data(8, 3)
    before = net.loss(X, y)
    net.train_step(X, y, 0.01)
    after = net.loss(X, y)
    assert after < before, f"loss went from {before:.6f} to {after:.6f}"


def test_overfit(bug):
    net = Net(3, 8, bug=bug)
    X, y = data(4, 3)
    for _ in range(2000):
        net.train_step(X, y, 0.5)
    final = net.loss(X, y)
    assert final < 0.01, f"loss after 2000 steps on 4 examples is not below 0.01 (above 1: {final > 1})"


TESTS = [test_shapes, test_hand, test_init, test_gradcheck, test_update,
         test_small, test_overfit]
BUGS = [None, "wrong sign", "missing zero_grad", "update applied twice", "transposed weight", "loss summed"]
'''


def fig_layout(plt, path):
    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    ax.set_xlim(-0.6, 17.6)
    ax.set_ylim(-0.2, 7.4)
    ax.axis("off")
    ax.set_title("One flat list holds every parameter: each has exactly one position (d = 2 inputs, h = 4 hidden)",
                 fontsize=13)
    groups = [("W", 0, 8, "#cfe5f3", "//", "input weights  W[j,k]\nposition  j*d + k"),
              ("b", 8, 12, "#fde3cf", "..", "hidden biases  b[j]\nposition  d*h + j"),
              ("v", 12, 16, "#d5efe6", "xx", "output weights  v[j]\nposition  d*h + h + j"),
              ("c", 16, 17, "#ffffff", "", "output bias  c\nposition  d*h + 2*h\n(also p[-1])")]
    names = [f"W[{j},{k}]" for j in range(4) for k in range(2)] + [f"b[{j}]" for j in range(4)] \
        + [f"v[{j}]" for j in range(4)] + ["c"]
    y = 4.6
    for _, start, stop, face, hatch, text in groups:
        for i in range(start, stop):
            ax.add_patch(plt.Rectangle((i, y), 0.94, 1.1, facecolor=face, edgecolor=BLACK, linewidth=1.2,
                                       hatch=hatch))
            ax.text(i + 0.47, y + 0.55, names[i], ha="center", va="center", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))
            ax.text(i + 0.47, y + 1.32, str(i), ha="center", va="center", fontsize=11)
        ax.plot([start + 0.05, stop - 0.11], [y - 0.18, y - 0.18], color=BLACK, linewidth=1.4)
        ax.text((start + stop - 0.06) / 2, y - 0.35, text, ha="center", va="top", fontsize=10)
    ax.text(-0.5, y + 1.32, "position", ha="left", va="center", fontsize=10, color=GREY)
    ax.text(0.0, y + 2.0, "the 17 parameters of the XOR network, in storage order", fontsize=11, ha="left")
    y2 = 0.7
    small = [("W", "#cfe5f3", "//"), ("b", "#fde3cf", ".."), ("v", "#d5efe6", "xx"), ("c", "#ffffff", "")]
    for i, (name, face, hatch) in enumerate(small):
        ax.add_patch(plt.Rectangle((i, y2), 0.94, 1.1, facecolor=face, edgecolor=BLACK, linewidth=1.2, hatch=hatch))
        ax.text(i + 0.47, y2 + 0.55, name, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))
        ax.text(i + 0.47, y2 + 1.32, str(i), ha="center", va="center", fontsize=11)
    ax.text(4.4, y2 + 0.55, "the smallest network (d = 1, h = 1): 4 parameters in the layout [W, b, v, c].\n"
            "The gradient list uses the same positions: [dL/dW, dL/db, dL/dv, dL/dc].", fontsize=11, va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_loop_table(plt, path):
    rows = ["1 forward", "2 loss", "3 backward", "4 update", "5 zero the gradients"]
    cols = ["cache (a, h, z)", "probability p", "scalar loss", "gradients", "parameters"]
    cells = [["writes", "-", "-", "-", "reads"],
             ["reads", "writes", "writes", "-", "-"],
             ["reads", "reads", "-", "writes (adds)\nreads old total", "reads"],
             ["-", "-", "-", "reads", "writes\nreads old values"],
             ["-", "-", "-", "writes (zeros)", "-"]]
    fig, ax = plt.subplots(figsize=(13.8, 6.6))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.set_title("Plain-Python loop: selected stored quantities\nOnly the update changes parameters; backward reads p, not the scalar loss",
                 fontsize=12.5)
    x0, w, hgt, top = 3.1, 2.05, 0.82, 7.2
    for c, name in enumerate(cols):
        ax.text(x0 + c * w + w / 2, top + 0.42, name, ha="center", va="center", fontsize=11, fontweight="bold")
    for r, name in enumerate(rows):
        y = top - (r + 1) * hgt
        ax.text(x0 - 0.15, y + hgt / 2, name, ha="right", va="center", fontsize=11.5)
        for c in range(len(cols)):
            text = cells[r][c]
            writes = text.startswith("writes")
            ax.add_patch(plt.Rectangle((x0 + c * w, y), w, hgt, facecolor="#f6c9a8" if writes else "white",
                                       edgecolor=BLACK, linewidth=1.2, hatch="///" if writes else ""))
            ax.text(x0 + c * w + w / 2, y + hgt / 2, text, ha="center", va="center", fontsize=11,
                    fontweight="bold" if writes else "normal", color=BLACK if text != "-" else GREY,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none") if writes else None)
    notes = ("Step 1 of the hand example (layout [W, b, v, c], rate 0.1):\n"
             "  start        parameters [0, 0, 3, 0]              gradients [0, 0, 0, 0]\n"
             "  3 backward   parameters [0, 0, 3, 0]              gradients [-3, -1.5, 0, -0.5]\n"
             "  4 update     parameters [0.3, 0.15, 3, 0.05]      gradients [-3, -1.5, 0, -0.5]\n"
             "  5 zero       parameters [0.3, 0.15, 3, 0.05]      gradients [0, 0, 0, 0]")
    ax.text(0.3, 2.55, notes, ha="left", va="top", fontsize=10.5, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bug_matrix(plt, path):
    bugs, tests, table = bug_matrix()
    labels = {"shapes": "shapes", "hand": "hand\nforward", "init": "initial\nloss", "gradcheck": "gradient\ncheck",
              "update": "update\ncontract", "small": "small\nstep", "overfit": "overfit\ntiny batch"}
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    n_r, n_c = len(bugs), len(tests)
    ax.set_xlim(-3.4, n_c)
    ax.set_ylim(-0.2, n_r + 1.1)
    ax.axis("off")
    ax.set_title("Which test catches which planted bug: no single test catches them all", fontsize=13)
    for c, name in enumerate(tests):
        ax.text(c + 0.5, n_r + 0.5, labels[name], ha="center", va="center", fontsize=10.5, fontweight="bold")
    for r, bug in enumerate(bugs):
        y = n_r - 1 - r
        ax.text(-0.12, y + 0.5, "none (correct code)" if bug is None else bug, ha="right", va="center", fontsize=11)
        for c in range(n_c):
            caught = table[r][c]
            ax.add_patch(plt.Rectangle((c, y), 1, 1, facecolor="#444444" if caught else "#f4f4f4",
                                       edgecolor=BLACK, linewidth=1.2, hatch="xx" if caught else ""))
            ax.text(c + 0.5, y + 0.5, "FAIL" if caught else "pass", ha="center", va="center", fontsize=11,
                    fontweight="bold" if caught else "normal", color=BLACK,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none") if caught else None)
    ax.text(-3.35, n_r + 0.5, "planted bug", ha="left", va="center", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_initial_loss(plt, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    zs = [-4 + 8 * i / 400 for i in range(401)]
    left.plot(zs, [binary_loss(z, 1.0) for z in zs], color=BLUE, linewidth=2.4, linestyle="-", label="target y = 1")
    left.plot(zs, [binary_loss(z, 0.0) for z in zs], color=ORANGE, linewidth=2.4, linestyle="--", label="target y = 0")
    left.plot([0], [math.log(2)], marker="o", color=BLACK, markersize=9)
    left.annotate("z = 0: p = 1/2\nloss = ln 2 ≈ 0.693\nfor either target", xy=(0, math.log(2)), xytext=(-1.6, 2.6),
                  fontsize=10.5, ha="center", arrowprops=dict(arrowstyle="->", color=BLACK))
    left.axhline(math.log(2), color=GREY, linewidth=1.0, linestyle=":")
    left.set_xlabel("logit z (the score before the sigmoid)", fontsize=11)
    left.set_ylabel("loss of one example", fontsize=11)
    left.set_title("Zero logits give p = 1/2 and loss ln 2", fontsize=11.5)
    left.legend(fontsize=10, loc="upper center")
    left.grid(True, color="#dddddd")
    seeds = list(range(5))
    values = [loss_and_gradients(initialize(2, 4, seed), 2, 4, XOR)[0] for seed in seeds]
    right.axhspan(math.log(2) - 0.1, math.log(2) + 0.1, color="#e6e6e6", label="band of the test: ln 2 ± 0.1")
    right.axhline(math.log(2), color=BLACK, linewidth=1.4, linestyle="--", label="ln 2 ≈ 0.6931")
    right.plot(seeds, values, linestyle="none", marker="D", markersize=9, color=BLUE, label="initial loss, seeds 0 to 4")
    for seed, value in zip(seeds, values):
        right.annotate(f"{value:.4f}", xy=(seed, value), xytext=(seed, value + 0.025), ha="center", fontsize=10)
    right.set_ylim(0.5, 0.9)
    right.set_xticks(seeds)
    right.set_xlabel("seed", fontsize=11)
    right.set_ylabel("mean loss before any update", fontsize=11)
    right.set_title("The five recorded runs start close to ln 2", fontsize=11.5)
    right.legend(fontsize=9.5, loc="upper left")
    right.grid(True, color="#dddddd")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_loss_curves(plt, path):
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    styles = [("-", "o", BLUE), ("--", "s", ORANGE), ("-.", "^", GREEN), (":", "D", PURPLE), ("-", "v", BLACK)]
    for seed, (style, marker, color) in enumerate(styles):
        losses, _ = train_curve(initialize(2, 4, seed), 0.5, 4000)
        ax.plot(range(4001), losses, linestyle=style, color=color, linewidth=1.9, marker=marker,
                markevery=(100 * seed + 150, 500), markersize=7, label=f"seed {seed}")
    ax.axhline(math.log(2), color=GREY, linewidth=1.3, linestyle="--")
    ax.text(4000, math.log(2) * 1.12, "ln 2 ≈ 0.693 (zero logits)", ha="right", fontsize=10, color=BLACK)
    ax.axhline(0.03, color=GREY, linewidth=1.3, linestyle=":")
    ax.text(4000, 0.03 * 1.12, "success threshold 0.03", ha="right", fontsize=10, color=BLACK)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 1.5)
    ax.set_xlabel("number of full-batch updates completed", fontsize=11)
    ax.set_ylabel("mean training loss (logarithmic scale)", fontsize=11)
    ax.set_title("XOR, five declared seeds, rate 0.5: every run falls from near ln 2 to below the threshold", fontsize=12)
    ax.legend(fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax.grid(True, which="both", color="#e3e3e3")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_failure_curves(plt, path):
    base = initialize(2, 4, 0)
    saturated = [100 * w for w in base[0:8]] + [50.0, -50.0, 50.0, -50.0] + base[12:17]
    runs = [("A reference (seed 0, rate 0.5)", list(base), 0.5, "-", "o", BLUE),
            ("B all-zero start", [0.0] * 17, 0.5, "--", "s", ORANGE),
            ("C saturated start", saturated, 0.5, "-.", "^", GREEN),
            ("D rate 32 (marked checkpoints)", list(base), 32.0, ":", "D", PURPLE)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    marks = [1, 3, 10, 30, 100, 300, 1000, 3000]
    for name, p, rate, style, marker, color in runs:
        losses, slopes = train_curve(p, rate, 4000)
        # Run D jumps back and forth at every update; it is drawn only at the marked updates.
        steps = marks if rate > 1 else list(range(1, 4001))
        left.plot(steps, [losses[s] for s in steps], linestyle=style, color=color, linewidth=2.0, label=name)
        left.plot(marks, [losses[m] for m in marks], linestyle="none", marker=marker, color=color, markersize=7)
        right.plot(steps, [slopes[s] for s in steps], linestyle=style, color=color, linewidth=2.0, label=name)
        right.plot(marks, [slopes[m] for m in marks], linestyle="none", marker=marker, color=color, markersize=7)
        if rate > 1:
            odd = list(range(1001, 4000, 2))
            left.plot(odd, [losses[s] for s in odd], linestyle="--", color=color, linewidth=2.0,
                      label="D odd updates, 1001–3999")
            left.plot([odd[-1]], [losses[odd[-1]]], marker="D", color=color, markersize=7, fillstyle="none")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("number of updates completed (logarithmic scale)", fontsize=11)
        ax.grid(True, which="both", color="#e3e3e3")
    left.set_yscale("log")
    left.set_ylabel("mean training loss (logarithmic scale)", fontsize=11)
    left.set_title("Loss curves B and C overlap near ln 2", fontsize=11.5)
    left.legend(fontsize=9.5, loc="lower left")
    right.set_ylabel("mean of 1 - h² over hidden units and rows", fontsize=11)
    right.set_ylim(-0.05, 1.08)
    right.set_title("A second measurement: 1 in B, near 0 in C", fontsize=11.5)
    right.text(6, 0.5, "same line styles and markers\nas in the left panel:\nB at the top (1.0), A falling,\nC and D near the bottom (0)", fontsize=10,
               ha="left", va="center", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GREY))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN03_parameter_layout.png", fig_layout), ("NN03_loop_state_table.png", fig_loop_table),
            ("NN03_bug_detection_matrix.png", fig_bug_matrix), ("NN03_initial_loss.png", fig_initial_loss),
            ("NN03_loss_curves.png", fig_loss_curves), ("NN03_failure_curves.png", fig_failure_curves)]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
