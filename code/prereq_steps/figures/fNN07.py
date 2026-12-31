"""fNN07.py -- figures for prereq/research/neural_networks/07_minibatches_and_held_out_evaluation.md.

make(outdir) draws every figure of the chapter's step-by-step layer into outdir and returns the paths.
Importing this file does nothing. Every number drawn is recomputed here with the same seeds and the same
code as the chapter's snippets. Colours are the Okabe-Ito colour-blind-safe set; series also differ by
marker, line style or hatch and carry text labels, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
C = [k / 32 for k in range(-32, 33) if k != 0]


def _draw(count, seed, flip=0.0):
    """Rows of the chapter's population, drawn as generalization/learning.py draws them."""
    import numpy as np

    rng = random.Random(seed)
    x = np.array([[rng.choice(C), rng.choice(C)] for _ in range(count)])
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    for i in range(count):
        if flip and rng.random() < flip:
            y[i] = 1 - y[i]
    return x, y


def _bce(z, y):
    import numpy as np

    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


def _population(plt, path):
    x, _ = _draw(257, 1101)
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for (x0, y0) in ((0, 0), (-1.05, -1.05)):
        ax.add_patch(plt.Rectangle((x0, y0), 1.05, 1.05, facecolor="#cfe3f3", edgecolor="none"))
    ax.axhline(0, color=BLACK, linewidth=1)
    ax.axvline(0, color=BLACK, linewidth=1)
    ax.scatter(x[:, 0], x[:, 1], s=14, color=BLACK, zorder=3, label="257 training draws (seed 1101)")
    for (tx, ty, text) in ((0.52, 0.93, "label 1\n(both positive)"), (-0.52, -0.93, "label 1\n(both negative)"),
                           (-0.52, 0.93, "label 0"), (0.52, -0.93, "label 0")):
        ax.text(tx, ty, text, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=GREY))
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("first coordinate x1", fontsize=11)
    ax.set_ylabel("second coordinate x2", fontsize=11)
    ax.set_title("The population is the whole 64 by 64 grid of pairs;\nthe model sees only the dots", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _overfit(plt, path):
    import numpy as np

    x_train, y_train = _draw(24, 1, 0.15)
    x_fresh, y_fresh = _draw(2000, 2, 0.15)
    rng = np.random.default_rng(0)
    hidden = 16
    W1 = rng.uniform(-1, 1, (2, hidden)) * 2
    b1 = np.zeros(hidden)
    W2 = rng.uniform(-1, 1, hidden) / math.sqrt(hidden)
    b2 = 0.0
    rate = 0.5
    record = sorted(set([1, 2, 3, 5, 7] + [int(round(10 ** (k / 12))) for k in range(12, 46)] + [6000]))
    steps, train_loss, fresh_loss = [], [], []
    for step in range(6001):
        h = np.tanh(x_train @ W1 + b1)
        z = h @ W2 + b2
        if step in record:
            z_fresh = np.tanh(x_fresh @ W1 + b1) @ W2 + b2
            steps.append(step)
            train_loss.append(_bce(z, y_train).mean())
            fresh_loss.append(_bce(z_fresh, y_fresh).mean())
        d = (1 / (1 + np.exp(-z)) - y_train) / len(y_train)
        grad_W2 = h.T @ d
        grad_b2 = d.sum()
        dh = np.outer(d, W2) * (1 - h * h)
        grad_W1 = x_train.T @ dh
        grad_b1 = dh.sum(axis=0)
        W1 -= rate * grad_W1
        b1 -= rate * grad_b1
        W2 -= rate * grad_W2
        b2 -= rate * grad_b2
    best = int(np.argmin(fresh_loss))
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.plot(steps, train_loss, color=BLUE, linewidth=2.2, label="loss on the 24 training rows")
    ax.plot(steps, fresh_loss, color=ORANGE, linewidth=2.2, linestyle="--", label="loss on 2000 fresh rows")
    ax.axhline(math.log(2), color=GREY, linestyle=":", linewidth=1.4)
    ax.text(1.1, math.log(2) + 0.04, "ln 2 = 0.693 (knows nothing)", fontsize=10, color=BLACK)
    ax.plot([steps[best]], [fresh_loss[best]], marker="o", markersize=10, markerfacecolor="none",
            markeredgecolor=BLACK, markeredgewidth=1.8)
    ax.annotate(f"lowest fresh-row loss\n{fresh_loss[best]:.2f} at step {steps[best]}",
                xy=(steps[best], fresh_loss[best]), xytext=(2.2, 1.0), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xscale("log")
    ax.set_xlabel("gradient-descent step (logarithmic scale)", fontsize=11)
    ax.set_ylabel("mean binary cross-entropy", fontsize=11)
    ax.set_title("Training loss only falls; the loss on fresh rows turns and climbs", fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, color="#dddddd", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _per_example(plt, path):
    from itertools import combinations

    g = [Fraction(-1, 2), Fraction(-1), Fraction(-1, 2), Fraction(3, 2)]
    full = sum(g) / 4
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    ax.axvline(float(full), color=BLACK, linewidth=1.8)
    ax.text(float(full) + 0.03, 2.68, "whole-dataset gradient = −1/8 (average of the four dots)", fontsize=10, va="top")
    seen = {}
    for i, v in enumerate(g, start=1):
        level = seen.get(v, 0)
        seen[v] = level + 1
        ax.plot([float(v)], [1.6 + 0.42 * level], marker="o", markersize=12, color=BLUE)
        ax.text(float(v), 1.6 + 0.42 * level + 0.17, f"row {i}", ha="center", fontsize=9.5)
    seen = {}
    for pair in combinations(range(4), 2):
        v = (g[pair[0]] + g[pair[1]]) / 2
        level = seen.get(v, 0)
        seen[v] = level + 1
        ax.plot([float(v)], [0.35 + 0.48 * level], marker="^", markersize=12, color=ORANGE)
        ax.text(float(v), 0.35 + 0.48 * level - 0.22, f"{pair[0] + 1} and {pair[1] + 1}", ha="center", fontsize=9.5)
    ax.text(0.62, 2.25, "round dots: one example each", fontsize=10, ha="left", va="center", color=BLACK)
    ax.text(0.75, 0.55, "triangles: the six batches of\ntwo rows (labels: which rows)", fontsize=10, ha="left", va="center", color=BLACK)
    ax.set_xlim(-1.35, 1.75)
    ax.set_ylim(0, 2.75)
    ax.set_yticks([])
    ax.set_xticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5])
    ax.set_xlabel("gradient with respect to w", fontsize=11)
    ax.set_title("Batch gradients scatter around the whole-dataset gradient, less widely than single examples",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _epoch_trace(plt, path):
    rows, batch_size, epochs = 7, 3, 2
    rng = random.Random(5401)
    fig, axes = plt.subplots(epochs, 1, figsize=(7.6, 4.4))
    hatches = ["", "///", "..."]
    faces = ["#cfe3f3", "#fde3cf", "#d6efe6"]
    step = 0
    for epoch, ax in enumerate(axes, start=1):
        order = list(range(rows))
        rng.shuffle(order)
        cursor = 0
        batch_number = 0
        while cursor < rows:
            end = min(rows, cursor + batch_size)
            step += 1
            for position in range(cursor, end):
                ax.add_patch(plt.Rectangle((position, 0), 1, 1, facecolor=faces[batch_number], edgecolor=BLACK,
                                           hatch=hatches[batch_number], linewidth=1.2))
                ax.text(position + 0.5, 0.5, str(order[position]), ha="center", va="center", fontsize=14,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
            ax.text((cursor + end) / 2, -0.32, f"step {step}: batch of {end - cursor}", ha="center", fontsize=10)
            cursor = end
            batch_number += 1
        ax.set_xlim(-0.1, rows + 0.1)
        ax.set_ylim(-0.6, 1.1)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"epoch {epoch}: the shuffled order of the row numbers 0 to 6", fontsize=11)
    fig.suptitle("Every row once per epoch; reshuffle each epoch; a short last batch", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _spread(plt, path):
    import numpy as np

    rng_data = random.Random(1101)
    n = 1024
    X = np.array([[rng_data.choice(C), rng_data.choice(C)] for _ in range(n)])
    y = (X[:, 0] * X[:, 1] > 0).astype(float)
    w = np.array([0.5, -0.3])
    b = 0.1
    p = 1 / (1 + np.exp(-(X @ w + b)))
    G = np.column_stack([(p - y) * X[:, 0], (p - y) * X[:, 1], p - y])
    full = G.mean(axis=0)
    sigma = math.sqrt(((G - full) ** 2).sum(axis=1).mean())
    rng = np.random.default_rng(0)
    batches = 5000
    orders = rng.random((batches, n)).argsort(axis=1)
    sizes = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    with_rep, without = [], []
    for m in sizes:
        a = G[rng.integers(0, n, (batches, m))].mean(axis=1)
        c = G[orders[:, :m]].mean(axis=1)
        with_rep.append(math.sqrt(((a - full) ** 2).sum(axis=1).mean()))
        without.append(math.sqrt(((c - full) ** 2).sum(axis=1).mean()))
    grid = np.geomspace(1, 512, 100)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.plot(grid, sigma / np.sqrt(grid), color=BLUE, linewidth=1.8, label="prediction: sigma / sqrt(m)")
    ax.plot(grid, sigma / np.sqrt(grid) * np.sqrt((n - grid) / (n - 1)), color=ORANGE, linewidth=1.8, linestyle="--",
            label="subset: multiply by sqrt((n − m)/(n − 1))")
    ax.plot(sizes, with_rep, linestyle="none", marker="o", markersize=8, color=BLUE,
            label="measured, batches with replacement")
    ax.plot(sizes, without, linestyle="none", marker="s", markersize=7, markerfacecolor="none", markeredgewidth=1.8,
            color=ORANGE, label="measured, batches without replacement")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(m) for m in sizes])
    ax.set_xlabel("batch size m (logarithmic scale)", fontsize=11)
    ax.set_ylabel("RMS distance of the batch gradient\nfrom the whole-dataset gradient (logarithmic scale)", fontsize=11)
    ax.set_title("With replacement: noise falls as 1 / sqrt(batch size)\nWithout replacement: apply the finite-population correction", fontsize=12)
    ax.annotate("with replacement:\n4 times the batch,\nhalf the noise", xy=(16, sigma / 4), xytext=(20, 0.33), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.grid(True, which="both", color="#dddddd", linewidth=0.7)
    ax.legend(fontsize=9.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _sequential(plt, path):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.6, 6.6), gridspec_kw={"height_ratios": [1.0, 1.25]})
    eta = Fraction(1, 2)
    paths = {}
    for order in ((1, 2), (2, 1)):
        theta = Fraction(1)
        points = [theta]
        for example in order:
            gradient = theta if example == 1 else theta - 2
            theta = theta - eta / 2 * gradient
            points.append(theta)
        paths[order] = points
    top.axhline(0, color=GREY, linewidth=1)
    for order, level, color, style, marker, label in (((1, 2), 0.42, BLUE, "-", "s", "example 1, then example 2"),
                                                       ((2, 1), -0.42, ORANGE, "--", "^", "example 2, then example 1")):
        pts = [float(v) for v in paths[order]]
        top.annotate("", xy=(pts[1], level), xytext=(pts[0], level * 0.2),
                     arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle=style))
        top.annotate("", xy=(pts[2], level * 0.55), xytext=(pts[1], level),
                     arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle=style))
        top.plot([pts[2]], [level * 0.55], marker=marker, markersize=11, color=color)
        top.text(pts[1], level + (0.17 if level > 0 else -0.17), f"after step 1: {paths[order][1]}", ha="center",
                 va="center", fontsize=10)
        top.text(pts[2] + (0.02 if level > 0 else -0.02), level * 0.55 + (0.2 if level > 0 else -0.2),
                 f"{label}: {paths[order][2]}", ha="left" if level > 0 else "right", va="center", fontsize=10)
    top.plot([1], [0], marker="o", markersize=12, color=BLACK)
    top.text(1.0, 0.86, "start = 1; the whole-dataset step stays at 1", ha="center", fontsize=10)
    top.set_xlim(0.68, 1.32)
    top.set_ylim(-0.8, 1.0)
    top.set_yticks([])
    top.set_xticks([0.75, 15 / 16, 1.0, 17 / 16, 1.25])
    top.set_xticklabels(["3/4", "15/16", "1", "17/16", "5/4"])
    top.set_xlabel("theta", fontsize=11)
    top.set_title("Two single-example steps (eta = 1/2) do not equal one whole-dataset step", fontsize=12)

    etas = [1 / 2, 1 / 5, 1 / 10, 1 / 20, 1 / 50]
    gaps = []
    for e in etas:
        theta = 1.0
        theta = theta - e / 2 * theta
        theta = theta - e / 2 * (theta - 2)
        gaps.append(theta - 1.0)
    bottom.plot(etas, [e * e / 4 for e in etas], color=BLUE, linewidth=1.8, label="eta squared over 4")
    bottom.plot(etas, gaps, linestyle="none", marker="s", markersize=8, color=BLACK,
                label="measured distance from 1 (example 1 first)")
    bottom.set_xscale("log")
    bottom.set_yscale("log")
    bottom.set_xticks(etas)
    bottom.set_xticklabels(["1/2", "1/5", "1/10", "1/20", "1/50"])
    bottom.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    bottom.set_xlabel("learning rate eta (logarithmic scale)", fontsize=11)
    bottom.set_ylabel("distance from the\nwhole-dataset result", fontsize=11)
    bottom.grid(True, which="both", color="#dddddd", linewidth=0.7)
    bottom.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _nearest_row_label(x_known, y_known, x_new):
    squared = ((x_new[:, None, :] - x_known[None, :, :]) ** 2).sum(axis=2)
    return y_known[squared.argmin(axis=1)]


def _leak_numbers():
    """The four pairs (leak, repaired) of the chapter's snippets NN07-18 to NN07-21, recomputed."""
    import numpy as np

    def nearest_row_accuracy(x_train, y_train, x_test, y_test, reference):
        mean = reference.mean(axis=0)
        std = reference.std(axis=0)
        return (_nearest_row_label((x_train - mean) / std, y_train, (x_test - mean) / std) == y_test).mean()

    rng = np.random.default_rng(0)
    repeats, n_train, n_test, features = 2000, 8, 100, 10
    leaky, clean = np.empty(repeats), np.empty(repeats)
    for r in range(repeats):
        y = rng.integers(0, 2, n_train + n_test)
        x = rng.standard_normal((n_train + n_test, features))
        x[:, :2] += 2 * y[:, None] - 1
        x *= np.exp(1.5 * rng.standard_normal(features))
        x_train, y_train, x_test, y_test = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
        leaky[r] = nearest_row_accuracy(x_train, y_train, x_test, y_test, x)
        clean[r] = nearest_row_accuracy(x_train, y_train, x_test, y_test, x_train)
    out = [("normalised with\nall-rows statistics", leaky.mean(), clean.mean(), None)]

    rng = np.random.default_rng(0)
    repeats, n_train, n_test, features, keep = 200, 40, 20, 2000, 10
    result = {"leak": [], "repaired": []}
    for r in range(repeats):
        x = rng.standard_normal((n_train + n_test, features))
        y = rng.integers(0, 2, n_train + n_test)
        x_train, y_train, x_test, y_test = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
        for name, x_select, y_select in (("leak", x, y), ("repaired", x_train, y_train)):
            sign = 2 * y_select - 1
            score = np.abs((x_select * sign[:, None]).mean(axis=0))
            columns = np.argsort(score)[-keep:]
            centre_1 = x_train[y_train == 1][:, columns].mean(axis=0)
            centre_0 = x_train[y_train == 0][:, columns].mean(axis=0)
            to_1 = ((x_test[:, columns] - centre_1) ** 2).sum(axis=1)
            to_0 = ((x_test[:, columns] - centre_0) ** 2).sum(axis=1)
            result[name].append(((to_1 < to_0).astype(int) == y_test).mean())
    out.append(("features selected\non all rows\n(labels are noise)", np.mean(result["leak"]), np.mean(result["repaired"]), 0.5))

    rng = np.random.default_rng(1)
    with_copies, deduplicated = [], []
    for r in range(300):
        x = rng.standard_normal((200, 2))
        y = (x[:, 0] > 0).astype(int)
        y = np.where(rng.random(200) < 0.25, 1 - y, y)
        picked = rng.integers(0, 200, 100)
        X = np.vstack([x, x[picked]])
        Y = np.concatenate([y, y[picked]])
        order = rng.permutation(len(X))
        train, test = order[:200], order[200:]
        with_copies.append((_nearest_row_label(X[train], Y[train], X[test]) == Y[test]).mean())
        unique_rows, first_position = np.unique(X, axis=0, return_index=True)
        unique_labels = Y[first_position]
        order = rng.permutation(len(unique_rows))
        cut = 2 * len(unique_rows) // 3
        train, test = order[:cut], order[cut:]
        deduplicated.append((_nearest_row_label(unique_rows[train], unique_labels[train], unique_rows[test])
                             == unique_labels[test]).mean())
    out.append(("copies on both\nsides of the split", np.mean(with_copies), np.mean(deduplicated), None))
    return out


def _reuse_numbers():
    import numpy as np

    rng = np.random.default_rng(2)
    true_accuracy, rows, repeats = 0.70, 200, 20000
    ks, best, honest = (1, 3, 10, 30, 100), [], []
    for K in ks:
        test = rng.binomial(rows, true_accuracy, (repeats, K)) / rows
        validation = rng.binomial(rows, true_accuracy, (repeats, K)) / rows
        winner = validation.argmax(axis=1)
        best.append(test.max(axis=1).mean())
        honest.append(test[np.arange(repeats), winner].mean())
    return ks, best, honest


def _leakage(plt, path, reuse):
    import numpy as np

    cases = _leak_numbers()
    ks, best, honest = reuse
    cases.append(("best of 30\non the test set", best[ks.index(30)], honest[ks.index(30)], 0.70))
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    positions = np.arange(len(cases))
    width = 0.36
    for i, (name, leak, repaired, truth) in enumerate(cases):
        ax.bar(i - width / 2, leak, width, color=ORANGE, hatch="///", edgecolor=BLACK,
               label="reported with the leak" if i == 0 else None)
        ax.bar(i + width / 2, repaired, width, color=BLUE, edgecolor=BLACK,
               label="reported after the repair" if i == 0 else None)
        ax.text(i - width / 2, leak + 0.012, f"{leak:.3f}", ha="center", fontsize=10)
        ax.text(i + width / 2, repaired + 0.012, f"{repaired:.3f}", ha="center", fontsize=10)
        if truth is not None:
            ax.plot([i - width, i + width], [truth, truth], color=BLACK, linestyle="--", linewidth=1.6,
                    label="true accuracy (where known)" if i == 1 else None)
    ax.set_xticks(positions)
    ax.set_xticklabels([c[0] for c in cases], fontsize=10)
    ax.set_ylim(0.4, 0.97)
    ax.set_ylabel("mean reported test accuracy", fontsize=11)
    ax.set_title("The same kind of mistake costs half a point or tens of points", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _reuse(plt, path, reuse):
    ks, best, honest = reuse
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.axhline(0.70, color=GREY, linestyle=":", linewidth=1.6)
    ax.text(8, 0.692, "dotted line: true accuracy of every candidate, 0.70", fontsize=10)
    ax.plot(ks, best, color=ORANGE, marker="o", markersize=8, linewidth=2, label="best test score among K (leak)")
    ax.plot(ks, honest, color=BLUE, marker="s", markersize=8, linewidth=2, linestyle="--",
            label="chosen on validation, scored once on test")
    for k, v in zip(ks[1:], best[1:]):
        ax.text(k, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(0.68, 0.80)
    ax.set_xlabel("number of candidates K tried (logarithmic scale)", fontsize=11)
    ax.set_ylabel("mean reported accuracy (200 test rows)", fontsize=11)
    ax.set_title("Choosing by the test score inflates the reported number", fontsize=12)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.grid(True, color="#dddddd", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _se_vs_n(plt, path):
    import numpy as np

    n = np.geomspace(100, 100000, 100)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.plot(n, np.sqrt(math.log(40) / (2 * n)), color=BLACK, linewidth=2.2, label="Hoeffding radius, delta = 0.05")
    ax.plot(n, 0.5 / np.sqrt(n), color=BLUE, linewidth=2, linestyle="--", label="standard error at error rate 0.5 (worst case)")
    ax.plot(n, 0.3 / np.sqrt(n), color=ORANGE, linewidth=2, linestyle=":", label="standard error at error rate 0.1")
    ax.axvline(738, color=GREY, linewidth=1.2)
    radius = math.sqrt(math.log(40) / (2 * 738))
    ax.plot([738], [radius], marker="o", markersize=9, color=BLACK)
    ax.annotate(f"n = 738: radius {radius:.3f}", xy=(738, radius), xytext=(1500, 0.09), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of test rows n (logarithmic scale)", fontsize=11)
    ax.set_ylabel("error-rate difference (logarithmic scale)", fontsize=11)
    ax.set_title("Each measure of uncertainty is a constant over the square root of n", fontsize=12)
    ax.grid(True, which="both", color="#dddddd", linewidth=0.7)
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    reuse = _reuse_numbers()
    jobs = [
        ("NN07_population_and_sample.png", lambda p: _population(plt, p)),
        ("NN07_overfit_curves.png", lambda p: _overfit(plt, p)),
        ("NN07_per_example_gradients.png", lambda p: _per_example(plt, p)),
        ("NN07_epoch_trace.png", lambda p: _epoch_trace(plt, p)),
        ("NN07_spread_vs_batch.png", lambda p: _spread(plt, p)),
        ("NN07_sequential_steps.png", lambda p: _sequential(plt, p)),
        ("NN07_leakage_three_ways.png", lambda p: _leakage(plt, p, reuse)),
        ("NN07_test_reuse_optimism.png", lambda p: _reuse(plt, p, reuse)),
        ("NN07_se_vs_n.png", lambda p: _se_vs_n(plt, p)),
    ]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(path)
        paths.append(path)
    return paths
