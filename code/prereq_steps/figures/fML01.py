"""fML01.py -- figures for the machine-learning lesson ML01 (supervised tasks, risk, baselines and splits).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every curve or mark
also differs by line style or marker and carries a text label, so no information is carried by colour alone.
Run as a script, it writes the tracked copies into <repository root>/prereq/figures.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")

ROWS = [(0, 2), (1, 1), (1, 3), (2, 2), (2, 4)]                 # the one-page data set of the lesson


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def fig_one_page_losses(plt, path):
    """Five rows, the rule g(x) = 2, and each squared error drawn as the area of a square."""
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax.axhline(2, color=BLUE, linewidth=2.4, label="the rule g(x) = 2")
    for i, (x, y) in enumerate(ROWS, start=1):
        e = 2 - y                                               # error g(x) - y
        if e != 0:
            side = abs(e)
            low = min(y, 2)
            ax.add_patch(plt.Rectangle((x, low), side, side, facecolor="#fde0cc", edgecolor=ORANGE,
                                       linewidth=1.6, hatch="//"))
            ax.plot([x, x], [y, 2], color=ORANGE, linewidth=2.2)
            ax.text(x + side / 2, low + side / 2, f"loss\n{e * e}", ha="center", va="center", fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        else:
            ax.text(x + 0.12, y + 0.22, "loss 0", fontsize=11)
        ax.plot(x, y, "o", color=BLACK, markersize=9, zorder=5)
        ax.text(x - 0.12, y, f"row {i}\n({x}, {y})", ha="right", va="center", fontsize=10)
    ax.set_xlim(-0.9, 4.3)
    ax.set_ylim(-0.3, 4.6)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks(range(0, 5))
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("input x (feature)", fontsize=11)
    ax.set_ylabel("target y and prediction g(x)", fontsize=11)
    ax.set_title("Squared loss = area of the square on each error.\n"
                 "Areas 0 + 1 + 1 + 0 + 4 = 6; empirical risk = 6 / 5 = 1.2", fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    _finish(fig, path)
    plt.close(fig)


def _risk_estimates(seed=0, repeats=2000, sizes=(5, 20, 80, 320)):
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    for m in sizes:
        x = rng.integers(0, 3, size=(repeats, m))
        y = 1 + x + rng.choice([-1, 1], size=(repeats, m))
        out[m] = ((2 - y) ** 2).mean(axis=1)
    return out


def fig_risk_estimates(plt, path):
    """Empirical risk of g = 2 on many samples: centred on R = 5/3, spread shrinking like 1/sqrt(m)."""
    import numpy as np
    est = _risk_estimates()
    rng = np.random.default_rng(1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for k, (m, values) in enumerate(est.items()):
        jitter = rng.uniform(-0.28, 0.28, size=values.size)
        ax1.plot(k + jitter, values, ".", color=BLUE, alpha=0.18, markersize=4)
        ax1.errorbar(k + 0.42, values.mean(), yerr=values.std(), fmt="s", color=BLACK, capsize=6,
                     markersize=6)
    ax1.axhline(5 / 3, color=ORANGE, linestyle="--", linewidth=2.2, label="true risk R(g) = 5/3")
    ax1.set_xticks(range(len(est)))
    ax1.set_xticklabels([f"m = {m}" for m in est])
    ax1.set_xlabel("sample size m (rows per sample); 2000 samples each", fontsize=11)
    ax1.set_ylabel("empirical risk of g(x) = 2 on one sample", fontsize=11)
    ax1.set_title("Each dot is one sample's average loss.\nBlack square and bar: mean and std of the 2000",
                  fontsize=12)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(True, axis="y", color="#dddddd")
    ms = np.array(list(est))
    stds = np.array([v.std() for v in est.values()])
    ax2.loglog(ms, stds, "o", color=BLUE, markersize=8, label="measured std of the estimates")
    grid = np.geomspace(4, 400, 50)
    ax2.loglog(grid, math.sqrt(26 / 9) / np.sqrt(grid), "-", color=GREEN, linewidth=2,
               label="sqrt(26/9) / sqrt(m)")
    ax2.set_xlabel("sample size m (log scale)", fontsize=11)
    ax2.set_ylabel("std of the estimates (log scale)", fontsize=11)
    ax2.set_title("4 times the rows, half the spread", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, which="both", color="#eeeeee")
    _finish(fig, path)
    plt.close(fig)


def fig_joint_law(plt, path):
    """The six-point law on a grid, its conditional means and spreads, and a zero-mass input."""
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    for x in (0, 1, 2):
        for e in (-1, 1):
            y = 1 + x + e
            ax.plot(x, y, "o", color=BLUE, markersize=22, alpha=0.85)
            ax.text(x + 0.17, y, "p = 1/6", va="center", fontsize=10)
        mu = 1 + x
        ax.plot(x, mu, "D", color=ORANGE, markersize=11, zorder=5)
        ax.text(x + 0.17, mu, f"mu({x}) = {mu}", va="center", fontsize=10, color=BLACK)
        ax.plot([x - 0.06, x - 0.06], [mu - 1, mu + 1], color=GREEN, linewidth=2.4, linestyle="--")
    ax.plot(3, 0, "o", markersize=22, markerfacecolor="white", markeredgecolor=GREY, markeredgewidth=2)
    ax.text(3.17, 0.0, "p = 0\n(zero mass)", va="center", fontsize=10)
    ax.text(3.0, 1.2, "q(3) = 0:\nno conditional\nmean exists", ha="center", fontsize=10, color=GREY)
    for x in (0, 1, 2):
        ax.text(x, -0.75, f"q({x}) = 1/3", ha="center", fontsize=10)
    ax.text(3, -0.75, "q(3) = 0", ha="center", fontsize=10)
    ax.set_xlim(-0.5, 3.9)
    ax.set_ylim(-1.0, 4.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks(range(0, 5))
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("input value x", fontsize=11)
    ax.set_ylabel("target value y", fontsize=11)
    ax.set_title("Filled circles: the six outcomes, mass 1/6 each. Diamonds: conditional means mu(x).\n"
                 "Dashed bars: mu(x) - 1 to mu(x) + 1, the spread that gives v(x) = 1", fontsize=11)
    _finish(fig, path)
    plt.close(fig)


def fig_conditional_parabola(plt, path):
    """At x = 0: E[(c - Y)^2 | X = 0] = v + (c - mu)^2 = 1 + (c - 1)^2."""
    import numpy as np
    c = np.linspace(-1.0, 3.0, 300)
    risk = 1 + (c - 1) ** 2
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.plot(c, risk, color=BLUE, linewidth=2.6, label="E[(c - Y)^2 | X = 0] = 1 + (c - 1)^2")
    ax.axhline(1, color=GREEN, linestyle="--", linewidth=2, label="noise floor v(0) = 1")
    ax.plot(1, 1, "D", color=ORANGE, markersize=11, zorder=5)
    ax.annotate("minimum at c = mu(0) = 1,\nvalue v(0) = 1", xy=(1, 1), xytext=(1.25, 2.7), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.plot([2, 2], [1, 2], color=ORANGE, linewidth=3)
    ax.plot(2, 2, "o", color=BLACK, markersize=8)
    ax.text(2.07, 1.5, "(c - mu)^2 = 1\nat c = 2", fontsize=11, va="center")
    ax.set_xlabel("prediction c = g(0) at the input x = 0", fontsize=11)
    ax.set_ylabel("expected squared loss at x = 0", fontsize=11)
    ax.set_title("Any prediction pays the noise v(0); only c = mu(0) pays nothing more", fontsize=12)
    ax.set_ylim(0, 5.2)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper center", fontsize=10)
    _finish(fig, path)
    plt.close(fig)


def fig_constant_fit(plt, path):
    """SSE(c) for y = [1, 2, 2]: a parabola with its lowest point at the mean 5/3."""
    import numpy as np
    ys = [1, 2, 2]
    c = np.linspace(0.5, 3.0, 300)
    sse = sum((c - y) ** 2 for y in ys)
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.plot(c, sse, color=BLUE, linewidth=2.6, label="SSE(c) = (c-1)^2 + (c-2)^2 + (c-2)^2")
    for cc, label, dx, dy, ha in ((1.0, "c = 1: SSE 2", -0.06, 0.0, "right"),
                                  (1.5, "c = 3/2: SSE 3/4", -0.06, 0.1, "right"),
                                  (2.0, "c = 2: SSE 1", 0.07, -0.12, "left"),
                                  (2.5, "c = 5/2: SSE 11/4", 0.07, -0.1, "left")):
        val = sum((cc - y) ** 2 for y in ys)
        ax.plot(cc, val, "o", color=BLACK, markersize=7)
        ax.text(cc + dx, val + dy, label, fontsize=10, ha=ha)
    ax.plot(5 / 3, 2 / 3, "D", color=ORANGE, markersize=11, zorder=5)
    ax.annotate("minimum at c = ybar = 5/3,\nSSE 2/3, MSE 2/9", xy=(5 / 3, 2 / 3), xytext=(1.25, 2.3),
                fontsize=11, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.axhline(2 / 3, color=GREEN, linestyle="--", linewidth=1.8, label="SSE(ybar) = 2/3")
    ax.set_xlabel("constant prediction c", fontsize=11)
    ax.set_ylabel("sum of squared errors on y = [1, 2, 2]", fontsize=11)
    ax.set_title("SSE(c) = 3 (c - 5/3)^2 + 2/3: the mean baseline is the lowest point", fontsize=12)
    ax.set_ylim(0, 5.0)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper right", fontsize=10)
    _finish(fig, path)
    plt.close(fig)


def _fisher_yates_steps(seed=3):
    import random
    order = [f"r{k}" for k in range(8)]
    rng = random.Random(seed)
    steps = [(None, None, order[:])]
    for i in range(len(order) - 1, 0, -1):
        j = rng.randrange(i + 1)
        order[i], order[j] = order[j], order[i]
        steps.append((i, j, order[:]))
    return steps


def fig_split(plt, path):
    """The seeded Fisher-Yates shuffle, one swap per row, then the role assignment."""
    steps = _fisher_yates_steps()
    fig, ax = plt.subplots(figsize=(11.0, 7.4))
    n_rows = len(steps) + 1
    for r, (i, j, order) in enumerate(steps):
        ytop = n_rows - r
        label = "start" if i is None else f"i = {i}, j = {j}"
        ax.text(-0.3, ytop + 0.4, label, ha="right", va="center", fontsize=10)
        for k, name in enumerate(order):
            swapped = i is not None and k in (i, j)
            ax.add_patch(plt.Rectangle((k, ytop), 0.92, 0.8, facecolor="#fde0cc" if swapped else "white",
                                       edgecolor=ORANGE if swapped else BLACK, linewidth=2.2 if swapped else 1.0,
                                       hatch="//" if swapped else None))
            ax.text(k + 0.46, ytop + 0.4, name, ha="center", va="center", fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.9))
        if i is not None and i == j:
            ax.text(8.1, ytop + 0.4, "j = i: no change", va="center", fontsize=10, color=GREY)
    final = steps[-1][2]
    roles = ["train"] * 4 + ["validation"] * 2 + ["test"] * 2
    faces = {"train": "#cfe3f2", "validation": "#d6f0e6", "test": "#f3dbe9"}
    hatches = {"train": None, "validation": "..", "test": "xx"}
    for k, (name, role) in enumerate(zip(final, roles)):
        ax.add_patch(plt.Rectangle((k, 0), 0.92, 0.8, facecolor=faces[role], edgecolor=BLACK, linewidth=1.4,
                                   hatch=hatches[role]))
        ax.text(k + 0.46, 0.4, name, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.9))
    ax.text(-0.3, 0.4, "roles", ha="right", va="center", fontsize=10)
    for start, width, role in ((0, 4, "train: positions 0-3"), (4, 2, "validation: 4-5"), (6, 2, "test: 6-7")):
        ax.text(start + width / 2 - 0.04, -0.45, role, ha="center", fontsize=10)
    for k in range(8):
        ax.text(k + 0.46, n_rows + 1.05, f"pos {k}", ha="center", fontsize=9, color=GREY)
    ax.set_xlim(-2.2, 10.0)
    ax.set_ylim(-0.9, n_rows + 1.4)
    ax.axis("off")
    ax.set_title("Seeded shuffle (Fisher-Yates, seed 3): each row swaps positions i and j (hatched boxes).\n"
                 "The last order is cut into train, validation and test", fontsize=12)
    _finish(fig, path)
    plt.close(fig)


def selection_bias(seed=1, repeats=1000, ks=(1, 3, 10, 30, 100, 300, 1000), n_test=30):
    """Choose the best of K random affine models on one test set; return the averages per K."""
    import numpy as np
    rng = np.random.default_rng(seed)

    def draw(m):
        x = rng.integers(0, 3, size=m)
        return x, 1 + x + rng.choice([-1, 1], size=m)

    rows = []
    for K in ks:
        t_all, r_all, f_all = [], [], []
        for _ in range(repeats):
            a = rng.uniform(0.0, 3.0, size=K)
            b = rng.uniform(-0.5, 1.5, size=K)
            x, y = draw(n_test)
            test = ((a[:, None] + b[:, None] * x[None, :] - y[None, :]) ** 2).mean(axis=1)
            k = int(np.argmin(test))
            xf, yf = draw(n_test)
            t_all.append(test[k])
            r_all.append(1 + sum((a[k] + b[k] * xx - (1 + xx)) ** 2 for xx in (0, 1, 2)) / 3)
            f_all.append(np.mean((a[k] + b[k] * xf - yf) ** 2))
        rows.append((K, float(np.mean(t_all)), float(np.mean(r_all)), float(np.mean(f_all))))
    return rows


def fig_selection_bias(plt, path):
    rows = selection_bias()
    ks = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.semilogx(ks, [r[1] for r in rows], "o-", color=ORANGE, linewidth=2.4, markersize=8,
                label="test MSE of the winner (the number a careless report prints)")
    ax.semilogx(ks, [r[2] for r in rows], "s--", color=BLUE, linewidth=2.4, markersize=8,
                label="true risk of the winner (exact, from the law)")
    ax.semilogx(ks, [r[3] for r in rows], "^:", color=GREEN, linewidth=2.4, markersize=8,
                label="winner's MSE on a fresh test set")
    ax.axhline(1.0, color=BLACK, linewidth=1.4, linestyle="-.", label="lowest risk any rule can have: 1")
    ax.set_xlabel("number K of random models compared on the same 30 test rows (log scale)", fontsize=11)
    ax.set_ylabel("mean over 1000 repetitions", fontsize=11)
    ax.set_title("Choosing on the test set makes the test score optimistic:\n"
                 "for large K the reported score falls below the best possible risk", fontsize=12)
    ax.grid(True, which="both", color="#eeeeee")
    ax.legend(fontsize=9.5, loc="upper right")
    ax.set_ylim(0.8, 2.6)
    _finish(fig, path)
    plt.close(fig)


def fig_losses(plt, path):
    """Regression losses against the error; classification losses against p(true label)."""
    import numpy as np
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))
    e = np.linspace(-2.5, 2.5, 300)
    ax1.plot(e, e ** 2, color=BLUE, linewidth=2.4, label="squared loss e^2")
    ax1.plot(e, np.abs(e), color=ORANGE, linewidth=2.4, linestyle="--", label="absolute loss |e|")
    for err, name in ((-0.5, "row 1"), (0.0, "row 2"), (2.0, "row 3")):
        ax1.plot(err, err ** 2, "o", color=BLUE, markersize=8)
        ax1.plot(err, abs(err), "s", color=ORANGE, markersize=7)
        ax1.text(err + 0.08, err ** 2 + 0.35, name, fontsize=10)
    ax1.set_xlabel("error e = prediction - target (target units)", fontsize=11)
    ax1.set_ylabel("loss of one prediction", fontsize=11)
    ax1.set_title("Regression: the square punishes large errors more", fontsize=12)
    ax1.grid(True, color="#dddddd")
    ax1.legend(fontsize=10)
    ax1.set_ylim(-0.2, 6.5)
    p = np.linspace(0.01, 0.99, 400)
    ax2.plot(p, -np.log(p), color=BLUE, linewidth=2.4, label="log loss -ln p")
    ax2.step([0.0, 0.5, 1.0], [1, 0, 0], where="post", color=ORANGE, linewidth=2.4, linestyle="--",
             label="zero-one loss (threshold 0.5)")
    for pt, name, dy in ((0.8, "row 1", -0.45), (0.7, "row 2", 0.3), (0.4, "row 3", 0.25)):
        ax2.plot(pt, -math.log(pt), "o", color=BLUE, markersize=8)
        ax2.text(pt + 0.02, -math.log(pt) + dy, f"{name}: p = {pt}", fontsize=10)
    ax2.set_xlabel("probability the model gives to the true label", fontsize=11)
    ax2.set_ylabel("loss of one prediction", fontsize=11)
    ax2.set_title("Classification: log loss keeps paying for doubt", fontsize=12)
    ax2.grid(True, color="#dddddd")
    ax2.legend(fontsize=10)
    ax2.set_ylim(-0.2, 4.6)
    _finish(fig, path)
    plt.close(fig)


def fig_clip_and_radius(plt, path):
    """Clipped normalized loss for target 1, and the Hoeffding radius against n."""
    import numpy as np
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))
    raw = np.linspace(-3, 7, 500)
    ax1.plot(raw, (raw - 1) ** 2 / 16, color=GREY, linewidth=2.0, linestyle=":",
             label="raw squared error / 16 (unbounded)")
    ax1.plot(raw, (np.clip(raw, 0, 4) - 1) ** 2 / 16, color=BLUE, linewidth=2.6,
             label="clipped normalized loss")
    ax1.axhline(1, color=BLACK, linewidth=1.0, linestyle="-.")
    ax1.text(-2.9, 1.04, "largest allowed loss: 1", fontsize=10)
    ax1.axvspan(0, 4, color="#e8f1f8", zorder=0)
    ax1.text(2.0, 1.45, "[0, 4]: clipping changes nothing", ha="center", fontsize=10)
    for r in (-2.0, 6.0):
        ax1.plot(r, (min(4, max(0, r)) - 1) ** 2 / 16, "o", color=ORANGE, markersize=8)
    ax1.text(-2.0, 0.17, "raw -2 -> 0\nloss 1/16", ha="center", fontsize=10)
    ax1.text(6.0, 0.35, "raw 6 -> 4\nloss 9/16", ha="center", fontsize=10)
    ax1.set_xlabel("raw prediction (target y = 1)", fontsize=11)
    ax1.set_ylabel("loss", fontsize=11)
    ax1.set_ylim(-0.05, 1.8)
    ax1.set_title("Clipping bounds the loss in [0, 1]", fontsize=12)
    ax1.grid(True, color="#dddddd")
    ax1.legend(fontsize=10, loc="upper right")
    n = np.geomspace(10, 10000, 200)
    ax2.loglog(n, np.sqrt(np.log(2 / 0.05) / (2 * n)), color=BLUE, linewidth=2.6,
               label="radius sqrt(log(2/delta) / (2n)), delta = 0.05")
    for nn in (60, 738, 2952):
        r = math.sqrt(math.log(40) / (2 * nn))
        ax2.plot(nn, r, "o", color=ORANGE, markersize=8)
        ax2.text(nn * 1.15, r * 1.08, f"n = {nn}: {r:.4f}", fontsize=10)
    ax2.set_xlabel("number n of test rows (log scale)", fontsize=11)
    ax2.set_ylabel("Hoeffding radius (log scale)", fontsize=11)
    ax2.set_title("4 times the test rows, half the radius", fontsize=12)
    ax2.grid(True, which="both", color="#eeeeee")
    ax2.legend(fontsize=10)
    _finish(fig, path)
    plt.close(fig)


FIGURES = {
    "ML01_one_page_losses.png": fig_one_page_losses,
    "ML01_risk_estimates.png": fig_risk_estimates,
    "ML01_losses.png": fig_losses,
    "ML01_joint_law.png": fig_joint_law,
    "ML01_conditional_parabola.png": fig_conditional_parabola,
    "ML01_constant_fit.png": fig_constant_fit,
    "ML01_split.png": fig_split,
    "ML01_selection_bias.png": fig_selection_bias,
    "ML01_clip_and_radius.png": fig_clip_and_radius,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson ML01 into outdir and return the paths."""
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
