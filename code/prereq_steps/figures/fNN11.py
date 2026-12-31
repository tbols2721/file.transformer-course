"""fNN11.py -- figures for prereq chapter NN11 (normalization: groups, derivatives and complete state).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every group, curve
and bar also differs by hatching, line style, marker or a text label, so colour never carries
information alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, YELLOW = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000",
                                                    "#777777", "#F0E442")
X = [[1.0, 4.0], [3.0, 2.0], [5.0, 9.0]]


def fig_groups(plt, path):
    """The same 3-by-2 table grouped two ways: by column (batch norm) and by row (layer norm)."""
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    faces = [BLUE, ORANGE, GREEN]
    hatches = ["//", "..", "xx"]
    for ax, mode in zip(axes, ("batch", "layer")):
        ax.set_xlim(-1.3, 3.2)
        ax.set_ylim(-1.25, 3.6)
        ax.set_aspect("equal")
        ax.axis("off")
        for i in range(3):
            for j in range(2):
                k = j if mode == "batch" else i
                ax.add_patch(Rectangle((j, 2 - i), 1, 1, facecolor=faces[k], alpha=0.30, hatch=hatches[k],
                                       edgecolor=faces[k], linewidth=0.0))
                ax.add_patch(Rectangle((j, 2 - i), 1, 1, fill=False, edgecolor=BLACK, linewidth=1.2))
                ax.text(j + 0.5, 2 - i + 0.5, f"{X[i][j]:g}", ha="center", va="center", fontsize=20,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
        for i in range(3):
            ax.text(-0.12, 2 - i + 0.5, f"example {i}", ha="right", va="center", fontsize=12)
        for j in range(2):
            ax.text(j + 0.5, 3.12, f"feature {j}", ha="center", va="bottom", fontsize=12)
        if mode == "batch":
            ax.set_title("Batch normalisation: one group per FEATURE (column)\nmean and variance taken down the batch, axis 0",
                         fontsize=12)
            for j, (m, v) in enumerate(((3, "8/3"), (5, "26/3"))):
                ax.add_patch(Rectangle((j + 0.04, 0.04), 0.92, 2.92, fill=False, edgecolor=faces[j], linewidth=3.5))
                ax.text(j + 0.5, -0.12, f"mean {m}\nvar {v}", ha="center", va="top", fontsize=12, color=BLACK)
            ax.text(1.0, -0.95, "2 groups of 3 numbers. Example 0 is compared\nwith examples 1 and 2.", ha="center",
                    va="top", fontsize=11)
        else:
            ax.set_title("Layer normalisation: one group per EXAMPLE (row)\nmean and variance taken across the features, axis 1",
                         fontsize=12)
            for i, (m, v) in enumerate(((2.5, "9/4"), (2.5, "1/4"), (7, "4"))):
                ax.add_patch(Rectangle((0.04, 2 - i + 0.04), 1.92, 0.92, fill=False, edgecolor=faces[i], linewidth=3.5))
                ax.text(2.1, 2 - i + 0.5, f"mean {m:g}\nvar {v}", ha="left", va="center", fontsize=12)
            ax.text(1.0, -0.25, "3 groups of 2 numbers. Example 0 is compared\nonly with itself.", ha="center",
                    va="top", fontsize=11)
    fig.suptitle("Which cells are averaged together? Same table, two groupings (same hatching = same group)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_epsilon(plt, path):
    """mean(h^2) = v / (v + eps): approaches one when the variance is much larger than positive epsilon."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    r = np.logspace(-3, 5, 400)
    ax.semilogx(r, r / (r + 1.0), color=BLUE, linewidth=2.6, label="mean of h squared = v / (v + eps)")
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=1.4, label="the value 1 that people quote")
    points = [(1.0 / 3.0, "hand example 1:\nv = 1, eps = 3\nmean h² = 1/4", (0.012, 0.42)),
              (2.0, "hand example 5:\nv = 2/3, eps = 1/3\nmean h² = 2/3", (9.0, 0.36)),
              ((8.0 / 3.0) / 1e-5, "this lesson's batch:\nv = 8/3, eps = 0.00001\nmean h² ≈ 0.99999625", (700.0, 0.70))]
    for ratio, text, where in points:
        value = ratio / (ratio + 1.0)
        ax.plot([ratio], [value], marker="o", markersize=9, color=ORANGE, markeredgecolor=BLACK, zorder=5)
        ax.annotate(text, xy=(ratio, value), xytext=where, fontsize=10.5,
                    arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.1))
    ax.set_xlabel("v / eps  (group variance divided by epsilon; logarithmic axis)", fontsize=11)
    ax.set_ylabel("mean of h squared (variance of the normalised group)", fontsize=11)
    ax.set_title("A normalised group has variance v/(v+eps), which is below 1.\nIt approaches 1 as the variance grows relative to positive epsilon.",
                 fontsize=12)
    ax.set_ylim(-0.03, 1.1)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_three_terms(plt, path):
    """The three terms of dx for x = (1, 2, 3), eps = 1/3, u = (1, 2, 6)."""
    import numpy as np

    u = np.array([1.0, 2.0, 6.0])
    h = np.array([-1.0, 0.0, 1.0])
    t1 = u
    t2 = -np.full(3, u.mean())
    t3 = -h * (u * h).mean()
    total = t1 + t2 + t3
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    width = 0.2
    pos = np.arange(3)
    bars = [(t1, BLUE, "//", "term 1: u / s  (direct path)"),
            (t2, ORANGE, "..", "term 2: − mean(u) / s  (path through the mean)"),
            (t3, GREEN, "xx", "term 3: − h · mean(u·h) / s  (path through the variance)"),
            (total, BLACK, "", "dx = the sum of the three terms")]
    for k, (vals, colour, hatch, label) in enumerate(bars):
        rects = ax.bar(pos + (k - 1.5) * width, vals, width, color=colour if k < 3 else "#444444",
                       alpha=0.75 if k < 3 else 1.0, hatch=hatch, edgecolor=BLACK, label=label)
        for rect, val in zip(rects, vals):
            off = 0.15 if val >= 0 else -0.15
            text = "0.00" if abs(val) < 0.005 else f"{val:+.2f}"
            ax.text(rect.get_x() + rect.get_width() / 2, val + off, text, ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=BLACK, linewidth=1.0)
    ax.set_xticks(pos)
    ax.set_xticklabels(["coordinate 0\n(x = 1, h = −1, u = 1)", "coordinate 1\n(x = 2, h = 0, u = 2)",
                        "coordinate 2\n(x = 3, h = +1, u = 6)"], fontsize=10.5)
    ax.set_ylabel("contribution to dL/dx", fontsize=11)
    ax.set_ylim(-4.2, 7.6)
    ax.set_title("The gradient through a normalisation has three terms.\nTerm 2 is the same for every coordinate; term 3 is proportional to h; the black bars sum to zero.",
                 fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, axis="y", color="#dddddd")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_batch_dependence(plt, path):
    """Output for the fixed value 1 as its one batch-mate changes: train-mode BN, eval-mode BN, layer norm."""
    import numpy as np

    eps = 3.0
    t = np.linspace(-6, 10, 400)
    mu = (1.0 + t) / 2
    v = ((1.0 - mu) ** 2 + (t - mu) ** 2) / 2
    out = (1.0 - mu) / np.sqrt(v + eps)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.plot(t, out, color=BLUE, linewidth=2.6, label="batch norm, train mode: statistics of the batch (1, t)")
    ax.plot(t, np.full_like(t, (1.0 - 2.0) / np.sqrt(1.0 + eps)), color=ORANGE, linewidth=2.2, linestyle="--",
            label="batch norm, eval mode: stored mean 2, stored variance 1")
    ax.plot(t, np.full_like(t, -0.5 - 0.06), color=GREEN, linewidth=2.2, linestyle=":",
            label="layer norm of the row (1, 3): uses no other example\n(drawn 0.06 lower so that both flat lines can be seen)")
    for tm, label, where in ((3.0, "batch (1, 3):\noutput −1/2", (3.6, -0.22)), (7.0, "batch (1, 7):\noutput −√3/2 ≈ −0.866", (6.2, -0.45))):
        m = (1 + tm) / 2
        val = (1 - m) / np.sqrt(((1 - m) ** 2 + (tm - m) ** 2) / 2 + eps)
        ax.plot([tm], [val], marker="o", markersize=9, color=BLUE, markeredgecolor=BLACK, zorder=5)
        ax.annotate(label, xy=(tm, val), xytext=where, fontsize=10.5, arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.1))
    ax.axvline(1.0, color=GREY, linewidth=1.0)
    ax.annotate("batch-mate equals 1:\nconstant group, output 0", xy=(1.0, 0.0), xytext=(1.5, 0.45), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.1))
    ax.set_xlabel("t = the value of the OTHER example in the batch (the fixed example has the value 1)", fontsize=11)
    ax.set_ylabel("normalised output for the fixed example", fontsize=11)
    ax.set_title("In train mode, batch normalisation's answer for one example depends on its batch-mate.\nWith stored statistics, or with layer normalisation, it does not (epsilon = 3).",
                 fontsize=12)
    ax.set_ylim(-1.9, 1.05)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="lower left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_running(plt, path):
    """Running mean and variance over 60 training batches for two momentum values."""
    import numpy as np

    rng = np.random.default_rng(0)
    batches = 3.0 + 2.0 * rng.standard_normal((60, 8))         # population mean 3, variance 4
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    styles = {0.1: (BLUE, "-", "o"), 0.5: (ORANGE, "--", "s")}
    for momentum, (colour, style, marker) in styles.items():
        m, v = 0.0, 1.0
        ms, vs = [m], [v]
        for b in batches:
            m = (1 - momentum) * m + momentum * b.mean()
            v = (1 - momentum) * v + momentum * b.var(ddof=1)
            ms.append(m)
            vs.append(v)
        axes[0].plot(range(61), ms, color=colour, linestyle=style, marker=marker, markersize=3.5, linewidth=1.8,
                     label=f"momentum {momentum}")
        axes[1].plot(range(61), vs, color=colour, linestyle=style, marker=marker, markersize=3.5, linewidth=1.8,
                     label=f"momentum {momentum}")
    axes[0].axhline(3.0, color=BLACK, linestyle=":", linewidth=1.6, label="population mean 3")
    axes[1].axhline(4.0, color=BLACK, linestyle=":", linewidth=1.6, label="population variance 4")
    axes[0].set_ylabel("running mean", fontsize=11)
    axes[1].set_ylabel("running variance", fontsize=11)
    axes[0].set_title("Running mean: starts at 0", fontsize=12)
    axes[1].set_title("Running variance: starts at 1", fontsize=12)
    for ax in axes:
        ax.set_xlabel("number of training batches seen (8 examples each)", fontsize=11)
        ax.grid(True, color="#dddddd")
        ax.legend(fontsize=10, loc="lower right")
    fig.suptitle("new = (1 − momentum) · old + momentum · batch statistic.  Small momentum: slow start, smooth.  Large momentum: fast, noisy.",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN11_groups_grid.png", fig_groups), ("NN11_epsilon_variance.png", fig_epsilon),
            ("NN11_three_terms.png", fig_three_terms), ("NN11_batch_dependence.png", fig_batch_dependence),
            ("NN11_running_state.png", fig_running)]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
