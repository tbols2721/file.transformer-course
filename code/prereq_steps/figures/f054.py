"""f054.py -- figures for prereq lesson 054 (expectation and conditional expectation).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set. Every bar, cell and
marker carries its number as text or differs by hatch pattern or marker shape as well as by colour.

The lesson's examples are the defaults: four outcomes with weights 1/8, 3/8, 1/4, 1/4 and values 0, 2, 4, 8;
a nine-cell dependent joint table in tenths; a two-context next-token table.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
SKY = "#56B4E9"
GREY = "#777777"

F = Fraction
WEIGHTS = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
VALUES = (F(0), F(2), F(4), F(8))
GROUPS = ((0, 1), (2, 3))
JOINT = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0),
         (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0),     (2, 1): F(1, 10), (2, 2): F(2, 10)}
CONTEXT = {"the": F(2, 3), "cat": F(1, 3)}
TRUE_NEXT = {"the": {"cat": F(1, 2), "mat": F(1, 4), "rat": F(1, 4)}, "cat": {"sat": F(1, 2), "ate": F(1, 2)}}
MODEL_NEXT = {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1}, "cat": {"sat": 0.8, "ate": 0.2}}


def _frac(q) -> str:
    q = F(q)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _dec(q, digits: int = 4) -> str:
    """'= d' when the decimal d with at most `digits` places is exact, else '≈ d' rounded to `digits` places."""
    q = F(q)
    text = f"{float(q):.{digits}f}".rstrip("0").rstrip(".")
    return f"= {text}" if F(text) == q else f"≈ {float(q):.{digits}f}"


def _margins(joint):
    xs = sorted({x for x, _ in joint})
    ys = sorted({y for _, y in joint})
    px = {x: sum(joint.get((x, y), F(0)) for y in ys) for x in xs}
    py = {y: sum(joint.get((x, y), F(0)) for x in xs) for y in ys}
    return xs, ys, px, py


def _balance_point(plt, path: Path, weights=WEIGHTS, values=VALUES) -> Path:
    """Weights stacked on a number line; the mean is the point where the line balances."""
    mean = sum(w * v for w, v in zip(weights, values))
    lo, hi = float(min(values)), float(max(values))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.hlines(0, lo - 0.6, hi + 0.6, color="black", linewidth=3)
    for w, v in zip(weights, values):
        ax.add_patch(plt.Rectangle((float(v) - 0.3, 0.03), 0.6, float(w) * 4, facecolor=BLUE, edgecolor="black",
                                   hatch="//", alpha=0.75))
        ax.text(float(v), float(w) * 4 + 0.12, f"weight {_frac(w)}", ha="center", fontsize=11)
        ax.text(float(v), -0.62, f"x = {_frac(v)}", ha="center", va="top", fontsize=11)
        ax.text(float(v), -0.92, f"{_frac(v)} × {_frac(w)} = {_frac(v * w)}", ha="center", va="top", fontsize=10,
                color="black")
    ax.plot([float(mean)], [-0.04], marker="^", markersize=22, color=RED, zorder=4, clip_on=False)
    ax.annotate(f"E[X] = {_frac(mean)} {_dec(mean)}\n(the balance point;\nnot a possible value here)",
                xy=(float(mean), -0.3), xytext=(float(mean) + 1.0, -1.75), fontsize=11, ha="left",
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlim(lo - 1.0, hi + 1.0)
    ax.set_ylim(-2.3, 2.2)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("value of X (seconds)", fontsize=11)
    ax.set_title("Expectation = sum of value × weight. Block height shows the weight; the triangle is the mean",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _square_then_average(plt, path: Path, weights=WEIGHTS, values=VALUES) -> Path:
    """E[g(X)] against g(E[X]) for g(x) = x squared."""
    mean = sum(w * v for w, v in zip(weights, values))
    second = sum(w * v * v for w, v in zip(weights, values))
    lo, hi = float(min(values)), float(max(values))
    xs = [lo + (hi - lo) * k / 200 for k in range(201)]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.plot(xs, [x * x for x in xs], color=GREY, linewidth=2, label="g(x) = x²")
    for w, v in zip(weights, values):
        ax.plot([float(v)], [float(v * v)], marker="o", markersize=8 + 40 * float(w), color=BLUE, alpha=0.75,
                markeredgecolor="black", zorder=3)
        ax.annotate(f"x = {_frac(v)}, x² = {_frac(v * v)}\nweight {_frac(w)}", xy=(float(v), float(v * v)),
                    xytext=((float(v) - 2.3, float(v * v) - 2) if v == max(values) else
                            (float(v) + 0.4, float(v * v) - 1.0) if v > 3 else
                            (float(v) + 0.25, float(v * v) - 6 if v > 1 else float(v * v) + 5)), fontsize=10)
    ax.axhline(float(second), color=RED, linestyle="--", linewidth=2)
    ax.text(lo + 0.05, float(second) + 1.2, f"E[X²] = {_frac(second)} {_dec(second)}  (square first, then average)",
            color="black", fontsize=11)
    ax.plot([float(mean)], [float(mean * mean)], marker="s", markersize=13, color=ORANGE, markeredgecolor="black",
            zorder=4)
    ax.vlines(float(mean), 0, float(mean * mean), color=ORANGE, linestyle=":", linewidth=2)
    ax.annotate(f"(E[X])² = ({_frac(mean)})² = {_frac(mean * mean)} {_dec(mean * mean)}\n"
                f"(average first, then square)", xy=(float(mean), float(mean * mean)),
                xytext=(float(mean) + 0.9, float(mean * mean) - 9), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("", xy=(lo + 0.6, float(second)), xytext=(lo + 0.6, float(mean * mean)),
                arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(lo + 0.7, float(second + mean * mean) / 2, f"gap {_frac(second - mean * mean)}", fontsize=11, va="center")
    ax.set_xlabel("value x of X (circle area grows with the weight)", fontsize=11)
    ax.set_ylabel("x²", fontsize=11)
    ax.set_title("E[g(X)] is not g(E[X]): the dashed line and the square marker are at different heights", fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _table(ax, joint, title, unit=10):
    """Heatmap of a joint table with each cell labelled and the marginals in an extra row and column."""
    from matplotlib.patches import Rectangle
    xs, ys, px, py = _margins(joint)
    grid = [[float(joint.get((x, y), F(0))) for y in ys] for x in xs]
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(r) for r in grid) * 1.6, aspect="equal")
    lab = lambda q: f"{F(q) * unit}/{unit}" if (F(q) * unit).denominator == 1 else _frac(q)
    nx, ny = len(xs), len(ys)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            ax.text(j, i, lab(joint.get((x, y), F(0))), ha="center", va="center", fontsize=13, fontweight="bold")
        ax.add_patch(Rectangle((ny - 0.5 + 0.15, i - 0.5), 1.0, 1.0, facecolor=ORANGE, edgecolor="black", hatch="//",
                               alpha=0.45))
        ax.text(ny + 0.15, i, lab(px[x]), ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for j, y in enumerate(ys):
        ax.add_patch(Rectangle((j - 0.5, nx - 0.5 + 0.15), 1.0, 1.0, facecolor=GREEN, edgecolor="black", hatch="..",
                               alpha=0.45))
        ax.text(j, nx + 0.15, lab(py[y]), ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(ny + 0.15, nx + 0.15, "1", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(ny + 0.15, -0.66, "p_X(x)", ha="center", va="center", fontsize=11)
    ax.text(-0.62, nx + 0.15, "p_Y(y)", ha="right", va="center", fontsize=11)
    ax.set_xlim(-0.5, ny + 0.7)
    ax.set_ylim(nx + 0.7, -0.5)
    ax.set_xticks(range(ny))
    ax.set_xticklabels([f"Y = {y}" for y in ys], fontsize=11)
    ax.set_yticks(range(nx))
    ax.set_yticklabels([f"X = {x}" for x in xs], fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=12, pad=22)


def _linearity_vs_product(plt, path: Path, joint=None) -> Path:
    """A dependent joint table; E[X+Y] equals E[X]+E[Y], E[XY] does not equal E[X]E[Y]."""
    joint = JOINT if joint is None else joint
    xs, ys, px, py = _margins(joint)
    ex = sum(x * px[x] for x in xs)
    ey = sum(y * py[y] for y in ys)
    e_sum = sum((x + y) * m for (x, y), m in joint.items())
    e_prod = sum(x * y * m for (x, y), m in joint.items())
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    _table(a, joint, "A dependent joint table (cells are P(X = x, Y = y))")
    pairs = [("E[X + Y]\nfrom the table", e_sum, BLUE, "//"), ("E[X] + E[Y]\nfrom the margins", ex + ey, BLUE, ".."),
             ("E[XY]\nfrom the table", e_prod, RED, "//"), ("E[X] × E[Y]\nfrom the margins", ex * ey, RED, "..")]
    positions = [0, 1, 2.6, 3.6]
    for pos, (name, value, colour, hatch) in zip(positions, pairs):
        b.bar(pos, float(value), 0.8, color=colour, hatch=hatch, edgecolor="black", alpha=0.7)
        b.text(pos, float(value) + 0.04, _frac(value), ha="center", fontsize=13, fontweight="bold")
    b.set_xticks(positions)
    b.set_xticklabels([p[0] for p in pairs], fontsize=10)
    top = max(float(p[1]) for p in pairs)
    b.set_ylim(0, top + 0.5)
    b.text(0.5, top + 0.3, "equal: linearity" if e_sum == ex + ey else "not equal", ha="center", fontsize=12)
    b.text(3.1, top + 0.3, "equal" if e_prod == ex * ey else "not equal: dependence", ha="center", fontsize=12)
    b.set_ylabel("expected value", fontsize=11)
    b.set_title("Sums need only the margins. Products need the joint table", fontsize=12)
    b.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _conditional_mean_function(plt, path: Path, joint=None) -> Path:
    """E[Y | X = x] drawn as a function of x, with the conditional laws and the overall mean."""
    joint = JOINT if joint is None else joint
    xs, ys, px, py = _margins(joint)
    cond = {x: {y: joint.get((x, y), F(0)) / px[x] for y in ys} for x in xs if px[x] > 0}
    means = {x: sum(y * cond[x][y] for y in ys) for x in cond}
    overall = sum(means[x] * px[x] for x in means)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw=dict(width_ratios=[1.05, 1]))
    grid = [[float(cond[x][y]) for y in ys] for x in cond]
    a.imshow(grid, cmap="Oranges", vmin=0, vmax=1.4, aspect="equal")
    for i, x in enumerate(cond):
        for j, y in enumerate(ys):
            a.text(j, i, _frac(cond[x][y]), ha="center", va="center", fontsize=13, fontweight="bold")
        a.text(len(ys) + 0.1, i, f"{_frac(means[x])}", ha="center", va="center", fontsize=13, fontweight="bold",
               bbox=dict(facecolor="white", edgecolor=RED, pad=4))
        a.text(len(ys) + 1.1, i, f"{_frac(px[x])}", ha="center", va="center", fontsize=12)
    a.text(len(ys) + 0.1, -0.66, "E[Y | X = x]", ha="center", va="center", fontsize=11)
    a.text(len(ys) + 1.1, -0.66, "p_X(x)", ha="center", va="center", fontsize=11)
    a.set_xlim(-0.5, len(ys) + 1.6)
    a.set_ylim(len(cond) - 0.5, -0.5)
    a.set_xticks(range(len(ys)))
    a.set_xticklabels([f"Y = {y}" for y in ys], fontsize=11)
    a.set_yticks(range(len(cond)))
    a.set_yticklabels([f"given X = {x}" for x in cond], fontsize=11)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        a.spines[side].set_visible(False)
    a.set_title("Each row is a conditional law p(y | x); it adds to 1.\nIts mean is in the boxed column", fontsize=12,
                pad=22)
    for x in cond:
        for y in ys:
            if cond[x][y] > 0:
                b.plot([x], [y], marker="o", markersize=6 + 30 * float(cond[x][y]), color=SKY,
                       markeredgecolor="black", alpha=0.8, zorder=2)
                b.text(x + 0.12, y + 0.08, _frac(cond[x][y]), fontsize=10)
    b.plot(list(cond), [float(means[x]) for x in cond], marker="D", markersize=11, color=RED, linewidth=2, zorder=4,
           label="E[Y | X = x]: one number for each x")
    b.axhline(float(overall), color="black", linestyle="--", linewidth=1.5,
              label=f"E[Y] = {_frac(overall)} (p_X-weighted mean of the diamonds)")
    b.set_xticks(list(cond))
    b.set_xlim(min(cond) - 0.5, max(cond) + 0.6)
    b.set_ylim(min(ys) - 0.5, max(ys) + 0.9)
    b.set_yticks(ys)
    b.set_xlabel("conditioning value x", fontsize=11)
    b.set_ylabel("value y (circle area grows with p(y | x))", fontsize=11)
    b.set_title("The conditional mean is a function of x", fontsize=12)
    b.legend(loc="upper left", fontsize=10)
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _tower_cells(plt, path: Path, weights=WEIGHTS, values=VALUES, groups=GROUPS) -> Path:
    """Area picture: width = probability, height = value. Replacing X by its cell means keeps the total area."""
    mean = sum(w * v for w, v in zip(weights, values))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    left = F(0)
    edges = []
    for k, (w, v) in enumerate(zip(weights, values)):
        ax.add_patch(plt.Rectangle((float(left), 0), float(w), float(v), facecolor=SKY, edgecolor="black",
                                   hatch="//", alpha=0.6))
        ax.text(float(left + w / 2), -0.45, f"ω{k + 1}\np = {_frac(w)}", ha="center", va="top", fontsize=10)
        ax.text(float(left + w / 2), float(v) + 0.12, f"X = {_frac(v)}", ha="center", fontsize=10)
        edges.append((left, left + w))
        left += w
    labels = "ABCDEFGH"
    for g, cell in enumerate(groups):
        mass = sum(weights[i] for i in cell)
        if mass == 0:
            continue
        cm = sum(weights[i] * values[i] for i in cell) / mass
        lo, hi = edges[cell[0]][0], edges[cell[-1]][1]
        ax.hlines(float(cm), float(lo), float(hi), color=RED, linewidth=4, zorder=4)
        ax.text(float(lo) + 0.008, float(cm) + 0.22, f"Z = E[X | {labels[g]}] = {_frac(cm)}", ha="left",
                fontsize=11, color="black", fontweight="bold",
                bbox=dict(facecolor="white", edgecolor=RED, pad=2), zorder=5)
        ax.text(float(lo + hi) / 2, -2.0, f"cell {labels[g]}, P = {_frac(mass)}", ha="center", fontsize=11)
        ax.vlines([float(lo), float(hi)], -2.3, float(max(values)) + 0.8, color=GREY, linestyle=":", linewidth=1)
    ax.axhline(float(mean), color="black", linestyle="--", linewidth=1.5)
    ax.text(1.005, float(mean), f"E[X] = E[Z]\n= {_frac(mean)}", va="center", fontsize=11)
    ax.set_xlim(0, 1.16)
    ax.set_ylim(-2.4, float(max(values)) + 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("cumulative probability (the width of each bar is the outcome's probability)", fontsize=11)
    ax.set_ylabel("value", fontsize=11)
    ax.set_title("Area = value × probability. Thick lines: X replaced by its mean inside each cell.\n"
                 "The area under the thick lines equals the hatched area: the tower identity", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def token_world_losses(n: int = 1200, seed: int = 0):
    """n (context, next) examples drawn from the true table, and each example's loss -ln q(next | context)."""
    rng = random.Random(seed)
    contexts = list(CONTEXT)
    losses = []
    for _ in range(n):
        c = rng.choices(contexts, weights=[float(CONTEXT[k]) for k in contexts], k=1)[0]
        nxt = rng.choices(list(TRUE_NEXT[c]), weights=[float(p) for p in TRUE_NEXT[c].values()], k=1)[0]
        losses.append(-math.log(MODEL_NEXT[c][nxt]))
    return losses


def expected_loss(model=None):
    """Per-context and overall expected loss under the true table, for a model table q (default MODEL_NEXT)."""
    model = MODEL_NEXT if model is None else model
    per = {c: sum(float(p) * -math.log(float(model[c][w])) for w, p in TRUE_NEXT[c].items()) for c in CONTEXT}
    return per, sum(float(CONTEXT[c]) * per[c] for c in CONTEXT)


def _minibatch_spread(plt, path: Path, sizes=(4, 16, 64), n_batches: int = 2000, seed: int = 0) -> Path:
    """Histograms of minibatch mean losses for three batch sizes, around the full-data mean."""
    losses = token_world_losses()
    full = sum(losses) / len(losses)
    rng = random.Random(seed)
    fig, axes = plt.subplots(1, len(sizes), figsize=(13.5, 4.6), sharex=True, sharey=True)
    hatches = ["//", "..", "xx"]
    colours = [SKY, ORANGE, GREEN]
    for ax, size, hatch, colour in zip(axes, sizes, hatches, colours):
        means = [sum(rng.sample(losses, size)) / size for _ in range(n_batches)]
        centre = sum(means) / len(means)
        spread = math.sqrt(sum((m - centre) ** 2 for m in means) / len(means))
        ax.hist(means, bins=[0.1 * k for k in range(0, 24)], color=colour, hatch=hatch, edgecolor="black", alpha=0.75)
        ax.axvline(full, color="black", linestyle="--", linewidth=2)
        ax.set_title(f"batch size {size}\nmean of batch means {centre:.3f}, spread {spread:.3f}", fontsize=11)
        ax.set_xlabel("minibatch mean loss (nats)", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"number of batches (of {n_batches})", fontsize=11)
    fig.suptitle(f"A minibatch mean estimates the full-data mean {full:.3f} (dashed). "
                 f"Larger batches: same centre, smaller spread", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _next_token_loss(plt, path: Path, model=None) -> Path:
    """True next-token table, model table, and the expected loss per context and overall."""
    model = MODEL_NEXT if model is None else model
    per, overall = expected_loss(model)
    floor_model = {c: {w: float(p) for w, p in TRUE_NEXT[c].items()} for c in CONTEXT}
    per_floor, overall_floor = expected_loss(floor_model)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a.axis("off")
    rows = []
    for c in CONTEXT:
        for w, p in TRUE_NEXT[c].items():
            q = float(model[c][w])
            rows.append([c, w, _frac(p), f"{q:.2f}", f"{-math.log(q):.4f}", f"{float(p) * -math.log(q):.4f}"])
    table = a.table(cellText=rows, colLabels=["context x", "next y", "true p(y | x)", "model q(y | x)",
                                              "loss −ln q", "p × loss"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.9)
    a.set_title("One row per (context, next token). The last column adds up,\nwithin a context, to that context's "
                "expected loss", fontsize=12)
    names = [f"given '{c}'\n(p = {_frac(CONTEXT[c])})" for c in CONTEXT] + ["overall\n(tower rule)"]
    values = [per[c] for c in CONTEXT] + [overall]
    floors = [per_floor[c] for c in CONTEXT] + [overall_floor]
    for k, (v, f) in enumerate(zip(values, floors)):
        b.bar(k - 0.2, v, 0.4, color=RED, hatch="//", edgecolor="black", alpha=0.7,
              label="this model q" if k == 0 else None)
        b.text(k - 0.2, v + 0.02, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
        b.bar(k + 0.2, f, 0.4, color="white", edgecolor="black", linewidth=1.5,
              label="the best possible, q = p" if k == 0 else None)
        b.text(k + 0.2, f + 0.02, f"{f:.4f}", ha="center", fontsize=10)
    b.set_xticks(range(len(names)))
    b.set_xticklabels(names, fontsize=11)
    b.set_ylim(0, max(values) + 0.35)
    b.set_ylabel("expected loss (nats per token)", fontsize=11)
    b.set_title("Expected next-token loss: per context, then weighted by p(x)", fontsize=12)
    b.legend(loc="upper right", fontsize=10)
    b.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _running_means(plt, path: Path, n: int = 20000, seed: int = 0) -> Path:
    """Running averages of N (finite mean 2) and of 2^N (infinite mean) for the law P(N = n) = 2^-n."""
    rng = random.Random(seed)
    draws = []
    for _ in range(n):
        k = 1
        while rng.random() < 0.5:
            k += 1
        draws.append(k)
    run_n, run_x, tn, tx = [], [], 0, 0
    for i, k in enumerate(draws, start=1):
        tn += k
        tx += 2 ** k
        run_n.append(tn / i)
        run_x.append(tx / i)
    idx = list(range(1, n + 1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
    a.plot(idx, run_n, color=BLUE, linewidth=1.5)
    a.axhline(2, color="black", linestyle="--", linewidth=1.5, label="E[N] = 2")
    a.set_xscale("log")
    a.set_ylim(1, 3)
    a.set_xlabel("number of draws so far (log scale)", fontsize=11)
    a.set_ylabel("running average of N", fontsize=11)
    a.set_title("E[N] = 2: one finite record", fontsize=12)
    a.legend(fontsize=10)
    a.grid(alpha=0.3)
    b.plot(idx, run_x, color=RED, linewidth=1.5)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("number of draws so far (log scale)", fontsize=11)
    b.set_ylabel("running average of X = 2^N (log scale)", fontsize=11)
    b.set_title("E[2^N] = +∞: the same finite record", fontsize=12)
    b.grid(alpha=0.3, which="both")
    fig.suptitle("The series calculations establish the means; a finite plot cannot establish convergence", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _balance_point(plt, outdir / "054_balance_point.png"),
        _square_then_average(plt, outdir / "054_square_then_average.png"),
        _linearity_vs_product(plt, outdir / "054_linearity_vs_product.png"),
        _conditional_mean_function(plt, outdir / "054_conditional_mean_function.png"),
        _tower_cells(plt, outdir / "054_tower_cells.png"),
        _minibatch_spread(plt, outdir / "054_minibatch_spread.png"),
        _next_token_loss(plt, outdir / "054_next_token_loss.png"),
        _running_means(plt, outdir / "054_running_means.png"),
    ]
