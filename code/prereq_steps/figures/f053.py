"""f053.py -- figures for prereq lesson 053 (random variables, joint and marginal laws).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set. Every cell of a
table carries its number as text, and every colour difference is repeated by a hatch pattern, a marker
shape or a label, so no information is carried by colour alone.

A joint table is passed as a dict {(x, y): Fraction}. The default is the lesson's six-cell table.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
SKY = "#56B4E9"
GREY = "#777777"

F = Fraction
JOINT = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}


def _marginals(joint):
    xs = sorted({x for x, _ in joint})
    ys = sorted({y for _, y in joint})
    px = {x: sum(joint.get((x, y), F(0)) for y in ys) for x in xs}
    py = {y: sum(joint.get((x, y), F(0)) for x in xs) for y in ys}
    return xs, ys, px, py


def _frac(q) -> str:
    q = F(q)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _twelfths(q) -> str:
    """Write a mass over the common denominator of the table when that keeps it readable."""
    q = F(q)
    if 12 % q.denominator == 0:
        return f"{q.numerator * (12 // q.denominator)}/12"
    return _frac(q)


def _outcome_map(plt, path: Path, weights=None) -> Path:
    """Two coins: four outcomes on the left, the head count X sends each to a number on the right."""
    outcomes = ["HH", "HT", "TH", "TT"]
    if weights is None:
        weights = [F(1, 4)] * 4
    value = {o: o.count("H") for o in outcomes}
    ypos = {"HH": 3.0, "HT": 2.0, "TH": 1.0, "TT": 0.0}
    vpos = {2: 3.0, 1: 1.5, 0: 0.0}
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for o, w in zip(outcomes, weights):
        in_event = value[o] == 1
        ax.add_patch(plt.Circle((1.0, ypos[o]), 0.36, facecolor=ORANGE if in_event else "white",
                                edgecolor="black", hatch="//" if in_event else None, linewidth=1.5))
        ax.text(1.0, ypos[o], o, ha="center", va="center", fontsize=13, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(0.15, ypos[o], f"p = {_frac(w)}", ha="center", va="center", fontsize=11)
        ax.annotate("", xy=(5.55, vpos[value[o]]), xytext=(1.45, ypos[o]),
                    arrowprops=dict(arrowstyle="->", color=RED if in_event else GREY,
                                    linewidth=2.0 if in_event else 1.3,
                                    linestyle="-" if in_event else "--"))
    pmf = {v: sum(w for o, w in zip(outcomes, weights) if value[o] == v) for v in (0, 1, 2)}
    for v, y in vpos.items():
        ax.add_patch(plt.Rectangle((5.6, y - 0.3), 0.8, 0.6, facecolor=ORANGE if v == 1 else "white",
                                   edgecolor="black", hatch="//" if v == 1 else None, linewidth=1.5))
        ax.text(6.0, y, str(v), ha="center", va="center", fontsize=14, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(6.6, y, f"P(X = {v}) = {_frac(pmf[v])}", ha="left", va="center", fontsize=12)
    ax.text(1.0, 3.75, "outcomes ω in Ω", ha="center", fontsize=12)
    ax.text(6.0, 3.75, "values X(ω)", ha="center", fontsize=12)
    ax.text(3.5, 3.45, "the function X", ha="center", fontsize=12, style="italic")
    ax.text(3.5, -0.75, "hatched: the event {X = 1} = {HT, TH} (a set of outcomes) and the value 1 it maps to",
            ha="center", fontsize=11)
    ax.set_xlim(-0.5, 9.3)
    ax.set_ylim(-1.0, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A random variable is a function: X = number of heads sends each outcome to one number",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pmf_cdf(plt, path: Path, pmf=None) -> Path:
    """Left: masses as stems. Right: the CDF as a step function with closed and open endpoints."""
    if pmf is None:
        pmf = {0: F(1, 4), 1: F(1, 2), 2: F(1, 4)}
    xs = sorted(pmf)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for x in xs:
        a.vlines(x, 0, float(pmf[x]), color=BLUE, linewidth=4)
        a.plot([x], [float(pmf[x])], marker="o", color=BLUE, markersize=10)
        a.text(x, float(pmf[x]) + 0.04, _frac(pmf[x]), ha="center", fontsize=12)
    a.set_xlim(xs[0] - 1, xs[-1] + 1)
    a.set_ylim(0, 1.1)
    a.set_xticks(range(xs[0] - 1, xs[-1] + 2))
    a.set_xlabel("value x", fontsize=11)
    a.set_ylabel("mass p_X(x) = P(X = x)", fontsize=11)
    a.set_title("PMF: one mass at each value", fontsize=12)
    a.grid(axis="y", alpha=0.3)
    level = F(0)
    left = xs[0] - 1
    for x in xs:
        b.hlines(float(level), left, x, color=RED, linewidth=3)
        b.plot([x], [float(level)], marker="o", markerfacecolor="white", markeredgecolor=RED, markersize=10,
               markeredgewidth=2, zorder=3)
        new = level + pmf[x]
        b.vlines(x, float(level), float(new), color=GREY, linestyle=":", linewidth=1.5)
        b.annotate(f"jump {_frac(pmf[x])}", xy=(x, float(level + new) / 2), xytext=(x - 0.12, float(level + new) / 2),
                   ha="right", va="center", fontsize=10)
        b.plot([x], [float(new)], marker="o", color=RED, markersize=10, zorder=3)
        b.text(x + 0.08, float(new) + 0.035, _frac(new), fontsize=11, ha="left")
        level, left = new, x
    b.hlines(float(level), left, xs[-1] + 1, color=RED, linewidth=3)
    b.text(xs[0] - 0.95, 0.035, "0", fontsize=11)
    b.set_xlim(xs[0] - 1, xs[-1] + 1)
    b.set_ylim(-0.05, 1.15)
    b.set_xticks(range(xs[0] - 1, xs[-1] + 2))
    b.set_xlabel("threshold t", fontsize=11)
    b.set_ylabel("F_X(t) = P(X ≤ t)", fontsize=11)
    b.set_title("CDF: filled dot = value taken, open dot = not taken", fontsize=12)
    b.grid(axis="y", alpha=0.3)
    fig.suptitle("The same law two ways: each mass on the left is the height of one jump on the right", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _draw_table(ax, joint, title, highlight_row=None, highlight_col=None, show_margins=True, cmap="Blues",
                vmax=None, labels=None):
    """Heatmap of a joint table with every cell labelled; the marginals sit in an extra row and column."""
    xs, ys, px, py = _marginals(joint)
    grid = [[float(joint.get((x, y), F(0))) for y in ys] for x in xs]
    if vmax is None:
        vmax = max(max(r) for r in grid) * 1.6 or 1.0
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            text = labels[(x, y)] if labels else _twelfths(joint.get((x, y), F(0)))
            ax.text(j, i, text, ha="center", va="center", fontsize=13, fontweight="bold")
    nx, ny = len(xs), len(ys)
    if show_margins:
        for i, x in enumerate(xs):
            ax.add_patch(plt_rect((ny - 0.5 + 0.15, i - 0.5), 1.0, 1.0, ORANGE, "//"))
            ax.text(ny + 0.15, i, _frac(px[x]), ha="center", va="center", fontsize=12, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        for j, y in enumerate(ys):
            ax.add_patch(plt_rect((j - 0.5, nx - 0.5 + 0.15), 1.0, 1.0, GREEN, ".."))
            ax.text(j, nx + 0.15, _frac(py[y]), ha="center", va="center", fontsize=12, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(ny + 0.15, nx + 0.15, "1", ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(ny + 0.15, -0.66, "p_X(x)", ha="center", va="center", fontsize=11)
        ax.text(-0.62, nx + 0.15, "p_Y(y)", ha="right", va="center", fontsize=11)
        ax.set_xlim(-0.5, ny + 0.7)
        ax.set_ylim(nx + 0.7, -0.5)
    if highlight_col is not None:
        j = ys.index(highlight_col)
        ax.add_patch(plt_outline((j - 0.5, -0.5), 1.0, nx, RED))
    if highlight_row is not None:
        i = xs.index(highlight_row)
        ax.add_patch(plt_outline((-0.5, i - 0.5), ny, 1.0, RED))
    ax.set_xticks(range(ny))
    ax.set_xticklabels([f"Y = {y}" for y in ys], fontsize=11)
    ax.set_yticks(range(nx))
    ax.set_yticklabels([f"X = {x}" for x in xs], fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=12, pad=22)


def plt_rect(xy, w, h, colour, hatch):
    from matplotlib.patches import Rectangle
    return Rectangle(xy, w, h, facecolor=colour, edgecolor="black", hatch=hatch, alpha=0.45, linewidth=1)


def plt_outline(xy, w, h, colour):
    from matplotlib.patches import Rectangle
    return Rectangle(xy, w, h, facecolor="none", edgecolor=colour, linewidth=4, zorder=5)


def _joint_heatmap(plt, path: Path, joint=None) -> Path:
    """The joint table as a heatmap, marginals in the margins."""
    joint = JOINT if joint is None else joint
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    _draw_table(ax, joint, "Joint table: each cell is P(X = x, Y = y); darker = more mass.\n"
                           "Row sums give p_X (hatched), column sums give p_Y (dotted)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _conditional_slices(plt, path: Path, joint=None, given_y=1, given_x=1) -> Path:
    """Pick one column (then one row) of the joint table and renormalise it."""
    joint = JOINT if joint is None else joint
    xs, ys, px, py = _marginals(joint)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    _draw_table(axes[0][0], joint, f"Step 1: pick the column Y = {given_y}", highlight_col=given_y)
    col = [joint.get((x, given_y), F(0)) for x in xs]
    cond = [m / py[given_y] for m in col]
    _bars(axes[0][1], [f"X = {x}" for x in xs], col, BLUE, "//",
          f"Step 2: the picked masses\nthey add to {_frac(py[given_y])}, not 1", "joint mass", twelfths=True)
    _bars(axes[0][2], [f"X = {x}" for x in xs], cond, RED, "xx",
          f"Step 3: divide each by {_frac(py[given_y])}\np(x | Y = {given_y}) adds to 1", "conditional mass")
    _draw_table(axes[1][0], joint, f"Step 1: pick the row X = {given_x}", highlight_row=given_x)
    row = [joint.get((given_x, y), F(0)) for y in ys]
    cond_r = [m / px[given_x] for m in row]
    _bars(axes[1][1], [f"Y = {y}" for y in ys], row, BLUE, "//",
          f"Step 2: the picked masses\nthey add to {_frac(px[given_x])}, not 1", "joint mass", twelfths=True)
    _bars(axes[1][2], [f"Y = {y}" for y in ys], cond_r, RED, "xx",
          f"Step 3: divide each by {_frac(px[given_x])}\np(y | X = {given_x}) adds to 1", "conditional mass")
    fig.suptitle("Conditioning = pick the row or column, then renormalise. The shape of the bars is kept; "
                 "only the scale changes", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bars(ax, names, masses, colour, hatch, title, ylabel, twelfths=False):
    ax.bar(range(len(names)), [float(m) for m in masses], color=colour, hatch=hatch, edgecolor="black", alpha=0.75,
           width=0.6)
    for k, m in enumerate(masses):
        ax.text(k, float(m) + 0.02, _twelfths(m) if twelfths else _frac(m), ha="center", fontsize=12,
                fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)


def _independence_compare(plt, path: Path, joint=None) -> Path:
    """The joint table beside the table of products of its marginals, and the cell-by-cell difference."""
    joint = JOINT if joint is None else joint
    xs, ys, px, py = _marginals(joint)
    product = {(x, y): px[x] * py[y] for x in xs for y in ys}
    diff = {k: joint.get(k, F(0)) - product[k] for k in product}
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    vmax = max(float(v) for v in list(joint.values()) + list(product.values())) * 1.6
    lab24 = lambda q: f"{F(q) * 24}/24" if (F(q) * 24).denominator == 1 else _frac(q)
    _draw_table(axes[0], joint, "The joint table p(x, y)", show_margins=False, vmax=vmax,
                labels={k: lab24(joint.get(k, F(0))) for k in product})
    _draw_table(axes[1], product, "Product of marginals p_X(x) × p_Y(y)", show_margins=False, vmax=vmax,
                labels={k: lab24(v) for k, v in product.items()})
    grid = [[float(diff[(x, y)]) for y in ys] for x in xs]
    lim = max(max(abs(v) for r in grid for v in r), 1e-9) * 1.6
    axes[2].imshow(grid, cmap="PuOr", vmin=-lim, vmax=lim, aspect="equal")
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            d = diff[(x, y)]
            sign = "+" if d > 0 else ("−" if d < 0 else "")
            axes[2].text(j, i, f"{sign}{lab24(abs(d))}" if d != 0 else "0", ha="center", va="center", fontsize=13,
                         fontweight="bold")
    axes[2].set_xticks(range(len(ys)))
    axes[2].set_xticklabels([f"Y = {y}" for y in ys], fontsize=11)
    axes[2].set_yticks(range(len(xs)))
    axes[2].set_yticklabels([f"X = {x}" for x in xs], fontsize=11)
    axes[2].xaxis.tick_top()
    axes[2].tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        axes[2].spines[side].set_visible(False)
    independent = all(d == 0 for d in diff.values())
    axes[2].set_title("Joint minus product (signs written in each cell)", fontsize=12, pad=14)
    fig.suptitle("Independent means the left table equals the middle table in every cell. Here: "
                 + ("every difference is 0, independent" if independent else "differences are not 0, dependent"),
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sum_diagonals(plt, path: Path, joint=None) -> Path:
    """Cells with the same x + y lie on one diagonal; the law of the sum adds each diagonal."""
    joint = JOINT if joint is None else joint
    xs, ys, px, py = _marginals(joint)
    sums = sorted({x + y for x in xs for y in ys})
    colours = [SKY, ORANGE, GREEN, RED, BLUE, GREY]
    hatches = ["//", "..", "xx", "\\\\", "++", "oo"]
    style = {s: (colours[k % 6], hatches[k % 6]) for k, s in enumerate(sums)}
    true = {s: sum(joint.get((x, y), F(0)) for x in xs for y in ys if x + y == s) for s in sums}
    conv = {s: sum(px[x] * py[y] for x in xs for y in ys if x + y == s) for s in sums}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    from matplotlib.patches import Rectangle
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            c, h = style[x + y]
            a.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=c, hatch=h, edgecolor="black", alpha=0.55))
            a.text(j, i - 0.14, _twelfths(joint.get((x, y), F(0))), ha="center", va="center", fontsize=14,
                   fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            a.text(j, i + 0.26, f"x + y = {x + y}", ha="center", va="center", fontsize=10,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    a.set_xlim(-0.5, len(ys) - 0.5)
    a.set_ylim(len(xs) - 0.5, -0.5)
    a.set_xticks(range(len(ys)))
    a.set_xticklabels([f"Y = {y}" for y in ys], fontsize=11)
    a.set_yticks(range(len(xs)))
    a.set_yticklabels([f"X = {x}" for x in xs], fontsize=11)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    a.set_aspect("equal")
    a.set_title("Cells with the same sum share a pattern\n(they lie on one diagonal)", fontsize=12, pad=12)
    width = 0.38
    for k, s in enumerate(sums):
        c, h = style[s]
        b.bar(k - width / 2, float(true[s]), width, color=c, hatch=h, edgecolor="black", alpha=0.75)
        b.text(k - width / 2, float(true[s]) + 0.012, _frac(true[s]), ha="center", fontsize=11, fontweight="bold")
        b.bar(k + width / 2, float(conv[s]), width, color="white", edgecolor="black", linewidth=1.5)
        b.text(k + width / 2, float(conv[s]) + 0.012, _frac(conv[s]), ha="center", fontsize=11)
    b.set_xticks(range(len(sums)))
    b.set_xticklabels([f"s = {s}" for s in sums], fontsize=11)
    b.set_ylim(0, max(float(v) for v in list(true.values()) + list(conv.values())) + 0.12)
    b.set_ylabel("P(X + Y = s)", fontsize=11)
    b.set_xlabel("value s of the sum", fontsize=11)
    b.set_title("Patterned bars: the true law of X + Y (add each diagonal).\n"
                "White bars: convolution of the marginals (assumes independence)", fontsize=12)
    b.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.subplots_adjust(top=0.80)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bigram_table(plt, path: Path, text: str = "the cat sat on the mat the cat ate the rat") -> Path:
    """Counts of (previous word, next word) pairs in a tiny corpus, with the marginal counts in the margins."""
    words = text.split()
    pairs = list(zip(words[:-1], words[1:]))
    vocab = sorted(set(words), key=lambda w: (-words.count(w), words.index(w)))
    n = len(vocab)
    counts = [[sum(1 for p in pairs if p == (a, b)) for b in vocab] for a in vocab]
    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(max(r) for r in counts) * 1.6, aspect="equal")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(counts[i][j]) if counts[i][j] else "·", ha="center", va="center",
                    fontsize=13, fontweight="bold" if counts[i][j] else "normal",
                    color="black" if counts[i][j] else GREY)
        ax.add_patch(plt_rect((n - 0.5 + 0.15, i - 0.5), 1.0, 1.0, ORANGE, "//"))
        ax.text(n + 0.15, i, str(sum(counts[i])), ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for j in range(n):
        ax.add_patch(plt_rect((j - 0.5, n - 0.5 + 0.15), 1.0, 1.0, GREEN, ".."))
        ax.text(j, n + 0.15, str(sum(counts[i][j] for i in range(n))), ha="center", va="center", fontsize=12,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(n + 0.15, n + 0.15, str(len(pairs)), ha="center", va="center", fontsize=12, fontweight="bold")
    ax.add_patch(plt_outline((-0.5, -0.5), n, 1.0, RED))
    ax.text(n + 0.15, -0.72, "row sums:\nprevious word", ha="center", va="bottom", fontsize=10)
    ax.text(-0.62, n + 0.15, "column sums:\nnext word", ha="right", va="center", fontsize=10)
    ax.set_xticks(range(n))
    ax.set_xticklabels(vocab, fontsize=12)
    ax.set_yticks(range(n))
    ax.set_yticklabels(vocab, fontsize=12)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("next word (Y)", fontsize=12)
    ax.set_ylabel("previous word (X)", fontsize=12)
    ax.tick_params(length=0)
    ax.set_xlim(-0.5, n + 0.7)
    ax.set_ylim(n + 0.7, -0.5)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Pair counts in \"{text}\" ({len(pairs)} pairs).\n"
                 f"Outlined row \"{vocab[0]}\" divided by its sum {sum(counts[0])} is the next-word law given "
                 f"\"{vocab[0]}\"", fontsize=12, pad=10)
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
        _outcome_map(plt, outdir / "053_outcome_map.png"),
        _pmf_cdf(plt, outdir / "053_pmf_cdf.png"),
        _joint_heatmap(plt, outdir / "053_joint_heatmap.png"),
        _conditional_slices(plt, outdir / "053_conditional_slices.png"),
        _independence_compare(plt, outdir / "053_independence_compare.png"),
        _sum_diagonals(plt, outdir / "053_sum_diagonals.png"),
        _bigram_table(plt, outdir / "053_bigram_table.png"),
    ]
