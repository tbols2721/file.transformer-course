"""f043.py -- figures for prereq lesson 043 (integrals as limits of sums).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _square(x):
    return x * x


def _partition_tags(plt, path: Path, points=(0.0, 1.0, 1.5, 3.0, 4.0), rule: str = "left") -> Path:
    """A changing flow rate, an uneven partition, one rectangle per piece with its tag marked."""
    import numpy as np

    def rate(t):
        return 2 + t

    points = list(points)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    t = np.linspace(points[0], points[-1], 200)
    ax.plot(t, rate(t), color="black", linewidth=2, label="rate f(t) = 2 + t  (litres per minute)")
    total = 0.0
    widths = [hi - lo for lo, hi in zip(points[:-1], points[1:])]
    mesh = max(widths)
    for i, (lo, hi) in enumerate(zip(points[:-1], points[1:]), start=1):
        tag = {"left": lo, "right": hi, "middle": (lo + hi) / 2}[rule]
        height = rate(tag)
        total += height * (hi - lo)
        ax.add_patch(plt.Rectangle((lo, 0), hi - lo, height, facecolor=BLUE, edgecolor="black", alpha=0.45,
                                   hatch="//"))
        ax.plot([tag], [height], marker="o", color=RED, markersize=9, zorder=4)
        ax.text((lo + hi) / 2, height / 2, f"{height:g} × {hi - lo:g}\n= {height * (hi - lo):g} L", ha="center",
                va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        is_mesh = abs((hi - lo) - mesh) < 1e-12
        ax.annotate("", xy=(lo, -0.75), xytext=(hi, -0.75), arrowprops=dict(arrowstyle="<->", color="black"))
        ax.text((lo + hi) / 2, -1.35, f"Δt{i} = {hi - lo:g}" + ("  (mesh)" if is_mesh else ""), ha="center",
                va="center", fontsize=10, fontweight="bold" if is_mesh else "normal")
    ax.plot([], [], marker="o", color=RED, linestyle="none", markersize=9, label=f"tag: the {rule} point of a piece")
    ax.set_xticks(points)
    ax.set_xticklabels([f"{p:g}" for p in points])
    ax.set_xlim(points[0] - 0.2, points[-1] + 0.2)
    ax.set_ylim(-1.9, rate(points[-1]) + 1.2)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("time t (minutes); the tick marks are the partition points", fontsize=11)
    ax.set_ylabel("flow rate (litres per minute)", fontsize=11)
    ax.set_title(f"Tagged sum with {rule} tags: {total:g} litres (each rectangle is rate × width)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _roc_trapezoids(plt, path: Path, labels=(1, 1, 0, 1, 0, 1, 0, 0)) -> Path:
    """The ROC curve of eight scored examples with the trapezoid under each segment."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    fpr, tpr = [Fraction(0)], [Fraction(0)]
    tp = fp = 0
    for label in labels:
        tp += label
        fp += 1 - label
        fpr.append(Fraction(fp, n_neg))
        tpr.append(Fraction(tp, n_pos))
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    area = Fraction(0)
    for i in range(1, len(fpr)):
        width = fpr[i] - fpr[i - 1]
        if width > 0:
            piece = (tpr[i - 1] + tpr[i]) / 2 * width
            area += piece
            ax.fill([fpr[i - 1], fpr[i], fpr[i], fpr[i - 1]], [0, 0, tpr[i], tpr[i - 1]], facecolor=BLUE,
                    edgecolor="black", alpha=0.4, hatch="//")
            ax.text(float(fpr[i - 1] + width / 2), float(tpr[i]) / 2, f"{tpr[i]} × {width}\n= {piece}", ha="center",
                    va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.plot(fpr, tpr, color="black", linewidth=2.2, marker="o", markersize=7, label="ROC curve (one point per threshold)")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1.5, label="a model that guesses (area 1/2)")
    ax.set_xlabel("false positive rate (share of the actual negatives marked positive)", fontsize=10.5)
    ax.set_ylabel("true positive rate (share of the actual positives found)", fontsize=10.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.08)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Area under the ROC curve by trapezoids: {area}", fontsize=12)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _lower_upper(plt, path: Path, counts=(4, 8, 16), f=_square, f_label: str = "f(x) = x²") -> Path:
    """Lower and upper sums of an increasing function on [0, 1]; the gap pieces are drawn on top."""
    import numpy as np

    fig, axes = plt.subplots(1, len(counts), figsize=(4.7 * len(counts), 5.0), sharey=True)
    if len(counts) == 1:
        axes = [axes]
    xs = np.linspace(0, 1, 300)
    for ax, n in zip(axes, counts):
        width = Fraction(1, n)
        lower = upper = Fraction(0)
        for k in range(n):
            left, right = k * width, (k + 1) * width
            low, high = Fraction(f(left)), Fraction(f(right))
            lower += low * width
            upper += high * width
            ax.add_patch(plt.Rectangle((float(left), 0), float(width), float(low), facecolor=BLUE, edgecolor="black",
                                       alpha=0.55, hatch="//", linewidth=0.8))
            ax.add_patch(plt.Rectangle((float(left), float(low)), float(width), float(high - low), facecolor=ORANGE,
                                       edgecolor="black", alpha=0.6, hatch="..", linewidth=0.8))
        ax.plot(xs, [f(x) for x in xs], color="black", linewidth=2)
        ax.set_title(f"n = {n}\nL = {lower},  U = {upper}\ngap U − L = {upper - lower}", fontsize=11)
        ax.set_xlabel("x", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_ylabel(f_label, fontsize=11)
    axes[0].add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=BLUE, edgecolor="black", alpha=0.55, hatch="//",
                                    label="lower sum L (striped)"))
    axes[0].add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=ORANGE, edgecolor="black", alpha=0.6, hatch="..",
                                    label="extra in the upper sum:\nthe gap U − L (dotted)"))
    axes[0].legend(loc="upper left", fontsize=9.5)
    fig.suptitle("The curve's integral is trapped between L and U; doubling the pieces halves the gap", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _gap_column(plt, path: Path, n: int = 8) -> Path:
    """The gap pieces of an increasing function slide sideways into one column of width 1/n."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    xs = np.linspace(0, 1, 300)
    ax.plot(xs, xs ** 2, color="black", linewidth=2)
    for k in range(n):
        left = k / n
        low, high = left ** 2, (left + 1 / n) ** 2
        ax.add_patch(plt.Rectangle((left, low), 1 / n, high - low, facecolor=ORANGE, edgecolor="black", alpha=0.65,
                                   hatch=".."))
        if high - low > 0.05:
            ax.text(left + 0.5 / n, (low + high) / 2, str(k + 1), ha="center", va="center", fontsize=9,
                    fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x) = x²", fontsize=11)
    ax.set_title(f"The {n} gap pieces, each of width 1/{n}", fontsize=11)
    ax2 = axes[1]
    for k in range(n):
        low, high = (k / n) ** 2, ((k + 1) / n) ** 2
        ax2.add_patch(plt.Rectangle((0, low), 1 / n, high - low, facecolor=ORANGE, edgecolor="black", alpha=0.65,
                                    hatch=".."))
        if high - low > 0.05:
            ax2.text(0.5 / n, (low + high) / 2, str(k + 1), ha="center", va="center", fontsize=9, fontweight="bold",
                     bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax2.set_xlim(-0.03, 0.3)
    ax2.set_ylim(0, 1.02)
    ax2.set_xticks([0, 1 / n])
    ax2.set_xticklabels(["0", f"1/{n}"])
    ax2.annotate("", xy=(0.19, 0), xytext=(0.19, 1), arrowprops=dict(arrowstyle="<->", color="black"))
    ax2.text(0.21, 0.5, "height\nf(1) − f(0)\n= 1", ha="left", va="center", fontsize=10)
    ax2.set_xlabel("slid to the left edge", fontsize=11)
    ax2.set_title(f"Stacked: one column\nwidth 1/{n} × height 1 = 1/{n}", fontsize=11)
    fig.suptitle("Why the gap of an increasing function is (f(b) − f(a)) × width: the pieces stack with no overlap",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _refinement(plt, path: Path, new_point: float = 0.75) -> Path:
    """Adding one partition point raises the lower sum and lowers the upper sum."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    xs = np.linspace(0, 1, 300)
    lo, hi = 0.5, 1.0
    c = new_point
    for ax, kind in zip(axes, ("lower", "upper")):
        ax.plot(xs, xs ** 2, color="black", linewidth=2)
        if kind == "lower":
            ax.add_patch(plt.Rectangle((lo, 0), hi - lo, lo ** 2, facecolor=BLUE, edgecolor="black", alpha=0.5,
                                       hatch="//", label="old lower rectangle on [1/2, 1]"))
            ax.add_patch(plt.Rectangle((c, lo ** 2), hi - c, c ** 2 - lo ** 2, facecolor=GREEN, edgecolor="black",
                                       alpha=0.7, hatch="xx", label="gained after the split"))
            gain = (c ** 2 - lo ** 2) * (hi - c)
            ax.set_title(f"Lower sum: the split adds {gain:g}", fontsize=11)
        else:
            ax.add_patch(plt.Rectangle((lo, 0), hi - lo, hi ** 2, facecolor=ORANGE, edgecolor="black", alpha=0.45,
                                       hatch="..", label="old upper rectangle on [1/2, 1]"))
            ax.add_patch(plt.Rectangle((lo, c ** 2), c - lo, hi ** 2 - c ** 2, facecolor=RED, edgecolor="black",
                                       alpha=0.7, hatch="xx", label="removed after the split"))
            loss = (hi ** 2 - c ** 2) * (c - lo)
            ax.set_title(f"Upper sum: the split removes {loss:g}", fontsize=11)
        ax.axvline(c, color="black", linestyle="--", linewidth=1.5)
        ax.set_xlim(0.4, 1.05)
        ax.set_ylim(0, 1.3)
        ax.set_xticks([0.5, c, 1.0])
        ax.set_xticklabels(["0.5", f"{c:g}\n(new point)", "1"])
        ax.set_xlabel("x", fontsize=11)
        ax.legend(loc="upper left", fontsize=9.5)
    axes[0].set_ylabel("f(x) = x²", fontsize=11)
    fig.suptitle("Refining a partition: the lower sum cannot fall and the upper sum cannot rise", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _oscillation_boxes(plt, path: Path, counts=(5, 20)) -> Path:
    """Illustrate oscillation with sampled extrema, not certified infimum/supremum bounds."""
    import numpy as np

    def f(x):
        return 0.5 + 0.35 * np.sin(7 * x) + 0.1 * x

    fig, axes = plt.subplots(1, len(counts), figsize=(5.4 * len(counts), 4.8), sharey=True)
    xs = np.linspace(0, 1, 2000)
    for ax, n in zip(axes, counts):
        gap = 0.0
        worst = 0.0
        for k in range(n):
            left, right = k / n, (k + 1) / n
            fine = np.linspace(left, right, 400)
            low, high = f(fine).min(), f(fine).max()
            gap += (high - low) / n
            worst = max(worst, high - low)
            ax.add_patch(plt.Rectangle((left, low), 1 / n, high - low, facecolor=ORANGE, edgecolor="black", alpha=0.6,
                                       hatch=".."))
        ax.plot(xs, f(xs), color="black", linewidth=2)
        ax.set_title(f"n = {n}: tallest sampled box {worst:.3f}; total area {gap:.3f}", fontsize=10.5)
        ax.set_xlabel("x", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("f(x)", fontsize=11)
    fig.suptitle("400 samples per piece: box heights approximate oscillation; total area approximates U − L",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rule_errors(counts):
    exact = Fraction(1, 3)
    out = {"left": [], "midpoint": [], "trapezoid": []}
    for n in counts:
        w = Fraction(1, n)
        left = sum((k * w) ** 2 * w for k in range(n))
        mid = sum(((k + Fraction(1, 2)) * w) ** 2 * w for k in range(n))
        trap = sum(((k * w) ** 2 + ((k + 1) * w) ** 2) / 2 * w for k in range(n))
        out["left"].append(float(abs(left - exact)))
        out["midpoint"].append(float(abs(mid - exact)))
        out["trapezoid"].append(float(abs(trap - exact)))
    return out


def _error_loglog(plt, path: Path, counts=(1, 2, 4, 8, 16, 32, 64, 128, 256)) -> Path:
    """Error of the left, midpoint and trapezoid rules for x*x on [0, 1] against the number of pieces."""
    errors = _rule_errors(counts)
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    styles = {"left": (BLUE, "o", "-", "left rule: error ≈ 1/(2n), slope −1"),
              "midpoint": (GREEN, "s", "--", "midpoint rule: error = 1/(12n²), slope −2"),
              "trapezoid": (RED, "^", ":", "trapezoid rule: error = 1/(6n²), slope −2")}
    for name, (colour, marker, line, label) in styles.items():
        ax.loglog(counts, errors[name], color=colour, marker=marker, linestyle=line, linewidth=2, markersize=8,
                  label=label)
    ax.set_xlabel("number of equal pieces n (logarithmic axis: each step to the right doubles n)", fontsize=10.5)
    ax.set_ylabel("|sum − 1/3| (logarithmic axis)", fontsize=10.5)
    ax.set_xticks(list(counts))
    ax.set_xticklabels([str(c) for c in counts])
    ax.minorticks_off()
    ax.grid(True, which="major", alpha=0.35)
    ax.set_title("Error against the number of pieces for ∫₀¹ x² dx: straight lines on log–log axes", fontsize=12)
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _signed_area(plt, path: Path) -> Path:
    """x and |x| on [-1, 1]: the signed integral cancels, the unsigned one does not."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    xs = np.linspace(-1, 1, 200)
    neg, pos = xs[xs <= 0], xs[xs >= 0]
    ax = axes[0]
    ax.plot(xs, xs, color="black", linewidth=2)
    ax.fill_between(neg, neg, 0, facecolor=RED, alpha=0.5, hatch="\\\\", edgecolor="black")
    ax.fill_between(pos, pos, 0, facecolor=BLUE, alpha=0.5, hatch="//", edgecolor="black")
    ax.text(-0.67, -0.27, "counts −1/2", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax.text(0.67, 0.22, "counts +1/2", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_title("f(x) = x:  ∫ = −1/2 + 1/2 = 0  (net displacement)", fontsize=11)
    ax2 = axes[1]
    ax2.plot(xs, np.abs(xs), color="black", linewidth=2)
    ax2.fill_between(neg, np.abs(neg), 0, facecolor=BLUE, alpha=0.5, hatch="//", edgecolor="black")
    ax2.fill_between(pos, pos, 0, facecolor=BLUE, alpha=0.5, hatch="//", edgecolor="black")
    ax2.text(-0.67, 0.22, "counts +1/2", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax2.text(0.67, 0.22, "counts +1/2", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax2.set_title("f(x) = |x|:  ∫ = 1/2 + 1/2 = 1  (distance travelled)", fontsize=11)
    for a in axes:
        a.axhline(0, color="black", linewidth=1)
        a.set_xlabel("x (for a velocity: time)", fontsize=11)
        a.set_xlim(-1, 1)
        a.set_ylim(-1.1, 1.1)
    axes[0].set_ylabel("height of the function", fontsize=11)
    fig.suptitle("An integral is signed: area below the axis is subtracted", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _density_mean(plt, path: Path) -> Path:
    """q(x) = x has integral 1/2; dividing by 1/2 gives the density p(x) = 2x; its mean is 2/3."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    xs = np.linspace(0, 1, 100)
    ax = axes[0]
    ax.plot(xs, xs, color="black", linewidth=2)
    ax.fill_between(xs, xs, 0, facecolor=ORANGE, alpha=0.5, hatch="..", edgecolor="black")
    ax.text(0.66, 0.2, "area Z = 1/2", ha="center", fontsize=12, bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_title("Unnormalised weight q(x) = x", fontsize=11)
    ax.set_ylim(0, 2.1)
    ax.set_ylabel("height", fontsize=11)
    ax2 = axes[1]
    ax2.plot(xs, 2 * xs, color="black", linewidth=2)
    ax2.fill_between(xs, 2 * xs, 0, facecolor=BLUE, alpha=0.5, hatch="//", edgecolor="black")
    ax2.text(0.6, 0.35, "area 1", ha="center", fontsize=12, bbox=dict(facecolor="white", edgecolor="none"))
    ax2.axvline(2 / 3, color=RED, linestyle="--", linewidth=2)
    ax2.text(2 / 3 - 0.02, 1.85, "mean E[X] = 2/3", ha="right", fontsize=11, color=RED)
    ax2.set_title("Density p(x) = q(x)/Z = 2x", fontsize=11)
    ax2.set_ylim(0, 2.1)
    for a in axes:
        a.set_xlabel("x", fontsize=11)
        a.set_xlim(0, 1)
    fig.suptitle("A normalising constant is an integral; so is an expectation", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _step_jump(plt, path: Path, delta: float = 0.1) -> Path:
    """The step function with a narrow partition piece around its jump."""
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.add_patch(plt.Rectangle((0.5 - delta, 0), 2 * delta, 1, facecolor=ORANGE, edgecolor="black", alpha=0.6,
                               hatch="..", label=f"the only piece where sup − inf = 1 (width 2δ = {2 * delta:g})"))
    ax.add_patch(plt.Rectangle((0.5 + delta, 0), 0.5 - delta, 1, facecolor=BLUE, edgecolor="black", alpha=0.45,
                               hatch="//", label="pieces where sup = inf: lower and upper rectangles agree"))
    ax.plot([0, 0.5], [0, 0], color="black", linewidth=3)
    ax.plot([0.5, 1], [1, 1], color="black", linewidth=3)
    ax.plot([0.5], [0], marker="o", markerfacecolor="white", markeredgecolor="black", markersize=10, zorder=5)
    ax.plot([0.5], [1], marker="o", color="black", markersize=10, zorder=5)
    for x in (0.5 - delta, 0.5 + delta):
        ax.axvline(x, color="black", linestyle="--", linewidth=1)
    ax.set_xticks([0, 0.5 - delta, 0.5, 0.5 + delta, 1])
    ax.set_xticklabels(["0", "1/2 − δ", "1/2", "1/2 + δ", "1"], fontsize=9.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.25, 1.75)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax.set_title("A jump costs at most (height 1) × (width 2δ) in U − L, and δ can be as small as you like",
                 fontsize=11.5)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _narrow_spike(plt, path: Path, n: int = 100, centre: float = 0.3003, half_width: float = 0.001) -> Path:
    """A spike narrower than the mesh falls between the sample points."""
    import numpy as np

    def spike(x):
        return np.maximum(0.0, 1.0 - np.abs(x - centre) / half_width)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    samples = (np.arange(n) + 0.5) / n
    xs = np.linspace(0, 1, 200001)
    ax = axes[0]
    ax.plot(xs, spike(xs), color="black", linewidth=1.5, label="the function (a spike of height 1)")
    ax.plot(samples, spike(samples), linestyle="none", marker="x", color=RED, markersize=5,
            label=f"the {n} midpoint samples: all are 0")
    ax.set_xlim(0, 1)
    ax.set_title("Whole interval [0, 1]", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax.legend(loc="upper right", fontsize=9.5)
    ax2 = axes[1]
    lo, hi = centre - 8 * half_width, centre + 8 * half_width
    zoom = np.linspace(lo, hi, 2001)
    ax2.plot(zoom, spike(zoom), color="black", linewidth=2)
    ax2.fill_between(zoom, spike(zoom), 0, facecolor=ORANGE, alpha=0.6, hatch="..", edgecolor="black")
    near = samples[(samples > lo) & (samples < hi)]
    ax2.plot(near, spike(near), linestyle="none", marker="x", color=RED, markersize=12, markeredgewidth=3)
    for s in near:
        ax2.text(s, 0.08, f"sample at\n{s:.3f}", ha="center", fontsize=10, color=RED)
    ax2.text(centre, 1.04, f"area {half_width:g} missed", ha="center", fontsize=10.5)
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(-0.05, 1.2)
    ax2.set_title(f"Zoom: the spike is {2 * half_width:g} wide, the mesh is {1 / n:g}", fontsize=11)
    for a in axes:
        a.set_xlabel("x", fontsize=11)
    fig.suptitle("A coarse grid can miss a narrow feature completely: the midpoint sum here is 0", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _monte_carlo(plt, path: Path, seed: int = 0, repeats: int = 400) -> Path:
    """Monte Carlo estimate of the integral of x*x on [0, 1]: one run, and the RMS error against N.

    The left panel uses Python's random module with random.seed(seed), the run of snippet 043-15.
    The right panel uses numpy's default_rng(seed), the experiments of snippet 043-16.
    """
    import random
    import numpy as np

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    ax = axes[0]
    random.seed(seed)
    u = np.array([random.random() for _ in range(100000)])
    running = np.cumsum(u ** 2) / np.arange(1, u.size + 1)
    ax.semilogx(np.arange(1, u.size + 1), running, color=BLUE, linewidth=1.5, label="running mean of x² at random x")
    ax.axhline(1 / 3, color="black", linestyle="--", linewidth=1.5, label="exact value 1/3")
    ax.set_ylim(0.25, 0.75)
    ax.set_xlabel("number of random samples N (logarithmic axis)", fontsize=10.5)
    ax.set_ylabel("estimate of the integral", fontsize=10.5)
    ax.set_title(f"One run (random.seed({seed})): the estimate wanders, then settles", fontsize=11)
    ax.legend(fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax2 = axes[1]
    sizes = [10, 100, 1000, 10000]
    rms = []
    for size in sizes:
        samples = rng.random((repeats, size))
        estimates = (samples ** 2).mean(axis=1)
        rms.append(float(np.sqrt(np.mean((estimates - 1 / 3) ** 2))))
    ax2.loglog(sizes, rms, color=BLUE, marker="o", markersize=9, linewidth=2,
               label=f"Monte Carlo: RMS error over {repeats} runs")
    ref = [rms[0] * (sizes[0] / s) ** 0.5 for s in sizes]
    ax2.loglog(sizes, ref, color="black", linestyle="--", linewidth=1.5, label="reference line: constant / √N (slope −1/2)")
    mid = [1 / (12 * s * s) for s in sizes]
    ax2.loglog(sizes, mid, color=GREEN, marker="s", markersize=8, linestyle=":", linewidth=2,
               label="midpoint rule with N pieces: 1/(12N²) (slope −2)")
    ax2.set_xlabel("number of samples or pieces N (logarithmic axis)", fontsize=10.5)
    ax2.set_ylabel("error (logarithmic axis)", fontsize=10.5)
    ax2.set_title("Error against N: Monte Carlo falls like 1/√N", fontsize=11)
    ax2.grid(True, which="major", alpha=0.35)
    ax2.legend(fontsize=9, loc="lower left")
    fig.suptitle("Estimating ∫₀¹ x² dx by averaging the function at random points", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = (
    ("043_partition_tags.png", _partition_tags),
    ("043_roc_trapezoids.png", _roc_trapezoids),
    ("043_lower_upper_4_8_16.png", _lower_upper),
    ("043_gap_column.png", _gap_column),
    ("043_refinement.png", _refinement),
    ("043_oscillation_boxes.png", _oscillation_boxes),
    ("043_error_loglog.png", _error_loglog),
    ("043_signed_area.png", _signed_area),
    ("043_density_mean.png", _density_mean),
    ("043_step_jump.png", _step_jump),
    ("043_narrow_spike.png", _narrow_spike),
    ("043_monte_carlo.png", _monte_carlo),
)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 043 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in FIGURES]


if __name__ == "__main__":
    import sys

    for made in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(made)
