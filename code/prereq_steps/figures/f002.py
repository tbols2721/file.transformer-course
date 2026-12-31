"""f002.py -- figures for prereq lesson 002 (numbers and place value).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Each fig_* function
returns one Matplotlib figure and takes the numbers of the picture as arguments, so the companion
notebook can draw the same picture with other numbers. Importing this file does nothing.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#555555"
LIGHT = {"h": "#BBD9EE", "t": "#FBE3B0", "o": "#BFE6D8"}
EDGE = {"h": BLUE, "t": "#9A6A00", "o": GREEN}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _blocks(ax, hundreds, tens, ones, x0=0.0, y0=0.0, crossed=(0, 0, 0)):
    """Draw base-ten blocks: 10x10 squares (hundreds), 1x10 rods (tens), 1x1 squares (ones).

    Returns the x coordinate just right of the drawing. `crossed` = how many of the last hundreds,
    tens and ones to cross out (used for subtraction).
    """
    from matplotlib.patches import Rectangle
    x = x0
    for i in range(hundreds):
        ax.add_patch(Rectangle((x, y0), 10, 10, facecolor=LIGHT["h"], edgecolor=EDGE["h"], lw=1.5))
        for k in range(1, 10):
            ax.plot([x + k, x + k], [y0, y0 + 10], color=EDGE["h"], lw=0.4)
            ax.plot([x, x + 10], [y0 + k, y0 + k], color=EDGE["h"], lw=0.4)
        if i >= hundreds - crossed[0]:
            ax.plot([x, x + 10], [y0, y0 + 10], color="black", lw=2.5)
            ax.plot([x, x + 10], [y0 + 10, y0], color="black", lw=2.5)
        x += 11.5
    if hundreds:
        x += 1.5
    for i in range(tens):
        ax.add_patch(Rectangle((x, y0), 1, 10, facecolor=LIGHT["t"], edgecolor=EDGE["t"], lw=1.5))
        for k in range(1, 10):
            ax.plot([x, x + 1], [y0 + k, y0 + k], color=EDGE["t"], lw=0.4)
        if i >= tens - crossed[1]:
            ax.plot([x - 0.3, x + 1.3], [y0, y0 + 10], color="black", lw=2.5)
            ax.plot([x - 0.3, x + 1.3], [y0 + 10, y0], color="black", lw=2.5)
        x += 2.0
    if tens:
        x += 1.5
    for i in range(ones):
        col, row = divmod(i, 5)
        px, py = x + col * 1.7, y0 + row * 1.7
        ax.add_patch(Rectangle((px, py), 1, 1, facecolor=LIGHT["o"], edgecolor=EDGE["o"], lw=1.5))
        if i >= ones - crossed[2]:
            ax.plot([px - 0.15, px + 1.15], [py - 0.15, py + 1.15], color="black", lw=2.2)
            ax.plot([px - 0.15, px + 1.15], [py + 1.15, py - 0.15], color="black", lw=2.2)
    if ones:
        x += ((ones - 1) // 5 + 1) * 1.7
    return x


def _clean(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)


def fig_place_value(number=347):
    """A three-digit number as hundreds squares, tens rods and ones squares."""
    plt = _plt()
    hundreds, rest = divmod(number, 100)
    tens, ones = divmod(rest, 10)
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    right = _blocks(ax, hundreds, tens, ones)
    ax.set_xlim(-1, max(right, 30) + 1)
    ax.set_ylim(-5.5, 11.5)
    _clean(ax)
    x_tens = hundreds * 11.5 + (1.5 if hundreds else 0)
    x_ones = x_tens + tens * 2.0 + (1.5 if tens else 0)
    ax.text(0, -1.2, f"{hundreds} hundreds (big squares of 100)\n{hundreds} x 100 = {hundreds * 100}",
            va="top", fontsize=11.5, color=EDGE["h"])
    ax.text(x_tens, -1.2, f"{tens} tens (rods of 10 squares)\n{tens} x 10 = {tens * 10}",
            va="top", fontsize=11.5, color=EDGE["t"])
    ax.text(x_ones, -4.6, f"{ones} ones (small squares)\n{ones} x 1 = {ones}",
            va="top", fontsize=11.5, color="#006B4F")
    ax.set_xlim(-1, max(right, 30) + 9)
    ax.set_ylim(-8.5, 11.5)
    ax.set_title(f"{number} = {hundreds} x 100 + {tens} x 10 + {ones} x 1: the position of a digit says which block it counts",
                 fontsize=12.5)
    fig.tight_layout()
    return fig


def fig_compare(a=347, b=352):
    """Two whole numbers on a number line: equal values share a position."""
    plt = _plt()
    lo, hi = max(0, min(a, b) - 3), max(a, b) + 3
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.plot([lo - 0.5, hi + 0.5], [0, 0], color="black", lw=1.5)
    for k in range(lo, hi + 1):
        ax.plot([k, k], [-0.08, 0.08], color="black", lw=1.2)
        if (hi - lo) <= 16 or k % 5 == 0 or k in (a, b):
            ax.text(k, -0.2, str(k), ha="center", va="top", fontsize=10.5)
    if a == b:
        ax.plot([a], [0], "o", ms=20, color=BLUE, markerfacecolor="none", markeredgewidth=2)
        ax.plot([b], [0], "s", ms=10, color=ORANGE)
        label_a, label_b = max(a - 1, lo - 0.5), b + 1
    else:
        ax.plot([a], [0], "o", ms=14, color=BLUE)
        ax.plot([b], [0], "s", ms=14, color=ORANGE)
        label_a, label_b = a, b
    ax.annotate(f"{a} (circle)", xy=(a, 0.1), xytext=(label_a, 0.75), ha="center", fontsize=12, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE))
    ax.annotate(f"{b} (square)", xy=(b, 0.1), xytext=(label_b, 0.75), ha="center", fontsize=12, color="#9A6A00",
                arrowprops=dict(arrowstyle="-", color="#9A6A00"))
    small, large = min(a, b), max(a, b)
    if small != large:
        ax.annotate("", xy=(large, -0.72), xytext=(small, -0.72), arrowprops=dict(arrowstyle="<->", lw=1.6, color=GREY))
        ax.text((small + large) / 2, -0.82, f"{large - small} steps apart", ha="center", va="top", fontsize=11, color=GREY)
    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-1.35, 1.25)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("whole numbers, increasing to the right", fontsize=12)
    sign = "<" if a < b else (">" if a > b else "=")
    meaning = ("both numbers occupy the same position on the number line" if a == b
               else "the smaller number is further left on the number line")
    ax.set_title(f"{a} {sign} {b}: {meaning}", fontsize=13)
    fig.tight_layout()
    return fig


def fig_carry(a=28, b=17):
    """Two-digit a + b with blocks, regrouping both ones and tens when needed."""
    plt = _plt()
    ta, oa = divmod(a, 10)
    tb, ob = divmod(b, 10)
    ones = oa + ob
    tens = ta + tb
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    r1 = _blocks(ax, 0, ta, oa, y0=13)
    r2 = _blocks(ax, 0, tb, ob, y0=0)
    ax.text(-1, 18, str(a), ha="right", va="center", fontsize=14)
    ax.text(-1, 5, str(b), ha="right", va="center", fontsize=14)
    ax.set_xlim(-6, max(r1, r2, 22) + 1)
    ax.set_ylim(-4, 25)
    _clean(ax)
    ax.set_title(f"Before: {tens} tens and {ones} ones\n(the ones are {oa} + {ob} = {ones})", fontsize=12.5)
    ax = axes[1]
    carry = ones // 10
    hundreds, final_tens = divmod(tens + carry, 10)
    final_ones = ones % 10
    r = _blocks(ax, hundreds, final_tens, final_ones, y0=6)
    if hundreds:
        explanation = "ten tens traded for one hundred"
        if carry:
            explanation = "ten ones traded for one ten;\n" + explanation
        ax.annotate(explanation, xy=(5, 16.2), xytext=(0.5, 0.83), textcoords="axes fraction",
                    ha="center", fontsize=10.5, arrowprops=dict(arrowstyle="-|>", color="black"))
    elif carry:
        x_new = tens * 2.0
        ax.annotate("this rod is ten of the ones,\ntraded for one ten (the carry)", xy=(x_new + 0.5, 16.2),
                    xytext=(0.5, 0.83), textcoords="axes fraction", ha="center", fontsize=11,
                    arrowprops=dict(arrowstyle="-|>", color="black"))
    ax.set_xlim(-6, max(r, 22) + 1)
    ax.set_ylim(-4, 25)
    _clean(ax)
    state = "After regrouping" if carry or hundreds else "No regrouping needed"
    counts = f"{final_tens} tens and {final_ones} ones"
    if hundreds:
        counts = f"{hundreds} hundred, " + counts
    ax.set_title(f"{state}: {counts}\n{a} + {b} = {a + b}", fontsize=12.5)
    fig.suptitle("Carrying trades ten smaller units for one larger unit; the quantity does not change", fontsize=13)
    fig.tight_layout()
    return fig


def fig_regroup(a=52, b=28):
    """a - b with base-ten blocks: a as written, a regrouped, then b crossed out."""
    plt = _plt()
    ta, oa = divmod(a, 10)
    tb, ob = divmod(b, 10)
    need = oa < ob
    t2, o2 = (ta - 1, oa + 10) if need else (ta, oa)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    titles = [f"{a} as written:\n{ta} tens and {oa} ones",
              f"{a} regrouped (one ten opened):\n{t2} tens and {o2} ones" if need else f"No regrouping needed:\n{t2} tens and {o2} ones",
              f"Cross out {tb} tens and {ob} ones:\n{t2 - tb} tens and {o2 - ob} ones remain = {a - b}"]
    specs = [(ta, oa, (0, 0, 0)), (t2, o2, (0, 0, 0)), (t2, o2, (0, tb, ob))]
    for ax, title, (t, o, crossed) in zip(axes, titles, specs):
        r = _blocks(ax, 0, t, o, crossed=crossed)
        ax.set_xlim(-1, max(r, 18) + 1)
        ax.set_ylim(-1.5, 11.5)
        _clean(ax)
        ax.set_title(title, fontsize=12)
    fig.suptitle(f"{a} - {b}: regrouping changes how {a} is written, not how many unit squares there are", fontsize=13)
    fig.tight_layout()
    return fig


def fig_area(a=7, b=10, c=3):
    """The distributive law as a rectangle: a rows, b + c columns, split into two parts."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.add_patch(Rectangle((0, 0), b, a, facecolor=LIGHT["h"], edgecolor=BLUE, lw=2))
    ax.add_patch(Rectangle((b, 0), c, a, facecolor=LIGHT["t"], edgecolor="#9A6A00", lw=2, hatch=".."))
    for k in range(1, b + c):
        ax.plot([k, k], [0, a], color=GREY, lw=0.4)
    for k in range(1, a):
        ax.plot([0, b + c], [k, k], color=GREY, lw=0.4)
    ax.text(b / 2, a / 2, f"{a} x {b} = {a * b}", ha="center", va="center", fontsize=15,
            bbox=dict(facecolor="white", edgecolor="none", pad=3))
    ax.text(b + c / 2, a / 2, f"{a} x {c}\n= {a * c}", ha="center", va="center", fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", pad=3))
    ax.set_xlim(-0.5, b + c + 0.5)
    ax.set_ylim(-0.5, a + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([0, b, b + c])
    ax.set_yticks([0, a])
    ax.set_xlabel(f"columns: {b} (plain part) then {c} (dotted part), {b + c} in all", fontsize=12)
    ax.set_ylabel(f"rows: {a}", fontsize=12)
    ax.set_title(f"{a} x ({b} + {c}) = {a} x {b} + {a} x {c} = {a * b} + {a * c} = {a * (b + c)}\n"
                 "one rectangle of small squares, counted in two parts", fontsize=13)
    fig.tight_layout()
    return fig


def fig_four_parts(a=24, b=36):
    """Two-digit times two-digit as four rectangles (tens x tens, tens x ones, ones x tens, ones x ones)."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    a1, a0 = (a // 10) * 10, a % 10
    b1, b0 = (b // 10) * 10, b % 10
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    parts = [(0, a0, b1, a1, LIGHT["h"], "", f"{a1} x {b1} = {a1 * b1}"),
             (b1, a0, b0, a1, LIGHT["t"], "..", f"{a1} x {b0}\n= {a1 * b0}"),
             (0, 0, b1, a0, LIGHT["o"], "//", f"{a0} x {b1} = {a0 * b1}"),
             (b1, 0, b0, a0, "#F3C6DE", "xx", f"{a0} x {b0}\n= {a0 * b0}")]
    for x, y, w, h, face, hatch, label in parts:
        if w == 0 or h == 0:
            continue
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="black", lw=1.8, hatch=hatch))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
    ax.set_xlim(-1, b + 1)
    ax.set_ylim(-1, a + 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, b1, b])
    ax.set_yticks([0, a0, a])
    ax.set_xlabel(f"columns: {b} = {b1} + {b0}", fontsize=12)
    ax.set_ylabel(f"rows: {a} = {a0} + {a1}", fontsize=12)
    ax.set_title(f"{a} x {b} = {a1 * b1} + {a1 * b0} + {a0 * b1} + {a0 * b0} = {a * b}\n"
                 "four parts: leaving out the two mixed parts is the usual mistake", fontsize=13)
    fig.tight_layout()
    return fig


def fig_groups(a=17, b=5):
    """a dots put into complete groups of b; the dots left over are drawn apart."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    q, r = divmod(a, b)
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    x = 0.0
    for g in range(q):
        ax.add_patch(Rectangle((x - 0.45, -0.5), b - 0.1, 1.0, facecolor=LIGHT["h"], edgecolor=BLUE, lw=2))
        for i in range(b):
            ax.plot(x + i, 0, "o", ms=13, color=BLUE)
        ax.text(x + (b - 1) / 2, 0.75, f"group {g + 1}", ha="center", fontsize=11, color=BLUE)
        x += b + 0.8
    for i in range(r):
        ax.plot(x + i, 0, "s", ms=13, color=RED)
    if r:
        ax.text(x + (r - 1) / 2, 0.75, f"left over: {r}", ha="center", fontsize=11, color=RED)
    ax.set_xlim(-1, max(x + r, 8) + 0.5)
    ax.set_ylim(-1.5, 1.6)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(f"{a} items in a row: circles are in complete groups of {b}, squares are left over", fontsize=12)
    ax.set_title(f"{a} = {b} x {q} + {r}: quotient {q} (complete groups), remainder {r} (left over, less than {b})",
                 fontsize=13)
    fig.tight_layout()
    return fig


def fig_quotient_remainder(b=5, largest=22):
    """Quotient (staircase) and remainder (sawtooth) of a divided by b, for a = 0 .. largest."""
    plt = _plt()
    values = list(range(largest + 1))
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    axes[0].step(values, [a // b for a in values], where="post", color=BLUE, lw=2)
    axes[0].plot(values, [a // b for a in values], "o", color=BLUE, ms=6)
    axes[0].set_ylabel(f"quotient  a // {b}", fontsize=12)
    if b == 1:
        remainder_pattern = "the remainder is always 0"
    elif b == 2:
        remainder_pattern = "the remainder alternates 0, 1"
    else:
        remainder_pattern = f"the remainder counts 0, 1, ..., {b - 1} and starts again"
    step_word = "step" if b == 1 else "steps"
    axes[0].set_title(f"Dividing a by {b}: the quotient goes up by one every {b} {step_word} (top);\n"
                      f"{remainder_pattern} (bottom)", fontsize=13)
    axes[0].grid(True, alpha=0.3)
    if largest < b:
        axes[0].set_ylim(-0.1, 1.1)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[1].plot(values, [a % b for a in values], "s-", color=RED, ms=6, lw=1.5)
    axes[1].axhline(b, color=GREY, ls="--", lw=1.2)
    axes[1].text(0, b + 0.12, f"the divisor {b}: the remainder never reaches this line", fontsize=10.5, color=GREY, va="bottom")
    axes[1].set_ylabel(f"remainder  a % {b}", fontsize=12)
    axes[1].set_xlabel("a (the number being divided)", fontsize=12)
    axes[1].set_ylim(-0.4, b + max(1.0, b * 0.15))
    axes[1].set_xticks(values)
    axes[1].grid(True, alpha=0.3)
    axes[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


def fig_estimate(n=198, k=6, rounded=200):
    """rounded x k as a rectangle; the thin strip (rounded - n) x k is the amount the estimate is too large."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    extra = rounded - n
    scale = max(rounded / 60.0, 1.0)      # draw the strip wide enough to see; widths are labelled, not to scale
    strip_w = max(extra, 6 * scale) if extra else 0
    fig, ax = plt.subplots(figsize=(11.0, 3.9))
    ax.add_patch(Rectangle((0, 0), n, k, facecolor=LIGHT["h"], edgecolor=BLUE, lw=2))
    if extra:
        ax.add_patch(Rectangle((n, 0), strip_w, k, facecolor=LIGHT["t"], edgecolor="#9A6A00", lw=2, hatch=".."))
    ax.text(n / 2, k / 2, f"exact: {n} x {k} = {n * k}", ha="center", va="center", fontsize=14,
            bbox=dict(facecolor="white", edgecolor="none", pad=3))
    if extra:
        note = "\n(drawn wider than it is)" if strip_w > extra else ""
        ax.annotate(f"strip: {extra} x {k} = {extra * k}{note}", xy=(n + strip_w / 2, k),
                    xytext=(n * 0.72, k * 1.38), fontsize=11.5, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color="black"))
    else:
        ax.text(n / 2, k * 1.38, "No rounding change: the estimate is exact; no strip is needed",
                fontsize=11.5, ha="center")
    ax.set_xlim(-n * 0.02, n + strip_w + n * 0.03)
    ax.set_ylim(-0.4, k * 1.75)
    if extra:
        ax.set_xticks([0, n, n + strip_w], ["0", str(n), str(rounded)])
    else:
        ax.set_xticks([0, n], ["0", str(n)])
    ax.set_yticks([0, k])
    xlabel = (f"columns: {n} (plain), then {extra} more to reach the round number {rounded} (dotted)"
              if extra else f"columns: {n}; exact and estimated widths are the same")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(f"rows: {k}", fontsize=12)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Estimate {rounded} x {k} = {rounded * k} is the whole rectangle; "
                 f"exact = estimate - strip = {rounded * k} - {extra * k} = {n * k}", fontsize=12.5)
    fig.tight_layout()
    return fig


def fig_boxes(records=134, capacity=12):
    """How full each box is when `records` records are packed `capacity` to a box."""
    plt = _plt()
    q, r = divmod(records, capacity)
    needed = q + (1 if r else 0)
    fills = [capacity] * q + ([r] if r else [])
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    xs = list(range(1, needed + 1))
    ax.bar(xs[:q], fills[:q], color=LIGHT["h"], edgecolor=BLUE, lw=1.8, label=f"complete box ({capacity} records)")
    if r:
        ax.bar(xs[q:], fills[q:], color=LIGHT["t"], edgecolor="#9A6A00", lw=1.8, hatch="..",
               label=f"partly filled box ({r} records)")
    for x, f in zip(xs, fills):
        ax.text(x, f + capacity * 0.02, str(f), ha="center", va="bottom", fontsize=10)
    ax.axhline(capacity, color=GREY, ls="--", lw=1.2)
    ax.text(0.45, capacity * 1.17, f"dashed line: capacity of a box, {capacity}", color=GREY, fontsize=10.5)
    ax.set_xticks(xs)
    ax.set_xlim(0.3, needed + 0.7)
    ax.set_ylim(0, capacity * 1.45)
    ax.set_xlabel("box number", fontsize=12)
    ax.set_ylabel("records in the box", fontsize=12)
    ax.legend(loc="upper right", fontsize=10.5, ncol=2)
    ax.set_title(f"{records} records, {capacity} per box: {q} complete boxes, {r} left over, {needed} boxes needed to hold all\n"
                 f"{records} = {capacity} x {q} + {r}", fontsize=13)
    fig.tight_layout()
    return fig


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    plt = _plt()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("002_place_value.png", fig_place_value),
        ("002_compare.png", fig_compare),
        ("002_carry.png", fig_carry),
        ("002_regroup.png", fig_regroup),
        ("002_area.png", fig_area),
        ("002_four_parts.png", fig_four_parts),
        ("002_groups.png", fig_groups),
        ("002_quotient_remainder.png", fig_quotient_remainder),
        ("002_estimate.png", fig_estimate),
        ("002_boxes.png", fig_boxes),
    ]
    paths = []
    for name, draw in jobs:
        fig = draw()
        path = outdir / name
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(p.name)
