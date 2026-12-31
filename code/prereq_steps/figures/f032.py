"""f032.py -- figures for prereq lesson 032 (control flow and invariants).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.

trace_lines(source) runs a small program and records the line number of every line that executes,
in order. The execution-path figures are drawn from that record, so they show what Python did.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
LIGHT = "#F2F2F2"

FOR_SOURCE = """total = 0
count = 0
for value in (2, 5, 3):
    total = total + value
    count = count + 1
    print(count, total)
print(total / count)"""

SEARCH_SOURCE = """found = None
for value in (-3, -2, 5, 8, 10):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found)
print(found is not None)"""


def trace_lines(source: str):
    """Run `source` and return (line numbers in the order they executed, text it printed)."""
    code = compile(source, "<lesson>", "exec")
    executed: list[int] = []

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event == "line":
            executed.append(frame.f_lineno)
        return tracer

    printed = io.StringIO()
    previous = sys.gettrace()
    with contextlib.redirect_stdout(printed):
        sys.settrace(tracer)
        try:
            exec(code, {"__name__": "__lesson__"})
        finally:
            sys.settrace(previous)
    return executed, printed.getvalue()


def _blank(ax, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _box(ax, x, y, w, h, text, face="white", edge="black", style="-", size=11, weight="normal", width=1.5,
         family=None):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=face, edgecolor=edge, linestyle=style,
                           linewidth=width))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight=weight, family=family)


def _diamond(ax, x, y, w, h, text, face="#FFF1CC", size=10.5, width=1.5):
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         facecolor=face, edgecolor="black", linewidth=width))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, family="monospace")


def _arrow(ax, tail, tip, color="black", style="-", width=1.6):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style, shrinkA=0, shrinkB=0,
                                mutation_scale=15))


def classify(score: float) -> str:
    """The lesson's if / elif / else chain."""
    if score < 0 or score > 1:
        label = "invalid"
    elif score >= 0.8:
        label = "high"
    else:
        label = "ordinary"
    return label


def _branch_flow(plt, path: Path, score: float = 0.75) -> Path:
    """Flow diagram of the if / elif / else chain, with the route taken by `score` drawn thick."""
    label = classify(score)
    first = score < 0 or score > 1
    second = (not first) and score >= 0.8
    fig, ax = plt.subplots(figsize=(11, 7.6))
    _blank(ax)
    thick, thin = 3.6, 1.4

    def w(on):
        return thick if on else thin

    _box(ax, 0.30, 0.94, 0.26, 0.07, f"score = {score}", family="monospace", size=12)
    _arrow(ax, (0.30, 0.905), (0.30, 0.86), width=thick)
    _diamond(ax, 0.30, 0.775, 0.44, 0.17, "score < 0 or score > 1 ?")
    _arrow(ax, (0.52, 0.775), (0.70, 0.775), color=RED, width=w(first))
    ax.text(0.61, 0.79, "True", ha="center", va="bottom", fontsize=11, color=RED)
    _box(ax, 0.82, 0.775, 0.24, 0.08, 'label = "invalid"', family="monospace", edge=RED, width=w(first))
    _arrow(ax, (0.30, 0.69), (0.30, 0.625), color=BLUE, style="--", width=w(not first))
    ax.text(0.315, 0.657, "False", ha="left", va="center", fontsize=11, color=BLUE)
    _diamond(ax, 0.30, 0.54, 0.44, 0.17, "score >= 0.8 ?")
    _arrow(ax, (0.52, 0.54), (0.70, 0.54), color=RED, width=w(second))
    ax.text(0.61, 0.555, "True", ha="center", va="bottom", fontsize=11, color=RED)
    _box(ax, 0.82, 0.54, 0.24, 0.08, 'label = "high"', family="monospace", edge=RED, width=w(second))
    _arrow(ax, (0.30, 0.455), (0.30, 0.39), color=BLUE, style="--", width=w(not first and not second))
    ax.text(0.315, 0.422, "False (else)", ha="left", va="center", fontsize=11, color=BLUE)
    _box(ax, 0.30, 0.35, 0.26, 0.08, 'label = "ordinary"', family="monospace", edge=BLUE,
         width=w(not first and not second))
    # all three blocks rejoin at the statement after the chain
    ax.plot([0.96, 0.96], [0.775, 0.20], color=GREY, linewidth=1.2)
    ax.plot([0.94, 0.96], [0.775, 0.775], color=GREY, linewidth=1.2)
    ax.plot([0.94, 0.96], [0.54, 0.54], color=GREY, linewidth=1.2)
    _arrow(ax, (0.96, 0.20), (0.44, 0.20), color=GREY, width=1.2)
    _arrow(ax, (0.30, 0.31), (0.30, 0.24), color=GREY, width=1.2)
    _box(ax, 0.30, 0.20, 0.26, 0.07, "print(label)", family="monospace", size=12)
    ax.text(0.30, 0.125, f"prints: {label}", ha="center", fontsize=13, fontweight="bold")
    ax.text(0.53, 0.36, "Only the first block whose test is True runs.\nTests below it are not evaluated.\n"
            "All routes rejoin at the line after the chain.", ha="left", va="center", fontsize=10.5, color=GREY)
    ax.text(0.5, 0.03, "thick arrows: the route taken by this score      solid red: test was True      "
            "dashed blue: test was False", ha="center", fontsize=10, color=GREY)
    ax.set_title(f"if / elif / else is one chain: for score = {score} exactly one block runs", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _branch_regions(plt, path: Path) -> Path:
    """The number line of scores cut into the regions the chain assigns, with included and excluded ends."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.hlines(0, -0.45, 1.45, color="black", linewidth=1.2)
    bands = [(-0.45, 0.0, "invalid", RED, "//"), (0.0, 0.8, "ordinary", BLUE, ""), (0.8, 1.0, "high", GREEN, ".."),
             (1.0, 1.45, "invalid", RED, "//")]
    for lo, hi, name, color, hatch in bands:
        ax.fill_between([lo, hi], 0.12, 0.52, facecolor=color, alpha=0.30, hatch=hatch, edgecolor=color)
        ax.text((lo + hi) / 2, 0.32, name, ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    for x in (0.0, 0.8, 1.0):
        ax.vlines(x, -0.08, 0.60, color="black", linewidth=1.2)
    # closed dots: the boundary value belongs to the band on that side
    ax.plot([0.0], [0.72], "o", color=BLUE, markersize=11)
    ax.text(0.0, 0.84, "0 is ordinary\n(0 < 0 is False)", ha="center", va="bottom", fontsize=9.5)
    ax.plot([0.8], [0.72], "o", color=GREEN, markersize=11)
    ax.text(0.8, 0.84, "0.8 is high\n(>= includes it)", ha="center", va="bottom", fontsize=9.5)
    ax.plot([1.0], [0.72], "o", color=GREEN, markersize=11)
    ax.text(1.03, 0.84, "1 is high\n(1 > 1 is False)", ha="center", va="bottom", fontsize=9.5)
    for x in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4):
        ax.vlines(x, -0.05, 0.05, color="black", linewidth=1)
        ax.text(x, -0.14, f"{x:g}", ha="center", va="top", fontsize=10)
    for x, name in ((-0.1, "invalid"), (0.75, "ordinary"), (1.2, "invalid")):
        ax.plot([x], [0], marker="v", color="black", markersize=10)
        ax.text(x, -0.42, f"{x:g}", ha="center", va="top", fontsize=9.5, color=GREY)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.75, 1.25)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("score (triangles: the three test values -0.1, 0.75 and 1.2; filled circles: a boundary value "
                  "and the band it belongs to)", fontsize=10.5)
    ax.set_title("Which label each score receives: check every boundary value, not one comfortable example",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _execution_path(plt, path: Path, source: str = FOR_SOURCE,
                    title: str = "Execution path of the for loop: the body lines repeat once per item") -> Path:
    """Line number against step: one point per line that executed, joined in order."""
    executed, printed = trace_lines(source)
    lines = source.split("\n")
    steps = list(range(1, len(executed) + 1))
    fig, ax = plt.subplots(figsize=(max(9.5, 0.36 * len(executed) + 5.5), 0.52 * len(lines) + 2.6))
    for a, b, sa, sb in zip(executed, executed[1:], steps, steps[1:]):
        back = b <= a
        skip = b > a + 1
        color, style = (RED, "--") if back else ((GREEN, ":") if skip else (GREY, "-"))
        ax.plot([sa, sb], [a, b], color=color, linestyle=style, linewidth=2.0 if (back or skip) else 1.3, zorder=1)
    ax.plot(steps, executed, "o", color=BLUE, markersize=8, zorder=3)
    ax.set_yticks(range(1, len(lines) + 1))
    width = max(len(text) for text in lines)
    # pad with no-break spaces so that right-aligned labels keep the program's indentation visible
    ax.set_yticklabels([f"{number:>2}  {text:<{width}}".replace(" ", "\u00a0")
                        for number, text in enumerate(lines, start=1)], family="monospace", fontsize=10)
    ax.set_ylim(len(lines) + 0.6, 0.4)
    ax.set_xticks(steps)
    ax.tick_params(axis="x", labelsize=8 if len(steps) > 24 else 9)
    ax.set_xlim(0.3, len(steps) + 0.7)
    ax.grid(True, axis="y", color="#e3e3e3", linewidth=0.8)
    ax.set_xlabel("step (the 1st, 2nd, 3rd, ... line that Python executed)", fontsize=11)
    ax.set_ylabel("line of the program (its number is at the left)", fontsize=10.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=GREY, linestyle="-", label="on to the next line"),
               Line2D([0], [0], color=RED, linestyle="--", linewidth=2, label="jump back up (the loop repeats)"),
               Line2D([0], [0], color=GREEN, linestyle=":", linewidth=2, label="jump down past lines (they are skipped)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=9.5, frameon=False)
    ax.set_title(title + f"\n{len(executed)} steps for a program of {len(lines)} lines", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _invariant_staircase(plt, path: Path, n: int = 4) -> Path:
    """Left: two staircases make an n by (n + 1) rectangle. Right: total after each pass against the formula."""
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    for k in range(1, n + 1):
        for j in range(k):
            ax.add_patch(Rectangle((j, n - k), 1, 1, facecolor=BLUE, alpha=0.55, edgecolor="black"))
        for j in range(k, n + 1):
            ax.add_patch(Rectangle((j, n - k), 1, 1, facecolor=ORANGE, alpha=0.45, edgecolor="black", hatch="//"))
        ax.text(-0.25, n - k + 0.5, f"{k}", ha="right", va="center", fontsize=12, color=BLUE, fontweight="bold")
    ax.set_xlim(-1.2, n + 1.4)
    ax.set_ylim(-1.3, n + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.text((n + 1) / 2, -0.35, f"width {n} + 1 = {n + 1}", ha="center", va="top", fontsize=11)
    ax.text(n + 1.15, n / 2, f"height {n}", ha="left", va="center", fontsize=11, rotation=90)
    ax.text((n + 1) / 2, -0.95, f"plain squares: 1 + 2 + ... + {n};  hatched squares: the same number again",
            ha="center", va="top", fontsize=10)
    total = n * (n + 1) // 2
    ax.set_title(f"Two copies of 1 + ... + {n} fill a {n} by {n + 1} rectangle,\nso 1 + ... + {n} = "
                 f"{n} x {n + 1} / 2 = {total}", fontsize=12)

    ax = axes[1]
    ks = list(range(0, n + 1))
    totals = []
    running = 0
    for k in ks:
        running += k
        totals.append(running)
    ax.bar(ks, totals, width=0.6, color=BLUE, alpha=0.55, edgecolor="black", label="total held by the loop")
    ax.plot(ks, [k * (k + 1) // 2 for k in ks], "D", color=RED, markersize=10, linestyle="none",
            label="formula k(k + 1)/2")
    for k, t in zip(ks, totals):
        ax.text(k, t + 0.03 * max(totals) + 0.1, str(t), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(ks)
    ax.set_xlabel("k = number of passes completed (k = 0 is before the loop starts)", fontsize=11)
    ax.set_ylabel("total", fontsize=11)
    ax.set_ylim(0, max(totals) * 1.25 + 1)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("The invariant, checked after every pass:\nthe bar and the diamond agree at every k, "
                 "including k = 0", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def batch_states(total: int = 23, batch_size: int = 4, limit: int = 60):
    """(processed, remaining) at every test of the while condition, the last one being the test that fails."""
    remaining, processed = total, 0
    states = [(processed, remaining)]
    while remaining > 0 and len(states) <= limit:
        take = min(batch_size, remaining)
        processed += take
        remaining -= take
        states.append((processed, remaining))
    return states


def _while_bars(plt, path: Path, total: int = 23, batch_size: int = 4) -> Path:
    """Stacked bars at each test of the condition: the sum stays fixed while `remaining` falls to zero."""
    states = batch_states(total, batch_size)
    xs = list(range(len(states)))
    processed = [p for p, _ in states]
    remaining = [r for _, r in states]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.bar(xs, processed, width=0.62, color=BLUE, alpha=0.6, edgecolor="black", label="processed")
    ax.bar(xs, remaining, width=0.62, bottom=processed, color=ORANGE, alpha=0.55, edgecolor="black", hatch="//",
           label="remaining (the termination measure)")
    ax.axhline(total, color="black", linestyle="--", linewidth=1.4)
    ax.text(len(xs) - 0.55, total + 0.02 * total, f"invariant: processed + remaining = {total}", ha="right",
            va="bottom", fontsize=11)
    for x, p, r in zip(xs, processed, remaining):
        if p:
            ax.text(x, p / 2, str(p), ha="center", va="center", fontsize=11, fontweight="bold")
        if r:
            ax.text(x, p + r / 2, str(r), ha="center", va="center", fontsize=11, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.8))
        verdict = "True:\nrun the body" if r > 0 else "False:\nstop"
        ax.text(x, -0.07 * total, f"{r} > 0 is\n{verdict}", ha="center", va="top", fontsize=9,
                color=GREEN if r > 0 else RED)
    ax.plot(xs, [p + r for p, r in states], linestyle="none")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"test {x + 1}" for x in xs], fontsize=10)
    ax.tick_params(axis="x", pad=44)
    ax.set_ylim(-0.02 * total, total * 1.22)
    ax.set_ylabel("number of records", fontsize=11)
    ax.set_xlabel(f"each bar is the state when the condition `remaining > 0` is tested "
                  f"({len(xs) - 1} passes of the body, batch size {batch_size})", fontsize=10.5)
    ax.legend(loc="upper center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("The total height never changes (invariant); the hatched part shrinks every pass and reaches 0 "
                 "(termination)", fontsize=12)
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
        _branch_flow(plt, outdir / "032_branch_flow.png"),
        _branch_regions(plt, outdir / "032_branch_regions.png"),
        _execution_path(plt, outdir / "032_for_path.png"),
        _invariant_staircase(plt, outdir / "032_invariant_staircase.png"),
        _while_bars(plt, outdir / "032_while_bars.png"),
        _execution_path(plt, outdir / "032_break_continue_path.png", source=SEARCH_SOURCE,
                        title="Execution path of the search: continue jumps back to the for line, break jumps out"),
    ]


if __name__ == "__main__":
    import sys as _sys

    for p in make(Path(_sys.argv[1]) if len(_sys.argv) > 1 else Path("prereq/figures")):
        print(p)
