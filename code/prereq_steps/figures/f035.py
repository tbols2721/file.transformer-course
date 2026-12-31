"""f035.py -- figures for prereq lesson 035 (errors, modules and meaningful tests).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a hatch pattern, a marker shape or a text label.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
PALE = "#F2F2F2"


def _call_stack(plt, path: Path, frames=None, handler_index: int = 0, exception_name: str = "ValueError") -> Path:
    """Frames in traceback order (outermost first, at the top); calls go down, the exception goes up.

    frames: list of (function name, text of the line reached); handler_index: the frame whose
    current line is inside a matching try statement; exception_name: the type that was raised.
    """
    from matplotlib.patches import FancyArrowPatch, Rectangle

    if frames is None:
        frames = [("<module>", 'line 24:  report(["1.5", "fast"])'),
                  ("report", "line 19:  result = total_seconds(fields)"),
                  ("total_seconds", "line 13:  total = total + parse_seconds(field)"),
                  ("parse_seconds", "line 5:  value = float(text)")]
    n = len(frames)
    fig, ax = plt.subplots(figsize=(10.5, 1.5 + 1.25 * n))
    box_w, box_h, gap = 5.6, 0.8, 0.45
    x0 = 2.4
    tops = [(n - 1 - i) * (box_h + gap) for i in range(n)]
    for i, (name, line) in enumerate(frames):
        y = tops[i]
        handled = i == handler_index
        face = "#DCEFE8" if handled else ("#FBE3D6" if i == n - 1 else PALE)
        ax.add_patch(Rectangle((x0, y), box_w, box_h, facecolor=face, edgecolor="black", linewidth=1.4,
                               hatch="//" if handled else None))
        ax.text(x0 + 0.15, y + box_h * 0.68, f"frame of {name}", fontsize=11, fontweight="bold", va="center",
                bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
        ax.text(x0 + 0.15, y + box_h * 0.27, line, fontsize=10, family="monospace", va="center",
                bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
        if handled:
            note = f"handler found: this line is inside\ntry ... except {exception_name}"
        elif i == n - 1:
            note = f"{exception_name} raised here;\nno handler: frame discarded"
        else:
            note = "no handler: frame discarded"
        ax.text(x0 + box_w + 1.25, y + box_h / 2, note, fontsize=10, va="center", ha="left",
                color=GREEN if handled else RED)
    for i in range(n - 1):
        y_from, y_to = tops[i], tops[i + 1] + box_h
        ax.add_patch(FancyArrowPatch((x0 - 0.45, y_from), (x0 - 0.45, y_to), arrowstyle="-|>",
                                     mutation_scale=18, color=BLUE, linewidth=2))
        ax.text(x0 - 0.6, (y_from + y_to) / 2, f"call {i + 1}", fontsize=10, color=BLUE, ha="right", va="center")
        if i >= handler_index:
            ax.add_patch(FancyArrowPatch((x0 + box_w + 0.55, y_to), (x0 + box_w + 0.55, y_from), arrowstyle="-|>",
                                         mutation_scale=18, color=RED, linewidth=2, linestyle="--"))
    ax.text(x0 - 0.45, tops[0] + box_h + 0.3, "calls go down\n(solid)", fontsize=10, color=BLUE, ha="center")
    ax.text(x0 + box_w + 0.55, tops[0] + box_h + 0.3, "exception goes up\n(dashed)", fontsize=10, color=RED,
            ha="center")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(-0.3, tops[0] + box_h + 1.0)
    ax.axis("off")
    ax.set_title("An exception travels from the failing call back through its callers,\n"
                 "one frame at a time, until a frame has a matching handler", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _try_paths(plt, path: Path) -> Path:
    """A grid: which clauses of try/except/else/finally run in each of three cases."""
    from matplotlib.patches import Rectangle

    columns = ["try block", "except ValueError", "else", "finally", "line after\nthe statement"]
    rows = [("no exception", ["runs to its end", "skipped", "runs", "runs", "runs"]),
            ("ValueError raised\nin the try block", ["stops at the\nfailing line", "runs", "skipped", "runs", "runs"]),
            ("TypeError raised\nin the try block", ["stops at the\nfailing line", "skipped:\ntype does not match", "skipped", "runs",
                                                   "skipped: exception\ngoes to the caller"])]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    cw, ch = 2.0, 1.0
    for j, name in enumerate(columns):
        ax.text(2.6 + j * cw + cw / 2, len(rows) * ch + 0.3, name, ha="center", va="center", fontsize=11,
                fontweight="bold")
    for i, (label, cells) in enumerate(rows):
        y = (len(rows) - 1 - i) * ch
        ax.text(2.45, y + ch / 2, label, ha="right", va="center", fontsize=11)
        for j, text in enumerate(cells):
            runs = text.startswith("runs")
            partly = text.startswith("stops")
            face = "#CFE8F7" if runs else ("#FCEBC4" if partly else "white")
            ax.add_patch(Rectangle((2.6 + j * cw, y), cw, ch, facecolor=face, edgecolor="black", linewidth=1.2,
                                   hatch="//" if runs else (".." if partly else None)))
            ax.text(2.6 + j * cw + cw / 2, y + ch / 2, text, ha="center", va="center", fontsize=10,
                    bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
    ax.set_xlim(0, 2.6 + len(columns) * cw + 0.1)
    ax.set_ylim(-0.6, len(rows) * ch + 0.75)
    ax.text(2.6, -0.35, "striped cell: the clause runs      dotted cell: it starts and is cut short      white cell: it does not run",
            fontsize=10, va="center")
    ax.axis("off")
    ax.set_title("Which parts of a try statement run: read one row from left to right", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _finally_restore(plt, path: Path, original: float = 2.0, step: float = 0.1) -> Path:
    """The value of parameters[0] at four moments, with and without a finally clause."""
    moments = ["before the\ntry statement", "after the\nperturbation", "at the moment\nthe evaluation fails",
               "after the\ntry statement"]
    with_finally = [original, original + step, original + step, original]
    without = [original, original + step, original + step, original + step]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xs = list(range(4))
    ax.plot(xs, without, color=RED, linestyle="--", marker="s", markersize=11, linewidth=2,
            label="no finally: the restore line is skipped")
    ax.plot(xs, with_finally, color=BLUE, linestyle="-", marker="o", markersize=9, linewidth=2,
            label="with finally: the restore line runs")
    ax.axhline(original, color=GREY, linewidth=1, linestyle=":")
    ax.annotate(f"left at {original + step:g}:\nthe next run starts\nfrom the wrong value", xy=(3, original + step),
                xytext=(2.25, original + step * 1.45), fontsize=10, color=RED, ha="center",
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.annotate(f"restored to {original:g}", xy=(3, original), xytext=(2.3, original - step * 0.45), fontsize=10,
                color=BLUE, ha="center", arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.set_xticks(xs)
    ax.set_xticklabels(moments, fontsize=10)
    ax.set_xlim(-0.4, 3.5)
    ax.set_ylim(original - step * 0.8, original + step * 1.9)
    ax.set_ylabel("value of parameters[0]", fontsize=11)
    ax.set_xlabel("moment in the program", fontsize=11)
    ax.set_title("A failed evaluation leaves the parameter changed unless finally restores it", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _ceiling_staircase(plt, path: Path, size: int = 4, most: int = 13, marked: int = 9) -> Path:
    """Batches needed against record count: the ceiling formula and floor division."""
    records = list(range(most + 1))
    ceiling = [(r + size - 1) // size for r in records]
    floor = [r // size for r in records]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(records, [r / size for r in records], color=GREY, linestyle=":", linewidth=1.5,
            label=f"records / {size} (not a whole number of batches)")
    ax.plot(records, ceiling, linestyle="none", marker="o", markersize=10, color=BLUE,
            label=f"(records + {size} - 1) // {size}: batches needed")
    ax.plot(records, floor, linestyle="none", marker="x", markersize=10, markeredgewidth=2.5, color=RED,
            label=f"records // {size}: complete batches only")
    ax.axvline(marked, color=ORANGE, linewidth=1.5, linestyle="--")
    ax.annotate(f"{marked} records: {ceiling[marked]} batches needed", xy=(marked, ceiling[marked]),
                xytext=(marked - 5.2, ceiling[marked] + 0.55), fontsize=10, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.annotate(f"floor gives {floor[marked]}:\none record has no batch", xy=(marked, floor[marked]),
                xytext=(marked + 0.9, floor[marked] - 1.25), fontsize=10, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xticks(records)
    ax.set_yticks(range(0, max(ceiling) + 2))
    ax.set_ylim(-0.4, max(ceiling) + 1.2)
    ax.set_xlabel("records (a count)", fontsize=11)
    ax.set_ylabel("batches (a count)", fontsize=11)
    ax.set_title(f"Batch size {size}: the two formulas agree only at exact multiples of {size}", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _isclose_band(plt, path: Path, expected: float = 4.0, wrong: float = 4.3, loose: float = 0.1,
                  tight: float = 0.01) -> Path:
    """Values that math.isclose accepts as close to `expected` for two relative tolerances."""
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.6), sharex=True)
    lo, hi = expected - 0.8, expected + 0.8
    for ax, tol, colour, hatch in ((axes[0], loose, ORANGE, "//"), (axes[1], tight, GREEN, "..")):
        # isclose(a, b) accepts b when |a - b| <= tol * max(|a|, |b|)
        low_edge = expected * (1 - tol)
        high_edge = expected / (1 - tol)
        ax.hlines(0, lo, hi, color="black", linewidth=1.3)
        ax.axvspan(low_edge, high_edge, ymin=0.3, ymax=0.7, facecolor=colour, alpha=0.45, hatch=hatch,
                   edgecolor="black")
        ax.plot([expected], [0], marker="o", markersize=11, color=BLUE)
        ax.text(expected, 0.55, f"expected {expected:g}", ha="center", fontsize=10, color=BLUE)
        accepted = abs(expected - wrong) <= tol * max(abs(expected), abs(wrong))
        ax.plot([wrong], [0], marker="X", markersize=12, color=RED)
        ax.text(wrong, -0.8, f"computed {wrong:g}\n{'accepted' if accepted else 'rejected'}", ha="center",
                va="center", fontsize=10, color=RED)
        ax.text(lo, 0.72, f"rel_tol = {tol:g}: accepted from {low_edge:.3f} to {high_edge:.3f} (rounded)", fontsize=10,
                ha="left")
        ax.set_ylim(-1.3, 1.1)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[1].set_xlabel("computed value (the band is the set of values that pass the closeness test)", fontsize=11)
    axes[0].set_xlim(lo - 0.02, hi + 0.02)
    fig.suptitle("A loose tolerance accepts a wrong answer; a tolerance chosen for the scale rejects it",
                 fontsize=12)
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
        _call_stack(plt, outdir / "035_call_stack.png"),
        _try_paths(plt, outdir / "035_try_paths.png"),
        _finally_restore(plt, outdir / "035_finally_restore.png"),
        _ceiling_staircase(plt, outdir / "035_ceiling_staircase.png"),
        _isclose_band(plt, outdir / "035_isclose_band.png"),
    ]
