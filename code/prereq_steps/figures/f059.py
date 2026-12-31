"""f059.py -- figures for prereq lesson 059 (iterators, generators and batching).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style or a text label.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"
LIGHT = "#DDDDDD"


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _iterable_vs_iterator(plt, path: Path, values=(10, 20, 30), shared_steps: int = 2,
                          other_steps: int = 1) -> Path:
    """One list, one iterator with two names (p and q) and a second, independent iterator (r)."""
    values = list(values)
    n = len(values)
    shared_steps = max(0, min(shared_steps, n))
    other_steps = max(0, min(other_steps, n))
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    rows = [(3.2, "the list `source`\n(the iterable: holds the items)", None),
            (1.6, "iterator named p and q\n(one object, two names)", shared_steps),
            (0.0, "iterator named r\n(a second, separate object)", other_steps)]
    for y, label, steps in rows:
        ax.text(-0.25, y + 0.4, label, ha="right", va="center", fontsize=11)
        for i, value in enumerate(values):
            if steps is None:
                face, hatch, colour = "white", None, "black"
            elif i < steps:
                face, hatch, colour = LIGHT, "//", GREY
            else:
                face, hatch, colour = "white", None, "black"
            ax.add_patch(plt.Rectangle((i, y), 1, 0.8, facecolor=face, edgecolor="black", hatch=hatch,
                                       linewidth=1.2))
            ax.text(i + 0.5, y + 0.4, str(value), ha="center", va="center", fontsize=14, color=colour,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        if steps is not None:
            colour = BLUE if y > 1 else RED
            x = steps + 0.5 if steps < n else n + 0.35
            ax.annotate("", xy=(x, y + 0.82), xytext=(x, y + 1.25),
                        arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.2))
            text = f"next item: {values[steps]}" if steps < n else "exhausted:\nStopIteration"
            ax.text(x + 0.12, y + 1.08, text, ha="left", va="center", fontsize=11, color=colour,
                    fontweight="bold")
            ax.text(n + 1.25, y + 0.4, f"{steps} of {n} items\nalready given", ha="left", va="center",
                    fontsize=10)
    ax.text(n + 1.25, 3.6, "unchanged in\nthis trace", ha="left", va="center", fontsize=10)
    ax.text(n / 2, -0.55, "hatched grey = already given by that iterator;  arrow = where its next request reads",
            ha="center", va="center", fontsize=10)
    ax.set_xlim(-3.6, n + 3.4)
    ax.set_ylim(-0.9, 4.5)
    _bare(ax)
    ax.set_title("The list holds the items; each iterator holds only a position", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _generator_timeline(plt, path: Path, values=(5, 7, 9)) -> Path:
    """Two lanes over time: the caller and the body of running_total(values); only one runs at a time."""
    values = list(values)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y_caller, y_body = 1.0, 0.0
    total = 0
    t = 0.0
    # caller runs first; the call that creates the generator does not start the body
    ax.plot([t, t + 1], [y_caller, y_caller], color=BLUE, linewidth=6, solid_capstyle="butt")
    ax.text(t + 0.5, y_caller + 0.14, "gen = running_total(...)", ha="center", va="bottom", fontsize=9)
    ax.plot([t, t + 1], [y_body, y_body], color=GREY, linewidth=1.5, linestyle=":")
    ax.text(t + 0.5, y_body - 0.13, "created,\nnot started", ha="center", va="top", fontsize=9, color=GREY)
    t += 1
    for value in values:
        total += value
        ax.annotate("", xy=(t, y_body + 0.05), xytext=(t, y_caller - 0.05),
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.6))
        ax.text(t - 0.06, 0.5, "next(gen)", ha="right", va="center", fontsize=9, rotation=90)
        ax.plot([t, t + 1], [y_body, y_body], color=ORANGE, linewidth=6, solid_capstyle="butt")
        ax.text(t + 0.5, y_body + 0.1, "body runs", ha="center", va="bottom", fontsize=9)
        ax.annotate("", xy=(t + 1, y_caller - 0.05), xytext=(t + 1, y_body + 0.05),
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.6))
        ax.text(t + 1.06, 0.5, f"yield {total}", ha="left", va="center", fontsize=9, rotation=90,
                fontweight="bold")
        ax.plot([t + 1, t + 2], [y_caller, y_caller], color=BLUE, linewidth=6, solid_capstyle="butt")
        ax.text(t + 1.5, y_caller + 0.14, f"caller has {total}", ha="center", va="bottom", fontsize=9)
        ax.plot([t + 1, t + 2], [y_body, y_body], color=GREY, linewidth=1.5, linestyle=":")
        ax.text(t + 1.5, y_body - 0.13, f"paused\ntotal={total}\nvalue={value}", ha="center", va="top",
                fontsize=9, color="black", bbox=dict(facecolor="white", edgecolor=GREY, pad=2))
        t += 2
    ax.annotate("", xy=(t, y_body + 0.05), xytext=(t, y_caller - 0.05),
                arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.6))
    ax.text(t - 0.06, 0.5, "next(gen)", ha="right", va="center", fontsize=9, rotation=90)
    ax.plot([t, t + 1], [y_body, y_body], color=ORANGE, linewidth=6, solid_capstyle="butt")
    ax.text(t + 0.5, y_body + 0.1, "loop ends", ha="center", va="bottom", fontsize=9)
    ax.annotate("", xy=(t + 1, y_caller - 0.05), xytext=(t + 1, y_body + 0.05),
                arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=1.6, linestyle="--"))
    ax.text(t + 1.06, 0.5, "StopIteration", ha="left", va="center", fontsize=9, rotation=90, color=RED,
            fontweight="bold")
    ax.plot([t + 1, t + 2], [y_caller, y_caller], color=BLUE, linewidth=6, solid_capstyle="butt")
    ax.text(t + 1.5, y_caller + 0.14, "caller\ncontinues", ha="center", va="bottom", fontsize=9)
    ax.text(t + 1.5, y_body - 0.13, "finished:\nno locals", ha="center", va="top", fontsize=9, color=GREY)
    end = t + 2
    ax.set_yticks([y_body, y_caller])
    ax.set_yticklabels(["generator body\n(thick orange = running,\ndotted = paused)",
                        "caller\n(thick blue = running)"], fontsize=10)
    ax.set_xticks(range(int(end) + 1))
    ax.set_xlabel("time, in steps of control passing (one side runs at a time; nothing runs in the background)",
                  fontsize=10)
    ax.set_xlim(-0.45, end + 0.2)
    ax.set_ylim(-0.95, 1.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Each next() runs until a yield or completion: running_total({values})",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _batching_partition(plt, path: Path, n: int = 7, k: int = 3) -> Path:
    """n items in order, cut into consecutive batches of at most k, with `pending` after each read."""
    n = max(1, int(n))
    k = max(1, int(k))
    faces = [BLUE, ORANGE, GREEN, PURPLE]
    hatches = ["//", "..", "xx", "\\\\"]
    fig, ax = plt.subplots(figsize=(max(9.0, 1.25 * n + 2.5), 4.8))
    for i in range(n):
        j = i // k
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=faces[j % 4], edgecolor="black", alpha=0.55,
                                   hatch=hatches[j % 4], linewidth=1.2))
        ax.text(i + 0.5, 0.5, f"x{i}", ha="center", va="center", fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.text(i + 0.5, -0.22, f"index {i}", ha="center", va="top", fontsize=9)
        held = (i % k) + 1
        full = held == k
        ax.text(i + 0.5, 1.28, f"pending\nholds {held}", ha="center", va="bottom", fontsize=9,
                color=RED if full else "black", fontweight="bold" if full else "normal")
        if full:
            ax.text(i + 0.5, 2.02, "full: yield", ha="center", va="bottom", fontsize=9, color=RED,
                    fontweight="bold")
    batches = (n + k - 1) // k
    for j in range(batches):
        lo, hi = j * k, min((j + 1) * k, n)
        ax.annotate("", xy=(lo + 0.05, -0.75), xytext=(hi - 0.05, -0.75),
                    arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.3))
        note = "" if hi - lo == k else " (short)"
        ax.text((lo + hi) / 2, -0.9, f"batch {j}: {hi - lo} item{'s' if hi - lo != 1 else ''}{note}\n"
                                     f"indices {lo} to {hi - 1}", ha="center", va="top", fontsize=10)
    if n % k:
        ax.text(n - 0.5, 2.02, "source ends:\nyield the rest", ha="center", va="bottom", fontsize=9, color=RED,
                fontweight="bold")
    ax.annotate("", xy=(n + 0.1, 2.75), xytext=(-0.1, 2.75),
                arrowprops=dict(arrowstyle="-|>", color=GREY, linewidth=1.3))
    ax.text(n / 2, 2.82, "order in which the source gives its items", ha="center", va="bottom", fontsize=10,
            color=GREY)
    q, r = divmod(n, k)
    ax.set_xlim(-0.6, n + 0.6)
    ax.set_ylim(-1.75, 3.25)
    _bare(ax)
    ax.set_title(f"n = {n} items, batch size k = {k}:  {n} = {q} x {k} + {r},  so {batches} batch"
                 f"{'es' if batches != 1 else ''}; batch j holds indices j*k up to min((j+1)*k, n) - 1",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _epoch_exhaustion(plt, path: Path, records: int = 5, epochs: int = 3) -> Path:
    """Records seen in each epoch: one iterator reused against a new iterator per epoch."""
    import numpy as np

    records = max(1, int(records))
    epochs = max(1, int(epochs))
    reused = [records] + [0] * (epochs - 1)
    fresh = [records] * epochs
    x = np.arange(epochs)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    a = ax.bar(x - 0.2, reused, width=0.38, color=RED, hatch="//", edgecolor="black",
               label="one iterator made before the epoch loop (bug)")
    b = ax.bar(x + 0.2, fresh, width=0.38, color=BLUE, hatch="..", edgecolor="black",
               label="a new iterator made inside the epoch loop (repair)")
    for bars in (a, b):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, str(int(bar.get_height())),
                    ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"epoch {e}" for e in range(epochs)], fontsize=11)
    ax.set_ylabel("records the loop body saw", fontsize=11)
    ax.set_xlabel("pass over the data", fontsize=11)
    ax.set_ylim(0, records * 1.55)
    ax.legend(loc="upper right", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("An exhausted iterator gives later epochs nothing, and raises no error", fontsize=12)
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
        _iterable_vs_iterator(plt, outdir / "059_iterable_vs_iterator.png"),
        _generator_timeline(plt, outdir / "059_generator_timeline.png"),
        _batching_partition(plt, outdir / "059_batching_partition.png"),
        _epoch_exhaustion(plt, outdir / "059_epoch_exhaustion.png"),
    ]
