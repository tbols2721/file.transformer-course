"""f036.py -- figures for prereq lesson 036 (files, schemas and reproducible data validation).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style, a marker shape or a text label.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
PALE = "#F2F2F2"


def _show(character: str) -> str:
    return "\\n" if character == "\n" else character


def _text_bytes(plt, path: Path, text: str = "café\n", wrong_encoding: str = "latin-1") -> Path:
    """Characters, their code points, the UTF-8 bytes on disk, and the same bytes decoded wrongly."""
    from matplotlib.patches import Rectangle

    data = text.encode("utf-8")
    wrong = data.decode(wrong_encoding)
    n = len(data)
    fig, ax = plt.subplots(figsize=(max(9.5, 1.25 * n + 3.5), 5.4))
    w, h = 1.0, 0.7
    x0 = 3.0
    rows_y = {"chars": 3.6, "points": 2.7, "bytes": 1.5, "wrong": 0.3}
    position = 0
    for character in text:
        encoded = character.encode("utf-8")
        width = len(encoded) * w
        x = x0 + position * w
        multi = len(encoded) > 1
        face = "#FCEBC4" if multi else PALE
        hatch = "//" if multi else None
        ax.add_patch(Rectangle((x, rows_y["chars"]), width, h, facecolor=face, edgecolor="black", hatch=hatch))
        ax.text(x + width / 2, rows_y["chars"] + h / 2, _show(character), ha="center", va="center", fontsize=14,
                bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
        ax.add_patch(Rectangle((x, rows_y["points"]), width, h, facecolor=face, edgecolor="black", hatch=hatch))
        ax.text(x + width / 2, rows_y["points"] + h / 2, str(ord(character)), ha="center", va="center", fontsize=11,
                bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
        for k, byte in enumerate(encoded):
            ax.add_patch(Rectangle((x + k * w, rows_y["bytes"]), w, h, facecolor=face, edgecolor="black", hatch=hatch))
            ax.text(x + k * w + w / 2, rows_y["bytes"] + h / 2, f"{byte}\n0x{byte:02X}", ha="center", va="center",
                    fontsize=9.5, bbox=dict(facecolor=face, edgecolor="none", pad=1.2))
        position += len(encoded)
    for k, character in enumerate(wrong):
        same = k < len(data) and data[k] < 128
        face = PALE if same else "#F8D4C4"
        ax.add_patch(Rectangle((x0 + k * w, rows_y["wrong"]), w, h, facecolor=face, edgecolor="black",
                               hatch=None if same else "xx"))
        ax.text(x0 + k * w + w / 2, rows_y["wrong"] + h / 2, _show(character), ha="center", va="center", fontsize=14,
                bbox=dict(facecolor=face, edgecolor="none", pad=1.5))
    labels = {"chars": f"text: {len(text)} characters", "points": "code point of each character",
              "bytes": f"UTF-8 bytes on disk: {n} bytes", "wrong": f"the same bytes read as {wrong_encoding}"}
    for key, label in labels.items():
        ax.text(x0 - 0.2, rows_y[key] + h / 2, label, ha="right", va="center", fontsize=10.5)
    mid = x0 + n * w + 0.25
    ax.annotate("", xy=(mid, rows_y["bytes"] + h / 2), xytext=(mid, rows_y["points"] + h / 2),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=2))
    ax.text(mid + 0.12, (rows_y["bytes"] + rows_y["points"] + h) / 2, "encode\n(write)", fontsize=10, color=BLUE,
            va="center")
    ax.annotate("", xy=(mid, rows_y["wrong"] + h / 2), xytext=(mid, rows_y["bytes"] + h / 2),
                arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=2, linestyle="--"))
    ax.text(mid + 0.12, (rows_y["wrong"] + rows_y["bytes"] + h) / 2, "decode with the\nwrong encoding", fontsize=10,
            color=RED, va="center")
    ax.set_xlim(-0.6, x0 + n * w + 2.4)
    ax.set_ylim(-0.1, 4.9)
    ax.axis("off")
    ax.set_title("Text is characters; a file holds bytes; the encoding is the rule between them\n"
                 "(striped: one character stored as two bytes; crossed: wrong characters, no error raised)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pipeline_gates(plt, path: Path) -> Path:
    """Five stages from bytes to report, with one input that each stage rejects and how."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    stages = [
        ("1. acquire bytes", "open the path", "path does not exist", "FileNotFoundError"),
        ("2. decode", "bytes to text\n(encoding)", "byte 0xE9 is not\nvalid UTF-8", "UnicodeDecodeError"),
        ("3. parse", "text to objects\n(csv, json)", "{\"schema\": 1,}", "JSONDecodeError"),
        ("4. validate", "objects against\nthe schema", "seconds = nan", "ValueError:\ninvalid seconds"),
        ("5. compute\nand report", "total, count,\nmean, exclusions", "1e308 + 1e308", "ValueError:\ntotal must be finite"),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    bw, bh, gap = 2.1, 1.25, 0.45
    for i, (name, does, example, error) in enumerate(stages):
        x = 0.3 + i * (bw + gap)
        ax.add_patch(Rectangle((x, 3.0), bw, bh, facecolor="#CFE8F7", edgecolor="black", linewidth=1.4))
        ax.text(x + bw / 2, 3.0 + bh * 0.70, name, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + bw / 2, 3.0 + bh * 0.27, does, ha="center", va="center", fontsize=9.5)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + bw, 3.0 + bh / 2), (x + bw + gap, 3.0 + bh / 2), arrowstyle="-|>",
                                         mutation_scale=16, color=BLUE, linewidth=2))
        ax.add_patch(FancyArrowPatch((x + bw / 2, 3.0), (x + bw / 2, 2.25), arrowstyle="-|>", mutation_scale=16,
                                     color=RED, linewidth=2, linestyle="--"))
        ax.add_patch(Rectangle((x, 0.55), bw, 1.7, facecolor="#FBE3D6", edgecolor="black", linewidth=1.0,
                               hatch=".."))
        ax.text(x + bw / 2, 1.78, "rejects, for example:", ha="center", va="center", fontsize=9,
                bbox=dict(facecolor="#FBE3D6", edgecolor="none", pad=1.2))
        ax.text(x + bw / 2, 1.38, example, ha="center", va="center", fontsize=9.5, family="monospace",
                bbox=dict(facecolor="#FBE3D6", edgecolor="none", pad=1.2))
        ax.text(x + bw / 2, 0.88, error, ha="center", va="center", fontsize=9.5, color=RED, fontweight="bold",
                bbox=dict(facecolor="#FBE3D6", edgecolor="none", pad=1.2))
    ax.text(0.3, 4.6, "solid arrows: data that passed the stage      dashed arrows: data the stage refuses",
            fontsize=10, va="center")
    ax.set_xlim(0, 0.3 + len(stages) * (bw + gap))
    ax.set_ylim(0.3, 4.9)
    ax.axis("off")
    ax.set_title("Each stage asks a different question, and passing one stage says nothing about the next",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _csv_split(plt, path: Path, line: str = 'r7,"Lee, Ana",2.5') -> Path:
    """One CSV line cut in two ways: at every comma, and by the csv module."""
    from matplotlib.patches import Rectangle

    naive = line.split(",")
    parsed = next(csv.reader([line]))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    char_w = 0.36

    def draw(fields, y, colour, hatch, label):
        ax.text(0.2, y + 1.05, label, fontsize=11, ha="left", va="center")
        x = 0.2
        for k, field in enumerate(fields):
            width = max(len(field), 2) * char_w + 0.3
            ax.add_patch(Rectangle((x, y), width, 0.7, facecolor=colour, edgecolor="black", hatch=hatch, alpha=0.55))
            ax.text(x + width / 2, y + 0.35, field, ha="center", va="center", fontsize=12, family="monospace",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            ax.text(x + width / 2, y - 0.22, f"field {k + 1}", ha="center", va="center", fontsize=9, color=GREY)
            x += width + 0.25

    ax.text(0.2, 4.05, "the line in the file:", fontsize=11, va="center")
    ax.text(3.2, 4.05, line, fontsize=13, family="monospace", va="center",
            bbox=dict(facecolor=PALE, edgecolor="black", pad=4))
    draw(naive, 2.2, ORANGE, "xx", f"line.split(\",\") gives {len(naive)} fields (the quotation marks are kept, the name is cut in two)")
    draw(parsed, 0.4, GREEN, "//", f"csv.reader gives {len(parsed)} fields (the quoted comma is data)")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-0.1, 4.6)
    ax.axis("off")
    ax.set_title("A comma inside quotation marks is part of a field, not a separator", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dropped_rows(plt, path: Path, limit: float = 30.0, seed: int = 20261208, count: int = 2000) -> Path:
    """A long-tailed set of durations; the runs above the limit are the ones a silent drop removes."""
    random.seed(seed)
    durations = [random.expovariate(1 / 10) for _ in range(count)]
    kept = [d for d in durations if d <= limit]
    dropped = [d for d in durations if d > limit]
    true_mean = math.fsum(durations) / len(durations)
    kept_mean = math.fsum(kept) / len(kept)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    top = max(durations)
    bins = [2.5 * k for k in range(int(top / 2.5) + 2)]
    ax.hist(kept, bins=bins, color=BLUE, alpha=0.75, edgecolor="black", linewidth=0.4,
            label=f"kept: {len(kept)} runs at or below {limit:g} s")
    ax.hist(dropped, bins=bins, color=ORANGE, alpha=0.9, edgecolor="black", linewidth=0.4, hatch="//",
            label=f"logged as 'timeout' and dropped: {len(dropped)} runs")
    ax.axvline(true_mean, color="black", linewidth=2, linestyle="-", label=f"true mean of all runs: {true_mean:.2f} s")
    ax.axvline(kept_mean, color=RED, linewidth=2, linestyle="--",
               label=f"mean after the silent drop: {kept_mean:.2f} s")
    ax.axvline(limit, color=GREY, linewidth=1.2, linestyle=":")
    ax.text(limit + 0.6, ax.get_ylim()[1] * 0.55, f"limit {limit:g} s", fontsize=10, color=GREY)
    ax.set_xlabel("duration of a run (seconds)", fontsize=11)
    ax.set_ylabel("number of runs", fontsize=11)
    ax.set_title("Dropping the rows that failed to parse removes the longest runs and lowers the mean", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _uint8_wrap(plt, path: Path, most: int = 600, marked: int = 300) -> Path:
    """The value stored when a whole number is cast to an 8-bit unsigned integer."""
    xs = list(range(most + 1))
    stored = [x % 256 for x in xs]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(xs, xs, color=GREY, linestyle=":", linewidth=1.5, label="what was meant: stored = true value")
    for start in range(0, most + 1, 256):
        seg = [x for x in xs if start <= x < start + 256]
        ax.plot(seg, [x % 256 for x in seg], color=BLUE if start == 0 else RED, linewidth=2.5,
                linestyle="-" if start == 0 else "--",
                label=("0 to 255: stored correctly" if start == 0 else ("256 and above: wraps around" if start == 256 else None)))
    ax.plot([marked], [stored[marked]], marker="X", markersize=13, color=RED)
    ax.annotate(f"true id {marked}\nstored as {stored[marked]}", xy=(marked, stored[marked]),
                xytext=(marked + 40, stored[marked] + 150), fontsize=10, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.axhline(255, color=GREY, linewidth=1, linestyle="-.")
    ax.text(5, 262, "255: the largest value 8 bits can hold", fontsize=9.5, color=GREY)
    ax.set_xlabel("true token id (a whole number)", fontsize=11)
    ax.set_ylabel("value after .astype(np.uint8)", fontsize=11)
    ax.set_ylim(-15, 450)
    ax.set_title("Narrowing an integer array with .astype(np.uint8) wraps out-of-range values", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)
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
        _text_bytes(plt, outdir / "036_text_bytes.png"),
        _pipeline_gates(plt, outdir / "036_pipeline_gates.png"),
        _csv_split(plt, outdir / "036_csv_split.png"),
        _dropped_rows(plt, outdir / "036_dropped_rows.png"),
        _uint8_wrap(plt, outdir / "036_uint8_wrap.png"),
    ]
