"""fH002.py -- figures for harness lesson 002 (persistence, retries and idempotent effects).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Importing this file
does nothing. When run as a script it writes the tracked copies into prereq/figures/.
Colours are from the Okabe-Ito colour-blind-safe set, and every colour difference is repeated by a line
style, a hatch pattern, a marker shape or a text label.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"
PALE = "#F2F2F2"


def _box(ax, x, y, text, w=2.4, h=0.9, face=PALE, hatch=None, fontsize=10.5, bold=True, edge="black", ls="-"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                facecolor=face, edgecolor=edge, linewidth=1.5, hatch=hatch, linestyle=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold else "normal",
            bbox=dict(facecolor=face, edgecolor="none", pad=1.5) if hatch else None)


def _arrow(ax, start, end, color="black", style="-", rad=0.0, lw=1.8):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=color, linewidth=lw,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def uncertainty_window(plt, path: Path) -> Path:
    """The four ordinary (journal, tool) pairs and what a restart sees after a crash in each gap."""
    fig, ax = plt.subplots(figsize=(12, 5.4))
    pairs = ["(absent,\nno effect)", "(pending,\nno effect)", "(pending,\none effect)", "(completed,\none effect)"]
    steps = ["commit intent", "commit tool", "save receipt"]
    xs = [1.3, 4.7, 8.1, 11.5]
    for i, (x, text) in enumerate(zip(xs, pairs)):
        window = i == 2
        _box(ax, x, 3.4, text, w=2.2, h=1.1, face="#FBE3D6" if window else PALE, hatch="//" if window else None)
        if i < 3:
            _arrow(ax, (x + 1.15, 3.4), (xs[i + 1] - 1.15, 3.4), color=BLUE)
            ax.text((x + xs[i + 1]) / 2, 4.1, steps[i], ha="center", va="bottom", fontsize=10.5, color=BLUE)
    seen = ["restart sees: no request\n(nothing to resume)", "restart sees: pending\n(the effect did NOT happen)",
            "restart sees: pending\n(the effect DID happen)", "restart sees: completed\n(nothing to do)"]
    for x, text in zip(xs, seen):
        ax.plot([x, x], [2.8, 2.05], color=GREY, linestyle=":", linewidth=1.4)
        ax.plot([x], [1.95], marker="X", markersize=12, color=GREY)
        ax.text(x, 1.35, text, ha="center", va="center", fontsize=9.5)
    ax.annotate("", xy=(4.7, 0.55), xytext=(8.1, 0.55), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.6))
    ax.text(6.4, 0.2, "the same journal entry, two different realities: only the tool's keyed record tells them apart",
            ha="center", va="center", fontsize=10.5, color=RED)
    ax.text(6.4, 4.75, "X = crash here. The hatched pair is normal on every call; a crash only makes it visible.",
            ha="center", va="center", fontsize=10.5)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(-0.1, 5.1)
    ax.axis("off")
    ax.set_title("The ordinary path through (journal, tool) states, and what a restart sees after a crash",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def double_charge(plt, path: Path) -> Path:
    """Two sequence diagrams: a retry after a lost reply, without and with an idempotency key."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    for ax, keyed in zip(axes, (False, True)):
        c, t = 1.0, 5.0
        for x, name in ((c, "coordinator"), (t, "tool + counter")):
            ax.plot([x, x], [0.4, 6.0], color=GREY, linewidth=1.2)
            ax.text(x, 6.35, name, ha="center", fontsize=11, fontweight="bold",
                    bbox=dict(facecolor=PALE, edgecolor="black", boxstyle="round,pad=0.3"))
        rows = []
        if keyed:
            ax.text(c - 0.15, 5.6, "journal: key pay_A,\namount 7 (stored first)", ha="right", va="center",
                    fontsize=9.5, color=PURPLE)
        lbl = "apply(pay_A, 7)" if keyed else "add 7"
        _arrow(ax, (c, 5.1), (t, 5.1), color=BLUE)
        ax.text(3.0, 5.2, "attempt 1: " + lbl, ha="center", va="bottom", fontsize=10)
        ax.text(t + 0.15, 4.75, "counter 0 -> 7" + ("\nledger[pay_A] = (7, 7)" if keyed else ""), ha="left",
                va="center", fontsize=9.5)
        _arrow(ax, (t, 4.2), (3.2, 4.2), color=RED, style="--")
        ax.plot([3.05], [4.2], marker="X", markersize=13, color=RED)
        ax.text(3.0, 3.85, "reply lost", ha="center", fontsize=10, color=RED)
        ax.text(c - 0.15, 3.35, "no reply:\nretry", ha="right", va="center", fontsize=9.5)
        _arrow(ax, (c, 2.9), (t, 2.9), color=BLUE)
        ax.text(3.0, 3.0, "attempt 2: " + lbl, ha="center", va="bottom", fontsize=10)
        if keyed:
            ax.text(t + 0.15, 2.55, "key seen: no change,\nreturn receipt 7", ha="left", va="center", fontsize=9.5,
                    color=GREEN)
        else:
            ax.text(t + 0.15, 2.55, "counter 7 -> 14\n(second effect)", ha="left", va="center", fontsize=9.5,
                    color=RED)
        _arrow(ax, (t, 2.0), (c, 2.0), color=GREEN)
        ax.text(3.0, 2.1, "reply: balance_after " + ("7" if keyed else "14"), ha="center", va="bottom", fontsize=10)
        verdict = "counter = 7: one effect" if keyed else "counter = 14: charged twice"
        ax.text(3.0, 0.9, verdict, ha="center", fontsize=12, fontweight="bold", color=GREEN if keyed else RED,
                bbox=dict(facecolor="#DCEFE8" if keyed else "#FBE3D6", edgecolor="none", pad=4))
        ax.set_xlim(-1.6, 8.3)
        ax.set_ylim(0.3, 6.7)
        ax.axis("off")
        ax.set_title("with an idempotency key" if keyed else "without a key", fontsize=12)
    fig.suptitle("A retry after a lost reply: the effect runs twice unless the receiver recognises the key",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def torn_write(plt, path: Path) -> Path:
    """What state.json holds at each moment, for a plain write and for the atomic pattern, with a crash midway."""
    fig, ax = plt.subplots(figsize=(12, 5.0))
    plain = [("old state\n(complete)", PALE, None), ("empty\n(open 'w')", "#FBE3D6", "xx"),
             ("half of\nthe new text", "#FBE3D6", "xx"), ("CRASH:\ntorn file", "#FBE3D6", "xx")]
    atomic = [("old state\n(complete)", PALE, None), ("old state\n(tmp being written)", PALE, None),
              ("old state\n(tmp flushed, fsynced)", PALE, None), ("new state\n(os.replace)", "#DCEFE8", "//")]
    xs = [1.5, 4.4, 7.3, 10.2]
    for row, (label, y, cells) in enumerate([("plain write", 3.4, plain), ("atomic pattern", 1.3, atomic)]):
        ax.text(-0.2, y, label, ha="right", va="center", fontsize=11, fontweight="bold")
        for i, (x, (text, face, hatch)) in enumerate(zip(xs, cells)):
            _box(ax, x, y, text, w=2.5, h=1.1, face=face, hatch=hatch, fontsize=10)
            if i < 3:
                _arrow(ax, (x + 1.27, y), (xs[i + 1] - 1.27, y), color=GREY)
    ax.text(5.85, 4.45, "plain write: from the moment the file is opened with 'w', no complete state exists on disk",
            ha="center", fontsize=10.5, color=RED)
    ax.text(5.85, 0.25, "one writer: state.json holds the old complete state until os.replace publishes the complete new state", ha="center", fontsize=10.5, color=GREEN)
    ax.set_xlim(-2.4, 11.8)
    ax.set_ylim(-0.1, 4.9)
    ax.axis("off")
    ax.set_title("One writer, no outside edits: replace a complete temporary file to avoid a torn target",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def backoff(plt, path: Path, base: float = 0.5, max_delay: float = 8.0, seed: int = 2026, attempts: int = 5,
            budget: float = 5.0) -> Path:
    """Caps of exponential backoff, the seeded full-jitter waits, and the running total against a time budget."""
    import random
    rng = random.Random(seed)
    caps = [min(max_delay, base * 2 ** a) for a in range(attempts)]
    waits = [rng.uniform(0, cap) for cap in caps]
    totals = [sum(waits[: i + 1]) for i in range(attempts)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))
    xs = list(range(attempts))
    ax1.bar(xs, caps, color="white", edgecolor=BLUE, hatch="//", linewidth=1.5,
            label="cap = min(max_delay, base * 2**attempt)")
    ax1.plot(xs, waits, linestyle="none", marker="D", markersize=9, color=ORANGE,
             label=f"wait = uniform(0, cap), Random({seed})")
    for x, cap, w in zip(xs, caps, waits):
        ax1.text(x, cap + 0.15, f"{cap:g}", ha="center", fontsize=10, color=BLUE)
        ax1.text(x + 0.12, w, f"{w:.3f}", ha="left", va="center", fontsize=9.5, color="black")
    ax1.set_xticks(xs)
    ax1.set_xlabel("attempt number (0 = the wait after the first failure)")
    ax1.set_ylabel("seconds")
    ax1.set_ylim(0, max(caps) * 1.25)
    ax1.legend(loc="upper left", fontsize=9.5)
    ax1.set_title("The cap doubles; the wait is a random point below it", fontsize=11.5)
    ax2.step([0] + [x + 1 for x in xs], [0] + totals, where="post", color=ORANGE, linewidth=2,
             label="total waited (full jitter)")
    ax2.step([0] + [x + 1 for x in xs], [0] + [sum(caps[: i + 1]) for i in xs], where="post", color=BLUE,
             linestyle="--", linewidth=2, label="total if every wait hit its cap")
    ax2.axhline(budget, color=RED, linestyle=":", linewidth=1.8, label=f"time budget {budget:g} s")
    ax2.set_xlabel("number of waits so far")
    ax2.set_ylabel("seconds since the first failure")
    ax2.legend(loc="upper left", fontsize=9.5)
    ax2.set_title("A total time budget stops the loop before the caps add up", fontsize=11.5)
    fig.suptitle(f"Exponential backoff with full jitter: base {base:g} s, max_delay {max_delay:g} s", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def jitter_herd(plt, path: Path, clients: int = 100, retries: int = 4, base: float = 0.5, max_delay: float = 8.0,
                window: float = 0.1, seed: int = 0) -> Path:
    """Retries per fixed time bin for many clients that failed together: no jitter against full jitter."""
    import random
    from collections import Counter
    rng = random.Random(seed)

    def times(jitter):
        out = []
        for _ in range(clients):
            t = 0.0
            for attempt in range(retries):
                cap = min(max_delay, base * 2 ** attempt)
                t += rng.uniform(0, cap) if jitter else cap
                out.append(t)
        return out

    no_jitter, full = times(False), times(True)
    fig, ax = plt.subplots(figsize=(11, 5.0))
    end = max(max(no_jitter), max(full)) + window
    bins = [i * window for i in range(int(end / window) + 2)]
    ax.hist(full, bins=bins, color=ORANGE, edgecolor="black", linewidth=0.4, label="full jitter")
    counts = Counter(no_jitter)
    ax.vlines(list(counts), 0, list(counts.values()), color=BLUE, linewidth=3, linestyle="-",
              label="no jitter (all clients together)")
    ax.plot(list(counts), list(counts.values()), linestyle="none", marker="^", markersize=10, color=BLUE)
    peak = max(Counter(int(t / window) for t in full).values())
    ax.axhline(peak, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(max(no_jitter) - 0.15, peak + 2, f"busiest fixed {window:g} s bin with jitter: {peak}", ha="right", fontsize=10, color=GREY)
    ax.set_xlabel("seconds after the shared failure")
    ax.set_ylabel(f"retries sent in each fixed {window:g} s bin")
    ax.legend(loc="upper left", bbox_to_anchor=(0.58, 0.8), fontsize=10)
    ax.set_title(f"{clients} clients fail at once: without jitter every retry wave hits the server together",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def delivery(plt, path: Path) -> Path:
    """Effect counts for three delivery policies in four worlds."""
    import numpy as np
    worlds = ["ok", "request lost,\nthen ok", "reply lost,\nthen ok", "reply lost twice,\nthen ok"]
    policies = ["send once", "retry until\nsuccessful reply", "retry until success\n+ idempotency key"]
    effects = np.array([[1, 1, 1], [0, 1, 1], [1, 2, 1], [1, 3, 1]])
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for i in range(len(worlds)):
        for j in range(len(policies)):
            e = effects[i, j]
            face, hatch, word = (("#DCEFE8", "//", "once") if e == 1 else ("#FBE3D6", "xx", "lost") if e == 0
                                 else ("#FDEBC8", "..", "duplicated"))
            ax.add_patch(plt.Rectangle((j, len(worlds) - 1 - i), 1, 1, facecolor=face, edgecolor="black",
                                       hatch=hatch, linewidth=1))
            ax.text(j + 0.5, len(worlds) - 1 - i + 0.5, f"{e} effect{'s' if e != 1 else ''}\n({word})",
                    ha="center", va="center", fontsize=11, fontweight="bold",
                    bbox=dict(facecolor=face, edgecolor="none", pad=2))
    ax.set_xticks([j + 0.5 for j in range(len(policies))], policies, fontsize=10.5)
    ax.set_yticks([len(worlds) - 1 - i + 0.5 for i in range(len(worlds))], worlds, fontsize=10.5)
    ax.set_xlim(0, len(policies))
    ax.set_ylim(0, len(worlds))
    ax.xaxis.tick_top()
    ax.set_ylabel("what the network did", fontsize=11)
    ax.set_title("Effect counts: network loses requests or replies, never duplicates; replies confirm success",
                 fontsize=11.5, pad=14)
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
        uncertainty_window(plt, outdir / "H002_uncertainty_window.png"),
        double_charge(plt, outdir / "H002_double_charge.png"),
        delivery(plt, outdir / "H002_delivery.png"),
        torn_write(plt, outdir / "H002_torn_write.png"),
        backoff(plt, outdir / "H002_backoff.png"),
        jitter_herd(plt, outdir / "H002_jitter_herd.png"),
    ]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
