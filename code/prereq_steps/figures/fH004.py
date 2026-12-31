"""fH004.py -- figures for harness lesson 004 (real models, tool calls and transport evidence).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Importing this file
does nothing. When run as a script it writes the tracked copies into prereq/figures/.

Colours are from the Okabe-Ito colour-blind-safe set; every colour difference is repeated by a line
style, a marker, a hatch or a text label.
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


def _arrow(ax, start, end, color="black", style="-", text=None, text_xy=None, size=10, ha="center"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=color, linewidth=1.8,
                                 linestyle=style))
    if text:
        x, y = text_xy if text_xy else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(x, y, text, fontsize=size, color=color, ha=ha, va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def round_trip(plt, path: Path) -> Path:
    """Sequence diagram of one tool-call round trip: harness, model service (stand-in) and the local tool."""
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("One round trip: the model proposes, the harness checks and runs, the result goes back by call_id",
                 fontsize=12, fontweight="bold")
    lanes = [(2.0, "model service\n(here: a scripted stand-in\non 127.0.0.1)"), (6.0, "harness\n(your program)"),
             (10.0, "local tool\n(add)")]
    for x, label in lanes:
        ax.text(x, 9.35, label, ha="center", va="center", fontsize=10.5, fontweight="bold",
                bbox=dict(facecolor=PALE, edgecolor="black", boxstyle="round,pad=0.4"))
        ax.plot([x, x], [0.4, 8.6], color=GREY, linestyle=":", linewidth=1.5)
    steps = [
        (8.0, 6.0, 2.0, BLUE, "-", "1. request: model, input [user message], tools [add]"),
        (7.0, 2.0, 6.0, ORANGE, "--", "2. reply: function_call  call_id=c7  name=add  arguments='{\"a\":17,\"b\":25}'"),
        (5.9, 6.0, 10.0, BLUE, "-", "3. validate name, id, inner JSON; then run add(17, 25)"),
        (5.0, 10.0, 6.0, ORANGE, "--", "4. local result {\"sum\": 42}"),
        (3.9, 6.0, 2.0, BLUE, "-", "5. request: input [user, the function_call item, function_call_output c7]"),
        (2.8, 2.0, 6.0, ORANGE, "--", "6. reply: message 'The sum is 42.'  -> classify, stop"),
    ]
    for y, x0, x1, color, style, text in steps:
        _arrow(ax, (x0, y), (x1, y), color=color, style=style)
        tx = (x0 + x1) / 2
        ax.text(tx, y + 0.32, text, ha="center", va="bottom", fontsize=9.5, color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(6.0, 1.6, "harness-side checks between arrows: validate before running; keep the model's call item;\n"
            "the result names the call it answers (c7); a final message is still checked against the task",
            ha="center", fontsize=9.5, color=GREEN)
    ax.text(0.2, 0.15, "Solid blue arrows: sent by the harness. Dashed orange arrows: replies coming back to it.",
            fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def two_level_json(plt, path: Path) -> Path:
    """Nested boxes: HTTP body -> JSON object -> output item -> arguments string -> inner JSON object."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("Two parses: json.loads(body) gives an item whose arguments are still a STRING",
                 fontsize=12, fontweight="bold")
    layers = [
        (0.3, 0.3, 10.4, 5.2, PALE, None, "HTTP body: bytes  ->  json.loads #1  ->  dict"),
        (0.8, 0.7, 9.4, 4.0, "#E8F1FA", None, "reply['output'][0]: one output item (a dict)"),
        (1.3, 1.1, 8.4, 2.6, "#FFF1CC", "//", "item['arguments']: a str  '{\"a\":17,\"b\":25}'  (JSON text, not yet an object)"),
        (1.8, 1.5, 7.4, 1.2, "#DCEFE8", None, "json.loads #2 + checks  ->  {'a': 17, 'b': 25}  (type(x) is int, exact field set)"),
    ]
    for x, y, w, h, face, hatch, label in layers:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=face,
                                    edgecolor="black", linewidth=1.4, hatch=hatch))
        ax.text(x + 0.15, y + h - 0.25, label, fontsize=10.5, va="top", ha="left",
                bbox=dict(facecolor=face, edgecolor="none", pad=1.0))
    ax.text(5.5, 4.05, "other fields of the item: type='function_call', id='fc_001', call_id='c7', name='add'",
            fontsize=9.5, ha="center", family="monospace")
    ax.text(0.3, 0.02, "Striped box: the point where a program that parsed only once still holds text. "
            "Each inner box is reached by one more step.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def sse_wire(plt, path: Path, cut_line: int = 4) -> Path:
    """The wire format line by line, with event boundaries marked and the line where the /cut run stopped."""
    lines = [": a comment line, ignored", 'data: {"delta": "The sum "}', "", 'data: {"delta": "is "}', "",
             'data: {"delta":', 'data:  "42."}', "", "data: [DONE]", ""]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(-1.4, len(lines) + 0.9)
    ax.axis("off")
    ax.set_title("Server-sent events: 'data:' lines collect; a blank line dispatches; a cut stream loses its last event",
                 fontsize=11.5, fontweight="bold")
    event = 1
    for i, line in enumerate(lines):
        y = len(lines) - i
        if line.startswith(":"):
            kind, color, marker = "comment: ignore", GREY, "x"
        elif line.startswith("data:"):
            kind, color, marker = f"data line of event {event}", BLUE, "o"
        else:
            kind, color, marker = f"blank line: dispatch event {event}", GREEN, "s"
            event += 1
        lost = i + 1 > cut_line
        if lost:
            kind, color = kind + "  (never arrived)", "#BBBBBB"
        elif i + 1 == cut_line:
            kind = kind + "  (cut inside this line)"
        shown = line if line else "(empty line)"
        ax.text(0.3, y, f"{i + 1:2}", fontsize=10, color=GREY, va="center", family="monospace")
        ax.text(0.9, y, shown, fontsize=11, va="center", family="monospace",
                color="#BBBBBB" if lost or not line else "black")
        ax.plot(6.3, y, marker=marker, color=color, markersize=9)
        ax.text(6.6, y, kind, fontsize=10, va="center", color=color)
    y_cut = len(lines) - cut_line + 0.5
    ax.plot([0.2, 10.8], [y_cut, y_cut], color=RED, linestyle="--", linewidth=2)
    ax.text(0.3, -0.35, f"Red dashed line: in the /cut run the connection closed inside line {cut_line}. Its event never "
            "got a blank line,\nso it is discarded and the stream is INCOMPLETE. Grey lines never arrived.",
            fontsize=10, color=RED, va="center")
    ax.text(0.3, -1.2, "Circle: data line. Square: blank line that ends an event. Cross: comment.", fontsize=9.5,
            va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def backoff(plt, path: Path, base: float = 0.5, cap: float = 8.0, seed: int = 0, samples: int = 30) -> Path:
    """Capped exponential ceilings and full-jitter samples for attempts 0..6."""
    import random
    rng = random.Random(seed)
    attempts = list(range(7))
    ceilings = [min(cap, base * 2 ** a) for a in attempts]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for a, c in zip(attempts, ceilings):
        ys = [rng.uniform(0, c) for _ in range(samples)]
        ax.plot([a + (k - samples / 2) * 0.008 for k in range(samples)], ys, "o", color=BLUE, alpha=0.45,
                markersize=4)
    ax.plot(attempts, ceilings, color=ORANGE, linestyle="--", marker="s", linewidth=2.2,
            label=f"ceiling min({cap:g}, {base:g} * 2^attempt)")
    ax.plot(attempts, [base * 2 ** a for a in attempts], color=GREY, linestyle=":", linewidth=1.8,
            label="uncapped base * 2^attempt")
    ax.plot([], [], "o", color=BLUE, alpha=0.6, label=f"full-jitter waits: uniform(0, ceiling), {samples} per attempt")
    ax.set_ylim(0, cap * 2.2)
    ax.set_xlabel("attempt number (0 = the wait after the first failure)", fontsize=11)
    ax.set_ylabel("wait before the next attempt (seconds)", fontsize=11)
    ax.set_title("Backoff: the ceiling doubles until the cap; jitter spreads clients over [0, ceiling]",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def timeouts(plt, path: Path, timeout: float = 0.5, gap: float = 0.3, n_bytes: int = 6) -> Path:
    """A per-operation timeout restarts at every byte: a trickling server never trips it."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True)
    end_silent = 1.5
    ax = axes[0]
    ax.set_title(f"Silent server: one wait longer than the timeout ({timeout:g} s) -> TimeoutError",
                 fontsize=11)
    ax.barh(0, timeout, left=0, height=0.4, color=RED, hatch="//", edgecolor="black")
    ax.text(timeout + 0.05, 0, f"read gives up at {timeout:g} s", va="center", fontsize=10)
    ax.barh(0, end_silent - timeout, left=timeout, height=0.4, color=PALE, edgecolor=GREY, linestyle=":")
    ax.set_yticks([])
    ax = axes[1]
    ax.set_title(f"Trickling server: a byte every {gap:g} s; each wait < {timeout:g} s, so no timeout; "
                 f"total {gap * n_bytes:.1f} s", fontsize=11)
    for k in range(n_bytes):
        ax.barh(0, gap, left=k * gap, height=0.4, color=GREEN if k % 2 == 0 else "#7FD3BC", edgecolor="black")
        ax.plot((k + 1) * gap, 0.32, marker="v", color="black")
    ax.text(n_bytes * gap + 0.05, 0, "complete", va="center", fontsize=10)
    ax.axvline(timeout, color=RED, linestyle="--")
    ax.text(timeout + 0.02, -0.38, f"timeout = {timeout:g} s (per wait, not per request)", color=RED, fontsize=9.5,
            ha="left", va="center")
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("seconds since the request was sent", fontsize=11)
    ax.set_xlim(0, max(end_silent, n_bytes * gap) + 0.6)
    fig.suptitle("A socket timeout limits each blocking wait; it is not a deadline for the whole request",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, "Triangles: a byte arrives and the wait restarts. Striped bar: the wait that exceeded the "
             "timeout.", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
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
        round_trip(plt, outdir / "H004_round_trip.png"),
        two_level_json(plt, outdir / "H004_two_level_json.png"),
        sse_wire(plt, outdir / "H004_sse_wire.png"),
        backoff(plt, outdir / "H004_backoff.png"),
        timeouts(plt, outdir / "H004_timeouts.png"),
    ]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
