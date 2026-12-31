"""fH001.py -- figures for harness lesson 001 (state machines, tools and evidence).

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


def _box(ax, x, y, text, w=2.6, h=0.9, face=PALE, hatch=None, lw=1.6, fontsize=12, bold=True):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                                facecolor=face, edgecolor="black", linewidth=lw, hatch=hatch))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold else "normal",
            bbox=dict(facecolor=face, edgecolor="none", pad=2) if hatch else None)


def _arrow(ax, start, end, label, color="black", style="-", rad=0.0, label_xy=None, fontsize=10.5, lw=1.8):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, color=color, linewidth=lw,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        if label_xy is None:
            label_xy = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(*label_xy, label, ha="center", va="center", fontsize=fontsize, color=color,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def door_machine(plt, path: Path) -> Path:
    """Three door states; solid arrows are legal transitions, dashed grey arrows are refused events."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    pos = {"open": (1.6, 2.2), "closed": (5.2, 2.2), "locked": (8.8, 2.2)}
    for name, (x, y) in pos.items():
        _box(ax, x, y, name, w=2.0)
    _arrow(ax, (2.6, 2.45), (4.2, 2.45), "close", color=BLUE, rad=-0.25, label_xy=(3.4, 3.05))
    _arrow(ax, (4.2, 1.95), (2.6, 1.95), "open", color=BLUE, rad=-0.25, label_xy=(3.4, 1.35))
    _arrow(ax, (6.2, 2.45), (7.8, 2.45), "lock", color=BLUE, rad=-0.25, label_xy=(7.0, 3.05))
    _arrow(ax, (7.8, 1.95), (6.2, 1.95), "unlock", color=BLUE, rad=-0.25, label_xy=(7.0, 1.35))
    # refused events: a dashed stub ending in a cross
    for (x, y), label, dy in [(pos["locked"], "open  (refused)", 1.0), (pos["open"], "lock  (refused)", 1.0),
                              (pos["closed"], "kick  (refused)", -1.05)]:
        y0 = y + (0.45 if dy > 0 else -0.45)
        y1 = y0 + dy * 0.75
        ax.plot([x, x], [y0, y1], linestyle="--", color=GREY, linewidth=1.6)
        ax.plot([x], [y1], marker="X", markersize=13, color=GREY)
        ax.text(x, y1 + (0.32 if dy > 0 else -0.32), label, ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(5.2, 4.55, "Solid arrows: the four rows of the table (legal transitions).\n"
            "Dashed lines ending in X: events with no row; step() raises ValueError.",
            ha="center", va="center", fontsize=10.5)
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.1, 5.1)
    ax.axis("off")
    ax.set_title("A door as a state machine: every legal (state, event) pair is one labelled arrow", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def agent_loop(plt, path: Path) -> Path:
    """The four-state agent loop with all six rules as labelled arrows."""
    fig, ax = plt.subplots(figsize=(11, 6.6))
    W, R, D, F = (3.2, 3.4), (8.7, 3.4), (1.4, 0.6), (5.0, 0.6)
    _box(ax, *W, "waiting_for_model", w=3.4)
    _box(ax, *R, "running_tool", w=3.0)
    _box(ax, *D, "done\n(terminal)", w=2.4, h=1.0, face="#DCEFE8", hatch="//")
    _box(ax, *F, "failed\n(terminal)", w=2.4, h=1.0, face="#FBE3D6", hatch="xx")
    _arrow(ax, (4.95, 3.62), (7.15, 3.62), None, color=BLUE)
    ax.text(6.05, 3.86, "R1  model returns tool_call", ha="center", fontsize=10.5, color=BLUE)
    _arrow(ax, (7.15, 3.18), (4.95, 3.18), None, color=GREEN)
    ax.text(6.05, 2.86, "R5  tool_ok: result recorded", ha="center", va="top", fontsize=10.5, color=GREEN)
    _arrow(ax, (8.4, 3.9), (3.9, 3.9), None, color=ORANGE, style="--", rad=0.45)
    ax.text(6.15, 5.15, "R6  tool_error: the error is recorded as a result", ha="center", fontsize=10.5,
            color=ORANGE, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    _arrow(ax, (2.0, 2.92), (1.4, 1.12), None, color=GREEN)
    ax.text(1.55, 2.05, "R2  model\nreturns final", ha="right", va="center", fontsize=10.5, color=GREEN)
    _arrow(ax, (3.9, 2.92), (4.4, 1.12), None, color=RED, style="--")
    ax.text(3.95, 1.85, "R3  bad_message", ha="right", va="center", fontsize=10.5, color=RED)
    _arrow(ax, (4.6, 2.92), (5.6, 1.12), None, color=RED, style=":")
    ax.text(5.35, 2.15, "R4  step_limit\n(M model steps used)", ha="left", va="center", fontsize=10.5, color=RED)
    ax.text(8.7, 1.1, "One model call per visit to\nwaiting_for_model, unless the\nstep limit fires first.\n"
            "A tool error does not end the run:\nit goes back to the model.", ha="center", va="center", fontsize=10,
            bbox=dict(facecolor=PALE, edgecolor=GREY, boxstyle="round,pad=0.4"))
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(-0.1, 5.6)
    ax.axis("off")
    ax.set_title("The agent loop as a state machine: four states, six rules, every arrow labelled", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def two_tool_trace(plt, path: Path) -> Path:
    """Swimlanes for the two-tool conversation (2 + 3) * 4: who sends what to whom, in order."""
    fig, ax = plt.subplots(figsize=(12, 6.6))
    lanes = {"scripted model": 1.0, "harness": 4.4, "tools": 7.4}
    top, bottom = 6.1, 0.9
    for name, x in lanes.items():
        ax.plot([x, x], [bottom, top - 0.35], color=GREY, linewidth=1.2)
        ax.text(x, top, name, ha="center", va="center", fontsize=11.5, fontweight="bold",
                bbox=dict(facecolor=PALE, edgecolor="black", boxstyle="round,pad=0.3"))
    ax.text(9.9, top, "rule and state after the row", ha="center", va="center", fontsize=11, fontweight="bold")
    m, h, t = lanes["scripted model"], lanes["harness"], lanes["tools"]
    rows = [
        (5.2, m, h, "1  tool_call c1: add(a=2, b=3)", BLUE, "-", "R1: running_tool"),
        (4.65, h, t, "calls add(2, 3)", GREY, ":", None),
        (4.1, t, h, "2  tool_ok c1: 5", GREEN, "-", "R5: waiting_for_model"),
        (3.4, m, h, "3  tool_call c2: mul(a=5, b=4)", BLUE, "-", "R1: running_tool"),
        (2.85, h, t, "calls mul(5, 4)", GREY, ":", None),
        (2.3, t, h, "4  tool_ok c2: 20", GREEN, "-", "R5: waiting_for_model"),
        (1.6, m, h, "5  final: '(2 + 3) * 4 = 20'", PURPLE, "-", "R2: done"),
    ]
    for y, x0, x1, label, color, style, note in rows:
        _arrow(ax, (x0, y), (x1, y), None, color=color, style=style)
        ax.text((x0 + x1) / 2, y + 0.08, label, ha="center", va="bottom", fontsize=10)
        if note:
            ax.plot([h + 0.05, 8.6], [y, y], color=GREY, linewidth=0.6, linestyle=(0, (1, 3)))
            ax.text(8.7, y, note, ha="left", va="center", fontsize=10, style="italic")
    ax.text(m, 0.45, "the stand-in hands out prepared\nmessages; it reads nothing", ha="center", va="center",
            fontsize=9.5)
    ax.text(t, 0.45, "the values 5 and 20 are computed\nhere, by the tools, not by the model", ha="center",
            va="center", fontsize=9.5)
    ax.set_xlim(-0.4, 11.6)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("A two-tool conversation, five rows of the trace: model steps 3, tool calls 2", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def validation_order(plt, path: Path) -> Path:
    """The checks a tool call passes, in order; each bad call leaves at the first check it fails."""
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    checks = ["name\nregistered?", "every required\nargument present?", "no extra\narguments?",
              "every value has\nthe exact type?", "run the\nfunction"]
    exits = ["unknown tool\nshell(command='ls')", "missing argument\nadd(a=2)", "extra argument\nadd(a=2, b=3, c=4)",
             "wrong type\nadd(a=2, b='3')\nmul(a=True, b=3)", None]
    xs = [1.1, 3.7, 6.3, 8.9, 11.5]
    for i, (x, text) in enumerate(zip(xs, checks)):
        last = i == len(checks) - 1
        _box(ax, x, 3.6, text, w=1.9, h=1.2, face="#DCEFE8" if last else PALE, hatch="//" if last else None,
             fontsize=10.5)
        if i < len(checks) - 1:
            _arrow(ax, (x + 1.0, 3.6), (xs[i + 1] - 1.0, 3.6), None, color=GREEN)
            ax.text((x + xs[i + 1]) / 2, 3.78, "yes", ha="center", va="bottom", fontsize=10.5, color=GREEN)
            _arrow(ax, (x, 2.98), (x, 2.2), None, color=RED, style="--")
            ax.text(x + 0.12, 2.6, "no", ha="left", va="center", fontsize=10.5, color=RED)
            ax.text(x, 1.6, exits[i], ha="center", va="center", fontsize=9.5,
                    bbox=dict(facecolor="#FBE3D6", edgecolor=RED, boxstyle="round,pad=0.3", linestyle="--"))
    ax.text(11.5, 2.4, "only a call that\npassed all four\nchecks gets here", ha="center", va="center", fontsize=10)
    ax.text(6.3, 0.5, "Each 'no' returns {'ok': False, 'error': message} to the model. The function never runs, so it "
            "has no effect.", ha="center", va="center", fontsize=10.5)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0.1, 4.5)
    ax.axis("off")
    ax.set_title("Arguments are checked before the function runs: four checks, four kinds of bad call", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def log_replay(plt, path: Path) -> Path:
    """Four JSON lines of a log, the hash chain between them, and the state replay recomputes."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    lines = ['seq 0  user: "Add 2 and 2."',
             "seq 1  tool_call c1: add(a=2, b=2)",
             "seq 2  tool_result c1: value 4",
             'seq 3  final: "The tool returned 4."']
    states = ["waiting_for_model", "running_tool", "waiting_for_model", "done"]
    ys = [4.0, 3.0, 2.0, 1.0]
    for i, (text, state, y) in enumerate(zip(lines, states, ys)):
        ax.text(0.3, y, text, ha="left", va="center", fontsize=10.5, family="monospace",
                bbox=dict(facecolor=PALE, edgecolor="black", boxstyle="round,pad=0.35"))
        ax.text(7.2, y, state, ha="left", va="center", fontsize=10.5, fontweight="bold",
                bbox=dict(facecolor="#DCEFE8" if state == "done" else "white", edgecolor=BLUE,
                          boxstyle="round,pad=0.3"))
        _arrow(ax, (5.55, y), (7.05, y), None, color=BLUE)
        if i > 0:
            _arrow(ax, (0.12, ys[i - 1] - 0.15), (0.12, y + 0.15), None, color=ORANGE, style="--", rad=0.35)
            ax.text(-0.2, (ys[i - 1] + y) / 2, "prev =\nSHA-256", ha="right", va="center", fontsize=8.5,
                    color=ORANGE)
    ax.text(6.3, 4.65, "replay: state after this line", ha="center", fontsize=10, color=BLUE)
    ax.text(2.6, 4.65, "the log file (one JSON object per line)", ha="center", fontsize=10)
    ax.text(5.0, 0.15, "Claim 'call c1 returned 4': look up the tool_result line for c1 -> value 4 -> SUPPORTED.\n"
            "Claim 'call c1 returned 5' -> CONTRADICTED.   Claim about c9 -> NO EVIDENCE.",
            ha="center", va="center", fontsize=10.5)
    ax.set_xlim(-1.3, 9.9)
    ax.set_ylim(-0.4, 5.0)
    ax.axis("off")
    ax.set_title("Evidence: an append-only log that can be replayed, and claims checked against it", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def shallow_deep(plt, path: Path, original_text: str = "Add 2 and 2.") -> Path:
    """Three list objects and two dictionaries: a shallow copy shares the inner dict, a deep copy does not."""
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    lists = [("events  (list L1)", 4.0), ("shallow = list(events)  (L2)", 2.5), ("deep = deepcopy(events)  (L3)", 0.8)]
    for label, y in lists:
        _box(ax, 2.2, y, label, w=3.9, h=0.75, fontsize=10.5)
    _box(ax, 7.9, 3.25, "dict D1\n{'type': 'user', 'text': ...}", w=3.6, h=1.0, fontsize=10.5)
    _box(ax, 7.9, 0.8, "dict D2 (a new copy)\n{'type': 'user', 'text': ...}", w=3.6, h=1.0, fontsize=10.5,
         face="#DCEFE8", hatch="//")
    _arrow(ax, (4.15, 4.0), (6.1, 3.45), "slot [0]", color=BLUE)
    _arrow(ax, (4.15, 2.5), (6.1, 3.05), "slot [0]: the SAME dict", color=ORANGE, style="--")
    _arrow(ax, (4.15, 0.8), (6.1, 0.8), "slot [0]", color=GREEN)
    ax.text(7.9, 4.35, "shallow[0]['text'] = ... changes D1,\nso events[0]['text'] changes too", ha="center",
            fontsize=10)
    ax.text(7.9, 1.75, "deep[0]['text'] = ... changes only D2", ha="center", fontsize=10)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0.1, 4.9)
    ax.axis("off")
    ax.set_title(f"A shallow copy shares the inner dictionaries; a deep copy copies them (text: {original_text!r})",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def step_limit(plt, path: Path, q: float = 0.3, runs: int = 20000, seed: int = 0, largest: int = 16) -> Path:
    """Fraction of runs cut off by the step limit M when the stand-in finishes with probability q per step."""
    import random
    rng = random.Random(seed)
    Ms = list(range(1, largest + 1))
    lengths = []
    for _ in range(runs):
        steps = 1
        while rng.random() >= q:
            steps += 1
        lengths.append(steps)
    simulated = [sum(1 for n in lengths if n > M) / runs for M in Ms]
    predicted = [(1 - q) ** M for M in Ms]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.semilogy(Ms, predicted, color=BLUE, linewidth=2, label=f"predicted (1 - q)^M with q = {q}")
    ax.semilogy(Ms, [max(s, 0.5 / runs) for s in simulated], linestyle="none", marker="o", markersize=7,
                color=ORANGE, label=f"simulated: the same {runs} seeded runs, cut at each M")
    ax.axhline(0.01, color=GREY, linestyle="--", linewidth=1.3)
    ax.text(Ms[-1], 0.0115, "1% of runs cut off", ha="right", va="bottom", fontsize=10, color=GREY)
    ax.set_xlabel("step limit M (largest number of model calls allowed)")
    ax.set_ylabel("fraction of runs stopped by the limit (log scale)")
    ax.set_xticks(Ms)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Each extra allowed step multiplies the cut-off fraction by 1 - q = 0.7", fontsize=12.5)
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
        door_machine(plt, outdir / "H001_door_machine.png"),
        agent_loop(plt, outdir / "H001_agent_loop.png"),
        two_tool_trace(plt, outdir / "H001_two_tool_trace.png"),
        validation_order(plt, outdir / "H001_validation_order.png"),
        shallow_deep(plt, outdir / "H001_shallow_deep.png"),
        log_replay(plt, outdir / "H001_log_replay.png"),
        step_limit(plt, outdir / "H001_step_limit.png"),
    ]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
