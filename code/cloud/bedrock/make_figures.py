"""make_figures.py -- draw the five figures of the Bedrock lesson from the lesson's own code.

    python code/cloud/bedrock/make_figures.py                 # writes tutorial/figures/bedrock_*.png
    python code/cloud/bedrock/make_figures.py --out DIR       # writes somewhere else (the tests do this)

Every number in a chart is computed here by the lesson's modules (``retry``,
``rag``, ``cost``); nothing is typed in. Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BLUE, ORANGE, GREEN, PINK, GREY, INK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#9A9A9A", "#191919"
NAMES = ["bedrock_request_response", "bedrock_tool_loop", "bedrock_retry_waits",
         "bedrock_rag_similarity", "bedrock_cost_breakdown"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": "#666666", "ytick.color": "#666666", "figure.dpi": 130})
    return plt


def _box(ax, x, y, w, h, title, body, colour):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor=colour, facecolor="white"))
    ax.text(x + 0.12, y + h - 0.16, title, fontsize=10, fontweight="bold", va="top", family="monospace")
    ax.text(x + 0.12, y + h - 0.50, body, fontsize=8.6, va="top", color="#444444")


def request_response(path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 11), ax.set_ylim(-0.45, 6.3), ax.axis("off")
    ax.text(0.2, 6.05, "Request: client.converse(**request)", fontsize=12, fontweight="bold")
    ax.text(6.0, 6.05, "Response: a dictionary", fontsize=12, fontweight="bold")
    left = [("modelId", "which model or inference profile answers", BLUE),
            ("system", "standing instructions: a list of blocks", BLUE),
            ("messages", "the conversation: role + content blocks\n(text, toolUse, toolResult, cachePoint, ...)", BLUE),
            ("inferenceConfig", "maxTokens, temperature, topP, stopSequences", BLUE),
            ("toolConfig", "tools the model may ask for (JSON Schema)", GREY),
            ("guardrailConfig", "a guardrail to apply (identifier, version, trace)", GREY)]
    y = 5.75
    for title, body, colour in left:
        h = 1.05 if "\n" in body else 0.82
        y -= h + 0.1
        _box(ax, 0.2, y, 4.6, h, title, body, colour)
    right = [("output.message", "role 'assistant' + content blocks:\nthe text, or toolUse requests", GREEN),
             ("stopReason", "why generation stopped: end_turn, tool_use,\nmax_tokens, guardrail_intervened, ...", ORANGE),
             ("usage", "inputTokens, outputTokens, totalTokens\n(+ cacheRead / cacheWrite): what is billed", GREEN),
             ("metrics", "latencyMs: time the service took", GREEN),
             ("trace", "what a guardrail assessed (if asked for)", GREY)]
    y = 5.75
    for title, body, colour in right:
        h = 1.05 if "\n" in body else 0.82
        y -= h + 0.1
        _box(ax, 6.0, y, 4.8, h, title, body, colour)
    ax.annotate("", xy=(5.9, 3.2), xytext=(4.9, 3.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.text(5.4, 3.42, "model", ha="center", fontsize=9)
    ax.text(0.2, -0.38, "Blue: fields used on almost every call. Grey: optional features. "
            "Orange: read stopReason before you read the text.", fontsize=8.6, color="#444444")
    fig.savefig(path, bbox_inches="tight"), plt.close(fig)


def tool_loop(path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 6))
    ax.set_xlim(0, 10.5), ax.set_ylim(0, 6.6), ax.axis("off")
    lanes = {"Your code": 1.5, "Model (Bedrock)": 5.4, "Your tool": 9.2}
    for name, x in lanes.items():
        ax.text(x, 6.3, name, ha="center", fontweight="bold", fontsize=11)
        ax.plot([x, x], [0.35, 6.05], color="#BBBBBB", lw=1.2, zorder=0)
    steps = [("Your code", "Model (Bedrock)", "1  messages = [user question] + toolConfig", BLUE),
             ("Model (Bedrock)", "Your code", "2  stopReason = tool_use;  content = [toolUse{id, name, input}]", ORANGE),
             ("Your code", "Your code", "3  validate input against the JSON Schema", INK),
             ("Your code", "Your tool", "4  call the Python function", GREEN),
             ("Your tool", "Your code", "5  return value (or an error)", GREEN),
             ("Your code", "Model (Bedrock)", "6  messages += [assistant toolUse, user toolResult{same id}]", BLUE),
             ("Model (Bedrock)", "Your code", "7  stopReason = end_turn;  content = [text]", ORANGE)]
    y = 5.55
    for src, dst, label, colour in steps:
        x0, x1 = lanes[src], lanes[dst]
        if src == dst:
            ax.text(x0 + 0.15, y, label, va="center", fontsize=9.2,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=INK, lw=1))
        else:
            ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8))
            ax.text((x0 + x1) / 2, y + 0.13, label, ha="center", va="bottom", fontsize=9.2)
        y -= 0.75
    ax.text(0.2, 0.05, "Steps 2 to 6 repeat while stopReason is tool_use, up to a round limit you set. "
            "The model never runs a tool: it only writes a request for one.", fontsize=8.8, color="#444444")
    fig.savefig(path, bbox_inches="tight"), plt.close(fig)


def retry_waits(path: Path) -> None:
    import retry

    plt = _plt()
    base, cap, retries = 0.5, 8.0, 6
    limits = retry.caps(base, cap, retries)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    xs = list(range(1, retries + 1))
    ax1.bar(xs, limits, width=0.55, color="#CFE3F1", edgecolor=BLUE, linewidth=1.2,
            label="full jitter draws anywhere in this range")
    ax1.scatter(xs, [c / 2 for c in limits], color=ORANGE, zorder=3, s=45, label="mean wait = cap / 2")
    for x, c in zip(xs, limits):
        ax1.text(x, c + 0.15, f"{c:g} s", ha="center", fontsize=9)
    ax1.set_xlabel("retry number"), ax1.set_ylabel("wait before the retry (s)")
    ax1.set_title(f"Wait cap = min({cap:g}, {base:g} x 2^(retry - 1))", fontsize=10.5, loc="left")
    ax1.set_ylim(0, cap * 1.22), ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    summaries = retry.experiment(clients=40, capacity=5.0, rate=5.0, base=base, cap=cap, max_attempts=6, seeds=10)
    names = [s["strategy"].replace("_", " ") for s in summaries]
    means = [s["gave_up"]["mean"] for s in summaries]
    lows = [s["gave_up"]["mean"] - s["gave_up"]["min"] for s in summaries]
    highs = [s["gave_up"]["max"] - s["gave_up"]["mean"] for s in summaries]
    ax2.bar(names, means, width=0.55, color=[GREY, GREY, GREY, BLUE], yerr=[lows, highs], capsize=4,
            error_kw={"ecolor": INK, "lw": 1.2})
    for i, m in enumerate(means):
        ax2.text(i, m + highs[i] + 0.6, f"{m:.1f}", ha="center", fontsize=9)
    ax2.set_ylabel("clients that gave up (of 40)")
    ax2.set_title("40 clients hit one bucket (5 tokens, 5/s) at once;\n6 attempts each; bars: mean, whiskers: range over 10 seeds",
                  fontsize=9.5, loc="left")
    ax2.set_ylim(0, 40)
    fig.tight_layout(), fig.savefig(path, bbox_inches="tight"), plt.close(fig)


def rag_similarity(path: Path) -> None:
    import rag

    plt = _plt()
    index = rag.Index.from_folder()
    query = "How many days do I have to return a book?"
    scores = index.scores(query)
    best = set(rag.top_k(list(scores), 3))
    labels = [c.chunk_id.replace(".txt", "") for c in index.chunks]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    colours = [BLUE if i in best else "#C9C9C9" for i in range(len(scores))]
    ax.bar(range(len(scores)), scores, color=colours, width=0.62)
    for i, s in enumerate(scores):
        if s > 0:
            ax.text(i, s + 0.008, f"{s:.2f}", ha="center", fontsize=8.5,
                    fontweight="bold" if i in best else "normal")
    ax.set_xticks(range(len(scores)), labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("cosine similarity with the question")
    ax.set_title(f'Question: "{query}"   Blue: the top 3 chunks that go into the prompt.', fontsize=10.5, loc="left")
    ax.set_ylim(0, max(scores) * 1.2)
    fig.tight_layout(), fig.savefig(path, bbox_inches="tight"), plt.close(fig)


def cost_breakdown(path: Path) -> None:
    import cost as costs

    plt = _plt()
    prices = costs.load_prices()
    calls, inp, out, prefix, writes_per_day, days = 2000, 6000, 250, 5000, 150, 30
    n = calls * days
    m = costs.MILLION
    plain = {"input": inp * n * prices.input / m, "output": out * n * prices.output / m}
    w = writes_per_day * days
    cached = {"input": (inp - prefix) * n * prices.input / m, "cache write": prefix * w * prices.cache_write / m,
              "cache read": prefix * (n - w) * prices.cache_read / m, "output": out * n * prices.output / m}
    colour = {"input": BLUE, "output": ORANGE, "cache write": PINK, "cache read": GREEN}
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for row, (label, parts) in enumerate([("no caching", plain), ("5,000-token prefix cached", cached)]):
        left = 0.0
        for kind, value in parts.items():
            value = float(value)
            ax.barh(row, value, left=left, color=colour[kind], edgecolor="white", linewidth=2, height=0.55)
            ax.text(left + value / 2, row, f"${value:,.0f}", ha="center", va="center", fontsize=9,
                    color=INK if kind == "output" else "white", fontweight="bold")
            left += value
        ax.text(left + 6, row, f"total ${left:,.0f}", va="center", fontsize=9.5, fontweight="bold")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=colour[k], label=k) for k in ("input", "cache write", "cache read", "output")],
              frameon=False, ncol=4, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, -0.42))
    ax.set_yticks([0, 1], ["no caching", "prefix cached"]), ax.invert_yaxis()
    ax.set_xlabel("USD per month")
    ax.set_title(f"{calls:,} calls/day x {days} days, {inp:,} input + {out} output tokens per call; "
                 f"dated example prices ({prices.looked_up_on})", fontsize=10, loc="left")
    ax.set_xlim(0, float(sum(plain.values())) * 1.18)
    fig.tight_layout(), fig.savefig(path, bbox_inches="tight"), plt.close(fig)


DRAW = {"bedrock_request_response": request_response, "bedrock_tool_loop": tool_loop,
        "bedrock_retry_waits": retry_waits, "bedrock_rag_similarity": rag_similarity,
        "bedrock_cost_breakdown": cost_breakdown}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "tutorial" / "figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        DRAW[name](out / f"{name}.png")
        print("wrote", out / f"{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
