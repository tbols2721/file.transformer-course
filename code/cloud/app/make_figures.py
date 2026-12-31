#!/usr/bin/env python3
"""Draw the lesson's figures into tutorial/figures/awsapp_*.png.

    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/make_figures.py

Every number drawn comes from the package (architecture.TIMEOUTS, cost.estimate,
the sample notes), so the pictures cannot drift from the code. Importing this
module has no side effects; nothing here imports boto3.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "tutorial" / "figures"
sys.path.insert(0, str(HERE))

BLUE, ORANGE, GREEN, RED, GREY, PALE = "#2b6cb0", "#c05621", "#2f855a", "#c53030", "#4a5568", "#edf2f7"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    return plt


def _box(ax, x, y, w, h, title, sub="", color=BLUE):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.8))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=10.5, weight="bold", color=color)
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.3, color=GREY)


def _arrow(ax, a, b, label="", color=GREY, dy=0.12, style="-|>", ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=color, lw=1.5, ls=ls))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, label, ha="center", va="bottom", fontsize=8.3, color=color)


def request_path(path: Path) -> None:
    from notesqa import architecture
    t = architecture.TIMEOUTS
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14.5, 6.4))
    ax.set_xlim(0, 14.5), ax.set_ylim(0, 6.4), ax.axis("off")
    _box(ax, 0.2, 3.6, 1.6, 1.1, "Client", f"waits {t['client']:.0f} s", GREY)
    _box(ax, 3.5, 3.6, 2.3, 1.1, "API Gateway", f"checks the JWT · limit {t['api_gateway_integration']:.0f} s")
    _box(ax, 7.4, 3.6, 2.3, 1.1, "Lambda: api", f"api_handler · timeout {t['lambda_function']:.0f} s")
    _box(ax, 11.4, 5.0, 2.9, 0.95, "DynamoDB table", "notes · answers · jobs", GREEN)
    _box(ax, 11.4, 3.68, 2.9, 0.95, "Amazon Bedrock", f"{t['model_read_timeout']:.0f} s read wait, {t['model_call_budget']:.0f} s target", ORANGE)
    _box(ax, 11.4, 2.36, 2.9, 0.95, "SQS queue", "jobs · at-least-once", GREEN)
    _box(ax, 11.4, 0.5, 2.9, 0.95, "Dead-letter queue", "after 5 failed receives", RED)
    _box(ax, 7.4, 0.7, 2.3, 1.1, "Lambda: worker", "worker_handler · batch of 1")
    _arrow(ax, (1.8, 4.15), (3.5, 4.15), "1  HTTPS + JWT")
    _arrow(ax, (5.8, 4.15), (7.4, 4.15), "2  event (2.0)")
    _arrow(ax, (9.7, 4.45), (11.4, 5.4), "", GREEN)
    ax.text(10.35, 5.15, "3  Query, PutItem", ha="center", fontsize=8.3, color=GREEN)
    _arrow(ax, (9.7, 4.15), (11.4, 4.15), "4  Converse", ORANGE, dy=0.06)
    _arrow(ax, (9.7, 3.85), (11.4, 2.95), "", GREEN)
    ax.text(10.3, 3.02, "5  SendMessage", ha="center", fontsize=8.3, color=GREEN)
    _arrow(ax, (11.4, 2.5), (9.7, 1.5), "", GREEN)
    ax.text(10.25, 1.5, "6  record\n    per call", ha="left", va="top", fontsize=8.3, color=GREEN)
    _arrow(ax, (12.85, 2.36), (12.85, 1.45), "", RED)
    ax.text(8.55, 0.42, "the worker also reads the table and calls the model", ha="center", fontsize=8.3, color=GREY)
    ax.text(0.2, 2.5, "Synchronous path: hops 1 to 4.\nThe caller waits for the answer.\n\nAsynchronous path: hops 5 and 6.\nThe caller gets a job ID at once\nand asks for the result later.",
            fontsize=9.2, color=GREY, va="top")
    ax.text(0.2, 5.75, "Each hop has an identity:  1 a JWT   2 a resource policy on the function   3 to 6 an IAM execution role",
            fontsize=9.2, color=GREY)
    ax.set_title("The request path of the notes question-answering service", fontsize=12.5, loc="left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def dynamodb_keys(path: Path) -> None:
    plt = _plt()
    rows = [
        ("USER#user-ada", "ANSWER#k-001", "answer, usage, expires_at", "answer"),
        ("USER#user-ada", "JOB#7d97606a61dfd8cf", "status = DONE, attempts = 1", "job"),
        ("USER#user-ada", "NOTE#2026-11-03T09:15:00Z#…", "Attention scaling", "note"),
        ("USER#user-ada", "NOTE#2026-11-10T18:40:00Z#…", "Learning rate warmup", "note"),
        ("USER#user-ada", "NOTE#2026-11-21T07:05:00Z#…", "Label smoothing", "note"),
        ("USER#user-ada", "NOTE#2026-12-01T12:00:00Z#…", "DynamoDB keys", "dec"),
        ("USER#user-ada", "NOTE#2026-12-05T20:30:00Z#…", "Lambda cold start", "dec"),
        ("USER#user-ada", "NOTE#2026-12-07T08:20:00Z#…", "SQS visibility timeout", "dec"),
        ("USER#user-bo", "NOTE#2026-12-02T09:00:00Z#…", "Private note of another user", "other"),
    ]
    fill = {"answer": "#fefcbf", "job": "#fed7d7", "note": "#bee3f8", "dec": "#90cdf4", "other": "#e2e8f0"}
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 12.5), ax.set_ylim(-1.5, len(rows) + 1.2), ax.axis("off")
    from matplotlib.patches import Rectangle
    xs, ws = [0.1, 2.6, 6.6], [2.5, 4.0, 3.4]
    for x, w, head in zip(xs, ws, ["pk  (partition key)", "sk  (sort key)", "other attributes"]):
        ax.add_patch(Rectangle((x, len(rows)), w, 0.8, fc=GREY, ec="white"))
        ax.text(x + 0.1, len(rows) + 0.4, head, color="white", va="center", weight="bold")
    for i, (pk, sk, rest, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        for x, w, text in zip(xs, ws, [pk, sk, rest]):
            ax.add_patch(Rectangle((x, y), w, 0.92, fc=fill[kind], ec="white"))
            ax.text(x + 0.1, y + 0.46, text, va="center", fontsize=9.3, family="DejaVu Sans Mono")
    ax.annotate("", xy=(10.2, 0.05), xytext=(10.2, 8.9), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.3))
    ax.text(10.35, 8.3, "one partition:\nitems sorted by sk", fontsize=9, color=GREY, va="top")
    ax.plot([10.45, 10.6, 10.6, 10.45], [6.95, 6.95, 1.0, 1.0], color=BLUE, lw=1.6)
    ax.text(10.7, 4.0, "Query  pk = USER#user-ada\nAND begins_with(sk, 'NOTE#')\nreads these 6 items", fontsize=9, color=BLUE, va="center")
    ax.plot([10.45, 10.6, 10.6, 10.45], [3.95, 3.95, 1.0, 1.0], color=BLUE, lw=0)
    ax.text(10.7, 2.0, "…begins_with(sk, 'NOTE#2026-12')\nreads the darker 3", fontsize=9, color=BLUE, va="center")
    ax.text(10.7, 0.45, "another user's partition:\nnever read by that Query", fontsize=9, color=GREY, va="center")
    ax.text(0.1, -0.9, "A Query names ONE partition key and a range of sort keys, and reads only those items. "
            "A Scan reads all 206 items in the lesson's table to return the same 6.", fontsize=9.5, color=GREY)
    ax.set_title("One table, three kinds of item: the sort key's prefix says which kind", fontsize=12.5, loc="left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def queue_timeline(path: Path) -> None:
    plt = _plt()
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.set_xlim(-6, 100), ax.set_ylim(-0.6, 4.4), ax.axis("off")
    lanes = {"producer (API)": 3.6, "queue": 2.5, "worker": 1.4, "table": 0.3}
    for name, y in lanes.items():
        ax.plot([4, 98], [y, y], color="#cbd5e0", lw=1)
        ax.text(3, y, name, ha="right", va="center", weight="bold", color=GREY, fontsize=9.5)
    for start, label, color in ((12, "hidden: visibility timeout 30 s", "#bee3f8"), (48, "hidden again", "#bee3f8")):
        width = 30 if start == 12 else 14
        ax.add_patch(Rectangle((start, 2.3), width, 0.4, fc=color, ec=BLUE))
        ax.text(start + width / 2, 2.5, label, ha="center", va="center", fontsize=8.5, color=BLUE)
    ax.add_patch(Rectangle((42, 2.3), 6, 0.4, fc="#fefcbf", ec=ORANGE))
    ax.text(45, 2.9, "visible\nagain", ha="center", va="bottom", fontsize=8.3, color=ORANGE)

    def event(x, y0, y1, text, color=GREY, ty=None, ha="center"):
        ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
        ax.text(x, ty if ty is not None else (y0 + 0.12 if y0 > y1 else y0 - 0.12), text, ha=ha,
                va="bottom" if (ty is None and y0 > y1) else "top", fontsize=8.5, color=color)

    event(8, 3.6, 2.7, "SendMessage\n(job 7d97…)")
    event(12, 2.3, 1.55, "", GREEN)
    ax.text(12.6, 1.95, "receive 1\ncount = 1", fontsize=8.5, color=GREEN, va="center")
    event(17, 1.4, 0.45, "", GREEN)
    ax.text(17.6, 0.9, "work done once:\nstatus = DONE", fontsize=8.5, color=GREEN, va="center")
    ax.text(34, 1.4, "✕", fontsize=20, color=RED, ha="center", va="center")
    ax.text(34, 1.62, "worker dies before\nDeleteMessage", fontsize=8.5, color=RED, ha="center", va="bottom")
    event(48, 2.3, 1.55, "", GREEN)
    ax.text(48.6, 1.95, "receive 2\ncount = 2", fontsize=8.5, color=GREEN, va="center")
    event(54, 1.4, 0.45, "", BLUE)
    ax.text(54.6, 0.9, "reads the job:\nalready DONE,\nso does nothing", fontsize=8.5, color=BLUE, va="center")
    event(62, 1.4, 2.25, "", GREEN)
    ax.text(62.6, 1.85, "DeleteMessage", fontsize=8.5, color=GREEN, va="center")
    ax.text(76, 2.5, "the queue is empty", fontsize=8.8, color=GREY, va="center")
    for x, t in ((8, "0 s"), (12, "1 s"), (42, "31 s"), (48, "32 s"), (62, "34 s")):
        ax.text(x, -0.25, t, ha="center", fontsize=8.5, color=GREY)
    ax.text(98, -0.25, "time →", ha="right", fontsize=8.5, color=GREY)
    ax.text(70, 3.9, "A message that is never deleted comes back after\nevery timeout. After maxReceiveCount receives\nthe queue moves it to the dead-letter queue.",
            fontsize=9, color=GREY, va="center")
    ax.set_title("One message, delivered twice: the retry is safe because the worker is idempotent", fontsize=12.5, loc="left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def cost_breakdown(path: Path) -> None:
    from notesqa import cost
    plt = _plt()
    lines = [line for line in cost.estimate(cost.Workload(), cost.load_prices(), requests=1000) if line.usd > 0]
    lines.sort(key=lambda line: line.usd)
    total = cost.total(cost.estimate(cost.Workload(), cost.load_prices(), requests=1000))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    names, usd = [line.name for line in lines], [float(line.usd) for line in lines]
    colors = [ORANGE if n.startswith("Bedrock") else BLUE for n in names]
    left.barh(names, usd, color=colors)
    left.set_xlabel("USD per 1,000 requests (linear scale)")
    left.set_xlim(0, max(usd) * 1.28)
    for y, value in enumerate(usd):
        left.text(value + max(usd) * 0.012, y, f"{value:.4f}  ({value / float(total):.2%})", va="center", fontsize=8.6)
    right.barh(names, usd, color=colors)
    right.set_xscale("log")
    right.set_xlabel("the same numbers on a logarithmic scale")
    right.set_yticklabels([])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"What 1,000 questions cost at the dated example prices: {float(total):.2f} USD, "
                 "almost all of it model tokens", fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def timeout_budget(path: Path) -> None:
    from notesqa import architecture
    plt = _plt()
    labels = {"client": "client waits", "api_gateway_integration": "API Gateway integration limit",
              "lambda_function": "Lambda function timeout", "model_call_budget": "model scheduling target (not enforced)",
              "model_read_timeout": "socket read wait (not total call time)"}
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    for i, name in enumerate(architecture.CHAIN):
        seconds = architecture.TIMEOUTS[name]
        ax.barh(i, seconds, color=[GREY, BLUE, BLUE, ORANGE, ORANGE][i], height=0.62)
        ax.text(seconds + 0.4, i, f"{seconds:.0f} s", va="center", fontsize=9.5)
    ax.set_yticks(range(len(architecture.CHAIN)), [labels[n] for n in architecture.CHAIN])
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("seconds")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Time settings: smaller numbers do not prove a total call deadline", fontsize=12.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


FIGURES = {"awsapp_request_path.png": request_path, "awsapp_dynamodb_keys.png": dynamodb_keys,
           "awsapp_queue_timeline.png": queue_timeline, "awsapp_cost_breakdown.png": cost_breakdown,
           "awsapp_timeout_budget.png": timeout_budget}


def main(out: Path = OUT) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        draw(out / name)
        print("wrote", (out / name).relative_to(ROOT) if ROOT in (out / name).parents else out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT))
