"""f001.py -- figures for prereq lesson 001 (learning mathematics and running Python calculations).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Each fig_* function
returns one Matplotlib figure. The three numeric pictures take numbers as arguments; the folder
tree and shell diagram have fixed labels. Importing this file does nothing.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#555555"


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _number_line(ax, lo, hi):
    """A horizontal number line from lo to hi with a tick and a label at every whole number."""
    ax.plot([lo - 0.4, hi + 0.4], [0, 0], color="black", lw=1.5)
    for k in range(lo, hi + 1):
        ax.plot([k, k], [-0.08, 0.08], color="black", lw=1.5)
        ax.text(k, -0.32, str(k), ha="center", va="top", fontsize=13)
    ax.set_xlim(lo - 0.8, hi + 0.8)
    ax.set_ylim(-1.0, 1.7)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)


def _hops(ax, start, count, direction, color, style):
    """Draw `count` one-unit hops from `start`; direction is +1 (right) or -1 (left)."""
    from matplotlib.patches import FancyArrowPatch
    for i in range(count):
        a = start + direction * i
        b = a + direction
        rad = -0.6 if direction > 0 else 0.6
        ax.add_patch(FancyArrowPatch((a, 0.12), (b, 0.12), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=16, lw=2, color=color, linestyle=style))
        ax.text((a + b) / 2, 0.62, f"hop {i + 1}", ha="center", va="bottom", fontsize=11, color=color)


def fig_counting_on(start=3, step=2):
    """Top: start + step as `step` hops to the right. Bottom: the inverse, `step` hops back to the left."""
    plt = _plt()
    total = start + step
    hi = max(total + 2, 7)
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.4))
    ax = axes[0]
    _number_line(ax, 0, hi)
    _hops(ax, start, step, +1, BLUE, "-")
    ax.plot([start], [0], "o", ms=13, color=BLUE)
    ax.plot([total], [0], "s", ms=13, color=ORANGE)
    ax.text(start, -0.62, "start", ha="center", va="top", fontsize=11, color=BLUE)
    ax.text(total, -0.62, "end", ha="center", va="top", fontsize=11, color="#9A6A00")
    ax.set_title(f"Addition: start at {start} (circle), hop right {step} times, land on {total} (square)."
                 f"   {start} + {step} = {total}", fontsize=12)
    ax = axes[1]
    _number_line(ax, 0, hi)
    _hops(ax, total, step, -1, RED, "--")
    ax.plot([total], [0], "s", ms=13, color=ORANGE)
    ax.plot([start], [0], "o", ms=13, color=BLUE)
    ax.text(total, -0.62, "start", ha="center", va="top", fontsize=11, color="#9A6A00")
    ax.text(start, -0.62, "end", ha="center", va="top", fontsize=11, color=BLUE)
    ax.set_title(f"The inverse check: start at {total} (square), hop left {step} times (dashed), "
                 f"land on {start} (circle).   {total} - {step} = {start}", fontsize=12)
    axes[1].set_xlabel("position on the number line (a count of notebooks)", fontsize=12)
    fig.tight_layout()
    return fig


def _box(ax, x, y, w, h, text, face, edge, fontsize=11, family=None, style="round,pad=0.02"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=face, edgecolor=edge, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, family=family)


def fig_two_programs():
    """Two programs read what you type: the shell (prompt $) and Python (prompt >>>)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, 0.3, 4.9, 9.9, 0.8, "The terminal: one window. Whatever you type goes to the program that is showing its prompt.",
         "#F2F2F2", GREY, fontsize=12)
    # the shell
    _box(ax, 0.3, 0.5, 4.5, 3.9, "", "#E3F0FA", BLUE)
    ax.text(2.55, 4.05, "The shell (Bash)", ha="center", fontsize=14, weight="bold", color=BLUE)
    ax.text(2.55, 3.62, "example prompt:  $", ha="center", fontsize=12, family="monospace")
    ax.text(0.55, 3.1, "It understands commands:", fontsize=11)
    for i, line in enumerate(["pwd", "ls", "cd labs", "uv run --offline python"]):
        ax.text(0.8, 2.65 - 0.42 * i, "$ " + line, fontsize=11.5, family="monospace")
    ax.text(0.55, 0.75, "It does NOT understand:  2 + 3", fontsize=11, color="black")
    # python
    _box(ax, 5.7, 0.5, 4.5, 3.9, "", "#FFF1D6", ORANGE)
    ax.text(7.95, 4.05, "The Python interpreter", ha="center", fontsize=14, weight="bold", color="#9A6A00")
    ax.text(7.95, 3.62, "its prompt is  >>>", ha="center", fontsize=12, family="monospace")
    ax.text(5.95, 3.1, "It understands Python:", fontsize=11)
    for i, line in enumerate(["2 + 3", "print(5 - 2)", "3 + 2 == 5", "exit()"]):
        ax.text(6.2, 2.65 - 0.42 * i, ">>> " + line, fontsize=11.5, family="monospace")
    ax.text(5.95, 0.75, "It does NOT understand:  cd labs", fontsize=11, color="black")
    # arrows between them
    ax.annotate("", xy=(5.65, 3.0), xytext=(4.85, 3.0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black"))
    ax.text(5.25, 3.18, "start\nPython", ha="center", va="bottom", fontsize=10)
    ax.annotate("", xy=(4.85, 1.5), xytext=(5.65, 1.5),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black", linestyle="--"))
    ax.text(5.25, 1.0, "exit()", ha="center", va="top", fontsize=10, family="monospace")
    ax.set_title("Before you type, read the prompt: which program is listening?", fontsize=14)
    fig.tight_layout()
    return fig


def fig_path_tree():
    """A folder tree. An absolute path starts at the root; a relative path starts at the current directory."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    nodes = {
        "/": (1.0, 5.6, "/\n(the root)"),
        "course": (3.0, 4.4, "course\n(folder)"),
        "labs": (5.0, 3.2, "labs\n(folder)"),
        "lessons": (5.0, 5.3, "lessons\n(folder)"),
        "foundations": (7.0, 2.0, "foundations\n(folder)"),
        "file": (9.0, 0.8, "01_arithmetic.py\n(file)"),
    }
    w, h = 1.7, 0.78
    for key, (x, y, label) in nodes.items():
        if key == "course":
            face, edge, lw = "#FFF1D6", ORANGE, 3
        elif key == "file":
            face, edge, lw = "#E0F3EC", GREEN, 3
        else:
            face, edge, lw = "white", GREY, 1.5
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                    facecolor=face, edgecolor=edge, lw=lw))
        ax.text(x, y, label, ha="center", va="center", fontsize=11, family="monospace")
    def edge(a, b, color, style, lw):
        xa, ya, _ = nodes[a]
        xb, yb, _ = nodes[b]
        ax.annotate("", xy=(xb - w / 2, yb + 0.1), xytext=(xa + w / 2 - 0.3, ya - h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, linestyle=style))
    edge("/", "course", BLUE, "-", 2.5)
    edge("course", "labs", RED, "--", 2.5)
    edge("labs", "foundations", RED, "--", 2.5)
    edge("foundations", "file", RED, "--", 2.5)
    xa, ya, _ = nodes["course"]
    xb, yb, _ = nodes["lessons"]
    ax.annotate("", xy=(xb - w / 2, yb), xytext=(xa + w / 2, ya + 0.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color=GREY))
    ax.text(3.0, 3.75, "you are here:\nthe current directory", ha="center", va="top", fontsize=11, color="#9A6A00")
    ax.text(0.3, 2.35, "Absolute path (solid, then dashed: all the way from the root):",
            fontsize=11.5, color=BLUE)
    ax.text(0.3, 1.95, "/course/labs/foundations/01_arithmetic.py", fontsize=11.5, family="monospace")
    ax.text(0.3, 1.2, "Relative path (dashed arrows only: from where you are):", fontsize=11.5, color=RED)
    ax.text(0.3, 0.8, "labs/foundations/01_arithmetic.py", fontsize=11.5, family="monospace")
    ax.set_title("Two ways to name the same file: from the root, or from the current directory", fontsize=14)
    fig.tight_layout()
    return fig


def fig_operations(rows=3, cols=4, base=2, power=3):
    """Left: rows x cols as an array of dots. Middle: the same dots split into groups. Right: base ** power."""
    plt = _plt()
    total = rows * cols
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6))
    ax = axes[0]
    for r in range(rows):
        for c in range(cols):
            ax.plot(c, rows - 1 - r, "o", ms=16, color=BLUE)
        ax.text(cols - 0.35, rows - 1 - r, f"row {r + 1}: {cols}", va="center", fontsize=11)
    ax.set_xlim(-0.7, cols + 1.3)
    ax.set_ylim(-0.9, rows - 0.3)
    ax.set_title(f"{rows} * {cols}: {rows} rows of {cols} dots\n"
                 + " + ".join([str(cols)] * rows) + f" = {total}", fontsize=12)
    ax.set_xlabel(f"count along a row (1 to {cols})", fontsize=11)
    ax.set_ylabel("rows", fontsize=11)
    ax.set_xticks(range(cols), [str(c + 1) for c in range(cols)])
    ax.set_yticks(range(rows), [str(rows - r) for r in range(rows)])
    ax = axes[1]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    colors = [BLUE, ORANGE, GREEN, RED, GREY, "#CC79A7", "black", "#56B4E9"]
    groups = total // cols
    for k in range(total):
        g = k // cols
        ax.plot(k % cols, groups - 1 - g, markers[g % 8], ms=15, color=colors[g % 8])
    for g in range(groups):
        ax.text(cols - 0.35, groups - 1 - g, f"group {g + 1}", va="center", fontsize=11)
    ax.set_xlim(-0.7, cols + 1.5)
    ax.set_ylim(-0.9, groups - 0.3)
    ax.set_title(f"{total} / {cols}: how many groups of {cols} fit in {total}?\n"
                 f"{groups} groups (one marker shape per group)", fontsize=12)
    ax.set_xlabel(f"position inside a group (1 to {cols})", fontsize=11)
    ax.set_ylabel("groups", fontsize=11)
    ax.set_xticks(range(cols), [str(c + 1) for c in range(cols)])
    ax.set_yticks(range(groups), [str(groups - g) for g in range(groups)])
    ax = axes[2]
    values = [base ** k for k in range(1, power + 1)]
    bars = ax.bar(range(1, power + 1), values, color=GREEN, edgecolor="black", hatch="//")
    for k, v in zip(range(1, power + 1), values):
        label = " * ".join([str(base)] * k) + f" = {v}"
        if power > 3 or base == 1:
            factors = [str(base)] * k
            label = " *\n".join(" * ".join(factors[i:i + 2]) for i in range(0, k, 2)) + f"\n= {v}"
        ax.text(k, v + max(values) * 0.03, label, ha="center", fontsize=11)
    ax.set_ylim(0, max(values) * (1.6 if power > 3 or base == 1 else 1.25))
    ax.set_xticks(range(1, power + 1))
    ax.set_xlabel(f"number of factors of {base} multiplied together", fontsize=11)
    ax.set_ylabel("value of the product", fontsize=11)
    ax.set_title(f"{base} ** {power}: multiply {power} factors of {base}\n"
                 f"the last bar is the answer, {values[-1]}", fontsize=12)
    fig.tight_layout()
    return fig


def fig_pencils(count=4, price=2, extra=3):
    """The worked example as one bar: `count` blocks of `price` units, then one block of `extra` units."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    subtotal = count * price
    total = subtotal + extra
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    for i in range(count):
        ax.add_patch(Rectangle((i * price, 0), price, 1, facecolor="#BBD9EE", edgecolor=BLUE, lw=2))
        ax.text(i * price + price / 2, 0.5, f"pencil {i + 1}\n{price}", ha="center", va="center", fontsize=11)
    ax.add_patch(Rectangle((subtotal, 0), extra, 1, facecolor="#FBE3B0", edgecolor="#9A6A00", lw=2, hatch=".."))
    ax.text(subtotal + extra / 2, 0.5, f"notebook\n{extra}", ha="center", va="center", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("", xy=(0, 1.35), xytext=(subtotal, 1.35), arrowprops=dict(arrowstyle="<->", lw=1.8, color=BLUE))
    ax.text(subtotal / 2, 1.45, f"pencil subtotal: {count} * {price} = {subtotal}", ha="center", va="bottom",
            fontsize=12, color=BLUE)
    ax.annotate("", xy=(0, -0.75), xytext=(total, -0.75), arrowprops=dict(arrowstyle="<->", lw=1.8, color="black"))
    ax.text(total / 2, -0.85, f"total: {subtotal} + {extra} = {total} units of currency", ha="center", va="top",
            fontsize=12)
    ax.set_xlim(-0.4, total + 0.4)
    ax.set_ylim(-1.45, 2.05)
    ax.set_xticks(range(0, total + 1))
    ax.set_yticks([])
    ax.set_xlabel("units of currency spent so far", fontsize=12)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"({count} * {price}) + {extra}: equal blocks first, then the extra block; the length of the bar is the total",
                 fontsize=12)
    fig.tight_layout()
    return fig


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    plt = _plt()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("001_counting_on.png", fig_counting_on),
        ("001_two_programs.png", fig_two_programs),
        ("001_path_tree.png", fig_path_tree),
        ("001_operations.png", fig_operations),
        ("001_pencils.png", fig_pencils),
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
