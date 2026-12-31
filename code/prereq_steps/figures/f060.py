"""f060.py -- figures for prereq lesson 060 (classes, methods and object contracts).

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
LIGHT = "#EEEEEE"


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _box(ax, plt, x, y, w, h, title, lines, edge, hatch=None, face="white"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=2, hatch=hatch))
    ax.add_patch(plt.Rectangle((x, y + h - 0.55), w, 0.55, facecolor=LIGHT, edgecolor=edge, linewidth=2))
    ax.text(x + w / 2, y + h - 0.275, title, ha="center", va="center", fontsize=11, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + 0.15, y + h - 0.95 - 0.42 * i, line, ha="left", va="center", fontsize=10,
                family="monospace")


def _class_and_instances(plt, path: Path, first=("A", (2, 5, 9)), second=("B", ()),
                         shadow: bool = True) -> Path:
    """One class object, two instances, the names that refer to them and the lookup order."""
    fig, ax = plt.subplots(figsize=(11, 6.2))
    _box(ax, plt, 3.6, 4.0, 4.8, 2.5, "class object  Recorder  (made once)",
         ['kind = "integer observations"', "__init__(self, name)", "add(self, value)", "snapshot(self)"],
         BLUE)
    first_lines = [f'name = "{first[0]}"', f"values = {list(first[1])}"]
    if shadow:
        first_lines.append('kind = "local label"')
    _box(ax, plt, 0.6, 0.6, 4.2, 2.2, "instance (its own state)", first_lines, ORANGE, face="white")
    _box(ax, plt, 7.2, 0.6, 4.2, 2.2, "instance (its own state)",
         [f'name = "{second[0]}"', f"values = {list(second[1])}"], ORANGE)
    for x in (2.7, 9.3):
        ax.annotate("", xy=(6.0 + (x - 6.0) * 0.45, 4.0), xytext=(x, 2.8),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, linewidth=1.6, linestyle="--"))
    ax.text(6.0, 3.3, "2. not found on the instance:\nlook in its class", ha="center", va="center",
            fontsize=9.5, color=GREY)
    for label, x, tx in (("first", 1.2, 0.2), ("alias", 3.0, 3.0), ("second", 9.3, 9.3)):
        ax.text(tx if label != "first" else 1.2, -0.45, label, ha="center", va="center", fontsize=11,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="black", boxstyle="round"))
        ax.annotate("", xy=(x, 0.6), xytext=(x, -0.2),
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.5))
    ax.text(2.1, -0.95, "two names, one object", ha="center", va="center", fontsize=9.5)
    ax.text(9.3, -0.95, "a separate object", ha="center", va="center", fontsize=9.5)
    ax.text(6.0, 1.7, "1. look on the\ninstance first", ha="center", va="center", fontsize=9.5,
            color=GREY)
    ax.text(6.0, 6.85, "Lookup of  x.attribute :  the instance's own state first, then the class",
            ha="center", va="center", fontsize=12)
    if shadow:
        ax.text(0.6, 3.0, "first.kind finds the instance's own value\n(it shadows the class attribute)",
                ha="left", va="bottom", fontsize=9, color=RED)
    ax.set_xlim(-0.2, 12.0)
    ax.set_ylim(-1.3, 7.2)
    _bare(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _validate_then_commit(plt, path: Path, old=(2, 5), new=(7, -1)) -> Path:
    """Two replace() designs after a bad input: change-as-you-go against candidate-then-commit."""
    old, new = list(old), list(new)
    bad_at = next((i for i, v in enumerate(new) if not (type(v) is int and v >= 0)), None)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0))

    def state(ax, x, label, text, colour, hatch=None, note=""):
        ax.add_patch(plt.Rectangle((x, 0.25), 2.25, 0.95, facecolor="white", edgecolor=colour, linewidth=2,
                                   hatch=hatch))
        ax.text(x + 1.125, 0.72, text, ha="center", va="center", fontsize=12, family="monospace",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(x + 1.125, 1.38, label, ha="center", va="bottom", fontsize=9.5)
        if note:
            ax.text(x + 1.125, 0.08, note, ha="center", va="top", fontsize=9.5, color=colour,
                    fontweight="bold")

    def arrow(ax, x):
        ax.annotate("", xy=(x + 0.7, 0.72), xytext=(x, 0.72),
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.5))

    ax = axes[0]
    partial = new[:bad_at] if bad_at is not None else new
    rejected = bad_at is not None
    steps = [("stored state\nbefore replace", str(old), "black", None, ""),
             ("1. clear the\nstored list", "[]", RED, "//", ""),
             (f"2. check and append\none at a time", str(partial), RED, "//", ""),
             (f"3. {new[bad_at]} fails the check:\nraise ValueError" if rejected else "3. all entries pass:\nreturn", str(partial),
              RED if rejected else GREEN, "//" if rejected else None,
              "stored state is now\na partial update" if rejected else "stored state is\nthe new list")]
    for i, (label, text, colour, hatch, note) in enumerate(steps):
        state(ax, i * 2.95, label, text, colour, hatch, note)
        if i < len(steps) - 1:
            arrow(ax, i * 2.95 + 2.25)
    outcome = "fails and leaves" if rejected else "succeeds and stores"
    ax.set_title(f"Change as you go: replace({new}) on {old} {outcome} {partial}", fontsize=11.5,
                 loc="left")

    ax = axes[1]
    steps = [("stored state\nbefore replace", str(tuple(old)), "black", None, ""),
             ("1. build the candidate\nin a local name", str(tuple(new)), BLUE, "..", "stored state untouched"),
             (f"2. check every entry\nof the candidate", str(tuple(new)), BLUE, "..", "stored state untouched"),
             (f"3. {new[bad_at]} fails the check:\nraise ValueError" if rejected else "3. all entries pass:\ncommit candidate",
              str(tuple(old if rejected else new)), GREEN, None,
              "stored state is\nexactly as before" if rejected else "stored state is\nthe new tuple")]
    for i, (label, text, colour, hatch, note) in enumerate(steps):
        state(ax, i * 2.95, label, text, colour, hatch, note)
        if i < len(steps) - 1:
            arrow(ax, i * 2.95 + 2.25)
    ax.set_title("Candidate first, commit last: the assignment  self._values = candidate  " +
                 ("is never reached" if rejected else "commits the tuple"),
                 fontsize=11.5, loc="left")
    for ax in axes:
        ax.set_xlim(-0.2, 11.4)
        ax.set_ylim(-0.75, 2.05)
        _bare(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _special_methods(plt, path: Path) -> Path:
    """A grid: what you write, the method Python calls for it, and what the object can do once it exists."""
    rows = [("Counts([2, 5])", "__init__(self, values)", "gives a new instance its starting state"),
            ("repr(c)   print(c)   f\"{c}\"", "__repr__(self)", "shows as Counts([2, 5]), not an address"),
            ("c == d      c != d", "__eq__(self, other)", "compares by stored values, not identity"),
            ("len(c)      if c:", "__len__(self)", "has a length; is false when the length is 0"),
            ("c[0]   c[0:2]   for x in c", "__getitem__(self, index)", "indexing, slicing and for loops"),
            ("double(5)  # Scale(2)", "__call__(self, x)", "the Scale instance is callable")]
    heads = ("what you write", "method Python calls on the class", "what the object can now do")
    widths = (3.6, 3.8, 5.0)
    xs = (0.0, widths[0], widths[0] + widths[1])
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    top = len(rows)
    for x, w, head in zip(xs, widths, heads):
        ax.add_patch(plt.Rectangle((x, top), w, 0.8, facecolor=LIGHT, edgecolor="black", linewidth=1.3))
        ax.text(x + w / 2, top + 0.4, head, ha="center", va="center", fontsize=11, fontweight="bold")
    for i, row in enumerate(rows):
        y = top - 1 - i
        for j, (x, w, cell) in enumerate(zip(xs, widths, row)):
            ax.add_patch(plt.Rectangle((x, y), w, 1.0, facecolor="white", edgecolor="black", linewidth=1.0))
            ax.text(x + 0.15, y + 0.5, cell, ha="left", va="center", fontsize=10.5,
                    family="monospace" if j < 2 else "sans-serif")
        ax.text(-0.25, y + 0.5, f"{i + 1}", ha="right", va="center", fontsize=11, fontweight="bold",
                color=BLUE)
    ax.text(-0.25, top + 0.4, "added", ha="right", va="center", fontsize=9.5, color=BLUE)
    ax.set_xlim(-1.1, sum(widths) + 0.2)
    ax.set_ylim(-0.2, top + 1.6)
    _bare(ax)
    ax.set_title("Each special method connects one piece of ordinary syntax to your class", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _module_tree(plt, path: Path, x: float = 2.0, first=(2.0, -1.0), second=(-3.0, 0.5)) -> Path:
    """A TwoStep module holding Affine, ReLU, Affine: the tree parameters() walks and the path of a call."""
    a = first[0] * x + first[1]
    r = a if a > 0 else 0.0
    out = second[0] * r + second[1]
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.add_patch(plt.Rectangle((3.6, 4.6), 4.8, 1.0, facecolor=LIGHT, edgecolor="black", linewidth=2))
    ax.text(6.0, 5.1, "model = TwoStep()      a Module", ha="center", va="center", fontsize=11.5,
            fontweight="bold")
    children = [(0.4, "model.first", f"Affine({first[0]}, {first[1]})", [f"weight = {first[0]}", f"bias = {first[1]}"],
                 BLUE, "//"),
                (4.4, "model.act", "ReLU()", ["(no parameters)"], GREY, None),
                (8.4, "model.second", f"Affine({second[0]}, {second[1]})",
                 [f"weight = {second[0]}", f"bias = {second[1]}"], BLUE, "//")]
    number = 1
    for x0, attr, title, params, colour, hatch in children:
        ax.add_patch(plt.Rectangle((x0, 1.6), 3.2, 1.9, facecolor="white", edgecolor=colour, linewidth=2))
        ax.text(x0 + 1.6, 3.2, title, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x0 + 1.6, 3.75, attr, ha="center", va="bottom", fontsize=10, family="monospace")
        ax.annotate("", xy=(x0 + 1.6, 4.1), xytext=(6.0, 4.6),
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.3))
        for i, p in enumerate(params):
            is_param = "=" in p
            y = 2.65 - 0.5 * i
            if is_param:
                ax.add_patch(plt.Rectangle((x0 + 0.75, y - 0.2), 2.2, 0.4, facecolor="white", edgecolor=ORANGE,
                                           linewidth=1.5, hatch=".."))
                ax.text(x0 + 0.45, y, f"{number}", ha="center", va="center", fontsize=11, fontweight="bold",
                        color=RED)
                number += 1
            ax.text(x0 + 1.85, y, p, ha="center", va="center", fontsize=10, family="monospace",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1) if is_param else None)
    ys = 0.75
    values = [f"x = {x}", f"{a}", f"{r}", f"{out}"]
    xs = [-0.3, 3.9, 7.9, 11.9]
    for i in range(3):
        ax.annotate("", xy=(xs[i + 1] - 0.35, ys), xytext=(xs[i] + 0.4, ys),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, linewidth=2))
    for xv, v in zip(xs, values):
        ax.text(xv, ys, v, ha="center", va="center", fontsize=11, fontweight="bold", color="black",
                bbox=dict(facecolor="white", edgecolor=GREEN, boxstyle="round"))
    for xm, text in ((2.0, "first(x)"), (6.0, "act(...)"), (10.0, "second(...)")):
        ax.text(xm, ys + 0.3, text, ha="center", va="bottom", fontsize=9.5, color=GREEN)
    ax.text(6.0, 0.05, "green path: model(x) calls forward, which calls each part in turn (each call goes "
                       "through __call__)", ha="center", va="center", fontsize=10, color=GREEN)
    ax.text(6.0, 6.15, "red numbers: the order in which model.parameters() yields the Parameter objects "
                       "(dotted orange boxes)", ha="center", va="center", fontsize=10, color=RED)
    ax.set_xlim(-1.2, 12.9)
    ax.set_ylim(-0.3, 6.9)
    _bare(ax)
    ax.set_title("A module is an object that holds parameters and other modules, and can be called", fontsize=13)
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
        _class_and_instances(plt, outdir / "060_class_and_instances.png"),
        _validate_then_commit(plt, outdir / "060_validate_then_commit.png"),
        _special_methods(plt, outdir / "060_special_methods.png"),
        _module_tree(plt, outdir / "060_module_tree.png"),
    ]
