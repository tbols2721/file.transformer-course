"""fNN05.py -- figures for neural-network chapter 05 (building a scalar automatic-differentiation engine).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every coloured
element also carries a text label or a distinct line style, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
PALE_BLUE, PALE_ORANGE, PALE_GREEN = "#e8f1f8", "#fdebd9", "#e3f4ee"


# ---------------------------------------------------------------- a small tape engine (mirrors the chapter)
def _leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def _add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def _mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def _tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    tape.append((loss, ((logit, _sigmoid(z) - target),)))
    return len(tape) - 1


def _sum_nodes(tape, nodes):
    total = nodes[0]
    for node in nodes[1:]:
        total = _add(tape, total, node)
    return total


def _backward(tape, output):
    gradient = [0.0] * len(tape)
    gradient[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def _initial_parameters(d, h, seed):
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)] + [0.0] * h
            + [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)] + [0.0])


def _tape_loss_and_gradient(parameters, d, h, examples):
    tape = []
    p = [_leaf(tape, number) for number in parameters]
    losses = []
    for x, target in examples:
        x_nodes = [_leaf(tape, number) for number in x]
        acts = []
        for j in range(h):
            products = [_mul(tape, p[j * d + k], x_nodes[k]) for k in range(d)]
            acts.append(_tanh(tape, _sum_nodes(tape, products + [p[d * h + j]])))
        products = [_mul(tape, p[d * h + h + j], acts[j]) for j in range(h)]
        losses.append(_binary_loss(tape, _sum_nodes(tape, products + [p[-1]]), target))
    objective = _mul(tape, _sum_nodes(tape, losses), _leaf(tape, 1.0 / len(losses)))
    gradient = _backward(tape, objective)
    return tape[objective][0], [gradient[node] for node in p]


def _plain_loss(parameters, d, h, examples):
    w = [parameters[j * d:(j + 1) * d] for j in range(h)]
    b = parameters[d * h:d * h + h]
    v = parameters[d * h + h:-1]
    losses = []
    for x, target in examples:
        act = [math.tanh(sum(wk * xk for wk, xk in zip(row, x)) + bias) for row, bias in zip(w, b)]
        z = sum(vj * aj for vj, aj in zip(v, act)) + parameters[-1]
        losses.append(max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z))))
    return sum(losses) / len(losses)


def _manual_gradient(parameters, d, h, examples):
    w = [parameters[j * d:(j + 1) * d] for j in range(h)]
    b = parameters[d * h:d * h + h]
    v = parameters[d * h + h:-1]
    c = parameters[-1]
    dw = [[0.0] * d for _ in range(h)]
    db, dv, dc = [0.0] * h, [0.0] * h, 0.0
    for x, target in examples:
        act = [math.tanh(sum(w[j][k] * x[k] for k in range(d)) + b[j]) for j in range(h)]
        z = sum(v[j] * act[j] for j in range(h)) + c
        dz = (_sigmoid(z) - target) / len(examples)
        dc += dz
        for j in range(h):
            dv[j] += dz * act[j]
            da = dz * v[j] * (1.0 - act[j] * act[j])
            db[j] += da
            for k in range(d):
                dw[j][k] += da * x[k]
    return [number for row in dw for number in row] + db + dv + [dc]


# ---------------------------------------------------------------- drawing helpers
def _node(ax, xy, text, face=PALE_BLUE, size=11, width=1.9, height=0.95, edge=BLACK, lw=1.4):
    from matplotlib.patches import FancyBboxPatch
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.04",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4)


def _clip(center, toward, box):
    """The point where the straight line from center toward `toward` leaves the box (half-width, half-height)."""
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    scale = min(box[0] / abs(dx) if dx else 1e9, box[1] / abs(dy) if dy else 1e9)
    return (center[0] + dx * scale, center[1] + dy * scale)


def _edge(ax, tail, tip, color=BLACK, style="-", lw=1.8, box=(1.2, 0.65), tip_box=None, rad=0.0):
    """An arrow between two boxes, from border to border, so that the arrowhead is always visible."""
    start = _clip(tail, tip, box)
    end = _clip(tip, tail, tip_box or box)
    ax.annotate("", xy=end, xytext=start, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=style, shrinkA=0,
                                shrinkB=0, mutation_scale=18, connectionstyle=f"arc3,rad={rad}"))


def _tag(ax, xy, text, color=BLACK, size=10, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))


def _blank(ax, xlim, ylim, title, size=12):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=size)


# ---------------------------------------------------------------- figures
def fig_three_routes(plt, path):
    """Error of a central finite difference against its step, with the automatic value marked."""
    def f(x):
        return math.tanh(x * x)
    x = 0.5
    t = math.tanh(x * x)
    exact = (1.0 - t * t) * (x + x)
    steps = [10.0 ** (-k / 2) for k in range(2, 29)]
    errors = [abs((f(x + h) - f(x - h)) / (2 * h) - exact) for h in steps]
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.loglog(steps, [max(e, floor) for e in errors], "o-", color=BLUE, label="central finite difference: |estimate − derivative|")
    ax.axhline(floor, color=ORANGE, linestyle="--", linewidth=2,
               label="automatic differentiation: error 0.0 here (drawn at the bottom edge)")
    best = min(range(len(steps)), key=errors.__getitem__)
    ax.annotate(f"smallest sampled error {errors[best]:.0e}\nat step h = {steps[best]:.0e}", xy=(steps[best], errors[best]),
                xytext=(steps[best] * 30, errors[best] * 1e-3 if errors[best] > 1e-13 else 3e-15), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.text(1e-2, 1e-10, "step too large:\nthe curve bends\n(truncation error)", fontsize=10, ha="center")
    ax.text(1e-12, 1e-10, "step too small:\nrounding in f is\ndivided by a tiny h", fontsize=10, ha="center")
    ax.set_xlabel("step h of the finite difference (logarithmic axis)", fontsize=11)
    ax.set_ylabel("absolute error of the derivative (logarithmic axis)", fontsize=11)
    ax.set_title("Derivative of tanh(x·x) at x = 0.5: sampled finite-difference errors; the automatic route has no step",
                 fontsize=11)
    ax.set_ylim(floor / 3, 1e-1)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_tape_records(plt, path):
    """The tape for x = 2, y = 3, s = x + y, f = s * x as a row of records with parent arrows."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    _blank(ax, (0, 16), (0, 7.2), "The tape is a list. A handle is a position in the list; a record is (value, parent occurrences)")
    records = [("0", "2.0", "( )", "leaf x"), ("1", "3.0", "( )", "leaf y"),
               ("2", "5.0", "((0, 1.0), (1, 1.0))", "s = x + y"), ("3", "10.0", "((2, 2.0), (0, 5.0))", "f = s × x")]
    xs = [2.0, 6.0, 10.0, 14.0]
    for cx, (index, value, parents, name) in zip(xs, records):
        _node(ax, (cx, 5.9), f"handle {index}", face="white", width=3.4, height=0.7)
        _node(ax, (cx, 4.9), f"value {value}", face=PALE_BLUE, width=3.4, height=0.9, size=12)
        _node(ax, (cx, 3.8), parents, face=PALE_ORANGE, width=3.4, height=0.9, size=9.5)
        ax.text(cx, 6.7, name, ha="center", fontsize=12, fontweight="bold")
    arrows = [(9.4, 2.4, 0.30, BLUE, "-", "partial 1.0"), (10.2, 6.0, 0.45, BLUE, "-", "partial 1.0"),
              (13.6, 10.6, 0.45, ORANGE, "--", "partial 2.0"), (14.4, 1.6, 0.42, ORANGE, "--", "partial 5.0")]
    for x0, x1, rad, color, style, label in arrows:
        ax.annotate("", xy=(x1, 3.32), xytext=(x0, 3.32), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, linestyle=style, mutation_scale=18,
                                    shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={-rad}"))
        _tag(ax, ((x0 + x1) / 2, 3.32 - rad * (x0 - x1) / 2), label, color)
    ax.text(8.0, 0.1, "Arrows point from a record to the EARLIER records it used (its parents). Solid: the parents of record 2. "
            "Dashed: the parents of record 3.", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _xy_graph(ax, adjoints=None, highlight=None, title=""):
    """Graph of f = (x + y) * x at x = 2, y = 3. adjoints: dict name -> text."""
    _blank(ax, (0, 10), (0, 7), title, size=11)
    pos = {"x": (1.5, 5.3), "y": (1.5, 1.7), "s": (5.0, 1.7), "f": (8.5, 3.5)}
    text = {"x": "x\nvalue 2", "y": "y\nvalue 3", "s": "s = x + y\nvalue 5", "f": "f = s × x\nvalue 10"}
    edges = [("x", "s", "1", (2.45, 3.3)), ("y", "s", "1", (3.25, 1.35)), ("s", "f", "2", (6.9, 2.2)),
             ("x", "f", "5", (5.0, 4.75))]
    for name, xy in pos.items():
        face = PALE_GREEN if name in ("x", "y") else PALE_BLUE
        _node(ax, xy, text[name], face=face, width=2.3, height=1.15, size=10)
    for tail, tip, label, where in edges:
        hot = highlight == (tail, tip)
        _edge(ax, pos[tail], pos[tip], color=ORANGE if hot else BLACK, lw=3.0 if hot else 1.6, box=(1.22, 0.65))
        _tag(ax, where, f"∂ = {label}", ORANGE if hot else BLACK, size=10)
    if adjoints:
        offsets = {"x": (0, 1.0), "y": (0, -1.0), "s": (0, -1.0), "f": (0, 1.0)}
        for name, value in adjoints.items():
            x, y = pos[name]
            dx, dy = offsets[name]
            ax.text(x + dx, y + dy, f"adjoint {value}", ha="center", va="center", fontsize=10, color=PURPLE,
                    fontweight="bold")


def fig_graph_forward(plt, path):
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    _xy_graph(ax, title="Computation graph of f = (x + y)·x at x = 2, y = 3.\n"
                        "Boxes hold values (forward pass); each arrow carries the local partial ∂ of its child")
    ax.text(5.0, 0.35, "x has two outgoing arrows: one into the sum and one into the product. Two uses, two contributions.",
            ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_reverse_sweep(plt, path):
    """Four panels: the adjoint table after each of the four multiply-add steps."""
    steps = [
        ({"x": "0", "y": "0", "s": "0 + 1·2 = 2", "f": "1 (seed)"}, ("s", "f"), "Step 1: child f sends 1 × 2 to s"),
        ({"x": "0 + 1·5 = 5", "y": "0", "s": "2", "f": "1"}, ("x", "f"), "Step 2: child f sends 1 × 5 to x"),
        ({"x": "5 + 2·1 = 7", "y": "0", "s": "2", "f": "1"}, ("x", "s"), "Step 3: child s sends 2 × 1 to x (ADDED to the 5)"),
        ({"x": "7", "y": "0 + 2·1 = 2", "s": "2", "f": "1"}, ("y", "s"), "Step 4: child s sends 2 × 1 to y"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    for ax, (adjoints, hot, title) in zip(axes.ravel(), steps):
        _xy_graph(ax, adjoints=adjoints, highlight=hot, title=title)
    fig.suptitle("The backward pass on f = (x + y)·x: each step multiplies a child's adjoint by one local partial ∂ "
                 "and adds it to a parent.\nThe thick arrow is the edge in use. Final adjoints: x = 7, y = 2.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_shared_node_order(plt, path):
    """Left: the graph of L = 3q + (q + x). Right: the adjoint of x under a valid and an invalid order."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.0), gridspec_kw={"width_ratios": [1.35, 1]})
    _blank(ax, (0, 11), (0, 7.4), "L = 3q + (q + x) with q = x·x, at x = 2: the node q is used twice", size=11)
    pos = {"x": (1.3, 3.7), "q": (4.2, 3.7), "r": (7.1, 5.7), "s": (7.1, 1.7), "L": (9.8, 3.7)}
    text = {"x": "x\nvalue 2\nadjoint 17", "q": "q = x·x\nvalue 4\nadjoint 4", "r": "r = 3q\nvalue 12\nadjoint 1",
            "s": "s = q + x\nvalue 6\nadjoint 1", "L": "L = r + s\nvalue 18\nadjoint 1"}
    for name, xy in pos.items():
        _node(ax, xy, text[name], face=PALE_GREEN if name == "x" else PALE_BLUE, width=2.0, height=1.6, size=9.5)
    for dy, rad in ((0.4, -0.3), (-0.4, 0.3)):
        ax.annotate("", xy=(4.2 - 1.07, 3.7 + dy), xytext=(1.3 + 1.07, 3.7 + dy), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.8, mutation_scale=18, shrinkA=0, shrinkB=0,
                                    connectionstyle=f"arc3,rad={rad}"))
    _tag(ax, (2.75, 4.55), "∂ = 2")
    _tag(ax, (2.75, 2.85), "∂ = 2")
    _edge(ax, pos["q"], pos["r"], box=(1.07, 0.87))
    _tag(ax, (5.5, 4.95), "∂ = 3")
    _edge(ax, pos["q"], pos["s"], box=(1.07, 0.87))
    _tag(ax, (5.5, 2.45), "∂ = 1")
    _edge(ax, pos["r"], pos["L"], box=(1.07, 0.87))
    _tag(ax, (8.6, 4.95), "∂ = 1")
    _edge(ax, pos["s"], pos["L"], box=(1.07, 0.87))
    _tag(ax, (8.6, 2.45), "∂ = 1")
    ax.annotate("", xy=(6.03, 1.3), xytext=(1.3, 2.83), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.6, mutation_scale=16, connectionstyle="arc3,rad=0.35"))
    _tag(ax, (3.2, 0.9), "∂ = 1  (x used directly by s)")
    ax.text(5.5, 7.0, "adjoint of q = 1·3 (from r) + 1·1 (from s) = 4.   adjoint of x = 4·2 + 4·2 + 1·1 = 17", ha="center",
            fontsize=10, color=PURPLE)
    labels = ["valid order\nL, s, r, q, x", "invalid order\nL, r, q, s, x"]
    values = [17.0, 13.0]
    bars = bx.bar(labels, values, color=[BLUE, ORANGE], edgecolor=BLACK, width=0.55)
    bars[1].set_hatch("//")
    for bar, value, note in zip(bars, values, ["17 = 16 + 1\n(all of q's adjoint, 4,\nwas sent to x)",
                                               "13 = 12 + 1\n(q sent only 3 to x;\nthe 1 from s came too late)"]):
        bx.text(bar.get_x() + bar.get_width() / 2, value + 0.4, note, ha="center", fontsize=10)
    bx.axhline(17, color=BLACK, linestyle=":", linewidth=1.2)
    bx.text(0.5, 17.25, "true derivative 17", ha="center", fontsize=9)
    bx.set_ylim(0, 23)
    bx.set_xlim(-0.5, 1.5)
    bx.set_ylabel("computed dL/dx", fontsize=11)
    bx.set_title("Processing q before its child s loses a contribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_local_slopes(plt, path):
    """tanh with tangent lines at three inputs: the stored partial is the slope there."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    zs = [k / 50 for k in range(-200, 201)]
    ax.plot(zs, [math.tanh(z) for z in zs], color=BLUE, linewidth=2.2, label="t = tanh(z)")
    styles = [("-", ORANGE), ("--", GREEN), (":", PURPLE)]
    for (z0, (style, color)) in zip((0.0, 1.0, 2.5), styles):
        t0 = math.tanh(z0)
        slope = 1.0 - t0 * t0
        ax.plot([z0 - 0.9, z0 + 0.9], [t0 - 0.9 * slope, t0 + 0.9 * slope], color=color, linestyle=style, linewidth=2.6,
                label=f"tangent at z = {z0}: slope 1 − t² = {slope:.4f}")
        ax.plot([z0], [t0], "o", color=BLACK, markersize=6, zorder=5)
    ax.axhline(0, color=BLACK, linewidth=0.8)
    ax.axvline(0, color=BLACK, linewidth=0.8)
    ax.set_xlabel("input z of the tanh node", fontsize=11)
    ax.set_ylabel("output t = tanh(z)", fontsize=11)
    ax.set_title("The stored local partial is the slope of the\nprimitive at the stored input", fontsize=11)
    ax.grid(True, color="#dddddd")
    ax.legend(fontsize=9.5, loc="lower right")
    zz = [k / 4 for k in range(0, 89)]
    stored = [1.0 - math.tanh(z) ** 2 for z in zz]
    real = [1.0 / math.cosh(z) ** 2 for z in zz]
    floor = 1e-20
    bx.semilogy(zz, real, color=BLUE, linewidth=2.2, label="real derivative 1/cosh(z)²")
    bx.semilogy(zz, [max(s, floor) for s in stored], "o", color=ORANGE, markersize=4,
                label="stored float 1 − t·t (a stored 0.0 is drawn at the bottom edge)")
    bx.axhline(2.220446049250313e-16, color=GREY, linestyle="--", linewidth=1)
    bx.text(0.3, 4e-16, "2.2e-16 = sys.float_info.epsilon: the smallest nonzero 1 − t·t", fontsize=9, color=GREY)
    bx.set_ylim(floor / 3, 3)
    bx.set_xlabel("input z of the tanh node", fontsize=11)
    bx.set_ylabel("local partial (logarithmic axis)", fontsize=11)
    bx.set_title("Saturation: beyond z ≈ 19 the stored partial is exactly 0.0\nalthough the real derivative is positive",
                 fontsize=11)
    bx.grid(True, color="#dddddd")
    bx.legend(fontsize=9.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_path_count(plt, path):
    """Multiply-add steps against graph depth: one visit per node versus one visit per path."""
    ns = list(range(1, 21))
    sweep = [2 * n for n in ns]
    paths = [2 ** (n + 1) - 2 for n in ns]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.semilogy(ns, sweep, "o-", color=BLUE, label="reverse topological sweep: 2n steps (one per edge)")
    ax.semilogy(ns, paths, "s--", color=ORANGE, label="push every path separately: 2ⁿ⁺¹ − 2 steps")
    ax.annotate("n = 18: 36 steps", xy=(18, 36), xytext=(11.5, 8), fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.annotate("n = 18: 524,286 steps", xy=(18, 524286), xytext=(9.0, 3e5), fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.set_xticks(ns[1::2])
    ax.set_xlabel("n = number of doublings y ← y + y (each node uses the previous node twice)", fontsize=11)
    ax.set_ylabel("multiply-add steps in the backward pass (logarithmic axis)", fontsize=10.5)
    ax.set_title("Both methods give dy/dx = 2ⁿ. Accumulating at each node before passing on\nkeeps the work proportional "
                 "to the number of edges, not the number of paths", fontsize=11)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_routes_agreement(plt, path):
    """Per-parameter differences between the tape gradient and two other routes, with their allowances."""
    d, h = 2, 3
    examples = (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))
    p = _initial_parameters(d, h, 7)
    _, g_tape = _tape_loss_and_gradient(p, d, h, examples)
    g_manual = _manual_gradient(p, d, h, examples)
    g_fd = []
    for i, original in enumerate(p):
        plus, minus = list(p), list(p)
        plus[i], minus[i] = original + 1e-5, original - 1e-5
        g_fd.append((_plain_loss(plus, d, h, examples) - _plain_loss(minus, d, h, examples)) / (plus[i] - minus[i]))
    floor = 1e-19
    idx = list(range(len(p)))
    man = [max(abs(a - b), floor) for a, b in zip(g_tape, g_manual)]
    fd = [max(abs(a - b), floor) for a, b in zip(g_tape, g_fd)]
    allow_man = [1e-12 + 1e-10 * max(abs(a), abs(b)) for a, b in zip(g_tape, g_manual)]
    allow_fd = [1e-8 + 1e-5 * max(abs(a), abs(b)) for a, b in zip(g_tape, g_fd)]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.semilogy(idx, fd, "s", color=ORANGE, markersize=8, label="|tape − finite difference|")
    ax.semilogy(idx, allow_fd, "--", color=ORANGE, label="allowance 1e-8 + 1e-5·max(|a|,|b|) for finite differences")
    ax.semilogy(idx, man, "o", color=BLUE, markersize=8, label="|tape − manual formulas| (an exact 0 is drawn at the bottom edge)")
    ax.semilogy(idx, allow_man, ":", color=BLUE, linewidth=2, label="allowance 1e-12 + 1e-10·max(|a|,|b|) for the manual route")
    labels = ([f"w{j}{k}" for j in range(h) for k in range(d)] + [f"b{j}" for j in range(h)]
              + [f"v{j}" for j in range(h)] + ["c"])
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(floor / 3, 1e3)
    ax.set_xlabel("parameter (13 coordinates of the 2-input, 3-hidden network, seed 7)", fontsize=11)
    ax.set_ylabel("absolute difference between two routes (logarithmic axis)", fontsize=10.5)
    ax.set_title("Each marker must lie below its own allowance line. The two comparisons have different sizes of error\n"
                 "because finite differences carry truncation error (and amplified rounding); the manual formulas carry only rounding",
                 fontsize=10.5)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=9, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xor_training(plt, path, steps=4000):
    """Training loss for the five declared seeds, with the gate line."""
    xor = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
    colors = [BLUE, ORANGE, GREEN, PURPLE, BLACK]
    for seed, style, color in zip(range(5), styles, colors):
        p = _initial_parameters(2, 4, seed)
        xs, ys = [], []
        for step in range(steps + 1):
            loss, gradient = _tape_loss_and_gradient(p, 2, 4, xor)
            if step % 20 == 0:
                xs.append(step)
                ys.append(loss)
            if step < steps:
                p = [value - 0.5 * slope for value, slope in zip(p, gradient)]
        ax.semilogy(xs, ys, linestyle=style, color=color, linewidth=2, label=f"seed {seed}: final loss {loss:.5f}")
    ax.axhline(0.03, color=GREY, linewidth=1.5)
    ax.text(2300, 0.034, "gate: final mean loss below 0.03", fontsize=10, color=GREY)
    ax.axhline(math.log(2), color=GREY, linewidth=1, linestyle=":")
    ax.text(1300, 0.75, "ln 2 ≈ 0.693: loss of always answering probability 0.5", fontsize=9, color=GREY)
    ax.set_xlabel("full-batch gradient-descent update (learning rate 0.5)", fontsize=11)
    ax.set_ylabel("mean binary loss on the four XOR rows (logarithmic axis)", fontsize=10.5)
    ax.set_title("XOR trained with the scalar tape engine: a new 146-node tape is built for every update", fontsize=11)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN05_three_routes_error.png", fig_three_routes), ("NN05_tape_records.png", fig_tape_records),
            ("NN05_graph_forward.png", fig_graph_forward), ("NN05_reverse_sweep.png", fig_reverse_sweep),
            ("NN05_shared_node_order.png", fig_shared_node_order), ("NN05_local_slopes.png", fig_local_slopes),
            ("NN05_path_count.png", fig_path_count), ("NN05_routes_agreement.png", fig_routes_agreement),
            ("NN05_xor_training.png", fig_xor_training)]
    paths = []
    for name, job in jobs:
        path = outdir / name
        job(plt, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    for made in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")):
        print(made)
