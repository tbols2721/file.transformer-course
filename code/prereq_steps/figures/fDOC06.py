"""fDOC06.py -- figures for the document walkthrough prereq/documents/06_perceptron/TUTORIAL.md
(Rosenblatt 1958: fixed threshold cells, source sets and alpha gains; and, as a contrast, the textbook
mistake-driven perceptron with its convergence bound).

make(outdir) draws every figure of the tutorial into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every line also has
its own marker or line style and a text label, so no information is carried by colour alone.
Run as a script, it writes the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")

# ---------------------------------------------------------------------------------------------------------
# Data shared by several figures (the same numbers as the tutorial's snippets)
# ---------------------------------------------------------------------------------------------------------
SIX_NAMES = "ABCDEF"
SIX_X = [(0, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 1)]
SIX_Y = [+1, -1, +1, -1, +1, -1]
XOR_X = [(0, 0), (0, 1), (1, 0), (1, 1)]
XOR_Y = [-1, +1, +1, -1]

DETECTORS = [("00", (-1, -1), 0), ("11", (1, 1), 2), ("01", (-1, 1), 1), ("10", (1, -1), 1)]

EIGHT_EVENTS = [((1, 0, 1), 0), ((0, 1, 0), 1), ((1, 1, 0), 0), ((0, 0, 1), 0),
                ((1, 0, 0), 0), ((0, 1, 1), 1), ((1, 1, 1), 0), ((0, 1, 0), 1)]
M4 = [[1, 0, 1, 0], [0, 1, 1, 0]]


def perceptron_trace(points, labels, max_sweeps=50):
    """Mistake-driven perceptron on augmented inputs (x1, x2, 1), starting at zero.

    Returns the list of weight vectors (start plus one per update), the index of the point that caused
    each update, and the number of mistakes in each sweep."""
    w = (0, 0, 0)
    ws, who, per_sweep = [w], [], []
    for _ in range(max_sweeps):
        mistakes = 0
        for i, ((x1, x2), y) in enumerate(zip(points, labels)):
            xa = (x1, x2, 1)
            if y * sum(a * b for a, b in zip(w, xa)) <= 0:
                w = tuple(a + y * b for a, b in zip(w, xa))
                ws.append(w)
                who.append(i)
                mistakes += 1
        per_sweep.append(mistakes)
        if mistakes == 0:
            break
    return ws, who, per_sweep


def eight_event_history():
    """Values after each of the eight teacher-forced events of the four-cell fixture (exact fractions)."""
    V = [Fraction(1, 2), Fraction(1), Fraction(1, 4), Fraction(2)]
    hist = [list(V)]
    for x, y in EIGHT_EVENTS:
        raw = [x[0], x[1], int(x[0] + x[1] >= 1), x[2]]
        actual = [raw[j] * M4[y][j] for j in range(4)]
        V = [V[j] + actual[j] for j in range(4)]
        hist.append(list(V))
    return hist


def six_bit_arms():
    """Teacher-ordered free-score gap at each of the 200 events, for three arms, and I0 - I1 of the
    constant arm (the local six-bit study of section 7, computed by running the alpha rule)."""
    def raw(x):
        p = (x[0], x[1])
        det = [int(p == (0, 0)), int(p == (1, 1)), int(p == (0, 1)), int(p == (1, 0))]
        return [d for d in det for _ in range(3)] + list(x[2:])

    M = [[1] * 6 + [0] * 6 + [1] * 4, [0] * 6 + [1] * 6 + [1] * 4]
    family = sorted(p + s for p in itertools.product((0, 1), repeat=2)
                    for s in [(0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 0, 0), (1, 1, 1, 1)])
    schedule = family * 12 + family[:8]
    out = {}
    for arm in ("structured", "no reinforcement", "wrong feedback", "constant"):
        V, series = [1] * 16, []
        for x in schedule:
            a = [1] * 16 if arm == "constant" else raw(x)
            y = 0 if x[0] == x[1] else 1
            I = [sum(M[r][j] * a[j] * V[j] for j in range(16)) for r in (0, 1)]
            series.append(I[0] - I[1] if arm == "constant" else I[y] - I[1 - y])
            forced = 1 - y if arm == "wrong feedback" else y
            delta = [0] * 16 if arm == "no reinforcement" else [a[j] * M[forced][j] for j in range(16)]
            V = [v + d for v, d in zip(V, delta)]
        out[arm] = series
    return out


def order_counts():
    """Number of updates until a clean sweep, for every one of the 720 orders of the six points."""
    X = [(x1, x2, 1) for x1, x2 in SIX_X]
    counts = []
    for order in itertools.permutations(range(6)):
        w, t = [0, 0, 0], 0
        while True:
            clean = True
            for i in order:
                if SIX_Y[i] * sum(a * b for a, b in zip(w, X[i])) <= 0:
                    w = [a + SIX_Y[i] * b for a, b in zip(w, X[i])]
                    t += 1
                    clean = False
            if clean:
                break
        counts.append(t)
    return counts


# ---------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------
def _square_axes(ax, lo=-0.6, hi=1.6):
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.grid(True, color="#dddddd", linewidth=0.6)


def fig_detectors(plt, path):
    import numpy as np
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.2))
    g = np.linspace(-0.6, 1.6, 300)
    G0, G1 = np.meshgrid(g, g)
    for ax, (name, c, theta) in zip(axes, DETECTORS):
        _square_axes(ax)
        Z = c[0] * G0 + c[1] * G1
        ax.contourf(G0, G1, (Z >= theta).astype(float), levels=[0.5, 1.5], colors=[SKY], alpha=0.35)
        ax.contour(G0, G1, Z, levels=[theta], colors=[BLUE], linewidths=2)
        for x in XOR_X:
            z = c[0] * x[0] + c[1] * x[1]
            on = z >= theta
            ax.plot(*x, marker="o", markersize=13, markerfacecolor=ORANGE if on else "white",
                    markeredgecolor=BLACK, markeredgewidth=1.5, linestyle="none")
            ax.annotate(f"z={z}\n{'fires' if on else 'off'}", x, xytext=(8, -26), textcoords="offset points",
                        fontsize=9)
        sign = lambda v: "+" if v > 0 else "−"
        ax.set_title(f"{name} detector\n{sign(c[0])}x0 {sign(c[1])} x1 ≥ {theta}", fontsize=11)
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
    fig.suptitle("Each fixed detector fires at exactly one corner; the line is where z equals theta, "
                 "the shaded side is z ≥ theta (equality included)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_decision_rule(plt, path):
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    w, b = (-2, 1), 0
    g = np.linspace(-0.5, 3.5, 300)
    G0, G1 = np.meshgrid(g, g)
    S = w[0] * G0 + w[1] * G1 + b
    ax.contourf(G0, G1, (S > 0).astype(float), levels=[0.5, 1.5], colors=[SKY], alpha=0.35)
    ax.contour(G0, G1, S, levels=[0], colors=[BLUE], linewidths=2)
    ax.text(0.15, 3.15, "s > 0: predict +1", color=BLUE, fontsize=10)
    ax.text(2.3, 2.3, "s < 0: predict −1", color=BLACK, fontsize=10)
    ax.text(1.75, 3.05, "boundary −2·x1 + x2 = 0", color=BLUE, fontsize=10, rotation=0)
    for name, (x1, x2), y in zip("ABCD", SIX_X[:4], SIX_Y[:4]):
        s = w[0] * x1 + w[1] * x2 + b
        ax.plot(x1, x2, marker="^" if y > 0 else "s", markersize=12, linestyle="none",
                markerfacecolor=ORANGE if y > 0 else GREEN, markeredgecolor=BLACK)
        ax.annotate(f"{name}{(x1, x2)}  label {y:+d}\ns = {s}", (x1, x2), xytext=(10, 6),
                    textcoords="offset points", fontsize=9.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_title("Decision rule with w = (−2, 1), b = 0:\ntriangles are label +1, squares label −1; "
                 "all four lie on their own side", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_source_sets(plt, path):
    rows = [("member of S0  (row M[0,:])", [1, 0, 1, 0]),
            ("member of S1  (row M[1,:])", [0, 1, 1, 0]),
            ("stipulated raw activity", [1, 0, 1, 1]),
            ("actual = raw × M[0,:]   (right, y = 0)", [1, 0, 1, 0]),
            ("raw with S1 removed   (wrong)", [1, 0, 0, 1])]
    cats = ["cell 0\nexclusive\nto S0", "cell 1\nexclusive\nto S1", "cell 2\nshared\n", "cell 3\nin neither\nset"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, (label, vals) in enumerate(rows):
        yy = len(rows) - 1 - i
        for j, v in enumerate(vals):
            face = "#bbbbbb" if v else "white"
            if i == 3 and j == 3:
                face = YELLOW
            if i == 4 and j in (2, 3):
                face = PURPLE
            marked = (i == 3 and j == 3) or (i == 4 and j in (2, 3))
            ax.add_patch(plt.Rectangle((j, yy), 1, 1, facecolor=face, edgecolor=BLACK,
                                       hatch="xx" if marked else None, linewidth=2.5 if marked else 1))
            ax.text(j + 0.5, yy + 0.5, str(v), ha="center", va="center", fontsize=15,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1) if marked else None)
        ax.text(-0.15, yy + 0.5, label, ha="right", va="center", fontsize=10.5)
    for j, c in enumerate(cats):
        ax.text(j + 0.5, len(rows) + 0.15, c, ha="center", va="bottom", fontsize=10)
    ax.text(4.15, 1.5, "yellow, cross-hatched: raw-active\ncell 3 is inhibited (outside S0)", fontsize=9.5, va="center")
    ax.text(4.15, 0.5, "purple, cross-hatched: two wrong\ncells: shared 2 removed, 3 kept", fontsize=9.5, va="center")
    ax.set_xlim(-4.2, 6.4)
    ax.set_ylim(-0.2, len(rows) + 1.1)
    ax.axis("off")
    ax.set_title("Complementary inhibition keeps the forced response's whole source set, shared cell "
                 "included;\nremoving the other set instead gets cells 2 and 3 wrong", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_losses(plt, path):
    import numpy as np
    m = np.linspace(-3, 3, 601)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(m, (m <= 0).astype(float), color=BLACK, linewidth=2, drawstyle="steps-post",
            label="zero-one loss 1{m ≤ 0} (counts mistakes; slope 0 almost everywhere)")
    ax.plot(m, np.maximum(0, -m), color=BLUE, linestyle="--", linewidth=2.2,
            label="perceptron criterion max(0, −m): slope −1 for m < 0")
    ax.plot(m, np.maximum(0, 1 - m), color=ORANGE, linestyle="-.", linewidth=2.2,
            label="hinge max(0, 1 − m): slope −1 for m < 1")
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.annotate("left of the grey line:\na mistake, m = y (w·x) ≤ 0", xy=(-2.95, 0.45), fontsize=10, color=GREY)
    ax.set_xlabel("signed score m = y (w·x)   (positive means the right side of the boundary)")
    ax.set_ylabel("loss on one point")
    ax.set_ylim(-0.2, 4.2)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
    ax.set_title("Three losses of the signed score; where the slope in m is −1, the gradient in w is −y·x,\n"
                 "so a gradient step with step size 1 adds y·x: the perceptron update", fontsize=11)
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_eight_events(plt, path):
    hist = eight_event_history()
    t = list(range(9))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.0))
    styles = [(BLUE, "o", "-", "cell 0 (in S0 only)"), (ORANGE, "s", "--", "cell 1 (in S1 only)"),
              (GREEN, "^", "-.", "cell 2 (shared)"), (PURPLE, "D", ":", "cell 3 (in neither)")]
    for j, (col, mk, ls, lab) in enumerate(styles):
        vals = [float(h[j]) for h in hist]
        a1.plot(t, vals, color=col, marker=mk, linestyle=ls, linewidth=2, label=lab, drawstyle="steps-post")
        a1.annotate(f"{hist[-1][j]}", (8, vals[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color=col)
    a1.set_xlabel("events completed t")
    a1.set_ylabel("cell value V_j(t)")
    a1.set_title("Owned values: each step up is one alpha increment;\nevent 4 adds nothing, cell 3 never moves",
                 fontsize=11)
    a1.set_xticks(t)
    a1.set_xlim(-0.3, 8.9)
    a1.legend(fontsize=9.5, loc="upper left")
    a1.grid(True, color="#eeeeee")

    T0 = [float(h[0] + h[2]) for h in hist]
    T1 = [float(h[1] + h[2]) for h in hist]
    owned = [float(sum(h)) for h in hist]
    a2.plot(t, T0, color=BLUE, marker="o", linewidth=2, label="source total T0 = V0 + V2")
    a2.plot(t, T1, color=ORANGE, marker="s", linestyle="--", linewidth=2, label="source total T1 = V1 + V2")
    a2.plot(t, owned, color=BLACK, marker="x", linestyle=":", linewidth=2, label="sum of all four owned values")
    a2.annotate(f"gain {T0[-1] - T0[0]:g}", (8, T0[-1]), xytext=(6, 4), textcoords="offset points", color=BLUE)
    a2.annotate(f"gain {T1[-1] - T1[0]:g}", (8, T1[-1]), xytext=(6, -12), textcoords="offset points",
                color=ORANGE)
    a2.annotate(f"gain {owned[-1] - owned[0]:g}", (8, owned[-1]), xytext=(6, 0), textcoords="offset points")
    a2.set_xlabel("events completed t")
    a2.set_ylabel("total")
    a2.set_xticks(t)
    a2.set_xlim(-0.3, 9.2)
    a2.set_title("Source totals gain 11 and 10 (21 in all) while\nthe cells own only 14 increments", fontsize=11)
    a2.legend(fontsize=9.5, loc="upper left")
    a2.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_mistake_updates(plt, path):
    import numpy as np
    ws, who, _ = perceptron_trace(SIX_X, SIX_Y)
    n = len(ws)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12.6, 4.3 * rows))
    g = np.linspace(-0.7, 3.7, 300)
    G0, G1 = np.meshgrid(g, g)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        w = ws[k]
        S = w[0] * G0 + w[1] * G1 + w[2]
        if any(w):
            ax.contourf(G0, G1, (S > 0).astype(float), levels=[0.5, 1.5], colors=[SKY], alpha=0.35)
            ax.contour(G0, G1, S, levels=[0], colors=[BLUE], linewidths=2)
        for i, ((x1, x2), y) in enumerate(zip(SIX_X, SIX_Y)):
            s = w[0] * x1 + w[1] * x2 + w[2]
            ax.plot(x1, x2, marker="^" if y > 0 else "s", markersize=11, linestyle="none",
                    markerfacecolor=ORANGE if y > 0 else GREEN, markeredgecolor=BLACK)
            wrong = y * s <= 0
            ax.annotate(SIX_NAMES[i] + (" ✗" if wrong else ""), (x1, x2), xytext=(7, 5),
                        textcoords="offset points", fontsize=10, fontweight="bold" if wrong else "normal")
        if k > 0:
            x1, x2 = SIX_X[who[k - 1]]
            ax.plot(x1, x2, marker="o", markersize=22, markerfacecolor="none", markeredgecolor=PURPLE,
                    markeredgewidth=2)
            title = f"after update {k} (caused by {SIX_NAMES[who[k - 1]]})\nw = {w}"
            if w[1] != 0 and w[0] == 0 and -w[2] / w[1] < -0.7:
                ax.text(-0.55, -0.55, f"boundary x2 = {-w[2] / w[1]:g} lies below the frame:\n"
                        "the whole frame is on the + side", fontsize=8.5,
                        bbox=dict(facecolor="white", edgecolor=GREY))
        else:
            title = "start: w = (0, 0, 0)\nevery score is 0, so every point is a mistake"
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(-0.7, 3.7)
        ax.set_ylim(-0.7, 3.7)
        ax.set_aspect("equal")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.grid(True, color="#dddddd", linewidth=0.6)
    fig.suptitle("The mistake-driven perceptron, one update at a time. Triangles: label +1; squares: label −1; "
                 "shaded side: score > 0;\ncircle: the point that caused the update; ✗: a point the current "
                 "weights get wrong (score on the wrong side or exactly 0)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_gap_arms(plt, path):
    arms = six_bit_arms()
    t = list(range(1, 201))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    a1.plot(t, arms["structured"], color=BLUE, linewidth=1.6, label="structured, teacher forced: G = 3(1 + n_p)")
    a1.plot(t, arms["no reinforcement"], color=BLACK, linestyle="--", linewidth=2,
            label="no reinforcement: G = 3")
    a1.plot(t, arms["wrong feedback"], color=ORANGE, linestyle=":", linewidth=3,
            label="wrong feedback: G = 3 (same line)")
    a1.set_xlabel("event (one-based)")
    a1.set_ylabel("teacher-ordered gap G = I_y − I_(1−y)")
    a1.set_title("Gap before each event's gain: every arm is ≥ 3, so every arm\nclassifies all events "
                 "correctly; only the state differs", fontsize=11)
    a1.legend(fontsize=9.5, loc="upper left")
    a1.grid(True, color="#eeeeee")
    a2.plot(t, arms["constant"], color=PURPLE, marker=".", linestyle="-", linewidth=1, markersize=4,
            label="constant arm: I0 − I1 = 6(n0 − n1)")
    a2.axhline(0, color=GREY, linewidth=0.8)
    a2.set_ylim(-30, 40)
    a2.set_xlabel("event (one-based)")
    a2.set_ylabel("I0 − I1 (same for every input)")
    a2.set_title("Constant arm: the difference only tracks exposure counts;\nat 0 it abstains everywhere",
                 fontsize=11)
    a2.legend(fontsize=9.5, loc="upper right")
    a2.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xor_sweeps(plt, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1, 1.5]})
    _square_axes(a1)
    for (x1, x2), y in zip(XOR_X, XOR_Y):
        a1.plot(x1, x2, marker="^" if y > 0 else "s", markersize=14, linestyle="none",
                markerfacecolor=ORANGE if y > 0 else GREEN, markeredgecolor=BLACK)
        a1.annotate(f"{(x1, x2)} label {y:+d}", (x1, x2), xytext=(-30, 12), textcoords="offset points",
                    fontsize=9.5)
    a1.set_xlabel("x0")
    a1.set_ylabel("x1")
    a1.set_title("XOR: the +1 corners sit on one diagonal,\nthe −1 corners on the other; no line splits them",
                 fontsize=11)

    def per_sweep(features, labels, sweeps):
        w = [0] * len(features[0])
        out = []
        for _ in range(sweeps):
            k = 0
            for f, y in zip(features, labels):
                if y * sum(a * b for a, b in zip(w, f)) <= 0:
                    w = [a + y * b for a, b in zip(w, f)]
                    k += 1
            out.append(k)
        return out

    S = 20
    s = list(range(1, S + 1))
    raw = [(x1, x2, 1) for x1, x2 in XOR_X]
    det = [(int(p == (0, 0)), int(p == (1, 1)), int(p == (0, 1)), int(p == (1, 0)), 1) for p in XOR_X]
    six = [(x1, x2, 1) for x1, x2 in SIX_X]
    a2.plot(s, per_sweep(raw, XOR_Y, S), color=ORANGE, marker="s", linewidth=2,
            label="XOR, raw inputs (x0, x1, 1): 4 mistakes in every sweep")
    a2.plot(s, per_sweep(det, XOR_Y, S), color=BLUE, marker="o", linestyle="--", linewidth=2,
            label="XOR, four detector features + 1: clean from sweep 2")
    a2.plot(s, per_sweep(six, SIX_Y, S), color=GREEN, marker="^", linestyle=":", linewidth=2,
            label="the six separable points: clean from sweep 3")
    a2.set_xlabel("sweep (one pass over the points)")
    a2.set_ylabel("mistakes in the sweep")
    a2.set_xticks(range(0, S + 1, 2))
    a2.set_ylim(-0.3, 5.3)
    a2.legend(fontsize=9.5, loc="center right")
    a2.grid(True, color="#eeeeee")
    a2.set_title("Mistakes per sweep: never zero on raw XOR;\nzero once a representation makes it separable",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_novikoff(plt, path):
    import numpy as np
    ws, _, _ = perceptron_trace(SIX_X, SIX_Y)
    v = (-1, 1, 0)
    t = np.arange(len(ws))
    vw = [sum(a * b for a, b in zip(v, w)) for w in ws]
    ww = [sum(a * a for a in w) for w in ws]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    a1, a2, a3 = axes
    a1.plot(t, vw, color=BLUE, marker="o", linewidth=2, label="v·w_t (measured)")
    a1.plot(t, t, color=BLACK, linestyle="--", label="lower bound t·(min y v·x) = t·1")
    a1.set_title("Inequality 1: the alignment with v\ngrows by at least 1 per update", fontsize=11)
    a1.set_xlabel("updates t")
    a1.set_ylabel("v·w_t,  v = (−1, 1, 0)")
    a1.legend(fontsize=9.5)
    a2.plot(t, ww, color=ORANGE, marker="s", linewidth=2, label="|w_t|² (measured)")
    a2.plot(t, 11 * t, color=BLACK, linestyle="--", label="upper bound t·R² = 11t")
    a2.set_title("Inequality 2: the squared length\ngrows by at most R² = 11 per update", fontsize=11)
    a2.set_xlabel("updates t")
    a2.set_ylabel("|w_t|²")
    a2.legend(fontsize=9.5)
    tt = np.linspace(0, 30, 301)
    a3.plot(tt, tt, color=BLUE, linewidth=2, label="lower bound of v·w_t: t   (inequality 1)")
    a3.plot(tt, np.sqrt(22 * tt), color=ORANGE, linestyle="--", linewidth=2,
            label="upper bound of v·w_t: |v|·√(11 t) = √(22 t)")
    a3.plot(t, vw, color=GREEN, marker="o", linestyle="none", markersize=7, label="measured v·w_t, t = 0 to 5")
    a3.axvline(22, color=GREY, linestyle=":")
    a3.annotate("they cross at t = 22:\nno run can make more updates", (22, 22), xytext=(-150, 25),
                textcoords="offset points", fontsize=9.5, arrowprops=dict(arrowstyle="->", color=GREY))
    a3.set_title("Both must hold, and a line overtakes a square root:\nt ≤ v·w_t ≤ √(22 t) forces t ≤ 22",
                 fontsize=11)
    a3.set_xlabel("updates t")
    a3.set_ylabel("v·w_t and its two bounds")
    a3.legend(fontsize=9, loc="lower right")
    for ax in axes:
        ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_orders_hist(plt, path):
    counts = Counter(order_counts())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = list(range(0, 24))
    ax.bar(xs, [counts.get(k, 0) for k in xs], color=SKY, edgecolor=BLACK, hatch="//")
    for k, c in sorted(counts.items()):
        ax.annotate(str(c), (k, c), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5)
    ax.axvline(22, color=ORANGE, linestyle="--", linewidth=2)
    ax.annotate("Novikoff bound (R/γ)² = 22", (22, 150), xytext=(-170, 0), textcoords="offset points",
                color=ORANGE, fontsize=10, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_xlabel("updates made before the first clean sweep")
    ax.set_ylabel("number of orders (out of 720)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_title("All 720 presentation orders of the six points: between 2 and 7 updates,\n"
                 "far below the bound of 22, which holds for every order", fontsize=11)
    ax.grid(True, axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "detectors": fig_detectors,
    "decision_rule": fig_decision_rule,
    "source_sets": fig_source_sets,
    "losses": fig_losses,
    "eight_events": fig_eight_events,
    "mistake_updates": fig_mistake_updates,
    "gap_arms": fig_gap_arms,
    "xor_sweeps": fig_xor_sweeps,
    "novikoff": fig_novikoff,
    "orders_hist": fig_orders_hist,
}


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in FIGURES.items():
        path = outdir / f"DOC06_{name}.png"
        fn(plt, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
