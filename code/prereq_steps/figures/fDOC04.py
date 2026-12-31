"""fDOC04.py -- figures for prereq document 04 (Learning representations by back-propagating errors),
step-by-step layer.

make(outdir) draws every figure of the tutorial into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; lines also differ
by style, points by marker shape, and every number that matters is printed as text, so no information
is carried by colour alone. Run as a script to write the tracked copies into prereq/figures/.

The helper functions (forward, train_xor, figure1_hidden) are also used by the notebook
pqDOC04_learning_representations_by_backprop.
"""
from __future__ import annotations

import math
from itertools import product
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9"

# The 2-2-1 practice network of the tutorial's step-by-step layer, flat order W1 (row-major, in x out), b1, W2, b2.
START = (0.5, -0.3, -0.4, 0.8, 0.1, 0.2, 0.7, -0.6, 0.05)
XOR_X = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
XOR_D = (0.0, 1.0, 1.0, 0.0)


def _sig(t):
    return 1.0 / (1.0 + math.exp(-t))


def hand_case():
    """Forward and backward values of the 2-2-1 network for input (1, 0), target 1."""
    w31, w41, w32, w42, b3, b4, w53, w54, b5 = START
    y1, y2, d = 1.0, 0.0, 1.0
    x3 = y1 * w31 + y2 * w32 + b3
    x4 = y1 * w41 + y2 * w42 + b4
    y3, y4 = _sig(x3), _sig(x4)
    x5 = y3 * w53 + y4 * w54 + b5
    y5 = _sig(x5)
    dy5 = y5 - d
    dx5 = dy5 * y5 * (1 - y5)
    dy3, dy4 = dx5 * w53, dx5 * w54
    dx3, dx4 = dy3 * y3 * (1 - y3), dy4 * y4 * (1 - y4)
    return dict(y1=y1, y2=y2, x3=x3, x4=x4, y3=y3, y4=y4, x5=x5, y5=y5, dy5=dy5, dx5=dx5,
                dy3=dy3, dy4=dy4, dx3=dx3, dx4=dx4,
                dy1=dx3 * w31 + dx4 * w41, dy2=dx3 * w32 + dx4 * w42,
                g=dict(w31=dx3 * y1, w32=dx3 * y2, b3=dx3, w41=dx4 * y1, w42=dx4 * y2, b4=dx4,
                       w53=dx5 * y3, w54=dx5 * y4, b5=dx5))


def xor_forward(np, theta):
    X, d = np.array(XOR_X), np.array(XOR_D)
    W1, b1, W2, b2 = theta[:4].reshape(2, 2), theta[4:6], theta[6:8], theta[8]
    H = 1 / (1 + np.exp(-(X @ W1 + b1)))
    y = 1 / (1 + np.exp(-(H @ W2 + b2)))
    return X, d, H, y


def train_xor(np, sweeps=2000, eps=0.1, alpha=0.9, start=START):
    """Letter's rule: summed gradient over the 4 cases, equation (9). Returns errors[k] = E(theta_k), k=0..sweeps-1, and theta_sweeps."""
    theta, velocity, errors = np.array(start, dtype=float), np.zeros(9), []
    for _ in range(sweeps):
        X, d, H, y = xor_forward(np, theta)
        errors.append(0.5 * float(((y - d) ** 2).sum()))
        W2 = theta[6:8]
        dx5 = (y - d) * y * (1 - y)
        dxh = np.outer(dx5, W2) * H * (1 - H)
        g = np.concatenate([(X.T @ dxh).ravel(), dxh.sum(0), H.T @ dx5, [dx5.sum()]])
        velocity = alpha * velocity - eps * g
        theta = theta + velocity
    return np.array(errors), theta


def figure1_hidden(np):
    """Hidden outputs and output of the rounded Figure 1 network on all 64 inputs."""
    X = np.array(list(product((0.0, 1.0), repeat=6)))
    Y = np.all(X == X[:, ::-1], axis=1)
    W1 = np.array([[14.2, -14.2], [-3.6, 3.6], [7.2, -7.1], [-7.2, 7.1], [3.6, -3.6], [-14.2, 14.2]])
    H = 1 / (1 + np.exp(-(X @ W1 + np.array([-1.1, -1.1]))))
    P = 1 / (1 + np.exp(-(H @ np.array([-8.8, -8.8]) + 6.4)))
    return X, Y, H, P


def fig_network_221(plt, np, path):
    v = hand_case()
    w31, w41, w32, w42, b3, b4, w53, w54, b5 = START
    pos = {1: (0.0, 0.0), 2: (4.0, 0.0), 3: (0.0, 2.2), 4: (4.0, 2.2), 5: (2.0, 4.4)}
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    edges = [(1, 3, w31), (2, 3, w32), (1, 4, w41), (2, 4, w42), (3, 5, w53), (4, 5, w54)]
    grads = {(1, 3): v["g"]["w31"], (2, 3): v["g"]["w32"], (1, 4): v["g"]["w41"], (2, 4): v["g"]["w42"],
             (3, 5): v["g"]["w53"], (4, 5): v["g"]["w54"]}
    for a, b, w in edges:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        ax.annotate("", xy=(xb, yb - 0.32), xytext=(xa, ya + 0.32),
                    arrowprops=dict(arrowstyle="-|>", color=BLACK if w > 0 else ORANGE,
                                    lw=1.6, linestyle="-" if w > 0 else "--"))
        crossing = a in (1, 2) and b in (3, 4) and a + 2 != b
        t = 0.3 if crossing else 0.5
        mx, my = xa + t * (xb - xa), ya + t * (yb - ya)
        ax.text(mx, my, f"w{b}{a} = {w:+.1f}\ndE/dw = {grads[(a, b)] + 0.0:+.6f}", ha="center", va="center",
                fontsize=9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREY, lw=0.6))
    for u, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.32, fc=SKY if u in (3, 4) else ("white" if u in (1, 2) else "#F0E442"),
                                ec=BLACK, lw=1.5, zorder=3))
        ax.text(x, y, str(u), ha="center", va="center", fontsize=14, fontweight="bold", zorder=4)
    side = {1: -1, 2: 1, 3: -1, 4: 1, 5: 1}
    info = {
        1: f"input y1 = 1\ndE/dy1 = {v['dy1']:+.6f}",
        2: f"input y2 = 0\ndE/dy2 = {v['dy2']:+.6f}",
        3: f"bias b3 = {b3:+.1f}\nx3 = {v['x3']:+.6f}\ny3 = {v['y3']:.6f}\ndE/dy3 = {v['dy3']:+.6f}\ndE/dx3 = {v['dx3']:+.6f}",
        4: f"bias b4 = {b4:+.1f}\nx4 = {v['x4']:+.6f}\ny4 = {v['y4']:.6f}\ndE/dy4 = {v['dy4']:+.6f}\ndE/dx4 = {v['dx4']:+.6f}",
        5: f"bias b5 = {b5:+.2f}\nx5 = {v['x5']:+.6f}\ny5 = {v['y5']:.6f}  (target d = 1)\ndE/dy5 = {v['dy5']:+.6f}\ndE/dx5 = {v['dx5']:+.6f}",
    }
    for u, (x, y) in pos.items():
        s = side[u]
        ax.text(x + s * 0.5, y, info[u], ha="left" if s > 0 else "right", va="center", fontsize=9.5,
                family="monospace", bbox=dict(boxstyle="square,pad=0.3", fc="#F7F7F7", ec=BLACK, lw=0.8))
    ax.text(2.0, -0.85, "forward pass: upwards (equations 1, 2)    backward pass: downwards (equations 4-7)\n"
            "solid black arrow: positive weight    dashed orange arrow: negative weight",
            ha="center", va="center", fontsize=9.5)
    ax.set_xlim(-3.4, 7.6)
    ax.set_ylim(-1.2, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2-2-1 sigmoid network, one training case: input (1, 0), target 1", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_sigmoid(plt, np, path):
    v = hand_case()
    t = np.linspace(-8, 8, 400)
    s = 1 / (1 + np.exp(-t))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pts = [("unit 3", v["x3"], v["y3"], "o"), ("unit 4", v["x4"], v["y4"], "s"), ("unit 5", v["x5"], v["y5"], "^")]
    axes[0].plot(t, s, color=BLUE, lw=2, label="y = 1/(1 + e^(-x))")
    axes[1].plot(t, s * (1 - s), color=BLUE, lw=2, label="dy/dx = y(1 - y)")
    for ax in axes:
        ax.axvspan(-8, -5, color=GREY, alpha=0.15)
        ax.axvspan(5, 8, color=GREY, alpha=0.15)
        ax.set_xlabel("total input x")
        ax.grid(alpha=0.3)
    for name, x, y, m in pts:
        axes[0].plot([x], [y], m, color=ORANGE, ms=8, mec=BLACK)
        axes[1].plot([x], [y * (1 - y)], m, color=ORANGE, ms=8, mec=BLACK)
    axes[0].text(-7.8, 0.9, "units 3 (circle), 4 (square), 5 (triangle)\nall near the steep middle", fontsize=9)
    axes[1].text(-7.8, 0.235, "max 0.25 at x = 0", fontsize=9)
    axes[1].text(-7.8, 0.03, "saturated:\nslope < 0.007", fontsize=9)
    axes[1].text(5.2, 0.03, "saturated:\nslope < 0.007", fontsize=9)
    axes[1].text(1.6, 0.16, f"unit 3: {v['y3'] * (1 - v['y3']):.6f}\nunit 4: {v['y4'] * (1 - v['y4']):.6f}\n"
                 f"unit 5: {v['y5'] * (1 - v['y5']):.6f}", fontsize=9)
    axes[0].set_ylabel("output y")
    axes[1].set_ylabel("slope y(1 - y)")
    axes[0].set_title("sigmoid, equation (2)")
    axes[1].set_title("its slope, the factor in equation (5)")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[1].legend(loc="center left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_seeds(plt, np, path):
    p = np.linspace(0.001, 0.999, 400)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(p, (p - 1) * p * (1 - p), color=BLUE, lw=2, label="half squared error: (p - 1) p (1 - p)")
    ax.plot(p, p - 1, color=ORANGE, lw=2, ls="--", label="cross-entropy: p - 1")
    ph = hand_case()["y5"]
    ax.plot([ph], [(ph - 1) * ph * (1 - ph)], "o", color=BLUE, mec=BLACK, ms=8)
    ax.plot([ph], [ph - 1], "s", color=ORANGE, mec=BLACK, ms=8)
    ax.annotate(f"hand case p = {ph:.3f}: {(ph - 1) * ph * (1 - ph):.6f}", (ph, (ph - 1) * ph * (1 - ph)),
                xytext=(0.15, -0.28), fontsize=9, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate(f"{ph - 1:.6f}", (ph, ph - 1), xytext=(0.66, -0.62), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("confidently wrong (p near 0):\nalmost no signal", (0.02, -0.02),
                xytext=(0.04, -0.44), fontsize=9, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("output p (target 1)")
    ax.set_ylabel("seed dE/dx at the output")
    ax.set_title("backward-pass seed for target 1: squared error against cross-entropy")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xor_loss(plt, np, path, sweeps=6000):
    e_m, _ = train_xor(np, sweeps, 0.1, 0.9)
    e_p, _ = train_xor(np, sweeps, 0.1, 0.0)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(e_m, color=BLUE, lw=2, label="with momentum, alpha = 0.9")
    ax.plot(e_p, color=ORANGE, lw=2, ls="--", label="without momentum, alpha = 0")
    ax.axhline(0.05, color=BLACK, ls=":", lw=1)
    ax.text(sweeps * 0.42, 0.06, "E = 0.05", ha="right", fontsize=9)
    for e, name, dy in ((e_m, "alpha 0.9", 0.12), (e_p, "alpha 0", 0.12)):
        hit = int(np.argmax(e < 0.05)) if (e < 0.05).any() else None
        if hit is not None:
            ax.plot([hit], [e[hit]], "v", color=BLACK, ms=7)
            ax.annotate(f"{name}: first below 0.05\nafter {hit} updates", (hit, e[hit]), xytext=(hit + 150 if hit < 0.6 * sweeps else hit - 1900, e[hit] + dy),
                        fontsize=9, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlabel("completed updates k (one update after all 4 cases)")
    ax.set_ylabel("total error E(theta_k)")
    ax.set_title("2-2-1 network learning XOR, epsilon = 0.1, same start")
    ax.set_ylim(0, 0.55)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _hidden_panel(ax, np, theta, title, offsets):
    X, d, H, y = xor_forward(np, theta)
    W2, b2 = theta[6:8], theta[8]
    u = np.linspace(0, 1, 200)
    if abs(W2[1]) > 1e-12:
        ax.plot(u, -(W2[0] * u + b2) / W2[1], color=BLACK, ls="--", lw=1.2, label="output = 0.5")
    for (x1, x2), target, h, out in zip(X.astype(int).tolist(), d, H, y):
        marker, face = ("o", BLUE) if target == 1 else ("s", "white")
        ax.plot([h[0]], [h[1]], marker, ms=11, mfc=face, mec=BLUE if target == 1 else ORANGE, mew=2)
        dx, dy = offsets[(x1, x2)]
        ax.text(h[0] + dx, h[1] + dy, f"({x1},{x2}) d={int(target)}\np={out:.2f}", fontsize=9)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("hidden output y3")
    ax.set_ylabel("hidden output y4")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)


def fig_xor_hidden(plt, np, path, sweeps=2000):
    _, trained = train_xor(np, sweeps, 0.1, 0.9)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    _hidden_panel(axes[0], np, np.array(START), "before training (starting weights)",
                  {(0, 0): (-0.25, -0.09), (0, 1): (-0.30, -0.07), (1, 0): (0.04, -0.07), (1, 1): (0.04, 0.03)})
    _hidden_panel(axes[1], np, trained, f"after {sweeps} sweeps (epsilon 0.1, alpha 0.9)",
                  {(0, 0): (0.04, -0.12), (0, 1): (-0.30, -0.08), (1, 0): (0.04, 0.05), (1, 1): (0.05, 0.0)})
    axes[0].text(0.02, 0.02, "the four points form a crossed square:\nno straight line separates circles from squares",
                 fontsize=9)
    axes[1].text(0.35, 0.25, "the two target-0 cases now overlap;\none line separates the classes", fontsize=9)
    axes[1].legend(loc="center right", fontsize=9)
    fig.suptitle("XOR cases in the plane of the two hidden outputs: filled circle = target 1, open square = target 0",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_figure1_hidden(plt, np, path):
    X, Y, H, P = figure1_hidden(np)
    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.plot(H[~Y, 0], H[~Y, 1], "x", color=ORANGE, ms=9, mew=2, label="nonsymmetric (56)")
    ax.plot(H[Y, 0], H[Y, 1], "o", color=BLUE, ms=14, mfc="none", mew=2.5, label="symmetric (8, all at one point)")
    g = np.linspace(0, 1, 300)
    G1, G2 = np.meshgrid(g, g)
    ax.contour(G1, G2, 6.4 - 8.8 * G1 - 8.8 * G2, levels=[0.0], colors=BLACK, linestyles="--", linewidths=1.2)
    ax.text(0.50, 0.25, "output = 0.5", fontsize=9, rotation=-45)
    s = H[Y][0]
    ax.annotate(f"all 8 symmetric inputs:\nh1 = h2 = {s[0]:.6f}, p = {P[Y][0]:.6f}", (s[0], s[1]),
                xytext=(0.32, 0.80), fontsize=9, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.text(0.55, 0.06, f"nonsymmetric: one hidden unit near 1\np between {P[~Y].min():.3f} and {P[~Y].max():.3f}",
            fontsize=9)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("left hidden unit h1")
    ax.set_ylabel("right hidden unit h2")
    ax.set_title("rounded Figure 1 network: the 64 inputs by their hidden outputs", fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "DOC04_network_221.png": fig_network_221,
    "DOC04_sigmoid.png": fig_sigmoid,
    "DOC04_seeds.png": fig_seeds,
    "DOC04_xor_loss.png": fig_xor_loss,
    "DOC04_xor_hidden.png": fig_xor_hidden,
    "DOC04_figure1_hidden.png": fig_figure1_hidden,
}


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in FIGURES.items():
        path = outdir / name
        fn(plt, np, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
