"""Figures for prereq/research/neural_networks/09_trainable_deep_dense_networks.md (step-by-step layer).

    make(outdir) draws every figure of the chapter into outdir and returns the paths.

Importing this file does nothing. Every experiment is small (a 10-bank dense network of width 16 on the
625-point ring task of the chapter, full-batch steps, NumPy only) and uses fixed seeds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BLUE, ORANGE, GREEN, RED, PURPLE, BLACK, GREY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#000000", "#777777", "#F0E442")
WIDTHS = [2] + [16] * 10 + [3]


def grid_task():
    a = np.arange(-12, 13)
    A, Bb = np.meshgrid(a, a, indexing="ij")
    r2 = (A ** 2 + Bb ** 2).ravel()
    X = np.stack([A.ravel() / 12, Bb.ravel() / 12], axis=1)
    return X, np.where(r2 <= 16, 0, np.where(r2 <= 64, 1, 2))


def start_vector(std, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        s = {"xavier": np.sqrt(2.0 / (n_in + n_out)), "he": np.sqrt(2.0 / n_in)}.get(std, std)
        parts += [(rng.standard_normal((n_in, n_out)) * s).ravel(), np.zeros(n_out)]
    return np.concatenate(parts)


def run_network(theta, X, y, kind="tanh"):
    """Loss, flat gradient, accuracy, and per-bank diagnostics (activation rms, slopes, dW norms)."""
    Ws, bs, offset = [], [], 0
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        Ws.append(theta[offset:offset + n_in * n_out].reshape(n_in, n_out))
        offset += n_in * n_out
        bs.append(theta[offset:offset + n_out])
        offset += n_out
    H, Z, B = [X], [], len(y)
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z.append(H[-1] @ W + b)
        H.append(np.tanh(Z[-1]) if kind == "tanh" else np.maximum(Z[-1], 0.0))
    O = H[-1] @ Ws[-1] + bs[-1]
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    L = -logP[np.arange(B), y].mean()
    dO = np.exp(logP)
    dO[np.arange(B), y] -= 1.0
    dO /= B
    parts = [(H[-1].T @ dO).ravel(), dO.sum(axis=0)]
    norms = [float(np.linalg.norm(parts[0]))]
    slopes = []
    dH = dO @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        slope = (1.0 - H[l + 1] ** 2) if kind == "tanh" else (Z[l] > 0).astype(float)
        slopes.insert(0, slope)
        dZ = dH * slope
        gW = H[l].T @ dZ
        norms.insert(0, float(np.linalg.norm(gW)))
        parts = [gW.ravel(), dZ.sum(axis=0)] + parts
        dH = dZ @ Ws[l].T
    info = {"rms": [float(np.sqrt((h ** 2).mean())) for h in H[1:]], "dW": norms, "slopes": slopes}
    return float(L), np.concatenate(parts), float((O.argmax(axis=1) == y).mean()), info


def loss_and_gradient(theta, X, y, kind="tanh"):
    L, g, acc, _ = run_network(theta, X, y, kind)
    return L, g, acc


def largest_curvature(theta, X, y, iterations=40, eps=1e-4):
    """Estimate the largest algebraic Hessian eigenvalue in a Krylov subspace.

    Keep orthogonal directions instead of just the last power-iteration vector.
    Check the residual of the largest projected eigenpair; raise if unresolved.
    This is a numerical estimate, not a certified upper bound on the Hessian.
    """
    def product(v):
        return (loss_and_gradient(theta + eps * v, X, y)[1]
                - loss_and_gradient(theta - eps * v, X, y)[1]) / (2 * eps)

    q = np.random.default_rng(0).standard_normal(theta.size)
    q /= np.linalg.norm(q)
    basis, products = [], []
    for k in range(min(iterations, theta.size)):
        basis.append(q)
        Hq = product(q)
        products.append(Hq)
        Q = np.column_stack(basis)
        r = Hq.copy()
        for _ in range(2):                         # reorthogonalize against every saved direction
            r -= Q @ (Q.T @ r)
        length = np.linalg.norm(r)
        if length < 1e-12 or k + 1 == min(iterations, theta.size):
            break
        q = r / length
    HQ = np.column_stack(products)
    small = Q.T @ HQ
    values, vectors = np.linalg.eigh((small + small.T) / 2)
    lam, v = float(values[-1]), Q @ vectors[:, -1]   # last means largest algebraically
    residual = np.linalg.norm(product(v) - lam * v)
    if residual > 1e-5 * max(1.0, abs(lam)):
        raise ValueError("curvature estimate unresolved; increase iterations or check eps")
    return lam


def train_curve(std, kind, optimizer, rate, seed, steps, X, y, correct=True, stop_above=50.0):
    theta = start_vector(std, seed)
    m, v, losses = np.zeros_like(theta), np.zeros_like(theta), []
    for t in range(1, steps + 2):
        L, g, _ = loss_and_gradient(theta, X, y, kind)
        losses.append(L)
        if not np.isfinite(L) or L > stop_above:
            break
        if optimizer == "gd":
            theta -= rate * g
        elif optimizer == "momentum":
            m = 0.9 * m + g
            theta -= rate * m
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t) if correct else m
            v_hat = v / (1 - 0.999 ** t) if correct else v
            theta -= rate * m_hat / (np.sqrt(v_hat) + 1e-8)
    return losses


def fig_forward_reverse(plt, path):
    """The chapter's hand example as a chain of boxes: forward values above, reverse values below."""
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    names = ["x", "z1", "h1", "z2", "h2", "O", "P", "L"]
    forward = ["2", "1", "1", "2", "2", "(0, 0)", "(1/2, 1/2)", "log 2\n~ 0.6931"]
    reverse = ["dx = -1", "dz1 = -2", "dh1 = -2", "dz2 = -1", "dh2 = -1", "dO =\n(-1/2, +1/2)", "", "dL = 1"]
    ops = ["times w1 = 0.5\nplus b1 = 0", "ReLU", "times w2 = 2\nplus b2 = 0", "ReLU",
           "times (1, -1)\nplus (-2, 2)", "softmax", "-log P[0]"]
    xs = np.linspace(0.75, 10.75, 8)
    for i, x in enumerate(xs):
        ax.add_patch(plt.Rectangle((x - 0.55, 2.55), 1.1, 0.95, facecolor="#DCEBF7", edgecolor=BLUE, lw=1.5))
        ax.text(x, 3.22, names[i], ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(x, 2.84, forward[i], ha="center", va="center", fontsize=9.5)
        if reverse[i]:
            ax.add_patch(plt.Rectangle((x - 0.62, 0.75), 1.24, 0.8, facecolor="#FBE6D4", edgecolor=RED, lw=1.5,
                                       linestyle="--"))
            ax.text(x, 1.15, reverse[i], ha="center", va="center", fontsize=9.5)
    for i in range(7):
        ax.annotate("", xy=(xs[i + 1] - 0.57, 3.03), xytext=(xs[i] + 0.57, 3.03),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
        ax.text((xs[i] + xs[i + 1]) / 2, 3.78, ops[i], ha="center", va="bottom", fontsize=8.2, color=BLUE)
    back = [(7, 5), (5, 4), (4, 3), (3, 2), (2, 1), (1, 0)]
    for a, b in back:
        ax.annotate("", xy=(xs[b] + 0.64, 1.15), xytext=(xs[a] - 0.64, 1.15),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1.6, linestyle="--"))
    ax.text(0.2, 4.42, "forward (solid, blue): compute and cache each value at the old parameters", color=BLUE,
            fontsize=10.5, va="center")
    ax.text(0.2, 0.42, "reverse (dashed, orange-red): each box holds the derivative of L with respect to the value "
            "above it", color=RED, fontsize=10.5, va="center")
    ax.text(0.2, 0.1, "parameter derivatives read from the two rows: dw1 = x * dz1 = -4, db1 = dz1 = -2, "
            "dw2 = h1 * dz2 = -1, db2 = dz2 = -1", color=RED, fontsize=9.6, va="center")
    ax.set_title("One forward pass fills the cache; one reverse pass reads it backwards (the chapter's hand example)",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_signal(plt, path, X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {0.01: (RED, "o", "-", "std 0.01 (too small)"), 3.0: (ORANGE, "s", "--", "std 3.0 (too large)"),
              "xavier": (BLUE, "^", "-.", "Xavier: sqrt(2/(fan_in+fan_out))")}
    for std, (colour, marker, line, label) in styles.items():
        _, _, _, info = run_network(start_vector(std, 0), X, y, "tanh")
        axes[0].semilogy(range(1, 11), info["rms"], color=colour, marker=marker, linestyle=line, label=label)
        axes[1].semilogy(range(1, 12), info["dW"], color=colour, marker=marker, linestyle=line, label=label)
    axes[0].set_xlabel("hidden bank l (1 = nearest the input)")
    axes[0].set_ylabel("rms of the activations H_l (log scale)")
    axes[0].set_title("Forward: the signal dies, saturates, or survives")
    axes[1].set_xlabel("bank l (11 = the output bank)")
    axes[1].set_ylabel("norm of dL/dW_l at the start (log scale)")
    axes[1].set_title("Reverse: the gradient each bank receives")
    axes[0].set_xticks(range(1, 11))
    axes[1].set_xticks(range(1, 12))
    for ax in axes:
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("A 10-bank tanh network before any training: three scales of the starting weights", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_slopes(plt, path, X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    z = np.linspace(-5, 5, 501)
    ax = axes[0]
    ax.axvspan(-5, -3, color=GREY, alpha=0.18)
    ax.axvspan(3, 5, color=GREY, alpha=0.18)
    ax.plot(z, np.tanh(z), color=BLUE, lw=2, label="tanh(z)")
    ax.plot(z, 1 - np.tanh(z) ** 2, color=BLUE, lw=2, linestyle="--", label="slope of tanh: 1 - tanh(z)^2")
    ax.plot(z, np.maximum(z, 0) / 5, color=RED, lw=2, label="ReLU(z) / 5 (scaled to fit)")
    ax.plot(z, (z > 0).astype(float), color=RED, lw=2, linestyle=":", label="slope of ReLU: 0 or 1")
    for zz in (1.0, 3.0):
        ax.plot([zz], [1 - np.tanh(zz) ** 2], "o", color=BLACK)
        ax.annotate(f"z = {zz:g}: slope {1 - np.tanh(zz) ** 2:.4f}", xy=(zz, 1 - np.tanh(zz) ** 2),
                    xytext=(zz - 4.3, 0.42 - 0.27 * (zz > 2)), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.text(4.0, -0.55, "saturated:\nslope < 0.01", ha="center", fontsize=9)
    ax.text(-4.0, -0.55, "saturated:\nslope < 0.01", ha="center", fontsize=9)
    ax.set_xlabel("preactivation z")
    ax.set_ylabel("value")
    ax.set_title("Each activation and the slope the reverse pass multiplies by")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    width = 0.38
    for k, (std, colour, hatch, label) in enumerate(((3.0, ORANGE, "//", "tanh, std 3.0"),
                                                     ("xavier", BLUE, "", "tanh, Xavier"))):
        _, _, _, info = run_network(start_vector(std, 0), X, y, "tanh")
        share = [float((s < 0.01).mean()) for s in info["slopes"]]
        ax.bar(np.arange(1, 11) + (k - 0.5) * width, share, width, color=colour, hatch=hatch, edgecolor=BLACK,
               label=label)
    ax.text(5.5, 0.05, "Xavier: no slope below 0.01 at any bank (bars of height 0)", ha="center", fontsize=9,
            color=BLUE, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 1)
    ax.set_xlabel("hidden bank l")
    ax.set_ylabel("share of slopes below 0.01")
    ax.set_title("Saturation measured: how many slopes are nearly zero")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def two_param_path(name, steps):
    lam = np.array([1.0, 10.0])
    theta, m, v = np.array([10.0, 1.0]), np.zeros(2), np.zeros(2)
    path = [theta.copy()]
    for t in range(1, steps + 1):
        g = lam * theta
        if name == "gd":
            theta = theta - 0.15 * g
        elif name == "momentum":
            m = 0.9 * m + g
            theta = theta - 0.05 * m
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta = theta - 0.5 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        path.append(theta.copy())
    return np.array(path)


def fig_two_param(plt, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    xs, ys = np.meshgrid(np.linspace(-3, 11, 200), np.linspace(-2.2, 2.2, 200))
    ax = axes[0]
    ax.contour(xs, ys, (xs ** 2 + 10 * ys ** 2) / 2, levels=[0.5, 2, 5, 10, 20, 35, 55], colors=GREY, linewidths=0.8)
    styles = (("gd", BLUE, "o", "-", "gradient descent, eta = 0.15"),
              ("momentum", ORANGE, "s", "--", "momentum, eta = 0.05, beta = 0.9"),
              ("adam", GREEN, "^", "-.", "Adam, alpha = 0.5"))
    for name, colour, marker, line, label in styles:
        p = two_param_path(name, 30)
        ax.plot(p[:, 0], p[:, 1], color=colour, marker=marker, linestyle=line, ms=4, lw=1.3, label=label)
    ax.plot([10], [1], "*", color=BLACK, ms=14, label="start (10, 1)")
    ax.plot([0], [0], "X", color=RED, ms=10, label="minimum (0, 0)")
    ax.annotate("GD step 1: (8.5, -0.5)", xy=(8.5, -0.5), xytext=(5.2, -1.7), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("GD step 2: (7.225, 0.25)", xy=(7.225, 0.25), xytext=(5.6, 1.75), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlabel("x (curvature 1)")
    ax.set_ylabel("y (curvature 10)")
    ax.set_title("First 30 steps on L = (x^2 + 10 y^2)/2")
    ax.set_xlim(-5.6, 11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    for name, colour, marker, line, label in styles:
        p = two_param_path(name, 100)
        loss = (p[:, 0] ** 2 + 10 * p[:, 1] ** 2) / 2
        ax.semilogy(loss, color=colour, linestyle=line, lw=1.8, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("The loss along each path")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.suptitle("Three update rules on one two-parameter problem", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_curvature(plt, path, X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    for eta, colour, marker, line in ((0.05, BLUE, "o", "-"), (0.19, GREEN, "s", "--"), (0.21, RED, "^", "-.")):
        factor = 1 - eta * 10
        theta = [1.0]
        for _ in range(20):
            theta.append(theta[-1] * factor)
        ax.plot(theta, color=colour, marker=marker, linestyle=line, ms=4,
                label=f"eta = {eta}: factor 1 - 10 eta = {factor:+.1f}")
    ax.axhline(0, color=BLACK, lw=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("theta")
    ax.set_xticks(range(0, 21, 2))
    ax.set_title("L = 10 theta^2 / 2: the limit is eta = 2/10 = 0.2")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    theta = start_vector("xavier", 0)
    lam0 = largest_curvature(theta, X, y)
    eta = 0.3 * (2.0 / lam0)
    steps, lams, losses = [], [], []
    for step in range(301):
        L, g, _ = loss_and_gradient(theta, X, y)
        losses.append(L)
        if step % 5 == 0:
            steps.append(step)
            lams.append(largest_curvature(theta, X, y, iterations=40))
        theta -= eta * g
    lams = np.array(lams)
    ax.plot(steps, lams, color=BLUE, marker="o", ms=3, lw=1.2, label="estimated largest curvature (left axis)")
    ax.axhline(2 / eta, color=RED, linestyle="--", lw=1.5, label=f"local comparison: 2 / eta = {2 / eta:.1f}")
    ax.set_xlabel("step")
    ax.set_ylabel("largest curvature of the loss", color=BLUE)
    ax.set_title(f"The 10-bank tanh network, gradient descent, eta = {eta:.4f}")
    twin = ax.twinx()
    twin.plot(range(301), losses, color=BLACK, lw=1.0, linestyle=":", label="loss (right axis)")
    twin.set_ylabel("loss")
    ax.set_ylim(-5, 190)
    twin.set_ylim(0.2, 2.0)
    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
    ax.legend(handles, labels, fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.suptitle("The step size against the largest curvature", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_lr_sweep(plt, path, X, y):
    etas = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    colours = (GREY, GREY, BLUE, BLUE, BLUE, PURPLE, ORANGE, RED, RED)
    lines = (":", "--", "-", "--", "-.", "-", "--", "-", "--")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    finals = []
    for eta, colour, line in zip(etas, colours, lines):
        losses = train_curve("he", "relu", "gd", eta, 0, 300, X, y)
        finals.append(losses[-1] if len(losses) == 301 else np.inf)
        axes[0].semilogy(range(len(losses)), losses, color=colour, linestyle=line, lw=1.6, label=f"eta = {eta:g}")
    axes[0].axhline(0.8, color=BLACK, lw=0.8, linestyle=":", label="best constant: 0.80")
    axes[0].annotate("eta = 3 and eta = 10\nleave the plot in\nfewer than 4 steps", xy=(2, 45), xytext=(40, 12),
                     fontsize=8.5, arrowprops=dict(arrowstyle="->", color=RED))
    axes[0].set_xlim(-5, 330)
    axes[0].set_ylim(0.05, 60)
    axes[0].set_xlabel("full-batch step")
    axes[0].set_ylabel("training loss (log scale)")
    axes[0].set_title("Original starts: purple 0.3 is borderline across repeats")
    axes[0].legend(fontsize=8, ncol=3, loc="lower left")
    axes[0].grid(True, which="major", alpha=0.3)

    ax = axes[1]
    shown = [min(f, 30.0) for f in finals]
    ax.loglog(etas, shown, color=BLACK, marker="o", lw=1.4)
    for eta, f, s in zip(etas, finals, shown):
        ax.annotate("diverged" if not np.isfinite(f) else f"{f:.2f}", xy=(eta, s), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5)
    for lo, hi, colour, hatch, label in ((0.0006, 0.0055, GREY, "..", "too small"), (0.0055, 0.17, BLUE, "", "good"),
                                         (0.17, 0.55, PURPLE, "++", "borderline"), (0.55, 1.7, ORANGE, "//", "too large"), (1.7, 17, RED, "xx", "diverges")):
        ax.axvspan(lo, hi, color=colour, alpha=0.16, hatch=hatch)
        ax.text(np.sqrt(lo * hi), 0.055 if label == "borderline" else 0.035,
                label, ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0.4, color=BLACK, linestyle="--", lw=0.9)
    ax.text(0.0007, 0.3, "criterion for 'good': below 0.4", fontsize=8.5)
    ax.set_xlim(0.0006, 17)
    ax.set_ylim(0.025, 60)
    ax.set_xlabel("learning rate eta (log scale)")
    ax.set_ylabel("loss after 300 steps (log scale)")
    # Repeat just the borderline rate with the same four nudges as NN09-14.
    theta0 = start_vector("he", 0)
    repeats = []
    for k in range(1, 5):
        theta = theta0 + np.random.default_rng(100 + k).standard_normal(theta0.size) * 1e-12
        for _ in range(300):
            theta -= 0.3 * loss_and_gradient(theta, X, y, "relu")[1]
        repeats.append(loss_and_gradient(theta, X, y, "relu")[0])
    ax.scatter([0.3] * 4, repeats, color=PURPLE, marker="x", s=45, zorder=5)
    ax.set_title("Original starts; crosses: four nudged starts at 0.3")
    ax.grid(True, which="major", alpha=0.3)
    fig.suptitle("Learning-rate sweep: gradient descent on the 10-bank ReLU network (He scale, seed 0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bias_correction(plt, path, X, y):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    t = np.arange(1, 5001)
    for b2, colour, line in ((0.999, BLUE, "-"), (0.98, ORANGE, "--")):
        ratio = (1 - 0.9 ** t) / np.sqrt(1 - b2 ** t)
        ax.semilogx(t, ratio, color=colour, linestyle=line, lw=2, label=f"beta1 = 0.9, beta2 = {b2}")
        ax.plot([1], [ratio[0]], "o", color=colour)
        ax.annotate(f"step 1: {ratio[0]:.3f}", xy=(1, ratio[0]), xytext=(2.0, ratio[0] + (0.5 if b2 > 0.99 else -0.45)), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color=colour))
    ax.axhline(1.0, color=BLACK, lw=0.9, linestyle=":")
    ax.text(600, 1.15, "1 = the corrected step", fontsize=9)
    ax.set_ylim(0, 7)
    ax.set_xlabel("step t (log scale)")
    ax.set_ylabel("uncorrected step / corrected step")
    ax.set_title("Nonzero constant gradient, epsilon = 0: step ratio")
    ax.legend(fontsize=9)
    ax.grid(True, which="major", alpha=0.3)
    ax = axes[1]
    for correct, colour, line, label in ((True, BLUE, "-", "with bias correction"),
                                         (False, RED, "--", "without bias correction")):
        losses = train_curve("xavier", "tanh", "adam", 0.01, 0, 30, X, y, correct=correct)
        ax.plot(range(len(losses)), losses, color=colour, linestyle=line, marker="o", ms=3.5, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel("training loss")
    ax.set_title("The 10-bank tanh network, Adam, alpha = 0.01: first 30 steps")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.suptitle("Adam's bias correction matters at the start", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_ladder(plt, path, X, y):
    stages = (("0 broken: tanh, std 0.01, GD 0.001", 0.01, "tanh", "gd", 0.001, RED, ":"),
              ("1 scale: Xavier", "xavier", "tanh", "gd", 0.001, ORANGE, "--"),
              ("2 activation: ReLU, He scale", "he", "relu", "gd", 0.001, PURPLE, "-."),
              ("3 learning rate: GD 0.1", "he", "relu", "gd", 0.1, GREEN, "-"),
              ("4 momentum 0.9, rate 0.01", "he", "relu", "momentum", 0.01, BLUE, "--"),
              ("5 Adam 0.003", "he", "relu", "adam", 0.003, BLACK, "-"))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for label, std, kind, optimizer, rate, colour, line in stages:
        losses = train_curve(std, kind, optimizer, rate, 0, 400, X, y)
        ax.semilogy(range(len(losses)), losses, color=colour, linestyle=line, lw=1.8, label=label)
        nudge = {"0": 1.22, "1": 1.0, "2": 0.8}.get(label.split(" ")[0], 1.0)
        ax.text(404, losses[-1] * nudge, label.split(" ")[0], color=colour, fontsize=10, va="center",
                fontweight="bold")
    ax.axhline(0.8, color=GREY, lw=0.9, linestyle=":", label="best constant prediction: 0.80")
    ax.set_xlim(-5, 425)
    ax.set_xlabel("full-batch step")
    ax.set_ylabel("training loss (log scale)")
    ax.set_title("Six configurations of a 10-bank network (seed 0)")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    X, y = grid_task()
    jobs = (
        ("NN09_forward_reverse_chain.png", lambda p: fig_forward_reverse(plt, p)),
        ("NN09_signal_by_layer.png", lambda p: fig_signal(plt, p, X, y)),
        ("NN09_activation_slopes.png", lambda p: fig_slopes(plt, p, X, y)),
        ("NN09_two_parameter_paths.png", lambda p: fig_two_param(plt, p)),
        ("NN09_step_size_and_curvature.png", lambda p: fig_curvature(plt, p, X, y)),
        ("NN09_learning_rate_sweep.png", lambda p: fig_lr_sweep(plt, p, X, y)),
        ("NN09_bias_correction.png", lambda p: fig_bias_correction(plt, p, X, y)),
        ("NN09_repair_ladder.png", lambda p: fig_ladder(plt, p, X, y)),
    )
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(path)
        paths.append(path)
    return paths
