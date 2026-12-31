"""Figures for prereq/research/neural_networks/10_regularization_dropout_and_stopping.md (step-by-step layer).

    make(outdir) draws every figure of the chapter into outdir and returns the paths.

Importing this file does nothing. The small experiment behind several figures is the one the lesson's
snippets run: 12 noisy training points of y = sin(3x), a dense network 1 -> 64 -> 64 -> 1 with tanh,
full-batch Adam for 3000 steps, and one remedy at a time (coupled L2 penalty, decoupled weight decay,
inverted dropout, early stopping). NumPy only, fixed seeds. The notebook imports the same functions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BLUE, ORANGE, GREEN, RED, PURPLE, BLACK, GREY, SKY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#000000", "#777777", "#56B4E9")
WIDTHS = [1, 64, 64, 1]


# --------------------------------------------------------------------------- the experiment
def make_task(seed=0, n_train=12, n_val=200, n_test=1000, noise=0.3):
    """x uniform on [-1, 1], y = sin(3x) + noise. Draw the training rows, then validation, then test."""
    rng = np.random.default_rng(seed)

    def draw(n):
        x = rng.uniform(-1.0, 1.0, (n, 1))
        return x, np.sin(3.0 * x) + noise * rng.standard_normal((n, 1))

    return draw(n_train), draw(n_val), draw(n_test)


def start(seed=0):
    """[W1, b1, W2, b2, W3, b3]: normal weights at the Xavier scale, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(WIDTHS[:-1], WIDTHS[1:]):
        params += [rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / (n_in + n_out)), np.zeros(n_out)]
    return params


def loss_and_grads(params, X, y, r=1.0, mask_rng=None):
    """Half mean squared error and its gradients. With mask_rng and r < 1: inverted dropout on both banks."""
    H, cache = X, []
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        A = np.tanh(H @ W + b)
        S = (mask_rng.random(A.shape) < r) / r if mask_rng is not None and r < 1 else np.ones_like(A)
        cache.append((H, A, S))
        H = A * S
    O = H @ params[-2] + params[-1]
    dO = (O - y) / len(y)
    grads = [H.T @ dO, dO.sum(axis=0)]
    dH = dO @ params[-2].T
    for (H_in, A, S), W in zip(reversed(cache), reversed(params[0:-2:2])):
        dZ = dH * S * (1.0 - A ** 2)
        grads = [H_in.T @ dZ, dZ.sum(axis=0)] + grads
        dH = dZ @ W.T
    return float(((O - y) ** 2).mean() / 2), grads


def half_mse(params, X, y):
    """Evaluation mode: no mask, no random draw."""
    return loss_and_grads(params, X, y)[0]


def predict(params, X):
    H = X
    for W, b in zip(params[0:-2:2], params[1:-2:2]):
        H = np.tanh(H @ W + b)
    return H @ params[-2] + params[-1]


def train(remedy="none", strength=0.0, steps=3000, alpha=0.01, seed=0, every=20, task_seed=0):
    """Full-batch Adam. remedy: 'none', 'l2' (coupled), 'adamw' (decoupled), 'dropout' (strength = r)."""
    (Xt, yt), (Xv, yv), _ = make_task(task_seed)
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mask_rng = np.random.default_rng(seed + 100) if remedy == "dropout" else None
    r = strength if remedy == "dropout" else 1.0
    history = []
    for t in range(1, steps + 1):
        _, grads = loss_and_grads(params, Xt, yt, r, mask_rng)
        for i, (p, g) in enumerate(zip(params, grads)):
            is_weight = i % 2 == 0
            if remedy == "l2" and is_weight:
                g = g + strength * p
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            u = alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if remedy == "adamw" and is_weight:
                params[i] = p - alpha * strength * p - u
            else:
                params[i] = p - u
        if t % every == 0:
            history.append((t, half_mse(params, Xt, yt), half_mse(params, Xv, yv)))
    return params, history


def train_with_stopping(patience=10, every=20, max_steps=3000, alpha=0.01, seed=0, task_seed=0, n_val=200):
    """Adam with no penalty; check validation every `every` steps; stop after `patience` bad checks."""
    (Xt, yt), (Xv, yv), _ = make_task(task_seed, n_val=n_val)
    params = start(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best_val, best_step, best_params, bad, checks = np.inf, None, None, 0, []
    status = "budget"
    for t in range(1, max_steps + 1):
        _, grads = loss_and_grads(params, Xt, yt)
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - alpha * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if t % every == 0:
            val = half_mse(params, Xv, yv)
            if not np.isfinite(val):
                checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
                status = "failed_policy"
                break
            if val < best_val:
                best_val, best_step, bad = val, t, 0
                best_params = [p.copy() for p in params]
            else:
                bad += 1
            checks.append((t, half_mse(params, Xt, yt), val, best_step, bad))
            if bad >= patience:
                status = "patience"
                break
    return {"best_params": best_params, "best_step": best_step, "best_val": best_val,
            "terminal_params": params, "terminal_step": t, "checks": checks,
            "bad": bad, "status": status}


def zero_gradient_path(lam, route, steps=300, alpha=0.01, b1=0.9, b2=0.999, eps=1e-8):
    """A weight with no data gradient under L2-inside-Adam ('coupled') or AdamW ('decoupled')."""
    theta, m, v, path = 1.0, 0.0, 0.0, [1.0]
    for t in range(1, steps + 1):
        g = lam * theta if route == "coupled" else 0.0
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = alpha * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        theta = theta - u - (alpha * lam * theta if route == "decoupled" else 0.0)
        path.append(theta)
    return np.array(path)


# --------------------------------------------------------------------------- figures
def fig_penalty(plt, path):
    w = np.linspace(-0.5, 3.5, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    styles = [(0.0, BLUE, "-", "o"), (0.5, ORANGE, "--", "s"), (2.0, GREEN, ":", "^")]
    for lam, colour, ls, marker in styles:
        total = (w - 3) ** 2 / 2 + lam * w ** 2 / 2
        ax1.plot(w, total, color=colour, ls=ls, lw=2, label=f"λ = {lam:g}")
        w_star = 3 / (1 + lam)
        ax1.plot([w_star], [(w_star - 3) ** 2 / 2 + lam * w_star ** 2 / 2], marker=marker, color=colour,
                 ms=9, mec=BLACK, ls="none")
        ax1.annotate(f"minimizer {w_star:.2f}", (w_star, (w_star - 3) ** 2 / 2 + lam * w_star ** 2 / 2),
                     textcoords="offset points", xytext=(-10, 14), fontsize=9, color=colour)
    ax1.set_xlabel("weight w")
    ax1.set_ylabel("objective J(w) = (w − 3)²/2 + (λ/2) w²")
    ax1.set_title("A penalty moves the minimizer toward 0")
    ax1.set_ylim(0, 10)
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    lams = np.linspace(0, 4, 200)
    ax2.plot(lams, 3 / (1 + lams), color=BLUE, lw=2, label="minimizer 3/(1+λ)")
    ax2.plot(lams, lams * 3 / (1 + lams), color=RED, lw=2, ls="--",
             label="penalty slope λ·w at the minimizer")
    ax2.plot(lams, 3 - 3 / (1 + lams), color=GREY, lw=0, marker="o", ms=4, markevery=12,
             label="3 − w (minus the data slope) at the minimizer:\nthe dots sit on the dashed line")
    ax2.set_xlabel("penalty strength λ")
    ax2.set_ylabel("value")
    ax2.set_title("At the minimizer the data slope balances λw")
    ax2.set_ylim(0, 4.3)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_baseline(plt, path):
    (Xt, yt), (Xv, yv), _ = make_task()
    grid = np.linspace(-1, 1, 400).reshape(-1, 1)
    early, _ = train("none", steps=240)
    late, history = train("none")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(grid, np.sin(3 * grid), color=BLACK, lw=1.5, ls=":", label="true curve sin(3x)")
    ax1.plot(grid, predict(early, grid), color=BLUE, lw=2, label="network after 240 steps")
    ax1.plot(grid, predict(late, grid), color=RED, lw=2, ls="--", label="network after 3000 steps")
    ax1.scatter(Xv, yv, s=8, color=GREY, alpha=0.5, label="validation rows (200)")
    ax1.scatter(Xt, yt, s=60, color=ORANGE, edgecolor=BLACK, zorder=5, label="training rows (12)")
    ax1.set_xlabel("input x")
    ax1.set_ylabel("output y")
    ax1.set_ylim(-2.2, 2.2)
    ax1.set_title("Twelve points: the long run threads every one")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)

    steps = [h[0] for h in history]
    ax2.semilogy(steps, [h[1] for h in history], color=BLUE, lw=2, label="training loss")
    ax2.semilogy(steps, [h[2] for h in history], color=RED, lw=2, ls="--", label="validation loss")
    best = min(history, key=lambda h: h[2])
    ax2.plot([best[0]], [best[2]], marker="v", color=RED, ms=10, mec=BLACK, ls="none")
    ax2.annotate(f"lowest validation\n{best[2]:.4f} at step {best[0]}", (best[0], best[2]),
                 textcoords="offset points", xytext=(25, -35), fontsize=9,
                 arrowprops=dict(arrowstyle="->", color=GREY))
    ax2.axhline(0.0496, color=GREY, ls=":", lw=1.2)
    ax2.text(1500, 0.056, "validation loss of the true curve (0.0496)", fontsize=8, color=GREY)
    ax2.set_xlabel("Adam step")
    ax2.set_ylabel("half mean squared error (log scale)")
    ax2.set_title("Training loss falls to 0; validation turns up")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_coupled(plt, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    steps = np.arange(301)
    for lam, ls, marker in ((1e-4, "-", "o"), (1e-2, "--", "s"), (1.0, ":", "^")):
        ax1.plot(steps, zero_gradient_path(lam, "coupled"), color=RED, ls=ls, lw=2, marker=marker,
                 markevery=50, label=f"L2 in Adam, λ = {lam:g}")
    for lam, ls, marker in ((1e-2, "--", "s"), (1.0, ":", "^")):
        ax1.plot(steps, zero_gradient_path(lam, "decoupled"), color=BLUE, ls=ls, lw=2, marker=marker,
                 markevery=50, mfc="white", label=f"AdamW, λ_d = {lam:g}")
    ax1.set_xlabel("step")
    ax1.set_ylabel("weight θ (no data gradient)")
    ax1.set_title("L2 paths nearly overlap here; AdamW paths differ")
    ax1.text(150, 0.62, "the three L2 paths\nnearly overlap", color=RED, fontsize=9)
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(alpha=0.3)

    runs = [("no remedy", "none", 0.0, GREY, "-"), ("L2 in Adam, λ = 0.001", "l2", 0.001, RED, "--"),
            ("AdamW, λ_d = 1", "adamw", 1.0, BLUE, "-.")]
    for label, remedy, strength, colour, ls in runs:
        _, history = train(remedy, strength)
        ax2.semilogy([h[0] for h in history], [h[2] for h in history], color=colour, ls=ls, lw=2, label=label)
    ax2.set_xlabel("Adam step")
    ax2.set_ylabel("validation loss (log scale)")
    ax2.set_title("The overfitting run with each decay switched on alone")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_dropout(plt, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(3)
    r = 0.8
    rows, cols = 6, 10
    mask = rng.random((rows, cols)) < r
    from matplotlib.colors import ListedColormap
    ax1.imshow(mask, cmap=ListedColormap(["white", SKY]), vmin=0, vmax=1, aspect="equal")
    for i in range(rows):
        for j in range(cols):
            ax1.text(j, i, "1.25" if mask[i, j] else "0", ha="center", va="center", fontsize=9,
                     fontweight="bold" if mask[i, j] else "normal")
        ax1.text(cols - 0.2, i, f"  {int(mask[i].sum())}/{cols} kept", va="center", fontsize=9)
    for k in range(rows + 1):
        ax1.axhline(k - 0.5, color=GREY, lw=0.6)
    for k in range(cols + 1):
        ax1.axvline(k - 0.5, color=GREY, lw=0.6)
    ax1.set_xlim(-0.5, cols + 2.3)
    ax1.set_xticks(range(cols))
    ax1.set_yticks(range(rows))
    ax1.set_xlabel("unit (column)")
    ax1.set_ylabel("example (row)")
    ax1.set_title("One mask S, r = 0.8: kept = 1/r = 1.25, dropped = 0")

    h = 2.0
    n = 2000
    for r_, colour, ls in ((0.5, RED, "-"), (0.8, BLUE, "--")):
        draws = (np.random.default_rng(0).random(n) < r_) / r_ * h
        running = np.cumsum(draws) / np.arange(1, n + 1)
        ax2.plot(np.arange(1, n + 1), running, color=colour, ls=ls, lw=2,
                 label=f"r = {r_}: running mean of S·h")
    ax2.axhline(h, color=BLACK, lw=1, ls=":")
    ax2.text(20, 2.1, "h = 2 (the evaluation value)", fontsize=9)
    ax2.set_xscale("log")
    ax2.set_xlabel("number of masks drawn (log scale)")
    ax2.set_ylabel("average of S·h so far")
    ax2.set_ylim(0, 4.2)
    ax2.set_title("Single draws are 0 or h/r; the average tends to h")
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_masks_nonlinear(plt, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    independent = [(0, 0), (0, -2), (4, 0), (4, -2)]
    shared = [(0, 0), (4, -2)]
    ax1.scatter(*zip(*independent), s=170, facecolor="white", edgecolor=BLUE, lw=2, marker="o",
                label="independent bits: 4 outcomes, 1/4 each", zorder=3)
    ax1.scatter(*zip(*shared), s=60, color=RED, marker="x", lw=2.5,
                label="one shared bit: 2 outcomes, 1/2 each", zorder=4)
    ax1.plot([2], [-1], marker="*", ms=16, color=GREEN, mec=BLACK, ls="none", label="mean (2, −1) in both laws")
    xs = np.linspace(-1, 5, 10)
    ax1.plot(xs, xs / 2 * -1, color=GREY, ls=":", lw=1.2)
    ax1.text(-0.8, -2.8, "dotted line: points where the score w·H̃ = 0", color=GREY, fontsize=9)
    for (a, b) in independent:
        ax1.annotate(f"({a}, {b})\nscore {a + 2 * b}", (a, b), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax1.set_xlabel("H̃₁ (from h₁ = 2)")
    ax1.set_ylabel("H̃₂ (from h₂ = −1)")
    ax1.set_xlim(-1, 6.2)
    ax1.set_ylim(-3, 1.3)
    ax1.set_title("Same marginals, different joint laws (r = 1/2)")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.3)

    u = np.linspace(-0.5, 2.5, 300)
    ax2.plot(u, np.maximum(u - 0.5, 0), color=BLACK, lw=2, label="f(u) = ReLU(u − 1/2)")
    ax2.plot([0, 2], [0, 1.5], color=BLUE, ls="--", lw=1.2)
    ax2.plot([0, 2], [0, 1.5], "o", color=BLUE, ms=9, mec=BLACK, label="training outcomes f(0)=0, f(2)=3/2")
    ax2.plot([1], [0.75], "s", color=BLUE, ms=10, mec=BLACK, label="E[f(H̃)] = 3/4")
    ax2.plot([1], [0.5], "D", color=RED, ms=10, mec=BLACK, label="f(E[H̃]) = f(1) = 1/2 (evaluation)")
    ax2.annotate("", xy=(1, 0.52), xytext=(1, 0.73), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax2.text(1.07, 0.6, "gap 1/4", fontsize=9, color=GREY)
    ax2.set_xlabel("u")
    ax2.set_ylabel("f(u)")
    ax2.set_title("Through a nonlinearity the means differ")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_stopping(plt, path):
    _, history = train("none", steps=700)
    run = train_with_stopping(patience=10)
    short = train_with_stopping(patience=3)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    steps = [h[0] for h in history]
    ax.semilogy(steps, [h[1] for h in history], color=BLUE, lw=2, label="training loss (checked every 20 steps)")
    ax.semilogy(steps, [h[2] for h in history], color=RED, lw=2, ls="--", marker="o", ms=3,
                label="validation loss at each check")
    ax.axvspan(run["best_step"], run["terminal_step"], color=ORANGE, alpha=0.18,
               label="10 bad checks after the best (patience 10)")
    ax.axvline(run["best_step"], color=GREEN, lw=2, ls="-.")
    ax.text(run["best_step"] - 8, 0.0056, f"selected: step {run['best_step']}", rotation=90, ha="right",
            fontsize=9, color=GREEN)
    ax.axvline(run["terminal_step"], color=BLACK, lw=1.5, ls=":")
    ax.text(run["terminal_step"] + 8, 0.0056, f"stopped: step {run['terminal_step']}", rotation=90, fontsize=9)
    ax.axvline(short["terminal_step"], color=PURPLE, lw=1.5, ls=(0, (1, 1)))
    ax.text(short["terminal_step"] + 8, 0.0056, f"patience 3 stops at {short['terminal_step']}\n(selects step "
            f"{short['best_step']})", rotation=90, fontsize=8, color=PURPLE)
    ax.set_ylim(0.005, 0.3)
    ax.set_xlabel("Adam step")
    ax.set_ylabel("half mean squared error (log scale)")
    ax.set_title("Early stopping: the validation curve chooses the step, so it is no longer an unbiased score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_remedies(plt, path):
    (Xt, yt), (Xv, yv), (Xs, ys) = make_task()
    chosen = [("no remedy", train("none")[0], GREY, "-"),
              ("L2 in Adam, λ = 0.001", train("l2", 0.001)[0], RED, "--"),
              ("AdamW, λ_d = 1", train("adamw", 1.0)[0], BLUE, "-."),
              ("dropout, r = 0.8", train("dropout", 0.8)[0], GREEN, ":"),
              ("early stop, step 240", train_with_stopping(patience=10)["best_params"], PURPLE, (0, (5, 1)))]
    grid = np.linspace(-1, 1, 400).reshape(-1, 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(grid, np.sin(3 * grid), color=BLACK, lw=1.2, ls=(0, (1, 2)), label="true curve")
    for label, params, colour, ls in chosen:
        ax1.plot(grid, predict(params, grid), color=colour, ls=ls, lw=2, label=label)
    ax1.scatter(Xt, yt, s=55, color=ORANGE, edgecolor=BLACK, zorder=5, label="training rows")
    ax1.set_ylim(-2.2, 2.2)
    ax1.set_xlabel("input x")
    ax1.set_ylabel("prediction")
    ax1.set_title("Each remedy alone, strength chosen on validation")
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.grid(alpha=0.3)

    names = [c[0].split(",")[0] for c in chosen]
    x = np.arange(len(chosen))
    width = 0.27
    tr = [half_mse(c[1], Xt, yt) for c in chosen]
    va = [half_mse(c[1], Xv, yv) for c in chosen]
    te = [half_mse(c[1], Xs, ys) for c in chosen]
    ax2.bar(x - width, tr, width, color=BLUE, edgecolor=BLACK, label="train")
    ax2.bar(x, va, width, color=RED, edgecolor=BLACK, hatch="//", label="validation")
    ax2.bar(x + width, te, width, color=GREY, edgecolor=BLACK, hatch="..", label="test (read once)")
    for i in range(len(chosen)):
        ax2.text(x[i], va[i] + 0.004, f"gap\n{va[i] - tr[i]:.3f}", ha="center", fontsize=8)
    ax2.axhline(0.0463, color=BLACK, ls=":", lw=1, label="true curve on test (0.0463)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("half mean squared error")
    ax2.set_ylim(0, 0.25)
    ax2.set_title("Train, validation and test loss of the five predictors")
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN10_penalty_objective.png", fig_penalty),
            ("NN10_overfitting_baseline.png", fig_baseline),
            ("NN10_coupled_vs_decoupled.png", fig_coupled),
            ("NN10_dropout_masks.png", fig_dropout),
            ("NN10_masks_and_nonlinearity.png", fig_masks_nonlinear),
            ("NN10_early_stopping.png", fig_stopping),
            ("NN10_remedies.png", fig_remedies)]
    paths = []
    for name, job in jobs:
        path = outdir / name
        job(plt, path)
        paths.append(path)
    return paths
