"""fML04.py -- figures for the machine-learning lesson ML04 (ridge, feature capacity, conditional bias/variance).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run as a script, it writes the tracked copies into prereq/figures/.
Colours are the Okabe-Ito colour-blind-safe set; every series also differs by line style or marker
and carries a text label, so no information is carried by colour alone.
The data and seeds match the lesson's snippets (named beside each figure).
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")


def fig_ridge_contours(plt, path):
    """Snippet ML04-02: X = [[-1,-1],[0,1],[1,0]], centered y = [-3,1,2]."""
    import numpy as np
    X = np.array([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
    yc = np.array([-3.0, 1.0, 2.0])
    G, c = X.T @ X, X.T @ yc
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    w1 = np.linspace(-0.6, 2.8, 300)
    w2 = np.linspace(-0.8, 1.8, 300)
    W1, W2 = np.meshgrid(w1, w2)
    R = yc[None, None, :] - (W1[..., None] * X[:, 0] + W2[..., None] * X[:, 1])
    SSE = (R ** 2).sum(axis=-1)
    cs = ax.contour(W1, W2, SSE, levels=[0.25, 1, 2.5, 5, 9, 14, 20], colors=GREY, linewidths=1)
    ax.clabel(cs, fmt=lambda v: f"SSE {v:g}", fontsize=7)
    th = np.linspace(0, 2 * np.pi, 200)
    lams = np.concatenate([[0], np.logspace(-2, 3, 300)])
    path_w = np.array([np.linalg.solve(G + l * np.eye(2), c) for l in lams])
    ax.plot(path_w[:, 0], path_w[:, 1], color=BLUE, lw=2, label="ridge solutions as λ grows from 0 to ∞")
    for lam, mk in ((0, "o"), (1, "s"), (10, "^")):
        w = np.linalg.solve(G + lam * np.eye(2), c)
        r = np.linalg.norm(w)
        ax.plot(r * np.cos(th), r * np.sin(th), color=ORANGE, ls=":", lw=1)
        ax.plot(*w, mk, color=BLACK, ms=9, label=f"λ = {lam}: w = ({w[0]:.3f}, {w[1]:.3f})")
    ax.plot(0, 0, "+", color=BLACK, ms=12)
    ax.text(0.03, -0.12, "w = 0 (λ → ∞)", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 2.8)
    ax.set_ylim(-0.8, 1.8)
    ax.set_xlabel("w₁", fontsize=11)
    ax.set_ylabel("w₂", fontsize=11)
    ax.set_title("Grey curves: reference SSE levels. Dotted circles: equal ‖w‖.\n"
                 "Each dotted circle passes through a marked ridge solution", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, color="#eeeeee")
    ax = axes[1]
    lg = np.logspace(-2, 3, 300)
    P = np.array([np.linalg.solve(G + l * np.eye(2), c) for l in lg])
    ax.semilogx(lg, P[:, 0], color=BLUE, lw=2, ls="-", label="w₁")
    ax.semilogx(lg, P[:, 1], color=ORANGE, lw=2, ls="--", label="w₂")
    for lam, mk in ((1, "s"), (10, "^")):
        w = np.linalg.solve(G + lam * np.eye(2), c)
        ax.plot([lam, lam], w, mk, color=BLACK, ms=8)
    ax.axhline(2, color=BLUE, lw=0.8, ls=":")
    ax.axhline(1, color=ORANGE, lw=0.8, ls=":")
    ax.text(0.012, 2.04, "λ = 0 value 2", fontsize=8, color=BLUE)
    ax.text(0.012, 1.04, "λ = 0 value 1", fontsize=8, color=ORANGE)
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("weight", fontsize=11)
    ax.set_title("The same weights against λ: both shrink toward 0", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", color="#eeeeee")
    fig.suptitle("Ridge on two centered features: w(λ) = (XᵀX + λI)⁻¹ Xᵀy_c", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_condition(plt, path):
    """Snippet ML04-06: the nearly collinear design and 2000 noise draws, seed 0."""
    import numpy as np
    x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    x2 = x1 + 0.01 * np.array([1.0, -1.0, 0.0, -1.0, 1.0])
    X = np.column_stack([x1, x2])
    G = X.T @ X
    ev = np.linalg.eigvalsh(G)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    ax = axes[0]
    lg = np.logspace(-6, 3, 300)
    ax.loglog(lg, (ev.max() + lg) / (ev.min() + lg), color=BLUE, lw=2, label="κ(XᵀX + λI)")
    ax.axhline((ev.max()) / ev.min(), color=GREY, ls="--", lw=1, label=f"λ = 0: κ = {ev.max() / ev.min():.0f}")
    for lam, mk in ((1e-4, "o"), (1e-2, "s"), (1.0, "^"), (10.0, "D")):
        k = (ev.max() + lam) / (ev.min() + lam)
        ax.plot(lam, k, mk, color=BLACK, ms=7)
        ax.text(lam * 1.4, k * 1.3, f"λ={lam:g}: {k:.4g}", fontsize=8.5)
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("condition number (log scale)", fontsize=11)
    ax.set_title("Adding λ to both eigenvalues 20.0002 and 0.0002\nshrinks their ratio", fontsize=10)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, which="both", color="#eeeeee")
    ax = axes[1]
    rng = np.random.default_rng(0)
    W = {0.0: [], 1.0: []}
    for _ in range(2000):
        y = x1 + x2 + 0.5 * rng.standard_normal(5)
        yc = y - y.mean()
        for lam in W:
            W[lam].append(np.linalg.solve(G + lam * np.eye(2), X.T @ yc))
    w0, w1 = np.array(W[0.0]), np.array(W[1.0])
    ax.plot(w0[:, 0], w0[:, 1], ".", color=SKY, ms=3, alpha=0.6, label="λ = 0 (2000 refits): spread along w₁ + w₂ = 2")
    ax.plot(w1[:, 0], w1[:, 1], "x", color=ORANGE, ms=4, alpha=0.7, label="λ = 1 (2000 refits): tight cluster", zorder=3)
    ax.plot(1, 1, "*", color=BLACK, ms=14, label="true w = (1, 1)", zorder=4)
    ins = ax.inset_axes([0.06, 0.06, 0.38, 0.38])
    ins.plot(w0[:, 0], w0[:, 1], ".", color=SKY, ms=3, alpha=0.6)
    ins.plot(w1[:, 0], w1[:, 1], "x", color=ORANGE, ms=3, alpha=0.7)
    ins.plot(1, 1, "*", color=BLACK, ms=10)
    ins.set_xlim(0.6, 1.4)
    ins.set_ylim(0.6, 1.4)
    ins.set_aspect("equal")
    ins.tick_params(labelsize=7)
    ins.set_title("zoom: [0.6, 1.4]²", fontsize=8)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_aspect("equal")
    ax.set_xlabel("fitted w₁", fontsize=11)
    ax.set_ylabel("fitted w₂", fontsize=11)
    ax.set_title("Same data law, redrawn noise: λ = 0 weights swing by ±50,\nλ = 1 weights stay near 0.95", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, color="#eeeeee")
    fig.suptitle("A nearly collinear design: the penalty improves the condition number and steadies the weights",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_hand_quadratic(plt, path):
    """Snippet ML04-10: rows t = [-1, 0, 1], y = [1, 2, 2]; control rows at t = -2, 2."""
    import numpy as np
    q = np.linspace(-2.4, 2.4, 300)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(q, 5 / 3 + 0.5 * q, color=BLUE, lw=2, ls="-", label="λ = 0 line: 5/3 + t/2")
    ax.plot(q, 2 + 0.5 * q - 0.5 * q ** 2, color=ORANGE, lw=2, ls="--", label="λ = 0 quadratic: 2 + t/2 − t²/2 (interpolates)")
    ax.plot(q, 9 / 5 + q / 3 - q ** 2 / 5, color=GREEN, lw=2, ls="-.", label="λ = 1 quadratic: 9/5 + t/3 − t²/5")
    ax.plot([-1, 0, 1], [1, 2, 2], "o", color=BLACK, ms=9, label="training rows")
    ax.plot([-2, 2], [2 / 3, 8 / 3], "s", color=PURPLE, ms=10, label="constructed control rows (2/3, 8/3)")
    for tq, yq in ((-2, 2 / 3), (2, 8 / 3)):
        pq = 2 + 0.5 * tq - 0.5 * tq ** 2
        ax.annotate("", xy=(tq, pq), xytext=(tq, yq), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.2))
        ax.text(tq + 0.08, (pq + yq) / 2, "5/3", fontsize=10, color=ORANGE)
    ax.set_xlabel("t", fontsize=11)
    ax.set_ylabel("prediction", fontsize=11)
    ax.set_ylim(-1.6, 3.4)
    ax.set_title("Zero training error does not force low error elsewhere: the quadratic misses both control rows by 5/3",
                 fontsize=10.5)
    ax.legend(fontsize=8.5, loc="lower center")
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def lambda_path_data(np):
    """Snippet ML04-11, seed 0: data, grid, path, errors and the selected lambda."""
    rng = np.random.default_rng(0)
    d = 8
    w_true = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 1.0, 0.0, -0.5])
    L = np.linalg.cholesky(0.6 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d))))

    def draw(n):
        X = rng.standard_normal((n, d)) @ L.T
        return X, 1.0 + X @ w_true + 2.0 * rng.standard_normal(n)

    Xtr, ytr = draw(25)
    Xva, yva = draw(25)
    Xte, yte = draw(1000)
    mu, s = Xtr.mean(axis=0), Xtr.std(axis=0)
    Ztr, Zva = (Xtr - mu) / s, (Xva - mu) / s
    A = np.column_stack([np.ones(25), Ztr])
    Dm = np.eye(d + 1)
    Dm[0, 0] = 0.0
    grid = np.logspace(-3, 3, 25)
    fine = np.logspace(-3, 3, 200)
    ths = np.array([np.linalg.solve(A.T @ A + l * Dm, A.T @ ytr) for l in fine])
    tr = [np.mean((ytr - th[0] - Ztr @ th[1:]) ** 2) for th in ths]
    va = [np.mean((yva - th[0] - Zva @ th[1:]) ** 2) for th in ths]
    gva = []
    for l in grid:
        th = np.linalg.solve(A.T @ A + l * Dm, A.T @ ytr)
        gva.append(np.mean((yva - th[0] - Zva @ th[1:]) ** 2))
    k = min(range(len(grid)), key=lambda i: (gva[i], grid[i]))
    return fine, ths, np.array(tr), np.array(va), grid, np.array(gva), grid[k]


def fig_lambda_path(plt, path):
    import numpy as np
    fine, ths, tr, va, grid, gva, lam_star = lambda_path_data(np)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    ax = axes[0]
    styles = ["-", "--", "-.", ":"]
    colors = [BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW]
    order = np.argsort(ths[0, 1:])
    ypos = ths[0, 1:][order].copy()
    for i in range(1, 8):                                      # keep the labels at least 0.13 apart
        ypos[i] = max(ypos[i], ypos[i - 1] + 0.13)
    for j in range(8):
        ax.semilogx(fine, ths[:, j + 1], color=colors[j], ls=styles[j % 4], lw=1.8)
    for i, j in enumerate(order):
        ax.text(fine[0] * 0.55, ypos[i], f"w{j + 1}", fontsize=8, va="center", ha="right", color=colors[j])
    ax.axvline(lam_star, color=BLACK, lw=1.2, ls="--")
    ax.text(lam_star * 1.15, ax.get_ylim()[1] * 0.85, f"chosen on validation\nλ = {lam_star:.3g}", fontsize=9)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlim(fine[0] * 0.3, fine[-1])
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("weight on a standardized feature", fontsize=11)
    ax.set_title("Weight path: the weights go to 0 as λ grows, not always\nmonotonically (w5 and w8 cross zero); ‖w‖ always falls", fontsize=10)
    ax.grid(True, which="both", color="#eeeeee")
    ax = axes[1]
    ax.semilogx(fine, tr, color=BLUE, lw=2, ls="-", label="training MSE (always rises with λ)")
    ax.semilogx(fine, va, color=ORANGE, lw=2, ls="--", label="validation MSE")
    ax.semilogx(grid, gva, "o", color=ORANGE, ms=5, label="the 25 grid values actually compared")
    ax.axvline(lam_star, color=BLACK, lw=1.2, ls="--", label=f"selected λ = {lam_star:.3g}")
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("mean squared error", fontsize=11)
    ax.set_title("Choose λ where validation error is lowest; the test rows are not used", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, which="both", color="#eeeeee")
    fig.suptitle("Ridge on 8 correlated features, 25 training rows (features standardized on training rows only)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def capacity_data(np, reps=400):
    """Snippet ML04-13, seed 0."""
    f = lambda q: np.sin(np.pi * q)
    t = np.linspace(-1.0, 1.0, 12)
    t_new = np.linspace(-1.0, 1.0, 401)
    rng = np.random.default_rng(0)
    train = np.zeros((reps, 12))
    held = np.zeros((reps, 12))
    first = None
    for r in range(reps):
        y = f(t) + 0.3 * rng.standard_normal(12)
        y_new = f(t_new) + 0.3 * rng.standard_normal(401)
        if first is None:
            first = y.copy()
        for deg in range(12):
            P = np.vander(t, deg + 1, increasing=True)
            c = np.linalg.lstsq(P, y, rcond=None)[0]
            train[r, deg] = np.mean((y - P @ c) ** 2)
            held[r, deg] = np.mean((y_new - np.vander(t_new, deg + 1, increasing=True) @ c) ** 2)
    return t, first, train, held


def fig_capacity_u(plt, path):
    import numpy as np
    t, y0, train, held = capacity_data(np)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    ax = axes[0]
    q = np.linspace(-1, 1, 400)
    ax.plot(q, np.sin(np.pi * q), color=GREY, lw=1.5, ls=":", label="true mean sin(πt)")
    ax.plot(t, y0, "o", color=BLACK, ms=7, label="12 noisy training points (first dataset)")
    for deg, col, ls in ((1, BLUE, "-"), (3, GREEN, "--"), (11, ORANGE, "-.")):
        c = np.linalg.lstsq(np.vander(t, deg + 1, increasing=True), y0, rcond=None)[0]
        ax.plot(q, np.vander(q, deg + 1, increasing=True) @ c, color=col, ls=ls, lw=2, label=f"degree {deg}")
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("t", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title("Degree 1 is too rigid, degree 11 passes through every point", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, color="#eeeeee")
    ax = axes[1]
    degs = np.arange(12)
    ax.semilogy(degs[:11], train.mean(axis=0)[:11], "o-", color=BLUE, label="training MSE (mean of 400 datasets)")
    ax.plot(11, 3e-3, "v", color=BLUE, ms=9)
    ax.annotate("degree 11: training MSE 0\n(exact fit, below the axis)", xy=(11, 3e-3), xytext=(7.6, 5e-3),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.semilogy(degs, held.mean(axis=0), "s--", color=ORANGE, label="held-out MSE on fresh rows (mean)")
    ax.axhline(0.09, color=GREY, ls=":", lw=1.5, label="noise floor σ² = 0.09")
    best = int(np.argmin(held.mean(axis=0)))
    ax.plot(best, held.mean(axis=0)[best], "*", color=BLACK, ms=15, label=f"lowest held-out error: degree {best}")
    ax.set_ylim(2.5e-3, 8)
    ax.set_xticks(degs)
    ax.set_xlabel("polynomial degree (number of coefficients − 1)", fontsize=11)
    ax.set_ylabel("mean squared error (log scale)", fontsize=11)
    ax.set_title("Training error only falls; held-out error falls, then rises (the U)", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(True, which="both", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_bias_variance(plt, path):
    """Snippet ML04-15's model: t = [-1, 0, 1], alpha = 5/3, beta = 1, sigma = 1; 40 refits drawn with seed 0."""
    import numpy as np
    t = np.array([-1.0, 0.0, 1.0])
    alpha, beta = 5 / 3, 1.0
    rng = np.random.default_rng(0)
    Y = alpha + beta * t + rng.standard_normal((40, 3))
    q = np.linspace(-1.5, 1.5, 50)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    for ax, lam in ((axes[0], 0.0), (axes[1], 1.0)):
        a = Y.mean(axis=1)
        b = Y @ t / (2 + lam)
        for i in range(40):
            ax.plot(q, a[i] + b[i] * q, color=SKY, lw=0.8, alpha=0.7)
        ax.plot(q, alpha + beta * q, color=BLACK, lw=2.2, ls="-", label="true mean 5/3 + t")
        ax.plot(q, alpha + beta * 2 / (2 + lam) * q, color=ORANGE, lw=2.2, ls="--",
                label=f"average fitted line: slope {2 / (2 + lam):.3g}")
        ax.axvline(1, color=GREY, ls=":", lw=1)
        ax.text(1.03, -0.9, "t* = 1", fontsize=9)
        ax.set_ylim(-1.2, 4.6)
        ax.set_xlabel("t", fontsize=11)
        ax.set_ylabel("fitted prediction", fontsize=11)
        ax.set_title(f"λ = {lam:g}: 40 refits on redrawn noise (light lines)", fontsize=10.5)
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(True, color="#eeeeee")
    ax = axes[2]
    lg = np.logspace(-2, 2, 300)
    bias2 = (lg / (2 + lg)) ** 2
    var = 1 / 3 + 2 / (2 + lg) ** 2
    ax.semilogx(lg, bias2, color=ORANGE, lw=2, ls="--", label="bias² = (λ/(2+λ))²")
    ax.semilogx(lg, var, color=BLUE, lw=2, ls="-.", label="variance = 1/3 + 2/(2+λ)²")
    ax.semilogx(lg, bias2 + var, color=BLACK, lw=2.2, ls="-", label="sum: mean-prediction error")
    ax.axhline(1 / 3, color=GREY, ls=":", lw=1)
    ax.text(0.012, 0.35, "intercept variance 1/3 (λ cannot reduce it)", fontsize=8)
    ax.plot(1, 2 / 3, "*", color=BLACK, ms=14)
    ax.annotate("minimum 2/3 at λ = 1", xy=(1, 2 / 3), xytext=(2.2, 0.6), fontsize=9, arrowprops=dict(arrowstyle="->"))
    ax.plot([0.01], [5 / 6], "o", color=BLACK, ms=6)
    ax.text(0.013, 0.86, "λ → 0: 5/6", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("at t* = 1", fontsize=11)
    ax.set_title("Exact decomposition at t* = 1 (m = 3, S = 2, β = σ² = 1)", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.07))
    ax.grid(True, which="both", color="#eeeeee")
    fig.suptitle("Ridge trades a little bias for less variance: the fan of refitted lines narrows and tilts",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_investigation(plt, path):
    """Snippet ML04-21: the exact error curves and the measured minimizers."""
    import numpy as np
    t = np.array([-1.0, 0.0, 1.0])
    grid = np.logspace(-2, 2, 81)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    lg = np.logspace(-2, 2, 400)
    for sigma2, col, ls, mk in ((0.25, BLUE, "-", "o"), (1.0, BLACK, "--", "s"), (4.0, ORANGE, "-.", "^")):
        E = sigma2 / 3 + (lg ** 2 + sigma2 * 2) / (2 + lg) ** 2
        ax.loglog(lg, E, color=col, ls=ls, lw=2, label=f"σ² = {sigma2:g}: exact error")
        eps = np.sqrt(sigma2) * rng.standard_normal((100_000, 3))
        Y = 5 / 3 + t + eps
        a_hat, Ct = Y.mean(axis=1), Y @ t
        err = [np.mean((a_hat + Ct / (2 + l) - (5 / 3 + 1)) ** 2) for l in grid]
        k = int(np.argmin(err))
        ax.plot(grid[k], err[k], mk, color=col, ms=10, mfc="white", mew=2,
                label=f"measured minimum λ = {grid[k]:.3g} (predicted {sigma2:g})")
        ax.axvline(sigma2, color=col, ls=":", lw=1)
    ax.set_xlabel("λ (log scale)", fontsize=11)
    ax.set_ylabel("mean-prediction error at t* = 1 (log scale)", fontsize=11)
    ax.set_title("The best λ is σ²/β² (dotted lines), for every noise level", fontsize=11.5)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(True, which="both", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "ML04_ridge_contours.png": fig_ridge_contours,
    "ML04_condition.png": fig_condition,
    "ML04_hand_quadratic.png": fig_hand_quadratic,
    "ML04_lambda_path.png": fig_lambda_path,
    "ML04_capacity_u.png": fig_capacity_u,
    "ML04_bias_variance.png": fig_bias_variance,
    "ML04_investigation.png": fig_investigation,
}


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in FIGURES.items():
        p = outdir / name
        fn(plt, p)
        paths.append(p)
    return paths


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
