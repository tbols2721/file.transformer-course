"""f071.py -- figures for prereq lesson 071 (general PCA, frozen transforms, bounded-model uncertainty).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a marker shape, a line style, a hatch pattern or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"

_LABEL_OFFSETS = [(0.75, -0.2), (-0.1, 0.3), (0.1, -0.85), (0.75, -0.2), (0.1, 0.3)]
TRAIN = [[1, 1], [3, 3], [4, 3], [5, 5], [7, 3]]
HELD_OUT = [5, 6]


def _fit(np, X, k=1):
    """Mean, first k directions (rows) and singular values of the centred table."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    for j in range(Vt.shape[0]):
        if Vt[j][np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j] = -Vt[j]
    return mu, Vt[:k], s


def _law(np, a, b):
    """The four-outcome law of the lesson: fair signs times spreads (a, b), then the 3-4-5 rotation."""
    R = np.array([[0.8, -0.6], [0.6, 0.8]])
    raw = np.array([[a, b], [a, -b], [-a, b], [-a, -b]], dtype=float)
    return raw @ R.T


def _centre(plt, path: Path, rows=None) -> Path:
    """Left: the raw rows and their mean. Right: the same rows after the mean is subtracted."""
    import numpy as np
    X = np.asarray(TRAIN if rows is None else rows, dtype=float)
    mu = X.mean(axis=0)
    C = X - mu
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=90, color=BLUE, marker="o", zorder=3, label="data row")
    ax.scatter([mu[0]], [mu[1]], s=260, color=RED, marker="*", zorder=4, label=f"mean ({mu[0]:g}, {mu[1]:g})")
    for i, (x, y) in enumerate(X):
        ax.annotate("", xy=(x, y), xytext=(mu[0], mu[1]),
                    arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2, linestyle="--"))
        dx, dy = _LABEL_OFFSETS[i % len(_LABEL_OFFSETS)]
        ax.text(x + dx, y + dy, f"row {i}\n({x:g}, {y:g})", fontsize=9, ha="center")
    ax.set_title("Raw rows: each dashed arrow is 'row minus mean'", fontsize=11)
    ax.set_xlabel("feature 0 (first column of X)")
    ax.set_ylabel("feature 1 (second column of X)")
    ax = axes[1]
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.scatter(C[:, 0], C[:, 1], s=90, color=GREEN, marker="s", zorder=3, label="centred row")
    ax.scatter([0], [0], s=260, color=RED, marker="*", zorder=4, label="mean is now (0, 0)")
    for i, (x, y) in enumerate(C):
        dx, dy = _LABEL_OFFSETS[i % len(_LABEL_OFFSETS)]
        ax.text(x + dx, y + dy, f"row {i}\n({x:g}, {y:g})", fontsize=9, ha="center")
    ax.set_title("Centred rows: same shape, moved so the mean is the origin", fontsize=11)
    ax.set_xlabel("centred feature 0 (column 0 of C)")
    ax.set_ylabel("centred feature 1 (column 1 of C)")
    for ax, pts in zip(axes, (X, C)):
        ax.set_xlim(pts[:, 0].min() - 1.2, pts[:, 0].max() + 1.8)
        ax.set_ylim(pts[:, 1].min() - 1.4, pts[:, 1].max() + 1.4)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("Centring subtracts one fitted mean from every row; it moves the cloud and changes nothing else",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _directions(plt, path: Path, rows=None) -> Path:
    """Centred rows, the two principal directions, and each row's projection on the first one."""
    import numpy as np
    X = np.asarray(TRAIN if rows is None else rows, dtype=float)
    n = X.shape[0]
    mu, V, s = _fit(np, X, k=2)
    C = X - mu
    lam = s**2 / (n - 1)
    v1, v2 = V[0], V[1]
    fig, ax = plt.subplots(figsize=(9, 6.6))
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    reach = np.abs(C).max() + 1.5
    ax.plot([-reach * v1[0], reach * v1[0]], [-reach * v1[1], reach * v1[1]], color=BLUE, lw=1.4, linestyle="-",
            label="line of direction 1", zorder=1)
    ax.plot([-reach * v2[0], reach * v2[0]], [-reach * v2[1], reach * v2[1]], color=ORANGE, lw=1.4, linestyle=":",
            label="line of direction 2", zorder=1)
    proj = np.outer(C @ v1, v1)
    for i in range(n):
        ax.plot([C[i, 0], proj[i, 0]], [C[i, 1], proj[i, 1]], color=RED, lw=1.6, linestyle="--", zorder=2,
                label="residual (discarded part)" if i == 0 else None)
    ax.scatter(C[:, 0], C[:, 1], s=100, color=GREEN, marker="s", zorder=4, label="centred row")
    ax.scatter(proj[:, 0], proj[:, 1], s=70, color=BLUE, marker="x", zorder=5, label="its projection (kept part)")
    for i in range(n):
        ax.text(C[i, 0] + 0.15, C[i, 1] + 0.18, f"row {i}", fontsize=9)
    for v, lm, colour, name, off in ((v1, lam[0], BLUE, "v1", (-0.9, -1.75)), (v2, lam[1], ORANGE, "v2", (-1.5, 0.1))):
        tip = v * math.sqrt(lm)
        ax.annotate("", xy=(tip[0], tip[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, lw=3))
        ax.text(tip[0] + off[0], tip[1] + off[1], f"{name}, drawn with length\nsqrt(lambda) = {math.sqrt(lm):.2f}",
                fontsize=9, color="black")
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach + 1.0, reach - 1.0)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("centred feature 0")
    ax.set_ylabel("centred feature 1")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Direction 1 = ({v1[0]:.3f}, {v1[1]:.3f}) keeps {s[0]**2:.0f} of {np.sum(s**2):.0f} squared units;"
                 f" the dashed residuals hold the other {s[1]**2:.0f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _variance_by_angle(plt, path: Path, S=None) -> Path:
    """Projected sample variance v^T S v as the unit direction v turns through 180 degrees."""
    import numpy as np
    S = np.array([[5.0, 2.0], [2.0, 2.0]]) if S is None else np.asarray(S, dtype=float)
    theta = np.linspace(0, 180, 721)
    t = np.radians(theta)
    values = S[0, 0] * np.cos(t)**2 + 2 * S[0, 1] * np.cos(t) * np.sin(t) + S[1, 1] * np.sin(t)**2
    w, V = np.linalg.eigh(S)
    best = math.degrees(math.atan2(V[1, 1], V[0, 1])) % 180
    worst = (best + 90) % 180
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(theta, values, color=BLUE, lw=2.2, label="v^T S v for v = (cos theta, sin theta)")
    ax.axhline(w[1], color=GREEN, lw=1.2, linestyle="--", label=f"lambda_1 = {w[1]:g} (largest possible)")
    ax.axhline(w[0], color=ORANGE, lw=1.2, linestyle=":", label=f"lambda_2 = {w[0]:g} (smallest possible)")
    ax.scatter([best], [w[1]], s=140, color=GREEN, marker="^", zorder=4)
    ax.scatter([worst], [w[0]], s=140, color=ORANGE, marker="v", zorder=4)
    ax.annotate(f"maximum at {best:.2f} degrees:\nthe first principal direction", xy=(best, w[1]),
                xytext=(best + 20, w[1] * 1.035), fontsize=10, va="bottom",
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate(f"minimum at {worst:.2f} degrees:\nthe second direction, 90 degrees later", xy=(worst, w[0]),
                xytext=(worst + 12, w[0] * 0.25), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.scatter([0, 90], [S[0, 0], S[1, 1]], s=70, color="black", marker="o", zorder=4)
    ax.text(2, S[0, 0] - 0.75, f"theta = 0: variance of\nfeature 0 alone = {S[0, 0]:g}", fontsize=9)
    ax.text(92, S[1, 1] + 0.2, f"theta = 90: variance of\nfeature 1 alone = {S[1, 1]:g}", fontsize=9)
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 15))
    ax.set_ylim(0, w[1] * 1.2)
    ax.set_xlabel("angle theta of the unit direction v, in degrees")
    ax.set_ylabel("sample variance of the projected rows")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Turning the direction changes the projected variance; its peak is the largest eigenvalue",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _leakage(plt, path: Path, held_out=None, seeds: int = 200) -> Path:
    """Left: the held-out row against the frozen fit and against the leaked fit. Right: 200 noise tables."""
    import numpy as np
    train = np.asarray(TRAIN, dtype=float)
    h = np.asarray(HELD_OUT if held_out is None else held_out, dtype=float)
    mu_a, V_a, _ = _fit(np, train)
    mu_b, V_b, _ = _fit(np, np.vstack([train, h]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    ax = axes[0]
    ax.scatter(train[:, 0], train[:, 1], s=80, color=BLUE, marker="o", zorder=3, label="training row")
    ax.scatter([h[0]], [h[1]], s=170, color=RED, marker="D", zorder=4, label=f"held-out row ({h[0]:g}, {h[1]:g})")
    errors = []
    for mu, V, colour, style, name in ((mu_a, V_a, GREEN, "-", "frozen fit (training rows only)"),
                                       (mu_b, V_b, PURPLE, "--", "leaked fit (held-out row included)")):
        v = V[0]
        ax.plot([mu[0] - 6 * v[0], mu[0] + 6 * v[0]], [mu[1] - 6 * v[1], mu[1] + 6 * v[1]], color=colour, lw=2,
                linestyle=style, label=name)
        foot = mu + ((h - mu) @ v) * v
        err = float(((h - foot) ** 2).sum())
        errors.append(err)
        ax.plot([h[0], foot[0]], [h[1], foot[1]], color=colour, lw=2.4, linestyle=":")
        ax.scatter([mu[0]], [mu[1]], s=160, color=colour, marker="*", zorder=5)
    ax.text(6.25, 3.35, f"frozen: squared\nerror {errors[0]:.2f}", fontsize=10, color="black")
    ax.text(2.55, 5.5, f"leaked: squared\nerror {errors[1]:.2f}", fontsize=10, color="black")
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("feature 0")
    ax.set_ylabel("feature 1")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("The leaked line has turned toward the held-out row\n(stars: the two fitted means; dotted: its residual)",
                 fontsize=10.5)

    n_train, n_test, d, k = 30, 10, 20, 5
    honest, leaked, on_train = [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((n_train + n_test, d))
        tr, te = data[:n_train], data[n_train:]
        ma, Va, _ = _fit(np, tr, k)
        mb, Vb, _ = _fit(np, data, k)

        def mse(X, mu, V):
            C = X - mu
            return float(((C - C @ V.T @ V) ** 2).sum(axis=1).mean())
        honest.append(mse(te, ma, Va))
        leaked.append(mse(te, mb, Vb))
        on_train.append(mse(tr, ma, Va))
    ax = axes[1]
    box = ax.boxplot([on_train, leaked, honest], widths=0.55, patch_artist=True, medianprops=dict(color="black"))
    for patch, colour, hatch in zip(box["boxes"], (BLUE, PURPLE, GREEN), ("//", "xx", "..")):
        patch.set_facecolor(colour)
        patch.set_alpha(0.55)
        patch.set_hatch(hatch)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["training rows,\ntraining fit", "held-out rows,\nLEAKED fit", "held-out rows,\nFROZEN fit"],
                       fontsize=9.5)
    for x, values in zip((1, 2, 3), (on_train, leaked, honest)):
        ax.text(x, max(values) + 0.5, f"mean {np.mean(values):.2f}", ha="center", fontsize=10)
    ax.axhline(d - k, color=GREY, lw=1.2, linestyle="--")
    ax.text(0.52, d - k + 0.25, f"d - k = {d - k}: noise left in the discarded directions", fontsize=9, color="black")
    ax.set_ylim(5, 23)
    ax.set_ylabel("mean squared reconstruction error per row")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"{seeds} tables of pure noise (30 training rows, 10 held-out, d = 20, k = 5):\n"
                 "the leaked number looks far better than the honest one", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _direction_fan(plt, path: Path, n_small: int = 20, n_large: int = 200, lines: int = 60, seed: int = 1) -> Path:
    """Re-fitted first directions from many fresh samples: a narrow fan (large gap) and a wide one (small gap)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    u = np.array([0.8, 0.6])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.2))
    for r, (a, b) in enumerate(((2.0, 1.0), (1.1, 1.0))):
        outcomes = _law(np, a, b)
        for c, n in enumerate((n_small, n_large)):
            ax = axes[r][c]
            angles = []
            for _ in range(lines):
                Y = outcomes[rng.integers(0, 4, size=n)]
                _, V, _ = _fit(np, Y)
                v = V[0]
                ax.plot([-3 * v[0], 3 * v[0]], [-3 * v[1], 3 * v[1]], color=BLUE, lw=0.9, alpha=0.45)
                angles.append(math.degrees(math.acos(min(1.0, abs(float(u @ v))))))
            ax.plot([-3.4 * u[0], 3.4 * u[0]], [-3.4 * u[1], 3.4 * u[1]], color="black", lw=2.4, linestyle="--",
                    label="true top line (4, 3)/5")
            ax.plot([], [], color=BLUE, lw=1.2, label=f"{lines} re-fitted first directions")
            ax.scatter(outcomes[:, 0], outcomes[:, 1], s=120, color=ORANGE, marker="o", edgecolor="black", zorder=4,
                       label="the four possible outcomes")
            ax.set_xlim(-3.6, 3.6)
            ax.set_ylim(-3.6, 3.6)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("feature 0")
            ax.set_ylabel("feature 1")
            ax.legend(loc="upper left", fontsize=8.5)
            ax.set_title(f"spreads ({a:g}, {b:g}), gap {a * a - b * b:.2f}, n = {n} per sample\n"
                         f"median angle to the true line: {np.median(angles):.1f} degrees", fontsize=10.5)
    fig.suptitle("Resample, re-fit, draw: the fan of first directions is narrow when the eigenvalue gap is large\n"
                 "and n is large, and wide when the gap is small", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _budget_by_n(plt, path: Path, B: float = 3.0, alpha: float = 0.05, trials: int = 300, seed: int = 4) -> Path:
    """The Hoeffding budget delta against n, with the errors that simulated samples really had."""
    import numpy as np
    d, g = 2, 3.0
    outcomes = _law(np, 2.0, 1.0)
    Sigma = np.array([[73.0, 36.0], [36.0, 52.0]]) / 25.0
    ns = np.array([100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000])
    delta = [d * B * B * math.sqrt(2 * math.log(4 * d * d / alpha) / n)
             + 2 * d * B * B * math.sqrt(2 * math.log(4 * d / alpha) / n) for n in ns]
    rng = np.random.default_rng(seed)
    med, hi = [], []
    for n in ns:
        errs = []
        for _ in range(trials):
            counts = rng.multinomial(int(n), [0.25] * 4)
            mu_hat = counts @ outcomes / n
            M_hat = (outcomes.T * counts) @ outcomes / n
            errs.append(np.linalg.norm(M_hat - np.outer(mu_hat, mu_hat) - Sigma, 2))
        med.append(np.median(errs))
        hi.append(np.max(errs))
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    ax.loglog(ns, delta, color=RED, lw=2.2, marker="s", label="budget delta from the Hoeffding thresholds (B = 3)")
    ax.loglog(ns, hi, color=BLUE, lw=1.6, marker="^", linestyle="--",
              label=f"largest actual error in {trials} simulated samples")
    ax.loglog(ns, med, color=GREEN, lw=1.6, marker="o", linestyle=":", label="median actual error")
    ax.axhline(g, color="black", lw=1.2, linestyle="-.")
    ax.text(ns[0] * 1.05, g * 1.12, "gap g = 3: above this line the angle bound is inapplicable", fontsize=9)
    ax.axhline(g / 2, color=GREY, lw=1.2, linestyle="-.")
    ax.text(ns[0] * 1.05, g / 2 * 0.62, "g/2 = 1.5: between the lines the bound is only the trivial 'sine <= 1'",
            fontsize=9)
    ax.set_xlabel("sample size n (logarithmic axis)")
    ax.set_ylabel("operator-norm error of the covariance (logarithmic axis)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("All three fall like 1/sqrt(n) (parallel straight lines), but the guaranteed budget\n"
                 "sits far above what happens: valid, and conservative", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _angle_bound_regions(plt, path: Path, g: float = 3.0, sweep: int = 360) -> Path:
    """Bound (3) against delta/g, with its three logical regions and the worst sine actually found."""
    import numpy as np
    Sigma = np.array([[73.0, 36.0], [36.0, 52.0]]) / 25.0 * (g / 3.0) + np.eye(2) * (1 - g / 3.0)
    w, V = np.linalg.eigh(Sigma)
    u = V[:, -1]
    gap = w[-1] - w[0]
    ratios = np.linspace(0.02, 1.18, 30)
    worst = []
    for r in ratios:
        delta = r * gap
        m = 0.0
        for k in range(sweep):
            phi = math.pi * k / sweep
            core = np.array([[math.cos(2 * phi), math.sin(2 * phi)], [math.sin(2 * phi), -math.cos(2 * phi)]])
            E = delta * (V @ core @ V.T)                  # symmetric, operator norm exactly delta
            _, Vh = np.linalg.eigh(Sigma + E)
            m = max(m, math.sqrt(max(0.0, 1 - float(u @ Vh[:, -1]) ** 2)))
        worst.append(m)
    x = np.linspace(0.001, 0.999, 500)
    bound = np.minimum(1.0, x / (1 - x))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axvspan(0, 0.5, color=GREEN, alpha=0.18, hatch="..")
    ax.axvspan(0.5, 1.0, color=ORANGE, alpha=0.20, hatch="//")
    ax.axvspan(1.0, 1.2, color=RED, alpha=0.18, hatch="xx")
    ax.plot(x, bound, color="black", lw=2.4, label="bound (3): min(1, delta / (g - delta))")
    ax.plot(ratios, worst, color=BLUE, lw=1.2, marker="o", markersize=5, linestyle="--",
            label="largest sine over a sweep of 360 perturbations of that size")
    ax.text(0.25, 0.80, "USEFUL\ndelta < g/2\nbound below 1", ha="center", fontsize=10)
    ax.text(0.75, 0.42, "TRIVIAL\ng/2 <= delta < g\nbound says only\n'sine <= 1'", ha="center", fontsize=10)
    ax.text(1.10, 0.42, "INAPPLICABLE\ndelta >= g\nno bound\nis stated", ha="center", fontsize=10)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("covariance error budget as a share of the gap, delta / g")
    ax.set_ylabel("sine of the angle between true and estimated top line")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Three different logical outcomes of the angle theorem, and what perturbations really do",
                 fontsize=11)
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
        _centre(plt, outdir / "071_centre.png"),
        _directions(plt, outdir / "071_directions_projections.png"),
        _variance_by_angle(plt, outdir / "071_variance_by_angle.png"),
        _leakage(plt, outdir / "071_leakage.png"),
        _direction_fan(plt, outdir / "071_direction_fan.png"),
        _budget_by_n(plt, outdir / "071_budget_by_n.png"),
        _angle_bound_regions(plt, outdir / "071_angle_bound_regions.png"),
    ]
