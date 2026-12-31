"""fML03.py -- figures for the machine-learning lesson ML03 (features and owned preprocessing).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run as a script, it writes the tracked copies into prereq/figures/.
Colours are the Okabe-Ito colour-blind-safe set; every series also differs by line style or marker
and carries a text label, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9", "#E69F00")


# ----------------------------------------------------------------------------- data shared with the lesson
HOUSES = [(50, 2, 1990, "north"), (80, 4, 2005, "south"), (120, 4, 1975, "north"), (60, 2, 2015, "east")]
GD_X = [[-2.0, 10.0], [-1.0, -20.0], [0.0, 0.0], [1.0, 20.0], [2.0, -10.0]]
GD_Y = [-3.0, -8.0, 0.0, 6.0, 5.0]


def _table(ax, x0, y0, header, rows, col_w, row_h=0.6, face="#f2f2f2", fontsize=10):
    """Draw a small grid table with its top-left corner at (x0, y0)."""
    from matplotlib.patches import Rectangle
    for j, h in enumerate(header):
        ax.add_patch(Rectangle((x0 + sum(col_w[:j]), y0 - row_h), col_w[j], row_h,
                               facecolor="#dddddd", edgecolor=BLACK, lw=0.8))
        ax.text(x0 + sum(col_w[:j]) + col_w[j] / 2, y0 - row_h / 2, h, ha="center", va="center",
                fontsize=fontsize - 1, fontweight="bold")
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((x0 + sum(col_w[:j]), y0 - (i + 2) * row_h), col_w[j], row_h,
                                   facecolor=face, edgecolor=BLACK, lw=0.8))
            ax.text(x0 + sum(col_w[:j]) + col_w[j] / 2, y0 - (i + 1.5) * row_h, str(v), ha="center",
                    va="center", fontsize=fontsize)


def fig_feature_map(plt, path):
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.set_xlim(0, 27)
    ax.set_ylim(0.9, 6)
    ax.axis("off")
    ax.set_title("A predictor is a feature map plus weights: raw records -> named numerical features -> predictions",
                 fontsize=12)
    raw_rows = [[a, r, b, d] for a, r, b, d in HOUSES]
    _table(ax, 0.3, 5.0, ["area m²", "rooms", "built", "district"], raw_rows, [1.6, 1.4, 1.5, 1.8],
           face="#fdebd9")
    ax.text(3.45, 5.3, "raw records (what was recorded)", ha="center", fontsize=10)
    feats = [[a, 2026 - b, a // r, 1 if d == "north" else 0] for a, r, b, d in HOUSES]
    _table(ax, 9.6, 5.0, ["area_m2", "age_years", "area_per_room", "is_north"], feats, [2.0, 2.3, 3.1, 1.9],
           face="#e8f1f8")
    ax.text(14.25, 5.3, "features φ(r) (what the model sees)", ha="center", fontsize=10)
    preds = [[20 + 2 * f[0] - f[1] + f[2] + 10 * f[3]] for f in feats]
    _table(ax, 22.6, 5.0, ["g(r)"], preds, [1.8], face="#e3f4ee")
    ax.text(23.5, 5.3, "predictions", ha="center", fontsize=10)
    for x0, x1, label in ((6.8, 9.4, "φ"), (19.1, 22.4, "a + wᵀφ")):
        ax.annotate("", xy=(x1, 3.2), xytext=(x0, 3.2),
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color=BLACK, mutation_scale=22))
        ax.text((x0 + x1) / 2, 3.55, label, ha="center", fontsize=13)
    ax.text(20.75, 2.45, "a = 20\nw = [2, −1, 1, 10]", ha="center", va="top", fontsize=10)
    ax.text(13.8, 1.35, "Fixed in the map: reference year 2026, area / rooms, 1 if north. "
            "The column names are part of the model.", ha="center", fontsize=10, style="italic")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_standardize(plt, path):
    xs = [7, 9, 10, 11, 13]
    mu, s = 10.0, 2.0
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y_raw, y_z = 2.0, 0.0
    ax.set_xlim(5.5, 14.5)
    ax.set_ylim(-0.9, 2.9)
    ax.axis("off")
    ax.set_title("Standardising moves the origin to the training mean and makes one training scale one unit",
                 fontsize=12)
    ax.plot([6, 14], [y_raw, y_raw], color=BLACK, lw=1.2)
    ax.plot([6, 14], [y_z, y_z], color=BLACK, lw=1.2)
    for t in range(6, 15):
        ax.plot([t, t], [y_raw - 0.07, y_raw + 0.07], color=BLACK, lw=1)
        ax.text(t, y_raw - 0.25, str(t), ha="center", fontsize=9)
    for zt in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2):
        xpos = mu + s * zt
        ax.plot([xpos, xpos], [y_z - 0.07, y_z + 0.07], color=BLACK, lw=1)
        ax.text(xpos, y_z - 0.27, f"{zt:g}", ha="center", fontsize=9)
    ax.text(5.6, y_raw + 0.25, "raw x", fontsize=11, fontweight="bold")
    ax.text(5.6, y_z + 0.45, "z = (x − 10) / 2", fontsize=11, fontweight="bold")
    ax.plot([mu, mu], [y_raw - 0.25, y_raw + 0.45], color=ORANGE, lw=2.5)
    ax.text(mu, y_raw + 0.55, "training mean μ = 10", ha="center", color=ORANGE, fontsize=10)
    ax.annotate("", xy=(mu + s, y_raw + 0.3), xytext=(mu, y_raw + 0.3),
                arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.6))
    ax.text(mu + s / 2 + 0.05, y_raw + 0.36, "s = 2", color=BLUE, fontsize=10, ha="center")
    ax.annotate("", xy=(mu - s, y_raw + 0.3), xytext=(mu, y_raw + 0.3),
                arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.6))
    ax.text(mu - s / 2, y_raw + 0.36, "s = 2", color=BLUE, fontsize=10, ha="center")
    for x in xs:
        z = (x - mu) / s
        ax.plot([x, mu + s * z], [y_raw, y_z], color=GREY, ls="--", lw=1)
        ax.plot(x, y_raw, "o", color=BLACK, ms=8)
        ax.plot(mu + s * z, y_z, "s", color=GREEN, ms=8)
    ax.text(10, -0.75, "Same order, same ratios of gaps: only the origin and the unit change "
            "(divisor m = 5: v = 20/5 = 4, s = 2).", ha="center", fontsize=10, style="italic")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _gd_path(np, X, y, alpha, steps):
    w = np.zeros(2)
    path = [w.copy()]
    m = len(y)
    for _ in range(steps):
        w = w + alpha * 2 * X.T @ (y - X @ w) / m
        path.append(w.copy())
    return np.array(path)


def fig_gd_scale(plt, path):
    import numpy as np
    X = np.array(GD_X)
    y = np.array(GD_Y)
    m = len(y)
    s = X.std(axis=0)
    Z = X / s
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, M, name, xl, yl, alpha, steps in (
            (axes[0], X, "raw x: condition number 100, step 1/400 → 1290 steps", (-0.5, 4.5), (-0.6, 0.9), 1 / 400, 1290),
            (axes[1], Z, "standardized z: condition number 1, step 1/2 → 1 step", (-0.5, 5.5), (-0.5, 4.0), 0.5, 1)):
        w1 = np.linspace(*xl, 300)
        w2 = np.linspace(*yl, 300)
        W1, W2 = np.meshgrid(w1, w2)
        R = y[None, None, :] - (W1[..., None] * M[:, 0] + W2[..., None] * M[:, 1])
        L = (R ** 2).mean(axis=-1)
        best = np.linalg.solve(M.T @ M, M.T @ y)
        lbest = np.mean((y - M @ best) ** 2)
        levels = lbest + np.array([0.05, 0.3, 1, 3, 8, 16, 30])
        cs = ax.contour(W1, W2, L, levels=levels, colors=GREY, linewidths=1)
        ax.clabel(cs, fmt=lambda v: f"{v:.1f}", fontsize=7)
        p = _gd_path(np, M, y, alpha, steps)
        ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=1.5, label="gradient-descent path")
        marks = p[::100] if steps > 10 else p
        ax.plot(marks[:, 0], marks[:, 1], "o", color=BLUE, ms=4,
                label="every 100th step" if steps > 10 else "each step")
        ax.plot(0, 0, "s", color=BLACK, ms=7, label="start (0, 0)")
        ax.plot(*best, "*", color=ORANGE, ms=15, label=f"minimum ({best[0]:.2f}, {best[1]:.2f})")
        ax.set_aspect("equal")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel("weight w₁" if M is X else "weight on z₁", fontsize=11)
        ax.set_ylabel("weight w₂" if M is X else "weight on z₂", fontsize=11)
        ax.set_title(name, fontsize=11)
        ax.grid(True, color="#eeeeee")
        ax.legend(fontsize=8, loc="lower right" if M is X else "upper left")
    fig.suptitle("Same data, same model: unequal feature scales stretch the loss bowl and slow gradient descent",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    del m


def leak_scaler_data(np, reps=2000):
    """Snippet ML03-10, Part B, with the same seed and order of random draws."""
    rng = np.random.default_rng(0)
    scales = np.array([1.0, 1.0, 10.0, 100.0, 1000.0])

    def draw(n):
        X = rng.standard_normal((n, 5)) * scales
        return X, X[:, 0] + X[:, 2] / 10 + rng.standard_normal(n)

    def fit_linear(Zm, yv, lam):
        A = np.column_stack([np.ones(len(Zm)), Zm])
        D = np.eye(A.shape[1])
        D[0, 0] = 0.0
        return np.linalg.solve(A.T @ A + lam * D, A.T @ yv)

    def pred(th, Zm):
        return th[0] + Zm @ th[1:]

    Xtr, ytr = draw(20)        # Part A's draws, so that Part B sees the same stream as the snippet
    Xte, yte = draw(20)
    out = {"train only": [], "all rows": []}
    for _ in range(reps):
        Xtr, ytr = draw(20)
        Xte, yte = draw(20)
        Xn, yn = draw(1000)
        for name, rows in (("train only", Xtr), ("all rows", np.vstack([Xtr, Xte]))):
            mu, s = rows.mean(axis=0), rows.std(axis=0)
            th = fit_linear((Xtr - mu) / s, ytr, 5.0)
            out[name].append(np.mean((yte - pred(th, (Xte - mu) / s)) ** 2)
                             - np.mean((yn - pred(th, (Xn - mu) / s)) ** 2))
    return {k: np.array(v) for k, v in out.items()}


def leak_screen_data(np, reps=500):
    """Snippet ML03-11 with the same seed."""
    rng = np.random.default_rng(1)
    n_train, n_test, n_features, keep = 20, 20, 200, 5

    def screen(X, y):
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        corr = (Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc))
        return np.argsort(-np.abs(corr))[:keep]

    def r2(cols, Xtr, ytr, Xte, yte):
        A = np.column_stack([np.ones(len(Xtr)), Xtr[:, cols]])
        th = np.linalg.lstsq(A, ytr, rcond=None)[0]
        p = th[0] + Xte[:, cols] @ th[1:]
        return 1 - np.mean((yte - p) ** 2) / np.mean((yte - ytr.mean()) ** 2)

    out = {"screen on train only": [], "screen on all rows": []}
    for _ in range(reps):
        X = rng.standard_normal((n_train + n_test, n_features))
        y = rng.standard_normal(n_train + n_test)
        Xtr, ytr, Xte, yte = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
        out["screen on train only"].append(r2(screen(Xtr, ytr), Xtr, ytr, Xte, yte))
        out["screen on all rows"].append(r2(screen(X, y), Xtr, ytr, Xte, yte))
    return {k: np.array(v) for k, v in out.items()}


def fig_leak_simulation(plt, path):
    import numpy as np
    a = leak_scaler_data(np)
    b = leak_screen_data(np)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    bins = np.linspace(-3, 3, 61)
    ax = axes[0]
    ax.hist(a["train only"], bins=bins, histtype="step", lw=2, color=BLUE, ls="-",
            label=f"scaler fit on train only (mean {a['train only'].mean():+.4f})")
    ax.hist(a["all rows"], bins=bins, histtype="step", lw=2, color=ORANGE, ls="--",
            label=f"scaler fit on all rows (mean {a['all rows'].mean():+.4f})")
    ax.axvline(0, color=BLACK, lw=1)
    ax.set_xlabel("reported test MSE − MSE on 1000 fresh rows", fontsize=11)
    ax.set_ylabel("number of repetitions (of 2000)", fontsize=11)
    ax.set_title("Scaler leak, ridge model: no visible effect", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    bins = np.linspace(-3, 1, 41)
    ax.hist(np.clip(b["screen on train only"], -3, 1), bins=bins, histtype="step", lw=2, color=BLUE, ls="-",
            label=f"screen on train only (mean {b['screen on train only'].mean():+.3f})")
    ax.hist(np.clip(b["screen on all rows"], -3, 1), bins=bins, histtype="step", lw=2, color=ORANGE, ls="--",
            label=f"screen on all rows (mean {b['screen on all rows'].mean():+.3f})")
    ax.axvline(0, color=BLACK, lw=1.5)
    ax.text(-2.95, ax.get_ylim()[1] * 0.6, "R² = 0: equal test error to\nthe training-mean baseline", fontsize=9)
    ax.set_xlabel("held-out R² (values below −3 drawn at −3)", fontsize=11)
    ax.set_ylabel("number of repetitions (of 500)", fontsize=11)
    ax.set_title("Target-reading screening leak: optimistic", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("A leak's effect depends on what was fitted: tiny for a scaler here, large when targets are read",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_missing(plt, path):
    import numpy as np
    rng = np.random.default_rng(0)                     # snippet ML03-14
    x = rng.normal(50.0, 10.0, size=100000)
    mcar = rng.random(x.size) < 0.30
    mnar = rng.random(x.size) < np.where(x > 60, 0.8, 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    bins = np.linspace(10, 90, 81)
    ax = axes[0]
    ax.hist(x, bins=bins, histtype="step", lw=2, color=BLACK, label="complete values (unseen in practice)")
    ax.hist(x[~mnar], bins=bins, color=SKY, alpha=0.8, label="observed under MNAR")
    ax.axvline(x.mean(), color=BLACK, lw=2, ls="-", label=f"complete mean {x.mean():.2f}")
    ax.axvline(x[~mnar].mean(), color=ORANGE, lw=2, ls="--", label=f"observed mean {x[~mnar].mean():.2f}")
    ax.set_xlabel("value", fontsize=11)
    ax.set_ylabel("count", fontsize=11)
    ax.set_title("MNAR: high values go missing, the observed mean is biased low", fontsize=11)
    ax.set_ylim(0, 6000)
    ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    ax = axes[1]
    h = x[~mcar].mean()
    filled = np.where(mcar, h, x)
    ax.hist(filled, bins=bins, color=GREEN, alpha=0.8, label="column after mean imputation (MCAR)")
    ax.hist(x, bins=bins, histtype="step", lw=1.5, color=BLACK, ls="--", label="complete values")
    ax.annotate(f"spike: 30% of rows set to h = {h:.2f}", xy=(h, 25000), xytext=(58, 22000), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlabel("value", fontsize=11)
    ax.set_ylabel("count", fontsize=11)
    ax.set_ylim(0, 38000)
    ax.set_title(f"MCAR: mean kept, spread shrinks (std {filled.std():.2f} vs {x.std():.2f})", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("What a missingness mechanism and a fill policy do to a column of 100,000 values", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_one_hot(plt, path):
    from matplotlib.patches import Rectangle
    rows = ["red", "blue", "red", "blue"]
    cols = ["intercept", "color=blue", "color=red", "color=UNKNOWN"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(-1.6, 8.2)
    ax.set_ylim(-0.9, 5.2)
    ax.axis("off")
    ax.set_title("Full one-hot columns add up to the intercept column; the UNKNOWN column is zero in training",
                 fontsize=12)
    for i, r in enumerate(rows):
        y = 3.5 - i
        ax.text(-0.2, y + 0.4, f"row {i + 1}: {r}", ha="right", va="center", fontsize=10)
        vals = [1, int(r == "blue"), int(r == "red"), 0]
        for j, v in enumerate(vals):
            ax.add_patch(Rectangle((j * 1.25, y), 1.2, 0.8, facecolor=("#9ecae1" if v else "white"),
                                   edgecolor=BLACK, lw=1))
            ax.text(j * 1.25 + 0.6, y + 0.4, str(v), ha="center", va="center", fontsize=12)
        ax.text(5.25, y + 0.4, "=", ha="center", va="center", fontsize=14)
        ax.add_patch(Rectangle((5.8, y), 1.6, 0.8, facecolor="#fdd0a2", edgecolor=BLACK, lw=1))
        ax.text(6.6, y + 0.4, str(vals[1] + vals[2] + vals[3]), ha="center", va="center", fontsize=12)
    for j, c in enumerate(cols):
        ax.text(j * 1.25 + 0.6, 4.55, c, ha="center", va="bottom", fontsize=9, rotation=0)
    ax.text(6.6, 4.55, "blue + red\n+ UNKNOWN", ha="center", va="bottom", fontsize=9)
    ax.add_patch(Rectangle((3 * 1.25 - 0.06, 0.44), 1.32, 3.92, fill=False, edgecolor=ORANGE, lw=2, ls="--"))
    ax.text(2.4, -0.45, "intercept column = sum of category columns  →  rank 2 of 4 columns; "
            "dashed: UNKNOWN never seen in training", ha="center", fontsize=10, style="italic")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_poly(plt, path):
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    t = np.linspace(-1.5, 1.5, 200)
    ax.plot(t, np.ones_like(t), color=BLACK, lw=2, ls="-", label="1")
    ax.plot(t, t, color=BLUE, lw=2, ls="--", label="t")
    ax.plot(t, t ** 2, color=ORANGE, lw=2, ls="-.", label="t²")
    for tt in (-1, 0, 1):
        ax.axvline(tt, color=GREY, ls=":", lw=1.2)
        for val, mk, col in ((1, "s", BLACK), (tt, "o", BLUE), (tt ** 2, "^", ORANGE)):
            ax.plot(tt, val, mk, color=col, ms=8)
        ax.text(tt, 2.35, f"t = {tt}: row [1, {tt}, {tt ** 2}]", ha="center", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
    ax.set_ylim(-1.7, 2.6)
    ax.set_xlabel("input t", fontsize=11)
    ax.set_ylabel("feature value", fontsize=11)
    ax.set_title("Feature functions 1, t, t²; each training input gives one design row", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, color="#eeeeee")
    ax = axes[1]
    tt = np.arange(0.0, 11.0)
    degrees = range(1, 6)
    raw, after, first = [], [], []
    for d in degrees:
        P = np.vander(tt, d + 1, increasing=True)
        A = P.copy()
        A[:, 1:] = (P[:, 1:] - P[:, 1:].mean(axis=0)) / P[:, 1:].std(axis=0)
        z = (tt - tt.mean()) / tt.std()
        raw.append(np.linalg.cond(P))
        after.append(np.linalg.cond(A))
        first.append(np.linalg.cond(np.vander(z, d + 1, increasing=True)))
    ax.semilogy(list(degrees), raw, "o-", color=ORANGE, label="raw powers of t ∈ {0..10}")
    ax.semilogy(list(degrees), after, "s--", color=BLUE, label="powers, then standardise columns")
    ax.semilogy(list(degrees), first, "^-.", color=GREEN, label="standardise t, then powers")
    for vals in (raw, after, first):
        ax.text(5.08, vals[-1], f"{vals[-1]:.3g}", va="center", fontsize=9)
    ax.set_xlim(0.8, 5.7)
    ax.set_xticks(list(degrees))
    ax.set_xlabel("polynomial degree", fontsize=11)
    ax.set_ylabel("condition number of the design (log scale)", fontsize=11)
    ax.set_title("Raw powers make the design ill-conditioned", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, which="both", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_fit_transform(plt, path):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.5, 10)
    ax.axis("off")
    ax.set_title("Fit once on training rows; every split is transformed with the same frozen state", fontsize=12)

    def box(x, y, w, h, text, face, fs=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2", facecolor=face, edgecolor=BLACK))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    box(0.5, 5.6, 4.2, 2.0, "training rows", "#fdebd9", 11)
    box(8.0, 4.4, 6.0, 4.4, "frozen state\ncolumns (age,)\nm = 3\nmean = 2.0\nscale = 1.632993\n"
        "zero-variance flags\nfingerprint", "#e8f1f8", 10)
    ax.annotate("", xy=(7.8, 6.6), xytext=(4.9, 6.6), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=BLACK))
    ax.text(6.35, 7.0, "fit\n(read once)", ha="center", fontsize=10)
    outs = [("training rows → z", 8.0), ("validation rows → z", 5.6), ("test rows → z", 3.2)]
    for text, y in outs:
        box(18.2, y, 5.0, 1.4, text, "#e3f4ee", 10)
        ax.annotate("", xy=(18.0, y + 0.7), xytext=(14.2, 6.6),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color=BLUE))
    ax.text(16.1, 8.3, "transform\n(read only)", ha="center", fontsize=10, color=BLUE)
    ax.annotate("", xy=(2.6, 5.4), xytext=(18.0, 3.4),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=ORANGE, ls="--",
                                connectionstyle="arc3,rad=-0.42"))
    ax.text(15.6, 1.2, "✗", fontsize=34, color=ORANGE, ha="center", va="center")
    ax.text(15.6, 0.1, "leak: never fit on validation or test rows", ha="center", fontsize=10, color=ORANGE)
    box(8.6, 2.5, 4.8, 1.1, "save / load: float.hex text\n(bit-exact round trip)", "#f2f2f2", 9)
    ax.plot([11.0, 11.0], [3.8, 4.2], color=BLACK, lw=1)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_investigation(plt, path):
    import numpy as np
    x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    base = np.array([1.0, -2.0, 0.0, 2.0, -1.0])
    e = np.array([1.0, -1.0, 0.0, -1.0, 1.0])
    y = 3 * x1 + 2 * base + e
    ratios = [2, 4, 8, 16, 32]
    steps = []
    for r in ratios:
        X = np.column_stack([x1, r * base])
        m = len(y)
        alpha = 1 / np.linalg.eigvalsh(2 * X.T @ X / m).max()
        best = np.mean((y - X @ np.linalg.solve(X.T @ X, X.T @ y)) ** 2)
        w = np.zeros(2)
        for k in range(1, 10 ** 6):
            w = w + alpha * 2 * X.T @ (y - X @ w) / m
            if np.mean((y - X @ w) ** 2) - best < 1e-10:
                steps.append(k)
                break
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.loglog(ratios, steps, "o", color=BLUE, ms=9, label="measured steps")
    ref = [steps[0] * (r / ratios[0]) ** 2 for r in ratios]
    ax.loglog(ratios, ref, "--", color=ORANGE, lw=1.8, label="reference: slope exactly 2")
    for r, k in zip(ratios, steps):
        ax.text(r * 1.08, k * 0.8, str(k), fontsize=10)
    slope = np.polyfit(np.log(ratios), np.log(steps), 1)[0]
    ax.set_xlabel("ratio of the two feature scales (log scale)", fontsize=11)
    ax.set_ylabel("gradient-descent steps to 1e−10 (log scale)", fontsize=11)
    ax.set_title(f"Steps grow like the scale ratio squared (fitted slope {slope:.3f})", fontsize=12)
    from matplotlib.ticker import NullFormatter
    ax.set_xticks(ratios)
    ax.set_xticklabels([str(r) for r in ratios])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", color="#eeeeee")
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "ML03_feature_map.png": fig_feature_map,
    "ML03_standardize.png": fig_standardize,
    "ML03_gd_scale.png": fig_gd_scale,
    "ML03_leak_simulation.png": fig_leak_simulation,
    "ML03_missing.png": fig_missing,
    "ML03_one_hot.png": fig_one_hot,
    "ML03_poly.png": fig_poly,
    "ML03_fit_transform.png": fig_fit_transform,
    "ML03_investigation.png": fig_investigation,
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
