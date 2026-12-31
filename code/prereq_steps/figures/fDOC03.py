"""fDOC03.py -- figures for prereq document 03 (Attention Is All You Need), step-by-step layer.

make(outdir) draws every figure of the tutorial into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; lines also differ
by style and marker, and every number that matters is printed as text, so no information is carried
by colour alone. Run as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY, SKY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777", "#56B4E9"

Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
K = [[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]]
V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]


def _softmax_rows(np, S):
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    return A / A.sum(axis=-1, keepdims=True)


def _table(ax, M, title, fmt="{:.3f}", cmap="Blues", vmin=None, vmax=None, row_labels=None, col_labels=None):
    import numpy as np
    M = np.asarray(M, dtype=float)
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    lo = M.min() if vmin is None else vmin
    hi = M.max() if vmax is None else vmax
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            dark = (M[i, j] - lo) / (hi - lo + 1e-12) > 0.6
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if dark else BLACK)
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels(col_labels or [str(j + 1) for j in range(M.shape[1])], fontsize=11)
    ax.set_yticklabels(row_labels or [str(i + 1) for i in range(M.shape[0])], fontsize=11)
    ax.set_title(title, fontsize=12)


def fig_positional_encoding(plt, np, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    D, L = 16, 50
    f = np.exp(-math.log(10000.0) * np.arange(0, D, 2) / D)
    ang = np.arange(L)[:, None] * f[None, :]
    pe = np.empty((L, D))
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    im = a1.imshow(pe, aspect="auto", cmap="PuOr", vmin=-1, vmax=1)
    a1.set_xlabel("channel (even = sine, odd = cosine)", fontsize=11)
    a1.set_ylabel("position p", fontsize=11)
    a1.set_title("Position table, D = 16: fast waves on the left,\nslow waves on the right", fontsize=12)
    fig.colorbar(im, ax=a1, label="PE value")
    p = np.linspace(0, 6.5, 400)
    a2.plot(p, np.sin(p), color=BLUE, lw=2.2, label="channel 0: sin(p)")
    a2.plot(p, np.sin(p / 100), color=ORANGE, lw=2.2, ls="--", label="channel 2: sin(p/100)")
    for pos in (1, 3):
        for val, col, mk, dy in ((math.sin(pos), BLUE, "o", 0.12), (math.sin(pos / 100), ORANGE, "s", -0.16)):
            a2.plot([pos], [val], marker=mk, color=col, ms=9, mec=BLACK)
            a2.annotate(f"p={pos}: {val:.6f}", (pos, val), xytext=(pos + 0.12, val + dy), fontsize=10)
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xlabel("position p", fontsize=11)
    a2.set_ylabel("channel value", fontsize=11)
    a2.set_title("D = 4: the two sine channels, with the hand values at p = 1 and 3", fontsize=12)
    a2.legend(loc="lower left", fontsize=10)
    a2.set_ylim(-1.2, 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_softmax(plt, np, path):
    z = np.array([2.0, 1.0, 0.0])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for r, (scores, label) in enumerate(((z, "scores z = [2, 1, 0]"), (z - z.max(), "shifted z - max(z) = [0, -1, -2]"))):
        e = np.exp(scores)
        p = e / e.sum()
        for c, (vals, title, col) in enumerate(((scores, label, GREY), (e, "exponentials", SKY), (p, "probabilities", BLUE))):
            ax = axes[r, c]
            bars = ax.bar(["token 0", "token 1", "token 2"], vals, color=col, edgecolor=BLACK)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (0.03 * (max(vals) - min(min(vals), 0)) if v >= 0 else -0.25),
                        f"{v:.3f}" if c == 2 else f"{v:.2f}", ha="center", fontsize=11)
            ax.axhline(0, color=BLACK, lw=0.8)
            ax.set_title(title + (f"   (sum {e.sum():.4f})" if c == 1 else ""), fontsize=11)
            ax.set_ylabel("value", fontsize=10)
            if c == 2:
                ax.set_ylim(0, 0.8)
            elif c == 0 and r == 1:
                ax.set_ylim(-2.6, 0.5)
            else:
                ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("Softmax: subtracting the maximum changes the exponentials, not the probabilities", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_attention_by_hand(plt, np, path):
    Qa, Ka, Va = np.array(Q), np.array(K), np.array(V)
    S = Qa @ Ka.T / math.sqrt(2)
    A = _softmax_rows(np, S)
    O = A @ Va
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [3, 3, 2]})
    _table(axes[0], S, "1. scaled scores  q_i . k_j / sqrt(2)", row_labels=["q1", "q2", "q3"],
           col_labels=["k1", "k2", "k3"])
    _table(axes[1], A, "2. weights: softmax of each row", row_labels=[f"q{i+1} (sum {A[i].sum():.0f})" for i in range(3)],
           col_labels=["k1", "k2", "k3"], vmin=0, vmax=1, cmap="Greens")
    _table(axes[2], O, "3. output = weights @ V", row_labels=["o1", "o2", "o3"], col_labels=["coord 1", "coord 2"],
           cmap="Purples", vmin=0, vmax=2.2)
    for ax in axes:
        ax.set_xlabel("key j" if ax is not axes[2] else "output coordinate", fontsize=11)
    axes[0].set_ylabel("query i", fontsize=11)
    fig.suptitle("Equation (1) on the running example: scores, then row-wise weights, then weighted values", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _scaling_data(np):
    rng = np.random.default_rng(0)
    rows = []
    for d_k in (1, 4, 16, 64, 256, 1024):
        q = rng.standard_normal((2000, d_k))
        k = rng.standard_normal((2000, 8, d_k))
        s = np.einsum("nd,nkd->nk", q, k)
        mm = []
        for sc in (s, s / np.sqrt(d_k)):
            p = np.exp(sc - sc.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            mm.append(p.max(axis=1).mean())
        rows.append((d_k, s.var(), (s / np.sqrt(d_k)).var(), mm[0], mm[1]))
    return rows


def fig_scaling(plt, np, path):
    rows = _scaling_data(np)
    d = [r[0] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.loglog(d, [r[1] for r in rows], "o-", color=ORANGE, ms=8, lw=2, label="raw q . k")
    a1.loglog(d, [r[2] for r in rows], "s--", color=BLUE, ms=8, lw=2, label="scaled q . k / sqrt(d_k)")
    a1.loglog(d, d, ":", color=GREY, lw=1.5, label="the line variance = d_k")
    a1.set_xscale("log", base=4)
    a1.set_xticks(d, [str(x) for x in d])
    a1.minorticks_off()
    a1.set_xlabel("d_k (key width)", fontsize=11)
    a1.set_ylabel("measured variance (log scale)", fontsize=11)
    a1.set_title("Footnote 4: raw score variance grows like d_k;\nscaled stays at 1", fontsize=12)
    a1.legend(fontsize=10)
    a2.semilogx(d, [r[3] for r in rows], "o-", color=ORANGE, ms=8, lw=2, label="raw scores")
    a2.semilogx(d, [r[4] for r in rows], "s--", color=BLUE, ms=8, lw=2, label="scaled scores")
    a2.axhline(1 / 8, color=GREY, ls=":", lw=1.5)
    a2.text(1.1, 1 / 8 + 0.02, "uniform over 8 keys: 0.125", fontsize=10, color=GREY)
    for r in rows:
        a2.annotate(f"{r[3]:.2f}", (r[0], r[3]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        a2.annotate(f"{r[4]:.2f}", (r[0], r[4]), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9)
    a2.set_xscale("log", base=4)
    a2.set_xticks(d, [str(x) for x in d])
    a2.minorticks_off()
    a2.set_ylim(0, 1.08)
    a2.set_xlabel("d_k (key width)", fontsize=11)
    a2.set_ylabel("average largest softmax weight", fontsize=11)
    a2.set_title("Without scaling the softmax becomes nearly one-hot", fontsize=12)
    a2.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_causal_mask(plt, np, path):
    Qa, Ka = np.array(Q), np.array(K)
    S = Qa @ Ka.T / math.sqrt(2)
    keep = np.tril(np.ones((3, 3), dtype=bool))
    A = _softmax_rows(np, np.where(keep, S, -np.inf))
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    for i in range(3):
        for j in range(3):
            if keep[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#cfe8f7", edgecolor=BLACK))
                ax.text(j, i, f"weight\n{A[i, j]:.3f}", ha="center", va="center", fontsize=13)
            else:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#dddddd", edgecolor=BLACK,
                                           hatch="///"))
                ax.text(j, i, "score -inf\nweight 0", ha="center", va="center", fontsize=12,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(["key 1", "key 2", "key 3"], fontsize=11)
    ax.set_yticklabels(["query 1", "query 2", "query 3"], fontsize=11)
    ax.set_xlabel("key position j (what may be read)", fontsize=11)
    ax.set_ylabel("query position i (who reads)", fontsize=11)
    ax.set_title("Causal mask on the running example: keep j <= i;\neach row's open cells sum to 1", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_multihead(plt, np, path):
    V4 = np.array([[1, 0, 3, 0], [0, 1, 0, 3], [2, 2, 0, 0]], dtype=float)
    Qa, Ka, Va = np.array(Q), np.array(K), np.array(V)
    h1 = _softmax_rows(np, Qa @ Ka.T / math.sqrt(2)) @ Va
    h2 = np.ones((3, 2))
    C = np.concatenate([h1, h2], axis=1)
    WO = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]], dtype=float)
    Y = C @ WO
    fig, ax = plt.subplots(figsize=(15, 5.2))
    ax.set_xlim(0, 30)
    ax.set_ylim(-1.2, 5.2)
    ax.axis("off")

    def grid(x0, M, colors, hatches, title, fmt="{:.3f}", w=1.25):
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.add_patch(plt.Rectangle((x0 + j * w, 3 - i), w, 1, facecolor=colors[j], edgecolor=BLACK,
                                           hatch=hatches[j]))
                ax.text(x0 + j * w + w / 2, 3.5 - i, fmt.format(M[i, j]), ha="center", va="center", fontsize=10,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5))
        ax.text(x0 + M.shape[1] * w / 2, 4.35, title, ha="center", fontsize=11)
        return x0 + M.shape[1] * w

    b, o = "#cfe8f7", "#fbd9c4"
    e1 = grid(0.3, V4, [b, b, o, o], ["", "", "//", "//"], "V4 (3 x 4)\ncols 0-1: head 1 | cols 2-3: head 2", fmt="{:.0f}")
    ax.annotate("", xy=(7.4, 3.2), xytext=(e1 + 0.2, 2.2), arrowprops=dict(arrowstyle="-|>", lw=1.6))
    ax.annotate("", xy=(7.4, 0.2), xytext=(e1 + 0.2, 1.8), arrowprops=dict(arrowstyle="-|>", lw=1.6))
    ax.text(5.9, 2.75, "split", fontsize=11)
    for i in range(3):
        for j in range(2):
            ax.add_patch(plt.Rectangle((7.6 + j * 1.25, 4.1 - i * 0.65), 1.25, 0.65, facecolor=b, edgecolor=BLACK))
            ax.text(7.6 + j * 1.25 + 0.62, 4.42 - i * 0.65, f"{h1[i, j]:.3f}", ha="center", va="center", fontsize=9)
            ax.add_patch(plt.Rectangle((7.6 + j * 1.25, 0.95 - i * 0.65), 1.25, 0.65, facecolor=o, edgecolor=BLACK,
                                       hatch="//"))
            ax.text(7.6 + j * 1.25 + 0.62, 1.27 - i * 0.65, f"{h2[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.3))
    ax.text(8.85, 4.95, "head 1: attend (section 6)", ha="center", fontsize=10)
    ax.text(8.85, -1.05, "head 2: attend (averages: [1, 1])", ha="center", fontsize=10)
    ax.annotate("", xy=(11.6, 2.4), xytext=(10.25, 3.4), arrowprops=dict(arrowstyle="-|>", lw=1.6))
    ax.annotate("", xy=(11.6, 1.8), xytext=(10.25, 0.6), arrowprops=dict(arrowstyle="-|>", lw=1.6))
    ax.text(10.4, 2.0, "join", fontsize=11)
    e3 = grid(11.8, C, [b, b, o, o], ["", "", "//", "//"], "C = concat (3 x 4)")
    ax.annotate("", xy=(e3 + 1.7, 2.0), xytext=(e3 + 0.2, 2.0), arrowprops=dict(arrowstyle="-|>", lw=1.6))
    ax.text(e3 + 0.35, 2.25, "@ W^O", fontsize=11)
    grid(e3 + 1.9, Y, [GREY] * 4, [""] * 4, "Y = C W^O (3 x 4)\nheads mixed only here")
    ax.set_title("Multi-head attention as split, attend, join (D = 4, H = 2, width 2 per head)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_layernorm(plt, np, path):
    x = np.array([1.0, -1.0, 2.0, 0.0])
    fx = np.array([1.0, 1.0, 0.0, 2.0])
    r = x + fx
    c = r - r.mean()
    n = c / np.sqrt((c * c).mean() + 1e-5)
    panels = [(x, "x", GREY), (fx, "f(x)", SKY), (r, "r = x + f(x)", BLUE), (c, "centred c = r - 1.5", GREEN),
              (n, "normalised n = c / sqrt(0.75 + eps)", PURPLE)]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.4), sharey=True)
    for ax, (vals, title, col) in zip(axes, panels):
        bars = ax.bar(range(4), vals, color=col, edgecolor=BLACK)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.08 if v >= 0 else -0.28), f"{v:.3g}" if abs(v) < 1.7 or v == 2
                    else f"{v:.3f}", ha="center", fontsize=10)
        ax.axhline(0, color=BLACK, lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xlabel("feature index", fontsize=10)
        ax.set_title(title, fontsize=10.5)
    axes[2].axhline(1.5, color=BLACK, ls="--", lw=1.2)
    axes[2].text(1.0, 1.6, "mean 1.5", fontsize=9, ha="center")
    for yv in (1, -1):
        axes[4].axhline(yv, color=BLACK, ls="--", lw=1.0)
    axes[0].set_ylabel("value", fontsize=11)
    axes[0].set_ylim(-2.2, 2.6)
    fig.suptitle("Residual then LayerNorm on one width-4 row: subtract the mean, divide by sqrt(variance + epsilon)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_lr_schedule(plt, np, path):
    def lrate(s, d=512, w=4000):
        return d ** -0.5 * min(s ** -0.5, s * w ** -1.5)

    steps = np.arange(1, 40001)
    lr = np.array([lrate(int(s)) for s in steps])
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(steps, lr * 1e4, color=BLUE, lw=2.2, label="equation (3), d_model = 512, warmup = 4000")
    ax.axvline(4000, color=GREY, ls="--", lw=1.3)
    ax.text(4300, 7.7, "end of warm-up (step 4000)", fontsize=10, color=BLACK)
    for s, dx, dy in ((1, 1500, 1.6), (4000, 2500, -0.9), (16000, 1500, 0.8)):
        ax.plot([s], [lrate(s) * 1e4], "o", color=ORANGE, ms=9, mec=BLACK)
        ax.annotate(f"step {s}: {lrate(s):.4e}", (s, lrate(s) * 1e4), xytext=(s + dx, lrate(s) * 1e4 + dy),
                    fontsize=10, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlabel("training step (update number)", fontsize=11)
    ax.set_ylabel("learning rate  (x 1e-4)", fontsize=11)
    ax.set_title("The paper's schedule: linear warm-up, then decay like 1/sqrt(step);\nstep 16000 sits at half the peak", fontsize=12)
    ax.set_ylim(0, 8.5)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_table1_cost(plt, np, path):
    d = 512
    n = np.logspace(0, 4, 200)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.loglog(n, n * n * d, color=ORANGE, lw=2.2, label="self-attention: n^2 d")
    ax.loglog(n, n * d * d, color=BLUE, lw=2.2, ls="--", label="recurrent: n d^2")
    ax.axvline(d, color=GREY, ls=":", lw=1.5)
    ax.text(d * 1.1, 1e4, "n = d = 512:\nterms equal", fontsize=10)
    for val, col, mk, txt in ((50 * 50 * d, ORANGE, "o", "1,280,000"), (50 * d * d, BLUE, "s", "13,107,200")):
        ax.plot([50], [val], marker=mk, color=col, ms=9, mec=BLACK)
        ax.annotate(f"n = 50: {txt}", (50, val), xytext=(8, val * (3 if mk == "s" else 0.12)), fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlabel("sequence length n (log scale)", fontsize=11)
    ax.set_ylabel("representative term (constants suppressed; log scale)", fontsize=11)
    ax.set_title("Table 1 growth terms, d = 512: n^2 d and n d^2 (not full layer counts)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "DOC03_positional_encoding.png": fig_positional_encoding,
    "DOC03_softmax.png": fig_softmax,
    "DOC03_attention_by_hand.png": fig_attention_by_hand,
    "DOC03_scaling.png": fig_scaling,
    "DOC03_causal_mask.png": fig_causal_mask,
    "DOC03_multihead.png": fig_multihead,
    "DOC03_layernorm.png": fig_layernorm,
    "DOC03_lr_schedule.png": fig_lr_schedule,
    "DOC03_table1_cost.png": fig_table1_cost,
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
