"""
05_make_figures.py -- Regenerate the figures used in tutorial/.

Run:
    python code/05_make_figures.py      # writes tutorial/figures/*.png
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from transformer import noam_lr  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "tutorial" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})


def positional_encoding():
    d, L = 128, 100
    pos = np.arange(L)[:, None]
    i2 = np.arange(0, d, 2)[None, :]
    ang = pos / 10000 ** (i2 / d)
    pe = np.zeros((L, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    im = ax[0].imshow(pe, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    ax[0].set(xlabel="embedding dimension", ylabel="position in sequence",
              title="Sinusoidal positional encoding (d_model=128)")
    fig.colorbar(im, ax=ax[0])
    for dim in [4, 16, 32, 50]:
        ax[1].plot(pe[:, dim], label=f"dim {dim}")
    ax[1].set(xlabel="position", title="Each dimension is a sine of a different wavelength")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "positional_encoding.png")
    plt.close(fig)


def lr_schedule():
    steps = np.arange(1, 100001)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for d, w in [(512, 4000), (512, 8000), (256, 4000)]:
        ax.plot(steps, [noam_lr(s, d, w) for s in steps], label=f"d_model={d}, warmup={w}")
    ax.set(xlabel="training step", ylabel="learning rate",
           title="Eq. (3): linear warmup, then 1/sqrt(step) decay")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "lr_schedule.png")
    plt.close(fig)


def softmax_saturation():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=10)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for a, d_k in zip(ax, [1, 64, 512]):
        z = logits * math.sqrt(d_k)  # unscaled dot products have std sqrt(d_k)
        p = np.exp(z - z.max())
        p /= p.sum()
        a.bar(range(10), p, color="tab:red" if p.max() > 0.9 else "tab:blue")
        a.set(title=f"unscaled, d_k={d_k}: max p={p.max():.2f}", xlabel="key")
    ax[0].set_ylabel("attention weight")
    fig.suptitle("Without 1/sqrt(d_k), large d_k makes softmax one-hot (tiny gradients)")
    fig.tight_layout()
    fig.savefig(OUT / "softmax_saturation.png")
    plt.close(fig)


def attention_toy():
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    s = Q @ K.T / np.sqrt(2)
    w = np.exp(s) / np.exp(s).sum(1, keepdims=True)
    words = ["the", "cat", "sat"]
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    ax.imshow(w, cmap="Blues", vmin=0, vmax=0.6)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{w[i, j]:.2f}", ha="center", va="center")
    ax.set_xticks(range(3), words)
    ax.set_yticks(range(3), words)
    ax.set(xlabel="key (attended to)", ylabel="query (attending)",
           title="Toy attention weights")
    fig.tight_layout()
    fig.savefig(OUT / "attention_toy.png")
    plt.close(fig)


if __name__ == "__main__":
    positional_encoding()
    lr_schedule()
    softmax_saturation()
    attention_toy()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
