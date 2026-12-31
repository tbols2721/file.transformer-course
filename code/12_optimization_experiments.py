"""
12_optimization_experiments.py -- Every experiment and figure of Chapter 18
(Optimization deep dive). Prints every number quoted in the chapter.

Run (about 2 minutes on 4 CPU threads):
    OMP_NUM_THREADS=4 python code/12_optimization_experiments.py

Sections (each a function, run in order by main()):
    A. toy_surface           SGD / momentum / Adam on an ill-conditioned quadratic
    B. gradient_noise        minibatch gradient variance ~ 1/B on the reverse-task model
    C. optimizers_numpy      SGD, momentum, Adagrad, RMSProp, Adam, AdamW in NumPy;
                             Adam checked against torch.optim.Adam; EMA windows; L2 vs decay
    D. schedule_experiments  post-LN: no warmup / warmup / warmup+cosine / no warmup+clip;
                             pre-LN: no warmup. Loss curves, gradient-norm histogram.
    E. layer_grad_norms      per-layer gradient norm at init, post-LN vs pre-LN (Xiong et al. 2020)
    F. weight_decay          exponential shrink, parameter groups
    G. init_experiments      activation variance through deep stacks, GPT-2 residual scaling
    H. mixed_precision       fp32 / bf16 / fp16 bit layouts, representable numbers, matmul error

Figures are written to tutorial/figures/opt_*.png.
"""

import importlib.util
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transformer import Transformer, TransformerConfig, label_smoothed_loss, greedy_decode  # noqa: E402

OUT = HERE.parent / "tutorial" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
# Categorical palette, fixed order (blue, orange, aqua, yellow, magenta).
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]


def load_reverse_task():
    """Import code/02_train_reverse_task.py (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("rev", HERE / "02_train_reverse_task.py")
    rev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rev)
    return rev


def banner(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ===========================================================================
# A. Toy loss surface: f(x, y) = 0.5 * (x^2 + KAPPA * y^2)
# ===========================================================================
KAPPA = 100.0  # condition number: the y-direction is 100x steeper than x


def toy_loss(p):
    return 0.5 * (p[0] ** 2 + KAPPA * p[1] ** 2)


def toy_grad(p):
    return np.array([p[0], KAPPA * p[1]])


def toy_surface(steps=100):
    banner("A. Toy loss surface: SGD vs momentum vs Adam on 0.5*(x^2 + 100 y^2)")
    start = np.array([-9.0, 1.0])
    lr = 0.019  # SGD stability needs lr*KAPPA < 2  ->  lr < 0.02

    paths = {}
    # SGD
    p, path = start.copy(), [start.copy()]
    for _ in range(steps):
        p = p - lr * toy_grad(p)
        path.append(p.copy())
    paths["SGD (lr=0.019)"] = np.array(path)
    # Momentum (heavy ball), same learning rate
    p, v, path = start.copy(), np.zeros(2), [start.copy()]
    for _ in range(steps):
        v = 0.9 * v + toy_grad(p)
        p = p - lr * v
        path.append(p.copy())
    paths["momentum (lr=0.019, beta=0.9)"] = np.array(path)
    # Adam
    p, m, v, path = start.copy(), np.zeros(2), np.zeros(2), [start.copy()]
    b1, b2, eps, lr_adam = 0.9, 0.999, 1e-8, 0.3
    adam_steps = []
    for t in range(1, steps + 1):
        g = toy_grad(p)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = lr_adam * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        adam_steps.append(np.abs(step).max())
        p = p - step
        path.append(p.copy())
    paths["Adam (lr=0.3)"] = np.array(path)

    for name, path in paths.items():
        losses = [toy_loss(q) for q in path]
        print(f"  {name:32s} loss step 0 = {losses[0]:.3f}, step 10 = {losses[10]:.4f}, "
              f"step 30 = {losses[30]:.5f}, step {steps} = {losses[-1]:.2e}; "
              f"|y| at step 10 = {abs(path[10, 1]):.4f}, x at step 10 = {path[10, 0]:.3f}")
    # the per-step contraction factors quoted in the chapter
    print(f"  SGD contraction per step: x-direction 1-lr = {1 - lr:.3f}, "
          f"y-direction 1-lr*kappa = {1 - lr * KAPPA:.2f} (negative => oscillates)")
    print(f"  heavy-ball amplitude factor per step when roots are complex: sqrt(beta) = {math.sqrt(0.9):.3f}")
    print(f"  momentum's effective step along a consistent direction: lr/(1-beta) = {lr / (1 - 0.9):.3f}; "
          f"plain SGD at that lr would multiply y by 1-lr*kappa/(1-beta) = {1 - lr * KAPPA / (1 - 0.9):.1f} per step (diverges)")
    print(f"  heavy-ball stability limit lr*kappa < 2(1+beta) = {2 * (1 + 0.9):.1f}; here lr*kappa = {lr * KAPPA:.1f}")
    print(f"  Adam's largest per-coordinate step: {adam_steps[9]:.3f} at step 10, {adam_steps[-1]:.4f} at step {steps} "
          f"(fixed lr; the step shrinks because v-hat, with beta2=0.999, still remembers the large early gradients)")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    xs, ys = np.linspace(-10, 3, 200), np.linspace(-1.6, 1.6, 200)
    X, Y = np.meshgrid(xs, ys)
    ax[0].contour(X, Y, 0.5 * (X ** 2 + KAPPA * Y ** 2), levels=np.logspace(-1, 2.2, 12),
                  colors="#b8b8b8", linewidths=0.7)
    for (name, path), c in zip(paths.items(), C):
        ax[0].plot(path[:, 0], path[:, 1], "-o", color=c, lw=1.5, ms=2.5, label=name)
    ax[0].plot(0, 0, "k*", ms=9)
    ax[0].set(xlabel="x (shallow direction)", ylabel="y (steep direction)",
              title=f"Trajectories on 0.5(x² + 100y²), {steps} steps")
    ax[0].legend(fontsize=7, loc="lower right")
    for (name, path), c in zip(paths.items(), C):
        ax[1].semilogy([toy_loss(q) for q in path], color=c, lw=1.8, label=name)
    ax[1].set(xlabel="step", ylabel="loss (log scale)", title="Loss per step")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "opt_toy_surface.png")
    plt.close(fig)


# ===========================================================================
# B. Gradient noise: Var[minibatch gradient] ~ 1/B
# ===========================================================================
def flat_grad(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])


def gradient_noise(rev, repeats=16):
    banner("B. Minibatch gradient noise: total variance vs batch size B")
    torch.manual_seed(0)
    cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64,
                            n_layers=2, n_heads=4, d_ff=256, dropout=0.0, max_len=64)
    model = Transformer(cfg)
    model.eval()  # no dropout: the only randomness is which examples are in the batch
    results = {}
    for B in [8, 32, 128, 512]:
        grads = []
        for _ in range(repeats):
            src, tgt_in, tgt_out = rev.make_batch(B)
            model.zero_grad()
            label_smoothed_loss(model(src, tgt_in), tgt_out, 0.1, rev.PAD).backward()
            grads.append(flat_grad(model).clone())
        G = torch.stack(grads)                                 # (repeats, n_params)
        total_var = G.var(dim=0).sum().item()                  # sum of per-coordinate variances
        mean_norm = G.mean(dim=0).norm().item()
        results[B] = (total_var, mean_norm)
    base = results[8][0] * 8
    print(f"  {'B':>5s} {'total grad variance':>20s} {'variance * B':>14s} {'|mean grad|':>12s}")
    for B, (tv, mn) in results.items():
        print(f"  {B:5d} {tv:20.5f} {tv * B:14.4f} {mn:12.4f}   (variance*B / baseline = {tv * B / base:.2f})")
    print("  If variance ~ 1/B then 'variance * B' is constant across rows.")
    return results


# ===========================================================================
# C. The optimizers, written out in NumPy
# ===========================================================================
def sgd_step(w, g, lr):
    return w - lr * g


def momentum_step(w, g, state, lr, beta=0.9):
    """Heavy ball: v <- beta v + g ; w <- w - lr v"""
    v = state.get("v", np.zeros_like(w))
    v = beta * v + g
    state["v"] = v
    return w - lr * v


def adagrad_step(w, g, state, lr, eps=1e-8):
    """Accumulate squared gradients forever; scale each coordinate by 1/sqrt(sum)."""
    s = state.get("s", np.zeros_like(w)) + g * g
    state["s"] = s
    return w - lr * g / (np.sqrt(s) + eps)


def rmsprop_step(w, g, state, lr, beta2=0.99, eps=1e-8):
    """Leaky (exponential moving) average of squared gradients instead of a sum."""
    v = state.get("v", np.zeros_like(w))
    v = beta2 * v + (1 - beta2) * g * g
    state["v"] = v
    return w - lr * g / (np.sqrt(v) + eps)


def adam_step(w, g, state, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
              decoupled=False):
    """Adam (Kingma & Ba 2015). weight_decay with decoupled=False is L2 (added to g);
    with decoupled=True it is AdamW (Loshchilov & Hutter 2019, Algorithm 2 line 12).
    This matches torch.optim.Adam / AdamW step for step (eps outside the sqrt)."""
    if weight_decay and not decoupled:
        g = g + weight_decay * w
    t = state.get("t", 0) + 1
    m = state.get("m", np.zeros_like(w))
    v = state.get("v", np.zeros_like(w))
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    state.update(t=t, m=m, v=v)
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    if weight_decay and decoupled:
        w = w * (1 - lr * weight_decay)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)


def optimizers_numpy():
    banner("C. Optimizer derivations: numeric checks")
    # --- C1: our NumPy Adam vs torch.optim.Adam on a random quadratic ---------
    rng = np.random.default_rng(0)
    n = 5
    A = rng.standard_normal((n, n))
    A = A @ A.T + n * np.eye(n)                      # symmetric positive definite
    b = rng.standard_normal(n)
    w0 = rng.standard_normal(n)
    grad = lambda w: A @ w - b                       # noqa: E731  (loss = 0.5 w'Aw - b'w)

    w_np, state = w0.copy(), {}
    w_t = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w_t], lr=0.1, betas=(0.9, 0.98), eps=1e-9)
    A_t, b_t = torch.tensor(A), torch.tensor(b)
    max_diff = 0.0
    for _ in range(20):
        w_np = adam_step(w_np, grad(w_np), state, lr=0.1, beta1=0.9, beta2=0.98, eps=1e-9)
        opt.zero_grad()
        (0.5 * w_t @ A_t @ w_t - b_t @ w_t).backward()
        opt.step()
        max_diff = max(max_diff, np.abs(w_np - w_t.detach().numpy()).max())
    print(f"  C1  NumPy Adam vs torch.optim.Adam, 20 steps: max |difference| = {max_diff:.2e}")

    # --- C2: momentum is an exponential moving average of gradients ----------
    gs = rng.standard_normal(30)
    v, beta = 0.0, 0.9
    for g in gs:
        v = beta * v + g
    ema = sum(beta ** (len(gs) - 1 - k) * gs[k] for k in range(len(gs)))
    print(f"  C2  momentum buffer after 30 steps = {v:.6f}; "
          f"sum_k beta^(t-k) g_k = {ema:.6f}  (identical)")
    print(f"      steady-state gain for a constant gradient: 1/(1-beta) = {1 / (1 - beta):.1f}x")

    # --- C3: effective averaging window 1/(1-beta) ----------------------------
    print("  C3  EMA with weight (1-beta) on the newest gradient: effective window and "
          "weight left on gradients older than the window")
    for beta in [0.9, 0.98, 0.999]:
        win = 1 / (1 - beta)
        print(f"      beta={beta:<6} window 1/(1-beta) = {win:7.1f} steps; "
              f"weight on last {int(round(win))} steps = {1 - beta ** round(win):.3f}; "
              f"weight (1-beta) on the newest gradient = {1 - beta:.3f}")

    # --- C4: bias correction with a constant gradient --------------------------
    print("  C4  Bias correction: constant gradient g=1, beta2=0.98")
    v = 0.0
    for t in range(1, 6):
        v = 0.98 * v + 0.02 * 1.0
        print(f"      t={t}: v_t = {v:.4f}  (1-0.98^t = {1 - 0.98 ** t:.4f})  "
              f"v_t/(1-0.98^t) = {v / (1 - 0.98 ** t):.4f}")

    # --- C5: L2 regularization vs decoupled weight decay under Adam ----------
    print("  C5  L2 vs decoupled decay under Adam: two coordinates, same weight 1.0, "
          "gradients of very different size (100 vs 0.01), lr=1e-3, lambda=0.1, one step")
    w = np.array([1.0, 1.0])
    g = np.array([100.0, 0.01])
    w_l2 = adam_step(w.copy(), g, {}, lr=1e-3, weight_decay=0.1, decoupled=False)
    w_dw = adam_step(w.copy(), g, {}, lr=1e-3, weight_decay=0.1, decoupled=True)
    w_none = adam_step(w.copy(), g, {}, lr=1e-3)
    print(f"      no decay       : w -> {w_none}")
    print(f"      L2 inside Adam : w -> {w_l2}   (shrink = {w_none - w_l2})")
    print(f"      AdamW decoupled: w -> {w_dw}   (shrink = {w_none - w_dw})")
    print("      L2's shrink is divided by sqrt(v): tiny for the large-gradient coordinate. "
          "AdamW shrinks both by exactly lr*lambda*w = 1e-4.")
    return max_diff


# ===========================================================================
# D. Schedules on the reversal Transformer (post-LN vs pre-LN)
# ===========================================================================
def lr_schedule(step, peak, warmup, total, cosine):
    """step counts from 0. Linear warmup to `peak`, then constant or cosine to 10%."""
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    if cosine:
        progress = (step - warmup) / max(1, total - warmup)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
    return peak


def train_run(rev, name, pre_norm, peak, warmup, cosine, clip=None, steps=600,
              n_layers=3, batch=64, seed=0):
    torch.manual_seed(seed)
    cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64,
                            n_layers=n_layers, n_heads=4, d_ff=256, dropout=0.1,
                            max_len=64, pre_norm=pre_norm)
    model = Transformer(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=peak, betas=(0.9, 0.98), eps=1e-9)
    losses, gnorms, lrs = [], [], []
    t0 = time.time()
    for step in range(steps):
        lr = lr_schedule(step, peak, warmup, steps, cosine)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        src, tgt_in, tgt_out = rev.make_batch(batch)
        loss = label_smoothed_loss(model(src, tgt_in), tgt_out, eps=0.1, pad_idx=rev.PAD)
        opt.zero_grad()
        loss.backward()
        # clip_grad_norm_ returns the total norm BEFORE clipping
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                    clip if clip else float("inf"))
        opt.step()
        losses.append(loss.item())
        gnorms.append(total_norm.item())
        lrs.append(lr)
    # exact-match accuracy on 256 fresh examples with greedy decoding
    torch.manual_seed(1234)
    src, _, tgt_out = rev.make_batch(256)
    pred = greedy_decode(model, src, rev.MAX_LEN + 2, rev.BOS, rev.EOS)[:, 1:]
    exact = sum(rev.show(p.tolist()) == rev.show(t.tolist()) for p, t in zip(pred, tgt_out)) / 256
    final = float(np.mean(losses[-50:]))
    print(f"  {name:34s} final loss (mean of last 50) = {final:.3f}  min = {min(losses):.3f}  "
          f"max = {max(losses):.3f}  max |g| = {max(gnorms):6.1f} (at step {int(np.argmax(gnorms)) + 1})  "
          f"exact-match = {exact:6.1%}  ({time.time() - t0:.0f}s)")
    return dict(name=name, losses=np.array(losses), gnorms=np.array(gnorms),
                lrs=np.array(lrs), exact=exact, final=final)


def smoothed_targets(tgt, V, eps=0.1):
    """(N,) token ids -> (N, V) label-smoothed target rows (true token 1-eps, rest share eps)."""
    q = torch.full((tgt.numel(), V), eps / (V - 1), dtype=torch.double)
    q[torch.arange(tgt.numel()), tgt] = 1 - eps
    return q


def loss_floors(rev, n=4096):
    """Two reference losses for a model that ignores the source digits.
    The label-smoothed cross-entropy E_y[CE(q_y, p)] over a group of positions is
    minimised by p = mean of the smoothed targets q_y, and the minimum is the
    entropy of that mean. So:
      unigram floor  : one p for all positions (predict token frequencies)
      structure floor: one p for digit positions, another for the EOS position
                       (the decoder can tell where EOS goes from the padding
                       pattern, without reading any digit)."""
    torch.manual_seed(99)
    _, _, tgt_out = rev.make_batch(n)
    keep = tgt_out != rev.PAD
    t = tgt_out[keep]
    V = rev.VOCAB
    q = smoothed_targets(t, V)
    entropy = lambda p: -(p * p.clamp_min(1e-12).log()).sum().item()  # noqa: E731
    unigram = entropy(q.mean(0))
    is_eos = t == rev.EOS
    structure = ((~is_eos).double().mean() * entropy(q[~is_eos].mean(0))
                 + is_eos.double().mean() * entropy(q[is_eos].mean(0))).item()
    return unigram, structure


def schedule_experiments(rev):
    banner("D. Warmup / decay / clipping experiments (reversal task, d_model=64, 3 layers)")
    peak, warmup, steps = 1e-2, 200, 600
    unigram, floor = loss_floors(rev)
    print(f"  Reference floors (label-smoothed): predict unigram token frequencies = {unigram:.3f}; "
          f"predict EOS at the right place but a uniform digit = {floor:.3f} "
          f"(a model at or above these has not read the source digits)")
    V = rev.VOCAB
    ls_floor = -(0.9 * math.log(0.9) + 0.1 * math.log(0.1 / (V - 1)))
    print(f"  Label-smoothing floor (eps=0.1, V={V}): even a perfect model cannot go below {ls_floor:.3f}")
    print(f"  Eq. (3) peak for d_model=64, warmup={warmup}: (64*{warmup})^-0.5 = {(64 * warmup) ** -0.5:.2e}")
    print(f"  All runs: Adam(beta2=0.98, eps=1e-9), batch 64, {steps} steps, peak lr {peak}, "
          f"warmup {warmup} steps where used, dropout 0.1, seed 0")
    runs = [
        train_run(rev, "post-LN, no warmup", False, peak, 0, False),
        train_run(rev, "post-LN, warmup", False, peak, warmup, False),
        train_run(rev, "post-LN, warmup + cosine", False, peak, warmup, True),
        train_run(rev, "post-LN, no warmup, clip 1.0", False, peak, 0, False, clip=1.0),
        train_run(rev, "pre-LN, no warmup", True, peak, 0, False),
    ]
    # Loss curves
    smooth = lambda x, k=10: np.convolve(x, np.ones(k) / k, mode="valid")  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for r, c in zip(runs[:3], C):
        ax[0].plot(r["lrs"], color=c, lw=1.8, label=r["name"])
    ax[0].set(xlabel="step", ylabel="learning rate", title="Schedules")
    ax[0].legend(fontsize=7)
    for r, c in zip(runs[:4], C):
        ax[1].plot(smooth(r["losses"]), color=c, lw=1.6, label=r["name"])
    ax[1].axhline(floor, color="#777", ls="--", lw=1, label="digit-blind floor")
    ax[1].set(xlabel="step", ylabel="training loss (10-step mean)", title="Post-LN")
    ax[1].legend(fontsize=7)
    ax[2].plot(smooth(runs[0]["losses"]), color=C[0], lw=1.6, label=runs[0]["name"])
    ax[2].plot(smooth(runs[4]["losses"]), color=C[4], lw=1.6, label=runs[4]["name"])
    ax[2].axhline(floor, color="#777", ls="--", lw=1, label="digit-blind floor")
    ax[2].set(xlabel="step", ylabel="training loss (10-step mean)",
              title="Same aggressive LR, no warmup")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "opt_warmup_experiment.png")
    plt.close(fig)

    # Gradient norms: time series + histogram (run: warmup + cosine, no clipping)
    g = runs[2]["gnorms"]
    g0 = runs[0]["gnorms"]
    print(f"  Gradient norms, 'post-LN, warmup + cosine' run: median = {np.median(g):.3f}, "
          f"mean = {g.mean():.3f}, max = {g.max():.3f}, "
          f"steps with |g| > 1.0: {(g > 1).sum()} of {len(g)}, "
          f"steps with |g| > 2 x median: {(g > 2 * np.median(g)).sum()}, "
          f"first 5 steps = {np.round(g[:5], 2).tolist()}")
    print(f"  Gradient norms, 'post-LN, no warmup' run: median = {np.median(g0):.3f}, "
          f"max = {g0.max():.3f}, first 5 steps = {np.round(g0[:5], 2).tolist()}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(g0, color=C[0], lw=1, label="post-LN, no warmup")
    ax[0].plot(g, color=C[2], lw=1, label="post-LN, warmup + cosine")
    ax[0].axhline(1.0, color="#777", ls="--", lw=1, label="clip threshold 1.0")
    ax[0].set(xlabel="step", ylabel="global gradient norm (before clipping)",
              title="Gradient norm over training")
    ax[0].legend(fontsize=7)
    bins = np.logspace(np.log10(min(g.min(), g0.min()) * 0.9), np.log10(max(g.max(), g0.max()) * 1.1), 40)
    ax[1].hist(g0, bins=bins, color=C[0], alpha=0.75, label="post-LN, no warmup")
    ax[1].hist(g, bins=bins, color=C[2], alpha=0.75, label="post-LN, warmup + cosine")
    ax[1].axvline(1.0, color="#777", ls="--", lw=1, label="clip threshold 1.0")
    ax[1].set(xscale="log", xlabel="gradient norm (log scale)", ylabel="number of steps",
              title="Histogram of gradient norms")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "opt_grad_norms.png")
    plt.close(fig)
    return runs


# ===========================================================================
# E. Per-layer gradient norm at initialization (post-LN vs pre-LN)
# ===========================================================================
def layer_grad_norms(rev, n_layers=6, n_batches=8):
    banner("E. Gradient norm per layer at initialization (Xiong et al. 2020, Fig. 3)")
    out = {}
    for pre_norm in [False, True]:
        torch.manual_seed(0)
        cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64,
                                n_layers=n_layers, n_heads=4, d_ff=256, dropout=0.0,
                                max_len=64, pre_norm=pre_norm)
        model = Transformer(cfg)
        model.eval()
        torch.manual_seed(1)
        # expected gradient over batches, then its norm (as in Xiong et al.)
        acc = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        for _ in range(n_batches):
            src, tgt_in, tgt_out = rev.make_batch(64)
            model.zero_grad()
            label_smoothed_loss(model(src, tgt_in), tgt_out, 0.1, rev.PAD).backward()
            for n, p in model.named_parameters():
                acc[n] += p.grad / n_batches
        enc = [acc[f"encoder.layers.{l}.ffn.w_2.weight"].norm().item() for l in range(n_layers)]
        dec = [acc[f"decoder.layers.{l}.ffn.w_2.weight"].norm().item() for l in range(n_layers)]
        enc_all = [math.sqrt(sum(acc[n].norm().item() ** 2 for n in acc
                                 if n.startswith(f"encoder.layers.{l}."))) for l in range(n_layers)]
        dec_all = [math.sqrt(sum(acc[n].norm().item() ** 2 for n in acc
                                 if n.startswith(f"decoder.layers.{l}."))) for l in range(n_layers)]
        tag = "pre-LN " if pre_norm else "post-LN"
        print(f"  {tag} decoder FFN W2 grad norm by layer: {np.round(dec, 4).tolist()}  "
              f"(last/first = {dec[-1] / dec[0]:.1f})")
        print(f"  {tag} encoder FFN W2 grad norm by layer: {np.round(enc, 4).tolist()}  "
              f"(last/first = {enc[-1] / enc[0]:.1f})")
        print(f"  {tag} decoder whole-layer grad norm:     {np.round(dec_all, 4).tolist()}")
        out[tag.strip()] = dict(enc=enc, dec=dec, enc_all=enc_all, dec_all=dec_all)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    layers = np.arange(1, n_layers + 1)
    for (tag, d), c in zip(out.items(), [C[1], C[0]]):
        ax[0].plot(layers, d["enc"], "-o", color=c, lw=1.8, ms=4, label=tag)
        ax[1].plot(layers, d["dec"], "-o", color=c, lw=1.8, ms=4, label=tag)
    ax[0].set(xlabel="encoder layer index", ylabel="‖E[grad]‖ of FFN W2",
              title="Encoder, at initialization")
    ax[1].set(xlabel="decoder layer index", ylabel="‖E[grad]‖ of FFN W2",
              title="Decoder, at initialization")
    for a in ax:
        a.set_ylim(bottom=0)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "opt_layer_grad_norms.png")
    plt.close(fig)
    return out


# ===========================================================================
# F. Weight decay
# ===========================================================================
def build_param_groups(model, weight_decay=0.1):
    """Decay only matrices (dim >= 2). Not decayed: dim < 2 (biases, LayerNorm gains/biases) and names
    containing "norm" or "lut" (the embedding table of code/transformer.py). Other embeddings are decayed."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "lut" in name or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def weight_decay(rev):
    banner("F. Weight decay")
    lr, lam = 3e-4, 0.1
    per_step = 1 - lr * lam
    print(f"  AdamW shrink per step at lr={lr}, lambda={lam}: factor {per_step:.6f}")
    for T in [1000, 10000, 100000]:
        print(f"    after {T:6d} steps a weight with zero gradient keeps {per_step ** T:.4f} of its value "
              f"(exp(-lr*lambda*T) = {math.exp(-lr * lam * T):.4f})")
    print(f"    time constant 1/(lr*lambda) = {1 / (lr * lam):.0f} steps")
    # L2 vs weight decay are the same for SGD
    w, g = 2.0, 0.5
    sgd_l2 = w - lr * (g + lam * w)
    sgd_wd = (1 - lr * lam) * w - lr * g
    print(f"  SGD: L2 gradient (g + lambda w) gives w={sgd_l2:.8f}; decoupled decay gives "
          f"w={sgd_wd:.8f}  (identical)")
    cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64,
                            n_layers=2, n_heads=4, d_ff=256, dropout=0.1, max_len=64)
    model = Transformer(cfg)
    groups = build_param_groups(model, 0.1)
    n_dec = sum(p.numel() for p in groups[0]["params"])
    n_no = sum(p.numel() for p in groups[1]["params"])
    print(f"  Parameter groups for the reversal model: decayed = {n_dec:,} params "
          f"({len(groups[0]['params'])} tensors), not decayed = {n_no:,} params "
          f"({len(groups[1]['params'])} tensors)")
    torch.optim.AdamW(groups, lr=lr)  # just to show it constructs


# ===========================================================================
# G. Initialization
# ===========================================================================
def init_experiments():
    banner("G. Initialization: variance through depth")
    torch.manual_seed(0)
    width, depth, n = 512, 30, 2048
    x0 = torch.randn(n, width)
    schemes = {
        "N(0, 0.01²)": lambda: torch.randn(width, width) * 0.01,
        "Xavier (gain 1)": lambda: nn.init.xavier_uniform_(torch.empty(width, width)),
        "Kaiming / He (gain √2)": lambda: nn.init.kaiming_normal_(torch.empty(width, width), nonlinearity="relu"),
        "N(0, 0.1²)": lambda: torch.randn(width, width) * 0.1,
    }
    stds = {}
    for name, make in schemes.items():
        x = x0.clone()
        s = [x.std().item()]
        for _ in range(depth):
            x = torch.relu(x @ make().T)
            s.append(x.std().item())
        stds[name] = s
        print(f"  ReLU MLP, width {width}: {name:24s} activation std at layer 1/5/10/30 = "
              f"{s[1]:.3g} / {s[5]:.3g} / {s[10]:.3g} / {s[30]:.3g}")
    # Linear-layer variance identity: Var(out) = fan_in * Var(w) * Var(x)
    W = torch.randn(width, width) * 0.05
    out = x0 @ W.T
    print(f"  Linear layer check: fan_in*Var(w)*Var(x) = {width * 0.05 ** 2 * x0.var().item():.4f}, "
          f"measured Var(out) = {out.var().item():.4f}")
    # Embedding init N(0, d^-0.5) then * sqrt(d)
    d = 512
    emb = torch.randn(10000, d) * d ** -0.5
    print(f"  Embedding init N(0, d^-0.5), d={d}: std = {emb.std().item():.4f}; "
          f"after * sqrt(d): std = {(emb * math.sqrt(d)).std().item():.4f}")
    # Residual stream growth: pre-LN blocks, standard vs GPT-2 scaled init
    L, d, n = 24, 256, 1024
    res = {}
    for scaled in [False, True]:
        torch.manual_seed(0)
        x = torch.randn(n, d)
        ln = nn.LayerNorm(d)
        s = [x.std().item()]
        for _ in range(L):
            for _sub in range(2):  # two residual adds per block (attention, FFN)
                w1 = nn.init.xavier_uniform_(torch.empty(4 * d, d))
                w2 = nn.init.xavier_uniform_(torch.empty(d, 4 * d))
                if scaled:
                    w2 = w2 / math.sqrt(2 * L)
                x = x + torch.relu(ln(x) @ w1.T) @ w2.T
            s.append(x.std().item())
        res["GPT-2 scaled (W2 / √(2L))" if scaled else "standard Xavier"] = s
        print(f"  Residual stream, {L} pre-LN blocks, {'scaled' if scaled else 'standard'} init: "
              f"std at block 0/6/12/24 = {s[0]:.2f} / {s[6]:.2f} / {s[12]:.2f} / {s[24]:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for (name, s), c in zip(stds.items(), C):
        ax[0].semilogy(s, color=c, lw=1.8, label=name)
    ax[0].set(xlabel="layer", ylabel="activation std (log scale)",
              title=f"ReLU MLP, width {width}: forward activations")
    ax[0].legend(fontsize=7)
    for (name, s), c in zip(res.items(), [C[1], C[0]]):
        ax[1].plot(s, color=c, lw=1.8, label=name)
    ax[1].set(xlabel="residual block", ylabel="residual-stream std",
              title=f"{L} pre-LN blocks: residual stream scale")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "opt_init_variance.png")
    plt.close(fig)


# ===========================================================================
# H. Mixed precision
# ===========================================================================
def mixed_precision():
    banner("H. Mixed precision: fp32 vs bf16 vs fp16 (all on CPU)")
    for dt in [torch.float32, torch.bfloat16, torch.float16]:
        fi = torch.finfo(dt)
        print(f"  {str(dt):16s} bits={fi.bits:2d} max={fi.max:.3e} smallest normal={fi.tiny:.3e} "
              f"eps (spacing at 1.0)={fi.eps:.3e}")
    for val in [1 + 1e-4, 1 + 1e-3, 1 + 1e-2]:
        row = []
        for dt in [torch.float32, torch.bfloat16, torch.float16]:
            x = torch.tensor(val, dtype=dt).item()
            row.append(f"{str(dt).split('.')[1]}: {x:.10f} ({'exact' if x == val else 'rounded'})")
        print(f"  {val:<8.4f} -> " + " | ".join(row))
    print(f"  70000 in fp16 = {torch.tensor(70000.0, dtype=torch.float16).item()}, "
          f"in bf16 = {torch.tensor(70000.0, dtype=torch.bfloat16).item()}")
    print(f"  1e-8 in fp16 = {torch.tensor(1e-8, dtype=torch.float16).item()}, "
          f"in bf16 = {torch.tensor(1e-8, dtype=torch.bfloat16).item():.3e}")
    # master weights: tiny updates vanish in low precision
    w16 = torch.tensor(1.0, dtype=torch.bfloat16)
    w32 = torch.tensor(1.0)
    for _ in range(100):
        w16 = w16 - torch.tensor(1e-3, dtype=torch.bfloat16)
        w32 = w32 - 1e-3
    print(f"  weight 1.0 minus 1e-3, 100 times: bf16 -> {w16.item():.4f}, fp32 -> {w32.item():.4f}")
    # matmul error
    torch.manual_seed(0)
    a, b = torch.randn(256, 256), torch.randn(256, 256)
    ref = a @ b
    for dt in [torch.bfloat16, torch.float16]:
        low = (a.to(dt) @ b.to(dt)).float()
        rel = ((low - ref).norm() / ref.norm()).item()
        print(f"  256x256 matmul in {str(dt).split('.')[1]}: relative error vs fp32 = {rel:.2e}")
    # autocast
    lin = nn.Linear(64, 64)
    x = torch.randn(8, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = lin(x)
        loss = y.float().pow(2).mean()
    loss.backward()
    print(f"  torch.autocast(cpu, bf16): output dtype = {y.dtype}, weight dtype = {lin.weight.dtype}, "
          f"weight.grad dtype = {lin.weight.grad.dtype}")


# ===========================================================================
def main():
    t_start = time.time()
    rev = load_reverse_task()
    toy_surface()
    gradient_noise(rev)
    optimizers_numpy()
    schedule_experiments(rev)
    layer_grad_norms(rev)
    weight_decay(rev)
    init_experiments()
    mixed_precision()
    print(f"\nTotal time: {time.time() - t_start:.0f}s. Figures written to {OUT}")


if __name__ == "__main__":
    main()
