"""
14_paper_checks.py -- Re-derive the numbers that Chapter 21 (the annotated
paper) comments on, so that every figure in that chapter is observed, not typed.

Each block prints the paper's number next to what we compute, and the paper
section it comes from. Run:

    OMP_NUM_THREADS=4 .venv/bin/python code/14_paper_checks.py

No training; runs in a few seconds on CPU.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer import Transformer, TransformerConfig, count_parameters, noam_lr  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)


def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# 1. "65M" (Table 3) vs the exact count of the architecture as described
# ---------------------------------------------------------------------------
banner("1. Parameter counts: Table 3 'params x10^6' vs exact count (paper: 65, 213)")
base = Transformer(TransformerConfig())
big = Transformer(TransformerConfig.big())
n_base, n_big = count_parameters(base), count_parameters(big)
print(f"base (V=37000): {n_base:,}  = {n_base/1e6:.2f}M   paper says 65")
print(f"big  (V=37000): {n_big:,}  = {n_big/1e6:.2f}M   paper says 213")


def params(N=6, d=512, dff=2048, h=8, dk=64, dv=64, V=37000):
    """Closed-form count for the paper's architecture with tied embeddings.
    Linear(in,out) = in*out + out; LayerNorm = 2d.  Matches count_parameters."""
    mha = (d * h * dk + h * dk) * 2 + (d * h * dv + h * dv) + (h * dv * d + d)
    ffn = (d * dff + dff) + (dff * d + d)
    ln = 2 * d
    enc = mha + ffn + 2 * ln
    dec = 2 * mha + ffn + 3 * ln
    return V * d + N * enc + N * dec


assert params() == n_base, (params(), n_base)
assert params(d=1024, dff=4096, h=16) == n_big
print("closed-form formula agrees with count_parameters() for base and big")

print()
print("Table 3 rows that list a parameter count, recomputed with V=37000:")
print(f"{'row':<22}{'paper':>8}{'ours':>10}{'paper-ours':>12}")
rows = [
    ("base", 65, params()),
    ("(B) d_k=16 (d_v=64)", 58, params(dk=16)),   # row (B) changes d_k only
    ("(B) d_k=32 (d_v=64)", 60, params(dk=32)),
    ("(C) N=2", 36, params(N=2)),
    ("(C) N=4", 50, params(N=4)),
    ("(C) N=8", 80, params(N=8)),
    ("(C) d_model=256", 28, params(d=256, dk=32, dv=32)),
    ("(C) d_model=1024", 168, params(d=1024, dk=128, dv=128)),
    ("(C) d_ff=1024", 53, params(dff=1024)),
    ("(C) d_ff=4096", 90, params(dff=4096)),
    ("big", 213, params(d=1024, dff=4096, h=16)),
]
for name, paper, ours in rows:
    print(f"{name:<22}{paper:>8}{ours/1e6:>10.1f}{paper - ours/1e6:>12.1f}")
print("Row (A) keeps h*d_k = 512 in every row, so its count is unchanged (blank in the table):")
for h, dk in [(1, 512), (4, 128), (16, 32), (32, 16)]:
    print(f"   h={h:>2}, d_k={dk:>3}: {params(h=h, dk=dk, dv=dk)/1e6:.2f}M")

# ---------------------------------------------------------------------------
# 2. Footnote 5: FLOPs = time x GPUs x sustained TFLOPS (P100 = 9.5 TFLOPS)
# ---------------------------------------------------------------------------
banner("2. Footnote-5 FLOP estimate (Table 2: base 3.3e18, big 2.3e19)")
P100 = 9.5e12
base_flops = 12 * 3600 * 8 * P100
big_flops = 3.5 * 86400 * 8 * P100
print(f"base: 12 h  x 3600 s x 8 GPUs x 9.5e12 = {base_flops:.2e}")
print(f"big : 3.5 d x 86400 s x 8 GPUs x 9.5e12 = {big_flops:.2e}")
print("Section 5.2 step counts and step times, converted to wall-clock:")
print(f"base: 100,000 steps x 0.4 s = {100_000*0.4:,.0f} s = {100_000*0.4/3600:.1f} h   (paper: 12 hours)")
print(f"big : 300,000 steps x 1.0 s = {300_000*1.0:,.0f} s = {300_000/86400:.2f} days (paper: 3.5 days)")
print("Section 6.1 'less than 1/4 the training cost of the previous state-of-the-art' (EN-FR):")
for name, cost in [("Deep-Att+PosUnk", 1.0e20), ("MoE", 1.2e20), ("GNMT+RL", 1.4e20), ("ConvS2S", 1.5e20)]:
    print(f"   big / {name:<16}: {big_flops/cost:.2f}")
print("Section 6.1 base model 'at a fraction of the training cost' (EN-DE, Table 2):")
for name, cost in [("GNMT+RL", 2.3e19), ("ConvS2S", 9.6e18), ("MoE", 2.0e19), ("ConvS2S Ensemble", 7.7e19)]:
    print(f"   base 3.3e18 / {name:<16}: {3.3e18/cost:.2f}")
print(f"Section 5.1-5.2: target tokens seen by the base model = 100,000 steps x 25,000 = {100_000*25_000:.1e}")

# ---------------------------------------------------------------------------
# 3. Table 2 margins quoted in the abstract and Section 6.1
# ---------------------------------------------------------------------------
banner("3. BLEU margins behind 'by over 2 BLEU' and the 41.0 / 41.8 inconsistency")
print(f"EN-DE: big 28.4 - best previous ensemble (ConvS2S Ensemble) 26.36 = {28.4-26.36:.2f}")
print(f"EN-DE: base 27.3 - best previous ensemble 26.36                  = {27.3-26.36:.2f}")
print(f"EN-FR: 41.8 - best previous single model (MoE) 40.56            = {41.8-40.56:.2f}")
print(f"EN-FR: 41.0 - best previous single model (MoE) 40.56            = {41.0-40.56:.2f}")
print(f"EN-FR: 41.8 - best previous ensemble (ConvS2S Ensemble) 41.29   = {41.8-41.29:.2f}")
print(f"EN-FR: 41.0 - best previous ensemble 41.29                      = {41.0-41.29:.2f}")

# ---------------------------------------------------------------------------
# 4. Footnote 4: Var(q.k) = d_k
# ---------------------------------------------------------------------------
banner("4. Footnote 4: variance of q.k for unit-variance components (expect d_k)")
for dk in (4, 64, 512):
    q = rng.standard_normal((200_000, dk))
    k = rng.standard_normal((200_000, dk))
    dots = (q * k).sum(axis=1)
    print(f"d_k={dk:>3}: mean {dots.mean():+.3f}  var {dots.var():.1f}  "
          f"var after /sqrt(d_k): {(dots/math.sqrt(dk)).var():.3f}")

# ---------------------------------------------------------------------------
# 5. Eq. 3: the learning-rate schedule
# ---------------------------------------------------------------------------
banner("5. Eq. 3 learning rate (d_model=512, warmup=4000)")
for s in (1, 100, 1000, 4000, 8000, 16000, 100_000, 300_000):
    print(f"step {s:>7}: {noam_lr(s):.2e}")
print(f"peak = (512*4000)^-0.5 = {(512*4000)**-0.5:.2e}")
print(f"big model peak = (1024*4000)^-0.5 = {(1024*4000)**-0.5:.2e}")

# ---------------------------------------------------------------------------
# 6. Section 3.5: wavelengths of the sinusoids
# ---------------------------------------------------------------------------
banner("6. Section 3.5: wavelengths 'from 2*pi to 10000*2*pi' (d_model=512)")
d = 512
for i in (0, 1, 128, 255):
    wl = 2 * math.pi * 10000 ** (2 * i / d)
    print(f"pair i={i:>3}: wavelength {wl:>12,.1f} positions")
print(f"upper limit 10000*2*pi = {10000*2*math.pi:,.1f} (never reached: 2i/d_model < 1)")

# ---------------------------------------------------------------------------
# 7. Table 1 / Section 4: n^2 d vs n d^2
# ---------------------------------------------------------------------------
banner("7. Section 4: self-attention cheaper than recurrence when n < d")
for n in (30, 100, 512, 3072):
    attn, rnn = n * n * d, n * d * d
    print(f"n={n:>5}, d=512: n^2*d = {attn:>13,}   n*d^2 = {rnn:>13,}   ratio attn/rnn = {attn/rnn:.2f}")

# ---------------------------------------------------------------------------
# 8. Section 6.1 / 6.3: GNMT length penalty for alpha = 0.6 and 0.3
# ---------------------------------------------------------------------------
banner("8. Length penalty lp(Y) = ((5+|Y|)/6)^alpha")
print(f"{'|Y|':>5}{'alpha=0.6':>12}{'alpha=0.3':>12}")
for L in (1, 5, 10, 20, 50, 100):
    print(f"{L:>5}{((5+L)/6)**0.6:>12.2f}{((5+L)/6)**0.3:>12.2f}")

# ---------------------------------------------------------------------------
# 9. Section 5.4: the floor that label smoothing puts under the training loss
# ---------------------------------------------------------------------------
banner("9. Label smoothing eps=0.1, V=37000: entropy of the smoothed target")
V, eps = 37000, 0.1
H = -(1 - eps) * math.log(1 - eps) - eps * math.log(eps / (V - 1))
print(f"H(smoothed target) = {H:.3f} nats -> the smoothed training loss cannot go below this")
print(f"exp(H) = {math.exp(H):.2f}  (compare Table 3: base dev PPL 4.92 with eps=0.1, 4.67 with eps=0)")

# ---------------------------------------------------------------------------
# 10. Section 6.1: checkpoint averaging windows
# ---------------------------------------------------------------------------
banner("10. Checkpoint averaging: 'last 5 (base) / 20 (big) checkpoints at 10-minute intervals'")
print(f"base: 5 x 10 min = {5*10} min = {5*10*60/0.4:,.0f} steps at 0.4 s/step "
      f"(of 100,000 = {5*10*60/0.4/100_000:.0%})")
print(f"big : 20 x 10 min = {20*10} min = {20*10*60/1.0:,.0f} steps at 1.0 s/step "
      f"(of 300,000 = {20*10*60/1.0/300_000:.0%})")

# ---------------------------------------------------------------------------
# 11. Section 3.4: the embedding scale sqrt(d_model)
# ---------------------------------------------------------------------------
banner("11. Section 3.4: sqrt(d_model)")
print(f"sqrt(512) = {math.sqrt(512):.3f}   sqrt(1024) = {math.sqrt(1024):.3f}")
