"""
11_linear_algebra_lora.py -- The linear algebra behind Chapter 17:
rank, products of matrices, rotations (RoPE), eigenvalues, the SVD and
Eckart-Young, projections, norms/conditioning, and LoRA derived and
implemented from scratch on the DistilBERT classifier of Chapter 11.

Every number quoted in tutorial/17_linear_algebra_deeper.md is printed by
this script.  It also writes three figures into tutorial/figures/:
    rank_squash.png      a rank-1 matrix squashing the plane onto a line
    svd_spectrum.png     GPT-2 c_fc singular values + Eckart-Young error curve
    lora_rank_sweep.png  training loss for full fine-tuning vs LoRA r=1,4,8,16

Run (weights for gpt2 and distilbert-base-uncased are downloaded once,
~800 MB, then cached in ~/.cache/huggingface):
    OMP_NUM_THREADS=4 python code/11_linear_algebra_lora.py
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
from transformer import Transformer, TransformerConfig  # noqa: E402

OUT = HERE.parent / "tutorial" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"   # colour-blind-safe trio

torch.manual_seed(0)
rng = np.random.default_rng(0)
torch.set_printoptions(precision=4, sci_mode=False)


def load_module(name, filename):
    """Import a code/ file whose name starts with a digit (e.g. 07_modern_blocks)."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def numerical_rank(M, rel_tol=1e-6):
    """Number of singular values larger than rel_tol * (largest singular value)."""
    s = torch.linalg.svdvals(M.double())
    return int((s > rel_tol * s[0]).sum()), s


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ===========================================================================
# 17.1-17.2  Linear maps, column space, rank, null space
# ===========================================================================
banner("17.1-17.2  Rank: a toy 2x2 example and a figure")
A_full = np.array([[2.0, 1.0], [1.0, 1.0]])          # rank 2
A_one = np.array([[2.0, 1.0], [4.0, 2.0]])           # rank 1: row 2 = 2 * row 1
print("A_full =\n", A_full, "\nrank =", np.linalg.matrix_rank(A_full))
print("A_one  =\n", A_one, "\nrank =", np.linalg.matrix_rank(A_one))
print("A_one as an outer product u v^T, u=[1,2]^T, v=[2,1]^T:\n",
      np.outer([1, 2], [2, 1]))
null_dir = np.array([1.0, -2.0]) / math.sqrt(5)
print("A_one @ [1,-2]/sqrt5 =", A_one @ null_dir, " (null space direction)")

# --- figure: a circle of points under a rank-2 and a rank-1 map --------------
t = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(t), np.sin(t)])                       # (2, 200)
grid = np.array([[x, y] for x in np.linspace(-1, 1, 7)
                 for y in np.linspace(-1, 1, 7)]).T             # (2, 49)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, M, title in zip(axes, [np.eye(2), A_full, A_one],
                        ["input: unit circle + grid",
                         "rank 2:  A = [[2,1],[1,1]]  (circle -> ellipse)",
                         "rank 1:  A = [[2,1],[4,2]]  (plane -> line)"]):
    c, g = M @ circle, M @ grid
    ax.plot(c[0], c[1], color=BLUE, lw=2)
    ax.scatter(g[0], g[1], s=10, color=ORANGE, zorder=3)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.axvline(0, color="0.8", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
# column space of A_one is the line through u=[1,2]
u = np.array([1.0, 2.0]) / math.sqrt(5)
axes[2].plot([-4 * u[0], 4 * u[0]], [-4 * u[1], 4 * u[1]], color=GREEN, lw=1,
             ls="--", label="column space (line along [1,2])")
axes[2].annotate("", xy=(null_dir[0] * 2, null_dir[1] * 2), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))
axes[2].text(null_dir[0] * 2.1, null_dir[1] * 2.1 - 0.3, "null space\n[1,-2] -> 0",
             fontsize=8, color=GREEN)
axes[2].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "rank_squash.png")
print("wrote", OUT / "rank_squash.png")

# ===========================================================================
# 17.3  rank(AB) <= min(rank A, rank B): attention heads are low-rank
# ===========================================================================
banner("17.3  rank(W_Q W_K^T) <= d_k on the random-init code/transformer.py model")
cfg = TransformerConfig(src_vocab=50, tgt_vocab=50)   # d_model=512, 8 heads, d_k=64
model = Transformer(cfg)
attn = model.encoder.layers[0].self_attn
# nn.Linear stores weight as (out, in) and computes x @ W^T, so the paper's
# W^Q (in x out) is weight.T; head i owns output columns 64i..64(i+1).
WQ = attn.w_q.weight.detach().T                        # (512, 512)
WK = attn.w_k.weight.detach().T                        # (512, 512)
dk = attn.d_k
WQ0, WK0 = WQ[:, :dk], WK[:, :dk]                      # (512, 64) each
M0 = WQ0 @ WK0.T                                       # (512, 512)
r, s = numerical_rank(M0)
print(f"W_Q^(0) shape {tuple(WQ0.shape)}, W_K^(0) shape {tuple(WK0.shape)}, "
      f"product shape {tuple(M0.shape)}")
print(f"numerical rank of W_Q^(0) W_K^(0)T = {r}  (d_k = {dk})")
print(f"singular values 62..66: {[f'{x:.2e}' for x in s[62:67].tolist()]}")
print(f"rank of the FULL (all heads) W_Q W_K^T = {numerical_rank(WQ @ WK.T)[0]}")

banner("17.3  ...and on GPT-2 small's real weights")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
gpt2.eval()
blk = gpt2.transformer.h[0]
Wqkv = blk.attn.c_attn.weight.detach()                 # (768, 2304)  Conv1D: y = x @ W + b
d_model, n_heads = Wqkv.shape[0], gpt2.config.n_head
dk = d_model // n_heads                                # 64
WQ_all, WK_all, WV_all = Wqkv[:, :d_model], Wqkv[:, d_model:2 * d_model], Wqkv[:, 2 * d_model:]
WO_all = blk.attn.c_proj.weight.detach()               # (768, 768)
print(f"c_attn.weight {tuple(Wqkv.shape)} -> W_Q, W_K, W_V each {tuple(WQ_all.shape)}; "
      f"{n_heads} heads of width {dk}")
h = 0
WQh, WKh, WVh = WQ_all[:, h * dk:(h + 1) * dk], WK_all[:, h * dk:(h + 1) * dk], WV_all[:, h * dk:(h + 1) * dk]
WOh = WO_all[h * dk:(h + 1) * dk, :]                   # (64, 768): rows of W_O belong to head h
QK = WQh @ WKh.T                                       # (768, 768)
OV = WVh @ WOh                                         # (768, 768)
rqk, sqk = numerical_rank(QK)
rov, sov = numerical_rank(OV)
print(f"head 0: rank(W_Q W_K^T) = {rqk}, rank(W_V W_O) = {rov}  (both 768x768 matrices)")
print(f"  sigma_1 = {sqk[0]:.3f}, sigma_64 = {sqk[63]:.3f}, sigma_65 = {sqk[64]:.2e}, "
      f"sigma_768 = {sqk[-1]:.2e}")
print(f"  rank of layer-0 FULL W_Q W_K^T (all 12 heads) = {numerical_rank(WQ_all @ WK_all.T)[0]}")
print(f"  rank of W_V W_O summed over all 12 heads     = {numerical_rank(WV_all @ WO_all)[0]}")

# ===========================================================================
# 17.4  Orthogonal matrices and RoPE
# ===========================================================================
banner("17.4  Orthogonal matrices, rotations, RoPE")
modern = load_module("modern_blocks", "07_modern_blocks.py")
rope = modern.rope


def rot_matrix(pos, d, base=10000.0):
    """Block-diagonal rotation R_pos (d x d) with the same frequencies as rope()."""
    theta = base ** (-np.arange(0, d, 2) / d)
    R = np.zeros((d, d))
    for i, th in enumerate(theta):
        a = pos * th
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[math.cos(a), -math.sin(a)],
                                               [math.sin(a), math.cos(a)]]
    return R


d = 8
R3, R7, R4 = rot_matrix(3, d), rot_matrix(7, d), rot_matrix(4, d)
print("||R_3^T R_3 - I||_max =", f"{np.abs(R3.T @ R3 - np.eye(d)).max():.2e}")
print("||R_3^T R_7 - R_4||_max =", f"{np.abs(R3.T @ R7 - R4).max():.2e}", " (R_m^T R_n = R_{n-m})")
q = rng.standard_normal(d)
k = rng.standard_normal(d)
print(f"||q|| = {np.linalg.norm(q):.4f}, ||R_3 q|| = {np.linalg.norm(R3 @ q):.4f}  (length preserved)")
print(f"(R_3 q).(R_7 k) = {(R3 @ q) @ (R7 @ k):.5f}   q.(R_4 k) = {q @ (R4 @ k):.5f}")
# the same with the code's rope(): positions 0..T-1 are applied to the rows
T = 16
x = torch.randn(T, d)
qs, ks = rope(x), rope(torch.randn(T, d))           # pretend row t is the token at position t
# score between query at m and key at n depends only on n-m:
q_const = torch.randn(d)
k_const = torch.randn(d)
Qm = rope(q_const.expand(T, d).clone())             # the same q placed at every position
Kn = rope(k_const.expand(T, d).clone())
S = Qm @ Kn.T                                       # (T, T): S[m, n] = (R_m q).(R_n k)
print(f"rope(): score(m=3,n=7) = {S[3, 7]:.5f}, score(m=10,n=14) = {S[10, 14]:.5f}, "
      f"score(m=0,n=4) = {S[0, 4]:.5f}")
print(f"        max over all (m,n) with n-m=4 of |score - score(0,4)| = "
      f"{max(abs(S[m, m + 4] - S[0, 4]).item() for m in range(T - 4)):.2e}")

# ===========================================================================
# 17.5  Eigenvalues (brief) and the SVD + Eckart-Young on a GPT-2 matrix
# ===========================================================================
banner("17.5  Eigenvalues: a 2x2 example")
S2 = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eigh(S2)
print("S = [[2,1],[1,2]]  eigenvalues:", vals, " eigenvectors (columns):\n", vecs)
v = np.array([1.0, 1.0]) / math.sqrt(2)
print("S @ [1,1]/sqrt2 =", S2 @ v, "= 3 * [1,1]/sqrt2 =", 3 * v)

banner("17.6  SVD and Eckart-Young on GPT-2 layer-0 mlp.c_fc (768 x 3072)")
Wfc = blk.mlp.c_fc.weight.detach().double()           # (768, 3072)
U, Sv, Vh = torch.linalg.svd(Wfc, full_matrices=False)
print(f"U {tuple(U.shape)}, Sigma {tuple(Sv.shape)}, V^T {tuple(Vh.shape)}")
print(f"||U^T U - I||_max = {(U.T @ U - torch.eye(768, dtype=torch.float64)).abs().max():.1e}, "
      f"||V^T V - I||_max = {(Vh @ Vh.T - torch.eye(768, dtype=torch.float64)).abs().max():.1e}")
print(f"reconstruction ||U Sigma V^T - W||_max = {(U @ torch.diag(Sv) @ Vh - Wfc).abs().max():.1e}")
print(f"sigma_1 = {Sv[0]:.3f}, sigma_8 = {Sv[7]:.3f}, sigma_32 = {Sv[31]:.3f}, "
      f"sigma_128 = {Sv[127]:.3f}, sigma_768 = {Sv[-1]:.3f}")
fro = torch.linalg.norm(Wfc)
print(f"||W||_F = {fro:.3f} = sqrt(sum sigma_i^2) = {Sv.pow(2).sum().sqrt():.3f}")
ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768]
errs = {}
for r in ranks:
    Wr = U[:, :r] @ torch.diag(Sv[:r]) @ Vh[:r]
    errs[r] = (torch.linalg.norm(Wfc - Wr) / fro).item()
    if r in (8, 32, 128, 768):
        tail = Sv[r:].pow(2).sum().sqrt() / fro
        print(f"rank {r:>3}: relative Frobenius error {errs[r]:.4f}  "
              f"(= sqrt(sum_{{i>r}} sigma_i^2)/||W||_F = {tail:.4f}), "
              f"params {r * (768 + 3072):>9,} vs {768 * 3072:,}")
# a random Gaussian matrix with the same Frobenius norm, for comparison
G = torch.randn(768, 3072, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
G *= fro / torch.linalg.norm(G)
Sg = torch.linalg.svdvals(G)
errs_g = {r: (Sg[r:].pow(2).sum().sqrt() / fro).item() for r in ranks}
print(f"random matrix, same ||.||_F: sigma_1 = {Sg[0]:.3f}, sigma_768 = {Sg[-1]:.3f}; "
      f"rank-128 error {errs_g[128]:.4f} (GPT-2: {errs[128]:.4f})")
print(f"energy in top 128 of 768 singular values: GPT-2 {1 - errs[128]**2:.3f}, random {1 - errs_g[128]**2:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(np.arange(1, 769), Sv.numpy(), color=BLUE, lw=2, label="GPT-2 layer 0 c_fc")
ax[0].plot(np.arange(1, 769), Sg.numpy(), color=ORANGE, lw=2, label="random, same Frobenius norm")
ax[0].set(xlabel="index i", ylabel="singular value $\\sigma_i$", yscale="log",
          title="Singular-value spectrum (768 x 3072)")
ax[0].legend(fontsize=8, frameon=False)
ax[1].plot(ranks, [errs[r] for r in ranks], "-o", ms=4, color=BLUE, lw=2, label="GPT-2 c_fc")
ax[1].plot(ranks, [errs_g[r] for r in ranks], "-o", ms=4, color=ORANGE, lw=2, label="random")
for r in (8, 32, 128):
    ax[1].annotate(f"r={r}: {errs[r]:.2f}", (r, errs[r]), textcoords="offset points",
                   xytext=(6, 6), fontsize=8, color=BLUE)
ax[1].set(xlabel="rank r kept", ylabel="$\\|W - W_r\\|_F / \\|W\\|_F$", xscale="log",
          title="Eckart-Young: best rank-r error")
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "svd_spectrum.png")
print("wrote", OUT / "svd_spectrum.png")

# ===========================================================================
# 17.7  Projections: a head reads from / writes to a subspace
# ===========================================================================
banner("17.7  Projections onto a head's read and write subspaces (GPT-2 layer 0, head 0)")
Ur, _ = torch.linalg.qr(WQh.double())                  # (768, 64) orthonormal basis of col(W_Q^h)
P = Ur @ Ur.T                                          # (768, 768) projector onto the read subspace
print(f"P^2 = P: {(P @ P - P).abs().max():.1e};  P symmetric: {(P - P.T).abs().max():.1e};  "
      f"trace(P) = {P.trace():.1f} = dimension of the subspace")
xvec = torch.randn(768, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
x_par = P @ xvec
x_perp = xvec - x_par
print(f"||x|| = {xvec.norm():.3f}, ||P x|| = {x_par.norm():.3f}, ||x - P x|| = {x_perp.norm():.3f}, "
      f"(P x).(x - P x) = {(x_par @ x_perp):.1e}")
q_full = xvec @ WQh.double()
q_proj = x_par @ WQh.double()
q_perp = x_perp @ WQh.double()
print(f"||x W_Q - (P x) W_Q|| = {(q_full - q_proj).norm():.1e},  ||(x - P x) W_Q|| = {q_perp.norm():.1e}")
# the head's write subspace: row space of W_V W_O = span of rows of W_O^h
Uw, _ = torch.linalg.qr(WOh.T.double())                # (768, 64)
Pw = Uw @ Uw.T
out_vec = torch.randn(768, dtype=torch.float64) @ OV.double()  # any output of the head
print(f"a head output o = x W_V W_O lies in a 64-dim subspace: ||P_w o - o|| / ||o|| = "
      f"{((Pw @ out_vec - out_vec).norm() / out_vec.norm()):.1e}")
# how much do the read subspaces of different heads overlap?
Ur1, _ = torch.linalg.qr(WQ_all[:, dk:2 * dk].double())
cos = torch.linalg.svdvals(Ur.T @ Ur1)                 # principal angles between the two subspaces
print(f"principal cosines between head 0 and head 1 read subspaces: max {cos[0]:.3f}, "
      f"median {cos.median():.3f}, min {cos[-1]:.3f}  (0 = orthogonal, 1 = shared direction)")

# ===========================================================================
# 17.8  Norms and conditioning
# ===========================================================================
banner("17.8  Norms, condition number, and the residual stream's norm")
spec = Sv[0].item()
print(f"c_fc: Frobenius norm {fro:.3f}, spectral norm (sigma_1) {spec:.3f}, "
      f"condition number sigma_1/sigma_768 = {Sv[0] / Sv[-1]:.1f}")
print(f"QK^T of head 0: spectral norm {sqk[0]:.3f}; W_V W_O of head 0: spectral norm {sov[0]:.3f}")
tok2 = AutoTokenizer.from_pretrained("gpt2")
enc = tok2("The Transformer is a model architecture that relies on attention.", return_tensors="pt")
# Capture the residual stream after each block with forward hooks.  (HF's
# output_hidden_states applies ln_f to the LAST entry, so it is not raw.)
captured = []
hooks = [b.register_forward_hook(lambda m, i, o: captured.append(o[0] if isinstance(o, tuple) else o))
         for b in gpt2.transformer.h]
with torch.no_grad():
    out = gpt2(**enc, output_hidden_states=True)
for hk in hooks:
    hk.remove()
norms = [out.hidden_states[0][0].norm(dim=-1).mean().item()] + \
        [c[0].norm(dim=-1).mean().item() for c in captured]      # embedding + 12 blocks
print("mean ||residual stream row|| after embedding, then after each of 12 blocks (pre-LN GPT-2):")
print("  " + ", ".join(f"{n:.1f}" for n in norms))
with torch.no_grad():
    final = gpt2.transformer.ln_f(captured[-1])
print(f"after the final LayerNorm ln_f: {final[0].norm(dim=-1).mean():.1f}  "
      f"(a unit-variance row would have norm sqrt(768) = {math.sqrt(768):.1f}; "
      f"ln_f's learned gain has ||gamma|| = {gpt2.transformer.ln_f.weight.norm():.1f})")

# ===========================================================================
# 17.9  LoRA parameter counts
# ===========================================================================
banner("17.9  LoRA parameter counts")


def lora_params(d_in, d_out, r):
    return r * (d_in + d_out)


for name, d_, L in [("GPT-2 small", 768, 12), ("GPT-3 175B (d=12288, 96 layers)", 12288, 96)]:
    full = 2 * d_ * d_ * L                            # W_q and W_v, every layer
    for r in (1, 4, 8):
        lo = 2 * lora_params(d_, d_, r) * L
        print(f"{name}: q,v in {L} layers: full {full:>14,}  LoRA r={r:<2} {lo:>11,}  "
              f"ratio {full / lo:,.0f}x")
print(f"GPT-3 175B total params / LoRA(r=4, q+v) = {175e9 / (2 * lora_params(12288, 12288, 4) * 96):,.0f}x")
print("A single 768x768 matrix: full 589,824; r=8 -> 12,288 (= 8*(768+768)); "
      "break-even rank r = d_in d_out/(d_in+d_out) =", 768 * 768 // (768 + 768))

# ===========================================================================
# 17.10  LoRA from scratch on the DistilBERT classifier of Chapter 11
# ===========================================================================
banner("17.10  LoRA from scratch on DistilBERT (data from code/06_finetune_classifier.py)")
from transformers import AutoModelForSequenceClassification  # noqa: E402

train = [
    ("I loved this movie, it was wonderful", 1),
    ("An absolute delight from start to finish", 1),
    ("Brilliant acting and a moving story", 1),
    ("One of the best films I have seen this year", 1),
    ("The food was delicious and the staff were friendly", 1),
    ("Great value, I would happily buy it again", 1),
    ("This book was a joy to read", 1),
    ("Fantastic experience, highly recommended", 1),
    ("The concert was amazing and the crowd was electric", 1),
    ("Super helpful support team, solved my issue fast", 1),
    ("Beautiful scenery and a relaxing holiday", 1),
    ("It works perfectly and setup was easy", 1),
    ("I hated this movie, it was boring", 0),
    ("A complete waste of time and money", 0),
    ("Terrible acting and a predictable plot", 0),
    ("One of the worst films I have ever seen", 0),
    ("The food was cold and the service was rude", 0),
    ("Poor quality, it broke after two days", 0),
    ("This book was dull and far too long", 0),
    ("Awful experience, I would not recommend it", 0),
    ("The concert was loud, late and disappointing", 0),
    ("Support never answered my emails", 0),
    ("The hotel was dirty and noisy", 0),
    ("It stopped working and setup was a nightmare", 0),
]
test = ["What a lovely, charming little film",
        "The battery died within an hour, very annoying",
        "Our waiter was kind and the dessert was excellent",
        "I regret buying this, total rubbish"]
texts, labels = [t for t, _ in train], torch.tensor([y for _, y in train])
NAME = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(NAME)


class LoRALinear(nn.Module):
    """y = x W^T + b  +  (alpha/r) * x A^T B^T.

    base : the frozen nn.Linear (weight (d_out, d_in))
    A    : (r, d_in)   random init  -> the "read" direction(s) of the update
    B    : (d_out, r)  zero init    -> the update B A is 0 at the start, so the
                                       model begins exactly as the pretrained one
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, d_in) / math.sqrt(d_in))   # (r, d_in)
        self.B = nn.Parameter(torch.zeros(d_out, r))                      # (d_out, r)

    def forward(self, x):                                                 # x: (..., d_in)
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)    # (..., d_out)

    def delta_w(self):
        return self.scale * (self.B @ self.A)                             # (d_out, d_in)

    def merged(self) -> nn.Linear:
        """A plain nn.Linear with W' = W + (alpha/r) B A: same function, zero extra cost."""
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.data = self.base.weight.data + self.delta_w().data
        if self.base.bias is not None:
            lin.bias.data = self.base.bias.data.clone()
        return lin


def add_lora(model, r, alpha, targets=("q_lin", "v_lin")):
    """Freeze everything, wrap the target Linear layers, keep the new classifier head trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for layer in model.distilbert.transformer.layer:
        for name in targets:
            setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), r, alpha))
            n += 1
    for p in list(model.pre_classifier.parameters()) + list(model.classifier.parameters()):
        p.requires_grad_(True)
    return n


def count(model, only_trainable=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not only_trainable)


@torch.no_grad()
def predict(model, sentences):
    model.eval()
    enc = tok(sentences, padding=True, return_tensors="pt")
    return model(**enc).logits.softmax(-1)[:, 1]        # P(positive)


def fit(model, lr, epochs=6, seed=0, log=True):
    """Same loop as code/06_finetune_classifier.py; returns the per-epoch mean loss."""
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(texts))
        total = 0.0
        for i in range(0, len(texts), 8):
            idx = perm[i:i + 8]
            batch = tok([texts[j] for j in idx], padding=True, return_tensors="pt")
            out = model(**batch, labels=labels[idx])
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            total += out.loss.item()
        history.append(total / 3)
        if log:
            print(f"    epoch {epoch}  loss {history[-1]:.3f}")
    return history


def fresh():
    torch.manual_seed(0)                                  # same random classifier head every time
    return AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2)


transformers_logging = __import__("transformers").utils.logging
transformers_logging.set_verbosity_error()

# -- full fine-tuning (Chapter 11 baseline) ----------------------------------
t0 = time.time()
full_model = fresh()
n_full = count(full_model)
print(f"FULL fine-tuning: trainable parameters {n_full:,} of {count(full_model, False):,}")
hist_full = fit(full_model, lr=5e-5)
p_full = predict(full_model, test)
print(f"  time {time.time() - t0:.0f}s")

# -- LoRA r=8 ---------------------------------------------------------------
t0 = time.time()
lora_model = fresh()
base_logits = predict(lora_model, test)                   # before adding LoRA
n_wrapped = add_lora(lora_model, r=8, alpha=16)
n_lora_total = count(lora_model)
n_adapters = sum(m.A.numel() + m.B.numel() for m in lora_model.modules() if isinstance(m, LoRALinear))
n_head = sum(p.numel() for p in list(lora_model.pre_classifier.parameters()) + list(lora_model.classifier.parameters()))
print(f"LoRA r=8 on {n_wrapped} layers (q_lin, v_lin x 6): adapter params {n_adapters:,} "
      f"(= 12 * 8 * (768+768) = {12 * 8 * 1536:,}), new classifier head {n_head:,}, "
      f"trainable total {n_lora_total:,} = {100 * n_lora_total / n_full:.2f}% of full")
print(f"  with B = 0 the wrapped model's outputs are unchanged: max |dP| = "
      f"{(predict(lora_model, test) - base_logits).abs().max():.1e}")
hist_lora = fit(lora_model, lr=1e-3)
p_lora = predict(lora_model, test)
print(f"  time {time.time() - t0:.0f}s")

print("\nTest predictions, P(positive):")
print(f"  {'full':>6} {'LoRA8':>6}  sentence")
for s, a, b in zip(test, p_full.tolist(), p_lora.tolist()):
    print(f"  {a:6.2f} {b:6.2f}  {s}")

# -- merge: W' = W + (alpha/r) B A gives identical outputs ----------------------
dW = lora_model.distilbert.transformer.layer[0].attention.q_lin.delta_w()
print(f"\nlayer-0 q_lin update: rank(dW) = {numerical_rank(dW)[0]}, ||dW||_F = {dW.norm():.3f}, "
      f"||W||_F = {lora_model.distilbert.transformer.layer[0].attention.q_lin.base.weight.norm():.3f}")
for layer in lora_model.distilbert.transformer.layer:
    for name in ("q_lin", "v_lin"):
        setattr(layer.attention, name, getattr(layer.attention, name).merged())
p_merged = predict(lora_model, test)
print(f"after merging into plain nn.Linear layers: max |P_merged - P_lora| = "
      f"{(p_merged - p_lora).abs().max():.1e}; LoRALinear modules left: "
      f"{sum(isinstance(m, LoRALinear) for m in lora_model.modules())}")

# -- rank sweep ---------------------------------------------------------------
banner("17.10  Rank sweep r = 1, 4, 16 (alpha = 2r)")
sweep = {8: (n_lora_total, hist_lora, p_lora)}
for r in (1, 4, 16):
    t0 = time.time()
    m = fresh()
    add_lora(m, r=r, alpha=2 * r)
    hist = fit(m, lr=1e-3, log=False)
    sweep[r] = (count(m), hist, predict(m, test))
    print(f"r={r:<2} trainable {count(m):>9,}  final loss {hist[-1]:.3f}  "
          f"P(pos) on test = {[f'{p:.2f}' for p in sweep[r][2].tolist()]}  ({time.time() - t0:.0f}s)")
print(f"full  trainable {n_full:>9,}  final loss {hist_full[-1]:.3f}  "
      f"P(pos) on test = {[f'{p:.2f}' for p in p_full.tolist()]}")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(hist_full, color="0.3", lw=2, ls="--", label=f"full fine-tuning ({n_full / 1e6:.1f}M params)")
shades = {1: "#9ecae1", 4: "#4292c6", 8: BLUE, 16: "#08306b"}
for r in (1, 4, 8, 16):
    ax.plot(sweep[r][1], color=shades[r], lw=2, marker="o", ms=4,
            label=f"LoRA r={r} ({sweep[r][0] / 1e3:.0f}K trainable)")
ax.set(xlabel="epoch", ylabel="mean training loss", title="Full fine-tuning vs LoRA on the 24-sentence task")
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "lora_rank_sweep.png")
print("wrote", OUT / "lora_rank_sweep.png")

# ===========================================================================
# 17.11  Other "just linear algebra" ideas: weight tying, GQA
# ===========================================================================
banner("17.11  Weight tying and GQA as linear algebra")
print("GPT-2 ties the output projection to the input embedding: same storage?",
      gpt2.lm_head.weight.data_ptr() == gpt2.transformer.wte.weight.data_ptr(),
      f"(shape {tuple(gpt2.lm_head.weight.shape)}, {gpt2.lm_head.weight.numel():,} params saved)")
gqa = modern.GroupedQueryAttention(d=512, n_heads=8, n_kv_heads=2)
mha = modern.GroupedQueryAttention(d=512, n_heads=8, n_kv_heads=8)
print(f"K,V projection params: MHA (8 kv heads) {mha.wk.weight.numel() + mha.wv.weight.numel():,}, "
      f"GQA (2 kv heads) {gqa.wk.weight.numel() + gqa.wv.weight.numel():,}  -> KV cache 4x smaller")
print("\nDone.")
