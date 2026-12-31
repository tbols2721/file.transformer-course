"""
transformer.py -- The Transformer of "Attention Is All You Need" in PyTorch.

Faithful to the paper (arXiv:1706.03762v7) unless a comment says otherwise.
Every class cites the section/equation it implements. Read alongside
tutorial/07_transformer_architecture.md (the architecture) and
tutorial/09_build_it_yourself.md (a simpler version you type yourself).

Shapes notation used in comments:
    B = batch size, S = source length, T = target length,
    D = d_model, H = number of heads, Dk = d_k = D / H, V = vocab size
"""

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration (Table 3, "base" row)
# ---------------------------------------------------------------------------
@dataclass
class TransformerConfig:
    src_vocab: int = 37000      # Sec 5.1: shared BPE vocab of ~37k for EN-DE
    tgt_vocab: int = 37000
    d_model: int = 512          # Sec 3.1
    n_layers: int = 6           # N in Sec 3.1
    n_heads: int = 8            # h in Sec 3.2.2
    d_ff: int = 2048            # Sec 3.3
    dropout: float = 0.1        # P_drop in Sec 5.4
    max_len: int = 5000         # longest sequence we precompute positions for
    share_embeddings: bool = True  # Sec 3.4: tie src emb, tgt emb, pre-softmax
    pre_norm: bool = False      # False = paper (post-LN). True = modern pre-LN.
    pad_idx: int = 0

    @classmethod
    def big(cls, **kw):
        """Table 3, "big" row."""
        return cls(d_model=1024, n_heads=16, d_ff=4096, dropout=0.3, **kw)


# ---------------------------------------------------------------------------
# Sec 3.2.1 -- Scaled Dot-Product Attention, Eq. (1)
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(d_k)) V

    q: (B, H, Tq, Dk)   k: (B, H, Tk, Dk)   v: (B, H, Tk, Dk)
    mask: broadcastable to (B, H, Tq, Tk); True = keep, False = block.
    returns: output (B, H, Tq, Dk), attention weights (B, H, Tq, Tk)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # (B, H, Tq, Tk)
    if mask is not None:
        # "masking out (setting to -inf) all values in the input of the
        # softmax which correspond to illegal connections" (Sec 3.2.3).
        # We use the dtype's most negative number instead of -inf so that a
        # fully-masked row gives a uniform distribution rather than NaN.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = scores.softmax(dim=-1)
    if dropout is not None:
        # Sec 6.3 mentions attention dropout without specifying its tensor.
        # This implementation applies dropout to the attention weights.
        attn = dropout(attn)
    return attn @ v, attn


# ---------------------------------------------------------------------------
# Sec 3.2.2 -- Multi-Head Attention
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O
       head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    The h per-head matrices W_i^Q (D x Dk) are stored side by side as one
    D x D linear layer; splitting its output into H chunks is equivalent.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # last attention weights, kept for visualisation

    def _split(self, x):
        # (B, T, D) -> (B, H, T, Dk)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)  # concat
        return self.w_o(out)


# ---------------------------------------------------------------------------
# Sec 3.3 -- Position-wise Feed-Forward Network, Eq. (2)
# ---------------------------------------------------------------------------
class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position separately."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)  # common practice, not in paper text

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


# ---------------------------------------------------------------------------
# Sec 3.1 + 5.4 -- Residual connection, dropout, layer normalisation
# ---------------------------------------------------------------------------
class SublayerConnection(nn.Module):
    """Paper (post-LN):  LayerNorm(x + Dropout(Sublayer(x)))
       Modern (pre-LN):  x + Dropout(Sublayer(LayerNorm(x)))
    """

    def __init__(self, d_model, dropout, pre_norm=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(self, x, sublayer):
        if self.pre_norm:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


# ---------------------------------------------------------------------------
# Sec 3.1 -- Encoder layer and stack
# ---------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))
        return self.sub2(x, self.ffn)


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)])
        # Pre-LN stacks need one final LayerNorm; post-LN already ends normed.
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Sec 3.1 -- Decoder layer and stack (adds masked self-attn + cross-attn)
# ---------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)
        self.sub3 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.pre_norm)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 1) masked self-attention: each target position sees only its past
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))
        # 2) encoder-decoder ("cross") attention: Q from decoder, K,V from encoder
        x = self.sub2(x, lambda y: self.cross_attn(y, memory, memory, src_mask))
        # 3) position-wise feed-forward
        return self.sub3(x, self.ffn)


class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(DecoderLayer(cfg)) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Sec 3.4 -- Embeddings (scaled by sqrt(d_model)); Sec 3.5 -- Positional enc.
# ---------------------------------------------------------------------------
class Embeddings(nn.Module):
    def __init__(self, vocab, d_model, pad_idx=0):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model, padding_idx=pad_idx)
        self.d_model = d_model

    def forward(self, x):
        # "In the embedding layers, we multiply those weights by sqrt(d_model)."
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(same).
    Added to the embeddings, then dropout (Sec 5.4)."""

    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len).unsqueeze(1).float()                # (L, 1)
        # 1/10000^(2i/D) computed as exp(-2i * ln(10000)/D) for stability
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))               # (D/2,)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        # A buffer moves with .to(device) and is saved, but is not trained.
        self.register_buffer("pe", pe.unsqueeze(0))                     # (1, L, D)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def make_pad_mask(tokens, pad_idx=0):
    """(B, S) -> (B, 1, 1, S): True where the key is a real token."""
    return (tokens != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(size, device=None):
    """(1, 1, T, T) lower-triangular: position i may attend to j <= i."""
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)
                      ).unsqueeze(0).unsqueeze(0)


def make_tgt_mask(tgt, pad_idx=0):
    """Combine padding mask and causal mask for the decoder input."""
    return make_pad_mask(tgt, pad_idx) & make_causal_mask(tgt.size(1), tgt.device)


# ---------------------------------------------------------------------------
# Figure 1 -- The full encoder-decoder Transformer
# ---------------------------------------------------------------------------
class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.src_embed = Embeddings(cfg.src_vocab, cfg.d_model, cfg.pad_idx)
        self.tgt_embed = Embeddings(cfg.tgt_vocab, cfg.d_model, cfg.pad_idx)
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.dropout, cfg.max_len)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        # "learned linear transformation and softmax ... to predicted
        # next-token probabilities" (Sec 3.4). No bias: each logit is a dot product.
        self.generator = nn.Linear(cfg.d_model, cfg.tgt_vocab, bias=False)

        self._init_weights()
        if cfg.share_embeddings:
            # "we share the same weight matrix between the two embedding
            # layers and the pre-softmax linear transformation" (Sec 3.4)
            assert cfg.src_vocab == cfg.tgt_vocab, "tying needs a shared vocab"
            self.tgt_embed.lut.weight = self.src_embed.lut.weight
            self.generator.weight = self.src_embed.lut.weight

    def _init_weights(self):
        # Xavier/Glorot uniform for non-embedding weight matrices.
        # Embeddings get N(0, D^-0.5), with D^-0.5 the standard deviation,
        # so the sqrt(D) scaling gives unit variance over initial draws.
        for name, p in self.named_parameters():
            if p.dim() > 1:
                if "lut" in name:
                    nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)
                else:
                    nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        return self.encoder(self.pos_enc(self.src_embed(src)), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        return self.decoder(self.pos_enc(self.tgt_embed(tgt)), memory, src_mask, tgt_mask)

    def forward(self, src, tgt):
        """src: (B, S) token ids, tgt: (B, T) *shifted-right* target ids.
        Returns logits (B, T, V). Softmax is applied inside the loss."""
        src_mask = make_pad_mask(src, self.cfg.pad_idx)
        tgt_mask = make_tgt_mask(tgt, self.cfg.pad_idx)
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(tgt, memory, src_mask, tgt_mask))


# ---------------------------------------------------------------------------
# Sec 5.3 -- Learning-rate schedule, Eq. (3)
# ---------------------------------------------------------------------------
def noam_lr(step, d_model=512, warmup=4000, factor=1.0):
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"""
    step = max(step, 1)
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def make_optimizer_and_scheduler(model, d_model=512, warmup=4000, factor=1.0):
    """Adam(beta1=0.9, beta2=0.98, eps=1e-9) + the warmup/inverse-sqrt schedule.
    LambdaLR multiplies the base lr (1.0) by noam_lr(step)."""
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: noam_lr(s + 1, d_model, warmup, factor))
    return opt, sched


# ---------------------------------------------------------------------------
# Sec 5.4 -- Label-smoothed cross-entropy (eps_ls = 0.1)
# ---------------------------------------------------------------------------
def label_smoothed_loss(logits, target, eps=0.1, pad_idx=0):
    """Cross-entropy against a smoothed target distribution: the true token
    gets 1-eps, the other V-1 tokens share eps. Padding positions ignored.
    (PyTorch's built-in F.cross_entropy(label_smoothing=eps) spreads eps over
    all V tokens instead of V-1; the difference is negligible.)"""
    V = logits.size(-1)
    logp = logits.log_softmax(dim=-1).view(-1, V)
    target = target.reshape(-1)
    with torch.no_grad():
        true_dist = torch.full_like(logp, eps / (V - 1))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)
    loss = -(true_dist * logp).sum(dim=-1)
    keep = target != pad_idx
    return loss[keep].mean()


# ---------------------------------------------------------------------------
# Inference: greedy decoding and beam search (Sec 6.1)
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_decode(model, src, max_len, bos_idx, eos_idx):
    """Greedily generate tokens; max_len must be an integer >= 1.
    src: (B, S). Returns (B, <=max_len), counting the leading BOS."""
    model.eval()
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        out = model.decode(ys, memory, src_mask, make_tgt_mask(ys, pad))
        next_tok = model.generator(out[:, -1]).argmax(-1)
        next_tok = next_tok.masked_fill(done, pad)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        done |= next_tok == eos_idx
        if done.all():
            break
    return ys


@torch.no_grad()
def beam_search(model, src, max_len, bos_idx, eos_idx, beam_size=4, alpha=0.6):
    """Beam search for src: (1, S); integer max_len >= 1 counts the BOS.
    Keeps `beam_size` best partial translations; ranks finished ones with
    GNMT penalty lp(Y) = ((5+|Y|)/6)^alpha (paper: beam 4, alpha 0.6).
    Returns the best token sequence (1-D tensor)."""
    model.eval()
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
    beams = [(torch.tensor([bos_idx], device=src.device), 0.0)]  # (tokens, logp)
    finished = []
    lp = lambda n: ((5 + n) / 6) ** alpha
    for _ in range(max_len - 1):
        seqs = torch.stack([b[0] for b in beams])                         # (k, t)
        k = seqs.size(0)
        out = model.decode(seqs, memory.expand(k, -1, -1),
                           src_mask.expand(k, -1, -1, -1), make_tgt_mask(seqs, pad))
        logp = model.generator(out[:, -1]).log_softmax(-1)                # (k, V)
        total = torch.tensor([b[1] for b in beams], device=src.device)[:, None] + logp
        top_v, top_i = total.view(-1).topk(beam_size)
        V = logp.size(-1)
        beams = []
        for score, idx in zip(top_v.tolist(), top_i.tolist()):
            seq = torch.cat([seqs[idx // V], torch.tensor([idx % V], device=src.device)])
            if idx % V == eos_idx:
                finished.append((seq, score / lp(len(seq) - 1)))
            else:
                beams.append((seq, score))
        if not beams or len(finished) >= beam_size:
            break
    if not finished:  # nothing hit EOS: fall back to best open beam
        finished = [(s, sc / lp(len(s) - 1)) for s, sc in beams]
    return max(finished, key=lambda x: x[1])[0]


def count_parameters(model):
    # .parameters() de-duplicates tied weights, so shared embeddings count once
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cfg = TransformerConfig()
    model = Transformer(cfg)
    print(f"Transformer (base): {count_parameters(model) / 1e6:.1f}M parameters "
          "(paper, Table 3: 65M)")
    big = Transformer(TransformerConfig.big())
    print(f"Transformer (big):  {count_parameters(big) / 1e6:.1f}M parameters "
          "(paper, Table 3: 213M)")
    src = torch.randint(1, cfg.src_vocab, (2, 10))
    tgt = torch.randint(1, cfg.tgt_vocab, (2, 7))
    print("logits shape:", tuple(model(src, tgt).shape), "= (batch, tgt_len, vocab)")
