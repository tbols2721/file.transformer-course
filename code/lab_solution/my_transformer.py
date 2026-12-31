"""
my_transformer.py -- the Transformer you build in tutorial/09_build_it_yourself.md.

This is the reference solution for the lab. It's deliberately simpler than
code/transformer.py (no config object, no beam search) so every line can be
typed and understood. Built up in steps 1-9 of the lab.
"""

import math

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Step 1: scaled dot-product attention -- softmax(Q K^T / sqrt(d_k)) V
# ----------------------------------------------------------------------------
def attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)                            # normalize allowed rows
    if mask is not None:
        weights = weights.masked_fill(mask == 0, 0.0)           # all-masked rows return zero
    return weights @ v, weights                                 # (..., Tq, d_v)


# ----------------------------------------------------------------------------
# Step 2: multi-head attention
# ----------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (B, T, d_model) -> (B, n_heads, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.w_q(query))
        k = self.split_heads(self.w_k(key))
        v = self.split_heads(self.w_v(value))
        out, self.attn_weights = attention(q, k, v, mask)       # (B, H, T, d_k)
        B, H, T, d_k = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, H * d_k)  # concat heads
        return self.w_o(out)


# ----------------------------------------------------------------------------
# Step 3: position-wise feed-forward network -- max(0, xW1 + b1)W2 + b2
# ----------------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


# ----------------------------------------------------------------------------
# Step 4: residual connection + dropout + layer norm -- LayerNorm(x + Sublayer(x))
# ----------------------------------------------------------------------------
class ResidualNorm(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


# ----------------------------------------------------------------------------
# Step 5: encoder
# ----------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.res1 = ResidualNorm(d_model, dropout)
        self.res2 = ResidualNorm(d_model, dropout)

    def forward(self, x, src_mask):
        x = self.res1(x, lambda x: self.self_attn(x, x, x, src_mask))
        x = self.res2(x, self.ffn)
        return x


class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


# ----------------------------------------------------------------------------
# Step 6: decoder
# ----------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.res1 = ResidualNorm(d_model, dropout)
        self.res2 = ResidualNorm(d_model, dropout)
        self.res3 = ResidualNorm(d_model, dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.res1(x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.res2(x, lambda x: self.cross_attn(x, memory, memory, src_mask))
        x = self.res3(x, self.ffn)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


# ----------------------------------------------------------------------------
# Step 7: embeddings and positional encoding
# ----------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                       # (max_len, 1)
        i2 = torch.arange(0, d_model, 2)                               # 0, 2, 4, ...
        angle = pos / (10000 ** (i2 / d_model))                        # (max_len, d_model/2)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, T, d_model). Add the first T rows of the table.
        return x + self.pe[: x.size(1)]


# ----------------------------------------------------------------------------
# Step 8: masks
# ----------------------------------------------------------------------------
def make_src_mask(src, pad_idx):
    # (B, S) -> (B, 1, 1, S): 1 where the key is a real token
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt, pad_idx):
    # padding mask AND "no looking ahead" mask -> (B, 1, T, T)
    T = tgt.size(1)
    pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)              # (B, 1, 1, T)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))  # (T, T)
    return pad_mask & causal


# ----------------------------------------------------------------------------
# Step 9: the full Transformer
# ----------------------------------------------------------------------------
class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, dropout=0.1, pad_idx=0):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, d_model)   # shared by src and tgt
        self.pos = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)

        for p in self.parameters():                      # Xavier init for matrices
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        self.out.weight = self.embed.weight              # weight tying

    def embed_tokens(self, tokens):
        x = self.embed(tokens) * math.sqrt(self.d_model)
        return self.dropout(self.pos(x))

    def encode(self, src):
        src_mask = make_src_mask(src, self.pad_idx)
        return self.encoder(self.embed_tokens(src), src_mask), src_mask

    def decode(self, tgt, memory, src_mask):
        tgt_mask = make_tgt_mask(tgt, self.pad_idx)
        x = self.decoder(self.embed_tokens(tgt), memory, src_mask, tgt_mask)
        return self.out(x)                               # logits (B, T, vocab)

    def forward(self, src, tgt):
        memory, src_mask = self.encode(src)
        return self.decode(tgt, memory, src_mask)
