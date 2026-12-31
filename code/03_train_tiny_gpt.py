"""
03_train_tiny_gpt.py -- A decoder-only Transformer (GPT-style) language model,
trained character-by-character on the text of "Attention Is All You Need".

This is the architecture behind GPT, Llama, Claude, etc.: take the paper's
decoder, delete the cross-attention (there is no encoder), and train it to
predict the next token. We reuse the building blocks from transformer.py, so
you can see that a "GPT" is just a re-arrangement of the same parts.

Run:
    python code/03_train_tiny_gpt.py              # ~4-6 minutes on a 4-thread CPU
    python code/03_train_tiny_gpt.py --steps 300  # quick look

Lesson built in: the paper is only ~40k characters, so a 0.8M-parameter model
quickly *memorises* it -- training loss keeps falling while validation loss
turns around and rises (overfitting). We keep the checkpoint with the best
validation loss ("early stopping"), the simplest defence.
"""

import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from transformer import (MultiHeadAttention, PositionalEncoding,
                         PositionwiseFeedForward, SublayerConnection,
                         count_parameters, make_causal_mask)

torch.manual_seed(0)
PAPER_TXT = Path(__file__).resolve().parent.parent / "paper" / "attention_is_all_you_need.txt"


class GPTBlock(nn.Module):
    """Decoder layer *without* cross-attention: masked self-attn + FFN.
    Uses pre-LN (the modern default; trains more stably than post-LN)."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout, pre_norm=True)
        self.sub2 = SublayerConnection(d_model, dropout, pre_norm=True)

    def forward(self, x, mask):
        x = self.sub1(x, lambda y: self.attn(y, y, y, mask))
        return self.sub2(x, self.ffn)


class TinyGPT(nn.Module):
    def __init__(self, vocab, d_model=128, n_layers=4, n_heads=4, d_ff=512,
                 dropout=0.1, block_size=128):
        super().__init__()
        self.block_size = block_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = PositionalEncoding(d_model, dropout, max_len=block_size)
        self.blocks = nn.ModuleList(
            [GPTBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)           # final norm for pre-LN
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.embed.weight         # weight tying (Sec 3.4)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)

    def forward(self, idx):
        T = idx.size(1)
        x = self.pos(self.embed(idx) * math.sqrt(self.d_model))
        mask = make_causal_mask(T, idx.device)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))               # (B, T, vocab)

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=0.8, top_k=None):
        """Autoregressive sampling: predict, sample, append, repeat."""
        self.eval()
        for _ in range(n_new):
            logits = self(idx[:, -self.block_size:])[:, -1] / temperature
            if top_k is not None:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    # --- Data: characters of the paper, collapsed whitespace ---------------
    text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda ids: "".join(chars[i] for i in ids)
    data = torch.tensor(encode(text))
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    print(f"{len(text):,} characters, vocab of {len(chars)} symbols")

    device = "cuda" if torch.cuda.is_available() else "cpu"   # a GPU just makes this faster
    print(f"device: {device}")

    def batch(src):
        ix = torch.randint(len(src) - args.block - 1, (args.batch,))
        x = torch.stack([src[i:i + args.block] for i in ix])
        y = torch.stack([src[i + 1:i + args.block + 1] for i in ix])  # shift by 1
        return x.to(device), y.to(device)

    model = TinyGPT(len(chars), block_size=args.block, dropout=0.2).to(device)
    print(f"model: {count_parameters(model):,} parameters")
    # AdamW + warmup + cosine decay: the modern recipe for decoder-only LMs.
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98),
                            weight_decay=0.1)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
    loss_fn = nn.CrossEntropyLoss()

    @torch.no_grad()
    def val_loss():
        model.eval()
        losses = []
        for _ in range(8):  # average a few batches; one batch is too noisy
            x, y = batch(val)
            losses.append(loss_fn(model(x).flatten(0, 1), y.flatten()).item())
        return sum(losses) / len(losses)

    best, best_state, t0 = float("inf"), None, time.time()
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch(train)
        loss = loss_fn(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            vl = val_loss()
            flag = ""
            if vl < best:
                best, best_state, flag = vl, copy.deepcopy(model.state_dict()), "  *best"
            print(f"step {step:5d}  train {loss.item():.3f}  val {vl:.3f}  "
                  f"(perplexity {math.exp(vl):5.1f})  {time.time() - t0:.0f}s{flag}")

    model.load_state_dict(best_state)
    print(f"restored best checkpoint: val loss {best:.3f}")

    prompt = "The Transformer "
    out = model.generate(torch.tensor([encode(prompt)], device=device), 400, temperature=0.7, top_k=10)
    print("\n--- sample ---\n" + decode(out[0].tolist()))
    print("\n(Chance level would be perplexity", len(chars), "- the model learned"
          " spelling, common words and some phrases of the paper.)")


if __name__ == "__main__":
    main()
