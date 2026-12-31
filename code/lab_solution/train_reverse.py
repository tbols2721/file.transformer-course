"""
train_reverse.py -- train the lab Transformer to reverse sequences of digits
(steps 10-11 of tutorial/09_build_it_yourself.md).

    python train_reverse.py
"""

import torch
import torch.nn as nn

from my_transformer import Transformer

torch.manual_seed(0)

# ---- Step 10a: the data ------------------------------------------------------
PAD, BOS, EOS = 0, 1, 2          # special tokens
VOCAB = 13                       # 3 specials + digits 0..9 stored as ids 3..12
MAX_LEN = 10


def make_batch(batch_size):
    src = torch.full((batch_size, MAX_LEN), PAD)
    tgt_in = torch.full((batch_size, MAX_LEN + 1), PAD)
    tgt_out = torch.full((batch_size, MAX_LEN + 1), PAD)
    for b in range(batch_size):
        n = torch.randint(3, MAX_LEN + 1, ()).item()       # random length 3..10
        digits = torch.randint(3, 13, (n,))                 # ids of digits
        reverse = digits.flip(0)
        src[b, :n] = digits
        tgt_in[b, 0] = BOS                                  # decoder input: BOS + answer
        tgt_in[b, 1:n + 1] = reverse
        tgt_out[b, :n] = reverse                            # decoder target: answer + EOS
        tgt_out[b, n] = EOS
    return src, tgt_in, tgt_out


# ---- Step 10b: model, loss, optimizer, learning-rate schedule ----------------
d_model = 64
model = Transformer(vocab_size=VOCAB, d_model=d_model, n_heads=4, n_layers=2,
                    d_ff=256, dropout=0.1, pad_idx=PAD)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
warmup = 400


def lr_at(step):                 # the paper's formula (Eq. 3); step starts at 1
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_at(s + 1))


# ---- Step 11: greedy decoding -----------------------------------------------
@torch.no_grad()
def greedy_decode(model, src, max_len=MAX_LEN + 1):
    model.eval()
    memory, src_mask = model.encode(src)
    ys = torch.full((src.size(0), 1), BOS)                  # start with BOS
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask)         # (B, t, vocab)
        next_token = logits[:, -1].argmax(dim=-1)           # most likely next token
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
    return ys[:, 1:]                                        # drop BOS


def to_text(ids):
    out = []
    for t in ids.tolist():
        if t == EOS:
            break
        if t >= 3:
            out.append(str(t - 3))
    return " ".join(out)


def accuracy(n=200):
    src, _, tgt_out = make_batch(n)
    pred = greedy_decode(model, src)
    return sum(to_text(p) == to_text(t) for p, t in zip(pred, tgt_out)) / n


# ---- Step 10c: the training loop --------------------------------------------
for step in range(1, 2001):
    model.train()
    src, tgt_in, tgt_out = make_batch(64)
    logits = model(src, tgt_in)                                     # 1. forward
    loss = loss_fn(logits.reshape(-1, VOCAB), tgt_out.reshape(-1))  # 2. loss
    optimizer.zero_grad()
    loss.backward()                                                 # 3. backward
    optimizer.step()                                                # 4. update
    scheduler.step()
    if step % 200 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}  accuracy {accuracy():.0%}")

for _ in range(5):
    src, _, _ = make_batch(1)
    print(f"input: {to_text(src[0]):20s} -> output: {to_text(greedy_decode(model, src)[0])}")


# ---- Step 12: look inside -- cross-attention of the last decoder layer ------
src = torch.tensor([[4, 5, 6, 7, 8, 9]])       # digits 1 2 3 4 5 6
out = greedy_decode(model, src)
model.eval()
with torch.no_grad():
    model(src, torch.cat([torch.tensor([[BOS]]), out[:, :6]], dim=1))
w = model.decoder.layers[-1].cross_attn.attn_weights[0].mean(0)   # average over heads
print(w.round(decimals=2))
