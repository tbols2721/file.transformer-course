"""
02_train_reverse_task.py -- Train the full encoder-decoder Transformer on a toy
"translation" task: reverse a sequence of digits.

    source:  3 9 4 1 7        target:  7 1 4 9 3

This small task uses the encoder, cross-attention and autoregressive decoder.
The recorded run shows an anti-diagonal in the averaged final cross-attention.
Correct reversal need not use that pattern: encoder states can mix positions.
Trains in ~1-2 minutes on a laptop CPU.

Run:
    python code/02_train_reverse_task.py
"""

import time

import torch

from transformer import (Transformer, TransformerConfig, beam_search,
                         count_parameters, greedy_decode, label_smoothed_loss,
                         make_optimizer_and_scheduler)

torch.manual_seed(0)

# Vocabulary: 0 = PAD, 1 = BOS (start), 2 = EOS (end), 3..12 = digits 0..9
PAD, BOS, EOS, OFFSET = 0, 1, 2, 3
VOCAB = OFFSET + 10
MIN_LEN, MAX_LEN = 3, 10


def make_batch(batch_size):
    """Random digit strings of random length, padded. Returns
    src (B, S), tgt_in (B, T) = [BOS, y1..yn], tgt_out (B, T) = [y1..yn, EOS]."""
    lens = torch.randint(MIN_LEN, MAX_LEN + 1, (batch_size,))
    src = torch.full((batch_size, MAX_LEN), PAD)
    tgt_in = torch.full((batch_size, MAX_LEN + 1), PAD)
    tgt_out = torch.full((batch_size, MAX_LEN + 1), PAD)
    for b, n in enumerate(lens.tolist()):
        digits = torch.randint(0, 10, (n,)) + OFFSET
        rev = digits.flip(0)
        src[b, :n] = digits
        tgt_in[b, 0] = BOS
        tgt_in[b, 1:n + 1] = rev                 # "shifted right" decoder input
        tgt_out[b, :n] = rev                     # what we want it to predict
        tgt_out[b, n] = EOS
    return src, tgt_in, tgt_out


def show(ids):
    out = []
    for t in ids:
        if t == EOS:
            break
        if t >= OFFSET:
            out.append(str(t - OFFSET))
    return " ".join(out)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"   # a GPU just makes this faster
    print(f"device: {device}")
    cfg = TransformerConfig(src_vocab=VOCAB, tgt_vocab=VOCAB, d_model=64,
                            n_layers=2, n_heads=4, d_ff=256, dropout=0.1,
                            max_len=64)
    model = Transformer(cfg).to(device)
    print(f"model: {count_parameters(model):,} parameters")

    # The paper's schedule with a shorter warmup (400 instead of 4000) for this
    # short run. With d_model=64 the formula already peaks at a fairly large LR
    # (64^-0.5 * 400^-0.5 = 6.25e-3), which a tiny model handles well; use the
    # `factor` argument to scale the whole schedule up or down if needed.
    opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, warmup=400, factor=1.0)

    steps, t0 = 2500, time.time()
    for step in range(1, steps + 1):
        model.train()
        src, tgt_in, tgt_out = (t.to(device) for t in make_batch(64))
        logits = model(src, tgt_in)                         # teacher forcing
        loss = label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            src, _, tgt_out = (t.to(device) for t in make_batch(256))
            pred = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)[:, 1:]
            exact = sum(show(p.tolist()) == show(t.tolist())
                        for p, t in zip(pred, tgt_out)) / len(src)
            print(f"step {step:5d}  loss {loss.item():.3f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  "
                  f"exact-match {exact:6.1%}  ({time.time() - t0:.0f}s)")

    print("\nSamples (greedy | beam search):")
    for _ in range(5):
        src, _, _ = (t.to(device) for t in make_batch(1))
        g = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)[0, 1:].tolist()
        b = beam_search(model, src, MAX_LEN + 2, BOS, EOS, beam_size=4)[1:].tolist()
        print(f"  in : {show(src[0].tolist()):20s} out: {show(g):20s} | {show(b)}")

    # Look inside: cross-attention of the last decoder layer, averaged over heads.
    src = torch.tensor([[OFFSET + d for d in [1, 2, 3, 4, 5, 6]]], device=device)
    ys = greedy_decode(model, src, MAX_LEN + 2, BOS, EOS)
    model.eval()
    with torch.no_grad():
        model(src, ys)
    attn = model.decoder.layers[-1].cross_attn.attn[0].mean(0)  # avg over heads
    print("\nCross-attention (rows = output step, cols = input digit 1..6),"
          " averaged over heads:")
    print("        " + "  ".join(f"in{d}" for d in range(1, 7)))
    for i, row in enumerate(attn[: 6]):
        print(f"out {show([ys[0, i + 1].item()]):>2s}: "
              + "  ".join(f"{w:.2f}" for w in row.tolist()))
    print("Output 6 looks at input 6, output 5 at input 5, ... -> an anti-diagonal.")


if __name__ == "__main__":
    main()
