"""
look_inside.py -- print the attention patterns of a trained checkpoint on a
short string (Step 10 of tutorial/19_build_a_modern_gpt.md).

    python look_inside.py --ckpt ckpt/best.pt --text "attention is all"
"""

import argparse

import torch

from train_gpt import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/best.pt")
    ap.add_argument("--text", default="attention is all")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--heads", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()

    model, tok, _ = load_checkpoint(args.ckpt)
    model.eval()
    idx = torch.tensor([tok.encode(args.text)])                   # (1, T)
    with torch.no_grad():
        model(idx)
    chars = list(args.text)
    T = len(chars)

    # Summary over all layers and heads: where does the weight go, on average?
    print(f"{'layer':>5} {'head':>4} {'self':>6} {'prev':>6} {'first':>6}   (mean attention weight)")
    for L, block in enumerate(model.blocks):
        w = block.attn.attn_weights[0]                               # (H, T, T)
        for h in range(w.size(0)):
            on_self = w[h].diagonal().mean().item()
            on_prev = w[h].diagonal(-1).mean().item()                # token t -> t-1
            on_first = w[h, 1:, 0].mean().item()                     # token t -> position 0
            print(f"{L:5d} {h:4d} {on_self:6.2f} {on_prev:6.2f} {on_first:6.2f}")

    # Full matrices for the requested layer/heads
    for h in args.heads:
        w = model.blocks[args.layer].attn.attn_weights[0, h]         # (T, T)
        print(f"\nlayer {args.layer}, head {h}: rows = query char, columns = key char")
        print("     " + " ".join(f"{c:>4}" for c in chars))
        for i in range(T):
            row = " ".join(f"{w[i, j].item():4.2f}" if j <= i else "   ." for j in range(T))
            print(f"{chars[i]:>4} {row}")


if __name__ == "__main__":
    main()
