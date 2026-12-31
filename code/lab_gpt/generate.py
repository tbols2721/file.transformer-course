"""
generate.py -- sample text from a checkpoint saved by train_gpt.py.

    python generate.py --prompt "The Transformer " --tokens 300 --temperature 0.7 --top-k 10
    python generate.py --top-p 0.9
    python generate.py --bench            # time generation with vs without the KV cache
"""

import argparse
import time

import torch

from my_gpt import generate
from train_gpt import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/best.pt")
    ap.add_argument("--prompt", default="The Transformer ")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    model, tok, ck = load_checkpoint(args.ckpt)
    print(f"loaded {args.ckpt}: step {ck['step']}, val loss {ck['best_val']:.3f}, "
          f"{model.num_params():,} parameters")
    prompt = torch.tensor([tok.encode(args.prompt)])                # (1, T0)

    if args.bench:                                                  # greedy, so both paths agree
        for use_cache in (False, True):
            t0 = time.time()
            out = generate(model, prompt, args.tokens, temperature=0, use_cache=use_cache)
            dt = time.time() - t0
            print(f"cache={str(use_cache):5s} {args.tokens} tokens in {dt:5.2f}s "
                  f"({args.tokens / dt:6.1f} tok/s)   {tok.decode(out[0, -40:].tolist())!r}")
        return

    torch.manual_seed(args.seed)
    out = generate(model, prompt, args.tokens, temperature=args.temperature,
                   top_k=args.top_k, top_p=args.top_p, use_cache=not args.no_cache)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
