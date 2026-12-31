"""
train_gpt.py -- data pipeline (Step 8) and training loop (Step 9) for the
modern GPT of tutorial/19_build_a_modern_gpt.md.

    python train_gpt.py                          # ~40 s on 4 CPU threads
    python train_gpt.py --data my_book.txt       # any UTF-8 text file
    python train_gpt.py --steps 400 --stop-after 200
    python train_gpt.py --resume ckpt/last.pt --steps 400
"""

import argparse
import contextlib
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from my_gpt import GPT, GPTConfig, generate

SAMPLER_RECIPE = "shifted-windows-v2-inclusive-last"

DEFAULT_TXT = Path(__file__).resolve().parent.parent.parent / "paper" / "attention_is_all_you_need.txt"


# ---- Step 8: character tokenizer and data pipeline ---------------------------
class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)                                   # id -> character
        self.stoi = {c: i for i, c in enumerate(self.chars)}       # character -> id

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]                       # unknown characters raise KeyError

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def load_text(path):
    text = Path(path).read_text(encoding="utf-8")
    return " ".join(text.split())                                  # collapse all whitespace


def split_data(ids, val_fraction=0.1):
    data = torch.tensor(ids, dtype=torch.long)                     # (N,)
    n_train = int((1 - val_fraction) * len(data))
    return data[:n_train], data[n_train:]                          # first 90% / last 10%


def get_batch(data, block_size, batch_size, generator=None):
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)  # (B,) legal starts 0..N-T-1
    x = torch.stack([data[i:i + block_size] for i in ix])          # (B, T) inputs
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])  # (B, T) targets = inputs shifted by 1
    return x, y


# ---- Step 9a: learning-rate schedule and optimizer ---------------------------
def lr_at(step, max_lr, min_lr, warmup, total_steps):
    if step < warmup:
        return max_lr * (step + 1) / warmup                        # linear warmup
    progress = (step - warmup) / max(1, total_steps - warmup)      # 0 -> 1 after warmup
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)  # cosine decay


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.dim() >= 2 and name != "embed.weight":                # matrices: decay
            decay.append(p)
        else:                                                      # norm gains, embedding: no decay
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


# ---- Step 9b: mixed precision (bf16) with a safe fallback --------------------
def autocast_context(device, enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    try:
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            y = torch.ones(2, 2, device=device) @ torch.ones(2, 2, device=device)
        assert y.dtype == torch.bfloat16
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    except Exception as e:                                         # old torch / unsupported device
        print(f"bf16 autocast not available on {device} ({e}); training in fp32")
        return contextlib.nullcontext()


# ---- Step 9c: evaluation and checkpoints -------------------------------------
@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, n_batches, ctx, device="cpu"):
    model.eval()
    g = torch.Generator().manual_seed(1234)                        # same val windows every time
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, generator=g)
        x, y = x.to(device), y.to(device)
        with ctx:
            logits = model(x)                                      # (B, T, V)
        losses.append(F.cross_entropy(logits.float().flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, step, best_val, tokenizer, training_state=None):
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step,
                "best_val": best_val, "chars": tokenizer.chars,
                "tokenizer_type": "char", "training_state": training_state,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    if ck.get("tokenizer_type", "char") != "char":
        raise ValueError("This trainer requires a character tokenizer checkpoint")
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    return model, CharTokenizer(ck["chars"]), ck


# ---- Step 9d: the training loop ----------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_TXT))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--stop-after", type=int, default=None, help="stop at this update, preserving --steps schedule")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=352)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--device", default="auto", help="cpu, cuda, or auto (cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print(f"device: {args.device}")

    text = load_text(args.data)
    training_state = {"sampler_recipe": SAMPLER_RECIPE, "data_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "preprocessing": "whitespace-collapse-v1", "val_fraction": 0.1,
                      **{k: getattr(args, k) for k in ("steps", "block", "batch", "accum",
                         "lr", "min_lr", "warmup", "weight_decay", "clip", "no_bf16")}}
    start_step, best_val = 0, float("inf")
    ck = None
    if args.resume:
        model, tok, ck = load_checkpoint(args.resume, args.device)
        if (ck.get("training_state") or {}).get("sampler_recipe") != SAMPLER_RECIPE:
            raise ValueError("Resume sampler recipe differs or is absent; use the historical code for continuation, or start a new run")
        if ck.get("training_state") is not None and ck["training_state"] != training_state:
            raise ValueError("Resume data/schedule/recipe differs from checkpoint; keep --steps fixed")
        if args.block > model.cfg.max_seq_len:
            raise ValueError("--block exceeds the resumed model context length")
        start_step, best_val = ck["step"], ck["best_val"]
        print(f"resumed from {args.resume}: step {start_step}, best val {best_val:.3f}")
    else:
        tok = CharTokenizer(sorted(set(text)))
        cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
                        n_heads=args.heads, n_kv_heads=args.kv_heads, d_ff=args.d_ff,
                        max_seq_len=args.block)
        model = GPT(cfg).to(args.device)
    train, val = split_data(tok.encode(text))
    print(f"{len(text):,} characters, vocab {tok.vocab_size}; train {len(train):,} / val {len(val):,} tokens")
    print(f"model: {model.num_params():,} parameters; "
          f"{args.batch * args.block * args.accum:,} tokens per step")
    opt = make_optimizer(model, args.lr, args.weight_decay)
    ctx = autocast_context(args.device, enabled=not args.no_bf16)
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        if "rng_cpu" in ck:
            torch.set_rng_state(ck["rng_cpu"].cpu())
        if args.device.startswith("cuda") and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck["rng_cuda"]])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_step = min(args.steps, args.stop_after) if args.stop_after is not None else args.steps
    if end_step <= start_step:
        raise ValueError("Requested stop must be after the checkpoint step")
    if ck is not None and not (out_dir / "best.pt").exists():
        best_val = float("inf")  # track best in this output directory; never mislabel last as best

    print(f"{'step':>5} {'train':>7} {'val':>7} {'lr':>8} {'time':>6}")
    t0 = time.time()
    model.train()
    for step in range(start_step, end_step):
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(args.accum):
            x, y = get_batch(train, args.block, args.batch)
            x, y = x.to(args.device), y.to(args.device)
            with ctx:
                logits = model(x)                                              # 1. forward (bf16)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())  # 2. loss (fp32)
            (loss / args.accum).backward()                                     # 3. backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)          # 4. clip
        opt.step()                                                             # 5. update
        opt.zero_grad(set_to_none=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == end_step:
            val_loss = estimate_loss(model, val, args.block, args.batch, args.eval_batches, ctx, args.device)
            flag = ""
            if val_loss < best_val:
                best_val, flag = val_loss, "  *best"
                save_checkpoint(out_dir / "best.pt", model, opt, step + 1, best_val, tok, training_state)
            save_checkpoint(out_dir / "last.pt", model, opt, step + 1, best_val, tok, training_state)
            print(f"{step + 1:5d} {loss.item():7.3f} {val_loss:7.3f} {lr:8.2e} {time.time() - t0:5.0f}s{flag}")

    model, tok, ck = load_checkpoint(out_dir / "best.pt", args.device)
    print(f"best val loss {ck['best_val']:.3f} (perplexity {math.exp(ck['best_val']):.1f}) at step {ck['step']}")
    prompt_text = "The Transformer "
    if any(c not in tok.stoi for c in prompt_text):
        prompt_text = text[:min(16, args.block)]
    prompt = torch.tensor([tok.encode(prompt_text)], device=args.device)
    sample = generate(model, prompt, 200, temperature=0.7, top_k=10)
    print("\n--- sample (temperature 0.7, top-k 10) ---\n" + tok.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
