"""
train_translation.py -- Train the paper's Transformer (code/transformer.py,
unchanged) on a parallel corpus prepared by prepare_data.py.

Chapter 23. The recipe is the paper's Sec 5: Adam(0.9, 0.98, 1e-9), the Eq. 3
schedule, label smoothing 0.1, dropout 0.1, tied embeddings, token-bucketed
batches, gradient accumulation to emulate ~25k-token batches, checkpoints
every N steps and averaging of the last k (Sec 6.1).

    # 1-2 minute smoke test (tiny model)
    python code/wmt14/train_translation.py --quick
    # the chapter's 15-minute CPU run (Chapter 23.10)
    OMP_NUM_THREADS=8 python code/wmt14/train_translation.py --steps 1500 --minutes 13.5 \
        --warmup 600 --eval_every 150 --ckpt_every 50 --keep 5 --bleu_sentences 200
    # the paper's base model on WMT14 (unverified; needs a GPU)
    python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base \
        --device cuda --max_tokens 6250 --accum 4 --steps 100000 --warmup 4000

Outputs in --out (default code/wmt14/runs/<dataset>/):
    log.jsonl            one line per evaluation: step, train loss, val loss, val BLEU ...
    ckpt_<step>.pt       the last --keep checkpoints (model + optimizer + schedule)
    last.pt              for --resume
    averaged.pt          mean of the last --keep checkpoints (what translate.py should use)
"""

import argparse
import contextlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))     # code/
sys.path.insert(0, str(HERE))            # code/wmt14/

from transformer import (Transformer, TransformerConfig, count_parameters,  # noqa: E402
                         greedy_decode, label_smoothed_loss,
                         make_optimizer_and_scheduler)
from prepare_data import (BOS, EOS, PAD, bucket_batches, collate,  # noqa: E402
                          load_spm, read_lines)


# ---------------------------------------------------------------------------
# Model, checkpoints, averaging
# ---------------------------------------------------------------------------
def build_model(cfg_dict):
    return Transformer(TransformerConfig(**cfg_dict))


def save_checkpoint(path, model, opt, sched, step, cfg, args, log, loop_state=None):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "step": step, "cfg": asdict(cfg),
                "args": vars(args), "log": log, "loop_state": loop_state,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def average_checkpoints(paths, device="cpu"):
    """Sec 6.1: 'a single model obtained by averaging the last 5 checkpoints'.
    Element-wise mean of the state dicts (parameters AND buffers)."""
    avg, n = None, 0
    for p in paths:
        sd = load_checkpoint(p, device)["model"]
        if avg is None:
            avg = {k: v.detach().clone().float() for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].float()
        n += 1
    for k in avg:
        avg[k] /= n
    return avg


# ---------------------------------------------------------------------------
# Decoding helpers (shared with translate.py)
# ---------------------------------------------------------------------------
def ids_to_text(sp, ids):
    """Strip BOS / EOS / PAD and detokenize with SentencePiece."""
    out = []
    for t in ids:
        if t == EOS:
            break
        if t not in (PAD, BOS):
            out.append(int(t))
    return sp.decode(out)


@torch.no_grad()
def greedy_translate(model, sp, src_ids, device="cpu", max_tokens=4096, extra_len=50):
    """Batched greedy decoding of a list of encoded sentences, in length-sorted
    batches. Returns detokenized strings in the ORIGINAL order."""
    model.eval()
    order = sorted(range(len(src_ids)), key=lambda i: len(src_ids[i]))
    hyps = [None] * len(src_ids)
    i = 0
    while i < len(order):
        L = len(src_ids[order[i]])
        j = i
        while j < len(order) and (j - i + 1) * max(L, len(src_ids[order[j]]) + 1) <= max_tokens:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        src, _, _ = collate(src_ids, src_ids, idx, device)          # (B, S)
        max_len = min(src.size(1) + extra_len, model.cfg.max_len)   # paper: input + 50
        ys = greedy_decode(model, src, max_len, BOS, EOS)           # (B, <=max_len)
        for b, k in enumerate(idx):
            hyps[k] = ids_to_text(sp, ys[b].tolist())
        i = j
    return hyps


def corpus_bleu(hyps, refs):
    import sacrebleu
    return sacrebleu.corpus_bleu(hyps, [refs]).score     # default tokenize='13a'


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_loss(model, data, device, max_tokens=4096, autocast=contextlib.nullcontext,
                  eps=0.1):
    """Token-weighted label-smoothed loss (smoothing `eps`, the same value the
    training loss uses) and plain NLL (nats per target token)."""
    model.eval()
    tot_ls = tot_nll = tot_tok = 0.0
    for idx in bucket_batches(data["src"], data["tgt"], max_tokens):
        src, tgt_in, tgt_out = collate(data["src"], data["tgt"], idx, device)
        with autocast():
            logits = model(src, tgt_in)                               # (B, T, V)
        logits = logits.float()
        ntok = (tgt_out != PAD).sum().item()
        tot_ls += label_smoothed_loss(logits, tgt_out, eps, PAD).item() * ntok
        tot_nll += F.cross_entropy(logits.view(-1, logits.size(-1)), tgt_out.view(-1),
                                   ignore_index=PAD, reduction="sum").item()
        tot_tok += ntok
    return tot_ls / tot_tok, tot_nll / tot_tok


def evaluate_bleu(model, sp, data, ref_lines, device, n=None, max_tokens=4096):
    n = n or len(ref_lines)
    hyps = greedy_translate(model, sp, data["src"][:n], device, max_tokens)
    return corpus_bleu(hyps, ref_lines[:n]), hyps


# ---------------------------------------------------------------------------
# Figure: training curve
# ---------------------------------------------------------------------------
def plot_curve(log, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in log]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(steps, [r["train_loss"] for r in log], color="#2a78d6", lw=2, label="train (label-smoothed)")
    ax1.plot(steps, [r["val_loss"] for r in log], color="#eb6834", lw=2, label="validation (label-smoothed)")
    ax1.plot(steps, [r["val_nll"] for r in log], color="#eb6834", lw=1.2, ls="--", label="validation NLL")
    ax1.set_xlabel("step"); ax1.set_ylabel("loss (nats / target token)")
    ax1.legend(frameon=False, fontsize=8)
    ax2.plot(steps, [r["val_bleu"] for r in log], color="#2a78d6", lw=2, marker="o", ms=4)
    ax2.set_xlabel("step"); ax2.set_ylabel(f"greedy BLEU (val, {log[-1]['bleu_sentences']} sent.)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure -> {path}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "multi30k"))
    ap.add_argument("--out", default=None, help="default: code/wmt14/runs/<dataset name>")
    # model (defaults: the chapter's small CPU model; --base = the paper's base row)
    ap.add_argument("--base", action="store_true", help="paper Table 3 base: 512/6/8/2048")
    ap.add_argument("--quick", action="store_true", help="tiny model, ~2 min smoke test")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    # batching / optimisation (paper: ~25k tokens per batch, warmup 4000)
    ap.add_argument("--max_tokens", type=int, default=4096, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--factor", type=float, default=1.0, help="multiplies the Eq. 3 schedule")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=None, help="stop after this many minutes")
    ap.add_argument("--clip", type=float, default=0.0, help="grad-norm clip (0 = off; paper: off)")
    # evaluation / checkpoints
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--bleu_sentences", type=int, default=300, help="val sentences for greedy BLEU")
    ap.add_argument("--ckpt_every", type=int, default=200)
    ap.add_argument("--keep", type=int, default=5, help="checkpoints kept and averaged (paper: 5)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no_bf16", action="store_true", help="disable bf16 autocast on cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curve_fig", default=None, help="save the training-curve PNG here")
    args = ap.parse_args(argv)
    if args.quick:
        args.d_model, args.n_layers, args.n_heads, args.d_ff = 128, 2, 4, 512
        args.max_tokens, args.steps, args.warmup = 2048, 300, 100
        args.eval_every = args.ckpt_every = 100
        args.bleu_sentences = 100
        args.keep = 3
    if args.base:
        args.d_model, args.n_layers, args.n_heads, args.d_ff = 512, 6, 8, 2048
    return args


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data)
    out_dir = Path(args.out) if args.out else HERE / "runs" / data_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    use_bf16 = device.startswith("cuda") and not args.no_bf16
    # a factory: a fresh context each time it is used.  (bf16 on cuda: unverified)
    autocast = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16
                else contextlib.nullcontext)

    # ---- data ----
    sp = load_spm(data_dir / "spm.model")
    train = torch.load(data_dir / "train.pt")
    valid = torch.load(data_dir / "valid.pt")
    valid_ref = read_lines(data_dir / "valid.de")
    V = sp.get_piece_size()
    print(f"data: {len(train['src']):,} train pairs, {len(valid['src']):,} valid, vocab {V}")

    # ---- model ----
    cfg = TransformerConfig(src_vocab=V, tgt_vocab=V, d_model=args.d_model,
                            n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff,
                            dropout=args.dropout, max_len=512, share_embeddings=True,
                            pad_idx=PAD)
    ck = load_checkpoint(args.resume, device) if args.resume else None
    if ck is not None:
        cfg = TransformerConfig(**ck["cfg"])     # the checkpoint's shape wins over the flags
    model = build_model(asdict(cfg)).to(device)
    opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, args.warmup, args.factor)
    print(f"model: {count_parameters(model):,} parameters  "
          f"(d_model {cfg.d_model}, {cfg.n_layers} layers, {cfg.n_heads} heads, d_ff {cfg.d_ff})")
    print(f"recipe: Adam(0.9,0.98,1e-9), Eq.3 warmup {args.warmup} (peak lr "
          f"{args.factor * cfg.d_model ** -0.5 * args.warmup ** -0.5:.2e}), "
          f"label smoothing {args.label_smoothing}, dropout {cfg.dropout}, "
          f"{args.max_tokens} tokens x {args.accum} accum per step, device {device}"
          f"{', bf16 autocast' if use_bf16 else ''}")

    step, log = 0, []
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); step, log = ck["step"], ck["log"]
        print(f"resumed from {args.resume} at step {step}")

    # ---- training loop ----
    t0 = time.time()
    epoch = log[-1]["epoch"] if log else 0
    batches, bi = [], 0
    run_loss, run_tok = 0.0, 0
    if ck is not None and ck.get("loop_state") is not None:
        for key in ("seed", "max_tokens", "accum", "warmup", "factor", "label_smoothing", "clip", "no_bf16"):
            if ck["args"][key] != getattr(args, key):
                raise ValueError(f"Resume recipe changed: {key}")
        state = ck["loop_state"]
        epoch, bi = state["epoch"], state["batch_index"]
        batches = bucket_batches(train["src"], train["tgt"], args.max_tokens,
                                 np.random.default_rng(args.seed + epoch - 1))
        run_loss, run_tok = state["run_loss"], state["run_tok"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if device.startswith("cuda") and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in ck["rng_cuda"]])
    elif ck is not None:
        print("legacy checkpoint: batch position/RNG unavailable; exact continuation is unverified")

    def loop_state():
        return {"epoch": epoch, "batch_index": bi, "run_loss": run_loss, "run_tok": run_tok}

    ckpts = sorted(out_dir.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    while step < args.steps:
        if bi + args.accum > len(batches):          # new epoch: new bucketing
            batches = bucket_batches(train["src"], train["tgt"], args.max_tokens,
                                     np.random.default_rng(args.seed + epoch))
            bi, epoch = 0, epoch + 1
        model.train()
        micro = batches[bi:bi + args.accum]; bi += args.accum
        ntok_total = sum((len(train["tgt"][i]) + 1) for idx in micro for i in idx)
        opt.zero_grad(set_to_none=True)
        for idx in micro:
            src, tgt_in, tgt_out = collate(train["src"], train["tgt"], idx, device)
            with autocast():
                logits = model(src, tgt_in)                             # (B, T, V)
            loss = label_smoothed_loss(logits.float(), tgt_out, args.label_smoothing, PAD)
            ntok = (tgt_out != PAD).sum().item()
            (loss * ntok / ntok_total).backward()   # token-weighted mean over the accumulated batch
            run_loss += loss.item() * ntok; run_tok += ntok
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step(); sched.step(); step += 1

        if step % args.eval_every == 0 or step == args.steps:
            val_loss, val_nll = evaluate_loss(model, valid, device, args.max_tokens, autocast,
                                              args.label_smoothing)
            bleu, _ = evaluate_bleu(model, sp, valid, valid_ref, device, args.bleu_sentences)
            rec = {"step": step, "epoch": epoch, "train_loss": run_loss / max(run_tok, 1),
                   "val_loss": val_loss, "val_nll": val_nll, "val_ppl": math.exp(val_nll),
                   "val_bleu": bleu, "bleu_sentences": min(args.bleu_sentences, len(valid_ref)),
                   "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0}
            log.append(rec)
            with open(out_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step:6d} ep {epoch:2d} train {rec['train_loss']:.3f}  val {val_loss:.3f}  "
                  f"nll {val_nll:.3f} (ppl {rec['val_ppl']:.1f})  greedy BLEU {bleu:5.2f}  "
                  f"lr {rec['lr']:.2e}  {rec['elapsed_s']:.0f}s")
            run_loss, run_tok = 0.0, 0
        if step % args.ckpt_every == 0 or step == args.steps:
            p = out_dir / f"ckpt_{step}.pt"
            save_checkpoint(p, model, opt, sched, step, cfg, args, log, loop_state())
            ckpts.append(p)
            while len(ckpts) > args.keep:          # keep only the last k
                old = ckpts.pop(0)
                if old.exists():
                    old.unlink()
            save_checkpoint(out_dir / "last.pt", model, opt, sched, step, cfg, args, log, loop_state())
        if args.minutes and (time.time() - t0) / 60 > args.minutes:
            print(f"time budget of {args.minutes} min reached at step {step}")
            if not (out_dir / f"ckpt_{step}.pt").exists():
                p = out_dir / f"ckpt_{step}.pt"
                save_checkpoint(p, model, opt, sched, step, cfg, args, log, loop_state()); ckpts.append(p)
                while len(ckpts) > args.keep:
                    old = ckpts.pop(0)
                    if old.exists():
                        old.unlink()
                save_checkpoint(out_dir / "last.pt", model, opt, sched, step, cfg, args, log, loop_state())
            break
    train_time = time.time() - t0
    print(f"trained {step} steps in {train_time / 60:.1f} min")

    # ---- checkpoint averaging (Sec 6.1) and the honest comparison ----
    ckpts = sorted(out_dir.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-args.keep:]
    avg_sd = average_checkpoints(ckpts, device)
    last_sd = {k: v.clone() for k, v in model.state_dict().items()}
    results = {}
    for name, sd in [("last checkpoint", last_sd), (f"average of last {len(ckpts)}", avg_sd)]:
        model.load_state_dict(sd)
        vl, vn = evaluate_loss(model, valid, device, args.max_tokens, autocast,
                               args.label_smoothing)
        bleu, _ = evaluate_bleu(model, sp, valid, valid_ref, device)   # full validation set
        results[name] = {"val_loss": vl, "val_nll": vn, "val_ppl": math.exp(vn), "val_bleu_greedy": bleu}
        print(f"{name:22s}: val loss {vl:.3f}  nll {vn:.3f} (ppl {math.exp(vn):.2f})  "
              f"greedy BLEU (full val) {bleu:.2f}")
    torch.save({"model": avg_sd, "cfg": asdict(cfg), "step": step, "args": vars(args),
                "averaged_from": [p.name for p in ckpts], "results": results,
                "train_minutes": train_time / 60}, out_dir / "averaged.pt")
    print(f"saved {out_dir / 'averaged.pt'} (averaged from {[p.name for p in ckpts]})")
    if args.curve_fig and log:
        plot_curve(log, args.curve_fig,
                   f"{data_dir.name}: {count_parameters(model) / 1e6:.1f}M params, "
                   f"{step} steps, {train_time / 60:.1f} min on {device}")
    return results


if __name__ == "__main__":
    main()
