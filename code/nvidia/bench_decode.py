"""
bench_decode.py -- decode throughput vs batch size for a Hugging Face causal LM, against the bandwidth bound
of Chapter 22.11 (Chapter 33.4).

For each batch size B: B identical chat prompts (left-padded), bf16 weights, KV cache on, greedy decoding of
exactly `--new-tokens` tokens (min_new_tokens = max_new_tokens). Reports the per-step decode time, tokens/s,
the bytes every decode step must read (all weights + the whole KV cache), and the bandwidth that implies,
next to a copy-kernel bandwidth measured on the same device at the start.

    HF_HOME=~/file.transformer/work/scratch/hf_cache python code/nvidia/bench_decode.py --batches 1,4,16,64 \
        --out work/chapters/ch33/bench_decode.json
    python code/nvidia/bench_decode.py --plot work/chapters/ch33/bench_decode.json   # -> work/chapters/ch33/nv_decode_batch.png

The plot goes to the reader's chapter folder. Only the author rewrites the tracked figure, by naming it:
--figure tutorial/figures/nv_decode_batch.png
"""

import argparse
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEFAULT_FIGURE = "work/chapters/ch33/nv_decode_batch.png"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
PROMPT = "Explain in three sentences why a GPU is faster than a CPU at matrix multiplication."


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def measure_copy_bandwidth(device, gib=1.0, repeats=10):
    """GB/s of a device-to-device copy: each copy reads `n` bytes and writes `n` bytes."""
    n = int(gib * 2**30 // 4)
    x = torch.empty(n, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    y.copy_(x)                                                     # warm-up
    sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        y.copy_(x)
    sync(device)
    dt = time.perf_counter() - t0
    return 2 * x.numel() * 4 * repeats / dt / 1e9


def kv_bytes_per_token(cfg, dtype):
    """2 * L * H_kv * D_k * bytes (Chapter 22.4)."""
    d_k = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * d_k * torch.tensor([], dtype=dtype).element_size()


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    dtype = DTYPES[args.dtype]
    torch.manual_seed(0)
    bw = measure_copy_bandwidth(device) if device == "cuda" else float("nan")
    print(f"device {device}: copy bandwidth {bw:.1f} GB/s (1 GiB device-to-device copy, read+write)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    n_params = sum(p.numel() for p in model.parameters())
    kv_tok = kv_bytes_per_token(model.config, dtype)
    print(f"{args.model}: {n_params / 1e6:.1f}M params, {weight_bytes / 1e6:.0f} MB weights ({dtype}), "
          f"KV cache {kv_tok} B/token, tied embeddings = {getattr(model.config, 'tie_word_embeddings', None)}")

    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, tokenize=False)
    rows = []
    for B in args.batches:
        enc = tok([text] * B, return_tensors="pt", padding=True, padding_side="left").to(device)   # (B, T)
        T = enc["input_ids"].shape[1]
        gen = dict(max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens, do_sample=False,
                   pad_token_id=tok.pad_token_id)
        with torch.inference_mode():
            model.generate(**enc, max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
            sync(device)
            torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
            t0 = time.perf_counter()                               # prefill alone: one forward over the prompt
            model(**enc, use_cache=True)
            sync(device)
            t_prefill = time.perf_counter() - t0
            t0 = time.perf_counter()                               # prefill + new_tokens decode steps
            out = model.generate(**enc, **gen)                     # (B, T + new)
            sync(device)
            t_total = time.perf_counter() - t0
        assert out.shape == (B, T + args.new_tokens), out.shape
        t_decode = t_total - t_prefill
        step = t_decode / args.new_tokens                          # one decode step = one token per sequence
        ctx_mid = T + args.new_tokens / 2                          # average context length during decoding
        kv_total = B * ctx_mid * kv_tok                            # bytes of cache read per step (on average)
        bytes_per_step = weight_bytes + kv_total
        row = dict(batch=B, prompt_tokens=T, new_tokens=args.new_tokens, prefill_s=t_prefill, decode_s=t_decode,
                   step_ms=step * 1e3, tokens_per_s=B * args.new_tokens / t_decode,
                   seq_tokens_per_s=args.new_tokens / t_decode, weight_bytes=weight_bytes, kv_bytes_step=kv_total,
                   bytes_per_step=bytes_per_step, implied_gb_s=bytes_per_step / step / 1e9,
                   bound_tokens_per_s=B * bw * 1e9 / bytes_per_step if device == "cuda" else None,
                   peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None)
        rows.append(row)
        print(f"B={B:4d}  prompt {T} tok  prefill {t_prefill * 1e3:7.1f} ms  step {row['step_ms']:6.2f} ms  "
              f"{row['tokens_per_s']:8.1f} tok/s total ({row['seq_tokens_per_s']:6.1f} per sequence)  "
              f"reads {bytes_per_step / 1e6:6.0f} MB/step -> {row['implied_gb_s']:6.1f} GB/s implied"
              + (f"  bound {row['bound_tokens_per_s']:8.1f} tok/s  peak mem {row['peak_mem_mib']:.0f} MiB" if device == "cuda" else ""))
    first = tok.decode(out[0, T:], skip_special_tokens=True)
    print(f"sample (batch element 0): {first[:160]!r}")
    result = dict(model=args.model, device=device, dtype=args.dtype, copy_bandwidth_gb_s=bw, n_params=n_params,
                  weight_bytes=weight_bytes, kv_bytes_per_token=kv_tok, rows=rows,
                  gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, torch=torch.__version__)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}")


def plot(path, figure=DEFAULT_FIGURE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = json.loads(Path(path).read_text())
    B = [x["batch"] for x in r["rows"]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(B, [x["tokens_per_s"] for x in r["rows"]], "o-", label="measured (transformers generate)")
    if r["rows"][0].get("bound_tokens_per_s"):
        ax[0].plot(B, [x["bound_tokens_per_s"] for x in r["rows"]], "s--", label=f"bandwidth bound at {r['copy_bandwidth_gb_s']:.0f} GB/s")
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log")
    ax[0].set_xlabel("batch size B"); ax[0].set_ylabel("decode tokens/s (all sequences)")
    ax[0].set_title(f"{r['model']} on {r.get('gpu') or r['device']}, {r['dtype']}"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(B, [x["step_ms"] for x in r["rows"]], "o-", label="measured step time")
    ax[1].axhline(r["weight_bytes"] / r["copy_bandwidth_gb_s"] / 1e6, ls="--", color="gray",
                  label="weights / bandwidth") if r["copy_bandwidth_gb_s"] == r["copy_bandwidth_gb_s"] else None
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("batch size B"); ax[1].set_ylabel("ms per decode step")
    ax[1].set_title("one decode step = one token per sequence"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    out = Path(figure)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--batches", default="1,4,16,64", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--plot", default=None, help="results JSON to plot (no model run)")
    ap.add_argument("--figure", default=DEFAULT_FIGURE, help="PNG that --plot writes (default: %(default)s)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.plot:
        return plot(args.plot, args.figure)
    run(args)


if __name__ == "__main__":
    main()
