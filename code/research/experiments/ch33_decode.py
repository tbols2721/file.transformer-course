"""Repeat Chapter 33's existing benchmark; smoke uses a random CPU Qwen2."""
import contextlib
import io
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
import torch
from rt5_common import parser, begin, finish, ROOT
from nvidia import bench_decode as b


SNAPSHOTS = "work/scratch/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
PINNED = "7ae557604adf67be50417f59c2c2f167def9a775"          # the revision the chapter measured


def default_model(root=ROOT):
    """The reader's cached snapshot (Chapter 33.13 downloads it with HF_HOME=work/scratch/hf_cache).

    The pinned revision when present, otherwise the first snapshot folder found; the pinned
    path when there is none, so the error names where the driver looked.
    """
    base = Path(root) / SNAPSHOTS
    if (base / PINNED).is_dir() or not base.is_dir():
        return base / PINNED
    found = sorted(p for p in base.iterdir() if p.is_dir())
    return found[0] if found else base / PINNED


def main(argv=None):
    p = parser(33)
    p.add_argument("--model", default=str(default_model()))
    args = p.parse_args(argv)
    # Checked before begin() creates --out: a missing model must not use up the folder name.
    if not args.smoke and not Path(args.model).is_dir():
        raise FileNotFoundError(f"no local Hugging Face snapshot at {args.model}; pass --model DIR "
                                "(this driver does not download; Chapter 33.13 shows the download)")
    begin(args)
    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=None, pad_token_id=0)
        model = Qwen2ForCausalLM(cfg).eval()
        x = torch.tensor([[1, 2, 3]]).repeat(2, 1)  # (B,T)
        with torch.inference_mode():
            y = model.generate(x, attention_mask=torch.ones_like(x), min_new_tokens=4,
                               max_new_tokens=4, do_sample=False)  # (B,T+4)
        assert y.shape == (2, 7) and torch.equal(y[0], y[1])
        kv = b.kv_bytes_per_token(cfg, torch.float32)
        assert kv == 128
        return finish(args, dict(shape=list(y.shape), kv_bytes=kv),
                      f"CPU random-Qwen2 smoke: shape={tuple(y.shape)} identical_rows=True KV_B_per_token={kv}",
                      ["code/nvidia/bench_decode.py"])
    measurements = []
    for r, batches in enumerate(([1, 4, 16], [16, 4, 1], [1, 4, 16])):
        raw = io.StringIO()
        path = args.out / f"repeat{r}.json"
        with contextlib.redirect_stdout(raw):
            b.run(SimpleNamespace(model=args.model, device=args.device, dtype="bf16" if args.device == "cuda" else "fp32",
                                  batches=batches, new_tokens=32, out=str(path)))
        (args.out / f"repeat{r}.txt").write_text(raw.getvalue())
        measurements.append(json.loads(path.read_text()))
    lines = [f"device={args.device} Qwen2.5-0.5B-Instruct fixed_new_tokens=32 repeats=3 seed=0",
             "B estimated_step_ms median_total_tok_s min_total_tok_s max_total_tok_s"]
    for batch in (1, 4, 16):
        rows = [next(x for x in m["rows"] if x["batch"] == batch) for m in measurements]
        rates = [x["tokens_per_s"] for x in rows]
        lines.append(f"{batch} {statistics.median(x['step_ms'] for x in rows):.3f} {statistics.median(rates):.1f} {min(rates):.1f} {max(rates):.1f}")
    return finish(args, dict(repeats=measurements), "\n".join(lines), ["code/nvidia/bench_decode.py"])


if __name__ == "__main__":
    main()
