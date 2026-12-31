"""Matched no-store/SDPA training steps using Chapter 32's implementations."""
import copy
import statistics
import torch
from rt5_common import parser, begin, finish, ROOT
from nvidia import ch32_common as c


def main(argv=None):
    args = parser(32).parse_args(argv)
    begin(args)
    torch.manual_seed(0)
    block, batch = (8, 2) if args.smoke else (256, 8)
    if args.smoke:
        cfg = c.GPTConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=4,
                          n_kv_heads=2, d_ff=64, max_seq_len=block)
        base = c.GPT(cfg)
        x = torch.randint(32, (batch, block))  # (B,T)
        y = torch.randint(32, (batch, block))  # (B,T)
    else:
        from types import SimpleNamespace
        base, data, cfg, _ = c.build(SimpleNamespace(config="10M", batch=batch, block=block,
            seed=0, data=str(ROOT / "paper/attention_is_all_you_need.txt")), "cpu")
        x, y = c.get_batch_cpu(data, block, batch, torch.Generator().manual_seed(0))  # (B,T)
    x, y = x.to(args.device), y.to(args.device)  # (B,T)
    # A separate fp32 check, before any optimizer update or bf16 cast.
    a, b = c.use_no_store(copy.deepcopy(base)).to(args.device), c.use_sdpa(copy.deepcopy(base)).to(args.device)
    with torch.no_grad():
        za, zb = a(x), b(x)  # (B,T,V)
        err = (za - zb).abs().max().item()
    assert torch.allclose(za, zb, atol=2e-5, rtol=2e-5)
    del a, b, za, zb
    rows = []
    repeats, steps, warmup = (1, 1, 1) if args.smoke else (3, 10, 3)
    bf16 = args.device == "cuda"
    for r in range(repeats):
        for name in (["no-store", "sdpa"] if r % 2 == 0 else ["sdpa", "no-store"]):
            model = copy.deepcopy(base).to(args.device)
            (c.use_no_store if name == "no-store" else c.use_sdpa)(model)
            opt = c.make_opt(model)
            last = []
            def step():
                loss = c.train_step(model, opt, x, y, c.autocast_ctx(args.device, bf16))
                last[:] = [loss]
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ms = c.time_steps(step, steps, warmup, args.device)
            rows.append(dict(arm=name, repeat=r, ms=ms, final_loss=last[0].item(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == "cuda" else None))
            del model, opt, last
    lines = [f"device={args.device} params={base.num_params()} B={batch} T={block} bf16={bf16} seed=0",
             f"fp32_max_abs_logit_diff={err:.3e}", "arm median_ms min_ms max_ms last_loss peak_MiB"]
    for name in ("no-store", "sdpa"):
        rr = [r for r in rows if r["arm"] == name]
        ss = [r["ms"] for r in rr]
        peak = max(r["peak_mib"] for r in rr) if args.device == "cuda" else 0
        lines.append(f"{name} {statistics.median(ss):.3f} {min(ss):.3f} {max(ss):.3f} {rr[-1]['final_loss']:.6f} {peak:.1f}")
    return finish(args, dict(rows=rows, error=err, steps=steps, warmup=warmup), "\n".join(lines),
                  ["code/nvidia/ch32_common.py", "code/lab_gpt/my_gpt.py", "paper/attention_is_all_you_need.txt"])


if __name__ == "__main__":
    main()
