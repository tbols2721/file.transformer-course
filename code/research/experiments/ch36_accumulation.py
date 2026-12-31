"""Canonical batches: full batch vs accumulation, plus a wrong-normalization control.

This is a single-process gradient experiment, not a distributed speed benchmark.
"""
import contextlib
import copy
import torch
import torch.nn.functional as F
from rt5_common import parser, begin, finish, ROOT
from nvidia.multigpu_train import canonical_batch
from nvidia.run_experiment import GPT, GPTConfig, CharTokenizer, load_text, split_data


def main(argv=None):
    args = parser(36).parse_args(argv)
    begin(args)
    text = load_text(str(ROOT / "paper/attention_is_all_you_need.txt"))
    tok = CharTokenizer(sorted(set(text)))
    data, _ = split_data(tok.encode(text))  # (N,)
    micro, block, accum = (1, 8, 2) if args.smoke else (4, 64, 4)
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=32 if args.smoke else 128,
        n_layers=1 if args.smoke else 4, n_heads=4, n_kv_heads=2,
        d_ff=64 if args.smoke else 352, max_seq_len=block)
    rows = []
    for seed in ((0,) if args.smoke else (0, 1, 2)):
        torch.manual_seed(seed)
        base = GPT(cfg)
        # Same canonical update, repartitioned into physical micro-batches.
        full = canonical_batch(data, block, micro*accum, 0, seed, 0, 1, 1)  # two (B*A,T)
        pieces = [canonical_batch(data, block, micro, j, seed, 0, 1, accum) for j in range(accum)]
        assert all(torch.equal(full[k], torch.cat([p[k] for p in pieces])) for k in (0, 1))
        modes = (False,) if args.device == "cpu" else (False, True)
        for bf16 in modes:
            grads = {}
            losses = {}
            for arm in ("full", "accum", "wrong-sum"):
                model = copy.deepcopy(base).to(args.device)
                loss_sum = 0.0
                for x, y in ([full] if arm == "full" else pieces):
                    x, y = x.to(args.device), y.to(args.device)  # (B,T)
                    with torch.autocast(args.device, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext():
                        z = model(x)  # (B,T,V)
                        loss = F.cross_entropy(z.float().flatten(0, 1), y.flatten())
                    scaled = loss / accum if arm == "accum" else loss
                    scaled.backward()
                    loss_sum += scaled.detach().item()
                grads[arm] = torch.cat([p.grad.detach().flatten().cpu() for p in model.parameters()])  # (P,)
                losses[arm] = loss_sum
                del model
            ref = grads["full"]
            relative = (grads["accum"] - ref).norm().item() / ref.norm().item()
            wrong_ratio = grads["wrong-sum"].norm().item() / grads["accum"].norm().item()
            assert relative < (0.03 if bf16 else 2e-5)
            assert abs(wrong_ratio - accum) < 1e-5
            rows.append(dict(seed=seed, bf16=bf16, relative_l2_error=relative,
                max_abs_error=(grads["accum"]-ref).abs().max().item(), wrong_norm_ratio=wrong_ratio,
                loss=losses))
    lines = [f"device={args.device} params={base.num_params()} micro={micro} accum={accum} T={block} matched_examples=True",
             "seed dtype relative_L2_error max_abs_error wrong_sum_norm_ratio"]
    for r in rows:
        lines.append(f"{r['seed']} {'bf16' if r['bf16'] else 'fp32'} {r['relative_l2_error']:.3e} {r['max_abs_error']:.3e} {r['wrong_norm_ratio']:.3f}")
    return finish(args, dict(rows=rows, accum=accum, matched_examples=True), "\n".join(lines),
                  ["code/nvidia/multigpu_train.py", "code/nvidia/run_experiment.py", "code/lab_gpt/my_gpt.py",
                   "paper/attention_is_all_you_need.txt"])


if __name__ == "__main__":
    main()
