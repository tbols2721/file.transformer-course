"""Paired seed study of the chapter's MoE balance loss on the paper text, CPU."""
import importlib
import statistics
import torch
from rt5_common import parser, begin, finish, ROOT


def main(argv=None):
    args = parser(35).parse_args(argv)
    begin(args)
    if args.device != "cpu":
        raise ValueError("Chapter 35's teaching MoE uses CPU statistics; use --device cpu")
    m = importlib.import_module("19_moe_rag_agents")
    text = m.load_text(str(ROOT / "paper/attention_is_all_you_need.txt"))
    tok = m.CharTokenizer(sorted(set(text)))
    train, val = m.split_data(tok.encode(text))  # (N_train,), (N_val,)
    steps, block, batch = (2, 8, 2) if args.smoke else (100, 32, 8)
    rows = []
    for seed in ((0,) if args.smoke else (0, 1, 2)):
        for alpha in (0.0, 0.01):
            torch.manual_seed(seed)
            model = m.make_model(tok.vocab_size, d_ff=88, max_seq_len=block,
                                 moe=dict(E=4, k=1, d_ff=88, alpha=alpha))
            result = m.train_lm(model, train, val, steps, block=block, batch=batch,
                                eval_every=steps, log=False)
            fractions = m.routing_fractions(model, val, block, batch, n_batches=4)
            rows.append(dict(seed=seed, alpha=alpha, val=result["val"],
                             max_share=max(max(f) for f in fractions), fractions=fractions,
                             history=result["hist"]))
    lines = [f"CPU paper-text MoE E=4 top1 d=128 L=4 expert_ff=88 steps={steps} B={batch} T={block}",
             "seed alpha val_nats max_routed_share"]
    for r in rows:
        lines.append(f"{r['seed']} {r['alpha']:.2f} {r['val']:.6f} {r['max_share']:.4f}")
    gaps = [rows[i+1]["val"] - rows[i]["val"] for i in range(0, len(rows), 2)]
    lines.append(f"paired_val_delta_mean={statistics.mean(gaps):+.6f} (alpha0.01-minus-alpha0)")
    return finish(args, dict(rows=rows, deltas=gaps), "\n".join(lines),
                  ["code/19_moe_rag_agents.py", "code/lab_gpt/my_gpt.py", "code/lab_gpt/train_gpt.py",
                   "paper/attention_is_all_you_need.txt"])


if __name__ == "__main__":
    main()
