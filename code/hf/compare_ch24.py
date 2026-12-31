"""Bounded CPU comparisons using Ch24's real loops and cached base/SFT states."""
from copy import deepcopy
import json
import time

import numpy as np
import torch
from build_sft_dataset import ROOT, build_preferences, build_sft, ch24_cache, chapter24, output_dir


def main(argv=None):
    out = output_dir(argv)
    old = chapter24()
    corpus = old.build_corpus(np.random.default_rng(0), 400_000)
    tok = old.ChatTokenizer(sorted(set(corpus)))
    cfg = old.GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
                        n_kv_heads=2, d_ff=352, max_seq_len=64)
    sft = old.GPT(cfg)
    sft.load_state_dict(torch.load(ch24_cache() / "sft.pt", map_location="cpu", weights_only=True))
    ref = deepcopy(sft).eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    heldout = build_sft(32, seed=99)["digits"]
    output = []
    def record(name, model, steps, seconds):
        acc = old.chat_accuracy(model, tok, heldout)
        row = dict(mode=name, steps=steps, seconds=seconds, accuracy=acc,
                   correct=round(acc * len(heldout)), total=len(heldout), params=model.num_params())
        output.append(row)
        print("RESULT", json.dumps(row, sort_keys=True))
    record("hand-SFT-cached", sft, 150, None)
    prefs = build_preferences(ch24_cache())
    pairs, lengths = [], []
    for row in prefs:
        if row["split"] == "train":
            pairs.append((tok.encode_chat(row["prompt"], row["chosen"]),
                          tok.encode_chat(row["prompt"], row["rejected"])))
            lengths.append(len(tok.encode_chat(row["prompt"])))
    dpo = deepcopy(sft)
    start = time.perf_counter()
    old.train_dpo(dpo, ref, tok, pairs, lengths, steps=10, batch=8, beta=.2, lr=5e-6,
                  rng=np.random.default_rng(7), per_token=False)
    record("hand-DPO-sequence-sum", dpo, 10, time.perf_counter() - start)
    policy = deepcopy(sft)
    def checker(seqs, texts, lists):
        return [float(old.is_correct(xs, text)) for xs, text in zip(lists, texts)]
    torch.manual_seed(0)
    start = time.perf_counter()
    old.rl_train(policy, ref, tok, checker, build_sft(32)["digits"], steps=4, B=2, G=4,
                 beta=.2, lr=5e-6, rng=np.random.default_rng(6), label="hand-RLVR")
    record("hand-RLVR-REINFORCE", policy, 4, time.perf_counter() - start)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ch24-comparison.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
