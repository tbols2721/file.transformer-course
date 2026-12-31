"""Chapter 46: reuse Chapter 24's data and preserve its sampled preferences."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, concatenate_datasets, interleave_datasets, load_dataset, load_from_disk

ROOT = Path(__file__).resolve().parents[2]  # code/hf/x.py -> repo root


def chapter24():
    spec = importlib.util.spec_from_file_location("post_training", ROOT / "code/16_post_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ch24_cache():
    """Chapter 24 sample cache: the reader's bootstrap (--cache work/chapters/ch46/ch24) first, then runs/46/ch24."""
    for path in (ROOT / "work/chapters/ch46/ch24", ROOT / "runs/46/ch24"):
        if (path / "pref_samples.pt").exists():
            return path
    return ROOT / "work/chapters/ch46/ch24"


def preferences_dir(root=ROOT):
    """Saved preference dataset for DPO: the reader's own build first, then the tracked author copy.

    main() saves the reader's under work/chapters/ch46/preferences (the default --out).
    """
    mine = Path(root) / "work/chapters/ch46/preferences"
    return mine if (mine / "dataset_info.json").exists() else Path(root) / "runs/46/preferences"


def build_sft(n=256, seed=1):
    old = chapter24()
    rng = np.random.default_rng(seed)
    lists = [old.random_list(rng) for _ in range(n)]
    return Dataset.from_list([dict(prompt=old.sort_prompt(xs), completion=old.sort_answer(xs), digits=xs)
                              for xs in lists])


def build_preferences(cache):
    """Use the ACTUAL sampled answers, lazy-rater labels, and prompt split of Ch24."""
    import torch
    old = chapter24()
    corpus = old.build_corpus(np.random.default_rng(0), 400_000)
    tok = old.ChatTokenizer(sorted(set(corpus)))
    rng = np.random.default_rng(3)
    lists = [old.random_list(rng) for _ in range(1536)]
    samples = torch.load(Path(cache) / "pref_samples.pt", map_location="cpu", weights_only=True)
    rows = []
    for index, (xs, group) in enumerate(zip(lists, samples)):
        texts = [old.completion_text(tok, completion) for _, completion in group]
        ratings = [old.is_sorted_text(text) for text in texts]
        for a in range(len(texts)):
            for b in range(a + 1, len(texts)):
                if ratings[a] == ratings[b]:
                    continue
                winner, loser = (a, b) if ratings[a] else (b, a)
                rows.append(dict(prompt=old.sort_prompt(xs), chosen=texts[winner], rejected=texts[loser],
                                 prompt_index=index, split="train" if index < int(.8 * len(lists)) else "test"))
    return Dataset.from_list(rows)


DEFAULT_OUT = ROOT / "work/chapters/ch46"  # the reader's folder; runs/46 holds the author's records


def output_dir(argv=None):
    """Folder for a Chapter 46 script's files: --out, else the reader's chapter folder."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_known_args(argv)[0].out


def main(argv=None):
    out = output_dir(argv)
    out.mkdir(parents=True, exist_ok=True)
    ds = build_sft()
    ds.save_to_disk(str(out / "sft"))
    ds.to_json(str(out / "sft.jsonl"))
    mapped = ds.map(lambda row: {"n_digits": len(row["digits"])})
    kept = mapped.filter(lambda row: row["n_digits"] == 3)
    shard = ds.shard(num_shards=4, index=0)
    restored = load_from_disk(str(out / "sft"))
    streamed = load_dataset("json", data_files=str(out / "sft.jsonl"), split="train", streaming=True,
                            cache_dir=str(out / "datasets-cache"))
    print("rows", len(ds), "first", ds[0])
    print("filter length=3", len(kept), "shard", len(shard))
    print("concat", len(concatenate_datasets([ds, ds])), "interleave", len(interleave_datasets([ds, ds])))
    print("storage", type(restored.data).__name__, "cache files", len(restored.cache_files))
    print("stream class", type(streamed).__name__, "first equal", next(iter(streamed)) == ds[0])
    restored.set_format("torch", columns=["digits"])
    print("torch digits", restored[0]["digits"].tolist())  # (list_length,)
    # A mapping in /proc proves that the Arrow file is mapped into this process.
    maps = Path("/proc/self/maps").read_text().splitlines()
    print("Arrow mappings", sum(str((out / "sft").resolve()) + "/" in line and ".arrow" in line for line in maps))
    cache = ch24_cache()
    if (cache / "pref_samples.pt").exists():
        pref = build_preferences(cache)
        pref.save_to_disk(str(out / "preferences"))
        print("preferences", len(pref), "train", len(pref.filter(lambda r: r["split"] == "train")))
        print("preference first", pref[0])
        train_text = {r["prompt"] for r in pref if r["split"] == "train"}
        test_text = {r["prompt"] for r in pref if r["split"] == "test"}
        print("original split duplicate prompt strings", len(train_text & test_text))


if __name__ == "__main__":
    main()
