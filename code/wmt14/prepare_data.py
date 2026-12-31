"""
prepare_data.py -- Download a parallel corpus, train a shared SentencePiece BPE
vocabulary, encode every split to token ids, and measure padding waste.

This is step 1 of Chapter 23 (reproducing the paper's EN->DE experiment).

    python code/wmt14/prepare_data.py --dataset multi30k            # ~1 min, 5 MB
    python code/wmt14/prepare_data.py --dataset wmt14 --vocab_size 37000   # (unverified) ~800 MB download

Output directory (default code/wmt14/data/<dataset>/):
    train.en train.de valid.en valid.de test.en test.de   raw text, one sentence per line
    spm.model spm.vocab                                    the SentencePiece BPE model
    train.pt valid.pt test.pt                              {"src": [[ids]...], "tgt": [[ids]...]}
    stats.json                                             sizes, vocab, lengths, waste

Special ids follow code/transformer.py: PAD=0, BOS=1, EOS=2, UNK=3.
The encoded lists contain NO special tokens; `collate()` adds BOS/EOS/PAD.

The batching helpers (`bucket_batches`, `collate`, `padding_waste`) live here
because train_translation.py, translate.py and the tests all import them.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

PAD, BOS, EOS, UNK = 0, 1, 2, 3

HERE = Path(__file__).resolve().parent

DATASETS = {
    # name: (Hugging Face repo, config, how to read one row)
    "multi30k": ("bentrevett/multi30k", None, lambda r: (r["en"], r["de"])),
    "wmt14": ("wmt/wmt14", "de-en",
              lambda r: (r["translation"]["en"], r["translation"]["de"])),
}
SPLIT_NAMES = {"train": "train", "valid": "validation", "test": "test"}


# ---------------------------------------------------------------------------
# 1. Download and write raw text
# ---------------------------------------------------------------------------
def download(dataset, out_dir, max_train=None):
    """Write <split>.en / <split>.de for train, valid, test. Returns sizes."""
    from datasets import load_dataset  # imported here so tests need no network
    repo, config, read = DATASETS[dataset]
    ds = load_dataset(repo, config) if config else load_dataset(repo)
    sizes = {}
    for split, hf_split in SPLIT_NAMES.items():
        rows = ds[hf_split]
        if split == "train" and max_train:
            rows = rows.select(range(min(max_train, len(rows))))
        en_path, de_path = out_dir / f"{split}.en", out_dir / f"{split}.de"
        n = 0
        with open(en_path, "w", encoding="utf-8") as fe, \
                open(de_path, "w", encoding="utf-8") as fd:
            for r in rows:
                en, de = read(r)
                # one sentence per line; the only normalisation we do is to
                # collapse whitespace (newlines inside a sentence would break
                # the line-per-sentence files)
                en, de = " ".join(en.split()), " ".join(de.split())
                if not en or not de:
                    continue
                fe.write(en + "\n")
                fd.write(de + "\n")
                n += 1
        sizes[split] = n
    return sizes


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


# ---------------------------------------------------------------------------
# 2. Train a shared BPE vocabulary with SentencePiece
# ---------------------------------------------------------------------------
def train_spm(text_files, model_prefix, vocab_size, character_coverage=1.0,
              input_sentence_size=0):
    """One BPE model for BOTH languages ("shared source-target vocabulary",
    paper Sec 5.1). The special ids match code/transformer.py."""
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        input=",".join(str(p) for p in text_files),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=character_coverage,
        pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=UNK,
        pad_piece="<pad>", bos_piece="<s>", eos_piece="</s>", unk_piece="<unk>",
        input_sentence_size=input_sentence_size,   # 0 = use every sentence
        shuffle_input_sentence=True,
        minloglevel=2,                              # quiet
    )
    sp = spm.SentencePieceProcessor(model_file=str(model_prefix) + ".model")
    return sp


def load_spm(path):
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file=str(path))


# ---------------------------------------------------------------------------
# 3. Encode and length-filter
# ---------------------------------------------------------------------------
def encode_split(sp, src_lines, tgt_lines, max_len=None):
    """Encode to ids (no BOS/EOS). If max_len is given, drop pairs where either
    side is longer than max_len tokens (training only). Returns dict + n_dropped."""
    src_ids = sp.encode(src_lines)      # list of lists of ints
    tgt_ids = sp.encode(tgt_lines)
    keep_src, keep_tgt, dropped = [], [], 0
    for s, t in zip(src_ids, tgt_ids):
        if max_len is not None and (len(s) > max_len or len(t) > max_len):
            dropped += 1
            continue
        keep_src.append(s)
        keep_tgt.append(t)
    return {"src": keep_src, "tgt": keep_tgt}, dropped


# ---------------------------------------------------------------------------
# 4. Token-bucketed batching (paper Sec 5.1: "batched together by approximate
#    sequence length ... approximately 25000 source tokens and 25000 target
#    tokens")
# ---------------------------------------------------------------------------
def pair_len(src, tgt):
    """Padded length a pair will occupy: the target gets BOS and EOS."""
    return max(len(src), len(tgt) + 1)


def bucket_batches(src, tgt, max_tokens, rng=None, max_sentences=None):
    """Group sentence indices into batches of similar length.

    Budget rule (same as fairseq's --max-tokens): a batch of n sentences whose
    longest side is L tokens costs n * L padded tokens; we never exceed
    max_tokens. Procedure:
      1. random permutation (so equal-length ties break differently each epoch)
      2. stable sort by length  -> neighbours have similar lengths
      3. walk the sorted list, starting a new batch when the budget would break
      4. shuffle the order of batches (each batch is still homogeneous)
    Returns a list of lists of indices.
    """
    rng = rng or np.random.default_rng(0)
    n = len(src)
    lens = np.array([pair_len(s, t) for s, t in zip(src, tgt)])
    order = rng.permutation(n)
    order = order[np.argsort(lens[order], kind="stable")]
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = max(cur_max, lens[i])
        too_many = max_sentences is not None and len(cur) >= max_sentences
        if cur and ((len(cur) + 1) * L > max_tokens or too_many):
            batches.append(cur)
            cur, cur_max = [], 0
            L = lens[i]
        cur.append(int(i))
        cur_max = L
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def fixed_size_batches(src, tgt, batch_size, rng=None):
    """The naive alternative: random order, a fixed number of sentences per
    batch. Used only to measure how much padding it wastes."""
    rng = rng or np.random.default_rng(0)
    order = rng.permutation(len(src))
    return [order[i:i + batch_size].tolist() for i in range(0, len(src), batch_size)]


def collate(src, tgt, idx, device="cpu"):
    """Pad one batch. Returns
       src_batch (B, S), tgt_in (B, T) = [BOS y1..yn], tgt_out (B, T) = [y1..yn EOS]."""
    S = max(len(src[i]) for i in idx)
    T = max(len(tgt[i]) for i in idx) + 1
    B = len(idx)
    src_b = torch.full((B, S), PAD, dtype=torch.long)
    tgt_in = torch.full((B, T), PAD, dtype=torch.long)
    tgt_out = torch.full((B, T), PAD, dtype=torch.long)
    for b, i in enumerate(idx):
        s, t = src[i], tgt[i]
        src_b[b, :len(s)] = torch.tensor(s)
        tgt_in[b, 0] = BOS
        tgt_in[b, 1:len(t) + 1] = torch.tensor(t)     # shifted right
        tgt_out[b, :len(t)] = torch.tensor(t)
        tgt_out[b, len(t)] = EOS
    return src_b.to(device), tgt_in.to(device), tgt_out.to(device)


def padding_waste(src, tgt, batches):
    """Fraction of the padded tensor cells that are PAD, over all batches,
    counting source and target sides (target includes BOS and EOS)."""
    real = padded = 0
    for idx in batches:
        S = max(len(src[i]) for i in idx)
        T = max(len(tgt[i]) for i in idx) + 1
        real += sum(len(src[i]) + len(tgt[i]) + 1 for i in idx)
        padded += len(idx) * (S + T)
    return 1.0 - real / padded, real, padded


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default="multi30k")
    ap.add_argument("--out", default=None, help="default: code/wmt14/data/<dataset>")
    ap.add_argument("--vocab_size", type=int, default=None,
                    help="default 8000 for multi30k, 37000 for wmt14 (paper Sec 5.1)")
    ap.add_argument("--max_len", type=int, default=100,
                    help="drop TRAINING pairs with a side longer than this many tokens")
    ap.add_argument("--max_train", type=int, default=None,
                    help="use only the first N training pairs (for quick experiments)")
    ap.add_argument("--spm_sentences", type=int, default=0,
                    help="sample this many sentences for SentencePiece training "
                         "(0 = all; use e.g. 2000000 for wmt14 to save RAM/time)")
    ap.add_argument("--max_tokens", type=int, default=4096,
                    help="token budget per batch for the padding-waste measurement")
    args = ap.parse_args()

    vocab_size = args.vocab_size or {"multi30k": 8000, "wmt14": 37000}[args.dataset]
    out_dir = Path(args.out) if args.out else HERE / "data" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"dataset": args.dataset, "vocab_size": vocab_size, "max_len": args.max_len}

    t0 = time.time()
    print(f"[1/4] downloading {args.dataset} ...")
    sizes = download(args.dataset, out_dir, args.max_train)
    print(f"      pairs: {sizes}   ({time.time() - t0:.0f}s)")
    stats["raw_pairs"] = sizes

    t1 = time.time()
    print(f"[2/4] training shared SentencePiece BPE, vocab {vocab_size} ...")
    sp = train_spm([out_dir / "train.en", out_dir / "train.de"], out_dir / "spm",
                   vocab_size, input_sentence_size=args.spm_sentences)
    print(f"      {sp.get_piece_size()} pieces  ({time.time() - t1:.0f}s)")
    for i in range(6):
        print(f"      id {i}: {sp.id_to_piece(i)!r}")

    t2 = time.time()
    print(f"[3/4] encoding ...")
    for split in ["train", "valid", "test"]:
        src = read_lines(out_dir / f"{split}.en")
        tgt = read_lines(out_dir / f"{split}.de")
        data, dropped = encode_split(sp, src, tgt,
                                     max_len=args.max_len if split == "train" else None)
        torch.save(data, out_dir / f"{split}.pt")
        ns = [len(s) for s in data["src"]]
        nt = [len(t) for t in data["tgt"]]
        stats[split] = {"pairs": len(ns), "dropped_too_long": dropped,
                        "src_tokens": int(sum(ns)), "tgt_tokens": int(sum(nt)),
                        "src_mean_len": round(float(np.mean(ns)), 2),
                        "tgt_mean_len": round(float(np.mean(nt)), 2),
                        "src_max_len": int(max(ns)), "tgt_max_len": int(max(nt))}
        print(f"      {split:5s}: {len(ns):>8,d} pairs ({dropped} dropped > {args.max_len}), "
              f"mean len en {np.mean(ns):.1f} / de {np.mean(nt):.1f} tokens, "
              f"max {max(ns)} / {max(nt)}")
    print(f"      ({time.time() - t2:.0f}s)")

    # an example, so the reader sees what the model will see
    ex = read_lines(out_dir / "train.en")[0]
    print(f"      example: {ex!r}")
    print(f"      pieces : {sp.encode(ex, out_type=str)}")
    print(f"      ids    : {sp.encode(ex)}")

    print(f"[4/4] padding waste on train (budget {args.max_tokens} tokens/batch) ...")
    train = torch.load(out_dir / "train.pt")
    rng = np.random.default_rng(0)
    # naive: same average batch size in sentences, random order
    avg_len = np.mean([pair_len(s, t) for s, t in zip(train["src"], train["tgt"])])
    naive_bs = max(1, int(args.max_tokens / avg_len))
    naive = fixed_size_batches(train["src"], train["tgt"], naive_bs, rng)
    bucketed = bucket_batches(train["src"], train["tgt"], args.max_tokens, rng)
    w_naive, real, pad_naive = padding_waste(train["src"], train["tgt"], naive)
    w_bucket, _, pad_bucket = padding_waste(train["src"], train["tgt"], bucketed)
    print(f"      real tokens (src+tgt+eos): {real:,}")
    print(f"      random order, {naive_bs} sentences/batch: {len(naive):>5d} batches, "
          f"{pad_naive:,} cells, waste {w_naive:.1%}")
    print(f"      sorted + token budget      : {len(bucketed):>5d} batches, "
          f"{pad_bucket:,} cells, waste {w_bucket:.1%}")
    stats["padding_waste"] = {"max_tokens": args.max_tokens, "naive_batch_size": naive_bs,
                              "naive": round(w_naive, 4), "naive_batches": len(naive),
                              "bucketed": round(w_bucket, 4), "bucketed_batches": len(bucketed)}
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
