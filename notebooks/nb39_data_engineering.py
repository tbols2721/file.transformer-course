# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 39: A pre-training data pipeline on a corpus you can read in one screen
#
# Companion to [Chapter 39: Data engineering for pre-training](../tutorial/39_data_engineering.md).
# The functions come from `code/data/`: `clean_text`, `language_ok` and `digest` from `clean.py`; `shingles`,
# `jaccard` and `MinHashLSH` from `dedup_minhash.py`; `write_shards` from `tokenize_shards.py`; `ShardLoader` from
# `loader.py`. The chapter's scripts read and write `work/chapters/ch39/`; this notebook never touches that folder.
# It calls the same functions on a tiny corpus defined in a cell and writes every file to a temporary directory
# that is deleted at the end.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the documents of the corpus: add contact details, duplicates, near duplicates, another language
# - the near-duplicate threshold and the MinHash signature size and band layout
# - the tokenizer's vocabulary size
# - the shard size, the loader's window length and batch size
#
# **Run time:** about 5 seconds on a laptop CPU. No network: the fastText language model of the chapter is not
# used; the script's ASCII-letter fallback runs instead (section 3 says what that means).
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line, and a *Predict first* prompt. Write your prediction down, run the cell, then read
# *What to notice*.

# %% [markdown]
# ## 0. Set up
#
# The scripts in `code/data/` import each other by plain name (`from clean import read_jsonl`), so we put that
# folder on the import path. `tempfile.mkdtemp()` makes a fresh, empty scratch directory.
#
# *Say it aloud:* "Every file this notebook writes goes under `TMP`, never under `work/` or `runs/`."

# %%
import sys
sys.path.insert(0, "../code/data")
sys.path.insert(0, ".")
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

from clean import clean_text, digest, language_ok
from dedup_minhash import MinHashLSH, jaccard, shingles
from loader import ShardLoader
from tokenize_shards import write_shards

TMP = Path(tempfile.mkdtemp(prefix="nb39_"))
T_START = time.time()
print("scratch directory:", TMP)

# %% [markdown]
# ## 1. A corpus small enough to read
#
# Each document is a dictionary with an `id` and a `text`, the same shape as one line of the chapter's
# `raw_train.jsonl`. The corpus below hides every problem the chapter's pipeline handles: contact details, an exact
# copy, a near copy with one word changed, a French article, very short lines, and boilerplate ("cookie policy").
#
# *Predict first:* of these eight documents, how many should survive a careful cleaning?

# %%
BASE = ("The Transformer replaces recurrence with attention so that every position can look at every other "
        "position in a single step. Training is parallel across the sequence, which made it possible to use "
        "far more data than recurrent models could digest in the same time on the same hardware budget. "
        "Each layer mixes information between positions with attention and then transforms every position on "
        "its own with a small feed-forward network, and residual connections carry the signal through many "
        "layers without fading, which is why very deep stacks of these layers can still be trained reliably.")
CORPUS = [                                                                       # <- edit me
    {"id": "a", "text": BASE},
    {"id": "b", "text": BASE},                                                   # exact copy of a
    {"id": "c", "text": BASE.replace("far more data", "much more data")},        # near copy of a
    {"id": "d", "text": "Contact the author at alice@example.org or 212-555-1234 for the full experimental "
                        "settings, including the learning-rate schedule and the dropout values."},
    {"id": "e", "text": "Le modèle apprend à prédire le mot suivant à partir de tout le contexte précédent, "
                        "et il le fait très bien quand on lui donne assez de données."},
    {"id": "f", "text": "Menu\nHome\nShort line\nWe use cookies; read our cookie policy before you continue reading."},
    {"id": "g", "text": "Byte-pair encoding builds a vocabulary by repeatedly merging the most frequent adjacent "
                        "pair of symbols, so frequent words become single tokens and rare words split into pieces."},
    {"id": "h", "text": "Ｔｈｅ ﬁrst layer normalises its input; full-width letters and ligatures are folded into "
                        "plain characters by Unicode NFKC normalisation before anything else happens."},
]
for d in CORPUS:
    print(f"{d['id']}: {len(d['text']):4d} chars  {d['text'][:70]!r}")

# %% [markdown]
# ## 2. Cleaning one document at a time
#
# `clean_text(text)` returns the cleaned text and the number of contact-detail replacements. In order it:
# normalises Unicode (NFKC), strips Gutenberg wrappers, collapses whitespace in each line, drops lines shorter than
# 40 characters and boilerplate lines, then replaces email addresses with `[EMAIL]` and one phone format with
# `[PHONE]`.
#
# *Say it aloud:* "Cleaning is a policy: every rule removes something, and some of it may have been useful."
#
# *Predict first:* what will be left of document `f`?

# %%
for d in CORPUS:
    text, n_pii = clean_text(d["text"])
    print(f"{d['id']}: pii={n_pii}  kept {len(text):4d}/{len(d['text']):4d} chars  {text[:90]!r}")

# %% [markdown]
# **What to notice.** Document `d` kept its sentence but its email and phone number became `[EMAIL]` and
# `[PHONE]` (2 replacements). Document `f` is now empty: every line was short or boilerplate. Document `h` lost
# its full-width letters and the `ﬁ` ligature to NFKC: `Ｔｈｅ ﬁrst` became `The first`. That helps for prose
# and could hurt for code or historical text. The pattern pass misses names, addresses and unusual formats, so
# "PII replacements" counts pattern matches; it is not a privacy audit.

# %% [markdown]
# ## 3. Language filter (the fallback heuristic)
#
# The chapter keeps documents that fastText labels English with a score of at least 0.8. That model needs a
# download, so this notebook uses the script's fallback, `language_ok`: the share of letters that are ASCII must
# be at least 0.8. That is a script check, not an English detector.
#
# *Say it aloud:* "`language_ok` asks whether at least 80 % of the letters are plain ASCII."
#
# *Predict first:* will the French document `e` pass this heuristic?

# %%
for d in CORPUS:
    text, _ = clean_text(d["text"])
    letters = [c for c in text if c.isalpha()]
    share = sum(c.isascii() for c in letters) / len(letters) if letters else 0.0
    print(f"{d['id']}: ASCII-letter share {share:.3f} -> language_ok = {language_ok(text)}")

# %% [markdown]
# **What to notice.** French passes: most French letters are ASCII, only the accented ones are not. The chapter
# says the same ("the ASCII-letter heuristic fallback admits French") and uses fastText for the real run. Only
# the empty document fails.

# %% [markdown]
# ## 4. Exact duplicates: SHA-256 of the cleaned text
#
# `digest(text)` is the SHA-256 hash of the text's UTF-8 bytes. Equal texts give equal hashes; change one character
# and the hash changes completely. Hashing *after* cleaning means two copies that differ only in whitespace or
# Unicode form also count as equal.
#
# *Say it aloud:* "Same hash, same cleaned text: keep the first, drop the rest."
#
# *Predict first:* does document `c` (one phrase changed) have the same hash as `a`?

# %%
cleaned = {d["id"]: clean_text(d["text"])[0] for d in CORPUS}
for i in "abc":
    print(f"{i}: {digest(cleaned[i])[:16]}...")
print("a == b:", digest(cleaned["a"]) == digest(cleaned["b"]), "   a == c:", digest(cleaned["a"]) == digest(cleaned["c"]))

# %% [markdown]
# **What to notice.** `a` and `b` share a hash; `c` does not, although a reader would call it the same document.
# Exact hashing cannot see near copies. That is the next section's job.

# %% [markdown]
# ## 5. Near duplicates: shingles, Jaccard, MinHash
#
# A *shingle* is a run of 5 consecutive words. A document becomes the set of its shingles. The Jaccard similarity
# of two sets is |shared| / |all distinct|. Changing one word removes up to 5 shingles (every shingle that
# contained it) and adds up to 5 new ones.
#
# *Say it aloud:* "Jaccard = size of the intersection divided by size of the union."
#
# *Predict first:* `a` has about 100 words, and `c` changes one of them ("far" becomes "much"). Is their Jaccard
# similarity above or below the 0.85 threshold?

# %%
sa, sc, sg = shingles(cleaned["a"]), shingles(cleaned["c"]), shingles(cleaned["g"])
print(f"a: {len(sa)} shingles; c: {len(sc)}; shared {len(sa & sc)}; union {len(sa | sc)}")
print(f"Jaccard(a, c) = {jaccard(sa, sc):.3f}")
print(f"Jaccard(a, g) = {jaccard(sa, sg):.3f}   (an unrelated document)")
print("two shingles of a:", sorted(sa)[:2])

# %% [markdown]
# **What to notice.** `a` and `c` are well above 0.85; `a` and `g` share nothing. Computing exact Jaccard for every
# pair of N documents costs N^2 comparisons, which is impossible for millions of documents. MinHash makes a short
# *signature* per document such that the share of equal signature entries estimates Jaccard.
#
# *Say it aloud:* "The chance that two sets have the same minimum hash equals their Jaccard similarity."
#
# *Predict first:* with a signature of 128 entries, how close will the estimate be to the exact value?

# %%
SIG_SIZE = 128                           # <- edit me (must be divisible by ROWS)
mh = MinHashLSH(size=SIG_SIZE, rows=4)
sig_a, sig_c, sig_g = mh.signature(sa), mh.signature(sc), mh.signature(sg)
est = lambda x, y: sum(p == q for p, q in zip(x, y)) / SIG_SIZE
print(f"(a, c): exact {jaccard(sa, sc):.3f}, MinHash estimate {est(sig_a, sig_c):.3f}")
print(f"(a, g): exact {jaccard(sa, sg):.3f}, MinHash estimate {est(sig_a, sig_g):.3f}")

# %% [markdown]
# **What to notice.** The estimates land near the exact values but need not equal them: they are an average of
# 128 yes/no matches, so they carry sampling noise. More entries cost more but reduce the noise.
#
# **Banding (LSH).** To avoid comparing every pair, the signature is cut into `b` bands of `r` rows. Two documents
# become *candidates* if all `r` entries of any one band match. A pair with similarity `s` becomes a candidate with
# probability `1 - (1 - s^r)^b`. Only candidates get the exact Jaccard check.
#
# *Predict first:* with the script's default (32 entries, r = 4, so b = 8), what is the candidate probability at
# s = 0.5 and at s = 0.85?

# %%
ROWS, BANDS = 4, 8                       # <- edit me
ss = np.linspace(0, 1, 101)
for s in [0.5, 0.85, 1.0]:
    print(f"s = {s:.2f}: candidate probability {1 - (1 - s ** ROWS) ** BANDS:.4f}")
import matplotlib.pyplot as plt
# %matplotlib inline
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(ss, 1 - (1 - ss ** ROWS) ** BANDS); ax.axvline(0.85, ls="--", c="gray")
ax.set(xlabel="Jaccard similarity s", ylabel="P(candidate)", title=f"r = {ROWS}, b = {BANDS}"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The curve is an S: dissimilar pairs (0.5) are candidates 40 % of the time, near copies (0.85)
# 99.7 % of the time. These match the chapter's printed values. Candidates are then confirmed by exact Jaccard, so a
# false candidate costs time, not correctness.

# %% [markdown]
# ## 6. The whole cleaning pass, as `clean.py` runs it
#
# This loop applies the same steps in the same order as `clean.py`'s `main()`, with the same counter names: clean,
# drop empty, language filter, exact hash, near-duplicate check with `MinHashLSH().duplicate(text, id)`, keep.
#
# *Say it aloud:* "Each rule either drops the document and counts why, or passes it to the next rule."
#
# *Predict first:* which documents are kept, and why is each other one dropped?

# %%
THRESHOLD = 0.85                         # <- edit me: near-duplicate Jaccard threshold
counts, seen, near, kept = {}, set(), MinHashLSH(threshold=THRESHOLD), []
bump = lambda k: counts.__setitem__(k, counts.get(k, 0) + 1)
for d in CORPUS:
    bump("before_documents")
    text, pii = clean_text(d["text"]); counts["pii_replacements"] = counts.get("pii_replacements", 0) + pii
    if not text:
        bump("empty_removed"); print(f"{d['id']}: dropped, empty after cleaning"); continue
    if not language_ok(text):
        bump("language_removed"); print(f"{d['id']}: dropped, language filter"); continue
    h = digest(text)
    if h in seen:
        bump("exact_removed"); print(f"{d['id']}: dropped, exact duplicate"); continue
    seen.add(h)
    match = near.duplicate(text, d["id"])
    if match is not None:
        bump("near_removed"); print(f"{d['id']}: dropped, near duplicate of {match}"); continue
    kept.append({"id": d["id"], "text": text}); bump("after_documents")
    print(f"{d['id']}: kept")
print("\ncounts:", json.dumps(counts, sort_keys=True))

# %% [markdown]
# **What to notice.** `b` falls to the exact hash, `c` to the near-duplicate check (it matched `a`), `f` was empty.
# The French document `e` is kept, because the fallback heuristic cannot reject it. Every removal is counted under
# its reason, so the cleaning report says what the policy did.

# %% [markdown]
# ## 7. A tokenizer, then token shards
#
# The chapter trains a SentencePiece BPE tokenizer on the cleaned training text (`train_tokenizer.py`). We train
# one here with the same options, but on the paper's text (our corpus is too small to fill a vocabulary) and with a
# small vocabulary, writing the model to `TMP`.
#
# Then `write_shards(documents, out, split, model, workers, shard_tokens)` encodes each document, appends the end-
# of-document id (EOS = 2), and writes the ids as 2-byte integers into binary files of at most `shard_tokens`
# tokens, plus a JSON index that records every document's shard, offset and length.
#
# *Say it aloud:* "A shard is a flat file of uint16 token ids; the index says where each document starts."
#
# *Predict first:* with 2 bytes per token, how many bytes does a shard of 100 tokens take?

# %%
VOCAB = 400                              # <- edit me
SHARD_TOKENS = 500                       # <- edit me: tiny, so that we get several shards
paper = Path("../paper/attention_is_all_you_need.txt").read_text(encoding="utf-8")
(TMP / "tok_train.txt").write_text("\n".join(l for l in paper.splitlines() if l.strip()))
spm.SentencePieceTrainer.train(input=str(TMP / "tok_train.txt"), model_prefix=str(TMP / "bpe"),
    vocab_size=VOCAB, model_type="bpe", character_coverage=1.0, byte_fallback=True,
    normalization_rule_name="identity", num_threads=4, shuffle_input_sentence=False,
    input_sentence_size=0, max_sentence_length=16000, pad_id=0, bos_id=1, eos_id=2, unk_id=3, minloglevel=2)
sp = spm.SentencePieceProcessor(model_file=str(TMP / "bpe.model"))
print("vocab", sp.vocab_size(), " pieces of kept[0]:", sp.encode(kept[0]["text"], out_type=str)[:12])

manifest = write_shards(iter(kept), TMP / "shards", "train", TMP / "bpe.model", workers=1, shard_tokens=SHARD_TOKENS)
for f in manifest["files"]:
    print(f"  {f['name']}: {f['bytes']} bytes = {f['bytes'] // 2} tokens")
for doc in manifest["documents"]:
    print(f"  document {doc['id']}: shard {doc['shard']}, offset {doc['offset']}, length {doc['length']}")

# %% [markdown]
# **What to notice.** Each file's size is exactly 2 bytes per token. A document is never split: a new shard starts
# when the next document would overflow the current one, so a shard can be larger than `SHARD_TOKENS` when one
# document alone is longer. The index lets you find any document again, which matters for audits and for removing
# a document later.

# %% [markdown]
# ## 8. The loader: random windows that never cross a shard
#
# `ShardLoader(index, block, batch, seed)` opens every shard as a read-only memory map (no copy into RAM) and
# draws random windows of `block + 1` tokens, returning `x` (the first `block`) and `y` (shifted by one), exactly as
# Chapter 19's `get_batch` does. A shard of `n` tokens has `n - block` legal starts; shards are chosen in
# proportion to that count, and no window ever spans two files.
#
# *Say it aloud:* "`y` is `x` shifted by one, and every window lies inside one shard."
#
# *Predict first:* will you see the EOS id (2) inside some windows? What does that mean for the model?

# %%
BLOCK, BATCH = 16, 8                     # <- edit me (BLOCK must be smaller than the smallest useful shard)
loader = ShardLoader(TMP / "shards" / "train.index.json", block=BLOCK, batch=BATCH, seed=0)
print("legal starts per shard:", [int(c) for c in np.diff(np.concatenate([[0], loader.cumulative]))])
x, y = loader.batch_numpy()
print("x shape", x.shape, "dtype", x.dtype, "  shift correct:", bool(np.array_equal(x[:, 1:], y[:, :-1])))
for row in range(BATCH):
    print(f"  row {row}: x = {x[row].tolist()}")
print("windows of this batch containing EOS (id 2):", int((x == 2).any(axis=1).sum()), "of", BATCH)
n_win = n_eos = 0
example = None
for _ in range(50):                      # 50 more batches, to measure how often a window crosses a document end
    xb, _ = loader.batch_numpy()
    for r in range(BATCH):
        n_win += 1
        if (xb[r] == 2).any():
            n_eos += 1
            pos = int(np.where(xb[r] == 2)[0][0])
            if example is None and 4 <= pos <= BLOCK - 5:   # keep one with text on both sides of EOS
                example = xb[r]
print(f"over {n_win} windows: {n_eos} contain EOS ({n_eos / n_win:.1%})")
if example is not None:
    cut = int(np.where(example == 2)[0][0])
    print(f"  one of them as text: {sp.decode(example[:cut].tolist())!r} <EOS> {sp.decode(example[cut + 1:].tolist())!r}")
m = loader.maps[0]
print("memory-mapped shard is writable?", m.flags.writeable)

# %% [markdown]
# **What to notice.** A few percent of the windows contain EOS: a window that starts near the end of one document
# runs into the next document of the same shard (the printed example shows the two texts on either side). The model then sees "end of document" and must learn that what follows is
# unrelated. The chapter's §39.6 discusses this and the alternatives (masking attention across EOS, packing). The
# memory map is read-only, so a bug in the loader cannot corrupt the data.

# %% [markdown]
# ## Try it
#
# **Try it 1.** Change the near-duplicate threshold to 0.95. Predict: is `c` still removed?

# %%
near95 = MinHashLSH(threshold=0.95)
for i in "ac":
    print(i, "-> duplicate of", near95.duplicate(cleaned[i], i))

# %% [markdown]
# *Answer.* No: Jaccard(a, c) from section 5 is below 0.95, so `c` is kept as a separate document. The threshold is
# a policy choice. Too low removes documents that are only similar; too high lets copies through.
#
# **Try it 2.** Put a document with the phone number written as `212.555.1234` and another as `(212) 5551234`.
# Predict which one the pattern catches.

# %%
for t in ["Call 212.555.1234 for the schedule and the dropout settings of the base model.",
          "Call (212) 5551234 for the schedule and the dropout settings of the base model."]:
    print(clean_text(t))

# %% [markdown]
# *Answer.* The first is replaced; the second slips through, because the pattern expects a separator between the
# last two groups of digits. A regex catches formats it was written for, nothing else.
#
# **Try it 3.** With 32 signature entries, compare r = 4, b = 8 with r = 8, b = 4. Predict which layout misses
# more near duplicates at s = 0.85.

# %%
for r, b in [(4, 8), (8, 4), (2, 16)]:
    print(f"r={r}, b={b}: P(candidate) at s=0.5 {1 - (1 - 0.5 ** r) ** b:.3f}, at s=0.85 {1 - (1 - 0.85 ** r) ** b:.3f}")

# %% [markdown]
# *Answer.* More rows per band (r = 8) make a band harder to match: fewer false candidates at 0.5, but more missed
# near duplicates at 0.85. Fewer rows (r = 2) catch almost everything but compare many dissimilar pairs.
#
# **Try it 4.** Set `BLOCK` larger than every shard's length. Predict what `ShardLoader` does.

# %%
try:
    ShardLoader(TMP / "shards" / "train.index.json", block=10_000, batch=2)
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# *Answer.* It refuses: no shard has a legal window, and a loader that silently returned nothing (or windows that
# cross files) would be worse than an error.

# %%
shutil.rmtree(TMP)
print("removed", TMP, "-> exists:", TMP.exists())
print(f"total notebook run time: {time.time() - T_START:.1f} s")
