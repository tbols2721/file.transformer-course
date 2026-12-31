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
# # Notebook 14: Byte-pair encoding, one merge at a time
#
# Companion to [Chapter 14: Tokenization from scratch](../tutorial/14_tokenization_from_scratch.md).
# Every function comes from `code/08_bpe_from_scratch.py` (`pretokenize`, `count_words`, `get_pair_counts`,
# `merge_pair`, `BPETokenizer`). The notebook imports them and copies none.
#
# **What you can tinker with** (look for `# <- edit me`)
# - `TEXT`: a short text to train on; every merge is printed with its count
# - the number of merges, or the target vocabulary size
# - new words to encode, traced merge by merge
# - text with literal `</w>` and `<eos>` spellings, to see that data and control tokens stay separate
# - the vocabulary sizes of the size-versus-length sweep on the paper's own text
# - `d_model`, for the embedding-table cost of a vocabulary
#
# **Run time:** about 5 seconds on a laptop CPU. Pure Python; no GPU, no network.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line, and a *Predict first* prompt. Write your prediction down, run the cell, then read
# *What to notice*.

# %% [markdown]
# ## 0. Set up
#
# `load_module` imports `code/08_bpe_from_scratch.py` by its path (a module name may not start with a digit).
# Importing it runs nothing: the script only prints when run from the command line.
#
# *Say it aloud:* "`bpe` is the chapter's tokenizer file, loaded as a module."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import time

import matplotlib.pyplot as plt
from nbhelpers import load_module

bpe = load_module("08_bpe_from_scratch.py")
T_START = time.time()
# %matplotlib inline
print("special tokens (ids 0..3):", bpe.SPECIAL_TOKENS, "  end-of-word marker shown as:", bpe.EOW)

# %% [markdown]
# **What to notice.** Four control tokens always take ids 0 to 3. The end-of-word marker `</w>` marks where a
# word ends, so the tokenizer can tell the `s` at the end of "cats" from the `s` inside "inside".

# %% [markdown]
# ## 1. Split text into chunks
#
# BPE never merges across a space. So the first step, `pretokenize`, cuts the text into alternating *word* chunks
# and *whitespace* chunks. Keeping the whitespace chunks means joining all chunks gives back the exact text.
# `count_words` then counts how often each word occurs; whitespace is not a word.
#
# *Say it aloud:* "`''.join(pretokenize(text)) == text`: the split loses nothing."
#
# *Predict first:* how many distinct words does the text below have?

# %%
TEXT = ("low low low low low lower lower newest newest newest newest newest newest "
        "widest widest widest")       # <- edit me: any short text (this is Chapter 5's toy corpus)
chunks = bpe.pretokenize(TEXT)
print("first 6 chunks:", chunks[:6])
print("join(chunks) == TEXT ->", "".join(chunks) == TEXT)
counts = bpe.count_words(TEXT)
print("word counts:", dict(counts))
print("distinct words:", len(counts), "  word occurrences:", sum(counts.values()))

# %% [markdown]
# **What to notice.** The space `' '` is a chunk of its own. The default text is Chapter 5's toy corpus
# `{low: 5, lower: 2, newest: 6, widest: 3}`, written out as words, so you can check every number against
# Chapter 14.2.

# %% [markdown]
# ## 2. Spell every word as characters, then count adjacent pairs
#
# Each distinct word becomes a tuple of characters plus the marker. `get_pair_counts` counts every adjacent pair,
# weighted by how often the word occurs: one `e s` inside "newest" counts 6 times because "newest" occurs 6 times.
#
# *Say it aloud:* "The count of a pair is the sum over words of (word count) times (times the pair appears in the
# word)."
#
# *Predict first:* which pair is most frequent, and with what count?

# %%
spelled = {bpe.word_to_symbols(w): c for w, c in counts.items()}
for syms, c in spelled.items():
    print(f"  {c} x {' '.join(syms)}")
pairs = bpe.get_pair_counts(spelled)
print("\nthe 6 most frequent pairs:", pairs.most_common(6))

# %% [markdown]
# **What to notice.** Three pairs tie at 9: `e s`, `s t` and `t </w>`, all from "newest" (6) and "widest" (3).
# A tie has to be broken by a rule. This code takes `max(pairs, key=pairs.get)`, which returns the pair it met
# first while scanning the words in order; inside "newest" the scan meets `(e, s)` first.

# %% [markdown]
# ## 3. One merge, by hand
#
# `merge_pair(symbols, pair)` replaces every adjacent `(a, b)` in one word by the single symbol `a + b`. We apply
# the most frequent pair to every word.
#
# *Say it aloud:* "A merge glues the winning pair into one symbol, everywhere it occurs."
#
# *Predict first:* how many symbols does "newest" have after the first merge?

# %%
best = max(pairs, key=pairs.get)
print("winning pair:", best, "count", pairs[best])
after = {bpe.merge_pair(s, best): c for s, c in spelled.items()}
for (before_s, c), after_s in zip(spelled.items(), after):
    print(f"  {' '.join(before_s):22s} -> {' '.join(after_s)}")

# %% [markdown]
# **What to notice.** "newest" went from 7 symbols to 6: `e` and `s` became one symbol `es`. Words without
# the pair are unchanged. That is the whole training step. BPE training is: count pairs, merge the best, repeat.

# %% [markdown]
# ## 4. The training loop, written out with the two primitives
#
# Here is the loop in five lines, using only `get_pair_counts` and `merge_pair`. Afterwards we check that the
# chapter's `BPETokenizer` learns exactly the same merges.
#
# *Say it aloud:* "Repeat `N_MERGES` times: count pairs, take the most frequent, merge it in every word."
#
# *Predict first:* the chapter's table says the six toy merges end with `('n', 'e')`. Will the hand loop agree?

# %%
N_MERGES = 6                            # <- edit me
corpus = dict(spelled)
my_merges = []
for step in range(N_MERGES):
    pc = bpe.get_pair_counts(corpus)
    if not pc:
        print("no pair left: every word is one symbol"); break
    win = max(pc, key=pc.get)
    corpus = {bpe.merge_pair(s, win): c for s, c in corpus.items()}
    my_merges.append(win)
    print(f"merge {step + 1}: {win[0]!r} + {win[1]!r} -> {win[0] + win[1]!r}   (count {pc[win]})")
print("\nwords at the end:", [" ".join(s) for s in corpus])

tok = bpe.BPETokenizer().train_from_counts(dict(counts), n_merges=N_MERGES)
print("\nBPETokenizer merges:", tok.merges)
print("hand loop == BPETokenizer ->", my_merges == tok.merges)

# %% [markdown]
# **What to notice.** The two agree, and the merges match Chapter 14.2's list. Watch merge 3: `est` and `</w>`
# merge into `est</w>`, a token that means "est at the end of a word". After six merges "newest" is just
# `ne w est</w>`.

# %% [markdown]
# ## 5. The vocabulary and its ids
#
# The vocabulary is: 4 special tokens, the base alphabet (every character seen), the marker, then one entry per
# merge in the order learned. A token's id is its position in that list.
#
# *Say it aloud:* "V = special + alphabet + 1 + number of merges."
#
# *Predict first:* how many entries does the toy vocabulary have after 6 merges?

# %%
n_alpha = len(tok) - len(bpe.SPECIAL_TOKENS) - 1 - len(tok.merges)
print(f"V = {len(bpe.SPECIAL_TOKENS)} special + {n_alpha} chars + 1 marker + {len(tok.merges)} merges = {len(tok)}")
for i, t in enumerate(tok.id_to_token):
    print(f"  id {i:2d}: {t!r}")

# %% [markdown]
# **What to notice.** 21 entries, as in the chapter: `low` is id 19 and `est</w>` is id 17. Nothing about an id
# says what it means; the list is the meaning.

# %% [markdown]
# ## 6. Encoding a new word: replay the merges in learned order
#
# To encode a word, spell it out, then repeatedly merge the adjacent pair that was learned *earliest*. Stop when
# no adjacent pair is in the merge list. `encode_word_trace` prints each step.
#
# *Say it aloud:* "At each step, merge the pair with the lowest rank, not the leftmost pair."
#
# *Predict first:* "lowest" never occurs in the training text. How many tokens will it get?

# %%
NEW_WORDS = ["lowest", "slowest", "wider", "zoo"]   # <- edit me
for w in NEW_WORDS:
    print(f"{w!r}:")
    for desc, syms in tok.encode_word_trace(w):
        print(f"    {desc:<24} {' '.join(syms)}")
    ids = tok.encode(w)
    print(f"    ids {ids} -> decode {tok.decode(ids)!r}")

# %% [markdown]
# **What to notice.** "lowest" becomes `low` + `est</w>`: two tokens, ids 19 and 17, even though the word was never
# seen. `(e, s)` merges first although `(l, o)` is further left, because `(e, s)` has rank 0. "zoo" contains `z`,
# which is not in the alphabet; it becomes id 3, `<unk>`, and decoding cannot bring the `z` back. Merges only glue
# symbols already in the alphabet, so no number of merges can fix that.

# %% [markdown]
# ## 7. The round trip, and special tokens
#
# `encode(text)` gives ids; `decode(ids)` gives text. When every character is in the alphabet, decoding gives back
# the exact input, spaces included. `add_special=True` wraps the ids in `<bos>` ... `<eos>`, which is what a
# decoder (Chapter 7) reads and predicts.
#
# *Say it aloud:* "`decode(encode(x)) == x` whenever every character of x was in the training alphabet."
#
# *Predict first:* `tok` was trained from word counts alone. Is the space character in its alphabet? Will the
# round trip of a sentence with spaces succeed?

# %%
SENTENCE = "lowest  newest wider"       # <- edit me (two spaces on purpose)
ids = tok.encode(SENTENCE)
print("tok, trained on word counts only")
print("  ids   :", ids)
print("  decode(encode(x)) == x ->", tok.decode(ids) == SENTENCE, "  ", repr(tok.decode(ids)))

# Same merges, but give the tokenizer the full alphabet of TEXT, space included.
tok_sp = bpe.BPETokenizer().train_from_counts(dict(counts), n_merges=N_MERGES, alphabet=sorted(set(TEXT)))
ids = tok_sp.encode(SENTENCE)
print("\ntok_sp, alphabet = every character of TEXT (space included)")
print("  tokens:", tok_sp.tokenize(SENTENCE))
print("  ids   :", ids)
print("  decode(encode(x)) == x ->", tok_sp.decode(ids) == SENTENCE, "  ", repr(tok_sp.decode(ids)))
wrapped = tok_sp.encode(SENTENCE, add_special=True)
print("\nwith add_special:", wrapped, " -> first id is <bos> =", tok_sp.bos_id, ", last is <eos> =", tok_sp.eos_id)
print("decode skips them:", repr(tok_sp.decode(wrapped)))

# %% [markdown]
# **What to notice.** Word counts contain no spaces, so the first tokenizer has no id for `' '` and every space
# turns into `<unk>`: the round trip fails. Giving it the full alphabet (which `train(text, ...)` does by itself)
# fixes it. Each space is then its own token (a whitespace chunk is never merged), so two spaces come back as two
# spaces. Decoding drops `<bos>` and `<eos>` by default; it keeps `<unk>` visible so you can see what was lost.

# %% [markdown]
# ## 8. Data and control are separate identities
#
# The October 2026 version of the script stores every symbol as a pair: its literal *text*, and a flag saying
# whether it carries the word boundary. A literal `</w>` typed in the text is four data characters; the real
# boundary has empty text and the flag set. Their display labels can look the same, but their ids differ. The same
# holds for a literal `<eos>` in the text versus the control id 2.
#
# *Say it aloud:* "Spelling is not identity: the tokenizer looks up the (text, boundary) pair, never the label."
#
# *Predict first:* train on a text that contains the literal strings `</w>` and `<eos>`. Will the round trip still
# return them exactly?

# %%
TRICKY = "the end </w> is <eos> here </w> </w>"    # <- edit me
tricky_tok = bpe.BPETokenizer().train(TRICKY + " " + TRICKY, vocab_size=40, verbose=6)
ids = tricky_tok.encode(TRICKY)
print("\nlabels:", tricky_tok.tokenize(TRICKY))
print("ids   :", ids)
print("round trip exact ->", tricky_tok.decode(ids) == TRICKY)
print("id of the control <eos>:", tricky_tok.eos_id, "  appears in ids?", tricky_tok.eos_id in ids)
print("id of the real boundary </w>:", tricky_tok.vocab[bpe.EOW])

# %% [markdown]
# **What to notice.** The literal text comes back exactly. The control `<eos>` id never appears in the ids: the
# typed `<eos>` is ordinary data. Look at the merges: the literal `</w>` text was merged with the real boundary
# into a token whose label reads `</w></w>`, one data part and one boundary part. The primer
# [Raw text, control identity and exact round trips](../tutorial/00_primer_tokenizer_text_contract.md) traces this slowly.

# %% [markdown]
# ## 9. Vocabulary size versus sequence length, on the paper's own text
#
# More merges mean longer tokens, so fewer tokens per text. We train once on the raw paper text
# (`paper/attention_is_all_you_need.txt`) up to a vocabulary of 1,000, then use `truncated(k)`, which keeps only
# the first k merges. That is valid because merge k never depends on later merges. Each smaller tokenizer encodes
# the whitespace-normalised text, exactly as the chapter's table does.
#
# *Say it aloud:* "chars per token = characters divided by tokens; it rises as the vocabulary grows."
#
# *Predict first:* going from 128 to 1,000 entries, does the token count fall by more or less than half?

# %%
VOCAB_SIZES = [128, 200, 300, 500, 1000]    # <- edit me (largest is the training target)
raw = bpe.load_paper()
text = bpe.normalize_ws(raw)
t0 = time.time()
paper_tok = bpe.BPETokenizer().train(raw, vocab_size=max(VOCAB_SIZES))
print(f"trained {len(paper_tok.merges)} merges in {time.time() - t0:.1f} s; characters in the text: {len(text):,}")
n_base = len(paper_tok) - len(paper_tok.merges)
rows = []
for V in VOCAB_SIZES:
    t = paper_tok.truncated(V - n_base)
    n_tok = len(t.encode(text))
    rows.append((len(t), n_tok))
    print(f"  vocab {len(t):5d}: {n_tok:6,} tokens, {len(text) / n_tok:.2f} chars/token, round trip {t.decode(t.encode(text)) == text}")
print(f"tokens at {rows[-1][0]} / tokens at {rows[0][0]} = {rows[-1][1] / rows[0][1]:.2f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-")
ax.set(xlabel="vocabulary size", ylabel="tokens for the paper text", title="more merges -> shorter sequences")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The counts match Chapter 14.1's table row for row. Going from 128 to 1,000 entries cuts the
# sequence to about half (the printed ratio); the first few hundred merges buy the most. The round trip holds at every size,
# because the training text's characters are all in the alphabet. (Whether that stays true on text the tokenizer
# never saw is the chapter's 🔬 experiment; run it there.)

# %% [markdown]
# ## 10. What a vocabulary costs the model
#
# The model's embedding table has one row of `d_model` numbers per token, so it has `V * d_model` parameters. The
# output layer has the same shape (tied to it in the paper). Shorter sequences are not free.
#
# *Say it aloud:* "Embedding parameters = V times d_model."
#
# *Predict first:* with the paper's V = 37,000 and d_model = 512, how many million parameters is the table?

# %%
D_MODEL = 512                           # <- edit me
for V in [r[0] for r in rows] + [37000, 50257]:
    print(f"  V = {V:6,}: embedding table {V * D_MODEL:12,} parameters")

# %% [markdown]
# **What to notice.** At V = 37,000 the table holds 18,944,000 parameters, 30 % of the paper's base model
# (Chapter 14.8). Vocabulary size trades sequence length (attention cost, section 9) against table size.

# %% [markdown]
# ## Try it
#
# **Try it 1.** Add the word `zoo` to `TEXT` in section 1 and rerun from there. Predict: does "zoo" still decode to
# `<unk>oo`? The answer cell trains a fresh tokenizer with and without it.

# %%
for extra in ["", " zoo"]:
    t = bpe.BPETokenizer().train_from_counts(dict(bpe.count_words(TEXT + extra)), n_merges=6)
    print(f"TEXT{extra!r:8s}: encode('zoo') = {t.encode('zoo')} -> {t.decode(t.encode('zoo'))!r}")

# %% [markdown]
# *Answer.* Once `z` is in the training text it is in the alphabet, gets its own id, and the round trip works.
# `<unk>` comes only from characters the tokenizer never saw.
#
# **Try it 2.** Ask `train` for a vocabulary smaller than the base vocabulary (special + alphabet + marker).
# Predict what happens.

# %%
try:
    bpe.BPETokenizer().train(TEXT, vocab_size=5)
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# *Answer.* It refuses: the base vocabulary cannot shrink, because every character must have an id for exact
# decoding.
#
# **Try it 3.** Ask for 100 merges on the toy text. Predict: how many does it learn before it runs out of pairs?

# %%
t = bpe.BPETokenizer().train_from_counts(dict(counts), n_merges=100)
print("merges learned:", len(t.merges), "  every word is now one token:", t.training_segmentation)

# %% [markdown]
# *Answer.* Training stops when every distinct word is a single symbol; there is no pair left to count. At that
# point BPE *is* a word tokenizer. The paper text reaches that point after 4,889 merges (Chapter 14.2).
#
# **Try it 4.** The tie-break rule picks the pair seen first. Take the corpus `{"ab": 3, "ba": 3}`: the pairs
# `(a, b)` and `(b, a)` both have count 3. Train one merge, then swap the order of the two words. Predict: does the
# first merge change? (Reordering the toy corpus would not show it: every toy tie happens inside one word.)

# %%
for corpus_order in [{"ab": 3, "ba": 3}, {"ba": 3, "ab": 3}]:
    t = bpe.BPETokenizer().train_from_counts(corpus_order, n_merges=1)
    print(f"{list(corpus_order)} -> first merge {t.merges[0]}")

# %% [markdown]
# *Answer.* Yes. With equal counts, the pair met first in the scan wins, so the word order decides. Ties are the
# one place where two correct BPE implementations can disagree.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
