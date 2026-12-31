# Chapter 14: Tokenization from scratch

> **Level:** 201. Assumes Chapters 2, 4, 5.
> **Goal:** Implement byte-pair encoding (BPE) yourself (training, encoding, decoding), check it against the toy example of Chapter 5.2, understand byte-level BPE (GPT-2), WordPiece (BERT) and Unigram (SentencePiece) well enough to read any tokenizer's output, and know how the tokenizer's choices change the model that sits on top of it.
> **Code:** `code/08_bpe_from_scratch.py` (importable; run it to print every number below; `--figures` writes the figure) and `code/test_bpe.py`. · notebook: [notebooks/nb14_tokenization.ipynb](../notebooks/nb14_tokenization.ipynb)

---

Chapter 5.2 gave you the idea of BPE in one table. Chapter 11.3 showed you a tokenizer as a black box: `tok(text)` in, `input_ids` out. This chapter opens the box. Every number in it is printed by

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/08_bpe_from_scratch.py
```

which runs in 8–12 s on CPU (we measured 8.3 s and 11.7 s on two runs).

### 🧠 Think: the question behind this chapter

Can more subword merges make sequences shorter without hiding information the tokenizer has lost? [Sennrich, Haddow and Birch](../paper/explainers/sennrich_bpe_1508.07909.md) asked this for translation of rare words: a fixed word vocabulary turned every unfamiliar word into `<unk>`. Subwords rebuild an unfamiliar word from familiar pieces, but a tokenizer whose base alphabet is "the characters seen in training" still cannot spell a character it never saw. So the researcher must measure two things together: how short the sequences get (compression) and whether the text survives encode-then-decode unchanged (fidelity).

Predict two things about held-out text (text the tokenizer was not trained on) as the vocabulary grows from 128 to 1,000 entries: (a) does the number of `<unk>` tokens fall along with the token count, or stay the same? (b) does the token count fall by more or less than a quarter? Prediction: ____ (write it in your log before continuing). The 🔬 Do block after §14.8 measures both; §14.4 and §14.5 explain the mechanism once you have committed.

For a complete line-by-line Python construction route, use the separate [eight-part byte-level tokenizer builder](00_tokenizer_build_1_text_and_bytes.md) and its [offline trace lab](../interactive/tokenizer-lab/tokenizer-lab.html). It teaches a different byte-based design; the character/EOW implementation and its control contract remain the subject of this chapter.

## 14.1 Why tokenization matters

A Transformer never sees text. It sees a sequence of integers in $[0, V)$, where $V$ is the **vocabulary size**, and it looks each one up in an embedding table of shape $(V, d_\text{model})$ (Chapter 7.3). The tokenizer decides what those integers mean. Two things follow from that choice.

**Sequence length versus vocabulary size.** A character tokenizer has a tiny $V$ but produces long sequences; a word tokenizer has a huge $V$ and short sequences. Length matters because self-attention costs $O(T^2 \cdot d)$ per layer (Chapter 8, complexity table): halving the token count cuts the $T^2$ part of attention compute by four. Vocabulary size matters because the embedding table and the output softmax both scale with $V$ (§14.8).

**The unknown-word problem.** A word tokenizer can only emit IDs for words it saw during training. Everything else becomes `<unk>`, and the model then has no information at all about that word. Subword tokenizers fall back to smaller pieces instead; a byte-level tokenizer (§14.5) can never produce `<unk>`.

We measured the trade-off on the paper's own text, `paper/attention_is_all_you_need.txt`. The file is a PDF-to-text dump with heavy indentation (61,688 characters). We collapse every run of whitespace to one space before counting, which leaves **39,652 characters**, **6,167 word occurrences** and **2,230 distinct words**, over an alphabet of 104 distinct characters. A word tokenizer must also emit something for the spaces between words if it is to reproduce the text, so the honest "word-level" count is words plus spaces: 12,333 tokens.

| Tokenizer | Vocabulary size | Tokens for the paper text | Characters per token |
|---|---|---|---|
| one token per character | 104 | 39,652 | 1.00 |
| one token per word or space | 2,230 words | 12,333 | 3.22 |
| our BPE | 128 | 37,897 | 1.05 |
| our BPE | 200 | 30,049 | 1.32 |
| our BPE | 300 | 26,334 | 1.51 |
| our BPE | 500 | 22,776 | 1.74 |
| our BPE | 1,000 | 18,889 | 2.10 |
| our BPE | 2,000 | 15,786 | 2.51 |
| our BPE | 4,000 | 13,333 | 2.97 |
| our BPE, all 4,889 merges | 5,000 | 12,333 | 3.22 |

The vocabulary size column counts everything: 4 special tokens, the 106 characters of the raw file (the normalized text's 104 plus `\n` and a form feed), one end-of-word marker, and one entry per learned merge. The last row is the limit of BPE: once every distinct word has been merged into a single token (that happens after 4,889 merges on this corpus) BPE *is* the word tokenizer, and it produces exactly the word-level count, 12,333.

![BPE compression curve: tokens for the paper text versus vocabulary size](figures/bpe_compression_curve.png)

Read the curve from left to right: the first few hundred merges buy the most. Going from the 111 base tokens (4 special + 106 characters + the marker) to a vocabulary of 1,000 cuts the sequence by more than half (39,652 to 18,889); the next 4,000 vocabulary entries only cut it by another third. Real systems sit far to the right of this plot: the paper used about 37,000 tokens (§5.1), GPT-2 uses 50,257 (§14.5), but the shape of the curve is the same.

**Where this leaves the 🧠 question.** This table answers only the compression half, and only on the text the tokenizer was trained on, where `<unk>` cannot occur by construction. It rules out nothing about fidelity on *new* text. That needs a split the tokenizer never saw, which is why the 🔬 Do block measures compression and `<unk>` together on a held-out suffix.

A fact to keep in mind for the rest of the chapter: the lower-case word "you" never occurs in the paper's text (only "You" in the title, and case matters to a tokenizer). A word-level tokenizer trained on the paper would turn "attention is all you need" into `attention is all <unk> need`. Our BPE spells it `y` `ou` `</w>` instead, which is at least something the model can work with.

---

## 14.2 The BPE training algorithm, step by step

**Plain words.** Start with every word spelled out as characters. Count how often each pair of adjacent symbols occurs across the corpus. Glue the most frequent pair into one new symbol, everywhere. Repeat until you have as many symbols as you want. The list of glued pairs, in order, is the tokenizer.

**Formal statement.** Let a corpus be a multiset of words $w$ with counts $c(w)$. Represent each word as a sequence of symbols $s_1 s_2 \dots s_n$, initially its characters followed by the marker `</w>`. Define the pair count

$$
N(a, b) = \sum_{w} c(w) \cdot \#\{\, i : s_i = a,\ s_{i+1} = b \text{ in } w \,\}.
$$

At each step pick $(a^{\star}, b^{\star}) = \arg\max_{(a,b)} N(a,b)$, replace every adjacent occurrence of $a^{\star} b^{\star}$ by the new symbol $a^{\star} b^{\star}$ (concatenation) in every word, and append $(a^{\star}, b^{\star})$ to the merge list. Stop after $k$ merges. The vocabulary is the special tokens, the base alphabet, the marker, and the $k$ merged symbols, so

$$
V = |\text{special}| + |\text{alphabet}| + 1 + k .
$$

This is the algorithm of Sennrich, Haddow and Birch, reference [31] in the paper ("Neural machine translation of rare words with subword units"), which the paper applies to its English–German data (§5.1: "byte-pair encoding [3], which has a shared source-target vocabulary of about 37000 tokens"; the citation there is to Britz et al. 2017, reference [3], whose setup the authors reused).

### Reproducing Chapter 5's toy with our code

Chapter 5.2 worked this by hand on the corpus `{low: 5, lower: 2, newest: 6, widest: 3}`. Our implementation prints, for six merges:

```
merge    1: 'e' + 's' -> 'es'   (count 9)
merge    2: 'es' + 't' -> 'est'   (count 9)
merge    3: 'est' + '</w>' -> 'est</w>'   (count 9)
merge    4: 'l' + 'o' -> 'lo'   (count 7)
merge    5: 'lo' + 'w' -> 'low'   (count 7)
merge    6: 'n' + 'e' -> 'ne'   (count 6)
learned merges : [('e', 's'), ('es', 't'), ('est', '</w>'), ('l', 'o'), ('lo', 'w'), ('n', 'e')]
Chapter 5 table: [('e', 's'), ('es', 't'), ('est', '</w>'), ('l', 'o'), ('lo', 'w'), ('n', 'e')]
agree?         : True
vocab size     : 21 = 4 special + 10 chars + 1 marker + 6 merges
```

Check merge 1 by hand. The pairs `e s`, `s t` and `t </w>` each occur in "newest" (×6) and "widest" (×3), so all three have count 9. There is a tie. Our code picks the pair that was *seen first* when scanning the corpus in order (`low`, `lower`, `newest`, `widest`): inside "newest" the scan meets `(e, s)` before `(s, t)`. Chapter 5's table made the same choice, so the merge lists agree. Ties are the one place where two BPE implementations can legitimately differ; the minimal Python listing in Sennrich et al.'s paper picks `max(pairs, key=pairs.get)`, which on today's insertion-ordered Python dictionaries is the same first-seen rule (in the Python 2 of 2015 dictionary order was arbitrary), and that is why we use it too. Their released `subword-nmt` tool breaks ties by comparing the pair strings instead: its [`learn_bpe.py`](https://github.com/rsennrich/subword-nmt/blob/master/subword_nmt/learn_bpe.py) picks `max(stats, key=lambda x: (stats[x], x))` (read on 2026-12-08, not run here). Merge 6 below is itself a three-way tie at count 6, between `(n, e)`, `(e, w)` and `(w, est</w>)`.

After merge 3 the counts are `(l, o)` = 7 and `(o, w)` = 7 (both from "low" ×5 and "lower" ×2), again a tie, again broken toward `(l, o)` because "low" is scanned left to right. The resulting 21-entry vocabulary is

```
['<pad>', '<bos>', '<eos>', '<unk>', 'd', 'e', 'i', 'l', 'n', 'o', 'r', 's', 't', 'w', '</w>',
 'es', 'est', 'est</w>', 'lo', 'low', 'ne']
```

IDs are positions in this list: `<pad>` = 0, `<bos>` = 1, `<eos>` = 2, `<unk>` = 3, then the alphabet in sorted order, then `</w>` = 14, then the merges in learned order (`low` = 19, `est</w>` = 17).

### Training on the paper text

Now the same loop on the raw paper file, asking for a vocabulary of 6,000. The first twelve merges, with their counts:

```
merge    1: 'e' + '</w>' -> 'e</w>'   (count 900)
merge    2: 'i' + 'n' -> 'in'   (count 610)
merge    3: 'o' + 'n' -> 'on'   (count 582)
merge    4: 's' + '</w>' -> 's</w>'   (count 564)
merge    5: 'e' + 'n' -> 'en'   (count 545)
merge    6: 't' + 'h' -> 'th'   (count 504)
merge    7: 'e' + 'r' -> 'er'   (count 499)
merge    8: 't' + 'i' -> 'ti'   (count 460)
merge    9: ',' + '</w>' -> ',</w>'   (count 451)
merge   10: 'd' + '</w>' -> 'd</w>'   (count 428)
merge   11: 'a' + 'n' -> 'an'   (count 426)
merge   12: 't' + '</w>' -> 't</w>'   (count 373)
merges learned     : 4,889
final vocab size   : 5,000
training time      : 5.7 s (pure Python, full pair recount every merge)
```

Three things to notice. First, the most frequent pair in English prose is "e at the end of a word": 900 of the 6,167 words end in `e`. Second, the marker `</w>` shows up in four of the first twelve merges; it lets the tokenizer tell a word-final `s` (plural, 564 times) from an `s` in the middle of a word. Third, training stopped at 4,889 merges, short of the requested 5,889 (= 6,000 − 4 − 106 − 1), because at that point every one of the 2,230 distinct words is a single symbol and no pair is left to count. The final vocabulary is 5,000 = 4 + 106 + 1 + 4,889.

Training took 5.7 s on the final run (between 5.6 s and 7.4 s across four runs; the machine is shared). That is with the most naive possible loop, recounting all pairs after every merge. Production implementations keep the pair counts incrementally and index which words contain each pair; they are hundreds of times faster (unverified: no measurement was opened), and they have to be, because the paper's corpus has 4.5 million sentence pairs (§5.1), not 6,167 words.

---

## 14.3 Implementation walk-through: `BPETokenizer`

Read [Raw text, control identity and exact round trips](00_primer_tokenizer_text_contract.md) alongside this section. It traces literal markers slowly and defines the reconstruction contract. The implementation in `code/08_bpe_from_scratch.py` uses only the standard library. We go through its training and inference steps below.

### Constants and the pre-tokenizer

```python
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]   # ids 0, 1, 2, 3 -- always first
EOW = "</w>"                                             # end-of-word marker (Chapter 5.2)

Pair = Tuple[str, str]
Symbols = Tuple[str, ...]


class _Symbol(NamedTuple):
    """A data payload and a boundary flag; display spelling is not identity."""
    text: str
    end: bool = False

    @property
    def label(self) -> str:
        return self.text + (EOW if self.end else "")

    def __add__(self, other: "_Symbol") -> "_Symbol":
        return _Symbol(self.text + other.text, self.end or other.end)


def _word_symbols(word: str) -> Tuple[_Symbol, ...]:
    return tuple(_Symbol(ch) for ch in word) + (_Symbol("", True),)


_CHUNK_RE = re.compile(r"\s+|\S+")


def pretokenize(text: str) -> List[str]:
    """Split text into alternating word / whitespace chunks. ''.join(chunks) == text."""
    return _CHUNK_RE.findall(text)


def is_word(chunk: str) -> bool:
    return not chunk[0].isspace()


def count_words(text: str) -> Counter:
    """Word -> number of occurrences. Whitespace chunks are not words."""
    return Counter(c for c in pretokenize(text) if is_word(c))


def word_to_symbols(word: str) -> Symbols:
    """Display-only helper: 'low' -> ('l', 'o', 'w', '</w>')."""
    return tuple(word) + (EOW,)
```

`word_to_symbols` above is a display-only helper. The imports and helpers above are the first part of a runnable implementation. Keep them at module scope. The tokenizer uses `_word_symbols` to create `_Symbol(text, end)` objects. `text` holds literal data. `end` records whether the symbol contains the appended word boundary. A boundary has empty text and `end=True`; a literal `</w>` has that text and `end=False`. `_Symbol.__add__` joins text payloads and retains the boundary flag. Its `label` property shows the payload followed by `</w>` when the flag is set. Display labels can coincide; encoding uses the full identity. See the supplement for the complete trace.

The special tokens come first so their IDs are the same (0–3) no matter what corpus you train on; `<pad>` = 0 in particular is what `make_pad_mask` in `transformer.py` and the lab expect.

**Pre-tokenization** is the step before BPE: decide what a "word" is. Our regular expression splits text into alternating chunks: a run of whitespace (`\s+`) or a run of non-whitespace (`\S+`). Because the two alternatives are complementary, the chunks concatenate back to the original text exactly. This preserves whitespace for exact round trips when every input character belongs to the fitted alphabet. We never throw whitespace away, so we never have to guess where to put it back. BPE merges only run inside word chunks; a whitespace chunk is emitted as one base token per character.

**Word-boundary marker.** We follow Chapter 5 and the original BPE paper: every word gets the symbol `</w>` appended. Two consequences:

- The tokenizer can learn different tokens for the same letters at the end of a word and in the middle (`est</w>` in "lowest" versus `est` in "estimate").
- Decoding joins each data symbol’s text payload. The appended boundary contributes empty text. Literal `</w>` text stays intact.

The alternative, used by GPT-2, is a *leading-space* marker: the pre-tokenizer attaches the space *before* a word to the word (`" world"` becomes one chunk), so the space is part of the first token of the word and no end marker is needed (§14.5). Both work; the `</w>` scheme needs a separate whitespace mechanism (ours: explicit whitespace tokens), the GPT-2 scheme needs a more careful regular expression.

### The two primitive operations

```python
def get_pair_counts(word_counts: Dict[tuple, int]) -> Counter:
    """Count every adjacent symbol pair, weighted by how often its word occurs."""
    pairs: Counter = Counter()
    for symbols, freq in word_counts.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_pair(symbols: tuple, pair: tuple) -> tuple:
    """Replace every occurrence of the adjacent pair (a, b) in `symbols` by the single symbol a+b."""
    a, b = pair
    merged = a + b
    out: list = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(merged)
            i += 2            # skip both halves of the pair
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)
```

`get_pair_counts` computes $N(a,b)$ from the formula in §14.2. `word_counts` maps a symbol tuple to its frequency, so a word that occurs 900 times contributes 900 to each of its pairs in one addition, not 900 additions. `zip(symbols, symbols[1:])` is the idiom for "every adjacent pair": for `('l','o','w','</w>')` it yields `('l','o')`, `('o','w')`, `('w','</w>')`.

`merge_pair` walks one word left to right. When it sees `a` followed by `b` it emits the glued symbol and jumps two positions; otherwise it copies one symbol. The jump is what makes `('a','a','a')` with pair `('a','a')` become `('aa','a')` and not `('aa','aa')`: the middle `a` was consumed by the first match. This left-to-right, non-overlapping rule is part of the definition of BPE; training and encoding must use the same one.

### Training

Start the class below after the module-level helpers. The property methods expose the fixed control IDs. The remaining method blocks in this section continue this same class; keep their indentation and do not redefine `BPETokenizer`. The tests assemble these blocks in reading order and compare them with the source implementation.

```python
class BPETokenizer:
    """A minimal byte-pair-encoding tokenizer with an end-of-word marker.

    vocab / id_to_token / merges / merge_rank are display views for teaching.
    Labels can coincide; vocab keeps special spellings mapped to control IDs.
    encode uses private data identities, not display-label lookup. Ids 0..3
    are controls, then base characters, the boundary, and one ID per merge.
    No normalization is performed. Exact round trips are guaranteed when all
    input characters (including whitespace) belong to the fitted base alphabet.
    """

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.id_to_token: List[str] = []
        self.merges: List[Pair] = []
        self.merge_rank: Dict[Pair, int] = {}
        self.training_segmentation: Dict[str, Symbols] = {}   # filled by train_from_counts
        self._cache: Dict[str, Tuple[_Symbol, ...]] = {}
        self._id_to_symbol: List[Optional[_Symbol]] = []  # None denotes a control
        self._merges: List[Tuple[_Symbol, _Symbol]] = []
        self._merge_rank: Dict[Tuple[_Symbol, _Symbol], int] = {}
        self._symbol_ids: Dict[_Symbol, int] = {}

    # ----- ids of the special tokens -----
    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.vocab["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.vocab["<unk>"]

    def __len__(self) -> int:
        return len(self.id_to_token)

    # ----- training -----
    def train(self, text: str, vocab_size: int, verbose: int = 0) -> "BPETokenizer":
        """Learn merges from `text` until the vocabulary has `vocab_size` entries
        (special tokens + base alphabet + merges) or no pair is left to merge."""
        alphabet = sorted(set(text))                    # every character that occurs, incl. whitespace
        n_merges = vocab_size - len(SPECIAL_TOKENS) - len(alphabet) - 1   # -1 for </w>
        if n_merges < 0:
            raise ValueError(f"vocab_size={vocab_size} is smaller than the base vocabulary "
                             f"({len(SPECIAL_TOKENS)} special + {len(alphabet)} chars + 1 marker)")
        return self.train_from_counts(count_words(text), n_merges, alphabet=alphabet, verbose=verbose)

    def train_from_counts(self, word_counts: Dict[str, int], n_merges: int,
                          alphabet: Optional[Iterable[str]] = None, verbose: int = 0) -> "BPETokenizer":
        """Train word counts; an explicit alphabet is an ordered iterable of characters.

        Missing alphabet characters retain the existing unknown-token fallback.
        Duplicate characters are allowed; their last ID wins, as before.
        Legacy multi-character string entries remain data entries, not controls.
        Initial word segmentation still starts from individual characters.
        """
        if alphabet is not None:
            alphabet = list(alphabet)
        # 1. Represent every distinct word as a tuple of symbols (chars + </w>).
        corpus = {_word_symbols(w): c for w, c in word_counts.items()}
        if alphabet is None:
            alphabet = sorted({ch for w in word_counts for ch in w})

        # 2. Base vocabulary: special tokens, then the alphabet, then the marker.
        self._id_to_symbol = [None] * len(SPECIAL_TOKENS) + [_Symbol(ch) for ch in alphabet] + [_Symbol("", True)]
        self.id_to_token = list(SPECIAL_TOKENS) + [symbol.label for symbol in self._id_to_symbol[4:]]
        self.merges = []
        self._merges = []

        # 3. Repeat: count pairs, pick the most frequent, merge it everywhere.
        for step in range(n_merges):
            pairs = get_pair_counts(corpus)
            if not pairs:
                break                                   # every word is a single symbol
            best = max(pairs, key=pairs.get)            # ties -> the pair seen first in corpus order
            corpus = {merge_pair(s, best): c for s, c in corpus.items()}
            self._merges.append(best)
            self.merges.append((best[0].label, best[1].label))
            merged = best[0] + best[1]
            self._id_to_symbol.append(merged)
            self.id_to_token.append(merged.label)
            if verbose and step < verbose:
                print(f"  merge {step + 1:>4}: {best[0].label!r} + {best[1].label!r} -> {merged.label!r}   (count {pairs[best]})")

        # How every training word looked when training stopped (word -> symbols).
        # encode_word() must reproduce this exactly (tested in test_bpe.py).
        self.training_segmentation = {"".join(symbol.text for symbol in syms): tuple(symbol.label for symbol in syms) for syms in corpus}
        self._finalize()
        return self

    def _finalize(self) -> None:
        self.vocab = {t: i for i, t in enumerate(self.id_to_token)}
        self.vocab.update({t: i for i, t in enumerate(SPECIAL_TOKENS)})
        self._symbol_ids = {symbol: i for i, symbol in enumerate(self._id_to_symbol) if symbol is not None}
        # The bare marker display always names the real boundary, not literal data.
        self.vocab[EOW] = self._symbol_ids[_Symbol("", True)]
        self._merge_rank = {pair: i for i, pair in enumerate(self._merges)}
        self.merge_rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}
```

`train` is a thin wrapper: it turns the requested vocabulary size into a number of merges using the formula $k = V - |\text{special}| - |\text{alphabet}| - 1$, and the alphabet is simply every distinct character in the text, whitespace included (that is how `\n` gets an ID). `train_from_counts` is the loop of §14.2, and it is also the entry point for the toy corpus, whose word counts we give directly.

Line by line of the loop: `corpus` is a dictionary from symbol-tuple to count. One dictionary rebuild per merge (`{merge_pair(s, best): c ...}`) applies the merge to every word. `max(pairs, key=pairs.get)` returns the key with the largest value and, on ties, the key that was inserted first, which is the first-seen rule from §14.2. The new data symbol is `best[0] + best[1]`: it joins payloads and carries the boundary flag. Appending it assigns the next free ID. `id_to_token` and `merges` retain readable labels for inspection. `_finalize` builds `_symbol_ids` and `_merge_rank` from full identities for encoding; `vocab` and `merge_rank` remain display views. The display spelling `<pad>` always maps to control ID 0 in `vocab`, even if a learned data symbol has the same label.

Append this method inside the same class. It is used for the compression table:

```python
    def truncated(self, n_merges: int) -> "BPETokenizer":
        """A tokenizer that keeps only the first `n_merges` merges (BPE training is
        prefix-consistent: merge k does not depend on merges > k)."""
        n_base = len(self.id_to_token) - len(self.merges)
        t = BPETokenizer()
        t.merges = self.merges[:n_merges]
        t._merges = self._merges[:n_merges]
        t._id_to_symbol = self._id_to_symbol[: n_base + n_merges]
        t.id_to_token = self.id_to_token[: n_base + n_merges]
        t._finalize()
        return t
```

BPE training is *prefix-consistent*: merge number $k$ depends only on merges $1 \dots k-1$, never on later ones. So a tokenizer trained with 4,889 merges, cut down to its first 189 merges (vocabulary 300), is exactly the tokenizer you would get by training with 189 merges. `test_bpe.py` checks this (`test_truncated_tokenizer_equals_shorter_training`). That is how §14.1 measured eight vocabulary sizes with a single training run.

### Encoding

Append these methods inside the same class. They use data identities for lookup and return display labels only for inspection.

```python
    def _apply_merges(self, symbols: Tuple[_Symbol, ...]) -> Tuple[_Symbol, ...]:
        """Apply the learned merges to one word, lowest rank (earliest merge) first."""
        while len(symbols) > 1:
            pairs = zip(symbols, symbols[1:])
            best = min(pairs, key=lambda p: self._merge_rank.get(p, math.inf))
            if best not in self._merge_rank:
                break                                   # no pair in this word is mergeable
            symbols = merge_pair(symbols, best)
        return symbols

    def _encode_word(self, word: str) -> Tuple[_Symbol, ...]:
        """Word -> private data symbols, including a distinct boundary identity."""
        if word not in self._cache:
            self._cache[word] = self._apply_merges(_word_symbols(word))
        return self._cache[word]

    def encode_word(self, word: str) -> Symbols:
        """Word -> display labels. Use encode() for unambiguous token IDs."""
        return tuple(symbol.label for symbol in self._encode_word(word))

    def _tokenize_symbols(self, text: str) -> List[_Symbol]:
        """Retain data identity while splitting text into word/whitespace chunks."""
        out: List[_Symbol] = []
        for chunk in pretokenize(text):
            if is_word(chunk):
                out.extend(self._encode_word(chunk))
            else:
                out.extend(_Symbol(ch) for ch in chunk)  # whitespace: one data character per token
        return out

    def tokenize(self, text: str) -> List[str]:
        """Text -> display labels. Labels alone need not uniquely identify tokens."""
        return [symbol.label for symbol in self._tokenize_symbols(text)]

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        ids = [self._symbol_ids.get(symbol, self.unk_id) for symbol in self._tokenize_symbols(text)]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids
```

`_apply_merges` is the heart of inference and gets its own section (§14.4). `encode_word` caches: the paper text has 6,167 word occurrences but only 2,230 distinct words, so most words are encoded once. `tokenize` returns display strings for debugging. `encode` uses `_tokenize_symbols` and maps full data identities to IDs. It emits the unknown control ID for a symbol absent from the fitted vocabulary. A display-string lookup alone cannot distinguish literal data from a control with the same spelling. The only way to get `<unk>` is a *character* that was not in the training alphabet, because every character in the alphabet is itself a token. `add_special=True` wraps the sequence in `<bos>` ... `<eos>`, which is what the decoder of Chapter 7 expects as its input and target.

### Decoding

Append these final methods inside the class. The trace method prints readable labels while retaining full identities for the merge decisions.

```python
    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        pieces: List[str] = []
        for i in ids:
            symbol = self._id_to_symbol[i]
            if symbol is None:
                tok = self.id_to_token[i]
                if skip_special and tok != "<unk>":
                    continue
                pieces.append(tok)
            else:
                pieces.append(symbol.text)  # boundary metadata contributes no text
        return "".join(pieces)

    # ----- a trace for the chapter's worked example -----
    def encode_word_trace(self, word: str) -> List[Tuple[str, Symbols]]:
        """Return [(description, symbols)] for each merge step applied to `word`."""
        symbols = _word_symbols(word)
        trace = [("start", tuple(symbol.label for symbol in symbols))]
        while len(symbols) > 1:
            best = min(zip(symbols, symbols[1:]), key=lambda p: self._merge_rank.get(p, math.inf))
            if best not in self._merge_rank:
                break
            symbols = merge_pair(symbols, best)
            trace.append((f"merge #{self._merge_rank[best] + 1} {best[0].label!r}+{best[1].label!r}", tuple(symbol.label for symbol in symbols)))
        return trace
```

Look up each ID’s identity. Drop actual pad, beginning and end controls by default. Keep the unknown control visible as `<unk>`. Data IDs contribute their literal text payloads; boundary metadata contributes no text. Decoding never deletes a substring from that text. Whitespace returns exactly when its characters belong to the fitted alphabet. Literal `<pad>`, `<bos>`, `<eos>`, `<unk>` and `</w>` spellings are ordinary data.

**Round trip.** The script checks `decode(encode(x)) == x` on both the normalized text and the raw 61,688-character file:

```
round trip, normalized text: decode(encode(x)) == x -> True
round trip, raw file       : decode(encode(x)) == x -> True   (34,369 tokens incl. whitespace characters)
all ids < vocab size       : True
<unk> used on training text: False
```

The raw file needs 34,369 tokens, more than the 12,333 of the normalized text, because 22,036 characters of indentation each cost one token. That is a real cost in real systems too; §14.7 returns to it.

---

## 14.4 Encoding at inference: merges in learned order

**Plain words.** To encode a new word, spell it out as characters plus `</w>`, then *replay the training merges in the order they were learned*. At each step, look at every adjacent pair in the word, find the one that was learned *earliest* (lowest rank), and merge it. Stop when no adjacent pair is in the merge table.

**Why this order and not, say, "longest token first"?** Because during training each merge was applied to every word in the corpus in exactly this order. Replaying the same sequence of operations on a training word reproduces the segmentation the word had at the end of training. `test_bpe.py` checks this directly: the tokenizer remembers how each of the 2,230 training words looked when training stopped (`training_segmentation`), and `encode_word` reproduces all of them. A different rule, such as greedy longest-match, could produce tokens that never co-occurred in training and whose embeddings are therefore poorly trained.

**Why it is deterministic.** Every step picks the pair with the smallest rank, and ranks are distinct integers (0, 1, 2, ...). If the same pair occurs twice in one word, `merge_pair` merges all occurrences left to right in a single step. So there is never a choice to make, and `encode` of the same string always gives the same IDs. The script confirms `deterministic? encode twice gives identical ids: True`, and `test_bpe.py` additionally retrains from scratch and checks that both the merge list and the IDs are identical.

### Worked example: "lowest" with the toy tokenizer

"lowest" is not in the toy corpus. Trace of `encode_word_trace("lowest")`:

```
start                  l o w e s t </w>
merge #1 'e'+'s'       l o w es t </w>
merge #2 'es'+'t'      l o w est </w>
merge #3 'est'+'</w>'  l o w est</w>
merge #4 'l'+'o'       lo w est</w>
merge #5 'lo'+'w'      low est</w>
ids [19, 17] -> decode 'lowest'
```

At the start, the adjacent pairs are `(l,o)` rank 3, `(o,w)` not a merge (rank 4 is `(lo,w)`, which needs `lo` first), `(w,e)` not a merge, `(e,s)` rank 0, `(s,t)` not a merge, `(t,</w>)` not a merge. The lowest rank is 0, so `(e,s)` goes first even though `(l,o)` is further left. After five steps the word is `low` + `est</w>`, IDs 19 and 17, exactly the two-token split Chapter 5.2 promised. Merge #6 `(n,e)` is in the table but never applies here.

### Worked example: words with unseen parts

```
'slowest':  s l o w e s t </w>  ->  ...  ->  s low est</w>      ids [11, 19, 17]
'wider':    w i d e r </w>      (no merge applies)             ids [13, 6, 4, 5, 10, 14]
'zoo':      z o o </w>          (no merge applies)             ids [3, 9, 9, 14]  -> decode '<unk>oo'
```

"slowest" shares no prefix with any training word, but the merges are local: `s` stays a single character and the rest merges exactly as "lowest" did. "wider" contains the characters of "widest" but none of the six learned pairs (`w i`, `i d`, `d e`, `e r`, `r </w>` were never merged), so it stays five characters plus marker. "zoo" contains `z`, which is not in the toy alphabet, so it becomes `<unk>`; this is the character-level unknown problem that byte-level BPE removes.

This one row is the 🧠 question in miniature. Merges only join symbols that are already in the alphabet, so no number of extra merges can give `z` an ID. The evidence is the `ids [3, ...]` entry: ID 3 is `<unk>`, and `decode` cannot bring the `z` back. What this does *not* yet show is how often that happens on realistic held-out text. That count comes from the 🔬 experiment.

### The same thing on the paper-trained tokenizer

```
vocab 300:
  'tokenization'   -> ['to', 'k', 'en', 'i', 'z', 'ation</w>']       (unseen word)
  'The Transformer' -> ['The</w>', ' ', 'Trans', 'form', 'er</w>']
vocab 1000:
  'tokenization'   -> ['token', 'ization</w>']
  'The Transformer' -> ['The</w>', ' ', 'Transformer</w>']
  'attention is all you need' -> ['attention</w>', ' ', 'is</w>', ' ', 'all</w>', ' ', 'y', 'ou', '</w>', ' ', 'ne', 'ed</w>']
```

"tokenization" does not occur in the paper, but with 1,000 tokens the tokenizer still finds `token` (from "tokens") and `ization</w>` (from "regularization", "normalization"). With a 300-token vocabulary the same word costs six tokens. And "you", absent from the paper as a word, is spelled `y` `ou` `</w>` because `ou</w>` was never frequent enough to merge.

---

## 14.5 Byte-level BPE (GPT-2 and after)

**The problem.** Our tokenizer's alphabet is "every character in the training text". The paper text contains 106 distinct characters: mostly Latin letters, digits, punctuation and whitespace, plus a handful of Greek letters, accented letters and math symbols (`α`, `ü`, `√`, `∞`). Encode "Straße" and the `ß` becomes `<unk>`; encode "東京" and both characters do. A character-level alphabet for *all* of Unicode would need about 170,000 base tokens ([Unicode 18.0](https://www.unicode.org/versions/Unicode18.0.0/) defines 172,808 characters), most of which would appear once or never in training.

**The fix ([Radford et al., GPT-2, 2019](../paper/explainers/radford_gpt2_web.md)).** Run BPE on *bytes*, not characters. Text is first encoded as UTF-8, which turns every string into a sequence of byte values $0 \dots 255$. The base alphabet is therefore exactly 256 symbols, every byte sequence is encodable, and `<unk>` cannot occur. GPT-2's vocabulary has 50,257 entries: 256 byte tokens, 50,000 merges, and one special token `<|endoftext|>`.

**The UTF-8 issue.** UTF-8 uses one byte for ASCII and two to four bytes for everything else. So a single non-ASCII character becomes several base symbols, and BPE may or may not merge them. The script runs the real GPT-2 tokenizer (`AutoTokenizer.from_pretrained("gpt2")`, Chapter 11.3) next to ours:

```
'Straße'   utf-8 bytes= 7 [83, 116, 114, 97, 195, 159, 101]
           GPT-2 tokens (3): ['Stra', 'ÃŁ', 'e']  ids=[41347, 39683, 68]
           GPT-2 decode: 'Straße'
           ours  tokens (4): ['S', 'tra', 'ß', 'e</w>']  ids=[50, 211, 3, 111]  decode='Stra<unk>e'
'naïve'    utf-8 bytes= 6 [110, 97, 195, 175, 118, 101]
           GPT-2 tokens (2): ['na', 'Ã¯ve']  ids=[2616, 38776]
           ours  tokens (3): ['na', 'ï', 've</w>']  ids=[1318, 3, 219]  decode='na<unk>ve'
'東京'      utf-8 bytes= 6 [230, 157, 177, 228, 186, 172]
           GPT-2 tokens (4): ['æĿ', '±', 'äº', '¬']  ids=[30266, 109, 12859, 105]
           GPT-2 decode: '東京'
           ours  tokens (3): ['東', '京', '</w>']  ids=[3, 3, 110]  decode='<unk><unk>'
'Hello'    GPT-2 tokens (1): ['Hello']        ours tokens (4): ['H', 'el', 'l', 'o</w>']
```

"Straße" is 6 characters but 7 bytes, because `ß` is the two bytes 195, 159. GPT-2 has learned a merge for that byte pair, so `ß` is one token; `naïve` even gets `ïve` as one token. The two Japanese characters are six bytes and come out as four tokens, and every one of them is a fragment: each character is split across two tokens (`æĿ` + `±` for 東, `äº` + `¬` for 京). That is legal: a byte-level model can emit half a character, and the decoder only turns bytes back into text at the end. (It also means that *streaming* a byte-level model's output token by token can briefly show an invalid byte sequence.) In these examples, GPT-2 round-trips all four strings. Our tokenizer round-trips "Hello" but loses `ß`, `ï`, `東` and `京`, which are absent from its training alphabet. Coverage depends on alphabet membership: characters such as `α`, `ü`, `√` and `∞` are in the training text and round-trip, while an unseen ASCII character such as `~` becomes `<unk>`.

**Why the tokens look like `ÃŁ`.** Merge tables are stored as text files, and many byte values are not printable. GPT-2 therefore maps each of the 256 bytes to a printable Unicode character: printable ASCII and Latin-1 keep their own character; the remaining 68 bytes (control codes, the space, DEL, bytes 128–160 and 173) are assigned U+0100, U+0101, ... in order. The script re-implements this 10-line table (`bytes_to_unicode`) and checks it against the real tokenizer:

```
byte 32 (space) -> 'Ġ' (U+0120)   byte 65 ('A') -> 'A'   byte 195 -> 'Ã'   byte 159 -> 'Ł'   byte 10 (newline) -> U+010A
'ß' = bytes [195, 159] -> 'ÃŁ';  GPT-2's own token for 'ß': ['ÃŁ']
table agrees with GPT-2 on 'Straße naïve 東京': True
```

So `ÃŁ` is not a bug in the display; it is the printable spelling of the two bytes of `ß`. The famous `Ġ` is the space (byte 32 is the 33rd non-printable byte in the list, hence U+0100 + 32 = U+0120), and `Ċ` is the newline.

**The leading-space marker.** GPT-2's pre-tokenizer attaches the space before a word to the word, so the space is inside the token rather than being an end marker:

```
'Hello world'    -> ['Hello', 'Ġworld']
'Hello  world'   -> ['Hello', 'Ġ', 'Ġworld']
' Hello'         -> ['ĠHello']
```

`Hello` and `ĠHello` are different tokens with different IDs (15496 and 18435, from the case table in §14.7). This is the mirror image of our `</w>` scheme: we mark the end of a word, GPT-2 marks the beginning, and in both cases the point is to let the model distinguish word-initial, word-internal and word-final pieces.

Later byte-level tokenizers keep the same idea with larger tables: Llama 3 uses a 128,256-entry byte-level BPE vocabulary (100k tokens from OpenAI's `tiktoken` tokenizer plus 28k added for non-English text), and the 128,256 row in the table of §14.8 is there for that reason.

---

## 14.6 WordPiece and Unigram (SentencePiece)

BPE is one of three subword families in common use. The paper used two of them: BPE for English–German ("shared source-target vocabulary of about 37000 tokens", §5.1) and word-pieces for English–French ("a 32000 word-piece vocabulary [38]", §5.1). The Table 3 caption even warns that its perplexities "are per-wordpiece, according to our byte-pair encoding, and should not be compared to per-word perplexities": a sentence cut into more pieces has more, easier predictions, so perplexity (Chapter 10) is only comparable across models that share a tokenizer. For the parsing experiments the paper used 16K and 32K vocabularies (§6.3).

### WordPiece (BERT)

WordPiece (Schuster and Nakajima 2012, used by Google NMT [38] and by BERT) trains almost like BPE: start from characters, merge pairs, repeat. The difference is the **merge score**. BPE picks the most *frequent* pair; a commonly illustrated WordPiece training heuristic scores pairs by the ratio below. This is not a derivation of a universal WordPiece training algorithm:

$$
\text{score}(a, b) = \frac{N(a, b)}{N(a)\, N(b)} .
$$

A pair of two very common symbols (like `e` + `</w>`) scores low because the denominator is large; a pair whose parts rarely occur apart scores high. In words: BPE merges what is frequent, WordPiece merges what is *predictive*.

The marker convention is also different: BERT's WordPiece marks word-*internal* continuation pieces with `##`, so there is no marker on the first piece of a word. And encoding is **greedy longest-match-first** rather than merge replay: at each position take the longest vocabulary entry that matches, then continue. The script prints the cached DistilBERT tokenizer (Chapter 11.5) on the same words:

```
distilbert-base-uncased: BertTokenizer, vocab 30,522
  ['the', 'lowest', 'token', '##ization', 'st', '##raße']
```

Note `##raße`: BERT's vocabulary contains that piece, so the uncased model never sees `<unk>` for "Straße" even though its vocabulary is character-based, not byte-based; it still has an `[UNK]` token for characters outside its alphabet.

### Unigram (SentencePiece)

The Unigram model ([Kudo 2018](../paper/explainers/kudo_subword_regularization_1804.10959.md)) turns the problem around. Instead of a merge list, the tokenizer is a **vocabulary with a probability per token**, $p(t)$, and a word is segmented into whichever sequence of tokens $t_1 \dots t_m$ from the vocabulary has the highest probability under the independence assumption

$$
P(t_1 \dots t_m) = \prod_{i=1}^{m} p(t_i), \qquad \log P = \sum_{i=1}^{m} \log p(t_i).
$$

Training *starts* from a large vocabulary (all frequent substrings) and repeatedly *removes* the tokens whose removal hurts the corpus likelihood least, until the target size is reached. The probabilities are re-estimated with expectation–maximization (EM: alternately segment the corpus with the current probabilities, then re-estimate the probabilities from the segmentation) between removals.

**Worked example.** Take the word "lowest" and this 13-token vocabulary (probabilities normalized by the script):

```
'l' 0.0370  'o' 0.0370  'w' 0.0370  'e' 0.0556  's' 0.0556  't' 0.0556
'lo' 0.0741  'low' 0.2222  'est' 0.1852  'es' 0.0926  'st' 0.0741  'we' 0.0556  'west' 0.0185
```

There are 18 ways to segment "lowest" using only these tokens. Scoring all of them:

```
low + est                log p = -3.190   p = 4.12e-02
lo + west                log p = -6.592   p = 1.37e-03
low + es + t             log p = -6.774   p = 1.14e-03
low + e + st             log p = -6.997   p = 9.14e-04
lo + w + est             log p = -7.585   p = 5.08e-04
lo + we + st             log p = -8.096   p = 3.05e-04
```

Check the winner: $\log 0.2222 + \log 0.1852 = -1.504 + (-1.686) = -3.190$. Each extra token multiplies by a probability below one, so fewer, more probable tokens tend to win, but token count alone does not decide: `lo + west` also uses two tokens and still loses to `low + est` because `west` is rare.

Enumerating all segmentations is exponential in word length. The **Viterbi algorithm** finds the best one in $O(n^2)$ for a word of $n$ characters: for each prefix length $i$, store the best log-probability of segmenting the first $i$ characters, computed as the best over all last tokens `word[j:i]` in the vocabulary of (best for prefix $j$) + $\log p(\text{word}[j{:}i])$. This is the function `viterbi_unigram` in the script (about 20 lines); it returns `['low', 'est']` with log-probability −3.190, and the script confirms `agrees with brute force: True`.

**SentencePiece** is the library that implements Unigram (and BPE) *without* a separate pre-tokenizer: it treats the input as a raw character stream in which the space is just another character, written `▁` (U+2581). That is why Chapter 11.3's Marian tokenizer prints `▁The`. The same words through the cached English–German Marian tokenizer:

```
Helsinki-NLP/opus-mt-en-de: MarianTokenizer, vocab 58,101
  ['▁The', '▁lowest', '▁to', 'ken', 'ization', '▁Straße']
```

Chapter 23.4 trains a paper-style shared SentencePiece BPE vocabulary for real translation data. Three tokenizers, three marker conventions for the same job: `</w>` at the end (ours), `##` on continuations (BERT), `▁` or `Ġ` on word starts (SentencePiece, GPT-2).

| | BPE (ours, paper EN–DE, GPT-2) | WordPiece (BERT, paper EN–FR) | Unigram (SentencePiece, T5) |
|---|---|---|---|
| Learned object | ordered merge list | vocabulary | vocabulary + probability per token |
| Training direction | grow: merge pairs | grow: merge pairs | shrink: prune tokens |
| Merge/prune criterion | pair frequency | $N(a,b)/(N(a)N(b))$ | corpus likelihood loss |
| Encoding | replay merges by rank | greedy longest match | Viterbi (best-probability path) |
| Marker | `</w>` or leading `Ġ` | `##` on continuation | `▁` on word start |
| Unknown characters | `<unk>` unless byte-level | `[UNK]` | `<unk>` unless byte fallback |

---

## 14.7 Tokenization pitfalls that affect models

The tokenizer is frozen before the model is trained, and the model only ever sees its output. So every quirk of the tokenizer becomes a quirk of the model. All of the following are printed by the script with the real GPT-2 tokenizer.

**Numbers.** BPE merges frequent digit strings, which has nothing to do with place value:

```
'12345'        -> ['123', '45']
'1234567890'   -> ['123', '45', '678', '90']
'3.14159'      -> ['3', '.', '14', '159']
'2017'         -> ['2017']
'20177'        -> ['201', '77']
'12345 + 67890 = 80235' -> ['123', '45', 'Ġ+', 'Ġ6', '78', '90', 'Ġ=', 'Ġ80', '235']
```

"2017" is one token (it is a common year) while "20177" is `201` + `77`. For arithmetic the model has to learn that the digit `7` in `77` and the `7` in `2017` and the `7` in `678` are related, through three unrelated embeddings. This is one reason later tokenizers force digits to be split one at a time or in fixed groups of three.

**Whitespace and code.** GPT-2 was trained on web text, where runs of spaces are rare, so indentation costs one token per space:

```
'def f(x):\n    return x'  -> ['def', 'Ġf', '(', 'x', '):', 'Ċ', 'Ġ', 'Ġ', 'Ġ', 'Ġreturn', 'Ġx']  (11 tokens)
'        x = 1'            -> ['Ġ', 'Ġ', 'Ġ', 'Ġ', 'Ġ', 'Ġ', 'Ġ', 'Ġx', 'Ġ=', 'Ġ1']  (10 tokens)
'x=1'                      -> ['x', '=', '1']  (3 tokens)
```

Eight spaces of indentation are seven `Ġ` tokens plus one glued onto `x`. A Python file is full of indentation, so a GPT-2-style tokenizer wastes much of a code model's context window; code-oriented tokenizers add tokens for runs of spaces and tabs. Our own tokenizer has the same disease in a different form: the raw paper file cost 34,369 tokens versus 12,333 for the normalized text (§14.3).

**Case.** Upper- and lower-case words are unrelated tokens:

```
'hello'   -> ['hello']        ids=[31373]
'Hello'   -> ['Hello']        ids=[15496]
'HELLO'   -> ['HE', 'LL', 'O']  ids=[13909, 3069, 46]
' Hello'  -> ['ĠHello']       ids=[18435]
```

Four spellings, four unrelated embeddings, and all-caps text is three times longer. The model has to learn that 31373, 15496 and 18435 mean the same thing; BERT's *uncased* variant (§14.6) avoids this by lower-casing everything first, at the cost of losing case information.

**Multilingual fairness.** A tokenizer trained mostly on English spends its merges on English. The same short sentence in four languages, through GPT-2:

| Language | Characters | UTF-8 bytes | GPT-2 tokens | Tokens per character |
|---|---|---|---|---|
| English | 45 | 45 | 12 | 0.27 |
| German | 52 | 53 | 18 | 0.35 |
| Greek | 45 | 81 | 52 | 1.16 |
| Japanese | 16 | 48 | 21 | 1.31 |

The Greek sentence has the same number of characters as the English one and costs 4.3 times as many tokens, more than one token per character, because Greek letters are two bytes each and GPT-2 has almost no merges for them. For a user this means a shorter effective context window, slower generation and, with per-token pricing, a higher bill, for the same sentence. For the model it means the Greek "words" it reasons over are fragments of letters.

**Glitch tokens.** Because the tokenizer is trained before the model, and on different data, a vocabulary can contain tokens that then appear so rarely in the model's training data that their embeddings are never trained. Prompting a model with such a token produces erratic output. The best-known examples were found in GPT-2/GPT-3's vocabulary in 2023 (the `SolidGoldMagikarp` family of Reddit usernames) **(reported in the literature; not reproduced here)**. The lesson is general: the token set is a fixed design decision, and tokens with no training signal are dead weight in the $V \times d$ table.

**The markers are not the same.** `Ġ` (GPT-2) and `▁` (SentencePiece) both mean "a space came before this piece"; `</w>` (ours) means "the word ends here"; `##` (BERT) means "this piece continues the previous one". When you read a token list you must know which convention you are looking at, and when you build a string from tokens you must apply the right inverse.

**Always use the model's own tokenizer.** The IDs are only meaningful relative to the vocabulary the model was trained with. The script decodes GPT-2's IDs for "Attention is all you need" with our paper-trained vocabulary:

```
GPT-2 ids [8086, 1463, 318, 477, 345, 761] -> our decode of ids < 5000: '"ogevert-product'
```

Nonsense, as expected. The same happens in the other direction if you feed a model IDs from a different tokenizer, except that the model will not complain: it will embed, attend and produce fluent-looking output about the wrong input. This is why Hugging Face stores the tokenizer files together with the weights (Chapter 11.2), and why `AutoTokenizer.from_pretrained` takes the same name as `AutoModel.from_pretrained`.

---

## 14.8 How the vocabulary connects to the model

Everything above was about text. Here is where $V$ enters the Transformer.

**Input.** The embedding table has shape $(V, d_\text{model})$ (Chapter 7.3). Token ID $i$ selects row $i$. With $V = 37{,}000$ and $d_\text{model} = 512$ that is $18{,}944{,}000$ parameters, 30.0 % of the base model's 63,082,496 (Chapter 8's exact count).

**Output.** The final decoder vector at every position is multiplied by a $(d_\text{model}, V)$ matrix to give one logit per vocabulary entry, then softmaxed (Chapter 7.7). This costs $d_\text{model} \cdot V$ multiply-adds *per generated token*, and the softmax and cross-entropy run over $V$ numbers. For the base model that is $512 \times 37{,}000 \approx 19$M multiply-adds per position, comparable to one whole FFN sublayer ($2 \times 512 \times 2048 \approx 2.1$M) times nine, or roughly the whole six-layer decoder stack (each decoder layer is about $8 \times 512^2 + 2 \times 512 \times 2048 \approx 4.2$M per position, ignoring the $T$-dependent score computation). Large vocabularies make the output layer, not attention, a major cost for short sequences.

**Weight tying.** The paper shares one matrix between the source embedding, the target embedding and the output projection (§3.4; Chapter 7.3). The script tabulates the effect, keeping the 44,138,496 non-embedding parameters fixed and varying $V$ at $d_\text{model} = 512$:

| $V$ | $V \times d$ (tied, one matrix) | Share of total | Untied (three matrices) | Untied total |
|---|---|---|---|---|
| 8,000 | 4,096,000 | 8.5 % | 12,288,000 | 56,426,496 |
| 16,000 | 8,192,000 | 15.7 % | 24,576,000 | 68,714,496 |
| 32,000 | 16,384,000 | 27.1 % | 49,152,000 | 93,290,496 |
| 37,000 (paper) | 18,944,000 | 30.0 % | 56,832,000 | 100,970,496 |
| 50,257 (GPT-2) | 25,731,584 | 36.8 % | 77,194,752 | 121,333,248 |
| 128,256 | 65,667,072 | 59.8 % | 197,001,216 | 241,139,712 |
| 256,000 | 131,072,000 | 74.8 % | 393,216,000 | 437,354,496 |

Without tying, the paper's model would have 101M parameters instead of 63M; tying saves two copies of the 18.9M-entry table, which is the "~38M" of Chapter 7.3. Tying all three is only possible because the EN–DE tokenizer is *shared*: the same ID means the same string on both sides, so a single row can serve as the embedding of a token in the English source, the embedding of the same token in the German decoder input, and its output-layer weights. (Tying only the decoder's input embedding to the output layer would not need a shared vocabulary; bringing in the source embedding does.)

**$V$ trades off against $d$.** For a fixed embedding budget, $V \times d_\text{model}$ is constant. Keeping the paper's 18.9M:

```
V=  8,000 -> d = 2,368
V= 37,000 -> d =   512
V=128,000 -> d =   148
```

A bigger vocabulary gives shorter sequences (§14.1) and more "whole-word" tokens, but each token gets a thinner vector and a rarer training signal (its input-embedding gradient is sparse, but a tied full-softmax output sends gradients to every row, including tokens absent from the input). A smaller vocabulary gives every token plenty of training data and a fat vector, but sequences get longer and the model has to reassemble words from pieces in its early layers. The 30–60 k range of 2017–2020 and the 100–250 k range of recent multilingual models (the last two rows) are different answers to the same question, made possible by larger $d_\text{model}$ and far more training text, which keeps even rare tokens' rows trained.

**Special tokens close the loop.** `<pad>` = 0 is excluded from attention (Chapter 6.5) and from the loss (Chapter 10); `<bos>` is the decoder's first input (Chapter 7.6, "shifted right"); `<eos>` is the token the decoder must learn to emit, and the stopping condition of greedy and beam decoding (Chapter 10). The tokenizer defines them; every other chapter consumes them.

---

### 🔬 Do: an experiment, end to end

**Research move: a controlled sweep on a held-out split, scored on two metrics at once.** Only the vocabulary size changes. Compression and fidelity are measured together, so a gain on one cannot hide a loss on the other.

**Hypothesis:** more merges compress known pieces but cannot invent a missing base character. **Prediction:** the one you wrote in 🧠, stated as a checkable pair: "`<unk>` at vocabulary 1,000 is lower than / equal to `<unk>` at 128; held-out tokens fall by more / less than 25%."

**Design.** Normalize whitespace in the paper text, split at the last space before the 80% character boundary, and train `BPETokenizer` from `code/08_bpe_from_scratch.py` on the prefix only. Truncate its learned merge list to vocabularies 128, 300 and 1000; encode the untouched suffix (the held-out 20%). The smallest vocabulary is the baseline. Corpus order, whitespace normalization and alphabet stay fixed. Fix the split before you look at any results.

**Metrics:** held-out token count (compression), plus `<unk>` count and exact round trip `decode(encode(x)) == x` (fidelity). **Error bar and variance source:** none from randomness. The first-seen tie rule (§14.2) makes the run deterministic, so a repeat must be byte-identical; the second command below is your repeatability check. The uncertainty that remains is the single split of a single document, and no rerun can shrink it. Your write-up must say so.

**[run here]** on your CPU (about 2 s; no downloads, no GPU, and the Spark adds nothing at this size). The author's reference lives in `runs/research/reference/ch14/` (`raw.txt`, `results.json`, `results.md`, `abstract.md`), so your run goes to `mine/` and cannot overwrite it:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch14_bpe_budget.py --out work/chapters/ch14/mine
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch14_bpe_budget.py | diff - work/chapters/ch14/mine/raw.txt && echo "repeat identical"
```

Then take the inventory of held-out characters that never occur in the training prefix (same split as the driver):

```bash
.venv/bin/python -c "import re,collections;t=re.sub(r'\s+',' ',open('paper/attention_is_all_you_need.txt').read()).strip();c=t.rfind(' ',0,int(.8*len(t)));m=collections.Counter(ch for ch in t[c:] if ch not in set(t[:c]));print('total',sum(m.values()));print(m.most_common())" > work/chapters/ch14/mine/missing_chars.txt
```

Results table template: fill one row per vocabulary size; keep every row, including failed round trips.

| vocab | heldout_chars | tokens | unk | roundtrip |
| --- | --- | --- | --- | --- |
| ____ | ____ | ____ | ____ | ____ |

Reference output **[run here]** on the x86 workstation (raw and full-precision values: `runs/research/reference/ch14/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch14; smoke=False
vocab | heldout_chars | tokens | unk | roundtrip
128 | 7933 | 7343 | 52 | False
300 | 7933 | 5935 | 52 | False
1000 | 7933 | 4871 | 52 | False
```

Compare your rows with these. They should match exactly; if they do not, diff your `environment.json` source hashes against the author's before interpreting anything. Then: why is a shorter sequence not automatically a better encoding? Does the `total` in `missing_chars.txt` account for every `<unk>`?

**What would change your mind:** if `<unk>` at vocabulary 1,000 were lower than at 128, the hypothesis is wrong: merges would be repairing coverage, and you would need to find out how. If the missing-character total did not equal the `<unk>` count, something other than the alphabet is losing information. A token count that failed to fall would be a truncation bug, not a finding. **What this does not show:** anything about model quality (loss per character, Chapter 16), other languages, or byte-level BPE, which removes `<unk>` by construction (§14.5). Do not silently extend the alphabet from evaluation data; test an explicit byte-level alternative on the same suffix next.

### 🛠 Build: the artefact

Keep a compression-versus-coverage table and an inventory of the held-out characters missing from training in `work/chapters/ch14/mine/`. The driver saved `raw.txt`, `results.json` and `environment.json` (with source hashes) there, and the inventory went to `missing_chars.txt`. Add `results.md` (your filled table, the inventory, and one sentence on the round-trip failures) and `abstract.md` (🗣 below). Compare with the author's `runs/research/reference/ch14/results.md`; do not copy it. Your log stays at `work/chapters/ch14/log.md`.

**Done when** this prints `ok`. It fails on a fresh clone, and passes only after your own run, write-up and scored log exist:

```bash
d=work/chapters/ch14; test -f $d/mine/results.json && grep -q '"smoke": false' $d/mine/environment.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/mine/results.json'));assert len(r)==3 and all(x['tokens']>0 and 'unk' in x for x in r)" \
  && grep -q total $d/mine/missing_chars.txt && grep -qi 'round.trip' $d/mine/results.md \
  && test "$(wc -w < $d/mine/abstract.md)" -ge 120 && ! cmp -s $d/mine/abstract.md runs/research/reference/ch14/abstract.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** run, filling this skeleton: **claim**: larger vocabularies shortened this held-out text without repairing coverage. **Why**: merges concatenate known symbols; they do not create a base representation for unseen characters. **Evidence**: quote your token reduction (128 → 1,000) next to your unchanged `<unk>` count and your `missing_chars.txt` total. **Caveat**: one technical document, one split, character-based BPE; the inventory shows which few characters carry the whole failure.

**Whiteboard task:** draw a tokenization pipeline with separate alphabet and merge-list decisions; show where an unseen character loses information. Redraw it from memory tomorrow and next week; it joins the chapter's Check-yourself cards in the Anki export.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch14/mine/abstract.md`, built from your rows and your inventory. The model below is the author's, for its structure; it is also in `runs/research/reference/ch14/abstract.md`, and the done-when refuses a byte copy.

We measured compression and coverage of the tutorial’s character-based BPE on a held-out suffix of the paper text. Whitespace was normalized before a fixed prefix split, and only the training prefix supplied the alphabet and merge statistics. Increasing vocabulary size from 128 to 1000 reduced the suffix token count from 7343 to 4871 over 7933 characters. The intermediate vocabulary of 300 produced 5935 tokens. Every vocabulary emitted 52 unknown IDs and failed exact round-trip decoding. These results separate shorter representations from preservation of information: additional merges compressed known pieces but did not repair alphabet coverage. The measurement is limited to one document, one split and this tokenizer’s boundary conventions. It is not a comparison of language-model quality or multilingual efficiency. An explicit byte-level baseline would test whether eliminating unknown characters changes the compression trade-off, while preserving the same held-out suffix and reporting both token counts and reconstruction fidelity. Coverage matters.

Research discussion:

- “Why not build the alphabet from all the text?” *That would answer a different question (how the tokenizer does when it has already seen every test character); a deployed tokenizer cannot assume it has seen every future character.*
- “What would make the shorter tokenizer worse?” *Information loss, a larger output layer, or sparse training of rare tokens can outweigh fewer attention positions.*

**The senior-researcher follow-up question:** “Byte-level BPE makes `<unk>` impossible. What does it cost on this same suffix, and how would you compare the two tokenizers fairly?” *A good answer names the cost (non-ASCII characters become several byte tokens, so the sequence gets longer) and the fair comparison (same held-out suffix, report tokens per character **and** round-trip fidelity, and compare models by loss per character, not per token, as Chapter 16 explains).*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/chapters/ch14/log.md`. Fill **date/timezone; question; prediction before running; setup** (source hashes, controls and budget); **result** (all arms and raw paths); **interpretation; surprise; prediction score; decision; next** (one discriminating experiment, a minutes-scale cost ceiling and a stopping rule). Do not replace an incorrect prediction after seeing the output. Keep the decision record and any protocol amendments.

**Score the prediction** you wrote in 🧠 against your own rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if both parts were right (the `<unk>` direction and the 25% side of the token drop), **near** if the `<unk>` part was right but the size was not, **miss** if you predicted that `<unk>` would fall. Add one sentence on why. A miss here is common and useful: it means you treated merges as if they could add characters.

Open questions (real ones; the chapter does not settle them):

- [How should likelihood be compared across different tokenizations?](16_probability_and_information_theory.md)
- [How do corpus choices and contamination alter tokenizer evaluation?](39_data_engineering.md)
- [Does a byte-level vocabulary trained on English text still compress multilingual text, or does it just move the cost into length?](../paper/explainers/radford_gpt2_web.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch14/log.md ABSTRACT=work/chapters/ch14/mine/abstract.md RESULTS=work/chapters/ch14/mine/results.md RAW=work/chapters/ch14/mine/raw.txt > work/chapters/ch14/critique_prompt.txt
```

Ask for scores on claim precision, design validity, evidence, communication and next step ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol). Save the exact critique and your three-line response (agree / disagree with evidence / next step) in the log, then make the highest-leverage revision. At the monthly [mentor review](../MENTOR.md), use this artefact as evidence for your five-skill self-score.

## ✅ Check yourself

1. With 4 special tokens, a 106-character alphabet and one `</w>` marker, how many merges does `train(text, vocab_size=1000)` learn, and why can it learn fewer? *(1000 − 4 − 106 − 1 = 889 merges. It stops early if every distinct word has become a single symbol and no adjacent pair is left to count; on the paper text that happens at 4,889 merges.)*

2. In the toy corpus, `(e,s)`, `(s,t)` and `(t,</w>)` all have count 9 at step 1. Why does our code pick `(e,s)`, and does the choice matter? *(Ties are broken toward the pair first seen when scanning the corpus in order; inside "newest" `(e,s)` is met before `(s,t)`. It does not change how the training words end up split here (after three merges `e s t </w>` is one symbol whichever pair goes first), though the intermediate vocabulary entries differ (`es`, `est` versus, say, `t</w>`, `st</w>`); merge 6 is another tie, and a rule that broke it toward `(w, est</w>)` would learn `west</w>` instead of `ne`. In general two implementations with different tie rules can produce different merge lists, so you must use the tokenizer's own code, not a re-implementation, for a trained model.)*

3. Encode "lowest" with the toy tokenizer. Why is `(e,s)` merged before `(l,o)` even though `(l,o)` is further left? *(Encoding picks the adjacent pair with the lowest merge rank, not the leftmost one; `(e,s)` is merge #1 and `(l,o)` is merge #4. Replaying merges in learned order is what reproduces the training-time segmentation.)*

4. Why does GPT-2 never emit `<unk>`, and what is the price? *(Its base alphabet is the 256 byte values of UTF-8, so every string is a byte sequence it can encode. The price is that non-ASCII characters are 2–4 base symbols, so unmerged scripts cost more than one token per character: 52 tokens for a 45-character Greek sentence versus 12 for an English one.)*

5. What does `ÃŁ` mean in GPT-2's token list for "Straße"? *(It is the printable spelling of bytes 195 and 159, the UTF-8 encoding of `ß`, under GPT-2's byte-to-character table: 195 maps to `Ã`, 159 to `Ł`. It decodes back to `ß` exactly.)*

6. BPE and WordPiece both merge pairs. State the two merge scores and give one pair each would rank differently. *(BPE: pair count $N(a,b)$. WordPiece: $N(a,b)/(N(a)N(b))$. `e` + `</w>` is the most frequent pair in the paper (900) and BPE merges it first; WordPiece would rank it low because `e` and `</w>` are each extremely common on their own, and would prefer a pair like `q` + `u` whose parts rarely occur apart.)*

7. In the Unigram example, `lo + west` uses two tokens, the same as `low + est`. Why does it lose? *(Score is the sum of log-probabilities, not the token count: $\log 0.0741 + \log 0.0185 = -6.592$ versus $\log 0.2222 + \log 0.1852 = -3.190$. `west` is a rare token.)*

8. Our base implementation has 63,082,496 parameters with a shared 37,000-token vocabulary. Roughly how many would it have with the same architecture but untied embeddings, and why does tying require a shared vocabulary? *(About 101M: 44.1M non-embedding + 3 × 18.9M. Tying uses one row for "input embedding of token i" and "output score for token i" on both source and target sides; that is only meaningful if ID i denotes the same string in both languages, which a shared BPE vocabulary guarantees.)*

---

**Sources**

All URLs were opened on 2026-12-08; the claim-by-claim record is in runs/review_20261208/cite-c/sources_checked_14_tokenization.md (local/historical artifact omitted). The chapter's own tables and token listings are this repository's runs and were not rechecked.

**Primary sources**

1. Rico Sennrich, Barry Haddow and Alexandra Birch, “Neural Machine Translation of Rare Words with Subword Units”, ACL 2016, <https://arxiv.org/abs/1508.07909> (the open-vocabulary problem; BPE adapted from Gage 1994; the end-of-word symbol; Algorithm 1 with `best = max(pairs, key=pairs.get)`; vocabulary size = initial vocabulary + number of merges; §14.1 to §14.4). Their tool: [`subword_nmt/learn_bpe.py`](https://github.com/rsennrich/subword-nmt/blob/master/subword_nmt/learn_bpe.py) (the tie rule `max(stats, key=lambda x: (stats[x], x))`; §14.2).
2. Ashish Vaswani and seven co-authors, “Attention Is All You Need”, 31st Conference on Neural Information Processing Systems (NIPS 2017), <https://arxiv.org/abs/1706.03762> (Table 1: self-attention costs O(n²·d) per layer; §3.4 shared weight matrix; §5.1: 4.5 million sentence pairs, “byte-pair encoding [3]”, about 37000 tokens, the 32000 word-piece vocabulary [38]; Table 3 caption on per-wordpiece perplexity; §6.3: 16K and 32K vocabularies; references [3], [31], [38]; §14.1, §14.2, §14.6, §14.8).
3. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever, “Language Models are Unsupervised Multitask Learners”, OpenAI technical report, 2019, <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf> (§2.2: byte-level BPE “only requires a base vocabulary of size 256”; “The vocabulary is expanded to 50,257”; the exception for spaces; WebText; §14.5, §14.7). The byte-to-character table: OpenAI, [`gpt-2/src/encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py), function `bytes_to_unicode` (§14.5).
4. *Transformers documentation*, Hugging Face: [Tokenization algorithms](https://huggingface.co/docs/transformers/tokenizer_summary) (GPT-2: “50,257 (256 byte tokens + 50,000 merges + special end-of-text token)”; the WordPiece score; Unigram starts large and removes tokens; SentencePiece and `▁`; T5 uses Unigram; §14.5, §14.6), [BERT](https://huggingface.co/docs/transformers/model_doc/bert) (`do_lower_case`, “Based on WordPiece”; §14.6, §14.7), [Marian](https://huggingface.co/docs/transformers/model_doc/marian) (“Based on SentencePiece”; §14.6). *LLM Course*, Hugging Face, [WordPiece tokenization](https://huggingface.co/learn/llm-course/chapter6/6) (the score formula; “Google never open-sourced its implementation of the training algorithm of WordPiece”; longest-subword-first encoding; the `##` prefix; §14.6).
5. Mike Schuster and Kaisuke Nakajima, “Japanese and Korean Voice Search”, ICASSP 2012, pp. 5149–5152, [publication record](https://research.google/pubs/japanese-and-korean-voice-search/) (the record only; see Unverified claims; §14.6).
6. Yonghui Wu, Mike Schuster and co-authors, “Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation”, 2016, <https://arxiv.org/abs/1609.08144> (§4.1: the wordpiece model “initially developed to solve a Japanese/Korean segmentation problem”; §14.6).
7. Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding”, 2018, <https://arxiv.org/abs/1810.04805> (“WordPiece embeddings (Wu et al., 2016) with a 30,000 token vocabulary”; the `##ing` piece in Figure 2; §14.6). Google Research, [`bert/tokenization.py`](https://github.com/google-research/bert/blob/master/tokenization.py) (“a greedy longest-match-first algorithm”; §14.6).
8. Taku Kudo, “Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates”, ACL 2018, <https://arxiv.org/abs/1804.10959> (§3.2: the product of subword probabilities, Viterbi for the best segmentation, EM, the seed vocabulary and the pruning loop; §14.6).
9. Taku Kudo and John Richardson, “SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing”, EMNLP 2018 (demonstrations), <https://arxiv.org/abs/1808.06226> (training from raw sentences; “whitespace is handled as a normal symbol”; the meta symbol U+2581; §14.6).
10. Llama Team, AI @ Meta, “The Llama 3 Herd of Models”, 2024, <https://arxiv.org/abs/2407.21783> (§3.2: “100K tokens from the tiktoken tokenizer with 28K additional tokens to better support non-English languages”; Table 3 gives the vocabulary as 128,000; §14.5). See Unverified claims for 128,256.
11. The Unicode Consortium, [Unicode 18.0.0](https://www.unicode.org/versions/Unicode18.0.0/) (“a total of 172,808 characters”; §14.5). F. Yergeau, *UTF-8, a transformation format of ISO 10646*, RFC 3629, 2003, <https://www.rfc-editor.org/rfc/rfc3629> (characters are encoded in 1 to 4 octets; US-ASCII keeps one octet; §14.5).
12. *The Python Standard Library*, Python Software Foundation: [Built-in Functions](https://docs.python.org/3/library/functions.html) (`max`: “If multiple items are maximal, the function returns the first one encountered”; §14.2, §14.3) and [Built-in Types](https://docs.python.org/3/library/stdtypes.html) (“Changed in version 3.7: Dictionary order is guaranteed to be insertion order”; §14.2).
13. OpenAI, [`tiktoken_ext/openai_public.py`](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) (the `cl100k_base` pattern `\p{N}{1,3}`: digits in groups of at most three; §14.7). Aakanksha Chowdhery and co-authors, “PaLM: Scaling Language Modeling with Pathways”, 2022, <https://arxiv.org/abs/2204.02311> (§2, Model Architecture: numbers are split into individual digit tokens, “123.5 → 1 2 3 . 5”; §14.7).
14. Mark Chen and co-authors, “Evaluating Large Language Models Trained on Code”, 2021, <https://arxiv.org/abs/2107.03374> (§3.2: “we add an additional set of tokens for representing whitespace runs of different lengths”; §14.7).
15. Sander Land and Max Bartolo, “Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models”, EMNLP 2024, <https://arxiv.org/abs/2405.05417> (glitch tokens are “present in the tokenizer vocabulary but … nearly or entirely absent during model training”; §14.7). The first report: Jessica Rumbelow and Matthew Watkins, [SolidGoldMagikarp (plus, prompt generation)](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation), LessWrong, 2023, and [part III](https://www.lesswrong.com/posts/8viQEp8KBg2QSW4Yc/solidgoldmagikarp-iii-glitch-token-archaeology) (the handles come from Reddit's r/counting). These two are forum posts, not reviewed papers.

**Secondary sources to expand with**

- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: the textbook chapter on words, tokens and BPE, with Unicode and UTF-8 background.
- Hugging Face, *LLM Course*, chapter 6, <https://huggingface.co/learn/llm-course/chapter6/1>: BPE, WordPiece and Unigram each trained step by step in Python.
- Philip Gage, “A New Algorithm for Data Compression”, *The C Users Journal* 12(2), 1994: the compression algorithm that Sennrich et al. adapted (cited in their paper; not opened here).
- Ofir Press and Lior Wolf, “Using the Output Embedding to Improve Language Models”, EACL 2017, <https://arxiv.org/abs/1608.05859>: the weight-tying argument behind §14.8; the program's explainer is [here](../paper/explainers/press_wolf_weight_tying_1608.05859.md).

**Unverified claims**

- Llama 3's vocabulary is exactly 128,256 entries (§14.5, §14.8): the paper says 128K and its Table 3 says 128,000. The official `meta-llama` configuration file is behind a login. An ungated copy (`unsloth/llama-3-8b`, `config.json`) shows `"vocab_size": 128256`, which is not an official source.
- Schuster and Nakajima (2012) as the origin of WordPiece (§14.6): only the publication record was opened, and it shows no abstract. The attribution rests on Wu et al. (2016) §4.1 and Kudo (2018).
- The WordPiece merge score (§14.6): Google did not publish its training code, so the formula is Hugging Face's reconstruction. The lesson already says so.
- “Production implementations … are hundreds of times faster” (§14.2): Sennrich et al. say only that they index all pairs and update incrementally. No measurement was opened.
- Streaming a byte-level model can briefly show an invalid byte sequence (§14.5): follows from the token listing above it; no documentation page was opened.
- The 30–60k and 100–250k vocabulary ranges by period (§14.8): the individual sizes 37,000, 30,000, 50,257, 128K and 256k are sourced above; the ranges are a summary.

Next: [Chapter 15: Backpropagation through a whole Transformer, by hand →](15_backprop_by_hand.md)
