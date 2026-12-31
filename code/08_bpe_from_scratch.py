"""
08_bpe_from_scratch.py -- Byte-pair encoding (BPE) written from scratch.
Read alongside tutorial/14_tokenization_from_scratch.md.

What is here:
    pretokenize(text)             split text into word / whitespace chunks
    count_words(text)             Counter of words
    get_pair_counts(word_counts)  Counter of adjacent symbol pairs
    merge_pair(symbols, pair)     replace every (a, b) by "ab" in one word
    BPETokenizer                  train / encode / decode / tokenize
    viterbi_unigram(...)          tiny Unigram (SentencePiece-style) segmenter

Run:
    OMP_NUM_THREADS=4 .venv/bin/python code/08_bpe_from_scratch.py            # print every number in the chapter
    OMP_NUM_THREADS=4 .venv/bin/python code/08_bpe_from_scratch.py --figures  # write tutorial/figures/bpe_compression_curve.png
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper" / "attention_is_all_you_need.txt"
FIG_DIR = ROOT / "tutorial" / "figures"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Pre-tokenization: text -> chunks.  A chunk is either a run of non-whitespace
# ("word") or a run of whitespace.  Keeping the whitespace runs as chunks is
# preserves whitespace. Exact decoding also requires full alphabet coverage.
# Literal control-looking text is data; boundaries have a separate identity.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# The two primitive operations of BPE training.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# The tokenizer
# ---------------------------------------------------------------------------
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

    # ----- encoding -----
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

    # ----- decoding -----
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


# ---------------------------------------------------------------------------
# GPT-2's byte -> printable character table.  Byte-level BPE runs on the 256
# UTF-8 byte values; to store merges as readable strings, GPT-2 maps every byte
# to a printable Unicode character.  Printable ASCII and Latin-1 keep their own
# character; the 68 others (control codes, space, DEL, 0x80-0xA0, 0xAD) are
# assigned U+0100, U+0101, ... in order.  This is a re-implementation of the
# function in the original GPT-2 release.
# ---------------------------------------------------------------------------
def bytes_to_unicode() -> Dict[int, str]:
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    table = {b: chr(b) for b in printable}
    nxt = 256
    for b in range(256):
        if b not in table:
            table[b] = chr(nxt)
            nxt += 1
    return table


# ---------------------------------------------------------------------------
# Unigram / SentencePiece-style segmentation: pick the segmentation with the
# highest product of token probabilities (Viterbi over the character positions).
# ---------------------------------------------------------------------------
def viterbi_unigram(word: str, probs: Dict[str, float]) -> Tuple[List[str], float]:
    """Best segmentation of `word` into tokens from `probs` and its log-probability."""
    n = len(word)
    best_score = [-math.inf] * (n + 1)   # best log-prob of a segmentation of word[:i]
    best_prev = [-1] * (n + 1)           # where the last token of that segmentation starts
    best_score[0] = 0.0
    for end in range(1, n + 1):
        for start in range(end):
            piece = word[start:end]
            if piece in probs and best_score[start] > -math.inf:
                score = best_score[start] + math.log(probs[piece])
                if score > best_score[end]:
                    best_score[end], best_prev[end] = score, start
    if best_score[n] == -math.inf:
        raise ValueError(f"{word!r} cannot be segmented with this vocabulary")
    pieces, i = [], n
    while i > 0:
        pieces.append(word[best_prev[i]:i])
        i = best_prev[i]
    return pieces[::-1], best_score[n]


def all_segmentations(word: str, probs: Dict[str, float]) -> List[Tuple[List[str], float]]:
    """Every segmentation of `word` with tokens in `probs`, with log-probs (small words only)."""
    if word == "":
        return [([], 0.0)]
    out = []
    for k in range(1, len(word) + 1):
        piece = word[:k]
        if piece in probs:
            for rest, lp in all_segmentations(word[k:], probs):
                out.append(([piece] + rest, math.log(probs[piece]) + lp))
    return out


# ---------------------------------------------------------------------------
# Demos (each prints numbers quoted in the chapter)
# ---------------------------------------------------------------------------
TOY_CORPUS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
TOY_EXPECTED_MERGES = [("e", "s"), ("es", "t"), ("est", EOW), ("l", "o"), ("lo", "w"), ("n", "e")]


def load_paper() -> str:
    return PAPER.read_text(encoding="utf-8")


def normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to single spaces (undo the PDF-to-text indentation)."""
    return " ".join(text.split())


def demo_toy() -> BPETokenizer:
    print("=" * 70)
    print("14.2  Toy corpus from Chapter 5.2: {low:5, lower:2, newest:6, widest:3}")
    print("=" * 70)
    tok = BPETokenizer().train_from_counts(TOY_CORPUS, n_merges=6, verbose=6)
    print("  learned merges :", tok.merges)
    print("  Chapter 5 table:", TOY_EXPECTED_MERGES)
    print("  agree?         :", tok.merges == TOY_EXPECTED_MERGES)
    print("  vocab size     :", len(tok), "=", len(SPECIAL_TOKENS), "special +",
          len(tok) - len(SPECIAL_TOKENS) - 1 - len(tok.merges), "chars + 1 marker +", len(tok.merges), "merges")
    print("  vocab          :", tok.id_to_token)
    print()
    print("14.4  Encoding with the toy tokenizer (merges applied in learned order)")
    for w in ["lowest", "slowest", "wider", "zoo"]:
        print(f"  {w!r}:")
        for desc, syms in tok.encode_word_trace(w):
            print(f"      {desc:<22} {' '.join(syms)}")
        ids = tok.encode(w)
        print(f"      ids {ids} -> decode {tok.decode(ids)!r}")
    print()
    return tok


def demo_paper(max_vocab: int = 6000) -> Tuple[BPETokenizer, str, str, float]:
    raw = load_paper()
    text = normalize_ws(raw)
    words = count_words(text)
    print("=" * 70)
    print("14.1  The paper text as a corpus")
    print("=" * 70)
    print(f"  raw file           : {len(raw):,} characters (PDF-to-text, lots of indentation)")
    print(f"  whitespace-normal. : {len(text):,} characters")
    print(f"  word occurrences   : {sum(words.values()):,}")
    print(f"  distinct words     : {len(words):,}")
    print(f"  distinct characters: {len(set(text))}")
    print(f"  base vocab         : {len(SPECIAL_TOKENS)} special + {len(set(text))} chars + 1 marker = "
          f"{len(SPECIAL_TOKENS) + len(set(text)) + 1}")
    print()
    print("=" * 70)
    print(f"14.2  Training BPE on the paper text (vocab_size={max_vocab}); first 12 merges")
    print("=" * 70)
    t0 = time.perf_counter()
    # Train on the raw file: its words are identical to the normalized text's, but
    # its alphabet also contains '\n' etc., so the raw file round-trips too.
    tok = BPETokenizer().train(raw, vocab_size=max_vocab, verbose=12)
    dt = time.perf_counter() - t0
    print(f"  alphabet (raw file): {len(set(raw))} chars (normalized text has {len(set(text))}; "
          f"extra: {sorted(set(raw) - set(text))})")
    print(f"  merges learned     : {len(tok.merges):,}  (stopped early if < requested: every word became one token)")
    print(f"  final vocab size   : {len(tok):,}")
    print(f"  training time      : {dt:.1f} s (pure Python, full pair recount every merge)")
    print()
    return tok, text, raw, dt


def demo_compression(tok: BPETokenizer, text: str, raw: str,
                     vocab_sizes=(128, 200, 300, 500, 1000, 2000, 4000)) -> List[Tuple[int, int, float]]:
    print("=" * 70)
    print("14.1  Token counts for the (whitespace-normalized) paper text")
    print("=" * 70)
    n_chars = len(text)
    n_words = len(pretokenize(text))          # words + the single spaces between them
    n_word_only = sum(count_words(text).values())
    n_base = len(tok) - len(tok.merges)
    rows = []
    print(f"  {'tokenizer':<28}{'vocab':>8}{'tokens':>10}{'chars/token':>13}")
    print(f"  {'characters':<28}{len(set(text)):>8}{n_chars:>10,}{n_chars / n_chars:>13.2f}")
    print(f"  {'whitespace words (+spaces)':<28}{len(count_words(text)):>8,}{n_words:>10,}{n_chars / n_words:>13.2f}")
    print(f"  {'whitespace words only':<28}{len(count_words(text)):>8,}{n_word_only:>10,}{n_chars / n_word_only:>13.2f}")
    for V in vocab_sizes:
        if V - n_base > len(tok.merges):
            continue
        t = tok.truncated(V - n_base)
        ids = t.encode(text)
        assert t.decode(ids) == text
        assert max(ids) < len(t)
        rows.append((len(t), len(ids), n_chars / len(ids)))
        print(f"  {'our BPE':<28}{len(t):>8,}{len(ids):>10,}{n_chars / len(ids):>13.2f}")
    ids = tok.encode(text)
    rows.append((len(tok), len(ids), n_chars / len(ids)))
    print(f"  {'our BPE (all merges)':<28}{len(tok):>8,}{len(ids):>10,}{n_chars / len(ids):>13.2f}")
    print()
    # round trip on the raw file too (whitespace runs are explicit tokens)
    raw_ids = tok.encode(raw)
    print(f"  round trip, normalized text: decode(encode(x)) == x -> {tok.decode(ids) == text}")
    print(f"  round trip, raw file       : decode(encode(x)) == x -> {tok.decode(raw_ids) == raw}   "
          f"({len(raw_ids):,} tokens incl. whitespace characters)")
    print(f"  all ids < vocab size       : {max(ids) < len(tok)}")
    print(f"  <unk> used on training text: {tok.unk_id in ids}")
    print()
    return rows


def demo_paper_encoding(tok: BPETokenizer, text: str) -> None:
    print("=" * 70)
    print("14.3 / 14.4  Encoding with the paper-trained tokenizer")
    print("=" * 70)
    words = count_words(text)
    for V in (300, 1000):
        n_base = len(tok) - len(tok.merges)
        t = tok.truncated(V - n_base)
        print(f"  vocab {len(t)}:")
        for s in ["attention is all you need", "The Transformer", "tokenization", "Straße naïve"]:
            toks = t.tokenize(s)
            ids = t.encode(s)
            unseen = [w for w in s.split() if w not in words]
            print(f"    {s!r:<30} -> {toks}")
            print(f"    {'':<30}    ids {ids}  decode={t.decode(ids)!r}"
                  + (f"  (unseen words: {unseen})" if unseen else ""))
    print()
    print("  deterministic? encode twice gives identical ids:",
          tok.encode(text[:2000]) == tok.encode(text[:2000]))
    print("  longest tokens in the full vocab:",
          sorted(tok.id_to_token[4:], key=len, reverse=True)[:8])
    print()


def demo_gpt2(tok: BPETokenizer, text: str) -> None:
    print("=" * 70)
    print("14.5 / 14.7  GPT-2 byte-level BPE (transformers.AutoTokenizer 'gpt2')")
    print("=" * 70)
    try:
        from transformers import AutoTokenizer
        g = AutoTokenizer.from_pretrained("gpt2")
    except Exception as e:  # pragma: no cover
        print("  (skipped: could not load the gpt2 tokenizer:", e, ")")
        return
    print(f"  GPT-2 vocab size: {len(g):,}  (256 byte tokens + 50,000 merges + 1 special <|endoftext|>)")
    print()
    print("  Non-ASCII words, GPT-2 vs our paper BPE:")
    for w in ["Straße", "naïve", "東京", "Hello"]:
        gt = g.tokenize(w)
        b = w.encode("utf-8")
        print(f"    {w!r:<10} utf-8 bytes={len(b):>2} {list(b)}")
        print(f"    {'':<10} GPT-2 tokens ({len(gt)}): {gt}  ids={g.encode(w)}")
        print(f"    {'':<10} GPT-2 decode: {g.decode(g.encode(w))!r}")
        ours = tok.tokenize(w)
        ids = tok.encode(w)
        print(f"    {'':<10} ours  tokens ({len(ours)}): {ours}  ids={ids}  decode={tok.decode(ids)!r}")
    print()
    # the byte->printable-character table GPT-2 stores its merges with
    b2u = bytes_to_unicode()
    print("  GPT-2 byte-to-printable-character table (our re-implementation):")
    print(f"    byte 32 (space) -> {b2u[32]!r} (U+{ord(b2u[32]):04X})   byte 65 ('A') -> {b2u[65]!r}   "
          f"byte 195 -> {b2u[195]!r}   byte 159 -> {b2u[159]!r}   byte 10 (newline) -> U+{ord(b2u[10]):04X}")
    ss = "".join(b2u[b] for b in "ß".encode("utf-8"))
    print(f"    'ß' = bytes {list('ß'.encode('utf-8'))} -> {ss!r};  GPT-2's own token for 'ß': {g.tokenize('ß')}")
    allbytes = "".join(b2u[b] for b in "Straße naïve 東京".encode("utf-8"))
    print(f"    table agrees with GPT-2 on 'Straße naïve 東京': "
          f"{''.join(g.tokenize('Straße naïve 東京')) == allbytes}")
    print()
    print("  Leading-space marker: GPT-2 keeps the space inside the token:")
    for s in ["Hello world", "Hello  world", " Hello"]:
        print(f"    {s!r:<16} -> {g.tokenize(s)}")
    print()
    print("  Multilingual fairness (tokens per sentence, GPT-2 vs characters):")
    sents = [
        ("English", "The cat sat on the mat and looked at the dog."),
        ("German", "Die Katze saß auf der Matte und schaute den Hund an."),
        ("Greek", "Η γάτα κάθισε στο χαλί και κοίταξε τον σκύλο."),
        ("Japanese", "猫はマットの上に座って犬を見た。"),
    ]
    print(f"    {'language':<10}{'chars':>7}{'utf-8 bytes':>13}{'GPT-2 tokens':>14}{'tokens/char':>13}")
    for lang, s in sents:
        n = len(g.encode(s))
        print(f"    {lang:<10}{len(s):>7}{len(s.encode('utf-8')):>13}{n:>14}{n / len(s):>13.2f}")
    print()
    print("  Numbers:")
    for s in ["12345", "1234567890", "3.14159", "2017", "20177", "12345 + 67890 = 80235"]:
        print(f"    {s!r:<26} -> {g.tokenize(s)}")
    print()
    print("  Whitespace and code:")
    for s in ["def f(x):\n    return x", "        x = 1", "x=1", "x = 1"]:
        print(f"    {s!r:<28} -> {g.tokenize(s)}  ({len(g.encode(s))} tokens)")
    print()
    print("  Case:")
    for s in ["hello", "Hello", "HELLO", " hello", " Hello", " HELLO"]:
        print(f"    {s!r:<10} -> {g.tokenize(s)}  ids={g.encode(s)}")
    print()
    print("  Same model, wrong tokenizer: decode GPT-2 ids with our vocab (nonsense):")
    ids = g.encode("Attention is all you need")
    safe = [i for i in ids if i < len(tok)]
    print(f"    GPT-2 ids {ids} -> our decode of ids < {len(tok)}: {tok.decode(safe)!r}")
    print()


def demo_wordpiece_sentencepiece() -> None:
    print("=" * 70)
    print("14.6  WordPiece (BERT-style '##') and SentencePiece ('▁') on the same words")
    print("=" * 70)
    try:
        from transformers import AutoTokenizer
        for name in ["distilbert-base-uncased", "Helsinki-NLP/opus-mt-en-de"]:
            t = AutoTokenizer.from_pretrained(name, local_files_only=True)
            print(f"  {name}: {type(t).__name__}, vocab {len(t):,}")
            print(f"    {t.tokenize('The lowest tokenization Straße')}")
    except Exception as e:  # pragma: no cover
        print("  (skipped: tokenizer not in the local cache:", str(e)[:60], ")")
    print()


def demo_unigram() -> None:
    print("=" * 70)
    print("14.6  Unigram segmentation of 'lowest' (Viterbi)")
    print("=" * 70)
    probs = {
        "l": 0.02, "o": 0.02, "w": 0.02, "e": 0.03, "s": 0.03, "t": 0.03,
        "lo": 0.04, "low": 0.12, "est": 0.10, "es": 0.05, "st": 0.04, "we": 0.03, "west": 0.01,
    }
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}   # make it a distribution
    print("  vocabulary and probabilities (normalized):")
    for k, v in probs.items():
        print(f"    {k!r:<8} p={v:.4f}  log p={math.log(v):+.3f}")
    segs = sorted(all_segmentations("lowest", probs), key=lambda x: -x[1])
    print(f"  all {len(segs)} segmentations of 'lowest', best first:")
    for pieces, lp in segs[:6]:
        print(f"    {' + '.join(pieces):<24} log p = {lp:+.3f}   p = {math.exp(lp):.2e}")
    best, lp = viterbi_unigram("lowest", probs)
    print(f"  Viterbi picks: {best}  log p = {lp:+.3f}")
    print(f"  agrees with brute force: {best == segs[0][0]}")
    print()


def demo_vocab_params() -> None:
    print("=" * 70)
    print("14.8  Vocabulary size and the model's parameter count (d_model = 512)")
    print("=" * 70)
    d = 512
    total_base = 63_082_496   # exact count from Chapter 8 (tied, V = 37000)
    non_emb = total_base - 37_000 * d
    print(f"  non-embedding parameters of the base model: {non_emb:,}")
    print(f"  {'V':>8}{'V x d (tied)':>16}{'share of total':>16}{'untied (3 matrices)':>22}{'untied total':>16}")
    for V in [8_000, 16_000, 32_000, 37_000, 50_257, 128_256, 256_000]:
        emb = V * d
        print(f"  {V:>8,}{emb:>16,}{emb / (non_emb + emb):>15.1%}{3 * emb:>22,}{non_emb + 3 * emb:>16,}")
    print()
    print("  Fixed budget of 18.9M embedding parameters: V x d must stay constant")
    for V in [8_000, 37_000, 128_000]:
        print(f"    V={V:>7,} -> d = {37_000 * 512 // V:,}")
    print()


def make_figure(rows: List[Tuple[int, int, float]], n_chars: int, n_words: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    blue, ink, muted, grid = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e2"

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(xs, ys, color=blue, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot(xs, ys, "o", ms=8, mfc=blue, mec="#fcfcfb", mew=2, zorder=4)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:,}", (x, y), textcoords="offset points", xytext=(6, 8), fontsize=8, color=muted)
    ax.axhline(n_chars, color=muted, lw=1, zorder=2)
    ax.text(xs[-1], n_chars, f"one token per character: {n_chars:,}", va="bottom", ha="right",
            fontsize=8.5, color=muted)
    ax.axhline(n_words, color=muted, lw=1, zorder=2)
    ax.text(xs[0], n_words, f"one token per word or space: {n_words:,}", va="top", ha="left",
            fontsize=8.5, color=muted)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:,}" for x in xs], fontsize=8.5, color=ink)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, n_chars * 1.12)
    ax.set_yticks(range(0, n_chars + 1, 10_000))
    ax.set_yticklabels([f"{v:,}" for v in range(0, n_chars + 1, 10_000)], fontsize=8.5, color=ink)
    ax.set_xlabel("vocabulary size (special + characters + merges), log scale", color=ink)
    ax.set_ylabel("tokens for the paper text", color=ink)
    ax.set_title("BPE compression curve on attention_is_all_you_need.txt", color=ink, fontsize=11, loc="left")
    ax.grid(True, axis="y", color=grid, lw=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=muted, length=0)
    fig.tight_layout()
    out = FIG_DIR / "bpe_compression_curve.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: List[str]) -> None:
    figures_only = "--figures" in argv
    t_start = time.perf_counter()
    if not figures_only:
        demo_toy()
    tok, text, raw, _ = demo_paper()
    rows = demo_compression(tok, text, raw)
    if figures_only:
        out = make_figure(rows, len(text), len(pretokenize(text)))
        print("wrote", out)
    else:
        demo_paper_encoding(tok, text)
        demo_gpt2(tok, text)
        demo_wordpiece_sentencepiece()
        demo_unigram()
        demo_vocab_params()
    print(f"total wall time: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
