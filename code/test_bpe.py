"""Tests for code/08_bpe_from_scratch.py.  Run: .venv/bin/python -m pytest code/test_bpe.py -q"""

import importlib.util
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bpe", HERE / "08_bpe_from_scratch.py")
bpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bpe)

TOY = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
TOY_MERGES = [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w"), ("n", "e")]


@pytest.fixture(scope="module")
def toy():
    return bpe.BPETokenizer().train_from_counts(TOY, n_merges=6)


@pytest.fixture(scope="module")
def paper_text():
    return bpe.PAPER.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def paper_tok(paper_text):
    return bpe.BPETokenizer().train(paper_text, vocab_size=1000)


# ---------------------------------------------------------------- primitives
def test_pretokenize_is_lossless():
    s = "  a  bb\n\n   c\t d "
    chunks = bpe.pretokenize(s)
    assert "".join(chunks) == s
    assert chunks == ["  ", "a", "  ", "bb", "\n\n   ", "c", "\t ", "d", " "]


def test_merge_pair_merges_every_occurrence():
    assert bpe.merge_pair(("a", "b", "a", "b", "c"), ("a", "b")) == ("ab", "ab", "c")
    assert bpe.merge_pair(("a", "a", "a"), ("a", "a")) == ("aa", "a")  # left to right, no overlap


def test_pair_counts_weighted_by_frequency():
    counts = bpe.get_pair_counts({("l", "o", "w"): 5, ("l", "o"): 2})
    assert counts[("l", "o")] == 7 and counts[("o", "w")] == 5


# ---------------------------------------------------------------- toy corpus
def test_toy_merges_match_chapter_5(toy):
    assert toy.merges == TOY_MERGES


def test_toy_encoding_of_lowest(toy):
    assert toy.encode_word("lowest") == ("low", "est</w>")
    assert toy.decode(toy.encode("lowest")) == "lowest"


def test_special_token_ids(toy, paper_tok):
    for t in (toy, paper_tok):
        assert (t.pad_id, t.bos_id, t.eos_id, t.unk_id) == (0, 1, 2, 3)
        assert t.id_to_token[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
        ids = t.encode("low", add_special=True)
        assert ids[0] == t.bos_id and ids[-1] == t.eos_id
        assert t.decode(ids) == "low"            # specials are dropped on decode


def test_unknown_character_maps_to_unk(toy):
    ids = toy.encode("zoo")
    assert ids[0] == toy.unk_id
    assert toy.decode(ids) == "<unk>oo"


# ---------------------------------------------------------------- paper corpus
def test_round_trip_on_paper_text(paper_tok, paper_text):
    ids = paper_tok.encode(paper_text)
    assert paper_tok.decode(ids) == paper_text                      # raw file, incl. newlines
    norm = bpe.normalize_ws(paper_text)
    assert paper_tok.decode(paper_tok.encode(norm)) == norm           # normalized text


def test_ids_below_vocab_size_and_no_unk(paper_tok, paper_text):
    ids = paper_tok.encode(paper_text)
    assert len(paper_tok) == 1000
    assert 0 <= min(ids) and max(ids) < len(paper_tok)
    assert paper_tok.unk_id not in ids


def test_encoding_is_deterministic(paper_tok, paper_text):
    sample = paper_text[:5000]
    a = paper_tok.encode(sample)
    paper_tok._cache.clear()
    b = paper_tok.encode(sample)
    assert a == b
    # a freshly trained tokenizer gives the same merges and ids
    again = bpe.BPETokenizer().train(paper_text, vocab_size=1000)
    assert again.merges == paper_tok.merges and again.encode(sample) == a


def test_encoding_reproduces_training_segmentation(toy, paper_tok):
    # replaying merges by rank gives every training word exactly the split it had when training stopped
    for t in (toy, paper_tok):
        assert len(t.training_segmentation) > 0
        for word, symbols in t.training_segmentation.items():
            assert t.encode_word(word) == symbols
    assert len(paper_tok.training_segmentation) == 2230


def test_truncated_tokenizer_equals_shorter_training(paper_tok, paper_text):
    small = bpe.BPETokenizer().train(paper_text, vocab_size=300)
    trunc = paper_tok.truncated(len(small.merges))
    assert trunc.merges == small.merges
    assert trunc.encode(paper_text[:3000]) == small.encode(paper_text[:3000])


def test_more_merges_never_more_tokens(paper_tok, paper_text):
    norm = bpe.normalize_ws(paper_text)
    n = [len(paper_tok.truncated(k).encode(norm)) for k in (0, 100, 300, 600, 891)]
    assert n == sorted(n, reverse=True)
    # zero merges == character tokenizer plus one </w> symbol per word
    n_words = sum(bpe.count_words(norm).values())
    assert n[0] == len(norm) + n_words


# ---------------------------------------------------------------- unigram / gpt-2 table
def test_viterbi_matches_brute_force():
    probs = {"l": .1, "o": .1, "w": .1, "e": .1, "s": .1, "t": .1, "lo": .1, "low": .3, "est": .3, "west": .05}
    best, lp = bpe.viterbi_unigram("lowest", probs)
    brute = max(bpe.all_segmentations("lowest", probs), key=lambda x: x[1])
    assert best == brute[0] == ["low", "est"]
    assert math.isclose(lp, brute[1])


def test_bytes_to_unicode_is_a_bijection_over_256_bytes():
    table = bpe.bytes_to_unicode()
    assert sorted(table) == list(range(256))
    assert len(set(table.values())) == 256
    assert table[32] == "Ġ" and table[65] == "A"


# --------------------------------------------------- data/control identity regressions
@pytest.mark.parametrize("spelling", [bpe.EOW, *bpe.SPECIAL_TOKENS])
@pytest.mark.parametrize("budget", [0, 2, 4, 20])
@pytest.mark.parametrize("embedded", [False, True])
def test_literal_control_spellings_are_data(spelling, budget, embedded):
    text = "a" + spelling + "b" if embedded else spelling
    t = bpe.BPETokenizer().train_from_counts({text: 1}, budget)
    ids = t.encode(text)
    assert t.unk_id not in ids
    assert all(i >= 4 for i in ids)
    assert t.decode(ids) == text
    assert t.decode(ids, skip_special=False) == text
    assert (t.pad_id, t.bos_id, t.eos_id, t.unk_id) == (0, 1, 2, 3)
    assert t.training_segmentation[text] == t.encode_word(text)
    assert t.encode_word_trace(text)[-1][1] == t.encode_word(text)
    wrapped = t.encode(text, add_special=True)
    assert wrapped == [1] + ids + [2]
    assert t.decode(wrapped) == text
    assert t.decode(wrapped, skip_special=False) == "<bos>" + text + "<eos>"


def test_colliding_pad_label_cannot_overwrite_control_identity():
    t = bpe.BPETokenizer().train_from_counts({"<pad>": 1}, 4)
    assert t.id_to_token[0] == t.id_to_token[13] == "<pad>"
    assert t.vocab["<pad>"] == t.pad_id == 0
    assert t.encode("<pad>") == [13, 9]
    assert t.decode([0, 13, 9]) == "<pad>"
    assert t.decode([0, 13, 9], skip_special=False) == "<pad><pad>"


@pytest.mark.parametrize("budget", [0, 2, 5, 12, 80])
def test_marker_identity_stays_distinct_through_truncation(budget):
    counts = {"x": 2, "x</w>": 3, "a</w>b": 1, "</w></w>": 2, "<pad><eos>": 1}
    t = bpe.BPETokenizer().train_from_counts(counts, budget)
    for cut in range(len(t.merges) + 1):
        direct = bpe.BPETokenizer().train_from_counts(counts, cut)
        prefix = t.truncated(cut)
        assert prefix.merges == direct.merges
        assert prefix.id_to_token == direct.id_to_token
        for word in counts:
            assert prefix.encode(word) == direct.encode(word)
            assert prefix.decode(prefix.encode(word)) == word
            assert prefix.encode_word(word) == direct.training_segmentation[word]
        assert (prefix.pad_id, prefix.bos_id, prefix.eos_id, prefix.unk_id) == (0, 1, 2, 3)


@pytest.mark.parametrize("budget", [0, 2, 12, 80])
def test_raw_whitespace_empty_unknown_and_repeated_training(budget):
    raw = "  a</w>b\t<pad>\n<bos><eos><unk>\r\n"
    size = 5 + len(set(raw)) + budget
    t = bpe.BPETokenizer().train(raw, size)
    for text in (raw, "", " \t\r\n", "<unk>"):
        ids = t.encode(text)
        assert t.unk_id not in ids
        assert t.decode(ids) == text
    assert t.encode("", add_special=True) == [1, 2]
    assert t.decode([0, 1, 2]) == ""
    assert t.decode([0, 1, 2], skip_special=False) == "<pad><bos><eos>"
    assert t.encode("☃") == [3, t.vocab[bpe.EOW]]
    assert t.decode(t.encode("☃")) == "<unk>"
    # Cache, merge rules and payload tables must all be replaced on a new fit.
    t.train("hi \n", 20)
    fresh = bpe.BPETokenizer().train("hi \n", 20)
    for text in ("hi \n", "a</w>b", "<pad>"):
        assert t.encode(text) == fresh.encode(text)
        assert t.decode(t.encode(text)) == fresh.decode(fresh.encode(text))
    assert t.merges == fresh.merges
    assert t.id_to_token == fresh.id_to_token


@pytest.mark.parametrize("alphabet", [list("ab \t\n"), list("ba \t\na"), ["a"], [],
    ["a", "b", "<pad>", "</w>", ""]])
def test_explicit_alphabet_preserves_order_duplicates_and_data_identity(alphabet):
    t = bpe.BPETokenizer().train_from_counts({"ab": 1}, 0, alphabet=iter(alphabet))
    assert t.id_to_token[4:4 + len(alphabet)] == alphabet
    assert (t.pad_id, t.bos_id, t.eos_id, t.unk_id) == (0, 1, 2, 3)
    if "a" in alphabet:
        assert t.encode("a")[0] == 4 + max(i for i, item in enumerate(alphabet) if item == "a")
    assert t.decode(t.encode("ab")) == ("a" if "a" in alphabet else "<unk>") + ("b" if "b" in alphabet else "<unk>")
    # Whitespace must also be covered; otherwise its unknown fallback stays visible.
    assert t.decode(t.encode(" ")) == (" " if " " in alphabet else "<unk>")


def test_empty_training_and_display_helpers():
    t = bpe.BPETokenizer().train("", 5)
    assert t.id_to_token == bpe.SPECIAL_TOKENS + [bpe.EOW]
    assert t.encode("") == [] and t.decode([]) == ""
    assert t.decode(t.encode("", add_special=True)) == ""
    assert bpe.word_to_symbols("a</w>b") == tuple("a</w>b") + (bpe.EOW,)
    assert "".join(bpe.pretokenize(" \t<pad>\n")) == " \t<pad>\n"


def test_arbitrary_marker_rich_strings_round_trip():
    # Deterministic changed combinations, not just the fitted word list.
    import itertools
    pieces = ["a", "</w>", "<pad>", "<bos>", "<eos>", "<unk>", " \t\n", "é"]
    raw = " ".join(pieces)
    full = bpe.BPETokenizer().train(raw, 200)
    for budget in (0, 2, len(full.merges)):
        t = full.truncated(budget)
        for parts in itertools.product(pieces, repeat=2):
            text = "".join(parts)
            assert t.decode(t.encode(text)) == text
            assert t.unk_id not in t.encode(text)


def test_learned_data_can_cover_an_explicitly_omitted_base_character():
    # Full base-character coverage is sufficient, but not necessary for a
    # particular text when a learned symbol contains the missing characters.
    t = bpe.BPETokenizer().train_from_counts({"ab": 1}, 1, alphabet=[])
    assert t.encode("ab") == [5, 4]
    assert t.decode(t.encode("ab")) == "ab"
    assert t.decode(t.encode("a")) == "<unk>"
