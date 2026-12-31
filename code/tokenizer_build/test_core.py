"""Independent examples, exhaustive small domains, and round-trip properties."""
import itertools
import random
import pytest

from core import (EOS_ID, decode, decode_bytes, encode, frame, pair_counts,
                  replace_pair, text_bytes, train, train_records, corpus_counts, prepare_records, unframe, vocabulary)
from trace import PRESETS, export_trace


def test_representation_and_normalization_are_distinct():
    assert text_bytes("Aé🐙") == [65, 195, 169, 240, 159, 144, 153]
    assert len("e\u0301") == 2 and len("é") == 1
    assert text_bytes("e\u0301") == [101, 204, 129]
    assert decode(encode("é e\u0301\x00\r\n", ()), ()) == "é e\u0301\x00\r\n"


def test_overlap_counts_positions_not_simultaneous_replacements():
    assert pair_counts([97] * 4) == {(97, 97): 3}
    assert replace_pair([97] * 4, (97, 97), 256) == [256, 256]
    assert replace_pair([97] * 5, (97, 97), 256) == [256, 256, 97]
    assert train("aaaa", 4) == ((97, 97),)


def test_tie_uses_integer_pair_order_not_insertion_order():
    assert list(pair_counts(text_bytes("baba"))) == [(98, 97), (97, 98)]
    # Both eligible pairs occur twice in this case; ba is inserted first.
    assert train("babab", 1) == ((97, 98),)
    assert train("baba", 1) == ((98, 97),)


def test_frequency_is_not_encoding_rank():
    rules = train("abababcccc", 2)
    assert rules == ((97, 98), (99, 99))
    events = []
    assert encode("abcccc", rules, events.append) == [256, 257, 257]
    assert [event["pair"] for event in events if event["action"] == "select"] == [[97, 98], [99, 99]]
    assert pair_counts(text_bytes("abcccc"))[(99, 99)] == 3


@pytest.mark.parametrize("text", ["", "a", "ab", "🐙", "a\x00b\r\n", "<eos>"])
def test_zero_merges_and_exact_whitespace(text):
    assert train(text, 0) == ()
    assert encode(text, ()) == list(text.encode())
    assert decode(encode(text, ()), ()) == text


def test_empty_and_stop_without_learning_singletons():
    assert train("", 8) == train("a", 8) == train("ab", 8) == ()
    assert pair_counts([]) == pair_counts([1]) == {}
    assert replace_pair([], (1, 2), 256) == []
    assert encode("", ()) == [] and decode([], ()) == ""


def test_byte_payloads_can_be_invalid_individually():
    assert decode_bytes([195], ()) == b"\xc3"
    with pytest.raises(UnicodeDecodeError):
        decode([195], ())
    assert decode([195, 169], ()) == "é"
    with pytest.raises(UnicodeDecodeError):
        decode([255], ())


def test_controls_are_explicit_and_literal_text_is_ordinary():
    rules = train("<eos><eos>", 8)
    ids = encode("<eos>", rules)
    assert EOS_ID not in ids and decode(ids, rules) == "<eos>"
    assert unframe(frame("<eos>", rules), rules) == "<eos>"
    assert unframe([EOS_ID], ()) == ""
    for bad in ([], [1], [EOS_ID, EOS_ID], [-1.0], [False]):
        with pytest.raises((ValueError, TypeError)):
            unframe(bad, ())
    with pytest.raises(ValueError):
        decode([EOS_ID], ())


@pytest.mark.parametrize("bad", [True, False, -1, 1.5, "2", None])
def test_invalid_merge_budgets(bad):
    with pytest.raises(ValueError):
        train("abab", bad)


@pytest.mark.parametrize("bad", [None, b"ab", 12, ["a"]])
def test_non_text_inputs(bad):
    with pytest.raises(TypeError):
        text_bytes(bad)


def test_surrogates_do_not_silently_replace_text():
    with pytest.raises(UnicodeEncodeError):
        text_bytes("\ud800")


@pytest.mark.parametrize("bad", [[True], [-1], [1.0], ["1"], None, "ab"])
def test_invalid_ordinary_ids(bad):
    with pytest.raises((TypeError, ValueError)):
        decode_bytes(bad, ())
    with pytest.raises((TypeError, ValueError)):
        pair_counts(bad)


@pytest.mark.parametrize("bad", [[], ((256, 97),), ((97, 98), (97, 98)),
                                 ((True, 97),), ((1,),), ([1, 2],)])
def test_invalid_models_fail_before_encoding(bad):
    with pytest.raises((TypeError, ValueError)):
        encode("", bad)


def test_unknown_id_and_replacement_does_not_mutate_input():
    with pytest.raises(ValueError):
        decode([256], ())
    ids = [1, 2, 1, 2, 3]
    assert replace_pair(ids, (1, 2), 256) == [256, 256, 3]
    assert ids == [1, 2, 1, 2, 3]


def test_exhaustive_small_rewrite_matches_independent_string_partition():
    # Independent oracle: str.replace uses left-to-right non-overlapping matches.
    for size in range(8):
        for sequence in itertools.product((0, 1), repeat=size):
            for pair in itertools.product((0, 1), repeat=2):
                text = "".join(map(str, sequence))
                expected = [int(c) for c in text.replace("".join(map(str, pair)), "2")]
                assert replace_pair(sequence, pair, 2) == expected


def test_exhaustive_training_encoding_and_independent_payload_invariant():
    for size in range(8):
        for chars in itertools.product("ab", repeat=size):
            text = "".join(chars)
            events = []
            rules = train(text, 6, events.append)
            assert rules == train(text, 6)
            for event in events:
                vocab = vocabulary(tuple(map(tuple, event["rules"])))
                assert b"".join(vocab[i] for i in event["sequences"][0]) == text.encode()
            final_train = events[-1]["sequences"][0]
            assert encode(text, rules) == final_train
            for heldout in (text, "baaba", "é🐙", ""):
                assert decode(encode(heldout, rules), rules) == heldout


def test_random_unicode_and_raw_byte_roundtrips():
    rng = random.Random(7231)
    alphabet = "ab cd\t\r\n\x00é界🐙e\u0301<eos>"
    for _ in range(100):
        training = "".join(rng.choice(alphabet) for _ in range(rng.randrange(80)))
        heldout = "".join(rng.choice(alphabet) for _ in range(rng.randrange(80)))
        rules = train(training, rng.randrange(16))
        assert decode(encode(heldout, rules), rules) == heldout
    assert decode_bytes(list(range(256)), ()) == bytes(range(256))


@pytest.mark.parametrize("label,training,heldout,budget", PRESETS)
def test_every_trace_frame_reconstructs_its_source(label, training, heldout, budget):
    trace = export_trace(training, heldout, budget, label)
    for event in trace["events"]:
        source = training if event["stage"] == "train" else heldout
        assert bytes(value for token in event["tokens"] for value in token["bytes"]) == source.encode()
        assert event["sequences"][0] == [token["id"] for token in event["tokens"]]
        assert event["counts"] == sorted(event["counts"], key=(
            (lambda row: (-row["count"], row["pair"])) if event["stage"] == "train" else
            (lambda row: (row["rank"] is None, row["rank"] or 0, row["pair"]))))


def test_trace_is_detached_and_rejects_unbounded_requests():
    events = []
    train("aaaa", 2, events.append)
    events[0]["sequences"][0].clear()
    assert events[1]["sequences"][0] == [97] * 4
    for training, heldout, budget in (("a" * 129, "", 1), ("", "🐙" * 33, 1), ("", "", 13)):
        with pytest.raises(ValueError):
            export_trace(training, heldout, budget)


def test_weighted_corpus_hand_trace_and_explicit_record_boundaries():
    records = [("abab!", 2), ("abab?", 1)]
    assert corpus_counts(*prepare_records(records)) == {(97, 98): 6, (98, 97): 3, (98, 33): 2, (98, 63): 1}
    events = []
    rules = train_records(records, 8, events.append)
    assert rules == ((97, 98), (256, 256), (257, 33))
    assert [e["sequences"] for e in events if e["action"] == "replace"] == [
        [[256, 256, 33], [256, 256, 63]], [[257, 33], [257, 63]], [[258], [257, 63]]]
    assert events[-1]["reason"] == "no repeated pair"
    assert train_records(list(reversed(records)), 8) == rules
    assert train_records([("a", 3), ("b", 3)], 8) == ()
    assert train_records([("ab", 2)], 1) == ((97, 98),)
    assert train_records([], 5) == ()
    for event in events:
        current = tuple(map(tuple, event["rules"]))
        for (text, _), ids in zip(records, event["sequences"], strict=True):
            assert decode(ids, current) == text


@pytest.mark.parametrize("records", ["abc", ["abc"], [("a", 0)], [("a", -2)],
                                     [("a", True)], [("a", 1.2)], [(b"a", 1)], [("a",)], [None]])
def test_invalid_corpus_records(records):
    with pytest.raises((TypeError, ValueError)):
        train_records(records, 1)


def ordered_rule_reference(text, rules):
    ids = text_bytes(text)
    for rank, pair in enumerate(rules):
        ids = replace_pair(ids, pair, 256 + rank)
    return ids


def test_encoder_against_independent_ordered_rule_control_flow():
    rng = random.Random(5803)
    cases = ["".join(c) for size in range(7) for c in itertools.product("ab", repeat=size)]
    cases += ["é🐙 e\u0301", "<eos>\x00\r\n", "abcccc"]
    models = [train("babab", 8), train("abababcccc", 2), train("éé 🐙🐙", 12), ()]
    models += [train("".join(rng.choice("abc é🐙") for _ in range(70)), 12) for _ in range(12)]
    for rules in models:
        for text in cases:
            assert encode(text, rules) == ordered_rule_reference(text, rules)
