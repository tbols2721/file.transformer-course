"""Export bounded, complete snapshots from core.py; never tokenize in JavaScript."""
import argparse
import hashlib
import json
from pathlib import Path

from core import decode, decode_bytes, encode, pair_counts, text_bytes, train, vocabulary

SCHEMA = "tokenizer-build-trace-v1"
MAX_BYTES = 128
MAX_MERGES = 12
MAX_EVENTS = 160
MAX_FILE_BYTES = 512_000


def lanes(text):
    points = []
    offset = 0
    for character in text:
        payload = text_bytes(character)
        points.append({"text": character, "codepoint": ord(character),
                       "start": offset, "end": offset + len(payload), "bytes": payload})
        offset += len(payload)
    return {"text": text, "bytes": text_bytes(text), "points": points}


def enrich(event, text):
    event = dict(event, ids=event["sequences"][0])
    rules = tuple(tuple(pair) for pair in event["rules"])
    vocab = vocabulary(rules)
    offset = 0
    tokens = []
    for token_id in event["ids"]:
        payload = list(vocab[token_id])
        tokens.append({"id": token_id, "start": offset, "end": offset + len(payload),
                       "bytes": payload})
        offset += len(payload)
    counts = pair_counts(event["ids"])
    ranks = {pair: rank for rank, pair in enumerate(rules)}
    rows = [{"pair": list(pair), "count": count, "rank": ranks.get(pair),
             "positions": [i for i in range(len(event["ids"]) - 1)
                           if tuple(event["ids"][i:i + 2]) == pair]}
            for pair, count in sorted(counts.items())]
    # Selection orders are presentation metadata produced by Python, not JS logic.
    if event["stage"] == "train":
        rows.sort(key=lambda row: (-row["count"], row["pair"]))
    else:
        rows.sort(key=lambda row: (row["rank"] is None,
                                  row["rank"] if row["rank"] is not None else 0, row["pair"]))
    learned = [{"rank": rank, "id": 256 + rank, "pair": list(pair),
                "bytes": list(vocab[256 + rank])} for rank, pair in enumerate(rules)]
    result = dict(event, tokens=tokens, counts=rows, learned=learned)
    assert [value for token in tokens for value in token["bytes"]] == text_bytes(text)
    return result


def export_trace(training, heldout, max_merges, label="Custom replay"):
    for text in (training, heldout):
        if len(text_bytes(text)) > MAX_BYTES:
            raise ValueError(f"each text must be at most {MAX_BYTES} UTF-8 bytes")
    if type(max_merges) is not int or not 0 <= max_merges <= MAX_MERGES:
        raise ValueError(f"max_merges must be an integer from 0 to {MAX_MERGES}")
    if not isinstance(label, str) or len(label) > 80:
        raise ValueError("label must be text of at most 80 code points")
    events = []
    rules = train(training, max_merges, events.append)
    ids = encode(heldout, rules, events.append)
    assert rules == train(training, max_merges)
    assert ids == encode(heldout, rules)
    for action in ("payloads", "join", "text"):
        events.append({"stage": "decode", "action": action, "sequences": [list(ids)],
                       "rules": [list(pair) for pair in rules], "pair": None, "reason": ""})
    frames = [enrich(event, training if event["stage"] == "train" else heldout) for event in events]
    assert decode(ids, rules) == heldout
    assert list(decode_bytes(ids, rules)) == text_bytes(heldout)
    assert len(frames) <= MAX_EVENTS
    result = {"schema": SCHEMA, "label": label, "max_merges": max_merges,
            "source_sha256": hashlib.sha256(Path(__file__).with_name("core.py").read_bytes()).hexdigest(),
            "training": lanes(training), "heldout": lanes(heldout), "events": frames}
    serialize_trace(result)
    return result


def serialize_trace(trace):
    """Serialize the complete replay within the browser import byte budget."""
    document = json.dumps(trace, ensure_ascii=True, indent=2) + "\n"
    if len(document.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError(
            f"trace file exceeds {MAX_FILE_BYTES:,} bytes; shorten the texts "
            "or reduce --merges and export again")
    return document


PRESETS = (
    ("Repeated syllables", "cacao cacao cacao", "cacao café", 6),
    ("Overlap: aaaa", "aaaa", "aaaaa", 4),
    ("Frequency versus frozen rank", "abababcccc", "abcccc", 2),
    ("Tied counts", "babab", "babab", 2),
    ("Multibyte pieces", "éé 🐙🐙", "é🐙界", 5),
    ("Whitespace and literal controls", "a  a\na  a\n", "<eos>\t a\n", 4),
    ("Zero merges", "café", "A🐙", 0),
    ("Empty input", "", "", 3),
    ("Combining mark", "e\u0301e\u0301", "é e\u0301", 3),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--merges", type=int, default=4)
    parser.add_argument("--label", default="Custom replay")
    args = parser.parse_args()
    try:
        trace = export_trace(args.training, args.heldout, args.merges, args.label)
        document = serialize_trace(trace)
    except (ValueError, TypeError, UnicodeError) as error:
        parser.error(str(error))
    print(document, end="")


if __name__ == "__main__":
    main()
