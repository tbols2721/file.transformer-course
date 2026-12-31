"""Read-only milestone checks for the learner's own, explicitly selected code.

This executes the Python file the learner names. It writes no learner files,
and passing these examples does not certify the independent research project.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(core, part, path):
    assert core.text_bytes("Aé🙂\n") == [65, 195, 169, 240, 159, 153, 130, 10]
    assert core.text_bytes("") == []
    if part >= 2:
        vocab = core.byte_vocabulary()
        assert len(vocab) == 256 and b"".join(vocab[i] for i in range(256)) == bytes(range(256))
        for good in ([], (), [0, 255, 256, 999], (0, 255, 256, 999)):
            before = tuple(good)
            assert core.require_ids(good) is None
            assert tuple(good) == before, "validation must not alter the input"
        for bad in ([True], [-1], [1.0]):
            try:
                core.require_ids(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("ordinary IDs must reject Boolean, negative, and float values")
    if part >= 3:
        ids = [97] * 5
        assert core.pair_counts(ids) == {(97, 97): 4}
        assert core.replace_pair(ids, (97, 97), 256) == [256, 256, 97]
        assert ids == [97] * 5
        assert core.pair_counts([]) == {}
        mixed = [9, 97, 98, 8, 97, 98, 7]
        assert core.replace_pair(mixed, (97, 98), 256) == [9, 256, 8, 256, 7]
        assert mixed == [9, 97, 98, 8, 97, 98, 7]
    if part >= 4:
        rules = core.train_records([("xyxy!", 1), ("xyxy?", 2)], 4)
        assert rules == ((120, 121), (256, 256), (257, 63))
        assert core.vocabulary(rules)[258] == b"xyxy?"
        assert core.train("babab", 1) == ((97, 98),)
        assert core.train_records([("a", 3), ("b", 3)], 4) == ()
    if part >= 5:
        rules = ((97, 98), (99, 99))
        events = []
        assert core.encode("abcccc", rules, events.append) == [256, 257, 257]
        assert [e["pair"] for e in events if e["action"] == "select"] == [[97, 98], [99, 99]]
        assert core.encode("界", rules) == [231, 149, 140]
    if part >= 6:
        for text in ("", "é e\u0301 🐙", "<eos></w>\t\x00\n"):
            assert core.decode(core.encode(text, ()), ()) == text
            assert core.unframe(core.frame(text, ()), ()) == text
        assert core.decode_bytes([195], ()) == b"\xc3"
        try:
            core.decode([195], ())
        except UnicodeDecodeError:
            pass
        else:
            raise AssertionError("partial UTF-8 must fail strict text decoding")
    if part >= 7:
        model = load(path.with_name("model.py"), "learner_model")
        rules = core.train("abababcccc", 2)
        document = model.dumps_model(rules)
        assert model.loads_model(document) == rules
        assert core.encode("abcccc", model.loads_model(document)) == [256, 257, 257]
        expected = {"version": 1, "algorithm": "byte-bpe-min2-lexicographic",
                    "eos_id": -1, "rules": [[97, 98], [99, 99]]}
        assert json.loads(document) == expected, "save the complete versioned model contract"
        assert model.loads_model(json.dumps(expected)) == rules
        malformed = [("missing metadata", {"rules": []})]
        for label, field, value in (
                ("unsupported version", "version", 2),
                ("Boolean version", "version", True),
                ("unsupported algorithm", "algorithm", "other"),
                ("incompatible control", "eos_id", 0),
                ("forward reference", "rules", [[256, 97]]),
                ("Boolean operand", "rules", [[97, True]]),
                ("wrong pair shape", "rules", [[97]]),
                ("duplicate rule", "rules", [[97, 98], [97, 98]])):
            malformed.append((label, {**expected, field: value}))
        documents = [(label, json.dumps(data)) for label, data in malformed]
        documents.append(("document byte limit", " " * 65_537 + json.dumps(expected)))
        for label, bad_document in documents:
            try:
                model.loads_model(bad_document)
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError(f"model loader must reject {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--part", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args()
    path = args.file.resolve()
    if not path.is_file():
        parser.error("Create your learner core.py first; this checker does not create or overwrite it.")
    try:
        core = load(path, "core")
        check(core, args.part, path)
    except (AssertionError, AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        raise SystemExit(f"Part {args.part} check failed: {type(error).__name__}: {error}")
    print(f"Part {args.part} checks passed. Explain the invariant before continuing.")


if __name__ == "__main__":
    main()
