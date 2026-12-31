"""Small reproducible checks and delayed exercise solutions for all eight parts."""
import argparse
import json

from core import (EOS_ID, corpus_counts, decode, decode_bytes, encode, frame, pair_counts,
                  prepare_records, replace_pair, text_bytes, train, train_records,
                  unframe, vocabulary)
from model import dumps_model, loads_model


def part1():
    text = "Aé🙂\n"
    print("Python elements:", len(text))
    print("Code points:", [ord(character) for character in text])
    print("UTF-8 bytes:", text_bytes(text))
    print("Byte count:", len(text_bytes(text)))
    print("Same appearance, same string:", "é" == "e\u0301")
    print("Composed/decomposed lengths:", len("é"), len("e\u0301"))
    print("Decomposed bytes:", text_bytes("e\u0301"))
    print("é payload bits:", format(ord("é"), "011b"))
    print("é UTF-8 byte bits:", [format(value, "08b") for value in text_bytes("é")])


def part2():
    ids = text_bytes("Aé")
    vocab = vocabulary(())
    print("IDs:", ids)
    print("Payloads:", [vocab[token_id].hex() for token_id in ids])
    print("Joined:", b"".join(vocab[token_id] for token_id in ids))
    print("Restored:", decode(ids, ()))
    print("Empty:", repr(decode([], ())))
    print("Byte values supported:", len(vocab))


def part3():
    ids = text_bytes("aaaa")
    print("Counts:", pair_counts(ids))
    print("Replacement:", replace_pair(ids, (97, 97), 256))
    print("Odd tail:", replace_pair(text_bytes("aaaaa"), (97, 97), 256))
    print("Input unchanged:", ids)
    print("Other boundaries:", pair_counts([]), pair_counts([97]))


def part4():
    records = [("abab!", 2), ("abab?", 1)]
    sequences, weights = prepare_records(records)
    print("Weighted counts:", corpus_counts(sequences, weights))
    rules = train_records(records, 8)
    print("Rules:", rules)
    print("New payloads:", [vocabulary(rules)[256 + rank] for rank in range(len(rules))])
    print("Boundary-safe:", train_records([("a", 1), ("b", 1)], 3))
    print("Tie on babab:", train("babab", 1))
    print("Reversed record order:", train_records(list(reversed(records)), 8) == rules)


def part5():
    rules = train("abababcccc", 2)
    events = []
    ids = encode("abcccc", rules, events.append)
    print("Frozen rules:", rules)
    print("Held-out counts:", pair_counts(text_bytes("abcccc")))
    print("Selected pairs:", [event["pair"] for event in events if event["action"] == "select"])
    print("Encoded IDs:", ids)
    print("Unseen text:", encode("界", rules))
    print("Rules unchanged:", rules)


def part6():
    print("Partial payload:", decode_bytes([195], ()).hex())
    try:
        decode([195], ())
    except UnicodeDecodeError:
        print("Partial text: UnicodeDecodeError")
    print("Assembled text:", decode([195, 169], ()))
    print("Literal text:", encode("<eos>", ()))
    print("Explicit frame:", frame("<eos>", ()))
    print("Restored frame:", unframe(frame("<eos>", ()), ()))
    try:
        decode([EOS_ID], ())
    except ValueError:
        print("Control in ordinary decode: ValueError")


def part7():
    rules = train("abababcccc", 2)
    document = dumps_model(rules)
    print(document, end="")
    restored = loads_model(document)
    print("Same rules:", restored == rules)
    print("Same encoding:", encode("abcccc", restored))
    data = json.loads(document)
    data["rules"][0][0] = -1
    try:
        loads_model(json.dumps(data))
    except ValueError:
        print("Negative operand: rejected")


def measure(text, rules):
    byte_count = len(text_bytes(text))
    token_count = len(encode(text, rules))
    ratio = None if token_count == 0 else byte_count / token_count
    return byte_count, token_count, ratio


def part8():
    training = "cacao cacao cacao"
    rules = train(training, 6)
    for text in (training, "cacao café", "🐙界", ""):
        byte_count, token_count, ratio = measure(text, rules)
        print(repr(text), "bytes=", byte_count, "tokens=", token_count, "bytes/token=", ratio)
    print("Training rules:", rules)
    print("Held-out round trip:", decode(encode("cacao café", rules), rules) == "cacao café")


def exercise1():
    text = "Z界\t"
    point = ord("界")
    assert point == int("754C", 16) == 30028
    payload = format(point, "016b")
    assert payload == "0111010101001100"
    groups = (payload[:4], payload[4:10], payload[10:])
    assert groups == ("0111", "010101", "001100")
    byte_bits = ["1110" + groups[0], "10" + groups[1], "10" + groups[2]]
    assert byte_bits == ["11100111", "10010101", "10001100"]
    derived = [int(bits, 2) for bits in byte_bits]
    assert derived == [231, 149, 140] == text_bytes("界")
    whole = [ord("Z")] + derived + [ord("\t")]
    assert whole == text_bytes(text)
    print("Code points:", [ord(character) for character in text])
    print("Bytes:", whole)
    print("Lengths:", len(text), len(text_bytes(text)))
    print("Joiner sequence elements:", len("👩\u200d🔬"))


def exercise2():
    print("é from IDs:", decode([195, 169], ()))
    print("NUL survives:", repr(decode([0, 65], ())))
    print("Merged identity:", vocabulary(((97, 98),))[256])
    print("ID is not a byte:", 256 > 255)


def exercise3():
    ids = text_bytes("abababa")
    print("Counts:", pair_counts(ids))
    print("Merge ab:", replace_pair(ids, (97, 98), 256))
    print("Merge ba:", replace_pair(ids, (98, 97), 256))
    print("aaaaaa:", pair_counts([97] * 6), replace_pair([97] * 6, (97, 97), 256))


def exercise4():
    records = [("xyxy!", 1), ("xyxy?", 2)]
    print("Counts:", corpus_counts(*prepare_records(records)))
    print("Rules:", train_records(records, 4))
    print("Weighted singleton:", train_records([("ab", 2)], 1))
    print("No boundary pair:", train_records([("a", 3), ("b", 3)], 4))


def exercise5():
    rules = train("abababcccc", 2)
    print("Changed input:", encode("ccabccab", rules))
    print("Unseen emoji:", encode("🐙", rules))
    print("Empty:", encode("", rules))
    print("Same bytes, different segmentation:", decode([97, 98], rules) == decode([256], rules))


def exercise6():
    print("Octopus assembled:", decode([240, 159, 144, 153], ()))
    print("Literal delimiter:", decode(encode("</w>", ()), ()))
    for ids in ([EOS_ID, EOS_ID], [256], [255], [True]):
        try:
            unframe(ids, ()) if ids[-1] == EOS_ID else decode(ids, ())
        except (ValueError, TypeError) as error:
            print(repr(ids), type(error).__name__)


def exercise7():
    for replacement in ([[256, 97]], [[97, True]], [[97, 98], [97, 98]]):
        data = json.loads(dumps_model(()))
        data["rules"] = replacement
        try:
            loads_model(json.dumps(data))
        except ValueError as error:
            print(replacement, "->", str(error))


def exercise8():
    heldout = "xyxy!"
    for training in ("xyxy xyxy", "abcd abcd"):
        rules = train(training, 4)
        print(repr(training), "->", measure(heldout, rules))
        print("round trip:", decode(encode(heldout, rules), rules) == heldout)


UNITS = {function.__name__: function for function in (
    part1, part2, part3, part4, part5, part6, part7, part8,
    exercise1, exercise2, exercise3, exercise4, exercise5, exercise6, exercise7, exercise8)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=UNITS, required=True)
    args = parser.parse_args()
    UNITS[args.unit]()


if __name__ == "__main__":
    main()
