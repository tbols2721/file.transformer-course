"""A bounded JSON interchange format, deliberately separate from pickle/code."""
# region imports
import json
from core import EOS_ID, require_ids, vocabulary

MAX_JSON_BYTES = 65_536
MAX_RULES = 256
MAX_PAYLOAD_BYTES = 4_096
MAX_TOTAL_PAYLOAD_BYTES = 65_536
# endregion


# region unique_object
def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result
# endregion


# region loads_model
def loads_model(document):
    if not isinstance(document, str):
        raise TypeError("model document must be text")
    if len(document.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("model document exceeds the byte limit")
    try:
        data = json.loads(document, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError("invalid model JSON") from error
    if not isinstance(data, dict) or set(data) != {"version", "algorithm", "eos_id", "rules"}:
        raise ValueError("model fields do not match version 1")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported model version")
    if data["algorithm"] != "byte-bpe-min2-lexicographic":
        raise ValueError("unsupported algorithm")
    if type(data["eos_id"]) is not int or data["eos_id"] != EOS_ID:
        raise ValueError("incompatible control identity")
    raw_rules = data["rules"]
    if not isinstance(raw_rules, list) or len(raw_rules) > MAX_RULES:
        raise ValueError("rules must be a bounded array")
    rules = []
    lengths = [1] * 256
    total = 256
    for pair in raw_rules:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("a rule must contain exactly two IDs")
        require_ids(pair)
        left, right = pair
        if left >= len(lengths) or right >= len(lengths):
            raise ValueError("a rule can only reference earlier IDs")
        pair = (left, right)
        if pair in rules:
            raise ValueError("duplicate rule")
        length = lengths[left] + lengths[right]
        total += length
        if length > MAX_PAYLOAD_BYTES or total > MAX_TOTAL_PAYLOAD_BYTES:
            raise ValueError("model payloads exceed the byte limit")
        lengths.append(length)
        rules.append(pair)
    result = tuple(rules)
    vocabulary(result)
    return result
# endregion


# region dumps_model
def dumps_model(rules):
    if not isinstance(rules, tuple):
        raise TypeError("rules must be a tuple")
    document = json.dumps({"version": 1, "algorithm": "byte-bpe-min2-lexicographic",
                           "eos_id": EOS_ID, "rules": rules}, sort_keys=True, indent=2)
    if loads_model(document) != rules:
        raise ValueError("rules must use immutable tuple pairs")
    return document + "\n"
# endregion
