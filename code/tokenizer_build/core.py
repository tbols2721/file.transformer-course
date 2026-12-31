"""An original, deliberately small byte-pair tokenizer for the builder course.

No normalization, pre-tokenization, unknown substitution, or implicit controls.
Public text operations accept UTF-8-encodable Python str values. Rules are an
immutable tuple of pairs; rule at rank r creates ordinary token ID 256 + r.
Observer callbacks receive detached after-event snapshots for the offline lab.
"""

# region text_bytes
def text_bytes(text):
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return list(text.encode("utf-8", errors="strict"))
# endregion


# region byte_vocabulary
def byte_vocabulary():
    return {value: bytes([value]) for value in range(256)}
# endregion


# region require_ids
def require_ids(ids):
    if not isinstance(ids, (list, tuple)):
        raise TypeError("ids must be a list or tuple")
    for token_id in ids:
        if type(token_id) is not int or token_id < 0:
            raise ValueError("ordinary IDs must be nonnegative integers")
# endregion


# region pair_counts
def pair_counts(ids):
    require_ids(ids)
    counts = {}
    for position in range(len(ids) - 1):
        pair = (ids[position], ids[position + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts
# endregion


# region replace_pair
def replace_pair(ids, pair, new_id):
    require_ids(ids)
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError("pair must be a two-item tuple")
    require_ids(pair)
    require_ids([new_id])
    output = []
    position = 0
    while position < len(ids):
        if position + 1 < len(ids) and (ids[position], ids[position + 1]) == pair:
            output.append(new_id)
            position += 2
        else:
            output.append(ids[position])
            position += 1
    return output
# endregion


# region vocabulary
def vocabulary(rules):
    if not isinstance(rules, tuple):
        raise TypeError("rules must be a tuple")
    vocab = byte_vocabulary()
    seen = set()
    for rank, pair in enumerate(rules):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each rule must be a two-item tuple")
        require_ids(pair)
        left, right = pair
        if left not in vocab or right not in vocab or pair in seen:
            raise ValueError("rules must use earlier IDs and cannot repeat a pair")
        vocab[256 + rank] = vocab[left] + vocab[right]
        seen.add(pair)
    return vocab
# endregion


# region emit
def emit(observer, stage, action, sequences, rules, pair=None, reason=""):
    if observer is not None:
        observer({"stage": stage, "action": action,
                  "sequences": [list(ids) for ids in sequences],
                  "rules": [list(rule) for rule in rules],
                  "pair": None if pair is None else list(pair), "reason": reason})
# endregion


# region prepare_records
def prepare_records(records):
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    sequences = []
    weights = []
    for record in records:
        if not isinstance(record, tuple) or len(record) != 2:
            raise TypeError("each record must be a (text, weight) tuple")
        text, weight = record
        if type(weight) is not int or weight < 1:
            raise ValueError("record weights must be positive integers")
        sequences.append(text_bytes(text))
        weights.append(weight)
    return sequences, weights
# endregion


# region corpus_counts
def corpus_counts(sequences, weights):
    counts = {}
    for ids, weight in zip(sequences, weights, strict=True):
        for pair, count in pair_counts(ids).items():
            counts[pair] = counts.get(pair, 0) + count * weight
    return counts
# endregion


# region train_records
def train_records(records, max_merges, observer=None):
    if type(max_merges) is not int or max_merges < 0:
        raise ValueError("max_merges must be a nonnegative integer")
    sequences, weights = prepare_records(records)
    rules = ()
    emit(observer, "train", "start", sequences, rules)
    for rank in range(max_merges):
        counts = corpus_counts(sequences, weights)
        emit(observer, "train", "count", sequences, rules)
        if not counts:
            emit(observer, "train", "stop", sequences, rules, reason="no adjacent pair")
            return rules
        pair = min(counts, key=lambda item: (-counts[item], item))
        if counts[pair] < 2:
            emit(observer, "train", "stop", sequences, rules, reason="no repeated pair")
            return rules
        emit(observer, "train", "select", sequences, rules, pair)
        sequences = [replace_pair(ids, pair, 256 + rank) for ids in sequences]
        rules = rules + (pair,)
        emit(observer, "train", "replace", sequences, rules, pair)
    emit(observer, "train", "stop", sequences, rules, reason="merge budget reached")
    return rules
# endregion


# region train
def train(text, max_merges, observer=None):
    return train_records([(text, 1)], max_merges, observer)
# endregion


# region encode
def encode(text, rules, observer=None):
    vocabulary(rules)
    ids = text_bytes(text)
    ranks = {pair: rank for rank, pair in enumerate(rules)}
    emit(observer, "encode", "start", [ids], rules)
    while True:
        counts = pair_counts(ids)
        eligible = [pair for pair in counts if pair in ranks]
        emit(observer, "encode", "count", [ids], rules)
        if not eligible:
            emit(observer, "encode", "stop", [ids], rules, reason="no learned pair present")
            return ids
        pair = min(eligible, key=lambda item: ranks[item])
        emit(observer, "encode", "select", [ids], rules, pair)
        ids = replace_pair(ids, pair, 256 + ranks[pair])
        emit(observer, "encode", "replace", [ids], rules, pair)
# endregion


# region decode_bytes
def decode_bytes(ids, rules):
    vocab = vocabulary(rules)
    require_ids(ids)
    pieces = []
    for token_id in ids:
        if token_id not in vocab:
            raise ValueError("unknown ordinary token ID")
        pieces.append(vocab[token_id])
    return b"".join(pieces)
# endregion


# region decode
def decode(ids, rules):
    return decode_bytes(ids, rules).decode("utf-8", errors="strict")
# endregion


# region controls
EOS_ID = -1


def frame(text, rules):
    return encode(text, rules) + [EOS_ID]


def unframe(ids, rules):
    if not isinstance(ids, (list, tuple)):
        raise TypeError("framed IDs must be a list or tuple")
    if not ids or type(ids[-1]) is not int or ids[-1] != EOS_ID:
        raise ValueError("a frame must end with EOS_ID")
    return decode(ids[:-1], rules)
# endregion
