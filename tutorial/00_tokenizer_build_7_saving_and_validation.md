# Build a tokenizer in Python, part 7: Save a model and validate what you load

> **Level:** 101–201. Assumes Parts 1–6 of this series.
> **Goal:** Save a deterministic versioned JSON model, validate corrupt inputs and resource bounds, and preserve IDs across loading.
> **Code:** [core builder](../code/tokenizer_build/core.py), [runnable checks](../code/tokenizer_build/examples.py), [tests](../code/tokenizer_build/test_core.py), and the [offline visual lab](../interactive/tokenizer-lab/tokenizer-lab.html). · notebook: [notebooks/nb00b_7_saving_and_validation.ipynb](../notebooks/nb00b_7_saving_and_validation.ipynb)
> **Time:** Use several short sittings; pause until you can reconstruct each state without looking (my estimate).

Previous: [Part 6: Decode bytes and keep controls separate](00_tokenizer_build_6_decoding_and_controls.md). Keep adding to your own builder; the checked reference is for comparison after you have attempted the operation.


## T7.1 A tokenizer is a saved agreement

If you train a vocabulary today and restart Python tomorrow, its IDs must mean the same thing. A **serialized model** is a data representation of the rules that can be written to a file and loaded later. A **schema** specifies that representation’s fields, types, meanings, and constraints. A **version** identifies which schema interpretation the loader understands.

JSON is a text data format with objects, arrays, strings, numbers, Booleans, and null. A JSON object becomes a Python dictionary; an array becomes a list. JSON has no separate tuple or bytes type. Our schema stores rules as arrays of two integer IDs. Their array order defines rank. New IDs remain `256 + rank`, and base IDs remain 0–255. We derive payload bytes instead of storing a redundant payload table that could contradict the rules.

The four fields are `version`, `algorithm`, `eos_id`, and `rules`. Version 1 means this schema. The algorithm label records our particular byte BPE convention. The EOS field records control identity. Rules record the learned model. We do not save training counts, input text, or observer snapshots as part of the model. Those belong in separate experiment evidence.

**Compatibility** means the consumer interprets these fields with the same conventions as the producer. Two models can have the same vocabulary size while assigning different bytes to an ID. A neural-network checkpoint must be paired with the precise tokenizer it expects; matching sizes alone is not enough.

## T7.2 Put the loader at the boundary

A **loader** reads a representation and constructs a usable object only after validation. Treat a loaded file as data whose claims must be checked. Do not use `eval` to turn file text into Python expressions. Do not use a mechanism that can execute saved Python objects. The [Python JSON documentation](https://docs.python.org/3/library/json.html) describes the parsing interface and warns about resource consumption from unbounded input. [from docs]

Create a sibling learner file `model.py` and import the already built core operations. The limits below are declared format bounds for this educational serializer. They are not mathematical limits of BPE, nor are they benchmark-derived production recommendations.

<!-- source: model.py#imports -->
```python
import json
from core import EOS_ID, require_ids, vocabulary

MAX_JSON_BYTES = 65_536
MAX_RULES = 256
MAX_PAYLOAD_BYTES = 4_096
MAX_TOTAL_PAYLOAD_BYTES = 65_536
```

Read every line against the source [here](../code/tokenizer_build/model.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 3 | Import Python’s standard-library JSON module, which reads and writes a data format rather than executing saved Python code. |
| 4 | Import the previously built control constant and validators from the sibling core.py file. Put model.py beside your learner copy of core.py. |
| 6 | Set a model-document limit of 65,536 UTF-8 bytes. Underscores in an integer literal improve readability without changing its value. |
| 7 | Set a format limit of 256 learned rules, in addition to the base byte vocabulary. This educational file bound is independent of the core training algorithm. |
| 8 | Bound each reconstructed payload to 4,096 bytes, so a chain of doubling rules cannot demand unlimited memory. |
| 9 | Also bound the sum of all stored payload lengths to 65,536 bytes. Many moderate payloads can otherwise exceed a per-payload limit collectively. |


A short list of rules can generate a long payload: repeatedly combine a token with itself and its payload length doubles at each rule. A small JSON file alone does not therefore bound decoded vocabulary memory. We limit both each payload and the total payload bytes, and calculate lengths before allocating those payloads.

## T7.3 Reject ambiguous object keys

JSON parsers commonly allow repeated object keys and keep the last value. A model document with two `version` entries would then depend on a convention the reader may not notice. We ask the parser to expose key-value pairs before dictionary construction and reject duplicates.

<!-- source: model.py#unique_object -->
```python
def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result
```

Read every line against the source [here](../code/tokenizer_build/model.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 14 | Define a hook that receives JSON object entries as ordered key-value pairs, before they become a dictionary. |
| 15 | Start a new dictionary for this object. |
| 16 | Unpack each incoming entry into its key and value. |
| 17 | Check whether an earlier entry used the same key. |
| 18 | Reject duplicate keys, avoiding the usual last-value-wins ambiguity in a hand-edited model file. |
| 19 | Store the unique entry without changing its value. |
| 20 | Return the dictionary once the object’s keys have been checked. |


The callback name in `object_pairs_hook=unique_object` is passed without parentheses. That passes the function itself; the JSON parser later calls it for each object. This is the same callback idea used for trace recording, but with a different purpose and input shape.

## T7.4 Validate structure, identities, order, and size

<!-- source: model.py#loads_model -->
```python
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
```

Read every line against the source [here](../code/tokenizer_build/model.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 25 | Define parsing and validation of a model document already read as text. |
| 26 | Require a Python string, making the file-reading/byte-decoding step explicit at the caller. |
| 27 | Reject another input type before asking it to encode. |
| 28 | Measure the UTF-8 representation’s byte length and compare with the document limit. This parser is for already loaded small documents; a network service would also limit bytes before reading them. |
| 29 | Reject oversized documents before JSON parsing. |
| 30 | Begin a try block for errors raised by the JSON parser. |
| 31 | Parse data and use unique_object for every object, so duplicate keys are checked before dictionary construction. |
| 32 | Catch malformed JSON syntax and excessive nesting reported by Python as a recursion error; bind the original exception to error. |
| 33 | Raise the public ValueError while preserving its cause with from error. This makes debugging possible without pretending a failed parse returned a model. |
| 34 | Require an object containing exactly the four named fields. set(data) is the set of dictionary keys; extra fields are rejected to avoid ambiguous unsupported features. |
| 35 | Reject mismatched document structure before looking up its fields. |
| 36 | Require an actual integer version equal to 1; Boolean true does not count as version 1. |
| 37 | Reject a version this loader does not understand. |
| 38 | Require the exact algorithm label, which records byte-level rules, the repeated-pair threshold, and lexicographic ties. |
| 39 | Reject a different training/encoding convention rather than loading it under this one. |
| 40 | Require the exact integer EOS control identity used by the core module. |
| 41 | Reject any file that tries to alias the end control to ordinary data or change its representation. |
| 42 | Keep a local reference to the rule array for validation. |
| 43 | Require an array within the rule-count limit; or short-circuits to avoid len on a non-list. |
| 44 | Reject an unbounded or malformed rule collection. |
| 45 | Start a temporary list of validated rule tuples. No model is returned until all entries pass. |
| 46 | Initialize payload lengths for the base vocabulary: 256 IDs, each with one byte. |
| 47 | Initialize the sum of those base payload lengths. |
| 48 | Inspect each serialized pair in its saved rank order. |
| 49 | Require an array with exactly two operands. JSON arrays become Python lists, unlike the core API’s tuples. |
| 50 | Reject the malformed rule before unpacking it. |
| 51 | Require nonnegative integer operands and reject Booleans. This specifically prevents Python negative-index behavior in the length table. |
| 52 | Unpack the validated operands in left-to-right order. |
| 53 | Both IDs must be below the current vocabulary size. Since one length is appended per accepted rule, this forbids forward references and self-references. |
| 54 | Reject a reference to an ID that has not been constructed yet. |
| 55 | Convert the accepted operand list to the immutable pair shape used by core.py. |
| 56 | Check for a duplicate pair among earlier accepted rules. With this bounded educational format, a simple list membership check is sufficient. |
| 57 | Reject a duplicate instead of silently assigning two ranks to it. |
| 58 | Calculate the new payload length from its two known operand lengths without allocating the byte payload. |
| 59 | Add that length to the total size of the reconstructed vocabulary. |
| 60 | Check both the individual and cumulative bounds before constructing any merged byte payload. |
| 61 | Reject a model that would allocate excessive payload bytes, even if its JSON is short. |
| 62 | Append the new length at index 256 plus its rank, keeping the ID-to-length mapping aligned. |
| 63 | Append the validated pair in the same order; that order preserves every rank. |
| 64 | Freeze the complete validated list into the core model tuple. |
| 65 | Run the canonical vocabulary validator as a final consistency check. Payloads are derived, so a separately stored false payload cannot override the rules. |
| 66 | Only now return the validated model. Failure anywhere above exposes no partially loaded rules. |


Read the loader in four stages. First it checks document type and byte length, then parses JSON. Second it requires exactly the expected fields and compatible metadata. Third it checks each pair, calculates bounded lengths, and accumulates validated tuples in a local list. Fourth it constructs and validates the full vocabulary, then returns the model.

A **forward reference** points to an ID whose rule has not yet been processed. Rejecting it also rejects a rule that references its own new ID. A **cycle** cannot form when every reference points backward. Since array position defines both rank and the new ID, there is no second rank or ID field that could disagree. Duplicate pairs are still rejected because a pair must have one frozen rank.

Check operand type and sign before list indexing. In Python, `lengths[-1]` is a valid request for the last element, not an out-of-range error. A negative serialized operand must therefore fail explicitly. Booleans also need explicit rejection because `True` could otherwise index entry 1. These are boundary contracts, not obscure syntax trivia.

For a new payload made from operands a and b, its length is $L_{new}=L_a+L_b$. We say: “the new length equals the left payload length plus the right payload length.” Concatenation has exactly that length, even when one or both fragments are invalid UTF-8 alone. The loader can check the numerical length before constructing the bytes. `total` accumulates the sum of all payload lengths, including the base vocabulary.

The format does not store arbitrary payload byte arrays. This avoids a second byte-range and consistency problem at the model boundary: base payloads are constructed from integers 0–255, and every later payload is derived by concatenating validated earlier ones. The visual trace format does contain payload arrays for display; its separate validator checks their byte ranges, spans, and equality with reconstructed vocabulary payloads.

## T7.5 Serialize deterministically and test corruption

**Deterministic serialization** means the same model produces identical file text under the chosen format. Sorted object keys stabilize field order; rule order must remain untouched because it carries meaning. Pretty indentation and a final newline make the file inspectable. Neither changes the model.

<!-- source: model.py#dumps_model -->
```python
def dumps_model(rules):
    if not isinstance(rules, tuple):
        raise TypeError("rules must be a tuple")
    document = json.dumps({"version": 1, "algorithm": "byte-bpe-min2-lexicographic",
                           "eos_id": EOS_ID, "rules": rules}, sort_keys=True, indent=2)
    if loads_model(document) != rules:
        raise ValueError("rules must use immutable tuple pairs")
    return document + "\n"
```

Read every line against the source [here](../code/tokenizer_build/model.py). Line numbers below refer to that file; they are checked against the exact statements when the lab builds.

| Source line | What executes, and why |
|---|---|
| 71 | Define deterministic serialization of the course model. |
| 72 | Require the core API’s immutable tuple representation. |
| 73 | Reject another outer representation instead of claiming it is a saved core model. |
| 74 | Start a version-1 JSON object and name its algorithm. json.dumps converts Python data to JSON text; the next physical line continues this same call. |
| 75 | Add the control identity and ordered rules. sort_keys stabilizes object-key order; indent=2 gives readable two-space indentation. Rule arrays keep their original order. |
| 76 | Validate the document through the loader, then require its canonical tuple model to equal the original rules. This also detects inner list pairs that JSON could otherwise silently normalize. |
| 77 | Reject a core model whose pair representation would change on save/load. Validation must not quietly repair an invalid caller object. |
| 78 | Return the JSON plus a final newline for a conventional text file. Return does not itself write any file. |


Saving validates through the same loader. This is extra work, acceptable for small teaching models, and makes saving and loading agree on their allowed domain. The core trainer can produce models beyond these file limits; the serializer rejects those rather than silently truncating them. The limits are stated in the format contract.

The checkpoint prints the complete two-rule document, loads it, and checks the encoding of held-out text. It then changes an operand to -1 and shows rejection. The broader test suite also checks an unknown version, Boolean IDs, a forward reference, duplicate pairs, missing or extra fields, duplicate JSON keys, excessive nesting, a document that is too large, and exponentially growing payloads.

A file-read operation and JSON parsing are separate. In your project, read a small UTF-8 text file, pass its contents to `loads_model`, and use the returned tuple only after that call succeeds. For an untrusted network service, impose size limits before reading the entire request into memory too; this function receives an already loaded string. Our course does not claim to provide a complete server resource-management policy.

## T7.6 Save and reload your own copy

Once your sibling `core.py` and `model.py` are ready, add a learner `save_demo.py` beside them using the complete recipe in Part 8. The recipe writes your own selected model under your learner project directory and loads it back. A saved file should preserve exact rules and the encoding of a held-out string, not just produce some successful round trip. Different vocabularies can all round-trip while assigning different IDs.

Keep a hash of the serialized file with experiment results if you need to identify it later. A **hash** is a fixed-length fingerprint computed from bytes; an equal hash is useful evidence that you used the same file. It is not evidence that the model is good, or that an imported trace was honestly generated by a particular person. The lab displays the canonical source SHA-256 so its checked snippets can be matched to the implementation.

## T7.7 Practice before opening the solution

1. Explain why first rule `[256,97]` must fail before payload construction.
2. Explain the problem with `[97,true]` in JSON even though Python Booleans can act like integers.
3. Explain why two identical pair rules are rejected. Then design a different valid model whose IDs differ but whose text round trips still succeed.

Write your predicted IDs, bytes, and explanation before running a check. Then open the [separate explained solutions](solutions/tokenizer_build_7.md). The changed inputs are intentional: matching the original transcript is not the readiness criterion.

### 🔬 Do: Round-trip the model, then corrupt one field

Predict whether a saved model restores the same held-out IDs, then change exactly one operand, version field, or rule order. Distinguish rejection from a different valid model.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit part7
```

Observed output:

```text
{
  "algorithm": "byte-bpe-min2-lexicographic",
  "eos_id": -1,
  "rules": [
    [
      97,
      98
    ],
    [
      99,
      99
    ]
  ],
  "version": 1
}
Same rules: True
Same encoding: [256, 257, 257]
Negative operand: rejected
```


The displayed output is a checked reference run, not your result. Put your prediction and the raw output from your changed-input experiment in `work/day0/tokenizer_build/part7/`. The named metric is exact rule equality, exact encoding equality, and rejection category. Serialization is deterministic, so there is no seed variance; controlled corruption is the source of differences. This does not show compatibility with any external tokenizer format. Evidence that would change your mind is a corrupted ID being coerced into a valid different identity or saved rules changing after load.

### 📓 Act: explain the result before continuing

In `work/day0/tokenizer_build/part7/log.md`, record the date, question, prediction, result, surprise, and next experiment. Score your prediction as hit, near, or miss and explain the classification. State which representation you counted: code points, bytes, IDs, or pair positions. Submit for critique with [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md); keep the response and your reasoned reply. Open question: Which checkpoint metadata binds a model to its tokenizer? Continue to Chapter 19 and Chapter 60.

## T7.8 Check your own implementation

After typing this part's definitions, check your own file, not just the reference output. The checker executes the Python file you explicitly name and does not create or overwrite learner work. Parts 7 and 8 also load its sibling `model.py`. Run only code you intend to execute. A failed check is a prompt to trace the smallest mismatch; a pass does not replace the explanation or the independent project.

[run here], after creating your learner files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/check_learner.py --part 7 --file work/day0/tokenizer_build/code/core.py
```

Observed output for a correctly reconstructed learner copy (checked in an isolated temporary directory):

```text
Part 7 checks passed. Explain the invariant before continuing.
```

## ✅ Check yourself

1. Reconstruct payload bytes from the saved rules without a separate payload table.
2. Explain why negative IDs and Boolean IDs must be checked before indexing.
3. State which model changes are format incompatibilities and which are malformed data.

Next: [Part 8: Measure, test, and rebuild on new data →](00_tokenizer_build_8_measure_and_transfer.md)
