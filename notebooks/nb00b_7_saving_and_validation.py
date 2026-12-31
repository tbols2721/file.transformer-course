# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0b-7: Save a model, read it back, and break it on purpose
#
# Companion to [Build a tokenizer in Python, part 7: Save a model and validate what you load](../tutorial/00_tokenizer_build_7_saving_and_validation.md).
# Nothing is copied: `dumps_model`, `loads_model`, `unique_object` and the four size limits are imported from
# `code/tokenizer_build/model.py`; `train`, `encode`, `decode` and `vocabulary` from `code/tokenizer_build/core.py`;
# the lesson's checkpoint (`part7`) from `code/tokenizer_build/examples.py`.
#
# **What you can tinker with**
# - the training text and merge budget of the model that is saved
# - the held-out text whose encoding must survive the save and the load
# - every entry of three corruption galleries (file level, the four fields, the rules), and your own additions
# - the character written over each position of the file in the one-character corruption sweep
# - how many self-doubling rules are tried against the payload limits
#
# **Run time:** a few seconds on a laptop CPU. No network, no GPU.
# **Files:** everything is written inside one temporary folder made with `tempfile`, shown below as `$TMP`, and the
# folder is deleted by the last cell. Nothing is written into the repository.
# Every number in the "What to notice" cells is printed by a code cell. Edit a value marked `# <- edit me` and
# re-run from that cell downward.
#
# **Vocabulary used below, said once.** To *serialize* is to turn an object in memory into text or bytes that can
# be stored. A *schema* is the list of fields a stored document must have, with their types and meanings. A
# *loader* reads a document and returns a usable object only after checking it. *Validation* is that checking.

# %%
import copy
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, "../code/tokenizer_build")

import matplotlib.pyplot as plt

import examples
import model
from core import EOS_ID, decode, encode, train, vocabulary
from model import (MAX_JSON_BYTES, MAX_PAYLOAD_BYTES, MAX_RULES, MAX_TOTAL_PAYLOAD_BYTES,
                   dumps_model, loads_model, unique_object)

# %matplotlib inline

scratch = tempfile.TemporaryDirectory(prefix="nb00b_7_")
TMP = Path(scratch.name)


def shown(path):
    """A path printed without the machine's folder names: the temporary folder is written as $TMP."""
    return "$TMP/" + Path(path).relative_to(TMP).as_posix()


def outcome(function, *arguments):
    """Call a function; return ('ok', value) or (exception class name, message)."""
    try:
        return "ok", function(*arguments)
    except Exception as error:              # noqa: BLE001  (this helper exists to *show* the class and message)
        return type(error).__name__, str(error)


def load_file(path):
    """Read a UTF-8 text file and hand its contents to the validating loader: two separate operations."""
    return loads_model(Path(path).read_text(encoding="utf-8"))


print("scratch folder exists:", TMP.is_dir(), "| shown as:", shown(TMP / "example.json"))
print("limits:", {"MAX_JSON_BYTES": MAX_JSON_BYTES, "MAX_RULES": MAX_RULES,
                  "MAX_PAYLOAD_BYTES": MAX_PAYLOAD_BYTES, "MAX_TOTAL_PAYLOAD_BYTES": MAX_TOTAL_PAYLOAD_BYTES})

# %% [markdown]
# ## 1. Train a model and turn it into text
#
# `dumps_model(rules)` returns a string: the JSON document. Nothing is written to disk yet.
#
# **Say it aloud:** "document equals dumps model of rules; it is a str that ends with a newline."
#
# **Predict first:** the model is a tuple of pairs. JSON has no tuple type. What will the pairs look like in the
# document? In what order will the four field names appear?

# %%
training_text = "abababcccc"                  # <- edit me
max_merges = 2                                # <- edit me
heldout = "abcccc"                            # <- edit me

rules = train(training_text, max_merges)
document = dumps_model(rules)

print("rules in memory:", rules)
print("type of the document:", type(document).__name__, "| characters:", len(document),
      "| UTF-8 bytes:", len(document.encode("utf-8")), "| ends with a newline:", document.endswith("\n"))
print(document, end="")

# %% [markdown]
# **What to notice.** Each pair became a JSON array, written with square brackets. The field names are in
# alphabetical order because the serializer sorts keys; the order of the *rules* is untouched, because that order
# is the rank. The document stores no payload bytes, no counts and no training text.

# %% [markdown]
# ## 2. What the four fields are, read with the plain JSON parser
#
# `json.loads` is Python's ordinary parser. It does no validation of meaning; it only turns JSON into Python
# objects. The cell prints each field with the Python type it arrives as.
#
# **Predict first:** after parsing, is a rule a tuple or a list?

# %%
parsed = json.loads(document)

for key, value in parsed.items():
    print(f"{key:<10} {type(value).__name__:<5} {value!r}")
print("first rule after plain parsing:", parsed["rules"][0] if parsed["rules"] else None,
      "| type:", type(parsed["rules"][0]).__name__ if parsed["rules"] else "no rules")
print("eos_id equals core.EOS_ID:", parsed["eos_id"] == EOS_ID)

# %% [markdown]
# **What to notice.** The plain parser returns lists. A list can be changed after loading; the course's model is
# an immutable tuple of tuples. Converting, and checking every claim the document makes, is the loader's job.

# %% [markdown]
# ## 3. Write the file, read it back, validate
#
# Three separate operations: write text to a file, read text from a file, validate the text. The file lives in
# the temporary folder.
#
# **Say it aloud:** "restored equals loads model of the text read from the path."
#
# **Predict first:** name two things that must be equal after the round trip through the file for you to trust it.

# %%
model_path = TMP / "my-tokenizer.json"
model_path.write_text(document, encoding="utf-8")
restored = load_file(model_path)

print("wrote:", shown(model_path), "|", model_path.stat().st_size, "bytes on disk")
print("restored:", restored, "| type:", type(restored).__name__, "of", type(restored[0]).__name__ if restored else "nothing")
print("same rules:", restored == rules)
print("same encoding of the held-out text:", encode(heldout, restored), "==", encode(heldout, rules),
      "->", encode(heldout, restored) == encode(heldout, rules))
print("round trip of the held-out text:", decode(encode(heldout, restored), restored) == heldout)

# %% [markdown]
# **What to notice.** The loader gave back tuples, equal to the rules that were saved, and the held-out text gets
# the same IDs. "The file loaded" is not the test. "The same rules, and the same IDs for text set aside
# beforehand" is.

# %% [markdown]
# ## 4. The same model always produces the same file
#
# Deterministic serialization means identical file text for an identical model. A *hash* is a short fingerprint
# of bytes; equal fingerprints are good evidence that two files are the same file.
#
# **Predict first:** if you save the reloaded model again, will the fingerprint change?

# %%
second_path = TMP / "saved-again.json"
second_path.write_text(dumps_model(restored), encoding="utf-8")

first_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
second_hash = hashlib.sha256(second_path.read_bytes()).hexdigest()
print("first file :", shown(model_path), first_hash[:16], "...")
print("second file:", shown(second_path), second_hash[:16], "...")
print("identical bytes:", model_path.read_bytes() == second_path.read_bytes(), "| identical hashes:", first_hash == second_hash)

# %% [markdown]
# **What to notice.** Saving, loading and saving again gives the same bytes. A hash identifies *which* file you
# used. It says nothing about whether the model is good.

# %% [markdown]
# ## 5. Payloads are derived, never stored
#
# The document holds only pairs. The bytes of each new ID are rebuilt by concatenating the payloads of its two
# operands, in rank order. The loader computes the *lengths* the same way before any bytes are built:
# new length = left length + right length.
#
# **Say it aloud:** "the new length equals the left payload length plus the right payload length."
#
# **Predict first:** for the rules in the file, write the payload of every new ID.

# %%
lengths = [1] * 256                           # every base byte ID has a one-byte payload
total = 256
rebuilt = vocabulary(restored)
for rank, (left, right) in enumerate(restored):
    length = lengths[left] + lengths[right]
    total += length
    lengths.append(length)
    print(f"rank {rank}: ID {256 + rank} = ({left}, {right})  length {lengths[left]} + {lengths[right]} = {length}"
          f"  payload {rebuilt[256 + rank]!r}  (actual length {len(rebuilt[256 + rank])})")
print("total payload bytes, base vocabulary included:", total, "| limit:", MAX_TOTAL_PAYLOAD_BYTES)

# %% [markdown]
# **What to notice.** The computed lengths equal the lengths of the real payloads, without storing a payload
# table that could disagree with the rules.

# %% [markdown]
# ## 6. Corruption gallery A: the file as a whole
#
# From here on the notebook damages the saved file in one way at a time. Each damaged version is written to its
# own file in `$TMP`, read back, and given to the loader. The cell prints the exception class and the loader's
# message. This first gallery damages the document before any field is looked at: wrong type, too large, not JSON,
# nested too deeply, a repeated key.
#
# **Predict first:** a document with two `"version"` keys is legal JSON for most parsers. What does the plain
# parser do with it, and what does this loader do?

# %%
def write_and_load(name, text):
    """Write one damaged document to $TMP and run the validating loader on what is read back."""
    path = TMP / name
    path.write_text(text, encoding="utf-8")
    status, value = outcome(load_file, path)
    return path, status, value


file_level = [                                # <- edit me: (file name, damaged text, what was done)
    ("truncated.json", document[: len(document) // 2], "the second half of the file is missing"),
    ("empty.json", "", "an empty file"),
    ("not-json.json", "rules = ((97, 98),)", "Python source, not JSON"),
    ("too-large.json", document + " " * MAX_JSON_BYTES, "padded with spaces past the byte limit"),
    ("deep.json", "[" * 30_000 + "]" * 30_000, "thirty thousand nested arrays"),
    ("duplicate-key.json", document.replace('"version": 1', '"version": 1,\n  "version": 1'), "the version key appears twice"),
    ("a-list.json", "[1, 2, 3]", "valid JSON, but a list and not an object"),
]

for name, text, what in file_level:
    path, status, value = write_and_load(name, text)
    print(f"{shown(path):<26} {what:<42} -> {status}: {value}")

print()
print("passing bytes instead of text ->", outcome(loads_model, document.encode("utf-8")))
twice = '{"version": 2, "version": 1}'
print("plain json.loads on a repeated key keeps the last value:", json.loads(twice))
print("the same text with object_pairs_hook=unique_object ->",
      outcome(lambda text: json.loads(text, object_pairs_hook=unique_object), twice))
print("size of deep.json:", (TMP / "deep.json").stat().st_size, "bytes, under the limit of", MAX_JSON_BYTES)

# %% [markdown]
# **What to notice.** Every damaged file is refused with a `ValueError` that says which check failed; bytes are
# refused with a `TypeError`. The deeply nested document is under the byte limit, so it reaches the parser; the
# parser runs out of nesting depth (Python's `RecursionError`), and the loader reports that as invalid JSON
# instead of crashing. The plain parser silently keeps the *last* of two repeated keys; the loader's hook
# sees the key-value pairs first and refuses.

# %% [markdown]
# ## 7. Corruption gallery B: the four fields
#
# Now the document is valid JSON and the damage is in its metadata. Each entry below is a small function that
# changes one thing in a fresh copy of the parsed document. A *lambda* is a function written inline:
# `lambda d: d.update(version=2)` means "given d, set its version field to 2".
#
# **Say it aloud:** "the set of keys must equal exactly version, algorithm, eos id, rules."
#
# **Predict first:** JSON `true` becomes Python `True`, and in Python `True == 1`. Is `"version": true` accepted?

# %%
def damaged(change):
    """A fresh parsed copy of the good document with one change applied, serialized back to JSON text."""
    data = copy.deepcopy(parsed)
    change(data)
    return json.dumps(data)


field_level = [                               # <- edit me: (file name, change, what was done)
    ("missing-field.json", lambda d: d.pop("eos_id"), "the eos_id field is removed"),
    ("extra-field.json", lambda d: d.update(payloads=[]), "an unexpected field is added"),
    ("version-2.json", lambda d: d.update(version=2), "version 2"),
    ("version-true.json", lambda d: d.update(version=True), "version true (a Boolean)"),
    ("version-float.json", lambda d: d.update(version=1.0), "version 1.0 (a float)"),
    ("version-text.json", lambda d: d.update(version="1"), 'version "1" (a string)'),
    ("algorithm.json", lambda d: d.update(algorithm="wordpiece"), "another algorithm label"),
    ("eos-zero.json", lambda d: d.update(eos_id=0), "eos_id 0, which is an ordinary byte ID"),
    ("rules-object.json", lambda d: d.update(rules={"0": [97, 98]}), "rules is an object, not an array"),
    ("rules-too-many.json", lambda d: d.update(rules=[[0, n] for n in range(MAX_RULES + 1)]), "one rule more than MAX_RULES"),
]

for name, change, what in field_level:
    path, status, value = write_and_load(name, damaged(change))
    print(f"{shown(path):<28} {what:<40} -> {status}: {value}")

# %% [markdown]
# **What to notice.** The loader compares types with `type(x) is not int`, so `true` and `1.0` are refused even
# though Python considers both equal to 1. A missing field and an extra field give the same message: the set of
# keys must match exactly. These are *incompatibilities*: the document may be a fine model for some other program.

# %% [markdown]
# ## 8. Corruption gallery C: the rules
#
# The metadata is right and one rule is wrong. This is where each identity is checked: two items, both plain
# nonnegative integers, both referring to IDs that already exist, no pair twice.
#
# **Say it aloud:** "a rule can only reference earlier IDs: left and right must both be smaller than the number
# of IDs defined so far."
#
# **Predict first:** the first rule is `[256, 97]`. ID 256 is exactly the ID that this rule would create. Accepted?

# %%
rule_level = [                                # <- edit me: (file name, replacement rules, what was done)
    ("three-items.json", [[97, 98, 99]], "a rule with three IDs"),
    ("one-item.json", [[97]], "a rule with one ID"),
    ("not-a-list.json", ["ab"], "a rule that is a string"),
    ("negative.json", [[-1, 98]], "a negative operand"),
    ("boolean.json", [[97, True]], "a Boolean operand"),
    ("float.json", [[97.0, 98]], "a float operand"),
    ("text-id.json", [["97", 98]], "an operand written as text"),
    ("self-reference.json", [[256, 97]], "the first rule refers to its own new ID"),
    ("forward.json", [[97, 98], [258, 99]], "the second rule refers to an ID two ahead"),
    ("duplicate.json", [[97, 98], [97, 98]], "the same pair twice"),
    ("still-valid.json", [[97, 98], [256, 256]], "a control case: valid rules"),
]

for name, replacement, what in rule_level:
    path, status, value = write_and_load(name, damaged(lambda d, r=replacement: d.update(rules=r)))
    print(f"{shown(path):<26} {what:<42} -> {status}: {value}")

# %% [markdown]
# **What to notice.** Every malformed rule is refused, and the control case at the end loads. The checks on type
# and sign come *before* any indexing. The next cell shows why that order matters.

# %% [markdown]
# ## 9. Why negative and Boolean operands must be caught before indexing
#
# The loader keeps a list `lengths` with one entry per existing ID and reads `lengths[left]`. In Python a
# negative index counts from the end, and `True` is accepted as the index 1. Neither raises an error.
#
# **Predict first:** `lengths` has 256 entries. What do `lengths[-1]` and `lengths[True]` return?

# %%
demo_lengths = [1] * 256
demo_lengths[255] = 999                       # mark the last entry so that you can see which one is read

print("number of entries:", len(demo_lengths))
print("demo_lengths[-1]   ->", demo_lengths[-1], "(no error: the last entry)")
print("demo_lengths[True] ->", demo_lengths[True], "(no error: entry 1)")
print("demo_lengths[256]  ->", outcome(demo_lengths.__getitem__, 256))
print("-1 >= len(demo_lengths):", -1 >= len(demo_lengths), "(so the forward-reference test alone would let -1 through)")

# %% [markdown]
# **What to notice.** Only the too-large index fails without help. A negative operand would pass the
# "refers to an earlier ID" comparison and then silently read the wrong entry. That is why the explicit check runs
# first and why the gallery reports "ordinary IDs must be nonnegative integers" for those rows.

# %% [markdown]
# ## 10. A small file can describe a huge vocabulary
#
# A rule may combine a token with itself. Do that repeatedly and the payload length doubles at each rule:
# `(97, 97)`, then `(256, 256)`, then `(257, 257)`, and so on. The cell builds such chains of growing length,
# measures the size of the JSON text, computes the payload lengths with the loader's own addition, and asks the
# loader whether it accepts each chain.
#
# **Predict first:** the per-payload limit is 4,096 bytes. A chain of how many doubling rules is the longest one
# accepted?

# %%
max_chain = 16                                # <- edit me

chain_sizes, json_bytes, largest_payload, total_payload, accepted = [], [], [], [], []
for n in range(1, max_chain + 1):
    chain = [[97, 97]] + [[255 + k, 255 + k] for k in range(1, n)]
    text = damaged(lambda d, r=chain: d.update(rules=r))
    chain_lengths = [1] * 256
    for left, right in chain:
        chain_lengths.append(chain_lengths[left] + chain_lengths[right])
    status, value = outcome(loads_model, text)
    chain_sizes.append(n)
    json_bytes.append(len(text.encode("utf-8")))
    largest_payload.append(chain_lengths[-1])
    total_payload.append(sum(chain_lengths))
    accepted.append(status == "ok")
    print(f"{n:>2} rules: JSON {json_bytes[-1]:>4} bytes  largest payload {largest_payload[-1]:>6}  total {total_payload[-1]:>6}"
          f"  -> {'accepted' if status == 'ok' else value}")

longest_ok = max(n for n, ok in zip(chain_sizes, accepted) if ok)
print("longest accepted chain:", longest_ok, "rules | its largest payload:", largest_payload[longest_ok - 1], "bytes")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(chain_sizes, json_bytes, marker="s", color="#555555", label="size of the JSON document (bytes)")
ax.plot(chain_sizes, largest_payload, marker="o", color="#2a7ab9", label="largest payload (bytes)")
ax.plot(chain_sizes, total_payload, marker="^", color="#d9822b", label="total payload (bytes)")
ax.axhline(MAX_PAYLOAD_BYTES, color="#2a7ab9", linestyle="--", linewidth=1)
ax.text(1, MAX_PAYLOAD_BYTES * 1.15, "MAX_PAYLOAD_BYTES", color="#2a7ab9", fontsize=8)
ax.axhline(MAX_TOTAL_PAYLOAD_BYTES, color="#d9822b", linestyle="--", linewidth=1)
ax.text(1, MAX_TOTAL_PAYLOAD_BYTES * 1.15, "MAX_TOTAL_PAYLOAD_BYTES", color="#d9822b", fontsize=8)
ax.axvspan(longest_ok + 0.5, max_chain + 0.5, color="#dddddd", alpha=0.6, label="rejected by the loader")
ax.set_yscale("log")
ax.set_xticks(chain_sizes)
ax.set_xlabel("number of self-doubling rules in the document")
ax.set_ylabel("bytes (logarithmic axis)")
ax.set_title("The file grows by a few bytes per rule; the payload doubles")
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# **What to notice.** The grey line (file size) barely rises while the blue line (largest payload) doubles at each
# step; on a logarithmic axis doubling is a straight line. The loader stops accepting at the chain length printed
# above the figure, the first time a payload would exceed its limit. It decides from the *lengths*, before
# allocating any of those bytes.

# %% [markdown]
# ## 11. What validation cannot catch: a different valid model
#
# Swap the two rules of the file, when neither refers to the other. Both documents pass every check. They are
# two different models: the same ID now means different bytes.
#
# **Predict first:** will the held-out text round-trip under the swapped model? Will it get the same IDs?

# %%
swapped_path, swapped_status, swapped_rules = write_and_load(
    "swapped.json", damaged(lambda d: d.update(rules=list(reversed(d["rules"])))))

print("loader verdict on the swapped file:", swapped_status)
if swapped_status == "ok":
    ids_a, ids_b = encode(heldout, restored), encode(heldout, swapped_rules)
    print("original rules:", restored, "-> IDs", ids_a)
    print("swapped rules :", swapped_rules, "-> IDs", ids_b)
    print("same IDs:", ids_a == ids_b, "| both round-trip:",
          decode(ids_a, restored) == heldout and decode(ids_b, swapped_rules) == heldout)
    print("decoding the original IDs with the swapped model gives:", outcome(decode, ids_a, swapped_rules))
    print("file hashes differ:", hashlib.sha256(swapped_path.read_bytes()).hexdigest() != first_hash)
else:
    print("with your rules the swap creates a forward reference:", swapped_rules)

# %% [markdown]
# **What to notice.** With the starting values both models round-trip the text, and they assign different IDs.
# Reading one model's IDs with the other model gives wrong text or an error, with no warning from the loader.
# Validation answers "is this a well-formed model?" It cannot answer "is this the model my IDs were made with?"
# That second question is what the hash from cell 4 is for.

# %% [markdown]
# ## 12. One wrong character, tried at every position
#
# The cell overwrites one character of the saved file with another character, at every position in turn, and
# loads each result. Each trial lands in one of three bins: the loader refuses it; the loader accepts it and the
# rules are unchanged; the loader accepts it and the rules are *different*.
#
# **Predict first:** will the loader refuse every single-character change?

# %%
overwrite_with = "7"                          # <- edit me (one character)

tally = Counter()
silent = []
for position, original in enumerate(document):
    if original == overwrite_with:
        continue
    changed_text = document[:position] + overwrite_with + document[position + 1:]
    status, value = outcome(loads_model, changed_text)
    if status != "ok":
        tally["refused: " + value] += 1
    elif value == rules:
        tally["accepted, same rules"] += 1
    else:
        tally["accepted, DIFFERENT rules"] += 1
        silent.append((position, value))

trials = sum(tally.values())
print("positions tried:", trials)
for name, count in tally.most_common():
    print(f"  {count:>4}  {name}")
for position, value in silent[:4]:
    print(f"  silent change at character {position}: rules became {value}")

fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(tally) + 1.4))
names = [name for name, _ in tally.most_common()][::-1]
values = [tally[name] for name in names]
colours = ["#c0392b" if "DIFFERENT" in name else "#9ad0a0" if name.startswith("accepted") else "#2a7ab9" for name in names]
ax.barh(names, values, color=colours)
for index, value in enumerate(values):
    ax.text(value + 0.5, index, str(value), va="center", fontsize=9)
ax.set_xlim(0, max(values) * 1.12)
ax.set_xlabel(f"number of positions (out of {trials})")
ax.set_title(f"Overwrite one character with {overwrite_with!r}: what the loader does")
plt.show()

# %% [markdown]
# **What to notice.** Most single-character changes are refused, and the bars say by which check. A few are
# accepted with different rules (the red bar, when there is one): a digit changed inside an ID still leaves a
# well-formed model. Set `overwrite_with = " "` to see a third outcome: changes inside the file's whitespace that
# are accepted with the same rules. A loader
# rejects malformed documents; it cannot detect every edit. Keep the hash next to your results.

# %% [markdown]
# ## 13. Saving validates too
#
# `dumps_model` passes its own output through `loads_model` before returning it. So the serializer refuses
# anything the loader would refuse.
#
# **Predict first:** is a *list* of pairs accepted by `dumps_model`? A tuple that contains lists?

# %%
save_attempts = [                             # <- edit me
    ([(97, 98)], "a list of tuples"),
    (([97, 98],), "a tuple of lists"),
    (((97, 98), (97, 98)), "a repeated pair"),
    (((300, 97),), "a forward reference"),
    ((), "the empty model"),
]

for candidate, what in save_attempts:
    status, value = outcome(dumps_model, candidate)
    result = f"saved, {len(value)} characters" if status == "ok" else f"{status}: {value}"
    print(f"{str(candidate):<24} {what:<20} -> {result}")

# %% [markdown]
# **What to notice.** Saving and loading agree on what a model is. A model that cannot be loaded is never written.

# %% [markdown]
# ## 14. The lesson's checkpoint, run here
#
# `examples.part7()` is the function behind the lesson's `--unit part7` command. It prints the two-rule document
# and the three lines the lesson records under "Observed output".

# %%
examples.part7()

# %% [markdown]
# **What to notice.** With the starting values of cell 1, the document printed here is the document printed in
# cell 1, and "Negative operand: rejected" is the `negative.json` row of gallery C.

# %% [markdown]
# ## Try it
#
# 1. **A first rule `[256, 97]`.** Predict the message, and say which line of the loader raises it and why no
#    payload was built. Run Answer 1.
# 2. **`[97, true]`.** Predict what the plain parser makes of `true`, what `lengths[True]` would read, and the
#    loader's message. Run Answer 2.
# 3. **A different valid model.** Design rules that differ from `((97, 98), (99, 99))`, pass validation, and still
#    round-trip `abcccc`. Predict whether the IDs are the same. Run Answer 3.
# 4. **Which limit trips first?** For a chain that does not double but grows by one byte per rule,
#    `(97, 97), (256, 97), (257, 97), ...`, predict which check stops it: the number of rules, the payload size, or
#    the total. Run Answer 4.

# %%
# Answer 1: the first rule refers to the ID it is about to create
status, value = outcome(loads_model, damaged(lambda d: d.update(rules=[[256, 97]])))
print("loader:", status, "-", value)
print("IDs that exist before the first rule is processed: 0 ..", len([1] * 256) - 1, "| 256 >= 256:", 256 >= 256)

# %% [markdown]
# Before the first rule, `lengths` has 256 entries, so the largest existing ID is 255. The comparison
# `left >= len(lengths)` is true for 256 and the loader raises before it computes a length or builds any bytes. A
# rule that could refer to itself would have no finite payload.

# %%
# Answer 2: a JSON Boolean as an operand
raw = '{"version": 1, "algorithm": "byte-bpe-min2-lexicographic", "eos_id": -1, "rules": [[97, true]]}'
plain = json.loads(raw)
print("plain parser:", plain["rules"], "| type of the second operand:", type(plain["rules"][0][1]).__name__)
print("True == 1:", True == 1, "| [10, 20, 30][True] ->", [10, 20, 30][True])
print("loader:", outcome(loads_model, raw))

# %% [markdown]
# Python would treat `True` as the number 1 and build the pair `(97, 1)` without complaint. The loader refuses
# because `type(True) is not int`. A document that says "true" where an ID belongs is malformed, not a clever
# spelling of 1.

# %%
# Answer 3: another valid model for the same text
other_rules = ((99, 99), (97, 98), (256, 256))          # <- edit me
other_path = TMP / "other-model.json"
other_path.write_text(dumps_model(other_rules), encoding="utf-8")
other = load_file(other_path)
for name, candidate in (("lesson model", ((97, 98), (99, 99))), ("other model ", other)):
    ids = encode("abcccc", candidate)
    print(f"{name}: rules {candidate} -> IDs {ids}  payloads {[vocabulary(candidate)[i] for i in ids]}"
          f"  round trip {decode(ids, candidate) == 'abcccc'}")
print("saved to:", shown(other_path))

# %% [markdown]
# Both models are valid and both round-trip. Their IDs differ, and so do the payloads behind equal-looking
# numbers. A successful round trip tells you a model is self-consistent. It does not tell you two models are
# interchangeable.

# %%
# Answer 4: a chain that grows by one byte per rule
for n in (MAX_RULES, MAX_RULES + 1):
    slow = [[97, 97]] + [[255 + k, 97] for k in range(1, n)]
    slow_lengths = [1] * 256
    for left, right in slow:
        slow_lengths.append(slow_lengths[left] + slow_lengths[right])
    status, value = outcome(loads_model, damaged(lambda d, r=slow: d.update(rules=r)))
    print(f"{n} rules: largest payload {slow_lengths[-1]} (limit {MAX_PAYLOAD_BYTES}), total {sum(slow_lengths)}"
          f" (limit {MAX_TOTAL_PAYLOAD_BYTES}) -> {'accepted' if status == 'ok' else value}")

# %% [markdown]
# With payloads that grow slowly, neither byte limit is reached within `MAX_RULES` rules, so the rule count is the
# check that stops the longer document. The three limits guard against three different shapes of oversized model.

# %% [markdown]
# ## Clean up
#
# The last cell lists what the notebook wrote, then deletes the temporary folder.

# %%
written = sorted(path.name for path in TMP.iterdir())
print(len(written), "files were written under $TMP:", ", ".join(written))
scratch.cleanup()
print("temporary folder still exists:", TMP.exists())

# %% [markdown]
# **What to notice.** Every file lived in the temporary folder, and the folder is gone.
#
# Back to the lesson: [Build a tokenizer in Python, part 7](../tutorial/00_tokenizer_build_7_saving_and_validation.md).
