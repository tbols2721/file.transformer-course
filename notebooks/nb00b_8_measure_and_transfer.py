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
# # Notebook 0b-8: Measure compression, compare training text with held-out text, and transfer
#
# Companion to [Build a tokenizer in Python, part 8: Measure, test, and rebuild on new data](../tutorial/00_tokenizer_build_8_measure_and_transfer.md).
# Nothing is copied: `measure` and the lesson's checkpoint `part8` come from `code/tokenizer_build/examples.py`;
# `train`, `train_records`, `encode`, `decode`, `frame`, `unframe` and `text_bytes` from
# `code/tokenizer_build/core.py`; `dumps_model` and `loads_model` from `code/tokenizer_build/model.py`.
#
# **What you can tinker with**
# - the text and merge budget of the first measurement
# - the training records and the held-out records of the merge sweep, and the largest merge budget
# - the two training corpora of the transfer experiment, their weights, and the shared held-out records
# - how many bytes one stored ID costs, in the "tokens are not file size" calculation
# - the seed and number of cases of the random round-trip property test
#
# **Run time:** a few seconds on a laptop CPU. No network, no GPU.
# **Files:** two model files are written inside a temporary folder made with `tempfile`, shown as `$TMP`, and the
# folder is deleted by the last cell. Nothing is written into the repository.
# Every number in the "What to notice" cells is printed by a code cell. Edit a value marked `# <- edit me` and
# re-run from that cell downward.
#
# **Vocabulary used below, said once.** A *metric* is a number, with a stated definition and unit, used to compare
# observations. *Bytes per token* (BPT) is the number of UTF-8 bytes of a text divided by the number of IDs it
# encodes to. *Tokens per byte* is the same fraction upside down. *Held-out* text is text set aside before
# training and never shown to the trainer. A *merge budget* is the largest number of rules the trainer may learn.

# %%
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "../code/tokenizer_build")

import matplotlib.pyplot as plt

import examples
from core import EOS_ID, decode, encode, frame, text_bytes, train, train_records, unframe, vocabulary
from examples import measure
from model import MAX_RULES, dumps_model, loads_model

# %matplotlib inline

scratch = tempfile.TemporaryDirectory(prefix="nb00b_8_")
TMP = Path(scratch.name)


def outcome(function, *arguments):
    """Call a function; return ('ok', value) or (exception class name, message)."""
    try:
        return "ok", function(*arguments)
    except Exception as error:              # noqa: BLE001  (this helper exists to *show* the class)
        return type(error).__name__, str(error)


def corpus_totals(texts, rules):
    """Total bytes and total tokens over several records: the two numbers a corpus-level ratio is made of."""
    total_bytes = sum(len(text_bytes(text)) for text in texts)
    total_tokens = sum(len(encode(text, rules)) for text in texts)
    return total_bytes, total_tokens


print("measure comes from:", measure.__module__ + ".py", "| scratch folder exists:", TMP.is_dir())

# %% [markdown]
# ## 1. One measurement, written out
#
# The cell counts the bytes of a text, counts the IDs it encodes to, and divides. It does the division both ways
# round and then checks the result against the lesson's `measure` function.
#
# **Say it aloud:** "bytes per token of s equals the length of its UTF-8 byte sequence divided by the length of
# its encoded token sequence."
#
# **Predict first:** `cacao cacao cacao` is 17 bytes. After six merges learned from that same text, how many IDs
# do you expect: closer to 17, or closer to 3?

# %%
first_text = "cacao cacao cacao"              # <- edit me
first_merges = 6                              # <- edit me

first_rules = train(first_text, first_merges)
byte_count = len(text_bytes(first_text))
token_count = len(encode(first_text, first_rules))

print("rules learned:", len(first_rules), first_rules)
print("payloads:", [vocabulary(first_rules)[256 + rank] for rank in range(len(first_rules))])
print("bytes :", byte_count)
print("tokens:", token_count, encode(first_text, first_rules))
print("bytes per token =", byte_count, "/", token_count, "=", byte_count / token_count)
print("tokens per byte =", token_count, "/", byte_count, "=", round(token_count / byte_count, 4))
print("examples.measure returns (bytes, tokens, bytes per token):", measure(first_text, first_rules))

# %% [markdown]
# **What to notice.** The two ratios carry the same information. Bytes per token goes *up* as the vocabulary
# compresses better; tokens per byte goes *down*, and equals 1 when nothing was merged. The numerator and the
# denominator have different units, so always say which ratio you mean. The trainer may learn fewer rules than
# its budget: it stops when no pair occurs at least twice.

# %% [markdown]
# ## 2. The same model on four texts
#
# The rules are frozen. Only the text being measured changes: the training text itself, a related text, an
# unrelated text, and the empty text.
#
# **Predict first:** what should the ratio be for the empty text: zero, infinity, or neither?

# %%
texts_to_measure = [first_text, "cacao café", "🐙界", ""]     # <- edit me

for text in texts_to_measure:
    n_bytes, n_tokens, ratio = measure(text, first_rules)
    print(f"{ascii(text):<24} bytes {n_bytes:>3}  tokens {n_tokens:>3}  bytes per token {ratio}"
          f"  round trip {decode(encode(text, first_rules), first_rules) == text}")

# %% [markdown]
# **What to notice.** The ratio is largest on the training text, smaller on the related text, and exactly 1 on
# text that shares nothing with the training text. For the empty text both counts are zero and the ratio is
# reported as `None`: zero divided by zero is undefined, and no number would be honest. Every text still
# round-trips. Compression depends on the text; correctness does not.

# %% [markdown]
# ## 3. A slightly larger corpus, split before training
#
# To draw a curve the notebook needs more text than one phrase. The records below were written for this notebook:
# short stock notes from an imaginary tea shop. The split into training and held-out records is made *before*
# anything is trained, and the held-out records are never passed to the trainer.
#
# **Predict first:** the held-out records use the same kind of words. Will they compress as well as the training
# records, better, or worse?

# %%
training_records = [                          # <- edit me (each line is one record; boundaries are never merged across)
    "mint tea, two boxes, shelf three",
    "green tea, four boxes, shelf three",
    "black tea, two boxes, shelf one",
    "mint tea, one box, shelf two",
    "green tea, three tins, shelf one",
    "cacao nibs, two tins, shelf four",
    "black tea, four tins, shelf two",
    "cacao nibs, one box, shelf four",
    "mint tea, three tins, shelf three",
    "green tea, one box, shelf two",
]
heldout_records = [                           # <- edit me (chosen before training; not shown to the trainer)
    "mint tea, four tins, shelf one",
    "black tea, three boxes, shelf four",
    "cacao tea, two boxes, shelf two",
    "ginger tea, five jars, top shelf",
]
unrelated_records = ["界界 🐙 δοκιμή", "ÅÄÖ åäö"]            # <- edit me (scripts the training text never uses)

for name, records in (("training", training_records), ("held-out", heldout_records), ("unrelated", unrelated_records)):
    print(f"{name:<10} records {len(records):>2}  bytes {sum(len(text_bytes(text)) for text in records):>4}")
print("held-out records that also appear in training:", sum(text in training_records for text in heldout_records))

# %% [markdown]
# **What to notice.** The sizes are printed so that later ratios can be read against them. No held-out record is a
# copy of a training record; a held-out set that leaks into training measures memory, not transfer.

# %% [markdown]
# ## 4. Train once with a large budget; smaller budgets are prefixes
#
# The trainer adds one rule per step and never revises an earlier one. So the rules for a budget of `k` merges are
# the first `k` rules of a longer run. The cell trains once with the largest budget, then checks that claim for a
# few values of `k` by really training again.
#
# **Say it aloud:** "train with budget k equals the first k rules of train with a larger budget."
#
# **Predict first:** does the trainer use the whole budget on this corpus?

# %%
largest_budget = 200                          # <- edit me
check_budgets = [0, 1, 5, 20, 60]             # <- edit me

weighted = [(text, 1) for text in training_records]
all_rules = train_records(weighted, largest_budget)

print("budget:", largest_budget, "| rules actually learned:", len(all_rules))
for k in check_budgets:
    print(f"  train with budget {k:>3} == first {k:>3} rules of the long run: {train_records(weighted, k) == all_rules[:k]}")
table = vocabulary(all_rules)
print("first five learned payloads:", [table[256 + rank] for rank in range(min(5, len(all_rules)))])
print("longest learned payload:", max((table[256 + rank] for rank in range(len(all_rules))), key=len, default=b""))

# %% [markdown]
# **What to notice.** Every check prints `True`, so slicing `all_rules[:k]` is the same as training with budget
# `k`. If fewer rules were learned than the budget allows, training stopped by itself: no pair was left that
# occurs at least twice. The longest payload is a whole record or most of one, which is a hint about what the
# next cell will show.

# %% [markdown]
# ## 5. Tokens per byte against the number of merges
#
# For every budget `k` from zero up to the number of rules learned, the cell encodes the training records, the
# held-out records and the unrelated records with the first `k` rules. For each group it divides total tokens by
# total bytes.
#
# **Say it aloud:** "tokens per byte equals total tokens over total bytes; with zero merges it is one."
#
# **Predict first:** sketch the three curves. Which one falls fastest? Which one never moves?

# %%
budgets = list(range(len(all_rules) + 1))
curves = {}
for name, records in (("training text", training_records), ("held-out text", heldout_records),
                      ("unrelated text", unrelated_records)):
    curve = []
    for k in budgets:
        n_bytes, n_tokens = corpus_totals(records, all_rules[:k])
        curve.append(n_tokens / n_bytes)
    curves[name] = curve

print(f"{'merges':>7}{'training':>10}{'held-out':>10}{'unrelated':>11}")
for k in sorted(set([0, 1, 5, 10, 20, 40, 80, len(all_rules)]) & set(budgets)):
    print(f"{k:>7}{curves['training text'][k]:>10.3f}{curves['held-out text'][k]:>10.3f}{curves['unrelated text'][k]:>11.3f}")

heldout_curve = curves["held-out text"]
training_curve = curves["training text"]
idle_heldout = sum(heldout_curve[k] == heldout_curve[k - 1] for k in budgets[1:])
idle_training = sum(training_curve[k] == training_curve[k - 1] for k in budgets[1:])
print("merges that removed no token from the held-out text:", idle_heldout, "of", len(all_rules),
      "| from the training text:", idle_training, "of", len(all_rules))
print("held-out tokens per byte never rises as merges are added:",
      all(b <= a for a, b in zip(heldout_curve, heldout_curve[1:])))

fig, ax = plt.subplots(figsize=(7.4, 4))
styles = {"training text": ("#2a7ab9", "-"), "held-out text": ("#d9822b", "-"), "unrelated text": ("#777777", "--")}
for name, curve in curves.items():
    ax.plot(budgets, curve, color=styles[name][0], linestyle=styles[name][1], linewidth=2, label=name)
for name in ("training text", "held-out text"):
    ax.annotate(f"{curves[name][-1]:.3f}", (budgets[-1], curves[name][-1]), textcoords="offset points",
                xytext=(6, -3), color=styles[name][0], fontsize=9)
ax.set_xlim(-1, budgets[-1] * 1.1 + 1)
ax.set_ylim(0, 1.05)
ax.set_xlabel("number of merges used (first k rules)")
ax.set_ylabel("tokens per byte (lower = fewer tokens)")
ax.set_title("Later merges shrink the training text more than the held-out text")
ax.legend(loc="center right")
plt.show()

# %% [markdown]
# **What to notice.** All three curves start at 1: with zero merges every byte is one token. The first merges help
# the training and the held-out text almost equally (compare the rows for 1 and 5 merges), because they capture
# short pieces both share. After that the curves separate. Every merge removes tokens from the training text, by
# construction; a growing share of them removes nothing from the held-out text (the two counts are printed above),
# because the later rules glue together long stretches of particular training records. The unrelated text stays
# at 1 throughout. A number measured on the training text therefore overstates what the vocabulary does for new
# text.

# %% [markdown]
# ## 6. The same picture as a gap
#
# The cell plots the difference between the two curves, held-out minus training, and the token counts behind it.
#
# **Predict first:** is the gap zero at zero merges? Does it ever shrink?

# %%
gap = [h - t for h, t in zip(curves["held-out text"], curves["training text"])]
final_train = corpus_totals(training_records, all_rules)
final_heldout = corpus_totals(heldout_records, all_rules)

print("gap at 0 merges:", round(gap[0], 3), "| gap at", len(all_rules), "merges:", round(gap[-1], 3))
print("training records at the full budget: bytes", final_train[0], "tokens", final_train[1],
      "| bytes per token", round(final_train[0] / final_train[1], 2))
print("held-out records at the full budget: bytes", final_heldout[0], "tokens", final_heldout[1],
      "| bytes per token", round(final_heldout[0] / final_heldout[1], 2))
print("tokens per training record at the full budget:", [len(encode(text, all_rules)) for text in training_records])

fig, ax = plt.subplots(figsize=(7.4, 3))
ax.fill_between(budgets, gap, color="#d9822b", alpha=0.35)
ax.plot(budgets, gap, color="#d9822b", linewidth=2)
ax.set_xlabel("number of merges used")
ax.set_ylabel("held-out minus training\n(tokens per byte)")
ax.set_title("The gap between held-out and training text grows with the budget")
plt.show()

# %% [markdown]
# **What to notice.** The gap starts at zero and widens. At the full budget each training record has collapsed
# into very few tokens (the list printed above), which is memorisation of those exact records. This is the
# tokenizer's version of a model doing better on its training data than on new data.

# %% [markdown]
# ## 7. Two ways to average, two different questions
#
# With several records you can divide total bytes by total tokens (one corpus-level ratio), or compute each
# record's own ratio and average those. The cell does both on the held-out records with a mid-sized budget.
#
# **Predict first:** will the two numbers be equal?

# %%
budget_for_average = 30                       # <- edit me
mixed_records = heldout_records + ["tea"]     # <- edit me (a very short record makes the difference visible)

rules_k = all_rules[:budget_for_average]
per_record = []
for text in mixed_records:
    n_bytes, n_tokens, ratio = measure(text, rules_k)
    per_record.append(ratio)
    print(f"{text!r:<38} bytes {n_bytes:>3}  tokens {n_tokens:>3}  bytes per token {ratio:.3f}")
sum_bytes, sum_tokens = corpus_totals(mixed_records, rules_k)
print("corpus-level ratio: total bytes / total tokens =", sum_bytes, "/", sum_tokens, "=", round(sum_bytes / sum_tokens, 3))
print("average of the per-record ratios                =", round(sum(per_record) / len(per_record), 3))

# %% [markdown]
# **What to notice.** The two numbers differ. The corpus-level ratio weights every *byte* equally; the average of
# ratios weights every *record* equally, so one short record counts as much as a long one. Neither is wrong.
# Decide which question you are asking before you compare two tokenizers, and keep the same records for both.

# %% [markdown]
# ## 8. Transfer: two training corpora, one held-out set
#
# Now the experiment of the lesson's project. Two corpora with weights, the same merge budget, the same held-out
# records chosen beforehand, and a zero-merge baseline. The held-out set contains whitespace, a combining
# sequence, a multibyte symbol and a literal `<eos>`, as the lesson asks.
#
# **Predict first:** for each held-out record, which corpus will give fewer IDs? Write it down before running.

# %%
corpus_a = [("mint tea, two boxes", 3), ("green tea, four tins", 2), ("cacao nibs, one box", 1)]        # <- edit me
corpus_b = [("see you at ten", 3), ("running late, sorry", 2), ("see you soon!", 2), ("ok, thanks", 1)]  # <- edit me
transfer_budget = 12                                                                                      # <- edit me
transfer_heldout = [                                                                                      # <- edit me
    "mint tea, four boxes",
    "see you at four",
    "  two  spaces\tand a tab",
    "cafe\u0301 🐙 <eos>",
]

models = {"zero merges": (), "corpus A": train_records(corpus_a, transfer_budget),
          "corpus B": train_records(corpus_b, transfer_budget)}
for name, rule_tuple in models.items():
    print(f"{name:<12} rules learned {len(rule_tuple):>2}  payloads {[vocabulary(rule_tuple)[256 + r] for r in range(len(rule_tuple))]}")

print()
token_table = {name: [len(encode(text, rule_tuple)) for text in transfer_heldout] for name, rule_tuple in models.items()}
print(f"{'held-out record':<34}{'bytes':>6}" + "".join(f"{name:>13}" for name in models))
for index, text in enumerate(transfer_heldout):
    print(f"{ascii(text):<34}{len(text_bytes(text)):>6}" + "".join(f"{token_table[name][index]:>13}" for name in models))
for name, rule_tuple in models.items():
    n_bytes, n_tokens = corpus_totals(transfer_heldout, rule_tuple)
    print(f"{name:<12} total bytes {n_bytes}  total tokens {n_tokens}  corpus bytes per token {n_bytes / n_tokens:.3f}"
          f"  all round trips {all(decode(encode(text, rule_tuple), rule_tuple) == text for text in transfer_heldout)}")

# %% [markdown]
# **What to notice.** Each corpus wins on the record that resembles it, and neither helps much with the record of
# spaces or the record of unfamiliar characters. The zero-merge column is the byte count. All round trips hold for
# all three models. "Which tokenizer is better" has no answer without saying "on which text".

# %% [markdown]
# ## 9. The transfer table as a picture
#
# One group of bars per held-out record, one bar per model, showing tokens per byte.
#
# **Predict first:** which group has three bars of nearly equal height, and why?

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.8))
bar_colours = {"zero merges": "#bbbbbb", "corpus A": "#2a7ab9", "corpus B": "#d9822b"}
width = 0.26
for offset, name in enumerate(models):
    heights = [token_table[name][index] / len(text_bytes(text)) for index, text in enumerate(transfer_heldout)]
    positions = [index + (offset - 1) * width for index in range(len(transfer_heldout))]
    ax.bar(positions, heights, width=width, color=bar_colours[name], label=name)
ax.set_xticks(range(len(transfer_heldout)))
ax.set_xticklabels([f"record {index + 1}" for index in range(len(transfer_heldout))])
ax.set_ylim(0, 1.25)
ax.set_ylabel("tokens per byte (lower = fewer tokens)")
ax.set_title("Same held-out records, three vocabularies")
ax.legend(ncol=3, loc="upper center", fontsize=9)
plt.show()
for index, text in enumerate(transfer_heldout):
    print(f"record {index + 1}: {ascii(text)}")

# %% [markdown]
# **What to notice.** The grey bars are all at 1. A coloured bar drops only where the held-out record shares byte
# patterns with that model's training corpus. The records are listed under the figure with `ascii()`, so the
# combining accent and the emoji are visible as code points.

# %% [markdown]
# ## 10. Save both models, reload them, and check everything again
#
# A measurement is only reproducible if the model behind it can be loaded again. The cell writes each model to
# the temporary folder, reads it back through the validating loader, and compares rules, encodings and round
# trips with the in-memory originals.
#
# **Predict first:** name the three equalities you would demand before trusting a reloaded model.

# %%
for name in ("corpus A", "corpus B"):
    path = TMP / (name.replace(" ", "-").lower() + ".json")
    path.write_text(dumps_model(models[name]), encoding="utf-8")
    restored = loads_model(path.read_text(encoding="utf-8"))
    same_rules = restored == models[name]
    same_ids = all(encode(text, restored) == encode(text, models[name]) for text in transfer_heldout)
    round_trips = all(decode(encode(text, restored), restored) == text for text in transfer_heldout)
    print(f"$TMP/{path.name:<16} {path.stat().st_size:>4} bytes  same rules {same_rules}  same IDs {same_ids}  round trips {round_trips}")
print("rules fit the file format's limit:", all(len(rule_tuple) <= MAX_RULES for rule_tuple in models.values()))

# %% [markdown]
# **What to notice.** Exact rules, exact IDs and exact text all survive. These are the checks the lesson's project
# asks you to make from a fresh process on your own corpora.

# %% [markdown]
# ## 11. Fewer tokens is not a smaller file
#
# Bytes per token counts IDs, not storage. An ID above 255 does not fit in one byte, so each stored ID needs at
# least two bytes in a fixed-width layout, and the model file must be stored too. The cell does that arithmetic
# for one held-out record under corpus A.
#
# **Predict first:** a 20-byte record becomes fewer tokens. Is two bytes per ID guaranteed to beat the original?

# %%
bytes_per_stored_id = 2                       # <- edit me (2 allows IDs up to 65,535)
record = transfer_heldout[0]                  # <- edit me

record_ids = encode(record, models["corpus A"])
stored = len(record_ids) * bytes_per_stored_id
model_file = len(dumps_model(models["corpus A"]).encode("utf-8"))
print("record:", repr(record))
print("original UTF-8 bytes          :", len(text_bytes(record)))
print("token IDs                     :", len(record_ids), "| largest ID", max(record_ids))
print(f"IDs stored at {bytes_per_stored_id} bytes each     :", stored)
print("the model file itself (bytes) :", model_file)
print("bytes per token               :", round(len(text_bytes(record)) / len(record_ids), 3))
print("stored IDs smaller than the original text:", stored < len(text_bytes(record)))

# %% [markdown]
# **What to notice.** The ratio and the storage cost are different quantities, printed side by side. Whether the
# stored IDs are smaller depends on the ID width, and the model file is an extra cost shared by every text. Bytes
# per token is also not speed, not accuracy and not model quality. Measure each of those in its own terms.

# %% [markdown]
# ## 12. A property test, and why a round trip alone is not enough
#
# A *property test* checks a relationship on many inputs. The first half of the cell checks the round trip on
# random strings with a fixed seed. The second half builds a deliberately wrong pair of functions that agree with
# each other: both use UTF-16 where UTF-8 belongs. Their round trip passes too.
#
# **Predict first:** which test catches the wrong pair: the round trip, or a comparison with exact expected bytes?

# %%
property_seed = 0                             # <- edit me
property_cases = 400                          # <- edit me

rng = random.Random(property_seed)
pool = "ab ,\n\tté界🐙\u0301<eos>"
failures = 0
for _ in range(property_cases):
    text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
    rule_tuple = all_rules[:rng.randint(0, len(all_rules))]
    failures += decode(encode(text, rule_tuple), rule_tuple) != text
print(f"round trip on {property_cases} random strings with seed {property_seed}: failures = {failures}")


def wrong_to_ids(text):
    return list(text.encode("utf-16-le"))     # WRONG on purpose: not UTF-8


def wrong_to_text(ids):
    return bytes(ids).decode("utf-16-le")     # the matching mistake


sample = "Aé"
print("wrong pair round-trips:", wrong_to_text(wrong_to_ids(sample)) == sample)
print("wrong IDs:", wrong_to_ids(sample), "| expected UTF-8 bytes, worked by hand in Part 1:", [65, 195, 169])
print("exact-value test catches it:", wrong_to_ids(sample) != [65, 195, 169], "| core.text_bytes agrees with the hand value:",
      text_bytes(sample) == [65, 195, 169])

# %% [markdown]
# **What to notice.** Both the correct and the wrong implementation pass their own round trip. Only the test
# against an independently known answer tells them apart. A round trip shows that two functions are inverses; it
# does not show that either one is right.

# %% [markdown]
# ## 13. A small failure gallery
#
# The lesson's project asks for failing cases next to the successes, each with the exception class you expect.
#
# **Predict first:** write the exception class for each of the four lines before you run the cell.

# %%
gallery = [                                   # <- edit me: (what it is, function, arguments)
    ("an invalid model document", loads_model, ('{"version": 1, "algorithm": "byte-bpe-min2-lexicographic", "eos_id": -1, "rules": [[256, 97]]}',)),
    ("an unknown ordinary ID", decode, ([999], models["corpus A"])),
    ("known IDs that are not UTF-8", decode, ([255, 254], models["corpus A"])),
    ("a frame without its end control", unframe, ([109, 105], models["corpus A"])),
    ("a correct frame, for contrast", unframe, (frame("mint", models["corpus A"]), models["corpus A"])),
]

for what, function, arguments in gallery:
    status, value = outcome(function, *arguments)
    print(f"{what:<32} {function.__name__:<12} -> {status}: {value}")
print("the end control is", EOS_ID, "and is never an ordinary ID")

# %% [markdown]
# **What to notice.** Each invalid input raises a specific class with a message naming the broken contract, and
# the valid frame returns its text. A program that never fails on invalid data may be quietly changing the task.

# %% [markdown]
# ## 14. The lesson's recipe and checkpoint, run here
#
# The lesson's `save_demo.py` recipe trains on two weighted records, saves, reloads and encodes a held-out text.
# The cell repeats those steps with the same inputs, writing the file to `$TMP`, and prints the three lines of
# the author's recorded run from `runs/tokenizer_build_20261009/recipe.txt` for comparison. Then it runs
# `examples.part8()`, the function behind the lesson's `--unit part8` command.

# %%
recipe_records = [("mint mint!", 2), ("mint tea", 1)]
recipe_heldout = "mint café 🐙"

recipe_rules = train_records(recipe_records, 6)
recipe_path = TMP / "my-tokenizer.json"
recipe_path.write_text(dumps_model(recipe_rules), encoding="utf-8")
recipe_restored = loads_model(recipe_path.read_text(encoding="utf-8"))
recipe_ids = encode(recipe_heldout, recipe_restored)
computed = (f"rules: {recipe_restored}\nheld-out IDs: {recipe_ids}\n"
            f"restored text: {decode(recipe_ids, recipe_restored)}\n")
recorded_path = Path("../runs/tokenizer_build_20261009/recipe.txt")
print(computed, end="")
if recorded_path.exists():
    print("identical to the recorded run:", computed == recorded_path.read_text(encoding="utf-8"))
else:
    print("recorded run not present in this checkout; nothing to compare with")
print()
examples.part8()

# %% [markdown]
# **What to notice.** The recipe's three lines equal the recorded run when the comparison prints `True`. The lines
# from `part8` are the lesson's "Observed output": the first measurement of this notebook and the table of cell 2.

# %% [markdown]
# ## Try it
#
# 1. **Two tiny corpora.** Train on `xyxy xyxy` and on `abcd abcd`, each with a budget of four, and measure both on
#    held-out `xyxy!`. Predict the byte count and both token counts. Run Answer 1.
# 2. **Held-out equals training.** Predict what the two curves of cell 5 look like if the "held-out" records are
#    the training records. Run Answer 2.
# 3. **Weights.** Corpus A's last record has weight 1. Predict whether raising that weight to 5, and then to 30,
#    changes the *first* rule that is learned. Run Answer 3.
# 4. **Bytes are not characters.** Under zero merges, predict tokens per code point for `tea` and for `茶`. What
#    does that say about comparing token counts across scripts? Run Answer 4.

# %%
# Answer 1: two tiny corpora, one held-out text
tiny_heldout = "xyxy!"
for tiny_training in ("xyxy xyxy", "abcd abcd"):
    tiny_rules = train(tiny_training, 4)
    n_bytes, n_tokens, ratio = measure(tiny_heldout, tiny_rules)
    print(f"trained on {tiny_training!r}: rules {tiny_rules}")
    print(f"   {tiny_heldout!r}: bytes {n_bytes}, tokens {n_tokens}, bytes per token {ratio}, IDs {encode(tiny_heldout, tiny_rules)},"
          f" round trip {decode(encode(tiny_heldout, tiny_rules), tiny_rules) == tiny_heldout}")

# %% [markdown]
# The two corpora look alike, yet they do not learn the same rules or even the same number of rules: the printed
# rule tuples show it. Only the corpus that shares bytes with the held-out text shortens it; under the other,
# every byte stays its own token. The `!` was in neither corpus and
# stays a byte in both. Both round trips hold.

# %%
# Answer 2: when the "held-out" text is the training text, the gap is zero everywhere
same_curve = [corpus_totals(training_records, all_rules[:k]) for k in budgets]
leak_gap = [abs(n_tokens / n_bytes - curves["training text"][k]) for k, (n_bytes, n_tokens) in zip(budgets, same_curve)]
print("largest difference between the two curves:", max(leak_gap))
print("tokens per byte at the full budget:", round(same_curve[-1][1] / same_curve[-1][0], 3),
      "| on the real held-out records:", round(curves["held-out text"][-1], 3))

# %% [markdown]
# The curves coincide, and the "held-out" number looks far better than the real one printed beside it. If
# evaluation text has leaked into training, the measurement reports memorisation.

# %%
# Answer 3: a heavier last record
rules_before = train_records(corpus_a, transfer_budget)
print(f"weights {[weight for _, weight in corpus_a]}: first rule {rules_before[0]} {vocabulary(rules_before)[256]!r}")
for new_weight in (5, 30):                    # <- edit me
    heavier = corpus_a[:-1] + [(corpus_a[-1][0], new_weight)]
    rules_after = train_records(heavier, transfer_budget)
    differ_at = next((rank for rank, (a, b) in enumerate(zip(rules_before, rules_after)) if a != b), None)
    print(f"last weight {new_weight:>2}: first rule {rules_after[0]} {vocabulary(rules_after)[256]!r}"
          f" | first rank where the rules differ: {differ_at}")
    print("   payloads:", [vocabulary(rules_after)[256 + rank] for rank in range(len(rules_after))])

# %% [markdown]
# A weight multiplies every pair count of its record. A moderate increase leaves the most frequent pair of the
# whole corpus in first place and changes only later ranks. A large one lets the heavy record's own pairs win
# from the first count on, and the learned payloads become pieces of that one record. The printed rank shows
# where each rule list first parts ways with the original.

# %%
# Answer 4: tokens per code point under zero merges
for text in ("tea", "茶", "thé", "🍵"):
    n_tokens = len(encode(text, ()))
    print(f"{ascii(text):<14} code points {len(text)}  bytes {len(text_bytes(text))}  tokens {n_tokens}"
          f"  tokens per code point {n_tokens / len(text):.2f}")

# %% [markdown]
# Before any merge, a text in a script whose characters need three bytes costs three times as many tokens per
# character as ASCII text. Byte coverage makes every text representable; it does not make token counts comparable
# across scripts. Compare like with like, or measure a multilingual held-out set designed for the question.

# %% [markdown]
# ## Clean up

# %%
print("files written under $TMP:", ", ".join(sorted(path.name for path in TMP.iterdir())))
scratch.cleanup()
print("temporary folder still exists:", TMP.exists())

# %% [markdown]
# **What to notice.** The only files this notebook wrote were in the temporary folder, and it is gone.
#
# Back to the lesson: [Build a tokenizer in Python, part 8](../tutorial/00_tokenizer_build_8_measure_and_transfer.md).
