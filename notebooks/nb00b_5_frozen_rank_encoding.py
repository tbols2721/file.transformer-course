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
# # Notebook 0b-5: Encode new text with frozen ranks, one decision per cell
#
# Companion to [Build a tokenizer in Python, part 5: Encode new text with frozen ranks](../tutorial/00_tokenizer_build_5_frozen_rank_encoding.md).
# Nothing is copied: `train`, `train_records`, `encode`, `pair_counts`, `replace_pair`, `vocabulary`, `decode` and
# `text_bytes` are imported from `code/tokenizer_build/core.py`, and the lesson's own checkpoint (`part5`) from
# `code/tokenizer_build/examples.py`.
#
# **What you can tinker with**
# - the training text and the merge budget that produce the frozen rules
# - the new ("held-out") text that is encoded with those rules
# - how many times a later-ranked pair is repeated in the new text (to try to make frequency win; it never does)
# - the weighted records of a second model on which a frequency-first encoder gives *different* IDs
# - the alphabet, string length and random seed of the comparison with the ordered-rule reference algorithm
#
# **Run time:** a few seconds on a laptop CPU. No network, no GPU, no files written.
# Every number in the "What to notice" cells is printed by a code cell. Edit a value marked `# <- edit me` and
# re-run from that cell downward.
#
# **Vocabulary used below, said once.** A *token ID* is an integer that names a piece of bytes. IDs 0 to 255 name
# the single bytes. A *rule* is a pair of IDs `(left, right)` that training decided to glue together. The rule's
# *rank* is its position in the rule tuple, counted from zero. The rule at rank `r` creates the new ID `256 + r`.
# The *payload* of an ID is the bytes it stands for. *Frozen* means: the rule tuple is not changed by encoding.

# %%
import itertools
import random
import sys

sys.path.insert(0, "../code/tokenizer_build")

import matplotlib.pyplot as plt

import core
import examples
from core import decode, encode, pair_counts, replace_pair, text_bytes, train, train_records, vocabulary

# %matplotlib inline


def payload(token_id, rules):
    """The bytes one ID stands for, looked up in the vocabulary the rules define."""
    return vocabulary(rules)[token_id]


def label(pair, rules):
    """A pair of IDs shown with the bytes each side stands for, e.g. (97, 98) = b'a'+b'b'."""
    return f"{pair} = {payload(pair[0], rules)!r}+{payload(pair[1], rules)!r}"


print("functions imported from:", core.__name__ + ".py", "and", examples.__name__ + ".py")

# %% [markdown]
# ## 1. Train once, then freeze
#
# This cell is the only place in the notebook where a vocabulary is *learned*. `train(text, max_merges)` returns a
# tuple of pairs. From here on that tuple is treated as read-only.
#
# **Say it aloud:** "rules equals train of training text with a budget of two merges; rank r creates ID two hundred
# fifty-six plus r."
#
# **Predict first:** in `abababcccc`, the pairs `ab` and `cc` both occur three times. Which one gets rank 0, and why?

# %%
training_text = "abababcccc"                  # <- edit me
max_merges = 2                                # <- edit me

rules = train(training_text, max_merges)
frozen_copy = rules                           # kept to prove later that encoding never changes the rules

print("training counts before any merge:", pair_counts(text_bytes(training_text)))
print("rules:", rules)
for rank, pair in enumerate(rules):
    print(f"  rank {rank}: {label(pair, rules)}  ->  new ID {256 + rank}  payload {payload(256 + rank, rules)!r}"
          f"  hex {payload(256 + rank, rules).hex(' ')}")

# %% [markdown]
# **What to notice.** Both pairs had the same count in the training text. The trainer breaks a tie by taking the
# smaller pair in ordinary tuple order, and `(97, 98)` sorts before `(99, 99)`. So `ab` holds rank 0 and `cc` holds
# rank 1. That order is the whole model. Nothing else from training survives: not the counts, not the text.

# %% [markdown]
# ## 2. Look at the new text the way a trainer would, and the way the encoder does
#
# The new text starts again from plain bytes. The cell counts its adjacent pairs and puts two columns side by
# side: the count in the new text (what a *trainer* would look at) and the frozen rank (what the *encoder* looks at).
#
# **Say it aloud:** "a pair is eligible when it is adjacent in the current IDs and it is a key of the ranks
# dictionary."
#
# **Predict first:** for `abcccc`, which pair has the highest count? Which pair will the encoder apply first?

# %%
new_text = "abcccc"                           # <- edit me

ids0 = text_bytes(new_text)
ranks = {pair: rank for rank, pair in enumerate(rules)}        # the same dictionary encode() builds on its line 157
counts0 = pair_counts(ids0)

print("new text as byte IDs:", ids0)
print(f"{'pair':<28}{'count here':>11}{'frozen rank':>13}   eligible?")
for pair, count in counts0.items():
    rank = ranks.get(pair)
    print(f"{label(pair, rules):<28}{count:>11}{str(rank):>13}   {'yes' if pair in ranks else 'no (never learned)'}")

eligible0 = [pair for pair in counts0 if pair in ranks]
trainer_choice = min(counts0, key=lambda item: (-counts0[item], item)) if counts0 else None
encoder_choice = min(eligible0, key=lambda item: ranks[item]) if eligible0 else None
print("a trainer started on this text would pick:", trainer_choice, "(highest count)")
print("the frozen encoder picks:                 ", encoder_choice, "(smallest rank among the eligible pairs)")

# %% [markdown]
# **What to notice.** The two answers differ. The pair with the highest count in the new text is not the pair the
# encoder applies first. `(98, 99)`, which is `b` next to `c`, occurs in the text but has no rank, so it can never
# be chosen at all. The encoder's `min` uses `ranks[item]` as its key. The counts are used only to find which
# pairs are present.

# %% [markdown]
# ## 3. The same table as a picture
#
# One bar per adjacent pair of the new text. The height is the count in the new text. The colour says whether the
# pair is eligible, and the text above each bar gives its frozen rank. The encoder's first choice has a black outline.
#
# **Predict first:** is the outlined bar the tallest one?

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
pairs0 = list(counts0)
heights = [counts0[pair] for pair in pairs0]
colours = ["#2a7ab9" if pair in ranks else "#bbbbbb" for pair in pairs0]
bars = ax.bar(range(len(pairs0)), heights, color=colours)
for index, pair in enumerate(pairs0):
    text = f"rank {ranks[pair]}" if pair in ranks else "no rank"
    ax.text(index, heights[index] + 0.08, text, ha="center", fontsize=10)
    if pair == encoder_choice:
        bars[index].set_edgecolor("black")
        bars[index].set_linewidth(2.5)
ax.set_xticks(range(len(pairs0)))
ax.set_xticklabels([str(pair) for pair in pairs0])
ax.set_ylim(0, max(heights + [1]) + 0.8)
ax.set_xlabel("adjacent pair of IDs in the new text")
ax.set_ylabel("count in the new text")
ax.set_title("Blue = learned (eligible), grey = never learned; outline = applied first")
plt.show()

# %% [markdown]
# **What to notice.** With the starting values the outlined bar is the *shortest* blue bar. Height is frequency in
# the new text; the choice follows the label above the bar.

# %% [markdown]
# ## 4. Watch `encode` decide, event by event
#
# `encode` accepts an optional third argument, an *observer*: a function that `encode` calls with a dictionary
# after each event. Passing `events.append` makes every event land in a list. The cell then prints one block per
# pass of the `while True` loop: the IDs before, the eligible pairs with their ranks and their counts, the pair
# selected, and the IDs after.
#
# **Say it aloud:** "pair equals the minimum of eligible, keyed by rank; ids equals replace pair of ids, that
# pair, two hundred fifty-six plus its rank."
#
# **Predict first:** write the ID list after each pass for `abcccc` before you run the cell.

# %%
events = []
encoded = encode(new_text, rules, events.append)

print("event actions in order:", [event["action"] for event in events])
step = 0
for position, event in enumerate(events):
    if event["action"] != "select":
        continue
    step += 1
    before = event["sequences"][0]
    after = events[position + 1]["sequences"][0]          # the "replace" event that always follows a "select"
    chosen = tuple(event["pair"])
    counts_now = pair_counts(before)
    print(f"pass {step}")
    print(f"  IDs before : {before}   (length {len(before)})")
    for pair in counts_now:
        if pair in ranks:
            print(f"    eligible {label(pair, rules):<26} rank {ranks[pair]}   count in the current IDs {counts_now[pair]}")
    print(f"  selected   : {chosen} because rank {ranks[chosen]} is the smallest eligible rank")
    print(f"  IDs after  : {after}   (length {len(after)})")
print("stop reason:", events[-1]["reason"])
print("encoded IDs:", encoded)
print("payload of each ID:", [payload(token_id, rules) for token_id in encoded])
print("rules after encoding are the very same object:", rules is frozen_copy, "| value:", rules)

# %% [markdown]
# **What to notice.** Each pass applies exactly one rule everywhere it occurs, left to right, and the list gets
# shorter. The rule tuple printed at the end is the one printed in cell 1: encoding added no rule and no ID. The
# loop stopped for one reason only, printed above.

# %% [markdown]
# ## 5. Try to make frequency win
#
# If frequency in the new text mattered, piling up more copies of the later-ranked pair should eventually change
# which pair goes first. The cell builds new texts `ab` + `c` repeated `n` times, for several `n`, and records the
# first selected pair each time.
#
# **Predict first:** with one hundred `c`s, so that `cc` occurs ninety-nine times and `ab` once, which pair is
# selected first?

# %%
c_repeats = [2, 4, 10, 100]                   # <- edit me


def first_selected(text, rule_tuple):
    """The pair of the first 'select' event, or None when no learned pair is present."""
    seen = []
    encode(text, rule_tuple, seen.append)
    selections = [tuple(event["pair"]) for event in seen if event["action"] == "select"]
    return selections[0] if selections else None


for n in c_repeats:
    text = "ab" + "c" * n
    counts = pair_counts(text_bytes(text))
    print(f"n = {n:>3}: count of (97, 98) = {counts.get((97, 98), 0)}, count of (99, 99) = {counts.get((99, 99), 0):>2}"
          f"  ->  first selected {first_selected(text, rules)}")

# %% [markdown]
# **What to notice.** The first selected pair is the same on every line, however lopsided the counts become. The
# count never enters the `min` key, so no amount of repetition can promote a later rank.

# %% [markdown]
# ## 6. A case where choosing by frequency gives different IDs
#
# The lesson points out that in the `abcccc` example the two pairs do not touch, so either order ends in the same
# list. Here is a model where the order changes the answer. The rules are learned from two weighted records, so
# `aa` gets rank 0 and `ab` gets rank 1. The cell then encodes one text twice: with the real `encode`, and with a
# deliberately *wrong* encoder written here that picks the most frequent eligible pair. The wrong encoder is not in
# `code/`; it exists only to be compared. It still uses the lesson's `replace_pair`.
#
# **Predict first:** the text is `aabab`. Rank order merges `aa` first. Frequency order merges `ab` first (it occurs
# twice). Write both final ID lists.

# %%
records2 = [("aa", 3), ("ab", 2)]             # <- edit me (text, weight) records for the second model
text2 = "aabab"                               # <- edit me

rules2 = train_records(records2, 2)
ranks2 = {pair: rank for rank, pair in enumerate(rules2)}


def encode_by_frequency(text, rule_tuple):
    """WRONG on purpose: among eligible pairs choose the highest count in the current IDs (ties: smaller pair)."""
    ids = text_bytes(text)
    rank_of = {pair: rank for rank, pair in enumerate(rule_tuple)}
    order = []
    while True:
        counts = pair_counts(ids)
        eligible = [pair for pair in counts if pair in rank_of]
        if not eligible:
            return ids, order
        pair = min(eligible, key=lambda item: (-counts[item], item))
        order.append(pair)
        ids = replace_pair(ids, pair, 256 + rank_of[pair])


right_events = []
right = encode(text2, rules2, right_events.append)
right_order = [tuple(event["pair"]) for event in right_events if event["action"] == "select"]
wrong, wrong_order = encode_by_frequency(text2, rules2)

print("rules of the second model:", rules2)
print("counts in the new text:", pair_counts(text_bytes(text2)))
print("frozen-rank encoder : order", right_order, "-> IDs", right)
print("frequency encoder   : order", wrong_order, "-> IDs", wrong)
print("same IDs?", right == wrong)
print("both decode to the same text?", decode(right, rules2) == decode(wrong, rules2) == text2)

# %% [markdown]
# **What to notice.** The two encoders return different ID lists for the same text and the same rules, and both
# lists decode to the original text. So a round-trip test alone cannot tell them apart. A language model trained on
# IDs from one encoder would be fed different IDs by the other. This is why the lesson tests the *selection trace*
# and not only the final list.

# %% [markdown]
# ## 7. Why `while True` stops: the length only goes down
#
# The cell encodes several texts and records the length of the ID list after every replacement. Each replacement
# turns two IDs into one at least once, so the length drops by at least one per pass, and a length cannot drop
# below zero.
#
# **Predict first:** can any line in the plot go up or stay flat between two passes?

# %%
longer_training = "the cat sat on the mat. the cat ate."     # <- edit me
longer_merges = 8                                            # <- edit me
texts_to_plot = ["the cat sat", "that hat", "tttt", "xyz"]   # <- edit me (keep these to plain ASCII for the legend)

rules3 = train(longer_training, longer_merges)
print("rules learned:", len(rules3))
fig, ax = plt.subplots(figsize=(7, 3.6))
for text in texts_to_plot:
    seen = []
    encode(text, rules3, seen.append)
    lengths = [len(seen[0]["sequences"][0])] + [len(event["sequences"][0]) for event in seen if event["action"] == "replace"]
    drops = [a - b for a, b in zip(lengths, lengths[1:])]
    print(f"{text!r:<16} lengths {lengths}  smallest drop per pass: {min(drops) if drops else 'no pass'}")
    ax.plot(range(len(lengths)), lengths, marker="o", label=repr(text))
ax.set_xlabel("replacement passes completed")
ax.set_ylabel("number of IDs")
ax.set_title("Every pass shortens the list, so the loop must end")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** No line rises or stays level between two passes; the smallest drop printed is at least one. A
# text with no learned pair has a single point: zero passes, and its length is its byte count.

# %% [markdown]
# ## 8. A second way to compute the same answer
#
# The lesson's *reference algorithm* visits every rule once, in rank order, and replaces whatever occurrences
# exist at that moment. It never searches for "the smallest eligible rank". The cell writes that reference in four
# lines, then compares it with `encode` on every string up to a chosen length over a small alphabet, and on random
# strings that include multibyte characters.
#
# **Say it aloud:** "for rank and pair in enumerate of rules: ids equals replace pair of ids, pair, two hundred
# fifty-six plus rank."
#
# **Predict first:** on how many of the strings will the two disagree?

# %%
alphabet = "abc"                              # <- edit me
max_length = 6                                # <- edit me (the number of strings grows as len(alphabet) ** length)
random_seed = 0                               # <- edit me
random_cases = 300                            # <- edit me


def encode_in_rule_order(text, rule_tuple):
    ids = text_bytes(text)
    for rank, pair in enumerate(rule_tuple):
        ids = replace_pair(ids, pair, 256 + rank)
    return ids


exhaustive = ["".join(letters) for n in range(max_length + 1) for letters in itertools.product(alphabet, repeat=n)]
rule_sets = [rules, rules2, train("abcabcabcaabbcc", 6), train("aaaaaaaabbbbabab", 5)]
mismatches = sum(encode(text, rs) != encode_in_rule_order(text, rs) for rs in rule_sets for text in exhaustive)
print(f"exhaustive: {len(exhaustive)} strings x {len(rule_sets)} rule sets = {len(exhaustive) * len(rule_sets)} comparisons,"
      f" mismatches: {mismatches}")

rng = random.Random(random_seed)
pool = "ab c\né界🐙e\u0301"
random_mismatches = 0
for _ in range(random_cases):
    train_text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 30)))
    test_text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 30)))
    rs = train(train_text, rng.randint(0, 8))
    random_mismatches += encode(test_text, rs) != encode_in_rule_order(test_text, rs)
print(f"random: {random_cases} (training text, new text) cases with seed {random_seed}, mismatches: {random_mismatches}")

# %% [markdown]
# **What to notice.** Both mismatch counts are printed above. Two different procedures agreeing on this many inputs
# is evidence, not a proof; the proof is the lesson's argument that a later rule can never create a fresh
# occurrence of an earlier pair. The repository's `test_core.py` runs a larger comparison of the same kind.

# %% [markdown]
# ## 9. Text the training never saw, zero rules, and empty text
#
# Every byte value from 0 to 255 already has an ID, so nothing can be "unknown". The cell encodes characters that
# are absent from the training text, encodes with an empty rule tuple, and encodes the empty string.
#
# **Predict first:** how many IDs does `界` become under the two-rule model? (It is three bytes in UTF-8.)

# %%
unseen = ["界", "🐙", "é", "e\u0301", "a\tb\n", ""]        # <- edit me

for text in unseen:
    ids = encode(text, rules)
    print(f"{ascii(text):<14} code points {len(text)}  bytes {len(text_bytes(text))}  IDs {ids}"
          f"  round trip {decode(ids, rules) == text}")
print("zero rules:", encode("abcccc", ()), "== the bytes:", encode("abcccc", ()) == text_bytes("abcccc"))

# %% [markdown]
# **What to notice.** Unseen characters stay as their bytes, one ID per byte, and still round-trip. (The first
# column is printed with `ascii()`, so look-alike strings can be told apart.) `é` as one code
# point and `e` followed by the combining accent `\u0301` are different byte sequences, so they get different IDs;
# nothing is normalised. With zero rules the encoder returns the bytes unchanged.

# %% [markdown]
# ## 10. Two ID lists, one text
#
# `decode` turns IDs back into text. Under the two-rule model both `[97, 98]` and `[256]` stand for the bytes of
# `ab`. The encoder only ever produces one of them.
#
# **Say it aloud:** "decoding the encoding of s returns s." (The reverse, encoding the decoding of arbitrary IDs,
# need not return those IDs.)

# %%
candidates = [[97, 98], [256]]                # <- edit me (any ordinary IDs valid under `rules`)

for ids in candidates:
    text = decode(ids, rules)
    again = encode(text, rules)
    print(f"IDs {ids} -> text {text!r} -> re-encoded {again}   same IDs back? {again == ids}")

# %% [markdown]
# **What to notice.** Decoding is many-to-one over ID lists. Re-encoding picks the one list that the rank policy
# produces. That list is a deterministic choice, not a promise of the fewest possible tokens.

# %% [markdown]
# ## 11. The lesson's checkpoint, run here
#
# `examples.part5()` is the function behind the lesson's `--unit part5` command. Running it here prints the same
# six lines the lesson records under "Observed output", so you can compare them by eye.

# %%
examples.part5()

# %% [markdown]
# **What to notice.** "Selected pairs" is the trace from cell 4 and "Held-out counts" is the table from cell 2. These
# lines match the lesson's recorded output character for character when the lesson and `core.py` agree.

# %% [markdown]
# ## Try it
#
# 1. **A changed input.** Predict the order of selected pairs and the final IDs for `ccabccab` under the two-rule
#    model `((97, 98), (99, 99))`. Then run Answer 1.
# 2. **Reverse the ranks by changing the training text.** Predict the rules `train("ccccababab", 2)` learns. Does
#    `abcccc` now get `cc` merged first? Run Answer 2.
# 3. **A rule that needs an earlier rule.** Train on `abcabcabc` with 2 merges. Predict what rank 1 looks like and
#    how `abcab` is encoded. Run Answer 3.
# 4. **Fewest tokens?** For the rules `((97, 97), (97, 98))` and the text `aab`, list every ID list that decodes to
#    `aab`, and say which one the encoder returns. Run Answer 4.

# %%
# Answer 1: ccabccab under the worked two-rule model
answer_rules = ((97, 98), (99, 99))
seen = []
answer_ids = encode("ccabccab", answer_rules, seen.append)
print("counts in the new text:", pair_counts(text_bytes("ccabccab")))
print("selected in order:", [tuple(event["pair"]) for event in seen if event["action"] == "select"])
for event in seen:
    if event["action"] in ("start", "replace"):
        print(f"  {event['action']:<8}", event["sequences"][0])
print("final IDs:", answer_ids, "| round trip:", decode(answer_ids, answer_rules) == "ccabccab")

# %% [markdown]
# `cc` and `ab` each occur twice here, and `cc` even comes first in the text. Neither fact matters: `(97, 98)` has
# rank 0, so it is applied first, and `(99, 99)` second.

# %%
# Answer 2: the same two pairs learned in the other order
swapped = train("ccccababab", 2)
print("training counts:", pair_counts(text_bytes("ccccababab")))
print("rules:", swapped)
seen = []
swapped_ids = encode("abcccc", swapped, seen.append)
print("selected in order:", [tuple(event["pair"]) for event in seen if event["action"] == "select"])
print("IDs under the swapped model :", swapped_ids)
print("IDs under the original model:", encode("abcccc", ((97, 98), (99, 99))))
more_c = train("ccccccababab", 2)              # cc now strictly more frequent than ab in training
print("with two more c's in training:", pair_counts(text_bytes("ccccccababab")))
print("rules:", more_c, "-> abcccc encodes to", encode("abcccc", more_c),
      "payloads", [payload(token_id, more_c) for token_id in encode("abcccc", more_c)])

# %% [markdown]
# Moving the `c`s to the front does not change the counts: the two pairs still tie, and the tie still goes to the
# smaller tuple `(97, 98)`. Position in the training text is not a tie-breaker. To give `cc` rank 0 you must make it
# strictly more frequent in training, as the last two lines do; then the same new text gets different IDs,
# because ID 256 now means `cc`.

# %%
# Answer 3: a rule whose left side is an ID created by an earlier rule
chained = train("abcabcabc", 2)
print("rules:", chained)
for rank, pair in enumerate(chained):
    print(f"  rank {rank}: {pair} -> ID {256 + rank} payload {payload(256 + rank, chained)!r}")
seen = []
chained_ids = encode("abcab", chained, seen.append)
for event in seen:
    if event["action"] in ("start", "replace"):
        print(f"  {event['action']:<8}", event["sequences"][0])
print("final IDs:", chained_ids, "payloads:", [payload(token_id, chained) for token_id in chained_ids])

# %% [markdown]
# Rank 1 is `(256, 99)`: "the token `ab`, then the byte `c`". It cannot apply until rank 0 has produced a 256. This
# is why a rule that becomes applicable only through a new ID always has a later rank, and why visiting rules once
# in rank order (cell 8) is enough.

# %%
# Answer 4: every segmentation of "aab" under ((97, 97), (97, 98)), and the one the encoder returns
small_rules = ((97, 97), (97, 98))
small_vocab = vocabulary(small_rules)
target = text_bytes("aab")
found = []
for n in range(1, len(target) + 1):
    for ids in itertools.product([97, 98, 256, 257], repeat=n):
        if list(b"".join(small_vocab[token_id] for token_id in ids)) == target:
            found.append(list(ids))
for ids in found:
    print(f"{ids}  ({len(ids)} IDs)")
print("encoder returns:", encode("aab", small_rules))

# %% [markdown]
# There are several ID lists for the same three bytes, and two of them have the same shortest length. The encoder
# returns the one that rank order produces (`aa` first), which is one of the shortest here. In general nothing in
# the algorithm searches for the shortest list.
#
# Back to the lesson: [Build a tokenizer in Python, part 5](../tutorial/00_tokenizer_build_5_frozen_rank_encoding.md).
