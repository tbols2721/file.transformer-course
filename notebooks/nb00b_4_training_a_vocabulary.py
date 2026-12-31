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
# # Notebook 0b-4: Training a vocabulary, traced merge by merge
#
# Companion to [Build a tokenizer in Python, part 4: Learn a vocabulary from a corpus](../tutorial/00_tokenizer_build_4_training_a_vocabulary.md).
# The functions come from `code/tokenizer_build/core.py`: `prepare_records`, `corpus_counts`, `vocabulary`, `train_records` and `train`, together with `pair_counts` and `replace_pair` from Part 3. This notebook imports that file; nothing is copied.
#
# Training is a loop of four actions: **count** the adjacent pairs of the whole corpus, **select** one pair by a stated rule, **replace** it everywhere by a new ID, and **record** the pair as a rule. This notebook does one turn of that loop by hand with the lesson's helpers, then runs the lesson's trainer with an observer attached and prints and draws the state after every merge: the counts as a bar chart, the chosen pair, and the sequences. At the end it plots how the sequence length falls as merges are added.
#
# **What you can tinker with**
# - the records `(text, weight)` of the corpus and the merge budget (Steps 1 to 7)
# - the records used to show that a boundary between records is not a pair (Step 3)
# - hand-written rules for `vocabulary`, including broken ones (Step 8)
# - the inputs of the three stop reasons and of the tie rule (Steps 9 and 10)
# - a longer training text and its merge budget for the length curve (Step 12)
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about four seconds on a laptop CPU. Nothing is written to disk and nothing is downloaded. There is no randomness anywhere: the same inputs always give the same rules.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt (write the prediction down before running). After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's code and define the drawing helpers
#
# We import `core` and `examples` from `code/tokenizer_build`. The helpers only print and draw; every number comes from the lesson's functions.
#
# - `piece` and `pair_name` make readable labels: the two IDs of a pair and, in quotes, each ID's payload.
# - `pair_bars` draws weighted pair counts as a bar chart, with the chosen pair in orange.
# - `draw_records` draws each record's current sequence as boxes: one box per ID, as wide as the number of bytes it stands for.
# - `as_rules` turns the list-of-lists stored in an observer snapshot back into the tuple of tuples that `core.vocabulary` requires.
#
# **Say it aloud:** "a rule is an ordered pair of existing IDs; the rule at rank r creates ID two hundred and fifty-six plus r".
#
# **Predict first:** `core.train("abab", 1)` learns at most one rule. Which pair?

# %%
import sys
sys.path.insert(0, "../code/tokenizer_build")     # the lesson's code lives here

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

import core                                         # the lesson's tokenizer (imported, not copied)
import examples                                     # the lesson's checkpoints
# %matplotlib inline

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RECORD_COLOURS = [BLUE, ORANGE, AQUA, YELLOW]
TINTS = ["#cce3fd", "#efefef"]


def piece(token_id, vocab):
    """A short printable form of an ID's payload, for example ab or \\xc3."""
    return str(vocab[token_id])[2:-1].replace("$", r"\$")


def pair_name(pair, vocab):
    return f"({pair[0]}, {pair[1]})   '{piece(pair[0], vocab)}' + '{piece(pair[1], vocab)}'"


def as_rules(lists):
    return tuple(tuple(pair) for pair in lists)


def by_selection_order(counts):
    """Pairs sorted the way the trainer ranks them: largest count first, then smallest pair."""
    return sorted(counts, key=lambda pair: (-counts[pair], pair))


def pair_bars(ax, counts, vocab, chosen=None, title="", limit=None, top=None):
    order = by_selection_order(counts)[:top]
    values = [counts[pair] for pair in order]
    bars = ax.barh(range(len(order)), values, color=[ORANGE if pair == chosen else BLUE for pair in order], height=0.62)
    ax.bar_label(bars, padding=3, fontsize=8, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pair_name(pair, vocab) for pair in order], fontsize=8, color=INK)
    ax.set_ylim(max(len(order), 4) - 0.5, -0.5)     # largest on top; at least four slots so bars keep one thickness
    ax.set_xlim(0, (limit or max(values, default=1)) * 1.15)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(title, fontsize=9, loc="left", color=INK)


def draw_records(ax, sequences, weights, vocab, title=""):
    widest = 1
    for row, (ids, weight) in enumerate(zip(sequences, weights)):
        y = -1.25 * row
        offset = 0
        for index, token_id in enumerate(ids):
            width = len(vocab[token_id])
            ax.add_patch(Rectangle((offset, y), width, 1, facecolor=TINTS[index % 2], edgecolor=INK, lw=1.1))
            ax.text(offset + width / 2, y + 0.64, str(token_id), ha="center", va="center", fontsize=9, color=INK)
            ax.text(offset + width / 2, y + 0.26, f"'{piece(token_id, vocab)}'", ha="center", va="center",
                    fontsize=7.5, color=MUTED)
            offset += width
        ax.text(-0.2, y + 0.5, f"weight {weight}", ha="right", va="center", fontsize=8, color=MUTED)
        widest = max(widest, offset)
    ax.set_xlim(-2.2, max(widest, 6) + 0.2)
    ax.set_ylim(-1.25 * (len(sequences) - 1) - 0.15, 1.15)
    ax.axis("off")
    ax.set_title(title, fontsize=9, loc="left", color=INK)


BASE = core.vocabulary(())                          # the 256 base entries
print('core.train("abab", 1) =', core.train("abab", 1))

# %% [markdown]
# **What to notice.** The result is a **tuple of pairs**: the learned rules, in order. That tuple is the whole trained model. No counts are kept in it.

# %% [markdown]
# ## Step 1 (lesson T4.1): the corpus is a list of weighted records
#
# A **record** is one unit of training text whose boundary we keep, written as a `(text, weight)` tuple. The **weight** is a positive whole number meaning "this many identical copies". `core.prepare_records` turns the records into two lists of equal length: the byte-ID sequence of each text, and the weights. A record is stored once however large its weight.
#
# **Say it aloud:** `sequences, weights = core.prepare_records(records)` is "unpack the two returned lists into the names sequences and weights".
#
# **Predict first:** the default corpus has two records. How many sequences are stored, and how many bytes in total?

# %%
records = [("abab!", 2), ("abab?", 1)]              # <- edit me: (text, weight) tuples
max_merges = 8                                      # <- edit me: the merge budget used from Step 6 on

sequences, weights = core.prepare_records(records)
for index, ((text, weight), ids) in enumerate(zip(records, sequences)):
    print(f"record {index}: text {text!r:<9} weight {weight}  ->  IDs {ids}")
print("weights:", weights)
print("stored sequences:", len(sequences), "  stored IDs in total:", sum(len(ids) for ids in sequences))
print("IDs if every copy were written out:", sum(len(ids) * w for ids, w in zip(sequences, weights)))

for bad in ([("ab", 0)], [("ab", True)], ["ab"], [(b"ab", 1)]):
    try:
        core.prepare_records(bad)
    except (TypeError, ValueError) as error:
        print(f"prepare_records({bad!r}) raised {type(error).__name__}: {error}")

# %% [markdown]
# **What to notice.** Each text became its own list of byte IDs (Part 1), and the weights sit in a parallel list. The weight does not create copies: the stored total is smaller than the written-out total. A zero weight, a Boolean weight, a bare string in place of a tuple, and bytes in place of text are all refused, each with a message naming the contract that was broken.

# %% [markdown]
# ## Step 2 (lesson T4.1): weighted counts
#
# For a pair `p`, the corpus count is the sum over records of *weight times the count inside that record*. The lesson writes this $C(p)=\sum_j w_j c_j(p)$ and says it "capital C of p equals the sum, over records j, of weight j times the local count of p in record j". We print that sum term by term, compare with `core.corpus_counts`, and draw it as a stacked bar chart: each bar's segments are the records' contributions.
#
# **Say it aloud:** `counts.get(pair, 0) + count * weight` is "the total so far for this pair, or zero, plus this record's count times this record's weight".
#
# **Predict first:** each default record contains `ab` twice. What is the weighted count of `(97, 98)`?

# %%
local = [core.pair_counts(ids) for ids in sequences]          # Part 3's counter, one record at a time
counts = core.corpus_counts(sequences, weights)

print(f"{'pair':<30}{'sum of weight x local count':<36}{'= total':>8}")
for pair in by_selection_order(counts):
    terms = " + ".join(f"{w}x{c.get(pair, 0)}" for w, c in zip(weights, local))
    by_hand = sum(w * c.get(pair, 0) for w, c in zip(weights, local))
    print(f"{pair_name(pair, BASE):<30}{terms:<36}{by_hand:>8}")
    assert by_hand == counts[pair]
print()
print("core.corpus_counts:", counts)

order = by_selection_order(counts)
fig, ax = plt.subplots(figsize=(7.6, 0.9 + 0.45 * max(len(order), 2)))
if len(records) <= len(RECORD_COLOURS):
    left = [0] * len(order)
    for index, (w, c) in enumerate(zip(weights, local)):
        part = [w * c.get(pair, 0) for pair in order]
        ax.barh(range(len(order)), part, left=left, color=RECORD_COLOURS[index], edgecolor="white", lw=1.5,
                height=0.62, label=f"record {index}: {ascii(records[index][0])} with weight {w}")
        left = [a + b for a, b in zip(left, part)]
    ax.legend(frameon=False, fontsize=8, loc="lower right")
else:
    ax.barh(range(len(order)), [counts[pair] for pair in order], color=BLUE, height=0.62)
for row, pair in enumerate(order):
    ax.text(counts[pair] + 0.08, row, str(counts[pair]), va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([pair_name(pair, BASE) for pair in order], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, max(counts.values(), default=1) * 1.15)
ax.set_xlabel("weighted occurrences", fontsize=8, color=MUTED)
ax.xaxis.get_major_locator().set_params(integer=True)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("weighted pair counts of the corpus, by contributing record", fontsize=10, loc="left", color=INK)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Each row of the printout is the lesson's formula with the numbers filled in: one term per record. A record with a larger weight contributes a longer segment for the same local count. A pair that appears in only one record has a single segment. No pair mixes the end of one record with the start of the next, because each record was counted separately.

# %% [markdown]
# ## Step 3 (lesson T4.1): a boundary between records is not a pair
#
# Three corpora that hold the same two letters: as two separate records, as one joined record, and as one record with a space between. We count each.
#
# **Say it aloud:** "the formula introduces no cross-record windows".
#
# **Predict first:** how many pairs does `[("a", 1), ("b", 1)]` have?

# %%
variants = {                                        # <- edit me
    "two records": [("a", 1), ("b", 1)],
    "joined": [("ab", 1)],
    "joined with a space": [("a b", 1)],
}
for name, variant in variants.items():
    print(f"{name:<20} {str(variant):<24} ->  counts {core.corpus_counts(*core.prepare_records(variant))}")

# %% [markdown]
# **What to notice.** Two one-letter records have no adjacent pair at all. Joining them invents a pair; joining them with a separator invents two different pairs involving the separator. So "keep the records separate" is a real choice with visible consequences, not a formality. (The `*` in `corpus_counts(*prepare_records(...))` hands the two returned lists to the function as its two arguments.)

# %% [markdown]
# ## Step 4 (lesson T4.2, T4.5): select one pair by a stated rule
#
# The trainer's selection line is `pair = min(counts, key=lambda item: (-counts[item], item))`. Read it in pieces. For each pair, the `lambda` builds a **key**: a tuple of the *negated* count and the pair itself. `min` returns the pair whose key is smallest. Negating turns "largest count" into "smallest key"; when two counts tie, Python compares the second part of the key, the pair, so the pair with the smaller numbers wins.
#
# We print every pair with its key, sorted by key, and then apply the lesson's line.
#
# **Say it aloud:** `lambda item: (-counts[item], item)` is "the function that takes item and gives back the tuple: minus the count of item, then item".
#
# **Predict first:** which pair has the smallest key in the default corpus?

# %%
print(f"{'pair':<30}{'count':>6}   key = (-count, pair)")
for pair in by_selection_order(counts):
    print(f"{pair_name(pair, BASE):<30}{counts[pair]:>6}   {(-counts[pair], pair)}")

selected = min(counts, key=lambda item: (-counts[item], item))     # the trainer's own expression
print()
print("selected pair:", selected, " with weighted count", counts[selected])
print("it would be learned only if its count is at least 2:", counts[selected] >= 2)
print("tuples compare left to right:  (-3, (97, 98)) < (-3, (98, 97)) is", (-3, (97, 98)) < (-3, (98, 97)))

# %% [markdown]
# **What to notice.** The first row has the most negative first component, so it is the minimum. The last line shows the tie rule on two made-up keys with equal counts: the comparison falls through to the pairs, and the pair with the smaller left ID is smaller. This order is called **lexicographic**. It is a convention, chosen so that the result never depends on the order in which pairs happened to be seen.

# %% [markdown]
# ## Step 5 (lesson T4.5): one turn of the loop by hand
#
# One full turn with the lesson's helpers, written out: the selected pair gets the next free ID (256 for the first rule); **each record is rewritten separately** with Part 3's `replace_pair`; the pair is appended to the rules; and the pairs are counted again. The two bar charts show the counts before and after, on the same scale.
#
# **Say it aloud:** `rules + (pair,)` is "the tuple rules with one more item, pair, at the end". The comma inside `(pair,)` is what makes it a one-item tuple.
#
# **Predict first:** after the first merge of the default corpus, what does the first record look like? Which pair will be the most frequent next?

# %%
rules_by_hand = ()
new_id = 256 + len(rules_by_hand)                   # rank 0 creates ID 256
after_one = [core.replace_pair(ids, selected, new_id) for ids in sequences]
rules_by_hand = rules_by_hand + (selected,)
vocab_one = core.vocabulary(rules_by_hand)
counts_after = core.corpus_counts(after_one, weights)

print(f"selected {selected}  ->  new ID {new_id} with payload {vocab_one[new_id]}")
for index, (before_ids, after_ids) in enumerate(zip(sequences, after_one)):
    print(f"record {index} (weight {weights[index]}): {before_ids}  ->  {after_ids}")
print("rules so far:", rules_by_hand)
print("counts after:", counts_after)
before_total = sum(len(ids) * w for ids, w in zip(sequences, weights))
after_total = sum(len(ids) * w for ids, w in zip(after_one, weights))
print(f"weighted number of IDs: {before_total} before, {after_total} after")

limit = max(list(counts.values()) + list(counts_after.values()) + [1])
rows = max(len(counts), len(counts_after), 2)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 1.0 + 0.42 * max(rows, 4)))
pair_bars(axes[0], counts, vocab_one, selected, "weighted counts before the merge", limit)
pair_bars(axes[1], counts_after, vocab_one, selected, f"weighted counts after merging into ID {new_id}", limit)
fig.legend(handles=[Patch(color=ORANGE, label="the selected pair"), Patch(color=BLUE, label="other pairs")],
           loc="lower center", ncol=2, frameon=False, fontsize=8)
plt.tight_layout(rect=(0, 0.1, 1, 1))
plt.show()

# %% [markdown]
# **What to notice.** The orange bar is gone after the merge, and pairs containing the new ID have appeared. The old counts are now useless: that is why the loop **recounts** at the start of every turn. The chart on the right is exactly what the next turn of the loop will look at.

# %% [markdown]
# ## Step 6 (lesson T4.4): run the lesson's trainer with an observer
#
# `core.train_records(records, max_merges, observer)` runs the whole loop. The optional third argument is an **observer callback**: a function the trainer calls with a snapshot (a dictionary) at each stage. We pass `events.append`, the "append to this list" method of a list named `events`, so every snapshot is collected. Passing the method does not call it; the trainer calls it.
#
# Each snapshot has an `action` (`start`, `count`, `select`, `replace` or `stop`), the current `sequences`, the `rules` so far, the `pair` involved, and a `reason` on the final `stop`.
#
# **Say it aloud:** `events.append` (no parentheses) is "the append method of events, as a value". `events.append(x)` is "call it now with x".
#
# **Predict first:** each learned rule produces three snapshots (count, select, replace). With a start and an end, about how many snapshots for three rules?

# %%
events = []
rules = core.train_records(records, max_merges, events.append)

print("rules returned:", rules)
print("same rules without an observer:", core.train_records(records, max_merges) == rules)
print("snapshots collected:", len(events))
print()
print(f"{'#':>2}  {'action':<8}{'pair':<12}{'rules so far':>13}   {'sequences':<48}reason")
for index, event in enumerate(events):
    pair_text = "" if event["pair"] is None else str(tuple(event["pair"]))
    print(f"{index:>2}  {event['action']:<8}{pair_text:<12}{len(event['rules']):>13}   {str(event['sequences']):<48}{event['reason']}")

# %% [markdown]
# **What to notice.** The snapshots follow the loop: `start`, then `count`, `select`, `replace` once per learned rule, then a final `count` and a `stop` with its reason. The observer only watches: the rules are identical with and without it. The budget was larger than the number of rules learned, so the budget is an **upper bound**, not a promise.

# %% [markdown]
# ## Step 7 (lesson T4.5): the trace, merge by merge
#
# Now the lesson's walk-through table, rebuilt from the snapshots, and a picture with one row per turn of the loop. In each row, the left panel is the bar chart of weighted counts the trainer saw at that moment (chosen pair in orange); the right panel is every record's sequence **after** that turn, one box per ID, as wide as the bytes it stands for. The last row is the turn that stopped.
#
# **Say it aloud:** "at rank r, the pair with the largest weighted count becomes ID two hundred and fifty-six plus r, and every record is rewritten".
#
# **Predict first:** for the default corpus, write the three rules and the reason the fourth is not learned.

# %%
turns = []                                          # one entry per turn of the loop
for index, event in enumerate(events):
    if event["action"] == "select":
        seen = core.corpus_counts(event["sequences"], weights)
        done = events[index + 1]                    # the matching "replace" snapshot
        turns.append({"counts": seen, "pair": tuple(event["pair"]), "after": done["sequences"],
                      "rules": as_rules(done["rules"]), "reason": ""})
    elif event["action"] == "stop":
        turns.append({"counts": core.corpus_counts(event["sequences"], weights), "pair": None,
                      "after": event["sequences"], "rules": as_rules(event["rules"]), "reason": event["reason"]})

print("start:", "   ".join(f"{ids} x{w}" for ids, w in zip(sequences, weights)))
for rank, turn in enumerate(turns):
    vocab_now = core.vocabulary(turn["rules"])
    state = "   ".join(f"{ids} x{w}" for ids, w in zip(turn["after"], weights))
    if turn["pair"] is not None:
        new_id = 256 + rank
        print(f"rank {rank}: choose {turn['pair']} (weighted count {turn['counts'][turn['pair']]})"
              f"  ->  ID {new_id} = {vocab_now[new_id]}")
        print(f"        sequences now: {state}")
    else:
        best = by_selection_order(turn["counts"])[:1]
        why = f"; best remaining pair {best[0]} has weighted count {turn['counts'][best[0]]}" if best else ""
        print(f"stop  : {turn['reason']}{why}")
        print(f"        sequences stay: {state}")

final_vocab = core.vocabulary(rules)
limit = max([max(turn["counts"].values(), default=1) for turn in turns])
fig, axes = plt.subplots(len(turns), 2, figsize=(12, 0.5 + 1.75 * len(turns)), squeeze=False,
                         gridspec_kw={"width_ratios": [1.15, 1]})
for rank, turn in enumerate(turns):
    if turn["pair"] is not None:
        left_title = f"turn {rank}: counts seen; chosen pair in orange"
        right_title = f"after turn {rank}: ID {256 + rank} = '{piece(256 + rank, final_vocab)}'"
    else:
        left_title = f"turn {rank}: counts seen; stop ({turn['reason']})"
        right_title = "final sequences"
    if turn["counts"]:
        pair_bars(axes[rank][0], turn["counts"], final_vocab, turn["pair"], left_title, limit, top=5)
    else:
        axes[rank][0].axis("off")
        axes[rank][0].set_title(left_title, fontsize=9, loc="left", color=INK)
    draw_records(axes[rank][1], turn["after"], weights, final_vocab, right_title)
fig.legend(handles=[Patch(color=ORANGE, label="the pair chosen on that turn"), Patch(color=BLUE, label="other pairs")],
           loc="lower center", ncol=2, frameon=False, fontsize=8)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.show()

# %% [markdown]
# **What to notice.** Read the picture row by row. The chosen (orange) pair of one row becomes a single wider box in that row's right panel, and the next row's bar chart is counted from those boxes, so it contains the new ID. The boxes get wider and fewer while the bytes underneath never change. On the last row a pair still exists, but its weighted count is below two, so the "no repeated pair" rule stops training: a trainer that merged single occurrences would have gone one step further, and ours, by stated policy, does not. (Each bar chart shows at most the five highest-ranked pairs.)

# %% [markdown]
# ## Step 8 (lesson T4.3): rebuild every payload from the rules alone
#
# The rules are pairs of IDs, with no payloads stored. `core.vocabulary(rules)` rebuilds the payloads in rank order: the new ID's payload is the left ID's payload followed by the right ID's payload. Because a rule may only mention IDs that already exist, nothing ever has to be guessed. We print each rule's lookup, then hand `vocabulary` some broken rule lists.
#
# **Say it aloud:** `vocab[256 + rank] = vocab[left] + vocab[right]` is "the payload of the new ID is the left payload followed by the right payload".
#
# **Predict first:** what is the payload of the ID created by the rule `(256, 256)` when ID 256 is `b'ab'`?

# %%
vocab = core.vocabulary(rules)
print("entries:", len(vocab), "=", len(core.byte_vocabulary()), "base +", len(rules), "learned")
for rank, (left, right) in enumerate(rules):
    print(f"rank {rank}: ({left}, {right})  ->  ID {256 + rank} = vocab[{left}] + vocab[{right}] "
          f"= {vocab[left]} + {vocab[right]} = {vocab[256 + rank]}")

broken = {                                          # <- edit me
    "uses an ID that does not exist yet": ((97, 300),),
    "uses its own ID": ((256, 97),),
    "repeats a pair": ((97, 98), (97, 98)),
    "is a list, not a tuple": [(97, 98)],
}
print()
for name, attempt in broken.items():
    try:
        core.vocabulary(attempt)
        print(f"{name}: accepted")
    except (TypeError, ValueError) as error:
        print(f"a rule list that {name}: {type(error).__name__}: {error}")

# %% [markdown]
# **What to notice.** Each learned payload is built from two payloads that were already in the table, so longer payloads are assembled from shorter ones in order. Nothing joins the *digits* of two IDs; the IDs are looked up. A rule that points forward (or at itself) is refused, which is what keeps the structure free of cycles. A repeated pair is refused because "which rank does this pair have?" must have one answer.

# %% [markdown]
# ## Step 9 (lesson T4.2): the three ways training stops
#
# The trainer stops when the budget is used up, when there is no adjacent pair, or when the best weighted count is below two. We run one small case of each and read the reason from the last snapshot. Then we train the Step 1 corpus with every budget from zero upward and count the rules.
#
# **Say it aloud:** "max merges is an upper bound on the number of rules, not a requested vocabulary size".
#
# **Predict first:** how many rules does `core.train("abcd", 5)` learn?

# %%
cases = [                                           # <- edit me
    ([("abababab", 1)], 1),
    ([("a", 1), ("b", 1)], 3),
    ([("abcd", 1)], 5),
    ([("ab", 2)], 1),
]
for case_records, budget in cases:
    seen = []
    learned = core.train_records(case_records, budget, seen.append)
    print(f"{str(case_records):<28} budget {budget}: {len(learned)} rule(s) {learned}, stop reason: {seen[-1]['reason']}")

print()
print("rules learned from the Step 1 corpus for each budget:")
for budget in range(0, max(len(rules) + 3, 4)):
    print(f"  max_merges = {budget}: {len(core.train_records(records, budget))} rules")

# %% [markdown]
# **What to notice.** The first case could have learned more but ran out of budget. The second has no pair because of the record boundary (Step 3). The third has pairs, each seen once: nothing repeats, so nothing is learned. The fourth is the lesson's exercise: one stored record with weight two has a pair whose **weighted** count reaches two, so it is learned. In the budget list the number of rules rises with the budget and then stays flat: after that point a larger budget changes nothing.

# %% [markdown]
# ## Step 10 (lesson T4.5): ties and record order
#
# In `babab` the pair `ba` is seen first, but `ab` and `ba` occur equally often. The tie rule picks by the pair's numbers, not by which was seen first. For the same reason, listing the records in the opposite order cannot change the result.
#
# **Say it aloud:** "deterministic does not mean corpus-independent: it means the same inputs and conventions give the same rules".
#
# **Predict first:** which pair does `core.train("babab", 1)` learn?

# %%
tie_text = "babab"                                  # <- edit me
tie_ids = core.text_bytes(tie_text)
tie_counts = core.pair_counts(tie_ids)
print("counts in scan order:", tie_counts)
print("first pair seen     :", next(iter(tie_counts)))
print("pair learned        :", core.train(tie_text, 1))

reversed_records = list(reversed(records))
print()
print("counts, original record order:", core.corpus_counts(*core.prepare_records(records)))
print("counts, reversed record order:", core.corpus_counts(*core.prepare_records(reversed_records)))
print("same rules either way:", core.train_records(reversed_records, max_merges) == rules)

# %% [markdown]
# **What to notice.** A dictionary remembers the order in which keys were inserted, so the two count dictionaries list their pairs in different orders, yet they hold the same numbers, and the selection rule never looks at that order. A "first seen wins" tie rule (the one Chapter 14 uses) would have made the result depend on it.

# %% [markdown]
# ## Step 11 (lesson T4.6): the invariant, checked on every snapshot
#
# The lesson's invariant: *after every training step, each record's current IDs rebuild its original UTF-8 bytes under the vocabulary built so far.* We test that on every snapshot collected in Step 6, by joining payloads with `core.decode_bytes` and comparing with the original bytes.
#
# **Say it aloud:** "induction: true at the start, and one valid update keeps it true, so it is true after any number of updates".
#
# **Predict first:** can a merge ever change the bytes a record stands for?

# %%
originals = [bytes(core.text_bytes(text)) for text, _ in records]
holds = []
for event in events:
    rules_then = as_rules(event["rules"])
    holds.append(all(core.decode_bytes(ids, rules_then) == original
                     for ids, original in zip(event["sequences"], originals)))
print("snapshots checked:", len(holds), "  invariant held on:", sum(holds))
print("final sequences decode to the original texts:",
      [core.decode(ids, rules) for ids in events[-1]["sequences"]] == [text for text, _ in records])

# %% [markdown]
# **What to notice.** The invariant held on every snapshot. Merging changes how many IDs describe the bytes and never the bytes: Part 2 gave the starting case, Part 3's replacement keeps it true for one step, and the vocabulary's "join the two payloads" rule is what makes the new ID stand for the right bytes.

# %% [markdown]
# ## Step 12 (lesson T4.2, T4.6): how the sequence length falls as merges are added
#
# A longer text now, so the curve has room. We train once with an observer and read the length of the sequence after every merge from the `replace` snapshots (the snapshot before the first merge gives the starting length). Two plots:
#
# - the number of IDs after each merge;
# - for each merge, the **count** of the chosen pair beside the number of IDs the merge actually **saved**.
#
# **Say it aloud:** "bytes per token is the number of bytes divided by the number of IDs".
#
# **Predict first:** will the length fall by the same amount at every merge, or by less and less? Can a merge save fewer IDs than the count of its pair?

# %%
long_text = ("the cat sat on the mat. the cat ate the rat. the rat sat on the cat. "
             "hmmmmmmmm, said the cat on the mat.")                  # <- edit me
budget = 60                                         # <- edit me

seen = []
long_rules = core.train(long_text, budget, seen.append)
n_bytes = len(core.text_bytes(long_text))
lengths = [len(seen[0]["sequences"][0])]            # before any merge
chosen_counts, saved = [], []
for index, event in enumerate(seen):
    if event["action"] == "select":
        chosen_counts.append(core.pair_counts(event["sequences"][0])[tuple(event["pair"])])
    if event["action"] == "replace":
        lengths.append(len(event["sequences"][0]))
        saved.append(lengths[-2] - lengths[-1])

long_vocab = core.vocabulary(long_rules)
print("bytes in the text:", n_bytes, "  budget:", budget, "  rules learned:", len(long_rules))
print("stop reason:", seen[-1]["reason"])
print()
print(f"{'merges':>6}{'new ID':>8}  {'payload':<14}{'pair count':>11}{'IDs saved':>10}{'IDs left':>9}{'bytes/token':>12}{'vocabulary':>11}")
print(f"{0:>6}{'':>8}  {'':<14}{'':>11}{'':>10}{lengths[0]:>9}{n_bytes / lengths[0]:>12.2f}{256:>11}")
for k in range(1, len(lengths)):
    print(f"{k:>6}{255 + k:>8}  {ascii(piece(255 + k, long_vocab)):<14}{chosen_counts[k - 1]:>11}{saved[k - 1]:>10}"
          f"{lengths[k]:>9}{n_bytes / lengths[k]:>12.2f}{256 + k:>11}")
print("the chosen pair's count never rises from one merge to the next:",
      all(a >= b for a, b in zip(chosen_counts, chosen_counts[1:])))
different = [k + 1 for k, (c, s) in enumerate(zip(chosen_counts, saved)) if c != s]
print()
print("merges whose saving differs from the pair's count:", different)
print("after the last merge the text round-trips:", core.decode(seen[-1]["sequences"][0], long_rules) == long_text)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
ax = axes[0]
ax.plot(range(len(lengths)), lengths, "o-", color=BLUE, lw=2, ms=4)
ax.annotate(f"{lengths[0]} IDs (one per byte)", (0, lengths[0]), textcoords="offset points", xytext=(8, 0),
            va="center", fontsize=8, color=INK)
ax.annotate(f"{lengths[-1]} IDs", (len(lengths) - 1, lengths[-1]), textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=8, color=INK)
ax.set_ylim(0, lengths[0] * 1.08)
ax.set_xlabel("number of merges learned", color=MUTED)
ax.set_ylabel("IDs needed for the training text", color=MUTED)
ax.set_title("sequence length after each merge", fontsize=10, loc="left", color=INK)
ax = axes[1]
merges = range(1, len(saved) + 1)
ax.plot(merges, chosen_counts, "o-", color=BLUE, lw=2, ms=4, label="count of the chosen pair (windows)")
ax.plot(merges, saved, "s-", color=ORANGE, lw=2, ms=4, label="IDs saved by the merge (replacements)")
ax.set_ylim(0, max(chosen_counts + [1]) * 1.15)
ax.set_xlabel("merge number", color=MUTED)
ax.set_ylabel("how many", color=MUTED)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("each merge: what was counted and what was saved", fontsize=10, loc="left", color=INK)
for ax in axes:
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.get_major_locator().set_params(integer=True)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The curve falls steeply at first and then flattens: early merges remove the most frequent pairs, later ones only pairs seen a few times. In this run the count of the chosen pair (blue line, right-hand plot) never rises from one merge to the next; the printout checks that. Training ended before the budget, for the reason printed. Every merge adds one entry to the vocabulary, so the table's last two columns move in opposite directions: fewer IDs per text, more IDs to choose from. In the right-hand plot the two lines coincide except at the merges listed in the printout: there the pair overlapped itself (a run of the same letter), so fewer replacements were made than windows were counted. That is Part 3's "counted is not replaced", and it is why choosing by count is a heuristic. Finally, this length is measured on the **training** text; how well the rules shorten text they never saw is Part 5's question.

# %% [markdown]
# ## Step 13: the lesson's checkpoint, run now
#
# `examples.part4()` is the function behind `examples.py --unit part4`. It prints the lines of the lesson's "Observed output" block.
#
# **Predict first:** say each line before running: the weighted counts, the three rules, their payloads, the boundary case, the tie on `babab`, and whether reversing the records matters.

# %%
examples.part4()

# %% [markdown]
# **What to notice.** With the default corpus these are the outputs of Step 2 (weighted counts), Steps 6 and 8 (rules and payloads), Step 3 or 9 (no pair across a boundary) and Step 10 (tie and record order).

# %% [markdown]
# ## Try it
#
# Predict on paper, then run the answer cell.

# %% [markdown]
# **Try it 1 (lesson exercise 1).** Train `[("xyxy!", 1), ("xyxy?", 2)]` with a budget of four. Predict every rule and the stop reason.

# %%
try_records = [("xyxy!", 1), ("xyxy?", 2)]
trace = []
try_rules = core.train_records(try_records, 4, trace.append)
try_vocab = core.vocabulary(try_rules)
print("first counts:", core.corpus_counts(*core.prepare_records(try_records)))
for rank, pair in enumerate(try_rules):
    print(f"rank {rank}: {pair} -> ID {256 + rank} = {try_vocab[256 + rank]}")
print("stop reason:", trace[-1]["reason"])
print("final sequences:", trace[-1]["sequences"])

# %% [markdown]
# **Worked answer.** Same shape as the lesson's example with the weights swapped, so the heavier record is now the one ending in `?`. The first two rules join `xy` and then the doubled `xy`. The third joins that with the ending of the **heavier** record, because only that pair reaches a weighted count of two. The remaining pair belongs to the weight-one record, so training stops with "no repeated pair" before the budget is used.

# %% [markdown]
# **Try it 2 (lesson exercises 2 and 3).** Does the single stored record `("ab", 2)` meet the repeated-pair threshold? And why does `[("a", 3), ("b", 3)]` still have no pair?

# %%
for case in ([("ab", 2)], [("ab", 1)], [("a", 3), ("b", 3)]):
    prepared = core.prepare_records(case)
    print(f"{str(case):<24} stored sequences {prepared[0]}  weighted counts {core.corpus_counts(*prepared)}"
          f"  rules {core.train_records(case, 4)}")

# %% [markdown]
# **Worked answer.** The threshold is on the **weighted** count. One stored record with weight two counts its pair twice, so the pair is learned; with weight one it is not. Weights multiply counts that exist; they cannot create a window. Two one-letter records have no window inside either record, and three times zero is still zero.

# %% [markdown]
# **Try it 3 (the lesson's 🔬 Do block: ablate one convention).** Change only the weight of the second record of the lesson's corpus from 1 to 2. Predict how the rules change.

# %%
baseline = [("abab!", 2), ("abab?", 1)]
ablated = [("abab!", 2), ("abab?", 2)]              # <- edit me: one weight changed
for name, case in (("baseline", baseline), ("ablated", ablated)):
    case_rules = core.train_records(case, 8)
    case_vocab = core.vocabulary(case_rules)
    print(f"{name:<9}{case}: {len(case_rules)} rules {case_rules}")
    print(f"{'':<9}learned payloads: {[case_vocab[256 + rank] for rank in range(len(case_rules))]}")

# %% [markdown]
# **Worked answer.** The first two rules are the same, since both records share `abab`. In the baseline only the heavier record's ending repeats. With equal weights both endings have the same weighted count: the tie rule decides which is merged first, and then the other is merged too, so one more rule is learned. One number in the corpus changed the vocabulary.

# %% [markdown]
# **Try it 4.** For the text `aaaaaaaa` (eight letters), predict the rules, the sequence after each merge, and for each merge the count of the chosen pair beside the IDs saved.

# %%
run_text = "a" * 8                                  # <- edit me
trace = []
run_rules = core.train(run_text, 6, trace.append)
print("start:", trace[0]["sequences"][0])
previous = len(trace[0]["sequences"][0])
for index, event in enumerate(trace):
    if event["action"] == "select":
        count = core.pair_counts(event["sequences"][0])[tuple(event["pair"])]
        after = trace[index + 1]["sequences"][0]
        print(f"choose {tuple(event['pair'])}: counted {count}, saved {previous - len(after)}  ->  {after}")
        previous = len(after)
print("stop reason:", trace[-1]["reason"])
print("payloads:", [core.vocabulary(run_rules)[256 + rank] for rank in range(len(run_rules))])

# %% [markdown]
# **Worked answer.** Each merge pairs up neighbours, so the sequence halves and each payload is twice as long as the one before. In a run, the windows overlap, so the count of the chosen pair is larger than the number of IDs saved whenever more than one window exists. Training stops when the last pair is seen only once.
#
# Next in the course: [Part 5: Encode new text with frozen ranks](../tutorial/00_tokenizer_build_5_frozen_rank_encoding.md).
