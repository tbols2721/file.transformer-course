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
# # Notebook 0b-3: Counting pairs and replacing them, watched line by line
#
# Companion to [Build a tokenizer in Python, part 3: Count pairs, then replace without overlap](../tutorial/00_tokenizer_build_3_pairs_and_replacement.md).
# The two functions of this part, `pair_counts` and `replace_pair`, live in `code/tokenizer_build/core.py`. This notebook imports that file (nothing is copied) and runs those two functions on sequences you type.
#
# The lesson's distinction is between **observing** and **acting**. Counting lays windows over the sequence, and windows may overlap. Replacing cuts the sequence into pieces, and a piece is used once. This notebook draws the windows, plots the counts as a bar chart, redraws the chart after a merge, and shows the running state of both loops (`position`, `counts`, `output`) by watching the lesson's own code execute.
#
# **What you can tinker with**
# - the text whose adjacent windows are drawn (Step 1) and counted one position at a time (Step 2)
# - the text and the chosen pair of the bar charts before and after a merge (Steps 3 and 6)
# - the sequence, pair and new ID of the replacement, with its state table (Steps 4 and 5)
# - the longest run length in the "counted versus replaced" plot (Step 7)
# - the size of the exhaustive check against Python's own `str.replace` (Step 8)
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk and nothing is downloaded.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt (write the prediction down before running). After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's code, and a way to watch it run
#
# We import `core` and `examples` from `code/tokenizer_build`. Then we define four helpers:
#
# - `watch(function, *args, at=..., names=...)` runs one of the lesson's functions and, each time Python is about to execute a source line that begins with the word `at` (for example `while`), records a copy of the named local variables. It uses `sys.settrace`, Python's standard hook that calls a function of yours before each line runs. This is how the notebook shows the loop's state **without rewriting the loop**: the code that runs is the lesson's.
# - `piece(token_id, vocab)` gives a short readable form of an ID's payload for labels.
# - `draw_windows` draws a sequence as boxes with one bracket per adjacent window.
# - `pair_bars` draws pair counts as a horizontal bar chart.
#
# **Say it aloud:** `sys.settrace(tracer)` is "from now on, call tracer before every line Python executes"; `sys.settrace(previous)` puts things back.
#
# **Predict first:** `core.pair_counts([97, 98])` returns a dictionary. What is its one key, and what is the value?

# %%
import sys
sys.path.insert(0, "../code/tokenizer_build")     # the lesson's code lives here

import copy
import inspect
import itertools

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

import core                                         # the lesson's tokenizer (imported, not copied)
import examples                                     # the lesson's checkpoints
# %matplotlib inline

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE = "#257de0", "#f47230"
TINTS = ["#cce3fd", "#efefef"]


def watch(function, *args, at, names):
    """Run function(*args). Before each source line starting with `at`, copy the locals in `names`."""
    lines, first = inspect.getsourcelines(function)
    targets = {first + k for k, line in enumerate(lines) if line.strip().startswith(at)}
    snapshots = []

    def tracer(frame, event, arg):
        if frame.f_code is not function.__code__:
            return None                             # not the function we are watching
        if event == "line" and frame.f_lineno in targets:
            snapshots.append({name: copy.deepcopy(frame.f_locals[name]) for name in names if name in frame.f_locals})
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = function(*args)
    finally:
        sys.settrace(previous)
    return result, snapshots


def piece(token_id, vocab):
    """A short printable form of an ID's payload, for example ab or \\xc3."""
    return str(vocab[token_id])[2:-1].replace("$", r"\$")


def pair_name(pair, vocab):
    return f"({pair[0]}, {pair[1]})   '{piece(pair[0], vocab)}' + '{piece(pair[1], vocab)}'"


def draw_windows(ids, vocab, title=None):
    """The sequence as boxes; under it, one bracket for each adjacent window."""
    n = len(ids)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.85 * n + 2.2), 2.0 + 0.38 * max(n - 1, 0)))
    for position, token_id in enumerate(ids):
        ax.add_patch(Rectangle((position, 0), 1, 1, facecolor=TINTS[0], edgecolor=INK, lw=1.2))
        ax.text(position + 0.5, 0.62, str(token_id), ha="center", va="center", fontsize=10, color=INK)
        ax.text(position + 0.5, 0.25, f"'{piece(token_id, vocab)}'", ha="center", va="center", fontsize=8, color=MUTED)
        ax.text(position + 0.5, 1.2, str(position), ha="center", va="center", fontsize=8, color=MUTED)
    ax.text(-0.2, 1.2, "position", ha="right", va="center", fontsize=8, color=MUTED)
    ax.text(-0.2, 0.5, "ID\npayload", ha="right", va="center", fontsize=8, color=MUTED)
    for start in range(n - 1):
        y = -0.35 - 0.45 * start
        ax.plot([start + 0.12, start + 0.12, start + 1.88, start + 1.88], [y + 0.14, y, y, y + 0.14], color=BLUE, lw=2)
        ax.text(start + 2.0, y + 0.02, f"window {start}: ({ids[start]}, {ids[start + 1]})", ha="left", va="center",
                fontsize=8, color=INK)
    ax.set_xlim(-1.6, max(n, 1) + 2.6)
    ax.set_ylim(-0.1 - 0.45 * max(n - 1, 0), 1.5)
    ax.axis("off")
    ax.set_title(title or f"{n} IDs, {max(n - 1, 0)} adjacent windows", fontsize=10, loc="left", color=INK)
    plt.show()


def pair_bars(ax, counts, vocab, chosen=None, title="", limit=None):
    """Pair counts as horizontal bars, largest first; ties in the order of the pair numbers."""
    order = sorted(counts, key=lambda pair: (-counts[pair], pair))
    values = [counts[pair] for pair in order]
    colours = [ORANGE if pair == chosen else BLUE for pair in order]
    bars = ax.barh(range(len(order)), values, color=colours, height=0.62)
    ax.bar_label(bars, padding=3, fontsize=8, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pair_name(pair, vocab) for pair in order], fontsize=8, color=INK)
    ax.set_ylim(max(len(order), 3) - 0.5, -0.5)     # largest on top; at least three slots so bars keep one thickness
    ax.set_xlim(0, (limit or max(values, default=1)) * 1.15)
    ax.set_xlabel("occurrences (window start positions)", fontsize=8, color=MUTED)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10, loc="left", color=INK)


BASE = core.vocabulary(())                          # the 256 base entries, for labels
print("core.pair_counts([97, 98]) =", core.pair_counts([97, 98]))

# %% [markdown]
# **What to notice.** The key is a **tuple** of two IDs, `(97, 98)`, and the value is how many times that pair of neighbours occurs. A tuple can be a dictionary key because it cannot change after it is made.

# %% [markdown]
# ## Step 1 (lesson T3.1): make the adjacent windows visible
#
# An **adjacent pair** is two consecutive IDs of the current sequence. A **window** is one place where a pair starts. We turn a text into IDs with `core.text_bytes`, list every window by its start position, and draw them.
#
# **Say it aloud:** `ids[position], ids[position + 1]` is "the ID at position, and the ID right after it". The number of windows is "the greater of n minus one and zero".
#
# **Predict first:** the default text is `aaaa`. How many windows? Do any two windows share an item?

# %%
text = "aaaa"                                       # <- edit me: try "aaaaa", "abab", "a", ""

ids = core.text_bytes(text)
n = len(ids)
print("text:", repr(text), " ->  IDs:", ids, " (n =", n, ")")
print("number of windows = max(n - 1, 0) =", max(n - 1, 0))
for position in range(n - 1):
    print(f"  window {position}: positions {position} and {position + 1}  ->  pair ({ids[position]}, {ids[position + 1]})")
draw_windows(ids, BASE)

# %% [markdown]
# **What to notice.** There is one window fewer than there are IDs, because the last ID has no right-hand neighbour. Neighbouring windows **overlap**: each bracket shares one box with the next bracket. That is fine for counting. An empty text or a one-letter text has no window at all, and the `max` keeps the formula from giving a negative number.

# %% [markdown]
# ## Step 2 (lesson T3.2): watch `pair_counts` fill its dictionary
#
# `core.pair_counts(ids)` visits each window from left to right and adds one to that pair's entry. The line that does it is `counts[pair] = counts.get(pair, 0) + 1`. We use `watch` to record the dictionary each time Python comes back to the `for` line, that is, before the first window and after each later one.
#
# **Say it aloud:** `counts.get(pair, 0)` is "the count stored for pair, or zero if there is none yet".
#
# **Predict first:** for `aaaa`, write the dictionary after each of the three windows.

# %%
print("the lesson's function, read from code/tokenizer_build/core.py:\n")
print(inspect.getsource(core.pair_counts))

counts, states = watch(core.pair_counts, ids, at="for", names=("counts",))
for visit, state in enumerate(states):
    when = "before any window" if visit == 0 else f"after window {visit - 1}"
    print(f"{when:<18}: counts = {state['counts']}")
print()
print("returned:", counts)
print("sum of all counts:", sum(counts.values()), " number of windows:", max(len(ids) - 1, 0))
print("input list unchanged:", ids == core.text_bytes(text))

# %% [markdown]
# **What to notice.** The dictionary starts empty and one entry grows by one per window; a pair seen for the first time starts from the default zero. The counts always add up to the number of windows, because every window adds exactly one. The input list is only read, never changed: counting is an **observation**.

# %% [markdown]
# ## Step 3 (lesson T3.1, T3.2): the counts as a bar chart
#
# A text with more than one kind of pair. Each bar is one pair; its length is the number of windows holding that pair. The label gives the two IDs and, in quotes, the payload of each.
#
# **Say it aloud:** "a frequency here is a raw count of window start positions, not a probability".
#
# **Predict first:** in `abababa`, which is more frequent: `a` then `b`, or `b` then `a`? By how much?

# %%
chart_text = "abababa"                              # <- edit me: try "banana bandana" or "éé"

chart_ids = core.text_bytes(chart_text)
chart_counts = core.pair_counts(chart_ids)
print("IDs:", chart_ids)
print("counts:", chart_counts)
print("windows:", len(chart_ids) - 1, " sum of counts:", sum(chart_counts.values()))

fig, ax = plt.subplots(figsize=(6.8, 0.8 + 0.42 * max(len(chart_counts), 3)))
pair_bars(ax, chart_counts, BASE, title=f"adjacent pairs in {ascii(chart_text)}")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** In the default text the two pairs tie: the windows simply alternate between them. The pair is **ordered**: `(97, 98)` and `(98, 97)` are different keys with their own bars. The bars are sorted with the largest count first; when two counts tie, the pair with the smaller numbers comes first (that ordering becomes the training rule in Part 4).

# %% [markdown]
# ## Step 4 (lesson T3.3): replace a chosen pair
#
# Now the **action**. Someone has chosen a pair and a new ID for it. `core.replace_pair(ids, pair, new_id)` scans the old sequence from the left: where the pair starts at the current unread position it writes the new ID and moves on by two; otherwise it copies one ID and moves on by one.
#
# To judge an answer we count bytes. If the new ID's payload is the two payloads joined (that is what `core.vocabulary` builds for the rule), a correct rewrite must stand for exactly as many bytes as the original. We check the real result and the two tempting wrong answers the lesson names.
#
# **Say it aloud:** "replace the pair ninety-seven, ninety-seven by two hundred and fifty-six, without overlap".
#
# **Predict first:** `aaaa` has three `aa` windows. How many 256s will the result have? And for `aaaaa`?

# %%
pair = (97, 97)                                     # <- edit me
new_id = 256                                        # <- edit me (256 is the first free ID)
rule = (pair,)                                      # one rule: ID 256 = the two payloads joined

for sample in ("aaaa", "aaaaa"):                    # <- edit me
    before = core.text_bytes(sample)
    after = core.replace_pair(before, pair, new_id)
    print(f"{sample!r}: {before}")
    print(f"   windows holding the pair: {core.pair_counts(before).get(pair, 0)}")
    print(f"   after replace_pair      : {after}   ({after.count(new_id)} replacements)")
    print(f"   bytes it stands for     : {core.decode_bytes(after, rule)}  same bytes as before: "
          f"{core.decode_bytes(after, rule) == bytes(before)}")
    print(f"   input list unchanged    : {before == core.text_bytes(sample)}")

original = core.text_bytes("aaaa")
print()
for wrong in ([256, 256, 256], [256, 97, 97], [256]):
    stands_for = core.decode_bytes(wrong, rule)
    verdict = "same bytes, but a match was left unreplaced" if stands_for == bytes(original) else "wrong bytes"
    print(f"tempting answer {wrong} stands for {stands_for} ({len(stands_for)} bytes; the original has {len(original)}): {verdict}")

# %% [markdown]
# **What to notice.** The number of replacements is smaller than the number of windows: overlapping windows cannot all be used, because that would use the middle items twice. One new ID per window would stand for more bytes than the text has. Stopping after the first match keeps the bytes right but leaves a second, non-overlapping match unreplaced, which is not what one full pass does. With an odd number of items, the last one has no partner and is copied unchanged. The function returns a **new** list; the input is untouched.

# %% [markdown]
# ## Step 5 (lesson T3.4): the running state of the `while` loop
#
# The lesson follows two changing values, `position` (the first unread input item) and `output` (what has been written so far). We watch the lesson's own `replace_pair` and record both each time Python reaches the `while` line: once before each pass of the loop and once at the final test that ends it.
#
# The lesson's **invariant** is the sentence that stays true every time we reach the top of the loop: *the output represents exactly the consumed prefix `ids[:position]`*. The last column checks it, by turning the output back into bytes and comparing with the bytes of that prefix.
#
# **Say it aloud:** `ids[:position]` is "the items of ids before position": the part already consumed.
#
# **Predict first:** for `aaaaa`, list the values `position` takes.

# %%
state_ids = core.text_bytes("aaaaa")                # <- edit me
state_pair, state_new = (97, 97), 256               # <- edit me
state_rule = (state_pair,)

print("the lesson's function, read from code/tokenizer_build/core.py:\n")
print(inspect.getsource(core.replace_pair))

result, states = watch(core.replace_pair, state_ids, state_pair, state_new, at="while", names=("position", "output"))
print(f"{'top of loop':<12}{'position':>9}   {'unread input':<26}{'output so far':<22}output stands for ids[:position]?")
for visit, state in enumerate(states):
    position, output = state["position"], state["output"]
    holds = core.decode_bytes(output, state_rule) == core.decode_bytes(state_ids[:position], state_rule)
    print(f"{visit:<12}{position:>9}   {str(state_ids[position:]):<26}{str(output):<22}{holds}")
steps = [b["position"] - a["position"] for a, b in zip(states, states[1:])]
print()
print("how far position moved on each pass:", steps)
print("returned:", result, "  final position == len(ids):", states[-1]["position"] == len(state_ids))

# %% [markdown]
# **What to notice.** Read one row at a time: `position` says where reading resumes, the unread input shrinks from the left, and the output grows. `position` moves by two after a match and by one after a copy; it never moves by zero, so the loop must end. On the last row nothing is unread and the loop condition fails. The final column is true on every row: that is the invariant, and at the end it says the output stands for the **whole** input. The scan position is always measured in the *old* list; the output list is separate, so writing to it never moves what is still to be read.

# %% [markdown]
# ## Step 6 (lesson T3.1 to T3.3): the bar chart before and after one merge
#
# One merge changes the sequence, and so it changes the counts. We count the pairs of the Step 3 text, replace one chosen pair by ID 256, count again, and draw the two charts side by side on the same scale. The chosen pair is the orange bar.
#
# **Say it aloud:** "after a merge, a pair can involve the new ID": the word *current* in "two consecutive current IDs" matters.
#
# **Predict first:** after merging `(97, 98)` in `abababa`, which pairs exist? Is `(98, 97)` still there?

# %%
merge_text = chart_text                             # the Step 3 text; or type your own string here
chosen = (97, 98)                                   # <- edit me: the pair to merge

before_ids = core.text_bytes(merge_text)
after_ids = core.replace_pair(before_ids, chosen, 256)
vocab_after = core.vocabulary((chosen,))            # base entries plus ID 256 for the chosen pair
before_counts = core.pair_counts(before_ids)
after_counts = core.pair_counts(after_ids)

print("before:", before_ids, f" ({len(before_ids)} IDs)")
print("after :", after_ids, f" ({len(after_ids)} IDs)")
print("replacements made:", after_ids.count(256), "  IDs saved:", len(before_ids) - len(after_ids))
print("counts before:", before_counts)
print("counts after :", after_counts)
print("same bytes   :", core.decode_bytes(after_ids, (chosen,)) == bytes(before_ids))

rows = max(len(before_counts), len(after_counts), 3)
limit = max(list(before_counts.values()) + list(after_counts.values()) + [1])
fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.9 + 0.42 * rows))
pair_bars(axes[0], before_counts, vocab_after, chosen, f"before: {len(before_ids)} IDs", limit)
pair_bars(axes[1], after_counts, vocab_after, chosen, f"after merging into ID 256: {len(after_ids)} IDs", limit)
fig.legend(handles=[Patch(color=ORANGE, label="the pair being merged"), Patch(color=BLUE, label="other pairs")],
           loc="lower center", ncol=2, frameon=False, fontsize=8)
plt.tight_layout(rect=(0, 0.1, 1, 1))
plt.show()

# %% [markdown]
# **What to notice.** The orange bar is gone from the right-hand chart: every non-overlapping occurrence was replaced. Pairs that touched a replaced item are gone or changed too, and **new pairs appear that contain 256**. That is why training (Part 4) must count again after every merge instead of reusing old counts. The sequence got shorter by exactly the number of replacements, and it still stands for the same bytes.

# %% [markdown]
# ## Step 7 (lesson T3.1, T3.3 and the 🔬 Do block): counted is not replaced
#
# The lesson's experiment: for a run of one repeated ID, record the number of windows and the number of replacements **separately**. We do it for every run length up to a limit, with the lesson's two functions, and plot both.
#
# **Say it aloud:** "n minus one windows; n divided by two, rounded down, replacements".
#
# **Predict first:** for a run of seven, how many windows and how many replacements?

# %%
longest = 12                                        # <- edit me

lengths = list(range(longest + 1))
windows = [core.pair_counts([97] * n).get((97, 97), 0) for n in lengths]
replaced = [core.replace_pair([97] * n, (97, 97), 256).count(256) for n in lengths]

print(f"{'run length n':>12}{'windows':>9}{'replacements':>14}{'left over':>11}")
for n, w, r in zip(lengths, windows, replaced):
    print(f"{n:>12}{w:>9}{r:>14}{n - 2 * r:>11}")
print("windows == max(n - 1, 0) for every n:", windows == [max(n - 1, 0) for n in lengths])
print("replacements == n // 2 for every n  :", replaced == [n // 2 for n in lengths])

fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(lengths, windows, "o-", color=BLUE, lw=2, ms=5, label="windows counted by pair_counts (may overlap)")
ax.plot(lengths, replaced, "s-", color=ORANGE, lw=2, ms=5, label="replacements made by replace_pair (never overlap)")
ax.set_xlabel("length n of a run of the same ID", color=MUTED)
ax.set_ylabel("how many", color=MUTED)
ax.set_xticks(lengths)
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("one run of a repeated ID: observations versus actions", fontsize=10, loc="left", color=INK)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The two lines separate as the run grows: the count rises by one per extra item, the number of replacements by one per two extra items. "Left over" is one for every odd length: the final unmatched item that is copied. So a high count does not promise an equally high saving, which is why the lesson calls "pick the most frequent pair" a heuristic and not a theorem.

# %% [markdown]
# ## Step 8 (lesson T3.5): an independent check, and the aliasing trap
#
# The lesson's tests compare `replace_pair` with a completely separate mechanism: Python's own `str.replace`, which also replaces from the left without overlap. We repeat that idea here. Every sequence made of the two IDs 0 and 1, up to a chosen length, is rewritten both ways: by `replace_pair` with new ID 2, and by writing the IDs as the letters `a`, `b`, replacing the two-letter string by `c`, and reading the letters back as IDs.
#
# Then the aliasing trap from the lesson, shown with plain lists: `output = ids` does not make a second list.
#
# **Say it aloud:** `"aaaa".replace("aa", "c")` is "in the string a a a a, replace each a a by c, from the left, without overlap".
#
# **Predict first:** how many sequences of zeros and ones are there of length at most 3 (including the empty one)?

# %%
max_length = 10                                     # <- edit me

letters = "abc"                                     # ID 0 -> 'a', ID 1 -> 'b', ID 2 -> 'c'
checked = disagreements = 0
for length in range(max_length + 1):
    for sequence in itertools.product((0, 1), repeat=length):
        for target in ((0, 0), (0, 1), (1, 0), (1, 1)):
            ours = core.replace_pair(list(sequence), target, 2)
            as_text = "".join(letters[i] for i in sequence)
            theirs = [letters.index(ch) for ch in as_text.replace(letters[target[0]] + letters[target[1]], "c")]
            checked += 1
            disagreements += ours != theirs
print("sequences of length <= 3:", sum(2 ** k for k in range(4)))
print("comparisons made:", checked, "  disagreements with str.replace:", disagreements)

ids_a = [97, 97, 97]
alias = ids_a                                       # NOT a copy: a second name for the same list
alias.append(256)
print()
print("after `alias = ids_a` and `alias.append(256)`:  ids_a =", ids_a, "  same object:", alias is ids_a)
ids_b = [97, 97, 97]
fresh = []                                          # what the lesson does: a separate, empty list
fresh.append(256)
print("after `fresh = []` and `fresh.append(256)`    :  ids_b =", ids_b, "       same object:", fresh is ids_b)

# %% [markdown]
# **What to notice.** Two unrelated implementations agree on every case, which is much stronger evidence than "the output looks shorter". The alias lines show why the lesson's function starts with `output = []`: with `output = ids`, appending to the output would lengthen the very list being scanned.

# %% [markdown]
# ## Step 9: the lesson's checkpoint, run now
#
# `examples.part3()` is the function behind `examples.py --unit part3`. It prints the lines of the lesson's "Observed output" block.
#
# **Predict first:** say each line before running: the counts of `aaaa`, its replacement, the odd tail of `aaaaa`, the unchanged input, and the counts of an empty and a one-item sequence.

# %%
examples.part3()

# %% [markdown]
# **What to notice.** These are Steps 2 and 4 with the default inputs, plus the two boundary cases of Step 1 (no window, so an empty dictionary).

# %% [markdown]
# ## Try it
#
# Predict on paper, then run the answer cell.

# %% [markdown]
# **Try it 1 (lesson exercise 1).** Count both pair types in `abababa`. Rewrite it once for `ab`, then, starting again from the original, once for `ba`.

# %%
answer = core.text_bytes("abababa")
print("counts  :", core.pair_counts(answer))
print("merge ab:", core.replace_pair(answer, (97, 98), 256))
print("merge ba:", core.replace_pair(answer, (98, 97), 256))
draw_windows(answer, BASE)

# %% [markdown]
# **Worked answer.** The windows alternate between the two pairs, so both pairs have the same count. Merging `ab` pairs items from the left and leaves the final `a` alone; merging `ba` leaves the first `a` alone. Here no two windows of the *same* pair overlap, so every counted occurrence is replaced. The two results are different sequences for the same bytes.

# %% [markdown]
# **Try it 2 (lesson exercise 2).** For `aaaaaa`, predict the overlapping occurrence count and the number of replacements in one pass.

# %%
six = [97] * 6
print("occurrences :", core.pair_counts(six))
print("after a pass:", core.replace_pair(six, (97, 97), 256))
print("replacements:", core.replace_pair(six, (97, 97), 256).count(256))

# %% [markdown]
# **Worked answer.** Six items give five windows, all the same pair. A pass cuts the six items into disjoint twos, so it makes three replacements and nothing is left over (Step 7's table, row six).

# %% [markdown]
# **Try it 3 (lesson exercise 3).** Using the consumed-prefix invariant, explain why advancing by one after a match is wrong. Predict what such a loop would output for `aaaa`, and how many bytes that output would stand for.

# %%
four = [97] * 4
matches_if_advancing_by_one = core.pair_counts(four)[(97, 97)]        # a match at every window
hypothetical = [256] * matches_if_advancing_by_one + [97]             # then the last item is copied
print("advancing by one would write:", hypothetical)
print("it stands for", len(core.decode_bytes(hypothetical, ((97, 97),))), "bytes; the input has", len(four))
_, good = watch(core.replace_pair, four, (97, 97), 256, at="while", names=("position", "output"))
print("the real loop's positions   :", [state["position"] for state in good])

# %% [markdown]
# **Worked answer.** After a match the output holds one new ID that stands for **two** input items. If `position` moved by one, the output would stand for two items while the "consumed prefix" claimed only one: the invariant breaks immediately, and the second item is read again as the start of another match. Every window then matches, and the output stands for more bytes than the input has.

# %% [markdown]
# **Try it 4.** In `éé` each `é` is two bytes. Predict the pairs. One of them lies inside a character and one straddles two characters. What does a merge of the straddling pair produce, and is its payload valid text by itself?

# %%
accents = core.text_bytes("éé")
print("IDs   :", accents)
print("counts:", core.pair_counts(accents))
for target in ((195, 169), (169, 195)):
    merged = core.replace_pair(accents, target, 256)
    payload = core.vocabulary((target,))[256]
    try:
        alone = "valid text: " + ascii(payload.decode("utf-8"))
    except UnicodeDecodeError:
        alone = "not valid text by itself"
    print(f"merge {target}: {merged}   payload of 256 = {payload}  ({alone});  "
          f"whole sequence still decodes to {ascii(core.decode(merged, (target,)))}")

# %% [markdown]
# **Worked answer.** Pair counting treats IDs as opaque numbers; it does not know where characters begin. The pair inside the character merges into a token whose payload is a whole `é`. The straddling pair merges the *end* of one character with the *start* of the next: a legal token whose payload is not text by itself. Both rewrites still decode to the original text, because decoding joins all payloads first.
#
# Next: [Notebook 0b-4: training a vocabulary](nb00b_4_training_a_vocabulary.ipynb), the companion to Part 4.
