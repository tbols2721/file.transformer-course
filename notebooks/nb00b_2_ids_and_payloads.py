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
# # Notebook 0b-2: IDs and payloads, as a table you can change
#
# Companion to [Build a tokenizer in Python, part 2: Give bytes reversible identities](../tutorial/00_tokenizer_build_2_ids_and_payloads.md).
# The functions come from `code/tokenizer_build/core.py`: `byte_vocabulary`, `require_ids`, and (used here only to check our hand work) `vocabulary`, `decode` and `decode_bytes`, which the course builds in later parts. This notebook imports that file; nothing is copied.
#
# The lesson's one idea: an **ID** is a label, a **payload** is the bytes stored under that label, and the **vocabulary** is the table that connects them. This notebook prints that table for text you type, draws the whole 256-entry base table, and walks one round trip (text to IDs and back) one operation at a time.
#
# **What you can tinker with**
# - the text whose IDs and payloads are tabulated (Step 3) and round-tripped (Step 5)
# - the single ID you try to decode on its own (Step 6)
# - the objects handed to the validator `require_ids` (Step 8)
# - the learned rules and the ID sequence drawn in Step 9
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU (Step 4 encodes every Unicode scalar value once). Nothing is written to disk and nothing is downloaded.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt (write the prediction down before running). After it: **What to notice**.
#
# **About the pictures.** The plot font has no emoji and no Chinese characters; a box for such a character says "not in plot font". The IDs and bytes in the picture are still exact.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# We put `code/tokenizer_build` on Python's search path and import `core` and `examples`. Two helpers are defined for later: `show_table` prints one row per ID, and `draw_ids` draws a sequence of IDs as boxes above the bytes each ID stands for.
#
# **Say it aloud:** `vocab[token_id]` is "the value stored in the dictionary vocab under the key token_id"; here, "the payload of that ID".
#
# **Predict first:** how many entries will the base vocabulary have, and what is the largest key?

# %%
import sys
sys.path.insert(0, "../code/tokenizer_build")     # the lesson's code lives here

import unicodedata

import matplotlib.pyplot as plt
from matplotlib import font_manager, ft2font
from matplotlib.patches import Patch, Rectangle

import core                                         # the lesson's tokenizer (imported, not copied)
import examples                                     # the lesson's checkpoints
# %matplotlib inline

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
TINTS = ["#cce3fd", "#efefef"]                      # neighbouring boxes alternate between these
PLOT_FONT = ft2font.FT2Font(font_manager.findfont("DejaVu Sans")).get_charmap()


def box_label(ch):
    """Text the plot font can draw for one code point (it never changes the data)."""
    if ch == "$":
        return r"\$"
    if unicodedata.combining(ch):
        return "◌" + ch
    if ch == " ":
        return "space"
    if not ch.isprintable():
        escape = ch.encode("unicode_escape").decode("ascii")
        return escape if len(escape) <= 2 else "invisible"
    return ch if ord(ch) in PLOT_FONT else "not in\nplot font"


def decodes_alone(payload):
    """True when these bytes are, by themselves, valid UTF-8 text."""
    try:
        payload.decode("utf-8", errors="strict")
        return True
    except UnicodeDecodeError:
        return False


def show_table(ids, rules=()):
    """One row per ID: where it sits, its payload, and whether the payload is text on its own."""
    vocab = core.vocabulary(rules)
    print(f"{'position':>8}{'ID':>6}   {'payload':<16}{'hex':<14}{'bytes':>5}   valid UTF-8 text alone?")
    for position, token_id in enumerate(ids):
        payload = vocab[token_id]
        alone = "yes: " + ascii(payload.decode("utf-8")) if decodes_alone(payload) else "no"
        print(f"{position:>8}{token_id:>6}   {str(payload):<16}{payload.hex(' '):<14}{len(payload):>5}   {alone}")


def draw_ids(ids, rules=(), title=None):
    """Text elements, token IDs and payload bytes as three aligned rows of boxes."""
    vocab = core.vocabulary(rules)
    payloads = [vocab[token_id] for token_id in ids]
    data = b"".join(payloads)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.95 * len(data) + 2.6), 3.3))
    if decodes_alone(data):
        offset = 0
        for index, ch in enumerate(data.decode("utf-8")):
            n = len(core.text_bytes(ch))
            ax.add_patch(Rectangle((offset, 2.5), n, 0.9, facecolor="white", edgecolor=INK, lw=1.2))
            ax.text(offset + n / 2, 2.95, box_label(ch), ha="center", va="center", fontsize=9, color=INK)
            offset += n
    else:
        ax.text(len(data) / 2, 2.95, "(these bytes are not valid UTF-8 text)", ha="center", va="center",
                fontsize=9, color=MUTED)
    offset = 0
    for index, (token_id, payload) in enumerate(zip(ids, payloads)):
        tint = TINTS[index % 2]
        ax.add_patch(Rectangle((offset, 1.3), len(payload), 0.9, facecolor=tint, edgecolor=INK, lw=1.2))
        ax.text(offset + len(payload) / 2, 1.75, str(token_id), ha="center", va="center", fontsize=11, color=INK)
        for k, value in enumerate(payload):
            ax.add_patch(Rectangle((offset + k, 0.1), 1, 0.9, facecolor=tint, edgecolor=INK, lw=1.2))
            ax.text(offset + k + 0.5, 0.55, f"{value:02x}\n{value}", ha="center", va="center", fontsize=9,
                    color=INK, linespacing=1.3)
        offset += len(payload)
    for y, words in ((2.95, "text element"), (1.75, "token ID"), (0.55, "payload byte\n(hex, decimal)")):
        ax.text(-0.25, y, words, ha="right", va="center", fontsize=8, color=MUTED, linespacing=1.3)
    ax.set_xlim(-2.6, max(len(data), 1) + 0.2)
    ax.set_ylim(-0.1, 3.6)
    ax.axis("off")
    ax.set_title(title or f"{len(ids)} IDs standing for {len(data)} bytes", fontsize=10, loc="left", color=INK)
    plt.show()


vocab = core.byte_vocabulary()
print("entries in the base vocabulary:", len(vocab))
print("smallest key:", min(vocab), "  largest key:", max(vocab))

# %% [markdown]
# **What to notice.** The base vocabulary has one entry for every value a byte can take, and no more. The largest key is the largest byte value.

# %% [markdown]
# ## Step 1 (lesson T2.1): an ID is not its payload
#
# We look up three IDs and print, for each, the key (the ID, an `int`) and the value (the payload, a `bytes` object). They are different kinds of Python object.
#
# **Say it aloud:** "ID sixty-five names the payload b A". The `b` in front of the quotes says "this is a bytes object, not a string".
#
# **Predict first:** `vocab[65]` is `b'A'`. What will `vocab[195]` print as? (It is one byte, and that byte is not a printable ASCII character.)

# %%
for token_id in (65, 195, 10):                      # <- edit me: any IDs from 0 to 255
    payload = vocab[token_id]
    print(f"ID {token_id:>3} ({type(token_id).__name__})  ->  payload {str(payload):<8} ({type(payload).__name__}), "
          f"hex {payload.hex()}, as a list {list(payload)}")

print()
print("is the ID equal to its payload?  65 == b'A' :", 65 == vocab[65])
print("is the ID equal to the byte value inside its payload?", 65 == vocab[65][0])

# %% [markdown]
# **What to notice.** Python shows a byte as a letter when it is printable ASCII (`b'A'`), and as `\x` plus two hexadecimal digits otherwise (`b'\xc3'`). Both are one byte. The ID is an integer and the payload is a bytes object, so they are never equal as objects. For the base entries the ID happens to equal the single byte value inside the payload: that is a chosen convention, and it stops being true at ID 256 (Step 9).

# %% [markdown]
# ## Step 2 (lesson T2.2): `bytes([value])` is not `bytes(value)`
#
# The lesson's function is one line: `{value: bytes([value]) for value in range(256)}`. The square brackets matter. We run both spellings on a small number so the difference is visible, and look at what `range(256)` produces.
#
# **Say it aloud:** `bytes([5])` is "the bytes object made from the list holding five": one byte, value five. `bytes(5)` is "a bytes object of length five": five zero bytes.
#
# **Predict first:** how long is `bytes([5])`? How long is `bytes(5)`?

# %%
value = 5                                           # <- edit me
with_brackets = bytes([value])
without_brackets = bytes(value)
print(f"bytes([{value}]) = {with_brackets}   length {len(with_brackets)}   values {list(with_brackets)}")
print(f"bytes({value})   = {without_brackets}   length {len(without_brackets)}   values {list(without_brackets)}")

numbers = list(range(256))
print()
print("range(256) starts", numbers[:3], "and ends", numbers[-3:], "; it has", len(numbers), "numbers")
print("256 in range(256):", 256 in range(256))
print("rebuilding the lesson's one-liner by hand gives the same table:",
      {v: bytes([v]) for v in range(256)} == core.byte_vocabulary())

# %% [markdown]
# **What to notice.** With brackets you get one byte holding the value. Without them you get that many zero bytes, which is a different contract hiding behind a similar spelling. `range(256)` stops one short of its argument, so the keys end at the largest byte value and 256 is not among them.

# %% [markdown]
# ## Step 3 (lesson T2.1, T2.3): the table for your text
#
# We turn a text into its UTF-8 bytes with `core.text_bytes` (Part 1). Because every base ID equals its byte value, **that byte list is already the ID list**. Then we print the table: one row per ID with its payload, the payload in hexadecimal, and whether that payload is valid text by itself.
#
# **Say it aloud:** "position zero holds ID sixty-five, whose payload is the byte four one in hexadecimal".
#
# **Predict first:** the default text is `Aé`. How many rows? Which rows will say "no" in the last column?

# %%
text = "Aé"                                         # <- edit me: try adding an emoji or a newline

ids = core.text_bytes(text)                         # base IDs are the byte values
print("text:", ascii(text), " ->  IDs:", ids)
print()
show_table(ids)

# %% [markdown]
# **What to notice.** The accented letter became two rows, and **neither row is text on its own**: each holds one byte of a two-byte character. A payload is bytes, not a printed string. Only ASCII rows say "yes".

# %% [markdown]
# ## Step 4 (lesson T2.2): the whole base vocabulary, and coverage versus validity
#
# The lesson separates two questions. **Coverage:** does every byte have an entry? (Yes, by construction.) **Validity:** is every byte, or every sequence of bytes, valid UTF-8? (No.)
#
# We measure validity instead of asserting it. For every Unicode scalar value we encode it with `core.text_bytes` and record which byte values ever appear as the **first** byte of a character and which ever appear as a **later** byte. Then each of the 256 base IDs falls into one of four groups, and we draw all 256 as a 16 by 16 grid (row = first hexadecimal digit, column = second). IDs used by your Step 3 text get a thick outline.
#
# **Say it aloud:** "coverage is about the table having an entry; validity is about a byte sequence being legal UTF-8".
#
# **Predict first:** how many of the 256 byte values are valid text all by themselves? (Think: which code points need only one byte?)

# %%
first_bytes, later_bytes = set(), set()
for point in range(0x110000):
    if 0xD800 <= point <= 0xDFFF:
        continue                                    # surrogates are not Unicode scalar values
    encoded = core.text_bytes(chr(point))
    first_bytes.add(encoded[0])
    later_bytes.update(encoded[1:])

GROUPS = [("a whole character by itself", "#cce3fd"),
          ("starts a multibyte character", "#fbd3bd"),
          ("continues a multibyte character", "#b9ece0"),
          ("never appears in valid UTF-8", "#d9d9d9")]


def group_of(value):
    if decodes_alone(bytes([value])):
        return 0
    if value in first_bytes:
        return 1
    if value in later_bytes:
        return 2
    return 3


def runs(values):
    """Write a sorted list of integers as ranges, for example 0-127."""
    out, start = [], values[0]
    for previous, value in zip(values, values[1:] + [None]):
        if value != previous + 1:
            out.append(f"{start}-{previous}" if previous > start else str(start))
            start = value
    return ", ".join(out)


members = {g: [v for v in range(256) if group_of(v) == g] for g in range(4)}
for g, (name, _) in enumerate(GROUPS):
    values = members[g]
    print(f"{name:<34}{len(values):>4} IDs: {runs(values)}")
print("total:", sum(len(v) for v in members.values()))
print("a byte is both a first byte and a later byte of some character:", bool(first_bytes & later_bytes))

fig, ax = plt.subplots(figsize=(8.6, 6.6))
for value in range(256):
    row, column = divmod(value, 16)
    ax.add_patch(Rectangle((column, 15 - row), 1, 1, facecolor=GROUPS[group_of(value)][1], edgecolor="white", lw=2))
    ax.text(column + 0.5, 15 - row + 0.5, str(value), ha="center", va="center", fontsize=7, color=INK)
for value in set(ids):
    row, column = divmod(value, 16)
    ax.add_patch(Rectangle((column + 0.04, 15 - row + 0.04), 0.92, 0.92, fill=False, edgecolor=INK, lw=2.2))
ax.set_xticks([c + 0.5 for c in range(16)])
ax.set_xticklabels([f"{c:x}" for c in range(16)], fontsize=8, color=MUTED)
ax.set_yticks([15 - r + 0.5 for r in range(16)])
ax.set_yticklabels([f"{r:x}" for r in range(16)], fontsize=8, color=MUTED)
ax.set_xlabel("second hexadecimal digit of the byte", color=MUTED, fontsize=9)
ax.set_ylabel("first hexadecimal digit of the byte", color=MUTED, fontsize=9)
ax.tick_params(length=0)
ax.set_xlim(0, 16)
ax.set_ylim(0, 16)
for side in ax.spines.values():
    side.set_visible(False)
handles = [Patch(facecolor=colour, edgecolor=INK, label=name) for name, colour in GROUPS]
handles.append(Patch(facecolor="white", edgecolor=INK, lw=2.2, label=f"used by the Step 3 text {ascii(text)}"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=8)
ax.set_title("all 256 base IDs (the number in each cell is the ID and also its byte value)", fontsize=10,
             loc="left", color=INK)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Every cell has an entry: that is coverage. But only the first group (the top rows of the grid) is text by itself; those are the ASCII values. A byte from the "continues" group can never begin a character, and a byte from the "starts" group is incomplete without what follows. The last group never appears in any valid UTF-8 text at all, yet the vocabulary still has entries for those IDs. The groups do not overlap: no byte value serves both as a first byte and as a later byte, which is what lets a reader of UTF-8 find where each character begins. The outlined cells show which entries your text used: one from the first group for each ASCII element, one "starts" plus one or more "continues" for each other element.

# %% [markdown]
# ## Step 5 (lesson T2.3): the round trip, one operation at a time
#
# A **round trip** applies a transformation and then its inverse. Here it is four operations, each printed:
#
# 1. text to base IDs (`core.text_bytes`);
# 2. look up each ID's payload in the vocabulary;
# 3. **concatenate** the payloads, in order, with nothing between them (`b"".join(...)`);
# 4. decode the joined bytes as strict UTF-8.
#
# The lesson's finished decoder, `core.decode`, arrives in Part 6. We call it at the end only to confirm that our four hand steps give the same answer.
#
# **Say it aloud:** `b"".join(payloads)` is "join the payloads, using empty bytes as the separator", that is, put them end to end.
#
# **Predict first:** how many bytes will the joined payload have compared with the number of IDs?

# %%
trip_text = "Aé"                                    # <- edit me

step1 = core.text_bytes(trip_text)
step2 = [vocab[token_id] for token_id in step1]
step3 = b"".join(step2)
step4 = step3.decode("utf-8", errors="strict")

print("0. text                 :", ascii(trip_text))
print("1. UTF-8 / base IDs     :", step1)
print("2. look up each payload :", step2)
print("3. join with b''        :", step3, f"  ({len(step3)} bytes from {len(step1)} IDs)")
print("4. strict UTF-8 decode  :", ascii(step4))
print()
print("same string as we started with?   ", step4 == trip_text)
print("same as the lesson's core.decode? ", core.decode(step1, ()) == step4)
draw_ids(step1, title=f"round trip of {ascii(trip_text)}: read down for encoding, up for decoding")

# %% [markdown]
# **What to notice.** Each base payload is exactly one byte, so joining them rebuilds the original byte sequence in the original order. Strict UTF-8 decoding then undoes strict UTF-8 encoding. That is the whole correctness argument of the lesson, and it needs no merges: **the base vocabulary alone already gives an exact round trip**. In the picture, the top row is drawn from the decoded bytes; an element sitting over two ID boxes is one character split across two IDs.

# %% [markdown]
# ## Step 6 (lesson T2.3): do not decode one payload by itself
#
# The decode in Step 5 was applied to the **joined** bytes. Here we try it on a single payload. The `try` / `except` lets the notebook show the failure and carry on.
#
# **Say it aloud:** "byte c three begins a two-byte sequence but does not complete one".
#
# **Predict first:** will `vocab[195].decode("utf-8")` return half a letter, an empty string, or raise an error?

# %%
lonely_id = 195                                     # <- edit me: try 65, 169, 255

payload = vocab[lonely_id]
try:
    print(f"vocab[{lonely_id}] = {payload} decodes alone to", ascii(payload.decode("utf-8", errors="strict")))
except UnicodeDecodeError as error:
    print(f"vocab[{lonely_id}] = {payload} alone raised UnicodeDecodeError: {error.reason}")

print("the empty sequence: joined =", b"".join([]), " decoded =", repr(core.decode([], ())))

# %% [markdown]
# **What to notice.** There is no such thing as half a letter in text: a strict decoder raises an error for an incomplete sequence. So "token 195" has a perfectly good byte payload and no text meaning by itself. The empty sequence is fine: joining no payloads gives empty bytes, which decode to the empty string.

# %% [markdown]
# ## Step 7 (lesson T2.2, T2.3): every call builds a fresh table
#
# The lesson rebuilds the base dictionary on each call instead of sharing one global dictionary. We check that two calls give equal but separate objects, damage one, and look at the other.
#
# **Say it aloud:** `a == b` is "a and b have equal contents". `a is b` is "a and b are the very same object".
#
# **Predict first:** after `first[65] = b"?"`, what is `second[65]`?

# %%
first = core.byte_vocabulary()
second = core.byte_vocabulary()
print("equal contents (==):", first == second, "   same object (is):", first is second)

first[65] = b"?"                                    # damage one copy on purpose
print("after damaging the first copy:  first[65] =", first[65], "  second[65] =", second[65])
print("a new call is still correct:    ", core.byte_vocabulary()[65])

# %% [markdown]
# **What to notice.** The two dictionaries were equal and separate, so damaging one left the other intact. The round-trip argument of Step 5 relies on the table being correct; building it fresh each time means no earlier code can have altered it.

# %% [markdown]
# ## Step 8 (lesson T2.4): the validator `require_ids`
#
# `require_ids` checks the **shape and type** of an ID sequence: it must be a list or a tuple, and every item must be a real `int` that is not negative. It returns nothing (`None`) when all is well and raises an exception otherwise. We hand it several objects.
#
# **Say it aloud:** `type(token_id) is not int` is "the exact type of token_id is not int". This is stricter than `isinstance`, because Python counts `True` as a kind of `int`.
#
# **Predict first:** which of these pass? `[65, 66]`, `(65,)`, `[]`, `"65"`, `[True]`, `[-1]`, `[65.0]`, `[999]`.

# %%
trials = [[65, 66], (65,), [], "65", [True], [-1], [65.0], [999]]    # <- edit me

for value in trials:
    try:
        result = core.require_ids(value)
        print(f"require_ids({value!r:<10}) passed and returned {result}")
    except (TypeError, ValueError) as error:
        print(f"require_ids({value!r:<10}) raised {type(error).__name__}: {error}")

print()
print("why [True] needs the exact check:  isinstance(True, int) =", isinstance(True, int),
      "  True == 1 =", True == 1, "  type(True) is int =", type(True) is int)
print("is 999 in the base vocabulary?", 999 in vocab)

# %% [markdown]
# **What to notice.** A wrong container (a string) gives `TypeError`; a wrong item (a Boolean, a negative number, a float) gives `ValueError`. Success is silent: the function returns `None`. Look at `[999]`: it **passes**, although no base entry has that ID. The validator checks representation only; whether an ID exists in a particular vocabulary is a separate, later check, because it depends on the learned rules.

# %% [markdown]
# ## Step 9 (lesson T2.1, exercise 3): the first learned ID is not a byte
#
# Later parts learn **rules**: each rule is a pair of existing IDs, and the rule at position `r` creates the new ID `256 + r` whose payload is the two payloads joined. `core.vocabulary(rules)` builds the full table. We give it rules by hand, print the new rows, and draw a sequence that uses them.
#
# **Say it aloud:** "ID two hundred and fifty-six has payload b a b" (not "token 256 *is* ab"). "Two hundred and fifty-six cannot be a byte value, because a byte stops at two hundred and fifty-five".
#
# **Predict first:** with rules `((97, 98), (256, 256))`, what is the payload of ID 257?

# %%
rules = ((97, 98), (256, 256))                      # <- edit me: each pair may use only earlier IDs
sequence = [257, 256, 33]                           # <- edit me: IDs to draw

full = core.vocabulary(rules)
print("entries now:", len(full))
for rank, (left, right) in enumerate(rules):
    new_id = 256 + rank
    print(f"rule {rank}: ({left}, {right})  ->  ID {new_id} = {full[left]} + {full[right]} = {full[new_id]}")

try:
    bytes([256])
except ValueError as error:
    print("bytes([256]) raised ValueError:", error)

print()
show_table(sequence, rules)
print()
print("joined payloads:", core.decode_bytes(sequence, rules), " -> text:", ascii(core.decode(sequence, rules)))
draw_ids(sequence, rules)

# %% [markdown]
# **What to notice.** The new IDs continue after the last byte value, and their payloads are several bytes long: one ID box now sits over several byte boxes. `bytes([256])` fails because 256 is outside the range of a byte: a learned ID is an identifier and nothing else. The payload of the second rule came from **looking up** ID 256 twice and joining the bytes; nothing is done with the digits "256256". The round trip still works: joining the payloads gives bytes that decode to text.

# %% [markdown]
# ## Step 10: the lesson's checkpoint, run now
#
# `examples.part2()` is the function behind `examples.py --unit part2`. It prints the lines of the lesson's "Observed output" block.
#
# **Predict first:** say each line before you run it: the IDs of `Aé`, the three payloads in hexadecimal, the joined bytes, the restored text, the empty case, and the number of supported byte values.

# %%
examples.part2()

# %% [markdown]
# **What to notice.** These are Steps 3 and 5 with the default text, plus the empty case of Step 6 and the entry count of Step 0.

# %% [markdown]
# ## Try it
#
# Predict on paper, then run the answer cell.

# %% [markdown]
# **Try it 1 (lesson exercise 1).** Reconstruct the text from base IDs `[195, 169]`. Explain why neither ID is the code point of the result.

# %%
answer_ids = [195, 169]
restored = core.decode(answer_ids, ())
show_table(answer_ids)
print("restored text:", ascii(restored), " code point:", [ord(ch) for ch in restored])
print("is the code point one of the IDs?", ord(restored) in answer_ids)

# %% [markdown]
# **Worked answer.** The two IDs are the two UTF-8 bytes of one character. The code point is a third, different number: it is what the two bytes *encode*, spread across their payload bits (notebook 0b-1, Step 5). IDs here are byte values, not code points.

# %% [markdown]
# **Try it 2 (lesson exercise 2).** Trace `[0, 65]`. Should the first byte disappear?

# %%
answer_ids = [0, 65]
joined = core.decode_bytes(answer_ids, ())
restored = core.decode(answer_ids, ())
show_table(answer_ids)
print("joined bytes:", joined, " length", len(joined))
print("restored text:", repr(restored), " length", len(restored))
print("round trip back to IDs:", core.text_bytes(restored))

# %% [markdown]
# **Worked answer.** No. Byte value zero is the NUL character: invisible when displayed, but a real element. The restored string has two elements and encodes back to the same two IDs. A tokenizer that dropped it would not be reversible.

# %% [markdown]
# **Try it 3 (lesson exercise 3).** The first learned rule joins IDs 97 and 98. State the new ID and its payload, and why that ID is not a byte value.

# %%
one_rule = ((97, 98),)
table = core.vocabulary(one_rule)
new_id = max(table)
print("new ID:", new_id, " payload:", table[new_id], " payload length:", len(table[new_id]))
print("new ID fits in a byte?", new_id <= 255)
print("[256] decodes to", ascii(core.decode([new_id], one_rule)), "and so does [97, 98]:",
      ascii(core.decode([97, 98], one_rule)))

# %% [markdown]
# **Worked answer.** The rule at position zero creates ID `256 + 0`. Its payload is the payloads of 97 and 98 joined. The ID is larger than any byte value, so it can only be a label. Notice the last line: two different ID sequences decode to the same text. Identity and payload are different things.

# %% [markdown]
# **Try it 4.** Find a sequence that `require_ids` accepts, whose IDs all exist in the base vocabulary, and that still cannot be decoded to text. Predict which of the three checks fails.

# %%
bad_order = [169, 195]                              # <- edit me: the two bytes of é, swapped
print("require_ids passes:", core.require_ids(bad_order) is None)
print("all IDs exist     :", all(token_id in vocab for token_id in bad_order))
print("joined bytes      :", core.decode_bytes(bad_order, ()))
try:
    print("text              :", ascii(core.decode(bad_order, ())))
except UnicodeDecodeError as error:
    print("decoding raised UnicodeDecodeError:", error.reason)

# %% [markdown]
# **Worked answer.** The shape check passes and the membership check passes; the bytes can be joined. Only the last step fails, because a "continues" byte cannot come first (Step 4's grid). Three separate checks, three separate questions: shape, membership, validity as text.
#
# Next: [Notebook 0b-3: pairs and replacement](nb00b_3_pairs_and_replacement.ipynb), the companion to Part 3.
