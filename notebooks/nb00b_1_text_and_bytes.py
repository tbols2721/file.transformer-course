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
# # Notebook 0b-1: Text, code points and UTF-8 bytes, drawn as boxes
#
# Companion to [Build a tokenizer in Python, part 1: Text is not yet a list of tokens](../tutorial/00_tokenizer_build_1_text_and_bytes.md).
# The one function this part builds, `text_bytes`, lives in `code/tokenizer_build/core.py`. This notebook imports that file (nothing is copied) and feeds it text you type. The lesson's own checkpoint, `code/tokenizer_build/examples.py --unit part1`, is also imported and run at the end so you can compare.
#
# The lesson asks you to keep three things apart. This notebook draws each one as its own row of boxes:
#
# - the **Python string elements** (one box per code point, which is what `len(text)` counts),
# - the **UTF-8 bytes** (one box per byte, which is what `len(text_bytes(text))` counts),
# - the **byte offsets** (where each byte sits, counting from zero).
#
# **What you can tinker with**
# - the text in Step 1 (the default has a plain letter, an accented letter, an emoji and a newline)
# - the two look-alike strings of Step 4 (one composed `é`, one `e` plus a combining mark)
# - the single character whose bytes are derived bit by bit in Steps 5 and 6
# - the list of strings whose element count and byte count are compared in Step 8
# - the objects handed to `text_bytes` to see how it refuses them (Step 9)
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU (Step 7 encodes every Unicode scalar value once; that is the slow cell). Nothing is written to disk and nothing is downloaded.
#
# **How to use each step.** Before each code cell there is a plain description of what the cell does, a **Say it aloud** line for the key expression, and a **Predict first** prompt: write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.
#
# **One honest limit of the pictures.** The plots are drawn with the font that ships with matplotlib. That font has no emoji and no Chinese characters. When it cannot draw a character, the box says "not in plot font" and shows the code point number instead. That is a fact about one font, which is the lesson's point about glyphs: the string is the same whether or not a font can paint it.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# We put the folder `code/tokenizer_build` first on Python's module search path, then import `core` (the tokenizer the course builds) and `examples` (the lesson's checkpoints). We also define two small drawing helpers used by the later steps. They only draw; every number they show comes from `core.text_bytes` or from Python's built-in `ord`.
#
# **Say it aloud:** `sys.path.insert(0, "../code/tokenizer_build")` is "put the folder code/tokenizer_build first in the list of places Python looks for modules".
#
# **Predict first:** `core.text_bytes("A")` returns a list. How many items does it have, and what is the item?

# %%
import sys
sys.path.insert(0, "../code/tokenizer_build")     # the lesson's code lives here

import unicodedata

import matplotlib.pyplot as plt
from matplotlib import font_manager, ft2font
from matplotlib.patches import Rectangle

import core                                         # the lesson's tokenizer (imported, not copied)
import examples                                     # the lesson's checkpoints
# %matplotlib inline

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE = "#257de0", "#f47230"
TINTS = ["#cce3fd", "#efefef"]                      # neighbouring elements alternate between these
PLOT_FONT = ft2font.FT2Font(font_manager.findfont("DejaVu Sans")).get_charmap()


def box_label(ch):
    """Text the plot font can draw for one code point (it never changes the data)."""
    if ch == "$":
        return r"\$"
    if unicodedata.combining(ch):
        return "◌" + ch                        # show a combining mark on a dotted circle
    if ch == " ":
        return "space"
    if not ch.isprintable():
        escape = ch.encode("unicode_escape").decode("ascii")
        return escape if len(escape) <= 2 else "invisible"
    return ch if ord(ch) in PLOT_FONT else "not in\nplot font"


def draw_lanes(text, title=None, ax=None):
    """One box per Python element above one box per UTF-8 byte, aligned by byte offset."""
    total = len(core.text_bytes(text))
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4.5, 0.95 * total + 2.4), 3.1))
    offset = 0
    for index, ch in enumerate(text):
        payload = core.text_bytes(ch)               # the bytes of this one element
        tint = TINTS[index % 2]
        ax.add_patch(Rectangle((offset, 1.5), len(payload), 1.5, facecolor=tint, edgecolor=INK, lw=1.2))
        ax.text(offset + len(payload) / 2, 2.25, f"{box_label(ch)}\nU+{ord(ch):04X}\n{ord(ch)}",
                ha="center", va="center", fontsize=9, color=INK, linespacing=1.3)
        for k, value in enumerate(payload):
            ax.add_patch(Rectangle((offset + k, 0.3), 1, 0.9, facecolor=tint, edgecolor=INK, lw=1.2))
            ax.text(offset + k + 0.5, 0.75, str(value), ha="center", va="center", fontsize=10, color=INK)
            ax.text(offset + k + 0.5, 0.05, str(offset + k), ha="center", va="center", fontsize=8, color=MUTED)
        offset += len(payload)
    for y, words in ((2.25, "Python element\ncode point (hex)\ncode point (decimal)"),
                     (0.75, "UTF-8 bytes"), (0.05, "byte offset")):
        ax.text(-0.25, y, words, ha="right", va="center", fontsize=8, color=MUTED, linespacing=1.3)
    ax.set_xlim(-2.6, max(total, 1) + 0.2)
    ax.set_ylim(-0.2, 3.2)
    ax.axis("off")
    ax.set_title(title or f"{len(text)} Python elements, {total} UTF-8 bytes", fontsize=10, color=INK, loc="left")
    return ax


print("core.text_bytes('A') =", core.text_bytes("A"))
print("functions in core that this part uses: text_bytes")

# %% [markdown]
# **What to notice.** `text_bytes` returns a **list of integers**, even for one letter. Each integer is one byte value. The rest of the course works on lists like this one.

# %% [markdown]
# ## Step 1 (lesson T1.2): what is in the string?
#
# We type a text and look at it three ways: as Python displays it with `print`, as Python describes it with `repr` (which makes invisible elements such as a newline visible as `\n`), and element by element.
#
# For each element we call `ord`. `ord` takes a string holding exactly one code point and returns that code point's number. We print the number in decimal and in hexadecimal (the `U+` notation), and its official Unicode name.
#
# **Say it aloud:** `len(text)` is "the number of elements in text"; for a Python `str` an element is one code point. `ord(ch)` is "the code point number of ch".
#
# **Predict first:** the default text is the letter A, an accented e, a smiling face and a newline. How many elements will `len` report? Which of the four code point numbers is larger than 255?

# %%
text = "Aé🙂\n"                                     # <- edit me: any text you like

print("print(text) shows :", text, end="")
print("repr(text) shows  :", repr(text))
print("len(text)         :", len(text), "Python elements (code points)")
print()
print(f"{'index':>5}  {'repr':<14}{'ord (decimal)':>14}  {'U+ (hex)':<10}Unicode name")
for index, ch in enumerate(text):
    print(f"{index:>5}  {repr(ch):<14}{ord(ch):>14}  U+{ord(ch):04X}    {unicodedata.name(ch, '(a control character; no name)')}")

# %% [markdown]
# **What to notice.** `len` counted code points, one per row of the table. The newline is one element even though `repr` needs two printed characters (`\` and `n`) to show it: never count the characters `repr` prints as if they were the string. The decimal and hexadecimal columns are two spellings of the same number. The smiling face's number does not fit in one byte (a byte stops at 255), so it cannot be stored as one byte. Something has to turn each code point into bytes, and that something is an **encoding**.

# %% [markdown]
# ## Step 2 (lesson T1.3, T1.4): the same text as UTF-8 bytes
#
# `core.text_bytes(text)` is the lesson's boundary function. Inside, it does `list(text.encode("utf-8", errors="strict"))`: encode the string as UTF-8, then collect the byte values into a list. We call it on the whole text, and then on each element separately so you can see which bytes belong to which element.
#
# **Say it aloud:** `text.encode("utf-8")` is "text, encoded as UTF-8", which gives a `bytes` object. `list(...)` of a `bytes` object is "the byte values, as a list of integers from 0 to 255".
#
# **Predict first:** how many bytes in total for the default text? Which element needs the most bytes?

# %%
all_bytes = core.text_bytes(text)
print("text_bytes(text) :", all_bytes)
print("number of bytes  :", len(all_bytes))
print("number of elements:", len(text))
print()
print(f"{'element':<14}{'code point':>11}   bytes of this element")
pieces = []
for ch in text:
    piece = core.text_bytes(ch)
    pieces.append(piece)
    print(f"{repr(ch):<14}{ord(ch):>11}   {piece}   ({len(piece)} byte{'s' if len(piece) != 1 else ''})")

joined = [value for piece in pieces for value in piece]
print()
print("pieces joined in order == text_bytes(text):", joined == all_bytes)
print("largest byte value:", max(all_bytes) if all_bytes else None, " (a byte is always 0..255)")

# %% [markdown]
# **What to notice.** There are more bytes than elements. Only the plain ASCII elements have a byte equal to their code point; for every other element the byte values are different numbers from the code point. The code point of `é` is printed in the Step 1 table; look for that number in the byte list: it is not there. The bytes of the whole text are just the bytes of each element, one after another, in order.

# %% [markdown]
# ## Step 3 (lesson T1.3): the lane picture
#
# Now the picture. The top row has one box per Python element; inside it are the character (if the plot font can draw it), its code point in hexadecimal and in decimal. The bottom row has one box per UTF-8 byte. Each element's box is exactly as wide as its bytes, so you can read downwards from an element to its bytes. Under each byte is its **offset**: its position counted from zero.
#
# **Say it aloud:** "the bytes of é occupy the span from offset 1 up to, but not including, offset 3".
#
# **Predict first:** at which byte offset does the newline sit in the default text?

# %%
draw_lanes(text)
plt.show()

offset = 0
print(f"{'element':<14}{'span [start, end)':<20}{'length':>6}   bytes in that span")
for ch in text:
    n = len(core.text_bytes(ch))
    print(f"{repr(ch):<14}{f'[{offset}, {offset + n})':<20}{n:>6}   {all_bytes[offset:offset + n]}")
    offset += n

# %% [markdown]
# **What to notice.** A wide box on top means "one element, several bytes". The printed spans are half-open: the start offset is included and the end offset is not, so the length is `end - start`, and slicing `all_bytes[start:end]` gives exactly that element's bytes. The colours only alternate so neighbouring elements are easy to tell apart; they carry no other meaning.

# %% [markdown]
# ## Step 4 (lesson T1.2): two strings that look the same
#
# `"é"` can be written as one code point (U+00E9), or as a plain `e` followed by a **combining mark** (U+0301, the combining acute accent). On screen both usually look the same. We compare them as Python strings, count their elements and bytes, and draw both.
#
# The last lines use `unicodedata.normalize`, Python's standard tool for Unicode **normalization**, to show that the two spellings become equal *only if somebody normalizes them*. The lesson's tokenizer does not normalize: it keeps exactly what it was given.
#
# **Say it aloud:** `"é"` is "the letter e, then the code point with hexadecimal number zero three zero one". The `́` is Python source notation for one element, not six characters.
#
# **Predict first:** is `"é" == "é"` true or false? How many elements does each side have?

# %%
composed = "é"                                      # <- edit me: one code point
decomposed = "é"                              # <- edit me: base letter + combining mark

print("composed   repr:", ascii(composed), " len:", len(composed), " bytes:", core.text_bytes(composed))
print("decomposed repr:", ascii(decomposed), " len:", len(decomposed), " bytes:", core.text_bytes(decomposed))
print("equal as Python strings?        ", composed == decomposed)
print("equal as byte lists?            ", core.text_bytes(composed) == core.text_bytes(decomposed))
print("equal after NFC normalization?  ",
      unicodedata.normalize("NFC", composed) == unicodedata.normalize("NFC", decomposed))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1))
draw_lanes(composed, f"composed: {len(composed)} element, {len(core.text_bytes(composed))} bytes", axes[0])
draw_lanes(decomposed, f"decomposed: {len(decomposed)} elements, {len(core.text_bytes(decomposed))} bytes", axes[1])
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Same appearance, different strings: different element counts, different bytes, and `==` says they differ. (`ascii(...)` was used for the `repr` lines so that the two spellings look different in the printout too.) In the right-hand picture the combining mark is drawn on a dotted circle, which is the usual way to show a mark that has no letter of its own. A tokenizer that does not normalize will give these two strings different IDs. That is a choice: it is what lets the tokenizer promise to return exactly the text it was given.

# %% [markdown]
# ## Step 5 (lesson T1.3): derive the bytes of `é` bit by bit
#
# The lesson derives the two bytes of `é` by hand instead of treating them as magic. This cell does the same steps and prints each one:
#
# 1. take the code point number (`ord`);
# 2. decide how many bytes UTF-8 uses for a number of that size (1, 2, 3 or 4);
# 3. write the number in binary, padded to the number of payload bit positions that form has;
# 4. cut those bits into groups (the first byte carries the leftover bits, every later byte carries six);
# 5. put the fixed prefix bits in front of each group;
# 6. read each completed group of eight bits as a number.
#
# At the end it **checks itself against `core.text_bytes`**. This helper is here to show the steps; the course never uses a hand-written encoder.
#
# **Say it aloud:** `format(point, "011b")` is "point, written in binary, at least eleven digits wide, padded with zeros on the left". `int("11000011", 2)` is "read these digits as a base-two number".
#
# **Predict first:** the two-byte template is `110xxxxx 10xxxxxx`. How many `x` positions is that in total?

# %%
def utf8_by_hand(ch, quiet=False):
    point = ord(ch)
    n = 1 if point < 0x80 else 2 if point < 0x800 else 3 if point < 0x10000 else 4
    width = {1: 7, 2: 11, 3: 16, 4: 21}[n]          # payload bit positions of the n-byte form
    bits = format(point, f"0{width}b")
    first = width - 6 * (n - 1)                     # bits carried by the leading byte
    groups = [bits[:first]] + [bits[first + 6 * k: first + 6 * k + 6] for k in range(n - 1)]
    prefixes = [{1: "0", 2: "110", 3: "1110", 4: "11110"}[n]] + ["10"] * (n - 1)
    completed = [prefix + group for prefix, group in zip(prefixes, groups)]
    values = [int(byte_bits, 2) for byte_bits in completed]
    assert values == core.text_bytes(ch), "the hand derivation must agree with the lesson's function"
    if not quiet:
        print(f"character            : {ascii(ch)}  (U+{point:04X})")
        print(f"1. code point        : {point}")
        print(f"2. bytes needed      : {n}")
        print(f"3. payload bits      : {bits}   ({width} positions)")
        print(f"4. groups            : {' | '.join(groups)}")
        print(f"5. prefixes          : {' | '.join(prefixes)}")
        print(f"   completed bytes   : {' | '.join(completed)}")
        print(f"6. as decimal        : {values}")
        print(f"   core.text_bytes   : {core.text_bytes(ch)}   (same: {values == core.text_bytes(ch)})")
    return prefixes, groups, values


def draw_bits(ch):
    prefixes, groups, values = utf8_by_hand(ch, quiet=True)
    fig, ax = plt.subplots(figsize=(max(4.5, 2.6 * len(values) + 1.6), 2.2))
    for b, (prefix, group, value) in enumerate(zip(prefixes, groups, values)):
        for k, bit in enumerate(prefix + group):
            fixed = k < len(prefix)
            ax.add_patch(Rectangle((b * 9 + k, 0.6), 1, 1, facecolor=GRID if fixed else TINTS[0],
                                   edgecolor=INK, lw=1))
            ax.text(b * 9 + k + 0.5, 1.1, bit, ha="center", va="center", fontsize=11, color=INK)
        ax.text(b * 9 + 4, 0.2, f"byte value {value}", ha="center", va="center", fontsize=9, color=INK)
    ax.add_patch(Rectangle((0, 2.0), 0.6, 0.4, facecolor=GRID, edgecolor=INK, lw=1))
    ax.text(0.8, 2.2, "fixed prefix bit (says which kind of byte this is)", va="center", fontsize=8, color=MUTED)
    ax.add_patch(Rectangle((0, 2.6), 0.6, 0.4, facecolor=TINTS[0], edgecolor=INK, lw=1))
    ax.text(0.8, 2.8, "payload bit (a bit of the code point number)", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(-0.3, max(9 * len(values), 20))
    ax.set_ylim(-0.1, 3.2)
    ax.axis("off")
    ax.set_title(f"the {len(values)} byte(s) of {ascii(ch)}, bit by bit", fontsize=10, loc="left", color=INK)
    plt.show()


char = "é"                                          # <- edit me: exactly one code point
utf8_by_hand(char)
draw_bits(char)

# %% [markdown]
# **What to notice.** Read the blue cells of the picture from left to right, skipping the grey ones: they spell the payload bits of line 3, which is the code point number in binary. The grey cells are not part of the number; they are the labels that tell a reader "this byte starts a two-byte character" (`110`) or "this byte continues one" (`10`). A byte that starts with `10` is called a **continuation byte**. The last printed line shows that the derived values equal what `core.text_bytes` returns.

# %% [markdown]
# ## Step 6 (lesson T1.3): the same derivation for a three-byte character
#
# The lesson works `界` (U+754C) through the three-byte template `1110xxxx 10xxxxxx 10xxxxxx`. We first check the lesson's hexadecimal arithmetic, then run the same six steps.
#
# **Say it aloud:** `int("754C", 16)` is "read seven five four C as a base-sixteen number". `7 * 16**3` is "seven times sixteen cubed".
#
# **Predict first:** the three-byte template has four payload positions in its first byte and six in each of the other two. How many payload bits is that?

# %%
char3 = "界"                                        # <- edit me: try "€" or "🙂" (a four-byte character)

if char3 == "界":
    by_digits = 7 * 16**3 + 5 * 16**2 + 4 * 16 + 12
    print("7*16**3 + 5*16**2 + 4*16 + 12 =", by_digits)
    print("int('754C', 16)               =", int("754C", 16))
    print("ord('界')                      =", ord("界"), "\n")
utf8_by_hand(char3)
draw_bits(char3)

# %% [markdown]
# **What to notice.** The three arithmetic lines agree: the hexadecimal digits, Python's base-sixteen reader and `ord` all give the same code point number. The completed bytes match the lesson's worked table. The code point and its three bytes are **two representations of one element**, not four values in a row.

# %% [markdown]
# ## Step 7 (lesson T1.3): how many bytes does each code point need?
#
# The helper in Step 5 chose 1, 2, 3 or 4 bytes from the size of the code point. Here we measure that rule instead of trusting it: for **every** Unicode scalar value (every code point except the surrogate range U+D800 to U+DFFF) we ask `core.text_bytes` how many bytes it produces, record where the answer changes, and plot it.
#
# **Say it aloud:** `chr(point)` is "the one-element string whose code point is point"; it is the inverse of `ord`.
#
# **Predict first:** what is the first code point that needs two bytes? (Hint: one byte whose first bit is `0` leaves seven payload bits.)

# %%
lengths = {}                                        # code point -> number of UTF-8 bytes
changes = []                                        # (first code point of a run, bytes per code point)
previous = None
for point in range(0x110000):
    if 0xD800 <= point <= 0xDFFF:
        continue                                    # surrogates are not scalar values (Step 9)
    n = len(core.text_bytes(chr(point)))
    lengths[point] = n
    if n != previous:
        changes.append((point, n))
        previous = n

print("scalar values measured:", len(lengths))
for start, n in changes:
    print(f"from U+{start:04X} (decimal {start:>7}): {n} byte{'s' if n > 1 else ''} each")
print("largest byte count seen:", max(lengths.values()))

starts = [start for start, _ in changes] + [0x110000]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
ax.step([max(s, 1) for s in starts], [n for _, n in changes] + [changes[-1][1]], where="post", color=BLUE, lw=2)
for (start, n), end in zip(changes, starts[1:]):
    ax.text((max(start, 1) * end) ** 0.5, n + 0.18, f"{n} byte{'s' if n > 1 else ''}", ha="center", fontsize=9, color=INK)
marks = {"A": "A", "é": "é", "界": "U+754C", "🙂": "U+1F642"}
for ch, name in marks.items():
    ax.plot(ord(ch), lengths[ord(ch)], "o", color=INK, ms=5)
    ax.annotate(name, (ord(ch), lengths[ord(ch)]), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=8, color=MUTED)
ax.set_xscale("log", base=2)
ax.set_xlabel("code point number (log scale, base 2)", color=MUTED)
ax.set_ylabel("UTF-8 bytes", color=MUTED)
ax.set_yticks([1, 2, 3, 4])
ax.set_ylim(0.3, 4.7)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("bytes per code point, measured with core.text_bytes", fontsize=10, loc="left", color=INK)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The byte count is a staircase: it depends only on how large the code point number is. The printed lines give the first code point of each step, and they are the thresholds the Step 5 helper used. No code point needs more bytes than the last line reports. The horizontal axis is logarithmic, so equal distances mean "twice as large"; the four dots are the characters used in this notebook.

# %% [markdown]
# ## Step 8 (lesson T1.5 and the 🔬 Do block): elements and bytes do not move together
#
# The lesson's experiment: replace an ASCII character by a multibyte one and ask whether the element count and the byte count change in the same way. We measure both for a list of strings. The plot labels are `ascii(s)`: the string with every non-ASCII element written as an escape, so the labels can always be drawn.
#
# **Say it aloud:** "the metric is the pair: number of Python elements, number of UTF-8 bytes".
#
# **Predict first:** `"cafe"` and `"café"` have the same number of elements. Do they have the same number of bytes?

# %%
samples = ["cafe", "café", "café", "界", "🙂", "👩‍🔬"]    # <- edit me

rows = [(ascii(s), len(s), len(core.text_bytes(s))) for s in samples]
print(f"{'string (ascii form)':<28}{'elements':>9}{'bytes':>7}{'bytes per element':>19}")
for name, n_elements, n_bytes in rows:
    print(f"{name:<28}{n_elements:>9}{n_bytes:>7}{n_bytes / n_elements:>19.2f}")

fig, ax = plt.subplots(figsize=(8.5, 3.4))
xs = range(len(rows))
bars_e = ax.bar([x - 0.2 for x in xs], [r[1] for r in rows], width=0.36, color=BLUE, label="Python elements, len(s)")
bars_b = ax.bar([x + 0.2 for x in xs], [r[2] for r in rows], width=0.36, color=ORANGE, label="UTF-8 bytes, len(text_bytes(s))")
ax.bar_label(bars_e, fontsize=8, color=INK, padding=2)
ax.bar_label(bars_b, fontsize=8, color=INK, padding=2)
ax.set_xticks(list(xs))
ax.set_xticklabels([r[0] for r in rows], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("count", color=MUTED)
ax.set_ylim(0, max(r[2] for r in rows) * 1.25)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("one string, two different counts", fontsize=10, loc="left", color=INK)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Swapping `e` for `é` leaves the element count alone and raises the byte count. Writing the accent as a combining mark raises both. The last sample (a woman, a zero-width joiner, a microscope) usually displays as **one** symbol, yet it has several elements and many bytes: the joiner is an ordinary, invisible code point. So neither `len(s)` nor the byte count is "the number of visible characters". Counting those needs Unicode's grapheme rules, which this course does not implement.

# %% [markdown]
# ## Step 9 (lesson T1.4): the contract, including how it fails
#
# A **contract** says what a function accepts, what it returns, and how it fails. `text_bytes` accepts a Python `str` that strict UTF-8 can encode. We hand it several objects and print either the result or the exception it raises. The `try` / `except` is only there so that the notebook keeps running and can show you the error.
#
# The last object is a **lone surrogate**: Python can hold it in a string, but it is not a Unicode scalar value, and strict UTF-8 refuses to encode it.
#
# **Say it aloud:** "raise TypeError" is "stop this call now and report that the type was wrong". An exception is an explicit failure, not an empty result.
#
# **Predict first:** what does `text_bytes("")` return? What happens for `text_bytes(b"abc")`, which is already bytes?

# %%
trials = ["", "A", b"abc", 65, None, "\ud800"]      # <- edit me

for value in trials:
    shown = ascii(value)
    try:
        print(f"text_bytes({shown:<10}) -> {core.text_bytes(value)}")
    except (TypeError, UnicodeEncodeError) as error:
        message = str(error) if isinstance(error, TypeError) else error.reason
        print(f"text_bytes({shown:<10}) raised {type(error).__name__}: {message}")

# %% [markdown]
# **What to notice.** Empty text is valid and gives an empty list. A `bytes` object, a number and `None` are refused with `TypeError`: the function does not guess how to turn them into text. The lone surrogate is a `str`, so it passes the type check, and is then refused by the strict encoder with `UnicodeEncodeError`. That is why the course's claim is "every UTF-8-encodable Python string", not "every Python string".

# %% [markdown]
# ## Step 10: the lesson's checkpoint, run now
#
# `examples.part1()` is the function behind the lesson's command `examples.py --unit part1`. Calling it here prints the same lines as the lesson's "Observed output" block. Compare them with what you saw above.
#
# **Predict first:** before running, say each line's value from memory: elements, code points, bytes, byte count, equal or not, the two lengths.

# %%
examples.part1()

# %% [markdown]
# **What to notice.** Every line repeats something you already produced yourself: the element count and code points (Step 1), the bytes and their count (Step 2), the two look-alike strings (Step 4), and the payload bits and completed bytes of `é` (Step 5).

# %% [markdown]
# ## Try it
#
# Do each one on paper first, then run the answer cell below it.

# %% [markdown]
# **Try it 1 (lesson exercise 1).** For `"Z界\t"`: predict every code point, every UTF-8 byte and both lengths.

# %%
answer1 = "Z界\t"
print("code points:", [ord(ch) for ch in answer1])
print("bytes      :", core.text_bytes(answer1))
print("lengths    :", len(answer1), "elements,", len(core.text_bytes(answer1)), "bytes")
draw_lanes(answer1)
plt.show()

# %% [markdown]
# **Worked answer.** `Z` and the tab are ASCII, so each is one byte equal to its code point. `界` is the three-byte character of Step 6. The element count is the number of boxes in the top row; the byte count is the number of boxes in the bottom row.

# %% [markdown]
# **Try it 2 (lesson exercise 2).** Explain why `"👩‍🔬"` can display as one symbol but has more than one Python element. Predict its element count and name the middle element.

# %%
answer2 = "👩‍🔬"
print("elements:", len(answer2))
for ch in answer2:
    print(f"  U+{ord(ch):04X}  {unicodedata.name(ch)}  -> {len(core.text_bytes(ch))} bytes")
print("bytes in total:", len(core.text_bytes(answer2)))
draw_lanes(answer2)
plt.show()

# %% [markdown]
# **Worked answer.** The string holds three code points: a woman, a zero-width joiner, a microscope. A font that knows this sequence paints one glyph for all three; `len` does not ask the font. The middle box says "invisible" because the joiner has no shape of its own.

# %% [markdown]
# **Try it 3.** Without running anything: how many bytes does `"naïve"` have? Which offsets does `ï` occupy? Then check.

# %%
answer3 = "naïve"
data = core.text_bytes(answer3)
start = len(core.text_bytes(answer3[:answer3.index("ï")]))      # bytes before the ï
end = start + len(core.text_bytes("ï"))
print("bytes:", data, "->", len(data), "bytes for", len(answer3), "elements")
print(f"ï occupies the span [{start}, {end}): {data[start:end]}")
_ = utf8_by_hand("ï")

# %% [markdown]
# **Worked answer.** Four ASCII letters give one byte each and `ï` gives two, so the byte count is one more than the element count. The bytes before `ï` are the bytes of the elements before it, which is how the cell finds the start offset.

# %% [markdown]
# **Try it 4 (the lesson's 🔬 Do block).** Take `"token"` and replace one letter with a multibyte symbol of your choice. Predict the pair (elements, bytes) before and after. Does the element count change? Does the byte count?

# %%
before = "token"
after = "tøken"                                     # <- edit me: your own replacement
for s in (before, after):
    print(f"{ascii(s):<14} elements = {len(s)}, bytes = {len(core.text_bytes(s))}")
print("element count changed:", len(before) != len(after))
print("byte count changed   :", len(core.text_bytes(before)) != len(core.text_bytes(after)))

# %% [markdown]
# **Worked answer.** Replacing one element by one element keeps the element count. The byte count changes whenever the new element needs a different number of bytes from the old one (Step 7 tells you how many from the code point's size). A "one byte per element" rule would have predicted no change in bytes; this changed input is the evidence against it.
#
# Next: [Notebook 0b-2: IDs and payloads](nb00b_2_ids_and_payloads.ipynb), the companion to Part 2.
