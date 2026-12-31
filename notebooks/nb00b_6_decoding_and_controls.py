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
# # Notebook 0b-6: Decode bytes first, text second, and keep controls separate
#
# Companion to [Build a tokenizer in Python, part 6: Decode bytes and keep controls separate](../tutorial/00_tokenizer_build_6_decoding_and_controls.md).
# Nothing is copied: `decode_bytes`, `decode`, `encode`, `frame`, `unframe`, `EOS_ID`, `vocabulary`, `text_bytes`
# and `train` are imported from `code/tokenizer_build/core.py`, and the lesson's checkpoint (`part6`) from
# `code/tokenizer_build/examples.py`.
#
# **What you can tinker with**
# - the training text and merge budget of the model
# - the text you type for the round trip (the starting value has an accented letter, a combining mark and an emoji)
# - the list of ID sequences sent through the error-policy table
# - the two pieces whose separately encoded IDs are joined
# - the message that is framed with the end-of-sequence control, and the messages in a framed stream
#
# **Run time:** a few seconds on a laptop CPU. No network, no GPU, no files written.
# Every number in the "What to notice" cells is printed by a code cell. Edit a value marked `# <- edit me` and
# re-run from that cell downward.
#
# **Vocabulary used below, said once.** A *payload* is the bytes one token ID stands for. *UTF-8* is the rule that
# writes each character (code point) as one to four bytes. A *lead byte* starts a multi-byte character and a
# *continuation byte* finishes it. A *control token* is an ID the application reads as an instruction (here: "the
# message ends") and not as message bytes.

# %%
import sys

sys.path.insert(0, "../code/tokenizer_build")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

import core
import examples
from core import EOS_ID, decode, decode_bytes, encode, frame, text_bytes, train, unframe, vocabulary

# %matplotlib inline


def outcome(function, *arguments):
    """Call a function; return ('ok', value) or the exception's class name and message. Never hides the class."""
    try:
        return "ok", function(*arguments)
    except Exception as error:              # noqa: BLE001  (the point of this helper is to *show* the class)
        return type(error).__name__, str(error)


print("functions imported from:", core.__name__ + ".py", "and", examples.__name__ + ".py", "| EOS_ID =", EOS_ID)

# %% [markdown]
# ## 1. A model and a text you type
#
# The cell trains a small rule tuple and encodes one text with it. The text is yours to change. The starting value
# contains `é` as one code point, `e` followed by the combining acute accent (two code points that look like one
# letter), and an octopus emoji.
#
# **Say it aloud:** "ids equals encode of my text under rules."
#
# **Predict first:** count the code points of the starting text by eye (remember that the combining accent is one
# of them). Will it have more bytes than code points? Will it have more IDs than bytes?

# %%
training_text = "café café cacao cacao"       # <- edit me
max_merges = 6                                # <- edit me
my_text = "café e\u0301 🐙 cacao"                 # <- edit me (type anything; keep an emoji and a combining mark at first)

rules = train(training_text, max_merges)
vocab = vocabulary(rules)
ids = encode(my_text, rules)

print("rules:", rules)
for rank, pair in enumerate(rules):
    print(f"  ID {256 + rank} = {pair}  payload {vocab[256 + rank]!r}  hex {vocab[256 + rank].hex(' ')}")
print("text as Python sees it:", ascii(my_text))
print("code points:", len(my_text), "| UTF-8 bytes:", len(text_bytes(my_text)), "| token IDs:", len(ids))
print("IDs:", ids)

# %% [markdown]
# **What to notice.** Three different lengths describe the same text: code points, bytes and IDs. There are at
# least as many bytes as code points, and at most as many IDs as bytes. One learned payload above ends in the byte
# `c3`, which is only the first half of `é`: a payload is bytes, and need not be a whole character.

# %% [markdown]
# ## 2. Decoding, operation one: look up each payload
#
# `decode_bytes` does two things: it looks up the payload of every ID, then joins the payloads. This cell does the
# lookup by hand so you can see each piece before it is joined. Nothing is turned into text yet.
#
# **Say it aloud:** "pieces is the list of vocab of token ID, for each token ID in ids."
#
# **Predict first:** can you find an ID whose payload, taken alone, is not valid text?

# %%
pieces = [vocab[token_id] for token_id in ids]

offset = 0
print(f"{'ID':>5}  {'payload (hex)':<16}{'byte span':<12}valid UTF-8 alone?")
for token_id, piece in zip(ids, pieces):
    status, value = outcome(piece.decode, "utf-8")
    alone = f"yes: {ascii(value)}" if status == "ok" else f"no ({status})"
    print(f"{token_id:>5}  {piece.hex(' '):<16}{f'{offset}..{offset + len(piece)}':<12}{alone}")
    offset += len(piece)

# %% [markdown]
# **What to notice.** Every ID has a payload, and the byte spans tile the text with no gap and no overlap. Some
# payloads are not valid UTF-8 alone: a single byte of the emoji, for example. That is expected. Asking "what
# character is this?" of one fragment is the wrong question.

# %% [markdown]
# ## 3. Decoding, operation two: join, then interpret once
#
# `b"".join(pieces)` glues the payloads with an empty bytes separator. Only the complete byte string is handed to
# UTF-8. The cell checks the hand-made join against `decode_bytes`, and the final text against `decode`.
#
# **Say it aloud:** "joined equals the empty bytes object dot join of pieces; text equals joined dot decode UTF-8,
# strict."

# %%
joined = b"".join(pieces)
text_back = joined.decode("utf-8", errors="strict")

print("joined hex:", joined.hex(" "))
print("same as decode_bytes(ids, rules):", joined == decode_bytes(ids, rules))
print("same bytes as the original text :", list(joined) == text_bytes(my_text))
print("decoded text:", ascii(text_back))
print("same as decode(ids, rules):", text_back == decode(ids, rules), "| round trip D(E(s)) == s:", text_back == my_text)

# %% [markdown]
# **What to notice.** The joined bytes equal the original bytes exactly, so strict UTF-8 gives back the original
# string, combining mark included. The two code points `e` + accent come back as two code points; nothing was
# merged into a single `é`.

# %% [markdown]
# ## 4. Picture: code points, bytes and tokens over the same byte positions
#
# Three rows share one horizontal axis, the byte position. The top row draws one box per code point, the middle
# row one box per byte (labelled in hex), the bottom row one box per token ID. Characters outside printable ASCII
# are labelled with their `U+` code point number in hex (`U+20` is the space), so that the figure does not depend
# on an emoji font.
#
# **Predict first:** which code point has the widest box, and how many byte boxes sit under it?

# %%
def draw_lanes(text, rule_tuple, title):
    table = vocabulary(rule_tuple)
    byte_values = text_bytes(text)
    fig, ax = plt.subplots(figsize=(max(7, 0.62 * len(byte_values)), 3.3))

    def box(start, width, row, label, colour):
        ax.add_patch(Rectangle((start, row), width, 0.8, facecolor=colour, edgecolor="black", linewidth=1))
        ax.text(start + width / 2, row + 0.4, label, ha="center", va="center", fontsize=8)

    position = 0
    for index, character in enumerate(text):
        width = len(text_bytes(character))
        shown = character if 32 < ord(character) < 127 else f"U+{ord(character):X}"
        box(position, width, 2, shown, "#cfe3f5" if index % 2 else "#e9f2fb")
        position += width
    for index, value in enumerate(byte_values):
        box(index, 1, 1, f"{value:02x}", "#f3f3f3")
    position = 0
    for index, token_id in enumerate(encode(text, rule_tuple)):
        width = len(table[token_id])
        box(position, width, 0, str(token_id), "#f9d9a6" if token_id >= 256 else "#fdf0d8")
        position += width
    ax.set_xlim(0, len(byte_values))
    ax.set_xticks(range(len(byte_values) + 1))
    ax.set_ylim(-0.1, 2.9)
    ax.set_yticks([0.4, 1.4, 2.4])
    ax.set_yticklabels(["token IDs", "bytes (hex)", "code points"])
    ax.set_xlabel("byte position")
    ax.set_title(title)
    plt.show()


draw_lanes(my_text, rules, "One text, three ways to cut it (darker orange = a learned ID)")
widest = max(my_text, key=lambda character: len(text_bytes(character)))
print(f"widest code point: U+{ord(widest):04X} with {len(text_bytes(widest))} bytes")
print("tokens whose payload is not valid UTF-8 alone (they cut through a code point):",
      sum(1 for token_id in ids if outcome(vocab[token_id].decode, "utf-8")[0] != "ok"))

# %% [markdown]
# **What to notice.** Token boundaries follow bytes, not characters. A token box may cover several characters, or
# only a part of one. The count printed under the figure says how many tokens of your text are fragments.

# %% [markdown]
# ## 5. Why one fragment cannot be decoded: watch a prefix grow
#
# The cell decodes the first 1, 2, 3, ... IDs of a short sequence and reports what happens each time. The bytes
# are always available (`decode_bytes` succeeds); only the text step can fail.
#
# **Predict first:** the octopus is the four bytes `f0 9f 90 99`. For which prefix lengths does `decode` succeed?

# %%
prefix_text = "é🐙"                           # <- edit me
prefix_ids = encode(prefix_text, ())          # zero rules: one ID per byte

for n in range(1, len(prefix_ids) + 1):
    part = prefix_ids[:n]
    status, value = outcome(decode, part, ())
    shown = ascii(value) if status == "ok" else status
    print(f"first {n} IDs {str(part):<32} bytes {decode_bytes(part, ()).hex(' '):<18} text: {shown}")

# %% [markdown]
# **What to notice.** `decode` succeeds only when the prefix ends on a character boundary. In between, the bytes
# are a correct beginning of a message and still not text. A program that printed a replacement character for each
# failing prefix would throw the real bytes away.

# %% [markdown]
# ## 6. Picture: which single bytes can stand alone?
#
# All 256 base IDs exist in the vocabulary, but that does not make each of them text. The cell *tests* every byte
# value with Python's strict UTF-8 decoder and sorts it into one of four classes: valid alone; a continuation
# byte (valid as the second byte after the lead byte `c2`); a lead byte (valid when followed by one, two or three
# continuation bytes); never valid in any position tested.
#
# **Predict first:** how many of the 256 byte values decode alone?

# %%
def classify(value):
    one = bytes([value])
    if outcome(one.decode, "utf-8")[0] == "ok":
        return "valid alone"
    if outcome((bytes([0xC2]) + one).decode, "utf-8")[0] == "ok":
        return "continuation"
    for extra in (1, 2, 3):
        for filler in (0x80, 0x90, 0xA0, 0xBF):          # some lead bytes restrict their first continuation byte
            if outcome((one + bytes([filler]) + bytes([0x80]) * (extra - 1)).decode, "utf-8")[0] == "ok":
                return f"lead of {extra + 1} bytes"
    return "never valid"


classes = [classify(value) for value in range(256)]
order = ["valid alone", "continuation", "lead of 2 bytes", "lead of 3 bytes", "lead of 4 bytes", "never valid"]
palette = dict(zip(order, ["#9ad0a0", "#cfe3f5", "#f9e3a6", "#f4b97a", "#e58a6a", "#888888"]))
for name in order:
    members = [value for value in range(256) if classes[value] == name]
    print(f"{name:<16} {len(members):>3} values   first {members[0]:#04x}  last {members[-1]:#04x}")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for value in range(256):
    row, column = divmod(value, 16)
    ax.add_patch(Rectangle((column, 15 - row), 1, 1, facecolor=palette[classes[value]], edgecolor="white"))
    ax.text(column + 0.5, 15 - row + 0.5, f"{value:02x}", ha="center", va="center", fontsize=6)
ax.set_xlim(0, 16)
ax.set_ylim(0, 16)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("Every base ID 0..255 (in hex), coloured by what strict UTF-8 allows")
ax.legend(handles=[Patch(color=palette[name], label=name) for name in order], loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.show()

# %% [markdown]
# **What to notice.** Only the top half of the grid (the ASCII values) can stand alone. The rest are fragments
# that need neighbours, and a few values are never legal. `[255]` is a perfectly good list of *IDs*, and it is not
# text. The counts of each class are printed above the figure.

# %% [markdown]
# ## 7. The error policy, run row by row
#
# Each line below is one malformed input. The cell prints the class of the exception Python raises, and whether
# the failure comes from the ID or vocabulary step (`decode_bytes` already fails) or from the text step (`decode_bytes`
# succeeds and only `decode` fails).
#
# **Say it aloud:** "an unknown ID is a vocabulary error; known IDs whose bytes are not UTF-8 are a text error."
#
# **Predict first:** for each of `[256]` under an empty model, `[255]`, `[True]`, `[-1]` and `[97.0]`: which step
# fails?

# %%
bad_inputs = [                                # <- edit me (ids, rules, why it is interesting)
    ([256], (), "nonnegative ID with no entry in an empty model"),
    ([256], rules, "the same ID under the trained model"),
    ([195], (), "a lead byte without its continuation"),
    ([255], (), "a byte that is never valid UTF-8"),
    ([True], (), "a Boolean pretending to be the ID 1"),
    ([EOS_ID], (), "the control identity in an ordinary sequence"),
    ([97.0], (), "a float"),
    ("ab", (), "a str where a list of IDs belongs"),
]

for sequence, rule_tuple, why in bad_inputs:
    bytes_status, bytes_value = outcome(decode_bytes, sequence, rule_tuple)
    text_status, text_value = outcome(decode, sequence, rule_tuple)
    if bytes_status != "ok":
        verdict = f"ID or vocabulary step: {bytes_status} ({bytes_value})"
    elif text_status != "ok":
        verdict = f"text step: {text_status} (bytes were {bytes_value.hex(' ')})"
    else:
        verdict = f"accepted: {ascii(text_value)}"
    print(f"{str(sequence):<8} {why:<48} -> {verdict}")

print()
print("encode(b'ab', ()) ->", outcome(encode, b"ab", ()))
print("encode of a lone surrogate ->", outcome(encode, "\ud800", ())[0])
print("UnicodeDecodeError is a kind of ValueError:", issubclass(UnicodeDecodeError, ValueError))

# %% [markdown]
# **What to notice.** Two different steps fail, and they name themselves differently. `[256]` is rejected under
# the empty model and accepted under the trained one: whether an ID is known depends on the rules. `True` is
# rejected even though Python would happily use it as the number 1. Nothing is coerced, and nothing quietly
# becomes an empty string.

# %% [markdown]
# ## 8. Round trip on a list of texts
#
# The round-trip claim is: for any text that UTF-8 can encode, decoding the encoding returns the text. The cell
# checks it on a list you can extend, comparing both the string and the bytes.
#
# **Say it aloud:** "D of E of s equals s."
#
# **Predict first:** does the round trip depend on whether the model learned anything useful for that text?

# %%
round_trip_texts = [                          # <- edit me (add your own lines)
    my_text,
    "",
    " leading and trailing spaces ",
    "tab\tnewline\nNUL\x00end",
    "é and e\u0301 look alike",
    "👩\u200d🔬 is three code points joined",
    "<eos> </w> <bos>",
    "界界界",
]

for text in round_trip_texts:
    encoded = encode(text, rules)
    same_text = decode(encoded, rules) == text
    same_bytes = list(decode_bytes(encoded, rules)) == text_bytes(text)
    print(f"{ascii(text)[:44]:<46} bytes {len(text_bytes(text)):>3}  IDs {len(encoded):>3}  text back {same_text}  bytes back {same_bytes}")
print("round trip also holds with zero rules:", all(decode(encode(text, ()), ()) == text for text in round_trip_texts))

# %% [markdown]
# **What to notice.** Every line reports `True` twice, including whitespace, a NUL character, a joined emoji
# sequence and text the model never saw. A useless model (zero rules) round-trips just as well; it only uses more
# IDs. Round-trip correctness and compression are separate properties.

# %% [markdown]
# ## 9. Joining encoded pieces is not the same as encoding the joined text
#
# Cut a text in two, encode each part, and concatenate the ID lists. Compare that with encoding the whole text.
#
# **Predict first:** the model has a rule for `c` followed by `a`. If the cut falls between that `c` and that `a`,
# will the two ID lists be equal? Will they decode to the same text?

# %%
left_piece, right_piece = "cac", "ao"         # <- edit me

separately = encode(left_piece, rules) + encode(right_piece, rules)
together = encode(left_piece + right_piece, rules)

print("encoded separately, then joined:", separately)
print("encoded as one text            :", together)
print("same IDs?", separately == together)
print("same decoded text?", decode(separately, rules) == decode(together, rules) == left_piece + right_piece)

# %% [markdown]
# **What to notice.** A merge can reach across the place where the two parts meet, so the ID lists differ while
# the decoded text is identical. A program that tokenizes a stream in chunks must decide how to buffer, if it has
# to match whole-string tokenization.

# %% [markdown]
# ## 10. Text that looks like a control is still text
#
# The five characters `<eos>` are ordinary text. The control is the integer `EOS_ID`, which is negative, so it can
# never collide with an ordinary ID (those are zero or more). `frame` encodes the text and appends the control.
# `unframe` insists on the control at the end, removes exactly that one item, and decodes the rest.
#
# **Say it aloud:** "frame of text equals encode of text, plus the list containing EOS ID."
#
# **Predict first:** how many IDs does `frame("<eos>", ())` return, and how many of them are negative?

# %%
message = "<eos>"                             # <- edit me

literal_ids = encode(message, ())
framed = frame(message, ())

print("literal text as IDs:", literal_ids)
print("framed             :", framed, "| length", len(framed), "| negative items:", sum(item < 0 for item in framed))
print("unframed           :", repr(unframe(framed, ())), "| equals the message:", unframe(framed, ()) == message)
print("EOS_ID is in the vocabulary:", EOS_ID in vocabulary(()), "| smallest ordinary ID:", min(vocabulary(())))
print("frame of empty text:", frame("", ()), "-> unframed", repr(unframe(frame("", ()), ())))

# %% [markdown]
# **What to notice.** The literal label became five ordinary byte IDs. The control is the one extra item at the
# end, and it is the only negative number. Unframing returns the label untouched, because nothing ever compared
# the text with the string `"<eos>"`.

# %% [markdown]
# ## 11. What goes wrong with "cleanup by string replacement"
#
# A tempting shortcut is to mark the end with the *text* `<eos>` and strip it later with `.replace`. The cell
# shows that shortcut destroying a user's message, next to the framing API keeping it.
#
# **Predict first:** a user writes `print("<eos>") shows the marker`. What does the shortcut return?

# %%
user_message = 'print("<eos>") shows the marker'      # <- edit me

shortcut_stored = user_message + "<eos>"              # the shortcut: glue a text label on the end
shortcut_back = shortcut_stored.replace("<eos>", "")  # ... and strip every copy of the label afterwards
api_back = unframe(frame(user_message, rules), rules)

print("original          :", repr(user_message))
print("string shortcut   :", repr(shortcut_back), "| intact:", shortcut_back == user_message)
print("frame / unframe   :", repr(api_back), "| intact:", api_back == user_message)

# %% [markdown]
# **What to notice.** The shortcut deleted part of what the user wrote. The framing API cannot make that mistake:
# the control is an identity outside the text, not a spelling inside it.

# %% [markdown]
# ## 12. Malformed frames are rejected, not repaired
#
# The cell passes several wrong frames to `unframe` and prints the exception class for each.
#
# **Predict first:** `[-1, -1]` ends with the control. Is it accepted?

# %%
bad_frames = [                                # <- edit me
    ([], "empty list: no terminal control"),
    ([97, 98], "ordinary IDs with no control at the end"),
    ([EOS_ID, EOS_ID], "a second control inside the message part"),
    ([97, EOS_ID, 98, EOS_ID], "a control in the middle"),
    ([97, -1.0], "the float -1.0 at the end"),
    ([97, True], "a Boolean at the end"),
    ("ab", "a str"),
    ([195, EOS_ID], "a correct frame around bytes that are not text"),
]

for candidate, why in bad_frames:
    status, value = outcome(unframe, candidate, ())
    print(f"{str(candidate):<18} {why:<46} -> {status}: {value}")

# %% [markdown]
# **What to notice.** Each malformed frame raises. An embedded control is not skipped: after the final item is
# sliced off, the remaining `-1` reaches the ordinary decoder, which refuses negative IDs. The last row has a
# correct frame and fails later, at the text step.

# %% [markdown]
# ## 13. Why `-1` must not be used as an embedding row
#
# A language model looks up one row of a table per ID. In Python, index `-1` does not fail: it means "the last
# item". The cell uses a plain list as a stand-in for an embedding table to show the silent mix-up, then shows the
# explicit mapping the lesson recommends: give the control its own nonnegative row.
#
# **Predict first:** the table has one row per ordinary ID. Which row does index `-1` return?

# %%
table_rows = 256 + len(rules)                 # one row per ordinary ID of the trained model
embedding_table = [f"row {index}" for index in range(table_rows)]

print("ordinary IDs use rows 0 ..", table_rows - 1)
print("embedding_table[EOS_ID] ->", embedding_table[EOS_ID], " (no error: Python counted from the end)")

eos_row = table_rows                          # an explicitly reserved extra row, recorded with the model
model_rows = [eos_row if item == EOS_ID else item for item in frame("ca", rules)]
print("frame('ca', rules)      ->", frame("ca", rules))
print("rows the model would use ->", model_rows, "| table must have", table_rows + 1, "rows")

# %% [markdown]
# **What to notice.** Indexing with the raw control returned the row of the last learned token, with no error. The
# negative identity is an API demonstration; a real model needs a reserved nonnegative row and a record of that
# mapping in its checkpoint.

# %% [markdown]
# ## 14. The lesson's checkpoint, run here
#
# `examples.part6()` is the function behind the lesson's `--unit part6` command. It prints the seven lines the
# lesson records under "Observed output".

# %%
examples.part6()

# %% [markdown]
# **What to notice.** Each line is a case you ran above: the partial payload and its failure (cell 5), the literal
# label and its frame (cell 10), and the control refused by ordinary decoding (cell 7).

# %% [markdown]
# ## Try it
#
# 1. **Bytes first.** Predict the text of the IDs `[240, 159, 144, 153]` under an empty model, and what happens if
#    you decode them one ID at a time and join the *strings*. Run Answer 1.
# 2. **A literal `</w>`.** Predict its IDs, its frame and its round trip. Does it create any boundary? Run Answer 2.
# 3. **Classify four failures.** For the frame `[-1, -1]` and the ordinary sequences `[256]` (empty model), `[255]`
#    and `[True]`: name the exception class and the step. Run Answer 3.
# 4. **A stream of frames.** Three messages are framed and concatenated into one list. Predict how to cut the
#    list back into messages using only the control identity. Run Answer 4.

# %%
# Answer 1: join bytes, not strings
octopus_ids = [240, 159, 144, 153]
print("bytes joined, then decoded once:", ascii(decode(octopus_ids, ())), "| is the octopus:", decode(octopus_ids, ()) == "🐙")
per_id = [outcome(decode, [token_id], ())[0] for token_id in octopus_ids]
print("decoding one ID at a time      :", per_id)
lossy = "".join(decode_bytes([token_id], ()).decode("utf-8", errors="replace") for token_id in octopus_ids)
print("with errors='replace' per ID   :", ascii(lossy), "| is the octopus:", lossy == "🐙")

# %% [markdown]
# Each of the four bytes fails alone. Replacing each failure with U+FFFD produces four replacement characters and
# the original bytes are gone. Joining first and decoding once returns the single code point.

# %%
# Answer 2: the literal four characters </w>
marker = "</w>"
print("IDs  :", encode(marker, ()))
print("frame:", frame(marker, ()))
print("round trip:", decode(encode(marker, ()), ()) == marker, "| unframed:", repr(unframe(frame(marker, ()), ())))
print("number of control IDs in the plain encoding:", sum(item < 0 for item in encode(marker, ())))

# %% [markdown]
# `</w>` is four ordinary bytes and creates no boundary. In this builder only `EOS_ID` is a control, and only
# `frame` inserts it.

# %%
# Answer 3: four failures, with the step that raises
cases = [("unframe", unframe, [EOS_ID, EOS_ID]), ("decode", decode, [256]), ("decode", decode, [255]), ("decode", decode, [True])]
for name, function, sequence in cases:
    status, value = outcome(function, sequence, ())
    step = "text step" if status == "UnicodeDecodeError" else "ID / vocabulary step"
    print(f"{name}({sequence}, ()) -> {status} at the {step}: {value}")

# %% [markdown]
# Only `[255]` gets as far as UTF-8. The other three are stopped before any bytes are produced: a control inside a
# frame, an ID with no entry, and a Boolean.

# %%
# Answer 4: cut a stream of frames at the control identity
messages = ["cacao", "", "café <eos> 🐙"]                # <- edit me
stream = []
for text in messages:
    stream += frame(text, rules)
print("stream:", stream)

recovered, current = [], []
for item in stream:
    current.append(item)
    if item == EOS_ID:                        # compare identities, never decoded text
        recovered.append(unframe(current, rules))
        current = []
print("recovered:", ascii(recovered))
print("same messages:", recovered == messages, "| leftover items:", len(current))

# %% [markdown]
# The cut is made where an item *is* `EOS_ID`. The literal `<eos>` inside the third message is ordinary bytes, so
# it does not end that message. The empty message survives as a frame holding only the control.
#
# Back to the lesson: [Build a tokenizer in Python, part 6](../tutorial/00_tokenizer_build_6_decoding_and_controls.md).
