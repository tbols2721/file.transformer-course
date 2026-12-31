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
# # Prereq 036 workbench: files, schemas and data validation
#
# Companion to [lesson 036](../../prereq/lessons/04_python/036_files_and_data_validation.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the word that is encoded and the wrong encoding it is read with, the tokens sent through the two gates, the logged rows, the column header, the losses, the token ids, the CSV line, the broken files, and the timeout limit of the investigation. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. Every file is written inside one temporary folder, which the last cell removes.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and a working folder
#
# This cell loads the tools. The lesson's figures are drawn by `code/prereq_steps/figures/f036.py`; the cell loads that file by its path. Then it creates a new empty temporary folder and makes it the current working directory, so that every relative path in this notebook points inside it, exactly as each snippet of the lesson runs in an empty folder. `show(draw, ...)` draws one of the lesson's figures with your settings.
#
# **Say it aloud:** "change the working directory to TMP": from now on a relative path starts in the temporary folder.
#
# **Predict first:** the cell prints the names of the figure functions it found, and the number of files in the new folder. How many files?

# %%
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

START = Path.cwd()
script = START / ".." / ".." / "code" / "prereq_steps" / "figures" / "f036.py"
spec = importlib.util.spec_from_file_location("f036", script)
f036 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f036)

TMP = Path(tempfile.mkdtemp(prefix="pq036_"))
os.chdir(TMP)


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = Path(draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def write(name, text):
    """Write text to a file in the working folder, exactly as given, and return its path."""
    path = Path(name)
    path.write_text(text, encoding="utf-8", newline="")
    return path


drawers = [f036._text_bytes, f036._pipeline_gates, f036._csv_split, f036._dropped_rows, f036._uint8_wrap]
print([draw.__name__.strip("_") for draw in drawers])
print("files in the working folder:", len(list(Path(".").iterdir())))

# %% [markdown]
# **What to notice.** Five figure functions, and an empty working folder. `write(name, text)` is a helper used below to create each test file.

# %% [markdown]
# ## Step 1: a relative path depends on the working directory
#
# The cell builds a path, creates the file, and then asks whether it exists from two different working directories.
#
# **Say it aloud:** "the path data, slash, measurements dot csv": a location inside the folder data.
#
# **Predict first:** three answers to `exists()`: before the file is written, after it is written, and after the working directory changes to `data`.

# %%
path = Path("data") / "measurements.csv"        # <- edit me
print("as text:", path.as_posix(), "| absolute?", path.is_absolute(), "| exists?", path.exists())
path.parent.mkdir()
path.write_text("record_id,seconds\nr1,1.25\n", encoding="utf-8")
print("after writing, exists?", path.exists())
os.chdir(path.parent)
print("from inside the folder, the same path exists?", path.exists())
try:
    path.read_text(encoding="utf-8")
except FileNotFoundError as error:
    print("FileNotFoundError:", error.strerror, "| asked for:", Path(error.filename).as_posix())
os.chdir(TMP)
print("back in the first folder, exists?", path.exists())

# %% [markdown]
# **What to notice.** `False`, `True`, `False`, and `True` again after returning. The file never moved. A relative path is a route from the working directory, and the route changed its starting point.

# %% [markdown]
# ## Step 2: characters, code points, bytes, and the wrong encoding
#
# The cell encodes a word in UTF-8, shows each character's code point and bytes, and decodes the bytes with a second encoding. UTF-8 accepts Unicode scalar values: code points outside the surrogate range U+D800–U+DFFF. A Python string can contain a surrogate, so the cell also tries one and catches the encoding error. `chr` constructs a character from its code point; `0x` marks a hexadecimal integer. Then it draws the lesson's first figure for the same word.
#
# **Say it aloud:** "text dot encode U T F eight": turn the characters into bytes by the UTF-8 rule.
#
# **Predict first:** how many characters and how many bytes does `café` plus a newline have? What does the word look like when the bytes are read as Latin-1?

# %%
text = "café\n"              # <- edit me: try "naïve\n" or "ñ\n"
wrong = "latin-1"            # <- edit me: try "cp1252"
data = text.encode("utf-8")
print("characters:", len(text), "| bytes:", len(data), "|", data)
for character in text:
    print("  ", repr(character), "code point", ord(character), "-> bytes", list(character.encode("utf-8")))
print("decoded as UTF-8:", repr(data.decode("utf-8")))
print("decoded as", wrong + ":", repr(data.decode(wrong)), "(no error)")
try:
    text.encode("latin-1").decode("utf-8")
except UnicodeDecodeError as error:
    print("Latin-1 bytes read as UTF-8 ->", error)
show(f036._text_bytes, text=text, wrong_encoding=wrong)
surrogate = chr(0xD800)
try:
    surrogate.encode("utf-8")
except UnicodeEncodeError as error:
    print("surrogate", repr(surrogate), "->", type(error).__name__ + ":", error.reason)

# %% [markdown]
# **What to notice.** Five characters, six bytes: `é` has code point 233, which is above 127, and takes the two bytes 195 and 169. Read with the wrong encoding in one direction, the text comes back as `cafÃ©` with no error; in the other direction Python raises `UnicodeDecodeError`. In the figure the cross-hatched boxes are the wrong characters. The surrogate is a Python string of length one, but strict UTF-8 encoding rejects it.

# %% [markdown]
# ## Step 3: what each opening mode does to an existing file
#
# The cell opens one file with modes `x`, `x` again, `w` and `a`, and prints the file's content after each.
#
# **Say it aloud:** "open in mode w": write, emptying the file first. "open in mode x": create, and refuse if it exists.
#
# **Predict first:** what is the size of the file on disk immediately after mode `w` opens it, before anything is written?

# %%
log = Path("log.txt")
with log.open("x", encoding="utf-8") as stream:
    stream.write("first run: 3 records\n")
print("after x:", repr(log.read_text(encoding="utf-8")))
try:
    with log.open("x", encoding="utf-8") as stream:
        stream.write("second run\n")
except FileExistsError as error:
    print("x again -> FileExistsError:", error.strerror, "| content unchanged:", repr(log.read_text(encoding="utf-8")))
with log.open("w", encoding="utf-8") as stream:          # <- edit me: change "w" to "a" and predict
    print("mode w has opened; size on disk:", log.stat().st_size, "bytes")
    stream.write("second run\n")
print("after w:", repr(log.read_text(encoding="utf-8")))
print("the stream after its with block: closed =", stream.closed)

# %% [markdown]
# **What to notice.** Zero bytes. Mode `w` destroyed the first run's line when it opened the file. Mode `x` refused to touch it. After the `with` block the stream is closed. Closing is not an atomic transaction: an all-or-nothing update in which either every intended change takes effect or none do. Closing does not undo the truncation or earlier writes.

# %% [markdown]
# ## Step 4: two gates for one token
#
# The cell sends tokens through gate 1 (`float` parses the text) and gate 2 (the schema: finite and nonnegative), and draws the lesson's picture of the five stages.
#
# **Say it aloud:** "can this text be read as a float?" and then "is this float a finite, nonnegative duration?"
#
# **Predict first:** which of these tokens pass gate 1 and fail gate 2?

# %%
tokens = ["1.25", " 2.50 ", "1_000", "-0.5", "-1e-999", "nan", "inf", "1e999", "fast", "1,5", ""]     # <- edit me
for token in tokens:
    try:
        value = float(token)
    except ValueError as error:
        print(repr(token).ljust(9), "gate 1 rejects:", error)
        continue
    verdict = "accepted" if math.isfinite(value) and value >= 0 else "gate 2 rejects"
    print(repr(token).ljust(9), "parses to", repr(value).ljust(7), "|", verdict)
nan = float("nan")
print("nan < 0:", nan < 0, "| so a rule written only as 'reject if seconds < 0' accepts nan")
show(f036._pipeline_gates)

# %% [markdown]
# **What to notice.** `-0.5`, `nan`, `inf` and `1e999` all parse and are refused only by the schema. `1e999` contains nothing but digits and an exponent, and still becomes infinity. The negative decimal `-1e-999` instead rounds to `-0.0`: its magnitude is too small for a nonzero float here. This is underflow. The parsed float is finite and equals zero, so it passes. These rules constrain parsed floats; a rule about the exact decimal's sign needs an exact decimal or rational check before float conversion. `fast`, `1,5` and the empty string are refused by the parser. In the figure, each stage refuses only what it understands.

# %% [markdown]
# ## Step 5: drop silently, drop and record, or reject
#
# The cell computes a mean duration from six logged rows under two protocols.
#
# **Say it aloud:** "the mean of the four completed runs out of six is ten seconds."
#
# **Predict first:** both protocols print the same mean. What does the second one print that the first does not?

# %%
rows = [("r1", "12"), ("r2", "8"), ("r3", "timeout"), ("r4", "10"), ("r5", "timeout"), ("r6", "10")]   # <- edit me
values = []
for identifier, token in rows:
    try:
        values.append(float(token))
    except Exception:
        continue
print("silent drop: mean", sum(values) / len(values))

kept, excluded = [], []
for identifier, token in rows:
    try:
        kept.append(float(token))
    except ValueError:
        excluded.append((identifier, token, "not a number"))
print("recorded drop: mean of completed runs", sum(kept) / len(kept),
      "| read", len(rows), "| kept", len(kept), "| excluded", excluded,
      "| completed", Fraction(len(kept), len(rows)))

# %% [markdown]
# **What to notice.** The mean is 10.0 both times. Only the second line tells the reader that two of six runs are missing and that both were timeouts, which means both were long. The number 10.0 describes the runs that finished.

# %% [markdown]
# ## Step 6: a mislabeled column
#
# The cell writes a loss log whose header says the second column is the validation loss, and chooses the best epoch twice: by position, and by name after checking the header.
#
# **Say it aloud:** "the reader assumed the third column is the validation loss; the file says otherwise."
#
# **Predict first:** the validation loss is lowest at epoch 4. Which epoch does the reader by position choose?

# %%
header = "epoch,val_loss,train_loss"            # <- edit me: swap the two loss names and run again
write("losses.csv", header + "\n1,2.10,2.00\n2,1.70,1.50\n3,1.50,1.10\n4,1.45,0.80\n5,1.60,0.60\n6,1.80,0.50\n")

with Path("losses.csv").open("r", encoding="utf-8", newline="") as stream:
    rows = list(csv.reader(stream))[1:]
best = rows[0]
for row in rows:
    if float(row[2]) < float(best[2]):
        best = row
print("by position: epoch", best[0], "with 'validation loss'", best[2])

expected = ["epoch", "train_loss", "val_loss"]
with Path("losses.csv").open("r", encoding="utf-8", newline="") as stream:
    reader = csv.DictReader(stream)
    if reader.fieldnames != expected:
        print("header check: unexpected header", reader.fieldnames, "| expected", expected)
    rows = list(reader)
best = rows[0]
for row in rows:
    if float(row["val_loss"]) < float(best["val_loss"]):
        best = row
print("by name: epoch", best["epoch"], "with validation loss", best["val_loss"])

# %% [markdown]
# **What to notice.** By position the reader chooses epoch 6 and reports 0.50, which is the training loss of the most overfitted epoch. No exception, and every number is a legal float. The header comparison shows the disagreement in one line, and selecting by name gives epoch 4 with 1.45.

# %% [markdown]
# ## Step 7: one NaN among the losses
#
# The cell applies `min`, a best-so-far loop, and NumPy's mean to losses that contain one NaN, and then the check that finds it. In training, a checkpoint saves the model's learned parameters and any state needed to continue. The loop models when to save one; here it records only a step number, not a model.
#
# **Say it aloud:** "order comparisons and equality with NaN are false; inequality is true."
#
# **Predict first:** `min([0.9, nan, 0.4])` and `min([nan, 0.9, 0.4])`: the same values in two orders. Are the results the same?

# %%
losses = [0.9, float("nan"), 0.4, 0.6]          # <- edit me: move the nan to the front
print("min in two orders:", min([0.9, float("nan"), 0.4]), min([float("nan"), 0.9, 0.4]))
best, saved_at = math.inf, None
for step_number, loss in enumerate(losses):
    if loss < best:
        best, saved_at = loss, step_number
print("best-so-far loop: best", best, "| saved at step", saved_at)
array = np.array(losses)
print("np.mean:", np.mean(array), "| np.nanmean:", round(float(np.nanmean(array)), 6))
bad = np.flatnonzero(~np.isfinite(array))
print("the check: non-finite values at positions", bad.tolist())

# %% [markdown]
# **What to notice.** `0.4` and `nan`: the answer depends on the order. The loop reports 0.4 at step 2 and never mentions the NaN at step 1. The mean is `nan`. `np.nanmean` gives a number by leaving the NaN out, which changes the count from 4 to 3 and is a drop that must be recorded. The check names the position.

# %% [markdown]
# ## Step 8: a wrong dtype
#
# The cell compares integer predictions with labels read as text and narrows an existing integer array with `.astype(np.uint8)`. It contrasts this with constructors given an out-of-range Python integer, checks float32 spacing, and draws the sawtooth figure. `np.nextafter` finds the next representable float toward the second argument. `np.finfo(...).nmant` counts stored fraction bits; a normal value has one additional implicit leading bit.
#
# **Say it aloud:** "the text one is not equal to the number one." And: "the default narrowing array cast wraps ids above 255; the constructors tested here raise."
#
# **Predict first:** the accuracy with text labels; and the stored value of token id 300 in a `uint8`.

# %%
predictions = [1, 0, 1, 1]
labels_text = ["1", "0", "1", "0"]
hits = sum(1 for p, t in zip(predictions, labels_text) if p == t)
print("accuracy with text labels:", hits / len(predictions))
hits = sum(1 for p, t in zip(predictions, labels_text) if p == int(t))
print("accuracy with integer labels:", hits / len(predictions))

token_ids = np.array([5, 255, 256, 300, 50256])     # <- edit me
print("as uint8:", token_ids.astype(np.uint8).tolist(), "| by hand: 300 % 256 =", 300 % 256)
def to_uint8(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError("token IDs must have an integer dtype")
    if array.size == 0:
        raise ValueError("token IDs must be nonempty")
    if array.min() < 0 or array.max() > 255:
        raise ValueError("values do not fit in uint8 (0 to 255)")
    return array.astype(np.uint8)


for values in (token_ids, [1.5], [float("nan"), 300.0], [-1], np.array([], dtype=int), [0, 255]):
    try:
        print("checked cast:", repr(values), "->", to_uint8(values).tolist())
    except ValueError as error:
        print("checked cast:", repr(values), "-> rejected:", error)
for form in ("array constructor", "scalar constructor"):
    try:
        if form == "array constructor":
            np.array([300], dtype=np.uint8)
        else:
            np.uint8(300)
    except OverflowError as error:
        print(form + ":", type(error).__name__ + ":", error)
base = np.float32(2**24)
print("float32 significant bits:", np.finfo(np.float32).nmant + 1)
print("adjacent float32 values:", int(base), int(np.nextafter(base, np.float32(np.inf))))
print("16777217 as float32:", int(np.float32(16777217)))
show(f036._uint8_wrap, most=600, marked=300)        # <- edit me: marked=511

# %% [markdown]
# **What to notice.** Accuracy 0.0 with text labels and 0.75 after conversion: the first number measured the file format. Token 300 is stored as 44, which is `300 − 256`. The narrowing array cast did not raise; both constructors raised `OverflowError`. The operation matters as well as the dtype. Float32 has 23 stored fraction bits and an implicit leading 1 for normal values, giving 24 significant bits. At `2**24`, the last fraction bit has weight `2**24 * 2**(-23) = 2`, so adjacent values are 16777216 and 16777218. Their midpoint rounds to 16777216 here. In the figure the stored value follows the true id up to 255 and then starts again from 0.

# %% [markdown]
# ## Step 9: a comma inside quotation marks
#
# The cell splits one CSV line at commas and parses the same line with `csv.reader`, then draws the lesson's figure for that line.
#
# **Say it aloud:** "three fields: the ID, the name Lee comma Ana, and the number."
#
# **Predict first:** how many pieces does `split` give, and how many fields does `csv.reader` give?

# %%
line = 'r7,"Lee, Ana",2.5'                      # <- edit me: add a second quoted comma
print("split:     ", line.split(","), "->", len(line.split(",")))
print("csv.reader:", next(csv.reader([line])), "->", len(next(csv.reader([line]))))
text = 'record_id,note\r\nr1,"first line\nsecond line"\r\n'
reader = csv.reader(io.StringIO(text, newline=""))
for row in reader:
    print("record ending on line", reader.line_num, row)
show(f036._csv_split, line=line)
numeric_line = '1,2.5,"3"'
print("default fields:", next(csv.reader([numeric_line])))
print("QUOTE_NONNUMERIC fields:", next(csv.reader([numeric_line], quoting=csv.QUOTE_NONNUMERIC)))

# %% [markdown]
# **What to notice.** Four pieces against three fields. The second record of the small file ends on line 3: a quoted field contained a newline, so one record used two lines. Records and lines are different counts. With the default reader settings, the fields are strings. `QUOTE_NONNUMERIC` instead converts the unquoted fields to floats; the quoted `3` remains text.

# %% [markdown]
# ## Step 10: what DictReader gives for a short row, a long row and a blank line
#
# The cell reads a file with odd rows and prints each dictionary.
#
# **Say it aloud:** "row at the key seconds."
#
# **Predict first:** what is stored for the missing field of the short row? Under which key are the surplus fields of the long row stored?

# %%
write("rows.csv", "record_id,seconds\nr1,1.25\nr2\nr3,2.5,extra,more\n\nr4,0.5\n")     # <- edit me
with Path("rows.csv").open("r", encoding="utf-8", newline="") as stream:
    reader = csv.DictReader(stream)
    print("fieldnames:", reader.fieldnames)
    for record_number, row in enumerate(reader, start=2):
        print("record", record_number, "| line", reader.line_num, "|", row)

# %% [markdown]
# **What to notice.** The short row has `'seconds': None`. The long row has an extra key `None` holding `['extra', 'more']`. The blank line gave no record, so record 5 ends on line 6. `DictReader` raised nothing: a wrong field count is yours to detect. With these default settings the parsed fields are text; the missing-field marker is `None`, and surplus fields are collected in a list. Reader options such as `QUOTE_NONNUMERIC` can change field types.

# %% [markdown]
# ## Step 11: invalid CSV fixtures and their first rejection messages
#
# The cell defines the lesson's `read_measurements` and runs it on one good file and on a list of broken files, printing each rejection message.
#
# **Say it aloud:** "raise a value error whose message is: record, the record number, colon, duplicate ID."
#
# **Predict first:** which broken file produces a message with no record number in it?

# %%
def read_measurements(path):
    records = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["record_id", "seconds"]:
            raise ValueError("unexpected header")
        for record_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"record {record_number}: wrong field count")
            identifier = row["record_id"]
            if not identifier or identifier.strip() != identifier:
                raise ValueError(f"record {record_number}: invalid ID")
            if identifier in seen:
                raise ValueError(f"record {record_number}: duplicate ID")
            seconds = float(row["seconds"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"record {record_number}: invalid seconds")
            seen.add(identifier)
            records.append((identifier, seconds))
    if not records:
        raise ValueError("no measurements")
    return records


print("good file:", read_measurements(write("good.csv", "record_id,seconds\nr1,1.25\nr2,2.50\n")))
broken = [                                      # <- edit me: add a broken file of your own
    ("empty file", ""),
    ("header only", "record_id,seconds\n"),
    ("header order", "seconds,record_id\n1.25,r1\n"),
    ("missing field", "record_id,seconds\nr1,1.25\nr2\n"),
    ("surplus field", "record_id,seconds\nr1,1.25\nr2,2.50,9\n"),
    ("empty ID", "record_id,seconds\nr1,1.25\n,2.50\n"),
    ("ID with a space", "record_id,seconds\nr1,1.25\n r2,2.50\n"),
    ("duplicate ID", "record_id,seconds\nr1,1.25\nr2,2.50\nr1,3.00\n"),
    ("not a number", "record_id,seconds\nr1,1.25\nr2,fast\n"),
    ("nan", "record_id,seconds\nr1,1.25\nr2,nan\n"),
    ("too large", "record_id,seconds\nr1,1.25\nr2,1e999\n"),
    ("negative", "record_id,seconds\nr1,1.25\nr2,-0.5\n"),
]
for reason, text in broken:
    try:
        read_measurements(write("broken.csv", text))
        print(reason.ljust(16), "ACCEPTED")
    except ValueError as error:
        print(reason.ljust(16), "rejected:", error)

# %% [markdown]
# **What to notice.** No broken file is accepted. The empty file violates the nonempty-file, required-header and at-least-one-record rules; the header check rejects it first. It does not isolate a separate empty-file check. Header-only input passes the header check and reaches the record-count check. The token `fast` gives `could not convert string to float: 'fast'`: that message came from `float` itself and has no record number. `nan` and `1e999` parse and are refused by the finiteness rule. The validator checks parsed floats, so the underflow boundary from Step 4 applies here too.

# %% [markdown]
# ## Step 12: valid inputs, invalid total
#
# The cell adds two large finite floats, and then computes their mean by two other routes.
#
# **Say it aloud:** "each value is finite; their floating-point sum is not."
#
# **Predict first:** what is `1e308 + 1e308` in Python: an exception, or a value?

# %%
big = 1e308                                     # <- edit me: try 1e307
print("largest finite float:", sys.float_info.max)
print("finite?", math.isfinite(big), "| big + big =", big + big)
print("mean by exact fractions:", float((Fraction(big) + Fraction(big)) / 2), "| by halving first:", big / 2 + big / 2)
try:
    10**400 + 0.5
except OverflowError as error:
    print("huge integer plus float -> OverflowError:", error)
total = 0.0
for value in (0.1, 0.2, 0.3):
    total = total + value
print("0.1 + 0.2 + 0.3 one at a time:", total, "| math.fsum:", math.fsum([0.1, 0.2, 0.3]))

# %% [markdown]
# **What to notice.** A value: `inf`, with no exception. The mean of the two inputs is the finite number `1e+308`, reached by either other route. Overflow has two faces: a silent infinity, and `OverflowError` when a huge integer meets a float. The last line shows that the order and method of addition change the last digits.

# %% [markdown]
# ## Step 13: a round trip through JSON
#
# The cell writes a Python value as JSON text and reads it back.
#
# **Say it aloud:** "json dot dump s": value to text. "json dot load s": text to value.
#
# **Predict first:** is the value read back equal to the original? Which two parts changed type?

# %%
original = {"schema": 1, "shape": (2, 3), "counts": {1: "one", 2: "two"}, "ok": True, "note": None}   # <- edit me
text = json.dumps(original, sort_keys=True)
back = json.loads(text)
print(text)
print(back)
print("equal?", back == original, "| shape is now a", type(back["shape"]).__name__,
      "| keys are now", [type(key).__name__ for key in back["counts"]])
print("default writer:", json.dumps({"loss": float("nan")}))
try:
    json.dumps({"loss": float("nan")}, allow_nan=False)
except ValueError as error:
    print("allow_nan=False ->", error)

# %% [markdown]
# **What to notice.** Not equal. The tuple came back as a list, and the integer keys came back as strings. The default writer emits the word `NaN`, which is not JSON; with `allow_nan=False` the writer raises.

# %% [markdown]
# ## Step 14: the strict parser and invalid JSON fixtures
#
# The cell defines the lesson's two callbacks and `validate_payload`, shows what the default reader accepts, and runs `load_run` on a list of broken files, naming the stage that refused each.
#
# **Say it aloud:** "pass the function unique object as the object pairs hook": no parentheses, because the decoder will call it later.
#
# **Predict first:** `1e999` is a legal JSON number. Which stage refuses a file that contains it: the parser, a hook, or the schema?

# %%
def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def reject_constant(text):
    raise ValueError("nonstandard JSON number")


def validate_payload(payload):
    if type(payload) is not dict or set(payload) != {"schema", "durations"}:
        raise ValueError("unexpected payload fields")
    if type(payload["schema"]) is not int or payload["schema"] != 1:
        raise ValueError("unsupported schema version")
    durations = payload["durations"]
    if type(durations) is not list or not durations:
        raise ValueError("durations must be a nonempty list")
    for duration in durations:
        if type(duration) not in (int, float):
            raise ValueError("duration must be numeric")
        if duration < 0:
            raise ValueError("duration must be nonnegative")
        if type(duration) is float and not math.isfinite(duration):
            raise ValueError("duration must be finite")
    return durations


def load_run(path):
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream, object_pairs_hook=unique_object, parse_constant=reject_constant)
    return validate_payload(payload)


print("default reader:", json.loads('{"schema":1,"schema":2}'), json.loads('{"d":NaN}'), json.loads('{"d":1e999}'))
print("good file:", load_run(write("good.json", '{"durations": [1.25, 2.5], "schema": 1}')))
broken = [                                      # <- edit me: add a broken file of your own
    ("trailing comma", '{"schema": 1, "durations": [1.25, 2.5],}'),
    ("cut short", '{"schema": 1, "durations": [1.25'),
    ("duplicate key", '{"schema": 1, "durations": [1.25], "schema": 1}'),
    ("NaN constant", '{"schema": 1, "durations": [NaN]}'),
    ("extra field", '{"schema": 1, "durations": [1.25], "unit": "s"}'),
    ("schema is true", '{"schema": true, "durations": [1.25]}'),
    ("duration is true", '{"schema": 1, "durations": [true]}'),
    ("duration is text", '{"schema": 1, "durations": ["2.5"]}'),
    ("negative", '{"schema": 1, "durations": [-0.5]}'),
    ("too large", '{"schema": 1, "durations": [1e999]}'),
]
for reason, text in broken:
    try:
        load_run(write("broken.json", text))
        print(reason.ljust(17), "ACCEPTED")
    except ValueError as error:
        stage = "parser" if type(error) is json.JSONDecodeError else ("hook" if "JSON" in str(error) else "schema")
        print(reason.ljust(17), stage.ljust(6), "| rejected:", error)

# %% [markdown]
# **What to notice.** The default reader accepts all three doubtful texts: the repeated key keeps the last value, `NaN` becomes `nan`, `1e999` becomes `inf`. With the lesson's functions no broken file is accepted. Two are refused by the parser, two by the hooks, and the rest by the schema, including `1e999`: it is legal JSON, so only the check after parsing can refuse it.

# %% [markdown]
# ## Step 15: a checksum identifies bytes
#
# The cell writes four files and prints, for each, its size, the start of its SHA-256 digest, and whether its parsed records equal those of the first file.
#
# **Say it aloud:** "the 64-character fingerprint of exactly these bytes."
#
# **Predict first:** the second file has Windows line endings and the third writes `2.5` for `2.50`. Same digest as the first? Same records?

# %%
files = {                                       # <- edit me: add a file with one changed character
    "a.csv": b"record_id,seconds\nr1,1.25\nr2,2.50\n",
    "b_crlf.csv": b"record_id,seconds\r\nr1,1.25\r\nr2,2.50\r\n",
    "c_digits.csv": b"record_id,seconds\nr1,1.25\nr2,2.5\n",
    "d_changed.csv": b"record_id,seconds\nr1,1.25\nr2,2.51\n",
}
for name, content in files.items():
    Path(name).write_bytes(content)
reference = read_measurements(Path("a.csv"))
for name in files:
    digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    print(name.ljust(14), "bytes:", len(files[name]), "| sha256 starts:", digest[:12],
          "| same records as a.csv:", read_measurements(Path(name)) == reference)

# %% [markdown]
# **What to notice.** Four different digests. Files b and c differ from a in bytes and hold the same records; file d holds a different value. A digest answers "are these the same bytes?" and nothing else.

# %% [markdown]
# ## Step 16: a report that carries its own evidence
#
# The cell reads a file with one unusable row under the drop-and-record protocol and writes a JSON report with the source's checksum, the counts, the exclusion and the summary.
#
# **Say it aloud:** "the mean is one point five seconds, over three kept rows of four read."
#
# **Predict first:** compute by hand the total and the mean of the kept rows `1.25`, `2.50`, `0.75`.

# %%
source = write("measurements.csv", "record_id,seconds\nr1,1.25\nr2,2.50\nr3,timeout\nr4,0.75\n")   # <- edit me
kept, excluded = [], []
with source.open("r", encoding="utf-8", newline="") as stream:
    for record_number, row in enumerate(csv.DictReader(stream), start=2):
        try:
            kept.append(float(row["seconds"]))
        except ValueError:
            excluded.append({"record": record_number, "id": row["record_id"], "rule": "seconds is not a number"})
total = math.fsum(kept)
report = {
    "source_name": source.name,
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "unit": "seconds",
    "rows_read": len(kept) + len(excluded),
    "rows_kept": len(kept),
    "rows_excluded": excluded,
    "total": total,
    "mean": total / len(kept),
}
print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))

# %% [markdown]
# **What to notice.** Total 4.5, mean 1.5, over 3 of 4 rows; record 4 is listed with the rule that excluded it. A reader can recompute every number and can check that the file is the same one.

# %% [markdown]
# ## Step 17: the investigation: how far does a silent drop move the mean?
#
# The cell generates 2000 durations with a fixed seed, logs every run above a limit as `timeout`, drops those rows, and compares the mean of the rest with the true mean. It also computes a lower bound by counting each timeout at the limit and subtracting half a millionth of a second from each completed logged duration to allow for decimal rounding. The display rounds this bound; use a downward-rounded value for a guaranteed minimum. Then it draws the lesson's histogram for the same limit.
#
# **Say it aloud:** "the dropped rows are the longest runs, so the mean goes down."
#
# **Predict first:** at a limit of 30 seconds about 5 % of the rows are dropped. By what percentage does the mean move: about 5 %, less, or more?

# %%
limit = 30.0                                    # <- edit me: try 60.0 and 20.0
random.seed(20261208)
true_durations = [random.expovariate(1 / 10) for _ in range(2000)]
true_mean = math.fsum(true_durations) / len(true_durations)
logged = ["timeout" if d > limit else f"{d:.6f}" for d in true_durations]
kept, dropped = [], 0
for token in logged:
    try:
        kept.append(float(token))
    except ValueError:
        dropped = dropped + 1
mean_after_drop = math.fsum(kept) / len(kept)
half_unit = Fraction(1, 2_000_000)
completed_floor = sum(max(Fraction(0), Fraction(token) - half_unit)
                      for token in logged if token != "timeout")
lower_bound = float((completed_floor + dropped * Fraction(limit)) / len(logged))
print(f"true mean {true_mean:.3f} s | dropped {dropped} of {len(logged)} ({100 * dropped / len(logged):.1f} %)")
print(f"mean after silent drop {mean_after_drop:.3f} s ({100 * (mean_after_drop - true_mean) / true_mean:+.1f} %)")
print(f"lower bound with each timeout counted at the limit: {lower_bound:.3f} s")
show(f036._dropped_rows, limit=limit)

# %% [markdown]
# **What to notice.** More: 5.2 % of the rows are dropped and the mean falls by 16.2 %, from 10.184 s to 8.539 s. The lower bound, approximately 9.666 s (a safe minimum is 9.66 s), needs only the log and is much closer to the truth. In the figure the hatched bars are few and far to the right; their effect depends on both the fraction dropped and the difference between the dropped and kept means. Both groups must be nonempty for their means to be defined.
#
# To derive the weights, call the kept mean `k` and the dropped mean `d`. Each group sum is its count times its mean. The combined mean is therefore `(kept_count * k + dropped_count * d) / total_count`. Divide each term by `total_count`. Define `p = dropped_count / total_count`; since the counts add to `total_count`, the kept fraction is `1 - p`. Substitution gives `(1 - p) * k + p * d`. The change after dropping is `k - ((1 - p) * k + p * d) = k - k + p * k - p * d = p * (k - d)`.

# %% [markdown]
# ## Try it 1
#
# Encode `ü` in UTF-8 by hand. Its code point is 252. Write the two bytes as whole numbers, then run the cell.

# %%
character = "ü"
point = ord(character)
print("code point", point, "| binary", format(point, "b"))
print("bytes", list(character.encode("utf-8")), [format(byte, "08b") for byte in character.encode("utf-8")])
assert list(character.encode("utf-8")) == [195, 188]

# %% [markdown]
# **Worked answer.** 252 is above 127 and at most 2047, so two bytes with the pattern `110xxxxx 10xxxxxx`. `252 = 128 + 64 + 32 + 16 + 8 + 4`, which is `11111100`. Padded to eleven bits: `00011111100`. Split: `00011` and `111100`. First byte `11000011`, which is 195. Second byte `10111100`, which is `128 + 32 + 16 + 8 + 4 = 188`.

# %% [markdown]
# ## Try it 2
#
# The lesson's Checkpoint asks for four fixtures: a missing field, a duplicate ID, an invalid numeric token, and a non-finite value. For each file below, predict the message of `read_measurements`, then run the cell.

# %%
fixtures = [
    ("missing field", "record_id,seconds\nr1,1.25\nr2\nr3,0.5\n"),
    ("duplicate ID", "record_id,seconds\nr1,1.25\nr1,1.25\n"),
    ("invalid token", "record_id,seconds\nr1,1.25\nr2,2.5s\n"),
    ("non-finite", "record_id,seconds\nr1,-inf\n"),
]
messages = []
for reason, text in fixtures:
    try:
        read_measurements(write("fixture.csv", text))
        messages.append("accepted")
    except ValueError as error:
        messages.append(str(error))
    print(reason.ljust(14), "->", messages[-1])
assert messages[0] == "record 3: wrong field count" and messages[1] == "record 3: duplicate ID"

# %% [markdown]
# **Worked answer.** Missing field: `record 3: wrong field count`; the reader stops there and never looks at `r3`. Duplicate ID: `record 3: duplicate ID`; an exact repeat of a row is still a duplicate, because the rule is about the ID. Invalid token: `could not convert string to float: '2.5s'`, raised by `float`, with no record number. Non-finite: `record 2: invalid seconds`; `-inf` parses, and the finiteness test refuses it before the sign test is evaluated.

# %% [markdown]
# ## Try it 3
#
# The check below is meant to accept only probabilities, numbers from 0 to 1. Find a float it accepts wrongly, then repair it.

# %%
def check_probability_flawed(p):
    if p < 0 or p > 1:
        raise ValueError("not a probability")
    return p


def check_probability(p):
    if not math.isfinite(p) or p < 0 or p > 1:
        raise ValueError("not a probability")
    return p


print("flawed accepts nan:", check_probability_flawed(float("nan")))
try:
    check_probability(float("nan"))
except ValueError as error:
    print("repaired rejects nan:", error)
assert check_probability(0.25) == 0.25

# %% [markdown]
# **Worked answer.** NaN. `nan < 0` is false and `nan > 1` is false, so the flawed check raises nothing and returns NaN. Infinity is caught by `p > 1`, so NaN is the only float that slips through. The repair adds finiteness and chooses to check it first; placing it after the two range tests also rejects NaN. A different repair that also works is to state the rule positively: `if not (0 <= p <= 1): raise ValueError("not a probability")`, because `0 <= nan` is false.

# %% [markdown]
# ## Try it 4
#
# Two lists of example IDs are given. Write the check that a training split and a test split share no ID, and report how many are shared.

# %%
train_ids = ["ex" + str(number) for number in range(0, 60)]
test_ids = ["ex" + str(number) for number in range(55, 75)]
shared = sorted(set(train_ids) & set(test_ids))
print("shared:", len(shared), shared)
print("fraction of the test split that is also in train:", Fraction(len(shared), len(test_ids)))
assert len(shared) == 5

# %% [markdown]
# **Worked answer.** The training IDs run from ex0 to ex59 and the test IDs from ex55 to ex74, so ex55 to ex59 are in both: five IDs, a quarter of the test split. A model that memorised the training set would get those five right for the wrong reason. The check is one set intersection; it belongs before any evaluation number is computed.

# %% [markdown]
# ## Try it 5
#
# Five runs are logged with a limit of 20 seconds: `4`, `6`, `timeout`, `10`, `timeout`. By hand, compute the mean after a silent drop and the lower bound with each timeout counted at the limit. Then run the cell.

# %%
logged = ["4", "6", "timeout", "10", "timeout"]
limit = 20.0
kept = []
for token in logged:
    try:
        kept.append(float(token))
    except ValueError:
        pass
dropped = len(logged) - len(kept)
print("mean after silent drop:", sum(kept) / len(kept), "| over", len(kept), "of", len(logged))
print("lower bound:", (sum(kept) + dropped * limit) / len(logged))
assert (sum(kept) + dropped * limit) / len(logged) == 12.0

# %% [markdown]
# **Worked answer.** Kept: 4, 6, 10. Sum 20, count 3, mean `20 / 3`, about 6.67. Lower bound: `(20 + 2 × 20) / 5 = 60 / 5 = 12`. The true mean of all five runs is at least 12 seconds, almost twice the silently dropped mean. (`pass` is a statement that does nothing; here it makes the handler skip the row.)

# %% [markdown]
# ## Clean up
#
# The cell returns to the folder the notebook started in and removes the temporary folder.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
os.chdir(START)
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/036_files_and_data_validation.md) and work its "More practice, fully worked" section on paper.
