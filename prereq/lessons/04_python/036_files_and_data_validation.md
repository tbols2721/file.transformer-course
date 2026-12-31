# 036 Files, schemas, and reproducible data validation

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each statement aloud, how to think about it, a trace by hand of what the interpreter does with no step skipped, the same thing in Python line by line, and a picture. In a Python lesson "by hand" means that you play the interpreter on paper: which line runs next, what each name holds, what the file contains. Run every snippet yourself. Each snippet is a complete program: paste it into a new file in an empty folder, run it, and compare your output with the output printed under it. Every snippet creates the files it needs inside the folder it runs in, and reads nothing else. Use a fresh empty folder for each snippet: these added programs leave their files behind, and a repeated run can overwrite them or fail because they exist. The validation examples show invalid fixtures and their first rejection messages. Some fixtures violate several rules; a rejection does not prove that every violated rule was checked.

## Prerequisites

Complete lessons 031–035. You need dictionaries, sets, functions, exceptions, and the basic purpose of a with block. All examples below create their own files inside TemporaryDirectory and remove them afterward. They do not read or overwrite your datasets. Predict the output and the rejected cases before executing each block independently.

**A correction to the text above.** The sentence "All examples below create their own files inside TemporaryDirectory and remove them afterward" describes the original examples only. The added step-by-step snippets write directly into their current working directory without cleanup. Run each in its own fresh empty folder, as the introduction specifies.

## Learning goals

Distinguish a path from an open file and text from bytes. Use context managers to close files, parse CSV and JSON through their standard libraries, and enforce a small explicit schema. Separate parsing, validation, transformation, and reporting. Record enough provenance to state exactly what a reproducible result covers without claiming that serialization or a checksum proves scientific validity.

## A path identifies a location; an open file is a resource

`pathlib.Path` represents a filesystem path. `Path("data") / "measurements.csv"` joins path components; this use of `/` is a path operation, not numeric division. A relative path is interpreted relative to the process's current working directory. It is not automatically relative to the Python source file. A path object does not itself prove a file exists or keep that file open.

Opening a file produces a stream, an object supporting reading or writing. **Text** consists of characters; **bytes** are integer-valued storage units. An **encoding**, here UTF-8, determines how text is represented as bytes. State the encoding explicitly when a dataset contract requires it. Text-mode newline processing is another transformation, so distinguish exact byte preservation from obtaining the same decoded text.

`with path.open(...) as stream:` opens a resource, binds the resulting stream to a name, and closes it when the block ends, including on the usual exception path. Mode `"r"` reads an existing file; `"w"` creates or truncates a file; `"x"` creates a new file and rejects an existing destination. Choose a mode deliberately. A context manager closes a file; it does not undo completed writes or make them an atomic transaction.

`TemporaryDirectory` creates a disposable directory and removes it when its with block ends. The returned directory name is text, which Path turns into a path object. In this first block, `"x"` is safe because the destination is new inside that directory. The string escape `\n` represents a newline character.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "note.txt"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("three records\n")
    with path.open("r", encoding="utf-8") as stream:
        text = stream.read()
    print(text.rstrip("\n"))
    print(stream.closed)
    print(path.name)
```

Expect `three records`, `True`, and `note.txt`. `read()` returns the remaining text. The string method `rstrip("\n")` returns a new string with trailing newline characters removed for this display. `closed` is a Boolean attribute, and `name` is the final path component. Neither property call needs parentheses. These path-opening operations follow the [Path.open documentation](https://docs.python.org/3.14/library/pathlib.html#pathlib.Path.open).

### Step by step: a path, the bytes behind text, the opening modes, and what `with` closes

This part takes the section above one idea at a time: what a `Path` object is and what it is not; how text becomes bytes and back; what each opening mode does to an existing file; and the lesson's own block, traced line by line.

**How to think about it.** An **atomic transaction** makes an update all-or-nothing: either all intended changes take effect, or none do. Closing a stream releases the open file resource; it does not undo writes. If a program writes one line and fails before the next, `with` closes the stream but can leave the first line in the file. That is a partial update, not an atomic one. The opening section states this limit; the mode examples below show why closing cannot restore old content.

#### Idea 1: a path describes a location and proves nothing about it

**Say it aloud.** Read `Path("data") / "measurements.csv"` as "the path data, slash, measurements dot csv". By meaning: "the location named measurements.csv inside the folder named data." Do not read the `/` as "divided by". Read `path.exists()` as "path dot exists": "ask the operating system, now, whether something is at that location". Read `path.name` as "path dot name": the last component, with no parentheses, because it is a stored attribute and not an action.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A `Path` is a small object that holds the components of a location: here `data` and `measurements.csv`. It is made from text. Creating it does not touch the disk.
2. *Is it absolute or relative?* An absolute path starts from the root of the filesystem and means the same location from anywhere. A relative path is a route from a starting folder.
3. *Relative to what?* To the **current working directory** of the running process: the folder the process is "in". It is usually the folder from which you started Python. It is not the folder that contains the `.py` file, unless those happen to be the same. The documentation of `open` says the file argument gives "the pathname (absolute or relative to the current working directory) of the file to be opened" ([built-in functions, open](https://docs.python.org/3.13/library/functions.html#open)).
4. *What would break it?* The working directory changing; the file being moved; a spelling difference in one component.
5. *What is it not saying?* A `Path` does not say the file exists, does not hold the file's content, and does not keep the file open. `exists()` answers for one moment only.

The `/` between path components is defined by `pathlib`: "The slash operator helps create child paths" ([pathlib documentation, Operators](https://docs.python.org/3.13/library/pathlib.html#operators)).

**In Python, line by line.** `as_posix()` returns the path as text with forward slashes on every operating system, so the output is the same on Windows, macOS and Linux. `os.chdir(folder)` changes the current working directory.

<!-- run:036-01 -->
```python
import os
from pathlib import Path

path = Path("data") / "measurements.csv"
print("1. the path as text:", path.as_posix())
print("2. final component:", path.name, "| suffix:", path.suffix, "| parent:", path.parent.as_posix())
print("3. is it absolute?", path.is_absolute())
print("4. does the file exist?", path.exists())

Path("data").mkdir()
path.write_text("record_id,seconds\nr1,1.25\n", encoding="utf-8")
print("5. after writing, does it exist?", path.exists())
print("6. relative means relative to the working folder:", (Path.cwd() / path) == path.resolve())

os.chdir("data")
print("7. after changing the working folder, does the same path exist?", path.exists())
try:
    path.read_text(encoding="utf-8")
except FileNotFoundError as error:
    print("8. FileNotFoundError:", error.strerror, "| path asked for:", Path(error.filename).as_posix())
print("9. the file is found as:", Path("measurements.csv").exists())
```
<!-- out:036-01 -->
```text
1. the path as text: data/measurements.csv
2. final component: measurements.csv | suffix: .csv | parent: data
3. is it absolute? False
4. does the file exist? False
5. after writing, does it exist? True
6. relative means relative to the working folder: True
7. after changing the working folder, does the same path exist? False
8. FileNotFoundError: No such file or directory | path asked for: data/measurements.csv
9. the file is found as: True
```

1. Line 4 builds the path object from two components. No file or folder is created.
2. Line 5 prints the path as text: `data/measurements.csv`.
3. Line 6 prints three attributes: `name` is the final component, `suffix` is the part of the name from the last dot, `parent` is the path without its final component.
4. Line 7: `is_absolute()` is `False`. The path does not start at the root.
5. Line 8: `exists()` is `False`. The object existed since line 4; the file does not exist.
6. Line 10 creates the folder `data`. Line 11 creates the file with two lines of text. `write_text` opens the file, writes, and closes it.
7. Line 12: `exists()` is now `True`. The same path object gives a different answer, because the disk changed.
8. Line 13 shows what "relative" means. `Path.cwd()` is the current working directory. Joining it with this relative path gives the same path as `path.resolve()`. The latter makes a path absolute, resolves symbolic links (filesystem entries that point to other paths), and removes `..` components. Here the snippet created ordinary entries and used no `..`, so output 6 is `True`. Do not generalize this equality to paths containing links or `..`; `path.absolute()` makes a path absolute without those extra steps ([pathlib](https://docs.python.org/3.13/library/pathlib.html#pathlib.Path.resolve)).
9. Line 15 changes the working directory to the folder `data`.
10. Line 16: `exists()` is `False` again. Nothing was deleted. The route "data, then measurements.csv" now starts inside `data`, where there is no second folder called `data`.
11. Lines 17 to 20: reading through the path raises `FileNotFoundError`. The handler prints the operating system's message and the path that was asked for.
12. Line 21: from the new working directory the file is reached as `measurements.csv`. Output 9 is `True`.

**By hand, every step.** Resolve the relative path twice. Call the folder the snippet starts in `W`.

1. Working directory `W`. Path `data/measurements.csv`. Rule: location = working directory, then each component in order. Location: `W/data/measurements.csv`.
2. Line 11 created exactly `W/data/measurements.csv`. The locations are the same. `exists()` is true.
3. After line 15 the working directory is `W/data`.
4. Same path, new start. Location: `W/data/data/measurements.csv`.
5. Is there a folder `W/data/data`? No. `exists()` is false, and opening raises `FileNotFoundError`.
6. Path `measurements.csv` from `W/data`: location `W/data/measurements.csv`. That file exists.
7. Check by a different route: outputs 5, 7 and 9 are `True`, `False`, `True`, as the three resolutions predict.

**Common mistake.** Writing a relative path in a script and assuming it is relative to the script. The run above shows the failure with its real message: the same `Path` object stops working when the working directory changes, and the error is `FileNotFoundError: No such file or directory`. On a cluster this appears when a job is started from a different folder than on the laptop. A worse form has no error at all: a relative *output* path writes results into whatever folder the process happens to be in, and the next run from another folder cannot find them. How to notice: print `Path.cwd()` and `path.resolve()` at the start of the program. The repair: build paths from one stated root, passed in as an argument or taken from the script's own location, and print the resolved form in the log.

#### Idea 2: text is characters, a file holds bytes, and the encoding is the rule between them

**Hexadecimal** means base sixteen: digits `0`–`9`, then `A`, `B`, `C`, `D`, `E`, `F` for ten through fifteen. Lowercase letters mean the same values. For two digits, multiply the first value by sixteen and add the second: `00` is zero and `FF` is `15 × 16 + 15 = 255`. Two hexadecimal digits can therefore describe one byte.

**Say it aloud.** Read `text.encode("utf-8")` as "text dot encode, U T F eight": "turn these characters into bytes by the UTF-8 rule". Read `data.decode("utf-8")` as the reverse: "turn these bytes into characters by the UTF-8 rule". Read `b'caf\xc3\xa9\n'` as "the bytes c, a, f, hex C3, hex A9, newline". The `b` in front marks a bytes value. `\xc3` is one byte written with two hexadecimal digits. Do not say "the file contains the letter é". The file contains the two bytes 195 and 169, and "é" is what one particular rule makes of them.

**How to think about it.** Ask these questions in order.

1. *What kind of object do I hold?* A `str` is a sequence of characters. Each character has a number called its **code point**; `ord("é")` is 233. A `bytes` value is a sequence of whole numbers from 0 to 255. The Unicode HOWTO: "a Unicode string is a sequence of code points", and "The rules for translating a Unicode string into a sequence of bytes are called a character encoding" ([Unicode HOWTO](https://docs.python.org/3.13/howto/unicode.html#encodings)).
2. *Which rule connects them here?* UTF-8 encodes **Unicode scalar values**: code points from U+0000 through U+10FFFF except U+D800 through U+DFFF. The `U+` prefix introduces a code point written in hexadecimal. The excluded range contains **surrogate code points**, reserved for the UTF-16 encoding; Python strings can contain them, but standard UTF-8 cannot encode them. A scalar value below 128 uses one byte equal to its value. Any other scalar value uses two, three, or four bytes. The HOWTO's short rule needs this restriction: [RFC 3629, section 3](https://www.rfc-editor.org/rfc/rfc3629) explicitly excludes the surrogate range.
3. *Who chooses the rule when a file is opened in text mode?* You, with `encoding="utf-8"`. If you say nothing, the documentation of `open` warns: "The default encoding is platform dependent". The same program can then read the same file differently on two machines.
4. *What happens with the wrong rule?* One of two things. The bytes are not legal under the rule, and Python raises `UnicodeDecodeError`. Or the bytes are legal under the wrong rule, and Python returns wrong characters with no error. The second case is the dangerous one.
5. *What is it not saying?* The example files below contain no encoding declaration, so their encoding must come from the dataset contract. Other formats can carry that information inside the file. For example, XML can begin with `<?xml version="1.0" encoding="iso-8859-1"?>`; its format-aware parser reads that declaration. This does not make an ordinary text-mode `open` detect the encoding for you. See [XML 1.0, section 4.3.3](https://www.w3.org/TR/2008/REC-xml-20081126/#charencoding).

**By hand, every step.** Encode the character `é` in UTF-8. Binary notation is needed: a byte is eight **bits**, each 0 or 1, with place values 128, 64, 32, 16, 8, 4, 2, 1 from left to right.

1. Code point of `é`: 233. (Given by the Unicode standard; `ord("é")` returns it.)
2. Is 233 below 128? No. So one byte is not enough. (First UTF-8 rule.)
3. Code points from 128 to 2047 use two bytes with the pattern `110xxxxx 10xxxxxx`, where the eleven `x` positions hold the code point in binary. (This table is in the UTF-8 specification, RFC 3629, section 3; hexadecimal 80 to 7FF is 128 to 2047.)
4. Write 233 in binary. `233 = 128 + 64 + 32 + 8 + 1`. Places: 128 yes, 64 yes, 32 yes, 16 no, 8 yes, 4 no, 2 no, 1 yes. Eight bits: `11101001`.
5. Pad on the left to eleven bits: `00011101001`. (Leading zeros do not change the value.)
6. Split into the first five bits and the last six: `00011` and `101001`.
7. First byte: `110` followed by `00011` is `11000011`. Its value: `128 + 64 + 2 + 1 = 195`. Split into four-bit groups: `1100 0011`. The first is `8 + 4 = 12`, written `C`; the second is `3`. Thus hexadecimal `C3` means `12 × 16 + 3 = 195`.
8. Second byte: `10` followed by `101001` is `10101001`. Its value: `128 + 32 + 8 + 1 = 169`. Split into `1010 1001`. The first group is `8 + 2 = 10`, written `A`; the second is `8 + 1 = 9`. Thus hexadecimal `A9` means `10 × 16 + 9 = 169`.
9. Result: `é` is stored as the two bytes 195 and 169.
10. Check by a different route: the snippet's line for `'é'` prints `code point 233 -> bytes [195, 169]`, and the bytes value shows `\xc3\xa9`.

Now decode those two bytes with the wrong rule, Latin-1. Latin-1 is an encoding in which every byte is one character, and the character's code point equals the byte value.

1. Byte 195 becomes the character with code point 195, which is `Ã`.
2. Byte 169 becomes the character with code point 169, which is `©`.
3. Every byte value from 0 to 255 is legal in Latin-1, so no error can occur. The text reads `cafÃ©`.

**In Python, line by line.** Plain Python. `ord(character)` returns the code point of a one-character string. `list(data)` shows the bytes as whole numbers. `repr(x)` returns a printable representation: for these strings it shows quotation marks and escapes such as `\n`, so a newline can be seen without starting a new output line.

<!-- run:036-02 -->
```python
from pathlib import Path

text = "café\n"
data = text.encode("utf-8")
print("1. characters:", len(text), "| bytes:", len(data))
print("2. the bytes:", data)
print("3. as whole numbers:", list(data))
for character in text:
    print("   ", repr(character), "code point", ord(character), "-> bytes", list(character.encode("utf-8")))

path = Path("word.txt")
with path.open("x", encoding="utf-8", newline="\n") as stream:
    stream.write(text)
print("4. bytes on disk:", path.read_bytes())

with path.open("r", encoding="utf-8") as stream:
    print("5. decoded as UTF-8:  ", repr(stream.read()))
with path.open("r", encoding="latin-1") as stream:
    print("6. decoded as Latin-1:", repr(stream.read()), "(no error, wrong text)")

Path("latin.txt").write_bytes("café\n".encode("latin-1"))
print("7. the Latin-1 file holds:", Path("latin.txt").read_bytes())
try:
    Path("latin.txt").read_text(encoding="utf-8")
except UnicodeDecodeError as error:
    print("8. UnicodeDecodeError:", error)
```
<!-- out:036-02 -->
```text
1. characters: 5 | bytes: 6
2. the bytes: b'caf\xc3\xa9\n'
3. as whole numbers: [99, 97, 102, 195, 169, 10]
    'c' code point 99 -> bytes [99]
    'a' code point 97 -> bytes [97]
    'f' code point 102 -> bytes [102]
    'é' code point 233 -> bytes [195, 169]
    '\n' code point 10 -> bytes [10]
4. bytes on disk: b'caf\xc3\xa9\n'
5. decoded as UTF-8:   'café\n'
6. decoded as Latin-1: 'cafÃ©\n' (no error, wrong text)
7. the Latin-1 file holds: b'caf\xe9\n'
8. UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 3: invalid continuation byte
```

1. Line 3 binds `text` to five characters: c, a, f, é and the newline character.
2. Line 4 encodes it. Line 5 prints the two lengths: 5 characters, 6 bytes. They differ because one character needs two bytes.
3. Lines 6 and 7 print the bytes in two notations: as a bytes literal and as whole numbers.
4. Lines 8 and 9 loop over the characters and print each code point and its bytes. Four characters have code points below 128 and are stored as one byte equal to the code point. `é` is stored as `[195, 169]`.
5. Lines 11 to 13 write the text to a file with an explicit encoding. Mode `"x"` creates a new file. `newline="\n"` asks that the newline character be written as it is, with no translation.
6. Line 14 reads the file as bytes, with no decoding: the six bytes of line 6.
7. Lines 16 and 17 read with the right rule. Output 5 is the original text.
8. Lines 18 and 19 read the same file with Latin-1. Output 6 is `'cafÃ©\n'`. No exception. The word is wrong, the length is wrong (6 characters), and the program continues.
9. Line 21 writes a second file whose bytes are the Latin-1 encoding of the word. Line 22 shows them: `é` is the single byte hexadecimal E9, which is 233.
10. Lines 23 to 26 read that file as UTF-8. This time the bytes are not legal UTF-8, and Python raises `UnicodeDecodeError`. The message names the codec, the byte `0xe9`, its position 3, and the reason: `invalid continuation byte`. In binary, E9 is `11101001`, which starts with `1110`: under UTF-8 that announces a three-byte character, and the next byte, the newline `00001010`, does not start with `10`.

**In Python, line by line.** A string can exist even when UTF-8 cannot encode it. `0x` starts a hexadecimal integer in Python; `chr(point)` constructs the one-character string for a code point, reversing `ord`. Predict whether this surrogate produces bytes.

<!-- run:036-27 -->
```python
point = 0xD800
text = chr(point)
print("code point:", point, "| string:", repr(text), "| length:", len(text))
try:
    text.encode("utf-8")
except UnicodeEncodeError as error:
    print(type(error).__name__ + ":", error.reason)
```
<!-- out:036-27 -->
```text
code point: 55296 | string: '\ud800' | length: 1
UnicodeEncodeError: surrogates not allowed
```

Line 1 sets the code point to `13 × 4096 + 8 × 256 = 55296`. Line 2 creates the string. Line 3 uses `repr` to show its escape without trying to print the surrogate itself. Lines 4–7 attempt encoding and print the exception's type and reason. The string exists and has length one, but produces no UTF-8 bytes.

**Picture.** Look first at the striped boxes. The top row is the text, one box per character. The second row is each character's code point. The third row is the bytes on disk, with each byte's value in decimal and in hexadecimal; the single character `é` (code point 233) sits above two bytes, 195 and 169. The solid arrow marked "encode" is what writing does. The dashed arrow marked "decode with the wrong encoding" leads to the bottom row: the same six bytes read as Latin-1. Its two cross-hatched boxes hold `Ã` and `©`: wrong characters, and no error was raised. The unhatched boxes are the same in every row, because code points below 128 are stored as one byte with the same value in both encodings. Conclude: a file of plain English letters hides an encoding mistake completely, and the first accented letter, emoji or non-Latin script exposes it.

![Four rows of boxes for the text café and a newline: characters, code points, six UTF-8 bytes, and the wrong characters produced by decoding the same bytes as Latin-1](../../figures/036_text_bytes.png)

**Common mistake.** Opening a text file without `encoding=`. The read succeeds on your machine, where the default is UTF-8, and on another machine with a different default it produces text like output 6 above, `cafÃ©`, with no error. In a dataset this becomes a class label that no longer matches (`"café" != "cafÃ©"`), a token sequence that the tokenizer never saw in training, or a string length that is off by one per accented letter. How to notice: characters such as `Ã`, `Â` or `â€` in text that should not contain them. The repair: state the encoding in every text-mode `open`, and state it in the dataset's contract.

#### Idea 3: the opening mode decides what happens to an existing file

**Say it aloud.** Read `with path.open("x", encoding="utf-8") as stream:` as "with path dot open in mode x, encoding U T F eight, as stream". By meaning, in the lesson's words: "open this resource for the block and close it when leaving." Say the modes as their effect: `"r"` is "read an existing file"; `"w"` is "write, emptying the file first"; `"x"` is "create, and refuse if it exists"; `"a"` is "append to the end".

**How to think about it.** Before every `open`, ask these questions in order.

1. *Must the file already exist?* For `"r"`, yes; otherwise `FileNotFoundError`.
2. *What happens if it already exists?* `"r"` reads it. `"w"` destroys its content at the moment of opening, before any `write`. `"x"` raises `FileExistsError` and leaves it alone. `"a"` keeps it and adds to its end. The documentation lists them: `'w'` is "open for writing, truncating the file first"; `'x'` is "open for exclusive creation, failing if the file already exists"; `'a'` is "open for writing, appending to the end of file if it exists" ([built-in functions, open](https://docs.python.org/3.13/library/functions.html#open)).
3. *What does `with` add?* The stream is closed when the block is left, by normal completion or by an exception. The tutorial: "It is good practice to use the `with` keyword when dealing with file objects. The advantage is that the file is properly closed after its suite finishes, even if an exception is raised at some point" ([Python tutorial, section 7.2](https://docs.python.org/3.13/tutorial/inputoutput.html#reading-and-writing-files)). It is the `try`/`finally` of lesson 035, written for you.
4. *What does `with` not do?* It does not undo writes that were completed before an exception. It does not restore content that mode `"w"` truncated.
5. *What is the stream after the block?* A closed stream. The name still exists; reading from it raises `ValueError`.

**In Python, line by line.** One file, opened in each mode in turn. `path.stat().st_size` is the size of the file on disk in bytes.

<!-- run:036-03 -->
```python
from pathlib import Path

path = Path("log.txt")

try:
    with path.open("r", encoding="utf-8") as stream:
        stream.read()
except FileNotFoundError as error:
    print("1. mode r, file missing -> FileNotFoundError:", error.strerror)

with path.open("x", encoding="utf-8") as stream:
    stream.write("first run: 3 records\n")
print("2. mode x created the file:", repr(path.read_text(encoding="utf-8")))

try:
    with path.open("x", encoding="utf-8") as stream:
        stream.write("second run\n")
except FileExistsError as error:
    print("3. mode x, file present -> FileExistsError:", error.strerror)
print("4. the file is unchanged:", repr(path.read_text(encoding="utf-8")))

with path.open("w", encoding="utf-8") as stream:
    print("5. mode w has opened; size on disk is now", path.stat().st_size, "bytes")
    stream.write("second run\n")
print("6. after mode w:", repr(path.read_text(encoding="utf-8")))

with path.open("a", encoding="utf-8") as stream:
    stream.write("third run\n")
print("7. after mode a:", repr(path.read_text(encoding="utf-8")))

try:
    with path.open("r", encoding="utf-8") as stream:
        first = stream.readline()
        raise ValueError("simulated failure while the file is open")
except ValueError:
    print("8. after an exception inside the with block, closed is", stream.closed)
try:
    stream.read()
except ValueError as error:
    print("9. reading a closed stream -> ValueError:", error)
```
<!-- out:036-03 -->
```text
1. mode r, file missing -> FileNotFoundError: No such file or directory
2. mode x created the file: 'first run: 3 records\n'
3. mode x, file present -> FileExistsError: File exists
4. the file is unchanged: 'first run: 3 records\n'
5. mode w has opened; size on disk is now 0 bytes
6. after mode w: 'second run\n'
7. after mode a: 'second run\nthird run\n'
8. after an exception inside the with block, closed is True
9. reading a closed stream -> ValueError: I/O operation on closed file.
```

1. Lines 5 to 9: mode `"r"` on a file that does not exist raises `FileNotFoundError`.
2. Lines 11 to 13: mode `"x"` creates the file and writes one line. Output 2 shows the content.
3. Lines 15 to 19: mode `"x"` again. The file exists, so `open` raises `FileExistsError` before anything is written.
4. Line 20: the content is unchanged. Mode `"x"` cannot overwrite earlier results.
5. Line 22 opens in mode `"w"`. Line 23, the first line inside the block, runs before any `write` and prints the size on disk: 0 bytes. The earlier content is already gone.
6. Line 24 writes the new line. Line 25 shows that only the new line remains.
7. Lines 27 to 29: mode `"a"` adds a line after the existing one.
8. Lines 31 to 36: a `with` block that reads one line and then raises. The handler prints `stream.closed`: `True`. The exception left the block, and the file was closed on the way out.
9. Lines 37 to 40: reading the closed stream raises `ValueError: I/O operation on closed file.`

**By hand, every step.** Track the content of `log.txt` after each numbered output.

1. Before line 11: no file.
2. After output 2: `first run: 3 records\n`. (Mode `"x"` created it.)
3. After output 3: unchanged. (Mode `"x"` refused.)
4. At output 5: empty, 0 bytes. (Mode `"w"` truncates when it opens.)
5. After output 6: `second run\n`.
6. After output 7: `second run\nthird run\n`. (Mode `"a"` appended.)
7. Check by a different route: outputs 2, 4, 6 and 7 print exactly these contents with `repr`, which shows each newline as `\n`.

**Common mistake.** Opening a results file with `"w"` when the intent was "create it if it is new". The run above shows the effect at output 5: the size is 0 bytes as soon as mode `"w"` opens, before a single `write`. If the program then fails, the old results are gone and the new ones were never written. How to notice: a results file that is empty or shorter after a crashed run. The repair: use `"x"` for results that must never be overwritten, and choose a new file name for each run.

#### Idea 4: the lesson's block, one line at a time

**In Python, line by line.** This is the lesson's block with the temporary directory removed (the snippet already runs in an empty folder) and with prints added between its steps. `TemporaryDirectory` in the original does one job: it creates a folder and deletes it with everything inside when its `with` block ends. The documentation: "On completion of the context or destruction of the temporary directory object, the newly created temporary directory and all its contents are removed from the filesystem" ([tempfile documentation](https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory)).

<!-- run:036-04 -->
```python
from pathlib import Path

path = Path("note.txt")
with path.open("x", encoding="utf-8", newline="\n") as stream:
    count = stream.write("three records\n")
    print("1. write returned", count, "| closed inside the block:", stream.closed)
print("2. closed after the block:", stream.closed)
print("3. bytes on disk:", path.read_bytes())

with path.open("r", encoding="utf-8") as stream:
    text = stream.read()
    again = stream.read()
print("4. first read:", repr(text))
print("5. second read:", repr(again))
print("6. after rstrip:", repr(text.rstrip("\n")), "| the original is unchanged:", repr(text))
print("7. closed:", stream.closed, "| name:", path.name)

path2 = Path("three.txt")
path2.write_text("r1,1.25\nr2,2.50\nr3,0.75\n", encoding="utf-8")
with path2.open("r", encoding="utf-8") as stream:
    for number, line in enumerate(stream, start=1):
        print("8. line", number, repr(line))
```
<!-- out:036-04 -->
```text
1. write returned 14 | closed inside the block: False
2. closed after the block: True
3. bytes on disk: b'three records\n'
4. first read: 'three records\n'
5. second read: ''
6. after rstrip: 'three records' | the original is unchanged: 'three records\n'
7. closed: True | name: note.txt
8. line 1 'r1,1.25\n'
8. line 2 'r2,2.50\n'
8. line 3 'r3,0.75\n'
```

1. Line 4 opens a new file for writing and binds `stream` to the open stream.
2. Line 5 writes 14 characters: the 13 characters of `three records` and one newline. `write` returns the number of characters written, 14. Line 6 prints it, and prints `stream.closed`, which is `False` inside the block.
3. Line 7 runs after the block. `stream.closed` is `True`. The name `stream` still refers to the stream object; the object is closed.
4. Line 8 shows the 14 bytes on disk. All 14 characters have code points below 128, so each is one byte.
5. Lines 10 to 12 open for reading and call `read()` twice. The first call returns the whole text. The second returns the empty string. A stream has a position; after the first `read()` the position is at the end, and the tutorial says: "If the end of the file has been reached, `f.read()` will return an empty string (`''`)" ([Python tutorial, section 7.2.1](https://docs.python.org/3.13/tutorial/inputoutput.html#methods-of-file-objects)). An empty string from `read()` is not evidence that the file is empty.
6. Line 15: `text.rstrip("\n")` returns a new string without the trailing newline. Strings are immutable: a method cannot change the string it is called on. A transformation such as `rstrip` returns a string; other methods return other types, such as a list from `split` or bytes from `encode`.
7. Line 16: `closed` and `name` are attributes, read without parentheses.
8. Lines 18 to 22 write a three-line file and loop over the open stream. A text stream supplies one line per pass, and each line keeps its newline character, visible in the `repr` as `\n`. `enumerate(stream, start=1)` on line 21 supplies a counter with each item: the pairs `(1, first line)`, `(2, second line)`, `(3, third line)`. The two names before `in` receive the counter and the line. Without `start=1` the counter begins at 0.

**Why a researcher cares.** A **checkpoint** is a saved snapshot of a model's learned parameters, the numbers training changes. To resume training it also needs the relevant training state, such as the current step. Every dataset, checkpoint, configuration and result passes through these four ideas. The tokenizer course starts from the difference between a character and a byte: [section T1.3 of the tokenizer build, "Why a code point is not a byte"](../../../tutorial/00_tokenizer_build_1_text_and_bytes.md). Before any merges, this course's tokenizer represents `é` with two base token IDs, 195 and 169. A token ID names one unit in the model's input sequence. **Byte-pair encoding** can merge adjacent units into one new token: the course's [`train("éé", 1)`](../../../code/tokenizer_build/core.py) learns the pair `(195, 169)`, so `encode("é", rules)` returns `[256]`, one token. Two UTF-8 bytes therefore need not remain two tokens. Decoding the file with the wrong encoding changes the underlying text: here it gives four UTF-8 bytes for the two wrong characters. The model then trains on text that no person wrote. The repository's own writer of a results table opens the file with an explicit mode and `newline=""` and writes by column name: [`code/00_foundations.py`](../../../code/00_foundations.py), lines 669 and 670. When these ideas are misunderstood in research, the usual forms are: a sweep whose every run wrote to the same relative path with mode `"w"`, so one result survives; and an evaluation set whose labels contain `Ã©` where the predictions contain `é`, so correct answers are scored as wrong.

## Parsing recognizes structure; a schema supplies meaning

A **parser** recognizes a format and produces Python objects. A **schema** states which objects and values are allowed: required fields, types, units, ranges, uniqueness rules, and sometimes relationships between fields. A syntactically valid number can still violate the schema. Successful conversion to float does not guarantee finiteness; `float("nan")` and `float("inf")` both succeed.

Our example schema is deliberately small: a nonempty file with exactly the ordered headers `record_id,seconds`; each ID is nonempty, has no leading or trailing whitespace, and occurs once; each duration is a finite nonnegative number measured in seconds. Zero seconds is allowed by this hypothetical measurement protocol. A different experiment might forbid it. Required rules should come from the task rather than accidental choices made by a parser.

Rejecting bad data and dropping bad data are different protocols. Silently skipping a failed row can bias a summary. If a project intentionally excludes rows, record which rule excluded each row and how the denominator changes. Do not let a broad exception handler quietly choose that policy.

### Step by step: two gates, the schema as a list of rules, and what silence costs

This part slows down four things from the section above: the difference between "this text is a number" and "this number is allowed"; the lesson's schema written out as separate rules; what dropping a bad row does to a summary; and three data errors that raise nothing, each with the check that catches it.

#### Idea 1: the parser answers one question, and the schema answers another

**Say it aloud.** Say the two questions separately. For the parser: "can this text be read as a float?" For the schema: "is this float a finite, nonnegative duration?" Read `float("nan")` as "float of the text nan", which succeeds and returns "not a number", a float value that marks an undefined result. Read `math.isfinite(x)` as "math dot is finite of x": "x is an ordinary number, neither an infinity nor NaN". Do not say "it converted without an error, so the value is good". Conversion succeeding is the answer to the first question only.

**How to think about it.** Ask these questions in order for each field of each record.

1. *Did it parse?* `float(token)` either returns a float or raises `ValueError`.
2. *What exactly does the parser accept?* More than you would guess. The documentation of `float`: the argument "may also be a string representing a NaN (not-a-number), or positive or negative infinity", and the grammar is applied "after leading and trailing whitespace characters are removed" ([built-in functions, float](https://docs.python.org/3.13/library/functions.html#float)). The run below shows two more cases: an underscore between digits is accepted, and a number too large for a float becomes infinity.
3. *Which parsed values does my schema allow?* Here: finite and at least zero. `math.isfinite` is the test for the first part: "Return `True` if *x* is neither an infinity nor a NaN, and `False` otherwise" ([math documentation, isfinite](https://docs.python.org/3.13/library/math.html#math.isfinite)).
4. *Which checks must be present?* Require both finiteness and nonnegativity. For these floats, `not math.isfinite(seconds) or seconds < 0` and `seconds < 0 or not math.isfinite(seconds)` reject the same values. Finiteness first avoids comparing a non-finite value; it is a choice, not a requirement. Order comparisons (`<`, `<=`, `>`, `>=`) and equality (`==`) with NaN are false, while inequality (`!=`) is true. Thus `nan < 0 or not math.isfinite(nan)` is `False or True` and rejects NaN. A rule written only as "reject if `seconds < 0`" fails because it omits finiteness.
5. *What is it not saying?* These checks constrain the parsed float. Conversion can round the written decimal first, even turning a very small negative value into `-0.0`, which compares equal to zero. A passing float is legal under this parsed-value contract; it is not thereby an exact copy of the decimal or a correct measurement. The CSV walkthrough below checks this boundary.

**In Python, line by line.** Plain Python and `math`. `str.ljust(width)` pads text on the right so that the columns line up.

<!-- run:036-05 -->
```python
import math

def meets_schema(value):
    return math.isfinite(value) and value >= 0

print("token        parses to        finite  nonnegative  meets the schema")
for token in ("1.25", " 2.50 ", "1e3", "1_000", "-0.5", "nan", "inf", "-inf", "1e999", "0"):
    value = float(token)
    print(repr(token).ljust(12), repr(value).ljust(16), str(math.isfinite(value)).ljust(7),
          str(value >= 0).ljust(12), meets_schema(value))

for token in ("fast", "", "1,5", "2.5 s"):
    try:
        float(token)
    except ValueError as error:
        print(repr(token).ljust(12), "does not parse:", error)

nan = float("nan")
print("nan == nan:", nan == nan, "| nan < 0:", nan < 0, "| nan >= 0:", nan >= 0, "| not (nan < 0):", not (nan < 0))
```
<!-- out:036-05 -->
```text
token        parses to        finite  nonnegative  meets the schema
'1.25'       1.25             True    True         True
' 2.50 '     2.5              True    True         True
'1e3'        1000.0           True    True         True
'1_000'      1000.0           True    True         True
'-0.5'       -0.5             True    False        False
'nan'        nan              False   False        False
'inf'        inf              False   True         False
'-inf'       -inf             False   False        False
'1e999'      inf              False   True         False
'0'          0.0              True    True         True
'fast'       does not parse: could not convert string to float: 'fast'
''           does not parse: could not convert string to float: ''
'1,5'        does not parse: could not convert string to float: '1,5'
'2.5 s'      does not parse: could not convert string to float: '2.5 s'
nan == nan: False | nan < 0: False | nan >= 0: False | not (nan < 0): True
```

1. Lines 3 and 4 define the schema test for one value: finite and nonnegative.
2. Line 6 prints the column headings.
3. Lines 7 to 10 take ten tokens that all parse. For each, line 8 converts, and lines 9 and 10 print the token, the float, and the three test results.
4. Read the rows. `'1.25'` parses and meets the schema. `' 2.50 '`, with spaces, parses to `2.5`: the parser removed the spaces. `'1e3'` is scientific notation for 1000. `'1_000'` parses to `1000.0`. `'-0.5'` parses and is rejected by the sign rule.
5. `'nan'` parses to `nan`. It is not finite, and `nan >= 0` is `False`.
6. `'inf'` parses to `inf`. It is not finite, although `inf >= 0` is `True`: the sign rule alone would accept infinity.
7. `'1e999'` contains only digits and an exponent. It parses to `inf`, because the number is larger than the largest float. No word like "inf" appears in the file.
8. Lines 12 to 16 take four tokens that do not parse. Each raises `ValueError`. Note `'1,5'`: a decimal comma, common in files written in many countries, is not a float to Python.
9. Lines 18 and 19 print four facts about NaN: it is not equal to itself; `nan < 0` is false; `nan >= 0` is false; and so `not (nan < 0)` is true.

**By hand, every step.** Send five tokens through the two gates. Gate 1 is `float(token)`. Gate 2 is `math.isfinite(value) and value >= 0`.

1. `" 2.50 "`. Gate 1: strip the outer spaces, read `2.50`: value `2.5`. Gate 2: finite, yes; `2.5 >= 0`, yes. Accepted. (The parser normalised the spaces silently. If your schema says a field must have no outer spaces, gate 1 will not enforce it.)
2. `"-0.5"`. Gate 1: value `-0.5`. Gate 2: finite, yes; `-0.5 >= 0`, no. Rejected by the schema.
3. `"nan"`. Gate 1: value NaN. Gate 2: finite, no. Rejected by the schema. (`and` stops at the first false part; the comparison is not evaluated.)
4. `"1e999"`. Gate 1: the value is 10 to the power 999, far above the largest float (about `1.8e308`), so the result is `inf`. Gate 2: finite, no. Rejected by the schema.
5. `"fast"`. Gate 1: not a number. `ValueError`. Rejected by the parser. Gate 2 is never reached.
6. Check by a different route: the last column of the snippet's table reads `True` for the first token and `False` for the next three, and `'fast'` appears in the "does not parse" list.

**Common mistake.** Writing the range rule as "reject when the value is negative" and nothing else:

```text
if seconds < 0:
    raise ValueError("invalid seconds")
```

For `seconds = nan` the condition `nan < 0` is `False`, so nothing is raised and NaN is accepted. The last output line above shows the comparison results that cause this: `nan < 0: False` and `not (nan < 0): True`. How to notice: write a test file that contains `nan` and see whether it is rejected. The repair is the lesson's form, `if not math.isfinite(seconds) or seconds < 0`, which adds the missing finiteness check. Either order of these two tests works for these floats.

**Picture.** Read the top row of boxes from left to right: five stages that data passes through, from bytes on disk to a reported number. The solid arrows between the boxes carry data that passed a stage. Under each stage a dashed arrow leads to a dotted box with one input that this stage refuses and the exception it raises: a missing path at stage 1; a byte that is not legal UTF-8 at stage 2; a JSON text with a trailing comma at stage 3; the value NaN at stage 4; two large finite values whose total overflows at stage 5. Conclude: each stage can only refuse what it understands. `nan` passes stages 1, 2 and 3 untouched, because it is a legal path's legal bytes forming a legal token. Only stage 4 knows that a duration cannot be NaN.

![Five boxes in a row, acquire bytes, decode, parse, validate, compute and report, each with a dashed arrow down to an example input it rejects and the exception raised](../../figures/036_pipeline_gates.png)

#### Idea 2: the lesson's schema as a numbered list of separate rules

The lesson states its schema in one sentence. A schema is easier to check, and to argue about, as a list of explicit rules. Some rules overlap: an empty file also lacks the required header and any measurement records.

**How to think about it.** For each rule ask: which check in the code enforces it, and which broken file would prove that the check works? The left column gives the rule. The right column previews `read_measurements`, the validator built in the CSV section below. That section defines `reader.fieldnames`, the `None` markers, `row.values()`, `strip()`, `seen` and `records`; for now, read the left column as the contract. The section on CSV below gives invalid fixtures covering these rules and shows which check rejects each first.

```text
rule                                        check in read_measurements
------------------------------------------  -------------------------------------------------
R1  the file is not empty                   reader.fieldnames is None for an empty file
R2  header is exactly record_id,seconds     reader.fieldnames != ["record_id", "seconds"]
R3  every record has exactly two fields     None in row, or a None among row.values()
R4  the ID is not empty                     not identifier
R5  the ID has no outer whitespace          identifier.strip() != identifier
R6  each ID occurs once                     identifier in seen
R7  seconds is a number                     float(row["seconds"]) raises ValueError
R8  seconds is finite                       not math.isfinite(seconds)
R9  parsed seconds is not negative          seconds < 0
R10 there is at least one record            not records
```

**Say it aloud.** Read a rule as a sentence with "must": "each ID must occur once". Read its check as the negation that triggers rejection: "if the identifier is already in seen, raise". Every rule in the table came from the task ("zero seconds is allowed by this hypothetical measurement protocol"), not from what the parser happens to accept.

#### Idea 3: rejecting, dropping and recording are three different protocols

**Say it aloud.** "Reject" means: stop, and report the file as unusable. "Drop" means: continue without that row. "Drop and record" means: continue without that row, and write down which row, by which rule, and how the counts changed. Say the denominator with the mean: "the mean of the four completed runs out of six is ten seconds." Do not say "the mean is ten seconds" when two of six runs are absent.

**How to think about it.** Ask these questions in order.

1. *Why did the row fail?* If the reason is related to the quantity you are measuring, dropping biases the result. With one shared timeout limit, the timed-out runs are longer than the completed runs; removing them lowers the mean duration. Different per-run limits do not guarantee this direction.
2. *Who chose to drop it?* A handler such as `except Exception: continue` chooses for you, for every possible failure, including bugs.
3. *What does the reader of the result need?* The rule that excluded each row, the count before and after, and the summary.
4. *What does the schema say?* If the schema has no rule that permits the text `timeout`, the honest outcomes are: reject the file, or change the schema on purpose and write the change down.

**By hand, every step.** Six runs are logged: 12, 8, `timeout`, 10, `timeout`, 10 (seconds).

1. Rows that parse: 12, 8, 10, 10. Four rows.
2. Their sum: `12 + 8 = 20`; `20 + 10 = 30`; `30 + 10 = 40`.
3. Their mean: `40 / 4 = 10`.
4. Rows excluded: 2 of 6. Fraction completed: `4/6 = 2/3`.
5. What the number 10 describes: the runs that finished. Assume all six runs share one timeout limit. The 12-second run finished, so that limit is at least 12 seconds. Each timed-out run would take longer than the limit to finish. The total completion time is therefore greater than `40 + 2 × 12 = 64` seconds, and its mean is greater than `64/6 = 32/3 > 10` seconds. Without a shared limit this conclusion need not hold; the file does not state a limit.
6. Check by a different route: the snippet prints mean `10.0`, "kept: 4 | excluded: 2" and the fraction `2/3`.

**In Python, line by line.** Three protocols on the same six rows. `Fraction(numerator, denominator)`, introduced in [lesson 035](035_errors_modules_and_testing.md#modules-give-definitions-an-explicit-home), stores an exact rational number; here it reduces the completed fraction `4/6` to `2/3`. `continue` (lesson 032) skips to the next pass of the loop.

<!-- run:036-06 -->
```python
import math
from fractions import Fraction

rows = [("r1", "12"), ("r2", "8"), ("r3", "timeout"), ("r4", "10"), ("r5", "timeout"), ("r6", "10")]

# Protocol A: a broad handler skips whatever fails, and says nothing.
values = []
for identifier, token in rows:
    try:
        values.append(float(token))
    except Exception:
        continue
print("A. mean:", sum(values) / len(values))

# Protocol B: the same exclusion, as a recorded rule with its count.
kept = []
excluded = []
for identifier, token in rows:
    try:
        seconds = float(token)
    except ValueError:
        excluded.append((identifier, token, "not a number"))
        continue
    if not math.isfinite(seconds) or seconds < 0:
        excluded.append((identifier, token, "not a finite nonnegative number"))
        continue
    kept.append(seconds)
print("B. mean of completed runs:", sum(kept) / len(kept))
print("   rows read:", len(rows), "| kept:", len(kept), "| excluded:", len(excluded))
for item in excluded:
    print("   excluded", item)
print("   fraction of runs that completed:", Fraction(len(kept), len(rows)))

# Protocol C: reject the file, because the schema has no rule that allows 'timeout'.
try:
    for identifier, token in rows:
        seconds = float(token)
except ValueError as error:
    print("C. rejected at", identifier, "->", error)
```
<!-- out:036-06 -->
```text
A. mean: 10.0
B. mean of completed runs: 10.0
   rows read: 6 | kept: 4 | excluded: 2
   excluded ('r3', 'timeout', 'not a number')
   excluded ('r5', 'timeout', 'not a number')
   fraction of runs that completed: 2/3
C. rejected at r3 -> could not convert string to float: 'timeout'
```

1. Line 4 holds the six rows as pairs of an identifier and a token.
2. Lines 7 to 13 are protocol A. The handler on line 11 catches every ordinary exception and line 12 skips the row. The output is one line, `A. mean: 10.0`. Nothing in it mentions the two missing rows.
3. Lines 16 to 32 are protocol B. Line 21 names the one expected failure, `ValueError`. Line 22 records the identifier, the token and the reason, and line 23 skips the row. Lines 24 to 26 apply the schema's value rule in the same recorded way. Line 27 keeps a valid value.
4. Lines 28 to 32 print the mean with its name ("of completed runs"), the three counts, each exclusion, and the fraction completed.
5. Lines 35 to 39 are protocol C: no handler inside the loop, so the first bad row stops the read, and the outer handler reports where: `rejected at r3`.

Protocols A and B print the same mean. They differ in what the reader is told. Protocol C is what the lesson's `read_measurements` does.

#### Idea 4: three silent data errors, and the check that catches each

The three examples below use a few NumPy operations. NumPy is the array library used throughout machine learning. `np.array(values)` builds an **array**: a block of numbers that all share one stored type, called the **dtype**. `np.uint8` is the dtype "whole number from 0 to 255, stored in one byte". Each example prints a wrong result with no exception, then the check.

**A mislabeled column.**

An **epoch** is one pass through the training examples. A **loss** measures prediction error: smaller is better under the chosen measure. **Training loss** uses the examples that update the model; **validation loss** uses held-out examples that do not update it. **Overfitting** means fitting the training examples in ways that fail to improve performance on held-out examples. Falling training loss with rising validation loss is a sign of it.

**Say it aloud.** "The reader assumed the third column is the validation loss. The file says the third column is the training loss. Nobody compared the two."

**How to think about it.** A column has a position and a name. Code that selects `row[2]` trusts the position. Code that selects `row["val_loss"]` trusts the name. Only a check of the header against an expected header compares the reader's belief with the file. Ask: where is the column's meaning written down, and does my code read it?

**In Python, line by line.** A log of six epochs. The training loss falls at every epoch. The validation loss falls until epoch 4 and then rises, which is the usual sign of overfitting. The task is to choose the epoch with the lowest validation loss. `csv.reader(stream)` supplies each record as a list of field strings with the default settings used here. `csv.DictReader(stream)` instead uses the first record as dictionary keys; `reader.fieldnames` holds that header list. `newline=""` leaves newline handling to the CSV parser. The CSV section below traces quoting and these readers in detail.

<!-- run:036-07 -->
```python
import csv
from pathlib import Path

# The program that wrote this log put the validation loss in the second column.
Path("losses.csv").write_text(
    "epoch,val_loss,train_loss\n"
    "1,2.10,2.00\n"
    "2,1.70,1.50\n"
    "3,1.50,1.10\n"
    "4,1.45,0.80\n"
    "5,1.60,0.60\n"
    "6,1.80,0.50\n",
    encoding="utf-8", newline="")

# Reader 1 trusts positions: it assumes the third column is the validation loss.
with Path("losses.csv").open("r", encoding="utf-8", newline="") as stream:
    rows = list(csv.reader(stream))[1:]
best = rows[0]
for row in rows:
    if float(row[2]) < float(best[2]):
        best = row
print("reader 1 (by position) picks epoch", best[0], "with 'validation loss'", best[2])

# Reader 2 states the header it expects, and refuses a file that differs.
def read_losses(path, expected_header):
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_header:
            raise ValueError("unexpected header " + repr(reader.fieldnames) + ", expected " + repr(expected_header))
        return list(reader)

try:
    read_losses(Path("losses.csv"), ["epoch", "train_loss", "val_loss"])
except ValueError as error:
    print("reader 2 (header checked):", error)

# Reader 3 states the header the file really has, and selects the column by name.
rows = read_losses(Path("losses.csv"), ["epoch", "val_loss", "train_loss"])
best = rows[0]
for row in rows:
    if float(row["val_loss"]) < float(best["val_loss"]):
        best = row
print("reader 3 (by name) picks epoch", best["epoch"], "with validation loss", best["val_loss"])
```
<!-- out:036-07 -->
```text
reader 1 (by position) picks epoch 6 with 'validation loss' 0.50
reader 2 (header checked): unexpected header ['epoch', 'val_loss', 'train_loss'], expected ['epoch', 'train_loss', 'val_loss']
reader 3 (by name) picks epoch 4 with validation loss 1.45
```

1. Lines 5 to 13 write the log. Its header says the columns are `epoch`, `val_loss`, `train_loss`, in that order.
2. Lines 16 and 17 read all rows with `csv.reader`, which gives each row as a list of strings, and drop the header row with `[1:]`.
3. Lines 18 to 21 find the row with the smallest value in position 2. The author of these lines believed that position 2 holds the validation loss. In this file position 2 holds the training loss.
4. Line 22 prints the result: epoch 6, with a "validation loss" of 0.50. That number is the training loss of the last epoch. The model chosen is the most overfitted one, and the reported validation loss is too low by `1.80 − 0.50 = 1.30`. No exception was raised and every number is a legal float.
5. Lines 25 to 30 define a reader that takes the expected header as an argument and raises if the file's header differs.
6. Lines 32 to 35 call it with the header the author believed in. It refuses, and the message shows both headers. This is the check that catches the error: it costs one comparison.
7. Lines 38 to 43 read with the header the file really has and select by name. Line 43 prints epoch 4 with validation loss 1.45, the correct choice.

**A NaN.**

**Say it aloud.** "One loss is not a number. Order comparisons and equality with it are false; inequality is true. Code that compares losses can take a wrong branch without failing."

**How to think about it.** NaN enters as the result of an undefined floating-point operation, such as infinity minus infinity or zero times infinity inside a loss computation, or as the token `nan` in a file. Ask of any code that uses `<`, `min`, `max` or sorting on measured values: what does this line do when one value is NaN? By hand, `min` keeps a current smallest value and replaces it when the next value is less. With NaN:

1. `min([0.9, nan, 0.4])`: current is 0.9. Is `nan < 0.9`? False; keep 0.9. Is `0.4 < 0.9`? True; current is 0.4. Result 0.4. The NaN vanished.
2. `min([nan, 0.9, 0.4])`: current is NaN. Is `0.9 < nan`? False; keep NaN. Is `0.4 < nan`? False; keep NaN. Result NaN.
3. Same three values, two orders, two answers. A function whose result depends on the order of its inputs in this way cannot be trusted with NaN present.

**In Python, line by line.**

<!-- run:036-08 -->
```python
import math
import numpy as np

losses = [0.9, float("nan"), 0.4, 0.6]

print("1. min in two orders:", min([0.9, float("nan"), 0.4]), min([float("nan"), 0.9, 0.4]))
print("2. sorted:", sorted([0.9, float("nan"), 0.4, 0.6]))

best = math.inf
saved_at = None
for step, loss in enumerate([float("nan"), 0.9, 0.4]):
    if loss < best:
        best = loss
        saved_at = step
print("3. best-so-far loop, NaN first: best =", best, "| saved at step", saved_at)

best = float("nan")
saved_at = None
for step, loss in enumerate([0.9, 0.4]):
    if loss < best:
        best = loss
        saved_at = step
print("4. best-so-far loop, started from a NaN: best =", best, "| saved at step", saved_at)

array = np.array(losses)
print("5. np.mean:", np.mean(array), "| np.argmin:", int(np.argmin(array)), "| np.nanmean:", round(float(np.nanmean(array)), 6))

def require_finite(name, values):
    values = np.asarray(values, dtype=float)
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        raise ValueError(name + ": " + str(bad.size) + " non-finite value(s), first at index " + str(int(bad[0])))
    return values

try:
    require_finite("losses", losses)
except ValueError as error:
    print("6. the check:", error)
print("7. clean data passes:", require_finite("losses", [0.9, 0.4, 0.6]))
```
<!-- out:036-08 -->
```text
1. min in two orders: 0.4 nan
2. sorted: [0.9, nan, 0.4, 0.6]
3. best-so-far loop, NaN first: best = 0.4 | saved at step 2
4. best-so-far loop, started from a NaN: best = nan | saved at step None
5. np.mean: nan | np.argmin: 1 | np.nanmean: 0.633333
6. the check: losses: 1 non-finite value(s), first at index 1
7. clean data passes: [0.9 0.4 0.6]
```

1. Line 6 prints the two results traced above: `0.4` and `nan`.
2. Line 7 sorts a list that contains NaN. The output is `[0.9, nan, 0.4, 0.6]`: not sorted. Sorting relies on comparisons, and NaN breaks them.
3. Lines 9 to 15 model the decision in a "keep the best checkpoint" loop that starts from infinity. In a training program, each improvement would trigger saving the corresponding model snapshot. This snippet records only the step in `saved_at`; it saves no model. `enumerate(...)` on line 11 supplies a counter starting at 0 with each loss, so `step` is 0, 1, 2. The first loss is NaN. `nan < inf` is false, so step 0 is skipped without comment. The loop then proceeds normally and reports the best loss 0.4 at step 2. The NaN at step 0, a sign that the training run was already broken, left no trace.
4. Lines 17 to 23 are the same loop when the stored best value itself became NaN (for example, read from a damaged log). `0.9 < nan` and `0.4 < nan` are both false. Nothing is ever saved: `saved_at` stays `None`.
5. Lines 25 and 26 show NumPy on the same data: the mean is `nan` (one NaN poisons the average), `np.argmin` reports index 1, the position of the NaN, and `np.nanmean`, which ignores NaN values, gives 0.633333. The last is a drop: it changes the denominator from 4 to 3, and must be recorded as one.
6. Lines 28 to 33 define the check. `np.asarray(values, dtype=float)` converts a list to an array of floats. If the input is already an array with the required dtype and layout, it can reuse it; `np.array(values)` makes a copy by default. `np.isfinite(values)` gives one `True` or `False` per element; `~` flips them; `np.flatnonzero` gives the positions of the `True` entries. `bad.size` is the number of entries in that index array: zero is false in an `if`, and a positive count is true. If any position is listed, the function raises with the count and the first index.
7. Lines 35 to 38: the check rejects the list and says where: `losses: 1 non-finite value(s), first at index 1`.
8. Line 39: clean data passes and is returned as an array.

**A wrong dtype.**

**Say it aloud.** "The labels are text that looks like numbers. The text `"1"` is not equal to the number `1`, so every comparison is false and the accuracy is zero." And: "the token ids were stored in eight bits; ids above 255 wrapped around to small numbers."

**How to think about it.** Every value has a type, and a file or an array imposes one. Ask: what type did the reader produce (field text from the default CSV reader here is `str`), what type does the computation expect, and what range does the stored type cover? An integer array's narrowing `astype` conversion can silently wrap an out-of-range value. Here `np.array([300]).astype(np.uint8)` stores 44. In contrast, constructing from the Python integer with `np.array([300], dtype=np.uint8)` or `np.uint8(300)` raises `OverflowError`. The operation matters as well as the destination dtype. NumPy documents `astype` with `casting="unsafe"` as its default; the [data-types guide](https://numpy.org/doc/2.5/user/basics.types.html) illustrates overflow during conversion, not a promise that every conversion succeeds.

**By hand, every step.** Narrow an existing integer array containing token id 300 with `.astype(np.uint8)` under its default casting policy.

1. A `uint8` holds 0 to 255: 256 different values.
2. 300 is above 255. Only the remainder after division by 256 is kept. (C casting rule for unsigned whole numbers.)
3. `300 = 1 × 256 + 44`. Remainder 44.
4. Stored value: 44. Token 300 has become token 44, a different vocabulary entry. A token need not represent a whole word.
5. Same for 50256: `50256 = 196 × 256 + 80`, because `196 × 256 = 50176` and `50256 − 50176 = 80`. Stored value: 80.
6. Check by a different route: the snippet prints `300 % 256 = 44` and `50256 % 256 = 80`, and the cast array shows `44` and `80` in those positions.

**In Python, line by line.**

<!-- run:036-09 -->
```python
import numpy as np

# Wrong dtype 1: labels read from text stay text.
predictions = [1, 0, 1, 1]
labels_from_csv = ["1", "0", "1", "0"]
hits = sum(1 for p, t in zip(predictions, labels_from_csv) if p == t)
print("1. accuracy with text labels:", hits / len(predictions))
labels = [int(t) for t in labels_from_csv]
hits = sum(1 for p, t in zip(predictions, labels) if p == t)
print("2. accuracy with integer labels:", hits / len(predictions))
print("3. text sorts by character:", sorted(["10", "9", "100"]), "| numbers sort by size:", sorted([10, 9, 100]))

# Wrong dtype 2: token ids squeezed into 8 bits.
token_ids = np.array([5, 255, 256, 300, 50256])
small = token_ids.astype(np.uint8)
print("4. ids:", token_ids.tolist(), "-> as uint8:", small.tolist())
print("5. by hand: 300 % 256 =", 300 % 256, "| 50256 % 256 =", 50256 % 256)

# Wrong dtype 3: large whole numbers in 32-bit floats.
print("6. 16777217 as float32:", int(np.float32(16777217)), "| as float64:", int(np.float64(16777217)))

def require_labels(values, allowed):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError("labels have dtype " + str(array.dtype) + ", expected an integer dtype")
    extra = sorted(set(array.tolist()) - set(allowed))
    if extra:
        raise ValueError("labels outside " + str(sorted(allowed)) + ": " + str(extra))
    return array

def to_uint8(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError("token IDs must have an integer dtype")
    if array.size == 0:
        raise ValueError("token IDs must be nonempty")
    if array.min() < 0 or array.max() > 255:
        raise ValueError("values from " + str(int(array.min())) + " to " + str(int(array.max())) + " do not fit in uint8 (0 to 255)")
    return array.astype(np.uint8)

try:
    require_labels(labels_from_csv, {0, 1})
except ValueError as error:
    print("7. check, labels as text ->", error)
try:
    require_labels([0, 1, 2], {0, 1})
except ValueError as error:
    print("8. check, a label 2 present ->", error)
try:
    to_uint8(token_ids)
except ValueError as error:
    print("9. check, ids to uint8 ->", error)
print("10. valid input passes:", require_labels(labels, {0, 1}).tolist(), to_uint8([5, 255]).tolist())

for values in ([1.5], [float("nan"), 300.0], [True], ["1"],
               np.array([], dtype=int), [-1], [256], [0, 255]):
    try:
        print("boundary", repr(values), "->", to_uint8(values).tolist())
    except ValueError as error:
        print("boundary", repr(values), "-> rejected:", error)
```
<!-- out:036-09 -->
```text
1. accuracy with text labels: 0.0
2. accuracy with integer labels: 0.75
3. text sorts by character: ['10', '100', '9'] | numbers sort by size: [9, 10, 100]
4. ids: [5, 255, 256, 300, 50256] -> as uint8: [5, 255, 0, 44, 80]
5. by hand: 300 % 256 = 44 | 50256 % 256 = 80
6. 16777217 as float32: 16777216 | as float64: 16777217
7. check, labels as text -> labels have dtype <U1, expected an integer dtype
8. check, a label 2 present -> labels outside [0, 1]: [2]
9. check, ids to uint8 -> values from 5 to 50256 do not fit in uint8 (0 to 255)
10. valid input passes: [1, 0, 1, 0] [5, 255]
boundary [1.5] -> rejected: token IDs must have an integer dtype
boundary [nan, 300.0] -> rejected: token IDs must have an integer dtype
boundary [True] -> rejected: token IDs must have an integer dtype
boundary ['1'] -> rejected: token IDs must have an integer dtype
boundary array([], dtype=int64) -> rejected: token IDs must be nonempty
boundary [-1] -> rejected: values from -1 to -1 do not fit in uint8 (0 to 255)
boundary [256] -> rejected: values from 256 to 256 do not fit in uint8 (0 to 255)
boundary [0, 255] -> [0, 255]
```

1. Lines 4 and 5: four predictions as integers, and four labels as the strings the default CSV reader returns here.
2. Lines 6 and 7 count the positions where prediction equals label. `zip(predictions, labels_from_csv)` pairs the two lists item by item: `(1, "1")`, `(0, "0")`, `(1, "1")`, `(1, "0")`. The expression inside `sum(...)` produces a 1 for each pair `p, t` that passes the test `p == t`, and `sum` adds those ones. `1 == "1"` is `False` in Python: a number and a string are never equal. The accuracy is 0.0. No error.
3. Lines 8 to 10 convert the labels and count again. Line 8 builds a new list by applying `int` to each label in turn: `[1, 0, 1, 0]`. Then 3 of 4 agree, accuracy 0.75. The model was the same; the first number measured the file format.
4. Line 11: text sorts character by character, so `"10"` comes before `"9"` (because `"1"` comes before `"9"`). Numbers sort by size.
5. Lines 14 to 16 cast five token ids to `uint8`. The first two fit. `256` becomes `0`, `300` becomes `44`, `50256` becomes `80`. Line 17 confirms the remainders.
6. Line 20: the whole number 16777217 stored as a 32-bit float reads back as 16777216. Why this boundary? This format, **binary32**, uses one sign bit, eight exponent bits to set the scale, and 23 stored fraction bits. For positive values near this boundary, write `1.f × 2**e` in binary: `f` names the fraction bits and `e` the exponent. The leading 1 is implied, so the **significand**, the significant binary digits, has `1 + 23 = 24` bits. At `2**24 = 16777216`, increasing the last fraction bit changes the value by `2**24 × 2**(-23) = 2`. The adjacent representable values are therefore 16777216 and 16777218; 16777217 lies halfway between them. Rounding to nearest with ties to an even last significand bit selects 16777216 here. A 64-bit float holds 16777217 exactly. Large integer IDs and byte offsets need a representation that preserves them. [NumPy's scalar types](https://numpy.org/doc/2.5/reference/arrays.scalars.html#numpy.single) and [Oracle's IEEE arithmetic guide, section 2.1.1](https://docs.oracle.com/cd/E19059-01/stud.10/819-0499/ncg_math.html) document the format and rounding rule.
7. Lines 22 to 29 define a label check. `array.dtype` describes the stored type; `.kind` gives its one-character category. `"i"` means signed integers, `"u"` unsigned integers, `"f"` floats and `"U"` Unicode text. `not in "iu"` rejects categories other than the two integer kinds. Every value must also be in the allowed set.
8. `to_uint8` converts its input to an array, then requires a nonempty integer array and checks its range before casting. The dtype guard rejects floats, Booleans and text. Without it, `[1.5]` would become `[1]`; for `[nan, 300.0]`, the minimum and maximum would both be NaN, so both range comparisons would be false. `array.size == 0` rejects an empty array before its minimum is requested.
9. The three calls under `try` test the original bad inputs. Each is rejected with a message that names the problem: the dtype `<U1` (text of length one), the label `2`, and the range `5 to 50256`.
10. Output 10 shows valid inputs passing. The final loop checks fractional and NaN-containing inputs, Booleans, text, an empty integer array, both out-of-range sides, and the allowed endpoints. Every rejected input stops before the cast.

**In Python, line by line.** Compare the three conversion operations, then check the spacing explained above.

<!-- run:036-28 -->
```python
import numpy as np

print("array astype:", np.array([300]).astype(np.uint8).tolist())
for form in ("array constructor", "scalar constructor"):
    try:
        if form == "array constructor":
            np.array([300], dtype=np.uint8)
        else:
            np.uint8(300)
    except OverflowError as error:
        print(form + ":", type(error).__name__ + ":", error)

base = np.float32(2**24)
following = np.nextafter(base, np.float32(np.inf))
print("float32 significant bits:", np.finfo(np.float32).nmant + 1)
print("adjacent float32 values:", int(base), int(following))
print("integer halfway between them:", 2**24 + 1, "->", int(np.float32(2**24 + 1)))
```
<!-- out:036-28 -->
```text
array astype: [44]
array constructor: OverflowError: Python integer 300 out of bounds for uint8
scalar constructor: OverflowError: Python integer 300 out of bounds for uint8
float32 significant bits: 24
adjacent float32 values: 16777216 16777218
integer halfway between them: 16777217 -> 16777216
```

Line 3 narrows an existing array. Lines 4–11 try the two constructors and catch their errors. Lines 13–14 use `np.nextafter` to find the next float32 value above `base`, toward positive infinity. Line 15 adds the implicit leading bit to `nmant`, the number of stored fraction bits. Lines 16–17 print the adjacent values and the midpoint's rounded result. The dtype alone does not tell you whether a conversion will raise.

**Picture.** Look first at the red cross: true token id 300 on the horizontal axis, stored value 44 on the vertical axis. The dotted grey line is what was meant, stored value equal to true value. The solid blue segment, for ids 0 to 255, lies on that line. At 256 the stored value falls back to 0, and the dashed red segments repeat the climb from 0 to 255 for every further 256 ids. The dash-dot horizontal line marks 255, the largest value that 8 bits can hold. Conclude: after a narrowing cast to `uint8`, IDs that differ by a multiple of 256 share a stored value. The number of collisions depends on the input range: here IDs 0, 256 and 512 all become 0, and nothing in the stored array tells you that information was lost.

![Stored value after casting to uint8 against the true token id: a sawtooth that follows the true value up to 255 and wraps to 0 at 256 and 512; id 300 is stored as 44](../../figures/036_uint8_wrap.png)

**Why a researcher cares.** A crash costs minutes: the run stops, the traceback names a line. A silent data error costs everything that follows it: the GPU hours of training on the wrong column, the weeks of analysis built on a number that measured the file format, and the credibility of a published table. It is found late, by someone else, or never. Andrej Karpathy's widely read training guide gives the reason under the heading "Neural net training fails silently": "Everything could be correct syntactically, but the whole thing isn't arranged properly, and it's really hard to tell", with the example "perhaps you forgot to flip your labels when you left-right flipped the image during data augmentation" (see Sources). The scale of the problem in published benchmarks is measured: Northcutt, Athalye and Mueller estimate "an average of at least 3.3% errors across the 10 datasets" in the test sets they examined, "where for example label errors comprise at least 6% of the ImageNet validation set" (see Sources). In this repository the same three checks appear in practice. The data-tools primer inspects dtypes before computing and warns "Numeric-looking strings are still strings until converted" ([section 3](../../../tutorial/00_primer_data_tools.md)), and counts missing values with the warning "Do not fill missing validation values with zero: that invents a perfect model" (section 11 of the same file). The data-engineering chapter stores token ids as `uint16` and prints the type's maximum, 65535, beside the choice ([chapter 39, section 39.5](../../../tutorial/39_data_engineering.md)); the GPT-2 vocabulary of 50,257 tokens (the size is in the table of [chapter 14](../../../tutorial/14_tokenization_from_scratch.md)) fits, and narrowing IDs outside that range with an array's default `astype` cast can wrap as in the picture. The model code refuses non-finite inputs before computing: [`code/sequence_memory.py`](../../../code/sequence_memory.py), lines 22 and 23.

## CSV fields are not safely separated by splitting on commas

CSV is a family of tabular text conventions involving delimiters, quoting, and line endings. A quoted field can contain a comma or newline. Use the csv module rather than `line.split(",")` for general CSV. `DictReader` uses header fields as keys and supplies row dictionaries; normal field values remain strings until converted. Files passed to csv should be opened with `newline=""` so the module handles newline conventions itself, as the [csv reference](https://docs.python.org/3.14/library/csv.html) specifies.

The next block writes its own small fixture with `csv.writer`, whose `writerow` accepts a sequence of fields. `enumerate(reader, start=2)` supplies pairs of a counter and each data row; this counter identifies logical records after the header, not necessarily physical file lines when quoted fields span lines. A string beginning `f` is a **formatted string literal**: expressions inside braces are evaluated and inserted into its text.

A **generator expression**, such as the expression inside sum or any below, supplies values as requested instead of first constructing a list. `any` returns true when a supplied truth value is true. `seen.add` inserts an element into the set. `strip()` returns text without surrounding whitespace; comparing that result with the original enforces our policy rather than silently normalizing IDs.

```python
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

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

def checked_total(values):
    try:
        total = sum(values)
    except OverflowError:
        raise ValueError("total cannot be represented")
    if type(total) is float and not math.isfinite(total):
        raise ValueError("total must be finite")
    return total

with TemporaryDirectory() as directory:
    path = Path(directory) / "measurements.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "seconds"])
        writer.writerow(["r1", "1.25"])
        writer.writerow(["r2", "2.50"])
    records = read_measurements(path)
    total = checked_total(seconds for identifier, seconds in records)
    print(records)
    print(len(records), total, total / len(records))

try:
    checked_total([1e308, 1e308])
except ValueError:
    print("total rejected")
```

Expect `[('r1', 1.25), ('r2', 2.5)]`, `2 3.75 1.875`, and `total rejected`. The generator passed to checked_total unpacks each pair and supplies only its seconds value; record IDs do not participate in the arithmetic.

DictReader uses a None key for surplus fields and None values for missing fields under its defaults, which is why both conditions are checked. Exact header comparison also rejects repeated header names before they can overwrite each other's meaning. The returned tuple pairs contain validated data, while the original file remains unchanged. The arithmetic mean is computed only after the nonempty rule has made its denominator safe.

Valid inputs do not guarantee a valid computed output. Each value `1e308` is finite, but their floating-point sum overflows to infinity. Our reporting contract requires a representable finite total before reporting either total or mean; checked_total rejects this case. The mathematical mean of these two inputs is still `1e308`, but this particular total-first procedure cannot produce the required report. Rejecting the report is an explicit policy, not a claim that the true mean is infinite. A different algorithm or numeric representation could support other reporting requirements. The check does not remove rounding error or make sums independent of order.

### Step by step: what the csv module does, the reader traced by hand, and every rule rejecting a broken file

This part slows down five things from the section above: why a comma is not always a separator; what `DictReader` hands you for a normal row, a short row and a long row; the lesson's `read_measurements` traced one record at a time; invalid fixtures covering the schema rules, with their first rejection messages; and the overflow that makes valid inputs give an invalid total.

**A correction to the text above.** "Normal field values remain strings until converted" applies to the default CSV settings used in this lesson. A reader configured with `QUOTE_NONNUMERIC` converts unquoted fields to floats itself. The comparison below shows both settings on the same input.

**A correction to the text above.** The description "finite nonnegative number" needs a representation boundary. `read_measurements` tests the float produced by `float(row["seconds"])`, after conversion has rounded it. It does not test the exact decimal written in the file. The token `-1e-999` means a negative one divided by ten to the power 999. Its magnitude is too small for a nonzero float here, so conversion rounds it to `-0.0`. That float is finite, compares equal to zero, and passes the sign check. This is called **underflow**: a magnitude becomes too small for the chosen representation to retain it accurately. If a contract must reject every negative decimal, parse and test an exact decimal or rational value before converting to float. `Fraction(token)` below reads this decimal text as an exact rational number. Do not change the lesson's parsed-float rule silently.

**In Python, line by line.** Compare the exact decimal's sign with the parsed float's sign. Predict both before running.

<!-- run:036-31 -->
```python
import math
from fractions import Fraction

token = "-1e-999"
exact = Fraction(token)
seconds = float(token)
print("written decimal is negative:", exact < 0)
print("parsed float:", repr(seconds), "| finite:", math.isfinite(seconds))
print("parsed float < 0:", seconds < 0, "| equals zero:", seconds == 0)
print("accepted by the parsed-float rule:", math.isfinite(seconds) and seconds >= 0)
```
<!-- out:036-31 -->
```text
written decimal is negative: True
parsed float: -0.0 | finite: True
parsed float < 0: False | equals zero: True
accepted by the parsed-float rule: True
```

Lines 4–6 keep the token, its exact rational value and its rounded float separately. The four prints check the exact sign, finiteness, comparisons with zero and the validator's acceptance condition. Changing the order of the two validation tests cannot recover information already lost in conversion.

#### Idea 1: quoting makes commas and newlines part of a field

**Say it aloud.** Read the line `r7,"Lee, Ana",2.5` as "r seven, comma, quote Lee comma Ana quote, comma, two point five". By meaning: "three fields: the ID r7, the name 'Lee, Ana', and the number 2.5". Say "field" for one value of a record and "record" for one row of data. Do not say "line" when you mean record: one record can occupy several lines of the file.

**How to think about it.** Ask these questions in order.

1. *What separates fields?* A comma that is outside quotation marks.
2. *What do quotation marks do?* They make everything between them, including commas and newlines, part of one field. A quotation mark inside a quoted field is written twice.
3. *Who knows these rules?* The `csv` module. `line.split(",")` knows none of them.
4. *What type does a field have after reading?* With the default `csv.reader` settings used here, each field is a `str`. Options can change this: `quoting=csv.QUOTE_NONNUMERIC` converts unquoted fields to floats and leaves quoted fields as strings. The [csv documentation](https://docs.python.org/3.13/library/csv.html#csv.QUOTE_NONNUMERIC) says "transform all non-quoted fields to type float". The settings belong in the input contract.
5. *Why `newline=""` when opening?* So that the csv module sees the file's real line endings and decides by its own rules which ones end a record. The same page: a file object "should be opened with `newline=''`", and its footnote: "If `newline=''` is not specified, newlines embedded inside quoted fields will not be interpreted correctly".
6. *What is it not saying?* CSV is not one fixed format. The documentation speaks of "the lack of a well-defined standard": other files use semicolons, tabs or different quoting. The delimiter and quoting are part of a dataset's contract.

**In Python, line by line.** `csv.reader` accepts any source of text lines; here a list with one string, and then an in-memory text stream made with `io.StringIO`. `next(reader)` takes the first record. The escape `\r` is carriage return (byte 13 in UTF-8); `\n` is line feed (byte 10). Together `\r\n` form the two-character line ending used on Windows and by the default CSV writer. RFC 4180 describes records separated by this pair; CSV files can also use other line endings.

<!-- run:036-10 -->
```python
import csv
import io

line = 'r7,"Lee, Ana",2.5'
print("1. split at commas:", line.split(","), "->", len(line.split(",")), "fields")
print("2. csv.reader:     ", next(csv.reader([line])), "->", len(next(csv.reader([line]))), "fields")

text = 'record_id,note,seconds\r\nr1,"first line\nsecond line",1.25\r\nr2,"say ""hi""",2.5\r\n'
print("3. lines by splitting at newlines:", len(text.splitlines()))
reader = csv.reader(io.StringIO(text, newline=""))
for row in reader:
    print("4. record", reader.line_num, row)

out = io.StringIO(newline="")
writer = csv.writer(out)
writer.writerow(["r7", "Lee, Ana", 2.5])
writer.writerow(["r8", 'say "hi"', 3])
print("5. the writer produced:", repr(out.getvalue()))
```
<!-- out:036-10 -->
```text
1. split at commas: ['r7', '"Lee', ' Ana"', '2.5'] -> 4 fields
2. csv.reader:      ['r7', 'Lee, Ana', '2.5'] -> 3 fields
3. lines by splitting at newlines: 4
4. record 1 ['record_id', 'note', 'seconds']
4. record 3 ['r1', 'first line\nsecond line', '1.25']
4. record 4 ['r2', 'say "hi"', '2.5']
5. the writer produced: 'r7,"Lee, Ana",2.5\r\nr8,"say ""hi""",3\r\n'
```

1. Line 4 holds one CSV line whose second field contains a comma inside quotation marks.
2. Line 5 splits at every comma: four pieces, `'"Lee'` and `' Ana"'` among them. The quotation marks are still there, and the name is cut in two.
3. Line 6 lets `csv.reader` parse the same line: three fields, and the second is `Lee, Ana` with the quotation marks removed.
4. Line 8 holds a whole file as text: a header and two records, with lines ending in `\r\n`. The first record's note contains a newline inside quotation marks. The second record's note contains doubled quotation marks.
5. Line 9 counts lines by splitting at newlines: 4. But the file has 3 records.
6. Lines 10 to 12 read it with `csv.reader` and print each record with `reader.line_num`, "the number of lines read from the source". The three records end at lines 1, 3 and 4: the second record used two lines. The note field holds `first line\nsecond line` as one string, and the other note is `say "hi"`, with single quotation marks restored.
7. Lines 14 to 18 go the other way. `csv.writer` adds quotation marks where they are needed (`"Lee, Ana"`), doubles an inner quotation mark (`"say ""hi"""`), leaves plain fields alone, and ends each record with `\r\n`.

**In Python, line by line.** Compare field types with two reader settings. Predict which field keeps its string type in both rows.

<!-- run:036-29 -->
```python
import csv

line = '1,2.5,"3"'
print("default:", next(csv.reader([line])))
print("QUOTE_NONNUMERIC:", next(csv.reader([line], quoting=csv.QUOTE_NONNUMERIC)))
```
<!-- out:036-29 -->
```text
default: ['1', '2.5', '3']
QUOTE_NONNUMERIC: [1.0, 2.5, '3']
```

Line 3 supplies two unquoted fields and one quoted field. Line 4 uses the defaults and returns three strings. Line 5 enables numeric conversion: the first two fields become floats, while the quoted `3` stays text. Parsing options change types; they do not enforce the lesson's duration rules.

**Picture.** Look first at the box at the top: the line as it is stored in the file. The middle row, cross-hatched, is what `line.split(",")` produces: four pieces, where the second piece starts with a quotation mark and the third ends with one. The bottom row, striped, is what `csv.reader` produces: three fields, and the middle one is the whole name with its comma. Conclude: splitting at commas gives the wrong number of fields for any record that contains a quoted comma, and it raises nothing; every later column is shifted by one.

![One CSV line shown three ways: as stored, cut into four pieces by split at commas, and parsed into three fields by csv.reader](../../figures/036_csv_split.png)

**Common mistake.** Parsing CSV with `line.split(",")` because "my file has no quotation marks". Output 1 above is the real result on a quoted comma: `['r7', '"Lee', ' Ana"', '2.5'] -> 4 fields`. The file works until the day a free-text column contains a comma. Then the `seconds` column silently receives part of a name for those rows, or, if the rest happens to parse, a number from another column. How to notice: a count of fields per row that is not constant. The repair: `csv.reader` or `csv.DictReader`, always.

A second mistake is leaving out `newline=""`:

<!-- run:036-14 -->
```python
import csv
from pathlib import Path

content = 'record_id,note\r\nr1,"line one\r\nline two"\r\n'
Path("notes.csv").write_bytes(content.encode("utf-8"))

with Path("notes.csv").open("r", encoding="utf-8", newline="") as stream:
    rows = list(csv.reader(stream))
print("with newline='':   ", repr(rows[1][1]))

with Path("notes.csv").open("r", encoding="utf-8") as stream:
    rows = list(csv.reader(stream))
print("without newline='':", repr(rows[1][1]))

# A second mistake: cleaning IDs silently turns two different IDs into one.
ids = ["r1", " r1", "r1 "]
print("distinct IDs as written:", len(set(ids)), "| after strip():", len(set(identifier.strip() for identifier in ids)))
```
<!-- out:036-14 -->
```text
with newline='':    'line one\r\nline two'
without newline='': 'line one\nline two'
distinct IDs as written: 3 | after strip(): 1
```

1. Lines 4 and 5 write a file whose quoted note contains the two characters `\r\n`.
2. Lines 7 to 9 open with `newline=""`. The field comes back as written: `'line one\r\nline two'`.
3. Lines 11 to 13 open without it. Text mode translates `\r\n` to `\n` before the csv module sees the text, and the field comes back as `'line one\nline two'`. One character of data has been removed. A checksum of the field, or a comparison with the source, would now fail.
4. Lines 16 and 17 show a third quiet change: "cleaning" IDs with `strip()`. Three IDs that differ only in outer spaces are three distinct IDs as written and one after stripping. A validator that strips before the uniqueness check would report duplicates that the file does not contain, or merge records that are different. The lesson's validator compares `identifier.strip()` with `identifier` and rejects the file; it does not change the data.

#### Idea 2: what DictReader gives you for each kind of row

**Say it aloud.** Read `for record_number, row in enumerate(reader, start=2):` as "for record number and row in enumerate of reader, starting at two". By meaning: "take the data records one at a time, and count them starting from 2, because the header was record 1." Read `row["seconds"]` as "row at the key seconds".

**How to think about it.** `DictReader` reads the first record as the field names and then gives each later record as a dictionary from field name to field text. Ask: what does it do when a record has the wrong number of fields? It does not raise. The documentation: "If a row has more fields than fieldnames, the remaining data is put in a list and stored with the fieldname specified by *restkey* (which defaults to `None`). If a non-blank row has fewer fields than fieldnames, the missing values are filled-in with the value of *restval* (which defaults to `None`)" ([csv documentation, DictReader](https://docs.python.org/3.13/library/csv.html#csv.DictReader)). So a wrong field count is something *you* must detect, by looking for a `None` key or a `None` value.

**In Python, line by line.** A file with a normal row, a short row, a long row, a blank line and another normal row.

<!-- run:036-11 -->
```python
import csv
from pathlib import Path

Path("rows.csv").write_text(
    "record_id,seconds\n"
    "r1,1.25\n"
    "r2\n"
    "r3,2.5,extra,more\n"
    "\n"
    "r4,0.5\n",
    encoding="utf-8", newline="")

with Path("rows.csv").open("r", encoding="utf-8", newline="") as stream:
    reader = csv.DictReader(stream)
    print("fieldnames:", reader.fieldnames)
    for record_number, row in enumerate(reader, start=2):
        print("record", record_number, "| physical line", reader.line_num, "|", row)
        print("     type of the seconds value:", type(row["seconds"]).__name__,
              "| None in row:", None in row, "| a None value:", any(value is None for value in row.values()))
```
<!-- out:036-11 -->
```text
fieldnames: ['record_id', 'seconds']
record 2 | physical line 2 | {'record_id': 'r1', 'seconds': '1.25'}
     type of the seconds value: str | None in row: False | a None value: False
record 3 | physical line 3 | {'record_id': 'r2', 'seconds': None}
     type of the seconds value: NoneType | None in row: False | a None value: True
record 4 | physical line 4 | {'record_id': 'r3', 'seconds': '2.5', None: ['extra', 'more']}
     type of the seconds value: str | None in row: True | a None value: False
record 5 | physical line 6 | {'record_id': 'r4', 'seconds': '0.5'}
     type of the seconds value: str | None in row: False | a None value: False
```

1. Lines 4 to 11 write the file: header; `r1,1.25`; `r2` alone; `r3,2.5,extra,more`; an empty line; `r4,0.5`.
2. Lines 13 and 14 open it and wrap the stream in a `DictReader`.
3. Line 15 prints `reader.fieldnames`: the list `['record_id', 'seconds']`, taken from the first record.
4. Lines 16 to 19 print each data record with its record number, the physical line reached, the dictionary, and the two tests that the lesson's validator uses.
5. Record 2 is normal. Both values are strings: `'1.25'` is text, not a number.
6. Record 3 has one field. The dictionary holds `'seconds': None`. The test "a None value" is `True`.
7. Record 4 has four fields. The dictionary has a third key, `None`, whose value is the list `['extra', 'more']`. The test "None in row" is `True`. (`None in row` asks whether `None` is one of the dictionary's keys.)
8. The last record is numbered 5 and ends on physical line 6. The blank line 5 produced no record: the reader skipped it. Record numbers and line numbers are different counts, which is why the lesson says its counter "identifies logical records after the header, not necessarily physical file lines".

#### Idea 3: read_measurements traced by hand

**By hand, every step.** Trace the lesson's function on the valid two-record file. Keep three columns: `seen`, `records`, and the current `row`.

1. `records = []`, `seen = set()`. (Two empty collections.)
2. Open the file. Create the reader. Read `reader.fieldnames`: `["record_id", "seconds"]`. Compare with the required list: equal. No raise.
3. First data record. `record_number = 2`, `row = {"record_id": "r1", "seconds": "1.25"}`.
4. `None in row`? The keys are `"record_id"` and `"seconds"`. No. Any value `None`? No. No raise. (Rule R3.)
5. `identifier = "r1"`. `not identifier`? A nonempty string is true, so `not` gives false. `identifier.strip() != identifier`? `"r1" != "r1"` is false. No raise. (Rules R4, R5.)
6. `identifier in seen`? `seen` is empty. No. No raise. (Rule R6.)
7. `seconds = float("1.25")`, which is `1.25`. (Rule R7: it parsed.)
8. `not math.isfinite(1.25)` is false; `1.25 < 0` is false. No raise. (Rules R8, R9.)
9. `seen.add("r1")`: `seen = {"r1"}`. `records.append(("r1", 1.25))`: `records = [("r1", 1.25)]`.
10. Second data record. `record_number = 3`, `row = {"record_id": "r2", "seconds": "2.50"}`. The same checks pass. `float("2.50")` is `2.5`. Now `seen = {"r1", "r2"}` and `records = [("r1", 1.25), ("r2", 2.5)]`.
11. No more records. The `with` block ends and the file is closed.
12. `not records`? The list has two items. False. No raise. (Rule R10.)
13. Return `[("r1", 1.25), ("r2", 2.5)]`.
14. Check by a different route: this is the first line the lesson expects, `[('r1', 1.25), ('r2', 2.5)]`. Then by hand: total `1.25 + 2.5 = 3.75`, count 2, mean `3.75 / 2 = 1.875`, the lesson's second line.

Now the same trace on a file with a third record `r1,3.00`:

1. Steps 1 to 10 as above. `seen = {"r1", "r2"}`.
2. Third data record. `record_number = 4`, `row = {"record_id": "r1", "seconds": "3.00"}`.
3. Field-count and ID-form checks pass.
4. `identifier in seen`? `"r1"` is in `{"r1", "r2"}`. Yes. `raise ValueError("record 4: duplicate ID")`.
5. The function ends by exception. It returns nothing. The `with` block closes the file on the way out. The two valid records collected so far are discarded with the function's frame: the caller receives the exception and no partial list.

#### Idea 4: invalid fixtures and the first rejection each produces

**In Python, line by line.** The function is the lesson's, unchanged. Below it is a table of sixteen files. These are representative invalid files, and some violate more than one rule. The loop writes each file, reads it, and prints a rule it violates and the first rejection message. If any file were accepted, the loop would print `ACCEPTED`, so the output is also a test of the validator.

<!-- run:036-12 -->
```python
import csv
import math
from pathlib import Path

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

GOOD = "record_id,seconds\nr1,1.25\nr2,2.50\n"
broken_files = [
    ("01_empty_file.csv",        "file must be nonempty",          ""),
    ("02_header_only.csv",       "at least one measurement",       "record_id,seconds\n"),
    ("03_header_order.csv",      "headers in the stated order",    "seconds,record_id\n1.25,r1\n"),
    ("04_header_extra.csv",      "exactly two headers",            "record_id,seconds,unit\nr1,1.25,s\n"),
    ("05_header_repeated.csv",   "no repeated header",             "record_id,record_id\nr1,1.25\n"),
    ("06_header_case.csv",       "exact header spelling",          "Record_ID,Seconds\nr1,1.25\n"),
    ("07_missing_field.csv",     "two fields in every record",     "record_id,seconds\nr1,1.25\nr2\n"),
    ("08_surplus_field.csv",     "two fields in every record",     "record_id,seconds\nr1,1.25\nr2,2.50,9\n"),
    ("09_empty_id.csv",          "ID is nonempty",                 "record_id,seconds\nr1,1.25\n,2.50\n"),
    ("10_id_whitespace.csv",     "ID has no outer whitespace",     "record_id,seconds\nr1,1.25\n r2,2.50\n"),
    ("11_duplicate_id.csv",      "each ID occurs once",            "record_id,seconds\nr1,1.25\nr2,2.50\nr1,3.00\n"),
    ("12_not_a_number.csv",      "seconds is a number",            "record_id,seconds\nr1,1.25\nr2,fast\n"),
    ("13_nan.csv",               "seconds is finite",              "record_id,seconds\nr1,1.25\nr2,nan\n"),
    ("14_infinite.csv",          "seconds is finite",              "record_id,seconds\nr1,1.25\nr2,inf\n"),
    ("15_too_large.csv",         "seconds is finite",              "record_id,seconds\nr1,1.25\nr2,1e999\n"),
    ("16_negative.csv",          "seconds is nonnegative",         "record_id,seconds\nr1,1.25\nr2,-0.5\n"),
]

Path("00_good.csv").write_text(GOOD, encoding="utf-8", newline="")
print("00_good.csv".ljust(24), "accepted:", read_measurements(Path("00_good.csv")))
for name, rule, content in broken_files:
    path = Path(name)
    path.write_text(content, encoding="utf-8", newline="")
    try:
        read_measurements(path)
        print(name.ljust(24), "ACCEPTED (the rule was not enforced)")
    except ValueError as error:
        print(name.ljust(24), "| rule:", rule.ljust(27), "| rejected:", error)
```
<!-- out:036-12 -->
```text
00_good.csv              accepted: [('r1', 1.25), ('r2', 2.5)]
01_empty_file.csv        | rule: file must be nonempty       | rejected: unexpected header
02_header_only.csv       | rule: at least one measurement    | rejected: no measurements
03_header_order.csv      | rule: headers in the stated order | rejected: unexpected header
04_header_extra.csv      | rule: exactly two headers         | rejected: unexpected header
05_header_repeated.csv   | rule: no repeated header          | rejected: unexpected header
06_header_case.csv       | rule: exact header spelling       | rejected: unexpected header
07_missing_field.csv     | rule: two fields in every record  | rejected: record 3: wrong field count
08_surplus_field.csv     | rule: two fields in every record  | rejected: record 3: wrong field count
09_empty_id.csv          | rule: ID is nonempty              | rejected: record 3: invalid ID
10_id_whitespace.csv     | rule: ID has no outer whitespace  | rejected: record 3: invalid ID
11_duplicate_id.csv      | rule: each ID occurs once         | rejected: record 4: duplicate ID
12_not_a_number.csv      | rule: seconds is a number         | rejected: could not convert string to float: 'fast'
13_nan.csv               | rule: seconds is finite           | rejected: record 3: invalid seconds
14_infinite.csv          | rule: seconds is finite           | rejected: record 3: invalid seconds
15_too_large.csv         | rule: seconds is finite           | rejected: record 3: invalid seconds
16_negative.csv          | rule: seconds is nonnegative      | rejected: record 3: invalid seconds
```

1. Lines 5 to 27 are `read_measurements` as in the lesson. The f-strings on lines 14, 17, 19 and 22 insert the record number into the message.
2. Line 29 is the good file's text. Lines 30 to 47 list the broken files as triples: file name, the rule in words, the file's text.
3. Lines 49 and 50 write and read the good file. First output line: accepted, with the two records.
4. Lines 51 to 58 process each broken file. Line 56 runs only if `read_measurements` returned; no output line says `ACCEPTED`.
5. File 01 and files 03 to 06 break the header rules; file 02 has a valid header and breaks the at-least-one-record rule. File 01 violates R1 (nonempty file), R2 (required header) and R10 (at least one measurement): it has zero bytes, `reader.fieldnames` is `None`, and there are no data records. The header comparison rejects it first. It is not an isolated test of R1. Header-only is caught at the very end by the empty-records rule: `no measurements`. Swapped order, an extra column, a repeated name and different capital letters all give `unexpected header`. The comparison is with a list, so order, count and exact spelling all matter.
6. Files 07 and 08 break the field count: `record 3: wrong field count`. The short row was detected by its `None` value, the long row by its `None` key.
7. Files 09 and 10 break the ID rules: `record 3: invalid ID`, once for the empty string and once for the leading space.
8. File 11: `record 4: duplicate ID`. The message names the record where the repeat was noticed, the second occurrence.
9. File 12, the token `fast`: the message is `could not convert string to float: 'fast'`. This one came from `float` itself, not from the validator, and it has no record number. The file is rejected, with the right exception type, and the reader of the message is not told which record to look at.
10. Files 13, 14 and 15: `nan`, `inf` and `1e999` all parse, and all give `record 3: invalid seconds` from the finiteness rule.
11. File 16: `-0.5` parses and is finite; the sign rule rejects it with the same message.

Two things a careful reader takes from this table. First, the fixtures exercise the rejection paths shown, but they do not isolate every rule. R1 shares the header check with R2; accepting only the required header already excludes an empty file. To test a later check, keep earlier conditions valid and verify the expected rejection message. Second, messages 12 to 16 could be more useful. A message that says which rule failed and where is cheap to produce, for example:

```text
try:
    seconds = float(row["seconds"])
except ValueError:
    raise ValueError(f"record {record_number}: seconds is not a number: {row['seconds']!r}") from None
```

(`!r` inside an f-string inserts the `repr` of the value, with its quotation marks. `from None` asks Python not to print the original `float` error above the new one.) The lesson's code is correct without this; the change improves only the message.

**Say it aloud.** Read `raise ValueError(f"record {record_number}: duplicate ID")` as "raise a value error whose message is: record, the value of record number, colon, duplicate ID". The `f` before the opening quotation mark makes Python evaluate each expression in braces and insert its text.

#### Idea 5: valid inputs, invalid total

**Say it aloud.** "Each value is finite. Their floating-point sum is not." Read `1e308` as "one times ten to the power three hundred and eight".

**How to think about it.** A float has a largest finite value. `sys.float_info.max` is "the maximum representable positive finite float" ([sys documentation, float_info](https://docs.python.org/3.13/library/sys.html#sys.float_info)), about `1.8e308`. Ask of any computed quantity: can the result leave the range even when every input is inside it? For a sum, yes. Validation of inputs is one gate; validation of outputs is another.

**By hand, every step.**

1. Largest finite float: about `1.7977 × 10^308`.
2. First value: `1 × 10^308`. Below the largest. Finite.
3. Second value: the same. Finite.
4. Exact sum: `2 × 10^308`.
5. Compare with the largest float: `2 × 10^308 > 1.7977 × 10^308`. The exact sum is not representable. Float addition returns `inf`.
6. The mean computed as total divided by count: `inf / 2 = inf`. Wrong: the true mean is `1 × 10^308`.
7. A different route to the mean: halve each value first. `1e308 / 2 = 5 × 10^307`, twice; `5 × 10^307 + 5 × 10^307 = 1 × 10^308`. Finite and correct. The quantity was representable; the chosen algorithm was not able to reach it.
8. Check by a different route: outputs 2, 4 and 5 below show `inf`, then `1e+308` by exact fractions, then `1e+308` by halving first.

**In Python, line by line.**

<!-- run:036-13 -->
```python
import math
import sys
from fractions import Fraction

def checked_total(values):
    try:
        total = sum(values)
    except OverflowError:
        raise ValueError("total cannot be represented")
    if type(total) is float and not math.isfinite(total):
        raise ValueError("total must be finite")
    return total

print("1. largest finite float:", sys.float_info.max)
print("2. 1e308 is finite:", math.isfinite(1e308), "| 1e308 + 1e308 =", 1e308 + 1e308)
try:
    checked_total([1e308, 1e308])
except ValueError as error:
    print("3. checked_total rejects:", error)
print("4. the mean, by exact fractions:", float((Fraction(1e308) + Fraction(1e308)) / 2))
print("5. the mean by halving first:", 1e308 / 2 + 1e308 / 2)
try:
    10**400 + 0.5
except OverflowError as error:
    print("6. huge integer plus float -> OverflowError:", error)
try:
    checked_total([10**400, 0.5])
except ValueError as error:
    print("7. checked_total rejects:", error)
print("8. integers alone do not overflow:", len(str(checked_total([10**400, 10**400]))), "digits")

def add_in_order(values):
    total = 0.0
    for value in values:
        total = total + value
    return total

print("9. one addition at a time, two orders:", add_in_order([0.1, 0.2, 0.3]), add_in_order([0.3, 0.2, 0.1]))
print("10. sum():", sum([0.1, 0.2, 0.3]), "| math.fsum():", math.fsum([0.1, 0.2, 0.3]))
```
<!-- out:036-13 -->
```text
1. largest finite float: 1.7976931348623157e+308
2. 1e308 is finite: True | 1e308 + 1e308 = inf
3. checked_total rejects: total must be finite
4. the mean, by exact fractions: 1e+308
5. the mean by halving first: 1e+308
6. huge integer plus float -> OverflowError: int too large to convert to float
7. checked_total rejects: total cannot be represented
8. integers alone do not overflow: 401 digits
9. one addition at a time, two orders: 0.6000000000000001 0.6
10. sum(): 0.6 | math.fsum(): 0.6
```

1. Lines 5 to 12 are the lesson's `checked_total`. It converts two different failures into one explicit rejection.
2. Line 14 prints the largest finite float. Line 15 shows that `1e308` is finite and that `1e308 + 1e308` is `inf`. No exception is raised by float addition that overflows; it returns infinity.
3. Lines 16 to 19: `checked_total` detects the infinite total: `total must be finite`.
4. Line 20 computes the mean with exact fractions and converts the result to a float: `1e+308`. Line 21 computes it by halving first: `1e+308`. The lesson's sentence "The mathematical mean of these two inputs is still `1e308`" is confirmed twice.
5. Lines 22 to 25: adding a float to an integer that is too large to convert raises `OverflowError: int too large to convert to float`. This is the other overflow path: an exception, where the first path gave a silent infinity.
6. Lines 26 to 29: `checked_total` catches that exception and raises its own: `total cannot be represented`.
7. Line 30: two huge integers alone add without any problem. Python integers have no largest value. The result has 401 digits.
8. Lines 32 to 38: floating-point addition depends on order. Adding 0.1, 0.2, 0.3 one at a time gives `0.6000000000000001`; adding them in the reverse order gives `0.6`. By hand: `0.1 + 0.2` is stored as `0.30000000000000004`, and adding `0.3` gives `0.6000000000000001`; in the other order `0.3 + 0.2` is `0.5` exactly and adding `0.1` gives `0.6`.
9. Line 39: the built-in `sum` and `math.fsum` both print `0.6` here. Since Python 3.12 `sum` uses a more accurate method for floats ("Summation of floats switched to an algorithm that gives higher accuracy and better commutativity on most builds", [built-in functions, sum](https://docs.python.org/3.13/library/functions.html#sum)), and `math.fsum` is documented as "Return an accurate floating-point sum of values in the iterable" ([math documentation, fsum](https://docs.python.org/3.13/library/math.html#math.fsum)). A reproducible report states which summation was used and in which order.

**Why a researcher cares.** Tabular files are how results move between programs: a training loop writes a loss log, a script reads it and draws the figure for the paper. Every rule in this section has a research form. A swapped header selects the wrong checkpoint (the example in the previous part). A duplicate ID counts one evaluation example twice. A `nan` in a loss column turns a mean into `nan`, or disappears inside a `min`. A blank or short row shifts nothing visibly and changes the count. Overflow is rare for durations and common in other places: a sum of exponentials of large logits overflows to `inf` in exactly the way step 5 shows, which is why numerically careful code subtracts the largest logit first. The repository's tokenizer course builds a loader that refuses a malformed model file rule by rule, in the same style as the table above: [tokenizer build, section T7.4, "Validate structure, identities, order, and size"](../../../tutorial/00_tokenizer_build_7_saving_and_validation.md).

## JSON describes nested values, not an arbitrary Python process

JSON supports objects with string keys, arrays, strings, numbers, Booleans, and null. Python's json module normally maps these to dict, list, str, numeric types, bool, and None. Tuples serialize as arrays and load as lists; a round trip does not preserve every Python type. Functions, open streams, and arbitrary class instances are not ordinary JSON values.

`json.dump(value, stream)` writes JSON to a stream; `json.load(stream)` reads it. The plural names `dumps` and `loads` work with strings. `sort_keys=True` chooses deterministic key order for a serialized report, and `allow_nan=False` rejects writing NaN or infinities as nonstandard JSON constants. The reader still needs an input policy: Python's default decoder accepts those constants and repeated object names, retaining the last repeated value. The [JSON reference](https://docs.python.org/3.14/library/json.html#standard-compliance-and-interoperability) describes these interoperability details.

Here the schema requires an object with exactly `schema` and `durations`, version one as a genuine integer, and a nonempty list of finite nonnegative numbers. We pass functions as **callbacks**: the decoder calls unique_object for parsed object pairs and reject_constant for nonstandard numeric constants. Passing a function name without parentheses supplies the function itself; parentheses would call it immediately.

```python
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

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

def checked_total(values):
    try:
        total = sum(values)
    except OverflowError:
        raise ValueError("total cannot be represented")
    if type(total) is float and not math.isfinite(total):
        raise ValueError("total must be finite")
    return total

with TemporaryDirectory() as directory:
    path = Path(directory) / "run.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"schema": 1, "durations": [1.25, 2.5]}, stream,
                  sort_keys=True, allow_nan=False)
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream, object_pairs_hook=unique_object,
                            parse_constant=reject_constant)
    durations = validate_payload(payload)
    print(checked_total(durations))
    for text in ('{"schema":1,"schema":2}', '{"duration":NaN}'):
        try:
            json.loads(text, object_pairs_hook=unique_object,
                       parse_constant=reject_constant)
        except ValueError:
            print("rejected")

for values in ([1e308, 1e308], [10**400, 0.5]):
    durations = validate_payload({"schema": 1, "durations": values})
    try:
        checked_total(durations)
    except ValueError:
        print("total rejected")
```

Expect `3.75`, two lines of `rejected`, and two lines of `total rejected`. Exact type checks exclude True from being treated as one second. Python integers are mathematically finite, so the schema checks floating-point finiteness only for floats. The separate computation contract permits an arbitrary integer total, but requires a finite representable result when floating-point arithmetic participates. Adding a huge integer to a float can raise OverflowError during conversion; checked_total converts that failure to an explicit report rejection. Thus both overflow paths are covered: an infinite result and an exception. A numeric token such as `1e999` can decode to an infinite float even without a NaN/Infinity constant, making post-parse validation essential.

### Step by step: what JSON keeps, what the default reader lets through, and every rule rejecting a broken file

This part slows down four things from the section above: what a round trip through JSON changes; the two things Python's default reader accepts that the lesson's contract forbids, and how the two callbacks stop them; the lesson's `validate_payload` traced by hand; and invalid fixtures with their first rejection messages.

#### Idea 1: a round trip through JSON changes some Python types

**Say it aloud.** Read `json.dumps(value)` as "json dot dump s of value": "turn this Python value into JSON text". The final s stands for "string". Read `json.loads(text)` as "json dot load s of text": "parse this JSON text into Python values". Read `json.dump(value, stream)` and `json.load(stream)` as the same two actions on an open file. Say "serialize" for value to text, and "parse" or "decode" for text to value.

**How to think about it.** Ask these questions in order.

1. *Which kinds of value does JSON have?* Six: object, array, string, number, the two Booleans `true` and `false`, and `null`.
2. *What does each become in Python when read?* object to `dict`, array to `list`, string to `str`, a number without fraction or exponent to `int`, any other number to `float`, `true`/`false` to `True`/`False`, `null` to `None`. The json documentation gives these as a table ([json documentation, JSON to Python table](https://docs.python.org/3.13/library/json.html#json-to-py-table)).
3. *What does Python have that JSON lacks?* Tuples, sets, bytes, dictionary keys that are not strings, and every other object. A tuple is written as an array and so comes back as a list. On keys the documentation says: "Keys in key/value pairs of JSON are always of the type `str`. When a dictionary is converted into JSON, all the keys of the dictionary are converted to strings. As a result of this, if a dictionary is converted into JSON and then back into a dictionary, the dictionary may not equal the original one" ([json documentation, json.dump](https://docs.python.org/3.13/library/json.html#json.dump)).
4. *What would break my code?* Any line that depends on the lost distinction: `shape == (2, 3)` after loading, or `counts[1]` when the key is now `"1"`.
5. *What is it not saying?* A JSON file that loads is a tree of dicts, lists, strings, numbers, Booleans and `None`. That says nothing about whether it has the fields, types and ranges your program needs.

**In Python, line by line.**

<!-- run:036-15 -->
```python
import json

original = {"schema": 1, "shape": (2, 3), "counts": {1: "one", 2: "two"}, "ok": True, "note": None, "rate": 0.5}
text = json.dumps(original, sort_keys=True)
back = json.loads(text)
print("1. JSON text:", text)
print("2. loaded back:", back)
print("3. equal to the original?", back == original)
print("4. tuple became:", type(back["shape"]).__name__, "| integer keys became:", [type(key).__name__ for key in back["counts"]])
print("5. key order with sort_keys:", json.dumps({"b": 1, "a": 2}, sort_keys=True), "| without:", json.dumps({"b": 1, "a": 2}))

print("6. default writer and NaN:", json.dumps({"loss": float("nan"), "best": float("inf")}))
try:
    json.dumps({"loss": float("nan")}, allow_nan=False)
except ValueError as error:
    print("7. allow_nan=False -> ValueError:", error)

for value in (len, {1, 2}, b"bytes"):
    try:
        json.dumps(value)
    except TypeError as error:
        print("8. not a JSON value ->", error)
```
<!-- out:036-15 -->
```text
1. JSON text: {"counts": {"1": "one", "2": "two"}, "note": null, "ok": true, "rate": 0.5, "schema": 1, "shape": [2, 3]}
2. loaded back: {'counts': {'1': 'one', '2': 'two'}, 'note': None, 'ok': True, 'rate': 0.5, 'schema': 1, 'shape': [2, 3]}
3. equal to the original? False
4. tuple became: list | integer keys became: ['str', 'str']
5. key order with sort_keys: {"a": 2, "b": 1} | without: {"b": 1, "a": 2}
6. default writer and NaN: {"loss": NaN, "best": Infinity}
7. allow_nan=False -> ValueError: Out of range float values are not JSON compliant: nan
8. not a JSON value -> Object of type builtin_function_or_method is not JSON serializable
8. not a JSON value -> Object of type set is not JSON serializable
8. not a JSON value -> Object of type bytes is not JSON serializable
```

1. Line 3 builds a dictionary that contains a tuple, a dictionary with integer keys, a Boolean, `None` and a float.
2. Line 4 serializes it with keys in sorted order. Line 5 parses the text back.
3. Line 6 prints the text. Notice the spellings: `true` and `null` in lower case, the tuple as `[2, 3]`, and the inner keys as `"1"` and `"2"` in quotation marks.
4. Line 7 prints the loaded value: the shape is the list `[2, 3]`, and the inner keys are the strings `'1'` and `'2'`.
5. Line 8: the loaded value is not equal to the original. Line 9 names the two changes: `list`, and `['str', 'str']`.
6. Line 10 shows `sort_keys`. With it, the same dictionary always gives the same text whatever order its keys were inserted in. The documentation's reason: "this is useful for regression tests" ([json documentation, JSONEncoder](https://docs.python.org/3.13/library/json.html#json.JSONEncoder)), where a saved text is compared with a new one.
7. Line 12: the default writer turns NaN and infinity into the words `NaN` and `Infinity`. Those words are not part of JSON, and another program's JSON reader may refuse the file.
8. Lines 13 to 16: with `allow_nan=False` the writer raises `ValueError` and names the value. The documentation: "If False, serialization of out-of-range float values (`nan`, `inf`, `-inf`) will result in a `ValueError`, in strict compliance with the JSON specification" ([json documentation, json.dump](https://docs.python.org/3.13/library/json.html#json.dump)).
9. Lines 18 to 22: a function, a set and a bytes value are not JSON values. Each raises `TypeError` with the type's name.

**By hand, every step.** Predict the round trip of `{"shape": (2, 3), "counts": {1: "one"}}`.

1. The outer dictionary becomes a JSON object. Its key `"shape"` is already a string.
2. The tuple `(2, 3)` becomes the JSON array `[2, 3]`. (JSON has one sequence type.)
3. The inner dictionary becomes an object. Its key `1` is an integer, and JSON keys are strings, so it is written as `"1"`.
4. Text: `{"shape": [2, 3], "counts": {"1": "one"}}`.
5. Reading back: the array becomes a `list`, `[2, 3]`. The key `"1"` stays a `str`.
6. Result: `{"shape": [2, 3], "counts": {"1": "one"}}`. Compare with the original: `[2, 3] == (2, 3)` is `False` in Python, and the key `"1"` is not the key `1`. Not equal.
7. Check by a different route: output 3 above is `False`, and output 4 names both changes.

#### Idea 2: two things the default reader accepts, and the two callbacks that stop them

**Say it aloud.** Read `json.load(stream, object_pairs_hook=unique_object, parse_constant=reject_constant)` as "json dot load of stream, with object pairs hook set to the function unique object, and parse constant set to the function reject constant". By meaning: "parse this file, and each time you finish an object give its pairs to my function, and each time you meet NaN or Infinity give that word to my other function". A **callback** is a function you hand over so that other code calls it later. Say "pass the function" for `unique_object` without parentheses and "call the function" for `unique_object(...)`.

**How to think about it.** Ask: what does the reader do by default in the two doubtful cases, and where is that written?

1. *A repeated key.* The documentation: "By default, this module does not raise an exception; instead, it ignores all but the last name-value pair for a given name" ([json documentation, repeated names within an object](https://docs.python.org/3.13/library/json.html#repeated-names-within-an-object)). So `{"schema":1,"schema":2}` loads as `{"schema": 2}`, and the first value disappears without a message. The JSON standard itself, RFC 8259, only says that names "SHOULD be unique", so different programs may read such a file differently.
2. *NaN and Infinity.* The documentation: "The RFC does not permit the representation of infinite or NaN number values. Despite that, by default, this module accepts and outputs `Infinity`, `-Infinity`, and `NaN` as if they were valid JSON number literal values" ([json documentation, infinite and NaN number values](https://docs.python.org/3.13/library/json.html#infinite-and-nan-number-values)).
3. *The remedy for the first.* `object_pairs_hook` is "a function that is called with the result of any JSON object literal decoded with an ordered list of pairs", and "The return value of this function will be used instead of the `dict`" ([json documentation, json.load](https://docs.python.org/3.13/library/json.html#json.load)). A list of pairs still contains the repeat, so the function can see it.
4. *The remedy for the second.* `parse_constant` is called with one of the strings `'-Infinity'`, `'Infinity'`, `'NaN'`, and the documentation says what it is for: "This can be used to raise an exception if invalid JSON numbers are encountered" ([json documentation, json.load](https://docs.python.org/3.13/library/json.html#json.load)).
5. *What neither callback sees.* The token `1e999`. It is a legal JSON number, so `parse_constant` is not called, and `float` turns it into infinity. Only the schema check after parsing can catch it. The opposite boundary also applies: JSON parses `-1e-999` as `-0.0` here. As in the CSV example, the sign rule tests the resulting float, not the exact decimal token.

**In Python, line by line.**

<!-- run:036-16 -->
```python
import json

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result

def reject_constant(text):
    raise ValueError("nonstandard JSON number")

def show_pairs(pairs):
    print("   the hook received:", pairs)
    return dict(pairs)

print("1. default decoder, repeated key:", json.loads('{"schema":1,"schema":2}'))
print("2. default decoder, NaN:", json.loads('{"duration":NaN}'))
print("3. default decoder, 1e999:", json.loads('{"duration":1e999}'))

print("4. what an object_pairs_hook is given:")
json.loads('{"schema":1,"durations":[1.25,2.5],"schema":2}', object_pairs_hook=show_pairs)

for text in ('{"schema":1,"schema":2}', '{"duration":NaN}', '{"duration":-Infinity}', '{"duration":1e999}'):
    try:
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
        print("5.", text, "-> accepted by the strict parser:", value)
    except ValueError as error:
        print("5.", text, "-> rejected:", error)

try:
    json.loads('{"duration":NaN}', parse_constant=reject_constant("NaN"))
except ValueError as error:
    print("6. calling the function where its name was meant ->", error, "(raised before json.loads started)")

def returns_none(text):
    return None

print("7. accidental call returns None:", json.loads('{"duration":NaN}', parse_constant=returns_none("NaN")))
print("8. non-callable unused:", json.loads('{"duration":1}', parse_constant=42))
try:
    json.loads('{"duration":NaN}', parse_constant=42)
except TypeError as error:
    print("9. non-callable used ->", type(error).__name__ + ":", error)
```
<!-- out:036-16 -->
```text
1. default decoder, repeated key: {'schema': 2}
2. default decoder, NaN: {'duration': nan}
3. default decoder, 1e999: {'duration': inf}
4. what an object_pairs_hook is given:
   the hook received: [('schema', 1), ('durations', [1.25, 2.5]), ('schema', 2)]
5. {"schema":1,"schema":2} -> rejected: duplicate JSON key
5. {"duration":NaN} -> rejected: nonstandard JSON number
5. {"duration":-Infinity} -> rejected: nonstandard JSON number
5. {"duration":1e999} -> accepted by the strict parser: {'duration': inf}
6. calling the function where its name was meant -> nonstandard JSON number (raised before json.loads started)
7. accidental call returns None: {'duration': nan}
8. non-callable unused: {'duration': 1}
9. non-callable used -> TypeError: 'int' object is not callable
```

1. Lines 3 to 9 are the lesson's `unique_object`. It receives a list of `(key, value)` pairs, builds a dictionary one pair at a time, and raises if a key is already present.
2. Lines 11 and 12 are the lesson's `reject_constant`. Whatever word it receives, it raises.
3. Lines 14 to 16 define a hook used only to look: it prints the pairs it was given and returns an ordinary dictionary.
4. Line 18: the default reader on a repeated key gives `{'schema': 2}`. Line 19: on `NaN` it gives `nan`. Line 20: on `1e999` it gives `inf`. Three doubtful inputs, three silent acceptances.
5. Lines 22 and 23 show what a hook receives: the list `[('schema', 1), ('durations', [1.25, 2.5]), ('schema', 2)]`. Both `schema` pairs are present, in file order. The inner array was already parsed to a list.
6. Lines 25 to 30 run the strict parser on four texts. The repeated key is rejected by the hook. `NaN` and `-Infinity` are rejected by `reject_constant`. The fourth, `1e999`, is *accepted by the strict parser* and loads as `inf`: the output line says so. This is the lesson's last sentence in that section, "making post-parse validation essential", shown by a run.
7. Lines 32 to 35 show the mistake of writing parentheses: `parse_constant=reject_constant("NaN")` calls the function at once, while Python is still evaluating the arguments. It raises before `json.loads` starts. Here the mistake is loud. If a different function returns a value, that value is passed as `parse_constant`. Returning `None` selects the default handling, which accepts NaN. A non-callable value such as `42` fails only if decoding reaches a constant that needs the callback; an ordinary number never uses it. A returned function would itself become the callback. Parentheses therefore do not guarantee a later failure. The added function returns `None`; output 7 shows NaN accepted. Outputs 8 and 9 use the same non-callable argument with an ordinary number and then NaN: only the latter raises `TypeError`.

**By hand, every step.** Trace `unique_object` on the pairs `[("schema", 1), ("durations", [1.25]), ("schema", 2)]`.

1. `result = {}`.
2. First pair: `key = "schema"`, `value = 1`. Is `"schema"` in `result`? No. Store: `result = {"schema": 1}`.
3. Second pair: `key = "durations"`, `value = [1.25]`. In `result`? No. Store: `result = {"schema": 1, "durations": [1.25]}`.
4. Third pair: `key = "schema"`, `value = 2`. In `result`? Yes. `raise ValueError("duplicate JSON key")`.
5. The exception leaves `unique_object`, travels through the decoder's frames, and leaves `json.load`. No dictionary is returned.
6. For contrast, `dict(pairs)` on the same list: the third pair overwrites the first, giving `{"schema": 2, "durations": [1.25]}`. That is the default behaviour, and the reason the first value is lost.

**Common mistake.** Believing that a file which `json.load` accepted is a valid file. Output 3 above is the smallest counterexample: `{"duration":1e999}` loads without error as `{'duration': inf}`. So is output 1, where a key written twice lost its first value. How to notice: write the three doubtful files yourself and load them. The repair is the lesson's: the two callbacks for what the parser can see, and `validate_payload` for the rest.

#### Idea 3: validate_payload traced by hand

**Say it aloud.** Read `type(payload) is not dict` as "the type of payload is not dict": "payload is not exactly a dictionary". Read `set(payload) != {"schema", "durations"}` as "the set of payload's keys is not equal to the set schema, durations": "the keys are not exactly these two". Read `type(duration) not in (int, float)` as "the type of duration is not one of int and float".

**How to think about it.** Why `type(x) is int` and not a looser test? Because in Python `True == 1` is true and `True` is accepted wherever an integer is. A schema version of `true` would pass the test `payload["schema"] != 1`. The exact type test refuses it. This is the lesson's sentence "Exact type checks exclude True from being treated as one second". The order of the checks also matters: each check may assume that every earlier one passed. `payload["schema"]` is only safe after the key set was checked.

**By hand, every step.** Trace `validate_payload({"schema": 1, "durations": [1.25, 2.5]})`.

1. `type(payload) is not dict`? The type is `dict`. False. `set(payload)` is `{"schema", "durations"}`; `!=` the required set? False. `False or False` is false. No raise.
2. `type(payload["schema"]) is not int`? The value is `1`, type `int`. False. `payload["schema"] != 1`? False. No raise.
3. `durations = [1.25, 2.5]`.
4. `type(durations) is not list`? False. `not durations`? The list has two items, so it is true as a condition and `not` gives false. No raise.
5. First duration, `1.25`. Type `float`, which is in `(int, float)`. `1.25 < 0`? No. It is a float; `math.isfinite(1.25)` is true, so `not` gives false. No raise.
6. Second duration, `2.5`. The same three checks pass.
7. Return `[1.25, 2.5]`.
8. Check by a different route: `checked_total([1.25, 2.5])` is `1.25 + 2.5 = 3.75`, the first line the lesson expects.

Now trace the payload of exercise 7, `{"schema": True, "durations": [True]}`.

1. Step 1 passes: a dictionary with the two required keys.
2. `type(payload["schema"]) is not int`? The value is `True`; its type is `bool`, which is not `int`. The condition is true. `raise ValueError("unsupported schema version")`.
3. The function stops at the first violated rule. The second problem, `True` as a duration, is never reached in this run. To see it, repair the first: with `"schema": 1`, the loop reaches `type(True) not in (int, float)`, which is true, and raises `duration must be numeric`. These are the "two independent reasons" of exercise 7. Files 08 and 14 in the next run show each one alone.

#### Idea 4: invalid fixtures and the first rejection each produces

**In Python, line by line.** The three functions are the lesson's, unchanged. `load_run` combines the strict parse and the schema check. The table has seventeen invalid files, each labelled with a rule it violates. Some also violate other rules; only the first rejection is reported. The loop also reports which stage refused the file. Line 67 uses a **conditional expression**, `A if condition else B`, which gives `A` when the condition is true and `B` otherwise; here it chooses one of three words.

<!-- run:036-17 -->
```python
import json
import math
from pathlib import Path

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

broken_files = [
    ("01_not_json.json",        "the text is JSON",               '{"schema": 1, "durations": [1.25, 2.5],}'),
    ("02_cut_short.json",       "the text is complete JSON",      '{"schema": 1, "durations": [1.25'),
    ("03_duplicate_key.json",   "no repeated object key",         '{"schema": 1, "durations": [1.25], "schema": 1}'),
    ("04_nan_constant.json",    "no NaN or Infinity constants",   '{"schema": 1, "durations": [NaN]}'),
    ("05_top_level_list.json",  "top level is an object",         '[1.25, 2.5]'),
    ("06_missing_field.json",   "exactly schema and durations",   '{"schema": 1}'),
    ("07_extra_field.json",     "exactly schema and durations",   '{"schema": 1, "durations": [1.25], "unit": "s"}'),
    ("08_schema_true.json",     "schema is a genuine integer",    '{"schema": true, "durations": [1.25]}'),
    ("09_schema_text.json",     "schema is a genuine integer",    '{"schema": "1", "durations": [1.25]}'),
    ("10_schema_two.json",      "schema version is 1",            '{"schema": 2, "durations": [1.25]}'),
    ("11_durations_empty.json", "durations is nonempty",          '{"schema": 1, "durations": []}'),
    ("12_durations_text.json",  "durations is a list",            '{"schema": 1, "durations": "1.25"}'),
    ("13_duration_text.json",   "each duration is a number",      '{"schema": 1, "durations": [1.25, "2.5"]}'),
    ("14_duration_true.json",   "each duration is a number",      '{"schema": 1, "durations": [true]}'),
    ("15_duration_null.json",   "each duration is a number",      '{"schema": 1, "durations": [1.25, null]}'),
    ("16_negative.json",        "each duration is nonnegative",   '{"schema": 1, "durations": [1.25, -0.5]}'),
    ("17_too_large.json",       "each duration is finite",        '{"schema": 1, "durations": [1e999]}'),
]

Path("00_good.json").write_text('{"durations": [1.25, 2.5], "schema": 1}', encoding="utf-8")
print("00_good.json".ljust(24), "accepted:", load_run(Path("00_good.json")))
for name, rule, content in broken_files:
    path = Path(name)
    path.write_text(content, encoding="utf-8")
    try:
        load_run(path)
        print(name.ljust(24), "ACCEPTED (the rule was not enforced)")
    except ValueError as error:
        stage = "parser" if type(error) is json.JSONDecodeError else ("hook" if "JSON" in str(error) else "schema")
        print(name.ljust(24), "| rule:", rule.ljust(29), "|", stage.ljust(6), "| rejected:", error)
```
<!-- out:036-17 -->
```text
00_good.json             accepted: [1.25, 2.5]
01_not_json.json         | rule: the text is JSON              | parser | rejected: Illegal trailing comma before end of object: line 1 column 39 (char 38)
02_cut_short.json        | rule: the text is complete JSON     | parser | rejected: Expecting ',' delimiter: line 1 column 33 (char 32)
03_duplicate_key.json    | rule: no repeated object key        | hook   | rejected: duplicate JSON key
04_nan_constant.json     | rule: no NaN or Infinity constants  | hook   | rejected: nonstandard JSON number
05_top_level_list.json   | rule: top level is an object        | schema | rejected: unexpected payload fields
06_missing_field.json    | rule: exactly schema and durations  | schema | rejected: unexpected payload fields
07_extra_field.json      | rule: exactly schema and durations  | schema | rejected: unexpected payload fields
08_schema_true.json      | rule: schema is a genuine integer   | schema | rejected: unsupported schema version
09_schema_text.json      | rule: schema is a genuine integer   | schema | rejected: unsupported schema version
10_schema_two.json       | rule: schema version is 1           | schema | rejected: unsupported schema version
11_durations_empty.json  | rule: durations is nonempty         | schema | rejected: durations must be a nonempty list
12_durations_text.json   | rule: durations is a list           | schema | rejected: durations must be a nonempty list
13_duration_text.json    | rule: each duration is a number     | schema | rejected: duration must be numeric
14_duration_true.json    | rule: each duration is a number     | schema | rejected: duration must be numeric
15_duration_null.json    | rule: each duration is a number     | schema | rejected: duration must be numeric
16_negative.json         | rule: each duration is nonnegative  | schema | rejected: duration must be nonnegative
17_too_large.json        | rule: each duration is finite       | schema | rejected: duration must be finite
```

1. Lines 5 to 31 are the lesson's `unique_object`, `reject_constant` and `validate_payload`.
2. Lines 33 to 36 define `load_run`: open, parse strictly, close, then validate.
3. Lines 38 to 56 list the broken files: name, rule, content.
4. Lines 58 and 59 write and load the good file: accepted, `[1.25, 2.5]`.
5. Lines 60 to 68 process each broken file. No line of output says `ACCEPTED`.
6. Files 01 and 02 are refused by the **parser**: the text is not JSON. The messages are Python's own and give a position: `Illegal trailing comma before end of object: line 1 column 39 (char 38)`, and for the file that was cut off, `Expecting ',' delimiter: line 1 column 33 (char 32)`. Column 33 is one past the last character: the parser reached the end while still inside the array. A file cut short is what an interrupted write leaves behind. The exception type is `json.JSONDecodeError`, which the documentation describes as a "Subclass of `ValueError`" ([json documentation, JSONDecodeError](https://docs.python.org/3.13/library/json.html#json.JSONDecodeError)); that is why the one `except ValueError` clause catches all three stages.
7. Files 03 and 04 are refused by the **hooks**: `duplicate JSON key` and `nonstandard JSON number`.
8. Files 05 to 17 are refused by the **schema**. A top-level list, a missing field and an extra field all give `unexpected payload fields`. `true`, `"1"` and `2` as the version all give `unsupported schema version`. An empty list and a string in place of the list give `durations must be a nonempty list`. A string, `true` and `null` as a duration give `duration must be numeric`. `-0.5` gives `duration must be nonnegative`. `1e999` gives `duration must be finite`.
9. Read the stage column from top to bottom: parser, parser, hook, hook, then schema thirteen times. Most of the rules that matter to the experiment are invisible to the parser.

**Picture.** The picture of five stages in the earlier part ("Step by step: two gates...") applies here without change: files 01 and 02 stop at stage 3, parse; files 03 to 17 stop at stage 4, validate. The hooks run during parsing, and they enforce rules of the contract, so the lesson places them with validation.

**Common mistake.** Checking a version with `==` alone: `if payload["schema"] != 1: raise ValueError("unsupported schema version")`. Then `{"schema": true, ...}` is accepted, because `True != 1` is `False`. File 08 above shows the lesson's validator refusing exactly this file with `unsupported schema version`. The same trap exists for durations: `True < 0` is `False` and `True` is finite, so without the type test a duration of `true` would be summed as one second. How to notice: put `true` where a number belongs in a test file. The repair: use `type(value) is int` for the integer schema version, and `type(value) in (int, float)` for a numeric duration. The latter accepts `1.25` and excludes `True`.

**Why a researcher cares.** Configurations, metrics, tokenizer vocabularies and experiment records are JSON in most machine-learning projects. The repository's tokenizer course builds the same defences for a model file: its section "Reject ambiguous object keys" explains that "JSON parsers commonly allow repeated object keys and keep the last value" and uses an `object_pairs_hook` function, also named `unique_object`, to refuse them: [tokenizer build, sections T7.3 and T7.4](../../../tutorial/00_tokenizer_build_7_saving_and_validation.md). The experiment code writes its records with the strict writer: [`code/research/ch47_experiment.py`](../../../code/research/ch47_experiment.py), line 30, is `path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')`, so a NaN metric stops the run at the moment of writing and cannot enter a results file as the word `NaN`. When this section's ideas are missing, the usual forms are: a learning rate stored as the string `"3e-4"` and compared with a float; a configuration with the same key twice, where the experimenter edited the first and the program used the second; and a metrics file that says `NaN`, which one tool reads as a number and another refuses.

## Reproducibility records inputs and transformations

To reproduce a result, record the source data, its exact version or checksum, encoding, schema version, units, exclusion rules, code revision, Python/dependency versions, parameters, and ordering where it affects computation. A checksum identifies bytes; it does not certify that those bytes are truthful or that two differently encoded files have different scientific meaning. A random seed supplies only part of reproducibility when random state, algorithms, or execution order can vary.

Separate the stages: acquire bytes; decode and parse; validate; compute; report. Preserve source data so a corrected validator can revisit earlier decisions. Avoid reporting only the average when count, total, exclusions, and units are needed to interpret it. Sorting JSON keys makes a report easier to compare but does not make floating-point arithmetic order-independent or preserve the model state required to resume training.

These examples read small fixtures into memory. Streaming a large dataset, bounding resource use, supporting schema migrations, writing atomic checkpoints, and recovering from interrupted writes need additional design. The ordinary parser and file-context patterns here do not establish those properties by themselves.

### Step by step: what a checksum identifies, and a report that carries its own evidence

This part slows down two things from the section above: what "a checksum identifies bytes" means, with files whose bytes differ and whose records do not; and what a report must contain so that a reader can interpret its one number.

#### Idea 1: a checksum is a fingerprint of bytes, not of meaning

**Say it aloud.** Read `hashlib.sha256(path.read_bytes()).hexdigest()` as "hashlib dot S H A two fifty-six of the file's bytes, dot hex digest". By meaning: "the 64-character fingerprint of exactly these bytes". Say "the files have the same checksum" to mean "the files are byte-for-byte the same, as far as anyone can tell". Do not say "the checksum shows the data is correct".

**How to think about it.** Ask these questions in order.

1. *What goes in?* Bytes, and nothing else: no file name, no date, no encoding label. The documentation: "use `sha256()` to create a SHA-256 hash object. You can now feed this object with bytes-like objects (normally `bytes`)", and then ask "for the digest of the concatenation of the data fed to it so far using the `digest()` or `hexdigest()` methods" ([hashlib documentation, hash algorithms](https://docs.python.org/3.13/library/hashlib.html#hash-algorithms)).
2. *What comes out?* A **digest**: a fixed-length value, here 256 bits written as 64 hexadecimal characters, whatever the size of the input.
3. *What does equality of digests establish?* That the two byte sequences are the same, with a chance of error so small that it is ignored in practice. (Two different inputs with one digest are called a collision. This is the "collision limitations" phrase in worked solution 9.)
4. *What does a difference establish?* That at least one byte differs. It does not say which, or whether the difference matters.
5. *What is it not saying?* Nothing about truth, units, or whether the measurements were taken correctly. And two files with different digests can hold the same records.

**By hand, every step.** Count the bytes of the file `record_id,seconds\nr1,1.25\nr2,2.50\n`. Every character here has a code point below 128, so each is one byte in UTF-8.

1. Header `record_id,seconds`: `record_id` is 9 characters, the comma is 1, `seconds` is 7. Total 17, and the newline makes 18.
2. `r1,1.25`: 2 + 1 + 4 = 7, and the newline makes 8.
3. `r2,2.50`: also 8.
4. File size: `18 + 8 + 8 = 34` bytes.
5. Variant with `\r\n` line endings: each of the three lines gains one byte. `34 + 3 = 37`.
6. Variant with `2.5` in place of `2.50`: one character fewer. `34 − 1 = 33`.
7. Variant with `2.51` in place of `2.50`: same length, 34, one byte changed.
8. Do the variants in steps 5 and 6 hold different records? Parse them: `\r\n` and `\n` both end a record, and `float("2.5") == float("2.50")`. The records are the same. The variant in step 7 has a different value: `2.51`.
9. Check by a different route: the run below prints sizes 34, 34, 37, 33, 34 and reports "same records" `True`, `True`, `True`, `True`, `False`.

**In Python, line by line.** Line 10 builds a list with a pair for every row the reader supplies: the expression before `for` is evaluated once per row.

<!-- run:036-18 -->
```python
import csv
import hashlib
from pathlib import Path

def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def records_of(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [(row["record_id"], float(row["seconds"])) for row in csv.DictReader(stream)]

Path("a.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.50\n")
Path("a_copy.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.50\n")
Path("b_crlf.csv").write_bytes(b"record_id,seconds\r\nr1,1.25\r\nr2,2.50\r\n")
Path("c_digits.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.5\n")
Path("d_changed.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.51\n")

reference = records_of(Path("a.csv"))
for name in ("a.csv", "a_copy.csv", "b_crlf.csv", "c_digits.csv", "d_changed.csv"):
    path = Path(name)
    print(name.ljust(14), "bytes:", str(path.stat().st_size).rjust(2), "| sha256 starts:", sha256_of(path)[:12],
          "| same bytes as a.csv:", sha256_of(path) == sha256_of(Path("a.csv")),
          "| same records:", records_of(path) == reference)
print("length of a full sha256 digest in hexadecimal characters:", len(sha256_of(Path("a.csv"))))
```
<!-- out:036-18 -->
```text
a.csv          bytes: 34 | sha256 starts: 8316a677a4e4 | same bytes as a.csv: True | same records: True
a_copy.csv     bytes: 34 | sha256 starts: 8316a677a4e4 | same bytes as a.csv: True | same records: True
b_crlf.csv     bytes: 37 | sha256 starts: f8622a94b04f | same bytes as a.csv: False | same records: True
c_digits.csv   bytes: 33 | sha256 starts: 3fd758952daf | same bytes as a.csv: False | same records: True
d_changed.csv  bytes: 34 | sha256 starts: 829b431a0d49 | same bytes as a.csv: False | same records: False
length of a full sha256 digest in hexadecimal characters: 64
```

1. Lines 5 and 6 define the digest of a file's bytes.
2. Lines 8 to 10 define the parsed records of a file: a list of `(ID, seconds)` pairs.
3. Lines 12 to 16 write five files as exact bytes: an original, an exact copy, a version with Windows line endings, a version with one trailing zero removed, and a version with one value changed.
4. Line 18 parses the original as the reference.
5. Lines 19 to 23 print, for each file, its size, the first 12 characters of its digest, whether its digest equals the original's, and whether its records equal the original's. (`rjust(2)` pads a text on the left to width 2.)
6. Read the rows. The copy has the same digest: `8316a677a4e4…` twice. The two re-encoded files have different digests and the same records. The changed file has a different digest and different records.
7. Line 24: a full digest is 64 hexadecimal characters.

The third and fourth rows are what the lesson means by "it does not certify ... that two differently encoded files have different scientific meaning". The practical consequence: a checksum mismatch is a reason to look, not yet a finding; and a matching checksum is strong evidence of the same bytes, subject to possible hash collisions.

**Common mistake.** Recording only a file name ("we used `measurements.csv`") as the identity of the data. Names do not identify content: rows `a.csv` and `d_changed.csv` above could carry the same name on two machines, with digests `8316a677a4e4…` and `829b431a0d49…` and one value different. How to notice: two people with "the same file" get different results. The repair: record the digest with the result, and compare digests before comparing results.

#### Idea 2: a number needs its count, its exclusions, its unit and its source

**Say it aloud.** Say a result with its evidence: "the mean is one point five seconds, over three kept rows of four read; one row was excluded because seconds was not a number; the source file has the checksum beginning b d two three." Do not say "the mean is one point five".

**How to think about it.** For any reported number, ask what a reader would need in order to recompute it and to judge it.

1. *Which bytes?* The source name and its checksum, and the encoding used to read it.
2. *Which contract?* The schema version, the header, the unit.
3. *Which rows?* The count read, the count kept, and each exclusion with its rule.
4. *Which computation?* The total, the mean, and the summation method and order where they can change the result (the earlier part showed `0.6000000000000001` against `0.6`).
5. *Which environment?* Code revision and versions of Python and of libraries. The lesson lists these; the run below leaves them out because a snippet's output must be identical on every machine.

**In Python, line by line.** `math.fsum` adds floats accurately. `json.dumps(..., indent=2)` writes one item per line with two spaces of indentation per level, so that two reports can be compared line by line.

<!-- run:036-19 -->
```python
import csv
import hashlib
import json
import math
from pathlib import Path

source = Path("measurements.csv")
source.write_text("record_id,seconds\nr1,1.25\nr2,2.50\nr3,timeout\nr4,0.75\n", encoding="utf-8", newline="")

kept = []
excluded = []
with source.open("r", encoding="utf-8", newline="") as stream:
    reader = csv.DictReader(stream)
    header = reader.fieldnames
    for record_number, row in enumerate(reader, start=2):
        try:
            seconds = float(row["seconds"])
        except ValueError:
            excluded.append({"record": record_number, "id": row["record_id"], "rule": "seconds is not a number"})
            continue
        if not math.isfinite(seconds) or seconds < 0:
            excluded.append({"record": record_number, "id": row["record_id"], "rule": "seconds not finite and nonnegative"})
            continue
        kept.append(seconds)

total = math.fsum(kept)
report = {
    "source_name": source.name,
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "source_encoding": "utf-8",
    "schema_version": 1,
    "header": header,
    "unit": "seconds",
    "rows_read": len(kept) + len(excluded),
    "rows_kept": len(kept),
    "rows_excluded": excluded,
    "total": total,
    "mean": total / len(kept),
    "summation": "math.fsum over kept rows in file order",
}
text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
Path("report.json").write_text(text + "\n", encoding="utf-8")
print(text)
again = json.loads(Path("report.json").read_text(encoding="utf-8"))
print("reads back equal:", again == report)
```
<!-- out:036-19 -->
```text
{
  "header": [
    "record_id",
    "seconds"
  ],
  "mean": 1.5,
  "rows_excluded": [
    {
      "id": "r3",
      "record": 4,
      "rule": "seconds is not a number"
    }
  ],
  "rows_kept": 3,
  "rows_read": 4,
  "schema_version": 1,
  "source_encoding": "utf-8",
  "source_name": "measurements.csv",
  "source_sha256": "bd23e93541d95b63c76ed1eddb6993bda52190d739e96aa4d36dba707c08f684",
  "summation": "math.fsum over kept rows in file order",
  "total": 4.5,
  "unit": "seconds"
}
reads back equal: True
```

1. Lines 7 and 8 write a source file with four records, one of which has the token `timeout`.
2. Lines 10 to 24 read it with the "drop and record" protocol. Every excluded row is stored as a small dictionary with its record number, its ID and the rule that excluded it.
3. Line 26 computes the total with a named method.
4. Lines 27 to 40 build the report. Each entry answers one question from the list above. `rows_read` is computed from the two counts, so the three counts cannot disagree.
5. Line 41 serializes with sorted keys, indentation, and `allow_nan=False`. If the mean were NaN, this line would raise and no report would be written.
6. Lines 42 and 43 write and print the report.
7. Lines 44 and 45 read it back and compare: `True`. Every value in this report is one that JSON preserves (strings, numbers, lists, dictionaries with string keys).

**By hand, every step.** Check the report's numbers against the source.

1. Records: `r1,1.25`; `r2,2.50`; `r3,timeout`; `r4,0.75`. Four read.
2. `timeout` does not parse. Excluded: one, record number 4 (the header is record 1, so the third data record is record 4).
3. Kept: `1.25`, `2.5`, `0.75`. Three.
4. Total: `1.25 + 2.5 = 3.75`; `3.75 + 0.75 = 4.5`.
5. Mean: `4.5 / 3 = 1.5`.
6. Counts agree: `3 + 1 = 4`.
7. Check by a different route: the printed report says `"rows_read": 4`, `"rows_kept": 3`, `"total": 4.5`, `"mean": 1.5`, and its excluded entry says `"record": 4`.

**Why a researcher cares.** A result that cannot be traced to its input cannot be defended when a reviewer, or you six months later, asks where the number came from. The repository's research code makes the same record in the same way: [`code/research/ch53_evidence.py`](../../../code/research/ch53_evidence.py), line 15, computes `hashlib.sha256(Path(path).read_bytes()).hexdigest()`, and lines 20 and 21 compare the stored digests of the source and of the results with freshly computed ones. In the wider field, "Datasheets for Datasets" (Gebru and co-authors, see Sources) proposes that every dataset carry a document recording how it was collected and processed and what it should be used for, for the reason this section gives: the people who use a dataset are rarely the people who made it. When this is missing, the usual forms are: a benchmark number that nobody can reproduce because the evaluation file was edited in place; and a table of means with no counts, where one row turns out to rest on three examples.

## Mental model

Treat parsing and validation as separate gates with different questions: “Can I read this structure?” and “Does it meet this experiment's contract?” The pipeline is only as sound as its declared schema and measurement assumptions. A valid record can still describe a badly designed experiment.

## Speaking the language

Read `with path.open(...) as stream` as “open this resource for the block and close it when leaving.” Say “decoded text,” “parsed objects,” “validated records,” and “reported measurements” for the distinct stages of the pipeline.

## Translation practice

Translate “distinct nonempty IDs and nonnegative finite seconds” into membership, string, sign, and finiteness checks. Repair “JSON loaded, so the checkpoint is valid”: the parser supplied objects; a versioned schema and state invariants must still be checked. Repair “I skipped the bad rows, so the average is unchanged”: exclusion changes the population represented by the numerator and denominator.

## Exercises

1. Explain the difference between a Path object and an open stream. What does a relative path depend on?
2. Compare opening an existing file with modes r, w, and x. Which can truncate data?
3. Why can splitting every CSV line at commas misparse a valid file? What does `newline=""` delegate to csv?
4. The CSV has duplicate IDs with different times. Why is collecting only a set of IDs insufficient validation?
5. Does `float("nan")` failing to raise prove the value is suitable for a duration? Give the necessary check.
6. What happens to a Python tuple after a JSON round trip? Why should code not assume exact Python-type preservation?
7. Explain the two independent reasons to reject `{"schema":true,"durations":[true]}` under the JSON schema.
8. A CSV report averages only successfully parsed rows but records no exclusions. What evidence is missing before interpreting the result?
9. Does a stable checksum establish measurement accuracy or resumed-training equivalence? State what it establishes.
10. Two individually valid durations are each `1e308`. Why does this lesson reject their report? Is their mathematical mean infinite?

## Worked solutions

1. A Path describes a location; a stream is an acquired resource supporting I/O. Relative paths depend on the process's working directory, not automatically on the source file's directory.
2. r reads; w truncates an existing file for writing; x rejects an existing destination. A context manager does not reverse truncation, so mode selection matters before writing begins.
3. Quoted fields may contain commas or newlines. Opening with an empty newline argument allows csv to interpret its own newline conventions rather than having text I/O translate them first.
4. A set removes repeated membership and loses the connection to conflicting row contents. Detect duplicates while retaining the records, then apply a documented reject or reconciliation policy.
5. No. NaN is a floating-point value but is not finite. Require `math.isfinite(value)` along with the sign and type rules of the duration contract.
6. It ordinarily becomes a JSON array and then a Python list. JSON preserves its own data model, not all Python object identities and types.
7. The version must have exact type int, excluding bool, and duration entries must be int or float under exact type checks, also excluding bool. Numeric equality to one cannot validate either role.
8. The rejected rows, reasons, original count, retained count, and exclusion policy are missing. Without them, the reported average's represented sample is unclear.
9. It identifies an exact byte sequence subject to the checksum method's collision limitations. It does not establish instrument accuracy, scientific validity, or whether a checkpoint includes every state variable needed for continuation.
10. Their floating-point total is infinite, violating the declared output contract. Their mathematical mean is the finite value `1e308`. The total-first reporting algorithm cannot fulfill this contract for these inputs; a rejection must not be misreported as an infinite true mean.

## Checkpoint

Design a tiny measurement-file contract with explicit fields, units, unique IDs, numeric domains, and an empty-file policy. Write one valid fixture and separate fixtures for a missing field, duplicate ID, invalid numeric token, and nonfinite value. Predict which stage rejects each. Report count, total, and mean only for validated records, preserving the source fixtures. These six lessons supply Python foundations; advanced classes, iterator protocols, command-line tooling, numerical arrays, and profiling remain further work.

[Previous lesson](035_errors_modules_and_testing.md) · [Next lesson](../05_calculus/037_real_numbers_sequences_and_completeness.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Before reading any file:

1. Where is the path relative to, and what is its resolved form? Have I printed it?
2. Which encoding was the text file written in, and have I stated it in the text-mode `open`?
3. Which mode am I opening in, and what does that mode do to a file that already exists?

Before trusting any parsed value:

4. Which rule of the format did the parser check, and which rule of *my* contract has nobody checked yet?
5. What type did the parser give me (field text from the default CSV reader here is `str`), and what type and range does the computation need?
6. What does this line do if the value is NaN, infinity, an empty string, `True`, or `None`?
7. Is the column I am using identified by name, and was the header compared with the header I expect?
8. Can an ID occur twice? Can the same example be in two splits?

Before reporting any number:

9. How many rows were read, how many were kept, and by which rule was each of the others excluded?
10. Is the reason for exclusion related to the quantity I am measuring? If it is, the kept rows are a biased sample.
11. Could the result leave the representable range, or depend on the order of the additions?
12. Can a reader get from this number back to the exact bytes it came from: name, checksum, schema version, unit?
13. Have I seen each of my checks reject a file that breaks its rule? A check that was never seen to fail is untested.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- Characters, code points and UTF-8 bytes, as the starting point of a tokenizer: [tokenizer build, section T1.3, "Why a code point is not a byte"](../../../tutorial/00_tokenizer_build_1_text_and_bytes.md).
- A loader at the boundary that refuses a malformed model file rule by rule, including repeated JSON keys through an `object_pairs_hook`: [tokenizer build, sections T7.2 to T7.5](../../../tutorial/00_tokenizer_build_7_saving_and_validation.md).
- Inspecting dtypes and counting missing values before computing: [data-tools primer, sections 3 and 11](../../../tutorial/00_primer_data_tools.md).
- Token ids stored in a deliberately chosen integer type, with its maximum printed: [chapter 39, section 39.5](../../../tutorial/39_data_engineering.md).
- Refusing non-finite inputs before computing: [`code/sequence_memory.py`](../../../code/sequence_memory.py), lines 9 and 10 (a probability must be finite and between 0 and 1) and lines 22 and 23 (inputs must be finite).
- Writing results with the strict JSON writer: [`code/research/ch47_experiment.py`](../../../code/research/ch47_experiment.py), line 30, `allow_nan=False`.
- Writing a results table by column name with `newline=""`: [`code/00_foundations.py`](../../../code/00_foundations.py), lines 669 and 670.
- Checksums of a source file and a results file compared with stored values: [`code/research/ch53_evidence.py`](../../../code/research/ch53_evidence.py), lines 14 to 21.
- The same test example appearing in training data, under the name contamination: [chapter 42, section 42.4](../../../tutorial/42_evaluation.md).

### A small investigation

**Question.** A logger writes the text `timeout` for every run longer than a limit. A reader drops rows that do not parse, without recording them. How far does the reported mean duration move, as a function of how many rows are dropped?

**Method.** Generate 2000 true durations with a fixed seed from a distribution with many short runs and a few long ones (`random.expovariate(1 / 10)`, whose long-run average is 10 seconds). The true mean is known because the true durations are kept. Then, for each of three limits (60, 30 and 20 seconds), write the log the logger would write, read it with the silent-drop protocol, and compare the mean of the kept rows with the true mean. Also compute a second number that needs only the log: count each timeout at the limit itself. Every timed-out run lasted at least the limit. Completed durations were rounded to six decimal places, so subtract half that decimal unit from each logged value (without going below zero) before adding. This gives a lower bound on the true mean; the table prints a rounded approximation of that bound.

**Prediction, written before running.** The dropped rows are the largest values, so the mean must go down. The shift in percent should be larger than the percentage of rows dropped, because each dropped row is several times the mean. For the 60-second limit few rows are dropped; the guess is a shift below 1 %.

**Criterion, decided before running.** A silent drop counts as harmless at a given limit only if the mean moves by less than 1 % of the true mean. The lower bound counts as useful if it is closer to the true mean than the silently dropped mean at every limit.

**What would change my mind.** If the shift in percent were about equal to the percentage of rows dropped, the idea "dropping 5 % of rows changes the answer by about 5 %" would be a fair rule of thumb, and the prediction would be wrong. If the lower bound were above the true mean at any limit, the reasoning "every timeout lasted at least the limit" would have an error in it.

**How the program is built.** `Fraction(token)` reads a logged decimal exactly. `Fraction(1, 2_000_000)` is half a millionth of a second, the maximum decimal-rounding error per completed run. `max(0, ...)` keeps each lower estimate nonnegative. The final `float` conversion and three-decimal display round the bound, so use a downward-rounded value when stating a guaranteed minimum.

 `[random.expovariate(1 / 10) for _ in range(2000)]` builds a list of 2000 draws; the name `_` is a convention for a loop variable that is not used. `"timeout" if d > limit else f"{d:.6f}"` is a conditional expression: the text `timeout` when the duration is above the limit, otherwise the duration written with six digits after the point. Inside an f-string, a colon after the expression starts a **format specification**: `:.3f` means three digits after the decimal point; `:4d` a whole number padded to width 4; `:+5.1f` one digit after the point, width 5, always with a sign.

<!-- run:036-20 -->
```python
import math
import random
from fractions import Fraction

random.seed(20261208)
true_durations = [random.expovariate(1 / 10) for _ in range(2000)]     # seconds; most are short, a few are long
true_mean = math.fsum(true_durations) / len(true_durations)
print(f"true mean of all {len(true_durations)} runs: {true_mean:.3f} s")

for limit in (60.0, 30.0, 20.0):
    # The logger writes the text 'timeout' for any run longer than the limit.
    logged = ["timeout" if d > limit else f"{d:.6f}" for d in true_durations]

    kept = []
    dropped = 0
    for token in logged:
        try:
            kept.append(float(token))
        except ValueError:
            dropped = dropped + 1

    mean_after_drop = math.fsum(kept) / len(kept)
    # Each logged number was rounded to six decimal places. Subtract half that unit.
    half_unit = Fraction(1, 2_000_000)
    completed_floor = sum(max(Fraction(0), Fraction(token) - half_unit)
                          for token in logged if token != "timeout")
    lower_bound = float((completed_floor + dropped * Fraction(limit)) / len(logged))
    shift = 100 * (mean_after_drop - true_mean) / true_mean
    print(f"limit {limit:4.0f} s | dropped {dropped:4d} of {len(logged)} ({100 * dropped / len(logged):4.1f} %)"
          f" | mean after silent drop {mean_after_drop:6.3f} s ({shift:+5.1f} %)"
          f" | lower bound with timeouts counted at the limit {lower_bound:6.3f} s")
```
<!-- out:036-20 -->
```text
true mean of all 2000 runs: 10.184 s
limit   60 s | dropped    9 of 2000 ( 0.5 %) | mean after silent drop  9.931 s ( -2.5 %) | lower bound with timeouts counted at the limit 10.156 s
limit   30 s | dropped  105 of 2000 ( 5.2 %) | mean after silent drop  8.539 s (-16.2 %) | lower bound with timeouts counted at the limit  9.666 s
limit   20 s | dropped  289 of 2000 (14.4 %) | mean after silent drop  6.857 s (-32.7 %) | lower bound with timeouts counted at the limit  8.756 s

```

**Result.** All values in this paragraph are rounded as in the table. The true mean is approximately 10.184 s. At the 60-second limit, 9 rows of 2000 (0.5 %) are dropped and the mean falls to 9.931 s, a shift of −2.5 %. At 30 seconds, 105 rows (5.2 %) are dropped and the mean is 8.539 s, −16.2 %. At 20 seconds, 289 rows (14.4 %) are dropped and the mean is 6.857 s, −32.7 %. By the criterion the silent drop is harmless at none of the three limits. The direction and the "larger than the percentage dropped" part of the prediction held: the shift is between two and six times the percentage dropped. The guess for the 60-second limit was wrong: dropping half a percent of the rows moved the mean by two and a half percent, because those nine runs were each about six times the mean or longer. The lower bound is 10.156, 9.666 and 8.756 s: below the true mean at every limit, as the unrounded bound must be, and closer to it than the silently dropped mean every time.

**Picture.** Look first at the two vertical lines. The solid black line is the true mean of all 2000 runs, 10.18 s. The dashed red line is the mean after the silent drop at the 30-second limit, 8.54 s. The blue bars count the kept runs in steps of 2.5 seconds; the orange hatched bars, to the right of the dotted line at 30 s, count the 105 runs that were logged as `timeout` and dropped. The orange bars are few and low, and they sit far to the right: that distance from the mean is what gives each of them a large effect on the mean. Conclude: the change in the mean depends on both the fraction of rows dropped and the difference between the dropped and kept groups' means.

![Histogram of 2000 run durations with a long right tail; runs above the 30 second limit are hatched; the mean after dropping them, 8.54 s, lies left of the true mean, 10.18 s](../../figures/036_dropped_rows.png)

**By hand, every step.** Separate the two causes with exact durations, in seconds. Suppose both groups are nonempty. Let `p` be the fraction dropped, `k` the mean kept, and `d` the mean dropped.

1. For `[1, 1, 1, 9]`, keep the three ones and drop the nine. The kept sum is `3 * 1 = 3`, and the dropped sum is `1 * 9 = 9`. Add the sums and divide by the total count: `(3 + 9) / 4 = 3` seconds.
2. In general, name the counts `kept_count` and `dropped_count`. Their sum is `total_count`. Since mean equals sum divided by count, the kept sum is `kept_count * k`, and the dropped sum is `dropped_count * d`.
3. Add both sums, then divide by the total count: the original mean is `(kept_count * k + dropped_count * d) / total_count`.
4. Distribute division over addition: this is `(kept_count / total_count) * k + (dropped_count / total_count) * d`.
5. By definition, `dropped_count / total_count = p`. The fractions add to one, so `kept_count / total_count = 1 - p`. Substitute: the original mean is `(1 - p) * k + p * d`.
6. After dropping, the mean is `k`. Subtract the original mean and distribute: `k - ((1 - p) * k + p * d) = k - k + p * k - p * d = p * (k - d)`.
7. In the first example, `p = 1/4`, `k = 1`, `d = 9`. The change is `(1/4) * (1 - 9) = -2` seconds. Check against step 1: `1 - 3 = -2`.
8. For `[1, 9, 9, 9]`, drop all three 9s. The group means stay 1 and 9, but `p = 3/4`. The change is `(3/4) * (1 - 9) = -6` seconds. Check directly: the original mean is `(1 * 1 + 3 * 9) / 4 = 28/4 = 7`, and `1 - 7 = -6`.

**Say it aloud.** "The change equals the fraction dropped times the quantity: kept mean minus dropped mean." Both the fraction and the difference matter.

**In Python, line by line.** Exact fractions check both calculations.

<!-- run:036-30 -->
```python
from fractions import Fraction

for values in ([1, 1, 1, 9], [1, 9, 9, 9]):
    kept = [value for value in values if value == 1]
    mean_all = Fraction(sum(values), len(values))
    mean_kept = Fraction(sum(kept), len(kept))
    fraction_dropped = Fraction(len(values) - len(kept), len(values))
    print(values, "| fraction dropped:", fraction_dropped,
          "| all:", mean_all, "| kept:", mean_kept, "| shift:", mean_kept - mean_all)
```
<!-- out:036-30 -->
```text
[1, 1, 1, 9] | fraction dropped: 1/4 | all: 3 | kept: 1 | shift: -2
[1, 9, 9, 9] | fraction dropped: 3/4 | all: 7 | kept: 1 | shift: -6
```

Line 3 selects each dataset. Line 4 keeps the ones. Lines 5–6 compute the two means as exact fractions. Line 7 counts removed rows and divides by the original count. Lines 8–9 show that changing the counts changes the shift even when both group means stay fixed.

**What it means.** An exclusion rule that depends on the measured quantity changes the population, as the lesson's Translation practice says: "exclusion changes the population represented by the numerator and denominator". A report that says "mean 8.5 s over 1895 of 2000 runs; 105 timed out at 30 s; the mean of all runs is at least 9.66 s" is honest and useful. The bound is rounded downward to two decimal places; rounding it upward to 9.7 would overstate what the log guarantees. A report that says "mean 8.5 s" is wrong by 16 % and gives the reader no way to know. The same shape occurs when a training log loses the steps where the loss became NaN, or an evaluation skips the examples on which the model's output did not parse: the skipped examples are the failures, and the reported accuracy is too high.

### Say it in one minute

"A path is a description of a location; opening it gives a stream, which is a resource that must be closed, and `with` closes it on every way out. A file holds bytes; text is bytes plus an encoding, so I state the encoding in each text-mode open. The opening mode decides what happens to an existing file: `w` empties it at once, `x` refuses to overwrite. Reading data has two separate gates. Parsing asks whether the bytes form the structure of the format: CSV fields, a JSON tree, a float. Validation asks whether the parsed values meet my experiment's contract: the right header, the right field count, unique IDs, exact types, finite values in range. The parser accepts things the contract forbids: `nan`, `1e999`, a repeated JSON key, `true` where a number belongs. I map each rule to a check and test the rejection paths. Some rules share a check, and a file with several faults shows only the first rejection. A row I cannot use is either a reason to reject the file or an exclusion that I record with its rule and its count; dropping rows silently changes the population, and when the reason for failure is related to the measurement it biases the result. Valid inputs can still give an invalid result, so I check the output as well. A report carries its count, total, exclusions, unit and the checksum of its source. A checksum identifies bytes, and it says nothing about whether the bytes are true."

## More practice, fully worked

### Problem 1 (routine, by hand)

Encode the character `ñ` in UTF-8 by hand. Its code point is 241. Then say what a program shows if it reads those bytes as Latin-1.

**Solution.**

1. Is 241 below 128? No. One byte is not enough.
2. Is 241 at most 2047? Yes. Two bytes, pattern `110xxxxx 10xxxxxx`.
3. 241 in binary: `241 = 128 + 64 + 32 + 16 + 1`. Places 128, 64, 32, 16 yes; 8, 4, 2 no; 1 yes. Eight bits: `11110001`.
4. Pad on the left to eleven bits: `00011110001`.
5. Split into five and six bits: `00011` and `110001`.
6. First byte: `110` then `00011` is `11000011`, which is `128 + 64 + 2 + 1 = 195`.
7. Second byte: `10` then `110001` is `10110001`, which is `128 + 32 + 16 + 1 = 177`.
8. Answer: the bytes 195 and 177.
9. As Latin-1, each byte is one character: 195 is `Ã` and 177 is `±`. The program shows `Ã±` and raises nothing.
10. Check by a different route, in Python. `format(number, "b")` writes a whole number in binary, and `"08b"` pads it to eight digits.

<!-- run:036-21 -->
```python
for character in ("n", "ñ", "é"):
    point = ord(character)
    data = character.encode("utf-8")
    print(repr(character), "| code point", point, "| in binary", format(point, "b"),
          "| UTF-8 bytes", list(data), "| each byte in binary", [format(byte, "08b") for byte in data])
print("decoded back:", bytes([195, 177]).decode("utf-8"))
print("the same two bytes as Latin-1:", bytes([195, 177]).decode("latin-1"))
```
<!-- out:036-21 -->
```text
'n' | code point 110 | in binary 1101110 | UTF-8 bytes [110] | each byte in binary ['01101110']
'ñ' | code point 241 | in binary 11110001 | UTF-8 bytes [195, 177] | each byte in binary ['11000011', '10110001']
'é' | code point 233 | in binary 11101001 | UTF-8 bytes [195, 169] | each byte in binary ['11000011', '10101001']
decoded back: ñ
the same two bytes as Latin-1: Ã±
```

The row for `ñ` shows `[195, 177]` and the two binary bytes of steps 6 and 7. The row for `n`, code point 110, shows one byte equal to the code point. The first byte of `ñ` and of `é` is the same, 195, because their eleven-bit padded code points share the first five bits `00011`: both `241 // 64` and `233 // 64` are 3. The eight-bit forms printed above have different first five bits.

### Problem 2 (trace by hand)

The lesson's `read_measurements` reads this file. Predict, record by record, what the reader supplies, and how the call ends.

```text
record_id,seconds
r1,1.25

"r2",2.50
r3,"1,5"
```

**Solution.**

1. Header: `["record_id", "seconds"]`. Equal to the required list. Continue.
2. Physical line 2, `r1,1.25`: record number 2. Row `{"record_id": "r1", "seconds": "1.25"}`. Two fields; ID nonempty with no outer spaces; not seen before; `float("1.25")` is 1.25; finite and nonnegative. Stored. `seen = {"r1"}`.
3. Physical line 3 is empty. `DictReader` skips it and supplies no record. The counter does not advance.
4. Physical line 4, `"r2",2.50`: record number 3. The quotation marks around `r2` are CSV quoting and are removed: the ID is `r2`, two characters. All checks pass; `float("2.50")` is 2.5. Stored. `seen = {"r1", "r2"}`.
5. Physical line 5, `r3,"1,5"`: record number 4. The quoted field is `1,5`, with the comma inside it. Two fields, so the field-count check passes. The ID checks pass. Then `float("1,5")`: a comma is not part of a float. `ValueError` is raised by `float`.
6. The call ends with `ValueError: could not convert string to float: '1,5'`. The message has no record number, because it came from `float` and not from one of the validator's own `raise` statements. Nothing is returned.
7. Check by a different route: run it, with one added line that prints each record as the reader supplies it.

<!-- run:036-22 -->
```python
import csv
import math
from pathlib import Path

def read_measurements(path):
    records = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["record_id", "seconds"]:
            raise ValueError("unexpected header")
        for record_number, row in enumerate(reader, start=2):
            print("   record", record_number, "ends on line", reader.line_num, "->", row)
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

path = Path("trace.csv")
path.write_text('record_id,seconds\nr1,1.25\n\n"r2",2.50\nr3,"1,5"\n', encoding="utf-8", newline="")
try:
    print("accepted:", read_measurements(path))
except ValueError as error:
    print("rejected:", error)
```
<!-- out:036-22 -->
```text
   record 2 ends on line 2 -> {'record_id': 'r1', 'seconds': '1.25'}
   record 3 ends on line 4 -> {'record_id': 'r2', 'seconds': '2.50'}
   record 4 ends on line 5 -> {'record_id': 'r3', 'seconds': '1,5'}
rejected: could not convert string to float: '1,5'
```

The record numbers 2, 3, 4 end on lines 2, 4 and 5: the blank line produced no record. The CSV parser has already produced two fields, `r3` and `1,5`; the quoted comma is inside the second field. The validator rejects that duration because `float` does not accept a decimal comma. Reading it as 1.5 would require an explicit numeric-format policy. There is no unresolved CSV field boundary.

### Problem 3 (find and repair the error)

A colleague's check is below. It passed their test, which used the tokens `2.5` and `-0.5`. Find the error, show a token that exposes it, and repair it.

```text
def check_duration(seconds):
    if seconds < 0:
        raise ValueError("invalid seconds")
    return seconds
```

**Solution.**

1. The rule intended: finite and nonnegative. The rule written: reject when less than zero.
2. Which values are neither accepted by the intended rule nor rejected by the written one? NaN, because `nan < 0` is `False`. Positive infinity, because `inf < 0` is `False`. And any token that parses to infinity, such as `1e999`.
3. The test missed them because both of its tokens are finite. A test of a range check needs at least one non-finite input.
4. Repair: add finiteness, for example `if not math.isfinite(seconds) or seconds < 0`. Reversing these two tests also works for these floats.
5. Why this example chooses finiteness first: with `or`, Python stops when the left part is true. For NaN the comparison is then never evaluated. With the reversed order the comparison is false and the finiteness test still rejects NaN. The missing test caused the bug, not its position.
6. Check by a different route: run both versions on five tokens, and then compute a mean from values the flawed check accepted.

<!-- run:036-23 -->
```python
import math

def check_duration_flawed(seconds):
    if seconds < 0:
        raise ValueError("invalid seconds")
    return seconds

def check_duration(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid seconds")
    return seconds

for name, check in (("flawed", check_duration_flawed), ("repaired", check_duration)):
    for token in ("2.5", "-0.5", "nan", "inf", "1e999"):
        try:
            print(name.ljust(8), repr(token).ljust(7), "accepted as", check(float(token)))
        except ValueError as error:
            print(name.ljust(8), repr(token).ljust(7), "rejected:", error)

durations = [check_duration_flawed(float(token)) for token in ("2.5", "nan", "1.5")]
print("mean of values the flawed check accepted:", sum(durations) / len(durations))
```
<!-- out:036-23 -->
```text
flawed   '2.5'   accepted as 2.5
flawed   '-0.5'  rejected: invalid seconds
flawed   'nan'   accepted as nan
flawed   'inf'   accepted as inf
flawed   '1e999' accepted as inf
repaired '2.5'   accepted as 2.5
repaired '-0.5'  rejected: invalid seconds
repaired 'nan'   rejected: invalid seconds
repaired 'inf'   rejected: invalid seconds
repaired '1e999' rejected: invalid seconds
mean of values the flawed check accepted: nan
```

The flawed check accepts `nan`, `inf` and `1e999`. The repaired check rejects all three. The last line shows the cost of the flaw: one accepted NaN makes the mean of three values `nan`.

### Problem 4 (explain aloud)

Without code, explain to a colleague what is wrong with each sentence, in two or three spoken sentences each. (a) "The JSON loaded, so the checkpoint is valid." (b) "I skipped the bad rows, so the average is unchanged." (c) "The checksums match, so the data is correct."

**Model answer.**

(a) "Loading tells you one thing: the text had the structure of JSON, so the parser could build dictionaries, lists, numbers and strings from it. It does not tell you that the fields you need are present, that the version is one you support, that each value has the right type, or that the numbers are finite. Those are rules of your contract, and you have to check each one after parsing; the parser will even accept a repeated key and the word NaN unless you tell it not to."

(b) "The average of the rows you kept is the average of a different set of rows. Whether that matters depends on why the rows were bad. If the failures are related to the quantity, as when long runs time out, the kept rows are systematically smaller and the average is biased. Report how many rows you read, how many you kept, and the rule that excluded the others."

(c) "A matching checksum is strong evidence of the same bytes as before, subject to hash collisions. It helps check whether a file changed. It says nothing about whether those bytes were correct in the first place: a file with a mislabeled column has a perfectly stable checksum."

### Problem 5 (coding, with a failing test run)

Write `load_labels(path)` for a CSV file with the header `example_id,label`, where a label must be the text `0` or the text `1`. Return a dictionary from ID to integer label. Test it against a valid file and against one broken file per rule.

**Solution.** The plan, before any code:

1. State the rules: header exactly `example_id,label`; two fields per record; ID nonempty with no outer whitespace; each ID once; label exactly `0` or `1`; at least one record.
2. Write one broken file for each rule.
3. Write the loader, run the tests, and read any failure.

The program below contains a first draft and a final version, and runs the same tests on both. The first draft converts the label with `int(token)` and then checks that the number is 0 or 1. `self.subTest(reason=reason)` marks a part of a test: if the check inside it fails, the report names that part and the loop continues with the next one. The program removes its own folder from the paths in the report, and skips the report's line that contains the running time.

<!-- run:036-24 -->
```python
import csv
import io
import os
import unittest
from pathlib import Path

def read_rows(path):
    """Shared part: header, field count, ID form, duplicate IDs. Returns a list of (record number, ID, label token)."""
    seen = set()
    rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["example_id", "label"]:
            raise ValueError("unexpected header")
        for record_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"record {record_number}: wrong field count")
            identifier = row["example_id"]
            if not identifier or identifier.strip() != identifier:
                raise ValueError(f"record {record_number}: invalid ID")
            if identifier in seen:
                raise ValueError(f"record {record_number}: duplicate ID")
            seen.add(identifier)
            rows.append((record_number, identifier, row["label"]))
    if not rows:
        raise ValueError("no labels")
    return rows

def load_labels_first_draft(path):
    labels = {}
    for record_number, identifier, token in read_rows(path):
        label = int(token)                       # the parser decides what a label may look like
        if label not in (0, 1):
            raise ValueError(f"record {record_number}: label {label} is not 0 or 1")
        labels[identifier] = label
    return labels

def load_labels(path):
    labels = {}
    for record_number, identifier, token in read_rows(path):
        if token not in ("0", "1"):              # the schema decides: exactly the text 0 or the text 1
            raise ValueError(f"record {record_number}: label {token!r} is not '0' or '1'")
        labels[identifier] = int(token)
    return labels

def write(name, text):
    path = Path(name)
    path.write_text(text, encoding="utf-8", newline="")
    return path

BROKEN = [
    ("swapped header", "label,example_id\n1,a\n"),
    ("missing field", "example_id,label\na\n"),
    ("surplus field", "example_id,label\na,1,extra\n"),
    ("empty ID", "example_id,label\n,1\n"),
    ("ID with outer whitespace", "example_id,label\n a,1\n"),
    ("duplicate ID", "example_id,label\na,1\na,0\n"),
    ("label outside the classes", "example_id,label\na,2\n"),
    ("label with a decimal point", "example_id,label\na,1.0\n"),
    ("label with a space", "example_id,label\na, 1\n"),
    ("label with an underscore", "example_id,label\na,0_1\n"),
    ("empty label", "example_id,label\na,\n"),
    ("header only", "example_id,label\n"),
]

def make_suite(loader):
    class LoadLabelsTests(unittest.TestCase):
        def test_valid_file(self):
            path = write("good.csv", "example_id,label\na,1\nb,0\n")
            self.assertEqual(loader(path), {"a": 1, "b": 0})

        def test_each_broken_file_is_rejected(self):
            for reason, text in BROKEN:
                with self.subTest(reason=reason):
                    with self.assertRaises(ValueError):
                        loader(write("broken.csv", text))

    return unittest.defaultTestLoader.loadTestsFromTestCase(LoadLabelsTests)

for loader in (load_labels_first_draft, load_labels):
    print("=====", loader.__name__)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(make_suite(loader))
    for line in stream.getvalue().splitlines():
        if line.startswith("Ran "):
            continue                             # this line contains a running time, which differs between runs
        print(line.replace(os.path.dirname(os.path.abspath(__file__)) + os.sep, ""))
    print("tests run:", result.testsRun, "| failures:", len(result.failures), "| errors:", len(result.errors))

for text in ("example_id,label\na,2\n", "example_id,label\na,1\na,0\n"):
    try:
        load_labels(write("message.csv", text))
    except ValueError as error:
        print("message:", error)
```
<!-- out:036-24 -->
```text
===== load_labels_first_draft
test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) ... 
  test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) (reason='label with a space') ... FAIL
  test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) (reason='label with an underscore') ... FAIL
test_valid_file (__main__.make_suite.<locals>.LoadLabelsTests.test_valid_file) ... ok

======================================================================
FAIL: test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) (reason='label with a space')
----------------------------------------------------------------------
Traceback (most recent call last):
  File "snippet.py", line 75, in test_each_broken_file_is_rejected
    with self.assertRaises(ValueError):
         ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
AssertionError: ValueError not raised

======================================================================
FAIL: test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) (reason='label with an underscore')
----------------------------------------------------------------------
Traceback (most recent call last):
  File "snippet.py", line 75, in test_each_broken_file_is_rejected
    with self.assertRaises(ValueError):
         ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
AssertionError: ValueError not raised

----------------------------------------------------------------------

FAILED (failures=2)
tests run: 2 | failures: 2 | errors: 0
===== load_labels
test_each_broken_file_is_rejected (__main__.make_suite.<locals>.LoadLabelsTests.test_each_broken_file_is_rejected) ... ok
test_valid_file (__main__.make_suite.<locals>.LoadLabelsTests.test_valid_file) ... ok

----------------------------------------------------------------------

OK
tests run: 2 | failures: 0 | errors: 0
message: record 2: label '2' is not '0' or '1'
message: record 3: duplicate ID

```

How the harness runs: `defaultTestLoader.loadTestsFromTestCase` collects the class's `test_` methods into a suite, as in lesson 035. `TextTestRunner(stream=stream, verbosity=2)` runs that suite and writes a detailed report into the `StringIO` text buffer. `getvalue().splitlines()` retrieves its lines. `__file__` is the path of this saved Python script; it is not normally defined in a notebook cell. `os.path.abspath` makes that path absolute, `dirname` takes its folder, and `os.sep` supplies the operating system's path separator. Replacing that folder prefix with an empty string hides the temporary path. Skipping a line starting with `Ran ` removes variable timing; `result.testsRun`, `result.failures` and `result.errors` still report the counts.

How to read the output:

1. Under `load_labels_first_draft`, the summary line is `FAILED (failures=2)`. Two parts of `test_each_broken_file_is_rejected` are marked `FAIL`, and each names its reason: `label with a space` and `label with an underscore`. The other ten broken files were rejected.
2. Each failure block ends with `AssertionError: ValueError not raised`. Read it as: "the test expected the loader to refuse this file, and the loader returned normally." The entry above it points at line 75, the `assertRaises` line. (The file name shows as `snippet.py` here; you will see the name you gave your file.)
3. Why the draft accepted them: `int(" 1")` is 1 and `int("0_1")` is 1. The `int` parser, like the `float` parser, removes outer spaces and allows underscores between digits. The draft let the parser decide what a label may look like.
4. Under `load_labels`, the same tests pass: `OK`, 2 tests run. The final version compares the token with the two allowed texts before converting. The schema decides; the parser only converts a token that the schema has already accepted.
5. The last two lines show the messages a user of the loader would see: each names the record and the rule.

The lesson for testing is the one from lesson 035: the broken files were chosen from the contract, independently of the code, and that is why they could expose the draft.

### Problem 6 (connects to machine learning)

A "model" memorises the label of every training example and guesses 0 for anything else. The labels are coin flips, so nothing can be learned. The test set has 50 examples, but 30 of them were copied from the training set by mistake. Predict the test accuracy, and write the check that catches the mistake.

**Solution.**

1. On a training example the model answers from memory: always correct.
2. On an unseen example it answers 0: correct exactly when the true label is 0, which for coin flips is about half the time.
3. The leaky test set: 30 memorised examples, all correct; 20 unseen examples, of which about half are correct, so about 10.
4. Predicted accuracy: about `(30 + 10) / 50 = 0.8`. A clean test set of unseen examples would give about 0.5.
5. So a model that has learned nothing appears to reach about 80 %. The points above one half are produced by the file, not by the model.
6. The check: the set of training IDs and the set of test IDs must have no element in common. `set(train) & set(test)` is the set of shared elements (lesson 033 introduced sets; `&` gives the intersection).
7. Check by a different route: run it with a fixed seed.

<!-- run:036-25 -->
```python
import random

random.seed(20261208)
ids = ["ex" + str(number).rjust(3, "0") for number in range(200)]
truth = {}
for identifier in ids:
    truth[identifier] = random.randint(0, 1)          # the labels are coin flips: nothing can be learned

train_ids = ids[:150]
test_ids = ids[150:]
leaky_test_ids = test_ids[:20] + train_ids[:30]        # 30 of the 50 test examples were copied from train

memory = {}
for identifier in train_ids:
    memory[identifier] = truth[identifier]             # "training": remember every training label

def predict(identifier):
    if identifier in memory:
        return memory[identifier]
    return 0                                           # unseen example: always guess 0

def accuracy(identifiers):
    hits = 0
    for identifier in identifiers:
        if predict(identifier) == truth[identifier]:
            hits = hits + 1
    return hits / len(identifiers)

def require_disjoint(train, test):
    shared = sorted(set(train) & set(test))
    if shared:
        raise ValueError(str(len(shared)) + " IDs are in both train and test, first: " + shared[0])

print("accuracy on the training set:  ", accuracy(train_ids))
print("accuracy on the clean test set:", accuracy(test_ids))
print("accuracy on the leaky test set:", accuracy(leaky_test_ids))
zeros = 0
for identifier in test_ids[:20]:
    if truth[identifier] == 0:
        zeros = zeros + 1
print("by hand: 30 memorised +", zeros, "lucky guesses of 20 =", (30 + zeros) / 50)
for name, test in (("clean", test_ids), ("leaky", leaky_test_ids)):
    try:
        require_disjoint(train_ids, test)
        print("check on the", name, "split: passed")
    except ValueError as error:
        print("check on the", name, "split:", error)
```
<!-- out:036-25 -->
```text
accuracy on the training set:   1.0
accuracy on the clean test set: 0.54
accuracy on the leaky test set: 0.86
by hand: 30 memorised + 13 lucky guesses of 20 = 0.86
check on the clean split: passed
check on the leaky split: 30 IDs are in both train and test, first: ex000
```

The clean test accuracy is 0.54, close to one half. The leaky test accuracy is 0.86. The by-hand line explains the exact value: of the 20 unseen test examples, 13 happen to have the label 0, so `(30 + 13) / 50 = 0.86`. The check reports 30 shared IDs and names the first. This check needs IDs, which is one more reason for the lesson's rule that every record has a unique identifier. A check on IDs cannot see two different IDs with the same content; comparing content needs a digest of each example, as in the next problem.

### Problem 7 (hard: a digest of the content)

The section on reproducibility showed files with different checksums and the same records. Design a canonical representation that is equal exactly when two measurement files have equal validated records in the same order. Hash that representation for a compact comparison: equal records must give equal digests, but equal digests alone cannot rule out a collision. Decide what it should do for a file whose records are reordered.

**Solution.**

1. A digest takes bytes. To make it depend on the records only, convert the records to bytes in one fixed way. Such a fixed form is called **canonical**.
2. Call `read_measurements` so every schema rule is enforced before hashing. It parses with the csv module and converts `seconds` with `float`. Quoting, line endings and trailing zeros are now gone: `"r1"` and `r1` are the same string, and `2.50` and `2.5` are the same float.
3. Replace each zero duration with `0.0`: Python considers `-0.0` and `0.0` equal, but JSON writes their signs differently. Then serialize the list of `[ID, seconds]` pairs with `json.dumps`, with `allow_nan=False` and with `separators=(",", ":")`, which writes no spaces. For a given list this text is always the same.
4. The reverse direction needs a separate argument. In Python 3.13.5 as run here, JSON writes each finite float with its `repr` spelling. That spelling has enough digits to parse back to the same float, even when it is a short decimal such as `0.1`. Python's [floating-point tutorial](https://docs.python.org/3.13/tutorial/floatingpoint.html) explains this round-trip property; the [JSON decoder](https://docs.python.org/3.13/library/json.html#json.load) uses `float` for decimal or exponent tokens. The [CPython 3.13.5 encoder](https://github.com/python/cpython/blob/v3.13.5/Lib/json/encoder.py) and [its C implementation](https://raw.githubusercontent.com/python/cpython/v3.13.5/Modules/_json.c) use the float representation for finite values. This recovers the stored float, not the exact decimal originally written in the CSV.
5. JSON also preserves the ID strings and the order of the list entries. Thus decoding the canonical text recovers the normalized list of `[ID, seconds]` pairs. Equal canonical texts must decode to equal lists; replacing the inner lists with tuples recovers records equal to the validator's output. In the other direction, equal validated records give equal normalized lists and the same text. Normalizing signed zero is needed for that direction. These two arguments establish "equal exactly when" for this canonical form and runtime.
6. Encode that text as UTF-8 and take its SHA-256. The encoding preserves the canonical text; the fixed-length hash can still collide.
7. Reordered records: the list is in a different order, so the text differs and its digest normally differs (a hash collision remains possible). That is the right default here, because the earlier part showed that the order of additions can change a floating-point total. If order is declared irrelevant in the contract, sort the records by ID before serializing, and say so in the report.
8. Check by a different route: compare five files with both digests, check signed zeros, and require rejection of files that violate the validation rules. Then check that parsing recovers a normalized record list.

<!-- run:036-26 -->
```python
import csv
import hashlib
import json
import math
from pathlib import Path

def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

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

def content_digest(path):
    records = [[identifier, 0.0 if seconds == 0.0 else seconds]
               for identifier, seconds in read_measurements(path)]
    canonical = json.dumps(records, allow_nan=False, separators=(",", ":"))
    return canonical, hashlib.sha256(canonical.encode("utf-8")).hexdigest()

Path("a.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.50\n")
Path("b_crlf.csv").write_bytes(b"record_id,seconds\r\nr1,1.25\r\nr2,2.50\r\n")
Path("c_digits.csv").write_bytes(b'record_id,seconds\n"r1",1.250\nr2,2.5\n')
Path("d_changed.csv").write_bytes(b"record_id,seconds\nr1,1.25\nr2,2.51\n")
Path("e_reordered.csv").write_bytes(b"record_id,seconds\nr2,2.50\nr1,1.25\n")

print("canonical text of a.csv:", content_digest(Path("a.csv"))[0])
for name in ("a.csv", "b_crlf.csv", "c_digits.csv", "d_changed.csv", "e_reordered.csv"):
    path = Path(name)
    print(name.ljust(16), "file digest:", file_digest(path)[:10], "| content digest:", content_digest(path)[1][:10])

Path("positive_zero.csv").write_text("record_id,seconds\nr1,0.0\n", encoding="utf-8")
Path("negative_zero.csv").write_text("record_id,seconds\nr1,-0.0\n", encoding="utf-8")
print("signed zeros: equal records and equal canonical text/digest:",
      read_measurements(Path("positive_zero.csv")) == read_measurements(Path("negative_zero.csv")),
      content_digest(Path("positive_zero.csv")) == content_digest(Path("negative_zero.csv")))
broken = [
    ("empty file", ""),
    ("wrong header", "seconds,record_id\n1,r1\n"),
    ("missing field", "record_id,seconds\nr1\n"),
    ("surplus field", "record_id,seconds\nr1,1,extra\n"),
    ("empty ID", "record_id,seconds\n,1\n"),
    ("ID whitespace", "record_id,seconds\n r1,1\n"),
    ("duplicate ID", "record_id,seconds\nr1,1\nr1,2\n"),
    ("invalid token", "record_id,seconds\nr1,fast\n"),
    ("non-finite seconds", "record_id,seconds\nr1,nan\n"),
    ("negative seconds", "record_id,seconds\nr1,-1\n"),
    ("header only", "record_id,seconds\n"),
]
for reason, text in broken:
    path = Path("broken.csv")
    path.write_text(text, encoding="utf-8")
    try:
        content_digest(path)
    except ValueError as error:
        print(reason + ": rejected:", error)
    else:
        raise AssertionError(reason + " was accepted")
```
<!-- out:036-26 -->
```text
canonical text of a.csv: [["r1",1.25],["r2",2.5]]
a.csv            file digest: 8316a677a4 | content digest: 886224d6d0
b_crlf.csv       file digest: f8622a94b0 | content digest: 886224d6d0
c_digits.csv     file digest: db20d8b2bb | content digest: 886224d6d0
d_changed.csv    file digest: 829b431a0d | content digest: b168204fd1
e_reordered.csv  file digest: 716de83751 | content digest: 8aa9dc7308
signed zeros: equal records and equal canonical text/digest: True True
empty file: rejected: unexpected header
wrong header: rejected: unexpected header
missing field: rejected: record 2: wrong field count
surplus field: rejected: record 2: wrong field count
empty ID: rejected: record 2: invalid ID
ID whitespace: rejected: record 2: invalid ID
duplicate ID: rejected: record 3: duplicate ID
invalid token: rejected: could not convert string to float: 'fast'
non-finite seconds: rejected: record 2: invalid seconds
negative seconds: rejected: record 2: invalid seconds
header only: rejected: no measurements

```

The first three files have three different file digests and one content digest, `886224d6d0…`: they differ in line endings, quoting and trailing zeros only. The changed value and the reordered records each give a new content digest. The signed-zero pair gives equal records and equal canonical text/digest. Every broken fixture raises before any digest is returned. In the function, the list comprehension replaces only zero values and leaves record order intact; the final loop treats an accepted invalid fixture as a test failure. Record both digests in a report: the file digest says which bytes were read, and the content digest says which records the computation saw. Two limits: the content digest depends on this exact canonical form, so the form is part of the contract and needs a version; and matching digests remain subject to collisions. Cross-tool or cross-machine equality of the serialized float text is an assumption to test, not a guarantee established here.

**In Python, line by line.** `math.nextafter(0.1, math.inf)` gives the next representable float above `0.1`. The two nearby values must remain distinct in the canonical text. Predict whether decoding recovers each one.

<!-- run:036-32 -->
```python
import json
import math

values = [0.1, math.nextafter(0.1, math.inf), 0.0]
records = [["r" + str(index), value] for index, value in enumerate(values, start=1)]
canonical = json.dumps(records, allow_nan=False, separators=(",", ":"))
print("canonical:", canonical)
print("decoded records equal:", json.loads(canonical) == records)
for value in values:
    token = json.dumps(value, allow_nan=False)
    print("float:", repr(value), "| JSON token:", token, "| round trip:", json.loads(token) == value)
```
<!-- out:036-32 -->
```text
canonical: [["r1",0.1],["r2",0.10000000000000002],["r3",0.0]]
decoded records equal: True
float: 0.1 | JSON token: 0.1 | round trip: True
float: 0.10000000000000002 | JSON token: 0.10000000000000002 | round trip: True
float: 0.0 | JSON token: 0.0 | round trip: True
```

Line 4 chooses the nearby floats and zero. Line 5 pairs each with a distinct ID. Lines 6–8 serialize the list and compare the decoded list with it. The loop checks each duration separately. These examples illustrate the round-trip argument; they do not test every finite float or establish compatibility with other JSON tools.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pq036_files_and_data_validation.ipynb`](../../../notebooks/prereq_steps/pq036_files_and_data_validation.ipynb). It follows the lesson's order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after each cell it says what to notice. Lines marked `# <- edit me` are the ones to change. The five figures of this lesson are drawn live from parameters you can change (the text and the wrong encoding, the CSV line, the timeout limit, the range of token ids). It ends with five "Try it" tasks, each with a worked answer. All files are created in a temporary folder that the last cell removes.

## Sources

The original step-by-step layer recorded the sources below as checked on 2026-12-08. The first repair's independently reopened pages and supporting quotations are listed in its disposition (local/historical artifact omitted); the second review's checks are in the second disposition (local/historical artifact omitted). Pages opened for the third repair on 2026-12-09, with their supporting quotations, are recorded in the third disposition (local/historical artifact omitted). The Python pages are the documentation for version 3.13, which is the interpreter that ran every snippet here (3.13.5); the NumPy pages are for version 2.5 (the snippets ran on 2.5.4). The original lesson links to the 3.14 documentation; the added layer cites 3.13 so that the cited text matches the interpreter that produced the outputs.

**Primary sources**

1. Python Software Foundation. *The Python Standard Library*, "pathlib: Object-oriented filesystem paths". https://docs.python.org/3.13/library/pathlib.html (accessed 2026-12-08). Used for: the slash operator; `exists`, `open`, `read_bytes`, `cwd`, `resolve`, `is_absolute`.
2. Python Software Foundation. *The Python Standard Library*, "Built-in Functions": `open`, `float`, `sum`, `enumerate`. https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). Used for: relative paths and the working directory; the modes; text against binary mode; the platform-dependent default encoding; what text `float` accepts; the summation method since 3.12.
3. Python Software Foundation. *The Python Tutorial*, chapter 7, "Input and Output", section 7.2. https://docs.python.org/3.13/tutorial/inputoutput.html#reading-and-writing-files (accessed 2026-12-08). Used for: why `with` is used with files; `read()` at the end of a file.
4. Python Software Foundation. "Unicode HOWTO". https://docs.python.org/3.13/howto/unicode.html (accessed 2026-12-08). Used for: code points, encodings, and the two basic UTF-8 rules.
5. Yergeau, F. "UTF-8, a transformation format of ISO 10646", RFC 3629 (2003), section 3. https://www.rfc-editor.org/rfc/rfc3629 (accessed 2026-12-08). Used for: the bit patterns `110xxxxx 10xxxxxx`, code point ranges, and the exclusion of surrogate code points from UTF-8.
6. Python Software Foundation. *The Python Standard Library*, "tempfile: Generate temporary files and directories". https://docs.python.org/3.13/library/tempfile.html (accessed 2026-12-08). Used for: removal of a `TemporaryDirectory` and its contents.
7. Python Software Foundation. *The Python Standard Library*, "Built-in Exceptions". https://docs.python.org/3.13/library/exceptions.html (accessed 2026-12-08). Used for: `FileNotFoundError`, `FileExistsError`, `OverflowError`, `UnicodeDecodeError`.
8. Python Software Foundation. *The Python Standard Library*, "csv: CSV File Reading and Writing". https://docs.python.org/3.13/library/csv.html (accessed 2026-12-08). Used for: `newline=''` and its footnote; strings under default reader settings and floats under `QUOTE_NONNUMERIC`; `DictReader` with `restkey` and `restval`; `line_num`; the lack of one standard.
9. Shafranovich, Y. "Common Format and MIME Type for Comma-Separated Values (CSV) Files", RFC 4180 (2005). https://www.rfc-editor.org/rfc/rfc4180 (accessed 2026-12-08). Used for: quoting of fields that contain commas, line breaks or quotation marks.
10. Python Software Foundation. *The Python Standard Library*, "math: Mathematical functions": `isfinite`, `fsum`. https://docs.python.org/3.13/library/math.html (accessed 2026-12-08).
11. Python Software Foundation. *The Python Standard Library*, "sys: System-specific parameters and functions", `float_info`. https://docs.python.org/3.13/library/sys.html#sys.float_info (accessed 2026-12-08). Used for: the largest finite float.
12. Python Software Foundation. *The Python Standard Library*, "json: JSON encoder and decoder". https://docs.python.org/3.13/library/json.html (accessed 2026-12-08). Used for: the conversion tables; keys become strings; `sort_keys`; `allow_nan`; `object_pairs_hook`; `parse_constant`; repeated names; infinite and NaN values; `JSONDecodeError`.
13. Bray, T. (editor). "The JavaScript Object Notation (JSON) Data Interchange Format", RFC 8259 (2017). https://www.rfc-editor.org/rfc/rfc8259 (accessed 2026-12-08). Used for: "The names within an object SHOULD be unique".
14. Python Software Foundation. *The Python Standard Library*, "hashlib: Secure hashes and message digests". https://docs.python.org/3.13/library/hashlib.html (accessed 2026-12-08). Used for: `sha256`, `hexdigest`.
15. NumPy Developers. *NumPy user guide*, "Data types". https://numpy.org/doc/2.5/user/basics.types.html (accessed 2026-12-08). Used for: the overflow of 300 to 44 under C casting rules.
16. NumPy Developers. *NumPy reference*: `numpy.isfinite`, `numpy.nanmean`, `numpy.ndarray.astype`, `numpy.flatnonzero`. https://numpy.org/doc/2.5/reference/generated/numpy.isfinite.html and the neighbouring pages (accessed 2026-12-08).
17. NumPy Developers. [numpy.asarray](https://numpy.org/doc/2.5/reference/generated/numpy.asarray.html) and [numpy.ndarray.size](https://numpy.org/doc/2.5/reference/generated/numpy.ndarray.size.html) (accessed 2026-12-08). Used for array conversion, reuse and element counts in the NaN check.
18. Python Software Foundation. [unittest](https://docs.python.org/3.13/library/unittest.html) and [os.path](https://docs.python.org/3.13/library/os.path.html) (accessed 2026-12-08). Used for Problem 5's suite loader, text runner and path cleanup in the printed report.

19. NumPy Developers. [Scalar types, `numpy.single`](https://numpy.org/doc/2.5/reference/arrays.scalars.html#numpy.single) and [numpy.finfo](https://numpy.org/doc/2.5/reference/generated/numpy.finfo.html) (accessed 2026-12-08). Used for float32's stored bits and the implicit leading bit.
20. Oracle. [Numerical Computation Guide, chapter 2, IEEE Arithmetic](https://docs.oracle.com/cd/E19059-01/stud.10/819-0499/ncg_math.html), section 2.1.1 (accessed 2026-12-08). Used for single precision's 24 significant bits and rounding to nearest with ties to even.

21. W3C. [XML 1.0, fifth edition, section 4.3.3](https://www.w3.org/TR/2008/REC-xml-20081126/#charencoding) (accessed 2026-12-09). Used for encoding declarations inside files.
22. Python Software Foundation. [Python 3.13, Floating-Point Arithmetic](https://docs.python.org/3.13/tutorial/floatingpoint.html), [JSON decoder](https://docs.python.org/3.13/library/json.html#json.load), and CPython 3.13.5's [Python encoder](https://github.com/python/cpython/blob/v3.13.5/Lib/json/encoder.py) and [C encoder](https://raw.githubusercontent.com/python/cpython/v3.13.5/Modules/_json.c) (accessed 2026-12-09). Used for conversion rounding, callback handling, and the finite-float round trip in Problem 7. Cross-tool canonical-text equality remains unverified.

**Secondary sources to expand with**

1. Karpathy, A. "A Recipe for Training Neural Networks" (2019). https://karpathy.github.io/2019/04/25/recipe/ (accessed 2026-12-08). Its section "Neural net training fails silently" is quoted in this lesson; its first step, "Become one with the data", is the practice of looking at the data before modelling.
2. Northcutt, C. G., Athalye, A., Mueller, J. "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" (2021). https://arxiv.org/abs/2103.14749 (accessed 2026-12-08; abstract read). The measured rate of label errors in ten widely used test sets, quoted in this lesson.
3. Gebru, T., Morgenstern, J., Vecchione, B., Wortman Vaughan, J., Wallach, H., Daumé III, H., Crawford, K. "Datasheets for Datasets" (2018). https://arxiv.org/abs/1803.09010 (accessed 2026-12-08; abstract read). Proposes "that every dataset be accompanied with a datasheet that documents its motivation, composition, collection process, recommended uses, and so on".
4. Sculley, D., and co-authors. "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015. https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html (accessed 2026-12-08; abstract read). On the long-term cost of data dependencies in machine-learning systems; a next step after this lesson's small validators.

**Unverified**

- The statement that `np.argmin` returns the position of a NaN when one is present is reported from the run in this lesson (NumPy 2.5.4, index 1 for the array shown). The `numpy.argmin` page that was read does not state the rule, so it is given as observed behaviour only.
- The remark in Problem 7 that `float` and `json.dumps` write a 64-bit float the same way on every machine rests on Python's documented shortest-repr float printing; no page was read for this lesson that states it as a cross-platform guarantee, so treat it as an assumption to test.
- The secondary sources 2, 3 and 4 were read as abstracts only.

[Previous lesson](035_errors_modules_and_testing.md) · [Next lesson](../05_calculus/037_real_numbers_sequences_and_completeness.md) · [Course map](../../COURSE_MAP.md)
