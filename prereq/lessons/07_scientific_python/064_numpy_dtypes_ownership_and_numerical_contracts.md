# 064 NumPy dtypes, ownership, and numerical contracts

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each expression, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Five rules get the most room, because each one causes a bug that prints no error: what a dtype is and how casting changes values, integer overflow, silent upcasting, in-place operations against new arrays, and who owns the memory. For each rule you will see the bug it causes in real code and the assertion that catches it, and each rule is quoted from the NumPy 2.5 manual or the Python 3.13 documentation with its link. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The added snippets were run with Python 3.13.5 and NumPy 2.5.4 on 2026-12-08; the seven code blocks of the original text were run again on that interpreter and print their "Expected output" lines exactly.

## Prerequisites

Use [059](059_iterators_generators_and_batching.md) and [060](060_classes_methods_and_object_contracts.md) for Python objects, methods, mutation, and contracts; [061](061_array_storage_shapes_strides_and_indexing.md) for logical arrays and addresses; [062](062_broadcasting_reductions_and_matrix_derivatives.md) for exact array derivatives; and [063](063_floating_point_rounding_and_error.md) for floating-point representation and error. The formulas below use finite real coordinates. The implementation uses plain NumPy arrays with explicit dtypes.

The examples were executed with the repository's `.venv/bin/python` on the Linux CLI host `example-gpu-host`: CPython 3.14.8 and NumPy 2.5.3, checked on 2026-10-04. Each Python block imports everything it needs and runs independently. No network access, random draw, dataset, or neighboring example is required. Expected outputs describe that checked environment. In particular, the value-preserving casting option below requires NumPy 2.4 or later.

## Learning goals

Translate an exact array identity into an implementation with explicit shape, dtype, ownership, and error policies. Predict when indexing returns shared storage, when conversion allocates, and what byte strides measure. Reject a target whose shape expresses the wrong objective even when broadcasting succeeds. Choose reduction axes and accumulator dtypes deliberately, distinguish entrywise multiplication from matrix products, and judge numerical agreement only after validating the objects being compared.

## An ndarray adds a representation to a logical array

Lesson 061 defined an array as one value at each legal index. A NumPy **ndarray**, read “n-dimensional array,” is a Python object that attaches metadata to stored entries. For the ordinary numerical arrays in this lesson, metadata includes a shape, a dtype, and byte strides. The **dtype**, or data type, specifies the representation of each entry, including its numeric kind and width. All entries of one such array have the same dtype. This does not mean they have the same numerical value. [NumPy array data types](https://numpy.org/doc/stable/user/basics.types.html).

In `import numpy as np`, np is an ordinary module alias. `np.array([[1,2],[3,4]], dtype=np.float64)` constructs an array from two equal-length rows. The shape is `(2,2)`; `a.ndim` counts axes, `a.size` counts entries, and `a.itemsize` counts bytes per entry. These are attributes, not methods to call. `a.tolist()` is a method producing ordinary nested Python lists for inspection. Printing those lists keeps our examples independent of array display formatting.

The mathematical set of real numbers does not select a machine representation. Here float64 uses eight bytes per entry and the binary64 precision studied in 063. Float32 uses four bytes and fewer significant bits. An int8 array uses signed eight-bit integers, whose range is −128 through 127. Unlike Python integers, a fixed-width integer array cannot grow an entry's representation when an arithmetic result exceeds its range. Check chosen limits with `np.iinfo` for integers and `np.finfo` for floating-point types.

Object arrays have a different purpose: their entries hold references to Python objects. A copied object array can still share mutable objects reached through those references. [NumPy copy semantics](https://numpy.org/doc/stable/reference/generated/numpy.copy.html). Our numerical interface excludes object, complex, Boolean, and integer dtypes instead of treating any object with a shape as a valid real float64 matrix. This is a deliberate interface policy, not a claim that NumPy cannot work with those other dtypes.

### Step by step: what an ndarray stores, and what a dtype decides

This part takes the section above one idea at a time: the array's five pieces of metadata, what "the same numbers in another dtype" means, the range of each integer dtype read from its bit count, and the first of the five rules: a fixed-width integer cannot grow.

#### Idea 1: the metadata, one attribute at a time

**Say it aloud.** Read `a.dtype` as "a dot d-type"; by meaning, "how each entry of a is stored". Read `np.float64` as "N-P dot float sixty-four"; by meaning, "a binary64 float, eight bytes". Read `a.shape == (2, 2)` as "a has shape two by two". Read `a.itemsize` as "the number of bytes one entry takes", and `a.nbytes` as "the number of bytes all entries take".

**How to think about it.**

1. *What kind of object is `a`?* A Python object of type `ndarray`. It holds a block of bytes (the **buffer**) and a few facts about how to read the block.
2. *What are those facts?* The shape (how many entries along each axis), the dtype (how many bytes one entry takes and how those bytes become a number), and the strides (how many bytes to step to reach the next entry along each axis; a later section takes strides apart).
3. *What can I compute from them?* `size` is the product of the shape. `nbytes` is `size × itemsize`.
4. *What is the dtype not?* It is not a property of each number. One array has one dtype, and every entry uses it. The entries `1.0` and `4.0` differ in value and agree in dtype.
5. *What should I check before trusting an array?* Its `shape` and its `dtype`. Printing the values shows neither reliably: `[1, 2]` as int8 and as int64 print the same.

**By hand, every step.** The array `[[1, 2], [3, 4]]` stored as float64.

1. Shape: two rows, each of two entries: `(2, 2)`.
2. `ndim`: the shape has two numbers, so two axes: `2`.
3. `size`: `2 × 2 = 4` entries.
4. `itemsize`: float64 is 64 bits, and `64 ÷ 8 = 8` bytes.
5. `nbytes`: `4 × 8 = 32` bytes.

The same four numbers stored as int8: `itemsize` is `8 ÷ 8 = 1`, so `nbytes = 4 × 1 = 4`. Stored as float32: `itemsize = 32 ÷ 8 = 4`, `nbytes = 16`.

**In Python, line by line.** `np.array(rows, dtype=...)` builds the array; the `dtype=` argument chooses the representation. The loop at the end builds the same four values six times, once per dtype. `f"{name:8s}"` is a formatted string that prints `name` padded to eight characters, so the columns line up.

<!-- run:064-01 -->
```python
import numpy as np

a = np.array([[1, 2], [3, 4]], dtype=np.float64)       # two rows of two entries, each stored as a float64
print("type      :", type(a).__name__)
print("shape     :", a.shape)                           # (rows, columns)
print("ndim      :", a.ndim)                            # number of axes
print("size      :", a.size)                            # number of entries: 2 * 2
print("dtype     :", a.dtype)                           # how each entry is stored
print("itemsize  :", a.itemsize, "bytes per entry")
print("nbytes    :", a.nbytes, "bytes in total =", a.size, "*", a.itemsize)

for name in ("int8", "uint8", "int32", "int64", "float32", "float64"):
    same_values = np.array([[1, 2], [3, 4]], dtype=name)    # the same four numbers, another representation
    print(f"{name:8s} itemsize {same_values.itemsize}  nbytes {same_values.nbytes:2d}  values {same_values.tolist()}")
```
<!-- out:064-01 -->
```text
type      : ndarray
shape     : (2, 2)
ndim      : 2
size      : 4
dtype     : float64
itemsize  : 8 bytes per entry
nbytes    : 32 bytes in total = 4 * 8
int8     itemsize 1  nbytes  4  values [[1, 2], [3, 4]]
uint8    itemsize 1  nbytes  4  values [[1, 2], [3, 4]]
int32    itemsize 4  nbytes 16  values [[1, 2], [3, 4]]
int64    itemsize 8  nbytes 32  values [[1, 2], [3, 4]]
float32  itemsize 4  nbytes 16  values [[1.0, 2.0], [3.0, 4.0]]
float64  itemsize 8  nbytes 32  values [[1.0, 2.0], [3.0, 4.0]]
```

Each line agrees with the hand count. The value lists are the same in every row; only the storage differs. Float dtypes print `1.0` where integer dtypes print `1`, which is the only hint the values give about the dtype.

**Common mistake.** Calling an attribute as if it were a method: `a.shape()` raises `TypeError: 'tuple' object is not callable`, because `a.shape` is already the tuple. `shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes` and `strides` are attributes; `tolist()`, `copy()`, `astype()` and `sum()` are methods and need the parentheses.

#### Idea 2: an integer dtype is a fixed number of bits

**Say it aloud.** Read `int8` as "int eight": "a signed whole number in eight bits". Read `uint8` as "you-int eight": "an unsigned whole number in eight bits"; unsigned means zero or positive only. Read `np.iinfo(np.int8).max` as "the largest value an int8 can hold".

**How to think about it.**

1. *How many different patterns do `n` bits have?* Each bit is 0 or 1, so `2ⁿ` patterns. Eight bits: `2⁸ = 256`.
2. *Which numbers do the patterns stand for?* For an unsigned type, `0` through `2ⁿ − 1`. For a signed type, half the patterns are given to negative numbers: `−2ⁿ⁻¹` through `2ⁿ⁻¹ − 1`.
3. *Which half?* The patterns whose first bit is 1. This scheme is called **two's complement**: a pattern that reads as `p` when unsigned stands for `p − 2ⁿ` when signed, if its first bit is 1. So the byte `11110000`, which is 240 as unsigned, is `240 − 256 = −16` as int8.
4. *What happens to a result outside the range?* There is no pattern for it. A later idea shows what is stored instead.
5. *How does this differ from Python's own `int`?* The Python documentation says: "Integers have unlimited precision" ([Built-in Types, Python 3.13](https://docs.python.org/3.13/library/stdtypes.html)). A Python `int` uses as many bytes as the number needs. A NumPy integer has the width its dtype names, always.

**By hand, every step.** The limits of int8, uint8 and int32.

1. int8: `n = 8`. Smallest: `−2⁷ = −128`. Largest: `2⁷ − 1 = 127`. There are 128 negative values (`−128` through `−1`) and `127 − 0 + 1 = 128` nonnegative values (`0` through `127`, including zero). Count: `128 + 128 = 256` values, and `256 = 2⁸`.
2. uint8: smallest `0`, largest `2⁸ − 1 = 255`.
3. int32: smallest `−2³¹ = −2,147,483,648`; largest `2³¹ − 1 = 2,147,483,647`, a little over two thousand million.

The bits of −16 as int8:

1. A negative `v` is stored as the unsigned number `v + 256`: `−16 + 256 = 240`.
2. 240 in base two: `240 = 128 + 64 + 32 + 16`, so the bits worth 128, 64, 32 and 16 are 1 and the rest are 0: `11110000`.
3. Check by reading back: first bit is 1, so the value is `240 − 256 = −16`.

**In Python, line by line.** `np.iinfo(name)` returns the limits; the NumPy manual calls it "Machine limits for integer types", with attributes `bits`, `min` and `max` ([numpy.iinfo](https://numpy.org/doc/stable/reference/generated/numpy.iinfo.html)). `stored.view(np.uint8)` makes a second array that reads the same byte as an unsigned number; no value is converted, only the reading rule changes. `f"{as_unsigned:08b}"` prints a whole number in base two, padded with zeros to eight digits. The last three lines put Python's integer and NumPy's int64 side by side at the top of the int64 range.

<!-- run:064-02 -->
```python
import numpy as np

for name in ("int8", "uint8", "int16", "int32", "int64"):
    info = np.iinfo(name)                               # machine limits of an integer dtype
    print(f"{name:6s} bits {info.bits:2d}  min {info.min}  max {info.max}")

# The eight stored bits of some int8 values. view(np.uint8) rereads the same byte as an unsigned number.
for value in (0, 1, 127, -128, -16, -1):
    stored = np.array([value], dtype=np.int8)
    as_unsigned = int(stored.view(np.uint8)[0])
    print(f"int8 {value:5d}  bits {as_unsigned:08b}  the same byte read as uint8: {as_unsigned}")

python_int = 2**63 - 1                                  # the largest int64 value, as a Python int
print("Python int + 1 :", python_int + 1)               # Python makes the integer longer
numpy_int = np.array([2**63 - 1], dtype=np.int64)
print("int64 array + 1:", (numpy_int + 1).tolist())     # eight bytes cannot hold 2**63
```
<!-- out:064-02 -->
```text
int8   bits  8  min -128  max 127
uint8  bits  8  min 0  max 255
int16  bits 16  min -32768  max 32767
int32  bits 32  min -2147483648  max 2147483647
int64  bits 64  min -9223372036854775808  max 9223372036854775807
int8     0  bits 00000000  the same byte read as uint8: 0
int8     1  bits 00000001  the same byte read as uint8: 1
int8   127  bits 01111111  the same byte read as uint8: 127
int8  -128  bits 10000000  the same byte read as uint8: 128
int8   -16  bits 11110000  the same byte read as uint8: 240
int8    -1  bits 11111111  the same byte read as uint8: 255
Python int + 1 : 9223372036854775808
int64 array + 1: [-9223372036854775808]
```

Read the last two lines slowly. Python's integer went from `2⁶³ − 1` (63 binary digits) to `2⁶³` (64 binary digits) and printed `9223372036854775808` accurately. Both decimal displays have 19 digits. The int64 array printed `−9223372036854775808`, the *smallest* int64. No error and no warning appeared. The NumPy manual states the rule: "The behaviour of NumPy and Python integer types differs significantly for integer overflows and may confuse users expecting NumPy integers to behave similar to Python's int. Unlike NumPy, the size of Python's int is flexible. This means Python integers may expand to accommodate any integer and will not overflow." ([Data types: Overflow errors, NumPy v2.5 Manual](https://numpy.org/doc/stable/user/basics.types.html)).

**Picture.** Look first at the top of the circle: `0`, with `−1` immediately to its left. Going clockwise from 0 the values rise to 127 at the bottom. The thick black bar at the bottom is the jump: one step past 127 is −128, and from there the values rise again to −1 and close the circle at 0. Then follow the dashed arc: it starts at the round marker at 120 and goes 120 more steps clockwise, which is what `120 × 2 = 120 + 120` asks for. It crosses the bar and stops at the square marker, −16. The arithmetic was done correctly on the circle; the circle is too short for the answer 240.

![The 256 int8 values arranged clockwise on a circle from 0 through 127, jumping to -128 and rising to -1, with a dashed arc from 120 that crosses the jump and stops at -16](../../figures/064_int8_wheel.png)

**Why a researcher cares.** Image pixels are usually uint8, token and class labels are often int32 or int64, and counts are whatever the code that produced them chose. Each of those arrays has a hard range, and arithmetic past it returns ordinary-looking numbers. An accuracy of 44 correct out of 300 examples, a pixel difference of 228, or a negative count are overflow results that no error message announced. The habit this section builds is to ask of every integer array: what is its dtype, and what is the largest result my next operation can produce?

## Conversion is a numerical operation, not just a new label

**Casting** converts stored values to another dtype. `a.astype(np.int64)` allows conversions that lose information by default. For finite in-range values, converting 1.5 to an integer yields one. An explicit destination dtype answers “where will these values be stored?”; it does not answer “was information lost?” The `casting="same_kind"` policy permits float64-to-float32 conversion, which can round. The newer `casting="same_value"` policy rejects a conversion if these actual values would change, including rounding or integer overflow. [NumPy astype contract](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html).

A conversion cannot reconstruct information already lost. If an intended input was rounded when first stored as float32, subsequently converting that stored value to float64 preserves the rounded value with greater available precision; it does not retrieve the intended real input. This is lesson 063's separation between intention, stored value, and display.

**Promotion** chooses a dtype for an operation from its operands. In current NumPy, adding a Python float to a float32 array can preserve float32; a Python float literal is not a reliable request for float64 computation. A NumPy float64 scalar instead contributes its explicit dtype. This distinction belongs to NumPy's promotion rules, not Python's ordinary scalar arithmetic rules. [NumPy scalar promotion](https://numpy.org/doc/stable/reference/arrays.promotion.html).

Predict the overflow and the two accepted or rejected casts before executing:

```python
import numpy as np

small = np.array([120], dtype=np.int8)
print("integer range", np.iinfo(np.int8).min, np.iinfo(np.int8).max)
print("narrow product", (small * 2).tolist())
print("widen before product", (small.astype(np.int64) * 2).tolist())
x = np.array([1.0, 1.5], dtype=np.float32)
print("metadata", x.shape, x.ndim, x.size, x.itemsize, x.dtype)
print("Python scalar result", (x + 0.5).dtype)
print("NumPy scalar result", (x + np.float64(0.5)).dtype)
print("default integer cast", x.astype(np.int64).tolist())
try:
    x.astype(np.int64, casting="same_value")
except ValueError:
    print("changed values rejected")
exact = np.array([1.0, 2.0], dtype=np.float64)
print("exact integer cast", exact.astype(np.int64, casting="same_value").tolist())
rounded = np.array([2**24 + 1], dtype=np.float32)
print("widened stored value", rounded.astype(np.float64).tolist())
```

Expected output:

```text
integer range -128 127
narrow product [-16]
widen before product [240]
metadata (2,) 1 2 4 float32
Python scalar result float32
NumPy scalar result float64
default integer cast [1, 1]
changed values rejected
exact integer cast [1, 2]
widened stored value [16777216.0]
```

The narrow result is 240 reduced modulo 256 and interpreted as a signed eight-bit integer: 240−256=−16. Widening that result afterward would merely preserve −16. The repair widens the input before multiplication. Similarly, float32 cannot retain the increment from 2²⁴ to 2²⁴+1 under nearest rounding. Checking finiteness would accept the rounded value; finite does not mean exact.

### Step by step: casting, integer overflow and promotion, each predicted and then run

This part takes the section above one rule at a time. Rule one: a cast can change values, and the default cast does not tell you. Rule two: integer arithmetic wraps without an error. Rule three: promotion finds a common dtype, but the operation's own rules also determine its output dtype. The output may be wider than you wanted. Each rule comes with its sentence from the NumPy manual, a prediction you make before running, the bug it causes, and the assertion that catches the bug.

#### Idea 1: what a cast does to a value

**Say it aloud.** Read `a.astype(np.int8)` as "a, as type int eight": "a new array holding a's values converted to int8". Read `casting="same_value"` as "casting equals same value": "refuse the conversion if any value would change". Read `240 mod 256` as "240 modulo 256": "the remainder after dividing 240 by 256".

**How to think about it.**

1. *What kind of operation is a cast?* A function applied to every entry: old value in, new value out, in the new dtype. It is arithmetic, and it can lose information.
2. *When does it lose nothing?* When every value already has an exact representation in the target dtype: `2.0` to an integer, `100` from int64 to int8, any uint8 to float32.
3. *What does integer-to-narrower-integer do to a value that does not fit?* It keeps the low bits. The manual: "NumPy follows C casting rules, so that value would overflow and become 44 `(300 - 256)`" ([Data types, NumPy v2.5 Manual](https://numpy.org/doc/stable/user/basics.types.html)). For a target of `n` bits, keep the remainder modulo `2ⁿ`. Read it as unsigned for a `uint` dtype; for a signed dtype, subtract `2ⁿ` if the remainder is at least `2ⁿ⁻¹`. Thus int8 uses modulo 256 read as signed, while uint8 reads the same eight bits as unsigned.
4. *What does float-to-integer do?* It drops the fraction: toward zero, with no rounding. `1.9` becomes `1` and `−1.9` becomes `−1`.
5. *What does float64-to-float32 do?* It rounds to the nearest float32, as lesson 063 described for any rounding to a grid.
6. *What does the default allow?* Everything. The manual on `astype`: the `casting` argument "Defaults to 'unsafe' for backwards compatibility", and "'unsafe' means any data conversions may be done" ([numpy.ndarray.astype](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html)).

**By hand, every step.** Cast each whole number to int8. The rule: compute `r = n mod 256` (a remainder from 0 to 255); if `r ≥ 128`, the stored value is `r − 256`; otherwise it is `r`.

1. `n = 240`: `240 mod 256 = 240`. `240 ≥ 128`, so `240 − 256 = −16`.
2. `n = 300`: `300 = 1 × 256 + 44`, remainder `44`. `44 < 128`, so `44`.
3. `n = −129`: add 256 until the number is from 0 to 255: `−129 + 256 = 127`. `127 < 128`, so `127`. A value one below the smallest int8 became the largest int8.
4. `n = 255`: remainder `255`. `255 ≥ 128`, so `255 − 256 = −1`.
5. `n = 128`: remainder `128`. `128 ≥ 128`, so `128 − 256 = −128`.
6. `n = 127` and `n = −128` are in range and stay as they are (`−128 + 256 = 128`, then `128 − 256 = −128`).

Predict before you run: what does `casting="same_value"` do with `[1.0, 2.0]`, with `[1.0, 2.5]` and with `[1.0, 300.0]`, each cast to int8?

**In Python, line by line.** `wrap_int8` is the hand rule; in Python, `n % 256` is already a remainder from 0 to 255 even for negative `n`. The `assert` line stops the program if the rule and NumPy disagree. `try: ... except ValueError as error:` runs the cast and, if it raises `ValueError`, prints the message instead of stopping.

<!-- run:064-03 -->
```python
import numpy as np

def wrap_int8(n):
    """What an int8 keeps of the whole number n: the remainder modulo 256, read as a signed byte."""
    r = n % 256                      # a remainder from 0 to 255
    return r - 256 if r >= 128 else r

cases = [240, 300, -129, 255, 128, 127, -128]
by_hand = [wrap_int8(n) for n in cases]
by_numpy = np.array(cases, dtype=np.int64).astype(np.int8).tolist()   # the default cast
print("values      :", cases)
print("by the rule :", by_hand)
print("by astype   :", by_numpy)
assert by_hand == by_numpy

print("float to int:", np.array([1.9, -1.9, 2.5, 3.5]).astype(np.int64).tolist())   # toward zero, no rounding
print("to float32  :", np.array([0.1, 16777217.0]).astype(np.float32).tolist())     # rounds to the float32 grid

for values in ([1.0, 2.0], [1.0, 2.5], [1.0, 300.0]):
    source = np.array(values, dtype=np.float64)
    try:
        result = source.astype(np.int8, casting="same_value").tolist()
        print("same_value", values, "->", result)
    except ValueError as error:
        print("same_value", values, "-> ValueError:", error)
```
<!-- out:064-03 -->
```text
values      : [240, 300, -129, 255, 128, 127, -128]
by the rule : [-16, 44, 127, -1, -128, 127, -128]
by astype   : [-16, 44, 127, -1, -128, 127, -128]
float to int: [1, -1, 2, 3]
to float32  : [0.10000000149011612, 16777216.0]
same_value [1.0, 2.0] -> [1, 2]
same_value [1.0, 2.5] -> ValueError: could not cast 'same_value' double to byte
same_value [1.0, 300.0] -> ValueError: could not cast 'same_value' double to byte
```

The rule and `astype` agree on all seven values. The three `same_value` casts: the first succeeds because 1.0 and 2.0 are whole and in range; the second fails because of the fraction in 2.5; the third fails because 300 is outside int8. The manual's sentence for this option: "'same_value' means any data conversions may be done, but the values must not change, including rounding of floats or overflow of ints", and "New in version 2.4: Support for `'same_value'` was added." The error message uses C type names: `double` is float64 and `byte` is int8.

**Common mistake.** Reading the names "safe" and "same_kind" as promises about your values. They are rules about dtype pairs, decided without looking at any number. The next snippet asks `np.can_cast` which pairs each rule allows. The manual's definitions: "'safe' means only casts which can preserve values are allowed", and "'same_kind' means only safe casts or casts within a kind, like float64 to float32, are allowed" ([numpy.can_cast](https://numpy.org/doc/stable/reference/generated/numpy.can_cast.html)). A **kind** is a family of dtypes. For the numeric types here, `same_kind` also permits moving upward in the order Boolean → unsigned integer → signed integer → float → complex, even if values change. Thus `uint8 → int8` and `int32 → float32` are allowed, but `int8 → uint8` and `float64 → int64` are not. Signed and unsigned integers remain distinct kinds; the table below checks both directions.

<!-- run:064-04 -->
```python
import numpy as np

pairs = [("int8", "int16"), ("int16", "int8"), ("int64", "float64"), ("int32", "float32"),
         ("float64", "float32"), ("float64", "int64"), ("uint8", "int8"), ("int8", "uint8"), ("uint8", "int16")]
print(f"{'from':8s} {'to':8s} {'safe':6s} {'same_kind':10s} unsafe")
for source, target in pairs:
    answers = [np.can_cast(source, target, casting=rule) for rule in ("safe", "same_kind", "unsafe")]
    print(f"{source:8s} {target:8s} {str(answers[0]):6s} {str(answers[1]):10s} {answers[2]}")

# Why int64 -> float64 is called "safe" although it can change a value: the rule looks at kinds and
# widths, not at your numbers. 2**53 + 1 needs 54 significant bits; float64 has 53.
big = np.array([2**53 + 1], dtype=np.int64)
print("int64 value    :", big.tolist())
print("after float64  :", [int(v) for v in big.astype(np.float64)])
try:
    big.astype(np.float64, casting="same_value")
except ValueError as error:
    print("same_value says:", error)
```
<!-- out:064-04 -->
```text
from     to       safe   same_kind  unsafe
int8     int16    True   True       True
int16    int8     False  True       True
int64    float64  True   True       True
int32    float32  False  True       True
float64  float32  False  True       True
float64  int64    False  False      True
uint8    int8     False  True       True
int8     uint8    False  False      True
uint8    int16    True   True       True
int64 value    : [9007199254740993]
after float64  : [9007199254740992]
same_value says: could not cast 'same_value' long to double
```

Two rows deserve a second look. `float64 → float32` is `same_kind`: allowed under that rule although it rounds. And `int64 → float64` is `safe` although the final three lines show it changing `2⁵³ + 1` to `2⁵³`: float64 has 53 significant bits (lesson 063), and `2⁵³ + 1` needs 54. Only `same_value` looked at the number and refused. In its message `long` is int64 and `double` is float64.

#### Idea 2: integer overflow, the bug and the assertion

**Say it aloud.** Read "the result wraps" as "the result is the true result plus or minus a whole number of 256s (for eight bits), chosen to land in range". Read `image - 128` as "image minus 128, entry by entry".

**How to think about it.**

1. *What is the true result?* Compute it in whole numbers first, ignoring the dtype.
2. *Does it fit?* Compare it with `np.iinfo(dtype).min` and `.max`.
3. *If it does not fit, what is stored?* The same remainder rule as the cast: the low bits of the true result.
4. *Will NumPy tell me?* For arrays, no. The manual, on integer sums: "Arithmetic is modular when using integer types, and no error is raised on overflow." ([numpy.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html)). "Modular" is the remainder rule.
5. *What would catch it?* One of three checks: a bound computed beforehand with Python integers; the same computation in a wider dtype, compared with the narrow one; or a reference computed with Python integers.

**By hand, every step.** A two-by-two image stored as uint8 with pixels `100, 200, 30, 250`. A common preprocessing step subtracts 128 so that values are centred around zero.

1. `100 − 128 = −28` in whole numbers. uint8 holds 0 to 255, so −28 does not fit. Stored: `−28 + 256 = 228`.
2. `200 − 128 = 72`. Fits. Stored: `72`.
3. `30 − 128 = −98`. Does not fit. Stored: `−98 + 256 = 158`.
4. `250 − 128 = 122`. Fits. Stored: `122`.

The dark pixel 30 became 158, brighter than the light pixel 250, which became 122. The order of the pixels has changed, and nothing was reported.

**In Python, line by line.** `image - 128`: by the promotion rule of Idea 3 the Python integer 128 takes the array's dtype, so the result is uint8. `image.astype(np.int16) - 128` converts first; int16 holds −32768 to 32767, enough for every difference of two bytes. `image.tolist()` gives nested lists of Python `int`, so the list comprehension computes the reference in arithmetic that cannot overflow. The last `try` shows the one case NumPy does refuse: a Python integer that cannot be converted to the array's dtype at all.

<!-- run:064-06 -->
```python
import numpy as np

# A tiny "image": pixel brightness from 0 (black) to 255 (white), stored one byte per pixel.
image = np.array([[100, 200], [30, 250]], dtype=np.uint8)

# The bug: subtract the middle value 128 to centre the pixels around zero.
centred_wrong = image - 128
print("dtype of image - 128 :", centred_wrong.dtype)
print("image - 128          :", centred_wrong.tolist())

# The repair: choose a dtype that can hold negative numbers BEFORE the subtraction.
centred = image.astype(np.int16) - 128
print("int16 first          :", centred.tolist())

# The reference uses Python integers, which cannot overflow.
expected = [[int(p) - 128 for p in row] for row in image.tolist()]
print("Python integers      :", expected)
print("wrong == expected    :", centred_wrong.tolist() == expected)
print("repaired == expected :", centred.tolist() == expected)
try:
    assert centred_wrong.tolist() == expected, "integer overflow"
except AssertionError as error:
    print("assertion caught the bug:", error)
assert centred.tolist() == expected

# A bound check that needs no second computation: will every result fit in the dtype?
low, high = int(image.min()) - 128, int(image.max()) - 128
info = np.iinfo(image.dtype)
print("results span", low, "to", high, "; uint8 holds", info.min, "to", info.max,
      "; fits:", info.min <= low and high <= info.max)

try:
    image - 300                                         # a Python integer that uint8 cannot hold at all
except OverflowError as error:
    print("image - 300 raises   :", error)
```
<!-- out:064-06 -->
```text
dtype of image - 128 : uint8
image - 128          : [[228, 72], [158, 122]]
int16 first          : [[-28, 72], [-98, 122]]
Python integers      : [[-28, 72], [-98, 122]]
wrong == expected    : False
repaired == expected : True
assertion caught the bug: integer overflow
results span -98 to 122 ; uint8 holds 0 to 255 ; fits: False
image - 300 raises   : Python integer 300 out of bounds for uint8
```

The uint8 result has the hand values `228, 72, 158, 122`; its first and third entries are wrong. Printing the comparison with the Python-integer reference exposes the discrepancy but does not stop execution. The `assert` statement raises `AssertionError` for the wrong result; the `except` block catches it so this demonstration can continue. The repaired result passes its assertion. The bound check reached the same verdict without doing the subtraction: results from −98 to 122 do not fit in 0 to 255. The final line is the manual's rule for Python integers: "`np.int8(1) + 1000` cannot continue because `1000` exceeds the maximum value of an `int8`" ([Data type promotion, NumPy v2.5 Manual](https://numpy.org/doc/stable/reference/arrays.promotion.html)). For this subtraction, NumPy checks whether the *operand* fits the dtype; it does not check whether the *result* does.

A second case, with multiplication, shows what `np.errstate` can and cannot do for integers. The statement `with np.errstate(over="raise"):` temporarily requests an exception on overflow inside its indented block. `with` enters a **context manager**, an object that sets up a temporary context and restores the previous setting when the block ends, even after an exception. The finite-inputs section explains the other error settings. Predict: `100,000 × 100,000` is `10¹⁰`. Does it fit in int32, whose largest value is 2,147,483,647?

<!-- run:064-07 -->
```python
import numpy as np

# Arrays wrap silently. NumPy integer SCALARS can be asked to report overflow; arrays cannot.
side = np.array([100_000], dtype=np.int32)
print("int32 array product :", (side * side).tolist(), " true value:", 100_000 * 100_000)

with np.errstate(over="raise"):                         # ask for an exception on overflow
    try:
        np.int32(100_000) * np.int32(100_000)           # two NumPy scalars
    except FloatingPointError as error:
        print("int32 scalar product: FloatingPointError:", error)
    print("array, same request :", (side * side).tolist())    # still silent

# Three checks for the array case; assert turns a failed comparison into an exception.
wide = side.astype(np.int64) * side.astype(np.int64)    # 1. redo the arithmetic in a wider dtype
print("wide product        :", wide.tolist(), " agrees with narrow:", bool((wide == side * side).all()))
try:
    assert np.array_equal(wide, side * side), "integer overflow"
except AssertionError as error:
    print("assertion caught the bug:", error)
largest = max(abs(int(side.min())), abs(int(side.max())))  # 2. convert BEFORE taking absolute values
print("bound               :", largest * largest, "<=", np.iinfo(np.int32).max, "is",
      largest * largest <= np.iinfo(np.int32).max)
python_product = [int(v) * int(v) for v in side]        # 3. Python integers as the reference
print("Python reference    :", python_product)

# A boundary case: abs(int32.min) itself overflows if computed in int32.
boundary = np.array([-2**31, 1], dtype=np.int32)
old_bound = int(np.abs(boundary).max())
new_bound = max(abs(int(boundary.min())), abs(int(boundary.max())))
print("boundary old/new abs:", old_bound, new_bound)
print("squares fit int32   :", old_bound**2 <= np.iinfo(np.int32).max,
      new_bound**2 <= np.iinfo(np.int32).max)
```
<!-- out:064-07 -->
```text
int32 array product : [1410065408]  true value: 10000000000
int32 scalar product: FloatingPointError: overflow encountered in scalar multiply
array, same request : [1410065408]
wide product        : [10000000000]  agrees with narrow: False
assertion caught the bug: integer overflow
bound               : 10000000000 <= 2147483647 is False
Python reference    : [10000000000]
boundary old/new abs: 1 2147483648
squares fit int32   : True False
```

`10¹⁰ = 10,000,000,000` is more than four times the int32 maximum, so it wraps. By hand: `2³² = 4,294,967,296`; `10,000,000,000 − 2 × 4,294,967,296 = 1,410,065,408`, which is below `2³¹`, so that is the stored value, and it matches the first line. Asking for exceptions with `np.errstate(over="raise")` made the product of two NumPy *scalars* raise, and left the *array* product silent. (The exception type is named `FloatingPointError` even though the operands are integers.) Do not rely on `errstate` to find integer overflow in arrays; use one of the three checks. Convert each extreme to Python `int` before taking `abs`: the boundary case shows that an int32 absolute value can overflow before a later conversion, leaving an incorrect bound of 1 and a false claim that the squares fit. The extrema check assumes the array is nonempty.

**Common mistake.** Widening the result instead of the inputs: `(side * side).astype(np.int64)` converts the already wrapped `1410065408` to int64 and keeps it. The original lesson makes the same point about `−16`. Widen an operand first: `side.astype(np.int64) * side`.

#### Idea 3: promotion, and the silent upcast

**Say it aloud.** Read `np.result_type(np.int32, np.float32)` as "the result type of int thirty-two and float thirty-two": "the common dtype given by NumPy's promotion rules for those operands". It does not name an operation. Check that operation's output rules too: division of integers returns floats, and comparisons return Booleans. Read "upcast" as "the result has a wider dtype than the array I started with".

**How to think about it.**

1. *What is the question?* An operation has two operands with different dtypes. The result needs one dtype. The manual: "When mixing two different data types, NumPy has to determine the appropriate dtype for the result of the operation. This step is referred to as *promotion* or *finding the common dtype*." ([Data type promotion](https://numpy.org/doc/stable/reference/arrays.promotion.html)).
2. *What does NumPy look at?* The dtypes, never the values.
3. *Two NumPy dtypes:* NumPy selects a common dtype using its promotion rules. This is not a guarantee that every input value remains exact. For example, `int8` with `uint8` gives int16, which can hold both ranges exactly. But `int64` with `uint64`, or with float32, gives float64; the earlier cast check showed that float64 rounds `2⁵³ + 1`. A larger storage width and an exact representation of every integer are different properties.
4. *A NumPy array and a Python number (`2`, `0.5`):* the Python number adapts to the array. The manual: "NumPy considers the "kind" of Python scalars, but ignores their precision when determining the result dtype", so that "`arr_float32 + 3.0` behaves the same as `arr_float32 + np.float32(3.0)`". With a NumPy integer operand, a Python `float` produces float64; a Python `complex` produces complex128, which can store the imaginary part too.
5. *What is the trap?* Many NumPy functions return float64 or int64 objects that look like plain numbers: `np.sqrt(2)`, `np.float64(0.5)`, `np.ones(3)`, `np.arange(3)`. Those are NumPy dtypes, so rule 3 applies and a float32 array becomes float64.
6. *What does an upcast cost?* Twice the memory per entry from float32 to float64, and a dtype mismatch at the next step that expects float32.

Here `np.arange(3)` creates `[0, 1, 2]`, stopping before 3. `np.ones(3)` creates `[1.0, 1.0, 1.0]`; `np.zeros(4)` creates four zeros. A tuple such as `(1000, 512)` requests that shape instead of one axis. `ones` and `zeros` use float64 by default; `dtype=` changes that choice.

**By hand, every step.** Predict the result dtype of each line, where `f32` is a float32 array and `i64` an int64 array. Write your answers down before reading on.

1. `f32 * 2.0`: array and Python float; the Python float adapts: float32.
2. `f32 * 2`: array and Python int; adapts: float32.
3. `f32 * np.float64(2.0)`: two NumPy dtypes, float32 and float64: float64.
4. `f32 / np.sqrt(2)`: `np.sqrt(2)` returns a NumPy float64 scalar: float64.
5. `f32 + np.arange(3)`: float32 with int64. float32 has 24 significant bits and cannot hold every int64, so NumPy promotes the result to float64. Even float64 cannot hold every int64 exactly.
6. `f32 * np.ones(3)`: `np.ones` makes float64 unless told otherwise: float64.
7. `i64 + 0.5`: integer array with a Python float: float64.
8. `i64 / 2`: the manual: "Division always returns floating point values": float64.
9. `i64 // 2`: floor division of integers stays integer: int64.

**In Python, line by line.** Each entry of `checks` is a pair: a label and the computed array. The loop prints the label and the result's `dtype`. The second loop asks `np.result_type` directly for pairs of dtype names.

<!-- run:064-05 -->
```python
import numpy as np

f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
i64 = np.arange(3)                                      # default integer dtype
checks = [
    ("f32 * 2.0                  (Python float)", f32 * 2.0),
    ("f32 * 2                    (Python int)", f32 * 2),
    ("f32 * np.float64(2.0)      (NumPy float64 scalar)", f32 * np.float64(2.0)),
    ("f32 / np.sqrt(2)           (np.sqrt returns float64)", f32 / np.sqrt(2)),
    ("f32 * np.float32(np.sqrt(2))", f32 * np.float32(np.sqrt(2))),
    ("f32 + np.arange(3)         (int64 array)", f32 + i64),
    ("f32 * np.ones(3)           (float64 array)", f32 * np.ones(3)),
    ("f32 * np.ones(3, dtype=np.float32)", f32 * np.ones(3, dtype=np.float32)),
    ("i64 + 0.5                  (Python float)", i64 + 0.5),
    ("i64 + 0.5j                 (Python complex)", i64 + 0.5j),
    ("i64 / 2                    (true division)", i64 / 2),
    ("i64 // 2                   (floor division)", i64 // 2),
]
for label, result in checks:
    print(f"{label:52s} -> {result.dtype}")

print()
for left, right in [("int8", "uint8"), ("int16", "float32"), ("int32", "float32"), ("int64", "float32"),
                    ("int64", "uint64"), ("float32", "float64"), ("bool", "int8")]:
    print(f"result_type({left}, {right}) = {np.result_type(left, right)}")

a = np.array([1, 2], dtype=np.int8)
print("common dtype for a and 2:", np.result_type(a, 2))
print("a / 2 :", (a / 2).dtype, (a / 2).tolist())
print("a == 2:", (a == 2).dtype, (a == 2).tolist())
```
<!-- out:064-05 -->
```text
f32 * 2.0                  (Python float)            -> float32
f32 * 2                    (Python int)              -> float32
f32 * np.float64(2.0)      (NumPy float64 scalar)    -> float64
f32 / np.sqrt(2)           (np.sqrt returns float64) -> float64
f32 * np.float32(np.sqrt(2))                         -> float32
f32 + np.arange(3)         (int64 array)             -> float64
f32 * np.ones(3)           (float64 array)           -> float64
f32 * np.ones(3, dtype=np.float32)                   -> float32
i64 + 0.5                  (Python float)            -> float64
i64 + 0.5j                 (Python complex)          -> complex128
i64 / 2                    (true division)           -> float64
i64 // 2                   (floor division)          -> int64

result_type(int8, uint8) = int16
result_type(int16, float32) = float32
result_type(int32, float32) = float64
result_type(int64, float32) = float64
result_type(int64, uint64) = float64
result_type(float32, float64) = float64
result_type(bool, int8) = int8
common dtype for a and 2: int8
a / 2 : float64 [0.5, 1.0]
a == 2: bool [False, True]
```

Compare with your predictions. Three lines to remember from the second block: `int8` with `uint8` gives `int16`, wider than both; `int32` with `float32` gives `float64`; `int64` with `uint64` gives `float64`, a float from two integers, because, in the manual's words, "no signed integer dtype is sufficiently precise to hold a `uint64`". The last three lines separate promotion from operation: the common dtype is int8, but `/` returns float64 and `==` returns bool. The promotion manual states: "Division always returns floating point values and comparison always booleans."

**Picture.** Each cell gives the common promoted dtype for the row and column dtypes, not the output dtype of every possible operation. Look first at the diagonal from top left to bottom right: a dtype with itself gives itself. Then find the cells with a thick border and bold text: there the result is a third dtype, different from both operands. For example, int8 with uint8 gives int16; int16 with float16 gives float32; int64 with uint64 gives float64. In the last case each dtype uses eight bytes, so a thick border does not mean more bytes than both inputs. The dotted cells are floats; the striped cells are unsigned integers. The table was produced by calling `np.result_type` for every pair when the figure was drawn, so it is this NumPy's behaviour, not a copy of a printed table.

![A ten by ten table of result dtypes for pairs of NumPy dtypes from bool to float64, with thick borders on cells where the result dtype differs from both operands](../../figures/064_promotion_table.png)

**The bug in real code, and the assertion.** A batch of features is stored as float32 to halve its memory. One function scales it by `1/√2`:

<!-- run:064-08 -->
```python
import numpy as np

def scale_batch(batch):
    """Scale features by 1/sqrt(2). Bug: np.sqrt(2) is a float64 scalar, so the result is float64."""
    return batch / np.sqrt(2)

def scale_batch_repaired(batch):
    factor = np.asarray(1.0 / np.sqrt(2.0), dtype=batch.dtype)    # the factor in the batch's own dtype
    result = batch * factor
    assert result.dtype == batch.dtype, f"dtype changed from {batch.dtype} to {result.dtype}"
    return result

batch = np.ones((1000, 512), dtype=np.float32)          # 1000 examples, 512 features, 4 bytes each
wrong = scale_batch(batch)
right = scale_batch_repaired(batch)
print("input   :", batch.dtype, batch.nbytes, "bytes")
print("bug     :", wrong.dtype, wrong.nbytes, "bytes")
print("repaired:", right.dtype, right.nbytes, "bytes")
print("largest difference between the two results:", float(np.abs(wrong - right).max()))

try:
    assert wrong.dtype == batch.dtype, f"dtype changed from {batch.dtype} to {wrong.dtype}"
except AssertionError as error:
    print("assertion caught the bug:", error)
```
<!-- out:064-08 -->
```text
input   : float32 2048000 bytes
bug     : float64 4096000 bytes
repaired: float32 2048000 bytes
largest difference between the two results: 1.2101617041793133e-08
assertion caught the bug: dtype changed from float32 to float64
```

The buggy function returned an array of 4,096,000 bytes where the input had 2,048,000: the batch doubled in memory because `np.sqrt(2)` is a float64 scalar. The values barely differ (the largest difference is about `1.2 × 10⁻⁸`), which is why this bug survives: every number looks right. The one-line assertion `assert result.dtype == batch.dtype` caught it and named both dtypes. The repair builds the factor in the batch's own dtype with `np.asarray(value, dtype=batch.dtype)`.

**Common mistake.** Believing a Python literal asks for float64. `x + 0.5` on a float32 array stays float32; this is the behaviour the original section printed as "Python scalar result float32". The reverse mistake is as common: believing a NumPy scalar behaves like a Python number. It does not; it carries its dtype into the result. Before NumPy 2.0 the rules were different: the manual notes that "previous versions of NumPy would sometimes return higher precision results based on the input value of Python scalars". Code and advice written for NumPy 1.x can therefore predict the wrong dtype.

**Why a researcher cares.** A training run that should fit in memory and does not, or a saved array twice its expected size on disk, can be one silent upcast early in the pipeline. Whatever array library you use later, the habit transfers: state the dtype you expect at each function boundary and assert it.

## Ownership describes which future writes can be observed

Assignment `alias = a` gives another name to the same array object. A **view** is another array object accessing existing storage. A numerical **copy** places the selected values in independent storage. Equal values do not imply either shared or separate storage. `a.copy()` requests an independent numerical copy; `np.asarray(a)` can return a already when its dtype and layout satisfy the request. Passing `copy=True` to asarray requests copying, while `copy=False` rejects a conversion that needs a copy. [NumPy copies and views](https://numpy.org/doc/stable/user/basics.copies.html), [NumPy asarray contract](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html).

Reading an array with slices is **basic indexing**. For example, `a[:,1:2]` selects all rows and a one-column slice, retaining two axes. `a[:,1]` uses one integer index and removes that axis, producing a one-axis array. Reading with an integer list or integer array, such as `a[:,[1]]`, is **advanced indexing** and copies the selected data. A Boolean array can instead select positions where it is True; that read is advanced indexing too. These descriptions concern our ordinary numerical arrays, and a fully integer-indexed single entry is a scalar rather than an array view. [NumPy indexing rules](https://numpy.org/doc/stable/user/basics.indexing.html).

An indexed assignment is a different operation from retaining the result of an indexed read. `selected = a[:,[1]]` gives selected independent data, so modifying selected does not modify a. But `a[:,[1]] = 99` directly assigns into a. Likewise, `a = a + 1` rebinds a to a result array, whereas `a[...] = a + 1` writes into the existing array. The ellipsis `...` here stands for all its axes. Existing views observe the latter writes.

Use `np.shares_memory(left,right)` to ask whether two arrays overlap in memory. Identity tests only whether they are the same Python object. An ownership flag is also a different question: an array can own its storage while views still access it. For these small ordinary layouts an exact overlap check is straightforward; the function's general contract warns that complex stride patterns can make it expensive. [NumPy shares_memory](https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html).

The **writeable** flag controls writes through that array. It does not promise that some other reference cannot change the storage. A read-only view is therefore not an immutable snapshot. **C-contiguous** means its logical C-order traversal follows a contiguous layout; C order makes the last index change fastest. Contiguity, writeability, ownership, and numerical validity are separate properties. [NumPy array flags](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flags.html).

```python
import numpy as np

a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float64)
alias = a
column = a[:, 1:2]
selected = a[:, [1]]
snapshot = a.copy()
print("identity", alias is a, column is a)
print("shares", np.shares_memory(a, column), np.shares_memory(a, selected))
print("owners", a.flags.owndata, column.flags.owndata)
print("asarray identity", np.asarray(a, dtype=np.float64) is a)
column[0, 0] = 10.0
print("after view write", a.tolist())
print("advanced read", selected.tolist())
a[:, [1]] = 7.0
print("direct indexed write", a.tolist())
print("snapshot", snapshot.tolist())
column.flags.writeable = False
try:
    column[0, 0] = 90.0
except ValueError:
    print("write through view rejected")
a[0, 1] = 8.0
print("read-only view observes", column.tolist())
print("index shapes", a[:, 1].shape, a[:, 1:2].shape, a[:, [1]].shape)
mask = a > 4.0
print("Boolean selection", a[mask].tolist())
```

Expected output:

```text
identity True False
shares True False
owners True False
asarray identity True
after view write [[0.0, 10.0, 2.0], [3.0, 4.0, 5.0]]
advanced read [[1.0], [4.0]]
direct indexed write [[0.0, 7.0, 2.0], [3.0, 7.0, 5.0]]
snapshot [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
write through view rejected
read-only view observes [[8.0], [7.0]]
index shapes (2,) (2, 1) (2, 1)
Boolean selection [8.0, 7.0, 5.0]
```

The Boolean expression creates a same-shape array of truth values. Selecting with that full-shape mask collects the chosen entries into a one-axis result in row order. It is not a matrix preserving the original row/column positions. In the later network, masks are useful for evaluating different stable formulas on different entries, while batch targets retain their explicit matrix shape.

### Step by step: in-place against new arrays, and who owns the memory

This part takes the section above one idea at a time: what `=` does and does not do, the difference between `a = a + 1` and `a += 1`, what happens to the dtype in each, which reads share storage, and how to prove that a function left its input alone.

#### Idea 1: three things a line of code can do to an array

**Say it aloud.** Read `a = a + 1` as "a becomes a plus one": "build a new array holding a plus one, then make the name a refer to it". Read `a += 1` as "a plus-equals one": "add one to a's entries where they are stored". Read `a[...] = a + 1` as "a, all entries, assigned a plus one": "build a plus one, then copy it into a's existing storage".

**How to think about it.**

1. *What is a name?* A label attached to an object (lesson 033 on mutation and copying). `watcher = a` attaches a second label to the same array. No data is copied.
2. *What does `a + 1` produce?* A new array with its own buffer. The old array is not touched.
3. *What does `a = ...` do?* It moves the label `a` to whatever is on the right. Other labels on the old array still see the old array.
4. *What does `a += 1` do?* Python's rule for every augmented assignment: "These methods should attempt to do the operation in-place (modifying *self*) and return the result (which could be, but does not have to be, *self*)", and "`x += y` is equivalent to `x = x.__iadd__(y)`" ([Data model, Python 3.13](https://docs.python.org/3.13/reference/datamodel.html)). NumPy arrays implement `__iadd__` by writing into their own buffer and returning themselves. So the label does not move, and every other label and every view sees the change.
5. *What is the function form?* `np.add(a, 1, out=a)`: compute `a + 1` and store it in `out`. The manual gives this exact case: "`np.add(a, b, out=a)` will not involve copies" ([Universal functions, NumPy v2.5 Manual](https://numpy.org/doc/stable/reference/ufuncs.html)).
6. *Which one do I want?* If someone else holds the array and must not see a change: a new array. If the array is large and is yours alone: in place saves one buffer. Decide, and say which in the function's documentation.

**By hand, every step.** Start with `a = [1.0, 2.0, 3.0]` and `watcher = a`. Trace each form by listing the objects.

`a = a + 1`:

1. Before: one array, call it object P, holding `[1, 2, 3]`. Labels `a` and `watcher` are both on P.
2. `a + 1` builds object Q holding `[2, 3, 4]`. P is unchanged.
3. `a = ` moves label `a` to Q.
4. After: `a` is Q `[2, 3, 4]`; `watcher` is P `[1, 2, 3]`. `a is watcher` is False.

`a += 1`:

1. Before: labels `a` and `watcher` on P `[1, 2, 3]`.
2. `+=` writes `2, 3, 4` into P's buffer and returns P.
3. `a = ` (the hidden assignment) puts label `a` on P, where it already was.
4. After: `a` and `watcher` are both P `[2, 3, 4]`. `a is watcher` is True.

**In Python, line by line.** Four separate experiments, each with a fresh array and a `watcher`. `a is watcher` tests identity: are the two labels on one object?

<!-- run:064-09 -->
```python
import numpy as np

a = np.array([1.0, 2.0, 3.0])
watcher = a                                             # a second name for the same array object

a = a + 1                                               # builds a NEW array, then rebinds the name a
print("after a = a + 1 : a", a.tolist(), " watcher", watcher.tolist(), " same object:", a is watcher)

b = np.array([1.0, 2.0, 3.0])
watcher = b
b += 1                                                  # writes into the EXISTING array
print("after b += 1    : b", b.tolist(), " watcher", watcher.tolist(), " same object:", b is watcher)

c = np.array([1.0, 2.0, 3.0])
watcher = c
c[...] = c + 1                                          # builds a new array, then copies it into c's storage
print("after c[...] =  : c", c.tolist(), " watcher", watcher.tolist(), " same object:", c is watcher)

d = np.array([1.0, 2.0, 3.0])
result = np.add(d, 1, out=d)                            # the function form of d += 1
print("np.add(out=d)   : d", d.tolist(), " result is d:", result is d)
```
<!-- out:064-09 -->
```text
after a = a + 1 : a [2.0, 3.0, 4.0]  watcher [1.0, 2.0, 3.0]  same object: False
after b += 1    : b [2.0, 3.0, 4.0]  watcher [2.0, 3.0, 4.0]  same object: True
after c[...] =  : c [2.0, 3.0, 4.0]  watcher [2.0, 3.0, 4.0]  same object: True
np.add(out=d)   : d [2.0, 3.0, 4.0]  result is d: True
```

Only the first form left `watcher` with the old values. The other three changed the array that `watcher` also names.

**Common mistake.** Treating `x += y` and `x = x + y` as the same statement because they are the same for Python numbers. For numbers and other immutable objects there is no in-place change to observe. For arrays (and lists) the two differ in what every other holder of the array sees.

#### Idea 2: the dtype of an in-place result is the array's own

**Say it aloud.** Read "in place, the left side's dtype wins" as "the result is stored in the existing buffer, so it must be converted to that buffer's dtype".

**How to think about it.**

1. *New array:* `x + y` gets the promoted dtype (previous section).
2. *In place:* `x += y` computes with the promoted dtype and must then store into `x`. If the promoted dtype differs from `x.dtype`, a cast back is needed.
3. *Is that cast allowed?* For in-place operations and for `out=`, NumPy applies the `same_kind` rule; the manual on the `casting` argument of these functions: "the default is 'same_kind'" ([Universal functions](https://numpy.org/doc/stable/reference/ufuncs.html)). So float64 into float32 is allowed and rounds silently; float64 into int64 is refused with an error.
4. *And plain assignment `x[...] = value`?* It permits lossy array casts, such as dropping a fractional part when storing floats in an integer array. It can still reject a conversion: an out-of-range Python integer assigned to an integer array raises `OverflowError`.
5. *What about integers in place?* The stored dtype stays, so they wrap as before.

**By hand, every step.** Predict each of these before running.

1. `counts` is int64 `[1, 2, 3]`; `counts += 0.5`. Promoted dtype: float64. Stored into int64: float to integer is not the same kind. Prediction: an error.
2. `counts[...] = counts + 0.5`. The right side is float64 `[1.5, 2.5, 3.5]`. Assignment allows this lossy cast; float to integer drops the fraction: `[1, 2, 3]`. The array is unchanged and no error appears. The half was added and thrown away.
3. `weights` is float32; `weights += step` with `step` float64 `[0.1, 0.2]`. Same kind: allowed. The sums are rounded to float32.
4. `pixels` is uint8 `[250, 251]`; `pixels += 10`. True results 260 and 261. `260 − 256 = 4`, `261 − 256 = 5`. Stored `[4, 5]`.

**In Python, line by line.** `type(error).__name__` prints the name of the exception's class. `UFuncTypeError` is a kind of `TypeError`, which is why `except TypeError` catches it.

<!-- run:064-11 -->
```python
import numpy as np

counts = np.array([1, 2, 3])                            # default integer dtype
try:
    counts += 0.5                                       # the float64 result does not fit the int64 storage
except TypeError as error:
    print("counts += 0.5      ->", type(error).__name__)
    print("  ", error)

counts[...] = counts + 0.5                              # assignment permits this lossy array cast
print("counts[...] = counts + 0.5 ->", counts.tolist(), counts.dtype)

weights = np.array([1.0, 2.0], dtype=np.float32)
step = np.array([0.1, 0.2], dtype=np.float64)
weights += step                                         # float64 -> float32 is "same kind": allowed, rounds
print("float32 += float64 ->", weights.tolist(), weights.dtype)
new_weights = weights + step                            # a new array takes the promoted dtype
print("float32 +  float64 ->", new_weights.dtype)

pixels = np.array([250, 251], dtype=np.uint8)
pixels += 10                                            # in place: stays uint8 and wraps
print("uint8 += 10        ->", pixels.tolist(), pixels.dtype)

small = np.array([1], dtype=np.int8)
try:
    small[...] = 128                                    # a Python integer outside int8's range
except OverflowError as error:
    print("assign Python 128 ->", type(error).__name__ + ":", error)
```
<!-- out:064-11 -->
```text
counts += 0.5      -> UFuncTypeError
   Cannot cast ufunc 'add' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'
counts[...] = counts + 0.5 -> [1, 2, 3] int64
float32 += float64 -> [1.100000023841858, 2.200000047683716] float32
float32 +  float64 -> float64
uint8 += 10        -> [4, 5] uint8
assign Python 128 -> OverflowError: Python integer 128 out of bounds for int8
```

All four predictions hold. The float32 line prints `1.100000023841858`, which is the float32 nearest to 1.1 converted by `tolist()` to a Python float. Python prints a short decimal that reads back to that float; it does not print every exact decimal digit. The stored value is exactly `1.10000002384185791015625`. The assignment to `counts` is the dangerous one: an update that did nothing, with no message. A learning-rate step applied to an integer array of weights behaves exactly like that. The final line shows the limit of this example: assigning the Python integer 128 to int8 raises because its maximum is 127. Allowing a lossy array cast does not mean accepting every conversion.

**Common mistake.** "It raised an error for `+=`, so I rewrote it as `x[...] = x + 0.5` and the error went away." The error was the only protection. The repair is to give the array a float dtype when it is created.

#### Idea 3: which reads share storage

**Say it aloud.** Read `data[:2]` as "data, rows zero up to but not including two": a basic slice, and therefore "a view of the first two rows". Read `data[[0, 1]]` as "data indexed by the list zero, one": advanced indexing, and therefore "a copy of rows zero and one". Read `np.shares_memory(x, y)` as "do x and y have at least one byte in common?"

**How to think about it.**

1. *What decides view or copy?* The form of the index, not the values selected. For an array result, basic indexing gives a view and advanced indexing gives a copy ([Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html)). A full integer index such as `data[0, 1]` returns a NumPy scalar, not an array view. This is the exception stated in the original section.
2. *What is basic?* Integers, slices `start:stop:step`, `...` and `None`. *What is advanced?* A list or an array of integers or of Booleans anywhere in the index.
3. *Why can a slice be a view?* Its entries are reached from the original buffer by a start position and regular steps (the next section computes them). A list of arbitrary positions has no regular step, so NumPy must gather the values into a new buffer.
4. *How do I ask instead of guessing?* `np.shares_memory(x, y)`: "Determine if two arrays share memory" ([numpy.shares_memory](https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html)). `x.base` names a backing object, which need not be the particular array you indexed. An advanced-index result can itself be a view of an independent copy. Use `shares_memory` to test overlap with the specified source.
5. *What does "owns" mean?* The flag `x.flags.owndata` says whether `x` allocated its buffer itself: "The array owns the memory it uses or borrows it from another object" ([numpy.ndarray.flags](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flags.html)). A view borrows. The useful question for a bug hunt is narrower: can a write through *this* array change *that* one? `shares_memory` answers it.

**By hand, every step.** `data` has four rows `[0,1,2]`, `[3,4,5]`, `[6,7,8]`, `[9,10,11]`. Predict the dataset after each program.

Program A: `first_two = data[:2]`, then `first_two *= 0.0`.

1. `data[:2]` is a basic slice: a view of rows 0 and 1.
2. `*=` is in place: it writes zeros into the buffer the view reads, which is `data`'s buffer.
3. `data` is now `[0,0,0]`, `[0,0,0]`, `[6,7,8]`, `[9,10,11]`. Half the dataset is gone.

Program B: `batch = data[:2].copy()`, then `batch *= 0.0`.

1. `.copy()` gives `batch` its own buffer.
2. `*=` writes zeros into that buffer.
3. `data` is unchanged.

**In Python, line by line.** `checksum = float(data.sum())` records one number before the risky code; comparing it afterwards is a cheap test that the dataset did not change (it can miss changes that cancel in the sum; comparing against a saved copy with `np.array_equal` is the complete test). The second half shows a different trap of in-place operations with an index list that repeats a position: the manual's own example ends "Where people expect that the 1st location will be incremented by 3. In fact, it will only be incremented by 1." ([Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html)). `np.add.at(target, positions, value)` performs the addition once per listed position.

<!-- run:064-12 -->
```python
import numpy as np

data = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]])   # 4 examples, 3 features
first_two = data[:2]                                    # basic slice: a view
picked = data[[0, 1]]                                   # integer list: a copy
print("slice : shares", np.shares_memory(first_two, data), " base is data:", first_two.base is data)
print("picked: shares", np.shares_memory(picked, data), " base is None:", picked.base is None)

# A non-None base need not mean overlap with the array we indexed.
picked_column = data[:, [1]]
print("picked column: base is None:", picked_column.base is None,
      " shares with data:", np.shares_memory(picked_column, data))
reshaped = np.arange(12.0).reshape(4, 3)
print("reshaped slice: base is reshaped:", reshaped[:2].base is reshaped,
      " shares:", np.shares_memory(reshaped[:2], reshaped))

first_two *= 0.0                                        # "clear my small batch"
print("dataset after clearing the slice:", data.tolist())

data = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]])
checksum = float(data.sum())                            # a cheap guard: one number that should not change
batch = data[:2].copy()                                 # the repair: own the batch
batch *= 0.0
assert float(data.sum()) == checksum, "the dataset changed"
print("dataset after clearing a copy   :", data.tolist())

# An indexed += writes back, but repeated indices are incremented only once.
histogram = np.zeros(4, dtype=np.int64)                 # four integer zeros
labels = np.array([1, 1, 3, 1])                         # class 1 three times, class 3 once
gathered = histogram[labels]
print("gathered values:", gathered.tolist(), " incremented temporary:", (gathered + 1).tolist())
histogram[labels] += 1                                  # buffered read, add, then write back
print("histogram[labels] += 1      :", histogram.tolist())
try:
    assert int(histogram.sum()) == labels.size, "some labels were not counted"
except AssertionError as error:
    print("assertion caught the bug:", error)
histogram = np.zeros(4, dtype=np.int64)
np.add.at(histogram, labels, 1)                         # unbuffered: every occurrence counts
print("np.add.at(histogram, labels):", histogram.tolist())
assert int(histogram.sum()) == labels.size
```
<!-- out:064-12 -->
```text
slice : shares True  base is data: True
picked: shares False  base is None: True
picked column: base is None: False  shares with data: False
reshaped slice: base is reshaped: False  shares: True
dataset after clearing the slice: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]
dataset after clearing a copy   : [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]
gathered values: [0, 0, 0, 0]  incremented temporary: [1, 1, 1, 1]
histogram[labels] += 1      : [0, 1, 0, 1]
assertion caught the bug: some labels were not counted
np.add.at(histogram, labels): [0, 3, 0, 1]
```

For the first two reads in this example, the slice shares memory and its `base` is `data`; the list-indexed row selection does not share and its `base` is `None`. Those `.base` values are not a general test. The column selection has a non-None base but no overlap with `data`. The slice of `reshaped` shares storage while its base is the earlier one-axis array. Clearing the original slice cleared two rows of the dataset.

**By hand, every step.** Trace `histogram[labels] += 1` from four zeros, with labels `[1, 1, 3, 1]`.

1. Gather the four selected values before changing any entry: `[0, 0, 0, 0]`.
2. Add one to each temporary entry: `[1, 1, 1, 1]`.
3. Write those values to positions `[1, 1, 3, 1]`. All three writes to position 1 store the same value 1. They do not read and increment its latest value. Position 3 also receives 1.
4. The result is `[0, 1, 0, 1]`. The sum is 2 although there are four labels, so the assertion raises.
5. `np.add.at` adds once per occurrence. Position 1 progresses from 0 to 1 to 2 to 3; position 3 receives one addition. The result is `[0, 3, 0, 1]`, whose sum is 4, so the assertion passes.

The repeated writes in step 3 agree, so their order does not matter here. Do not infer a guaranteed write order for arbitrary advanced-index assignments.

**Picture.** Look first at buffer 1, the long row of six boxes, and at the three labels above it whose arrows land on it: `a`, `alias` and `column`. They are three ways into one block of bytes; the two boxes with a thick outline are the only entries `column` can reach. Then look at buffer 2 on the right: `selected` was made with an index list and has its own two boxes holding copies of 1.0 and 4.0. Then buffer 3 at the bottom: `snapshot` has a full copy. A write is an arrow followed to a box; only labels whose arrows lead to that same box will read the new value.

![Three buffers drawn as rows of boxes: names a, alias and the view column point into buffer 1; selected has its own two-entry buffer; snapshot has its own six-entry buffer](../../figures/064_view_copy.png)

#### Idea 4: the bug in real code, and the assertion that proves a function is clean

**Say it aloud.** Read "the function mutates its argument" as "after the call, the caller's array holds different values than before".

**How to think about it.**

1. *What does a function receive?* The same array object the caller has, under a new label. No copy is made by the call.
2. *What can go wrong?* Any in-place statement inside the function (`x -= ...`, `x[...] = ...`, `out=x`) changes the caller's data.
3. *How would I notice?* Not from the return value, which is correct. Only from the caller's array afterwards.
4. *What two facts make a function "clean"?* (a) The input's values after the call equal a copy saved before the call. (b) The result does not share memory with the input, so later writes to the result cannot reach back.
5. *Is `np.asarray(x)` a defensive copy?* No. The manual: "No copy is performed if the input is already an ndarray with matching dtype and order" ([numpy.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html)). `x.copy()` is.
6. *Can I make the bug loud while testing?* Yes: pass an input with `flags.writeable = False`. Any in-place write then raises.

**By hand, every step.** `raw = [[1, 10], [3, 30]]`. The function subtracts each column's mean.

1. Column means: `(1 + 3) / 2 = 2` and `(10 + 30) / 2 = 20`.
2. Centred: `[[1 − 2, 10 − 20], [3 − 2, 30 − 20]] = [[−1, −10], [1, 10]]`.
3. With `x -= ...` inside the function, those four numbers are written into `raw`'s buffer. The caller's `raw` is now the centred data, and the raw data is gone.
4. If the caller calls the function a second time on `raw` (for example, once per epoch), the means are now 0 and nothing changes, so the bug hides. If the function instead scaled by a constant, each call would scale again.

**In Python, line by line.** `saved = raw.copy()` is taken before the call. `np.array_equal(raw, saved)` returns one Boolean: same shape and all entries equal. The two `assert` lines after the repaired call are the test you can paste into any project. The last block locks a copy and shows the buggy function failing immediately. `x.mean(axis=0, keepdims=True)` averages down the rows, one mean per column. `keepdims=True` leaves the removed row axis at length one: here the means have shape `(1, 2)`, so subtraction aligns each mean with its column. The reductions section derives both arguments in detail.

<!-- run:064-10 -->
```python
import numpy as np

def centre_features(x):
    """Subtract each column's mean. Bug: -= writes into the caller's array."""
    x -= x.mean(axis=0, keepdims=True)
    return x

def centre_features_repaired(x):
    return x - x.mean(axis=0, keepdims=True)            # a new array; x is only read

raw = np.array([[1.0, 10.0], [3.0, 30.0]])
saved = raw.copy()                                      # an independent copy, taken BEFORE the call
centred = centre_features(raw)
print("returned        :", centred.tolist())
print("caller's raw now:", raw.tolist())
print("raw unchanged   :", np.array_equal(raw, saved))
print("result shares memory with raw:", np.shares_memory(centred, raw))

raw = saved.copy()
centred = centre_features_repaired(raw)
assert np.array_equal(raw, saved), "the function changed its input"
assert not np.shares_memory(centred, raw), "the result overlaps the input"
print("repaired: returned", centred.tolist(), " raw", raw.tolist())

locked = saved.copy()
locked.flags.writeable = False                          # make the bug loud: writing now raises
try:
    centre_features(locked)
except ValueError as error:
    print("read-only input :", error)
```
<!-- out:064-10 -->
```text
returned        : [[-1.0, -10.0], [1.0, 10.0]]
caller's raw now: [[-1.0, -10.0], [1.0, 10.0]]
raw unchanged   : False
result shares memory with raw: True
repaired: returned [[-1.0, -10.0], [1.0, 10.0]]  raw [[1.0, 10.0], [3.0, 30.0]]
read-only input : output array is read-only
```

The buggy function returned the right numbers and destroyed the caller's data: `raw unchanged: False`, and the result shares memory with `raw` because it *is* `raw`. The repaired function passes both assertions. With a read-only input the bug raises `ValueError: output array is read-only` at the line that writes.

**Common mistake.** Reading "read-only" as "cannot change". The original section's example shows a read-only view observing a write made through the base array. The flag blocks writes *through that one array object*; the manual says so in its description of `WRITEABLE`: "locking a base object does not lock any views that already reference it". A saved copy is the only snapshot.

**Why a researcher cares.** Data loaders hand out slices of one large array. Augmentation functions scale, shift and clip. If one of them works in place, the dataset changes a little on every pass, the validation set drifts with it, and results stop being reproducible although the seed is fixed. The two assertions above, run once in a test with a small array, rule that out. The same reasoning applies to "keep the best weights so far": a later section shows a checkpoint lost to an alias.

## Byte strides connect the address proof to real arrays

NumPy's `a.strides` counts **bytes**, not entries. Relative to the location of the view's first logical entry, index `(i,j)` has byte displacement `i*a.strides[0] + j*a.strides[1]`. For an ordinary float64 matrix of shape `(2,3)`, row and column strides are 24 and eight. Moving one row crosses three eight-byte entries. [NumPy byte strides](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html).

Transpose swaps the two coordinate roles: the view's shape becomes `(3,2)` and strides become `(8,24)`. Taking every other column gives strides `(24,16)`. Reversing columns gives `(24,−8)` and starts the view at the last column. The negative stride does not mean reading before the original allocation: its starting location and legal index bounds have also changed. Derive these cases by substituting old coordinates into lesson 061's address formula.

Reshape asks for a different coordinate system preserving a declared traversal, while transpose permutes coordinate roles. `np.reshape(a,new_shape,order="C")` traverses the source in C index order and fills the destination in C index order. It may need a copy. With `copy=False`, it must either find a representation without copying or raise ValueError. Choosing C index order does not by itself promise the result owns storage. [NumPy reshape contract](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html).

```python
import numpy as np

a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float64)
print("original", a.shape, a.strides, a.flags.c_contiguous)
print("transpose", a.T.shape, a.T.strides, a.T.flags.c_contiguous)
print("skipped columns", a[:, ::2].strides, a[:, ::2].tolist())
print("reversed columns", a[:, ::-1].strides, a[:, ::-1].tolist())
reshaped = np.reshape(a, (3, 2), order="C", copy=False)
print("reshape", reshaped.tolist(), np.shares_memory(a, reshaped))
try:
    np.reshape(a.T, (6,), order="C", copy=False)
except ValueError:
    print("transpose flatten needs copying")
materialized = np.reshape(a.T, (6,), order="C")
print("transpose traversal", materialized.tolist())
print("independent from original", not np.shares_memory(a, materialized))
```

Expected output:

```text
original (2, 3) (24, 8) True
transpose (3, 2) (8, 24) False
skipped columns (24, 16) [[0.0, 2.0], [3.0, 5.0]]
reversed columns (24, -8) [[2.0, 1.0, 0.0], [5.0, 4.0, 3.0]]
reshape [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]] True
transpose flatten needs copying
transpose traversal [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
independent from original True
```

The transposed C traversal uses original element positions 0,3,1,4,2,5. Those differences are not constant, so one one-dimensional stride cannot express that traversal in the original buffer. A copy supplies the required value order. A result could itself be a view of newly copied storage, so testing `result.base is a` or assuming that every independent result owns its buffer is the wrong pairwise test. What our contract needs is independence from the specified caller storage.

### Step by step: finding an entry's bytes with strides

This part takes the section above one idea at a time: the byte offset formula used on real bytes, where a view starts, and why some reshapes must copy. It also explains, in bytes, why a slice can be a view.

#### Idea 1: from an index to a byte position

**Say it aloud.** Read `a.strides == (24, 8)` as "a's strides are twenty-four and eight": "one step along axis zero moves twenty-four bytes; one step along axis one moves eight bytes". Read `offset = i × 24 + j × 8` as "the offset is i times twenty-four plus j times eight".

**How to think about it.**

1. *What is the buffer?* A row of bytes. For a float64 array of six entries: 48 bytes, numbered 0 to 47.
2. *Where is entry `(i, j)`?* Start at the array's first entry and step: `i` steps of `strides[0]` bytes and `j` steps of `strides[1]` bytes. The manual: "The byte offset of element `(i[0], i[1], ..., i[n])` in an array *a* is: `offset = sum(np.array(i) * a.strides)`" ([numpy.ndarray.strides](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html)).
3. *Why 24 for a row step?* A row has three entries of eight bytes: `3 × 8 = 24`.
4. *What changes for a view?* Three things can change, and the buffer is not one of them: the shape, the strides, and the position of the first entry.
5. *What should I check?* That every legal index gives an offset inside the buffer. For a view made by NumPy this always holds.

**By hand, every step.** `a = [[0, 1, 2], [3, 4, 5]]` as float64, strides `(24, 8)`, first entry at byte 0.

1. `a[0, 2]`: `0 × 24 + 2 × 8 = 16`. Bytes 16 to 23 hold the third entry, `2.0`.
2. `a[1, 0]`: `1 × 24 + 0 × 8 = 24`. Bytes 24 to 31 hold the fourth entry, `3.0`.
3. `a[1, 2]`: `1 × 24 + 2 × 8 = 40`. Bytes 40 to 47 hold the sixth entry, `5.0`.

The reversed-column view `a[:, ::-1]`: strides `(24, −8)`, and its first entry is `a[0, 2]`, at byte 16.

1. View entry `[0, 0]`: `16 + 0 × 24 + 0 × (−8) = 16`, value `2.0`.
2. View entry `[0, 2]`: `16 + 0 + 2 × (−8) = 0`, value `0.0`.
3. View entry `[1, 2]`: `16 + 1 × 24 + 2 × (−8) = 16 + 24 − 16 = 24`, value `3.0`.

The smallest offset is 0 and the largest is `16 + 24 = 40`: all inside the 48 bytes. The negative stride never leaves the buffer because the start moved to the last column.

**In Python, line by line.** `a.tobytes()` returns a copy of the 48 stored bytes as a Python `bytes` object. `struct.unpack("d", eight_bytes)[0]` decodes eight bytes as one float64 (lesson 063 used `struct` the same way). `view.__array_interface__["data"][0]` is the memory address of an array's first entry; an address changes from run to run, so the snippet prints only the *difference* between two addresses, which is the view's starting byte within `a` and is the same on every run.

<!-- run:064-13 -->
```python
import struct
import numpy as np

a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float64)
raw = a.tobytes()                                       # the 48 stored bytes, in C order
print("bytes stored:", len(raw), " strides:", a.strides)

def read(buffer, offset):
    """Decode the eight bytes starting at offset as one float64."""
    return struct.unpack("d", buffer[offset:offset + 8])[0]

for i, j in [(0, 0), (0, 2), (1, 0), (1, 2)]:
    offset = i * a.strides[0] + j * a.strides[1]
    print(f"a[{i},{j}]: offset {i}*{a.strides[0]} + {j}*{a.strides[1]} = {offset:2d}  bytes decode to {read(raw, offset)}  a[{i},{j}] = {a[i, j]}")

def start_offset(view, base):
    """How many bytes after base's first entry the view's first entry lies."""
    return view.__array_interface__["data"][0] - base.__array_interface__["data"][0]

for name, view in [("a.T", a.T), ("a[:, ::2]", a[:, ::2]), ("a[:, ::-1]", a[:, ::-1]), ("a[1:, 1:]", a[1:, 1:])]:
    start = start_offset(view, a)
    i, j = view.shape[0] - 1, view.shape[1] - 1         # the last entry of the view
    offset = start + i * view.strides[0] + j * view.strides[1]
    print(f"{name:10s} shape {view.shape} strides {view.strides} start {start:2d}  last entry [{i},{j}] at byte {offset:2d} -> {read(raw, offset)} (view says {view[i, j]})")
```
<!-- out:064-13 -->
```text
bytes stored: 48  strides: (24, 8)
a[0,0]: offset 0*24 + 0*8 =  0  bytes decode to 0.0  a[0,0] = 0.0
a[0,2]: offset 0*24 + 2*8 = 16  bytes decode to 2.0  a[0,2] = 2.0
a[1,0]: offset 1*24 + 0*8 = 24  bytes decode to 3.0  a[1,0] = 3.0
a[1,2]: offset 1*24 + 2*8 = 40  bytes decode to 5.0  a[1,2] = 5.0
a.T        shape (3, 2) strides (8, 24) start  0  last entry [2,1] at byte 40 -> 5.0 (view says 5.0)
a[:, ::2]  shape (2, 2) strides (24, 16) start  0  last entry [1,1] at byte 40 -> 5.0 (view says 5.0)
a[:, ::-1] shape (2, 3) strides (24, -8) start 16  last entry [1,2] at byte 24 -> 3.0 (view says 3.0)
a[1:, 1:]  shape (1, 2) strides (24, 8) start 32  last entry [0,1] at byte 40 -> 5.0 (view says 5.0)
```

The first four lines repeat the hand offsets and decode the right values from the raw bytes. The last four lines do the same for the last entry of each view: start byte plus index times strides lands on the byte that holds the value the view reports. `a[1:, 1:]` keeps the strides `(24, 8)` and moves only its start, to byte 32. That is why a slice is a view: a slice is fully described by a new start, new strides and a new shape over the old bytes.

**Picture.** Look first at the top row: the buffer, six boxes of eight bytes. Then read each of the three rows of numbered markers from 1 to 6: the numbers give the order in which that array's row-by-row traversal visits the boxes above. The circles (the original `a`) go left to right, a constant `+8` bytes each time. The squares (`a.T`) alternate `+24, −16`. The hexagons (`a[:, ::-1]`) start at the third box and go backwards. On the right, each row's byte jumps are listed; only a constant jump can be described by one stride, which is why flattening `a.T` into a one-axis array cannot be a view and needs a copy.

![A buffer of six float64 boxes above three rows of numbered markers showing the visiting order for the original array, its transpose and its column-reversed view, with the byte jumps listed beside each row](../../figures/064_strides.png)

#### Idea 2: when a reshape can share and when it must copy

**Say it aloud.** Read `np.reshape(a, (3, 2), copy=False)` as "reshape a to three by two, and refuse to copy": "give me the same entries in the same row-by-row order with a new shape, or raise an error if that needs new storage".

**How to think about it.**

1. *What does reshape promise?* The same values in the same traversal order, arranged under a new shape. The manual: "This will be a new view object if possible; otherwise, it will be a copy" ([numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)).
2. *When is a view possible?* When the traversal's byte jumps can be written as strides for the new shape.
3. *For `a` reshaped to `(3, 2)`:* the traversal jumps are `+8` every time. New strides `(16, 8)` reproduce them. A view.
4. *For `a.T` reshaped to `(6,)`:* the jumps are `+24, −16, +24, −16, +24`. One axis has one stride, one constant jump. Not possible. A copy.
5. *Why does it matter?* A result that is "sometimes a view" is the hardest case for ownership: whether a write reaches the original depends on the layout of the input. Use `copy=False` when you require a view, `.copy()` when you require independence, and `np.shares_memory` when you need to know.

**By hand, every step.** The traversal of `a.T` in row order. `a.T` has shape `(3, 2)` and `a.T[i, j] = a[j, i]`.

1. `a.T[0, 0] = a[0, 0] = 0`, at byte 0.
2. `a.T[0, 1] = a[1, 0] = 3`, at byte 24. Jump `+24`.
3. `a.T[1, 0] = a[0, 1] = 1`, at byte 8. Jump `−16`.
4. `a.T[1, 1] = a[1, 1] = 4`, at byte 32. Jump `+24`.
5. `a.T[2, 0] = a[0, 2] = 2`, at byte 16. Jump `−16`.
6. `a.T[2, 1] = a[1, 2] = 5`, at byte 40. Jump `+24`.

Values in order: `0, 3, 1, 4, 2, 5`, the "transpose traversal" the original section printed. The jumps are not constant, so NumPy copies those six values into a new buffer in that order.

**Common mistake.** Testing ownership with `result.base is a`. If `data = np.arange(12.0).reshape(4, 3)`, then `data[:2].base is data` is False: the base is the one-axis array that `arange` made, which `data` itself is a view of. And a copy can itself be a view of freshly allocated storage. `np.shares_memory(result, a)` asks the question you mean.

**Why a researcher cares.** Transposes and reshapes are everywhere in model code: moving a channel axis, flattening an image into a vector, splitting attention heads. Each is free when it can be a view and costs a full copy when it cannot, and whether an in-place operation on the result reaches the input depends on which happened. Problem 7 in the practice section works through a chain of three such views.

## Shapes must state what an entry means

Let N be a positive number of examples and D a positive number of features. Store X with shape `(N,D)`, so X[i,j] means feature j of example i. A shape `(N,)` contains N entries along one axis. It has no separate row and column axes. In particular, `v.T` does not turn such a vector into a column matrix. `v[:,None]` inserts a length-one second axis, producing `(N,1)`; `None` in indexing is NumPy's new-axis marker. `v[None,:]` instead produces `(1,N)`.

NumPy's trailing-axis broadcast rules implement the coordinate reuse derived in 062. Shapes `(N,1)` and `(N,)`, after padding the latter to `(1,N)`, yield `(N,N)`. A subtraction can therefore run successfully while comparing each prediction against every target. Broadcasting compatibility verifies an operation's shape mechanics, not the meaning of its objective. [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).

Require predictions and targets to have exactly the same declared shape before subtraction. When N=1, the wrong-rank target can accidentally yield the expected output shape and value; that boundary case alone cannot expose the defect. Use a strict input rank check and a case with multiple examples.

For two-dimensional arrays, `A @ B` implements `C[i,j]=Σ_k A[i,k]B[k,j]`. The contracted lengths must match. In contrast, `A * B` multiplies entries after any broadcasting. A pair of one-axis vectors used with @ yields their scalar inner product. Thus `v @ v.T` is not an outer-product matrix when v has shape `(N,)`. Use `(N,1) @ (1,N)` to express that outer product. [NumPy matrix multiplication](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html).

```python
import numpy as np

target = np.array([1.0, 2.0, 3.0], dtype=np.float64)
prediction = target[:, None].copy()
wrong = prediction - target
right = prediction - target[:, None]
print("vector and transpose", target.shape, target.T.shape)
print("column and row", target[:, None].shape, target[None, :].shape)
print("wrong residual", wrong.shape, wrong.tolist())
print("wrong squared sum", float(np.sum(wrong * wrong, dtype=np.float64)))
print("right residual", right.shape, right.tolist())
print("inner product", float(target @ target.T))
print("outer product", (target[:, None] @ target[None, :]).tolist())
```

Expected output:

```text
vector and transpose (3,) (3,)
column and row (3, 1) (1, 3)
wrong residual (3, 3) [[0.0, -1.0, -2.0], [1.0, 0.0, -1.0], [2.0, 1.0, 0.0]]
wrong squared sum 12.0
right residual (3, 1) [[0.0], [0.0], [0.0]]
inner product 14.0
outer product [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]
```

The wrong entrywise mean squared error is 12/9=4/3. The intended error is zero. No tolerance policy can repair a comparison that computes the wrong collection of residuals.

### Step by step: the broadcast rule by hand, and the loss that is silently wrong

This part takes the section above one idea at a time: the shape rule applied by hand, the most common silent shape bug in machine-learning code with the assertion that stops it, and the two products `*` and `@` written as loops.

#### Idea 1: the result shape of two shapes

**Say it aloud.** Read `(3, 1)` as "shape three by one": "three rows, one column". Read `(3,)` as "shape three": "one axis of length three"; the comma shows it is a tuple with one number. Read `v[:, None]` as "v, all entries, new axis": "v as a column".

**How to think about it.**

1. *What is the rule?* The manual: "When operating on two arrays, NumPy compares their shapes element-wise. It starts with the trailing (i.e. rightmost) dimension and works its way left. Two dimensions are compatible when 1. they are equal, or 2. one of them is 1." and "missing dimensions are assumed to have size one" ([Broadcasting, NumPy v2.5 Manual](https://numpy.org/doc/stable/user/basics.broadcasting.html)).
2. *How do I apply it?* Write the two shapes right-aligned, one under the other. Fill empty places on the left with 1. In each column: equal lengths stay; a 1 against `n` becomes `n`; two different lengths, neither 1, is an error.
3. *What does a length-1 axis do?* Its single entry is reused for every position along that axis.
4. *What does the rule not check?* Meaning. It does not know that row `i` of one array and position `i` of the other describe the same example.

**By hand, every step.** `(3, 1)` with `(3,)`.

1. Right-align: `(3, 1)` over `( , 3)`.
2. Fill the empty place: `(3, 1)` over `(1, 3)`.
3. Last column: `1` against `3` gives `3`.
4. First column: `3` against `1` gives `3`.
5. Result: `(3, 3)`. Nine entries from three and three.

`(4, 3)` with `(4, 1)`: last column `3` against `1` gives 3; first column `4` and `4` gives 4. Result `(4, 3)`.

`(2, 3)` with `(2,)`: right-aligned, `(2, 3)` over `(1, 2)`. Last column: `3` against `2`, different and neither is 1. Error.

**In Python, line by line.** `broadcast_shape` is the hand procedure. `left.insert(0, 1)` puts a 1 at the front of the list. `zip(left, right)` walks the two lists together, one column at a time. `np.broadcast_shapes` is NumPy's own answer for comparison.

<!-- run:064-14 -->
```python
import numpy as np

def broadcast_shape(left, right):
    """The trailing-axis rule, written out. Returns the result shape or raises ValueError."""
    left, right = list(left), list(right)
    while len(left) < len(right):
        left.insert(0, 1)                               # missing leading axes count as length 1
    while len(right) < len(left):
        right.insert(0, 1)
    result = []
    for m, n in zip(left, right):
        if m == n or n == 1:
            result.append(m)
        elif m == 1:
            result.append(n)
        else:
            raise ValueError(f"lengths {m} and {n} do not match and neither is 1")
    return tuple(result)

for left, right in [((3, 1), (3,)), ((3, 1), (3, 1)), ((4, 3), (3,)), ((4, 3), (4, 1)), ((2, 3), (2,))]:
    try:
        mine = broadcast_shape(left, right)
    except ValueError as error:
        mine = "ValueError"
    try:
        numpys = np.broadcast_shapes(left, right)
    except ValueError:
        numpys = "ValueError"
    print(f"{str(left):7s} with {str(right):7s} -> by the rule {mine}   NumPy {numpys}")
```
<!-- out:064-14 -->
```text
(3, 1)  with (3,)    -> by the rule (3, 3)   NumPy (3, 3)
(3, 1)  with (3, 1)  -> by the rule (3, 1)   NumPy (3, 1)
(4, 3)  with (3,)    -> by the rule (4, 3)   NumPy (4, 3)
(4, 3)  with (4, 1)  -> by the rule (4, 3)   NumPy (4, 3)
(2, 3)  with (2,)    -> by the rule ValueError   NumPy ValueError
```

The hand rule and NumPy agree on all five pairs, including the error.

#### Idea 2: the bug in real code, and the assertion

**Say it aloud.** Read "the residual" as "prediction minus target, example by example". Read `assert prediction.shape == target.shape` as "stop here unless the two shapes are equal".

**How to think about it.**

1. *What shapes arrive in practice?* A model with one output per example returns shape `(N, 1)`. A file of targets is often read as shape `(N,)`.
2. *What does subtraction do with them?* By the rule above, `(N, 1)` minus `(N,)` is `(N, N)`: every prediction minus every target.
3. *What does the mean of the squares then measure?* The average squared difference over all `N²` pairs, most of which pair one example's prediction with another example's target.
4. *Why is it not noticed?* For finite real predictions and nonconstant targets, this wrong objective has a positive minimum: the targets' population variance. Predicting the mean target attains it. Constant targets can hide the bug: predicting that constant gives zero even with multiple examples. The derivation below proves both cases.
5. *What catches it?* One line before the subtraction: the shapes must be equal.

**By hand, every step.** Targets `1, 2, 3` and perfect predictions `1, 2, 3` as a column.

1. Intended residuals: `1 − 1 = 0`, `2 − 2 = 0`, `3 − 3 = 0`. Mean square: `0`.
2. Broadcast residual, row `i`, column `j`: prediction `i` minus target `j`.
   Row 0: `1 − 1 = 0`, `1 − 2 = −1`, `1 − 3 = −2`.
   Row 1: `2 − 1 = 1`, `2 − 2 = 0`, `2 − 3 = −1`.
   Row 2: `3 − 1 = 2`, `3 − 2 = 1`, `3 − 3 = 0`.
3. Squares: `0, 1, 4, 1, 0, 1, 4, 1, 0`. Sum: `12`.
4. Mean over nine entries: `12 / 9 = 4/3 ≈ 1.333`.

A perfect model is reported to have loss `1.333`.

**In Python, line by line.** The two functions differ by one `assert` line. An `assert condition, message` statement raises `AssertionError` with the message when the condition is false. The final cases show two ways to hide the defect: one example, or multiple examples with constant targets and perfect predictions. The shape check is needed in both cases.

<!-- run:064-15 -->
```python
import numpy as np

def mean_squared_error_wrong(prediction, target):
    return float(np.mean((prediction - target) ** 2))

def mean_squared_error(prediction, target):
    assert prediction.shape == target.shape, f"shapes differ: {prediction.shape} and {target.shape}"
    return float(np.mean((prediction - target) ** 2))

target = np.array([1.0, 2.0, 3.0])                      # shape (3,): what many data loaders return
prediction = np.array([[1.0], [2.0], [3.0]])            # shape (3, 1): what a model with one output returns
print("perfect predictions, loss should be 0")
print("no shape check :", mean_squared_error_wrong(prediction, target))
print("residual shape :", (prediction - target).shape)
try:
    mean_squared_error(prediction, target)
except AssertionError as error:
    print("with the check : AssertionError:", error)
print("after repair   :", mean_squared_error(prediction, target[:, None]))

one_target = np.array([5.0])                            # N = 1 hides the bug
one_prediction = np.array([[5.0]])
print("N = 1, no check:", mean_squared_error_wrong(one_prediction, one_target), "(the wrong code gives the right number)")

constant_target = np.array([5.0, 5.0])
constant_prediction = np.array([[5.0], [5.0]])
print("N = 2, constant targets, no check:", mean_squared_error_wrong(constant_prediction, constant_target),
      "residual shape:", (constant_prediction - constant_target).shape)
```
<!-- out:064-15 -->
```text
perfect predictions, loss should be 0
no shape check : 1.1234567890053333
residual shape : (3, 3)
with the check : AssertionError: shapes differ: (3, 1) and (3,)
after repair   : 0.0
N = 1, no check: 0.0 (the wrong code gives the right number)
N = 2, constant targets, no check: 0.0 residual shape: (2, 2)
```

Without the check: `1.1234567890053333`, the hand value `4/3`. With the check: an error naming both shapes. After reshaping the target to a column: `0.0`. The final line shows another test that hides the defect: two equal targets and perfect predictions give four zero residuals and loss zero despite the wrong shapes.

**Picture.** Look first at the right panel: three cells, one per example, each a prediction minus its own target, all zero. Then the left panel: the same three predictions down the side and the three targets across the top give nine cells. The three plain cells on the diagonal are the intended comparisons. The six crossed cells compare different examples; they are the entire loss of `12/9`.

![Two panels: a three by three table of prediction minus target with off-diagonal cells crossed out, and a single column of three zero residuals](../../figures/064_broadcast_residual.png)

**Common mistake.** Repairing the shape with `target.T`. A one-axis array has no second axis to swap, so `.T` returns the same shape `(3,)` (the original section's first output line). Use `target[:, None]` or `target.reshape(-1, 1)`; in a shape, `-1` means "work this length out from the number of entries".

#### Idea 3: `*` and `@` as loops

**Say it aloud.** Read `A * B` as "A times B, entry by entry". Read `A @ B` as "A matmul B" or "A matrix-multiplied by B": "each entry is a row of A dotted with a column of B". Read `C[i,j] = Σ_k A[i,k] B[k,j]` as "C i j equals the sum over k of A i k times B k j".

**How to think about it.**

1. *`*`:* no sum. Entry `(i, j)` of the result uses only entry `(i, j)` of each operand (after broadcasting).
2. *`@`:* a sum over a shared index `k`. Entry `(i, j)` uses the whole row `i` of `A` and the whole column `j` of `B`. The manual: "If both arguments are 2-D they are multiplied like conventional matrices." ([numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)).
3. *Shape check for `@`:* `(m, n) @ (n, p)` gives `(m, p)`. The two inner lengths must be equal; they are the range of `k`.
4. *One-axis operands:* the manual: "If the first argument is 1-D, it is promoted to a matrix by prepending a 1 to its dimensions. After matrix multiplication the prepended 1 is removed." For a one-axis second argument, NumPy instead appends a length-one axis, making `(n, 1)`, and removes that added axis afterward. Thus `(n,) @ (n,)` temporarily uses `(1, n) @ (n, 1)`, producing `(1, 1)`; removing both added axes leaves one scalar.

**By hand, every step.** `A = [[1, 2], [3, 4]]`, `B = [[2, 0], [1, 2]]`.

`A * B`: `1×2 = 2`, `2×0 = 0`, `3×1 = 3`, `4×2 = 8`. Result `[[2, 0], [3, 8]]`.

`A @ B`:

1. Entry `(0,0)`: row 0 of A is `1, 2`; column 0 of B is `2, 1`. `1×2 + 2×1 = 4`.
2. Entry `(0,1)`: column 1 of B is `0, 2`. `1×0 + 2×2 = 4`.
3. Entry `(1,0)`: row 1 of A is `3, 4`. `3×2 + 4×1 = 10`.
4. Entry `(1,1)`: `3×0 + 4×2 = 8`.

Result `[[4, 4], [10, 8]]`.

**In Python, line by line.** The two nested list comprehensions are the two index formulas. `float(...)` turns each NumPy number into a Python float so the lists print plainly.

<!-- run:064-16 -->
```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[2.0, 0.0], [1.0, 2.0]])

entrywise = [[float(A[i, j] * B[i, j]) for j in range(2)] for i in range(2)]                       # no sum
matrix = [[float(sum(A[i, k] * B[k, j] for k in range(2))) for j in range(2)] for i in range(2)]   # sum over k
print("A * B by loops:", entrywise, " NumPy:", (A * B).tolist())
print("A @ B by loops:", matrix, " NumPy:", (A @ B).tolist())

v = np.array([1.0, 2.0])
print("v.shape", v.shape, " v.T.shape", v.T.shape)
print("v @ v.T          :", float(v @ v.T), "(one number: 1*1 + 2*2)")
print("column @ row     :", (v[:, None] @ v[None, :]).tolist())
print("v[:, None] * v   :", (v[:, None] * v).tolist(), "(broadcasting gives the same table)")
try:
    np.matmul(A, 2.0)
except ValueError as error:
    print("A @ scalar raises:", type(error).__name__)
```
<!-- out:064-16 -->
```text
A * B by loops: [[2.0, 0.0], [3.0, 8.0]]  NumPy: [[2.0, 0.0], [3.0, 8.0]]
A @ B by loops: [[4.0, 4.0], [10.0, 8.0]]  NumPy: [[4.0, 4.0], [10.0, 8.0]]
v.shape (2,)  v.T.shape (2,)
v @ v.T          : 5.0 (one number: 1*1 + 2*2)
column @ row     : [[1.0, 2.0], [2.0, 4.0]]
v[:, None] * v   : [[1.0, 2.0], [2.0, 4.0]] (broadcasting gives the same table)
A @ scalar raises: ValueError
```

Loops and NumPy agree. `v @ v.T` printed one number, `5.0`; a column times a row printed the two-by-two table. The last line: `@` refuses a plain number, as the manual says: "Multiplication by scalars is not allowed, use `*` instead."

**Why a researcher cares.** The `(N, 1)` against `(N,)` loss is silent in any array library that broadcasts this way. Its symptom follows from the arithmetic: the average of `(pᵢ − tⱼ)²` over all pairs is smallest when every prediction equals the mean target, and its value there is the variance of the targets (variance is lesson 055). So a model that "trains" and then stays at a loss near the variance of its targets deserves a shape check first. One shape assertion at the top of the loss function removes the whole class.

**By hand, every step.** Let `N ≥ 1`, let `pᵢ` and `tⱼ` be finite real predictions and targets, and put `μ = (1/N) Σⱼ tⱼ`. Define the population variance `V = (1/N) Σⱼ (tⱼ − μ)²`; the denominator is `N`, not `N − 1`.

1. Add and subtract the mean: `pᵢ − tⱼ = (pᵢ − μ) − (tⱼ − μ)`.
2. Square by the distributive law: `(pᵢ − tⱼ)² = (pᵢ − μ)² − 2(pᵢ − μ)(tⱼ − μ) + (tⱼ − μ)²`.
3. Sum the centred targets: `Σⱼ(tⱼ − μ) = Σⱼ tⱼ − Nμ = 0`, by the definition of `μ`.
4. Average step 2 over `j` with `i` fixed. The first term repeats `N` times. The middle term vanishes by step 3. The last term averages to `V`. Thus `(1/N) Σⱼ(pᵢ − tⱼ)² = (pᵢ − μ)² + V`.
5. Average over `i`: `L_wrong = (1/N²) ΣᵢΣⱼ(pᵢ − tⱼ)² = (1/N) Σᵢ(pᵢ − μ)² + V`.
6. Each square is nonnegative. The minimum over freely chosen predictions is `V`, attained when every `pᵢ = μ`. Nonconstant targets have `V > 0`; constant targets have `V = 0`. A constrained model may not be able to attain that minimum.

**Say it aloud.** Read the last identity as "all-pairs loss equals mean squared distance of predictions from the target mean, plus target variance". For targets `1, 2, 3`, `μ = 2` and `V = (1 + 0 + 1)/3 = 2/3`. Predictions `1, 2, 3` add another `2/3`, giving `4/3`; predicting `2, 2, 2` leaves only `2/3`.

**In Python, line by line.** `Fraction` keeps each calculation exact. `direct` averages all pairs; `distance + variance` computes the separate terms. The assertion checks the identity on these examples.

<!-- run:064-30 -->
```python
from fractions import Fraction

for predictions, targets in [([1, 2, 3], [1, 2, 3]), ([2, 2, 2], [1, 2, 3]), ([5, 5], [5, 5])]:
    p, t = list(map(Fraction, predictions)), list(map(Fraction, targets))
    n = len(t)
    mean = sum(t) / n
    variance = sum((value - mean) ** 2 for value in t) / n
    distance = sum((value - mean) ** 2 for value in p) / n
    direct = sum((prediction - target) ** 2 for prediction in p for target in t) / (n * n)
    print("predictions", predictions, "targets", targets, "mean", mean,
          "distance", distance, "variance", variance, "loss", direct)
    assert direct == distance + variance
```
<!-- out:064-30 -->
```text
predictions [1, 2, 3] targets [1, 2, 3] mean 2 distance 2/3 variance 2/3 loss 4/3
predictions [2, 2, 2] targets [1, 2, 3] mean 2 distance 0 variance 2/3 loss 2/3
predictions [5, 5] targets [5, 5] mean 5 distance 0 variance 0 loss 0
```

## A reduction needs an axis, a denominator, and a representation

For X of shape `(N,D)`, summing `axis=0` removes the example coordinate and produces D feature totals. Summing `axis=1` removes the feature coordinate and produces N row totals. With `keepdims=True`, the reduced axis remains at length one. Thus feature totals have shape `(1,D)` and row totals `(N,1)`. The argument `dtype` to sum selects its accumulator and output representation. Integer reductions can overflow too; a wider accumulator increases capacity but does not supply arbitrary-precision arithmetic. [NumPy sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html).

The mean adds division by the count of reduced entries. Here a feature mean divides by N, whereas a whole-matrix mean divides by ND. Integer inputs ordinarily receive a float64 mean; float32 inputs ordinarily keep a float32 result and accumulation unless another dtype is requested. Our examples choose the dtype explicitly. [NumPy mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html).

Subtract feature means of shape `(1,D)` to center each feature. Subtract row means of shape `(N,1)` to center each example. If the retained singleton axis is missing, the subtraction can fail or align with the wrong axis. Coincidentally equal dimensions make that second error especially hard to notice.

Empty sums have the additive identity zero. A mean whose reduced count is zero has no denominator in our mathematical contract. Validate that count before requesting the mean; do not silently replace missing observations with a zero statistic. Array size alone is not enough to decide which reduced fibers exist: lesson 062 distinguished shape `(2,0,3)` reduced over axis one from the same shape reduced over axis zero.

```python
import numpy as np

x = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float64)
columns = np.sum(x, axis=0, keepdims=True, dtype=np.float64)
rows = np.sum(x, axis=1, keepdims=True, dtype=np.float64)
means = np.mean(x, axis=0, keepdims=True, dtype=np.float64)
print("feature totals", columns.shape, columns.tolist())
print("example totals", rows.shape, rows.tolist())
print("feature means", means.tolist())
print("centered features", (x - means).tolist())
counts = np.array([120, 120], dtype=np.int8)
print("explicit narrow sum", int(np.sum(counts, dtype=np.int8)))
print("explicit wide sum", int(np.sum(counts, dtype=np.int64)))
terms = np.array([2**24, 1, -(2**24)], dtype=np.float32)
print("float32 accumulation", float(np.sum(terms, dtype=np.float32)))
print("float64 accumulation", float(np.sum(terms, dtype=np.float64)))
empty = np.empty((0, 2), dtype=np.float64)
print("empty feature totals", np.sum(empty, axis=0, dtype=np.float64).tolist())
if empty.shape[0] == 0:
    print("feature mean rejected before division")
```

Expected output:

```text
feature totals (1, 2) [[6.0, 10.0]]
example totals (2, 1) [[4.0], [12.0]]
feature means [[3.0, 5.0]]
centered features [[-2.0, -2.0], [2.0, 2.0]]
explicit narrow sum -16
explicit wide sum 240
float32 accumulation 0.0
float64 accumulation 1.0
empty feature totals [0.0, 0.0]
feature mean rejected before division
```

The three stored floating inputs have exact sum one. The observed float32 accumulation loses the unit, whereas float64 retains it in this calculation. Specifying the accumulation dtype did not change the input dtype. Nor does one favorable result prove that all float64 sums are exact: lesson 063's representability and conditioning limits still apply. NumPy uses partial pairwise summation in some settings; do not attach the earlier sequential-loop error proof to an unspecified reduction algorithm. Its numerical behavior can depend on the chosen axis and memory layout as well as dtype. The empty-array example uses `np.empty` to request a shape and dtype without initializing entry values; because this shape has zero entries, there are no uninitialized values to inspect.

### Step by step: an axis, a denominator and an accumulator

This part takes the section above one idea at a time: what `axis=0` and `axis=1` sum, written as loops; why `keepdims=True` matters, with the bug that appears without it; and what dtype the total is kept in.

#### Idea 1: which index disappears

**Say it aloud.** Read `X.sum(axis=0)` as "X summed over axis zero": "for each column, add down the rows". Read `keepdims=True` as "keep dims true": "leave the summed axis in the shape with length one". Read `X.mean(axis=0)` as "the mean over axis zero": "each column's total divided by the number of rows".

**How to think about it.**

1. *What does the axis number name?* The index that is summed away. `axis=0` sums over the first index `i`; the result is indexed by what is left, `j`.
2. *What is the result shape?* The input shape with that axis removed: `(N, D)` becomes `(D,)` for `axis=0` and `(N,)` for `axis=1`. With `keepdims=True` the axis stays with length 1: `(1, D)` and `(N, 1)`.
3. *What is the denominator of a mean?* The length of the axis that was summed: `N` for `axis=0`, `D` for `axis=1`, `N × D` for no axis.
4. *Why keep the axis?* So the result broadcasts back against the input the way you intend. The manual: "With this option, the result will broadcast correctly against the input array." ([numpy.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html)).

**By hand, every step.** `X = [[1, 2, 3], [5, 6, 7]]`, so `N = 2`, `D = 3`.

1. `axis=0`, column 0: `1 + 5 = 6`. Column 1: `2 + 6 = 8`. Column 2: `3 + 7 = 10`. Totals `[6, 8, 10]`, shape `(3,)`.
2. Feature means: `6/2 = 3`, `8/2 = 4`, `10/2 = 5`.
3. `axis=1`, row 0: `1 + 2 + 3 = 6`. Row 1: `5 + 6 + 7 = 18`. Totals `[6, 18]`, shape `(2,)`.
4. Example means: `6/3 = 2`, `18/3 = 6`.
5. Whole mean: `(6 + 18) / 6 = 4`.

Now the bug. `S = [[1, 2], [10, 20]]` is square. The task: subtract each row's mean from that row.

1. Row means: `(1 + 2)/2 = 1.5` and `(10 + 20)/2 = 15`.
2. Intended: row 0 minus 1.5 gives `[−0.5, 0.5]`; row 1 minus 15 gives `[−5, 5]`.
3. Without `keepdims`, the means have shape `(2,)`. `(2, 2)` with `(2,)`: the `(2,)` is padded to `(1, 2)`, a *row*, so `1.5` is subtracted from *column* 0 and `15` from *column* 1.
4. Result: `[[1 − 1.5, 2 − 15], [10 − 1.5, 20 − 15]] = [[−0.5, −13], [8.5, 5]]`. No error, because the matrix is square.

**In Python, line by line.** The first two list comprehensions are the two sums written with their index: `for i in range(N)` inside means "sum over i". The assertion for centred rows is that every row now sums to zero; `np.allclose(values, 0.0)` is True when every entry is within a small tolerance of zero (the next section takes that tolerance apart).

<!-- run:064-17 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]])       # N = 2 examples (rows), D = 3 features (columns)
N, D = X.shape

feature_totals = [float(sum(X[i, j] for i in range(N))) for j in range(D)]     # sum over i: one number per column
example_totals = [float(sum(X[i, j] for j in range(D))) for i in range(N)]     # sum over j: one number per row
print("axis=0 by loops:", feature_totals, " NumPy:", X.sum(axis=0).tolist(), X.sum(axis=0).shape)
print("axis=1 by loops:", example_totals, " NumPy:", X.sum(axis=1).tolist(), X.sum(axis=1).shape)
print("keepdims shapes:", X.sum(axis=0, keepdims=True).shape, X.sum(axis=1, keepdims=True).shape)
print("feature means  :", X.mean(axis=0, keepdims=True).tolist(), "(each total divided by N = 2)")
print("example means  :", X.mean(axis=1, keepdims=True).tolist(), "(each total divided by D = 3)")
print("whole mean     :", float(X.mean()), "(divided by N*D = 6)")

# The bug: centre each ROW of a square matrix but forget keepdims.
S = np.array([[1.0, 2.0], [10.0, 20.0]])
row_means = S.mean(axis=1)                              # shape (2,): values [1.5, 15.0]
wrong = S - row_means                                   # (2,2) with (2,) -> aligned with COLUMNS
right = S - S.mean(axis=1, keepdims=True)               # (2,2) with (2,1) -> aligned with rows
print("wrong :", wrong.tolist(), " row sums", wrong.sum(axis=1).tolist())
print("right :", right.tolist(), " row sums", right.sum(axis=1).tolist())
assert np.allclose(right.sum(axis=1), 0.0), "rows are not centred"
print("the check on the wrong result:", bool(np.allclose(wrong.sum(axis=1), 0.0)))
try:
    X - X.mean(axis=1)                                  # a non-square matrix fails loudly instead
except ValueError as error:
    print("non-square:", error)
```
<!-- out:064-17 -->
```text
axis=0 by loops: [6.0, 8.0, 10.0]  NumPy: [6.0, 8.0, 10.0] (3,)
axis=1 by loops: [6.0, 18.0]  NumPy: [6.0, 18.0] (2,)
keepdims shapes: (1, 3) (2, 1)
feature means  : [[3.0, 4.0, 5.0]] (each total divided by N = 2)
example means  : [[2.0], [6.0]] (each total divided by D = 3)
whole mean     : 4.0 (divided by N*D = 6)
wrong : [[-0.5, -13.0], [8.5, 5.0]]  row sums [-13.5, 13.5]
right : [[-0.5, 0.5], [-5.0, 5.0]]  row sums [0.0, 0.0]
the check on the wrong result: False
non-square: operands could not be broadcast together with shapes (2,3) (2,) 
```

The wrong result has row sums `−13.5` and `13.5`; the right one has `0.0` and `0.0`. The check prints `False` for the wrong result, so the assertion would have stopped it. With the non-square `X` the same mistake raises an error. Square inputs are the dangerous ones: test shape-sensitive code with `N ≠ D`.

**Common mistake.** Testing with a square matrix, or with `N = D = 1`. Every axis mix-up passes the shape rules there. Choose test sizes that are all different, such as `N = 2` examples, `D = 3` input features and `H = 5` output units. An output unit produces one output coordinate per example; the affine layer below has output shape `(N, H)`.

#### Idea 2: the dtype of the running total

**Say it aloud.** Read "accumulator" as "the variable that holds the running total while the entries are added". Read `np.sum(x, dtype=np.float64)` as "sum x, keeping the total as a float64".

**How to think about it.**

1. *Where does a sum's total live?* In an accumulator with a dtype. If the total outgrows that dtype, an integer total wraps and a float total loses low digits.
2. *What does `np.sum` choose for small integers?* A wider one, for you. The manual: "The dtype of *a* is used by default unless *a* has an integer dtype of less precision than the default platform integer. In that case, if *a* is signed then the platform integer is used" ([numpy.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html)). For an unsigned input narrower than that platform integer, the accumulator is unsigned with the platform integer’s width. On this machine these wider accumulators are int64 for signed inputs and uint64 for unsigned inputs.
3. *Does that protect every total?* No. Elementwise `+` keeps the narrow dtype. A running total you declared yourself keeps its dtype. And int64 itself can overflow.
4. *What does `np.mean` choose?* The manual: "For integer inputs, the default is float64; for floating point inputs, it is the same as the input dtype", with the warning that "for floating-point input, the mean is computed using the same precision the input has. Depending on the input data, this can cause the results to be inaccurate, especially for float32" ([numpy.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html)).

**By hand, every step.** A float32 running total, entry by entry, over the manual's example: 262,144 entries equal to 1.0 followed by 262,144 entries equal to 0.1 (`512 × 512 = 262,144 = 2¹⁸`).

1. After the ones, the total is `262,144 = 2¹⁸` exactly.
2. The gap between neighbouring float32 values from `2¹⁸` up to `2¹⁹` is `2^(18−23) = 2⁻⁵ = 0.03125` (lesson 063 derived the gap `2^(e−52)` for float64, which has 52 fraction bits; float32 has 23, so its gap is `2^(e−23)`, and here `e = 18`).
3. Adding `0.1` must land on a multiple of `0.03125`. The candidates are `3 × 0.03125 = 0.09375` and `4 × 0.03125 = 0.125`. `0.1` is `0.00625` from the first and `0.025` from the second, so each addition adds `0.09375`.
4. Total after all additions: `262,144 + 262,144 × 0.09375 = 262,144 + 24,576 = 286,720`. This is below `2¹⁹ = 524,288`, so the gap did not change on the way.
5. Mean: `286,720 / 524,288 = 0.546875`. The true mean is `(1 + 0.1)/2 = 0.55`.

**In Python, line by line.** `np.cumsum(values)` returns every running total in order; taking its last entry gives the total of a strict entry-by-entry accumulation in the array's own dtype. `a.ravel()` is the array as one axis.

<!-- run:064-18 -->
```python
import numpy as np

counts = np.array([120, 120], dtype=np.int8)
print("np.sum(int8), no dtype   :", np.sum(counts), np.sum(counts).dtype)      # widened for you
print("np.sum(dtype=np.int8)    :", np.sum(counts, dtype=np.int8))             # you asked for int8
print("counts[:1] + counts[1:]  :", (counts[:1] + counts[1:]).tolist(), "(elementwise: stays int8)")

totals = np.zeros(1, dtype=np.uint8)                    # a running total with a dtype chosen too small
for batch_count in (200, 100):
    totals += np.uint8(batch_count)
print("uint8 running total      :", totals.tolist(), " true total: 300")

big = np.array([2**62, 2**62], dtype=np.int64)
print("np.sum(int64) past 2**63 :", np.sum(big), " true total:", 2**62 + 2**62)
print("Python sum of Python ints:", sum(int(v) for v in big))

# NumPy's documented example of an inaccurate float32 mean.
a = np.zeros((2, 512 * 512), dtype=np.float32)
a[0, :] = 1.0
a[1, :] = 0.1
print("np.mean, float32         :", np.mean(a), np.mean(a).dtype)
print("np.mean, float64 accumulator:", np.mean(a, dtype=np.float64))
one_at_a_time = np.cumsum(a.ravel())[-1] / np.float32(a.size)      # float32 running total, entry by entry
print("entry-by-entry float32   :", one_at_a_time, one_at_a_time.dtype)
print("mean over axis 0, then remaining axis :", np.mean(np.mean(a, axis=0)))
print("mean of an int8 array    :", np.mean(counts), np.mean(counts).dtype)
```
<!-- out:064-18 -->
```text
np.sum(int8), no dtype   : 240 int64
np.sum(dtype=np.int8)    : -16
counts[:1] + counts[1:]  : [-16] (elementwise: stays int8)
uint8 running total      : [44]  true total: 300
np.sum(int64) past 2**63 : -9223372036854775808  true total: 9223372036854775808
Python sum of Python ints: 9223372036854775808
np.mean, float32         : 0.55 float32
np.mean, float64 accumulator: 0.5500000007450581
entry-by-entry float32   : 0.546875 float32
mean over axis 0, then remaining axis : 0.5500001
mean of an int8 array    : 120.0 float64
```

Read the lines in order. `np.sum` on int8 without a `dtype` printed `240` as int64: widened for you. With `dtype=np.int8`, and with elementwise `+`, the result is `−16`. A uint8 running total of 200 and 100 holds `44`. Two int64 values of `2⁶²` sum to the smallest int64. Then the float32 means: `np.mean` printed `0.55` on this build, the entry-by-entry float32 total gives `0.546875` (the hand value), and taking means along one axis and then the other gives `0.5500001`. The manual's page prints `0.54999924` for the same `np.mean(a)` call; the manual explains why such results differ between methods: NumPy often uses "partial pairwise summation", and "the exact precision may vary". The float64 accumulator gives `0.5500000007450581`, a shortened decimal display of the exact mean of the *stored* float32 values; this mean is representable in float64 (float32's nearest value to 0.1 is slightly above 0.1).

**Common mistake.** Concluding from the `0.55` that float32 means are safe. One method on one layout gave a good answer; a different axis order gave `0.5500001`; a plain running total gave `0.546875`, wrong from the second decimal place. Ask for the accumulator you need: `np.mean(a, dtype=np.float64)`.

**Why a researcher cares.** Metrics are sums: a count of correct predictions, a total loss over an epoch, a mean pixel value over a dataset. A uint8 counter starting at zero and incremented by one wraps on its 256th increment. The relevant quantity is the count accumulated: 100 correct predictions among 300 examples still fit, but 256 correct predictions wrap to zero. A loss accumulated in float32 can lose small contributions as the hand calculation shows. The accumulator's dtype is part of the metric's definition.

## Finite inputs and acceptable error are different contracts

An entry is **finite** when it is neither an infinity nor a NaN. `np.isfinite(a)` returns a Boolean array of entrywise answers; `.all()` reduces that array to whether every answer is True. For a multi-entry array, `if a == b:` cannot stand in for a declared whole-array comparison: `==` gives entrywise results. Use a shape check and a deliberate reduction. A finite check on an empty array is vacuously true, so it cannot replace a nonempty requirement. [NumPy isfinite](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html).

Finite operands can produce nonfinite arithmetic. `np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")` temporarily requests exceptions for floating overflow, invalid operations, and division errors while allowing underflow. A **context manager** is an object used by `with` to enter a temporary context and clean it up when the block ends, including when an exception leaves it. Here it restores the previous floating-error policy. It does not validate input shapes, make an algorithm stable, or turn fixed-width integer overflow into arbitrary-precision computation. [NumPy errstate](https://numpy.org/doc/stable/reference/generated/numpy.errstate.html).

Underflow is ignored only as a stated numerical policy. It can be acceptable when a stable exponential tail becomes negligible; it can be unacceptable if the question requires relative accuracy for a tiny result. Check intermediate results before a later function can hide a failure. For example, a saturating nonlinearity returning a finite value from an infinite argument does not make the preceding affine computation valid.

For finite scalars a and b, NumPy's `isclose(a,b,atol=α,rtol=ρ)` uses the reference-scaled condition

```text
|a−b| ≤ α + ρ|b|.
```

Choose finite, nonnegative tolerances. Here **absolute tolerance** α has the units of a and b; **relative tolerance** ρ is dimensionless. This condition is generally asymmetric because b supplies the scale. `np.isclose` also permits broadcasting, so enforce required shape equality separately. Its defaults are not a scientific justification for accepting a result. [NumPy isclose](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html).

If a protocol instead specifies `|a−b| ≤ α+ρ max(|a|,|b|)`, implement that symmetric condition explicitly. Neither condition proves equality or establishes the correctness of a derivative. Tolerances should come from an error analysis or a declared experiment policy with independent references and deliberately wrong controls. Near a zero reference, the first condition reduces to an absolute-error requirement; multiplying zero by a relative tolerance supplies no allowance. Comparison arithmetic can itself overflow for extreme finite inputs, so reject invalid allowances and arithmetic rather than accepting an infinite allowance as permission for every error.

```python
import numpy as np

values = np.array([0.0, np.inf, np.nan], dtype=np.float64)
print("finite entries", np.isfinite(values).tolist())
print("all finite", bool(np.isfinite(values).all()))
print("empty all finite", bool(np.isfinite(np.empty(0, dtype=np.float64)).all()))
try:
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        largest = np.array([np.finfo(np.float64).max], dtype=np.float64)
        largest * 2.0
except FloatingPointError:
    print("finite-input overflow rejected")
left = np.array([9.0], dtype=np.float64)
right = np.array([10.0], dtype=np.float64)
print("reference is ten", np.isclose(left, right, atol=0.0, rtol=0.1).tolist())
print("reference is nine", np.isclose(right, left, atol=0.0, rtol=0.1).tolist())
allowance = 0.1 * np.maximum(np.abs(left), np.abs(right))
print("symmetric acceptance", (np.abs(left - right) <= allowance).tolist())
column = np.array([[1.0], [2.0]], dtype=np.float64)
vector = np.array([1.0, 2.0], dtype=np.float64)
print("comparison broadcast shape", np.isclose(column, vector).shape)
print("exact shape agreement", column.shape == vector.shape)
```

Expected output:

```text
finite entries [True, False, False]
all finite False
empty all finite True
finite-input overflow rejected
reference is ten [True]
reference is nine [False]
symmetric acceptance [True]
comparison broadcast shape (2, 2)
exact shape agreement False
```

The ten-percent relative allowance is intentionally large to expose asymmetry with a hand calculation: the difference is one, the first allowance is one, and the reversed allowance is 0.9. It is not a suggested research tolerance. The final shape check answers an interface question before any numerical criterion is considered.

### Step by step: finite checks and tolerances, each with the bug it prevents

This part takes the section above one idea at a time: how NaN and infinity behave in comparisons, the "best loss" bug and the check that stops it, and the `isclose` inequality worked by hand, including the default that accepts wrong tiny numbers.

#### Idea 1: NaN fails equality and ordered comparisons, but passes not-equal

**Say it aloud.** Read `np.isfinite(a).all()` as "is-finite of a, all": "every entry of a is an ordinary number, neither infinity nor NaN". Read NaN as "nan", short for "not a number". Read `np.errstate(over="raise")` as "error state, over equals raise": "inside this block, a float overflow raises an exception".

**How to think about it.**

1. *Where do infinity and NaN come from?* Infinity from a float result too large for the dtype (lesson 063's overflow). NaN from an operation with no meaningful value: infinity minus infinity, zero times infinity, zero divided by zero.
2. *How does NaN behave?* Addition, subtraction, multiplication and division with NaN propagate NaN. Ordered comparisons (`<`, `<=`, `>`, `>=`) and equality (`==`) with NaN give False, including `nan == nan`. Not-equal (`!=`) gives True, including `nan != nan`.
3. *What does that do to code?* `if loss < best:` is False for a NaN loss, so the branch is skipped and nothing looks wrong. `np.mean` of an array containing one NaN is NaN. `np.min` is NaN.
4. *What is the check?* The manual: `np.isfinite` will "Test element-wise for finiteness (not infinity and not Not a Number)" ([numpy.isfinite](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html)). Reduce with `.all()` to one Boolean and raise if it is False.
5. *Can I be told at the operation that created it?* For floats, yes. The manual: `np.errstate` is a "Context manager for floating-point error handling", with keywords `divide, over, under, invalid` and treatments including `'ignore'`, `'warn'`, `'raise'` ([numpy.errstate](https://numpy.org/doc/stable/reference/generated/numpy.errstate.html)).

**By hand, every step.** Four losses recorded during training: `0.9, 0.7, NaN, 0.6`. A loop keeps the best (smallest) loss, starting from `best = infinity`.

1. Step 0: `0.9 < infinity` is True. `best = 0.9`.
2. Step 1: `0.7 < 0.9` is True. `best = 0.7`.
3. Step 2: `NaN < 0.7` is False. `best` stays `0.7`. The NaN is skipped without a message.
4. Step 3: `0.6 < 0.7` is True. `best = 0.6`.

The loop reports a best loss of `0.6` and hides the NaN at step 2. This literal list of losses contains no model computation or weight update, so it cannot tell us whether weights or later results were affected. Inspect the loss computation, inputs, gradients and any update before drawing that conclusion. An invalid calculation performed only for logging can produce NaN while leaving finite weights unchanged.

**In Python, line by line.** `float("nan")` and `float("inf")` build the special values. `np.flatnonzero(mask)` returns the positions where a Boolean array is True; `~` flips True and False. The `with np.errstate(over="ignore", invalid="ignore"):` block computes quietly so the snippet can show the values; the last block asks for an exception instead.

<!-- run:064-19 -->
```python
import numpy as np

nan = float("nan")
print("nan == nan        :", nan == nan)
print("nan != nan, nan != 0:", nan != nan, nan != 0)
print("nan > 0, nan < 0  :", nan > 0, nan < 0)
losses = np.array([0.9, 0.7, np.nan, 0.6])
print("mean with a NaN   :", float(np.mean(losses)))
print("min with a NaN    :", float(np.min(losses)))
print("argmin with a NaN :", int(np.argmin(losses)), "(the position of the NaN)")

best = float("inf")                                     # the usual "keep the best loss" loop
for step, loss in enumerate(losses.tolist()):
    if loss < best:                                     # False for NaN, so the NaN is skipped in silence
        best = loss
print("best loss kept    :", best)

def require_finite(name, values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        bad = np.flatnonzero(~np.isfinite(values))      # positions that are inf or NaN
        raise ValueError(f"{name} has non-finite entries at positions {bad.tolist()}")

try:
    require_finite("losses", losses)
except ValueError as error:
    print("the check         :", error)

with np.errstate(over="ignore", invalid="ignore"):      # compute quietly to show where NaN comes from
    big = np.array([1e200]) * np.array([1e200])         # overflow: inf
    print("1e200 * 1e200     :", big.tolist(), " inf - inf:", (big - big).tolist())
try:
    with np.errstate(over="raise"):
        np.array([1e200]) * np.array([1e200])
except FloatingPointError as error:
    print("with over='raise' :", error)
```
<!-- out:064-19 -->
```text
nan == nan        : False
nan != nan, nan != 0: True True
nan > 0, nan < 0  : False False
mean with a NaN   : nan
min with a NaN    : nan
argmin with a NaN : 2 (the position of the NaN)
best loss kept    : 0.6
the check         : losses has non-finite entries at positions [2]
1e200 * 1e200     : [inf]  inf - inf: [nan]
with over='raise' : overflow encountered in multiply
```

`nan == nan` is False. The mean and the minimum of the losses are NaN, `argmin` points at the NaN, and the loop kept `0.6`. The check names position 2. The last three lines show the source: `1e200 × 1e200` overflows to infinity, infinity minus infinity is NaN, and with `over='raise'` the multiplication raises at once.

**Common mistake.** Checking only the final result. The original section's sentence "Check intermediate results before a later function can hide a failure" is this bug: a later `max`, a clip, or a comparison can turn a NaN or infinity back into an ordinary-looking number. Check at the point of production, or run the computation under `np.errstate(over="raise", invalid="raise", divide="raise")`.

#### Idea 2: the `isclose` inequality by hand

**Say it aloud.** Read `|a − b| ≤ α + ρ|b|` as "the absolute value of a minus b is at most alpha plus rho times the absolute value of b": "the difference is within an absolute allowance plus a fraction of the reference". Read `rtol` as "r-tol", the relative tolerance `ρ`; read `atol` as "a-tol", the absolute tolerance `α`.

**How to think about it.**

1. *What kind of statement is it?* An inequality with two numbers to compare and two allowances you choose.
2. *What are the defaults?* `rtol=1e-05, atol=1e-08` ([numpy.isclose](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html)).
3. *Which term matters when?* For values near 1, `ρ|b| ≈ 10⁻⁵` is a thousand times `α = 10⁻⁸`: the relative term decides. For values near `10⁻¹⁰`, `ρ|b| ≈ 10⁻¹⁵` and `α = 10⁻⁸` is ten million times larger: the absolute term decides, and it accepts anything smaller than `10⁻⁸`.
4. *What does the manual warn?* "The default atol is not appropriate for comparing numbers with magnitudes much smaller than one".
5. *Is the order of the arguments free?* No: "it assumes b is the reference value – so that isclose(a, b) might be different from isclose(b, a)".

**By hand, every step.** Defaults `ρ = 10⁻⁵`, `α = 10⁻⁸`.

1. `a = 1.00001`, `b = 1`: difference `0.00001 = 10⁻⁵`. Allowance `10⁻⁸ + 10⁻⁵ × 1 = 1.001 × 10⁻⁵`. `10⁻⁵ ≤ 1.001 × 10⁻⁵`: accepted.
2. `a = 1.00002`, `b = 1`: difference `2 × 10⁻⁵`. Allowance `1.001 × 10⁻⁵`. Not accepted.
3. `a = 10⁻¹⁰`, `b = 2 × 10⁻¹⁰`: difference `10⁻¹⁰`. Allowance `10⁻⁸ + 10⁻⁵ × 2 × 10⁻¹⁰ = 10⁻⁸ + 2 × 10⁻¹⁵ ≈ 10⁻⁸`. `10⁻¹⁰ ≤ 10⁻⁸`: accepted, although `a` is half of `b`.
4. `a = 3 × 10⁻⁹`, `b = 0`: difference `3 × 10⁻⁹`. Allowance `10⁻⁸ + 0`. Accepted.

**In Python, line by line.** `close_by_hand` returns two things, the verdict and the allowance. `{a:<8g}` in the formatted string prints `a` in a short general form, padded to eight characters. `np.allclose(x, y)` is `np.isclose(x, y).all()`: one Boolean for whole arrays. `np.testing.assert_allclose` raises instead of returning False; its defaults are different, `rtol=1e-07, atol=0` ([numpy.testing.assert_allclose](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html)), and its `strict=True` option will "raise an `AssertionError` when either the shape or the data type of the arguments does not match".

<!-- run:064-20 -->
```python
import numpy as np

def close_by_hand(a, b, rtol=1e-05, atol=1e-08):
    allowance = atol + rtol * abs(b)                    # b is the reference
    return abs(a - b) <= allowance, allowance

for a, b in [(1.00001, 1.0), (1.00002, 1.0), (1e-10, 2e-10), (3e-9, 0.0)]:
    verdict, allowance = close_by_hand(a, b)
    print(f"a={a:<8g} b={b:<6g} |a-b|={abs(a - b):.3g}  allowance={allowance:.3g}  by hand {verdict}  np.isclose {bool(np.isclose(a, b))}")

# The bug: two tiny gradients that differ by a factor of two "agree" under the defaults.
computed = np.array([1e-10, -3e-10])
reference = np.array([2e-10, -6e-10])
print("np.allclose with defaults  :", bool(np.allclose(computed, reference)))
print("relative only (atol=0)     :", bool(np.allclose(computed, reference, rtol=1e-5, atol=0.0)))
try:
    np.testing.assert_allclose(computed, reference, rtol=1e-7)     # its default atol is 0
except AssertionError:
    print("assert_allclose            : AssertionError")

column = np.array([[1.0], [2.0]])
vector = np.array([1.0, 2.0])
print("allclose((2,1), (2,))      :", bool(np.allclose(column, vector[:, None])), "after reshaping;",
      "isclose broadcast shape without it:", np.isclose(column, vector).shape)
try:
    np.testing.assert_allclose(column, vector, strict=True)
except AssertionError:
    print("assert_allclose(strict=True) on shapes (2,1) and (2,): AssertionError")

print("matching infinities allclose:", bool(np.allclose([np.inf], [np.inf], rtol=1e-6, atol=1e-8)))
print("infinity is finite          :", bool(np.isfinite([np.inf]).all()))
```
<!-- out:064-20 -->
```text
a=1.00001  b=1      |a-b|=1e-05  allowance=1e-05  by hand True  np.isclose True
a=1.00002  b=1      |a-b|=2e-05  allowance=1e-05  by hand False  np.isclose False
a=1e-10    b=2e-10  |a-b|=1e-10  allowance=1e-08  by hand True  np.isclose True
a=3e-09    b=0      |a-b|=3e-09  allowance=1e-08  by hand True  np.isclose True
np.allclose with defaults  : True
relative only (atol=0)     : False
assert_allclose            : AssertionError
allclose((2,1), (2,))      : True after reshaping; isclose broadcast shape without it: (2, 2)
assert_allclose(strict=True) on shapes (2,1) and (2,): AssertionError
matching infinities allclose: True
infinity is finite          : False
```

The four hand verdicts match `np.isclose`. The `:.3g` fields round the display to three significant digits: the first allowance is `1.001e-05`, displayed as `1e-05`, so the display hides its `1e-08` margin. The hand calculation used exact decimal inputs. In binary64, `1.00001 - 1.0` prints `1.0000000000065512e-05`, slightly above `1e-05` but still below the actual allowance. The comparison uses the stored values, not the shortened display. Then the bug: two gradient vectors whose entries differ by a factor of two "agree" under `np.allclose` with defaults, because every entry is far below `10⁻⁸`. With `atol=0` the comparison is relative only and fails, as it should. `assert_allclose`, whose default `atol` is zero, also fails. The shape-comparison lines show the trap from the original section: `isclose` broadcasts a `(2,1)` against a `(2,)` to `(2,2)`, while `assert_allclose(strict=True)` refuses the mismatched shapes.

**Common mistake.** Using `np.allclose(computed, reference)` with defaults as a gradient test. Gradients are often small numbers; a gradient that is wrong by a factor of two, or is all zeros, passes. Set `atol` from the scale of the quantity (often `0.0` together with a separate rule for entries whose reference is exactly zero), put the reference second, and include a deliberately wrong input that the test must reject.

**Why a researcher cares.** A test that cannot fail gives false confidence. Two controls make a numerical check worth having: finite-value checks at the point where numbers are produced, and a tolerance whose absolute part is smaller than the quantities being compared. The original affine helper below checks finiteness. The separate gradient-check snippet uses explicit tolerances and a deliberately wrong control, but it has no explicit finite-value checks. As the final two output lines show, `allclose` accepts matching infinities; agreement does not establish finiteness.

## Translate the derivative identity while preserving its domain

Return to 062's affine map, now storing bias b as a row of shape `(1,H)`:

```text
X: (N,D),    W: (H,D),    b: (1,H),    T: (N,H),
Y = X Wᵀ + b,
L = (1/(2N)) Σ_i Σ_j (Y_ij−T_ij)²,    N,D,H ≥ 1.
```

Each row is one example. T denotes targets here; it is not a transpose operator. The superscript in Wᵀ, implemented by `W.T`, swaps its two axes. The denominator averages examples and the factor one half cancels the derivative of squaring. It does not average output units. Define `R=Y−T` and `G=R/N`. Then the exact real derivatives and implementation shapes are

| Quantity | NumPy expression | Shape | Summed index |
| --- | --- | --- | --- |
| Y | `X @ W.T + b` | `(N,H)` | feature in the matrix product |
| gradient of X | `G @ W` | `(N,D)` | output unit |
| gradient of W | `G.T @ X` | `(H,D)` | example |
| gradient of b | `np.sum(G, axis=0, keepdims=True, dtype=np.float64)` | `(1,H)` | example |

To recover the weight rule rather than memorize a transpose, write `∂L/∂W[j,k] = Σ_i G[i,j] X[i,k]`. Its free coordinates are j,k, hence `(H,D)`. The same bias entry b[0,j] affects every row, so its derivative collects every G[i,j]. The exact identities were proved using finite sums in 062; float operations evaluate approximations to those identities on their represented inputs. This is not differentiation of the discontinuous rounding operation itself.

Our example helper accepts only finite, nonempty, plain float64 matrices. It rejects wrong ranks, widths, and target shapes before arithmetic. It leaves caller arrays unchanged and permits read-only or noncontiguous inputs because it only reads them. These decisions match the kind of boundary required by the [batched network lab](../../research/neural_networks/arrays/README.md). The helper computes a squared-error affine layer; that lab extends the same discipline to nonlinear layers and a different loss.

The example uses `np.array_equal` for a whole-array exact comparison: it requires matching shapes and equal entries and returns one Boolean. It does not enforce our float64 dtype contract; the validator checks that separately. [NumPy exact array comparison](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html).

```python
import numpy as np

def require_matrix(value, name):
    if type(value) is not np.ndarray or value.dtype != np.dtype("float64"):
        raise ValueError(name + " must be a plain float64 array")
    if value.ndim != 2 or any(length == 0 for length in value.shape):
        raise ValueError(name + " must be a nonempty matrix")
    if not np.isfinite(value).all():
        raise ValueError(name + " must be finite")

def affine_loss_and_gradients(x, w, b, target):
    for name, value in (("x", x), ("w", w), ("b", b), ("target", target)):
        require_matrix(value, name)
    n, d = x.shape
    h, weight_width = w.shape
    if weight_width != d or b.shape != (1, h) or target.shape != (n, h):
        raise ValueError("incompatible affine shapes")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        prediction = x @ w.T + b
        residual = prediction - target
        loss = np.sum(residual * residual, dtype=np.float64) / (2 * n)
        g = residual / n
        grad_x = g @ w
        grad_w = g.T @ x
        grad_b = np.sum(g, axis=0, keepdims=True, dtype=np.float64)
    for value in (prediction, loss, grad_x, grad_w, grad_b):
        if not np.isfinite(value).all():
            raise ValueError("nonfinite affine result")
    return float(loss), prediction, grad_x, grad_w, grad_b

x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
w = np.array([[2.0, -1.0]], dtype=np.float64)
b = np.array([[1.0]], dtype=np.float64)
target = np.array([[0.0], [1.0]], dtype=np.float64)
x.flags.writeable = False
loss, prediction, gx, gw, gb = affine_loss_and_gradients(x, w, b, target)
print("prediction and loss", prediction.tolist(), loss)
print("input gradient", gx.tolist())
print("weight gradient", gw.tolist())
print("bias gradient", gb.shape, gb.tolist())
expected_w = np.array([[3.5, 5.0]], dtype=np.float64)
print("exact hand reference", np.array_equal(gw, expected_w))
updated_w = w - 0.5 * gw
print("fresh update", updated_w.tolist(), np.shares_memory(updated_w, w))
print("caller weight", w.tolist())
try:
    affine_loss_and_gradients(x, w, b, target[:, 0])
except ValueError:
    print("one-axis target rejected")
try:
    affine_loss_and_gradients(x.astype(np.float32), w, b, target)
except ValueError:
    print("wrong dtype rejected")
```

Expected output:

```text
prediction and loss [[1.0], [3.0]] 1.25
input gradient [[1.0, -0.5], [2.0, -1.0]]
weight gradient [[3.5, 5.0]]
bias gradient (1, 1) [[1.5]]
exact hand reference True
fresh update [[0.25, -3.5]] False
caller weight [[2.0, -1.0]]
one-axis target rejected
wrong dtype rejected
```

The independent rational calculation gives Y=(1,3)ᵀ, R=(1,2)ᵀ, L=5/4, and G=(1/2,1)ᵀ. Consequently `G.T @ X` is `(1/2·1+1·3, 1/2·2+1·4)=(7/2,5)`. Every arithmetic quantity in this small example is an exactly representable integer or binary fraction within range, so an exact comparison with that hand reference is justified. General nonlinear tests need a declared tolerance policy instead.

The update uses a new expression array, preserving w. Replacing it with an in-place update would change the ownership contract. Dividing gw or gb by N again would change the derivative contract. Accepting a one-axis target would change the shape contract. Converting any input silently would change the representation contract. These are distinct errors even if each altered program still prints finite numbers.

### Step by step: every formula as loops, then as arrays, then checked

This part takes the section above one idea at a time: each line of the table recomputed with explicit indices on a small non-square example, a check of the weight gradient against measured slopes with a deliberately wrong control, and the in-place update that silently destroys a saved checkpoint.

#### Idea 1: read the index formula, then write the array expression

**Say it aloud.** Read `Y = X Wᵀ + b` as "Y equals X times W transpose, plus b". Read `Y[i,j] = Σ_k X[i,k] W[j,k] + b[0,j]` as "Y i j equals the sum over k of X i k times W j k, plus b zero j": "output unit j for example i is the dot product of example i's features with unit j's weights, plus unit j's bias". Read `∂L/∂W[j,k]` as "the partial derivative of L with respect to W j k": "how fast the loss changes when only that one weight changes". Read `G.T @ X` as "G transpose matmul X".

**How to think about it.**

1. *What are the objects?* `X`: `N` examples by `D` features. `W`: `H` output units by `D` features. `b`: one bias per unit, stored as a row `(1, H)`. `T`: the targets, `N` by `H`. `L`: one number.
2. *What is a gradient's shape?* The shape of the thing it is the gradient of. `∂L/∂W` has one entry per weight, so `(H, D)`. This is the first check to run on any gradient.
3. *How do I get from an index formula to an array expression?* Find the summed index. In `Σ_i G[i,j] X[i,k]`, the sum is over `i` and the result is indexed `(j, k)`. A matrix product sums over the *inner* index, so `i` must be inner: `G.T` has index order `(j, i)`, `X` has `(i, k)`, and `G.T @ X` has `(j, k)`.
4. *What divides by `N`?* Only `G = R/N`. Every gradient is built from `G`, so each contains the `1/N` exactly once.
5. *What do I test with?* Sizes that differ where a mix-up is possible. The example below uses `N = 2`, `D = 3`, `H = 2`, so a shape alone would not reveal `N` confused with `H`; the hand values do, because every entry is compared.

**By hand, every step.** `X = [[1, 2, 0], [3, 4, 1]]`, `W = [[2, −1, 1], [0, 1, 2]]`, `b = [[1, 0]]`, `T = [[0, 1], [1, 2]]`. `N = 2`, `D = 3`, `H = 2`.

1. `Y[0,0] = 1×2 + 2×(−1) + 0×1 + 1 = 2 − 2 + 0 + 1 = 1`.
2. `Y[0,1] = 1×0 + 2×1 + 0×2 + 0 = 2`.
3. `Y[1,0] = 3×2 + 4×(−1) + 1×1 + 1 = 6 − 4 + 1 + 1 = 4`.
4. `Y[1,1] = 3×0 + 4×1 + 1×2 + 0 = 6`.
5. `R = Y − T = [[1 − 0, 2 − 1], [4 − 1, 6 − 2]] = [[1, 1], [3, 4]]`.
6. `L = (1² + 1² + 3² + 4²) / (2 × 2) = (1 + 1 + 9 + 16)/4 = 27/4 = 6.75`.
7. `G = R/2 = [[0.5, 0.5], [1.5, 2]]`.
8. `∂L/∂W[0,0] = G[0,0]X[0,0] + G[1,0]X[1,0] = 0.5×1 + 1.5×3 = 5`.
9. `∂L/∂W[0,1] = 0.5×2 + 1.5×4 = 7`. `∂L/∂W[0,2] = 0.5×0 + 1.5×1 = 1.5`.
10. `∂L/∂W[1,0] = G[0,1]X[0,0] + G[1,1]X[1,0] = 0.5×1 + 2×3 = 6.5`. `∂L/∂W[1,1] = 0.5×2 + 2×4 = 9`. `∂L/∂W[1,2] = 0.5×0 + 2×1 = 2`.
11. `∂L/∂b[0,0] = G[0,0] + G[1,0] = 0.5 + 1.5 = 2`. `∂L/∂b[0,1] = 0.5 + 2 = 2.5`.
12. `∂L/∂X[0,0] = G[0,0]W[0,0] + G[0,1]W[1,0] = 0.5×2 + 0.5×0 = 1`. The other five entries follow the same pattern and are printed below.

**In Python, line by line.** The first half converts the arrays to nested lists and writes each formula as a list comprehension whose `for` clauses are the formula's indices: the innermost `sum(... for k in range(D))` is `Σ_k`. The second half writes the four array expressions from the original table and compares with `np.array_equal`, which is justified here because every number in this example is a small integer or a half, exactly representable.

<!-- run:064-21 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]])       # N = 2 examples, D = 3 features
W = np.array([[2.0, -1.0, 1.0], [0.0, 1.0, 2.0]])      # H = 2 output units, D = 3 features
b = np.array([[1.0, 0.0]])                             # shape (1, H)
T = np.array([[0.0, 1.0], [1.0, 2.0]])                 # targets, shape (N, H)
N, D = X.shape
H = W.shape[0]

# Every formula as explicit loops over its indices. .tolist() turns the arrays into nested lists of Python floats.
X, W, b, T = X.tolist(), W.tolist(), b.tolist(), T.tolist()
Y = [[sum(X[i][k] * W[j][k] for k in range(D)) + b[0][j] for j in range(H)] for i in range(N)]
R = [[Y[i][j] - T[i][j] for j in range(H)] for i in range(N)]
L = sum(R[i][j] ** 2 for i in range(N) for j in range(H)) / (2 * N)
G = [[R[i][j] / N for j in range(H)] for i in range(N)]
grad_W = [[sum(G[i][j] * X[i][k] for i in range(N)) for k in range(D)] for j in range(H)]
grad_b = [[sum(G[i][j] for i in range(N)) for j in range(H)]]
grad_X = [[sum(G[i][j] * W[j][k] for j in range(H)) for k in range(D)] for i in range(N)]
print("Y      ", Y)
print("R      ", R)
print("L      ", L)
print("G      ", G)
print("grad_W ", grad_W)
print("grad_b ", grad_b)
print("grad_X ", grad_X)

# The same quantities as array expressions.
X, W, b, T = np.array(X), np.array(W), np.array(b), np.array(T)
Ya = X @ W.T + b
Ga = (Ya - T) / N
print("matches loops:",
      np.array_equal(Ya, np.array(Y)),
      np.array_equal(Ga.T @ X, np.array(grad_W)),
      np.array_equal(np.sum(Ga, axis=0, keepdims=True), np.array(grad_b)),
      np.array_equal(Ga @ W, np.array(grad_X)))
print("shapes       :", Ya.shape, (Ga.T @ X).shape, np.sum(Ga, axis=0, keepdims=True).shape, (Ga @ W).shape)
```
<!-- out:064-21 -->
```text
Y       [[1.0, 2.0], [4.0, 6.0]]
R       [[1.0, 1.0], [3.0, 4.0]]
L       6.75
G       [[0.5, 0.5], [1.5, 2.0]]
grad_W  [[5.0, 7.0, 1.5], [6.5, 9.0, 2.0]]
grad_b  [[2.0, 2.5]]
grad_X  [[1.0, 0.0, 1.5], [3.0, 0.5, 5.5]]
matches loops: True True True True
shapes       : (2, 2) (2, 3) (1, 2) (2, 3)
```

Every printed value equals the hand value, the four comparisons are True, and the shapes are `(N,H) = (2,2)`, `(H,D) = (2,3)`, `(1,H) = (1,2)` and `(N,D) = (2,3)`: each gradient has the shape of its variable.

#### Idea 2: measure the slope and compare, with a control that must fail

**Say it aloud.** Let `E[j,k]` be the matrix with a 1 at coordinate `(j,k)` and zeros elsewhere. Read `(L(W + h E[j,k]) − L(W − h E[j,k])) / (2h)` as "L at W plus h times E j k, minus L at W minus h times E j k, over two h": "the measured slope when only weight j k moves a small distance h each way". Adding the scalar `h` to `W` would move every weight and answer a different question.

**How to think about it.**

1. *What does a derivative claim?* That moving one weight by a small `h` changes the loss by about `h` times the derivative (lesson 039).
2. *How do I test a formula for it?* Move each weight up and down by `h`, measure the slope, and compare with the formula's value for that coordinate.
3. *How close should they be?* For this loss, which is a quadratic in each weight, the two-sided slope has no error from the curve itself; what remains is rounding, of size roughly (rounding error of `L`) divided by `h`. With `L ≈ 7`, rounding near `10⁻¹⁵` and `h = 10⁻⁶`, expect an error near `10⁻⁹`.
4. *What tolerance, then?* Relative `10⁻⁶` with absolute `10⁻⁸` is looser than the expected error and much tighter than the gradient entries (which are from 1.5 to 9), so the absolute term cannot hide a wrong value here.
5. *What makes the test trustworthy?* A wrong gradient that it rejects. Dividing by `N` a second time is the classic one.
6. *What about ownership?* Each perturbed weight matrix is a `W.copy()`; the test must not move `W`.

**By hand, every step.** Hold every weight except one fixed. Call that coordinate `w`; the squared-error loss becomes a quadratic `q(w) = A w² + B w + C`, where `A`, `B` and `C` stay fixed. Each residual is affine in `w`, so squaring and adding residuals gives this form.

1. Expand the positive perturbation: `q(w+h) = A w² + 2Awh + A h² + Bw + Bh + C`.
2. Expand the negative perturbation: `q(w−h) = A w² − 2Awh + A h² + Bw − Bh + C`.
3. Subtract. The `A w²`, `A h²`, `Bw` and `C` terms cancel. The remainder is `4Awh + 2Bh`.
4. For nonzero `h`, divide by `2h`: `(q(w+h) − q(w−h))/(2h) = 2Aw + B`.
5. Differentiate the polynomial: `q′(w) = 2Aw + B`, the same expression. This is exact real arithmetic; evaluating the two losses as floats can still round.

**In Python, line by line.** For `q(w) = w²`, set `w = 2` and `h = 1/10`. `Fraction` checks the cancellation without float rounding before the array experiment measures its rounded slopes.

<!-- run:064-31 -->
```python
from fractions import Fraction

w, h = Fraction(2), Fraction(1, 10)
plus, minus = (w + h) ** 2, (w - h) ** 2
slope = (plus - minus) / (2 * h)
print("q(w+h):", plus, "q(w-h):", minus)
print("difference:", plus - minus, "divisor:", 2 * h)
print("two-sided slope:", slope, "derivative:", 2 * w)
assert slope == 2 * w
```
<!-- out:064-31 -->
```text
q(w+h): 441/100 q(w-h): 361/100
difference: 4/5 divisor: 1/5
two-sided slope: 4 derivative: 4
```

**In Python, line by line.** `np.zeros_like(W)` makes an array of zeros with `W`'s shape and dtype. The double loop visits every coordinate `(j, k)`. `up[j, k] += step` changes one entry of the copy in place.

<!-- run:064-22 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]])
W = np.array([[2.0, -1.0, 1.0], [0.0, 1.0, 2.0]])
b = np.array([[1.0, 0.0]])
T = np.array([[0.0, 1.0], [1.0, 2.0]])
N = X.shape[0]

def loss(weights):
    residual = X @ weights.T + b - T
    return float(np.sum(residual * residual) / (2 * N))

G = (X @ W.T + b - T) / N
grad_W = G.T @ X                                        # the formula under test
wrong_grad_W = grad_W / N                               # a deliberately wrong control: divided by N twice

step = 1e-6
numeric = np.zeros_like(W)
for j in range(W.shape[0]):
    for k in range(W.shape[1]):
        up, down = W.copy(), W.copy()                   # copies: W itself must not move
        up[j, k] += step
        down[j, k] -= step
        numeric[j, k] = (loss(up) - loss(down)) / (2 * step)    # slope of the loss in coordinate (j, k)

print("formula      :", grad_W.tolist())
print("measured     :", [[round(v, 6) for v in row] for row in numeric.tolist()])
print("largest gap  :", float(np.abs(numeric - grad_W).max()))
print("formula accepted      :", bool(np.allclose(numeric, grad_W, rtol=1e-6, atol=1e-8)))
print("wrong control accepted:", bool(np.allclose(numeric, wrong_grad_W, rtol=1e-6, atol=1e-8)))
```
<!-- out:064-22 -->
```text
formula      : [[5.0, 7.0, 1.5], [6.5, 9.0, 2.0]]
measured     : [[5.0, 7.0, 1.5], [6.5, 9.0, 2.0]]
largest gap  : 4.2371084418846294e-10
formula accepted      : True
wrong control accepted: False
```

The measured slopes round to the formula's values; the largest gap is about `4.2 × 10⁻¹⁰`, the predicted order. The formula is accepted and the wrong control is rejected. If the wrong control had been accepted, the test would have been worthless whatever it said about the formula.

**Common mistake.** Perturbing `W` itself: `W[j, k] += step` followed by forgetting to subtract it back, or subtracting and leaving a rounding residue in the weights. Use copies, or assert afterwards that `W` equals a saved copy.

#### Idea 3: the update step, in place or new, and the lost checkpoint

**Say it aloud.** Read `w -= 0.5 * gradient` as "w minus-equals one half times the gradient": "move the stored weights against the gradient, in their own buffer".

**How to think about it.**

1. *Which arrays exist?* The weights. Possibly a "best so far" record. Possibly an optimiser's view of the weights.
2. *What does `best_w = w` record?* Nothing: it is a second label on the same array.
3. *What then happens on `w -= ...`?* The one array changes, and both labels show the new values. The "saved" weights are gone.
4. *Two repairs:* save with `w.copy()`, or update with `w = w - ...` (a new array). They are different contracts: the first keeps one array for the weights for the whole run (views of it stay valid); the second makes a new array each step (old holders keep old values).
5. *And the dtype?* A new array takes the promoted dtype; an in-place update keeps the weights' dtype. With float32 weights and a float64 gradient, `w = w - lr * g` silently turns the weights into float64 after one step.

**By hand, every step.** `w = [[2, −1]]`, gradient `[[3.5, 5]]` (the original section's worked values), step size `0.5`.

1. `0.5 × 3.5 = 1.75`; `0.5 × 5 = 2.5`.
2. New weights: `2 − 1.75 = 0.25`; `−1 − 2.5 = −3.5`. So `[[0.25, −3.5]]`.
3. With `best_w = w` and an in-place update: `best_w` also reads `[[0.25, −3.5]]`.
4. With `best_w = w.copy()`: `best_w` reads `[[2, −1]]`.

**In Python, line by line.** Three runs of the same step. The assertion `not np.shares_memory(best_w, w)` is the check that a checkpoint is a real copy. The last line prints the dtypes of the two update styles for float32 weights.

<!-- run:064-23 -->
```python
import numpy as np

w = np.array([[2.0, -1.0]])
gradient = np.array([[3.5, 5.0]])

best_w = w                                              # bug: a second name, not a saved copy
w -= 0.5 * gradient                                     # in-place update
print("after the in-place step: w", w.tolist(), " 'saved' best_w", best_w.tolist())
print("best_w is w:", best_w is w, " shares memory:", np.shares_memory(best_w, w))

w = np.array([[2.0, -1.0]])
best_w = w.copy()                                       # repair 1: an independent copy
w -= 0.5 * gradient
assert not np.shares_memory(best_w, w)
print("with .copy()           : w", w.tolist(), " best_w", best_w.tolist())

w = np.array([[2.0, -1.0]])
best_w = w
w = w - 0.5 * gradient                                  # repair 2: a new array for the new weights
print("with w = w - ...       : w", w.tolist(), " best_w", best_w.tolist())

float32_w = np.array([[2.0, -1.0]], dtype=np.float32)
print("float32 w - 0.5 * float64 gradient:", (float32_w - 0.5 * gradient).dtype,
      "| in place:", (np.subtract(float32_w, 0.5 * gradient, out=float32_w)).dtype)
```
<!-- out:064-23 -->
```text
after the in-place step: w [[0.25, -3.5]]  'saved' best_w [[0.25, -3.5]]
best_w is w: True  shares memory: True
with .copy()           : w [[0.25, -3.5]]  best_w [[2.0, -1.0]]
with w = w - ...       : w [[0.25, -3.5]]  best_w [[2.0, -1.0]]
float32 w - 0.5 * float64 gradient: float64 | in place: float32
```

Run one lost the checkpoint: `best_w is w: True`. Runs two and three kept `[[2.0, −1.0]]`. The last line: the new-array update of float32 weights by a float64 gradient is float64 (a silent upcast of the model), while the in-place form stays float32.

**Common mistake.** Changing an update from one style to the other "to save memory" or "to be safe" without checking who else holds the array. The original section's last paragraph lists this as a change of the ownership contract. Decide the style once, write it in the function's documentation, and test it with `np.shares_memory` and a saved copy.

**Why a researcher cares.** Early stopping, checkpoint averaging and "restore the best model" all depend on a saved array staying what it was when saved. The batched network lab that follows this lesson tests exactly that: in `prereq/research/neural_networks/arrays/test_network.py` the inputs are made read-only, the step is run, and the test asserts both that the model's arrays equal their saved copies and that `np.shares_memory(updated[key], model[key])` is False. The dtype half of the question continues in chapter 40: its section "Why the optimizer stays wide" in [tutorial/40_numerics_and_mixed_precision.md](../../../tutorial/40_numerics_and_mixed_precision.md) reports a small update repeatedly subtracted from a weight of one, where the float32 weight moves and the bfloat16 weight "remains exactly one".

## Mental model

Draw four layers for a numerical operation: the mathematical index map, each axis's meaning, the numeric representation, and the storage relationships. A formula constrains the first layer; shape validation connects it to the second; dtype and error policies govern the third; views and copies govern the fourth. Then trace one coordinate and one possible write through all four layers.

This picture does not predict kernel performance, certify a whole dataset, or prove a numerical error bound from a successful run. A contiguous array can contain the wrong targets. A correct logical gradient can be scaled by the wrong loss denominator. Independent copies can still hold badly rounded input values.

## Speaking the language

Read `X.shape == (N,D)` as “X has N example rows and D feature columns,” then explain the domain of X[i,j]. Read `a.strides == (24,8)` as “incrementing the first coordinate moves 24 bytes and incrementing the second moves eight bytes.” Read `a[:,1:2]` as “all rows and a one-column slice retaining that axis,” not merely “column one.”

Read `G.T @ X` as “G transpose matrix-multiplied by X,” with “sum over examples to obtain a derivative for each output-unit and input-feature pair” as its semantic reading. Read `np.sum(G,axis=0,keepdims=True)` as “sum over the example axis and retain its length-one position.” Say “finite float64 entries,” “independent from this caller array,” and “accepted against this reference with these tolerances” instead of the ambiguous phrase “the array is safe.”

## Translation practice

Translate “every example uses the same bias for output unit j” into `Y[i,j]=Σ_k X[i,k]W[j,k]+b[0,j]`, then into `X @ W.T + b`. Derive the bias gradient's sum over i before choosing axis zero. Translate “average the per-example half-squared error” into `Σ_i Σ_j R[i,j]²/(2N)` before writing the reduction, so an accidental mean over NH entries is visible.

Repair these claims with both an operation and a contract: “float64 conversion restores accuracy”; “asarray gives me my own data”; “v.T makes a column”; “the shapes broadcast, so targets align”; “all finite means valid”; and “isclose is symmetric.” For each repair, use one concrete counterexample above and state what additional evidence would establish the intended property. Predict an example's output before executing it; afterward, explain what the execution checked and which universal claims still require a proof or a stronger test.

## Exercises

1. A float32 array stores the intended integer 2²⁴+1. Explain the value seen after conversion to float64. Contrast that with constructing a float64 array directly from the Python integer. Why can both arrays be finite yet represent different inputs?
2. An int8 array contains [100,100]. Compare elementwise multiplication by two with a sum using `dtype=np.int64`. Repair the multiplication. Would converting only its output to int64 repair it? Derive the narrow result from the integer range.
3. You need to convert float64 values [2,3.5] to int64 without changing their values. What does the default cast do, and how does `casting="same_value"` change the outcome? Separately, can a successful value-preserving cast certify that the source measurements were accurate?
4. Start with a=[[1,2],[3,4]] as float64. Let view=a[:,0:1], picked=a[:,[0]], and saved=a.copy(). Set view[1,0]=9, then directly assign a[:,[0]]=0. Give a, view, picked, and saved at the end. Explain why the second write differs from modifying picked.
5. A C-contiguous float64 array has shape (3,4). Derive its byte strides and the strides of its transpose and a[:,::-1]. For the reversed view, locate its first entry in the original row and compute the original index read at reversed index (2,1). Does setting that view read-only prevent writes through a?
6. An array has rows [0,1,2] and [3,4,5]. Explain why reshaping its transpose to shape (6,) in C order requires copying, while reshaping the original to (3,2) can share storage. Give both resulting value sequences. Does a result independent from the original have to own its immediate buffer?
7. Predictions have shape (2,1) and values [2,5]; targets have shape (2,) and values [1,4]. Compute the wrong broadcast residual and its entrywise mean square. Compute the intended residual and mean square. Why would an N=1 example fail to expose the pairwise-value error while still violating a strict target contract?
8. For X=[[1,2,3],[5,6,7]], compute feature means with shape (1,3) and row means with shape (2,1). Give both centered arrays. Explain exactly which index is summed and the denominator used in each case.
9. Reduce a float64 array of shape (2,0,3) with sum separately over axis one and over axis zero. Give output shapes and values. Which corresponding mean is rejected by the positive-reduced-count policy? Why does an all-finite check answer neither question?
10. For A=[[1,2],[3,4]] and B=[[2,0],[1,2]], compute A*B and A@B. Derive entry (1,0) of each from indices. Then explain why v@v.T for v=[1,2] of shape (2,) is scalar rather than a 2-by-2 matrix.
11. With absolute tolerance zero and relative tolerance 0.1, compare a=18,b=20 under the reference-scaled and symmetric rules. Reverse a,b and repeat. Then compare a=10⁻¹²,b=0 under the reference-scaled rule with zero absolute tolerance and any finite relative tolerance. What quantity needs an explicit allowance near zero?
12. Use X=[[1],[2]], W=[[2],[-1]], b=[[0,1]], and zero targets of shape (2,2). For the per-example half-squared objective, calculate Y, loss, G, all three gradients, and their shapes. How do all derivatives change if the objective instead averages the two output entries per example?
13. For a function promising unchanged caller parameters and a fresh update, design checks using a saved numerical copy and an overlap test. Include a writable view passed as a parameter, a read-only input, and a rejected wrong-shaped target. Explain why dtype validation alone proves none of the mutation guarantees.
14. A gradient audit obtains the expected shape and finite float64 entries, then passes `np.isclose` using its defaults. Identify the unproven claims. Specify a stronger small audit using a hand derivation, explicit tolerance semantics, full coordinate comparison, and one deliberately wrong gradient. Which observations would falsify the implementation?

## Worked solutions

1. Float32 stores 16777216 because the intended integer lies midway between adjacent representable values near 2²⁴ and nearest-even rounding selects 2²⁴. Widening preserves 16777216. Constructing float64 directly from the Python integer stores 16777217 exactly, since that integer is within binary64's consecutive-integer range. Finiteness excludes exceptional values but does not compare a stored value with its intended input.
2. Each narrow product is 200, which wraps to 200−256=−56 in signed int8, giving [−56,−56]. The explicit int64 sum is 200. Cast the inputs to int64 before multiplying to obtain [200,200]. Casting the already wrapped output produces [−56,−56] as int64; the lost information is not restored. The sum and elementwise product also have different shapes and meanings, so neither is a substitute for the other.
3. The default cast gives [2,3], discarding the fractional half. The same-value cast raises ValueError because 3.5 cannot be represented as an integer without change. A cast of [2,3] would succeed. Success compares representations of stored inputs; it establishes nothing about calibration, measurement error, or earlier rounding that produced those inputs.
4. After the first write a is [[1,2],[9,4]]. After the second it is [[0,2],[0,4]], and view is [[0],[0]]. Picked retains [[1],[3]], and saved retains [[1,2],[3,4]]. Picked was created by a copying read. The assignment into a explicitly targets a's selected locations; it does not mutate picked's independent storage.
5. Original strides are (32,8), transpose strides (8,32), and reversed-column strides (32,−8). The reversed view starts at original (0,3). Its index (2,1) selects original (2,2), with byte displacement 2·32−8=56 from that shifted start. Setting the view read-only blocks writes through it; a can still change the shared entries, and the view will observe those changes.
6. The transposed traversal is [0,3,1,4,2,5]. Its original offsets have nonconstant successive differences, which no single one-dimensional stride can express. The original traversal is [0,1,2,3,4,5], so its reshape has rows [[0,1],[2,3],[4,5]] and can share. A result can be a view of newly allocated copied storage and thus independent of the original without owning its immediate buffer. Pairwise overlap is the relevant question.
7. The wrong residual is [[1,−2],[4,1]]; its squared sum is 1+4+16+1=22 and entrywise mean is 22/4=5.5. The intended residual is [[1],[1]], with mean square one. For N=1 there is only one pairwise comparison, so both arithmetic constructions can agree numerically. The target still has the wrong number of axes and must be rejected under the declared `(N,1)` contract.
8. Feature means are [[3,4,5]], obtained by summing example index i and dividing by two. Feature-centered X is [[−2,−2,−2],[2,2,2]]. Row means are [[2],[6]], obtained by summing feature index j and dividing by three. Row-centered X is [[−1,0,1],[−1,0,1]]. Retained singleton axes make the subsequent reuse align with the corresponding surviving coordinates.
9. Axis-one sum has shape (2,3), with six zeros from empty fibers. Axis-zero sum has shape (0,3), with no entries. The first mean has reduced count zero and is rejected. The second has reduced count two and yields an empty result under the lesson's mathematical policy. All-finite is vacuously true on the input and on an empty result; it cannot establish a positive denominator or a required nonempty batch.
10. The entrywise result is [[2,0],[3,8]], while the matrix product is [[4,4],[10,8]]. At (1,0), the first is 3·1=3; the second is 3·2+4·1=10, summing a contraction coordinate. For the one-axis v, transpose preserves shape (2,), and @ computes 1²+2²=5. A column times a row gives [[1,2],[2,4]] instead. Shape supplies the operation's coordinate structure.
11. The discrepancy is two. Reference b=20 supplies allowance two, so the original comparison passes; reversing supplies allowance 1.8, so it fails. The symmetric allowance is 0.1·max(18,20)=2 in both orders, so both pass. For reference zero the relative contribution is zero regardless of finite rtol, so 10⁻¹² fails with atol zero. A permitted absolute error must be stated explicitly; a relative scale cannot supply it from a zero reference.
12. Y=[[2,0],[4,−1]], so the squared sum is 4+0+16+1=21 and L=21/4=5.25. G=Y/2=[[1,0],[2,−1/2]], shape (2,2). `G @ W` gives gradient_X=[[2],[9/2]], shape (2,1). `G.T @ X` gives gradient_W=[[5],[−1]], shape (2,1). Summing examples gives gradient_b=[[3,−1/2]], shape (1,2). Averaging output entries adds a factor 1/H=1/2 to the loss and every derivative. No second division by N belongs to either already-normalized G.
13. Copy each caller array's values before the call; afterward compare its exact shape, dtype, and values with the saved version. Pass a slice of a larger backing array and check the whole backing array too, since a write through the slice can affect caller storage. Check that each promised fresh returned update does not overlap the corresponding caller arrays; test all caller parameters if cross-parameter aliasing is possible. A read-only valid input should still work for a read-only algorithm. A rejected target should leave every caller value unchanged. These checks exercise specified cases; dtype validation says only how entries are represented.
14. The audit has not established the intended loss, averaging convention, target alignment, correctness at every parameter coordinate, reference independence, or justification for its error allowance. First derive a nonsquare affine example such as the worked calculation or exercise 12, checking every gradient coordinate and its shape. Use exact comparison where the intermediate arithmetic is provably exact; otherwise declare absolute and relative tolerances and whether scaling is reference-based or symmetric. Reject nonfinite inputs, references, and comparison arithmetic. Compare all coordinates, then deliberately divide the correct gradient by N again for N>1 and require the audit to reject it. A disagreement with the hand derivative, a shape mismatch, a nonfinite result, a changed caller, or acceptance of that wrong control falsifies the corresponding implementation or audit claim. Passing this finite audit still does not prove universal correctness.

## Checkpoint

Explain the affine example from its real-coordinate derivative to its actual byte layout without treating any one layer as proof of the others. Predict and then execute a basic-slice write, an advanced-index read, a reshape requiring a copy, a wrong-rank target, and a low-precision reduction. For each, identify the mathematical object, Python object, stored representation, and observed evidence separately.

Before continuing to the batched network, derive exercise 12 unaided, name every axis in its gradients, and locate the objective denominator exactly once. State why its bias reduction sums examples, why its elementwise activation derivative would use `*`, and why its affine contraction uses `@`. Specify the accepted dtypes, finite-value checks, target shape, and mutation policy before calling the code verified. NumPy execution demonstrates these checked cases; it does not establish GPU behavior, a measured speedup, generalization, or completion of the wider research curriculum.

Complete the [scientific-Python assessment](../../assessments/07_scientific_python.md) to connect the array, numerical and Python contracts across this stage.

[Previous lesson](063_floating_point_rounding_and_error.md) · [Batched network lab](../../research/neural_networks/arrays/README.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

1. What is the dtype of every array that enters this function, and did I check it or assume it?
2. For each integer array: what is the largest and the smallest result my next operation can produce, and does it fit `np.iinfo(dtype)`?
3. For each operation between two arrays or an array and a number: what common dtype does `np.result_type` give, what output dtype do the operation's own rules require, and is that the dtype I want downstream?
4. Does this statement build a new array or write into an existing one? Who else holds the existing one?
5. Does this indexed read return a scalar (a full integer index), a view (basic indexing with an array result), or a copy (advanced indexing)?
6. Do the two operands of this subtraction have the *same* shape, or did broadcasting make them compatible?
7. Which axis is summed, what is the denominator, and what dtype holds the running total?
8. Are the inputs and every intermediate result finite, and where is that checked?
9. Which argument of my closeness test is the reference, and is the absolute tolerance smaller than the numbers being compared?
10. What deliberately wrong input must each of my assertions reject, and have I run it?

### Where this lives in real systems

- The batched network lab that this lesson prepares for: [prereq/research/neural_networks/arrays/README.md](../../research/neural_networks/arrays/README.md). Its `network.py` begins its array validator `_array` (line 27) with `if type(value) is not np.ndarray or value.dtype != np.dtype("float64")`, then checks rank, non-emptiness, shape and `np.isfinite(value).all()`: the dtype, shape and finite contracts of this lesson in one function. Its `test_network.py` (lines 105 to 116) sets every input read-only, runs the step, and asserts unchanged inputs and `assertFalse(np.shares_memory(updated[key], model[key]))`: the ownership contract.
- Chapter 40, [tutorial/40_numerics_and_mixed_precision.md](../../../tutorial/40_numerics_and_mixed_precision.md): section "A million terms: storage, accumulator and output" is this lesson's accumulator-dtype question on a GPU ("Use wide accumulation and request a sufficiently wide output when you need to retain the reduced result"); section "Why the optimizer stays wide" is the dtype of an in-place weight update; section 40.9, "Troubleshooting: stop at the first nonfinite value", is the finite check placed at the first failing boundary.
- `code/numerics/nan_hunter.py`, function `check_finite` (line 7): raises `FloatingPointError` naming the tensor, its shape and its dtype when `torch.isfinite(value).all()` is False. It is the PyTorch form of this lesson's `require_finite`.
- Lesson [063](063_floating_point_rounding_and_error.md) for why float32 loses the `+1` at `2²⁴` and how a running total absorbs small terms; lesson [061](061_array_storage_shapes_strides_and_indexing.md) for the address formula that strides implement; lesson [062](062_broadcasting_reductions_and_matrix_derivatives.md) for the derivation of the gradients checked here.

### A small investigation

**Question.** If uint8 pixels are centred by subtracting 128 without changing the dtype, how many pixels are wrong, and what does the "centred" data look like on average?

**Setup.** 100,000 pixels drawn with a seeded generator, each whole number from 0 to 255 equally likely. Compute `pixels - 128` in uint8 (the bug) and in int16 (the true result), and compare.

**Prediction, written before running.** A result wraps exactly when the true difference is negative, that is, when the pixel is below 128. Of the 256 equally likely values, 128 are below 128, so I predict (a) the fraction wrapped is one half, within 0.01 for a sample of this size; (b) the set of wrapped positions is exactly the set where the pixel is below 128, with no exception; (c) every wrapped value is too large by exactly 256. From (a) and (c) the mean of the uint8 result should be the true mean plus about `256 × 0.5 = 128`. The true mean is about `127.5 − 128 = −0.5`, so (d) the uint8 "centred" mean should be between 126.5 and 128.5: not centred at all, and close to the mean of the *uncentred* pixels.

**Criterion, decided before running.** The prediction is confirmed if all four parts hold. Any one failure refutes it.

<!-- run:064-24 -->
```python
import numpy as np

rng = np.random.default_rng(0)                          # a seeded generator: the same pixels every run
pixels = rng.integers(0, 256, size=100_000, dtype=np.uint8)     # whole numbers 0..255, each equally likely

wrong = pixels - 128                                    # stays uint8
right = pixels.astype(np.int16) - 128

wrapped = wrong.astype(np.int16) != right               # True where the stored result is not the true result
print("fraction wrapped          :", float(wrapped.mean()))
print("fraction of pixels < 128  :", float((pixels < 128).mean()))
print("mean of the true result   :", float(right.mean()))
print("mean of the uint8 result  :", float(wrong.mean()))
print("mean of the pixels        :", float(pixels.mean()))
print("wrapped exactly where pixel < 128:", bool(np.array_equal(wrapped, pixels < 128)))
print("every wrapped value is 256 too large:", bool(((wrong.astype(np.int16) - right)[wrapped] == 256).all()))
```
<!-- out:064-24 -->
```text
fraction wrapped          : 0.50025
fraction of pixels < 128  : 0.50025
mean of the true result   : -0.75184
mean of the uint8 result  : 127.31216
mean of the pixels        : 127.24816
wrapped exactly where pixel < 128: True
every wrapped value is 256 too large: True
```

**Result.** All four parts hold. (a) The wrapped fraction is `0.50025`. (b) The wrapped positions are exactly those with a pixel below 128. (c) Every wrapped value is 256 too large. (d) The uint8 result has mean `127.31216`; the true result has mean `−0.75184`; their difference is `128.064 = 256 × 0.50025`. The buggy "centred" data has almost the same mean as the original pixels (`127.24816`), so a summary statistic printed afterwards looks like centring was never applied, and a histogram would show the dark half and the bright half swapped.

**What would have changed my mind.** A wrapped fraction far from one half would mean the pixels were not uniform or that the dtype was not uint8 (if NumPy had promoted `pixels - 128` to a signed type, the fraction would have been zero). A wrapped value off by something other than 256 would mean the storage is not eight bits. What this does not show: real images are not uniform; a dark image would have far more than half its pixels wrapped.

### Say it in one minute

"A NumPy array is a block of bytes plus a shape, a dtype and strides. The dtype fixes how many bytes each entry has and what they mean, and it never grows. Integer arithmetic past the range wraps around with no error, so I bound the result first or compute in a wider dtype. A cast is arithmetic: the default one drops fractions and high bits silently, and `casting='same_value'` refuses to. NumPy finds a common dtype from the operands; the operation's rules also determine its output dtype. Python numbers can adapt to an array, while NumPy scalars carry an explicit dtype, which is how float32 data can silently become float64. `a = a + 1` builds a new array; `a += 1` writes into the old one, keeps its dtype, and is seen by every view and alias. Slices are views; index lists and masks are copies; `np.shares_memory` tells me which I have. Before subtracting I require equal shapes, because broadcasting will happily compare every prediction with every target. A reduction needs its axis, its denominator and its accumulator dtype stated. And a check is only worth having if I have seen it reject a wrong input: finite checks where numbers are produced, and tolerances whose absolute part is smaller than the numbers compared."

## More practice, fully worked

Try each problem on paper before reading its solution. Each solution ends with a check.

### Problem 1 (routine, by hand)

Compute what is stored for each: (a) int8 `100 + 100`; (b) uint8 `5 − 10`; (c) int16 `300 × 300`; (d) int8 `−(−128)`; (e) int8 `abs(−128)`.

**Solution.** The rule for `n` bits: take the true result modulo `2ⁿ`; for a signed type subtract `2ⁿ` if the remainder is at least `2ⁿ⁻¹`.

1. (a) True result `200`. `200 mod 256 = 200`. `200 ≥ 128`, so `200 − 256 = −56`.
2. (b) True result `−5`. `−5 + 256 = 251`. Unsigned, so `251`.
3. (c) True result `90,000`. `2¹⁶ = 65,536`. `90,000 − 65,536 = 24,464`. `24,464 < 32,768`, so `24,464`.
4. (d) True result `128`. `128 ≥ 128`, so `128 − 256 = −128`. Negating the smallest int8 gives itself.
5. (e) The same true result `128`, so `−128`: an absolute value that is negative.

**Check.** The function `wrap` is the rule with the bit count as a parameter; `modulus // 2` is whole-number division.

<!-- run:064-25 -->
```python
import numpy as np

def wrap(n, bits, signed):
    """What a fixed-width integer keeps of the whole number n."""
    modulus = 2**bits
    r = n % modulus
    if signed and r >= modulus // 2:
        r -= modulus
    return r

print("int8   100 + 100 :", wrap(200, 8, True), " NumPy:", (np.array([100], dtype=np.int8) + np.int8(100)).tolist())
print("uint8  5 - 10    :", wrap(-5, 8, False), " NumPy:", (np.array([5], dtype=np.uint8) - np.uint8(10)).tolist())
print("int16  300 * 300 :", wrap(90000, 16, True), " NumPy:", (np.array([300], dtype=np.int16) * np.int16(300)).tolist())
print("int8   -(-128)   :", wrap(128, 8, True), " NumPy:", (-np.array([-128], dtype=np.int8)).tolist())
print("int8   abs(-128) :", wrap(128, 8, True), " NumPy:", np.abs(np.array([-128], dtype=np.int8)).tolist())
```
<!-- out:064-25 -->
```text
int8   100 + 100 : -56  NumPy: [-56]
uint8  5 - 10    : 251  NumPy: [251]
int16  300 * 300 : 24464  NumPy: [24464]
int8   -(-128)   : -128  NumPy: [-128]
int8   abs(-128) : -128  NumPy: [-128]
```

Rule and NumPy agree on all five. Case (e) matters in practice: `np.abs` of an integer array is not guaranteed to be non-negative.

### Problem 2 (by hand, predict the dtype)

`x` is a float32 array of shape `(3,)`, `n` is an int64 array of shape `(3,)`, `p` is a uint8 array of shape `(3,)`. Predict the dtype of: (a) `x * 0.1`; (b) `x * np.float64(0.1)`; (c) `x + n`; (d) `p + 1`; (e) `p + n`; (f) `p / 2`; (g) `x.mean()`; (h) `n.mean()`; (i) `p.sum()`.

**Solution.**

1. (a) Array with a Python float: the float adapts. float32.
2. (b) float32 with a NumPy float64 scalar: float64.
3. (c) float32 with int64: float64 by the promotion rules. Neither float32 nor float64 can hold every int64 exactly.
4. (d) uint8 with a Python int that fits: uint8 (and the addition can wrap at 255).
5. (e) uint8 with int64: int64 holds every uint8, so int64.
6. (f) True division always gives a float; uint8 with a Python int: float64.
7. (g) Mean of floats keeps the input dtype: float32.
8. (h) Mean of integers: float64.
9. (i) Sum of an unsigned integer narrower than the platform integer: by the manual's rule, "an unsigned integer of the same precision as the platform integer", here uint64.

**Check.** Run these lines in the notebook's "Try it 2", which prints each dtype; the notebook's answer cell asserts all nine.

### Problem 3 (find and repair the error)

This function should write the mean of each row of `values` into the caller's array `out` and return it. It has three defects. Find them, then repair the function and add assertions that would have caught each.

```text
def running_mean_buggy(values, out):
    out = values.sum(axis=1) / values.shape[1]
    return out
```

**Solution.**

1. *Defect one: it does not write into `out`.* `out = ...` moves the local label `out` to a new array. The caller's array is never touched; the caller still sees its old contents. Repair: write into the existing array with `np.divide(..., out=out)` or `out[...] = ...`.
2. *Defect two: nothing checks that `out` can hold a mean.* If `out` is an integer array, `out[...] = means` would drop the fractions silently, and `np.divide(..., out=out)` would raise. Repair: assert a floating dtype. `np.issubdtype(out.dtype, np.floating)` is True for float16, float32 and float64.
3. *Defect three: nothing checks the shape or the overlap.* An `out` of the wrong length would broadcast or fail far from the cause; an `out` that shares memory with `values` would overwrite the caller’s input. Here the sum finishes reading into a temporary array before division writes to `out`, so the means can be correct even though the input is changed. Repair: assert `out.shape == (values.shape[0],)` and `not np.shares_memory(values, out)`.

Also state the accumulator: `values.sum(axis=1, dtype=np.float64)`.

**Check.**

<!-- run:064-26 -->
```python
import numpy as np

def running_mean_buggy(values, out):
    """Mean of each row, written into out. Three defects."""
    out = values.sum(axis=1) / values.shape[1]
    return out

def running_mean(values, out):
    assert values.ndim == 2 and values.shape[1] > 0, "need a matrix with at least one column"
    assert out.shape == (values.shape[0],), f"out has shape {out.shape}"
    assert np.issubdtype(out.dtype, np.floating), f"out has dtype {out.dtype}, which cannot hold a mean"
    assert not np.shares_memory(values, out), "out overlaps the input"
    np.divide(values.sum(axis=1, dtype=np.float64), values.shape[1], out=out)
    return out

values = np.array([[1, 2], [3, 6]], dtype=np.int64)
out = np.zeros(2, dtype=np.float64)
returned = running_mean_buggy(values, out)
print("buggy   : returned", returned.tolist(), " caller's out", out.tolist(), " returned is out:", returned is out)
returned = running_mean(values, out)
print("repaired: returned", returned.tolist(), " caller's out", out.tolist(), " returned is out:", returned is out)
for bad_out in (np.zeros(2, dtype=np.int64), np.zeros(3)):
    try:
        running_mean(values, bad_out)
    except AssertionError as error:
        print("rejected:", error)
```
<!-- out:064-26 -->
```text
buggy   : returned [1.5, 4.5]  caller's out [0.0, 0.0]  returned is out: False
repaired: returned [1.5, 4.5]  caller's out [1.5, 4.5]  returned is out: True
rejected: out has dtype int64, which cannot hold a mean
rejected: out has shape (3,)
```

The buggy version returned the right numbers in a new array and left the caller's `out` at zeros (`returned is out: False`). The repaired version filled `out` and returned it, and it rejected an integer `out` and a wrong-length `out` with messages that name the cause.

### Problem 4 (explain aloud)

Without code, explain to a colleague why `image - 128` on a uint8 image is wrong, why `(image - 128).astype(np.int16)` does not repair it, and what does.

**A model answer, to read aloud.** "The image is uint8, so each pixel is one byte and can hold zero to two hundred fifty-five. When I subtract the Python number one twenty-eight, NumPy keeps the array's dtype, so the result is uint8 too. A pixel of one hundred should give minus twenty-eight, but there is no byte pattern for a negative number in uint8, so the stored result is minus twenty-eight plus two fifty-six, which is two twenty-eight. Nothing is reported. Converting afterwards to int16 only copies two twenty-eight into a wider box; the information that it should have been negative was lost at the subtraction. The repair is to widen first: convert the image to int16, or to float32 if the next step wants floats, and then subtract. To be sure, I compare a few pixels with the same arithmetic done on Python integers, or I check beforehand that the smallest and largest possible results fit the dtype."

### Problem 5 (coding)

Write `checked_cast(values, dtype)` that converts an array to `dtype` and raises `ValueError`, naming the positions, if any value would change. Do not use `casting="same_value"` (so that the function also runs on NumPy versions before 2.4). For this exercise, accept finite signed-integer, unsigned-integer and real-floating arrays and target dtypes; reject other kinds and nonfinite inputs explicitly. Compare verdicts within this domain with `casting="same_value"`.

**Solution.** A round trip alone is insufficient: `int8(-1) → uint8(255) → int8(-1)` returns to the input while the first cast changed the number by 256. Compare the source and converted values as exact fractions instead. An integer is a fraction with denominator one; a finite float’s `as_integer_ratio()` supplies its exact numerator and denominator. `Fraction` compares those exact values without another NumPy promotion that could round them. This is a small reference check, not a fast conversion routine for a whole dataset.

<!-- run:064-27 -->
```python
from fractions import Fraction
import numpy as np

def exact_value(value, kind):
    if kind in "iu":                                    # signed or unsigned integer
        return Fraction(int(value))                     # exact Python integer
    numerator, denominator = value.as_integer_ratio()   # exact stored finite float
    return Fraction(numerator, denominator)

def checked_cast(values, dtype):
    """Preserve finite real values; report changed flat positions. Uses no same_value option."""
    values = np.asarray(values)
    target = np.dtype(dtype)
    if values.dtype.kind not in "iuf" or target.kind not in "iuf":
        raise ValueError("need integer or real-floating source and target dtypes")
    if not np.isfinite(values).all():
        raise ValueError("source values must be finite")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        converted = values.astype(target)               # inspect the result, even if it overflows
    changed = []
    for position, (old, new) in enumerate(zip(values.flat, converted.flat)):
        if not np.isfinite(new) or exact_value(old, values.dtype.kind) != exact_value(new, target.kind):
            changed.append(position)
    if changed:
        raise ValueError(f"cast to {target} changes the values at positions {changed}")
    return converted

print(checked_cast(np.array([1.0, 2.0, 127.0]), np.int8).tolist())
for values, dtype in [(np.array([1.0, 2.5]), np.int64), (np.array([100, 300]), np.int8),
                      (np.array([0.5, 0.1]), np.float32), (np.array([2**53 + 1]), np.float64),
                      (np.array([-1], dtype=np.int8), np.uint8),
                      (np.array([200], dtype=np.uint8), np.int8),
                      (np.array([-1], dtype=np.int8), np.uint16)]:
    try:
        checked_cast(values, dtype)
    except ValueError as error:
        print(values.tolist(), "->", error)
    try:
        values.astype(dtype, casting="same_value")
        print("   casting='same_value' accepts it")
    except ValueError:
        print("   casting='same_value' rejects it too")
```
<!-- out:064-27 -->
```text
[1, 2, 127]
[1.0, 2.5] -> cast to int64 changes the values at positions [1]
   casting='same_value' rejects it too
[100, 300] -> cast to int8 changes the values at positions [1]
   casting='same_value' rejects it too
[0.5, 0.1] -> cast to float32 changes the values at positions [1]
   casting='same_value' rejects it too
[9007199254740993] -> cast to float64 changes the values at positions [0]
   casting='same_value' rejects it too
[-1] -> cast to uint8 changes the values at positions [0]
   casting='same_value' rejects it too
[200] -> cast to int8 changes the values at positions [0]
   casting='same_value' rejects it too
[-1] -> cast to uint16 changes the values at positions [0]
   casting='same_value' rejects it too
```

How to read the code: `dtype.kind` distinguishes signed integers (`i`), unsigned integers (`u`) and real floats (`f`). The first two checks state the domain. The cast runs under a temporary error policy because the next loop checks every result. `.flat` visits entries in row order, so `position` is a flattened index. The loop rejects nonfinite results before asking for their exact fraction, then compares the old and new fractions. The seven rejected cases cover a dropped fraction, an integer wrap, float rounding, an integer too precise for float64, and three reversible sign wraps. `casting="same_value"` agrees on these cases. This helper treats both signs of zero as the same numerical value and deliberately rejects NaN and infinity; it does not claim to reproduce every dtype or nonfinite-value policy of `same_value`.

### Problem 6 (connects to machine learning)

A batch of eight grey images arrives as uint8 with shape `(8, 4, 4)`. Normalise it for a model that expects float32: subtract the batch mean and divide by 255. A first attempt is `(batch - batch.mean()) / 255`. (a) What is the dtype of the first attempt's result, and why? (b) Write a version that returns float32, and state the assertions it should carry. (c) Class labels arrive as uint8 `[3, 1, 3, 0]`. What does `labels - 1` give?

**Solution.**

1. (a) `batch.mean()` of an integer array is a NumPy float64 scalar. uint8 with float64 gives float64. Dividing by the Python int 255 keeps float64. The result uses eight bytes per pixel where the input used one: `8 × 4 × 4 = 128` pixels become `1024` bytes.
2. (b) Convert the pixels to float32 first; every whole number from 0 to 255 is exact in float32 (it has 24 significant bits and 255 needs eight). Compute the mean with a float64 accumulator and convert that one number to float32. Divide by `np.float32(255)`. Assert: the input dtype is uint8; the output dtype is float32; the output is finite; the output does not share memory with the input.
3. (c) `3 − 1 = 2`, `1 − 1 = 0`, `3 − 1 = 2`, `0 − 1 = −1`, which wraps in uint8 to `−1 + 256 = 255`. A label of 255 used as an index would select the wrong class or raise an index error far from the cause.

**Check.** A **one-hot** row represents a class label by placing one 1 at that class's column and zeros elsewhere. With four classes numbered 0 through 3, label 3 becomes `[0, 0, 0, 1]` and label 1 becomes `[0, 1, 0, 0]`. `one_hot` starts with rows of zeros, one row per label. `one_hot[np.arange(4), labels] = 1.0` sets, in row `i`, the column `labels[i]`; this is an indexed assignment, which writes into `one_hot`.

<!-- run:064-28 -->
```python
import numpy as np

rng = np.random.default_rng(1)
images = rng.integers(0, 256, size=(8, 4, 4), dtype=np.uint8)    # 8 tiny grey images, 4 by 4 pixels
saved = images.copy()                                  # retain every input entry before either call

def normalise_buggy(batch):
    mean = batch.mean()                                 # float64 scalar
    return (batch - mean) / 255                         # float64 result: eight times the memory of uint8

def normalise(batch):
    assert batch.dtype == np.uint8, f"expected uint8 pixels, got {batch.dtype}"
    as_float = batch.astype(np.float32)                 # every uint8 value is exact in float32
    result = (as_float - as_float.mean(dtype=np.float64).astype(np.float32)) / np.float32(255)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert not np.shares_memory(result, batch)
    return result

a, b = normalise_buggy(images), normalise(images)
print("buggy   :", a.dtype, a.nbytes, "bytes")
print("repaired:", b.dtype, b.nbytes, "bytes")
print("largest difference:", float(np.abs(a - b).max()))
print("input unchanged   :", np.array_equal(images, saved))
assert np.array_equal(images, saved), "normalisation changed the input"

labels = np.array([3, 1, 3, 0], dtype=np.uint8)
one_hot = np.zeros((4, 4), dtype=np.float32)
one_hot[np.arange(4), labels] = 1.0                     # row i, column labels[i]
print("one-hot rows:", one_hot.tolist())
print("uint8 label arithmetic: labels - 1 =", (labels - 1).tolist())
```
<!-- out:064-28 -->
```text
buggy   : float64 1024 bytes
repaired: float32 512 bytes
largest difference: 1.4608981580011005e-08
input unchanged   : True
one-hot rows: [[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]
uint8 label arithmetic: labels - 1 = [2, 0, 2, 255]
```

The buggy version is float64 and 1024 bytes; the repaired one is float32 and 512 bytes; their largest difference is about `1.5 × 10⁻⁸`, the size of float32 rounding for numbers below 1. The comparison with the saved copy is True: all 128 input entries are unchanged after these calls. The one-hot rows have their single 1.0 in columns 3, 1, 3, 0. And `labels - 1` printed `[2, 0, 2, 255]`.

### Problem 7 (hard: a chain of views)

`a = np.arange(12, dtype=np.int32).reshape(3, 4)` holds `0` to `11` in rows of four; each entry takes four bytes. Let `v = a[::2, ::-1].T`. Without running anything, find (a) the shape and strides of `a`, of `a[::2]`, of `a[::2, ::-1]` and of `v`, and the byte at which each starts; (b) which entry of the buffer `v[3, 1]` reads; (c) whether `v.reshape(-1)` can be a view.

**Solution.**

1. `a`: shape `(3, 4)`. A step along a row is one entry, 4 bytes. A step down a column is four entries, 16 bytes. Strides `(16, 4)`, start 0.
2. `a[::2]`: every second row, rows 0 and 2. Shape `(2, 4)`. The row step doubles: strides `(32, 4)`. Start 0.
3. `a[::2, ::-1]`: columns reversed. Shape `(2, 4)`. Column stride negated: `(32, −4)`. The first entry is now `a[0, 3]`, at byte `3 × 4 = 12`.
4. `v = (...).T`: axes swapped. Shape `(4, 2)`, strides `(−4, 32)`, start 12.
5. (b) `v[3, 1]`: byte `12 + 3 × (−4) + 1 × 32 = 12 − 12 + 32 = 32`. Entry number `32 / 4 = 8`. The buffer holds `0` to `11` in order, so the value is `8`. Cross-check with indices: `v[3, 1]` is `a[::2, ::-1][1, 3]`, which is row 2 of `a`, reversed column 3, that is `a[2, 0] = 8`.
6. (c) Traversing `v` row by row visits bytes `12, 44, 8, 40, 4, 36, 0, 32`. The jumps are `+32, −36, +32, −36, ...`: not constant. A one-axis array has one stride, so `v.reshape(-1)` must copy.

**Check.**

<!-- run:064-29 -->
```python
import numpy as np

a = np.arange(12, dtype=np.int32).reshape(3, 4)         # itemsize 4; C order
steps = [("a", a), ("a[::2]", a[::2]), ("a[::2, ::-1]", a[::2, ::-1]), ("a[::2, ::-1].T", a[::2, ::-1].T)]
for name, view in steps:
    start = view.__array_interface__["data"][0] - a.__array_interface__["data"][0]
    print(f"{name:15s} shape {str(view.shape):7s} strides {str(view.strides):9s} start byte {start:2d} "
          f"shares {np.shares_memory(view, a)}  values {view.tolist()}")

v = a[::2, ::-1].T
i, j = 3, 1
offset = 12 + i * v.strides[0] + j * v.strides[1]
print("v[3,1]: byte", offset, "= entry number", offset // 4, "of the buffer =", a.ravel()[offset // 4], " v[3,1] =", v[3, 1])
flat = v.reshape(-1)
print("v.reshape(-1) shares memory with a:", np.shares_memory(flat, a), " values", flat.tolist())
```
<!-- out:064-29 -->
```text
a               shape (3, 4)  strides (16, 4)   start byte  0 shares True  values [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
a[::2]          shape (2, 4)  strides (32, 4)   start byte  0 shares True  values [[0, 1, 2, 3], [8, 9, 10, 11]]
a[::2, ::-1]    shape (2, 4)  strides (32, -4)  start byte 12 shares True  values [[3, 2, 1, 0], [11, 10, 9, 8]]
a[::2, ::-1].T  shape (4, 2)  strides (-4, 32)  start byte 12 shares True  values [[3, 11], [2, 10], [1, 9], [0, 8]]
v[3,1]: byte 32 = entry number 8 of the buffer = 8  v[3,1] = 8
v.reshape(-1) shares memory with a: False  values [3, 11, 2, 10, 1, 9, 0, 8]
```

Every shape, stride and start byte matches. `v[3, 1]` is at byte 32 and equals 8. The reshape does not share memory with `a`, and its values `[3, 11, 2, 10, 1, 9, 0, 8]` are the entries at bytes `12, 44, 8, 40, 4, 36, 0, 32` divided by four.

## Notebook

The companion notebook is [pq064_numpy_dtypes_ownership_and_numerical_contracts.ipynb](../../../notebooks/prereq_steps/pq064_numpy_dtypes_ownership_and_numerical_contracts.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the values and dtype of the first array, the numbers cast to int8, the starting value and factor on the int8 circle, the pairs of dtypes in the promotion table, the pixels of the tiny image, the array used for the in-place experiments, the index that makes a view or a copy, the view whose strides are traced, the targets of the broadcast loss, and the tolerances of the closeness test. The notebook draws this lesson's figures live from your settings and ends with five "Try it" exercises with worked answers that run. It uses the standard library, NumPy and Matplotlib only; the paired source is `notebooks/prereq_steps/pq064_numpy_dtypes_ownership_and_numerical_contracts.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The NumPy pages are those of the "NumPy v2.5 Manual" (the title each page carried on that date at `numpy.org/doc/stable`). The IEEE 754 standard itself is sold by the IEEE and was not opened; nothing in this lesson's added text depends on a statement taken from it.

**Primary sources**

1. NumPy Developers, "Data types", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.types.html>, accessed 2026-12-08. Source for the fixed size of NumPy integers and the section "Overflow errors" ("The behaviour of NumPy and Python integer types differs significantly for integer overflows ..."), for "NumPy follows C casting rules, so that value would overflow and become 44 `(300 - 256)`", and for the table rows describing float16, float32 and float64.
2. NumPy Developers, "Data type promotion in NumPy", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/arrays.promotion.html>, accessed 2026-12-08. Source for the definition of promotion, the treatment of Python scalars ("NumPy considers the "kind" of Python scalars, but ignores their precision"), signed with unsigned integers, integers with floats, `np.int8(1) + 1000` raising `OverflowError`, the exceptions for `np.sum` and for division, and the note that NEP 50 changed the rules for NumPy 2.0.
3. NumPy Developers, "numpy.ndarray.astype", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html>, accessed 2026-12-08. Source for the meanings of the `casting` options, the default `'unsafe'`, and "New in version 2.4: Support for `'same_value'` was added."
4. NumPy Developers, "numpy.can_cast", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.can_cast.html>, accessed 2026-12-08. Source for the definitions of `'safe'` and `'same_kind'`.
5. NumPy Developers, "numpy.result_type", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.result_type.html>, accessed 2026-12-08. "Returns the type that results from applying the NumPy type promotion rules to the arguments."
6. NumPy Developers, "numpy.iinfo", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.iinfo.html>, accessed 2026-12-08. "Machine limits for integer types", with attributes `bits`, `min`, `max`.
7. NumPy Developers, "Copies and views", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.copies.html>, accessed 2026-12-08. Source for the definitions of view and copy, "basic indexing always creates views" (for array results; source 8 gives the scalar exception), "Advanced indexing, on the other hand, always creates copies", and the `base` attribute.
8. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.indexing.html>, accessed 2026-12-08. Source for what triggers advanced indexing, "Advanced indexing always returns a *copy* of the data", and the repeated-index example ("it will only be incremented by 1").
9. NumPy Developers, "Universal functions (ufunc)", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/ufuncs.html>, accessed 2026-12-08. Source for the `out` argument, the default casting rule `'same_kind'`, and "`np.add(a, b, out=a)` will not involve copies".
10. NumPy Developers, "numpy.asarray", <https://numpy.org/doc/stable/reference/generated/numpy.asarray.html>; "numpy.shares_memory", <https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html>; "numpy.ndarray.flags", <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flags.html>; "numpy.ndarray.copy", <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.copy.html>; NumPy v2.5 Manual, accessed 2026-12-08. Sources for "No copy is performed if the input is already an ndarray with matching dtype and order", "Determine if two arrays share memory", the `OWNDATA` and `WRITEABLE` descriptions, and "Return a copy of the array".
11. NumPy Developers, "numpy.ndarray.strides", <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html>, and "numpy.reshape", <https://numpy.org/doc/stable/reference/generated/numpy.reshape.html>, NumPy v2.5 Manual, accessed 2026-12-08. Sources for the byte-offset formula and for "This will be a new view object if possible; otherwise, it will be a copy".
12. NumPy Developers, "Broadcasting", <https://numpy.org/doc/stable/user/basics.broadcasting.html>, and "numpy.matmul", <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, NumPy v2.5 Manual, accessed 2026-12-08. Sources for the broadcasting rule and for the behaviour of `@` on two-axis and one-axis operands.
13. NumPy Developers, "numpy.sum", <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>, and "numpy.mean", <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>, NumPy v2.5 Manual, accessed 2026-12-08. Sources for the accumulator dtype of integer sums, "Arithmetic is modular when using integer types, and no error is raised on overflow", `keepdims`, the dtype of a mean, and the float32 mean example (the page shows `np.float32(0.54999924)`; this lesson's run of the same call printed `0.55`).
14. NumPy Developers, "numpy.isfinite", <https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html>; "numpy.errstate", <https://numpy.org/doc/stable/reference/generated/numpy.errstate.html>; "numpy.isclose", <https://numpy.org/doc/stable/reference/generated/numpy.isclose.html>; "numpy.testing.assert_allclose", <https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html>; NumPy v2.5 Manual, accessed 2026-12-08. Sources for the finiteness test, the floating-point error context manager, the `isclose` inequality with its defaults and asymmetry, and the defaults and `strict` option of `assert_allclose`.
15. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. "Integers have unlimited precision."
16. Python Software Foundation, "Data model", Python 3.13 language reference, <https://docs.python.org/3.13/reference/datamodel.html>, accessed 2026-12-08. Source for the augmented-assignment methods: "These methods should attempt to do the operation in-place (modifying *self*) and return the result", and "`x += y` is equivalent to `x = x.__iadd__(y)`".

17. NumPy Developers, "numpy.ndarray.tolist", <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html>, accessed 2026-12-08: "Data items are converted to the nearest compatible builtin Python type". Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08: "displaying a rounded value instead". These explain the printed float32 value in the in-place example.
18. Python Software Foundation, "fractions — Rational numbers", Python 3.13, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08: "support for rational number arithmetic". Problem 5 uses exact numerator/denominator comparisons; the float ratios and the casting verdicts were also checked in this environment.

19. Python Software Foundation, "The assert statement", Python 3.13 language reference, <https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement>, accessed 2026-12-08. "Assert statements are a convenient way to insert debugging assertions into a program"; its expansion raises `AssertionError` when the condition is false. Used in the overflow demonstrations. These snippets use the normal interpreter mode, which enables assertions.
20. NumPy Developers, "numpy.allclose", <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>, accessed 2026-12-08. "Infs are treated as equal if they are in the same place and of the same sign in both arrays." Used to distinguish tolerance checks from finiteness checks.
21. NumPy Developers, "numpy.ndarray.base", <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.base.html>, accessed 2026-12-08. "Base object if memory is from some other object." Used with the executed overlap counterexamples; `.base` does not identify overlap with a specified source.

**Secondary sources to expand with**

1. Python Software Foundation, "struct — Interpret bytes as packed binary data", Python 3.13 documentation, <https://docs.python.org/3.13/library/struct.html>, accessed 2026-12-08. For decoding raw bytes as in the strides snippet; the format `d` is an eight-byte float.
2. Wikipedia, "Double-precision floating-point format", <https://en.wikipedia.org/wiki/Double-precision_floating-point_format>, accessed 2026-12-08. For the statement that integers up to `2⁵³` in size are exactly representable in binary64, which is why `2⁵³ + 1` is the first int64 value a cast to float64 changes.

**Unverified**

- That NumPy arrays implement `+=` by writing into their own buffer is shown by this lesson's runs (`b is watcher` stays True and the watcher sees the change) and is consistent with the manual's statement about `np.add(a, b, out=a)`; no manual sentence saying "`a += b` is `np.add(a, b, out=a)`" was found on the pages opened.
- The term "two's complement" for the signed-integer bit pattern is standard, and the snippets show the patterns directly; the NumPy pages opened do not use the term.
- The float32 result of `np.mean` on the manual's example depends on the summation method the build uses; the value `0.55` is what this machine printed, and the manual's page shows `0.54999924`. Neither is a guarantee.
- The lesson's original text names CPython 3.14.8 and NumPy 2.5.3 on another host; the added text was run on Python 3.13.5 and NumPy 2.5.4. The seven original code blocks print their expected outputs on this interpreter.

[Previous lesson](063_floating_point_rounding_and_error.md) · [Batched network lab](../../research/neural_networks/arrays/README.md) · [Course map](../../COURSE_MAP.md)
