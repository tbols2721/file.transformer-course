# Math 2A: From a list of numbers to matrix multiplication, one idea at a time

> **Level:** 101. Assumes signed arithmetic, multiplication before addition and square roots from [Arithmetic 1A](00_math_foundations_1a_arithmetic.md), and that you can run a Python file from a terminal ([Python primer](00_primer_python.md)). No previous vector or matrix knowledge.
> **Goal:** Compute a dot product, a matrix times a vector and a matrix times a matrix by hand, with loops and with NumPy; say every shape aloud; predict a result's shape before computing; recognise the classic mistakes from their real error messages.
> **Code:** [matmul_steps.py](../code/math/matmul_steps.py) and [tests](../code/math/test_math_matmul_steps.py). Evidence: runs/math_matmul_20261208/ (local/historical artifact omitted). · notebook: [notebooks/nb00m_2a_lists_to_matrix_multiplication.ipynb](../notebooks/nb00m_2a_lists_to_matrix_multiplication.ipynb)
> **Time:** Six to ten short sittings. One section per sitting is a good pace. Do every hand calculation on paper before you run the code.

This lesson is the slow road into [Math 2: Linear algebra](00_math_foundations_2_linear_algebra.md). Math 2 opens with vectors, addition, dot products and matrix products at a textbook pace. Here we take the same computations one small step at a time and use Python as the main tool. We start from a plain Python list. We build every operation with a `for` loop first. Only then do we call NumPy, and we check that it prints the same numbers. At the end you can read [Math 2 §1–§12](00_math_foundations_2_linear_algebra.md#vectors) without a gap in the computations.

We use the same symbols and conventions as Math 2. A vector is written $x$; its entries are $x_1, x_2, \ldots$. A matrix is a capital letter such as $A$; its entry in row $i$ and column $j$ is $A_{ij}$. Mathematical positions start at **one**. Python positions start at **zero**. Section 2A.2 teaches how to translate between the two. A superscript $\top$ means transpose, not a power.

**How each section works.** Every idea gets the same seven parts, in the same order:

1. **In plain words**: the idea before any symbol.
2. **Say it aloud**: exactly how to speak the notation and the Python.
3. **How to think**: the questions to ask yourself, in order.
4. **By hand**: a small example with every step written.
5. **In Python**: code built line by line. Predict the output on paper first, then run it. The output shown is the real output, marked **[run here]**.
6. **Common mistake**: the usual error and how to catch it.
7. **Check yourself**: a question with a worked solution. Try it before you open the solution.

**Running the code.** Every Python block in this lesson stands alone. You can type it into a file and run it, or type it line by line into the Python prompt. The script also runs each block for you. From the repository root:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --list
```

```text
list
index
index-error
add-loop
add-zip
add-comprehension
add-numpy
mismatch
dot
dot-meaning
norm
cosine
matrix
ragged
transpose
matvec
matvec-error
matmul
shapes
order
star
identity
broadcast
count
linear
batch
attention
```

`--unit NAME` runs one block in a fresh Python process and prints its output. `--unit all` runs every block in lesson order. Nothing is written to disk. The outputs below were captured on the CPU laptop with Python 3.13.5, NumPy 2.5.4 and PyTorch 2.15.0 (environment (local/historical artifact omitted)).

## Reading route

- [2A.1 A Python list of numbers is a vector](#list)
- [2A.2 Positions: index, length, zero-based counting](#index)
- [2A.3 Adding and scaling vectors, four ways](#add)
- [2A.4 Length mismatch: silent in `zip`, loud in NumPy](#mismatch)
- [2A.5 The dot product: multiply matching entries, then add](#dot)
- [2A.6 What the sign of a dot product tells you](#dot-meaning)
- [2A.7 Length from the dot product](#norm)
- [2A.8 Cosine similarity, step by step](#cosine)
- [2A.9 A list of lists is a matrix: rows, columns, shape](#matrix)
- [2A.10 The ragged-list pitfall](#ragged)
- [2A.11 Transpose: rows become columns](#transpose)
- [2A.12 Matrix times vector: one dot product per row](#matvec)
- [2A.13 When the shapes do not fit: reading NumPy's error](#matvec-error)
- [2A.14 Matrix times matrix: row i dotted with column j](#matmul)
- [2A.15 The shape rule and a shape check before you compute](#shapes)
- [2A.16 Order matters: AB is usually not BA](#order)
- [2A.17 `*` is not matrix multiplication](#star)
- [2A.18 The identity matrix](#identity)
- [2A.19 Broadcasting: adding one bias to every row](#broadcast)
- [2A.20 Counting multiplications](#count)
- [🔬 Do: predict the cost of a product before you count it](#do)
- [2A.21 Where this shows up later: a linear layer](#linear)
- [2A.22 Where this shows up later: attention scores](#attention)
- [📓 Act](#act) · [✅ Check yourself](#check) · [Return routes](#return)

<a id="list"></a>
## 2A.1 A Python list of numbers is a vector

> **Mental model:** A vector is a numbered row of boxes, each holding one number. The order of the boxes is part of the meaning.

**In plain words.** A **vector** here is an ordered list of numbers. **Ordered** means each position has its own job: the first number means something different from the second. Each number in the list is an **entry** (Math 2 also calls it a component or coordinate). The number of entries is the list's **length**, returned by `len`. We call this the **entry count** when we need to distinguish it from the arrow's geometric length, introduced in 2A.6. In Python we store a vector as a **list**: numbers between square brackets, separated by commas.

Why bother with a special name for a list? Because in machine learning one thing is often described by several numbers at once. A word can be described by 768 numbers. A pixel by three numbers (red, green, blue). The vector keeps those numbers together, in a fixed order, so we can compute with all of them at once.

**Say it aloud.** The Python line `v = [3, 1, 4]` is read “v is the list three, one, four.” In maths we write $v=(3,1,4)$ and say “v is the vector three, one, four.” `len(v)` is read “length of v.” Math 2 writes $v\in\mathbb R^3$ and says “v belongs to R three”: v has three real-number entries.

**How to think.** When you meet a new vector, ask, in order:

1. How many entries does it have? (Its length.)
2. What does each position mean? (Write it down if you know.)
3. Is the order fixed? (For a vector, yes. Swapping entries with different values makes a different vector. Swapping equal values leaves it unchanged.)

**By hand.** Take $v=(3,1,4)$. Count the entries: three, one, four. That is three entries, so the length is 3. The first entry is 3, the second is 1, the third is 4. The vector $(1,3,4)$ has the same numbers but in a different order, so it is a **different** vector: its first entry is 1, not 3.

**In Python.** Predict both printed lines before you run. Unit `list`:

```python
v = [3, 1, 4]
print(v)
print(len(v))
```

**Line by line.**

- `v = [3, 1, 4]` makes a list of three numbers and gives it the name `v`. The `=` sign means “store the thing on the right under the name on the left.” It does not mean “is equal to” as in maths.
- `print(v)` displays the list. Python shows the brackets and commas.
- `print(len(v))` asks for the length and displays it.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit list
```

```text
[3, 1, 4]
3
```

**Common mistake.** Treating a vector as a bag of numbers where order does not matter. `[3, 1, 4]` and `[1, 3, 4]` contain the same numbers, but `[3, 1, 4] == [1, 3, 4]` is `False` in Python because the positions differ. Catch it by asking “what does position one mean?” before you compare two vectors.

**Check yourself.** What is the length of `[0, 0, 0, 0]`? Is it the same vector as `[0, 0, 0]`?

<details><summary>Worked solution: open after you try</summary>

It has four entries, so its length is 4. It is **not** the same vector as `[0, 0, 0]`, which has length 3. Two vectors are equal only when they have the same length **and** every matching entry is equal (Math 2 §1 states this rule). All-zero entries do not make the lengths equal.

</details>

<a id="index"></a>
## 2A.2 Positions: index, length, zero-based counting

> **Mental model:** Python counts the boxes starting from zero. Box number `i` in Python is box number `i + 1` in maths.

**In plain words.** An **index** is the position number you use to fetch one entry. Python uses **zero-based** indexing: the first entry has index 0, the second index 1, and so on. The last entry of a length-$d$ list has index $d-1$. Python also allows **negative indices**, which count from the end: index `-1` is the last entry, `-2` the one before it. ([Common sequence operations](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) [from docs])

Mathematics counts from one. Math 2 writes the entries of $x$ as $x_1,\ldots,x_d$. So the maths entry $x_1$ is Python's `x[0]`, and in general **maths $x_i$ is Python `x[i - 1]`**.

**Say it aloud.** `v[0]` is read “v at index zero” or “v sub zero”; it is the **first** entry. `v[-1]` is read “v at index minus one”: the **last** entry. The maths symbol $v_1$ is read “v sub one”; it is also the first entry. Say the two together until it is automatic: “maths v sub one is Python v at zero.”

**How to think.**

1. Which entry do I want, counted the human way (first, second, third)?
2. Subtract one to get the Python index.
3. Is the index between 0 and `len(v) - 1`? If not, Python will refuse.
4. If I want entries near the end, a negative index may be clearer: `-1` is last.

**By hand.** For $v=(3,1,4)$:

| Human position | Maths name | Python index | Negative index | Value |
|---|---|---|---|---|
| first | $v_1$ | `v[0]` | `v[-3]` | 3 |
| second | $v_2$ | `v[1]` | `v[-2]` | 1 |
| third | $v_3$ | `v[2]` | `v[-1]` | 4 |

The last index is `len(v) - 1 = 3 - 1 = 2`. For a negative index `-k`, Python adds the list length **once** to get an offset from the start: `len(v) - k`. For `-1` that is `3 - 1 = 2`. The resulting offset must be between 0 and `len(v) - 1`. If it is still negative, Python rejects it; it does not count from the end again.

**In Python.** Predict the three printed lines. Unit `index`:

```python
v = [3, 1, 4]
print(v[0], v[1], v[2])
print(v[-1], v[-2], v[-3])
print(v[len(v) - 1])
```

**Line by line.**

- `print(v[0], v[1], v[2])` prints the entries at indices 0, 1, 2, separated by spaces.
- `print(v[-1], v[-2], v[-3])` counts from the end: last, second-to-last, third-to-last.
- `print(v[len(v) - 1])` computes the last index, `3 - 1 = 2`, and fetches that entry.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit index
```

```text
3 1 4
4 1 3
4
```

**The error, for real.** There is no index 3 in a length-3 list. Predict what happens, then run it. Unit `index-error`:

```python
v = [3, 1, 4]
print(v[3])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit index-error
```

```text
Traceback (most recent call last):
  File "<string>", line 2, in <module>
    print(v[3])
          ~^^^
IndexError: list index out of range
```

This is a **traceback**: Python's report of what went wrong. Read it from the bottom up. The last line names the error type, `IndexError`, and the reason, `list index out of range`. The line above shows the code that failed, and the marks `~^^^` point at `v[3]`. `File "<string>", line 2` says the failure is on line 2 of the code we gave Python. In a file, it would name your file and its line number.

**Common mistake.** Using the maths position as the Python index: writing `v[3]` for “the third entry.” The third entry is `v[2]`. Catch it with the rule “subtract one,” and remember that an `IndexError` almost always means an index one too large.

**Check yourself.** For `w = [7, 0, -2, 5]`, write the Python index and the value of: the first entry, the last entry, and the maths entry $w_3$. What does `w[-4]` return, and what about `w[-5]`?

<details><summary>Worked solution: open after you try</summary>

First entry: `w[0]` is 7. Last entry: `len(w) - 1 = 3`, so `w[3]` (or `w[-1]`) is 5. Maths $w_3$ is Python `w[2]`, which is -2. For `w[-4]`, the one-time conversion gives offset 4 - 4 = 0, so the value is 7. For `w[-5]`, it gives offset 4 - 5 = -1, still before the start. Python rejects that offset with `IndexError: list index out of range`; it does not reinterpret it as a new request for `w[-1]`.

</details>

<a id="add"></a>
## 2A.3 Adding and scaling vectors, four ways

> **Mental model:** Vector addition works box by box: first with first, second with second. Scaling multiplies every box by the same number.

**In plain words.** To **add** two vectors of the same length, add their matching entries. The result has the same length. To **scale** a vector, multiply every entry by the same number. That number is called a **scalar** (a single number, as opposed to a vector).

This is what [Math 2 §2](00_math_foundations_2_linear_algebra.md#arithmetic) defines; we use its exact vectors $u=(1,-2,2)$ and $v=(3,0,-1)$, so you can compare.

**Say it aloud.** $u+v$ is read “u plus v.” The rule $(u+v)_i=u_i+v_i$ is read “entry i of u plus v equals entry i of u plus entry i of v.” $2u$ is read “two times u” or “two u”; the rule $(2u)_i=2u_i$ is read “entry i of two u equals two times entry i of u.” In Python, `total.append(u[i] + v[i])` is read “append u at i plus v at i to total.”

**How to think.**

1. Do both vectors have the same length? If not, stop: the sum is not defined.
2. Do matching positions mean the same thing? (Adding a height to a weight is meaningless even if the lengths match.)
3. Go position by position: index 0, then 1, then 2.
4. The answer has the same length as the inputs.

**By hand.**

| Index `i` | `u[i]` | `v[i]` | `u[i] + v[i]` | `2 * u[i]` |
|---|---|---|---|---|
| 0 | 1 | 3 | 1 + 3 = 4 | 2 × 1 = 2 |
| 1 | -2 | 0 | -2 + 0 = -2 | 2 × (-2) = -4 |
| 2 | 2 | -1 | 2 + (-1) = 1 | 2 × 2 = 4 |

So $u+v=(4,-2,1)$ and $2u=(2,-4,4)$. Four Python versions follow. All four must print these same numbers.

**In Python.** Version 1: a `for` loop over indices. Predict all three lines; the last one is a trap. Unit `add-loop`:

```python
u = [1, -2, 2]
v = [3, 0, -1]
total = []
for i in range(len(u)):
    total.append(u[i] + v[i])
print(total)
scaled = []
for i in range(len(u)):
    scaled.append(2 * u[i])
print(scaled)
print(u + v)
```

**Line by line.**

- `total = []` makes an empty list. We will fill it one entry at a time.
- `range(len(u))` produces the indices 0, 1, 2. `for i in range(len(u)):` runs the indented line once for each index, with `i` set to that index.
- `total.append(u[i] + v[i])` adds the matching entries and puts the sum on the end of `total`.
- The second loop does the same with `2 * u[i]`.
- `print(u + v)` is the trap. For Python lists, `+` **joins** (concatenates) the lists. It does not add entries. (The table in [Common sequence operations](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) lists `s + t` as concatenation. [from docs])

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit add-loop
```

```text
[4, -2, 1]
[2, -4, 4]
[1, -2, 2, 3, 0, -1]
```

The first two lines match the hand table. The third line has six entries: `u` followed by `v`. That is list joining, not vector addition.

**Version 2: `zip`.** `zip(u, v)` pairs up matching entries: first with first, second with second. Predict the first line especially. Unit `add-zip`:

```python
u = [1, -2, 2]
v = [3, 0, -1]
print(list(zip(u, v)))
total = []
for a, b in zip(u, v):
    total.append(a + b)
print(total)
scaled = []
for a in u:
    scaled.append(2 * a)
print(scaled)
```

**Line by line.**

- `list(zip(u, v))` shows the pairs that `zip` produces. Each pair is a **tuple**, written with round brackets: `(1, 3)` means “1 from u, 3 from v.”
- `for a, b in zip(u, v):` takes one pair at a time and **unpacks** it: `a` gets the entry from `u`, `b` gets the entry from `v`. No index is needed.
- `for a in u:` walks through the entries of `u` directly; scaling needs only one vector.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit add-zip
```

```text
[(1, 3), (-2, 0), (2, -1)]
[4, -2, 1]
[2, -4, 4]
```

**Version 3: a list comprehension.** A **list comprehension** builds a list in one line: `[expression for name in sequence]`. It means “make a list of `expression`, once for each `name` in `sequence`.” Unit `add-comprehension`:

```python
u = [1, -2, 2]
v = [3, 0, -1]
total = [a + b for a, b in zip(u, v)]
scaled = [2 * a for a in u]
print(total)
print(scaled)
```

Read `[a + b for a, b in zip(u, v)]` aloud as “the list of a plus b, for each pair a, b in zip of u and v.” Read `[2 * a for a in u]` as “the list of two a, for each a in u.”

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit add-comprehension
```

```text
[4, -2, 1]
[2, -4, 4]
```

**Version 4: NumPy.** **NumPy** is a library for arrays of numbers. For two arrays with the same shape, `+` adds matching entries; `*` by a number scales every entry. An array **axis** is a direction along which an index varies. The vector array `np.array([1, -2, 2])` needs one index to select a number, so it has one axis of size 3. Its **shape** is `(3,)`: a tuple listing the size of each axis. The comma marks a tuple containing one size; `(3)` alone is just the number 3. Unit `add-numpy`:

```python
import numpy as np
u = np.array([1, -2, 2])
v = np.array([3, 0, -1])
print(u + v)
print(2 * u)
print((u + v).tolist(), (2 * u).tolist())
```

**Line by line.**

- `import numpy as np` loads NumPy under the short name `np`.
- `np.array([1, -2, 2])` turns a list into an array.
- `u + v` on arrays adds matching entries. `2 * u` scales.
- NumPy prints arrays without commas: `[ 4 -2  1]`. The extra spaces line up the columns. It is the same vector.
- `.tolist()` converts an array back to a plain list, which prints with commas.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit add-numpy
```

```text
[ 4 -2  1]
[ 2 -4  4]
[4, -2, 1] [2, -4, 4]
```

All four versions give $(4,-2,1)$ and $(2,-4,4)$, the hand-table values.

**Common mistake.** Writing `u + v` on Python lists and expecting vector addition. You get a longer list. Catch it by checking the length of the result: a vector sum has the same length as its inputs. Here `len(u + v)` would be 6, not 3.

**Check yourself.** With the same `u` and `v`, compute $u-v$ and $3v$ by hand in a table, then write a list comprehension for each.

<details><summary>Worked solution: open after you try</summary>

$u-v$: 1 - 3 = -2; -2 - 0 = -2; 2 - (-1) = 3. So $u-v=(-2,-2,3)$. Comprehension: `[a - b for a, b in zip(u, v)]`.
$3v$: 3 × 3 = 9; 3 × 0 = 0; 3 × (-1) = -3. So $3v=(9,0,-3)$. Comprehension: `[3 * b for b in v]`.
The minus in 2 - (-1) becomes a plus: subtracting a negative adds ([Arithmetic 1A, unit 9](00_math_foundations_1a_arithmetic.md#signed-add)).

</details>

<a id="mismatch"></a>
## 2A.4 Length mismatch: silent in `zip`, loud in NumPy

> **Mental model:** Check equal entry counts before vector addition. Plain `zip` can drop entries; NumPy can repeat them. NumPy raises an error for the lengths 3 and 2 used here.

**In plain words.** Adding vectors of different entry counts is **not defined**: there is no partner for the extra entry. Different tools react differently. Python's `zip` stops at the end of the **shorter** list and says nothing. The result looks fine but has lost an entry. `zip(..., strict=True)` raises an error when a loop or `list(...)` consumes it and reaches the mismatch. ([zip](https://docs.python.org/3/library/functions.html#zip) [from docs]; `strict` needs Python 3.10 or later.) NumPy rejects the lengths 3 and 2 below, but it accepts a one-entry array and repeats its entry across the longer array. That repetition is **broadcasting**, explained in 2A.19. NumPy addition is therefore not an equal-length check. ([Broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html#general-broadcasting-rules) [from docs])

**Say it aloud.** “zip stops at the shortest list.” “strict equals True makes zip check the lengths.” NumPy's message “operands could not be broadcast together with shapes (3,) (2,)” is read “the two inputs, of shapes three and two, cannot be lined up.” Section 2A.19 explains the word **broadcast**.

**How to think.**

1. Before combining two vectors, compare their lengths.
2. If you use plain `zip`, ask: “what happens to the extra entries?” (They are dropped.)
3. Use `zip(..., strict=True)` in the loop, or check equal entry counts explicitly before NumPy addition.

**By hand.** Take $u=(1,-2,2)$ and $w=(10,20)$. Pair index 0: 1 + 10 = 11. Pair index 1: -2 + 20 = 18. Index 2: `u` has 2, `w` has nothing. The sum is undefined. A correct program must refuse; it must not return $(11,18)$.

**In Python.** Predict which lines print numbers and which print errors. Unit `mismatch`:

```python
import numpy as np
u = [1, -2, 2]
w = [10, 20]
print([a + b for a, b in zip(u, w)])
try:
    print([a + b for a, b in zip(u, w, strict=True)])
except ValueError as err:
    print("ValueError:", err)
try:
    print(np.array(u) + np.array(w))
except ValueError as err:
    print("ValueError:", str(err).strip())
```

**Line by line.**

- `[a + b for a, b in zip(u, w)]` uses plain `zip`. It silently stops after two pairs.
- `try:` … `except ValueError as err:` runs the indented code; if a `ValueError` happens, Python jumps to the `except` part instead of stopping the program. `err` holds the error, and printing it shows the message.
- The comprehension consumes `zip(u, w, strict=True)`; it raises `ValueError` when one input ends before the other.
- `np.array(u) + np.array(w)` asks NumPy to add arrays of lengths 3 and 2. NumPy raises `ValueError`.
- `str(err).strip()` turns the error into text and removes spaces at its ends. NumPy's message ends with an invisible space; stripping it keeps the printed line tidy.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit mismatch
```

```text
[11, 18]
ValueError: zip() argument 2 is shorter than argument 1
ValueError: operands could not be broadcast together with shapes (3,) (2,)
```

The first line, `[11, 18]`, is the dangerous one: a two-entry answer to a three-entry question, with no warning.

**Common mistake.** Trusting plain `zip` with data whose lengths might differ, such as a list of predictions and a list of labels after a filtering step. Catch it with `strict=True`, or with `assert len(u) == len(w)` before the loop. `assert` raises an `AssertionError` when its condition is false.

**Check yourself.** What does `[a * b for a, b in zip([1, 2, 3, 4], [5, 6])]` return? Why is that a problem if you meant “multiply matching entries”?

<details><summary>Worked solution: open after you try</summary>

`zip` makes only two pairs, (1, 5) and (2, 6), so the result is `[5, 12]`. The entries 3 and 4 were silently dropped. If those were real data, every later sum would be wrong, and nothing would tell you. With `strict=True` you would get `ValueError: zip() argument 2 is shorter than argument 1`.

</details>

<a id="dot"></a>
## 2A.5 The dot product: multiply matching entries, then add

> **Mental model:** Two steps, always in this order: pair up and multiply, then add everything up. The answer is one number.

**In plain words.** The **dot product** of two vectors of the same length is a single number. Multiply each pair of matching entries. Then add all those products. It is the most-used operation in this program: every attention score, every neuron and every matrix product is built from dot products.

**Say it aloud.** $a\cdot b$ is read “a dot b.” The formula $a\cdot b=\sum_i a_ib_i$ is read “a dot b equals the sum over i of a sub i times b sub i.” The symbol $\sum$ (capital Greek sigma) means “add up”; the $i$ under it says which position number changes from term to term. Math 2 also writes $a^\top b$ (“a transpose b”) for the same number. In Python, `a @ b` on NumPy arrays is read “a at b” or “a matmul b,” and `np.dot(a, b)` is read “dot of a and b.”

**How to think.**

1. Same length? If not, the dot product is undefined.
2. Write the two vectors one above the other so matching entries line up.
3. Multiply each column of the pair. Write every product down.
4. Add the products. One number comes out.
5. Sanity check: the answer is a single number, not a list.

**By hand.** Take $a=(1,2,3)$ and $b=(4,5,6)$.

| Index `i` | `a[i]` | `b[i]` | Product `a[i] * b[i]` | Running total |
|---|---|---|---|---|
| 0 | 1 | 4 | 1 × 4 = 4 | 0 + 4 = 4 |
| 1 | 2 | 5 | 2 × 5 = 10 | 4 + 10 = 14 |
| 2 | 3 | 6 | 3 × 6 = 18 | 14 + 18 = 32 |

So $a\cdot b=32$. The running-total column is exactly what the loop below keeps in the variable `total`.

**In Python.** The loop prints its running total at every step so you can compare with the table. Predict every line. Unit `dot`:

```python
import numpy as np
a = [1, 2, 3]
b = [4, 5, 6]
total = 0
for i in range(len(a)):
    product = a[i] * b[i]
    total = total + product
    print("i =", i, "product =", product, "running total =", total)
print(total)
print(sum(x * y for x, y in zip(a, b)))
print(np.dot(a, b), np.array(a) @ np.array(b))
```

**Line by line.**

- `total = 0` starts the sum at zero. Adding zero changes nothing, so it is the right starting value.
- In the loop, `product = a[i] * b[i]` is the multiply step; `total = total + product` is the add step. The right side is computed first with the old `total`, then the result is stored back under the name `total`.
- The `print` inside the loop shows each row of the table.
- `sum(x * y for x, y in zip(a, b))` is the one-line version: “the sum of x times y for each pair.”
- `np.dot(a, b)` and `np.array(a) @ np.array(b)` are NumPy's versions. `@` is Python's matrix-multiplication operator; for two one-axis arrays it computes the dot product. ([Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) and [numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) [from docs]: plain Python defines the operator, and NumPy supplies its meaning for arrays.)

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit dot
```

```text
i = 0 product = 4 running total = 4
i = 1 product = 10 running total = 14
i = 2 product = 18 running total = 32
32
32
32 32
```

Every row of the printed trace matches the hand table, and the four methods agree on 32.

**Common mistake.** Stopping after the multiply step and returning the list of products `[4, 10, 18]`. That is a vector, not a dot product. Catch it by asking “is my answer one number?” In NumPy, `np.array(a) * np.array(b)` gives exactly that unsummed list; section 2A.17 returns to this.

**Check yourself.** Compute $(2,-1,3)\cdot(4,5,-2)$ by hand in a table, then say it aloud.

<details><summary>Worked solution: open after you try</summary>

Products: 2 × 4 = 8; (-1) × 5 = -5; 3 × (-2) = -6. Running total: 8, then 8 + (-5) = 3, then 3 + (-6) = -3. So the dot product is -3. Aloud: “two, minus one, three dot four, five, minus two equals minus three.” A dot product can be negative; the next section explains what the sign means.

</details>

<a id="dot-meaning"></a>
## 2A.6 What the sign of a dot product tells you

> **Mental model:** Positive: the arrows lean the same way. Zero: they are at a right angle. Negative: they lean opposite ways.

**In plain words.** A vector with two entries can be drawn as an arrow from the origin $(0,0)$ to the point given by its entries. The first entry is the horizontal step, the second the vertical step. For two nonzero arrows, the **sign** of the dot product tells you how they point relative to each other:

- **positive** when the angle between them is less than a right angle (they lean the same way);
- **zero** when they are **perpendicular** (exactly a right angle, 90 degrees);
- **negative** when the angle is more than a right angle (they lean opposite ways).

Here **arrow length** means geometric length, not the entry count returned by `len`. We call this geometric length the **norm**. For a two-entry vector, square its horizontal and vertical steps, add them, and take the square root. Section 2A.7 explains this rule using Pythagoras' theorem and extends it to more entries.

The size also matters. For arrows of fixed norms, the dot product is largest when they point exactly the same way. Then it equals the product of their norms. It is most negative when they point exactly opposite. [Math 2 §4](00_math_foundations_2_linear_algebra.md#dot) proves this with the cosine formula; here we only observe it on small examples.

**Say it aloud.** “a dot b is positive, so a and b point roughly the same way.” “a dot b is zero, so a and b are perpendicular.” Math 2 uses the word **orthogonal** for perpendicular; they mean the same here.

**How to think.**

1. Compute the dot product.
2. Look at its sign first: plus, zero or minus.
3. Only then look at its size, and remember that longer arrows give bigger numbers.

**By hand.** Fix $a=(2,1)$.

| $b$ | Products | $a\cdot b$ | How the arrows point |
|---|---|---|---|
| $(4,2)$ | 2 × 4 = 8, 1 × 2 = 2 | 10 | same direction ($b$ is $2a$) |
| $(-1,2)$ | 2 × (-1) = -2, 1 × 2 = 2 | 0 | perpendicular |
| $(-2,-1)$ | 2 × (-2) = -4, 1 × (-1) = -1 | -5 | opposite ($b$ is $-a$) |
| $(3,-1)$ | 2 × 3 = 6, 1 × (-1) = -1 | 5 | in between, still leaning the same way |

![Three panels. Left: a=(2,1) and b=(4,2) on the same line, a·b=10. Middle: a=(2,1) and b=(-1,2) at a right angle, a·b=0. Right: a=(2,1) and b=(-2,-1) pointing opposite ways, a·b=-5.](figures/math2a_dot_directions.png)

In the left panel $b$ lies along $a$, twice as long. Their norms are $\sqrt{2^2+1^2}=\sqrt5$ and $\sqrt{4^2+2^2}=\sqrt{20}$. Same-direction gives 10, which is their norm product: $\sqrt5\times\sqrt{20}=\sqrt{100}=10$. Both vectors have two entries; multiplying those entry counts gives 4, a different quantity. In the middle panel $b$ is turned a quarter turn, and the products 2 × (-1) and 1 × 2 cancel exactly. In the right panel $b$ is $a$ reversed. Opposite gives -5, which is minus the norm product $\sqrt5\times\sqrt5$.

**In Python.** A small function keeps the code short. Unit `dot-meaning`:

```python
def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))

a = [2, 1]
print(dot(a, [4, 2]))
print(dot(a, [-1, 2]))
print(dot(a, [-2, -1]))
print(dot(a, [3, -1]))
```

**Line by line.**

- `def dot(u, v):` defines a **function**: a named, reusable piece of code. `u` and `v` are its inputs.
- `return sum(...)` sends the computed number back to whoever called the function. `strict=True` makes it refuse vectors of different lengths.
- Each `print(dot(a, ...))` calls the function with a different `b`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit dot-meaning
```

```text
10
0
-5
5
```

**Common mistake.** Reading a large dot product as “very similar.” Doubling $b=(4,2)$ to $(8,4)$ doubles the dot product to 20, but the direction has not changed. The dot product mixes direction **and** length. Section 2A.8 separates them.

**Check yourself.** Find a nonzero vector perpendicular to $(3,4)$. Check it with a dot product.

<details><summary>Worked solution: open after you try</summary>

Swap the entries and change one sign: $(-4,3)$. Check: 3 × (-4) + 4 × 3 = -12 + 12 = 0. Any nonzero multiple, such as $(4,-3)$ or $(-8,6)$, also works. The swap-and-negate trick works for any 2-entry vector $(p,q)$: $(p,q)\cdot(-q,p)=-pq+qp=0$.

</details>

<a id="norm"></a>
## 2A.7 Length from the dot product

> **Mental model:** Dot a vector with itself to get its squared length; take the square root to get its length.

**In plain words.** The **geometric length** of a vector, also called its **norm**, is the length of its arrow. `len(v)` still counts entries; it does not compute the norm. For $(3,4)$ the arrow goes 3 across and 4 up; by Pythagoras' theorem its length is $\sqrt{3^2+4^2}=5$. Notice that $3^2+4^2$ is exactly the dot product of $(3,4)$ with itself. So the norm is the square root of the vector dotted with itself. This works for any number of entries.

**Say it aloud.** $\|v\|_2=\sqrt{v\cdot v}$ is read “the norm of v (or the two-norm of v, or the length of v) equals the square root of v dot v.” The double bars mean length. The small 2 names this particular kind of length; Math 2 §5 introduces other kinds. Python: `math.sqrt(x)` is “square root of x”; `np.linalg.norm(v)` is “the norm of v.”

**How to think.**

1. Square every entry (an entry times itself).
2. Add the squares. This is $v\cdot v$, the squared length.
3. Take the square root. Squares are never negative, so the square root exists.

**By hand.** $v=(3,4)$: squares 3 × 3 = 9 and 4 × 4 = 16. Sum 9 + 16 = 25. Square root $\sqrt{25}=5$. So $\|v\|_2=5$.

**In Python.** Unit `norm`:

```python
import math
import numpy as np
v = [3, 4]
squared_length = sum(x * x for x in v)
print(squared_length)
print(math.sqrt(squared_length))
print(np.linalg.norm(v), math.sqrt(np.dot(v, v)))
```

**Line by line.**

- `import math` loads Python's maths module, which has `sqrt`.
- `sum(x * x for x in v)` squares each entry and adds them: the dot product of `v` with itself.
- `math.sqrt(squared_length)` takes the square root. The result is a decimal number (a `float`), so it prints as `5.0`.
- `np.linalg.norm(v)` is NumPy's built-in length; `math.sqrt(np.dot(v, v))` builds it from the dot product.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit norm
```

```text
25
5.0
5.0 5.0
```

**Common mistake.** Forgetting the square root, and reporting 25 as the length. Units give it away: if entries are in metres, 25 is in square metres. Another mistake: adding the entries without squaring. For $(3,-4)$ that gives -1, but a length is never negative; its true length is also 5.

**Check yourself.** Find the length of $(1,2,2)$ by hand. Then find the length of $(2,4,4)$ without recomputing from scratch.

<details><summary>Worked solution: open after you try</summary>

Squares: 1, 4, 4. Sum 9. Square root 3. For $(2,4,4)=2\times(1,2,2)$, every entry doubles, so every square is multiplied by 4, the sum becomes 36, and the length is $\sqrt{36}=6$: twice the original. Scaling a vector by a positive number scales its length by that number.

</details>

<a id="cosine"></a>
## 2A.8 Cosine similarity, step by step

> **Mental model:** Divide the dot product by both lengths. What is left measures direction only, from -1 to 1.

**In plain words.** The dot product mixes direction with geometric length. To compare **direction only**, divide the dot product by the norm of each vector. The result is the **cosine similarity**. In exact arithmetic it is between -1 and 1. It is 1 when the vectors point the same way, 0 when perpendicular, and -1 when exactly opposite. It is undefined if either vector is the zero vector, because then we would divide by zero.

The name comes from geometry: the result is the cosine of the angle between the arrows ([Math 2 §4](00_math_foundations_2_linear_algebra.md#dot) proves it). You do not need trigonometry to compute it; you need only the dot product and two lengths.

**Say it aloud.** $\cos\theta=\dfrac{u\cdot v}{\|u\|_2\,\|v\|_2}$ is read “cosine of theta equals u dot v divided by the length of u times the length of v.” Theta ($\theta$) names the angle between the arrows.

**How to think.**

1. Compute the dot product $u\cdot v$.
2. Compute each length, $\|u\|_2$ and $\|v\|_2$.
3. If either length is zero, stop: the cosine is undefined.
4. Divide the dot product by the product of the lengths.
5. In exact arithmetic, check that the answer is between -1 and 1. Python's floating-point arithmetic rounds intermediate results and can put the answer slightly outside this interval. Inspect the size of the discrepancy before concluding that the formula or code is wrong.

**By hand.** The same pair as Math 2 §4: $u=(3,4)$, $v=(4,0)$.

1. Dot product: 3 × 4 + 4 × 0 = 12 + 0 = 12.
2. Lengths: $\|u\|_2=\sqrt{9+16}=5$; $\|v\|_2=\sqrt{16+0}=4$.
3. Neither is zero.
4. Cosine: 12 / (5 × 4) = 12 / 20 = 0.6.
5. 0.6 is between -1 and 1.

Now double $u$ to $(6,8)$. The dot product becomes 6 × 4 + 8 × 0 = 24 and the length becomes 10. Cosine: 24 / (10 × 4) = 0.6 again. The direction did not change, so the cosine did not change.

**In Python.** First the steps one by one, then a function. Unit `cosine`:

```python
import math
u = [3, 4]
v = [4, 0]
dot_uv = sum(x * y for x, y in zip(u, v))
length_u = math.sqrt(sum(x * x for x in u))
length_v = math.sqrt(sum(x * x for x in v))
print(dot_uv, length_u, length_v)
print(dot_uv / (length_u * length_v))

def cosine(p, q):
    top = sum(x * y for x, y in zip(p, q, strict=True))
    return top / (math.sqrt(sum(x * x for x in p)) * math.sqrt(sum(y * y for y in q)))

print(cosine([6, 8], [4, 0]))
print(cosine([3, 4], [-4, 3]))
print(cosine([3, 4], [-6, -8]))
```

**Line by line.**

- The first three computed lines are steps 1 and 2 of the recipe.
- `dot_uv / (length_u * length_v)` is step 4. The parentheses make Python multiply the lengths before dividing.
- `def cosine(p, q):` packages the recipe. `top` is the dot product.
- The three calls test the same-direction-but-longer case, a perpendicular pair and an opposite pair.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit cosine
```

```text
12 5.0 4.0
0.6
0.6
0.0
-1.0
```

**Common mistake.** Calling a raw dot product a “similarity” and comparing raw dot products across vectors of different lengths. A long vector wins even when its direction is worse. Catch it by asking “did I divide by the lengths?” A second mistake is computing the cosine of a zero vector: the function above raises `ZeroDivisionError` for `cosine([0, 0], [1, 2])`, because both lengths multiply to zero.

**Check yourself.** Compute the cosine similarity of $(1,1)$ and $(1,0)$. Leave the answer as a fraction with a square root, then give a decimal.

<details><summary>Worked solution: open after you try</summary>

Dot product: 1 × 1 + 1 × 0 = 1. Lengths: $\sqrt{1+1}=\sqrt2$ and $\sqrt{1+0}=1$. Cosine: $1/(\sqrt2\times1)=1/\sqrt2$, about 0.7071. That is the cosine of a 45-degree angle: $(1,1)$ points halfway between “right” and “up.”

</details>

<a id="matrix"></a>
## 2A.9 A list of lists is a matrix: rows, columns, shape

> **Mental model:** A matrix is a table. Rows go across, columns go down. Shape is (rows, columns), rows always first.

**In plain words.** A **matrix** is a rectangular table of numbers. A **row** is one horizontal line of the table; a **column** is one vertical line. In plain Python we store a matrix as a **list of lists**: an outer list whose entries are the rows, each row itself a list. Every row must have the same length. The **shape** of a matrix is the pair (number of rows, number of columns). Rows always come first.

A NumPy matrix needs two indices to select one number, so it has two axes. Axis 0 counts rows; axis 1 counts columns. The vector array `np.array([1, 2, 3])` has shape `(3,)`. A row matrix `np.array([[1, 2, 3]])` has shape `(1, 3)`, and a column matrix `np.array([[1], [2], [3]])` has shape `(3, 1)`. All contain three numbers, but the matrix arrays need a row index and a column index. Entry count, axis count and shape describe different things.

We use the same matrix as [Math 2 §8](00_math_foundations_2_linear_algebra.md#matrices):

$$A=\begin{bmatrix}1&2&0\\-1&0&3\end{bmatrix}.$$

**Say it aloud.** “A is a two by three matrix”: two rows, three columns. Math 2 writes $A\in\mathbb R^{2\times3}$, read “A belongs to R two by three.” The maths entry $A_{23}$ is read “A sub two three”: row 2, column 3, counting from one. Python's `A[1][2]` (list of lists) is read “A at one, then at two”: take row index 1, then entry index 2 within that row. NumPy's `A[1, 2]` is read “A at one comma two”: row index 1, column index 2. All three name the same entry, 3.

**How to think.**

1. Count the rows: how many inner lists? That is `len(A)`.
2. Count the columns: how long is one row? That is `len(A[0])`.
3. Say the shape: “rows by columns.”
4. To find an entry, first pick the row, then the position inside that row. Subtract one from maths positions to get Python indices.
5. A column is not stored as a list; you have to collect it, one entry from each row.

**By hand.**

| | column index 0 | column index 1 | column index 2 |
|---|---|---|---|
| **row index 0** | 1 | 2 | 0 |
| **row index 1** | -1 | 0 | 3 |

- Rows: 2. Columns: 3. Shape (2, 3).
- Row index 1 is `[-1, 0, 3]`.
- `A[1][2]`: go to row index 1, `[-1, 0, 3]`, then take index 2 inside it: 3. In maths that is $A_{23}$ (add one to each Python index).
- Column index 1: take index 1 from every row: 2 from row 0 and 0 from row 1, giving `[2, 0]`.

**In Python.** Unit `matrix`:

```python
import numpy as np
A = [[1, 2, 0],
     [-1, 0, 3]]
print(len(A), len(A[0]))
print(A[1])
print(A[1][2])
column_1 = [row[1] for row in A]
print(column_1)
M = np.array(A)
print(M.shape, M[1, 2], M[:, 1].tolist())
```

**Line by line.**

- The matrix is written over two lines so it looks like a table. Python allows a line break inside brackets.
- `len(A)` counts the inner lists: rows. `len(A[0])` counts the entries of row 0: columns.
- `A[1]` is a whole row. `A[1][2]` indexes twice: row first, then position.
- `[row[1] for row in A]` collects a column: “for each row, take its entry at index 1.”
- `np.array(A)` makes a two-axis NumPy array. `M.shape` gives the shape as a tuple. `M[1, 2]` is one entry. `M[:, 1]` is a column: the `:` means “every row.”

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit matrix
```

```text
2 3
[-1, 0, 3]
3
[2, 0]
(2, 3) 3 [2, 0]
```

**Common mistake.** Swapping row and column, for example reading `A[1][2]` as “column 1, row 2.” Catch it with the phrase “rows first, always”: in the shape, in the maths subscript $A_{ij}$, in `A[i][j]` and in `A[i, j]`.

**Check yourself.** For $A$ above, write the Python expression and the value for the maths entry $A_{12}$. What is the shape of a matrix with 5 rows of 4 numbers each?

<details><summary>Worked solution: open after you try</summary>

$A_{12}$ is row 1, column 2 in maths, so Python indices 0 and 1: `A[0][1]` (or `M[0, 1]` in NumPy), value 2. Five rows of four numbers is shape (5, 4): “five by four,” rows first.

</details>

<a id="ragged"></a>
## 2A.10 The ragged-list pitfall

> **Mental model:** A matrix is a rectangle. If one row is shorter, it is not a matrix.

**In plain words.** Python lets you write a list of lists whose rows have different lengths, such as `[[1, 2, 3], [4, 5]]`. That is called a **ragged** list. It has no shape: “how many columns?” has no single answer. It is therefore not a matrix, and matrix operations are undefined for it. A good program checks for this and refuses with a clear message.

**Say it aloud.** “R is ragged: row zero has length three, row one has length two.”

**How to think.**

1. List the length of every row.
2. Are all lengths equal? If yes, the shape is (number of rows, that length).
3. If not, find the first row that differs and report it.

**By hand.** For `R = [[1, 2, 3], [4, 5]]`: row 0 has 3 entries, row 1 has 2. The lengths `[3, 2]` disagree, so `R` has no shape. The first disagreeing row is row 1.

**In Python.** The function `shape_of` performs the check. Unit `ragged`:

```python
import numpy as np

def shape_of(M):
    for i in range(len(M)):
        if len(M[i]) != len(M[0]):
            raise ValueError(f"row {i} has length {len(M[i])}, but row 0 has length {len(M[0])}")
    return (len(M), len(M[0]))

print(shape_of([[1, 2, 3], [4, 5, 6]]))
R = [[1, 2, 3],
     [4, 5]]
print([len(row) for row in R])
try:
    shape_of(R)
except ValueError as err:
    print("ValueError:", err)
try:
    np.array(R)
except ValueError as err:
    print("ValueError:", err)
```

**Line by line.**

- `for i in range(len(M)):` visits every row index.
- `if len(M[i]) != len(M[0]):` compares each row's length with row 0's. `!=` means “is not equal to.”
- `raise ValueError(...)` stops the function and reports an error. The `f"..."` is an **f-string**: Python replaces each `{...}` inside it with the value of the expression in the braces.
- If no row disagrees, `return (len(M), len(M[0]))` gives the shape.
- `[len(row) for row in R]` lists every row length, which is the quickest way to see raggedness.
- `np.array(R)` asks NumPy to build an array from the ragged list. NumPy refuses.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit ragged
```

```text
(2, 3)
[3, 2]
ValueError: row 1 has length 2, but row 0 has length 3
ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (2,) + inhomogeneous part.
```

Read NumPy's message slowly. “The requested array has an inhomogeneous shape after 1 dimensions” means: the first axis is fine (there are 2 rows), but the next axis is not the same size everywhere. **Inhomogeneous** means “not all the same.” “The detected shape was (2,) + inhomogeneous part” says NumPy found 2 rows and then could not settle the column count. ([NumPy 1.24 release notes](https://numpy.org/doc/stable/release/1.24.0-notes.html) [from docs]: a ragged list raises `ValueError` unless you pass `dtype=object`.)

**Common mistake.** Building a matrix row by row in a loop and accidentally appending one entry too few to one row. Catch it early by calling `shape_of` (or `np.array`) on the result before using it.

**Check yourself.** Is `[[1], [2], [3]]` ragged? What is its shape? What about `[[]]`?

<details><summary>Worked solution: open after you try</summary>

`[[1], [2], [3]]` is not ragged: every row has length 1. Its shape is (3, 1): three rows, one column. This is a **column** written as a matrix. `[[]]` is not ragged either: one row of length 0, shape (1, 0). It is an empty matrix, a valid but unusual edge case. The list-transpose loop in 2A.11 has a limitation here: it returns `[]`, which has no rows from which to recover the column count. NumPy retains the shape separately.

</details>

<a id="transpose"></a>
## 2A.11 Transpose: rows become columns

> **Mental model:** Transposing flips the table across its main diagonal. Row i becomes column i. Shape (m, n) becomes (n, m).

**In plain words.** The **transpose** of a matrix turns its rows into columns. The first row becomes the first column, the second row the second column, and so on. Every entry keeps its value; only its address changes. An entry at row $i$, column $j$ moves to row $j$, column $i$. A matrix of shape (m, n) has a transpose of shape (n, m).

**Say it aloud.** $A^\top$ is read “A transpose.” The rule $(A^\top)_{ji}=A_{ij}$ is read “entry j i of A transpose equals entry i j of A.” NumPy's `A.T` is read “A dot T” or “A transpose.” The $\top$ is not a power.

**How to think.**

1. Write the shape of $A$, say (2, 3). The transpose will be (3, 2).
2. Read row 0 of $A$. Write it down as column 0 of the result.
3. Repeat for every row.
4. Check one entry: pick any $A_{ij}$ and find it at position $(j,i)$.

**By hand.** Math 2 §11 uses

$$A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\qquad A^\top=\begin{bmatrix}1&4\\2&5\\3&6\end{bmatrix}.$$

Row 0 of $A$ is (1, 2, 3); it becomes column 0 of $A^\top$. Row 1 is (4, 5, 6); it becomes column 1. Check: Python `A[0][2]` is 3, and `T[2][0]` is also 3.

**In Python.** The loop builds each new row by reading down one old column. Use it with rectangular lists that have at least one row and one column. For 2A.10's `[[]]`, it returns `[]` and loses the intended shape (0, 1). Repeating the loop then fails at `A[0]`. NumPy keeps that shape: `np.array([[]]).T` has shape (0, 1), and transposing again restores (1, 0). Unit `transpose`:

```python
import numpy as np
A = [[1, 2, 3],
     [4, 5, 6]]
rows, cols = len(A), len(A[0])
T = []
for j in range(cols):
    new_row = []
    for i in range(rows):
        new_row.append(A[i][j])
    T.append(new_row)
print(T)
print(np.array(A).T.tolist())
print(np.array(A).reshape(3, 2).tolist())
```

**Line by line.**

- `rows, cols = len(A), len(A[0])` stores both sizes at once: rows is 2, cols is 3.
- The outer loop `for j in range(cols):` makes one new row per old column.
- The inner loop `for i in range(rows):` walks down old column `j`, collecting `A[i][j]`.
- `np.array(A).T` is NumPy's transpose.
- The last line uses `reshape(3, 2)`, which is **not** a transpose. It is here on purpose, as the trap.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit transpose
```

```text
[[1, 4], [2, 5], [3, 6]]
[[1, 4], [2, 5], [3, 6]]
[[1, 2], [3, 4], [5, 6]]
```

**Common mistake.** Using `reshape` instead of transpose because the target shape (3, 2) is the same. `reshape` reads the entries in order, 1, 2, 3, 4, 5, 6, and refills a new table of the requested shape: `[[1, 2], [3, 4], [5, 6]]`. Transpose instead moves each entry to the swapped address: `[[1, 4], [2, 5], [3, 6]]`. Equal shapes do not prove a correct transpose. ([numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) [from docs]) Catch it by checking one entry: $A_{13}=3$ must appear at $(A^\top)_{31}$.

**Check yourself.** Transpose $\begin{bmatrix}1&-1\\0&2\\5&7\end{bmatrix}$ by hand. Give the old and new shapes. What do you get if you transpose twice?

<details><summary>Worked solution: open after you try</summary>

Old shape (3, 2). Columns of the old matrix are (1, 0, 5) and (-1, 2, 7); they become the rows: $\begin{bmatrix}1&0&5\\-1&2&7\end{bmatrix}$, shape (2, 3). Transposing twice swaps each address back, so you get the original matrix: $(A^\top)^\top=A$.

</details>

<a id="matvec"></a>
## 2A.12 Matrix times vector: one dot product per row

> **Mental model:** Slide the vector along each row of the matrix. Each row gives one dot product. The answer has one number per row.

**In plain words.** To multiply a matrix $A$ by a vector $x$, take the dot product of **each row** of $A$ with $x$. Each row gives one number. Stack those numbers into a new vector, one entry per row. So the result has as many entries as $A$ has rows. Each row must be as long as $x$, otherwise its dot product is undefined (2A.4).

**Say it aloud.** $y=Ax$ is read “y equals A times x” or “y equals A x.” The entry rule $y_i=\sum_j A_{ij}x_j$ is read “y sub i equals the sum over j of A sub i j times x sub j”: entry $i$ of the answer is row $i$ of $A$ dotted with $x$. Python `A @ x` is read “A at x” or “A matmul x.”

**How to think.**

1. Does each row of $A$ have as many entries as $x$? (Columns of $A$ = length of $x$.)
2. How many rows does $A$ have? That is the length of the answer.
3. For row 0: write the row above $x$, multiply matching entries, add. That is $y$'s entry 0.
4. Repeat for every row.

**By hand.** Math 2 §9's example: $A=\begin{bmatrix}1&2&0\\-1&0&3\end{bmatrix}$ and $x=(2,-1,4)$. $A$ has 3 columns and $x$ has 3 entries, so the product exists. $A$ has 2 rows, so the answer has 2 entries.

| Row | Row entries | Times $x=(2,-1,4)$ | Products | Sum = entry of $y$ |
|---|---|---|---|---|
| 0 | (1, 2, 0) | 1 × 2, 2 × (-1), 0 × 4 | 2, -2, 0 | 2 + (-2) + 0 = **0** |
| 1 | (-1, 0, 3) | (-1) × 2, 0 × (-1), 3 × 4 | -2, 0, 12 | -2 + 0 + 12 = **10** |

So $Ax=(0,10)$.

**In Python.** Two nested loops: the outer loop picks a row, the inner loop computes that row's dot product. Unit `matvec`:

```python
import numpy as np
A = [[1, 2, 0],
     [-1, 0, 3]]
x = [2, -1, 4]
y = []
for i in range(len(A)):
    total = 0
    for j in range(len(x)):
        total = total + A[i][j] * x[j]
    y.append(total)
print(y)
print((np.array(A) @ np.array(x)).tolist())
```

**Line by line.**

- `for i in range(len(A)):` visits each row index: 0, then 1.
- `total = 0` resets the sum at the **start of each row**. Every row gets its own fresh dot product.
- `for j in range(len(x)):` walks along row `i` and along `x` together.
- `total = total + A[i][j] * x[j]` is multiply-then-add, exactly as in 2A.5.
- `y.append(total)` stores the finished dot product as entry `i` of the answer.
- The last line checks with NumPy's `@`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit matvec
```

```text
[0, 10]
[0, 10]
```

**Common mistake.** Putting `total = 0` **before** the outer loop instead of inside it. Then row 1's sum starts from row 0's total, and the second entry comes out as 0 + 10 = 10 here only by luck (row 0's total happened to be 0). With other numbers the error shows. Catch it by tracing two rows by hand and comparing.

**Check yourself.** Compute $\begin{bmatrix}2&0\\1&-1\\0&3\end{bmatrix}\begin{bmatrix}4\\5\end{bmatrix}$ by hand. How many entries does the answer have, and why?

<details><summary>Worked solution: open after you try</summary>

The matrix has 3 rows and 2 columns; the vector has 2 entries, which matches the columns. The answer has 3 entries, one per row. Row 0: 2 × 4 + 0 × 5 = 8. Row 1: 1 × 4 + (-1) × 5 = -1. Row 2: 0 × 4 + 3 × 5 = 15. Answer $(8,-1,15)$.

</details>

<a id="matvec-error"></a>
## 2A.13 When the shapes do not fit: reading NumPy's error

> **Mental model:** The inner sizes must match. When they do not, NumPy tells you which input, which axis and which two sizes disagree.

**In plain words.** What if $x$ is shorter than the rows of $A$? Then every row's dot product is undefined, and so is $Ax$. Let us make the mistake on purpose, read the real error, and only then state the rule.

**In Python.** $A$ has shape (2, 3), but this `x` has only 2 entries. Predict: does the first `print` run? Does the second? Unit `matvec-error`:

```python
import numpy as np
A = np.array([[1, 2, 0],
              [-1, 0, 3]])
x = np.array([2, -1])
print(A.shape, x.shape)
print(A @ x)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit matvec-error
```

```text
(2, 3) (2,)
Traceback (most recent call last):
  File "<string>", line 6, in <module>
    print(A @ x)
          ~~^~~
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

**Reading the error, piece by piece.** The first line, `(2, 3) (2,)`, printed before the failure: it is our shape check, and it already shows the problem. Then the traceback. Its last line is the message; read it in parts:

| Part of the message | What it means |
|---|---|
| `ValueError: matmul:` | The `@` operation (NumPy calls it `matmul`) received unsuitable values. |
| `Input operand 1` | The **second** input. NumPy counts inputs from zero: operand 0 is `A`, operand 1 is `x`. |
| `has a mismatch in its core dimension 0` | The problem is on axis 0 of `x`, its only axis, the one that holds its 2 entries. |
| `with gufunc signature (n?,k),(k,m?)->(n?,m?)` | NumPy's rule, written in its own letters. The first input has shape (n, k), the second (k, m). The **same letter k** appears in both: those sizes must be equal. The result has shape (n, m). A `?` means that axis may be missing, which is how a one-axis vector is allowed. |
| `(size 2 is different from 3)` | The two sizes that should both be k: `x` has 2, `A` has 3 columns. |

NumPy's letters are only names. In this lesson the same rule is written with $m$ rows, $n$ shared and (in 2A.15) $p$ output columns; NumPy's `n, k, m` are our $m, n, p$. ([Generalized universal function API](https://numpy.org/doc/stable/reference/c-api/generalized-ufuncs.html) [from docs] defines the `?` modifier.)

**The rule, now that you have seen it fail.** A matrix of shape $(m,n)$ times a vector of length $n$ gives a vector of length $m$:

$$(m\times n)\ \text{times}\ (n)\ \longrightarrow\ (m).$$

**Say it aloud.** “m by n times n gives m.” The two inner $n$'s must match, and they disappear. The outer $m$ survives.

**How to think.**

1. Write the shapes side by side: `(2, 3)` and `(3,)`.
2. Compare the **inner** sizes: the last size of $A$ and the size of $x$. Equal? Then the product exists.
3. The answer's length is the **outer** size: the first size of $A$.

**By hand.** $(2,3)$ times $(3)$: inner sizes 3 and 3 match; the answer has length 2, as in 2A.12. $(2,3)$ times $(2)$: inner sizes 3 and 2 differ, so the product is undefined, which is the error above.

**Common mistake.** Matching the vector to the **rows** instead of the columns: “A has 2 rows and x has 2 entries, so it fits.” It does not. Each dot product runs along a row, so the vector must match a row's length, which is the number of columns. Catch it by saying the shapes aloud before computing: “two by three times two: inner three and two differ: stop.”

**Check yourself.** For a matrix of shape (4, 7), which vector lengths can it multiply, and how long is the result? Read the hypothetical message `(size 5 is different from 7)` aloud in plain words.

<details><summary>Worked solution: open after you try</summary>

Only a vector of length 7 (the number of columns). The result has length 4 (the number of rows). The message says: the vector has 5 entries, but the matrix's rows have 7, so the dot products cannot be formed.

</details>

<a id="matmul"></a>
## 2A.14 Matrix times matrix: row i dotted with column j

> **Mental model:** Every entry of the answer is one dot product: the row it sits in, taken from A, dotted with the column it sits in, taken from B.

**In plain words.** To multiply matrix $A$ by matrix $B$, compute a table of dot products. The answer $C=AB$ has one entry for each pair (row $i$ of $A$, column $j$ of $B$). That entry is row $i$ of $A$ dotted with column $j$ of $B$. For the dot product to exist, a row of $A$ must be as long as a column of $B$: columns of $A$ = rows of $B$.

Another way to see it: $AB$ is $A$ times each column of $B$ (2A.12), with the answers placed side by side as columns.

**Say it aloud.** $C=AB$ is read “C equals A B” or “C equals A times B.” The entry rule $C_{ij}=\sum_k A_{ik}B_{kj}$ is read “C sub i j equals the sum over k of A sub i k times B sub k j.” Notice where each letter sits: $i$ picks the row of $A$, $j$ picks the column of $B$, and $k$ runs along both, which is the dot product. Python `A @ B` is read “A at B” or “A matmul B.”

**How to think.**

1. Write both shapes. Is (columns of $A$) = (rows of $B$)? If not, stop.
2. The answer has (rows of $A$) rows and (columns of $B$) columns. Draw the empty answer table.
3. For each empty cell $(i,j)$: take row $i$ of $A$ and column $j$ of $B$, multiply matching entries, add.
4. Fill every cell. Count the cells as you go, so you do not skip one.

**By hand.** Math 2 §10's example:

$$A=\begin{bmatrix}1&2&0\\0&1&-1\end{bmatrix}\ \text{shape }(2,3),\qquad B=\begin{bmatrix}1&0\\0&1\\2&3\end{bmatrix}\ \text{shape }(3,2).$$

Columns of $A$: 3. Rows of $B$: 3. They match. The answer has shape (2, 2): four cells. Column 0 of $B$ is (1, 0, 2); column 1 of $B$ is (0, 1, 3).

| Cell | Row of $A$ | Column of $B$ | Products | Sum |
|---|---|---|---|---|
| `C[0][0]` | (1, 2, 0) | (1, 0, 2) | 1 × 1, 2 × 0, 0 × 2 = 1, 0, 0 | **1** |
| `C[0][1]` | (1, 2, 0) | (0, 1, 3) | 1 × 0, 2 × 1, 0 × 3 = 0, 2, 0 | **2** |
| `C[1][0]` | (0, 1, -1) | (1, 0, 2) | 0 × 1, 1 × 0, (-1) × 2 = 0, 0, -2 | **-2** |
| `C[1][1]` | (0, 1, -1) | (0, 1, 3) | 0 × 0, 1 × 1, (-1) × 3 = 0, 1, -3 | **-2** |

So

$$AB=\begin{bmatrix}1&2\\-2&-2\end{bmatrix}.$$

The figure highlights the second cell: row 0 of $A$ and column 1 of $B$ produce `C[0][1]`.

![Three tables. A, shape (2,3), with row 0 (1, 2, 0) highlighted; B, shape (3,2), with column 1 (0, 1, 3) highlighted; C = A @ B, shape (2,2), with entry C[0][1] = 2 highlighted. The title reads C[0][1] = 1·0 + 2·1 + 0·3 = 2.](figures/math2a_matmul_entry.png)

**In Python.** Three nested loops: row `i`, column `j`, and the position `k` along the dot product. Predict the printed table. Unit `matmul`:

```python
import numpy as np
A = [[1, 2, 0],
     [0, 1, -1]]
B = [[1, 0],
     [0, 1],
     [2, 3]]
m, n, p = len(A), len(B), len(B[0])
C = []
for i in range(m):
    row = []
    for j in range(p):
        total = 0
        for k in range(n):
            total = total + A[i][k] * B[k][j]
        row.append(total)
    C.append(row)
print(C)
print((np.array(A) @ np.array(B)).tolist())
```

**Line by line.**

- `m, n, p = len(A), len(B), len(B[0])`: `m` is the rows of `A` (2), `n` the shared size (rows of `B`, 3), `p` the columns of `B` (2).
- `for i in range(m):` picks a row of the answer. `row = []` starts that row.
- `for j in range(p):` picks a column of the answer. `total = 0` starts a fresh dot product for cell `(i, j)`.
- `for k in range(n):` walks along row `i` of `A` and down column `j` of `B` together. `A[i][k]` moves along the row; `B[k][j]` moves down the column.
- `row.append(total)` stores the finished cell; `C.append(row)` stores the finished row.
- The last line checks with NumPy.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit matmul
```

```text
[[1, 2], [-2, -2]]
[[1, 2], [-2, -2]]
```

The loop result and NumPy agree with the hand table.

**Common mistake.** Writing `B[j][k]` instead of `B[k][j]`. That walks along a row of `B` instead of down a column. With these shapes it crashes with `IndexError: list index out of range`, because row `B[0]` has no index 2. With square matrices it runs and silently gives wrong numbers. Catch it with the phrase “k is shared: `A[i][k]`, `B[k][j]`”: the shared letter sits on the inside, next to itself.

**Check yourself.** Compute $\begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}5\\6\end{bmatrix}$ and then $\begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}5&0\\6&1\end{bmatrix}$ by hand. Write out every entry.

<details><summary>Worked solution: open after you try</summary>

First, a (2, 2) times a (2, 1) column gives shape (2, 1): row 0: 1 × 5 + 2 × 6 = 17; row 1: 3 × 5 + 4 × 6 = 39. Answer $\begin{bmatrix}17\\39\end{bmatrix}$.
Second, (2, 2) times (2, 2) gives (2, 2). Column 0 of $B$ is (5, 6), column 1 is (0, 1).
`C[0][0]` = 1 × 5 + 2 × 6 = 17. `C[0][1]` = 1 × 0 + 2 × 1 = 2. `C[1][0]` = 3 × 5 + 4 × 6 = 39. `C[1][1]` = 3 × 0 + 4 × 1 = 4.
Answer $\begin{bmatrix}17&2\\39&4\end{bmatrix}$. Its first column repeats the first calculation, because column 0 of $AB$ is $A$ times column 0 of $B$.

</details>

<a id="shapes"></a>
## 2A.15 The shape rule and a shape check before you compute

> **Mental model:** Write the two shapes side by side. The inner pair must match and cancels. The outer pair is the answer's shape.

**In plain words.** A matrix of shape $(m,n)$ times a matrix of shape $(n,p)$ gives a matrix of shape $(m,p)$. The shared size $n$ must match, and it disappears, because each dot product adds up $n$ products into one number. This is the same rule as 2A.13, with $p$ columns instead of one vector. Make it a habit to check shapes **before** computing anything.

[Math 2 §10](00_math_foundations_2_linear_algebra.md#matmul) writes the same rule with the shared size called $k$: $(m\times k)(k\times n)=(m\times n)$. The letters are names; the rule is identical.

**Say it aloud.** $(m\times n)(n\times p)=(m\times p)$ is read “m by n times n by p gives m by p.” A spoken shape check sounds like: “two by three times three by two: inner threes match: result two by two.”

**How to think.**

1. Write the shapes next to each other: `(2, 3) @ (3, 2)`.
2. Circle the two inner numbers. Equal? Continue. Different? Stop; the product is undefined.
3. Cross out the inner pair. The outer pair is the result shape.

**By hand.**

| Left shape | Right shape | Inner sizes | Result |
|---|---|---|---|
| (2, 3) | (3, 2) | 3 and 3: match | (2, 2) |
| (3, 2) | (2, 3) | 2 and 2: match | (3, 3) |
| (5, 3) | (3, 7) | 3 and 3: match | (5, 7) |
| (2, 3) | (2, 3) | 3 and 2: differ | undefined |

The second row is the same two matrices as 2A.14 in the other order: $BA$ exists but has shape (3, 3), not (2, 2).

**In Python.** `matmul_shape` performs the check without computing any entries. Unit `shapes`:

The last example uses `np.ones((2, 3))`: “make an array with two rows and three columns, filled with ones.” The inner tuple `(2, 3)` supplies the shape; the outer parentheses call the function.

```python
import numpy as np

def matmul_shape(a_shape, b_shape):
    m, n = a_shape
    n2, p = b_shape
    if n != n2:
        raise ValueError(f"inner sizes differ: {a_shape} @ {b_shape} needs {n} == {n2}")
    return (m, p)

print(matmul_shape((2, 3), (3, 2)))
print(matmul_shape((3, 2), (2, 3)))
print(matmul_shape((5, 3), (3, 7)))
try:
    matmul_shape((2, 3), (2, 3))
except ValueError as err:
    print("ValueError:", err)
try:
    np.ones((2, 3)) @ np.ones((2, 3))
except ValueError as err:
    print("ValueError:", err)
```

**Line by line.**

- `m, n = a_shape` unpacks the left shape into its two sizes; `n2, p = b_shape` does the same for the right.
- `if n != n2:` compares the inner sizes and raises a readable error if they differ.
- `return (m, p)` gives the outer sizes.
- The last `try` asks NumPy to multiply two (2, 3) matrices and prints its message, which uses the same signature as in 2A.13.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit shapes
```

```text
(2, 2)
(3, 3)
(5, 7)
ValueError: inner sizes differ: (2, 3) @ (2, 3) needs 3 == 2
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

**Common mistake.** Computing first and looking at shapes only after an error. For large arrays the error may come late, or, with square matrices, never: a (3, 3) times (3, 3) always runs, even if you meant to transpose one of them. Catch it with the habit: write the shapes in a comment above every `@` line, as Math 2 does (`# (2,3) @ (3,2) -> (2,2)`).

**Check yourself.** Give the result shape or say “undefined”: (4, 1) @ (1, 4); (1, 4) @ (4, 1); (3, 5) @ (3, 5); (3, 5) @ (5, 3) @ (3, 2).

<details><summary>Worked solution: open after you try</summary>

(4, 1) @ (1, 4): inner 1 and 1 match, result (4, 4). (1, 4) @ (4, 1): inner 4 and 4 match, result (1, 1), a single number in a table; that is a dot product. (3, 5) @ (3, 5): inner 5 and 3 differ, undefined. The chain: (3, 5) @ (5, 3) is (3, 3); then (3, 3) @ (3, 2) is (3, 2).

</details>

<a id="order"></a>
## 2A.16 Order matters: AB is usually not BA

> **Mental model:** With numbers, 2 × 3 = 3 × 2. With matrices, swapping the order usually changes the answer, and sometimes even its shape.

**In plain words.** For ordinary numbers, the order of multiplication does not matter. For matrices it does. $AB$ uses the rows of $A$ and the columns of $B$; $BA$ uses the rows of $B$ and the columns of $A$. These are different dot products, so the results usually differ. When the shapes are not square, $BA$ may have a different shape, as in 2A.15, or may not exist at all.

**Say it aloud.** “A B is not equal to B A in general.” “Matrix multiplication is not commutative.” **Commutative** means “order does not matter.”

**How to think.**

1. Check whether both orders are even defined, using the shape rule.
2. If both are defined, compute both. Do not assume they agree.
3. Remember which matrix is on the left. In $AB$, the rows come from $A$.

**By hand.** Take $A=\begin{bmatrix}1&2\\3&4\end{bmatrix}$ and $B=\begin{bmatrix}0&1\\1&0\end{bmatrix}$.

$AB$: row 0 of $A$ is (1, 2). With column 0 of $B$, (0, 1): 1 × 0 + 2 × 1 = 2. With column 1, (1, 0): 1 × 1 + 2 × 0 = 1. Row 1 of $A$ is (3, 4): 3 × 0 + 4 × 1 = 4 and 3 × 1 + 4 × 0 = 3. So $AB=\begin{bmatrix}2&1\\4&3\end{bmatrix}$: $A$ with its **columns** swapped.

$BA$: row 0 of $B$ is (0, 1). With column 0 of $A$, (1, 3): 0 × 1 + 1 × 3 = 3. With column 1, (2, 4): 0 × 2 + 1 × 4 = 4. Row 1 of $B$ is (1, 0): 1 × 1 + 0 × 3 = 1 and 1 × 2 + 0 × 4 = 2. So $BA=\begin{bmatrix}3&4\\1&2\end{bmatrix}$: $A$ with its **rows** swapped.

**In Python.** Unit `order`:

```python
import numpy as np
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[0, 1],
              [1, 0]])
print((A @ B).tolist())
print((B @ A).tolist())
print(np.array_equal(A @ B, B @ A))
```

`np.array_equal(X, Y)` returns `True` only when two arrays have the same shape and every entry is equal.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit order
```

```text
[[2, 1], [4, 3]]
[[3, 4], [1, 2]]
False
```

**Common mistake.** Rewriting $AB$ as $BA$ during algebra “because multiplication commutes.” Catch it by keeping the left-to-right order of every product exactly as written. Order does **not** matter for grouping, though: $(AB)C=A(BC)$ (Math 2 §10 proves it; Sources 14 and 15 state it as a theorem). The 🔬 Do block below shows that the grouping can still change the amount of work.

**Check yourself.** Can you find two different 2 × 2 matrices whose product is the same in both orders?

<details><summary>Worked solution: open after you try</summary>

Yes. Any matrix and the identity matrix (2A.18): $AI=IA=A$. Another example: two diagonal matrices, such as $\begin{bmatrix}2&0\\0&3\end{bmatrix}$ and $\begin{bmatrix}5&0\\0&7\end{bmatrix}$; both orders give $\begin{bmatrix}10&0\\0&21\end{bmatrix}$. Some pairs commute; the point is that you cannot assume it.

</details>

<a id="star"></a>
## 2A.17 `*` is not matrix multiplication

> **Mental model:** In NumPy, `@` is the table of dot products. `*` multiplies box by box, like vector addition but with times.

**In plain words.** On NumPy arrays, `*` multiplies **matching entries**: entry $(i,j)$ of `A * B` is `A[i, j] * B[i, j]`. This is called **element-wise** multiplication (Math 2 writes it $A\odot B$). It is a different operation from matrix multiplication `A @ B`. ([numpy.multiply](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html) [from docs]) Both run without error on two square matrices of the same shape, so the wrong one is easy to use by accident.

**Say it aloud.** `A * B` is read “A times B, element-wise.” `A @ B` is read “A matmul B.” $A\odot B$ is read “A Hadamard B” or “A element-wise times B.”

**How to think.**

1. Do I want a table of dot products (rows with columns)? Use `@`.
2. Do I want each entry scaled by its partner at the same address? Use `*`.
3. Check shapes: `*` needs the same shape (or broadcastable, 2A.19); `@` needs matching inner sizes.

**By hand.** Same $A$ and $B$ as 2A.16. Element-wise: 1 × 0 = 0, 2 × 1 = 2, 3 × 1 = 3, 4 × 0 = 0, so `A * B` is $\begin{bmatrix}0&2\\3&0\end{bmatrix}$. Matrix product (from 2A.16): $\begin{bmatrix}2&1\\4&3\end{bmatrix}$. Different.

**In Python.** Predict all four lines. The last one is about plain lists. Unit `star`:

```python
import numpy as np
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[0, 1],
              [1, 0]])
print((A * B).tolist())
print((A @ B).tolist())
try:
    np.ones((2, 3)) * np.ones((3, 2))
except ValueError as err:
    print("ValueError:", str(err).strip())
print([1, 2] * 2)
```

**Line by line.**

- `A * B` multiplies matching entries.
- `A @ B` is the matrix product.
- `np.ones((2, 3)) * np.ones((3, 2))` tries element-wise multiplication of shapes (2, 3) and (3, 2). There are no matching addresses, so NumPy refuses. `np.ones(shape)` makes an array of that shape filled with 1.0.
- `[1, 2] * 2` is a plain Python list times a number. For lists, `*` means **repeat**. It does not scale.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit star
```

```text
[[0, 2], [3, 0]]
[[2, 1], [4, 3]]
ValueError: operands could not be broadcast together with shapes (2,3) (3,2)
[1, 2, 1, 2]
```

**Common mistake.** Writing `W * x` for a layer's weights times its input. With a (2, 2) weight and a (2,) input, NumPy even runs it (by broadcasting) and returns a (2, 2) table of unsummed products instead of a length-2 vector. Catch it by checking the result's shape: $Wx$ for a (2, 2) matrix must have shape (2,).

**Check yourself.** For $P=\begin{bmatrix}1&0\\0&2\end{bmatrix}$ and $Q=\begin{bmatrix}3&4\\5&6\end{bmatrix}$, compute `P * Q` and `P @ Q` by hand.

<details><summary>Worked solution: open after you try</summary>

Element-wise: 1 × 3 = 3, 0 × 4 = 0, 0 × 5 = 0, 2 × 6 = 12, so `P * Q` = $\begin{bmatrix}3&0\\0&12\end{bmatrix}$. Matrix product: row (1, 0) with columns (3, 5) and (4, 6) gives 3 and 4; row (0, 2) gives 0 × 3 + 2 × 5 = 10 and 0 × 4 + 2 × 6 = 12. So `P @ Q` = $\begin{bmatrix}3&4\\10&12\end{bmatrix}$: row 1 of $Q$ doubled.

</details>

<a id="identity"></a>
## 2A.18 The identity matrix

> **Mental model:** The identity matrix is the “times one” of matrices: multiplying by it changes nothing.

**In plain words.** The **identity matrix** $I_n$ is the square $n\times n$ matrix with 1 on the **main diagonal** (the entries whose row index equals their column index: top-left to bottom-right) and 0 everywhere else. Multiplying a matrix or vector by the right-sized identity returns it unchanged, just as multiplying a number by 1 does. For a matrix of shape $(m,n)$, the identity on the left must be $I_m$ and the identity on the right must be $I_n$, so that the shapes fit.

**Say it aloud.** $I_3$ is read “I three” or “the three by three identity.” $I_mA=A=AI_n$ is read “I m times A equals A equals A times I n.” Python `np.eye(3)` is read “N P eye three”; “eye” sounds like “I.”

**How to think.**

1. Which size do I need? On the left of $A$: the number of rows of $A$. On the right: the number of columns.
2. Fill the diagonal (row index = column index) with 1, everything else with 0.
3. Why it works: in row $i$ of $I$, only position $i$ is 1. So row $i$ of $I$ dotted with any column picks out that column's entry $i$ and ignores the rest.

**By hand.** $I_2A$ for $A=\begin{bmatrix}1&2&0\\-1&0&3\end{bmatrix}$. Row 0 of $I_2$ is (1, 0). With column 0 of $A$, (1, -1): 1 × 1 + 0 × (-1) = 1. With column 1, (2, 0): 1 × 2 + 0 × 0 = 2. With column 2, (0, 3): 0. Row 0 of the result is (1, 2, 0), row 0 of $A$ again. Row 1 of $I_2$ is (0, 1) and picks out the second entries: (-1, 0, 3). So $I_2A=A$.

**In Python.** We build $I_3$ with loops, then compare with NumPy. Unit `identity`:

```python
import numpy as np
n = 3
I = []
for i in range(n):
    row = []
    for j in range(n):
        if i == j:
            row.append(1)
        else:
            row.append(0)
    I.append(row)
print(I)
print(np.eye(3, dtype=int).tolist())
A = np.array([[1, 2, 0],
              [-1, 0, 3]])
print((np.eye(2, dtype=int) @ A).tolist())
print((A @ np.eye(3, dtype=int)).tolist())
```

**Line by line.**

- The double loop visits every cell `(i, j)`. `if i == j:` tests for the diagonal. `==` means “is equal to” (one `=` stores; two compare).
- `np.eye(3, dtype=int)` builds the same matrix. `dtype=int` asks for whole numbers so it prints `1` rather than `1.0`.
- `np.eye(2, dtype=int) @ A` uses $I_2$ on the left of the (2, 3) matrix; `A @ np.eye(3, dtype=int)` uses $I_3$ on the right.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit identity
```

```text
[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
[[1, 2, 0], [-1, 0, 3]]
[[1, 2, 0], [-1, 0, 3]]
```

**Common mistake.** Using an all-ones matrix instead of the identity. $\begin{bmatrix}1&1\\1&1\end{bmatrix}$ times a vector $(a,b)$ gives $(a+b,a+b)$, not $(a,b)$. A second mistake: using the same size on both sides of a rectangular matrix. For a (2, 3) matrix, `A @ np.eye(2)` raises the shape error from 2A.15.

**Check yourself.** Write $I_4$. What is $I_4$ times the vector $(9,8,7,6)$? Which identity can multiply a (4, 2) matrix on the right?

<details><summary>Worked solution: open after you try</summary>

$I_4$ has rows (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1). Each row picks out one entry, so $I_4(9,8,7,6)=(9,8,7,6)$. On the right of a (4, 2) matrix the inner size must be 2, so the identity is $I_2$: (4, 2) @ (2, 2) gives (4, 2).

</details>

<a id="broadcast"></a>
## 2A.19 Broadcasting: adding one bias to every row

> **Mental model:** Broadcasting copies a smaller array along a missing axis so the shapes line up. It is a convenience for repeating, not a new kind of maths.

**In plain words.** Often we want to add the **same** vector to every row of a matrix. For example, a neural-network layer adds one bias number per output feature to every example. With loops you add the vector to each row in turn. NumPy does this automatically when the vector's length matches the number of columns. This automatic repetition is called **broadcasting**. NumPy lines the shapes up **from the right**. A missing axis counts as size 1. A size-1 axis is stretched (copied) to match the other array. If two aligned sizes are different and neither is 1, NumPy raises the error from 2A.4. ([Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) [from docs])

**Say it aloud.** “X is two by three, b has length three; X plus b is two by three: b is added to every row.” In shape notation: “(2, 3) plus (3,) gives (2, 3).”

**How to think.**

1. Write both shapes, right-aligned:

   ```text
   X:  (2, 3)
   b:     (3,)
   ```

2. Compare from the right. 3 and 3: equal, fine. Next: 2 and nothing. Nothing counts as 1, and 1 stretches to 2.
3. So b is copied to each of the 2 rows, and the result has shape (2, 3).
4. Ask: is this the repetition I meant? (Here, one bias per column, shared by every row: yes.)

**By hand.** $X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}$, $b=(10,20,30)$. Row 0: (1 + 10, 2 + 20, 3 + 30) = (11, 22, 33). Row 1: (4 + 10, 5 + 20, 6 + 30) = (14, 25, 36).

**In Python.** Loop first, then NumPy, then a surprise. Unit `broadcast`:

```python
import numpy as np
X = [[1, 2, 3],
     [4, 5, 6]]
b = [10, 20, 30]
out = []
for row in X:
    out.append([x + c for x, c in zip(row, b)])
print(out)
Xa = np.array(X)
ba = np.array(b)
print(Xa.shape, ba.shape, (Xa + ba).shape)
print((Xa + ba).tolist())
col = np.array([[1], [2], [3]])
print(col.shape, ba.shape, (col + ba).shape)
print((col + ba).tolist())
```

**Line by line.**

- `for row in X:` visits each row; the comprehension adds `b` to that row entry by entry.
- `Xa + ba` is the NumPy version. The printed shapes `(2, 3) (3,) (2, 3)` say it aloud for us.
- `col` has shape (3, 1): three rows, one column. Adding a length-3 `ba` to it aligns (3, 1) with (3,) from the right: 1 against 3, so the column is stretched to 3 columns; then 3 against nothing, so `ba` is copied down 3 rows. The result is a (3, 3) table. Its scalar entry at row `i`, column `j` is `col[i, 0] + ba[j]`. `col[i]` alone selects a whole one-entry row, an array of shape `(1,)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit broadcast
```

```text
[[11, 22, 33], [14, 25, 36]]
(2, 3) (3,) (2, 3)
[[11, 22, 33], [14, 25, 36]]
(3, 1) (3,) (3, 3)
[[11, 21, 31], [12, 22, 32], [13, 23, 33]]
```

**Common mistake.** The surprise above. You hold a column (3, 1) and a vector (3,), you meant “add matching entries,” and NumPy quietly builds a (3, 3) table instead of raising an error. Math 2 §2 warns about exactly this. Catch it by printing shapes before and after any addition of arrays with different shapes. If the result shape is not what you said aloud, stop.

**Check yourself.** Predict the shape, or say “error”: (4, 3) + (3,); (4, 3) + (4,); (4, 3) + (4, 1).

<details><summary>Worked solution: open after you try</summary>

(4, 3) + (3,): right sizes 3 and 3 match; the vector is copied to 4 rows; result (4, 3). (4, 3) + (4,): right sizes 3 and 4 differ and neither is 1: error. (4, 3) + (4, 1): right sizes 3 and 1, so the column stretches to 3 columns; left sizes 4 and 4 match; result (4, 3), each row gets its own number added. That is how to add a per-row value, the case the second shape got wrong.

</details>

<a id="count"></a>
## 2A.20 Counting multiplications

> **Mental model:** The answer has m × p cells, and each cell is a dot product with n multiplications. Total: m · n · p.

**In plain words.** How much work is a matrix product? Count the scalar multiplications the three loops perform. The innermost loop runs $n$ times for each cell. There are $m\times p$ cells. So the total is $m\cdot n\cdot p$ multiplications. We measure it by putting a counter inside the innermost loop and adding 1 each time it multiplies. Matrix times vector is the special case $p=1$: $m\cdot n$ multiplications.

Math 2 §10 counts **floating-point operations** instead: each multiply and each add, giving the conventional $2mnk$ in its letters (Boyd and Vandenberghe §10.1 count $2mnp$ the same way; Source 15). Here we count multiplications only, to keep one number per product.

**Say it aloud.** “An m by n times n by p product costs m times n times p multiplications.” For our example: “two by three times three by two costs two times three times two, twelve multiplications.”

**How to think.**

1. Write the shapes and check the inner sizes match.
2. The number of cells in the answer is $m\times p$.
3. Each cell costs $n$ multiplications (one per pair in its dot product).
4. Multiply: $m\times p\times n$.

**By hand.** For 2A.14's $(2,3)(3,2)$ product: cells $2\times2=4$; each costs 3 multiplications (the tables in 2A.14 show three products per cell); total $4\times3=12$. For 2A.12's matrix times vector, treat $x$ as a $(3,1)$ column: $2\times3\times1=6$.

**In Python.** Unit `count`:

```python
def matmul_counting(A, B):
    m, n, p = len(A), len(B), len(B[0])
    count = 0
    C = []
    for i in range(m):
        row = []
        for j in range(p):
            total = 0
            for k in range(n):
                total = total + A[i][k] * B[k][j]
                count = count + 1
            row.append(total)
        C.append(row)
    return C, count

A = [[1, 2, 0],
     [0, 1, -1]]
B = [[1, 0],
     [0, 1],
     [2, 3]]
C, count = matmul_counting(A, B)
print(C, count, 2 * 3 * 2)
x_as_column = [[2], [-1], [4]]
print(matmul_counting([[1, 2, 0], [-1, 0, 3]], x_as_column))
```

**Line by line.**

- `matmul_counting` is the three-loop code from 2A.14, packaged as a function that also returns `count`.
- `count = count + 1` sits **inside** the innermost loop, right after the multiplication, so it counts each multiplication exactly once.
- `print(C, count, 2 * 3 * 2)` prints the product, the measured count and the predicted count side by side.
- `x_as_column` writes the vector $(2,-1,4)$ as a (3, 1) matrix so the same function can do matrix times vector. A function that returns two things returns them as a tuple, so the last line prints `(C, count)`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit count
```

```text
[[1, 2], [-2, -2]] 12 12
([[0], [10]], 6)
```

The measured counts, 12 and 6, equal the predictions $2\cdot3\cdot2$ and $2\cdot3\cdot1$.

**Common mistake.** Putting the counter in the middle loop. Then it counts cells ($m\cdot p$), not multiplications. Catch it by testing on a case where you know the answer, such as $(1,4)(4,1)$, a single dot product of length 4: the count must be 4, not 1.

**Check yourself.** How many multiplications does a $(10,20)$ by $(20,30)$ product cost? If you double every size, by what factor does the count grow?

<details><summary>Worked solution: open after you try</summary>

$10\times20\times30=6000$. Doubling every size gives $20\times40\times60=48000$, which is $2\times2\times2=8$ times as many. Each of the three sizes contributes one factor of 2.

</details>

<a id="do"></a>
## 🔬 Do: predict the cost of a product before you count it

**Question.** Does the formula $m\cdot n\cdot p$ predict the counted multiplications for shapes you have not traced? And does the **order** or **grouping** of the same matrices change the work, even when it cannot change the result?

**Prediction.** Before you run anything, write in `work/day0/math_foundations_2a_lists_to_matrix_multiplication/log.md`:

- the count for $(2,3)\,@\,(3,2)$ and for $(3,2)\,@\,(2,3)$, and whether they are equal;
- the counts for $(1,4)\,@\,(4,1)$ and $(4,1)\,@\,(1,4)$;
- for $A$ of shape (2, 3), $B$ of shape (3, 2) and $C$ of shape (2, 3): the total count for $(AB)C$ and for $A(BC)$, and whether the two results are equal.

`Prediction: ____` (write it in your log before continuing). Your hypothesis is the formula itself: counted = $m\cdot n\cdot p$ for every shape.

**Design.** The variable is the pair of shapes. The metric is the number of scalar multiplications counted inside the innermost loop, compared with $m\cdot n\cdot p$. A second metric checks correctness: the loop result must equal NumPy's `@`. The matrix entries are random integers from -3 to 3 drawn with fixed seeds (`np.random.default_rng(seed)`, seeds set in the script), so every run prints the same table. The count does not depend on the entries at all, so there is no run-to-run variance and no error bar to report. The variance source that matters is the choice of shapes. Change it with `--shape M N P`.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --experiment
```

```text
A shape  B shape   counted  m*n*p  result matches numpy
(2, 3)   (3, 2)         12     12  True
(3, 2)   (2, 3)         18     18  True
(1, 4)   (4, 1)          4      4  True
(4, 1)   (1, 4)         16     16  True
(4, 6)   (6, 4)         96     96  True
(8, 12)  (12, 8)       768    768  True
chain A(2,3) B(3,2) C(2,3): (AB)C counted 24, A(BC) counted 36, same result True
```

Then try a shape of your own, for example:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --experiment --shape 3 5 2
```

```text
A shape  B shape   counted  m*n*p  result matches numpy
(3, 5)   (5, 2)         30     30  True
chain A(2,3) B(3,2) C(2,3): (AB)C counted 24, A(BC) counted 36, same result True
```

**Results table.** Copy this into your notes and fill in your predictions next to the measured counts:

| Product | Your prediction | Counted | $m\cdot n\cdot p$ |
|---|---|---|---|
| (2, 3) @ (3, 2) | | | |
| (3, 2) @ (2, 3) | | | |
| (AB)C | | | |
| A(BC) | | | |

**Analysis questions.**

1. $(2,3)\,@\,(3,2)$ and $(3,2)\,@\,(2,3)$ use the same two shapes in opposite orders. Why do they cost 12 and 18? (Hint: which sizes become the answer's shape, and which size is summed?)
2. $(1,4)\,@\,(4,1)$ costs 4 and $(4,1)\,@\,(1,4)$ costs 16. Which one is a dot product, and what is the other one?
3. $(AB)C$ and $A(BC)$ give the same matrix but cost 24 and 36. Write each grouping's two steps with their shapes and costs, and check that they add up.

**What would change your mind.** One shape whose counted value differs from $m\cdot n\cdot p$ would falsify the formula, at least for this loop. Check first that the counter sits in the innermost loop. A `False` in the last column would mean the loop code is wrong, and its count would then be meaningless. If $(AB)C$ and $A(BC)$ gave different matrices, the grouping law of Math 2 §10 would be contradicted: suspect your code before the law.

**What this does not show.** Counting multiplications is not timing. Real libraries reorder and parallelise this work, and memory traffic also costs time. [Math 2's 🔬 Do block](00_math_foundations_2_linear_algebra.md#do) measures seconds and tests a timing model. Faster-than-$mnp$ algorithms also exist (Strassen, 1969; Source 16); this count describes the three-loop method only.

<a id="linear"></a>
## 2A.21 Where this shows up later: a linear layer

> **Mental model:** A linear layer is matrix times vector, plus a bias. A batch of inputs is matrix times matrix, plus a broadcast bias.

**In plain words.** A **linear layer** is the most common building block in a neural network. It takes an input vector $x$, multiplies it by a **weight matrix** $W$, and adds a **bias vector** $b$: $y=Wx+b$. Each output entry is one row of $W$ dotted with $x$, plus one bias number: 2A.12 and 2A.3 together. The weights and biases are numbers the network learns; here we set them by hand. PyTorch's `torch.nn.Linear(3, 2)` is a layer with 3 input features and 2 output features. It stores $W$ with shape (2, 3), one row per output. **[from docs]** The [torch.nn.Linear documentation](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html) writes the computation as $y = xA^\top + b$, with weight shape (out_features, in_features).

**Say it aloud.** $y=Wx+b$ is read “y equals W x plus b.” Shapes: “W is two by three, x has length three, W x has length two, b has length two, so y has length two.”

**How to think.**

1. Shapes first: $W$ is (2, 3), $x$ is (3,). Inner threes match; $Wx$ has length 2. $b$ has length 2, so the addition is defined.
2. Each output entry: row $i$ of $W$ dotted with $x$, then add $b_i$.
3. Check against the library with the same numbers loaded in.

**By hand.** $W=\begin{bmatrix}0.5&-1&2\\1&0&-0.5\end{bmatrix}$, $x=(2,1,3)$, $b=(0.5,-1)$.

| Output | Row of $W$ | Products with $x=(2,1,3)$ | Dot product | Plus bias | $y_i$ |
|---|---|---|---|---|---|
| 0 | (0.5, -1, 2) | 1, -1, 6 | 6 | 6 + 0.5 | **6.5** |
| 1 | (1, 0, -0.5) | 2, 0, -1.5 | 0.5 | 0.5 + (-1) | **-0.5** |

So $y=(6.5,-0.5)$.

**In Python.** Loops by hand, then `torch.nn.Linear` with the same weights. Unit `linear`:

```python
import torch
W = [[0.5, -1.0, 2.0],
     [1.0, 0.0, -0.5]]
b = [0.5, -1.0]
x = [2.0, 1.0, 3.0]
y = []
for i in range(len(W)):
    total = 0.0
    for j in range(len(x)):
        total = total + W[i][j] * x[j]
    y.append(total + b[i])
print(y)
layer = torch.nn.Linear(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W))
    layer.bias.copy_(torch.tensor(b))
print(layer.weight.shape, layer.bias.shape)
print(layer(torch.tensor(x)).tolist())
```

**Line by line.**

- The double loop is 2A.12's matrix times vector, with `+ b[i]` added at the end of each row.
- `torch.nn.Linear(3, 2)` makes a layer with random starting weights.
- `with torch.no_grad():` tells PyTorch not to record these assignments for learning; we are only setting values.
- `layer.weight.copy_(torch.tensor(W))` copies our numbers into the layer's weight; the trailing `_` means “change in place.” The same is done for the bias.
- `layer.weight.shape` confirms (2, 3): out by in.
- `layer(torch.tensor(x))` runs the layer on `x`; `.tolist()` converts the result to a plain list.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit linear
```

```text
[6.5, -0.5]
torch.Size([2, 3]) torch.Size([2])
[6.5, -0.5]
```

**A batch of inputs.** Networks process many inputs at once. Stack them as the **rows** of a matrix $X$: four inputs with three features each give $X$ of shape (4, 3). Each row needs $W$ times that row. The rows of $X$ are inputs, and $W$ expects a column, so we multiply by the transpose: $XW^\top+b$. Shapes, aloud: “four by three times three by two gives four by two; plus a length-two bias, broadcast to every row, gives four by two.” Row $r$ of the answer is exactly $Wx+b$ for input $r$. The first input is the $x$ above, so the first output row must be (6.5, -0.5).

**In Python.** Unit `batch`:

A **tensor** is PyTorch's array of numbers. Its **dtype** is the numeric storage type of each entry. `dtype=torch.float32` asks for floating-point numbers stored with 32 bits per entry. ([Tensor attributes](https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch.dtype) [from docs]) Here NumPy creates `W`, `b` and `X` as `float64` arrays, while the new layer stores its weights as `torch.float32`. `torch.tensor(X)` alone preserves NumPy's `float64` type, which this layer cannot multiply with its `float32` weights. The explicit dtype converts the arrays to the layer's type. It changes storage, not shape.

```python
import numpy as np
import torch
W = np.array([[0.5, -1.0, 2.0],
              [1.0, 0.0, -0.5]])
b = np.array([0.5, -1.0])
X = np.array([[2.0, 1.0, 3.0],
              [1.0, 0.0, 0.0],
              [0.0, 2.0, -2.0],
              [1.0, 1.0, 1.0]])
print(X.shape, W.T.shape, (X @ W.T).shape)
Y = X @ W.T + b
print(Y.tolist())
for row in X:
    print((W @ row + b).tolist())
layer = torch.nn.Linear(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W, dtype=torch.float32))
    layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
print(layer(torch.tensor(X, dtype=torch.float32)).tolist())
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit batch
```

```text
(4, 3) (3, 2) (4, 2)
[[6.5, -0.5], [1.0, 0.0], [-5.5, 0.0], [2.0, -0.5]]
[6.5, -0.5]
[1.0, 0.0]
[-5.5, 0.0]
[2.0, -0.5]
[[6.5, -0.5], [1.0, 0.0], [-5.5, 0.0], [2.0, -0.5]]
```

The batched result, the row-by-row loop and PyTorch agree. Row 0 matches the hand table.

**Common mistake.** Writing `X @ W` instead of `X @ W.T`. With $X$ of shape (4, 3) and $W$ of shape (2, 3), the inner sizes 3 and 2 differ, and NumPy raises the 2A.15 error. That is a lucky case. If $W$ were square, the wrong version would run and silently use columns of $W$ where rows were meant. Catch it by writing the shapes aloud and remembering that PyTorch stores the weight as (out, in).

**Check yourself.** By hand, compute the layer's output for the input $(0,0,0)$, and for $(1,1,1)$. Which part of the layer do you see in the first answer?

<details><summary>Worked solution: open after you try</summary>

For $(0,0,0)$ every product is 0, so $Wx=(0,0)$ and $y=b=(0.5,-1)$: you see the bias alone. For $(1,1,1)$, each dot product is the row sum: 0.5 - 1 + 2 = 1.5 and 1 + 0 - 0.5 = 0.5. Add the bias: $(2.0,-0.5)$. That is the fourth row of the batch output above.

</details>

<a id="attention"></a>
## 2A.22 Where this shows up later: attention scores

> **Mental model:** An attention score table is a table of dot products: row i is query i, column j is key j.

**In plain words.** In a Transformer, each position in a sentence produces a **query** vector (what it is looking for) and a **key** vector (what it offers). Chapter 6 explains where they come from. The model compares every query with every key by a dot product: a larger score means a better match. With the queries stacked as the rows of $Q$ and the keys as the rows of $K$, the whole table of scores is one matrix product, $QK^\top$. The transpose turns the key rows into columns, so that row $i$ of $Q$ meets column $j$ of $K^\top$, which is key $j$. The real attention formula then divides the scores by $\sqrt{d_k}$ and applies softmax (Vaswani et al., 2017, §3.2.1, Equation 1; Source 12; [Math 2 §27](00_math_foundations_2_linear_algebra.md#contractions), [Chapter 6](06_attention_intuition.md)); this section stops at the scores.

**Say it aloud.** $S=QK^\top$ is read “S equals Q K transpose.” Shapes: “Q is three by two, K transpose is two by three, so S is three by three.” Reading the table: “row i is query i, column j is key j; S i j is query i dotted with key j.”

**How to think.**

1. Shapes: $Q$ (3, 2), $K$ (3, 2), $K^\top$ (2, 3). Inner twos match. $S$ is (3, 3).
2. Each cell $(i,j)$ is query $i$ dotted with key $j$. Nine cells, nine dot products, each of length $d_k=2$.
3. Read the table by rows: each row tells one query how well each key matches it.

**By hand.** Queries: $q_0=(1,0)$, $q_1=(0,1)$, $q_2=(1,1)$. Keys: $k_0=(1,0)$, $k_1=(1,1)$, $k_2=(-1,2)$. (We index from zero, as in Python.)

| | key $k_0=(1,0)$ | key $k_1=(1,1)$ | key $k_2=(-1,2)$ |
|---|---|---|---|
| **query $q_0=(1,0)$** | 1 × 1 + 0 × 0 = **1** | 1 × 1 + 0 × 1 = **1** | 1 × (-1) + 0 × 2 = **-1** |
| **query $q_1=(0,1)$** | 0 × 1 + 1 × 0 = **0** | 0 × 1 + 1 × 1 = **1** | 0 × (-1) + 1 × 2 = **2** |
| **query $q_2=(1,1)$** | 1 × 1 + 1 × 0 = **1** | 1 × 1 + 1 × 1 = **2** | 1 × (-1) + 1 × 2 = **1** |

Read it aloud: “Query 0 scores 1, 1 and -1: it matches keys 0 and 1 equally and key 2 worst. Query 1 scores 0, 1, 2: its best key is key 2. Query 2 scores 1, 2, 1: its best key is key 1.”

**In Python.** Nine dot products in two loops, then one `@`. Unit `attention`:

```python
import numpy as np
Q = [[1, 0],
     [0, 1],
     [1, 1]]
K = [[1, 0],
     [1, 1],
     [-1, 2]]
scores = []
for i in range(3):
    row = []
    for j in range(3):
        row.append(sum(q * k for q, k in zip(Q[i], K[j])))
    scores.append(row)
for row in scores:
    print(row)
S = np.array(Q) @ np.array(K).T
print(S.shape)
print(S.tolist())
```

**Line by line.**

- `for i in range(3):` picks a query (a row of the score table). `for j in range(3):` picks a key (a column).
- `sum(q * k for q, k in zip(Q[i], K[j]))` is the dot product of query `i` with key `j`.
- `np.array(K).T` turns the (3, 2) key matrix into (2, 3): key `j` becomes column `j`.
- `S.shape` confirms (3, 3), and `S.tolist()` matches the loop table.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/matmul_steps.py --unit attention
```

```text
[1, 1, -1]
[0, 1, 2]
[1, 2, 1]
(3, 3)
[[1, 1, -1], [0, 1, 2], [1, 2, 1]]
```

**Common mistake.** Forgetting the transpose and writing `Q @ K`. With these shapes, (3, 2) @ (3, 2), NumPy raises the shape error. With square $Q$ and $K$ it would run and silently dot queries with **columns** of $K$, which are not keys. Catch it by saying “row i is query i, column j is key j” and checking one cell by hand, here $S_{12}$ in Python indexing: $q_1\cdot k_2=2$.

**Check yourself.** Add a fourth key $k_3=(2,0)$. What is the new shape of $S$? Compute the new column by hand.

<details><summary>Worked solution: open after you try</summary>

$K$ becomes (4, 2), $K^\top$ is (2, 4), so $S$ is (3, 4): still one row per query, now four columns, one per key. New column: $q_0\cdot k_3=2$, $q_1\cdot k_3=0$, $q_2\cdot k_3=2$. Adding keys adds columns; adding queries would add rows.

</details>

<a id="act"></a>
## 📓 Act: the researcher's log

In `work/day0/math_foundations_2a_lists_to_matrix_multiplication/log.md`, record Date, Question, Prediction, Result, Surprise and Next step for the 🔬 Do experiment. Score your prediction as hit, near or miss for each row of your results table, and explain each miss in one sentence. A miss on $(3,2)\,@\,(2,3)$ usually means the summed size and the kept sizes were mixed up. Keep your hand traces from the Check-yourself items in `work/day0/math_foundations_2a_lists_to_matrix_multiplication/notes.md`, mistakes included. Next to each mistake, write which section's “Common mistake” it was.

Submit for critique: paste your log entry, your results table and one hand-traced matrix product into Claude or Codex with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask the reviewer to check three things: that every shape is stated before its computation, that each hand trace writes every product, and that your explanation of the grouping cost difference names the intermediate shapes. Record the critique and your response (agree, disagree with evidence, next step) in your log.

Open questions, to carry forward:

- Why does attention divide the scores by $\sqrt{d_k}$ before softmax? ([Math 2 §27](00_math_foundations_2_linear_algebra.md#contractions), Chapter 8.)
- How does a linear layer change when it is followed by a nonlinear function such as ReLU? ([Math 2 §8](00_math_foundations_2_linear_algebra.md#matrices), Chapter 3.)
- How should you choose the grouping of a long chain of products to minimise work? (Chapter 8's complexity table.)

<a id="check"></a>
## ✅ Check yourself

These mix several sections. Answer on paper first.

1. A matrix $M$ has shape (3, 4) and a vector $v$ has length 3. Which of $Mv$, $M^\top v$, $v\cdot v$ are defined? Give each result's shape.
2. Say aloud, then compute: entry `C[1][0]` of $\begin{bmatrix}1&0&2\\-1&3&1\end{bmatrix}\begin{bmatrix}3&1\\2&1\\1&0\end{bmatrix}$.
3. Your loop gives `[11, 18]` for the sum of a length-3 and a length-2 list. What went wrong, and which one-word change makes Python refuse?
4. How many multiplications does $XW^\top$ cost for $X$ of shape (32, 768) and $W$ of shape (3072, 768)?
5. Why is `A * B` on two (2, 2) NumPy arrays a dangerous line in code that is supposed to compute $AB$?

<details><summary>Answers</summary>

1. $Mv$ is undefined: (3, 4) times (3) has inner sizes 4 and 3. $M^\top$ has shape (4, 3), so $M^\top v$ is defined, with four entries. $v\cdot v$ is defined; it is one number, the squared norm of $v$.
2. “C sub one zero is row one of A dotted with column zero of B.” Row 1 is (-1, 3, 1); column 0 is (3, 2, 1). Products -3, 6, 1; sum 4.
3. Plain `zip` stopped at the shorter list and dropped the third entry (2A.4). `zip(u, w, strict=True)` raises `ValueError` instead.
4. $W^\top$ has shape (768, 3072), so the product is (32, 768) @ (768, 3072) with $m=32$, $n=768$, $p=3072$: $32\times768\times3072=75{,}497{,}472$ multiplications. (Check: $32\times768=24{,}576$; $24{,}576\times3072=75{,}497{,}472$.)
5. It runs without error and returns a (2, 2) result of the right shape, but it is the element-wise product, not the table of dot products (2A.17). No error message will warn you; only a hand-checked entry will.

</details>

<a id="return"></a>
## Return routes

You can now read the computational parts of [Math 2](00_math_foundations_2_linear_algebra.md) at its own pace:

| Math 2 section | Prepared here | What Math 2 adds |
|---|---|---|
| [§1 Vectors](00_math_foundations_2_linear_algebra.md#vectors) | 2A.1–2A.2 | slot meanings, points versus displacements, row and column storage |
| [§2 Addition and scaling](00_math_foundations_2_linear_algebra.md#arithmetic) | 2A.3–2A.4 | geometric pictures, distributivity proof, vector spaces |
| [§4 Dot products](00_math_foundations_2_linear_algebra.md#dot) | 2A.5–2A.6, 2A.8 | the cosine formula proved, projections |
| [§5 Norms](00_math_foundations_2_linear_algebra.md#norms) | 2A.7 | other norms, Cauchy–Schwarz, the triangle inequality |
| [§8–§9 Matrices, matrix times vector](00_math_foundations_2_linear_algebra.md#matvec) | 2A.9–2A.13 | linearity, the column view of $Ax$ |
| [§10 Matrix times matrix](00_math_foundations_2_linear_algebra.md#matmul) | 2A.14–2A.16, 2A.20 | composition, associativity proof, FLOP counts |
| [§11 Transpose](00_math_foundations_2_linear_algebra.md#transpose) and [§12 Identity](00_math_foundations_2_linear_algebra.md#identity) | 2A.11, 2A.18 | the adjoint identity, diagonal and permutation matrices |
| [§26 Batches and broadcasting](00_math_foundations_2_linear_algebra.md#batches) and [§27 Attention](00_math_foundations_2_linear_algebra.md#contractions) | 2A.19, 2A.21–2A.22 | three-axis batches, einsum, softmax |

Math 2's §3 (span) and §13 onward (inverses, rank, eigenvalues, SVD) need ideas that this lesson does not teach. Read them in Math 2's order. For the program's compact overview of the same computations, see [Chapter 2](02_math_from_zero.md) §2.2–§2.6. For the neural-network use of $Wx+b$, see [NN1A](00_nn_foundations_1a_prediction_and_update.md) and [Chapter 3](03_neural_networks_from_zero.md).

## Sources

All URLs were opened on 2026-12-08. The online Python pages describe Python 3.15, the NumPy pages NumPy 2.5 and the PyTorch pages PyTorch 2.15. The lesson's outputs come from Python 3.13.5, NumPy 2.5.4 and PyTorch 2.15.0; each cited behaviour also appears in the lesson's own **[run here]** output.

**Primary sources**

1. *The Python Standard Library*, *The Python Language Reference* and *The Python Tutorial*, Python Software Foundation. Pages used: [Common sequence operations](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) (zero-based index, negative index, `+` joins, `*` repeats, list equality; 2A.1–2A.3, 2A.17); [zip](https://docs.python.org/3/library/functions.html#zip) (stops at the shortest input; `strict=True` raises `ValueError`, added in Python 3.10; 2A.4); [Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) (`@` is for matrix multiplication and no built-in type implements it; 2A.5); [Simple statements](https://docs.python.org/3/reference/simple_stmts.html) (assignment binds a name; `assert` raises `AssertionError`; 2A.1, 2A.4); [Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html) (a line break inside brackets; f-strings; 2A.9, 2A.10); [An informal introduction to Python: Lists](https://docs.python.org/3/tutorial/introduction.html#lists) (lists, nested lists; 2A.1, 2A.9); [Data structures](https://docs.python.org/3/tutorial/datastructures.html) (`append`, list comprehensions; 2A.3).
2. Nathaniel J. Smith, *PEP 465 – A dedicated infix operator for matrix multiplication*, <https://peps.python.org/pep-0465/> (the `@` operator, `__matmul__`, Python 3.5; two one-axis inputs give the inner product; 2A.5, 2A.12, 2A.14).
3. *NumPy v2.5 Manual, API reference*, NumPy Developers: [numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) (2A.5, 2A.12–2A.15); [numpy.dot](https://numpy.org/doc/stable/reference/generated/numpy.dot.html) (2A.5); [numpy.multiply](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html) (`*` is element-wise; 2A.17); [numpy.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) (the default for a vector is the 2-norm; 2A.7); [numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) (reads and writes entries in row order by default; 2A.11); [numpy.ndarray.T](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html) (2A.11); [numpy.eye](https://numpy.org/doc/stable/reference/generated/numpy.eye.html) and [numpy.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html) (default type is float; 2A.17, 2A.18); [numpy.array_equal](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html) (2A.16).
4. *NumPy v2.5 Manual, Broadcasting*, <https://numpy.org/doc/stable/user/basics.broadcasting.html> (compare shapes from the right; equal or 1; a missing axis counts as 1; the `ValueError` text; 2A.4, 2A.17, 2A.19).
5. *NumPy v2.5 Manual, Generalized universal function API*, <https://numpy.org/doc/stable/reference/c-api/generalized-ufuncs.html> (the signature notation and the `?` modifier; 2A.13). This page writes the matmul signature as `(m?,n),(n,p?)->(m?,p?)`; NumPy 2.5.4's error message uses the letters `(n?,k),(k,m?)->(n?,m?)`.
6. *NumPy 1.24 Release Notes*, <https://numpy.org/doc/stable/release/1.24.0-notes.html> (a ragged nested list raises `ValueError` unless `dtype=object` is passed; 2A.10).
7. *NumPy v2.5 Manual, Random Generator*, <https://numpy.org/doc/stable/reference/random/generator.html> (`default_rng(seed)`: an integer seed fixes the stream; 🔬 Do).
8. *PyTorch 2.15 documentation, torch.nn.Linear*, <https://pytorch.org/docs/stable/generated/torch.nn.Linear.html> ($y=xA^\top+b$; weight shape (out_features, in_features); 2A.21).
9. *PyTorch 2.15 documentation, torch.no_grad*, <https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html> (disables gradient calculation; 2A.21).
10. *PyTorch 2.15 documentation, torch.Tensor*, <https://docs.pytorch.org/docs/2.15/tensors.html> (methods that change a tensor in place end with an underscore; 2A.21).
11. Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018), <https://arxiv.org/abs/1810.04805>, §3: the base model has hidden size H = 768. This is the origin of “a word can be described by 768 numbers” (2A.1) and of the 768 in Check yourself item 4.
12. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, *Attention Is All You Need* (2017), <https://arxiv.org/abs/1706.03762>; local text [paper/attention_is_all_you_need.txt](../paper/README.md). §3.2.1, Equation 1: $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$ (2A.22).
13. Euclid, *Elements*, Book I, Proposition 47, in D. E. Joyce's online edition, <https://mathcs.clarku.edu/~djoyce/elements/bookI/propI47.html> (Pythagoras' theorem; 2A.7).
14. Robert A. Beezer, *A First Course in Linear Algebra*, version 3.50 (2015), section MM, <https://linear.pugetsound.edu/html/section-MM.html>: Theorem EMP (entries of a product; 2A.14), Example MMNC (not commutative; 2A.16), Theorem MMA (associative; 2A.16, 🔬 Do), Theorem MMIM (identity matrix; 2A.18), Theorem MMT (transpose of a product).
15. Stephen Boyd and Lieven Vandenberghe, *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares* (Cambridge University Press), free PDF at <https://web.stanford.edu/~boyd/vmls/>. §3.4 (Cauchy–Schwarz inequality, angle, acute and obtuse angles from the sign of the inner product; 2A.6, 2A.8); §10.1 (not commutative, associative, $(AB)^\top=B^\top A^\top$, about $2mnp$ flops, and the unequal costs of $(AB)C$ and $A(BC)$; 2A.16, 2A.20, 🔬 Do).
16. Volker Strassen, “Gaussian Elimination is not Optimal”, *Numerische Mathematik* 13 (1969), 354–356; catalogue record at <https://eudml.org/doc/131927> (the first algorithm faster than the three-loop method; 🔬 Do). See Unverified claims.

**Secondary sources to expand with**

- Gilbert Strang, *Introduction to Linear Algebra*, 6th ed. (Wellesley-Cambridge Press, 2023), <https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html>: the standard first textbook; it teaches four ways to see a matrix product.
- Gilbert Strang, *18.06 Linear Algebra* (MIT OpenCourseWare, Spring 2010), <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>: full video lectures and problem sets for the same material.
- Grant Sanderson (3Blue1Brown), *Linear Algebra*, Chapter 4, “Matrix multiplication as composition” (2016), <https://www.3blue1brown.com/lessons/matrix-multiplication>: the geometric picture of why the row-times-column rule is the right one.
- Marc Peter Deisenroth, A. Aldo Faisal and Cheng Soon Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020), free PDF at <https://mml-book.github.io/>: the same linear algebra written for machine-learning readers, one level up.
- *NumPy: the absolute basics for beginners*, NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/absolute_beginners.html>: shapes, reshaping, transposing and broadcasting, with short examples.
- Boyd and Vandenberghe (Primary source 15), chapters 1, 3, 6 and 10: vectors, norms, matrices and products at an applied level, with exercises.

**Unverified claims**

- The name “Hadamard product” and the symbol $\odot$ (2A.17) were checked only against Wikipedia, [Hadamard product (matrices)](https://en.wikipedia.org/wiki/Hadamard_product_(matrices)), not against a textbook.
- Strassen's paper (Source 16) is behind a paywall. Only its catalogue record was opened. The statement that it gives a faster-than-$mnp$ method rests on the Wikipedia article [Strassen algorithm](https://en.wikipedia.org/wiki/Strassen_algorithm), which cites that paper.
- The publication year of Source 15 is not stated on the pages opened, so none is given.

Next: [Math 2: Linear algebra →](00_math_foundations_2_linear_algebra.md)
