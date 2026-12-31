# Math Foundations 1E: Reading math notation, step by step

> **Level:** 101. Assumes [Arithmetic 1A](00_math_foundations_1a_arithmetic.md) (the four operations, powers, square roots, stored floats) and the Python of [Prime numbers 1B](00_math_foundations_1b_prime_numbers.md) sections P.1–P.2 (names, `range`, `for`, `if`, functions, lists). Units N.7, N.17 and N.22 use the exponential and the logarithm from [Exponents and logarithms 1D](00_math_foundations_1d_exponents_and_logarithms.md). No algebra course is assumed.
> **Goal:** Read every piece of notation in the Transformer paper aloud, word for word, say what shape each symbol has, unroll the formula for a tiny case on paper, and compute it in Python twice: once with plain loops and once with NumPy. Show that the two agree.
> **Code:** [notation_steps.py](../code/math/notation_steps.py) and [tests](../code/math/test_math_notation_steps.py). Author evidence: runs/math_notation_20261208/ (local/historical artifact omitted). · notebook: [notebooks/nb00m_1e_reading_math_notation.ipynb](../notebooks/nb00m_1e_reading_math_notation.ipynb)
> **Time:** One unit per sitting, 23 units. A unit is finished when you can say its notation aloud without the page and rebuild its Python from a blank file.

A formula is a sentence. It has nouns (the symbols), verbs (the operations) and grammar (subscripts, superscripts, bounds). A person who cannot say the sentence aloud cannot read it yet. This lesson teaches the grammar one piece at a time. Each piece of notation is paired with the Python loop that computes it, and then with the NumPy call that replaces the loop. Units N.1 to N.16 teach the pieces. Units N.17 to N.22 use them to read six real formulas from the paper “Attention Is All You Need” (Vaswani and others, 2017), which this program keeps as [paper/attention_is_all_you_need.txt](../paper/README.md). Unit N.23 is a one-page lookup table from notation to Python.

[Chapter 2 §2.1](02_math_from_zero.md) holds a short phrasebook of the same symbols. This lesson is the slow version of that table: one unit per row.

**How each concept is taught.** Every unit has the same seven parts, in the same order:

1. **In plain words.** The idea in ordinary sentences, before any symbol.
2. **Say it aloud.** The exact words to speak when you read the notation and the Python.
3. **How to think.** The questions to ask yourself, in order, when you meet the notation in a new formula.
4. **Worked by hand.** A small example with every step written out.
5. **Python, line by line.** The notation rebuilt in code, loops first. Each line is explained. The real output follows under the label “run here” in square brackets, which marks output captured on the laptop.
6. **Common mistake.** A tempting error and a concrete way to catch it.
7. **✅ Check yourself.** A question with a worked solution under a fold. Attempt it on paper first.

**One convention to hold on to.** Mathematics usually counts from 1: the first entry of a list $x$ is $x_1$. Python counts from 0: the first entry is `x[0]`. Unit N.1 teaches the translation, and every later unit uses it. When this lesson says “entry 2” it means the mathematical $x_2$, which is `x[1]` in Python.

**How to run the Python.** Create your lesson folder once, from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py day0/math_foundations_1e_reading_math_notation
```

That command creates `work/day0/math_foundations_1e_reading_math_notation/` with a `log.md`, a `notes.md` and a `code/` folder. For each Python block, type it (do not paste: typing is how the syntax becomes yours) into a file such as `work/day0/math_foundations_1e_reading_math_notation/code/snippet.py`. Then run it:

```bash
OMP_NUM_THREADS=4 .venv/bin/python work/day0/math_foundations_1e_reading_math_notation/code/snippet.py
```

Every Python block in this lesson stands alone. It needs nothing from an earlier block. Write your expected output on paper first, then run the file and compare line by line. A mismatch shows exactly where your reading of the notation and Python disagree.

Longer traces come from the lesson's script, `code/math/notation_steps.py`. Each of its subcommands prints one transcript quoted below. It prints only. It reads no files and writes no files. Every output in this lesson was produced on the laptop CPU with Python 3.13 and NumPy 2.5. Fresh transcripts live in outside_review_20261208/rebuilt/ (local/historical artifact omitted); the earlier recordings remain in the author evidence folder linked above. The tests in `code/math/test_math_notation_steps.py` rerun every Python block and every script command in this lesson and fail if a pasted output changes.

**How claims are sourced.** A claim about how Python or NumPy behaves carries a link marked “from docs” to the official page that states it. A claim about the paper names the section and equation. The [Sources](#sources) section at the end lists every page, the date it was opened, and the units that rely on it.

## Reading route

- [N.1 A variable with one subscript: $x_i$](#subscript)
- [N.2 Two subscripts: $W_{ij}$](#two-subscripts)
- [N.3 Superscripts: power, label or transpose](#superscripts)
- [N.4 Greek letters](#greek)
- [N.5 Summation: $\sum$](#sigma)
- [N.6 Sums over a grid: `axis`, double sums and their order](#double-sum)
- [N.7 Product: $\prod$, and why logs turn products into sums](#product)
- [N.8 Sets: $\in$, $\subset$, $\mathbb{R}$, $\mathbb{R}^n$, $\mathbb{R}^{m\times n}$](#sets)
- [N.9 Functions: $f: A \to B$, $f(x;\theta)$, $f \circ g$](#functions)
- [N.10 max and argmax](#argmax)
- [N.11 The indicator $\mathbb{1}[\cdot]$ and the Kronecker delta $\delta_{ij}$](#indicator)
- [N.12 Absolute value and norms](#norms)
- [N.13 Relation symbols: $\approx$, $\propto$, $\ll$, $\equiv$, $:=$](#relations)
- [N.14 Expectation $\mathbb{E}$ and “$x \sim p$”](#expectation)
- [N.15 Derivative notation: $\frac{dy}{dx}$, $\frac{\partial L}{\partial w}$, $\nabla_\theta L$](#derivatives)
- [N.16 Big-O](#big-o)
- [N.17 Formula 1 of 6: softmax](#f-softmax)
- [N.18 Formula 2 of 6: scaled dot-product attention (Eq. 1)](#f-attention)
- [N.19 Formula 3 of 6: the feed-forward network (Eq. 2)](#f-ffn)
- [N.20 Formula 4 of 6: the positional encodings](#f-pe)
- [N.21 Formula 5 of 6: the learning rate (Eq. 3)](#f-lrate)
- [N.22 Formula 6 of 6: label-smoothed cross-entropy](#f-smoothing)
- [N.23 The notation-to-Python lookup table](#lookup)

<a id="do"></a>
## 🔬 Do: do the loop and the NumPy call compute the same number?

Question: units N.17 to N.22 compute each of six paper formulas twice. The loop version follows the symbols one at a time. The NumPy version is one or two lines. If you read the notation correctly, both compute the same formula. Do they print exactly the same numbers? On random inputs, what is the largest absolute difference between the two versions: exactly 0, about $10^{-16}$, about $10^{-8}$, or larger? Which of the six formulas shows the largest difference?

**Prediction: ____** Write it in your log before continuing. Write two things: a size for the largest difference (one of the four choices above) and the name of the formula you expect to differ most. Write one sentence of reasoning.

Hypothesis to test: on the inputs generated for this experiment, every absolute difference is at most $10^{-12}$, and at least one is nonzero. The reason offered: both versions implement the same mathematical formulas, but can order their operations differently, and a stored float rounds after each operation ([Arithmetic 1A unit 31](00_math_foundations_1a_arithmetic.md)).

Design. The variable you change is the implementation: loops or NumPy. The control is that both receive the same inputs. The softmax, attention, FFN, learning-rate and smoothing inputs vary with a seeded generator, for seeds 0, 1, 2, 3 and 4. Positional encoding always uses the same 50 positions and width 16. The metric is the largest absolute difference between the two outputs, one number per formula per seed. The variance source for the random inputs is the seed: the table reports the range across the five seeds, which is the error bar for this measurement. The positional-encoding range only repeats one fixed table; it does not measure variation across inputs. With a fixed seed the run is deterministic on one machine.

Run this command only after your prediction is in the log. The section [Reading the experiment](#reading-the-experiment) reads the table with you.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py experiment
```

Copy the output into `work/day0/math_foundations_1e_reading_math_notation/notes.md`. Then rerun with `--seeds 5 6 7 8 9` and record whether the pattern continues.

What would change your mind? A difference above $10^{-12}$ fails this tolerance check on the tested input. Investigate numerical error as well as formula translation: rounding and cancellation can cause large differences even when both programs implement the same formula. Exact agreement on all tested seeds would fail the prediction of a nonzero difference in this batch; it would show only that these tests found no difference. What this experiment does not show: agreement between two implementations does not prove that either matches the paper. Both could share one misreading. That is why each formula unit also unrolls a tiny case by hand. Five seeds also say nothing about every possible input.

<a id="subscript"></a>
## N.1 A variable with one subscript: $x_i$

**Prerequisites.** Counting, and Python lists and `range` from [Prime numbers 1B, P.1–P.2](00_math_foundations_1b_prime_numbers.md).

**In plain words.** A **variable** is a name for a value. The name $x$ can stand for one number. It can also stand for a whole list of numbers. When $x$ is a list, a small number written low and to the right picks one entry of the list. That small low number is a **subscript**. The entries of a list are numbered in order, and in mathematics the numbering starts at 1. Python also numbers the entries of a list, and its numbering starts at 0. The same entry therefore has two numbers: its mathematical subscript and its Python **index**, which is one less.

**Definition.** For a list $x = (x_1, x_2, \dots, x_n)$, the symbol $x_i$ means the $i$-th entry, where $i$ is a whole number from 1 to $n$. The number of entries, $n$, is the **length** of the list. The letter $i$ is itself a variable: it stands for “whichever position we are talking about”.

> **Mental model:** A list is a row of numbered boxes. The subscript is the label on a box. Mathematics labels the boxes 1, 2, 3. Python labels the same boxes 0, 1, 2.

**Say it aloud.**

- $x_i$ is read “x sub i”. Many people shorten it to “x i”.
- $x_1$ is read “x sub one” or “x one”. It is not “x times one” and it is not “x to the one”.
- $x = (5, 8, 2)$ is read “x is the list five, eight, two”.
- $i = 1, \dots, n$ is read “i runs from one to n”. The three dots mean “continue the pattern”.
- `x[0]` is read “x at zero” or “x index zero”. `x[i - 1]` is read “x at i minus one”.

**How to think.** Facing a subscripted symbol, ask in order:

1. What is the symbol without its subscript? Here $x$ is a list.
2. How long is the list? That is $n$. It tells you which subscripts exist.
3. Does this text count from 1 or from 0? Look for the range of the index. “$i = 1, \dots, n$” counts from 1. “$0 \le i < n$” or “$i = 0, \dots, n-1$” counts from 0.
4. What is the Python index? If the text counts from 1, subtract one: $x_i$ is `x[i - 1]`. If the text counts from 0, use the subscript unchanged.

**Worked by hand.** Let $x = (5, 8, 2)$.

- The list has three entries, so $n = 3$.
- $x_1 = 5$, because 5 is the first entry.
- $x_2 = 8$ and $x_3 = 2$.
- $x_4$ does not exist. The subscript must lie between 1 and 3.
- In Python the same three entries are `x[0]`, `x[1]` and `x[2]`. So $x_3$ is `x[2]`: subtract one from the subscript.

**Python, line by line.**

```python
x = [5, 8, 2]
n = len(x)
print(n)
print(x[0], x[1], x[2])
for i in range(1, n + 1):
    print("x sub", i, "is", x[i - 1])
print(x[-1])
try:
    print(x[3])
except IndexError as error:
    print("IndexError:", error)
```

**What each line does.**

- Line 1: Make a list with three entries and name it `x`.
- Line 2: `len(x)` returns the number of items in the list [from docs](https://docs.python.org/3/library/functions.html#len). That is $n$.
- Line 4: Python indexes start at 0, so the three entries are `x[0]`, `x[1]`, `x[2]`. The Python tutorial states that lists can be indexed like strings, and that the first item has index 0 [from docs](https://docs.python.org/3/tutorial/introduction.html#lists).
- Line 5: `range(1, n + 1)` produces 1, 2, 3. A range stops before its second argument, so the stop value must be `n + 1` to include `n` [from docs](https://docs.python.org/3/library/stdtypes.html#range).
- Line 6: `x[i - 1]` is the translation rule: mathematical subscript `i`, Python index `i - 1`.
- Line 7: A negative index counts from the right end, so `x[-1]` is the last entry [from docs](https://docs.python.org/3/tutorial/introduction.html#lists). Mathematics has no such convention: $x_{-1}$ is not “the last entry”.
- Lines 8 to 11: `x[3]` asks for a fourth entry. Python raises an `IndexError`. The `try` and `except` lines catch the error and print its message, so the program continues.

**Predict, then run.** Write the seven lines of output before you run the file.

**[run here]**

```text
3
5 8 2
x sub 1 is 5
x sub 2 is 8
x sub 3 is 2
2
IndexError: list index out of range
```

**Common mistake: copying the subscript straight into Python.** The formula says $x_3$, so the hand types `x[3]`. For a three-entry list that raises `IndexError`. For a longer list it is worse: the code runs and silently returns the wrong entry, $x_4$. Catch it with a one-line test on the first entry: print `x[0]` and confirm that it is the value you call $x_1$. Some texts do count from 0. The paper's positional encoding (unit N.20) is implemented with positions 0, 1, 2. Step 3 of “How to think” tells you which convention a text uses.

### ✅ Check yourself

1. Let $y = (4, 9, 1, 7)$. Give $n$, $y_2$ and $y_4$. What does the Python expression `y[2]` return? Which Python expression returns $y_4$?

<details><summary>Worked solution</summary>

The list has four entries, so $n = 4$. $y_2 = 9$, the second entry. $y_4 = 7$, the fourth entry. `y[2]` is the entry with Python index 2, which is the third entry: 1. That is $y_3$, not $y_2$. The expression for $y_4$ subtracts one from the subscript: `y[3]`, which returns 7. `y[-1]` also returns 7, because the fourth entry is the last one.

</details>

Next: [N.2 Two subscripts](#two-subscripts).

<a id="two-subscripts"></a>
## N.2 Two subscripts: $W_{ij}$

**Prerequisites.** N.1. For more practice with grids of numbers, see [Lists to matrix multiplication 2A, the matrix unit](00_math_foundations_2a_lists_to_matrix_multiplication.md#matrix).

**In plain words.** Numbers can be arranged in a grid with rows and columns. A **row** runs left to right. A **column** runs top to bottom. Such a grid is a **matrix**. One entry of a grid needs two numbers to locate it: which row, and which column. So the name of a matrix carries two subscripts. The row always comes first.

**Definition.** For a matrix $W$ with $m$ rows and $n$ columns, $W_{ij}$ is the entry in row $i$ and column $j$, with $i$ from 1 to $m$ and $j$ from 1 to $n$. The pair $(m, n)$ is the **shape** of the matrix. Capital letters usually name matrices. Small letters usually name lists and single numbers.

> **Mental model:** A matrix is a list of rows, and each row is a list. The first subscript chooses a row. The second subscript chooses an entry inside that row. “Row, then column”: R before C, as in the alphabet.

**Say it aloud.**

- $W_{ij}$ is read “W sub i j” or “W i j”.
- $W_{23}$ is read “W two three”. It is not “W twenty-three”. When the numbers could be confused, authors write a comma: $W_{2,3}$.
- “$W$ has shape $(2, 3)$” is read “W is two by three”: two rows, three columns.
- `W[1][2]` is read “W at one, at two”. `A[1, 2]` is read “A at one comma two”.

**How to think.**

1. How many subscripts does the symbol have? One subscript: a list. Two subscripts: a grid.
2. What is the shape? Count the rows first, then the columns.
3. Which subscript is the row? The first one. Always.
4. Translate each subscript separately: subtract one from each for Python.

**Worked by hand.** Let

$$W = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}.$$

- There are 2 rows and 3 columns. The shape is $(2, 3)$.
- $W_{11} = 1$: row 1, column 1, the top-left entry.
- $W_{12} = 2$: row 1, column 2.
- $W_{21} = 4$: row 2, column 1. Compare with $W_{12}$: swapping the subscripts names a different entry.
- $W_{23} = 6$: row 2, column 3, the bottom-right entry.
- In Python, $W_{23}$ is `W[1][2]`: row index $2 - 1 = 1$, column index $3 - 1 = 2$.

**Python, line by line.**

```python
import numpy as np

W = [[1, 2, 3],
     [4, 5, 6]]
print(len(W), len(W[0]))
print(W[1][2])
for i in range(1, 3):
    for j in range(1, 4):
        print("W sub", i, j, "is", W[i - 1][j - 1])
A = np.array(W)
print(A.shape)
print(A[1, 2], A[0, 1])
print(A[1])
print(A[:, 2])
```

**What each line does.**

- Lines 3 and 4: A list of two rows. Each row is a list of three numbers.
- Line 5: `len(W)` counts the rows. `len(W[0])` counts the entries in the first row, which is the number of columns.
- Line 6: `W[1]` is the second row, `[4, 5, 6]`. Then `[2]` takes its third entry.
- Lines 7 to 9: Two loops, one inside the other. The outer loop walks the rows. For each row, the inner loop walks the columns. The translation rule is applied to both subscripts.
- Line 10: `np.array(W)` turns the list of rows into a NumPy array.
- Line 11: `A.shape` is the tuple of array dimensions [from docs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.shape.html): rows, then columns.
- Line 12: NumPy accepts both indexes inside one pair of brackets, separated by a comma. NumPy indexing is 0-based, like Python lists [from docs](https://numpy.org/doc/stable/user/basics.indexing.html).
- Line 13: One index alone selects a whole row.
- Line 14: A colon in the row place means “every row”. So `A[:, 2]` is the third column.

**Predict, then run.** Write the output. There are twelve lines.

**[run here]**

```text
2 3
6
W sub 1 1 is 1
W sub 1 2 is 2
W sub 1 3 is 3
W sub 2 1 is 4
W sub 2 2 is 5
W sub 2 3 is 6
(2, 3)
6 2
[4 5 6]
[3 6]
```

**Common mistake: swapping row and column.** $W_{12}$ is 2 and $W_{21}$ is 4. For a matrix that is not square, a swap often asks for an entry that does not exist: $W_{32}$ fails here, because there is no row 3. For a square matrix the swap runs silently and returns the wrong number. Catch it by saying the shape aloud first (“two by three: rows, then columns”) and by testing a corner whose value you know, such as the top-right entry $W_{13} = 3$, `W[0][2]`.

### ✅ Check yourself

1. Let $B = \begin{pmatrix} 7 & 0 \\ 3 & 9 \\ 5 & 1 \end{pmatrix}$. Give the shape, $B_{31}$ and $B_{12}$. Write the Python expression for $B_{22}$ and give its value.

<details><summary>Worked solution</summary>

$B$ has 3 rows and 2 columns: shape $(3, 2)$, “three by two”. $B_{31}$ is row 3, column 1: 5. $B_{12}$ is row 1, column 2: 0. $B_{22}$ is row 2, column 2: 9. In Python subtract one from each subscript: `B[1][1]` for a list of rows, or `B[1, 1]` for a NumPy array.

</details>

Next: [N.3 Superscripts](#superscripts).

<a id="superscripts"></a>
## N.3 Superscripts: power, label or transpose

**Prerequisites.** N.1 and N.2. Powers from [Exponents and logarithms 1D](00_math_foundations_1d_exponents_and_logarithms.md#power).

**In plain words.** A **superscript** is a small symbol written high and to the right. It has three different jobs, and the page does not always say which one is meant. First job: a **power**, which means repeated multiplication. Second job: a **label**, which is part of the name and means no arithmetic at all. Third job: the letter T (or the sign $\top$), which means **transpose**: turn the rows of a matrix into columns. You decide which job by looking at what the superscript is.

**Definition.**

- Power: $x^2 = x \times x$. In general $x^k$ multiplies $k$ copies of $x$.
- Label: $x^{(l)}$ is “the $x$ that belongs to layer $l$”. The parentheses say “this is a label, not a power”. A letter that names a role is also a label: in the paper, $W^Q$ is the weight matrix for queries (§3.2.2).
- Transpose: $A^\top$ is the matrix whose entry in row $i$, column $j$ is $A_{ji}$. In symbols, $(A^\top)_{ij} = A_{ji}$. A matrix of shape $(m, n)$ has a transpose of shape $(n, m)$.

> **Mental model:** A subscript and a label superscript are both name tags. A power is an instruction to multiply. A transpose is an instruction to flip the grid over its diagonal.

**Say it aloud.**

- $x^2$ is read “x squared”. $x^3$ is “x cubed”. $x^k$ is “x to the k”, or “x to the power k”.
- $x^{-0.5}$ is read “x to the minus one half”. It means one divided by the square root of $x$ (1D, negative and fractional powers).
- $x^{(l)}$ is read “x superscript l” or, better, by its meaning: “x at layer l”.
- $W^Q$ is read “W Q”, meaning “the W for queries”. It is not “W to the Q”.
- $A^\top$ and $A^T$ are both read “A transpose”.
- `x ** 2` is read “x star star two” or “x to the power two”. `A.T` is read “A dot T”.

**How to think.** Facing a superscript, ask in order:

1. Is it wrapped in parentheses, like $(l)$ or $(2)$? Then it is a label.
2. Is it the letter T or the sign $\top$ on a matrix? Then it is a transpose.
3. Is it a letter that names a role in the text, such as Q, K, V or O? Then it is a label.
4. Otherwise it is a power. Check that the thing below it is something you can multiply by itself.
5. Still unsure? Read the sentence around the formula. A careful paper says what each symbol means on first use.

**Worked by hand.**

- Power: $3^2 = 3 \times 3 = 9$. And $4^{-0.5} = 1/\sqrt{4} = 1/2 = 0.5$.
- Label: suppose a network stores one list per layer: $h^{(0)} = (1, 2)$, $h^{(1)} = (0.5, 4)$, $h^{(2)} = (0.25, 8)$. Then $h^{(2)}$ is the third list. No number was squared.
- Label and subscript together: $h^{(2)}_1 = 0.25$, “h at layer two, entry one”.
- Transpose: for $A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}$, write each row as a column. Row 1 is $(1, 2, 3)$ and becomes column 1. Row 2 is $(4, 5, 6)$ and becomes column 2:

$$A^\top = \begin{pmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{pmatrix}.$$

- Check one entry with the rule $(A^\top)_{ij} = A_{ji}$: $(A^\top)_{31} = A_{13} = 3$. The bottom-left entry of $A^\top$ is 3. Correct.

**Python, line by line.**

```python
import numpy as np

x = 3
print(x ** 2)
print(4 ** -0.5)
print(-3 ** 2, (-3) ** 2)
print(3 ^ 2)
h = [[1.0, 2.0], [0.5, 4.0], [0.25, 8.0]]
l = 2
print(h[l], h[l][0])
A = np.array([[1, 2, 3], [4, 5, 6]])
print(A.T)
print(A.shape, A.T.shape)
print(A ** 2)
```

**What each line does.**

- Line 4: `**` is the power operator [from docs](https://docs.python.org/3/tutorial/introduction.html#numbers).
- Line 5: A negative fractional power. This exact expression shape appears in the paper's Eq. 3 (unit N.21).
- Line 6: `**` binds more tightly than a minus sign on its left, so `-3 ** 2` is $-(3^2)$ [from docs](https://docs.python.org/3/reference/expressions.html#the-power-operator). Parentheses make the base negative.
- Line 7: `^` is not a power in Python. It is bitwise exclusive-or, an operation on binary digits.
- Lines 8 to 10: The label $(l)$ becomes an index into a list of layers. Here the layers are numbered from 0, so $h^{(2)}$ is `h[2]`. Then `h[l][0]` is entry one of that list.
- Line 12: `A.T` is the transposed array [from docs](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html).
- Line 13: The shape flips from $(2, 3)$ to $(3, 2)$.
- Line 14: On a NumPy array, `** 2` squares each entry separately. It does not multiply the matrix by itself.

**Predict, then run.** Write the output. For line 7 write “I do not know” if you do not.

**[run here]**

```text
9
0.5
-9 9
1
[0.25, 8.0] 0.25
[[1 4]
 [2 5]
 [3 6]]
(2, 3) (3, 2)
[[ 1  4  9]
 [16 25 36]]
```

**Common mistake: reading a label as a power.** $W^{(2)}$ is the second layer's weight matrix. Squaring it is wrong, and for a matrix that is not square, “squaring” as a matrix product is not even defined. The reverse mistake also happens: $\sigma^2$ is a real square, the variance. Catch both with the five questions above. A second trap is in the code: typing `3 ^ 2` for $3^2$ gives 1, and Python raises no error. Catch it by testing a power whose answer you know.

### ✅ Check yourself

1. Say each aloud and name the job of the superscript: $W^{(3)}$, $x^3$, $Q^\top$, $d_\text{model}^{-0.5}$. Then compute $16^{-0.5}$ by hand. Then give the shape of $K^\top$ when $K$ has shape $(3, 4)$.

<details><summary>Worked solution</summary>

$W^{(3)}$: “W at layer three”, a label, because of the parentheses. $x^3$: “x cubed”, a power. $Q^\top$: “Q transpose”, a transpose. $d_\text{model}^{-0.5}$: “d-model to the minus one half”, a power; here “model” is a subscript label, part of the name $d_\text{model}$. $16^{-0.5} = 1/\sqrt{16} = 1/4 = 0.25$. A transpose swaps the two numbers of the shape, so $K^\top$ has shape $(4, 3)$.

</details>

Next: [N.4 Greek letters](#greek).

<a id="greek"></a>
## N.4 Greek letters

**Prerequisites.** N.1 and N.3.

**In plain words.** Mathematics needs many names, and the 26 Latin letters run out. Writers borrow letters from the Greek alphabet. A Greek letter is only a name. It has no built-in value, with one famous exception: $\pi$ is the number 3.14159…. Fields develop habits, so that a given letter usually names the same kind of thing. Knowing the habit lets you guess the meaning before the text confirms it. The habit is not a rule: the text's own definition always wins.

**Definition.** The table below lists the Greek letters and two related signs that this program uses. The column “Unicode name” is the official name of the character, looked up by code with `unicodedata.name`. The other columns are written by hand: the pronunciation, the LaTeX command that typesets the letter, and its usual meaning in this program. The table is printed by `code/math/notation_steps.py greek`, and a test keeps this copy identical to the script's output.

| Symbol | Unicode name | Say it | LaTeX | Typical meaning in this program |
|---|---|---|---|---|
| α | GREEK SMALL LETTER ALPHA | AL-fuh | `\alpha` | a step size or a mixing weight; the LoRA scale in Chapter 17 |
| β | GREEK SMALL LETTER BETA | BAY-tuh (US), BEE-tuh (UK) | `\beta` | Adam's two decay rates β₁ and β₂ (paper §5.3) |
| γ | GREEK SMALL LETTER GAMMA | GAM-uh | `\gamma` | a scale factor, such as the learned gain in layer normalization |
| δ | GREEK SMALL LETTER DELTA | DEL-tuh | `\delta` | a small change; with two subscripts, the Kronecker delta of N.11 |
| ε | GREEK SMALL LETTER EPSILON | EP-sih-lon | `\epsilon` | a small positive number: Adam's ϵ = 10⁻⁹ and the label smoothing ϵ_ls = 0.1 (paper §5.3, §5.4) |
| η | GREEK SMALL LETTER ETA | AY-tuh (US), EE-tuh (UK) | `\eta` | the learning rate |
| θ | GREEK SMALL LETTER THETA | THAY-tuh (US), THEE-tuh (UK) | `\theta` | all the parameters of a model, collected in one list |
| λ | GREEK SMALL LETTER LAMDA | LAM-duh | `\lambda` | the strength of a penalty, such as weight decay; an eigenvalue in linear algebra |
| μ | GREEK SMALL LETTER MU | myoo | `\mu` | a mean (an average) |
| σ | GREEK SMALL LETTER SIGMA | SIG-muh | `\sigma` | a standard deviation; also the sigmoid function |
| Σ | GREEK CAPITAL LETTER SIGMA | capital SIG-muh; as an operation, say “the sum” | `\Sigma, \sum` | add up a list of terms (N.5) |
| π | GREEK SMALL LETTER PI | pie | `\pi` | the number 3.14159…; in reinforcement learning, a policy |
| Π | GREEK CAPITAL LETTER PI | capital pie; as an operation, say “the product” | `\Pi, \prod` | multiply a list of terms (N.7) |
| τ | GREEK SMALL LETTER TAU | taw, or tow to rhyme with “now” | `\tau` | the temperature that divides the logits before softmax |
| φ | GREEK SMALL LETTER PHI | fie or fee | `\phi` | a second set of parameters, a feature function, or an angle |
| ∂ | PARTIAL DIFFERENTIAL | say “partial”; some say “del” or “dee” | `\partial` | a partial derivative: change one input, hold the others fixed (N.15) |
| ∇ | NABLA | NAB-luh; also read “del” or “grad” | `\nabla` | the gradient: all partial derivatives in one list (N.15) |

The last two rows are not Greek letters. Their Unicode names say so: PARTIAL DIFFERENTIAL and NABLA. They sit in this table because they appear beside Greek letters in every training formula.

> **Mental model:** A Greek letter is a name tag from a second alphabet. Read the tag, then look for the sentence that says what it names.

**Say it aloud.**

- $\beta_1 = 0.9$, $\beta_2 = 0.98$ and $\epsilon = 10^{-9}$ (paper §5.3) is read “beta one equals zero point nine, beta two equals zero point nine eight, and epsilon equals ten to the minus nine”.
- $\epsilon_{ls} = 0.1$ (paper §5.4) is read “epsilon sub l s equals zero point one”. The subscript “ls” is a label: label smoothing.
- $\theta \leftarrow \theta - \eta \nabla_\theta L$ is read “theta gets theta minus eta times grad L with respect to theta”. Unit N.15 explains the last part.
- In code a Greek letter is spelled out in Latin letters: `eta`, `theta`, `beta1`, `eps`.

**How to think.**

1. Which letter is it? Match its shape against the table. Watch for look-alikes (see the common mistake).
2. Is it lower case or capital? $\sigma$ and $\Sigma$ are the same letter and mean different things.
3. Does it carry a subscript or a superscript? Read those with N.1 and N.3.
4. Where does the text define it? Search backwards for the first use.
5. If the text is silent, use the habit in the last column as a guess, and mark it as a guess.

**Worked by hand.** Read this sentence from the paper's §5.3: “We used the Adam optimizer with $\beta_1 = 0.9$, $\beta_2 = 0.98$ and $\epsilon = 10^{-9}$.”

- Three Greek symbols appear: beta with subscript 1, beta with subscript 2, and epsilon.
- The subscripts 1 and 2 are labels here. They name two different settings. They are not positions in a list.
- $10^{-9}$ is a power: one divided by ten multiplied by itself nine times, 0.000000001.
- The habit column says epsilon is “a small positive number”. The value $10^{-9}$ fits the habit.
- The paper does not say what the three settings do. It cites the Adam paper for that (Kingma and Ba, 2014; see [Sources](#sources)). [Chapter 18](18_optimization_deep_dive.md) derives them.

**Python, line by line.**

```python
import unicodedata

for symbol in "αβθΣ∂∇":
    print(symbol, unicodedata.name(symbol))
eta = 0.1
theta = [2.0, -1.0]
beta1, beta2, eps = 0.9, 0.98, 1e-9
print(eta, theta, beta1, beta2, eps)
try:
    exec("lambda = 0.01")
except SyntaxError as error:
    print("SyntaxError:", error.msg)
lam = 0.01
print(lam)
```

**What each line does.**

- Lines 3 and 4: A string is a sequence of characters, so the loop visits six symbols. `unicodedata.name` returns the name assigned to each character [from docs](https://docs.python.org/3/library/unicodedata.html#unicodedata.name).
- Lines 5 to 7: The usual code spellings. `1e-9` is how Python writes $10^{-9}$ (1D, scientific notation).
- Lines 9 to 12: `lambda` is a reserved word of the Python language, so it cannot be a variable name [from docs](https://docs.python.org/3/reference/lexical_analysis.html#keywords). `exec` runs the string as code so that the block can catch the error and continue.
- Line 13: The common workaround is the shorter spelling `lam`.

**Predict, then run.** Write the nine lines of output. Guess the six Unicode names from the table.

**[run here]**

```text
α GREEK SMALL LETTER ALPHA
β GREEK SMALL LETTER BETA
θ GREEK SMALL LETTER THETA
Σ GREEK CAPITAL LETTER SIGMA
∂ PARTIAL DIFFERENTIAL
∇ NABLA
0.1 [2.0, -1.0] 0.9 0.98 1e-09
SyntaxError: invalid syntax
0.01
```

**Common mistake: confusing look-alike symbols.** Five pairs cause most misreadings. $\epsilon$ (epsilon, a small number) and $\in$ (“is in”, unit N.8). $\Sigma$ (the sum sign) and $\sigma$ (a standard deviation). $\partial$ (partial) and $\delta$ (delta). $\nu$ (the Greek letter nu) and the Latin $v$. $\rho$ (the Greek letter rho) and the Latin $p$. Catch a misreading by reading the whole line aloud: “x epsilon R” makes no sense as a sentence, while “x is in R” does.

### ✅ Check yourself

1. Name and say each symbol, and give its usual meaning in this program: $\eta$, $\theta$, $\lambda$, $\tau$, $\nabla$. Which two symbols in the table are not Greek letters, and how does the table show it?

<details><summary>Worked solution</summary>

$\eta$: eta, “AY-tuh”, the learning rate. $\theta$: theta, “THAY-tuh”, all the parameters of a model. $\lambda$: lambda, “LAM-duh”, the strength of a penalty such as weight decay. $\tau$: tau, the temperature that divides the logits. $\nabla$: nabla, read “del” or “grad”, the gradient. The two signs that are not Greek letters are ∂ and ∇. Every Greek row has a Unicode name that starts with GREEK. The names of ∂ and ∇ are PARTIAL DIFFERENTIAL and NABLA.

</details>

Next: [N.5 Summation](#sigma).

<a id="sigma"></a>
## N.5 Summation: $\sum$

**Prerequisites.** N.1 (subscripts) and N.4 (the capital sigma).

**In plain words.** Adding up many numbers is the most common operation in this program. Writing $x_1 + x_2 + x_3 + \dots$ takes space, so mathematics has a compact sign for “add all of these”. The sign is a capital Greek sigma, $\Sigma$, for “sum”. Small print around the sigma says which terms to add: a counter, where the counter starts, and where it stops. The notation is a loop written on paper.

**Definition.**

$$\sum_{i=1}^{n} x_i = x_1 + x_2 + \dots + x_n$$

The parts have names. The letter under the sigma, $i$, is the **index**. The number it starts at, below the sigma, is the **lower bound**. The number it stops at, above the sigma, is the **upper bound**. The upper bound is included. The expression to the right of the sigma is the **term**. The index takes every whole number from the lower bound to the upper bound, one at a time. For each value, compute the term. Add all the terms. For integer bounds with upper bound at least lower bound, the number of terms is upper bound − lower bound + 1. Otherwise there are no terms. The rule for both cases is `max(0, upper - lower + 1)`.

> **Mental model:** $\sum$ is a `for` loop with a running total. The bounds are the `range`. The term is the loop body.

**Say it aloud.**

- $\sum_{i=1}^{n} x_i$ is read “the sum from i equals one to n of x sub i”.
- $\sum_{i=1}^{4} i^2$ is read “the sum from i equals one to four of i squared”.
- $\sum_i x_i$, with no bounds, is read “the sum over i of x sub i”. It means “over every value of $i$ that makes sense”, which is every entry of $x$.
- `sum(x)` is read “sum of x”. `total = total + term` is read “total gets total plus term”.

**How to think.**

1. What is the index, and what are its bounds? Write them down: “$i$ goes 1, 2, 3, 4”.
2. What is the term? Cover the sigma with your hand and read what is left.
3. Substitute each index value into the term. Write the terms in a row with plus signs between them. This is **unrolling** the sum.
4. Add.
5. For the code: does the text count from 1? Then the loop is `range(lower, upper + 1)`, because `range` stops before its second argument.

**Worked by hand.** Compute $\sum_{i=1}^{4} i^2$.

- Index $i$, lower bound 1, upper bound 4. The index takes the values 1, 2, 3, 4. That is $4 - 1 + 1 = 4$ terms.
- The term is $i^2$.
- $i = 1$: $1^2 = 1$. $i = 2$: $2^2 = 4$. $i = 3$: $3^2 = 9$. $i = 4$: $4^2 = 16$.
- Unrolled: $1 + 4 + 9 + 16$.
- Add left to right: $1 + 4 = 5$, then $5 + 9 = 14$, then $14 + 16 = 30$.

The script prints the same trace for any bounds:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py sigma 1 4
```

```text
sum from i = 1 to 4 of i^2
say: "the sum from i equals 1 to 4 of i squared"
number of terms: 4 - 1 + 1 = 4
  i   term i^2   running total
  1          1               1
  2          4               5
  3          9              14
  4         16              30
unrolled: 1 + 4 + 9 + 16 = 30
sum(...) agrees: True   np.sum agrees: True
```

Three facts follow from the definition.

- **The index is a dummy.** $\sum_{i=1}^{4} i^2$ and $\sum_{k=1}^{4} k^2$ are the same number. The index letter exists only inside the sum, like a loop variable.
- **An empty sum is 0.** If the upper bound is below the lower bound, no index value exists, nothing is added, and the result is 0. Zero is the starting value of the running total.
- **A sum over a list.** With $x = (5, 8, 2)$: $\sum_{i=1}^{3} x_i = 5 + 8 + 2 = 15$.

**Python, line by line.**

```python
x = [5, 8, 2]
n = len(x)
total = 0
for i in range(1, n + 1):
    total = total + x[i - 1]
    print("i =", i, " term =", x[i - 1], " running total =", total)
print(total)
print(sum(x))
print(sum(i ** 2 for i in range(1, 5)))
print(sum(i ** 2 for i in range(1, 4)))
print(sum([]))
```

**What each line does.**

- Line 3: The running total starts at 0, before any term is added.
- Line 4: The index runs from the lower bound 1 to the upper bound `n`. The `+ 1` includes the upper bound.
- Line 5: Add the term $x_i$, which is `x[i - 1]`.
- Line 8: `x[i - 1] for i in range(1, n + 1)` is a **generator expression**. Read the `for` part first: take each `i` in the range, then supply `x[i - 1]` to `sum`. It supplies one value at a time, without building a list. For these integers, the built-in `sum` returns the same total as the loop. For floats, Python 3.12 and later use an improved summation algorithm; `sum` need not match repeated `total = total + value` [from docs](https://docs.python.org/3/library/functions.html#sum).
- Line 9: The term can be any expression of the index. This line is $\sum_{i=1}^{4} i^2$.
- Line 10: The same line with the stop value 4 where 5 is needed. See the common mistake.
- Line 11: The sum of an empty list is the start value, 0.

**Predict, then run.** Write the eight lines of output.

**[run here]**

```text
i = 1  term = 5  running total = 5
i = 2  term = 8  running total = 13
i = 3  term = 2  running total = 15
15
15
30
14
0
```

**Common mistake: losing the last term.** The upper bound on the page is included. The stop value of `range` is not. Translating $\sum_{i=1}^{4}$ as `range(1, 4)` drops the term for $i = 4$ and gives 14, not 30. No error is raised. Catch it by counting terms: the page promises $4 - 1 + 1 = 4$ terms, and `len(range(1, 4))` is 3.

### ✅ Check yourself

1. Read aloud, unroll and compute $\sum_{k=2}^{5} 2k$. Write the Python one-liner that computes it.

<details><summary>Worked solution</summary>

“The sum from k equals two to five of two k.” The index $k$ takes the values 2, 3, 4, 5: that is $5 - 2 + 1 = 4$ terms. The term is $2k$: 4, 6, 8, 10. Unrolled: $4 + 6 + 8 + 10 = 28$. In Python: `sum(2 * k for k in range(2, 6))`. The stop value is 6, one more than the upper bound.

</details>

Next: [N.6 Sums over a grid](#double-sum).

<a id="double-sum"></a>
## N.6 Sums over a grid: `axis`, double sums and their order

**Prerequisites.** N.2 (two subscripts) and N.5 (summation).

**In plain words.** A matrix has two subscripts, so a sum over a matrix must say which subscript it runs over. Summing over the column subscript adds across each row and leaves one total per row. Summing over the row subscript adds down each column and leaves one total per column. Summing over both leaves one number. NumPy names the two subscripts **axis 0** (the row subscript) and **axis 1** (the column subscript). The `axis` argument of `np.sum` says which subscript the sum runs over. That subscript disappears from the result.

**Definition.** For a matrix $A$ with $m$ rows and $n$ columns:

- $\sum_{j=1}^{n} A_{ij}$ is the total of row $i$. The index $j$ is summed away. The index $i$ is still free, so the result is a list with one entry per row.
- $\sum_{i=1}^{m} A_{ij}$ is the total of column $j$. The result is a list with one entry per column.
- $\sum_{i=1}^{m} \sum_{j=1}^{n} A_{ij}$ is a **double sum**. Work from the inside out: the inner sum gives each row total, and the outer sum adds the row totals. The result is one number.

A subscript that a sigma runs over is **bound**. A subscript with no sigma is **free**. The free subscripts tell you the shape of the result.

> **Mental model:** A sigma eats one subscript. Count the subscripts on the term, subtract the ones that are eaten, and what remains is the shape of the answer.

**Say it aloud.**

- $\sum_{j} A_{ij}$ is read “the sum over j of A sub i j”. Add: “one total for each row i”.
- $\sum_{i}\sum_{j} A_{ij}$ is read “the sum over i, the sum over j, of A sub i j”, or “the double sum over i and j”.
- `np.sum(A, axis=1)` is read “sum A along axis one”. Add: “the column index is summed away; one total per row”.

**How to think.**

1. Which subscripts does the term carry? For $A_{ij}$: $i$ and $j$.
2. Which subscripts have a sigma? Those are summed away.
3. Which subscripts are left free? They give the shape of the result.
4. For NumPy: the first subscript is axis 0 and the second is axis 1. Pass the axis of the summed subscript.
5. For a double sum: do the inner sigma first, with the outer index held fixed.

**Worked by hand.** Let $A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}$, shape $(2, 3)$.

- Row totals, $\sum_{j=1}^{3} A_{ij}$. For $i = 1$: $1 + 2 + 3 = 6$. For $i = 2$: $4 + 5 + 6 = 15$. Result: $(6, 15)$, one entry per row.
- Column totals, $\sum_{i=1}^{2} A_{ij}$. For $j = 1$: $1 + 4 = 5$. For $j = 2$: $2 + 5 = 7$. For $j = 3$: $3 + 6 = 9$. Result: $(5, 7, 9)$, one entry per column.
- Double sum, rows first: $\sum_{i}\left(\sum_{j} A_{ij}\right) = 6 + 15 = 21$.
- Double sum, columns first: $\sum_{j}\left(\sum_{i} A_{ij}\right) = 5 + 7 + 9 = 21$.

Both orders give 21. This is not luck. In exact arithmetic, a finite double sum adds the same six numbers either way, and addition gives the same total in any order and any grouping. Stored floats can round differently in different orders (N.13). So for fixed bounds, $\sum_i \sum_j A_{ij} = \sum_j \sum_i A_{ij}$.

One case needs care. When the inner bound depends on the outer index, the two sigmas cannot simply trade places. In $\sum_{i=1}^{3} \sum_{j=1}^{i} 1$, the inner sum runs up to $i$. For $i = 1$ it has 1 term, for $i = 2$ it has 2, for $i = 3$ it has 3: the total is $1 + 2 + 3 = 6$. Writing $\sum_{j=1}^{i} \sum_{i=1}^{3}$ would be meaningless, because the outer bound would use $i$ before any sigma defines it.

**Python, line by line.**

```python
import numpy as np

A = [[1, 2, 3],
     [4, 5, 6]]
rows_first = 0
for i in range(2):
    row_total = 0
    for j in range(3):
        row_total = row_total + A[i][j]
    print("row", i + 1, "total", row_total)
    rows_first = rows_first + row_total
cols_first = 0
for j in range(3):
    col_total = 0
    for i in range(2):
        col_total = col_total + A[i][j]
    print("column", j + 1, "total", col_total)
    cols_first = cols_first + col_total
print(rows_first, cols_first)
B = np.array(A)
print(np.sum(B, axis=1))
print(np.sum(B, axis=0))
print(np.sum(B))
print(sum(1 for i in range(1, 4) for j in range(1, i + 1)))
```

**What each line does.**

- Lines 6 to 11: The outer loop fixes a row. The inner loop is the inner sigma: it adds across that row. These loops use Python indexes 0 and 1 directly, and the `print` adds one to show the mathematical row number.
- Lines 13 to 18: The loops trade places. Now the inner loop adds down one column.
- Line 19: The two grand totals.
- Line 21: `np.sum` sums array elements over the given axis [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sum.html). Axis 1 is the column index. It is summed away, and one total per row remains.
- Line 22: Axis 0 is the row index. One total per column remains.
- Line 23: With no `axis`, `np.sum` sums all of the elements [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sum.html).
- Line 24: The double sum whose inner bound depends on the outer index.

**Predict, then run.** Write the ten lines of output.

**[run here]**

```text
row 1 total 6
row 2 total 15
column 1 total 5
column 2 total 7
column 3 total 9
21 21
[ 6 15]
[5 7 9]
21
6
```

**Common mistake: reading `axis=0` as “sum each row”.** The axis names the subscript that is summed away. It does not name what survives. `axis=0` removes the row index, so rows are added together and one total per column survives. Catch it with shapes. The input has shape $(2, 3)$. Removing axis 0 leaves shape $(3,)$: three numbers, so they must be column totals. Removing axis 1 leaves shape $(2,)$: two numbers, the row totals.

### ✅ Check yourself

1. Let $C = \begin{pmatrix} 1 & 0 \\ 2 & 5 \\ 3 & 3 \end{pmatrix}$. Compute $\sum_{i=1}^{3} C_{i2}$ and say it aloud. Give `np.sum(C, axis=1)` and its shape. Compute the double sum in both orders.

<details><summary>Worked solution</summary>

“The sum from i equals one to three of C sub i two.” The second subscript is fixed at 2, so this adds down column 2: $0 + 5 + 3 = 8$. `np.sum(C, axis=1)` sums away the column index and leaves one total per row: $1 + 0 = 1$, $2 + 5 = 7$, $3 + 3 = 6$, so `[1 7 6]` with shape $(3,)$. Rows first: $1 + 7 + 6 = 14$. Columns first: column 1 is $1 + 2 + 3 = 6$, column 2 is 8, and $6 + 8 = 14$. The two orders agree.

</details>

Next: [N.7 Product](#product).

<a id="product"></a>
## N.7 Product: $\prod$, and why logs turn products into sums

**Prerequisites.** N.5. The logarithm and its product rule from [Exponents and logarithms 1D](00_math_foundations_1d_exponents_and_logarithms.md#log-rules).

**In plain words.** The product sign works exactly like the sum sign, with multiplication in place of addition. It is a capital Greek pi, $\Pi$, for “product”. It has the same index, the same bounds and a term. The running result starts at 1, not 0, because multiplying by 1 changes nothing. Products of many small numbers become too small for a computer to store. The logarithm repairs that: the logarithm of a product equals the sum of the logarithms. This is why language models add log-probabilities where the mathematics multiplies probabilities.

**Definition.**

$$\prod_{i=1}^{n} x_i = x_1 \times x_2 \times \dots \times x_n \qquad\text{and}\qquad \ln\left(\prod_{i=1}^{n} x_i\right) = \sum_{i=1}^{n} \ln x_i \quad\text{(every } x_i > 0\text{)}.$$

An empty product is 1. The second equation is the product rule of logarithms, $\ln(ab) = \ln a + \ln b$, applied $n - 1$ times.

> **Mental model:** $\prod$ is the same `for` loop as $\sum$. The total starts at 1, and the loop body multiplies.

**Say it aloud.**

- $\prod_{i=1}^{n} x_i$ is read “the product from i equals one to n of x sub i”.
- $\ln \prod_i x_i = \sum_i \ln x_i$ is read “the log of the product over i of x sub i equals the sum over i of the log of x sub i”. Short form: “the log of a product is the sum of the logs”.
- `math.prod(x)` is read “math dot prod of x”.

**How to think.**

1. Index, bounds, term: the same three questions as for a sum.
2. Unroll with times signs between the terms.
3. Multiply left to right.
4. Are the terms probabilities, or are there many of them? Then expect the product to be tiny. Take the logarithm of each term and add.

**Worked by hand.**

- $\prod_{i=1}^{4} i = 1 \times 2 \times 3 \times 4$. Left to right: $1 \times 2 = 2$, $2 \times 3 = 6$, $6 \times 4 = 24$.
- Let $p = (0.5, 0.25, 0.1)$. Then $\prod_{i=1}^{3} p_i = 0.5 \times 0.25 \times 0.1$. First $0.5 \times 0.25 = 0.125$. Then $0.125 \times 0.1 = 0.0125$.
- The same product through logarithms: $\ln 0.5 + \ln 0.25 + \ln 0.1$. The Python block computes this sum and shows that it equals $\ln 0.0125$.
- Two hundred probabilities of 0.01 each: the product is $0.01^{200} = 10^{-400}$. The smallest positive float is about $5 \times 10^{-324}$ (1D, the underflow unit), so the stored product is exactly 0.0. The sum of logs is $200 \times \ln 0.01$, an ordinary negative number.

**Python, line by line.**

```python
import math
import numpy as np

p = [0.5, 0.25, 0.1]
product = 1
for value in p:
    product = product * value
    print("times", value, "gives", product)
print(math.prod(p), float(np.prod(p)))
log_sum = 0.0
for value in p:
    log_sum = log_sum + math.log(value)
print(round(log_sum, 6), round(math.log(product), 6))
many = [0.01] * 200
print(math.prod(many))
print(round(sum(math.log(value) for value in many), 2))
print(math.prod([]))
```

**What each line does.**

- Line 5: The running product starts at 1.
- Lines 6 to 8: Multiply in one term per pass.
- Line 9: `math.prod` calculates the product of all the elements of its input, with a start value of 1 [from docs](https://docs.python.org/3/library/math.html#math.prod). `np.prod` returns the product of array elements [from docs](https://numpy.org/doc/stable/reference/generated/numpy.prod.html).
- Lines 10 to 12: The sum of the logarithms. `math.log` with one argument returns the natural logarithm [from docs](https://docs.python.org/3/library/math.html#math.log).
- Line 13: The sum of logs and the log of the product, both rounded to six places.
- Line 14: A list of 200 copies of 0.01.
- Line 15: Their product underflows.
- Line 16: Their log-sum does not.
- Line 17: The empty product.

**Predict, then run.** Write the eight lines of output.

**[run here]**

```text
times 0.5 gives 0.5
times 0.25 gives 0.125
times 0.1 gives 0.0125
0.0125 0.0125
-4.382027 -4.382027
0.0
-921.03
1
```

**Common mistake: starting the product at 0.** A hand that has just written `total = 0` for a sum writes `product = 0` for a product. Then every result is 0, because zero times anything is zero. No error is raised. Catch it with a product you know: `math.prod([2, 3])` must be 6. A second trap is reading the capital $\Pi$ as the number $\pi$. The capital letter with bounds under and over it is always the product sign.

### ✅ Check yourself

1. Read aloud, unroll and compute $\prod_{k=1}^{3} 2k$. Then write $\ln$ of that product as a sum of three logarithms.

<details><summary>Worked solution</summary>

“The product from k equals one to three of two k.” The terms are $2 \times 1 = 2$, $2 \times 2 = 4$ and $2 \times 3 = 6$. Unrolled: $2 \times 4 \times 6$. Left to right: $2 \times 4 = 8$, then $8 \times 6 = 48$. The log of the product is the sum of the logs: $\ln 48 = \ln 2 + \ln 4 + \ln 6$. In Python, `math.log(48)` and `math.log(2) + math.log(4) + math.log(6)` agree to 15 decimal places.

</details>

For every step of sums and products, with Python traces, empty ranges, reindexing and nested bounds, work through [Math 1F: Sigma and Pi](00_math_foundations_1f_sigma_pi.md).

Next: [N.8 Sets](#sets).

<a id="sets"></a>
## N.8 Sets: $\in$, $\subset$, $\mathbb{R}$, $\mathbb{R}^n$, $\mathbb{R}^{m\times n}$

**Prerequisites.** N.1 and N.2.

**In plain words.** A **set** is a collection of distinct things, with no order. The things in it are its **elements**. Papers use sets mostly for one job: to say what kind of object a symbol is. “$x$ is a list of 512 real numbers” becomes four symbols: $x \in \mathbb{R}^{512}$. A **real number** is any number on the number line: whole numbers, fractions, and decimals that never end. The set of all real numbers has its own letter, $\mathbb{R}$, drawn with a double stroke.

**Definition.**

- $\{1, 2, 3\}$ is the set whose elements are 1, 2 and 3. Curly braces list the elements. Order and repeats do not matter: $\{3, 1, 2, 2\}$ is the same set.
- $a \in S$ means $a$ is an element of $S$. $a \notin S$ means it is not.
- $A \subset B$ means every element of $A$ is also an element of $B$: $A$ is a **subset** of $B$. Some authors write $\subseteq$ to stress that $A$ may equal $B$.
- $\mathbb{R}$ is the set of real numbers. $\mathbb{R}^n$ is the set of all lists of $n$ real numbers. $\mathbb{R}^{m \times n}$ is the set of all matrices of real numbers with $m$ rows and $n$ columns.

So “$x \in \mathbb{R}^d$” means “$x$ is a list of $d$ real numbers”, and “$W \in \mathbb{R}^{m \times n}$” means “$W$ is a grid of real numbers with $m$ rows and $n$ columns”. The superscript on $\mathbb{R}$ is neither a power of a number nor a label. It is the shape.

> **Mental model:** “$\in \mathbb{R}^{\text{something}}$” is a shape declaration. The superscript is what `.shape` prints.

**Say it aloud.**

- $a \in S$ is read “a is in S” or “a is an element of S”.
- $x \in \mathbb{R}$ is read “x is in R” or “x is a real number”.
- $x \in \mathbb{R}^d$ is read “x is in R d”. Say the meaning too: “x is a list of d real numbers”.
- $W \in \mathbb{R}^{m \times n}$ is read “W is in R m by n”. Meaning: “W is an m by n matrix of real numbers”.
- $A \subset B$ is read “A is a subset of B”.
- `2 in S` is read “two in S”.

**How to think.**

1. Is the sign $\in$ (is in) or $\epsilon$ (epsilon)? $\in$ sits between a thing and a collection.
2. What is the collection? Braces list the elements. $\mathbb{R}$ with a superscript states a shape.
3. Translate the shape. One number in the superscript: a list of that length. Two numbers joined by $\times$: rows, then columns.
4. How many numbers does the object hold in total? For $\mathbb{R}^{m \times n}$: $m$ times $n$.

**Worked by hand.**

- Let $S = \{1, 2, 3\}$. Then $2 \in S$ and $5 \notin S$.
- $\{1, 2\} \subset S$, because 1 is in $S$ and 2 is in $S$. $\{1, 5\}$ is not a subset of $S$, because 5 is not in $S$.
- $x = (0.5, -1, 2)$ is three real numbers, so $x \in \mathbb{R}^3$.
- The paper's §3.2.2 states $W_i^Q \in \mathbb{R}^{d_\text{model} \times d_k}$. With the paper's values $d_\text{model} = 512$ and $d_k = 64$, this says: $W_i^Q$ is a matrix with 512 rows and 64 columns. It holds $512 \times 64 = 32768$ numbers. The $i$ is a subscript label (which attention head) and the $Q$ is a superscript label (for queries).

**Python, line by line.**

```python
import numpy as np

S = {1, 2, 3}
print(2 in S, 5 in S)
print({1, 2} <= S, {1, 5} <= S)
print({3, 1, 2, 2} == S)
print(type({}), type(set()))
x = np.array([0.5, -1.0, 2.0])
print(x.shape, x.shape == (3,))
W = np.zeros((2, 3))
print(W.shape, W.size)
print(512 * 64)
```

**What each line does.**

- Line 3: Braces around values build a Python set, an unordered collection of distinct objects [from docs](https://docs.python.org/3/library/stdtypes.html#set-types-set-frozenset).
- Line 4: `in` tests membership [from docs](https://docs.python.org/3/reference/expressions.html#membership-test-operations). This is $\in$.
- Line 5: `<=` between two sets tests whether every element of the left set is in the right set [from docs](https://docs.python.org/3/library/stdtypes.html#frozenset.issubset). This is $\subset$.
- Line 6: Order and repeats do not matter.
- Line 7: A trap. Empty braces build an empty dictionary, not an empty set. An empty set is written `set()` [from docs](https://docs.python.org/3/tutorial/datastructures.html#sets).
- Lines 8 and 9: An array of three floats. Its shape is `(3,)`: the code form of $x \in \mathbb{R}^3$. The comma marks a tuple with one entry.
- Lines 10 and 11: A matrix of zeros with 2 rows and 3 columns: $W \in \mathbb{R}^{2 \times 3}$. `W.size` is the total count of numbers.
- Line 12: The count of numbers in the paper's $W_i^Q$.

A float is not a real number in the full sense. A float stores a finite number of digits (Arithmetic 1A unit 31), and the real numbers include decimals that never end. “$x \in \mathbb{R}^d$” on paper becomes “an array of $d$ floats” in code.

**Predict, then run.** Write the seven lines of output.

**[run here]**

```text
True False
True False
True
<class 'dict'> <class 'set'>
(3,) True
(2, 3) 6
32768
```

**Common mistake: treating $\mathbb{R}^{2 \times 3}$ as $\mathbb{R}^6$.** Both hold six numbers. They are different shapes: a 2-by-3 grid is not a flat list of six, and NumPy will refuse or silently mis-align operations that mix them. Catch it by printing `.shape` and comparing it with the superscript on $\mathbb{R}$, symbol for symbol. A second trap is the order: $\mathbb{R}^{m \times n}$ puts rows first, as in N.2.

### ✅ Check yourself

1. The paper's feed-forward network (unit N.19) uses $W_1$ and $b_1$. In the tiny case of this lesson, $W_1 \in \mathbb{R}^{2 \times 3}$ and $b_1 \in \mathbb{R}^{3}$. Say each statement aloud, give the shape that NumPy would print for each, and count the numbers each object holds.

<details><summary>Worked solution</summary>

“W one is in R two by three”: a matrix of real numbers with 2 rows and 3 columns. NumPy prints `(2, 3)`. It holds $2 \times 3 = 6$ numbers. “b one is in R three”: a list of 3 real numbers. NumPy prints `(3,)`. It holds 3 numbers. The subscripts 1 on $W_1$ and $b_1$ are labels (the first layer's weights and bias), not positions.

</details>

Next: [N.9 Functions](#functions).

<a id="functions"></a>
## N.9 Functions: $f: A \to B$, $f(x;\theta)$, $f \circ g$

**Prerequisites.** N.8 (sets) and Python functions from [Prime numbers 1B, P.2](00_math_foundations_1b_prime_numbers.md).

**In plain words.** A **function** is a rule that takes an input and returns exactly one output. The same input always gives the same output. Three pieces of notation describe functions. The first says what kind of input the function accepts and what kind of output it returns. The second separates the input from the adjustable settings of the rule, which are called **parameters**. The third chains two functions: the output of one becomes the input of the next.

**Definition.**

- $f: A \to B$ says: $f$ accepts any element of the set $A$ and returns an element of the set $B$. $A$ is the **domain**. $B$ is the **codomain**.
- $f(x)$ is the output of $f$ for the input $x$.
- $f(x; \theta)$ is the output for the input $x$ when the parameters have the value $\theta$. The semicolon separates “what you feed in” from “what the rule is set to”. Training changes $\theta$. Using the model changes $x$.
- $(f \circ g)(x) = f(g(x))$ is the **composition** of $f$ and $g$. Apply $g$ first, then $f$. The function nearest to $x$ acts first.

> **Mental model:** A function is a machine with an input slot and an output slot. The parameters are the dials on its side. Composition bolts two machines together, output to input.

**Say it aloud.**

- $f: A \to B$ is read “f maps A to B” or “f from A to B”.
- $f: \mathbb{R}^n \to \mathbb{R}$ is read “f maps R n to R”. Meaning: “f takes a list of n real numbers and returns one real number”.
- $f(x)$ is read “f of x”. It is never “f times x”.
- $f(x; \theta)$ is read “f of x, with parameters theta” or “f of x given theta”.
- $f \circ g$ is read “f after g” or “f composed with g”. $(f \circ g)(x)$ is read “f of g of x”.
- `def f(x: float) -> float:` is read “define f, taking x, a float, returning a float”.

**How to think.**

1. What goes in? Read the domain, or the shape of $x$.
2. What comes out? Read the codomain.
3. Which symbols are inputs and which are parameters? Parameters come after the semicolon, or are named in the text.
4. For a composition, find the innermost function. Compute it first. Feed its output outward, one function at a time.

**Worked by hand.** Let $f(x) = x + 1$ and $g(x) = 2x$. Both map $\mathbb{R}$ to $\mathbb{R}$.

- $f(3) = 3 + 1 = 4$. $g(3) = 2 \times 3 = 6$.
- $(f \circ g)(3) = f(g(3))$. Innermost first: $g(3) = 6$. Then $f(6) = 6 + 1 = 7$.
- $(g \circ f)(3) = g(f(3))$. Innermost first: $f(3) = 4$. Then $g(4) = 2 \times 4 = 8$.
- The two orders give 7 and 8. Composition depends on order.
- Parameters: let $f(x; \theta) = \theta_1 x + \theta_2$, a straight line whose slope and height are the parameters. With $\theta = (2, -1)$ and $x = 3$: $2 \times 3 + (-1) = 5$. Keep $x = 3$ and change the parameters to $\theta = (0, 4)$: $0 \times 3 + 4 = 4$. Same input, different rule, different output.

A Transformer is a composition. Each layer is a function from $\mathbb{R}^{n \times d_\text{model}}$ to $\mathbb{R}^{n \times d_\text{model}}$, and the encoder applies $N = 6$ of them in a chain (paper §3.1): layer 6 after layer 5 after … after layer 1.

**Python, line by line.**

```python
def f(x: float) -> float:
    return x + 1

def g(x: float) -> float:
    return 2 * x

def compose(outer, inner):
    def composed(x):
        return outer(inner(x))
    return composed

print(f(3), g(3))
print(f(g(3)), g(f(3)))
f_after_g = compose(f, g)
print(f_after_g(3))

def line(x: float, theta: list[float]) -> float:
    return theta[0] * x + theta[1]

print(line(3, [2, -1]))
print(line(3, [0, 4]))
```

**What each line does.**

- Lines 1 and 2: `def` defines the function. The annotations `x: float` and `-> float` are the code form of $f: \mathbb{R} \to \mathbb{R}$. They are notes for the reader and for checking tools. Python does not enforce them when the program runs [from docs](https://docs.python.org/3/library/typing.html).
- Lines 7 to 10: `compose` takes two functions and returns a new function. The new function applies `inner` first and `outer` second: this is $f \circ g$ with `outer` as $f$.
- Line 13: Both orders, written directly as nested calls.
- Lines 14 and 15: The composed function is a value with a name, and it is called like any function.
- Lines 17 and 18: The parameters are a second argument. $\theta_1$ is `theta[0]` and $\theta_2$ is `theta[1]`, by the rule of N.1.
- Lines 20 and 21: The same input with two different parameter settings.

**Predict, then run.** Write the five lines of output.

**[run here]**

```text
4 6
7 8
7
5
4
```

**Common mistake: applying a composition left to right.** $f \circ g$ is written with $f$ first, and the eye wants to apply $f$ first. The definition says the opposite: $(f \circ g)(x) = f(g(x))$, so $g$ acts first. Catch it by rewriting every composition as nested parentheses before computing, and then working from the innermost pair outward.

### ✅ Check yourself

1. Let $h(x) = x^2$ and $k(x) = x - 3$. Compute $(h \circ k)(5)$ and $(k \circ h)(5)$, and say each aloud. Then read aloud: $\text{FFN}: \mathbb{R}^{d_\text{model}} \to \mathbb{R}^{d_\text{model}}$.

<details><summary>Worked solution</summary>

“h of k of five”: innermost first, $k(5) = 5 - 3 = 2$, then $h(2) = 2^2 = 4$. “k of h of five”: innermost first, $h(5) = 25$, then $k(25) = 25 - 3 = 22$. The orders differ: 4 and 22. The last statement is read “F F N maps R d-model to R d-model”: the feed-forward network takes a list of $d_\text{model}$ real numbers and returns a list of the same length.

</details>

Next: [N.10 max and argmax](#argmax).

<a id="argmax"></a>
## N.10 max and argmax

**Prerequisites.** N.1 and N.9.

**In plain words.** Two questions can be asked about the largest entry of a list. “How large is it?” asks for a value. “Where is it?” asks for a position. The first is **max**. The second is **argmax**, short for “the argument of the maximum”: the input (argument) at which the largest value occurs. A language model that picks its most likely next word uses argmax, because it needs to know which word, not how likely.

**Definition.** For a list $x = (x_1, \dots, x_n)$:

- $\max_i x_i$ is the largest value among the entries.
- $\arg\max_i x_i$ is the subscript $i$ at which that largest value occurs. If the largest value occurs more than once, a rule is needed. Python and NumPy return the first position.
- $\max(a, b)$, with two arguments, is the larger of the two numbers $a$ and $b$. $\min$ and $\arg\min$ are the same ideas for the smallest value.

> **Mental model:** max answers “how tall is the tallest person?”. argmax answers “which person is the tallest?”.

**Say it aloud.**

- $\max_i x_i$ is read “the max over i of x sub i”.
- $\arg\max_i x_i$ is read “the arg max over i of x sub i”.
- $\max(0, x)$ is read “the max of zero and x”.
- `np.argmax(x)` is read “n p dot arg max of x”.

**How to think.**

1. Does the formula want a value or a position? “max” returns a value from the list. “argmax” returns an index.
2. Over which index? Read the small letter under the word.
3. Scan the list. Remember the best value so far and where it was.
4. Is the answer a position? Then say which counting convention you use. Mathematics counts from 1. `np.argmax` counts from 0.

**Worked by hand.** Let $x = (3, 9, 4)$.

- Scan. Start with the first entry: best value 3, at position 1.
- Second entry: 9 is larger than 3. Best value 9, at position 2.
- Third entry: 4 is not larger than 9. No change.
- So $\max_i x_i = 9$ and $\arg\max_i x_i = 2$, counting from 1. Python reports position 1, counting from 0. Same entry, two labels.
- Check the link between the two: the entry at the argmax is the max, $x_2 = 9$.
- A tie: for $(7, 2, 7)$ the largest value 7 occurs at positions 1 and 3. The first-occurrence rule gives position 1, which is Python index 0.
- Two arguments: $\max(0, -2) = 0$ and $\max(0, 5) = 5$.

**Python, line by line.**

```python
import numpy as np

x = [3, 9, 4]
best_value = x[0]
best_position = 0
for i in range(1, len(x)):
    if x[i] > best_value:
        best_value = x[i]
        best_position = i
print(best_value, best_position)
print(max(x), x.index(max(x)))
print(int(np.max(x)), int(np.argmax(x)))
print(int(np.argmax([7, 2, 7])))
print(max(0, -2), max(0, 5))
scores = np.array([[1, 5, 2], [8, 0, 3]])
print(np.argmax(scores, axis=1), np.max(scores, axis=1))
```

**What each line does.**

- Lines 4 and 5: Start with the first entry as the best so far.
- Lines 6 to 9: Visit every later entry. Replace the best only when the new entry is strictly larger. The strict `>` is what makes a tie keep the first position.
- Line 11: The built-in `max` returns the largest item of a list, or the largest of two or more arguments [from docs](https://docs.python.org/3/library/functions.html#max). `x.index(value)` returns the index of the first occurrence of the value [from docs](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations).
- Line 12: `np.max` returns the maximum of an array [from docs](https://numpy.org/doc/stable/reference/generated/numpy.max.html). `np.argmax` returns the indices of the maximum values [from docs](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html).
- Line 13: On a tie, `np.argmax` returns the index of the first occurrence [from docs](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html).
- Line 14: The two-argument form.
- Lines 15 and 16: With `axis=1` the column index is searched and removed (N.6), so there is one answer per row.

**Predict, then run.** Write the six lines of output.

**[run here]**

```text
9 1
9 1
9 1
0
0 5
[1 0] [5 8]
```

**Common mistake: reporting the value where the position was asked.** “The model's prediction is 0.6” answers max. “The model's prediction is word number 3” answers argmax. Mixing them produces a word index of 0.6, which is nonsense, or a probability of 3, which is impossible. Catch it by checking the type of the answer: an argmax is a whole number that is a valid index, and a max has the same units as the entries. Then check the counting convention before reporting a position to a person.

### ✅ Check yourself

1. Let $p = (0.1, 0.2, 0.6, 0.1)$. Give $\max_i p_i$ and $\arg\max_i p_i$ (counting from 1). What does `np.argmax(p)` return? What does `np.argmax([0.4, 0.4, 0.2])` return, and why?

<details><summary>Worked solution</summary>

The largest value is 0.6, so $\max_i p_i = 0.6$. It is the third entry, so $\arg\max_i p_i = 3$ counting from 1. `np.argmax(p)` counts from 0 and returns 2. For `[0.4, 0.4, 0.2]` the largest value 0.4 occurs at Python indexes 0 and 1. The first-occurrence rule returns 0.

</details>

Next: [N.11 The indicator and the Kronecker delta](#indicator).

<a id="indicator"></a>
## N.11 The indicator $\mathbb{1}[\cdot]$ and the Kronecker delta $\delta_{ij}$

**Prerequisites.** N.2, N.5 and N.6.

**In plain words.** Formulas sometimes need to say “include this term only when a condition holds”. Mathematics does that with a number that is 1 when the condition is true and 0 when it is false. Multiplying a term by that number keeps the term or erases it. The general form is the **indicator**. Its most common special case, for the condition “these two subscripts are equal”, has its own symbol: the **Kronecker delta**.

**Definition.**

- $\mathbb{1}[c]$ equals 1 if the condition $c$ is true and 0 if it is false. Other spellings of the same thing: $\mathbb{1}\{c\}$, $\mathbb{1}_{c}$, $\mathbf{1}(c)$, $I(c)$, and plain square brackets $[c]$, which Knuth calls Iverson's convention (see [Sources](#sources)).
- $\delta_{ij}$ equals 1 if $i = j$ and 0 if $i \ne j$. So $\delta_{ij} = \mathbb{1}[i = j]$.

Two uses appear throughout this program. A **one-hot** list is all zeros with a single 1 at the correct class $c$: its entry $i$ is $\delta_{ic}$. The **identity matrix** $I$ has ones on its diagonal and zeros elsewhere: $I_{ij} = \delta_{ij}$.

> **Mental model:** An indicator is a light switch written as a number. On is 1. Off is 0. A sum of indicators counts how many switches are on.

**Say it aloud.**

- $\mathbb{1}[x_i > 3]$ is read “the indicator of x sub i greater than three”, or by its meaning: “one if x sub i is greater than three, otherwise zero”.
- $\sum_i \mathbb{1}[x_i > 3]$ is read “the sum over i of the indicator that x sub i is greater than three”. Meaning: “the number of entries greater than three”.
- $\delta_{ij}$ is read “delta i j” or “Kronecker delta i j”. Meaning: “one if i equals j, otherwise zero”.
- `1 if value > 3 else 0` is read as it is written.

**How to think.**

1. What is the condition inside the brackets?
2. For the values at hand, is the condition true or false?
3. Replace the indicator by 1 or 0.
4. If it multiplies a term inside a sum, erase every term whose indicator is 0 and keep the rest.

**Worked by hand.** Let $x = (5, 8, 2)$.

- Count the entries greater than 3: $\sum_{i=1}^{3} \mathbb{1}[x_i > 3]$. Is $5 > 3$? True: 1. Is $8 > 3$? True: 1. Is $2 > 3$? False: 0. Sum: $1 + 1 + 0 = 2$.
- Delta values: $\delta_{22} = 1$ because $2 = 2$. $\delta_{12} = 0$ because $1 \ne 2$.
- Delta picks one entry out of a sum. Fix $i = 2$: $\sum_{j=1}^{3} \delta_{2j}\, x_j = \delta_{21} x_1 + \delta_{22} x_2 + \delta_{23} x_3 = 0 \times 5 + 1 \times 8 + 0 \times 2 = 8 = x_2$. In general $\sum_j \delta_{ij} x_j = x_i$.
- One-hot: with four classes and correct class $c = 3$, the list $(\delta_{1c}, \delta_{2c}, \delta_{3c}, \delta_{4c})$ is $(0, 0, 1, 0)$.

**Python, line by line.**

```python
import numpy as np

x = [5, 8, 2]
count = 0
for value in x:
    count = count + (1 if value > 3 else 0)
print(count)
print(sum(value > 3 for value in x))
print(int(True), int(False), True + True)

def delta(i, j):
    return 1 if i == j else 0

for i in range(1, 4):
    print([delta(i, j) for j in range(1, 4)])
print(np.eye(3, dtype=int))
i = 2
print(sum(delta(i, j) * x[j - 1] for j in range(1, 4)))
c = 3
print([delta(k, c) for k in range(1, 5)])
```

**What each line does.**

- Lines 4 to 6: The indicator as a conditional expression: 1 when the comparison is true, 0 when it is false.
- Line 8: A shortcut. A comparison returns `True` or `False`, and Python's `bool` type is a subclass of `int` with the values 1 and 0 [from docs](https://docs.python.org/3/library/functions.html#bool). So `sum` can add the comparisons directly.
- Line 9: The same fact, shown plainly.
- Lines 11 and 12: The Kronecker delta as a function.
- Lines 14 and 15: Every $\delta_{ij}$ for $i$ and $j$ from 1 to 3, one row per value of $i$.
- Line 16: `np.eye` returns an array with ones on the diagonal and zeros elsewhere [from docs](https://numpy.org/doc/stable/reference/generated/numpy.eye.html). It is the same grid.
- Lines 17 and 18: Delta picks $x_2$ out of the sum.
- Lines 19 and 20: A one-hot list for correct class 3 of 4.

**Predict, then run.** Write the eleven lines of output.

**[run here]**

```text
2
2
1 0 2
[1, 0, 0]
[0, 1, 0]
[0, 0, 1]
[[1 0 0]
 [0 1 0]
 [0 0 1]]
8
[0, 0, 1, 0]
```

**Common mistake: reading $\delta$ without looking at its subscripts.** A bare $\delta$, or $\delta x$, usually means “a small change” (N.4). $\delta_{ij}$ with two subscripts is the Kronecker delta, a 0-or-1 switch. They share a letter and nothing else. Catch it by counting subscripts: two index subscripts mean Kronecker. In the same way, $\mathbb{1}[\cdot]$ with a condition inside is an indicator, while a plain 1 is the number one.

### ✅ Check yourself

1. Compute $\sum_{i=1}^{4} \mathbb{1}[i \text{ is even}] \cdot i$ and $\delta_{33} + \delta_{12}$. Write the one-hot list for 5 classes with correct class $c = 2$.

<details><summary>Worked solution</summary>

The index takes the values 1, 2, 3, 4. The indicator is 0 for 1 and 3 (odd) and 1 for 2 and 4 (even). The sum is $0 \times 1 + 1 \times 2 + 0 \times 3 + 1 \times 4 = 6$. $\delta_{33} = 1$ and $\delta_{12} = 0$, so the second answer is 1. The one-hot list is $(\delta_{12}, \delta_{22}, \delta_{32}, \delta_{42}, \delta_{52}) = (0, 1, 0, 0, 0)$.

</details>

Next: [N.12 Absolute value and norms](#norms).

<a id="norms"></a>
## N.12 Absolute value and norms

**Prerequisites.** N.5. Square roots from Arithmetic 1A. The length of a list of numbers is developed in [2A, the norm unit](00_math_foundations_2a_lists_to_matrix_multiplication.md#norm).

**In plain words.** The **absolute value** of a number is its size without its sign: how far it is from zero. A **norm** is the same idea for a whole list: one number that says how large the list is. The most common norm treats the list as an arrow and measures the arrow's length. Single bars mean absolute value. Double bars mean norm.

**Definition.**

- $|x|$ is $x$ when $x \ge 0$ and $-x$ when $x < 0$.
- $\lVert x \rVert$, also written $\lVert x \rVert_2$, is the **Euclidean norm** (or 2-norm): $\lVert x \rVert_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$.
- $\lVert x \rVert_1 = \sum_{i=1}^{n} |x_i|$ is the **1-norm**.
- $\lVert x \rVert_\infty = \max_i |x_i|$ is the **max norm** (or infinity norm).

Double bars with no subscript mean the 2-norm in this program. Single bars around a set, $|S|$, mean something else: the number of elements in the set.

> **Mental model:** Single bars: drop the sign. Double bars: boil a whole list down to one size. The subscript says which recipe.

**Say it aloud.**

- $|x|$ is read “the absolute value of x”. Some say “mod x”.
- $\lVert x \rVert$ is read “the norm of x”. $\lVert x \rVert_2$ is “the two-norm of x”. $\lVert x \rVert_1$ is “the one-norm of x”.
- $\lVert x \rVert^2$ is read “the norm of x, squared”. Here the superscript 2 is a power and it undoes the square root.
- `np.linalg.norm(v)` is read “n p dot lin alg dot norm of v”.

**How to think.**

1. Single bars or double bars? A number inside single bars: absolute value. A set inside single bars: count. A list inside double bars: norm.
2. Is there a subscript on the double bars? None or 2: square, add, square-root. 1: absolute values, add. $\infty$: absolute values, take the largest.
3. Compute from the inside out: the per-entry step first, then the sum, then the root.

**Worked by hand.**

- $|-3| = 3$, $|3| = 3$, $|0| = 0$.
- Let $x = (3, -4)$. Squares: $3^2 = 9$ and $(-4)^2 = 16$. Sum: $9 + 16 = 25$. Square root: $\sqrt{25} = 5$. So $\lVert x \rVert_2 = 5$.
- $\lVert x \rVert_1 = |3| + |-4| = 3 + 4 = 7$.
- $\lVert x \rVert_\infty = \max(3, 4) = 4$.
- $\lVert x \rVert_2^2 = 25$: the squared norm is the sum of squares, with no root.
- $|\{1, 2, 3\}| = 3$: a set with three elements.

**Python, line by line.**

```python
import math
import numpy as np

print(abs(-3), abs(3), abs(0))
x = [3, -4]
total = 0
for value in x:
    total = total + value * value
print(total, math.sqrt(total))
print(sum(abs(value) for value in x))
print(max(abs(value) for value in x))
v = np.array(x)
print(float(np.linalg.norm(v)), float(np.linalg.norm(v, 1)), float(np.linalg.norm(v, np.inf)))
print(np.abs(v))
print(len({1, 2, 3}))
```

**What each line does.**

- Line 4: `abs` returns the absolute value of a number [from docs](https://docs.python.org/3/library/functions.html#abs).
- Lines 6 to 8: The inner sum $\sum_i x_i^2$ as a loop.
- Line 9: The sum of squares, then its square root [from docs](https://docs.python.org/3/library/math.html#math.sqrt).
- Line 10: The 1-norm.
- Line 11: The max norm.
- Line 13: `np.linalg.norm` computes a matrix or vector norm. With no second argument it returns the 2-norm of a vector. The second argument selects another norm [from docs](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html).
- Line 14: `np.abs` takes the absolute value of each entry [from docs](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html). The result is a list, not one number. It is not a norm.
- Line 15: The count of elements of a set.

**Predict, then run.** Write the seven lines of output.

**[run here]**

```text
3 3 0
25 5.0
7
4
5.0 7.0 4.0
[3 4]
3
```

**Common mistake: forgetting the square root, or adding one that is not there.** $\lVert x \rVert$ is 5 and $\lVert x \rVert^2$ is 25. Formulas for penalties often use the squared norm because it has no root. Reading one as the other changes every number downstream. Catch it with the vector $(3, -4)$: any code for the norm must return 5, and any code for the squared norm must return 25.

### ✅ Check yourself

1. For $x = (1, -2, 2)$ compute $\lVert x \rVert_2$, $\lVert x \rVert_1$ and $\lVert x \rVert_\infty$. Say the first one aloud.

<details><summary>Worked solution</summary>

“The two-norm of x.” Squares: 1, 4, 4. Sum: 9. Root: $\sqrt{9} = 3$. So $\lVert x \rVert_2 = 3$. The 1-norm adds absolute values: $1 + 2 + 2 = 5$. The max norm takes the largest absolute value: 2.

</details>

Next: [N.13 Relation symbols](#relations).

<a id="relations"></a>
## N.13 Relation symbols: $\approx$, $\propto$, $\ll$, $\equiv$, $:=$

**Prerequisites.** Arithmetic 1A (ratios, stored floats). N.5 for one example.

**In plain words.** The equals sign claims that two things are exactly the same. Papers also need weaker and different claims: “nearly the same”, “the same up to a constant multiplier”, “far smaller than”, “the same by definition”. Each has its own sign. Reading one of them as a plain “equals” makes a formula claim more than its author meant.

**Definition.**

| Sign | Read it as | Meaning |
|---|---|---|
| $a \approx b$ | “a is approximately equal to b” | $a$ and $b$ are close. How close is for the text to say. |
| $y \propto x$ | “y is proportional to x” | There is one constant $c$ with $y = c\,x$ for every pair. The ratio $y/x$ never changes. |
| $a \ll b$ | “a is much less than b” | $a$ is so small beside $b$ that it can be ignored in a sum $a + b$. No fixed threshold. |
| $a \equiv b$ | “a is identically equal to b”, or “a is defined as b” | Equal for every value of the variables, or equal by definition. With “mod n” after it, the sign means “leaves the same remainder” ([1B, P.18](00_math_foundations_1b_prime_numbers.md#modular)). |
| $a := b$ | “a is defined as b” | The left side is a new name for the right side. Nothing is being claimed or solved. |
| $a \leftarrow b$ | “a gets b” | Replace the stored value of $a$ by $b$. This is an update step. |

The NIST Digital Library of Mathematical Functions lists $\equiv$ as “equals by definition” (see [Sources](#sources)). The readings of $\propto$ and $\ll$ are common conventions.

> **Mental model:** Every relation sign is a verb. Ask what it claims and how you would test the claim with numbers.

**Say it aloud.**

- $\pi \approx 3.14$ is read “pi is approximately three point one four”.
- $p_i \propto e^{z_i}$ is read “p sub i is proportional to e to the z sub i”.
- $\epsilon \ll 1$ is read “epsilon is much less than one”.
- $d_k := d_\text{model} / h$ is read “d sub k is defined as d-model over h”.
- In Python, `a = b` is read “a gets b”, and `a == b` is read “a equals b?”, a question with a true-or-false answer.

**How to think.**

1. Which sign is it? Compare with the table.
2. What would count as a test? For $\approx$: the difference is small. For $\propto$: the ratio is the same for every pair. For $\ll$: the ratio $a/b$ is tiny.
3. For $:=$ and $\leftarrow$: nothing to test. Record the new name or the new value.

**Worked by hand.**

- $\approx$: $0.1 + 0.2$ as stored floats is 0.30000000000000004 (Arithmetic 1A unit 31). So $0.1 + 0.2 \approx 0.3$ is true, and “$0.1 + 0.2 = 0.3$” is false for floats.
- $\propto$: let $x = (1, 2, 4)$ and $y = (3, 6, 12)$. The ratios are $3/1 = 3$, $6/2 = 3$, $12/4 = 3$. One constant, $c = 3$. So $y \propto x$.
- $\propto$ in softmax (unit N.17): each probability is $p_i = e^{z_i}$ divided by one shared total. So $p_i \propto e^{z_i}$, and the constant $c$ is one over that total.
- $\ll$: Adam's $\epsilon = 10^{-9}$ against 1. The ratio is $10^{-9}$, one part in a billion.
- $:=$: “$d_k := d_\text{model}/h$” with $d_\text{model} = 512$ and $h = 8$ names the number $512 / 8 = 64$. The paper's §3.2.2 uses these values.

**Python, line by line.**

```python
import math

print(0.1 + 0.2 == 0.3)
print(0.1 + 0.2)
print(math.isclose(0.1 + 0.2, 0.3))
x = [1.0, 2.0, 4.0]
y = [3.0, 6.0, 12.0]
print([y[i] / x[i] for i in range(3)])
weights = [math.exp(z) for z in [2.0, 1.0, 0.0]]
total = sum(weights)
p = [w / total for w in weights]
print([round(p[i] / weights[i], 6) for i in range(3)])
print(1e-9 / 1, 1 + 1e-9)
d_model, h = 512, 8
d_k = d_model // h
print(d_k)
print((n := 3) + 1, n)
```

**What each line does.**

- Line 3: `==` asks whether two values are exactly equal. For these floats the answer is `False`.
- Line 5: `math.isclose` returns `True` when two values are close to each other within a tolerance [from docs](https://docs.python.org/3/library/math.html#math.isclose). It is the code form of $\approx$. The Python tutorial explains why 0.1 has no exact binary float and recommends `math.isclose` for such comparisons [from docs](https://docs.python.org/3/tutorial/floatingpoint.html).
- Lines 6 to 8: The test for $\propto$: compute every ratio and see whether they are all the same.
- Lines 9 to 12: The softmax of $(2, 1, 0)$, then each probability divided by its $e^{z_i}$. One shared constant appears.
- Line 13: A tiny number beside 1.
- Lines 14 to 16: A definition in code is a plain assignment with `=`.
- Line 17: Python also has a `:=` sign, and it means something different from the mathematical one. It is an assignment expression: it assigns a value to a name and also returns that value, inside a larger expression [from docs](https://docs.python.org/3/reference/expressions.html#assignment-expressions).

**Predict, then run.** Write the eight lines of output.

**[run here]**

```text
False
0.30000000000000004
True
[3.0, 3.0, 3.0]
[0.090031, 0.090031, 0.090031]
1e-09 1.000000001
64
4 3
```

**Common mistake: testing floats with `==`.** Two computations of the same mathematical quantity can differ in the last stored digit, as the 🔬 Do experiment shows. `==` then reports `False` for values that agree to 15 digits. Catch it by comparing with a tolerance: `math.isclose(a, b)` for two numbers, `np.allclose(A, B)` for two arrays [from docs](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html). A second trap is typing `=` where `==` is meant: `=` changes a value, while `==` asks a question.

### ✅ Check yourself

1. Is $y \propto x$ for $x = (1, 2, 3)$ and $y = (2, 4, 7)$? Show the test. Then say aloud and explain: $\text{lrate} \propto \text{step\_num}^{-0.5}$.

<details><summary>Worked solution</summary>

Compute the ratios: $2/1 = 2$, $4/2 = 2$, $7/3 \approx 2.33$. The ratios are not all the same, so $y$ is not proportional to $x$. One failing pair is enough. The statement is read “l-rate is proportional to step-num to the minus one half”. It means the learning rate equals some constant times $1/\sqrt{\text{step\_num}}$: when the step number becomes four times larger, the learning rate halves. Unit N.21 shows that the paper's Eq. 3 behaves this way after the warmup.

</details>

Next: [N.14 Expectation](#expectation).

<a id="expectation"></a>
## N.14 Expectation $\mathbb{E}$ and “$x \sim p$”

**Prerequisites.** N.5 (sums). Probability as a share between 0 and 1, from [Chance to cross-entropy 4A](00_math_foundations_4a_chance_to_cross_entropy.md#u-expected-value).

**In plain words.** Some quantities are not fixed: a die roll, the next word a model produces. A **distribution** lists each possible value with its probability, and the probabilities add up to 1. To **draw** (or **sample**) from a distribution is to pick one value at random, so that each value comes up with its listed probability. The **expectation** is the long-run average of the draws. It can be computed in two ways. The exact way multiplies each value by its probability and adds. The approximate way draws many samples and takes their plain average.

**Definition.** Let $p$ be a distribution over the values $v_1, \dots, v_n$, with probabilities $p_1, \dots, p_n$.

- $x \sim p$ means “$x$ is drawn from $p$”: $x$ equals $v_i$ with probability $p_i$.
- The expectation of $x$ is $\mathbb{E}_{x \sim p}[x] = \sum_{i=1}^{n} p_i\, v_i$. It is a weighted sum: each value weighted by its probability.
- For any function $f$: $\mathbb{E}_{x \sim p}[f(x)] = \sum_{i=1}^{n} p_i\, f(v_i)$.
- With $N$ samples $x^{(1)}, \dots, x^{(N)}$ drawn from $p$: $\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{N} \sum_{k=1}^{N} f(x^{(k)})$. The superscript $(k)$ is a label (N.3): “sample number k”. The sign is $\approx$, not $=$.

> **Mental model:** $\mathbb{E}$ is an average in which common values count more. A sample average reaches the same place by letting common values simply show up more often.

**Say it aloud.**

- $x \sim p$ is read “x is drawn from p”, “x is distributed as p”, or “x is sampled from p”. The sign $\sim$ is called “tilde”.
- $\mathbb{E}[x]$ is read “the expectation of x” or “the expected value of x”.
- $\mathbb{E}_{x \sim p}[f(x)]$ is read “the expectation, with x drawn from p, of f of x”.
- `rng.choice(values, size=n, p=p)` is read “r n g dot choice of values, size n, with probabilities p”.

**How to think.**

1. What is random? Find the symbol next to $\sim$.
2. What are its possible values and their probabilities? Check that the probabilities add up to 1.
3. What is being averaged? Read the expression inside the square brackets.
4. Exact route: for each value, multiply probability by the bracket expression. Add.
5. Sample route: draw, compute the bracket expression for each draw, take the plain average. Expect an approximate answer.

**Worked by hand.** Let the values be $(1, 2, 3)$ with probabilities $p = (0.5, 0.3, 0.2)$.

- Check: $0.5 + 0.3 + 0.2 = 1.0$.
- $\mathbb{E}[x] = 0.5 \times 1 + 0.3 \times 2 + 0.2 \times 3$. Products: 0.5, 0.6, 0.6. Sum: $0.5 + 0.6 = 1.1$, then $1.1 + 0.6 = 1.7$.
- $\mathbb{E}[x^2] = 0.5 \times 1^2 + 0.3 \times 2^2 + 0.2 \times 3^2 = 0.5 \times 1 + 0.3 \times 4 + 0.2 \times 9$. Products: 0.5, 1.2, 1.8. Sum: 3.5.
- Compare with the plain, unweighted average of the three values: $(1 + 2 + 3)/3 = 2$. That is not the expectation, because the value 1 is more likely than the value 3. The expectation, 1.7, sits nearer to 1.
- The expectation need not be a possible value. No draw ever equals 1.7.

**Python, line by line.**

```python
import numpy as np

values = [1, 2, 3]
p = [0.5, 0.3, 0.2]
expected = 0.0
for i in range(3):
    expected = expected + p[i] * values[i]
    print("add", p[i], "times", values[i], "->", round(expected, 10))
print(round(sum(p[i] * values[i] ** 2 for i in range(3)), 10))
print(round(float(np.sum(np.array(p) * np.array(values))), 10))
rng = np.random.default_rng(0)
for n in [10, 1000, 100000]:
    samples = rng.choice(values, size=n, p=p)
    print(n, round(float(np.mean(samples)), 4))
```

**What each line does.**

- Lines 5 to 8: The weighted sum as a loop, one product per pass. `round(..., 10)` hides the float rounding in the last digit.
- Line 9: $\mathbb{E}[x^2]$: the same weights, with each value squared first.
- Line 10: The NumPy form. Multiplying two arrays of the same shape multiplies entry by entry, and `np.sum` adds the products.
- Line 11: `np.random.default_rng(0)` builds a random generator with seed 0, so the draws are the same on every run [from docs](https://numpy.org/doc/stable/reference/random/generator.html).
- Line 13: `rng.choice` generates a random sample from the given values, with the probabilities passed as `p` [from docs](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html). This line is “$x \sim p$”, performed `n` times.
- Line 14: `np.mean` computes the arithmetic mean, the plain average [from docs](https://numpy.org/doc/stable/reference/generated/numpy.mean.html). No weights appear: the probabilities already acted when the samples were drawn.

**Predict, then run.** Write the first five lines exactly. For the last three lines, write which one you expect to be closest to 1.7.

**[run here]**

```text
add 0.5 times 1 -> 0.5
add 0.3 times 2 -> 1.1
add 0.2 times 3 -> 1.7
3.5
1.7
10 2.0
1000 1.734
100000 1.6967
```

The three sample averages differ from 1.7 and from each other. They are estimates. With seed 0 the largest sample lands closest. A different seed gives different estimates. [Chance to cross-entropy 4A, the simulation unit](00_math_foundations_4a_chance_to_cross_entropy.md#u-simulation) measures how the spread shrinks as the number of samples grows.

**Common mistake: weighting twice.** After drawing samples from $p$, the hand multiplies each sample by its probability again and adds. That counts the probabilities twice and gives a wrong number. The rule: weights go with the exact sum over all possible values; a plain average goes with samples. Catch it on a distribution whose expectation you know by hand, such as this one: the exact sum must give 1.7 and the sample average must land near 1.7.

### ✅ Check yourself

1. A distribution has values $(0, 10)$ with probabilities $(0.9, 0.1)$. Compute $\mathbb{E}[x]$ and $\mathbb{E}[x^2]$. Say the first one aloud. If you drew five samples and got $0, 0, 10, 0, 0$, what is the sample average, and why does it differ from $\mathbb{E}[x]$?

<details><summary>Worked solution</summary>

“The expectation of x.” $\mathbb{E}[x] = 0.9 \times 0 + 0.1 \times 10 = 0 + 1 = 1$. $\mathbb{E}[x^2] = 0.9 \times 0^2 + 0.1 \times 10^2 = 0 + 0.1 \times 100 = 10$. The sample average is $(0 + 0 + 10 + 0 + 0)/5 = 10/5 = 2$. It differs from 1 because five draws are few: the value 10 came up once in five draws, a share of 0.2, where its probability is 0.1. A sample average is an estimate and is marked with $\approx$.

</details>

Next: [N.15 Derivative notation](#derivatives).

<a id="derivatives"></a>
## N.15 Derivative notation: $\frac{dy}{dx}$, $\frac{\partial L}{\partial w}$, $\nabla_\theta L$

**Prerequisites.** N.4 (the signs ∂ and ∇) and N.9 (functions). This unit teaches only how to read the notation and what it means. The mechanics are in [Change to gradient 3A](00_math_foundations_3a_change_to_gradient.md).

**In plain words.** A **derivative** answers one question: if the input goes up by a tiny amount, by how many times that amount does the output change? A derivative of 6 means “the output moves about six times as far as the input, in the same direction”. A negative derivative means the output moves the opposite way. When a function has many inputs, the question is asked for one input at a time, with the others held still. Each answer is a **partial derivative**. The list of all the answers is the **gradient**. Training a network means computing the gradient of the loss and moving every parameter a small step against it.

**Definition.**

- $\frac{dy}{dx}$ is the derivative of $y$ with respect to $x$: the rate at which $y$ changes per unit change in $x$, for a vanishingly small change. For a small step $h$: $\frac{dy}{dx} \approx \frac{y(x + h) - y(x)}{h}$.
- $\frac{\partial L}{\partial w}$ is the partial derivative of $L$ with respect to $w$: the same rate, when $L$ has several inputs and only $w$ changes.
- $\nabla_\theta L$ is the gradient of $L$ with respect to $\theta$: the list of the partial derivatives of $L$ with respect to every entry of $\theta$. It has the same shape as $\theta$.

$\frac{dy}{dx}$ is one symbol. It is written like a fraction, and it is not a fraction of two numbers $dy$ and $dx$: the letters d cannot be cancelled.

> **Mental model:** A derivative is a sensitivity: “output change per unit of input change”. A gradient is a list of sensitivities, one per dial.

**Say it aloud.**

- $\frac{dy}{dx}$ is read “d y d x”, or “the derivative of y with respect to x”.
- $\frac{\partial L}{\partial w}$ is read “partial L partial w”, or “the partial derivative of L with respect to w”. Some people say “del L del w”.
- $\frac{\partial L}{\partial W_{ij}}$ is read “partial L partial W i j”.
- $\nabla_\theta L$ is read “grad L with respect to theta”, “del theta L”, or “the gradient of L with respect to theta”.
- $\theta \leftarrow \theta - \eta \nabla_\theta L$ is read “theta gets theta minus eta times grad L”.

**How to think.**

1. What is on top? That is the output being watched.
2. What is on the bottom? That is the input being nudged.
3. Straight d or curly ∂? Straight: the function has one input. Curly: it has several, and the others are held fixed.
4. Is it ∇? Then the answer is a list, with one entry per parameter. Ask for its shape.
5. Read the value as a sentence: “raising [bottom] by a tiny amount changes [top] by [value] times that amount”.

**Worked by hand.** The numbers below estimate derivatives with a small step $h = 0.001$. They are estimates, marked $\approx$.

- Let $y = x^2$ at $x = 3$. $y(3) = 9$. $y(3.001) = 3.001 \times 3.001 = 9.006001$. Change in $y$: $0.006001$. Divide by $h$: $0.006001 / 0.001 = 6.001$. So $\frac{dy}{dx} \approx 6$ at $x = 3$. Sentence: “near 3, raising x by a tiny amount raises y by about six times that amount”.
- Let $L(w_1, w_2) = w_1^2 + 3 w_2$ at $(w_1, w_2) = (2, 5)$. $L = 4 + 15 = 19$.
- Nudge $w_1$ only: $L(2.001, 5) = 4.004001 + 15 = 19.004001$. Change: $0.004001$. Rate: $4.001$. So $\frac{\partial L}{\partial w_1} \approx 4$.
- Nudge $w_2$ only: $L(2, 5.001) = 4 + 15.003 = 19.003$. Change: $0.003$. Rate: $3$. So $\frac{\partial L}{\partial w_2} = 3$.
- Gradient: $\nabla_w L \approx (4, 3)$. It has two entries because $w$ has two entries.
- One update with $\eta = 0.1$: $w \leftarrow w - \eta \nabla_w L = (2 - 0.1 \times 4,\ 5 - 0.1 \times 3) = (1.6, 4.7)$.

**Python, line by line.**

```python
def y(x):
    return x ** 2

h = 0.001
print(round((y(3 + h) - y(3)) / h, 6))

def L(w1, w2):
    return w1 ** 2 + 3 * w2

print(L(2, 5))
dL_dw1 = (L(2 + h, 5) - L(2, 5)) / h
dL_dw2 = (L(2, 5 + h) - L(2, 5)) / h
print(round(dL_dw1, 6), round(dL_dw2, 6))
gradient = [round(dL_dw1, 2), round(dL_dw2, 2)]
print(gradient)
eta = 0.1
print([round(w - eta * g, 2) for w, g in zip([2, 5], gradient)])
```

**What each line does.**

- Line 5: The estimate of $\frac{dy}{dx}$ at 3: change in output divided by change in input.
- Lines 11 and 12: Two estimates. Each nudges one argument and leaves the other alone. The names `dL_dw1` and `dL_dw2` are the usual code spelling of $\frac{\partial L}{\partial w_1}$ and $\frac{\partial L}{\partial w_2}$.
- Line 14: The gradient is the list of the two partial derivatives, rounded here to two places.
- Lines 16 and 17: `zip([2, 5], gradient)` pairs entries in order: `(2, 4.0)`, then `(5, 3.0)`. The loop names `w, g` unpack one pair into a parameter and its gradient. The expression before `for` computes `round(w - eta * g, 2)` for that pair. The surrounding square brackets collect the results into a list. This is a **list comprehension**, a compact loop: the two updates are $2 - 0.1 \times 4 = 1.6$ and $5 - 0.1 \times 3 = 4.7$.

**Predict, then run.** Write the five lines of output.

**[run here]**

```text
6.001
19
4.001 3.0
[4.0, 3.0]
[1.6, 4.7]
```

**Common mistake: treating $\nabla L$ as one number.** “The gradient is 4” is incomplete when the model has two parameters. The gradient is a list with the same shape as the parameters, here $(4, 3)$. Catch it by asking for the shape: if $W \in \mathbb{R}^{2 \times 3}$, then $\nabla_W L \in \mathbb{R}^{2 \times 3}$ as well, with entry $(i, j)$ equal to $\frac{\partial L}{\partial W_{ij}}$. A second trap is confusing the three d-like signs: $d$ (ordinary derivative), $\partial$ (partial derivative) and $\delta$ (a small change, or the Kronecker delta).

### ✅ Check yourself

1. Say aloud: $\frac{\partial L}{\partial b_2}$ and $\nabla_{W_1} L$. If $W_1 \in \mathbb{R}^{2 \times 3}$, what is the shape of $\nabla_{W_1} L$? Then estimate $\frac{dy}{dx}$ for $y = 3x$ at $x = 2$ with $h = 0.001$, by hand.

<details><summary>Worked solution</summary>

“Partial L partial b two”: how fast the loss changes when only $b_2$ changes. “Grad L with respect to W one”: the list of all partial derivatives of the loss with respect to the entries of $W_1$. It has the shape of $W_1$: $(2, 3)$, six numbers. For $y = 3x$: $y(2) = 6$ and $y(2.001) = 6.003$. Change: $0.003$. Rate: $0.003 / 0.001 = 3$. A straight line has the same rate everywhere, so here the estimate is exact.

</details>

Next: [N.16 Big-O](#big-o).

<a id="big-o"></a>
## N.16 Big-O

**Prerequisites.** N.3 (powers) and N.13 ($\propto$). [CS Foundations 1](00_cs_foundations_1_complexity_and_data_structures.md) develops the idea fully.

**In plain words.** Programs often do more work on bigger inputs. **Big-O** gives an eventual upper bound on that work. $O(n^2)$ means that, beyond some input size, the work is at most a fixed constant times $n^2$. If the actual count is $c n^2$, doubling $n$ multiplies that count by four. The upper bound alone does not give the actual growth factor. For example, $f(n) = n$ is also $O(n^2)$ because $n \le n^2$ for every integer $n \ge 1$, but doubling $n$ only doubles this count.

**Definition.** Let $f(n)$ be the amount of work for an input of size $n$. Then $f(n) = O(g(n))$ means there are positive constants $c$ and $k$ with $0 \le f(n) \le c\,g(n)$ for all $n \ge k$ (this is the formal definition in the NIST Dictionary of Algorithms and Data Structures; see [Sources](#sources)). In words: beyond some size, $f$ never exceeds a fixed multiple of $g$.

Table 1 of the paper uses it: a self-attention layer costs $O(n^2 \cdot d)$ operations and a recurrent layer costs $O(n \cdot d^2)$, where $n$ is the sequence length and $d$ is the representation dimension.

> **Mental model:** Big-O is a ceiling on eventual growth. An actual step count tells you what happens when the input doubles.

**Say it aloud.**

- $O(n)$ is read “big O of n” or “order n”: a linear upper bound.
- $O(n^2)$ is read “big O of n squared” or “order n squared”: a quadratic upper bound.
- $O(n^2 \cdot d)$ is read “order n squared times d”.
- $O(1)$ is read “order one”: the work is eventually bounded by a constant independent of the input size.

**How to think.**

1. What is $n$? Name the input size. In the paper it is the number of tokens in the sequence.
2. Count the steps as a formula in $n$. One loop over $n$ items: $n$ steps. Two nested loops: $n \times n$ steps.
3. Keep the fastest-growing term. Drop the constant in front of it and every slower term.
4. For a growth factor, double $n$ in the actual count. Do not infer an exact factor from its big-O upper bound.

**Worked by hand.**

- A single loop over $n$ items does $n$ steps. For $n = 4$: 4 steps. For $n = 8$: 8 steps. Doubling $n$ doubles the work: $O(n)$.
- Two nested loops, each over $n$ items, do $n \times n$ steps. For $n = 4$: 16. For $n = 8$: 64. Doubling $n$ multiplies the work by $64 / 16 = 4$: $O(n^2)$. Attention compares every token with every token (unit N.18), which is this double loop.
- Dropping terms: $f(n) = 3n^2 + 5n + 2$. For $n = 100$: $3n^2 = 30000$, $5n = 500$, and 2. The first term is about 98 % of the total (rounded to a whole percent). As $n$ grows its share grows. So $f(n) = O(n^2)$.
- The paper's comparison with $d = 512$. For $n = 10$: $n^2 d = 100 \times 512 = 51200$ and $n d^2 = 10 \times 262144 = 2621440$. The expression $n^2 d$ is smaller. For $n = 1000$: $n^2 d = 512000000$ and $n d^2 = 262144000$. Now it is larger. The two expressions are equal when $n = d$; big-O omits the constants needed to compare actual operation counts. The paper says the same in words in §4: self-attention layers are faster than recurrent layers when the sequence length $n$ is smaller than the representation dimensionality $d$.

**Python, line by line.**

```python
def count_single(n):
    steps = 0
    for i in range(n):
        steps = steps + 1
    return steps

def count_pairs(n):
    steps = 0
    for i in range(n):
        for j in range(n):
            steps = steps + 1
    return steps

for n in [4, 8, 16]:
    print(n, count_single(n), count_pairs(n))
print(count_pairs(8) / count_pairs(4), count_pairs(16) / count_pairs(8))
d = 512
for n in [10, 512, 1000]:
    print(n, n * n * d, n * d * d)
print(3 * 100 ** 2, 3 * 100 ** 2 + 5 * 100 + 2)
```

**What each line does.**

- Lines 1 to 5: One loop. The function counts its own steps.
- Lines 7 to 12: Two nested loops. The inner body runs once for every pair $(i, j)$.
- Lines 14 and 15: The two counts for three sizes.
- Line 16: The growth factor when $n$ doubles.
- Lines 17 to 19: The two expressions inside the paper's big-O terms, for three sequence lengths. These are the expressions without their unknown constants, so they show the trend, not real operation counts.
- Line 20: The leading term beside the full count.

**Predict, then run.** Write the eight lines of output.

**[run here]**

```text
4 4 16
8 8 64
16 16 256
4.0 4.0
10 51200 2621440
512 134217728 134217728
1000 512000000 262144000
30000 30502
```

**Common mistake: reading big-O as a running time.** $O(n^2)$ does not say “takes $n^2$ seconds” and does not say one method is faster than another at a particular size. The hidden constant $c$ can be large or small. A method that is $O(n^2)$ can beat a method that is $O(n)$ for every input you will ever use. Catch the mistake by asking two questions: “what constant is hidden?” and “at what $n$?”. Then measure, as [CS Foundations 1](00_cs_foundations_1_complexity_and_data_structures.md) does.

### ✅ Check yourself

1. A function does $f(n) = 2n^2 + 100n$ steps. Give its big-O. By what factor does the leading term grow when $n$ triples? Say aloud the paper's cost for a self-attention layer, and name each letter.

<details><summary>Worked solution</summary>

The fastest-growing term is $2n^2$. Drop the constant 2 and the slower term $100n$: $f(n) = O(n^2)$, “order n squared”. Tripling $n$ multiplies $n^2$ by $3^2 = 9$. The paper's cost is “order n squared times d”: $n$ is the sequence length (the number of tokens) and $d$ is the representation dimension (the length of each token's list of numbers). Note that for small $n$ the dropped term matters: at $n = 10$, $2n^2 = 200$ and $100n = 1000$.

</details>

Next: [N.17 Formula 1 of 6: softmax](#f-softmax).

<a id="f-softmax"></a>
## N.17 Formula 1 of 6: softmax

**Prerequisites.** N.1, N.5, N.13. The exponential $e^x$ from [Exponents and logarithms 1D](00_math_foundations_1d_exponents_and_logarithms.md#e). [Chance to cross-entropy 4A](00_math_foundations_4a_chance_to_cross_entropy.md#u-softmax) studies softmax itself; this unit only reads the formula.

**The reading method for all six formulas.** Units N.17 to N.22 each apply the same five steps to one real formula:

1. Read it aloud, word for word.
2. Name every symbol and give its shape.
3. Unroll it by hand for a tiny case.
4. Compute it in Python with explicit loops.
5. Compute it with NumPy and show that the two agree.

**In plain words.** A model produces one raw score per choice. A raw score is called a **logit**. Scores can be negative and do not add up to anything in particular. **Softmax** turns a list of scores into a list of probabilities: every output is positive, and the outputs add up to 1. A higher score gets a larger probability. The paper names the softmax function in §3.2.1 and §3.4 and does not print its formula, because it is standard. The formula below is the standard one.

**Definition.** For a nonempty list of finite real scores $z = (z_1, \dots, z_n)$:

$$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}$$

> **Mental model:** Make every score positive with $e^{(\cdot)}$, then divide each by the total so that the shares add up to 1.

**Say it aloud.**

- “Softmax of z, entry i, equals e to the z sub i, over the sum from j equals one to n of e to the z sub j.”
- The fraction bar is read “over” or “divided by”.
- `np.exp(z) / np.sum(np.exp(z))` is read “n p exp of z, divided by n p sum of n p exp of z”.

**How to think.**

1. Symbols and shapes. $z$ is a list of $n$ scores: $z \in \mathbb{R}^n$. The result is also a list of $n$ numbers. The subscript $i$ outside the parentheses picks one entry of the result.
2. Why are there two index letters? $i$ is free: it names the entry you want. $j$ is bound: it is the dummy index of the sum (N.5, N.6). They must be different letters, because the sum runs over all entries while $i$ stays fixed.
3. The bottom of the fraction does not depend on $i$. Compute it once and reuse it for every entry.
4. Order of work: exponentials first, then their sum, then the divisions.

**Worked by hand.** Displayed decimals in these formula traces are rounded to four places unless labelled otherwise. The script retains full precision between steps. Reusing the displayed decimals can change the last digit; $\approx$ marks a rounded step. The tiny case is $z = (2, 1, 0)$. The transcript does each step. Read it line by line and check one division with a calculator.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula softmax
```

```text
Formula   softmax(z)_i = exp(z_i) / sum_{j=1}^{n} exp(z_j)   [paper sections 3.2.1 and 3.4 name it; they do not print it]
Say       "softmax of z, entry i, equals e to the z sub i, over the sum from j equals 1 to n of e to the z sub j"
Symbols   z      scores (logits)     shape (3,)   z = [2, 1, 0]
          i      which entry we want          1, 2 or 3
          j      the index the sum runs over  1, 2, 3
          n      how many scores              3
Unrolled  decimals rounded to 4 places; calculations retain full precision
  exp(z_1) = exp(2) ≈ 7.3891
  exp(z_2) = exp(1) ≈ 2.7183
  exp(z_3) = exp(0) ≈ 1.0000
  bottom = exp(2) + exp(1) + exp(0) ≈ 11.1073
  softmax(z)_1 ≈ 7.3891 / 11.1073 ≈ 0.6652
  softmax(z)_2 ≈ 2.7183 / 11.1073 ≈ 0.2447
  softmax(z)_3 ≈ 1.0000 / 11.1073 ≈ 0.0900
Loops     [0.6652, 0.2447, 0.0900]   sum = 1.0000
NumPy     [0.6652, 0.2447, 0.0900]   sum = 1.0000
Check     within absolute tolerance 1e-12: True
```

The direct exponentials below use small scores. For larger finite scores, first subtract the largest score $m = \max_j z_j$. This leaves softmax unchanged: $e^{z_i-m} = e^{-m}e^{z_i}$, so the common factor $e^{-m}$ cancels from numerator and denominator. The shifted exponents are nonpositive, so their exponentials cannot overflow. A very small probability can still round to zero; N.22 computes log-probabilities directly to avoid taking its logarithm. The script's `softmax_loop` and `softmax_np` use this shifted form.

One case needs no calculator. For $z = (0, 0)$: $e^0 = 1$ twice, the bottom is $1 + 1 = 2$, and both entries are $1/2 = 0.5$. Equal scores give equal probabilities.

**Python, line by line.**

```python
import math
import numpy as np

z = [2.0, 1.0, 0.0]
exps = []
for score in z:
    exps.append(math.exp(score))
bottom = 0.0
for e in exps:
    bottom = bottom + e
p_loop = [e / bottom for e in exps]
print([round(v, 4) for v in p_loop], round(sum(p_loop), 4))
zn = np.array(z)                                 # (3,)
p_np = np.exp(zn) / np.sum(np.exp(zn))           # (3,)
print(np.round(p_np, 4), np.allclose(p_loop, p_np))
Z = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])                 # (2, 3)
P = np.exp(Z) / np.sum(np.exp(Z), axis=1, keepdims=True)         # (2, 3)
print(np.round(P, 4))
print(np.round(np.sum(P, axis=1), 4))
wrong = np.exp(Z) / np.sum(np.exp(Z))                            # (2, 3)
print(np.round(np.sum(wrong, axis=1), 4))
large = np.array([1000.0, 1000.0])                            # (2,)
shifted = large - np.max(large)                              # (2,)
stable = np.exp(shifted) / np.sum(np.exp(shifted))             # (2,)
print(shifted, stable)
```

**What each line does.**

- Lines 5 to 7: The top of the fraction for every entry: $e^{z_i}$. `math.exp(x)` returns e raised to the power x [from docs](https://docs.python.org/3/library/math.html#math.exp).
- Lines 8 to 10: The bottom of the fraction: the sum over $j$.
- Line 11: One division per entry.
- Line 14: The NumPy form. `np.exp` calculates the exponential of all elements of the array [from docs](https://numpy.org/doc/stable/reference/generated/numpy.exp.html). Dividing an array by one number divides every entry.
- Line 15: `np.allclose` returns `True` if two arrays are element-wise equal within a tolerance [from docs](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html).
- Lines 16 and 17: Two lists of scores at once, one per row. The sum must run along each row, so `axis=1`. `keepdims=True` leaves the summed axis in the result with size one [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), so the row totals have shape $(2, 1)$ and each row is divided by its own total.
- Broadcasting compares shapes from right to left. Each pair of sizes must match, or one size must be 1 [from docs](https://numpy.org/doc/stable/user/basics.broadcasting.html). Thus $(2, 1)$ row totals stretch across the columns of $(2, 3)$. Totals of shape $(2,)$ fail: the rightmost sizes 2 and 3 do not match. `keepdims=True` keeps each total attached to its row.
- Line 19: Each row adds up to 1.
- Lines 20 and 21: The same line without `axis`. Now there is one grand total for the whole grid, and the rows no longer add up to 1.
- Lines 22 to 25: For $(1000, 1000)$, subtracting the maximum gives $(0, 0)$, so the stable calculation gives $(0.5, 0.5)$. Direct exponentiation would overflow.

**Predict, then run.** Write the first line from the transcript above. Predict the second row of `P` by hand.

**[run here]**

```text
[0.6652, 0.2447, 0.09] 1.0
[0.6652 0.2447 0.09  ] True
[[0.6652 0.2447 0.09  ]
 [0.3333 0.3333 0.3333]]
[1. 1.]
[0.7873 0.2127]
[0. 0.] [0.5 0.5]
```

**Common mistake: normalizing over the wrong axis.** The formula has one sum, over the entries of one list. When many lists are stacked in a matrix, the code must say along which axis that sum runs. Leaving out `axis` runs it over everything. Choosing `axis=0` normalizes each column. Both run without error. Catch it with the property softmax promises: print the sums along the axis you meant, and every one must be 1.

### ✅ Check yourself

1. Compute $\mathrm{softmax}(z)$ by hand for $z = (0, \ln 3)$. Use $e^{\ln 3} = 3$. Say which index in the formula is free and which is bound.

<details><summary>Worked solution</summary>

Tops: $e^0 = 1$ and $e^{\ln 3} = 3$. Bottom: $1 + 3 = 4$. Entries: $1/4 = 0.25$ and $3/4 = 0.75$. They add up to 1. The index $i$ is free: it names which entry of the result is wanted. The index $j$ is bound by the sum: it is a dummy that runs over all entries, and it could be renamed to any other unused letter.

</details>

Next: [N.18 Scaled dot-product attention](#f-attention).

<a id="f-attention"></a>
## N.18 Formula 2 of 6: scaled dot-product attention (Eq. 1)

**Prerequisites.** N.2, N.3, N.6, N.17. Matrix multiplication from [2A, the matmul unit](00_math_foundations_2a_lists_to_matrix_multiplication.md#matmul). The meaning of queries, keys and values is the subject of [Chapter 6](06_attention_intuition.md); this unit only reads the formula.

**In plain words.** Each token asks a question of every token. The question is a list of numbers called a **query**. Every token also offers a **key**, which says what it can answer, and a **value**, which is the answer it would give. A query is compared with every key. The comparison is a **dot product**: multiply matching entries and add. A large dot product means a good match. The scores are scaled down, turned into weights by softmax, and used to take a weighted average of the values. The formula does this for all queries at once, by stacking them as the rows of a matrix.

**Definition (paper §3.2.1, Eq. 1).**

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

> **Mental model:** Four steps, read from the inside out: all dot products ($QK^\top$), shrink them ($\div\sqrt{d_k}$), turn each row into weights (softmax), mix the values with those weights ($\times V$).

**Say it aloud.**

- “Attention of Q, K and V equals the softmax of Q K-transpose over the square root of d sub k, times V.”
- $QK^\top$ is read “Q K transpose”. Two matrices written side by side are multiplied as matrices.
- $\sqrt{d_k}$ is read “the square root of d sub k” or “root d k”.
- `Q @ K.T` is read “Q at K dot T” or “Q mat-mul K transpose”.

**How to think.**

1. Symbols and shapes. $Q \in \mathbb{R}^{n_q \times d_k}$: one query per row. $K \in \mathbb{R}^{n_k \times d_k}$: one key per row. $V \in \mathbb{R}^{n_k \times d_v}$: one value per row, and as many values as keys. $d_k$ is a single number: the length of one query or key. The names $n_q$ and $n_k$ are this lesson's; the paper does not name the row counts.
2. Find the innermost operation: $QK^\top$. The transpose turns $K$ from $(n_k, d_k)$ into $(d_k, n_k)$. Then $(n_q, d_k)$ times $(d_k, n_k)$ gives $(n_q, n_k)$: the inner sizes match and vanish. Entry $(i, j)$ is the dot product of query $i$ with key $j$.
3. Dividing by $\sqrt{d_k}$ divides every entry by one number. The shape stays $(n_q, n_k)$.
4. Softmax of a matrix means softmax of each row. Each query gets its own weights, and they add up to 1. The paper describes the steps for a single query (“compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values”, §3.2.1), and one query is one row of $Q$. The matrix formula does not print the words “row by row”; that reading comes from this sentence.
5. Times $V$: $(n_q, n_k)$ times $(n_k, d_v)$ gives $(n_q, d_v)$. One output row per query.

**Worked by hand.** The tiny case has 2 queries, 3 keys, $d_k = 4$ and $d_v = 2$. Then $\sqrt{d_k} = 2$, which keeps the arithmetic simple.

$$Q = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 2 \end{pmatrix},\quad K = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 1 & 1 \end{pmatrix},\quad V = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 2 & 2 \end{pmatrix}$$

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula attention
```

```text
Formula   Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V   [paper section 3.2.1, Eq. 1]
Say       "attention of Q, K and V equals the softmax of Q K-transpose over the square root of d sub k, times V"
Symbols   Q      queries, one per row    shape (2, 4)   n_q = 2 queries, d_k = 4
          K      keys, one per row       shape (3, 4)   n_k = 3 keys,    d_k = 4
          K^T    K transposed            shape (4, 3)
          V      values, one per row     shape (3, 2)   n_k = 3 values,  d_v = 2
          d_k    entries in one query or key            4, so sqrt(d_k) = 2
          result one output row per query  shape (2, 2)
Unrolled
  step 1  Q K^T, shape (2, 3): entry (i, j) is the dot product of query i with key j
    (1,1) = 1*1 + 0*0 + 1*1 + 0*0 = 2
    (1,2) = 1*0 + 0*1 + 1*0 + 0*1 = 0
    (1,3) = 1*1 + 0*1 + 1*1 + 0*1 = 2
    (2,1) = 0*1 + 2*0 + 0*1 + 2*0 = 0
    (2,2) = 0*0 + 2*1 + 0*0 + 2*1 = 4
    (2,3) = 0*1 + 2*1 + 0*1 + 2*1 = 4
  step 2  divide every entry by sqrt(4) = 2:  [[1.0, 0.0, 1.0], [0.0, 2.0, 2.0]]
  step 3  softmax of each row (each row sums to 1); display rounded to 4 places
    row 1: [0.4223, 0.1554, 0.4223]
    row 2: [0.0634, 0.4683, 0.4683]
  step 4  times V, shape (2, 2): each output row is a weighted sum of the rows of V
    (1,1) ≈ 0.4223*1 + 0.1554*0 + 0.4223*2 ≈ 1.2670 (full-precision weights)
    (1,2) ≈ 0.4223*0 + 0.1554*1 + 0.4223*2 ≈ 1.0000 (full-precision weights)
    (2,1) ≈ 0.0634*1 + 0.4683*0 + 0.4683*2 ≈ 1.0000 (full-precision weights)
    (2,2) ≈ 0.0634*0 + 0.4683*1 + 0.4683*2 ≈ 1.4049 (full-precision weights)
Loops     [[1.2670, 1.0000], [1.0000, 1.4049]]
NumPy     [[1.2670, 1.0000], [1.0000, 1.4049]]
Check     within absolute tolerance 1e-12: True
```

Read step 3 as a sentence. Query 1 matches keys 1 and 3 equally and key 2 least, so it takes equal large shares of values 1 and 3 and a small share of value 2. Steps 1 and 2 can be done entirely by hand. Step 3 uses the softmax of N.17. In step 4, check one entry yourself: multiply the three weights of row 1 by the first column of $V$ and add. The displayed weights give $0.4223 \times 1 + 0.1554 \times 0 + 0.4223 \times 2 = 1.2669$. The script uses unrounded weights, giving approximately $1.2669564$, which rounds to $1.2670$ at four decimal places.

**Python, line by line.**

```python
import math
import numpy as np

Q = [[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0]]                        # (2, 4)
K = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]  # (3, 4)
V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]                                # (3, 2)
d_k = len(Q[0])
out = []
for i in range(len(Q)):
    scores = []
    for j in range(len(K)):
        dot = 0.0
        for t in range(d_k):
            dot = dot + Q[i][t] * K[j][t]
        scores.append(dot / math.sqrt(d_k))
    exps = [math.exp(s - max(scores)) for s in scores]
    weights = [e / sum(exps) for e in exps]
    row = [0.0, 0.0]
    for j in range(len(K)):
        for c in range(2):
            row[c] = row[c] + weights[j] * V[j][c]
    print("query", i + 1, "scores", scores, "weights", [round(w, 4) for w in weights])
    out.append(row)
print([[round(v, 4) for v in row] for row in out])
Qn, Kn, Vn = np.array(Q), np.array(K), np.array(V)
S = Qn @ Kn.T / np.sqrt(d_k)                                # (2, 3)
S_shift = S - np.max(S, axis=-1, keepdims=True)              # (2, 3)
A = np.exp(S_shift) / np.sum(np.exp(S_shift), axis=-1, keepdims=True)  # (2, 3)
out_np = A @ Vn                                             # (2, 2)
print(S.shape, A.shape, out_np.shape)
print(np.round(out_np, 4), np.allclose(out, out_np))
try:
    Qn @ Kn
except ValueError as error:
    print(type(error).__name__, "- shapes", Qn.shape, "and", Kn.shape, "do not chain")
```

**What each line does.**

- Line 7: $d_k$ is the length of one query: 4.
- Line 9: The outer loop takes one query at a time. Its index `i` is the row index of the result.
- Lines 11 to 15: For each key, the dot product of query `i` with key `j`, a sum over the entry index `t`. Then the division by $\sqrt{d_k}$. Together these lines compute row `i` of $QK^\top / \sqrt{d_k}$. The transpose never appears in the loop: it is the reason the loop pairs entry `t` of the query with entry `t` of the key.
- Lines 16 and 17: The softmax of that row of scores, subtracting its maximum before exponentiating (N.17).
- Lines 18 to 21: The weighted sum of the rows of $V$: output entry `c` is $\sum_j \text{weights}_j V_{jc}$.
- Line 26: The whole score matrix in one line. `@` is the matrix-multiplication operator [from docs](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations), and NumPy implements it as the matrix product of two arrays [from docs](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html). `np.sqrt` takes the square root [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html).
- Lines 27 and 28: Subtract each row's maximum, then compute row-wise softmax. `axis=-1` means the last axis, which for a matrix is axis 1.
- Line 29: Mix the values.
- Line 30: The three shapes predicted in “How to think”.
- Lines 32 to 35: The formula with the transpose left out. The shapes $(2, 4)$ and $(3, 4)$ cannot be multiplied, and NumPy raises `ValueError`.

**Predict, then run.** Predict the three shapes on the fourth output line before running.

**[run here]**

```text
query 1 scores [1.0, 0.0, 1.0] weights [0.4223, 0.1554, 0.4223]
query 2 scores [0.0, 2.0, 2.0] weights [0.0634, 0.4683, 0.4683]
[[1.267, 1.0], [1.0, 1.4049]]
(2, 3) (2, 3) (2, 2)
[[1.267  1.    ]
 [1.     1.4049]] True
ValueError - shapes (2, 4) and (3, 4) do not chain
```

**Common mistake: dropping the transpose.** $QK$ and $QK^\top$ differ by one small sign. In this tiny case the missing transpose raises an error, because 4 does not match 3. When the number of keys equals $d_k$, both products have the same shape, so shapes cannot catch the missing transpose. Check an entry against the dot product of a query row and a key row, using a nonsymmetric $K$. For $Q = ((1, 0), (0, 1))$ and $K = ((1, 2), (3, 4))$, entry $(1, 2)$ of $QK$ is 2, while the required query–key dot product is $1 \times 3 + 0 \times 4 = 3$. Symmetric keys give the same product with or without the transpose, so they make a poor test.

### ✅ Check yourself

1. A model has $d_k = 64$. By what number are the dot products divided? For 5 queries and 7 keys with $d_v = 64$, give the shapes of $QK^\top$, of the softmax output, and of the final result. What do the entries of one row of the softmax output add up to?

<details><summary>Worked solution</summary>

$\sqrt{64} = 8$: every dot product is divided by 8. $Q$ has shape $(5, 64)$ and $K^\top$ has shape $(64, 7)$, so $QK^\top$ has shape $(5, 7)$: one score for every query–key pair. Softmax keeps the shape: $(5, 7)$. $V$ has shape $(7, 64)$, so the result has shape $(5, 64)$: one output row per query. Each row of the softmax output adds up to 1, because softmax is applied to each row separately.

</details>

Next: [N.19 The feed-forward network](#f-ffn).

<a id="f-ffn"></a>
## N.19 Formula 3 of 6: the feed-forward network (Eq. 2)

**Prerequisites.** N.2, N.8, N.9, N.10. Matrix-times-list from [2A](00_math_foundations_2a_lists_to_matrix_multiplication.md#matvec).

**In plain words.** After attention, every token's list of numbers passes through a small two-step function. Step one stretches the list to a longer list with a weight matrix, adds a bias list, and replaces every negative number by zero. Step two shrinks the result back with a second weight matrix and a second bias. The same function, with the same parameters, is applied to each position separately (paper §3.3).

**Definition (paper §3.3, Eq. 2).**

$$\mathrm{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2$$

> **Mental model:** Widen, add, clip negatives to zero, narrow, add.

**Say it aloud.**

- “F F N of x equals the max of zero and x W-one plus b-one, times W-two, plus b-two.”
- $xW_1$ is read “x W one”. A list written to the left of a matrix is a row times a matrix.
- $\max(0, \cdot)$ applied to a list is read “the max of zero and each entry”. This function has a name: **ReLU**, the rectified linear unit. The paper calls it “a ReLU activation”.

**How to think.**

1. Symbols and shapes. $x \in \mathbb{R}^{d_\text{model}}$: one position's list, written as a row. $W_1 \in \mathbb{R}^{d_\text{model} \times d_{ff}}$ and $b_1 \in \mathbb{R}^{d_{ff}}$. $W_2 \in \mathbb{R}^{d_{ff} \times d_\text{model}}$ and $b_2 \in \mathbb{R}^{d_\text{model}}$. The paper uses $d_\text{model} = 512$ and $d_{ff} = 2048$. The subscripts 1 and 2 are labels: first step, second step.
2. Innermost first: $xW_1$. A row of length $d_\text{model}$ times a $(d_\text{model}, d_{ff})$ matrix gives a row of length $d_{ff}$. Entry $j$ is $\sum_i x_i (W_1)_{ij}$.
3. $+\, b_1$ adds two lists of the same length, entry by entry.
4. $\max(0, \cdot)$ here is the two-argument max of N.10, applied to each entry separately. It is not the largest entry of the list.
5. Then the same pattern again with $W_2$ and $b_2$, back to length $d_\text{model}$.
6. Which convention? The paper writes the input on the left, $xW_1$: $x$ is a row. Many textbooks write $W_1 x$ with $x$ as a column, and then $W_1$ has the transposed shape. The shapes tell you which convention a text uses.

**Worked by hand.** The tiny case has $d_\text{model} = 2$ and $d_{ff} = 3$. Every step is whole-number arithmetic.

$$x = (1, -2),\quad W_1 = \begin{pmatrix} 1 & 0 & -1 \\ 0 & 1 & 1 \end{pmatrix},\quad b_1 = (0, 3, 1),\quad W_2 = \begin{pmatrix} 2 & 0 \\ 1 & 1 \\ 5 & 5 \end{pmatrix},\quad b_2 = (0.5, -1)$$

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula ffn
```

```text
Formula   FFN(x) = max(0, x W1 + b1) W2 + b2   [paper section 3.3, Eq. 2]
Say       "F F N of x equals the max of zero and x W-one plus b-one, times W-two, plus b-two"
Symbols   x      one position, a row vector   shape (2,)     d_model = 2 here, 512 in the paper
          W1     first weight matrix          shape (2, 3)   d_ff = 3 here, 2048 in the paper
          b1     first bias                   shape (3,)
          W2     second weight matrix         shape (3, 2)
          b2     second bias                  shape (2,)
          max(0, .)  applied to each entry separately (this is ReLU)
Unrolled
  step 1  x W1, shape (3,): entry j is the sum over i of x_i * W1_ij
    entry 1 = (1)*(1) + (-2)*(0) = 1
    entry 2 = (1)*(0) + (-2)*(1) = -2
    entry 3 = (1)*(-1) + (-2)*(1) = -3
  step 2  add b1:      [1.0, -2.0, -3.0] + [0.0, 3.0, 1.0] = [1.0, 1.0, -2.0]
  step 3  max(0, .):   [1.0, 1.0, 0.0]   (the negative entry became 0)
  step 4  times W2, shape (2,): entry c is the sum over j of hidden_j * W2_jc
    entry 1 = (1)*(2) + (1)*(1) + (0)*(5) = 3
    entry 2 = (1)*(0) + (1)*(1) + (0)*(5) = 1
  step 5  add b2:      [3.0, 1.0] + [0.5, -1.0] = [3.5, 0.0]
Loops     [3.5000, 0.0000]
NumPy     [3.5000, 0.0000]
Check     within absolute tolerance 1e-12: True
```

Look at step 3 and step 4 together. The third hidden entry became 0, so the third row of $W_2$, the row with the fives, contributes nothing. That is the job of $\max(0, \cdot)$: it switches parts of the second matrix on and off depending on the input.

**Python, line by line.**

```python
import numpy as np

x = [1.0, -2.0]                                  # (2,)
W1 = [[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]]         # (2, 3)
b1 = [0.0, 3.0, 1.0]                             # (3,)
W2 = [[2.0, 0.0], [1.0, 1.0], [5.0, 5.0]]        # (3, 2)
b2 = [0.5, -1.0]                                 # (2,)
hidden = []
for j in range(3):
    total = b1[j]
    for i in range(2):
        total = total + x[i] * W1[i][j]
    hidden.append(max(0.0, total))
print(hidden)
out = []
for c in range(2):
    total = b2[c]
    for j in range(3):
        total = total + hidden[j] * W2[j][c]
    out.append(total)
print(out)
xn, W1n, b1n = np.array(x), np.array(W1), np.array(b1)
W2n, b2n = np.array(W2), np.array(b2)
out_np = np.maximum(0, xn @ W1n + b1n) @ W2n + b2n   # (2,)
print(out_np, np.allclose(out, out_np))
before = xn @ W1n + b1n                              # (3,)
print(before, np.maximum(0, before), float(np.max(before)))
```

**What each line does.**

- Lines 9 to 13: One hidden entry per pass. Start from the bias $b_{1,j}$, add the sum over $i$ of $x_i (W_1)_{ij}$, then clip with the two-argument `max`.
- Lines 15 to 20: The second step, with the same pattern and no clipping.
- Line 24: The whole formula in one line, symbol for symbol. When the left operand of `@` is one-dimensional, NumPy treats it as a row [from docs](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html). `np.maximum` takes the element-wise maximum of its two arguments [from docs](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html).
- Lines 26 and 27: The trap. `np.maximum(0, before)` clips each entry: a list comes back. `np.max(before)` returns the single largest entry: one number comes back.

**Predict, then run.** Write the four lines of output. Use the transcript for the first three.

**[run here]**

```text
[1.0, 1.0, 0.0]
[3.5, 0.0]
[3.5 0. ] True
[ 1.  1. -2.] [1. 1. 0.] 1.0
```

**Common mistake: `np.max` where `np.maximum` is needed.** The formula's $\max(0, \cdot)$ compares each entry with zero. `np.max` with one array finds the largest entry. Worse, `np.max(0, a)` does not compare with zero at all: its second argument is the axis. Catch it with shapes: ReLU must return the same shape it was given. `np.maximum(0, a)` keeps the shape $(3,)$, and `np.max(a)` collapses it to one number.

### ✅ Check yourself

1. With the same $W_1$, $b_1$, $W_2$ and $b_2$, compute $\mathrm{FFN}(x)$ by hand for $x = (0, 1)$. Write all five steps.

<details><summary>Worked solution</summary>

Step 1, $xW_1$: entry 1 is $0 \times 1 + 1 \times 0 = 0$; entry 2 is $0 \times 0 + 1 \times 1 = 1$; entry 3 is $0 \times (-1) + 1 \times 1 = 1$. Result $(0, 1, 1)$. Step 2, add $b_1 = (0, 3, 1)$: $(0, 4, 2)$. Step 3, $\max(0, \cdot)$: nothing is negative, so $(0, 4, 2)$. Step 4, times $W_2$: entry 1 is $0 \times 2 + 4 \times 1 + 2 \times 5 = 14$; entry 2 is $0 \times 0 + 4 \times 1 + 2 \times 5 = 14$. Result $(14, 14)$. Step 5, add $b_2 = (0.5, -1)$: $(14.5, 13)$. The test file checks this answer against the script's `ffn_loop`.

</details>

Next: [N.20 The positional encodings](#f-pe).

<a id="f-pe"></a>
## N.20 Formula 4 of 6: the positional encodings

**Prerequisites.** N.2, N.3, N.9. The functions sine and cosine take an angle and return a number between −1 and 1; [Math 1, item 29](00_math_foundations_1_numbers_algebra_functions.md#trigonometry) defines them.

**In plain words.** Attention treats its inputs as an unordered collection: nothing in Eq. 1 says which token came first. So the model adds to each token a list of numbers that depends only on the token's position in the sequence. The paper builds that list from sine and cosine waves of different speeds (§3.5). The formula fills a table with one row per position and one column per dimension. Columns come in pairs: an even-numbered column holds a sine, and the next column holds the cosine of the same angle.

**Definition (paper §3.5).** This pair-based implementation requires a positive even integer width $d_\text{model}$. There are $d_\text{model}/2$ sine–cosine pairs.

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right) \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right)$$

> **Mental model:** A table. The row is the position. Each pair of columns is one clock hand, and later pairs turn more slowly.

**Say it aloud.**

- “P E at pos, two i, equals the sine of pos over ten thousand to the power two i over d-model.”
- “P E at pos, two i plus one, equals the cosine of the same angle.”
- $pos$ is one variable with a three-letter name, read “pos”. It is not $p \times o \times s$.
- $10000^{2i/d_\text{model}}$ is read “ten thousand to the two i over d-model”. The whole fraction is the exponent.

**How to think.**

1. Symbols and shapes. $PE$ is a table with two subscripts (N.2): row $pos$, column $2i$ or $2i + 1$. Its shape is (number of positions, $d_\text{model}$). $pos$ is the position of a token. $i$ numbers the column pairs. $d_\text{model}$ is the width.
2. What do the subscripts $2i$ and $2i+1$ mean? They are column numbers computed from $i$. For $i = 0$: columns 0 and 1. For $i = 1$: columns 2 and 3. Even columns get the sine and odd columns get the cosine.
3. Counting convention. The paper says only “pos is the position and i is the dimension”. Implementations, including this program's `PositionalEncoding` in `code/transformer.py`, count positions and columns from 0, with $i = 0, \dots, d_\text{model}/2 - 1$. This unit uses that reading. Here the subscripts go into Python unchanged (N.1, step 3).
4. Order of work inside the parentheses: the exponent $2i/d_\text{model}$ first, then the power of 10000, then the division, then the sine or cosine.
5. The angle is in **radians**, the unit that `math.sin` expects.

**Worked by hand.** The tiny case has 3 positions and $d_\text{model} = 4$, so there are two column pairs. For $i = 0$ the exponent is $0$ and $10000^0 = 1$. For $i = 1$ the exponent is $2/4 = 0.5$ and $10000^{0.5} = \sqrt{10000} = 100$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula pe
```

```text
Formula   PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
          PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))   [paper section 3.5]
Say       "P E at pos, two i, equals the sine of pos over ten thousand to the two i over d-model;
           P E at pos, two i plus one, equals the cosine of the same angle"
Symbols   PE       the table of encodings   shape (3, 4) here: 3 positions, d_model = 4
          pos      the position of a token  0, 1, 2 (counting from 0 in this program)
          i        the pair number          0, 1 (pair i fills columns 2i and 2i+1)
          d_model  the model width          4 here, 512 in the paper
Unrolled
  pair i = 0: 10000^(2*0/4) = 10000^0 = 1   fills columns 0 and 1
  pair i = 1: 10000^(2*1/4) = 10000^0.5 = 100   fills columns 2 and 3
  pos = 0, i = 0: angle = 0/1 = 0   sin ≈ 0.0000   cos ≈ 1.0000 (4 decimal places)
  pos = 0, i = 1: angle = 0/100 = 0   sin ≈ 0.0000   cos ≈ 1.0000 (4 decimal places)
  pos = 1, i = 0: angle = 1/1 = 1   sin ≈ 0.8415   cos ≈ 0.5403 (4 decimal places)
  pos = 1, i = 1: angle = 1/100 = 0.01   sin ≈ 0.0100   cos ≈ 1.0000 (4 decimal places)
  pos = 2, i = 0: angle = 2/1 = 2   sin ≈ 0.9093   cos ≈ -0.4161 (4 decimal places)
  pos = 2, i = 1: angle = 2/100 = 0.02   sin ≈ 0.0200   cos ≈ 0.9998 (4 decimal places)
Loops
  pos 0: [0.0000, 1.0000, 0.0000, 1.0000]
  pos 1: [0.8415, 0.5403, 0.0100, 1.0000]
  pos 2: [0.9093, -0.4161, 0.0200, 0.9998]
NumPy
  pos 0: [0.0000, 1.0000, 0.0000, 1.0000]
  pos 1: [0.8415, 0.5403, 0.0100, 1.0000]
  pos 2: [0.9093, -0.4161, 0.0200, 0.9998]
Check     within absolute tolerance 1e-12: True
```

Row 0 can be checked without a calculator. At $pos = 0$ every angle is 0, $\sin 0 = 0$ and $\cos 0 = 1$. For a positive even width, row 0 contains $d_\text{model}/2$ repetitions of $(0, 1)$; at width 4 it is $(0, 1, 0, 1)$. At width 6 it is $(0, 1, 0, 1, 0, 1)$. At width 4 the second pair changes slowly: its angle grows by only 0.01 per position, against 1 per position for the first pair.

**Python, line by line.**

```python
import math
import numpy as np

n_pos, d_model = 3, 4
PE = []
for pos in range(n_pos):
    row = [0.0] * d_model
    for i in range(d_model // 2):
        angle = pos / 10000 ** (2 * i / d_model)
        row[2 * i] = math.sin(angle)
        row[2 * i + 1] = math.cos(angle)
    PE.append(row)
for pos in range(n_pos):
    print(pos, [round(v, 4) for v in PE[pos]])
pos = np.arange(n_pos)[:, None]              # (3, 1)
i = np.arange(d_model // 2)[None, :]         # (1, 2)
angle = pos / 10000 ** (2 * i / d_model)     # (3, 2)
table = np.zeros((n_pos, d_model))           # (3, 4)
table[:, 0::2] = np.sin(angle)
table[:, 1::2] = np.cos(angle)
print(table.shape, np.allclose(PE, table))
print(round(math.sin(90), 4), round(math.sin(math.pi / 2), 4))
```

**What each line does.**

- Line 6: One row of the table per position, counting from 0.
- Line 8: One pass per column pair. `d_model // 2` is the number of pairs.
- Line 9: The angle, written exactly as in the formula. `**` binds more tightly than `/`, and the parentheses hold the whole exponent together.
- Lines 10 and 11: `math.sin` and `math.cos` return the sine and cosine of an angle given in radians [from docs](https://docs.python.org/3/library/math.html#math.sin). The subscripts $2i$ and $2i + 1$ are used as Python indexes unchanged.
- Line 15: `np.arange(3)` is the array 0, 1, 2 [from docs](https://numpy.org/doc/stable/reference/generated/numpy.arange.html). Indexing with `[:, None]` adds an axis and makes it a column of shape $(3, 1)$ [from docs](https://numpy.org/doc/stable/user/basics.indexing.html).
- Line 16: The pair numbers as a row of shape $(1, 2)$.
- Line 17: A column combined with a row. NumPy stretches both to the common shape $(3, 2)$, a rule called broadcasting [from docs](https://numpy.org/doc/stable/user/basics.broadcasting.html). The result holds every angle: one row per position, one column per pair.
- Lines 19 and 20: The slice `0::2` means “start at column 0, take every second column”: the even columns. `1::2` is the odd columns. `np.sin` and `np.cos` work element-wise [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sin.html).
- Line 22: The radians trap, shown with numbers.

**Predict, then run.** Write row 0 by reasoning. Copy rows 1 and 2 from the transcript.

**[run here]**

```text
0 [0.0, 1.0, 0.0, 1.0]
1 [0.8415, 0.5403, 0.01, 1.0]
2 [0.9093, -0.4161, 0.02, 0.9998]
(3, 4) True
0.894 1.0
```

**Common mistake: feeding degrees to `math.sin`.** A quarter turn is 90 degrees, and its sine is 1. `math.sin(90)` is not 1, because the function reads 90 as 90 radians. A quarter turn in radians is $\pi/2$. The paper's formula has no degrees anywhere: $pos / 10000^{2i/d_\text{model}}$ is already the number that goes into the sine. Catch unit mistakes with a known value: `math.sin(math.pi / 2)` must print 1.0. A second trap is the exponent: $10000^{2i/d_\text{model}}$ is not $10000^2 \times i / d_\text{model}$. In code, keep the parentheses around `2 * i / d_model`.

### ✅ Check yourself

1. For $d_\text{model} = 4$, which two columns does the pair $i = 1$ fill, and what is the angle at $pos = 5$? For $d_\text{model} = 512$, how many column pairs are there, and what is the largest value of $i$? What is row $pos = 0$ of the table?

<details><summary>Worked solution</summary>

The pair $i = 1$ fills columns $2i = 2$ and $2i + 1 = 3$. The divisor is $10000^{2 \times 1/4} = 10000^{0.5} = 100$, so the angle at $pos = 5$ is $5/100 = 0.05$ radians. For $d_\text{model} = 512$ there are $512/2 = 256$ pairs, numbered from 0, so the largest $i$ is 255. At $pos = 0$ every angle is 0, so every even column holds $\sin 0 = 0$ and every odd column holds $\cos 0 = 1$: the row is $(0, 1, 0, 1, \dots)$.

</details>

Next: [N.21 The learning rate](#f-lrate).

<a id="f-lrate"></a>
## N.21 Formula 5 of 6: the learning rate (Eq. 3)

**Prerequisites.** N.3 (negative and fractional powers), N.10 (min), N.13 ($\propto$).

**In plain words.** The **learning rate** is the size of the step that training takes at each update. The paper does not keep it fixed. It starts near zero, rises in a straight line for the first few thousand steps, and then falls slowly (§5.3). One formula produces both phases. It computes two candidate values, one that rises and one that falls, and takes the smaller of the two.

**Definition (paper §5.3, Eq. 3).**

$$lrate = d_\text{model}^{-0.5} \cdot \min\!\left(step\_num^{-0.5},\ step\_num \cdot warmup\_steps^{-1.5}\right)$$

> **Mental model:** Two curves, one rising and one falling. $\min$ follows whichever is lower. They cross at $step\_num = warmup\_steps$, which is where the peak is.

**Say it aloud.**

- “L-rate equals d-model to the minus one half, times the min of step-num to the minus one half, and step-num times warmup-steps to the minus one point five.”
- $lrate$, $step\_num$ and $warmup\_steps$ are each one variable with a long name. The underscore is part of the name. It is not a subscript.
- The dot $\cdot$ is read “times”.
- $x^{-0.5}$ is read “x to the minus one half”. It equals one over the square root of x. $x^{-1.5}$ equals one over ($x$ times the square root of $x$).

**How to think.**

1. Symbols and shapes. Everything here is a single number. $d_\text{model}$ and $warmup\_steps$ are fixed settings: 512 and 4000 in the paper. $step\_num$ is the only thing that changes during training: 1, 2, 3, ….
2. Rewrite the negative powers as fractions: $d_\text{model}^{-0.5} = 1/\sqrt{d_\text{model}}$. $step\_num^{-0.5} = 1/\sqrt{step\_num}$. $warmup\_steps^{-1.5} = 1/(warmup\_steps \cdot \sqrt{warmup\_steps})$.
3. Look at the two arguments of $\min$. The first, $1/\sqrt{step\_num}$, falls as the step number grows. The second, $step\_num$ times a constant, rises in a straight line.
4. $\min$ picks the smaller. Early on the rising one is smaller. Later the falling one is smaller.
5. Where do they cross? Set them equal: $step\_num^{-0.5} = step\_num \cdot warmup\_steps^{-1.5}$. Solve it in three moves. Multiply both sides by $step\_num^{0.5}$: the left side becomes $step\_num^{-0.5 + 0.5} = step\_num^{0} = 1$, and the right side becomes $step\_num^{1 + 0.5} \cdot warmup\_steps^{-1.5} = step\_num^{1.5} \cdot warmup\_steps^{-1.5}$ (multiplying powers of the same base adds the exponents; 1D). So $1 = (step\_num / warmup\_steps)^{1.5}$. The only positive number whose power 1.5 is 1 is 1 itself, so $step\_num / warmup\_steps = 1$: the curves cross at $step\_num = warmup\_steps$. Check by substituting: the right side is then $warmup\_steps^{1 - 1.5} = warmup\_steps^{-0.5}$, the same as the left side. The paper states the two phases in words: “increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number” (§5.3).

**Worked by hand.** The tiny case uses $d_\text{model} = 4$ and $warmup\_steps = 4$, so that every root is a whole number. The transcript then evaluates the paper's own settings.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula lrate
```

```text
Formula   lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))   [paper section 5.3, Eq. 3]
Say       "l-rate equals d-model to the minus one half, times the min of step-num to the minus one half
           and step-num times warmup-steps to the minus one point five"
Symbols   lrate         the learning rate, one number
          d_model       the model width, one whole number (512 in the paper)
          step_num      the training step, 1, 2, 3, ...
          warmup_steps  where the rise ends, one whole number (4000 in the paper)
          min(a, b)     the smaller of two numbers
Unrolled  tiny case: d_model = 4, warmup_steps = 4, so d_model^(-0.5) = 1/sqrt(4) = 0.5
          and warmup_steps^(-1.5) = 1/(4 * sqrt(4)) = 0.125
  step_num = 1   min(1, 0.125) = 0.125   lrate = 0.5 * 0.125 = 0.0625
  step_num = 4   min(0.5, 0.5) = 0.5   lrate = 0.5 * 0.5 = 0.25
  step_num = 16  min(0.25, 2) = 0.25   lrate = 0.5 * 0.25 = 0.125
Loops     [0.0625, 0.2500, 0.1250]
NumPy     [0.0625, 0.2500, 0.1250]
Check     within absolute tolerance 1e-12: True
Paper     d_model = 512, warmup_steps = 4000
  step_num = 1       lrate ≈ 1.747e-07 (4 significant digits)
  step_num = 100     lrate ≈ 1.747e-05 (4 significant digits)
  step_num = 4000    lrate ≈ 6.988e-04 (4 significant digits)
  step_num = 100000  lrate ≈ 1.398e-04 (4 significant digits)
```

In the tiny case the rate rises from step 1 to step 4, peaks there, and has fallen again by step 16. With the paper's settings the peak is at step 4000. Between step 4000 and step 100000 the step number grows 25 times, and the rate falls by a factor of 5, the square root of 25: after the warmup, $lrate \propto step\_num^{-0.5}$.

**Python, line by line.**

```python
import numpy as np

def lrate(step_num, d_model, warmup_steps):
    falling = step_num ** -0.5
    rising = step_num * warmup_steps ** -1.5
    return d_model ** -0.5 * min(falling, rising)

for step_num in [1, 2, 4, 16]:
    print(step_num, lrate(step_num, 4, 4))
steps = np.array([1.0, 2.0, 4.0, 16.0])                         # (4,)
print(4 ** -0.5 * np.minimum(steps ** -0.5, steps * 4 ** -1.5))
for step_num in [1, 100, 4000, 100000]:
    print(step_num, f"{lrate(step_num, 512, 4000):.3e}")
best_step, best_rate = 1, lrate(1, 512, 4000)
for step_num in range(2, 20001):
    rate = lrate(step_num, 512, 4000)
    if rate > best_rate:
        best_step, best_rate = step_num, rate
print(best_step, f"{best_rate:.3e}")
```

**What each line does.**

- Lines 3 to 6: The formula as a function. The two arguments of $\min$ get names first, so the code reads like the “How to think” list. The built-in `min` returns the smallest of its arguments [from docs](https://docs.python.org/3/library/functions.html#min).
- Lines 8 and 9: The tiny case, with one extra step number, 2.
- Lines 10 and 11: The NumPy form evaluates all four step numbers at once. `np.minimum` takes the element-wise minimum of two arrays [from docs](https://numpy.org/doc/stable/reference/generated/numpy.minimum.html).
- Lines 12 and 13: The paper's settings. The format `.3e` inside an f-string prints a number in scientific notation with three digits after the point.
- Lines 14 to 19: An argmax by loop (N.10): which step number, from 1 to 20000, has the largest rate?

**Predict, then run.** Predict the last line: at which step is the rate largest?

**[run here]**

```text
1 0.0625
2 0.125
4 0.25
16 0.125
[0.0625 0.125  0.25   0.125 ]
1 1.747e-07
100 1.747e-05
4000 6.988e-04
100000 1.398e-04
4000 6.988e-04
```

**Common mistake: misreading the negative exponents.** $x^{-0.5}$ is not $-x^{0.5}$ and not $-0.5x$. The minus sign in an exponent means “one over”. So $step\_num^{-0.5}$ is a small positive number, never a negative one. Catch it with the value $4^{-0.5}$: it must be 0.5. In code there is a related trap from N.3: `-4 ** 0.5` is $-(4^{0.5}) = -2$, a different thing from `4 ** -0.5`.

### ✅ Check yourself

1. In the tiny case ($d_\text{model} = 4$, $warmup\_steps = 4$), compute $lrate$ at $step\_num = 2$ by hand. Use $2^{-0.5} \approx 0.7071$. Which argument of $\min$ wins, and is this step in the rising or the falling phase?

<details><summary>Worked solution</summary>

$d_\text{model}^{-0.5} = 1/\sqrt{4} = 0.5$. First argument: $2^{-0.5} \approx 0.7071$. Second argument: $2 \times 4^{-1.5} = 2 \times 0.125 = 0.25$. The smaller is 0.25, the second argument, which is the rising one. So $lrate = 0.5 \times 0.25 = 0.125$. Step 2 is below $warmup\_steps = 4$, so it is in the rising phase. The Python block prints the same value in its second output line.

</details>

Next: [N.22 Label-smoothed cross-entropy](#f-smoothing).

<a id="f-smoothing"></a>
## N.22 Formula 6 of 6: label-smoothed cross-entropy

**Prerequisites.** N.5, N.11, N.17. The natural logarithm from [1D](00_math_foundations_1d_exponents_and_logarithms.md#log). Cross-entropy is built from nothing in [4A](00_math_foundations_4a_chance_to_cross_entropy.md#u-cross-entropy), and [Chapter 10 §10.3](10_training_and_inference.md) studies label smoothing itself.

**In plain words.** A **loss** is one number that says how wrong a prediction is. Smaller is better. For a model that outputs probabilities, the usual loss is **cross-entropy**. It compares the predicted probabilities with a target list of probabilities. In plain training the target is one-hot: all the weight on the correct class (N.11). **Label smoothing** softens the target: most of the weight stays on the correct class, and a small amount, $\epsilon$, is shared among the other classes. The paper states only the amount: “we employed label smoothing of value $\epsilon_{ls} = 0.1$” (§5.4). It prints no formula and cites Szegedy and others (2015) for the method. The formula below is the one this program's code computes, in `label_smoothed_loss` in `code/transformer.py`.

**Definition (this program's convention).** For one position with $V$ classes, correct class $c$, predicted probabilities $p = \mathrm{softmax}(z)$ and smoothing amount $\epsilon$:

$$\tilde{y}_i = \begin{cases} 1 - \epsilon & \text{if } i = c \\[2pt] \dfrac{\epsilon}{V - 1} & \text{otherwise} \end{cases} \qquad\qquad L = -\sum_{i=1}^{V} \tilde{y}_i \ln p_i$$

> **Mental model:** Build a softened target. Then take a weighted sum of the log-probabilities, with the target as the weights, and flip the sign.

**Say it aloud.**

- “y-tilde sub i equals one minus epsilon if i equals c, and epsilon over V minus one otherwise.” The big brace is read “equals … if …, and … otherwise”. It is a definition by cases.
- “L equals minus the sum from i equals one to V of y-tilde sub i times the natural log of p sub i.”
- $\tilde{y}$ is read “y tilde”. The wavy mark means “a modified version of $y$”.
- $\ln$ is read “natural log” or “l n”.

**How to think.**

1. Symbols and shapes. $z \in \mathbb{R}^V$: the logits. $p \in \mathbb{R}^V$: probabilities, adding up to 1. $\tilde{y} \in \mathbb{R}^V$: the target, also adding up to 1. $c$ is one whole number, a class. $\epsilon$ is one small number. $L$ is one number.
2. The brace is an indicator in disguise (N.11): $\tilde{y}_i = (1 - \epsilon)\,\delta_{ic} + \frac{\epsilon}{V - 1}(1 - \delta_{ic})$.
3. Check that the target adds up to 1: one entry of $1 - \epsilon$ and $V - 1$ entries of $\epsilon/(V - 1)$ give $1 - \epsilon + \epsilon = 1$.
4. Every $\ln p_i$ is negative or zero, because every $p_i$ is at most 1. The minus sign in front makes $L$ positive or zero.
5. Set $\epsilon = 0$ to recover the plain loss: the target becomes one-hot, every term but one vanishes, and $L = -\ln p_c$.

**Worked by hand.** The tiny case has $V = 4$ classes, $\epsilon = 0.1$ and correct class $c = 3$. The logits are chosen so that the probabilities come out round: $z = (0, 0, \ln 6, \ln 2)$ gives tops 1, 1, 6, 2, bottom 10, and $p = (0.1, 0.1, 0.6, 0.2)$.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py formula smoothing
```

```text
Formula   L = - sum_{i=1}^{V} y~_i ln(p_i),   y~_i = 1 - eps if i = c, else eps / (V - 1)
          [paper section 5.4 gives eps_ls = 0.1 and no formula; this is the form in code/transformer.py]
Say       "L equals minus the sum from i equals 1 to V of y-tilde sub i times the natural log of p sub i"
Symbols   L     the loss for one position, one number
          V     the number of classes (vocabulary size)   4 here
          p     predicted probabilities, softmax of the logits   shape (4,)
          y~    the smoothed target distribution                 shape (4,)
          c     the correct class   the third class (index 2 when counting from 0)
          eps   the smoothing amount   0.1
Unrolled
  p  = softmax(logits) = [0.1000, 0.1000, 0.6000, 0.2000]
  y~ ≈ [0.0333, 0.0333, 0.9000, 0.0333]   (1 - 0.1 = 0.9 on the correct class; 0.1 / 3 ≈ 0.0333 on each other class)
  decimals rounded to 4 places; products and totals retain full precision
  i = 1: y~_1 * ln(p_1) ≈ 0.0333 * ln(0.1000) ≈ 0.0333 * -2.3026 ≈ -0.0768
  i = 2: y~_2 * ln(p_2) ≈ 0.0333 * ln(0.1000) ≈ 0.0333 * -2.3026 ≈ -0.0768
  i = 3: y~_3 * ln(p_3) ≈ 0.9000 * ln(0.6000) ≈ 0.9000 * -0.5108 ≈ -0.4597
  i = 4: y~_4 * ln(p_4) ≈ 0.0333 * ln(0.2000) ≈ 0.0333 * -1.6094 ≈ -0.0536
  sum ≈ -0.6669   L = -(sum) ≈ 0.6669
  plain cross-entropy (eps = 0) for comparison: -ln(0.6000) ≈ 0.5108
  token perplexity = exp(-ln(p_c)) ≈ 1.6667; exp(smoothed loss) ≈ 1.9482
Loops     0.6669
NumPy     0.6669
Check     within absolute tolerance 1e-12: True
```

The smoothed loss is larger than the plain loss in this example. The prediction stays fixed while the loss's target distribution changes. This does not measure the effect of label smoothing on evaluation perplexity. Token perplexity is the exponential of the mean **unsmoothed** negative log-probability of the observed tokens ([4A](00_math_foundations_4a_chance_to_cross_entropy.md#u-perplexity)). Here $p_c = 0.6$, so token perplexity is $\exp(-\ln 0.6) = 1/0.6 \approx 1.6667$ under either scoring comparison. Exponentiating the smoothed objective gives approximately $1.9482$, a different quantity. The paper's §5.4 reports a training effect: smoothing worsened perplexity while improving accuracy and BLEU. This fixed-prediction example does not establish that effect.

**Python, line by line.**

```python
import math
import numpy as np

logits = [0.0, 0.0, math.log(6.0), math.log(2.0)]
V = len(logits)
c = 3
eps = 0.1
shifted = [z - max(logits) for z in logits]
exps = [math.exp(s) for s in shifted]
p = [e / sum(exps) for e in exps]
log_p = [s - math.log(sum(exps)) for s in shifted]
print([round(v, 4) for v in p])
target = []
for i in range(1, V + 1):
    if i == c:
        target.append(1 - eps)
    else:
        target.append(eps / (V - 1))
print([round(v, 4) for v in target], round(sum(target), 10))
loss = 0.0
for i in range(1, V + 1):
    loss = loss - target[i - 1] * log_p[i - 1]
print(round(loss, 4))
zn = np.array(logits)                            # (4,)
shifted_n = zn - np.max(zn)                      # (4,)
log_pn = shifted_n - np.log(np.sum(np.exp(shifted_n)))  # (4,)
tn = np.zeros(V) + eps / (V - 1)                 # (4,)
tn[c - 1] = 1 - eps
loss_np = float(-np.sum(tn * log_pn))
print(round(loss_np, 4), math.isclose(loss, loss_np))
print(round(-log_p[c - 1], 4))
```

**What each line does.**

- Lines 8 to 10: Subtract the largest logit and compute softmax as in N.17.
- Line 11: Compute log-probabilities directly: $\ln p_i = (z_i-m) - \ln \sum_j e^{z_j-m}$. This avoids taking the logarithm of a probability that has rounded to zero.
- Lines 13 to 18: The definition by cases as an `if` and an `else`. The loop counts classes from 1, like the formula.
- Line 19: The target and its total, which must be 1.
- Lines 20 to 22: The sum, with the minus sign folded into each step. `target[i - 1]` and `log_p[i - 1]` apply the rule of N.1.
- Lines 24 to 26: The same direct log-probabilities with NumPy. `np.log` is the natural logarithm [from docs](https://numpy.org/doc/stable/reference/generated/numpy.log.html). Even shifted probabilities can underflow; computing these logs directly keeps finite log-probabilities for cases such as scores $(0, -1000)$.
- Lines 27 and 28: Fill the target array, then overwrite the correct class at index `c - 1`.
- Line 29: The whole loss in one line.
- Line 31: The plain cross-entropy, $-\ln p_c$, for comparison.

**Predict, then run.** Use the transcript to write all five lines.

**[run here]**

```text
[0.1, 0.1, 0.6, 0.2]
[0.0333, 0.0333, 0.9, 0.0333] 1.0
0.6669
0.6669 True
0.5108
```

**Common mistake: assuming every “label smoothing 0.1” means this formula.** Szegedy and others define the smoothed target as $(1 - \epsilon)\,\delta_{k,y} + \epsilon\,u(k)$ with a uniform $u(k) = 1/K$ over all $K$ classes. Under that convention the correct class also receives a share of $\epsilon$: with 4 classes and $\epsilon = 0.1$ the target is $0.925$ on the correct class and $0.025$ on each other class. PyTorch's built-in `label_smoothing` argument follows that mixture with a uniform distribution [from docs](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html). This program's code puts $0.9$ on the correct class and $0.1/3$ on each other class. Both targets add up to 1, and they give different loss values. Catch it by printing the target list before trusting a loss number. [Chapter 10](10_training_and_inference.md) measures the difference.

### ✅ Check yourself

1. Three classes, $\epsilon = 0.1$, correct class $c = 1$, and predicted probabilities $p = (0.8, 0.1, 0.1)$. Write $\tilde{y}$. Then compute $L$ using the supplied approximations $\ln 0.8 \approx -0.2231$ and $\ln 0.1 \approx -2.3026$. Keep every product digit, add, and round only the final loss to four decimal places. For this hand exercise, round an exact halfway tie upward.

<details><summary>Worked solution</summary>

The correct class gets $1 - 0.1 = 0.9$. The other $V - 1 = 2$ classes share $0.1$: $0.05$ each. So $\tilde{y} = (0.9, 0.05, 0.05)$, which adds up to 1. With the supplied logarithms, the products are exactly $0.9 \times (-0.2231) = -0.20079$ and $0.05 \times (-2.3026) = -0.11513$, twice. Their sum is $-0.43105$, so the approximate loss before final rounding is $0.43105$. The stated halfway-up rule gives $L \approx 0.4311$. Rounding each product first instead gives $0.4310$; rounding the final tie to even also gives $0.4310$. Those are different rounding procedures. Using full-precision logarithms gives approximately $0.4310877$, which rounds to $0.4311$ without a tie. The plain loss is $-\ln 0.8 \approx 0.2231$.

</details>

Next: [N.23 The lookup table](#lookup).

<a id="lookup"></a>
## N.23 The notation-to-Python lookup table

**Prerequisites.** Units N.1 to N.22. This unit adds no new notation. It collects the translations on one page.

**In plain words.** Every unit paired a piece of notation with a spoken reading, a plain-Python form and a NumPy form. The table below gathers those pairs. It is for looking things up after you have done the units. It does not replace them: a row tells you what to type, and the unit tells you why.

**Definition.** The table is printed by `code/math/notation_steps.py lookup`. A test compares every row printed by the script with this page, so the table and the code cannot drift apart. In the subscript, sum, product, shape, max, argmax and norm rows, `x` is a list in plain Python and a one-dimensional NumPy array in NumPy. In the power, absolute-value, scalar ReLU and inverse-square-root rows, plain-Python `x` is a single number; the NumPy forms also act entry by entry on arrays. The inverse square root requires positive inputs. `W` and `A` are lists of rows or two-dimensional arrays. The subscripts $i$ and $j$ count from 1. The indicator condition `c` is Boolean; NumPy also accepts an array of Boolean conditions. The softmax row gives one entry, assumes small scores for its direct exponentials, and uses the same one-based $i$; use the shifted form in N.17 for larger scores.

| Unit | Notation | Say it | Plain Python | NumPy |
|---|---|---|---|---|
| N.1 | $x_i$ | x sub i | `x[i - 1]` | `x[i - 1]` |
| N.2 | $W_{ij}$ | W sub i j | `W[i - 1][j - 1]` | `W[i - 1, j - 1]` |
| N.3 | $x^2$ | x squared | `x ** 2` | `x ** 2` (each entry) |
| N.3 | $x^{(l)}$ | x superscript l; x at layer l | `xs[l]`, a label and not a power | `xs[l]` |
| N.3 | $A^\top$ | A transpose | `[[A[i][j] for i in range(m)] for j in range(n)]` | `A.T` |
| N.5 | $\sum_{i=1}^{n} x_i$ | the sum from i equals 1 to n of x sub i | `sum(x[i - 1] for i in range(1, n + 1))` | `np.sum(x)` |
| N.6 | $\sum_{j} A_{ij}$ | the sum over j of A sub i j (one total per row) | `[sum(row) for row in A]` | `np.sum(A, axis=1)` |
| N.6 | $\sum_{i}\sum_{j} A_{ij}$ | the sum over i and j of A sub i j | `sum(sum(row) for row in A)` | `np.sum(A)` |
| N.7 | $\prod_{i=1}^{n} x_i$ | the product from i equals 1 to n of x sub i | `math.prod(x)` | `np.prod(x)` |
| N.8 | $x \in \mathbb{R}^{d}$ | x is in R d; x is a list of d real numbers | `len(x) == d` | `x.shape == (d,)` |
| N.8 | $W \in \mathbb{R}^{m \times n}$ | W is in R m by n; m rows and n columns | `len(W) == m and len(W[0]) == n` | `W.shape == (m, n)` |
| N.8 | $a \in S$ | a is in S; a is an element of S | `a in S` | `np.isin(a, list(S))` |
| N.9 | $f(x; \theta)$ | f of x, with parameters theta | `f(x, theta)` | `f(x, theta)` |
| N.9 | $(f \circ g)(x)$ | f after g, of x | `f(g(x))` | `f(g(x))` |
| N.10 | $\max_i x_i$ | the max over i of x sub i | `max(x)` | `np.max(x)` |
| N.10 | $\arg\max_i x_i$ | the arg max over i of x sub i | `x.index(max(x))` (counts from 0) | `np.argmax(x)` (counts from 0) |
| N.11 | $\mathbb{1}[c]$ | the indicator of c; one if c is true, else zero | `1 if c else 0` | `np.asarray(c, dtype=int)` |
| N.11 | $\delta_{ij}$ | delta sub i j; one if i equals j, else zero | `1 if i == j else 0` | `np.eye(n)[i - 1, j - 1]` |
| N.12 | $\lvert x \rvert$ | the absolute value of x | `abs(x)` | `np.abs(x)` |
| N.12 | $\lVert x \rVert$ | the norm of x | `math.sqrt(sum(v * v for v in x))` | `np.linalg.norm(x)` |
| N.13 | $a \approx b$ | a is approximately equal to b | `math.isclose(a, b)` | `np.allclose(a, b)` |
| N.13 | $a := b$ | a is defined as b | `a = b` | `a = b` |
| N.14 | $\mathbb{E}_{x \sim p}[f(x)]$ | the expectation of f of x, with x drawn from p | `sum(p[i] * f(x[i]) for i in range(n))` | `np.sum(p * f(x))`, or `np.mean(f(samples))` |
| N.15 | $\frac{\partial L}{\partial w}$ | partial L, partial w; the partial derivative of L with respect to w | `(L(w + h) - L(w)) / h` (an estimate, small `h`) | the same estimate, one entry of the gradient |
| N.15 | $\nabla_\theta L$ | grad L with respect to theta; the gradient of L | a list with one partial derivative per parameter | an array with the same shape as `theta` |
| N.16 | $O(n^2)$ | big O of n squared; order n squared | example: two nested constant-work loops over `range(n)` | eventually at most a fixed constant times `n * n` |
| N.17 | $\mathrm{softmax}(z)_i$ | softmax of z, entry i | `math.exp(z[i - 1]) / sum(math.exp(v) for v in z)` | `(np.exp(z) / np.sum(np.exp(z)))[i - 1]` |
| N.18 | $QK^\top$ | Q K transpose | three nested loops (`matmul`) | `Q @ K.T` |
| N.19 | $\max(0, x)$ | the max of zero and x (ReLU) | `max(0.0, x)` | `np.maximum(0, x)` |
| N.21 | $x^{-0.5}$ | x to the minus one half; one over the square root of x | `x ** -0.5` | `x ** -0.5` |

> **Mental model:** The table is a phrasebook. A phrasebook helps you after you know the grammar.

**Say it aloud.** Choose any five rows. Cover the “Say it” column. Say each notation aloud, then uncover and compare. Repeat until five in a row are right.

**How to think.** For a formula that is not in the table:

1. Break it into pieces that are in the table.
2. Find the shape of each piece.
3. Work from the innermost piece outward.
4. Unroll the smallest case by hand before writing code.
5. Write the loop first. Then replace the loop by the NumPy call and check that the two agree.

**Worked by hand.** Translate $\lVert x \rVert_2^2 = \sum_{i=1}^{n} x_i^2$ for $x = (3, -4)$ using three rows of the table.

- Row $x_i$: `x[i - 1]`.
- Row $x^2$: `** 2`.
- Row $\sum_{i=1}^{n}$: `sum(... for i in range(1, n + 1))`.
- Assembled: `sum(x[i - 1] ** 2 for i in range(1, n + 1))`.
- By hand: $3^2 + (-4)^2 = 9 + 16 = 25$, the squared norm from N.12.

**Python, line by line.**

```python
import math
import numpy as np

x = [3, -4]
n = len(x)
print(sum(x[i - 1] ** 2 for i in range(1, n + 1)))
print(int(np.sum(np.array(x) ** 2)))
A = [[1, 2, 3], [4, 5, 6]]
print([sum(row) for row in A], np.sum(np.array(A), axis=1))
print(math.prod(x), int(np.prod(x)))
print(x.index(max(x)), int(np.argmax(x)))
print(np.array_equal(np.array(A).T, [[A[i][j] for i in range(2)] for j in range(3)]))
```

**What each line does.**

- Line 6: The assembled translation of $\sum_i x_i^2$.
- Line 7: The NumPy row for the same thing: square each entry, then `np.sum`.
- Line 9: The row for $\sum_j A_{ij}$, in both columns.
- Line 10: The row for $\prod_i x_i$.
- Line 11: The row for $\arg\max_i x_i$. Both forms count from 0.
- Line 12: The row for $A^\top$: the NumPy form and the nested-loop form build the same grid.

**Predict, then run.** Write the six lines of output.

**[run here]**

```text
25
25
[6, 15] [ 6 15]
-12 -12
0 0
True
```

**Common mistake: using the table without the shapes.** A row such as `np.sum(A, axis=1)` is correct only when `A` has the shape the row assumes. Pasting it onto an array with one more axis, such as a batch of matrices, sums the wrong index and raises no error. Catch it by printing `.shape` before and after every line you take from the table, and by comparing with the free subscripts of the formula (N.6).

### ✅ Check yourself

1. Without looking at the table, write the plain-Python form and the NumPy form of each: $\sum_{i=1}^{n} x_i$, $W_{ij}$, $A^\top$, $\arg\max_i x_i$, $\lVert x \rVert$. Then check against the table.

<details><summary>Worked solution</summary>

$\sum_{i=1}^{n} x_i$: `sum(x[i - 1] for i in range(1, n + 1))`, or simply `sum(x)`; NumPy `np.sum(x)`. $W_{ij}$: `W[i - 1][j - 1]`; NumPy `W[i - 1, j - 1]`. $A^\top$: `[[A[i][j] for i in range(m)] for j in range(n)]`; NumPy `A.T`. $\arg\max_i x_i$: `x.index(max(x))`; NumPy `np.argmax(x)`; both count from 0, so add one to report a mathematical position. $\lVert x \rVert$: `math.sqrt(sum(v * v for v in x))`; NumPy `np.linalg.norm(x)`.

</details>

Next: [Reading the experiment](#reading-the-experiment).

<a id="reading-the-experiment"></a>
## Reading the experiment

Read this section after your prediction from the [🔬 Do block](#do) is in your log and you have run the command yourself. This is the author's run on the laptop.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/notation_steps.py experiment
```

```text
Largest absolute difference between the loop version and the NumPy version
pe uses the same 50 positions and width 16 for every seed; other inputs vary
formula      seed 0     seed 1     seed 2     seed 3     seed 4     largest    range across seeds
softmax      5.6e-17    0.0e+00    5.6e-17    1.1e-16    0.0e+00    1.1e-16    0.0e+00 to 1.1e-16
attention    2.2e-16    1.1e-16    3.3e-16    5.4e-16    2.2e-16    5.4e-16    1.1e-16 to 5.4e-16
ffn          7.1e-15    1.8e-15    2.7e-15    3.6e-15    5.1e-15    7.1e-15    1.8e-15 to 7.1e-15
lrate        1.1e-19    5.4e-20    2.7e-20    2.7e-20    2.7e-20    1.1e-19    2.7e-20 to 1.1e-19
pe           2.8e-17    2.8e-17    2.8e-17    2.8e-17    2.8e-17    2.8e-17    2.8e-17 to 2.8e-17
smoothing    0.0e+00    0.0e+00    0.0e+00    0.0e+00    4.4e-16    4.4e-16    0.0e+00 to 4.4e-16
largest difference anywhere: 7.1e-15
every difference below 1e-12: True
```

How to read the table. Each row is one formula. Each of the five middle columns is one seed. The softmax, attention, FFN, learning-rate and smoothing inputs vary with it. Positional encoding uses the same 50 positions and width 16 in every column. Its repeated difference and zero range do not measure variation across inputs. Each entry is the largest absolute difference between the loop result and the NumPy result for that formula and that seed. The notation `7.1e-15` means $7.1 \times 10^{-15}$. The last column is the range across the five seeds: the smallest and the largest entry of the row.

What the run shows.

- Every difference is below $10^{-12}$. On these inputs the outputs pass the stated absolute tolerance check. That does not prove the absence of a reading mistake.
- The differences are not all exactly 0. Some entries are exactly `0.0e+00` and most are not. So the two versions do not always produce identical floats.
- On this run the feed-forward network has the largest difference, and the learning rate has the smallest.

An interpretation, which the experiment does not prove. Both versions implement the same formulas but can order their operations differently, and a float is rounded after every operation, so the last digits can differ. NumPy's `np.sum` often uses partial pairwise summation; the choice depends on the reduction axis and memory layout. A literal running-total loop adds left to right [from docs](https://numpy.org/doc/stable/reference/generated/numpy.sum.html). The size of the difference follows the size of the numbers. The learning rates are near $10^{-4}$, so their rounding differences are tiny in absolute terms. The feed-forward outputs here are sums of 32 products of ordinary-sized numbers, so their absolute differences are the largest (my estimate; the experiment does not isolate the cause).

What the experiment does not show. The exact digits depend on the machine and on the NumPy build, so your table can differ from this one in its small entries. Agreement between two implementations also does not show that either matches the paper: the hand-unrolled tiny cases in N.17 to N.22 check the translation on those cases, rather than proving it for all inputs.

<a id="act"></a>
## 📓 Act: log the experiment and repair a mistake

Open your own `work/day0/math_foundations_1e_reading_math_notation/log.md` and complete one entry with these fields: Date, Question, Prediction, Result, Surprise and Next step. The Question is the one from the 🔬 Do block. Copy your Prediction exactly as you wrote it before running anything. For the Result, paste the table from `notation_steps.py experiment`, including the second run with seeds 5 to 9.

Score the prediction as hit, near or miss, and write one sentence of explanation. Use this rule: **hit** if you chose “about $10^{-16}$” (of the four choices, the nearest to the largest difference in your own table) and you named the formula that came out largest in your own table; **near** if only the size was right; **miss** otherwise. A miss is useful data: write which part of your reasoning failed (for example, “I assumed two correct programs must print identical floats”).

Then repair one real mistake. Choose an error from your own Check-yourself attempts or from code you typed. Keep the original attempt unchanged in `notes.md`. Mark the first wrong step, name the rule from this lesson that it broke (for example, “N.5: `range` stops before its second argument”), and write the repaired version. Finally, read aloud and compute a fresh example of the same kind, with numbers you choose, before you call the gap closed.

Open questions to carry forward:

- Why does Eq. 1 divide by $\sqrt{d_k}$ and not by $d_k$? The paper gives its reason in §3.2.1 and footnote 4. [Chapter 8](08_math_deep_dive.md) proves the variance statement behind it.
- The paper's Eq. 1 applies softmax to a matrix. How does a mask change the scores before the softmax? See [Chapter 6](06_attention_intuition.md).
- How is $\nabla_\theta L$ computed for a formula as long as Eq. 1 without nudging every parameter one at a time? [Change to gradient 3A](00_math_foundations_3a_change_to_gradient.md) starts the answer and [Chapter 15](15_backprop_by_hand.md) finishes it.
- Two conventions for label smoothing give different losses. How large is the difference on a real model? [Chapter 10](10_training_and_inference.md) measures it.

Submit for critique: paste your log entry, your repaired mistake and your raw experiment output into Claude or Codex together with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask the reviewer to judge whether your prediction was stated precisely, whether your table supports your conclusion, and whether your repair names the correct rule. Record the critique and your response in your own notes. Do not copy author evidence into your work folder.

## ✅ Check yourself

These final problems mix units and change the inputs. Attempt each on paper, aloud, before opening its solution.

1. Read aloud and compute: $\sum_{i=1}^{3} \sum_{j=1}^{2} i \cdot j$.

<details><summary>Worked solution</summary>

“The sum from i equals one to three, the sum from j equals one to two, of i times j.” Inner sum first, with $i$ fixed: $\sum_{j=1}^{2} i \cdot j = i \times 1 + i \times 2 = 3i$. Outer sum: $3 \times 1 + 3 \times 2 + 3 \times 3 = 3 + 6 + 9 = 18$. In Python: `sum(i * j for i in range(1, 4) for j in range(1, 3))`.

</details>

2. The paper's §3.2.2 defines $\mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ with $W_i^Q \in \mathbb{R}^{d_\text{model} \times d_k}$. Read the definition aloud. Say what each subscript and superscript on $W_i^Q$ is. If $Q$ has shape $(10, 512)$ and $d_k = 64$, what is the shape of $QW_i^Q$?

<details><summary>Worked solution</summary>

“Head i equals attention of Q W-i-Q, K W-i-K, and V W-i-V.” On $W_i^Q$, the subscript $i$ is a label for which head (1 to $h$), and the superscript $Q$ is a label meaning “for queries”. Neither is a position in a list, and the superscript is not a power (N.3). “W-i-Q is in R d-model by d-k”: a matrix with 512 rows and 64 columns. $Q$ is $(10, 512)$ and $W_i^Q$ is $(512, 64)$. The inner sizes match, so the product has shape $(10, 64)$: ten queries, each now of length $d_k$.

</details>

3. Change one input in N.18: replace $d_k$ by 16 for a query $q = (4, 0, \dots, 0)$ and two keys whose dot products with $q$ are 8 and 0. Compute the scaled scores and the attention weights. Use $e^2 \approx 7.389$.

<details><summary>Worked solution</summary>

$\sqrt{16} = 4$. Scaled scores: $8/4 = 2$ and $0/4 = 0$. Softmax of $(2, 0)$: tops $e^2 \approx 7.389$ and $e^0 = 1$. Bottom: $8.389$. Weights: $7.389/8.389 \approx 0.881$ and $1/8.389 \approx 0.119$. They add up to 1. Without the scaling the scores would be $(8, 0)$ and the first weight would be even closer to 1.

</details>

4. For small scores, a friend writes this NumPy line for softmax over each row of a score matrix `S` of shape $(5, 7)$: `P = np.exp(S) / np.sum(np.exp(S), axis=0)`. It runs without error. What is wrong, and which printed check exposes it?

<details><summary>Worked solution</summary>

`axis=0` sums away the row index, so the bottom of the fraction is one total per column, with shape $(7,)$. Each column is then divided by its own total: the columns add up to 1, and the rows do not. The formula wants one total per row: `np.sum(np.exp(S), axis=1, keepdims=True)`, with shape $(5, 1)$. The check from N.17 exposes it: `np.sum(P, axis=1)` must print five ones.

</details>

5. Say aloud, then translate into Python with loops: $\mathbb{E}_{x \sim p}\big[\mathbb{1}[x > 1]\big]$ for values $(1, 2, 3)$ with probabilities $(0.5, 0.3, 0.2)$. What does the number mean?

<details><summary>Worked solution</summary>

“The expectation, with x drawn from p, of the indicator that x is greater than one.” Weighted sum: $0.5 \times \mathbb{1}[1 > 1] + 0.3 \times \mathbb{1}[2 > 1] + 0.2 \times \mathbb{1}[3 > 1] = 0.5 \times 0 + 0.3 \times 1 + 0.2 \times 1 = 0.5$. In Python: `sum(p[i] * (1 if values[i] > 1 else 0) for i in range(3))`. The expectation of an indicator is the probability that its condition holds: here, the probability that a draw is greater than 1.

</details>

**Ready for the next step?** Without looking, read Eq. 1, Eq. 2 and Eq. 3 of the paper aloud, word for word, and give the shape of every symbol in Eq. 1. Then rebuild the loop version of softmax and of attention from a blank file and check them against NumPy on the tiny case. If any reading needs the page, redo that unit before moving on.

Next: [Math 1: variables, expressions and equations →](00_math_foundations_1_numbers_algebra_functions.md#equations)

<a id="sources"></a>
## Sources

Every URL below was opened on 2026-12-08. The file sources_checked.md (local/historical artifact omitted) in the evidence folder records, for each one, the claim this lesson rests on it and the sentence on the page that supports the claim.

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, “Attention Is All You Need”, 2017. <https://arxiv.org/abs/1706.03762>. Local text: [paper/attention_is_all_you_need.txt](../paper/README.md). Accessed 2026-12-08. Used in N.3 and N.8 (§3.2.2, $W_i^Q$), N.4 (§5.3, §5.4), N.9 (§3.1), N.16 (Table 1, §4), N.17 (§3.2.1, §3.4), N.18 (§3.2.1, Eq. 1), N.19 (§3.3, Eq. 2), N.20 (§3.5), N.21 (§5.3, Eq. 3), N.22 (§5.4).
2. Szegedy, Vanhoucke, Ioffe, Shlens and Wojna, “Rethinking the Inception Architecture for Computer Vision”, 2015. <https://arxiv.org/abs/1512.00567>; formula read in the HTML rendering at <https://ar5iv.labs.arxiv.org/html/1512.00567> (§7). Accessed 2026-12-08. Used in N.22 (the original label-smoothing target).
3. Kingma and Ba, “Adam: A Method for Stochastic Optimization”, 2014. <https://arxiv.org/abs/1412.6980>. Accessed 2026-12-08. Used in N.4 (the source of $\beta_1$, $\beta_2$ and $\epsilon$).
4. Knuth, “Two notes on notation”, 1992. <https://arxiv.org/abs/math/9205211>. Accessed 2026-12-08. Used in N.11 (Iverson's bracket convention).
5. NIST Digital Library of Mathematical Functions, “Common Notations and Definitions”. <https://dlmf.nist.gov/front/introduction>. Accessed 2026-12-08. Used in N.8 ($\in$, $\mathbb{R}$), N.11 (Kronecker delta) and N.13 ($\equiv$).
6. NIST Dictionary of Algorithms and Data Structures, “big-O notation”. <https://xlinux.nist.gov/dads/HTML/bigOnotation.html>. Accessed 2026-12-08. Used in N.16 (the formal definition).
7. The Python Tutorial, “An Informal Introduction to Python” (numbers, strings, lists). Python Software Foundation. <https://docs.python.org/3/tutorial/introduction.html>. Accessed 2026-12-08. Used in N.1 and N.3.
8. The Python Tutorial, “Data Structures” and “Floating-Point Arithmetic: Issues and Limitations”. <https://docs.python.org/3/tutorial/datastructures.html>, <https://docs.python.org/3/tutorial/floatingpoint.html>. Accessed 2026-12-08. Used in N.8 and N.13.
9. The Python Standard Library, “Built-in Functions” (`abs`, `bool`, `len`, `max`, `min`, `sum`). <https://docs.python.org/3/library/functions.html>. Accessed 2026-12-08. Used in N.1, N.5, N.10, N.11, N.12, N.21.
10. The Python Standard Library, “Built-in Types” (`range`, sequence operations, sets). <https://docs.python.org/3/library/stdtypes.html>. Accessed 2026-12-08. Used in N.1, N.8, N.10.
11. The Python Standard Library, “math” (`exp`, `isclose`, `log`, `prod`, `sin`, `cos`, `sqrt`). <https://docs.python.org/3/library/math.html>. Accessed 2026-12-08. Used in N.7, N.12, N.13, N.17, N.20.
12. The Python Standard Library, “unicodedata” and “typing”. <https://docs.python.org/3/library/unicodedata.html>, <https://docs.python.org/3/library/typing.html>. Accessed 2026-12-08. Used in N.4 and N.9.
13. The Python Language Reference, “Expressions” (power operator, `@`, membership tests, assignment expressions) and “Lexical analysis” (keywords). <https://docs.python.org/3/reference/expressions.html>, <https://docs.python.org/3/reference/lexical_analysis.html>. Accessed 2026-12-08. Used in N.3, N.4, N.8, N.13, N.18.
14. NumPy user guide, “Indexing on ndarrays” and “Broadcasting”. NumPy Developers. <https://numpy.org/doc/stable/user/basics.indexing.html>, <https://numpy.org/doc/stable/user/basics.broadcasting.html>. Accessed 2026-12-08. Used in N.2 and N.20.
15. NumPy API reference, one page per function: `numpy.sum`, `numpy.prod`, `numpy.max`, `numpy.argmax`, `numpy.maximum`, `numpy.minimum`, `numpy.mean`, `numpy.exp`, `numpy.log`, `numpy.sqrt`, `numpy.sin`, `numpy.cos`, `numpy.absolute`, `numpy.arange`, `numpy.eye`, `numpy.allclose`, `numpy.matmul`, `numpy.linalg.norm`, `numpy.ndarray.T`, `numpy.ndarray.shape`, under <https://numpy.org/doc/stable/reference/generated/>. Accessed 2026-12-08. Used in N.2, N.3, N.6, N.7, N.10, N.11, N.12, N.13, N.14, N.17 to N.22 and in Reading the experiment.
16. NumPy API reference, “Random Generator” and `Generator.choice`. <https://numpy.org/doc/stable/reference/random/generator.html>, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html>. Accessed 2026-12-08. Used in N.14.
17. PyTorch documentation, `torch.nn.CrossEntropyLoss` (`label_smoothing`). <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>. Accessed 2026-12-08. Used in N.22.

**Secondary sources to expand with**

- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press, 2016), the “Notation” pages: <https://www.deeplearningbook.org/contents/notation.html>. A compact reference for the notation used across deep-learning papers: sets, indexing, calculus and probability signs.
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020): <https://mml-book.github.io/>. A free textbook that develops the linear algebra, calculus and probability behind the symbols.
- Graham, Knuth and Patashnik, *Concrete Mathematics*, second edition (Addison-Wesley, 1994), chapter 2 “Sums”: <https://www-cs-faculty.stanford.edu/~knuth/gkp.html>. The standard treatment of sigma notation, changing the order of summation, and the bracket notation of N.11.
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning*, appendix “Mathematics for Deep Learning”: <https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/index.html>. Notation next to runnable code, in the same spirit as this lesson.
- Huang and others, “The Annotated Transformer”: <https://nlp.seas.harvard.edu/annotated-transformer/>. The paper's text interleaved with a PyTorch implementation; read it after N.17 to N.22.
- In this program: [Chapter 2 §2.1](02_math_from_zero.md) (the short phrasebook), [Chapter 21](21_the_annotated_paper.md) (a symbol table for the whole paper) and [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) (sets, functions and summation at textbook depth).

**Unverified claims**

- The pronunciations in the Greek table are common English usage as the author knows it. They were not traced to a reference work, and usage varies by country and by field.
- The “typical meaning” column of the Greek table describes habits in this program and in machine-learning writing. It is a guide, not a standard.
- The readings of $\propto$ (“is proportional to”) and $\ll$ (“is much less than”) in N.13 are standard usage, but no primary standard was opened for them. ISO 80000-2 is the international standard for mathematical signs; it was not accessed.
- The statement in N.20 that implementations count positions and column pairs from 0 was checked against this program's `code/transformer.py` only. The paper's own text says “pos is the position and i is the dimension” and gives no starting value.
