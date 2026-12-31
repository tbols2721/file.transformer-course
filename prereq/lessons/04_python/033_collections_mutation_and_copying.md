# 033 Collections, mutation, and copying

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of code, how to think about it, a trace by hand with no step skipped (a table that shows which name refers to which object after every line), the same thing run in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

**How to read the added parts.** Three conventions are used everywhere below.

- *Objects get labels.* A trace table gives every list object a label when the object is created: `L1`, `L2`, `L3` in short traces, and letters such as `A`, `B`, `P`, `Q` in the traces that match a picture. A label is not Python code. It is a way to say "that particular list" on paper. Two names that refer to `L1` refer to one and the same object.
- *Identity is tested with `is`.* [Lesson 031](031_values_names_and_types.md) taught that `==` asks "are the values equal?" and `is` asks "is this the same object?". Every claim of the form "these two names refer to one object" is checked by printing `a is b`. No memory addresses are printed, because an address is different on every run and says nothing that `is` does not say.
- *Rules are quoted from Python's own documentation* for version 3.13, the version installed here, with the link beside the quotation. The original text links the 3.14 pages; this layer quotes the 3.13 pages.

## Prerequisites

Complete lessons 031–032. You need names, values, comparisons, and for loops. This lesson introduces the containers used in later numerical code. Predict outputs by drawing objects and references before running each independent block; explain afterward which operation changed an object and which changed a name.

## Learning goals

Choose lists, tuples, dictionaries, and sets according to the question. Index and slice sequences, preserve order when it matters, and understand membership. Distinguish assignment, mutation, shallow copying, and deeper reconstruction. Prevent shared-container bugs in small numerical tables and avoid confusing data structure shape with scientific meaning.

## Lists and tuples represent ordered positions

A **list** is an ordered collection written with square brackets, such as `[10, 20, 30]`. It can contain repeated values and objects of different types, although homogeneous numerical lists are often easier to validate. An **index** selects a position. Python positions begin at zero, so `values[0]` selects the first element. An index of −1 selects the last, −2 the preceding one. `len(values)` returns the number of elements.

A **tuple** is an ordered collection whose own element references cannot be replaced after creation. Commas create it: `(2, 3)` has two elements and `(2,)` has one. Parentheses around just `2` merely group the integer expression. The empty tuple is `()`. Both lists and tuples support indexing and iteration.

**Unpacking** assigns corresponding elements to several names: `x, y = point` requires exactly two supplied elements here. Order expresses a contract: `(width, height)` differs from `(height, width)`, even though both contain numbers. Membership `value in sequence` asks whether an equal element occurs, not whether a position exists.

```python
values = [10, 20, 30, 40]
print(values[0], values[-1], len(values))
print(20 in values, 1 in values)
point = (2, 5)
x, y = point
print(x, y)
print(len((2,)))
```

Expect `10 40 4`, `True False`, `2 5`, and `1`. Although index one exists in values, the value one is absent. An out-of-bounds single index raises an error; it does not produce an automatic missing value. Predict what changes when values contains only one element, distinguishing valid indices zero and −1 from invalid index one.

### Step by step: lists, tuples, indexes, unpacking and membership

This part takes the section above one idea at a time: what a list is, how an index selects one item, what makes a tuple a tuple, how unpacking gives several names their objects in one line, and what `in` asks.

#### Idea 1: a list is one object with numbered positions

**Say it aloud.** Read `values = [10, 20, 30, 40]` symbol by symbol as "values is assigned the list ten, twenty, thirty, forty". Read it by meaning as "build one list object that holds four items in order, then make the name `values` refer to that object". Read `values[0]` as "values at index zero" or "values sub zero", and by meaning as "the item in the first position of the list that `values` refers to". Read `values[-1]` as "values at index minus one", and by meaning as "the last item". Read `len(values)` as "len of values" or "the length of values": "how many items the list holds". Do not say "values zero" for `values[0]`: that drops the word that tells the listener an index is being used. Do not say "the zeroth item is the item number zero and the first item is `values[1]`" without care: in ordinary speech "the first item" means the item at index 0.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A list is one object. The official description is: "Lists are mutable sequences, typically used to store collections of homogeneous items" ([Built-in Types: Lists](https://docs.python.org/3.13/library/stdtypes.html#lists)). **Sequence** means the items have an order and each has a position number. **Mutable** means the list can be changed after it is made; the third section of this lesson is about that word. **Homogeneous** means "all of the same kind", for example all numbers.
2. *What does the list hold?* It holds references to other objects, one per position. The list `[10, 20, 30, 40]` has four positions. Position 0 refers to the integer 10. This detail does not matter while the items are numbers. It decides everything once the items are lists.
3. *What are the inputs of an indexing expression?* Two things: a sequence and an integer. `values[2]` needs the list and the integer 2. The result is the object stored at that position: an integer here, but possibly a list or another kind of object. Indexing does not wrap that object in a new outer list.
4. *What is fixed and what varies?* The rule "positions are numbered from 0" is fixed by the language. The length varies from list to list, so for a nonempty list the largest valid index varies: it is `len(values) - 1`. An empty list has no valid index.
5. *What would break it?* An index with no item behind it. A list of length 4 has indexes 0, 1, 2, 3 and also -1, -2, -3, -4. Any other integer raises an error.
6. *What is the smallest example with an item?* `[7]`, a list of length 1. Its only valid indexes are `0` and `-1`, and both select 7. The empty list `[]` has no valid index.
7. *What is it not saying?* `values[1]` is not "the item whose value is 1". The number in the brackets is a position, never a value.

**By hand, every step.** Find `values[-2]` for `values = [10, 20, 30, 40]` without running anything.

1. Count the items: `10`, `20`, `30`, `40`. There are 4. So `len(values)` is 4. (Counting.)
2. Number the positions from the left, starting at 0: position 0 holds 10, position 1 holds 20, position 2 holds 30, position 3 holds 40. (Rule: "origin 0" in the documentation's table of sequence operations: "`s[i]` ith item of s, origin 0".)
3. The index is negative, so apply the rule for negative indexes: "If i or j is negative, the index is relative to the end of sequence s: `len(s) + i` or `len(s) + j` is substituted" ([Common Sequence Operations, note 3](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations)). Substitute: `len(values) + (-2) = 4 - 2 = 2`. (Arithmetic.)
4. Read position 2 from step 2: it holds 30. So `values[-2]` is 30.

Check by a different route. Count from the right instead: the last item, 40, is index -1; the one before it, 30, is index -2. The check agrees.

The same four steps give the whole table.

| Index from the left | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Item | 10 | 20 | 30 | 40 |
| Index from the right | -4 | -3 | -2 | -1 |
| Left index computed as `4 + right index` | 4 - 4 = 0 | 4 - 3 = 1 | 4 - 2 = 2 | 4 - 1 = 3 |

**Picture.** Look at the top half first. The grey boxes are the items of a five-item list. The blue numbers above are the indexes counted from the left; they start at 0. The red numbers below are the indexes counted from the right; they start at -1. The same box has both numbers, and the sentence under the boxes gives the rule that links them. Conclude that there are two names for every position and that neither row has a number for "one past the end". The bottom half belongs to the next section on slices.

![A row of five list items with indexes zero to four above and minus five to minus one below, and under it the same row with fence posts numbered zero to five and the items between posts one and four shaded](../../figures/033_index_positions.png)

**Showing an error without stopping the program.** Several snippets in this lesson must show an error message. A program that meets an error stops, so the lines after it would never run. Python has a statement for "try this; if it fails with this kind of error, do something else and carry on". [Lesson 035](035_errors_modules_and_testing.md) teaches it fully. Here is the small part this lesson uses.

```text
try:
    risky line
except IndexError as error:
    print(type(error).__name__, "-", error)
```

Read it aloud as "try the risky line; except when an IndexError is raised, call the error object `error` and print its type's name and its message". The documentation describes the order of events: "First, the try clause (the statement(s) between the try and except keywords) is executed. If no exception occurs, the except clause is skipped and execution of the try statement is finished. If an exception occurs during execution of the try clause, the rest of the clause is skipped. Then, if its type matches the exception named after the except keyword, the except clause is executed, and then execution continues after the try/except block" ([Tutorial: Handling Exceptions](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). An **exception** is Python's word for an error object that interrupts normal execution. `type(error).__name__` is the name of the kind of error, for example `IndexError`.

**In Python, line by line.** The snippet uses plain Python only. One reminder from [lesson 001](../01_foundations/001_learning_and_running_python.md): a string written with an `f` before its opening quote, such as `f"index {k}"`, is an **f-string**; Python replaces each `{...}` by the value of the expression inside.

<!-- run:033-01 -->
```python
values = [10, 20, 30, 40]
n = len(values)
print("length:", n)

for k in range(n):
    print(f"index {k} from the left holds {values[k]}; the same item from the right is index {k - n}: {values[k - n]}")

print("first:", values[0], " last:", values[-1], " last by length:", values[n - 1])

for bad in (4, -5):
    try:
        print(values[bad])
    except IndexError as error:
        print(f"values[{bad}] fails: {type(error).__name__} - {error}")

single = [7]
print("one item:", single[0], single[-1], single[0] is single[-1])
```
<!-- out:033-01 -->
```text
length: 4
index 0 from the left holds 10; the same item from the right is index -4: 10
index 1 from the left holds 20; the same item from the right is index -3: 20
index 2 from the left holds 30; the same item from the right is index -2: 30
index 3 from the left holds 40; the same item from the right is index -1: 40
first: 10  last: 40  last by length: 40
values[4] fails: IndexError - list index out of range
values[-5] fails: IndexError - list index out of range
one item: 7 7 True
```

Walk through it one line at a time.

- `values = [10, 20, 30, 40]` builds one list object with four positions and makes the name `values` refer to it. Say: "values is assigned the list ten, twenty, thirty, forty."
- `n = len(values)` calls the built-in function `len` on the list. It returns the integer 4. After this line `n` refers to 4. Say: "n is assigned the length of values."
- `for k in range(n):` runs the indented line four times with `k` equal to 0, 1, 2, 3. Lesson 032 taught `range`. These are exactly the valid left indexes.
- Inside the loop, `values[k]` selects the item at left index `k`. The expression `k - n` is the matching right index: for `k = 0` it is `0 - 4 = -4`. `values[k - n]` selects with that negative index. The output shows the same item twice on every line, which confirms the rule `left index = length + right index`.
- `values[n - 1]` is the last item written with the length. `n - 1` is 3. It prints 40, the same as `values[-1]`.
- The second loop tries the two smallest invalid indexes: 4 (one past the right end) and -5 (one past the left end). Both raise `IndexError`. The documentation's definition is: "Raised when a sequence subscript is out of range" ([Built-in Exceptions: IndexError](https://docs.python.org/3.13/library/exceptions.html#IndexError)). A **subscript** is the expression inside the square brackets.
- `single = [7]` is the smallest list that has an item. `single[0]` and `single[-1]` are the same position, and `single[0] is single[-1]` prints `True`: one object reached by two index spellings.

**Common mistake.** Using the length as an index. A beginner reasons "the list has four items, so the fourth item is `values[4]`". The run above shows what happens: `values[4] fails: IndexError - list index out of range`. Notice it by the message `list index out of range` and by asking "what is the largest valid index?" For a nonempty list the answer is `len(values) - 1`. An empty list has no valid index, including `-1`; check for that case before asking for its last item. For the four-item list above, the repair is `values[3]`, `values[len(values) - 1]` or, best for "the last item", `values[-1]`. A second version of the same mistake is silent, and so more dangerous: `values[-0]` is not "the last item". The documentation adds to the rule quoted above: "But note that `-0` is still `0`." So `values[-0]` is `values[0]`, the first item.

#### Idea 2: a tuple is a fixed sequence, and the comma makes it

**Say it aloud.** Read `point = (2, 5)` as "point is assigned the tuple two, five". By meaning: "build one tuple object with two positions and make `point` refer to it". Read `(2,)` as "the one-item tuple containing two" or "two comma, in parentheses". Read `(2)` as "two in parentheses", which is the integer 2. Do not call `(2)` a tuple.

**How to think about it.** Ask these questions.

1. *What kind of object is this?* "Tuples are immutable sequences" ([Built-in Types: Tuples](https://docs.python.org/3.13/library/stdtypes.html#tuples)). A tuple has ordered, numbered positions like a list. **Immutable** means the tuple's own positions cannot be given new contents after the tuple is built.
2. *What makes it a tuple?* The comma. The language reference says: "A tuple of one item (a 'singleton') can be formed by affixing a comma to an expression (an expression by itself does not create a tuple, since parentheses must be usable for grouping of expressions). An empty tuple can be formed by an empty pair of parentheses" ([Data model: Tuples](https://docs.python.org/3.13/reference/datamodel.html#the-standard-type-hierarchy)). Parentheses already have a job in arithmetic: `(2 + 3) * 4`. So `(2)` has to mean the number 2.
3. *What is fixed and what varies?* The number of positions and what each position refers to are fixed for the life of the tuple. Nothing varies. That is the reason to choose a tuple: a reader of the code knows `(width, height)` will still have two positions ten lines later.
4. *What would break it?* Trying to assign to a position: `point[0] = 9` raises `TypeError`.
5. *What is the smallest example?* `()`, the empty tuple, with length 0. The smallest tuple with an item is `(2,)`.
6. *What is it not saying?* It is not saying that everything reachable from the tuple is frozen. A tuple that holds a list can still see that list change. Idea 3 of the section on mutation shows this.

**By hand, every step.** Decide the type and length of five expressions before running them.

1. `(2, 5)`: there is a comma between two expressions, so this is a tuple. It has two positions. Length 2. (Rule: commas form tuples.)
2. `(2)`: there is no comma. The parentheses group. The value is the integer 2. An integer has no length, so `len((2))` is an error. (Rule: "an expression by itself does not create a tuple".)
3. `(2,)`: there is a comma after the single expression. This is a tuple with one position. Length 1. (Rule: "affixing a comma".)
4. `()`: an empty pair of parentheses. This is the empty tuple. Length 0. (Rule: "an empty pair of parentheses".)
5. `2, 5` with no parentheses at all: there is a comma, so this is also a tuple, equal to `(2, 5)`. The documentation lists both spellings: "Separating items with commas: `a, b, c` or `(a, b, c)`" ([Built-in Types: Tuples](https://docs.python.org/3.13/library/stdtypes.html#tuples)).

Check by a different route: run it.

**In Python, line by line.**

<!-- run:033-02 -->
```python
pair = (2, 5)
grouped = (2)
single = (2,)
empty = ()
bare = 2, 5

print(type(pair).__name__, len(pair))
print(type(grouped).__name__)
print(type(single).__name__, len(single))
print(type(empty).__name__, len(empty))
print(type(bare).__name__, bare == pair)

try:
    print(len(grouped))
except TypeError as error:
    print("len((2)) fails:", type(error).__name__, "-", error)

try:
    pair[0] = 9
except TypeError as error:
    print("pair[0] = 9 fails:", type(error).__name__, "-", error)
print("pair is still", pair)
```
<!-- out:033-02 -->
```text
tuple 2
int
tuple 1
tuple 0
tuple True
len((2)) fails: TypeError - object of type 'int' has no len()
pair[0] = 9 fails: TypeError - 'tuple' object does not support item assignment
pair is still (2, 5)
```

- The first five lines build the five objects of the hand exercise. After them, `pair` refers to a tuple of length 2, `grouped` refers to the integer 2, `single` refers to a tuple of length 1, `empty` to a tuple of length 0, and `bare` to a tuple equal to `pair`.
- `type(pair).__name__` is the name of the object's type as text. The five `print` lines confirm steps 1 to 5: `tuple 2`, `int`, `tuple 1`, `tuple 0`, `tuple True`.
- `len(grouped)` fails because an integer has no length. The message says exactly that: `object of type 'int' has no len()`.
- `pair[0] = 9` fails with `'tuple' object does not support item assignment`. The line after it shows that `pair` is unchanged. Say: "a tuple's positions cannot be reassigned."

**Common mistake.** Leaving out the comma of a one-item tuple. A shape or a list of one setting written as `(5)` is the integer 5, and the code that receives it fails later, far from the cause, with a message such as `object of type 'int' has no len()` or `'int' object is not iterable`. Notice it by printing `type(x).__name__` when a length or a loop fails on something you believed was a tuple. The repair is the comma: `(5,)`.

#### Idea 3: unpacking gives each name one item, by position

**Say it aloud.** Read `x, y = point` as "x comma y is assigned point", and by meaning as "take the two items of `point` in order; make `x` refer to the first and `y` refer to the second". Do not say "x and y equal point": neither name refers to the tuple afterwards.

**How to think about it.** Unpacking is several assignments done in one statement, matched by position. The questions are: How many names are on the left? How many items does the right side supply? Are the two counts equal? What does each position mean? The counts must be equal, or Python raises `ValueError`. The meaning of each position is a contract between the code that built the tuple and the code that unpacks it. Python checks the count. It cannot check the meaning: if the tuple is `(height, width)` and you write `width, height = size`, the program runs and both names hold the wrong number.

**By hand, every step.** Trace three lines. The table shows what each name refers to after each line. A dash means the name does not exist yet.

| After line | `point` | `x` | `y` |
|---|---|---|---|
| `point = (2, 5)` | the tuple `(2, 5)` | — | — |
| `x, y = point` | the tuple `(2, 5)` | 2 | 5 |
| `x, y = y, x` | the tuple `(2, 5)` | 5 | 2 |

1. Line 1 builds a tuple with two positions and binds `point` to it. (Assignment.)
2. Line 2: the right side is the tuple. It has 2 items. The left side has 2 names. The counts match. Position 0, which is 2, goes to `x`. Position 1, which is 5, goes to `y`. (Unpacking by position.)
3. Line 3: Python evaluates the whole right side first. `y, x` has a comma, so it builds a new tuple from the current values: `(5, 2)`. Then it unpacks that tuple into the names on the left: `x` gets 5 and `y` gets 2. The two names have swapped. (Rule: the right side is evaluated before any name on the left is rebound.) The tuple `point` is not touched: no line assigned to it or to one of its positions.

**In Python, line by line.** The last line uses a **method**, an operation belonging to an object. In `values.index(20)`, the dot selects the list's `index` method and the parentheses call it with 20. It returns the position of the first matching item and leaves the list unchanged. The mutation section teaches other methods.

<!-- run:033-03 -->
```python
point = (2, 5)
x, y = point
print("after unpacking:", x, y)
x, y = y, x
print("after swapping: ", x, y)
print("point is still: ", point)

for right_side in ((1, 2, 3), (1,), 5):
    try:
        a, b = right_side
        print("unpacked", a, b)
    except (ValueError, TypeError) as error:
        print(f"a, b = {right_side!r} fails: {type(error).__name__} - {error}")

values = [10, 20, 30, 40]
print(20 in values, 1 in values, 1 in range(len(values)))
print(10.0 in values, "10" in values)
print(values.index(20))
```
<!-- out:033-03 -->
```text
after unpacking: 2 5
after swapping:  5 2
point is still:  (2, 5)
a, b = (1, 2, 3) fails: ValueError - too many values to unpack (expected 2)
a, b = (1,) fails: ValueError - not enough values to unpack (expected 2, got 1)
a, b = 5 fails: TypeError - cannot unpack non-iterable int object
True False True
True False
1
```

- Lines 1 to 6 are the trace above. The output confirms each row of the table and that `point` is unchanged.
- The loop tries three wrong right sides against two names. `(1, 2, 3)` supplies too many items: `too many values to unpack (expected 2)`. `(1,)` supplies too few: the message gives both counts, `expected 2, got 1`. The integer `5` cannot supply items at all: `cannot unpack non-iterable int object`. An **iterable** is an object that can supply items one after another (lesson 032). `except (ValueError, TypeError)` catches either kind of error. `{right_side!r}` inside the f-string prints the value the way Python would write it in code.
- The last four lines belong to Idea 4.

**Why a researcher cares.** The **shape** of an array or tensor lists the lengths of its axes in order, as in [lesson 030](../03_linear_algebra/030_tensors_shapes_and_contractions.md). An **axis** is one direction along which an index varies. In this model, the batch axis selects a sequence from the group processed together; the time axis selects a token position within that sequence; the feature axis selects one number describing that token. For example, shape `(2, 3, 4)` means two sequences, three token positions per sequence and four features per token. In this repository, [code/transformer.py](../../../code/transformer.py) line 97 reads `B, T, _ = x.shape`. PyTorch supplies the lengths in a `torch.Size`, a kind of tuple ([shape documentation](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.shape.html)). With this example, unpacking gives `B = 2`, `T = 3` and `_ = 4`. The name `_` is an ordinary name used by convention for "a value this code does not need". If `x` arrives with two axes or four, that line fails with one of the `ValueError` messages above, and the message tells you the count that was expected. A researcher who reads "not enough values to unpack (expected 3, got 2)" in a traceback knows at once that a tensor has lost an axis somewhere upstream. The order of the names is the contract: unpacking `T, B, _` would run without error and silently swap batch size and sequence length.

#### Idea 4: membership asks about values, not positions

**Say it aloud.** Read `20 in values` as "twenty in values", and by meaning as "is some item of the list equal to twenty?" The answer is a Boolean. Read `1 in values` the same way: "is some item equal to one?" Do not read it as "is there a position one?"

**How to think about it.** `in` is a question with a yes or no answer. For a list or a tuple, Python answers it by comparing the left value with each item in turn. The language reference states the rule: "For container types such as list, tuple, set, frozenset, dict, or collections.deque, the expression `x in y` is equivalent to `any(x is e or x == e for e in y)`" ([Expressions: Membership test operations](https://docs.python.org/3.13/reference/expressions.html#membership-test-operations)). The `... for e in y` inside `any(...)` is a **generator expression**: it supplies one comparison result at a time without building a list. `any` stops with `True` at the first true result; if none is true, including when there are no items, it returns `False`. A generator passed as the only argument uses the call's parentheses, so no square brackets are needed. In words: the answer is `True` when at least one item `e` is the same object as `x` or is equal to `x`. Two consequences follow. The comparison uses `==`, so `10.0 in [10, 20]` is `True` because `10.0 == 10`. And the text `"10"` is not equal to the number `10`, so `"10" in [10, 20]` is `False`.

**By hand, every step.** Decide `1 in values` for `values = [10, 20, 30, 40]`.

1. Compare 1 with the item at index 0: `1 == 10` is false.
2. Compare 1 with the item at index 1: `1 == 20` is false.
3. Compare 1 with the item at index 2: `1 == 30` is false.
4. Compare 1 with the item at index 3: `1 == 40` is false.
5. No items remain and none was equal. The answer is `False`.

Check against the tempting wrong reading: index 1 exists (it holds 20), yet the answer is `False`. To ask about positions, ask about the range of indexes: `1 in range(len(values))` is `True`. The last lines of snippet 033-03 print `True False True` for these three questions, then `True False` for the two type questions, and then `1`: the method `values.index(20)` answers a third question, "at which position is the first item equal to 20?"

**Common mistake.** Testing membership when you meant to test a position, or the reverse. `if 4 in values:` asks whether the value 4 occurs; a beginner who wants to know "is there an item at index 4?" must write `if 4 < len(values):`. Notice the mistake by reading the line aloud by meaning: "is some item equal to four?" If that is not your question, the line is wrong even though it runs.

## Slices describe a selection of positions

`values[start:stop]` selects positions beginning at start and ending before stop. The start is included and stop excluded. With a positive step, omitted start means the beginning and omitted stop means the end. `values[start:stop:step]` changes the index by step. For example, `values[::2]` selects every second element starting at zero. `values[::-1]` reverses the sequence using a negative step; the omitted bounds adapt to that direction. Step zero is invalid.

For built-in lists, slicing creates a new outer list. An out-of-range slice bound is clipped, so a slice can be empty without an error. This differs from requesting one nonexistent indexed element. Strings also support indexing and slicing; each selected character is itself a one-character string.

```python
values = [10, 20, 30, 40, 50]
print(values[1:4])
print(values[:2], values[2:])
print(values[::2])
print(values[::-1])
print(values[20:30])
print("model"[1:4])
```

Expect `[20, 30, 40]`, `[10, 20] [30, 40, 50]`, `[10, 30, 50]`, `[50, 40, 30, 20, 10]`, `[]`, and `ode`. The identity `values[:k] + values[k:] == values` holds for these lists and a split position k between zero and their length. List `+` concatenates the sequences; it does not add their numeric entries component by component. This distinction will matter when arrays are introduced later.

### Step by step: slices

This part takes the section above one idea at a time: which positions `[start:stop]` selects, what happens to a bound that is left out or is too large, how a step changes the selection, why a slice of a list is a new list, and what `+` does to two lists.

#### Idea 1: `[start:stop]` keeps the indexes from start up to, but not including, stop

**Say it aloud.** Read `values[1:4]` symbol by symbol as "values, one colon four" or "values from one to four". By meaning: "a new list of the items at indexes one, two and three". Always add the meaning, because "from one to four" sounds as if index 4 is included, and it is not. A reading that cannot be misheard is "values from index one up to but not including index four".

**How to think about it.** Ask these questions.

1. *What kind of object is the result?* A sequence of the same type as the one sliced. A slice of a list is a list. A slice of a tuple is a tuple. A slice of a string is a string. This holds even when the slice has one item or none: `values[1:2]` is the list `[20]`, not the number 20. Indexing gives an item; slicing gives a sequence.
2. *What are the inputs?* A sequence and up to three integers: start, stop and step. This idea uses start and stop.
3. *Which indexes are selected?* The documentation defines it with an inequality: "The slice of s from i to j is defined as the sequence of items with index k such that `i <= k < j`" ([Common Sequence Operations, note 4](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations)). The left sign is "less than or equal": the start is included. The right sign is "less than": the stop is excluded.
4. *How many items come back?* When `0 <= start <= stop <= len`, the count is `stop - start`. This is the reason for excluding the stop: the count is one subtraction.
5. *What is the smallest example?* `values[2:2]`: the indexes `k` with `2 <= k < 2`. No integer satisfies that. The result is the empty list `[]`.
6. *What is it not saying?* The numbers are positions, not values. `values[1:4]` on `[10, 20, 30, 40, 50]` has nothing to do with the values between 1 and 4.

A second way to think, from the Python tutorial: "One way to remember how slices work is to think of the indices as pointing between characters, with the left edge of the first character numbered 0" ([Tutorial: An Informal Introduction to Python, Text](https://docs.python.org/3.13/tutorial/introduction.html#text)). Picture a fence. The items are the panels. The slice numbers name the posts between panels. Post 0 is before the first item. Post `len` is after the last. `[1:4]` cuts at post 1 and at post 4 and keeps the panels between the cuts.

**By hand, every step.** Find `values[1:4]` for `values = [10, 20, 30, 40, 50]`.

1. Write the indexes under the items: 10 is index 0, 20 is index 1, 30 is index 2, 40 is index 3, 50 is index 4. (Positions start at 0.)
2. Name the bounds: start `i = 1`, stop `j = 4`. (Reading the slice.)
3. List every index `k` with `1 <= k < 4`: 1, 2, 3. Index 4 fails the test `4 < 4`. (Definition of the slice.)
4. Read the items at those indexes: index 1 is 20, index 2 is 30, index 3 is 40. (Indexing.)
5. Build a new list of them in that order: `[20, 30, 40]`.

Check by a different route: count. `stop - start = 4 - 1 = 3`, and the answer has 3 items. Check by the fence: cut at post 1 (between 10 and 20) and at post 4 (between 40 and 50); the panels between are 20, 30, 40. Both checks agree.

**Picture.** Return to the figure in the previous part and look at its bottom half. The grey numbers above the row are fence posts, numbered 0 to 5 for a five-item list. The two thick red posts are the start, 1, and the stop, 4. The hatched orange items between them are the slice. The item to the right of the stop post, 50, has index 4 and is not kept. The note on the right counts the items: `4 - 1 = 3`. Conclude that a slice bound names a gap between items, and that is why the stop index is not included.

**In Python, line by line.** The loop prints which indexes the slice visits. It uses the fact that, for bounds inside the list, a slice selects exactly the indexes that `range(start, stop)` supplies.

<!-- run:033-04 -->
```python
values = [10, 20, 30, 40, 50]
start = 1
stop = 4

picked = []
for k in range(start, stop):
    print(f"index {k} satisfies {start} <= {k} < {stop}; item {values[k]}")
    picked.append(values[k])

print("built by the loop:", picked)
print("built by slicing: ", values[start:stop])
print("same values:", picked == values[start:stop])
print("item count:", len(values[start:stop]), "= stop - start =", stop - start)
print("one-item slice:", values[1:2], " index:", values[1])
print("empty slice:", values[2:2])
```
<!-- out:033-04 -->
```text
index 1 satisfies 1 <= 1 < 4; item 20
index 2 satisfies 1 <= 2 < 4; item 30
index 3 satisfies 1 <= 3 < 4; item 40
built by the loop: [20, 30, 40]
built by slicing:  [20, 30, 40]
same values: True
item count: 3 = stop - start = 3
one-item slice: [20]  index: 20
empty slice: []
```

- The first three lines name the list and the two bounds.
- `picked = []` makes an empty list. The loop will fill it.
- `for k in range(start, stop):` supplies 1, 2, 3. For each, the `print` line shows the inequality being satisfied and the item, and `picked.append(values[k])` adds that item to the end of `picked`. (`append` is taught in the next section; here read it as "add this item at the end".)
- After the loop, `picked` holds `[20, 30, 40]`. The next line prints what the slice gives. The line after compares the two lists with `==`: `True`.
- `len(values[start:stop])` is 3, and `stop - start` is 3.
- `values[1:2]` prints `[20]`, a list with one item. `values[1]` prints `20`, an item. The brackets in the output are the difference.
- `values[2:2]` prints `[]`.

#### Idea 2: a missing bound means "the end on that side", and a bound that is too large is cut down

**Say it aloud.** Read `values[:2]` as "values up to index two" and by meaning "the first two items". Read `values[2:]` as "values from index two on" and by meaning "everything except the first two items". Read `values[:]` as "values, colon" or "a full slice of values": "a new list with all the items". Read `values[20:30]` as "values from twenty to thirty", which for a short list is "nothing".

**How to think about it.** For a slice with step 1, normalize the bounds before comparing them. The [Common Sequence Operations notes 3 and 4](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations), opened 2026-12-08, give five rules in note 4, with negative bounds handled in note 3. Apply them in this order:

1. Use 0 for an omitted start and the length for an omitted stop.
2. For each supplied negative bound, add the length. For example, a stop of -1 in a five-item list becomes `5 + (-1) = 4`.
3. Clip each resulting bound to the interval from 0 to the length: use 0 below that interval and the length above it.
4. Only now compare start and stop. A start at least as large as the stop gives an empty slice.

Thus `values[1:-1]` means `values[1:4]` for the five-item list: indexes 1, 2 and 3, giving `[20, 30, 40]`. Comparing 1 with the raw -1 would give the wrong answer. **Clipped** means moved to the nearest allowed bound. A slice with integer bounds does not fail merely because a bound lies outside the list; an individual index does. The question to ask is: "would I prefer an error here?" A silent empty list can hide a bug that an index would have exposed.

**By hand, every step.** Find `values[20:30]` for the five-item list.

1. `i = 20`, `j = 30`, and `len(values) = 5`. (Reading the slice.)
2. `i` is greater than the length, so use `i = 5`. (Rule: "If i or j is greater than len(s), use len(s).")
3. `j` is greater than the length, so use `j = 5`. (Same rule.)
4. Now `i >= j` because `5 >= 5`. The slice is empty: `[]`. (Rule: "If i is greater than or equal to j, the slice is empty.")

Now prove the splitting identity `values[:k] + values[k:] == values` for one split position, `k = 2`.

1. `values[:2]`: the start is omitted, so use 0. The indexes with `0 <= index < 2` are 0 and 1. The result is `[10, 20]`. (Rule for an omitted start.)
2. `values[2:]`: the stop is omitted, so use the length, 5. The indexes with `2 <= index < 5` are 2, 3 and 4. The result is `[30, 40, 50]`. (Rule for an omitted stop.)
3. Join them with `+`, which puts the second list after the first: `[10, 20] + [30, 40, 50]` is `[10, 20, 30, 40, 50]`. (Concatenation, Idea 5.)
4. That is the original list. Why it must be: the test `index < 2` and the test `2 <= index` are opposites. Every original position passes exactly one of them, so each occurrence lands in exactly one piece, and the order inside each piece is kept. Equal items at different positions can still occur in both pieces.

The tutorial states the same point for strings: "Note how the start is always included, and the end always excluded. This makes sure that `s[:i] + s[i:]` is always equal to `s`" ([Tutorial: Text](https://docs.python.org/3.13/tutorial/introduction.html#text)).

**In Python, line by line.**

<!-- run:033-05 -->
```python
values = [10, 20, 30, 40, 50]
n = len(values)

print(values[:2], values[2:])
print(values[20:30], values[3:20], values[-20:2])
print("negative stop:", values[1:-1], values[1:4])

for k in range(n + 1):
    left = values[:k]
    right = values[k:]
    print(f"k = {k}: {left} + {right} gives the original: {left + right == values}")

try:
    print(values[20])
except IndexError as error:
    print("values[20] fails:", type(error).__name__, "-", error)
```
<!-- out:033-05 -->
```text
[10, 20] [30, 40, 50]
[] [40, 50] [10, 20]
negative stop: [20, 30, 40] [20, 30, 40]
k = 0: [] + [10, 20, 30, 40, 50] gives the original: True
k = 1: [10] + [20, 30, 40, 50] gives the original: True
k = 2: [10, 20] + [30, 40, 50] gives the original: True
k = 3: [10, 20, 30] + [40, 50] gives the original: True
k = 4: [10, 20, 30, 40] + [50] gives the original: True
k = 5: [10, 20, 30, 40, 50] + [] gives the original: True
values[20] fails: IndexError - list index out of range
```

- `values[:2]` and `values[2:]` print the two pieces from the hand calculation.
- `values[20:30]` is empty. `values[3:20]` has its stop cut down to 5, so it is `values[3:5]`, the last two items. `values[-20:2]` has its start raised to 0 (rule: "less than -len(s), use 0"), so it is `values[0:2]`.
- The loop tries every split position from 0 to 5, six positions for five items, because a five-panel fence has six posts. At `k = 0` the left piece is empty. At `k = 5` the right piece is empty. Every line ends in `True`. Six cases are evidence for this list; the argument in step 4 above is the reason it holds for every list and every `k` from 0 to the length.
- The last four lines put the contrast in one place: the index 20 raises `IndexError`, while the slice `[20:30]` returned `[]`.

**Common mistake.** Treating an empty slice as proof that the data was fine. Suppose a list of 5 measurements should have had 100, and the code takes `values[50:60]` as "the middle block". The result is `[]`, no error is raised, and a later mean over that block divides by zero or, worse, a later loop over it runs zero times and reports nothing. Notice it by checking the length of a slice whenever the bounds come from a calculation: `len(block) == stop - start`. The repair is an explicit check before slicing, for example `if stop > len(values):` followed by a decision: report the problem, or stop the program.

#### Idea 3: the step

**Say it aloud.** Read `values[::2]` as "values, colon colon two" or "values, every second item", and by meaning "a new list of the items at indexes zero, two, four and so on". Read `values[::-1]` as "values, colon colon minus one", and by meaning "a new list with the items in reverse order". Read `values[4:1:-1]` as "values from index four down to but not including index one".

**How to think about it.** With a step, the selected indexes are an arithmetic sequence (lesson 015: start, then add the same amount each time). The documentation: "The slice of s from i to j with step k is defined as the sequence of items with index `x = i + n*k` such that `0 <= n < (j-i)/k`. In other words, the indices are `i`, `i+k`, `i+2*k`, `i+3*k` and so on, stopping when j is reached (but never including j)" ([Common Sequence Operations, note 5](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations)). The questions: Where do I begin? Which way do I move, and how far each time? Where do I stop before? With a negative step you move left, so "the beginning" is on the right. The same note says: "If i or j are omitted or None, they become 'end' values (which end depends on the sign of k). Note, k cannot be zero." For a negative step, an omitted start means the last index, and an omitted stop means "go past index 0". An explicit stop of `-1` does something different: it is translated to the last index. With five items, `values[4:-1:-1]` becomes a slice from index 4 toward, but excluding, index 4, so it is empty. In `range(4, -1, -1)`, the stop is the number -1 itself; `range` has no sequence length with which to translate it. Leave the slice stop blank in `values[4::-1]` to include index 0.

**By hand, every step.** Find `values[::2]` and `values[::-1]` for `values = [10, 20, 30, 40, 50]`.

1. `values[::2]`: the step is positive, so the omitted start is 0 and the omitted stop is the length, 5. (Rule for omitted bounds.)
2. Begin at index 0. Add the step: 0, 2, 4. The next would be 6, which is not less than 5, so stop. (Arithmetic sequence with difference 2.)
3. Read the items at 0, 2 and 4: `[10, 30, 50]`.
4. `values[::-1]`: the step is negative, so the omitted start is the last index, 4, and the omitted stop is "past the left end". (Rule: "which end depends on the sign of k".)
5. Begin at index 4. Add the step, -1: 4, 3, 2, 1, 0. The next would be -1 as a position past the left end, so stop. (Arithmetic sequence with difference -1.)
6. Read the items at 4, 3, 2, 1, 0: `[50, 40, 30, 20, 10]`.

Check by a different route: `values[::2]` must have the items at the even indexes, and there are three even numbers among 0 to 4. `values[::-1]` must have the same length as `values`, 5, and its first item must be the last item of `values`. Both hold.

**In Python, line by line.**

<!-- run:033-06 -->
```python
values = [10, 20, 30, 40, 50]

for k in range(0, 5, 2):
    print("step 2 visits index", k, "item", values[k])
print(values[::2])

for k in range(4, -1, -1):
    print("step -1 visits index", k, "item", values[k])
print(values[::-1])
print("explicit -1 stop:", values[4:-1:-1], "omitted stop:", values[4::-1])

print(values[4:1:-1], values[1:4:-1])
print("values is unchanged:", values)

try:
    print(values[::0])
except ValueError as error:
    print("values[::0] fails:", type(error).__name__, "-", error)

word = "model"
print(word[1:4], word[::-1], word[0], type(word[0]).__name__, len(word[0]))
```
<!-- out:033-06 -->
```text
step 2 visits index 0 item 10
step 2 visits index 2 item 30
step 2 visits index 4 item 50
[10, 30, 50]
step -1 visits index 4 item 50
step -1 visits index 3 item 40
step -1 visits index 2 item 30
step -1 visits index 1 item 20
step -1 visits index 0 item 10
[50, 40, 30, 20, 10]
explicit -1 stop: [] omitted stop: [50, 40, 30, 20, 10]
[50, 40, 30] []
values is unchanged: [10, 20, 30, 40, 50]
values[::0] fails: ValueError - slice step cannot be zero
ode ledom m str 1
```

- The first loop uses `range(0, 5, 2)`, which supplies 0, 2, 4: the indexes of step 2. The line after the loop prints the slice, `[10, 30, 50]`.
- The second loop uses `range(4, -1, -1)`: begin at 4, move by -1, stop before -1. It supplies 4, 3, 2, 1, 0. The slice `values[::-1]` prints the reversed list.
- `values[4:1:-1]` begins at index 4 and moves left, stopping before index 1: indexes 4, 3, 2, so `[50, 40, 30]`. `values[1:4:-1]` begins at 1 and must move left to reach 4, which is impossible, so it is empty. A negative step with a start to the left of the stop is a common source of an unexpected `[]`.
- `values` prints unchanged. No slice in this snippet altered the list; each built a new one. Idea 4 looks at that.
- A step of 0 raises `ValueError: slice step cannot be zero`: with step 0 the index would never move.
- A string is also a sequence, so it has indexes and slices. `"model"[1:4]` is `ode`. `word[0]` is `m`, and its type is `str` with length 1: Python has no separate type for one character.

#### Idea 4: slicing a list builds a new list

**Say it aloud.** Read `part = values[1:3]` as "part is assigned values from one to three", and by meaning "build a new list from the items at indexes one and two, and make `part` refer to the new list". Read `part is values` as "part is values": "do the two names refer to the same object?"

**How to think about it.** The question that matters for the rest of this lesson is "after this line, how many list objects exist?" For a slice of a list the answer is "one more than before". The tutorial says: "All slice operations return a new list containing the requested elements. This means that the following slice returns a shallow copy of the list" ([Tutorial: Lists](https://docs.python.org/3.13/tutorial/introduction.html#lists)). A **shallow copy** is a new outer list whose positions refer to the same items as the original; the next section defines it in full. So a change made through `part` to its own positions does not appear in `values`. The full slice `values[:]` is a new list with all the items: equal to `values` under `==`, and a different object under `is`. This new-object guarantee is for lists. A full slice of a tuple or string has the same type and equal value, but Python may reuse the immutable object. The [data model](https://docs.python.org/3.13/reference/datamodel.html#objects-values-and-types), opened 2026-12-08, allows a "reference to any existing object with the same type and value" for immutable results. The checks below show this reuse in this CPython run; do not make code depend on it. A NumPy array slice instead makes a view of the same numbers. The next section shows that difference with a picture, because it causes real bugs.

**By hand, every step.** Trace four lines. `L1`, `L2` and `L3` are labels for list objects.

| After line | `values` refers to | `part` refers to | `whole` refers to | Contents of L1 | Contents of L2 | Contents of L3 |
|---|---|---|---|---|---|---|
| `values = [10, 20, 30, 40]` | L1 | — | — | `[10, 20, 30, 40]` | — | — |
| `part = values[1:3]` | L1 | L2 | — | `[10, 20, 30, 40]` | `[20, 30]` | — |
| `part[0] = 99` | L1 | L2 | — | `[10, 20, 30, 40]` | `[99, 30]` | — |
| `whole = values[:]` | L1 | L2 | L3 | `[10, 20, 30, 40]` | `[99, 30]` | `[10, 20, 30, 40]` |

1. Line 1 builds list L1 and binds `values` to it. (Assignment.)
2. Line 2 evaluates the slice: indexes 1 and 2 hold 20 and 30. Python builds a new list L2 with those two items and binds `part` to L2. (Rule: a slice returns a new list.)
3. Line 3 replaces position 0 of the list that `part` refers to. That list is L2. L1 is not involved. (Item assignment changes one object.)
4. Line 4 builds a third list, L3, with all four items of L1, and binds `whole` to it. L3 is equal to L1 and is not L1.

**In Python, line by line.**

<!-- run:033-07 -->
```python
values = [10, 20, 30, 40]
part = values[1:3]
print("part:", part, " part is values:", part is values)

part[0] = 99
print("after part[0] = 99: part =", part, " values =", values)

whole = values[:]
print("whole == values:", whole == values, " whole is values:", whole is values)

whole[0] = -1
print("after whole[0] = -1: whole =", whole, " values =", values)

for immutable in ((10, 20), "model"):
    print(type(immutable).__name__, "full slice equal:", immutable[:] == immutable,
          "full slice identical:", immutable[:] is immutable)
```
<!-- out:033-07 -->
```text
part: [20, 30]  part is values: False
after part[0] = 99: part = [99, 30]  values = [10, 20, 30, 40]
whole == values: True  whole is values: False
after whole[0] = -1: whole = [-1, 20, 30, 40]  values = [10, 20, 30, 40]
tuple full slice equal: True full slice identical: True
str full slice equal: True full slice identical: True
```

- `part = values[1:3]` builds the new list. `part is values` prints `False`: two objects.
- `part[0] = 99` changes `part`. The next line prints both lists: `part` shows 99, `values` still shows 20 at index 1.
- `whole = values[:]` copies every position into a new list. `whole == values` is `True` (same values in the same order) and `whole is values` is `False` (two objects). Equal and identical are different questions.
- `whole[0] = -1` changes the copy only. The final checks show that a full tuple or string slice is equal and identical in this run; unlike list slicing, its identity is not a new-object guarantee.

#### Idea 5: `+` joins lists end to end

**Say it aloud.** Read `[1, 2] + [3, 4]` as "the list one, two plus the list three, four", and by meaning "a new list with the items of the first followed by the items of the second". The word for this is **concatenation**. Do not say "add the lists" to someone who thinks of vectors: they will hear `[4, 6]`.

**How to think about it.** The symbol `+` means different operations for different types. For two numbers it is arithmetic addition. For two lists the documentation's table says "`s + t`: the concatenation of s and t" ([Common Sequence Operations](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations)). The result has `len(s) + len(t)` items. The questions to ask at every `+`: What are the types on each side? Is the result's length the sum of the lengths (concatenation) or the same as each input's length (addition of matching entries)? For the arrays of the NumPy library, used throughout machine learning, `+` adds matching entries: "Arithmetic operators on arrays apply elementwise. A new array is created and filled with the result" ([NumPy quickstart: Basic operations](https://numpy.org/doc/stable/user/quickstart.html#basic-operations)). **Elementwise** means "entry by entry: first with first, second with second".

**By hand, every step.** Compare the two meanings on the same four numbers.

1. Lists: `[1, 2] + [3, 4]`. Write the items of the first list, then the items of the second: `[1, 2, 3, 4]`. Length `2 + 2 = 4`. (Concatenation.)
2. Arrays: entries `1, 2` plus entries `3, 4`. Add the first entries: `1 + 3 = 4`. Add the second entries: `2 + 4 = 6`. Result: entries `4, 6`. Length 2. (Elementwise addition, the vector addition of lesson 021.)

**In Python, line by line.** This is the first snippet that uses NumPy. `import numpy as np` loads the NumPy library and gives it the short name `np`; lesson 035 teaches `import`. `np.array([1, 2])` builds a NumPy array from a list. An **array** is a block of numbers of one type with a shape; lessons 061 to 064 teach arrays fully. Everything before the `import` line is plain Python.

<!-- run:033-08 -->
```python
a = [1, 2]
b = [3, 4]
joined = a + b
print("list + list:", joined, " length", len(joined))
print("a and b are unchanged:", a, b)

try:
    print(a + (3, 4))
except TypeError as error:
    print("list + tuple fails:", type(error).__name__, "-", error)

import numpy as np

x = np.array([1, 2])
y = np.array([3, 4])
total = x + y
print("array + array:", total, " length", len(total))
```
<!-- out:033-08 -->
```text
list + list: [1, 2, 3, 4]  length 4
a and b are unchanged: [1, 2] [3, 4]
list + tuple fails: TypeError - can only concatenate list (not "tuple") to list
array + array: [4 6]  length 2
```

- `joined = a + b` builds a new list of length 4. The next line shows that `a` and `b` still hold their two items each: concatenation with `+` does not change its inputs.
- `a + (3, 4)` fails: `can only concatenate list (not "tuple") to list`. Python does not guess a conversion between a list and a tuple.
- `x + y` on arrays prints `[4 6]`, length 2. NumPy prints an array without commas, which is one way to tell an array from a list in output.

**Common mistake.** Expecting list `+` to add numbers. A beginner computing "prediction plus correction" on two lists of three numbers gets a list of six numbers and no error. The wrong answer shows up later as a length mismatch, or does not show up at all. Notice it by checking the length of the result: concatenation gives the sum of the lengths. The repair is to convert to arrays with `np.array(...)` when you mean arithmetic, or to write the loop over matching entries yourself.

**Why a researcher cares.** Slices are how every dataset is cut. A training split and a test split are `data[:k]` and `data[k:]`; the splitting identity above guarantees that each original position appears in exactly one piece. Repeated examples can still occur in both pieces, so this identity alone does not rule out overlap in their contents. A language-model input and its target are `tokens[:-1]` and `tokens[1:]`: the same sequence with the last item dropped and with the first item dropped, so that position `t` of the input lines up with the token that follows it. In this repository, [code/17_efficient_attention.py](../../../code/17_efficient_attention.py) line 592 builds exactly that pair from a batch of sequences: `x, y = full[:, :-1], full[:, 1:]`. The first `:` keeps every row, the second slice acts along each row, and the line also unpacks a two-item tuple into `x` and `y`. An incorrect bound can pair a token with itself, pair it with the wrong target, or give inputs and targets different lengths. Check both the lengths and that each target is the token immediately following its input; the kind of error determines what training does. The concatenation-against-addition difference matters every time code moves between lists and arrays: `[0.1, 0.2] * 2` is a list of four numbers, and `np.array([0.1, 0.2]) * 2` is the array with entries 0.2 and 0.4.

## Mutation changes an existing collection

A **mutable** object can change after creation. Lists are mutable: `values[0] = 7` replaces an element reference, while `values.append(8)` appends a new element. The dot selects a **method**, an operation belonging to the object; parentheses call it. `append` changes the list and returns None. Therefore `values = values.append(8)` accidentally rebinds values to None after performing the append.

An **immutable** object cannot have its own value changed in place. Integers, strings, and tuples are immutable. A tuple can nevertheless refer to a mutable list. Its fixed outer references do not make all reachable contents immutable. Avoid using “immutable” as shorthand for “nothing anywhere underneath can change.”

Assignment does not copy a list. It gives another name access to the same object, an **alias**. A **shallow copy** creates a new outer container while retaining references to its elements. This is enough to isolate outer changes, but nested mutable objects remain shared.

```python
original = [[1], [2]]
alias = original
shallow = original.copy()
shallow[0].append(9)
shallow.append([3])
print(original)
print(shallow)
print(alias is original)
print(shallow is original, shallow[0] is original[0])
result = original.append([4])
print(result)
print(original)
```

Expect `[[1, 9], [2]]`, `[[1, 9], [2], [3]]`, `True`, `False True`, `None`, and `[[1, 9], [2], [4]]`. Draw three outer names but only two outer list objects. The inner list containing one is shared and receives nine. Appending a new row to shallow does not change original's outer membership. Later appending to original does affect alias because those names identify the same object.

`copy.deepcopy` from the standard-library copy module recursively copies supported compound structures while keeping track of already copied objects. For this simple tree of numerical lists it produces independent nested lists. It is not a universal instruction to duplicate every possible resource; open files, external services, and custom objects require their own semantics. See the [official copying documentation](https://docs.python.org/3.14/library/copy.html) for that boundary.

```python
import copy

original = [[1], [2]]
independent = copy.deepcopy(original)
independent[0].append(9)
print(original)
print(independent)
bad_grid = [[0] * 2] * 2
bad_grid[0][0] = 7
print(bad_grid)
good_grid = [[0] * 2 for unused in range(2)]
good_grid[0][0] = 7
print(good_grid)
```

Expect `[[1], [2]]`, `[[1, 9], [2]]`, `[[7, 0], [7, 0]]`, and `[[7, 0], [0, 0]]`. Sequence multiplication repeats references. The bad grid repeats one row object twice. A **list comprehension** constructs a list from an expression evaluated for each supplied item: `[expression for name in iterable]`. The good grid evaluates `[0] * 2` anew on each iteration, creating separate row lists. The ordinary name unused signals that the supplied integer is not needed in the expression.

### Step by step: mutation, aliases and copies

This is the central part of the lesson. It takes the section above one idea at a time: changing an object against moving a name; the `None` that `append` returns; what "immutable" does and does not promise; two names for one list; the shallow copy; the deep copy; the grid built with `*`; the operator `+=`; and the same ideas in NumPy arrays and PyTorch tensors, where they cause the most expensive mistakes. Each classic bug is run so that it fails for real, and then repaired.

One question organises everything below. Ask it after every line of code that involves a list: **"Did this line change an object, or did it change which object a name refers to?"** The first is called **mutation**. The second is called **rebinding**. They look alike on the page, and they have opposite consequences for every other name that refers to the same object.

#### Idea 1: mutation changes the object; rebinding moves the name

**Say it aloud.** Read `values[0] = 7` as "values at index zero is assigned seven", and by meaning as "inside the list that `values` refers to, make position zero refer to seven". Read `values.append(8)` as "values dot append of eight", and by meaning as "call the list's own `append` operation with the argument eight, which adds eight at the end of that same list". Read `values = [7, 8]` as "values is assigned the list seven, eight", and by meaning as "build a new list and make the name `values` refer to it". Do not say "values becomes seven, eight" for both a mutation and a rebinding: that sentence hides the one thing that matters.

**How to think about it.** Ask these questions for each line.

1. *What is on the left of the `=` sign?* If it is a bare name, such as `values`, the line rebinds that name. If it is a name followed by brackets, such as `values[0]`, the line changes the object the name refers to and leaves the name where it is. The language reference lists both jobs in its first sentence about assignment: "Assignment statements are used to (re)bind names to values and to modify attributes or items of mutable objects" ([Simple statements: Assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements)).
2. *Is there a dot followed by a call?* `values.append(8)` has no `=` at all. The dot selects a **method**: an operation that belongs to the object. The parentheses call it. Some methods change their object (`append`, `sort`, `reverse`, `clear`, `extend`, `insert`, `pop`, `remove`). Some leave their object alone and return a result: `copy` returns a new list; `index` returns a position; `count` returns the number of matches. Check both the documented effect and return value. Keeping the same identity does not by itself prove that the contents changed.
3. *What kind of object is being changed, and may it be changed?* "Objects whose value can change are said to be mutable; objects whose value is unchangeable once they are created are called immutable" ([Data model: Objects, values and types](https://docs.python.org/3.13/reference/datamodel.html#objects-values-and-types)). A list is mutable.
4. *What is fixed and what varies?* Under mutation the identity of the object is fixed and its contents vary. Under rebinding the old object is fixed (nothing happens to it) and the arrow from the name varies.
5. *Who else can see the change?* Every name that refers to the mutated object. No other name sees a rebinding.
6. *What is the smallest example?* `a = [1]` then `a.append(2)`: one object, changed. `a = [1]` then `a = [1, 2]`: two objects, and the first is left unchanged.

**By hand, every step.** Trace five lines. The name `watch` is a second name for the first list; it lets us see what happened to that list after `values` moves away. (Idea 4 studies second names. Here it is a measuring tool.)

| After line | `values` refers to | `watch` refers to | Contents of L1 | Contents of L2 | Kind of step |
|---|---|---|---|---|---|
| `values = [10, 20, 30]` | L1 | — | `[10, 20, 30]` | — | build L1, bind a name |
| `watch = values` | L1 | L1 | `[10, 20, 30]` | — | bind a second name; no new list |
| `values[0] = 7` | L1 | L1 | `[7, 20, 30]` | — | mutation of L1 |
| `values.append(8)` | L1 | L1 | `[7, 20, 30, 8]` | — | mutation of L1 |
| `values = [1, 2]` | L2 | L1 | `[7, 20, 30, 8]` | `[1, 2]` | build L2, rebind `values` |

1. Line 1: the brackets build a list object, L1. The `=` binds the name `values` to L1. (Assignment to a bare name.)
2. Line 2: the right side is the name `values`, which evaluates to L1. The `=` binds `watch` to L1. No list is built, because the right side has no brackets, no slice and no call that builds one. (Assignment never copies; Idea 4 quotes the rule.)
3. Line 3: the left side is `values[0]`, a name with brackets. Python finds the object `values` refers to, L1, and makes its position 0 refer to 7. L1 is now `[7, 20, 30]`. Neither name moved. (Item assignment is mutation.)
4. Line 4: a method call. `append` adds 8 at the end of L1. L1 is now `[7, 20, 30, 8]`. Neither name moved. (The documentation of `append`: "Append value to the end of the sequence", [Mutable Sequence Types](https://docs.python.org/3.13/library/stdtypes.html#mutable-sequence-types).)
5. Line 5: the left side is the bare name `values`. The brackets on the right build a new list, L2. The `=` moves the name `values` to L2. L1 is untouched and `watch` still refers to it. (Assignment to a bare name is rebinding.)

Check by a different route: predict the three `is` results. After line 4, `watch is values` must be `True` (lines 3 and 4 moved no name). After line 5 it must be `False`, and `watch` must still print `[7, 20, 30, 8]`.

**In Python, line by line.**

<!-- run:033-09 -->
```python
values = [10, 20, 30]
watch = values
print("start:            ", values, " watch is values:", watch is values)

values[0] = 7
print("after values[0]=7:", values, " watch is values:", watch is values)

values.append(8)
print("after append(8):  ", values, " watch is values:", watch is values)

values = [1, 2]
print("after values=[1,2]:", values, " watch is values:", watch is values)
print("the first list is still there:", watch)
```
<!-- out:033-09 -->
```text
start:             [10, 20, 30]  watch is values: True
after values[0]=7: [7, 20, 30]  watch is values: True
after append(8):   [7, 20, 30, 8]  watch is values: True
after values=[1,2]: [1, 2]  watch is values: False
the first list is still there: [7, 20, 30, 8]
```

- `values = [10, 20, 30]` builds the first list. `watch = values` gives that list a second name. The first `print` shows the list and `True`.
- `values[0] = 7` mutates. The list now starts with 7, and `watch is values` is still `True`: the same object, with changed contents.
- `values.append(8)` mutates again. Still `True`.
- `values = [1, 2]` rebinds. Now `watch is values` is `False`. The last line prints the first list through `watch`: `[7, 20, 30, 8]`. The rebinding did nothing to it.

**Picture.** Look at the left panel first. The two rounded tags are the names `a` and `b`. Both arrows end on one row of cells: one list object. The cell marked "appended" was added by `b.append(3)`, and because there is only one object, `print(a)` shows it. Now look at the right panel. The first two lines are the same, but the third line is `b = b + [3]`. The `+` builds a new list (the dotted cells), and the assignment moves `b`'s arrow to it. The dotted grey arrow shows where `b` used to point. The list that `a` refers to still has two cells. Conclude: a mutating method such as `append` changes what is at the end of the arrow; an assignment to a bare name moves the arrow.

![Two panels of names and list objects: on the left the names a and b both point to one list that gained a third item; on the right a points to the unchanged two-item list and b points to a new three-item list](../../figures/033_rebind_vs_mutate.png)

#### Idea 2: `append` changes the list and returns `None`

**Say it aloud.** Read `result = values.append(8)` as "result is assigned the value returned by values dot append of eight". By meaning: "append eight to the list, then make `result` refer to whatever `append` gave back, which is `None`". The wrong reading is "result is the list with eight appended".

**How to think about it.** A call does two separate things. It can have an **effect** (here: the list grows). And it produces a **return value**, the object that the call expression evaluates to. The questions: What is the effect? What is the return value? Which one am I using on this line? For `append` the effect is the whole point and the return value is `None`. The Python tutorial states this as a rule of the language's design: "You might have noticed that methods like `insert`, `remove` or `sort` that only modify the list have no return value printed – they return the default `None`. This is a design principle for all mutable data structures in Python" ([Tutorial: More on Lists](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists)). For built-in containers, methods whose only job is modification, such as `append` and `sort`, return `None`. This is not a rule for every method that mutates: `pop` removes and returns an item. PyTorch's in-place tensor methods, shown in Idea 9, return the modified tensor. Always ask both questions: what changed, and what came back? `None` is the single object Python uses for "no value" (lesson 031).

**By hand, every step.** Trace the buggy pair of lines.

| After line | `values` refers to | Contents of L1 |
|---|---|---|
| `values = [1, 2]` | L1 | `[1, 2]` |
| `values = values.append(3)` | `None` | `[1, 2, 3]` |

1. Line 1 builds L1 and binds `values` to it.
2. Line 2, right side first: `values.append(3)` runs. Effect: L1 becomes `[1, 2, 3]`. Return value: `None`. (Rule: this built-in list method only modifies the list and returns `None`.)
3. Line 2, then the assignment: the bare name `values` is rebound to the return value. `values` now refers to `None`. (Rebinding.)
4. No name refers to L1 any more. The list with the correct contents exists and is unreachable.
5. Any later line that treats `values` as a list fails. `values.append(4)` asks the object `None` for a method called `append`. `None` has none. The error is `AttributeError`, which the documentation defines as "Raised when an attribute reference (see Attribute references) or assignment fails" ([Built-in Exceptions: AttributeError](https://docs.python.org/3.13/library/exceptions.html#AttributeError)). An **attribute** is anything reached with a dot, such as a method.

**In Python, line by line.** The first half fails for real. The second half is the repair.

In the sorting example, Python evaluates the arguments of `print` from left to right before calling it. So `numbers.sort()` first changes the list and supplies `None` as an argument; the later `numbers` argument refers to the sorted list. The [evaluation-order rule](https://docs.python.org/3.13/reference/expressions.html#evaluation-order), opened 2026-12-08, states: "Python evaluates expressions from left to right."

<!-- run:033-10 -->
```python
values = [1, 2]
values = values.append(3)
print("values is now:", values)
try:
    values.append(4)
except AttributeError as error:
    print("the next append fails:", type(error).__name__, "-", error)

values = [1, 2]
returned = values.append(3)
print("repaired: values =", values, " and append returned", returned)
values.append(4)
print("a second append works:", values)

numbers = [3, 1, 2]
print("sorted(numbers) returns a new list:", sorted(numbers), " numbers is still", numbers)
print("numbers.sort() returns:", numbers.sort(), " numbers is now", numbers)

values = [1, 2]
removed = values.pop()
print("pop returned:", removed, "list is now:", values)
```
<!-- out:033-10 -->
```text
values is now: None
the next append fails: AttributeError - 'NoneType' object has no attribute 'append'
repaired: values = [1, 2, 3]  and append returned None
a second append works: [1, 2, 3, 4]
sorted(numbers) returns a new list: [1, 2, 3]  numbers is still [3, 1, 2]
numbers.sort() returns: None  numbers is now [1, 2, 3]
pop returned: 2 list is now: [1]
```

- Lines 1 to 3: after the buggy line, `values` prints `None`.
- The `try` block attempts the next append. It fails with `'NoneType' object has no attribute 'append'`. `NoneType` is the type of `None`. Learn to translate this message on sight: "some name I believed was a list is `None`; look for a line that assigned the result of a method such as `append` that returns `None`".
- The repair is to call `append` as a statement on its own line, with no assignment. `returned` is kept here only to show the `None`. After the repair `values` is `[1, 2, 3]`, and a second append works.
- The `pop` example removes 2, leaves `[1]`, and returns 2. Mutation and a useful return value can occur together.
- The sorting example shows the same design. The built-in function `sorted` returns "a new sorted list from the items in iterable" ([Built-in Functions: sorted](https://docs.python.org/3.13/library/functions.html#sorted)) and leaves its input alone. The method `sort` "sorts the list in place" ([Built-in Types: Lists](https://docs.python.org/3.13/library/stdtypes.html#list.sort)) and returns `None`. **In place** means "by changing the existing object, without building a new one".

**Common mistake.** `values = values.append(3)`, or its relatives `values = values.sort()` and `print(values.reverse())`. The symptom is the word `None` in output or the message `'NoneType' object has no attribute ...` a few lines later. Notice it by asking of any line `x = something.method(...)`: "what exact value does this method return, and what does it change?" The repair is to choose one style per line: a statement `values.append(3)` for a mutation, or an assignment `values = values + [3]` for a new list.

#### Idea 3: immutable means the object's own value cannot change

**Say it aloud.** Read `count = count + 1` as "count is assigned count plus one", and by meaning as "compute a new integer, one more than the integer `count` refers to, then rebind `count` to the new integer". Do not say "add one to the number in count": no number is altered. Read `packet[0].append(2)` as "packet at index zero, dot append of two", and by meaning as "find the object at position zero of the tuple, which is a list, and append two to that list".

**How to think about it.** An integer, a string and a tuple are immutable. No operation exists that changes them. An operation that produces a different value cannot alter the original object; use its result instead. If the result has the same type and value, Python may reuse an existing immutable object. For a tuple, this promise concerns its own references; objects reached through them may still change. The FAQ puts the two cases side by side: "If we have a mutable object (such as `list`, `dict`, `set`), we can use some specific operations to mutate it and all the variables that refer to it will see the change. If we have an immutable object (such as `str`, `int`, `tuple`), all the variables that refer to it will always see the same value, but operations that transform that value into a new value always return a new object" ([Programming FAQ: Why did changing list 'y' also change list 'x'?](https://docs.python.org/3.13/faq/programming.html#why-did-changing-list-y-also-change-list-x)).

The questions to ask: Which object would this operation change? Is that object mutable? If the object is a container, is the thing changing the container's own list of positions, or an object that one position refers to? The last question is the subtle one. The language reference answers it in a parenthesis that deserves a slow reading: "(The value of an immutable container object that contains a reference to a mutable object can change when the latter's value is changed; however the container is still considered immutable, because the collection of objects it contains cannot be changed. So, immutability is not strictly the same as having an unchangeable value, it is more subtle.)" ([Data model: Objects, values and types](https://docs.python.org/3.13/reference/datamodel.html#objects-values-and-types)). In plain words: a tuple fixes *which objects* sit in its positions. It does not freeze those objects.

**By hand, every step.** Trace four lines about `packet = ([1], "tag")`. `T1` labels the tuple; `L1` labels the list inside it.

| After line | `packet` refers to | `inner` refers to | Position 0 of T1 refers to | Contents of L1 |
|---|---|---|---|---|
| `packet = ([1], "tag")` | T1 | — | L1 | `[1]` |
| `inner = packet[0]` | T1 | L1 | L1 | `[1]` |
| `packet[0].append(2)` | T1 | L1 | L1 | `[1, 2]` |
| `packet[0] = [9]` (fails) | T1 | L1 | L1 | `[1, 2]` |

1. Line 1 builds the list L1, then the tuple T1 whose position 0 refers to L1 and whose position 1 refers to the string `"tag"`. `packet` is bound to T1.
2. Line 2 reads position 0 of T1, which is L1, and binds `inner` to it. No copy. (Indexing returns the object itself.)
3. Line 3 reads position 0 of T1, which is L1, and calls `append(2)` on L1. L1 is mutable, so it changes to `[1, 2]`. T1 was only read: its position 0 still refers to L1. (Mutation of the list. The tuple is not altered.)
4. Line 4 tries to make position 0 of T1 refer to a different object. That would change the tuple's own collection of objects, which is forbidden. `TypeError`. Nothing changes. (Tuples are immutable.)

Check by a different route: `inner is packet[0]` must be `True` before and after line 3, because line 3 never changed which object position 0 refers to.

**In Python, line by line.**

<!-- run:033-11 -->
```python
count = 5
other = count
count = count + 1
print("count:", count, " other:", other)

word = "model"
shout = word.upper()
print("word:", word, " shout:", shout, " same object:", shout is word)

packet = ([1], "tag")
inner = packet[0]
alias = packet
packet[0].append(2)
print("alias sees the inner change:", alias, "same tuple:", alias is packet)
print("packet:", packet, " inner is packet[0]:", inner is packet[0])

try:
    packet[0] = [9]
except TypeError as error:
    print("packet[0] = [9] fails:", type(error).__name__, "-", error)
print("packet is still:", packet)
```
<!-- out:033-11 -->
```text
count: 6  other: 5
word: model  shout: MODEL  same object: False
alias sees the inner change: ([1, 2], 'tag') same tuple: True
packet: ([1, 2], 'tag')  inner is packet[0]: True
packet[0] = [9] fails: TypeError - 'tuple' object does not support item assignment
packet is still: ([1, 2], 'tag')
```

- `count = 5` and `other = count`: two names for the integer 5. `count = count + 1` builds the integer 6 and rebinds `count`. `other` still refers to 5. With an immutable object that contains no mutable objects, such as this integer, a string or a tuple of numbers, a second name cannot observe a mutation through shared contents. A tuple containing a list needs care: an alias of `packet` below sees the inner list change.
- `word.upper()` is a string method. Strings are immutable, so the method cannot change `word`; it returns a new string. `word` still prints `model`, `shout` prints `MODEL`, and they are different objects.
- `packet[0].append(2)` changes the list inside the tuple. The tuple prints `([1, 2], 'tag')`: its printed value changed, although the tuple was not altered. `inner is packet[0]` is `True`: the same list object sits in position 0 as before.
- `packet[0] = [9]` fails with `'tuple' object does not support item assignment`, and `packet` is unchanged by the failed line.

**Common mistake.** Calling a string method and discarding the result. `word.upper()` on a line by itself does nothing visible: the new string is built and thrown away, and `word` is unchanged. It is the mirror image of the `append` mistake. For an in-place method that returns `None`, such as list `append` or `sort`, write the call alone. For a method whose result you need, assign or use that result: `word = word.upper()`, `baseline = scores.copy()` or `removed = values.pop()`. The return value decides this, not whether the object is mutable. Notice the mistake when a "cleaned" string prints uncleaned.

#### Idea 4: assignment gives a second name, not a second list

**Say it aloud.** Read `alias = original` as "alias is assigned original", and by meaning as "make the name `alias` refer to the same object that `original` refers to". Say "alias and original are two names for one list". Do not say "alias is a copy of original", and do not say "alias equals original" when you mean identity: equality is `==`, and two separate lists can be equal.

**How to think about it.** The rule is short, and it has no exceptions. The `copy` module's documentation opens with it: "Assignment statements in Python do not copy objects, they create bindings between a target and an object" ([copy: Shallow and deep copy operations](https://docs.python.org/3.13/library/copy.html)). A **binding** is the link from a name to an object: the arrow in the pictures. The tutorial says the same for lists: "Simple assignment in Python never copies data. When you assign a list to a variable, the variable refers to the existing list. Any changes you make to the list through one variable will be seen through all other variables that refer to it" ([Tutorial: Lists](https://docs.python.org/3.13/tutorial/introduction.html#lists)).

The questions, in order:

1. *How many list objects exist after this line?* Count the places where a list is built: brackets `[...]`, a slice, `list(...)`, `.copy()`, `+` between lists, a comprehension. A bare name on the right side of `=` builds nothing.
2. *Which names refer to which object?* Draw one tag per name and one row of cells per object.
3. *Is the shared object mutable?* If neither it nor anything it contains can mutate (a number, a string, a tuple of numbers), there is no shared mutation to worry about. Identity can still be observed with `is`. If it is mutable or contains mutable objects, go on.
4. *Will any code mutate it?* If yes, every name sees the change. Is that what you want? Sometimes it is: one shared list that several parts of a program fill in. Often it is not: you wanted a snapshot.
5. *How do I test it?* `alias is original`.

A second name for an object is called an **alias**. The situation is called **aliasing**.

**By hand, every step.** Here is the bug in a setting from experiments. A list holds raw scores. The programmer wants to keep the raw scores as a baseline and then rescale the working scores.

| After line | `scores` refers to | `baseline` refers to | Contents of L1 |
|---|---|---|---|
| `scores = [2, 4, 6]` | L1 | — | `[2, 4, 6]` |
| `baseline = scores` | L1 | L1 | `[2, 4, 6]` |
| `scores[0] = scores[0] / 2` | L1 | L1 | `[1.0, 4, 6]` |
| `scores[1] = scores[1] / 2` | L1 | L1 | `[1.0, 2.0, 6]` |
| `scores[2] = scores[2] / 2` | L1 | L1 | `[1.0, 2.0, 3.0]` |

1. Line 1 builds L1.
2. Line 2 binds a second name to L1. One list exists. (Assignment does not copy.)
3. Lines 3 to 5 are item assignments: each mutates L1. The right side reads an item, divides it by 2 (true division gives a float, lesson 031), and the left side stores the result in the same position.
4. At the end there is one list, `[1.0, 2.0, 3.0]`, with two names. `baseline` does not hold the raw scores. The raw scores no longer exist anywhere.

**In Python, line by line.** The first half shows the failure. The second half is the repair: build a second list at the moment the snapshot is wanted.

<!-- run:033-12 -->
```python
scores = [2, 4, 6]
baseline = scores
for k in range(len(scores)):
    scores[k] = scores[k] / 2
print("BUG   scores:", scores, " baseline:", baseline, " same object:", baseline is scores)

scores = [2, 4, 6]
baseline = scores.copy()
for k in range(len(scores)):
    scores[k] = scores[k] / 2
print("FIXED scores:", scores, " baseline:", baseline, " same object:", baseline is scores)
print("equal before the loop, equal now?", baseline == scores)
```
<!-- out:033-12 -->
```text
BUG   scores: [1.0, 2.0, 3.0]  baseline: [1.0, 2.0, 3.0]  same object: True
FIXED scores: [1.0, 2.0, 3.0]  baseline: [2, 4, 6]  same object: False
equal before the loop, equal now? False
```

- `baseline = scores` creates the alias. The loop visits the indexes 0, 1, 2 and halves each item in place. The first `print` shows both names printing the halved list and `same object: True`. This is the bug running: no error, wrong data.
- In the second half, `baseline = scores.copy()` builds a new list with the same items. Now the loop changes only the list `scores` refers to. `baseline` keeps `[2, 4, 6]`, and `same object` is `False`.
- The last line prints `False`: the two lists were equal when the copy was made and are no longer equal. Equality is a fact about values at one moment. Identity is a fact about objects, and it does not change.

**Common mistake.** `b = a` written with the intention "b is a separate copy". The program runs. The symptom appears later and somewhere else: a "saved" version changes, a "before" equals an "after", a baseline matches the treated data exactly. An exact match between two things that should differ is the signature of an alias. Notice it by printing `b is a`. The repair is an explicit copy at the point where independence is needed: `b = a.copy()`, `b = a[:]` or `b = list(a)` for a flat list. The FAQ lists these: "Sequences can be copied by slicing: `new_l = l[:]`" ([Programming FAQ: How do I copy an object in Python?](https://docs.python.org/3.13/faq/programming.html#how-do-i-copy-an-object-in-python)).

#### Idea 5: a shallow copy is a new outer list that shares the inner objects

**Say it aloud.** Read `shallow = original.copy()` as "shallow is assigned original dot copy", and by meaning as "build a new list whose positions refer to the same objects as the positions of `original`, and bind `shallow` to the new list". Read `shallow[0].append(9)` as "shallow at index zero, dot append of nine": "find the object at position zero of the new outer list, and append nine to that object". Say "the outer lists are distinct and the inner lists are shared". Do not say "shallow is an independent copy": that is true only of the outer level.

**How to think about it.** The definition from the documentation: "A *shallow copy* constructs a new compound object and then (to the extent possible) inserts *references* into it to the objects found in the original" ([copy: Shallow and deep copy operations](https://docs.python.org/3.13/library/copy.html)). A **compound object** is one that contains other objects, such as a list. "Inserts references" means: the new list's position 0 gets an arrow to the very object that the old list's position 0 points to. Nothing below the top level is duplicated.

The questions to ask:

1. *How deep is the structure?* A list of numbers has one level of mutable object. A list of lists has two.
2. *Which level does this copy duplicate?* A shallow copy duplicates the top level only.
3. *Which level will the code change?* Changing the outer list (appending a row, replacing a row, reordering rows) is isolated by a shallow copy. Changing an inner list (appending to a row, replacing one entry of a row) is not.
4. *Is the shared part mutable?* For a list of numbers the shared items are integers, which are immutable. So changing a position in a shallow copy of a flat list of numbers cannot change an original position. The numbers themselves are still shared; `is` can observe that sharing, but mutation cannot change those numbers. For a list of lists it is not.
5. *How do I test each level?* `shallow is original` for the outer level; `shallow[0] is original[0]` for the inner level.

Four spellings make a shallow copy of a list, and all give the same result: `original.copy()`, `original[:]`, `list(original)` and `copy.copy(original)`. The documentation of the method says it in one line: "Return a shallow copy of the list. Similar to `a[:]`" ([Tutorial: More on Lists](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists)).

**By hand, every step.** Trace the section's own example. Labels: `A` is the first outer list; `B` is the outer list made by the copy; `P` is the inner list that starts as `[1]`; `Q` is the inner list `[2]`; `T` and `U` are the lists `[3]` and `[4]` created later. In the table, `[P, Q]` means "a list whose position 0 refers to P and whose position 1 refers to Q".

| After line | `original` | `alias` | `shallow` | A holds | B holds | P is | Q is |
|---|---|---|---|---|---|---|---|
| `original = [[1], [2]]` | A | — | — | `[P, Q]` | — | `[1]` | `[2]` |
| `alias = original` | A | A | — | `[P, Q]` | — | `[1]` | `[2]` |
| `shallow = original.copy()` | A | A | B | `[P, Q]` | `[P, Q]` | `[1]` | `[2]` |
| `shallow[0].append(9)` | A | A | B | `[P, Q]` | `[P, Q]` | `[1, 9]` | `[2]` |
| `shallow.append([3])` | A | A | B | `[P, Q]` | `[P, Q, T]` | `[1, 9]` | `[2]` |
| `result = original.append([4])` | A | A | B | `[P, Q, U]` | `[P, Q, T]` | `[1, 9]` | `[2]` |

1. Line 1. The inner brackets build two lists, P = `[1]` and Q = `[2]`. The outer brackets build A, whose two positions refer to P and Q. `original` is bound to A. Three list objects exist: A, P, Q.
2. Line 2. A bare name on the right: no list is built. `alias` is bound to A. Still three list objects. (Assignment does not copy.)
3. Line 3. `.copy()` builds one new list, B. Position 0 of B is made to refer to P; position 1 of B is made to refer to Q. `shallow` is bound to B. Four list objects exist: A, B, P, Q. (Definition of a shallow copy.)
4. Line 4. Evaluate `shallow[0]`: position 0 of B, which is P. Call `append(9)` on P. P is now `[1, 9]`. A and B were only read. Because position 0 of A also refers to P, printing `original` now shows the 9. (Mutation of a shared inner list.)
5. Line 5. The brackets build T = `[3]`. `shallow.append(...)` mutates B: it gains a third position that refers to T. A is not involved; it still has two positions. (Mutation of the outer list B, which is not shared.)
6. Line 6. The brackets build U = `[4]`. `original.append(...)` mutates A: it gains a third position that refers to U. `alias` is another name for A, so `alias` sees it. B is not involved. The call returns `None`, and `result` is bound to `None`. (Idea 2.)

Now predict the six outputs from the last row of the table.

- `print(original)`, in the section's code, runs before line 6: A is `[P, Q]` with P = `[1, 9]` and Q = `[2]`, so it prints `[[1, 9], [2]]`.
- `print(shallow)`: B is `[P, Q, T]`, so `[[1, 9], [2], [3]]`.
- `alias is original`: both refer to A. `True`.
- `shallow is original`: B against A. `False`. `shallow[0] is original[0]`: P against P. `True`.
- `print(result)`: `None`.
- `print(original)` after line 6: A is `[P, Q, U]`, so `[[1, 9], [2], [4]]`.

These are the six outputs the section says to expect.

**Picture.** Look at the middle panel first; it is the state after line 3 of the trace. The blue tag `original` points to outer list A, and A's two dots point to the inner lists P and Q with solid black arrows. The red tag `shallow` points to a new, dotted outer list B. B's two dashed red arrows end on the same boxes P and Q. Count the boxes: four list objects. Now compare the left panel: for an alias there is no second outer list at all, and the red tag points at A; three list objects. Then the right panel: a deep copy has its own outer list and its own inner lists R and S; six list objects, and no red arrow touches a black-arrow box. The three lines of text under each panel are the `is` tests that tell the three cases apart. Conclude: to know what a change will reach, follow the arrows from each name and see whether they arrive at the same box.

![Three panels for original equals a list of two one-item lists: an alias points to the same outer list; a shallow copy has a new outer list whose arrows end on the same two inner lists; a deep copy has a new outer list and two new inner lists](../../figures/033_alias_shallow_deep.png)

**Moving picture.** [Names, boxes and copies](../../viz/pages/033_names_boxes_and_copies.html) Follow original = [[1], [2]] through assignment, a shallow copy and appending 9 to an inner row. Compare it with the fresh deep-copy example, where the original row stays [1]. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a statement slider and a choice between .copy() and [:], 2 questions to answer before you look, and a Python program that prints the same numbers. Draw the arrows after shallow = original.copy() before predicting what shallow[0].append(9) changes.

**In Python, line by line.** The snippet is the section's example with one `print` added after every line, so each row of the trace table can be checked.

<!-- run:033-13 -->
```python
original = [[1], [2]]
alias = original
shallow = original.copy()
print("after the copy:      ", original, shallow)
print("  outer shared?", shallow is original, "  inner 0 shared?", shallow[0] is original[0],
      "  inner 1 shared?", shallow[1] is original[1])

shallow[0].append(9)
print("after shallow[0].append(9):", original, shallow)

shallow.append([3])
print("after shallow.append([3]): ", original, shallow)

result = original.append([4])
print("after original.append([4]):", original, shallow)
print("  alias:", alias, "  alias is original:", alias is original, "  result:", result)
print("  lengths: original", len(original), " shallow", len(shallow), " alias", len(alias))
```
<!-- out:033-13 -->
```text
after the copy:       [[1], [2]] [[1], [2]]
  outer shared? False   inner 0 shared? True   inner 1 shared? True
after shallow[0].append(9): [[1, 9], [2]] [[1, 9], [2]]
after shallow.append([3]):  [[1, 9], [2]] [[1, 9], [2], [3]]
after original.append([4]): [[1, 9], [2], [4]] [[1, 9], [2], [3]]
  alias: [[1, 9], [2], [4]]   alias is original: True   result: None
  lengths: original 3  shallow 3  alias 3
```

- After the copy, both names print `[[1], [2]]`. The three tests print `False`, `True`, `True`: the outer lists are two objects; each inner list is one shared object.
- After `shallow[0].append(9)`, both print a first row of `[1, 9]`. The change was made through `shallow` and is visible through `original`.
- After `shallow.append([3])`, only `shallow` has a third row.
- After `original.append([4])`, `original` has the third row `[4]`, and `shallow` is unaffected. `alias` prints exactly what `original` prints, `alias is original` is `True`, and `result` is `None`.
- The lengths are 3, 3 and 3, but for different reasons: `original` and `alias` are one list of three rows ending in `[4]`; `shallow` is another list of three rows ending in `[3]`.

**The bug, failing for real, and its repair.** A table of measurements is a list of rows. The programmer wants a corrected table and wants to keep the raw table.

<!-- run:033-14 -->
```python
import copy

raw = [[1.0, 2.0], [3.0, 4.0]]
corrected = raw.copy()
corrected[0][0] = 100.0
print("BUG   raw:", raw)
print("      corrected:", corrected)
print("      outer shared:", corrected is raw, " row 0 shared:", corrected[0] is raw[0])

raw = [[1.0, 2.0], [3.0, 4.0]]
corrected = copy.deepcopy(raw)
corrected[0][0] = 100.0
print("FIXED raw:", raw)
print("      corrected:", corrected)
print("      outer shared:", corrected is raw, " row 0 shared:", corrected[0] is raw[0])

raw = [[1.0, 2.0], [3.0, 4.0]]
corrected = [row.copy() for row in raw]
corrected[0][0] = 100.0
print("ALSO  raw:", raw, " row 0 shared:", corrected[0] is raw[0])
```
<!-- out:033-14 -->
```text
BUG   raw: [[100.0, 2.0], [3.0, 4.0]]
      corrected: [[100.0, 2.0], [3.0, 4.0]]
      outer shared: False  row 0 shared: True
FIXED raw: [[1.0, 2.0], [3.0, 4.0]]
      corrected: [[100.0, 2.0], [3.0, 4.0]]
      outer shared: False  row 0 shared: False
ALSO  raw: [[1.0, 2.0], [3.0, 4.0]]  row 0 shared: False
```

- `import copy` loads the standard-library module named `copy`. Its function `copy.deepcopy` is the subject of the next idea.
- First block: `raw.copy()` is a shallow copy. `corrected[0][0] = 100.0` reads row 0 of `corrected`, which is the same row object as row 0 of `raw`, and replaces its first entry. The raw table now shows `100.0`. The tests say why: the outer lists are distinct (`False`) and row 0 is shared (`True`). The raw data has been destroyed with no error.
- Second block: `copy.deepcopy(raw)` builds a new outer list and new rows. The same assignment now changes only `corrected`. Row 0 is not shared (`False`).
- Third block: a list comprehension builds the same independence by hand for a structure exactly two levels deep. Read `[row.copy() for row in raw]` as "a list of row dot copy, for each row in raw": a new outer list whose items are shallow copies of each row. Idea 7 explains comprehensions step by step.

**Common mistake.** Believing that `.copy()`, `[:]` or `list(...)` isolates a nested structure. The symptom: you change one entry of the "copy" and the original changes too, while appending a row to the copy does not affect the original. That mixed behaviour (some changes leak, some do not) identifies a shallow copy of a nested structure. Notice it with the inner test `copy_[0] is original[0]`. The repair is `copy.deepcopy(original)`, or a comprehension that copies each row when you know the structure has exactly two levels.

#### Idea 6: a deep copy rebuilds the nested lists

**Say it aloud.** Read `independent = copy.deepcopy(original)` as "independent is assigned copy dot deepcopy of original", and by meaning as "for these numerical lists, build a new outer list and new inner lists at every level, initially equal to `original`; no list is shared with it, though immutable numbers can be shared".

**How to think about it.** The definition: "A *deep copy* constructs a new compound object and then, recursively, inserts *copies* into it of the objects found in the original" ([copy: Shallow and deep copy operations](https://docs.python.org/3.13/library/copy.html)). **Recursively** means the same rule is applied again to each inner object, and again to the objects inside those, until objects with nothing inside them are reached. The questions to ask before reaching for it:

1. *Do I need independence at every level?* If only the outer list will change, a shallow copy is enough and cheaper.
2. *How large is the structure?* For these built-in lists, a deep copy allocates new containers and can reuse immutable objects such as integers and strings. The extra memory depends on what is duplicated. A list containing a long string can gain new list objects while both copies still refer to the same string; the memory use need not double.
3. *Does the structure share an object on purpose?* The documentation names this as one of two problems of deep copying: "Because deep copy copies everything it may copy too much, such as data which is intended to be shared between copies." And it describes the remedy the function uses: "keeping a `memo` dictionary of objects already copied during the current copying pass". The effect of the memo: if one inner list appears twice in the original, the copy contains one new inner list that appears twice. Sharing *inside* the structure is reproduced. The rebuilt lists are not shared *between* the original and the copy. Their immutable items can still be shared.
4. *Is everything inside it copyable?* The same page lists what is not copied: "This module does not copy types like module, method, stack trace, stack frame, file, socket, window, or any similar types." This is the boundary the section's last sentence on `deepcopy` points to.

**By hand, every step.** Count the list objects in three structures, before and after a deep copy.

1. `original = [[1], [2]]` has 3 list objects: the outer list and two inner lists. A deep copy builds 3 new ones. Total after: 6. (One new list per distinct original list.)
2. A flat list `[1, 2, 3]` has 1 list object. A deep copy builds 1 new one, the same number as a shallow copy would. The integer items are reused. Their shared identity can be observed with `is`, but integers cannot be mutated. Total after: 2.
3. `row = [0, 0]` and `shared = [row, row]`: the outer list has two positions, and both refer to one inner list. That is 2 list objects, not 3. A deep copy builds a new outer list, meets `row` at position 0 and builds a new inner list, then meets `row` again at position 1, finds it in the memo and reuses the new inner list. It builds 2 new objects. In the copy, position 0 and position 1 are still one object. (The memo keeps the internal sharing.)

**In Python, line by line.**

<!-- run:033-15 -->
```python
import copy

original = [[1], [2]]
independent = copy.deepcopy(original)
print("equal:", independent == original, " outer shared:", independent is original,
      " inner shared:", independent[0] is original[0])
independent[0].append(9)
print("original:", original, " independent:", independent)

row = [0, 0]
shared = [row, row]
clone = copy.deepcopy(shared)
print("inside the original, rows are one object:", shared[0] is shared[1])
print("inside the clone, rows are one object:   ", clone[0] is clone[1])
print("between original and clone, rows shared: ", clone[0] is shared[0])
clone[0][0] = 7
print("shared:", shared, " clone:", clone)
```
<!-- out:033-15 -->
```text
equal: True  outer shared: False  inner shared: False
original: [[1], [2]]  independent: [[1, 9], [2]]
inside the original, rows are one object: True
inside the clone, rows are one object:    True
between original and clone, rows shared:  False
shared: [[0, 0], [0, 0]]  clone: [[7, 0], [7, 0]]
```

- The deep copy is equal to the original (`True`) and shares neither the outer list (`False`) nor an inner list (`False`). Appending 9 to the copy's first row leaves `original` at `[[1], [2]]`. These are the first two outputs the section says to expect from its `deepcopy` block.
- `shared = [row, row]` puts one row object in two positions. `shared[0] is shared[1]` is `True`.
- In the clone, `clone[0] is clone[1]` is also `True`: the memo reproduced the internal sharing. `clone[0] is shared[0]` is `False`: no list is shared across this copy. Its immutable integer items can still be shared safely.
- `clone[0][0] = 7` therefore shows in both rows of the clone and in neither row of the original. A deep copy does not "fix" a structure that shares a row with itself. It copies the structure faithfully, sharing included. The next idea shows where such structures come from.

#### Idea 7: `[[0] * 2] * 2` repeats one row; a comprehension builds a row each time

**Say it aloud.** Read `[0] * 2` as "the list containing zero, times two", and by meaning as "a new list with the items of `[0]` repeated twice: `[0, 0]`". Read `[[0] * 2] * 2` as "the list containing that row, times two", and by meaning as "a new outer list with two positions that both refer to the one row". Read `[[0] * 2 for unused in range(2)]` as "the list of: zero-list times two, for unused in range two", and by meaning as "for each of two passes, evaluate `[0] * 2` again and collect the results in a new list".

**How to think about it.** Sequence multiplication is in the same table as concatenation: "`s * n` or `n * s`: equivalent to adding s to itself n times". Its note is one of the most quoted warnings in the documentation: "Note that items in the sequence s are not copied; they are referenced multiple times. This often haunts new Python programmers" ([Common Sequence Operations, note 2](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations)). Multiplying a list repeats its *references*. The questions:

1. *What are the items of the list being multiplied?* For `[0] * 2` the single item is the integer 0. Repeating a reference to an immutable integer is harmless: nobody can change 0. The result `[0, 0]` behaves as two independent zeros, because the only way to "change" one is to make that position refer to a different integer.
2. *And for the outer multiplication?* The list being multiplied is `[row]`, whose single item is a list. Repeating a reference to a mutable list gives several positions that refer to one row.
3. *How many row objects do I need?* One per row of the table.
4. *How many times is the expression `[0] * 2` evaluated?* In `[[0] * 2] * 2`: once. One evaluation builds one row. In the comprehension: once per pass of the loop. Count evaluations of the expression that builds a row, and you have counted row objects.

A **list comprehension** is an expression that builds a list by running a small loop inside brackets. The tutorial: "List comprehensions provide a concise way to create lists" ([Tutorial: List Comprehensions](https://docs.python.org/3.13/tutorial/datastructures.html#list-comprehensions)). For these examples, the form `[expression for name in iterable]` builds the same list values as this loop:

```text
result = []
for name in iterable:
    result.append(expression)
```

The iteration name behaves differently outside these two forms. A **scope** is the region in which a name has a particular binding. The comprehension uses its own scope for `name`, so it leaves an existing outer `name` unchanged. The ordinary loop assigns to the surrounding `name` and leaves its last item there after a nonempty loop. Starting with `name = 99`, `[name for name in (1, 2)]` produces `[1, 2]` and leaves the outer `name` at 99; the loop above with those items and `expression` equal to `name` produces the same list but leaves `name` at 2. The [Python expression reference](https://docs.python.org/3.13/reference/expressions.html#displays-for-lists-sets-and-dictionaries) calls this a "separate implicitly nested scope". [Lesson 034](034_functions_scope_and_contracts.md) develops scope for functions.

**By hand, every step.** Trace the bad grid. `R` labels the row; `G` labels the outer list.

1. Evaluate the innermost expression `[0] * 2`. Build the list `[0]`, then a new list R with its item repeated twice: R = `[0, 0]`. (Sequence multiplication. One row object now exists.)
2. Evaluate `[R] * 2`. Build the one-item list `[R]`, then a new list G with that item repeated twice: G = `[R, R]`. Both positions of G refer to R. (Rule: "not copied; they are referenced multiple times".)
3. `bad_grid` is bound to G.
4. `bad_grid[0][0] = 7`. Evaluate `bad_grid[0]`: position 0 of G, which is R. Assign to position 0 of R: R = `[7, 0]`. (Item assignment on R.)
5. Print G: position 0 is R = `[7, 0]`, position 1 is R = `[7, 0]`. Output `[[7, 0], [7, 0]]`.

Trace the good grid.

1. The comprehension starts an empty result list G.
2. Pass 1 (`unused = 0`): evaluate `[0] * 2`. Build a row R0 = `[0, 0]`. Append R0 to G.
3. Pass 2 (`unused = 1`): evaluate `[0] * 2` again. Build another row R1 = `[0, 0]`. Append R1 to G. (The expression ran a second time, so a second object exists.)
4. G = `[R0, R1]`. `good_grid` is bound to G.
5. `good_grid[0][0] = 7` changes R0 only: R0 = `[7, 0]`, R1 = `[0, 0]`.
6. Print G: `[[7, 0], [0, 0]]`.

Check by a different route: the identity test. `bad_grid[0] is bad_grid[1]` must be `True`; `good_grid[0] is good_grid[1]` must be `False`.

**Picture.** Look at the left panel. The outer list has two cells, and both arrows end on the single hatched row. One write through either arrow changes the one row, and the print shows it twice. In the right panel each cell of the outer list has its own row object; the write through cell 0 reaches row object 0 only. The text under each panel is the identity test and the printed result. Conclude: a printed grid cannot tell you how many row objects there are. `[[0, 0], [0, 0]]` is printed for both structures before the write. Only `is`, or a write, reveals the difference.

![Two panels: the bad grid has an outer list whose two cells both point to one row object showing seven and zero; the good grid has an outer list whose two cells point to two separate row objects, one showing seven and zero and one showing zero and zero](../../figures/033_grid_rows.png)

**In Python, line by line.**

<!-- run:033-16 -->
```python
bad_grid = [[0] * 2] * 2
print("bad, before the write: ", bad_grid, " rows are one object:", bad_grid[0] is bad_grid[1])
bad_grid[0][0] = 7
print("bad, after the write:  ", bad_grid)

good_grid = [[0] * 2 for unused in range(2)]
print("good, before the write:", good_grid, " rows are one object:", good_grid[0] is good_grid[1])
good_grid[0][0] = 7
print("good, after the write: ", good_grid)

by_loop = []
for unused in range(2):
    by_loop.append([0] * 2)
by_loop[0][0] = 7
print("the same with a loop:  ", by_loop)

flat = [0] * 3
flat[0] = 7
print("a flat list of numbers:", flat)
```
<!-- out:033-16 -->
```text
bad, before the write:  [[0, 0], [0, 0]]  rows are one object: True
bad, after the write:   [[7, 0], [7, 0]]
good, before the write: [[0, 0], [0, 0]]  rows are one object: False
good, after the write:  [[7, 0], [0, 0]]
the same with a loop:   [[7, 0], [0, 0]]
a flat list of numbers: [7, 0, 0]
```

- Before the write, both grids print `[[0, 0], [0, 0]]`. The identity test is the only difference: `True` for the bad grid, `False` for the good one.
- After `bad_grid[0][0] = 7`, the 7 appears in both rows. After the same write to `good_grid`, it appears in row 0 only. These are the last two outputs the section says to expect.
- `by_loop` builds the same grid values with an ordinary loop: start empty; on each pass build a new row and append it. Unlike the comprehension, this loop also leaves `unused` bound in the surrounding scope.
- `flat = [0] * 3` is safe. The write `flat[0] = 7` makes position 0 refer to a different integer; positions 1 and 2 still refer to 0. Sequence multiplication can cause unintended shared changes when the repeated item is mutable or contains a mutable object that later changes. For example, `packet = ([0],)` is an immutable tuple containing a list. In `repeated = [packet] * 2`, both positions reach that same inner list. After `repeated[0][0][0] = 7`, both positions display the change: `[([7],), ([7],)]`. The tuple itself was never mutated.

**Common mistake.** Building a table of zeros with `[[0] * columns] * rows`. The table prints correctly, which is why the mistake survives. The first write to one entry changes a whole column. The symptom in numerical work: every row of a "table" is identical after a loop that should have filled the rows differently. Notice it with `grid[0] is grid[1]`. The repair is the comprehension `[[0] * columns for unused in range(rows)]`. The FAQ gives the same diagnosis: "The reason is that replicating a list with `*` doesn't create copies, it only creates references to the existing objects" ([Programming FAQ: How do I create a multidimensional list?](https://docs.python.org/3.13/faq/programming.html#how-do-i-create-a-multidimensional-list)).

#### Idea 8: `a += b` on a list is a mutation; `a = a + b` is a rebinding

**Say it aloud.** Read `a += [3]` as "a plus-equals the list three", and by meaning as "extend the list `a` refers to, in place, with the items of `[3]`". Read `a = a + [3]` as "a is assigned a plus the list three", and by meaning as "build a new list from the items of `a` followed by 3, and rebind `a` to it". The two lines print the same thing for `a`. They differ in what every other name for the old list sees.

**How to think about it.** Lesson 032 introduced `total += value` for numbers and warned: "This syntax can have in-place behavior for mutable collections; do not generalize the numeric explanation to every type." Here is the general rule, from the language reference: "An augmented assignment statement like `x += 1` can be rewritten as `x = x + 1` to achieve a similar, but not exactly equal effect. In the augmented version, x is only evaluated once. Also, when possible, the actual operation is performed in-place, meaning that rather than creating a new object and assigning that to the target, the old object is modified instead" ([Simple statements: Augmented assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#augmented-assignment-statements)). "When possible" depends on the type. For an integer it is not possible (integers are immutable), so `count += 1` builds a new integer and rebinds. For a list it is possible, so `a += [3]` changes the existing list. The question to ask at every `+=`: "is the object on the left mutable, and does another name refer to it?"

**By hand, every step.**

| After line | `a` refers to | `b` refers to | Contents of L1 | Contents of L2 |
|---|---|---|---|---|
| `a = [1, 2]` | L1 | — | `[1, 2]` | — |
| `b = a` | L1 | L1 | `[1, 2]` | — |
| `a += [3]` | L1 | L1 | `[1, 2, 3]` | — |
| `a = a + [4]` | L2 | L1 | `[1, 2, 3]` | `[1, 2, 3, 4]` |

1. Lines 1 and 2: one list, L1, with two names.
2. Line 3: `+=` on a list works in place. L1 becomes `[1, 2, 3]`. Both names still refer to L1, so `b` shows the 3. (Augmented assignment, performed in place because a list is mutable.)
3. Line 4: `a + [4]` builds a new list L2 = `[1, 2, 3, 4]`. The assignment rebinds `a` to L2. `b` still refers to L1 = `[1, 2, 3]`. (Concatenation builds a new list; assignment to a bare name rebinds.)

**In Python, line by line.**

<!-- run:033-17 -->
```python
a = [1, 2]
b = a
a += [3]
print("after a += [3]:    a =", a, " b =", b, " same object:", a is b)
a = a + [4]
print("after a = a + [4]: a =", a, " b =", b, " same object:", a is b)

count = 5
other = count
count += 1
print("integers: count =", count, " other =", other)
```
<!-- out:033-17 -->
```text
after a += [3]:    a = [1, 2, 3]  b = [1, 2, 3]  same object: True
after a = a + [4]: a = [1, 2, 3, 4]  b = [1, 2, 3]  same object: False
integers: count = 6  other = 5
```

- After `a += [3]`, both names print `[1, 2, 3]` and are still the same object.
- After `a = a + [4]`, `a` prints four items, `b` prints three, and they are different objects.
- For integers, `count += 1` rebinds `count` to 6 and `other` stays 5: an in-place change is impossible for an immutable object, so `+=` falls back to building a new one.

#### Idea 9: the same rules in NumPy arrays and PyTorch tensors

Everything above carries over to the arrays and tensors of machine-learning code, with two additions that make the consequences larger. This idea uses NumPy, and one snippet uses PyTorch. A NumPy **array** is a block of numbers of one type; a PyTorch **tensor** is the same idea with support for automatic derivatives and for graphics processors. Lessons 061 to 064 teach arrays in full. What follows needs only the names-and-objects model.

**Say it aloud.** Read `best = weights` as "best is assigned weights": "a second name for the same array". Read `weights -= 0.5 * gradient` as "weights minus-equals zero point five times gradient": "subtract, in place, inside the existing array". Read `weights = weights - 0.5 * gradient` as "weights is assigned weights minus zero point five times gradient": "build a new array and rebind the name". Read `part = values[1:3]` on an array as "part is a view of values from one to three": "a second array object that looks at the same numbers". Read `weights.copy()` as "weights dot copy": "a new array with its own numbers".

**How to think about it.** Four rules, each from the NumPy documentation.

1. *Assignment makes an alias, as for lists.* "Simple assignments make no copy of objects or their data" ([NumPy quickstart: Copies and views, No copy at all](https://numpy.org/doc/stable/user/quickstart.html#no-copy-at-all)).
2. *A slice of an array is a view, unlike a slice of a list.* "NumPy slicing creates a view instead of a copy as in the case of built-in Python sequences such as string, tuple and list" ([NumPy: Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html#slicing-and-striding)). A **view** is defined on the page about copies and views: "It is possible to access the array differently by just changing certain metadata like stride and dtype without changing the data buffer. This creates a new way of looking at the data and these new arrays are called views. The data buffer remains the same, so any changes made to a view reflects in the original copy" ([NumPy: Copies and views](https://numpy.org/doc/stable/user/basics.copies.html)). Here **dtype** describes the stored element type, such as an integer or a floating-point number, and its size. A **stride** is the number of bytes to move in memory when an index increases by one along an axis. The [NumPy glossary](https://numpy.org/doc/2.5/glossary.html#term-stride), opened 2026-12-08, describes a step along an axis as "adding `a.strides[n]` bytes to the address". The **data buffer** is the block of memory that holds the numbers. Changing this viewing information can select different entries in the same buffer. The earlier slicing section qualifies the comparison with immutable sequences: a full tuple or string slice may reuse its object. So `part is values` is `False` (two array objects) and yet a write through `part` changes what `values` shows (one block of numbers). The test `is` is no longer enough; NumPy provides `np.shares_memory(a, b)`, which its documentation describes as "Determine if two arrays share memory" ([numpy.shares_memory](https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html)).
3. *`+=`, `-=`, `*=` work in place.* "Some operations, such as `+=` and `*=`, act in place to modify an existing array rather than create a new one" ([NumPy quickstart: Basic operations](https://numpy.org/doc/stable/user/quickstart.html#basic-operations)).
4. *An explicit copy owns its numbers.* "The `copy` method makes a complete copy of the array and its data" ([NumPy quickstart: Deep copy](https://numpy.org/doc/stable/user/quickstart.html#deep-copy)).

The questions for array code: Is this a new array object? Does it own its numbers or look at another array's numbers? Does this operation write into existing numbers (`+=`, `x[...] = ...`, a method documented as in place) or build a new array (`x + 1`, `x.copy()`)?

**By hand, every step.** Trace the "save the best weights" bug with two-entry arrays. `W1` and `W2` label the array objects tracked in this table, each with its own numbers.

| After line | `weights` refers to | `best` refers to | Numbers in W1 | Numbers in W2 |
|---|---|---|---|---|
| `weights = np.array([1.0, 2.0])` | W1 | — | 1.0, 2.0 | — |
| `best = weights` | W1 | W1 | 1.0, 2.0 | — |
| `weights -= 0.5 * gradient` with gradient 2.0, 2.0 | W1 | W1 | 0.0, 1.0 | — |
| (repair) `best = weights.copy()` | W1 | W2 | 0.0, 1.0 | 0.0, 1.0 |
| `weights -= 0.5 * gradient` | W1 | W2 | -1.0, 0.0 | 0.0, 1.0 |

1. Line 1 builds array W1 holding 1.0 and 2.0.
2. Line 2 makes `best` a second name for W1. (Assignment makes no copy.)
3. Line 3: `0.5 * gradient` builds a temporary array holding `0.5 × 2.0 = 1.0` in each entry. `-=` subtracts it in place: `1.0 - 1.0 = 0.0` and `2.0 - 1.0 = 1.0` are written into W1. `best` refers to W1, so `best` now shows 0.0, 1.0. The "best weights" were overwritten by the training step. (In-place operation on an aliased array.)
4. Line 4 builds a new array W2 with its own copy of the numbers 0.0, 1.0 and binds `best` to it.
5. Line 5 writes `0.0 - 1.0 = -1.0` and `1.0 - 1.0 = 0.0` into W1. W2 keeps 0.0, 1.0.

**Picture.** Look at the left panel: the two lines `part = values[1:3]` and `part[0] = 99` on a list. The name `part` points to a new, dotted list; the 99 is in that new list; the list `values` refers to is unchanged. Now the right panel: the same two lines on a NumPy array. There is one block of numbers. The dashed red frame is the window that `part` looks through. The 99 was written through the window into the shared block, so `values` shows it. Conclude: the same source text has opposite effects on a list and on an array, and the type of the object decides which.

![Two panels: for a list, the name part points to a new two-item list holding ninety-nine and thirty while the original four-item list is unchanged; for a NumPy array, part is a dashed window over two cells of the one block of numbers, which now holds ninety-nine in its second cell](../../figures/033_slice_list_vs_array.png)

**In Python, line by line.** Plain Python lists first, then NumPy arrays, in the same snippet so the outputs can be compared.

<!-- run:033-18 -->
```python
import numpy as np

values = [10, 20, 30, 40]
part = values[1:3]
part[0] = 99
print("list:  values =", values, " part =", part)

values = np.array([10, 20, 30, 40])
part = values[1:3]
part[0] = 99
print("array: values =", values, " part =", part)
print("       part is values:", part is values, "  shares memory:", np.shares_memory(part, values))

safe = values[1:3].copy()
safe[0] = -1
print("copy:  values =", values, " safe =", safe, "  shares memory:", np.shares_memory(safe, values))

gradient = np.array([2.0, 2.0])

weights = np.array([1.0, 2.0])
best = weights
weights -= 0.5 * gradient
print("BUG   in place, aliased:  weights =", weights, " best =", best)

weights = np.array([1.0, 2.0])
best = weights.copy()
weights -= 0.5 * gradient
print("FIXED in place, copied:   weights =", weights, " best =", best)

weights = np.array([1.0, 2.0])
best = weights
weights = weights - 0.5 * gradient
print("ALSO  new array, rebound: weights =", weights, " best =", best)
```
<!-- out:033-18 -->
```text
list:  values = [10, 20, 30, 40]  part = [99, 30]
array: values = [10 99 30 40]  part = [99 30]
       part is values: False   shares memory: True
copy:  values = [10 99 30 40]  safe = [-1 30]   shares memory: False
BUG   in place, aliased:  weights = [0. 1.]  best = [0. 1.]
FIXED in place, copied:   weights = [0. 1.]  best = [1. 2.]
ALSO  new array, rebound: weights = [0. 1.]  best = [1. 2.]
```

- The first four lines are the list case. `values` keeps `20` at index 1; the write went into the new list `part`.
- The next four lines are the same code on an array. `values` now prints `99` at index 1. `part is values` is `False`: the view is a different array object. `np.shares_memory` is `True`: both look at the same numbers. For arrays, ask about shared memory, not only about identity.
- `values[1:3].copy()` builds an array that owns its numbers. Writing -1 into it leaves `values` alone, and `shares memory` is `False`.
- BUG: `best = weights` is an alias and `-=` writes in place. Both names print `[0. 1.]`. The saved weights are gone.
- FIXED: `best = weights.copy()` owns its numbers. After the step, `weights` is `[0. 1.]` and `best` is still `[1. 2.]`.
- ALSO: with the alias kept but the update written as `weights = weights - 0.5 * gradient`, the subtraction builds a new array and the name `weights` is rebound to it. `best` still refers to the old array, `[1. 2.]`. This version works, but for a fragile reason: it depends on nobody ever changing the update line to `-=`. The copy states the intention; prefer it.

The same failure in PyTorch, where tensor methods that work in place are marked by a trailing underscore. The PyTorch documentation: "Methods which mutate a tensor are marked with an underscore suffix. For example, `torch.FloatTensor.abs_()` computes the absolute value in-place and returns the modified tensor, while `torch.FloatTensor.abs()` computes the result in a new tensor" ([PyTorch 2.15: torch.Tensor](https://docs.pytorch.org/docs/2.15/tensors.html)). The method that makes an independent tensor is `clone`: "Returns a copy of input" ([PyTorch 2.15: torch.clone](https://docs.pytorch.org/docs/2.15/generated/torch.clone.html)). This snippet needs PyTorch, which is installed in this repository's environment.

<!-- run:033-19 -->
```python
import torch

weights = torch.tensor([1.0, 2.0, 3.0])
best = weights
weights.mul_(0.5)
print("BUG   best:", best.tolist(), " weights:", weights.tolist(), " same object:", best is weights)

weights = torch.tensor([1.0, 2.0, 3.0])
best = weights.clone()
weights.mul_(0.5)
print("FIXED best:", best.tolist(), " weights:", weights.tolist(), " same object:", best is weights)

weights = torch.tensor([1.0, 2.0, 3.0])
halved = weights.mul(0.5)
print("mul without underscore: weights:", weights.tolist(), " halved:", halved.tolist())
```
<!-- out:033-19 -->
```text
BUG   best: [0.5, 1.0, 1.5]  weights: [0.5, 1.0, 1.5]  same object: True
FIXED best: [1.0, 2.0, 3.0]  weights: [0.5, 1.0, 1.5]  same object: False
mul without underscore: weights: [1.0, 2.0, 3.0]  halved: [0.5, 1.0, 1.5]
```

- `torch.tensor([1.0, 2.0, 3.0])` builds a tensor from a list. `best = weights` is an alias.
- `weights.mul_(0.5)` multiplies every entry by 0.5 in place: the underscore says so. `best` prints the halved numbers, and `same object` is `True`. `.tolist()` converts a tensor to a plain list for printing.
- With `best = weights.clone()`, the in-place multiplication no longer reaches `best`: it keeps `[1.0, 2.0, 3.0]`.
- `weights.mul(0.5)`, without the underscore, returns a new tensor and leaves `weights` unchanged.

**Common mistake.** Keeping "the best model so far" or "the weights before the update" with a plain assignment. In real training code the weights live in a dictionary obtained from the model, and the optimizer updates the tensors in place at every step, so an aliased snapshot always equals the current weights. The symptom: the "best checkpoint" has exactly the final weights; or a measured "change in the weights" is exactly zero. An exact zero where a small nonzero number is expected is the signature. Notice it by testing identity or shared memory at the moment of saving. The repair is `copy.deepcopy(...)` of the whole dictionary or `.clone()` (PyTorch) or `.copy()` (NumPy) of each array.

**Why a researcher cares.** Each of the following pointers was checked by opening the file.

- *Independent layers need distinct weights.* [code/transformer.py](../../../code/transformer.py) line 166 builds the encoder stack with `[copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)]`, and line 202 does the same for the decoder. It is a list comprehension, so `EncoderLayer(cfg)` is called afresh on every pass. That constructor creates fresh sublayers and weights; `[EncoderLayer(cfg) for _ in range(cfg.n_layers)]` already gives independent layers. The extra `deepcopy` in this expression is redundant. If one prototype is instead built before the comprehension, `[copy.deepcopy(proto) for _ in range(cfg.n_layers)]` gives each layer separate weights with the prototype's initial values. The decoder follows the same rule. Written as `[EncoderLayer(cfg)] * cfg.n_layers`, it would be the bad grid of Idea 7: one layer object referenced `n_layers` times (six by default, line 31 of the file). The stack would apply one set of weights at every level, and no error would be raised. [The line-by-line walk-through, section T0.5](../../../tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md) explains the `import copy` line of that file.
- *Shared parameters are an alias made on purpose.* Lines 286 and 287 of the same file read `self.tgt_embed.lut.weight = self.src_embed.lut.weight` and `self.generator.weight = self.src_embed.lut.weight`. Each is an assignment, so no copy is made: three names now refer to one weight tensor. This is called weight tying. An update to the tensor through any of the three names is seen by all three, which is the intention. [Chapter 9](../../../tutorial/09_build_it_yourself.md) builds the same line (`self.out.weight = self.embed.weight`) and says "Both names now point to the *same* tensor". A researcher who counts parameters must count that tensor once. A `copy.deepcopy` of the whole model keeps the tie, because the memo of Idea 6 reproduces sharing inside a structure; copying each weight tensor one at a time would produce three separate tensors and break it.
- *In place by name.* Line 346 of [code/transformer.py](../../../code/transformer.py) is `true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)`: the trailing underscore marks a method that writes into `true_dist`. Line 63, `scores = scores.masked_fill(~mask, ...)`, has no underscore: it builds a new tensor and rebinds the name. Reading the underscore is the tensor version of asking "mutation or rebinding?"
- *Snapshots of weights need a deep copy.* [NN foundations 4A](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) stores training checkpoints with `checkpoints[step] = copy.deepcopy(model.state_dict())`. The PyTorch documentation of `state_dict` says it returns "a dictionary containing references to the whole state of the module" and adds "The returned object is a shallow copy" ([PyTorch 2.15: torch.nn.Module](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)). Without the `deepcopy`, every stored checkpoint would hold references to the live tensors, and all checkpoints would show the final weights.
- *More tracing practice.* [The Python tracing primer, sections T.11 and T.12](../../../tutorial/00_primer_python_tracing.md) trace list changes and aliasing with the same kind of table used here.

What goes wrong in real research when this is misunderstood: results that cannot be reproduced because data was changed in place by a preprocessing step that was meant to return a new array; an evaluation that silently uses augmented data because the augmentation wrote into the cached originals; an ablation that "has no effect" because the baseline and the variant are one object.

## Dictionaries map keys to values

A **dictionary** associates keys with values: `{"count": 3, "unit": "seconds"}` has two entries. Curly braces contain `key: value` pairs. `{}` creates an empty dictionary, not a set. `record["count"]` retrieves the value for that key; a missing key raises KeyError. Assigning to a key inserts it or replaces its previous value. `record.get("count", 0)` instead returns the default zero if the key is absent. It does not insert the key.

Dictionary membership checks keys. Iterating a dictionary yields keys in insertion order. `items()` supplies `(key, value)` pairs, and `values()` supplies values. Updating an existing key does not move it to the end. If a report needs sorted order, request it explicitly; insertion order may reflect the order of incoming data rather than the order you want to present.

Keys must be **hashable**: they need a stable hash value and equality behavior suitable for lookup. Strings and integers are suitable here. A tuple of immutable numeric values is suitable; a list is not. A tuple containing a list is not hashable merely because its outer container is immutable. A dictionary stores at most one entry for keys that compare equal under its key rules, so mixing keys such as `1` and `True` can collapse meanings you intended to keep separate.

```python
counts = {}
for name in ("red", "blue", "red"):
    counts[name] = counts.get(name, 0) + 1
print(counts["red"])
print("blue" in counts, 2 in counts)
for name in sorted(counts):
    print(name, counts[name])
print(counts.get("green", 0))
print("green" in counts)
```

Expect `2`, `True False`, `blue 1`, `red 2`, `0`, and `False`. `sorted` constructs a sorted list of the supplied keys. The count invariant is that each stored value records occurrences in the processed prefix. The default zero handles a first occurrence without claiming that every possible category already exists.

### Step by step: dictionaries

This part takes the section above one idea at a time: what a dictionary is and how lookup, insertion and replacement work; the counting loop traced pass by pass; what a key must be; the order of a dictionary; and aliasing and shallow copies of dictionaries, which behave exactly as they do for lists.

#### Idea 1: a dictionary answers "what value goes with this key?"

**Say it aloud.** Read `record = {"count": 3, "unit": "seconds"}` as "record is assigned the dictionary with key count mapped to three and key unit mapped to seconds". Read `record["count"]` as "record at key count" or "record sub count", and by meaning as "the value stored under the key count". Read `record["count"] = 4` as "record at key count is assigned four": "store four under the key count, replacing what was there or creating the entry". Read `record.get("rate", 0)` as "record dot get of rate, default zero": "the value under rate if that key is present, otherwise zero". Read `"count" in record` as "count in record": "is count one of the keys?" Do not read `record["count"]` as "record of count" (that sounds like a function call) and do not say "the count-th item": a dictionary has no position numbers.

**How to think about it.** Ask these questions.

1. *What kind of object is this?* "A mapping object maps hashable values to arbitrary objects. Mappings are mutable objects" ([Built-in Types: Mapping Types, dict](https://docs.python.org/3.13/library/stdtypes.html#mapping-types-dict)). A **mapping** is a collection of pairs in which the first member of each pair, the **key**, is used to find the second, the **value**. The tutorial gives the working picture: "It is best to think of a dictionary as a set of *key: value* pairs, with the requirement that the keys are unique (within one dictionary). A pair of braces creates an empty dictionary: `{}`" ([Tutorial: Dictionaries](https://docs.python.org/3.13/tutorial/datastructures.html#dictionaries)).
2. *What goes inside the brackets?* A key, not a position. For a list, `values[0]` means "position zero". For a dictionary, `record[0]` means "the value under a matching key". The key can be `0`, `0.0` or `False`: these compare equal and have the same hash. For example, `{False: "zero"}[0]` returns `"zero"`. It raises `KeyError` if no matching key exists; Idea 3 explains the equal-key rule.
3. *What are the three basic operations and what does each do when the key is absent?* Reading `d[key]`: "Return the item of d with key key. Raises a KeyError if key is not in the map." Writing `d[key] = value`: "Set d[key] to value"; this creates the entry if the key is absent and replaces the value if it is present. Asking `key in d`: "Return True if d has a key key, else False." (All three from the [dict documentation](https://docs.python.org/3.13/library/stdtypes.html#mapping-types-dict).)
4. *What does `get` add?* A read that cannot fail: "Return the value for key if key is in the dictionary, else default. If default is not given, it defaults to None, so that this method never raises a KeyError" ([dict.get](https://docs.python.org/3.13/library/stdtypes.html#dict.get)). It only reads. It never stores the default.
5. *What is fixed and what varies?* Each key appears at most once: that is fixed. The value under a key can be replaced, and keys can be added: that varies. A dictionary is mutable, so every warning about aliases applies to it.
6. *What is the smallest example?* `{}`, with no keys. Every `d[key]` on it raises `KeyError`; every `get(key, 0)` returns 0; every `key in d` is `False`.
7. *What is it not saying?* `key in d` looks only at keys. `3 in {"count": 3}` is `False`: 3 is a value there, not a key.

**By hand, every step.** Trace five lines on a dictionary `D1`.

| After line | Contents of D1 | Value produced by the line |
|---|---|---|
| `record = {"count": 3}` | `{"count": 3}` | — |
| `record["unit"] = "seconds"` | `{"count": 3, "unit": "seconds"}` | — |
| `record["count"] = 4` | `{"count": 4, "unit": "seconds"}` | — |
| `record.get("rate", 0)` | `{"count": 4, "unit": "seconds"}` | `0` |
| `record["rate"]` | `{"count": 4, "unit": "seconds"}` | `KeyError` |

1. Line 1 builds a dictionary with one entry and binds `record` to it.
2. Line 2: the key `"unit"` is absent, so the assignment creates a new entry at the end. (Rule: "Set d[key] to value".)
3. Line 3: the key `"count"` is present, so the assignment replaces its value: 3 becomes 4. The entry keeps its place as the first entry. (The tutorial: "If you store using a key that is already in use, the old value associated with that key is forgotten.")
4. Line 4: the key `"rate"` is absent, so `get` returns the default, 0. The dictionary is not changed: it still has two keys. (Rule: `get` returns; it does not store.)
5. Line 5: the key `"rate"` is still absent, so a plain read raises `KeyError`. The definition: "Raised when a mapping (dictionary) key is not found in the set of existing keys" ([Built-in Exceptions: KeyError](https://docs.python.org/3.13/library/exceptions.html#KeyError)).

**In Python, line by line.**

<!-- run:033-20 -->
```python
record = {"count": 3}
record["unit"] = "seconds"
print(record, len(record))

record["count"] = 4
print(record, len(record))

print(record.get("rate", 0), record.get("count", 0), record.get("rate"))
print("rate" in record, "count" in record, 4 in record)

try:
    print(record["rate"])
except KeyError as error:
    print("record['rate'] fails:", type(error).__name__, "-", error)

print(list(record), list(record.values()), list(record.items()))
```
<!-- out:033-20 -->
```text
{'count': 3, 'unit': 'seconds'} 2
{'count': 4, 'unit': 'seconds'} 2
0 4 None
False True False
record['rate'] fails: KeyError - 'rate'
['count', 'unit'] [4, 'seconds'] [('count', 4), ('unit', 'seconds')]
```

- After the second line the dictionary has two entries and `len(record)` is 2. `len` of a dictionary counts keys.
- `record["count"] = 4` replaces. The length is still 2, and `"count"` is still printed first.
- The three `get` calls: `"rate"` is absent, so the default 0 comes back; `"count"` is present, so its value 4 comes back and the default is ignored; `get("rate")` with no default returns `None`.
- The three membership tests: `"rate"` is still absent after the `get` calls (`False`), which shows `get` did not insert it; `"count"` is a key (`True`); `4` is a value, not a key (`False`).
- The plain read `record["rate"]` raises `KeyError`, and the message is the missing key itself, in quotes.
- `list(record)` is the list of keys. `record.values()` supplies the values and `record.items()` supplies `(key, value)` tuples; `list(...)` collects each into a list for printing.

**Common mistake.** Using `get(key, 0)` when the difference between "absent" and "present with value zero" matters. Suppose `errors = {"run_a": 0}` records that run A finished with zero errors, and run B has not been recorded. `errors.get("run_a", 0)` and `errors.get("run_b", 0)` both return 0, and a report built from them says both runs had zero errors. Nothing fails. Notice it by asking, at every `get` with a default, "is the default a true statement about a missing key?" For a counter it is: an unseen category has been seen zero times. For a measurement it is not. The repair is to test membership first (`if "run_b" in errors:`) or to read with `errors["run_b"]` and let the `KeyError` report the missing run.

#### Idea 2: the counting loop, one pass at a time

**Say it aloud.** Read `counts[name] = counts.get(name, 0) + 1` as "counts at name is assigned counts dot get of name default zero, plus one". By meaning: "look up the old count for this name, or use zero if the name has not been seen; add one; store the new count under the name".

**How to think about it.** The line has a right side and a left side, and they do different jobs. The right side is a read that must not fail on a first occurrence, so it uses `get` with the default 0. The left side is a write, which creates the entry on a first occurrence and replaces it on later ones. The questions: What is true of `counts` before each pass? What is true after? The answer is the loop **invariant** (lesson 032: a statement that is true before and after every pass): *for every name seen so far, `counts[name]` is the number of times it has been seen so far; no other key exists.* If the invariant holds before a pass and the line adds one to exactly the current name's count, it holds after the pass.

**By hand, every step.** Trace the section's loop over `("red", "blue", "red")`.

| Pass | `name` | `counts` before | `counts.get(name, 0)` | plus 1 | `counts` after |
|---|---|---|---|---|---|
| 1 | `"red"` | `{}` | 0 (absent, so the default) | 1 | `{"red": 1}` |
| 2 | `"blue"` | `{"red": 1}` | 0 (absent, so the default) | 1 | `{"red": 1, "blue": 1}` |
| 3 | `"red"` | `{"red": 1, "blue": 1}` | 1 (present) | 2 | `{"red": 2, "blue": 1}` |

1. Before the loop, `counts = {}`. The invariant holds: no name has been seen and no key exists.
2. Pass 1. `name` is `"red"`. Right side: `"red"` is absent, so `get` returns 0; `0 + 1 = 1`. Left side: store 1 under `"red"`, creating the entry.
3. Pass 2. `name` is `"blue"`. Right side: absent, 0; `0 + 1 = 1`. Left side: create the entry `"blue": 1` after the existing entry.
4. Pass 3. `name` is `"red"`. Right side: present with value 1; `1 + 1 = 2`. Left side: replace the value under `"red"` by 2. The entry stays first.
5. After the loop: `{"red": 2, "blue": 1}`.

Check by a different route: the counts must add up to the number of items processed. `2 + 1 = 3`, and the tuple has 3 items. Then predict the section's outputs: `counts["red"]` is 2; `"blue" in counts` is `True` and `2 in counts` is `False` (2 is a value); `sorted(counts)` is `["blue", "red"]` because "b" comes before "r", so the loop prints `blue 1` then `red 2`; `counts.get("green", 0)` is 0; `"green" in counts` is `False`.

**Picture.** Read the four panels left to right. Each panel is the dictionary at one moment: before the loop, then after each pass. A rounded blue box is a key; the arrow leads to its value. The hatched value is the one written in that pass, marked "new" when the entry was created and "+1" when it was replaced. Look at the third panel: the key `'blue'` appears below `'red'`, because it arrived second. Look at the fourth: `'red'` changes to 2 and stays on top. Conclude: one key per distinct name, in order of first arrival, and the values add up to the number of passes.

![Four panels showing the dictionary counts as an empty dictionary, then red mapped to one, then red mapped to one and blue mapped to one, then red mapped to two and blue mapped to one](../../figures/033_dict_counting.png)

**In Python, line by line.**

<!-- run:033-21 -->
```python
counts = {}
for name in ("red", "blue", "red"):
    old = counts.get(name, 0)
    counts[name] = old + 1
    print(f"name {name!r}: old count {old}, new count {counts[name]}, counts = {counts}")

print("total of the values:", sum(counts.values()))
print("insertion order:", list(counts))
print("sorted order:   ", sorted(counts))
for name in sorted(counts):
    print(name, counts[name])
```
<!-- out:033-21 -->
```text
name 'red': old count 0, new count 1, counts = {'red': 1}
name 'blue': old count 0, new count 1, counts = {'red': 1, 'blue': 1}
name 'red': old count 1, new count 2, counts = {'red': 2, 'blue': 1}
total of the values: 3
insertion order: ['red', 'blue']
sorted order:    ['blue', 'red']
blue 1
red 2
```

- `counts = {}` starts empty.
- Inside the loop the section's one line is split in two so the intermediate value can be printed. `old = counts.get(name, 0)` is the read. `counts[name] = old + 1` is the write. The `print` shows one row of the trace table per pass.
- `sum(counts.values())` adds the values: 3, the number of items processed.
- `list(counts)` gives the keys in insertion order: `['red', 'blue']`. `sorted(counts)` builds a new sorted list of the keys: `['blue', 'red']`. The dictionary's own order is not changed by `sorted`.
- The last loop prints the report in sorted order.

#### Idea 3: what can be a key

**Say it aloud.** Say "a key must be hashable". Read `table[(2, 3)]` as "table at key two comma three": "the value stored under the tuple two, three".

**How to think about it.** A dictionary finds a key quickly by computing a number from it, its **hash value**, and using that number to decide where to look. That only works if the number never changes while the key is in the dictionary. The glossary's definition: "An object is *hashable* if it has a hash value which never changes during its lifetime (it needs a `__hash__()` method), and can be compared to other objects (it needs an `__eq__()` method). Hashable objects which compare equal must have the same hash value." And the practical summary: "Most of Python's immutable built-in objects are hashable; mutable containers (such as lists or dictionaries) are not; immutable containers (such as tuples and frozensets) are only hashable if their elements are hashable" ([Glossary: hashable](https://docs.python.org/3.13/glossary.html#term-hashable)). The names with double underscores are the internal methods that implement hashing and `==`; you do not call them yourself.

The questions: Is the key's type immutable? If it is a tuple, is everything inside it hashable too? Could two different keys I intend to keep apart compare equal? The last question has a known trap: "Values that compare equal (such as `1`, `1.0`, and `True`) can be used interchangeably to index the same dictionary entry" ([Built-in Types: Mapping Types, dict](https://docs.python.org/3.13/library/stdtypes.html#mapping-types-dict)). Lesson 031 showed `True == 1`. So `1` and `True` are one key.

**By hand, every step.** Classify five candidate keys.

1. `"red"`: a string. Strings are immutable. Hashable. Allowed.
2. `(2, 3)`: a tuple whose elements are integers. Tuple: immutable container. Elements: hashable. So the tuple is hashable. Allowed.
3. `[2, 3]`: a list. Mutable container. Not hashable. `TypeError`.
4. `(2, [3])`: a tuple, but one element is a list. "Only hashable if their elements are hashable": not hashable. `TypeError`.
5. `1` then `True` then `1.0` stored in turn: `1 == True` and `1 == 1.0`, so all three address one entry. The first store creates the entry with key `1`. The later stores replace its value. One entry remains, with the first key and the last value.

**In Python, line by line.**

<!-- run:033-22 -->
```python
table = {}
table["red"] = 1
table[(2, 3)] = "a tuple of integers is a valid key"
print(table[(2, 3)])

for bad_key in ([2, 3], (2, [3])):
    try:
        table[bad_key] = 0
    except TypeError as error:
        print(f"key {bad_key!r} fails: {type(error).__name__} - {error}")

mixed = {}
mixed[1] = "stored under the integer 1"
mixed[True] = "stored under True"
mixed[1.0] = "stored under the float 1.0"
print(mixed, len(mixed))
```
<!-- out:033-22 -->
```text
a tuple of integers is a valid key
key [2, 3] fails: TypeError - unhashable type: 'list'
key (2, [3]) fails: TypeError - unhashable type: 'list'
{1: 'stored under the float 1.0'} 1
```

- The string and the tuple of integers work as keys.
- The list and the tuple that contains a list both fail with `unhashable type: 'list'`. The message names the type that could not be hashed. For `(2, [3])` it names `list`, the element that caused the failure, not `tuple`.
- `mixed` ends with one entry. Its key prints as `1` (the first key stored) and its value is the last value stored. Three assignments, one entry.

**Common mistake.** Using a list as a key because the data arrived as a list, for example a pair of coordinates `[row, column]`. The error is `TypeError: unhashable type: 'list'`. The repair is to convert at the point of use: `table[tuple(position)]`. The opposite mistake is silent: mixing `True`/`False` and `1`/`0` as keys, which collapses entries. Notice it when a dictionary has fewer entries than the number of distinct things you stored.

#### Idea 4: order, aliases and copies of dictionaries

**Say it aloud.** Say "dictionaries keep insertion order", "updating a value does not move the key", and, for `b = a` on dictionaries, "two names for one dictionary".

**How to think about it.** Two separate facts. First, order: "Dictionaries preserve insertion order. Note that updating a key does not affect the order. Keys added after deletion are inserted at the end" ([Built-in Types: Mapping Types, dict](https://docs.python.org/3.13/library/stdtypes.html#mapping-types-dict)). The order is the order of first arrival. It is not sorted order and not order of importance. Ask: "does my report depend on the order in which data happened to arrive?" If so, call `sorted`.

Second, a dictionary is a mutable object, so the whole of the previous part applies with "dictionary" in place of "list". `b = a` is an alias. `a.copy()` is "a shallow copy of the dictionary" ([dict.copy](https://docs.python.org/3.13/library/stdtypes.html#dict.copy)): a new dictionary whose values are the same objects. If the values are lists, they are shared. For the dictionary of numerical lists below, `copy.deepcopy(a)` rebuilds the dictionary and its lists; immutable items can still be shared.

**By hand, every step.** Trace a dictionary whose values are lists. `D1` and `D2` label dictionaries; `L1` and `L2` label lists.

| After line | `runs` | `snapshot` | D1 holds | D2 holds | L1 is | L2 is |
|---|---|---|---|---|---|---|
| `runs = {"a": [0.9]}` | D1 | — | `{"a": L1}` | — | `[0.9]` | — |
| `snapshot = runs.copy()` | D1 | D2 | `{"a": L1}` | `{"a": L1}` | `[0.9]` | — |
| `runs["a"].append(0.8)` | D1 | D2 | `{"a": L1}` | `{"a": L1}` | `[0.9, 0.8]` | — |
| `runs["b"] = [0.5]` | D1 | D2 | `{"a": L1, "b": L2}` | `{"a": L1}` | `[0.9, 0.8]` | `[0.5]` |

1. Line 1 builds the list L1 and the dictionary D1 whose key `"a"` refers to L1.
2. Line 2 builds a new dictionary D2 with the same key referring to the same list L1. (Shallow copy.)
3. Line 3 reads `runs["a"]`, which is L1, and appends to it. D2's key `"a"` refers to L1 too, so `snapshot["a"]` shows the new number. (Mutation of a shared value.)
4. Line 4 builds list L2 holding `[0.5]` and adds the key `"b"` referring to it in D1 only. D2 still has one key. (Mutation of the outer dictionary, which is not shared.)

The pattern is the one seen with nested lists: outer changes are isolated by a shallow copy; inner changes leak.

**In Python, line by line.**

<!-- run:033-23 -->
```python
import copy

order = {"zeta": 1, "alpha": 2}
order["zeta"] = 10
order["mid"] = 3
print(list(order), sorted(order))

runs = {"a": [0.9]}
snapshot = runs.copy()
runs["a"].append(0.8)
runs["b"] = [0.5]
print("BUG   runs:", runs)
print("      snapshot:", snapshot, " inner list shared:", snapshot["a"] is runs["a"])

runs = {"a": [0.9]}
snapshot = copy.deepcopy(runs)
runs["a"].append(0.8)
runs["b"] = [0.5]
print("FIXED runs:", runs)
print("      snapshot:", snapshot, " inner list shared:", snapshot["a"] is runs["a"])
```
<!-- out:033-23 -->
```text
['zeta', 'alpha', 'mid'] ['alpha', 'mid', 'zeta']
BUG   runs: {'a': [0.9, 0.8], 'b': [0.5]}
      snapshot: {'a': [0.9, 0.8]}  inner list shared: True
FIXED runs: {'a': [0.9, 0.8], 'b': [0.5]}
      snapshot: {'a': [0.9]}  inner list shared: False
```

- `order["zeta"] = 10` replaces a value; `"zeta"` stays first. `order["mid"] = 3` adds a key at the end. `list(order)` is `['zeta', 'alpha', 'mid']`: arrival order. `sorted(order)` is alphabetical.
- BUG: after a shallow copy, appending to the list under `"a"` shows up in the snapshot (`[0.9, 0.8]`), while the new key `"b"` does not. The inner list is shared: `True`.
- FIXED: after a deep copy, the snapshot keeps `[0.9]`. The inner list is not shared: `False`.

**Why a researcher cares.** Dictionaries hold almost every piece of bookkeeping in an experiment: a configuration is a dictionary of settings, a metrics log is a dictionary from a metric's name to a list of values, a vocabulary is a dictionary from a token's text to its integer id, and a model's saved weights are a dictionary from a parameter's name to a tensor. Each of the ideas above has a research form. A missing key read with a default produces a number that looks like a measurement (Idea 1). A counting loop is how token frequencies are computed before a vocabulary is built; [the tokenizer build, part 3](../../../tutorial/00_tokenizer_build_3_pairs_and_replacement.md) counts adjacent pairs of token ids, and the key for a pair is a tuple, because a list cannot be a key (Ideas 2 and 3). A report printed in insertion order changes when the data arrives in a different order, which makes two runs look different when they are not (Idea 4). And a "copy" of a configuration made with `.copy()` shares every nested list, so changing a nested setting for one experiment changes it for all of them. [The Python tracing primer, section T.13](../../../tutorial/00_primer_python_tracing.md) has more dictionary traces.

## Sets describe membership without positions

A **set** stores distinct hashable elements without a positional ordering contract. `{1, 2, 2}` contains two distinct integer values. The empty set is `set()`. The operators `|`, `&`, and `-` compute union, intersection, and difference. Membership `in` asks whether an equal element belongs. Sets have no first element you may select by index zero; use a list when order or duplicates matter.

```python
observed = {"r3", "r1", "r1"}
expected = {"r1", "r2", "r3"}
print(len(observed))
print(sorted(observed & expected))
print(sorted(expected - observed))
print(sorted(observed | expected))
```

Expect `2`, `['r1', 'r3']`, `['r2']`, and `['r1', 'r2', 'r3']`. Sorting gives deterministic display order. Converting records to a set of IDs can identify unique IDs but cannot prove duplicated IDs had equal contents. Keep the original records until your validation policy has decided what duplicates mean.

### Step by step: sets

This part takes the section above one idea at a time: what a set keeps and what it throws away, the three operators worked by hand, and the ways a set fails.

#### Idea 1: a set keeps membership and forgets order and repeats

**Say it aloud.** Read `observed = {"r3", "r1", "r1"}` symbol by symbol as "observed is assigned the set literal r three, r one, r one". By meaning: "build a set from these three written items; the repeated one counts once, leaving the members r three and r one". Read `"r2" in observed` as "r two in observed": "is r two a member?" Read `set()` as "the empty set" or "set, called with nothing". Do not read `{}` as "the empty set": it is the empty dictionary.

**How to think about it.** Ask these questions.

1. *What kind of object is this?* "A set object is an unordered collection of distinct hashable objects. Common uses include membership testing, removing duplicates from a sequence, and computing mathematical operations such as intersection, union, difference, and symmetric difference" ([Built-in Types: Set Types](https://docs.python.org/3.13/library/stdtypes.html#set-types-set-frozenset)). **Distinct** means no member occurs twice. **Unordered** means there is no first or second member.
2. *What question does it answer?* One question: "is this value a member?" It does not answer "how many times did this value occur?" or "which came first?"
3. *What can be a member?* The same things that can be dictionary keys: hashable objects (the previous part). A set of lists is an error.
4. *What does it lose?* Multiplicity (how many times each value occurred) and order. The documentation: "Being an unordered collection, sets do not record element position or order of insertion. Accordingly, sets do not support indexing, slicing, or other sequence-like behavior" (same page).
5. *Is it mutable?* Yes: "The `set` type is mutable — the contents can be changed using methods like `add()` and `remove()`" (same page). So `b = a` on sets is an alias, and `a.copy()` is "a shallow copy of the set".
6. *What is the smallest example?* `set()`, with no members. The tutorial warns about its spelling: "to create an empty set you have to use `set()`, not `{}`; the latter creates an empty dictionary" ([Tutorial: Sets](https://docs.python.org/3.13/tutorial/datastructures.html#sets)).

**By hand, every step.** Build the set `{"r3", "r1", "r1"}` and find its length.

1. Start with no members.
2. Take `"r3"`. It is not a member yet. Add it. Members: r3.
3. Take `"r1"`. Not a member yet. Add it. Members: r3, r1.
4. Take the second `"r1"`. It is equal to a member already present. Do nothing. Members: r3, r1. (Rule: members are distinct.)
5. Count the members: 2. So `len(observed)` is 2, although three items were written.

**In Python, line by line.**

<!-- run:033-24 -->
```python
observed = {"r3", "r1", "r1"}
print(len(observed), sorted(observed))
print("r1" in observed, "r2" in observed)

print(type({}).__name__, type(set()).__name__, len(set()))

records = ["r1", "r1", "r2"]
unique = set(records)
print(len(records), len(unique), sorted(unique))

for bad_action in ("index", "list member"):
    try:
        if bad_action == "index":
            print(observed[0])
        else:
            print({[1, 2]})
    except TypeError as error:
        print(f"{bad_action} fails: {type(error).__name__} - {error}")
```
<!-- out:033-24 -->
```text
2 ['r1', 'r3']
True False
dict set 0
3 2 ['r1', 'r2']
index fails: TypeError - 'set' object is not subscriptable
list member fails: TypeError - unhashable type: 'list'
```

- `len(observed)` is 2. `sorted(observed)` builds a sorted list of the members for display. Every `print` of a set in this lesson goes through `sorted`, because the order in which a set of strings prints is not something to rely on.
- The two membership tests print `True False`.
- `type({})` is `dict`; `type(set())` is `set`; the empty set has length 0.
- `set(records)` builds a set from a list. The list has 3 items and the set has 2 members: the repeat of `"r1"` is gone, and nothing in the set records that it was ever there.
- `observed[0]` fails: `'set' object is not subscriptable`. **Subscriptable** means "supports square brackets". A set has no positions. `{[1, 2]}` fails with `unhashable type: 'list'`: a list cannot be a member.

#### Idea 2: union, intersection and difference

**Say it aloud.** Read `observed | expected` as "observed union expected": "everything that is in at least one of them". Read `observed & expected` as "observed intersect expected": "everything that is in both". Read `expected - observed` as "expected minus observed" or "expected without observed": "everything in expected that is not in observed". The order matters for the difference: `observed - expected` is a different set. Keep the operator names distinct: `or` and `and` are Boolean operations, not set union and intersection. With these nonempty sets, `observed or expected` returns `observed`, while `observed and expected` returns `expected`. Snippet 033-25 compares the results.

**How to think about it.** Each operator builds a new set and leaves both inputs unchanged. The documentation of the three: union, "Return a new set with elements from the set and all others"; intersection, "Return a new set with elements common to the set and all others"; difference, "Return a new set with elements in the set that are not in the others" ([Built-in Types: Set Types](https://docs.python.org/3.13/library/stdtypes.html#set-types-set-frozenset)). To decide membership in a result, take each candidate value and ask two yes-or-no questions: "is it in the left set?" and "is it in the right set?" Union needs at least one yes. Intersection needs two. Difference needs yes for the left and no for the right. In the notation of mathematics these are `A ∪ B`, `A ∩ B` and `A \ B` (also written `A − B`).

**By hand, every step.** Use the section's sets: observed = {r1, r3}, expected = {r1, r2, r3}. List every value that occurs anywhere and answer the two questions for each.

| Value | In observed? | In expected? | In `observed & expected`? | In `expected - observed`? | In `observed - expected`? | In `observed \| expected`? |
|---|---|---|---|---|---|---|
| r1 | yes | yes | yes | no | no | yes |
| r2 | no | yes | no | yes | no | yes |
| r3 | yes | yes | yes | no | no | yes |

1. Intersection: keep the rows with yes and yes: r1, r3.
2. `expected - observed`: keep the rows with expected yes and observed no: r2. These are the IDs that were expected and not observed.
3. `observed - expected`: keep the rows with observed yes and expected no: none. The result is the empty set. No unexpected ID was observed.
4. Union: keep the rows with at least one yes: r1, r2, r3.

Check by a different route, counting: for any two sets, the size of the union equals the size of the first plus the size of the second minus the size of the intersection, because the members in both are counted twice by the sum. `2 + 3 - 2 = 3`, and the union has 3 members. The check agrees.

**In Python, line by line.**

<!-- run:033-25 -->
```python
observed = {"r3", "r1", "r1"}
expected = {"r1", "r2", "r3"}

both = observed & expected
missing = expected - observed
unexpected = observed - expected
either = observed | expected

print("both:      ", sorted(both))
print("missing:   ", sorted(missing))
print("unexpected:", sorted(unexpected), " is the empty set:", unexpected == set())
print("either:    ", sorted(either))
print("size check:", len(either), "=", len(observed), "+", len(expected), "-", len(both))
print("inputs unchanged:", sorted(observed), sorted(expected))

seen = set()
alias = seen
seen.add("r1")
print("alias sees the add:", sorted(alias), " same object:", alias is seen)

print("union:", sorted(observed | expected), "Boolean or:", sorted(observed or expected))
print("intersection:", sorted(observed & expected), "Boolean and:", sorted(observed and expected))
```
<!-- out:033-25 -->
```text
both:       ['r1', 'r3']
missing:    ['r2']
unexpected: []  is the empty set: True
either:     ['r1', 'r2', 'r3']
size check: 3 = 2 + 3 - 2
inputs unchanged: ['r1', 'r3'] ['r1', 'r2', 'r3']
alias sees the add: ['r1']  same object: True
union: ['r1', 'r2', 'r3'] Boolean or: ['r1', 'r3']
intersection: ['r1', 'r3'] Boolean and: ['r1', 'r2', 'r3']
```

- The four operator lines each build a new set and bind a name to it.
- The first four `print` lines confirm the hand table: `['r1', 'r3']`, `['r2']`, `[]` and `['r1', 'r2', 'r3']`. An empty set prints as `[]` here because `sorted` returns a list; the comparison `unexpected == set()` confirms it is the empty set.
- The size check prints `3 = 2 + 3 - 2`.
- The inputs are unchanged by the operators.
- The `seen` and `alias` block shows that a set is mutable and that assignment makes an alias: `seen.add("r1")` changes the one set, and `alias` shows the new member. A "set of IDs already seen" that is passed around a program is one shared object.

**Common mistake.** Converting records to a set to "remove duplicates" before deciding what a duplicate means. `set(["r1", "r1", "r2"])` has two members. If the two `r1` records held different measurements, one of them has been discarded without a trace, and if they were two legitimate observations, the count is now wrong. Notice it by comparing `len(records)` with `len(set(records))` before discarding anything: a difference means repeats exist, and the next step is to look at them. The repair is to count first (the dictionary loop of the previous part gives the multiplicity of each ID) and to apply an explicit rule for repeats.

**Why a researcher cares.** The standard check for contamination between a training set and a test set is a set intersection: collect the IDs (or the hashed contents) of the training examples and of the test examples, and compute `train_ids & test_ids`. An empty result shows that no compared ID or content hash occurs in both collections. To use IDs to exclude repeated examples, every copy of an example must have the same ID. Two records with different IDs can still contain the same text. A content hash is a value computed from the content; it can detect identical content only if every copy is represented and hashed in the same way. These checks do not rule out all other forms of contamination, such as differently worded versions of the same example. The same pair of differences used above, `expected - observed` and `observed - expected`, is how an evaluation harness reports which test items produced no prediction and which predictions belong to no test item. Two cautions carry over to research. A set cannot be a source of reproducible order: iterate over `sorted(ids)` when the order of processing can affect a result, for example when examples are assigned to batches. And a set built from floating-point values treats values as equal only when they are exactly equal, so two measurements that differ in the last digit are two members.

## Mental model

Use a list or tuple for positions, a dictionary for named associations, and a set for membership. Draw nested objects separately when checking sharing. The “box containing data” metaphor fails when it hides the difference between copying an outer collection and sharing its inner objects. A list shaped like a numerical table can still contain wrong units or ragged rows; shape and scientific validity are further contracts.

## Speaking the language

Read `rows[0][1]` as “select row zero, then element one of that row.” Read `counts[key] = counts.get(key, 0) + 1` as “look up the old count or use zero, add one, and store the new count.” Say “shared inner list” when outer containers are distinct but refer to the same row.

## Translation practice

Translate “IDs expected but not observed” to mathematical set difference and Python `expected - observed`. Repair “b equals a, so b is a separate copy”: `b = a` creates an alias; a copying operation must be explicit. Decide whether order and repeated observations matter before translating records into a set.

## Exercises

1. For `[4, 6, 8, 10]`, give indices zero and −2, slice `[1:3]`, and slice `[::2]`.
2. Explain the difference between `(5)` and `(5,)`. Which has a length of one?
3. After `a=[1,2]`, `b=a`, and `b.append(3)`, what does a contain? What if b was instead created by `a.copy()`?
4. Can the contents of the list inside `packet=([1], "tag")` change? Can the first reference in packet be replaced by ordinary tuple item assignment?
5. Explain the result of modifying one row in `[[0]*3]*2`, and construct two independent three-element rows.
6. A dictionary is `{"a": 0}`. Distinguish an absent key b from the present key a. Why can `get(key, 0)` intentionally hide this distinction?
7. When would converting `["r1", "r1", "r2"]` to a set lose essential information?
8. Translate “squares of nonnegative entries” for values `(−2,0,3)` into a list comprehension and predict the result. A filtering comprehension places `if condition` after its for clause.

## Worked solutions

1. Four, eight, `[6, 8]`, and `[4, 8]`. Slices exclude their stop and operate on positions, not on numeric intervals between element values.
2. `(5)` is an integer in grouping parentheses. `(5,)` is a one-element tuple; the comma creates the tuple structure.
3. With aliasing, a contains `[1,2,3]`. With a shallow copy of this flat integer list, appending changes only b, leaving a as `[1,2]`.
4. `packet[0].append(2)` can change the contained list to `[1,2]`. Replacing `packet[0]` is forbidden because the tuple's own references are immutable.
5. Both displayed rows change because there is one row object referenced twice. `[[0] * 3 for unused in range(2)]` creates each row separately.
6. `"a" in record` is true and `"b" in record` is false. Both get calls with default zero return zero, so use membership when existence itself carries meaning.
7. A set loses multiplicity and sequence order. It is unsuitable if repeated records are observations to count or if arrival order affects the experiment.
8. `[value**2 for value in (-2, 0, 3) if value >= 0]` gives `[0,9]`. The condition is checked on the original value before its square is appended.

## Checkpoint

Choose representations for ordered measurement rows, a map from record ID to one validated record, and a collection of IDs already seen. Explain what each choice preserves and loses. Then draw the objects in a two-row nested list before and after shallow copying it and mutating the first inner row. Demonstrate an independent-row construction and explain why passing a shape check alone would not validate measurement units.

[Previous lesson](032_control_flow_and_invariants.md) · [Next lesson](034_functions_scope_and_contracts.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a list, tuple, dictionary, set, array or tensor is assigned, passed along, changed or "saved".

1. **How many objects are there?** For lists, count the places where a new list is built (a list literal, a slice, `list(...)`, `.copy()`, `+`, a comprehension). For other types, check the operation: an immutable result may reuse an object, and an array slice shares its data. A bare name on the right of `=` builds nothing.
2. **Which names refer to which object?** Draw a tag for every name and a box for every object. If you cannot draw it, you do not yet know what the code does.
3. **Did this line change an object or move a name?** A bare name on the left of `=` moves the name. Brackets on the left, a mutating method, or `+=` on a mutable object changes the object.
4. **Is the shared object mutable?** Shared numbers, strings and tuples of numbers can never surprise you. Shared lists, dictionaries, sets, arrays and tensors can.
5. **How deep is the structure, and which level does the copy duplicate?** For a list, `.copy()`, `[:]` and `list(...)` duplicate the outer list only. A dictionary's `.copy()` also leaves its values shared. Check array copies separately; an array slice is a view.
6. **For an array: does it own its numbers?** A slice is a view. Test with `np.shares_memory`.
7. **What did the call return?** Built-in container methods that only modify, such as `append` and `sort`, return `None`; `pop` also mutates but returns the removed item. PyTorch in-place tensor methods return the modified tensor. `sorted` returns a new list and leaves its input alone.
8. **What does the container keep and what does it lose?** A list keeps order and repeats. A dictionary keeps one value per key, in order of first arrival. A set keeps membership only.
9. **How do I confirm it?** `a is b` for identity, `a == b` for equal values, a write followed by a print for sharing. An exact match between two things that should differ is the signature of an alias.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **A stack of independent layers.** [code/transformer.py](../../../code/transformer.py), lines 166 and 202: `[copy.deepcopy(EncoderLayer(cfg)) for _ in range(cfg.n_layers)]`. The constructor is called inside the comprehension, so each pass already creates fresh weights. The deep copy is redundant here; it is useful when each pass copies one existing prototype instead.
- **One tensor under three names.** [code/transformer.py](../../../code/transformer.py), lines 286 and 287: `self.tgt_embed.lut.weight = self.src_embed.lut.weight` and `self.generator.weight = self.src_embed.lut.weight`. Assignment makes an alias, and here the alias is the design: the two embedding tables and the output layer share one weight matrix.
- **In place, marked by an underscore.** [code/transformer.py](../../../code/transformer.py), line 346: `true_dist.scatter_(1, target.unsqueeze(1), 1.0 - eps)` writes into an existing tensor. Line 63, `scores = scores.masked_fill(~mask, ...)`, builds a new tensor and rebinds the name.
- **A shape unpacked from a tuple.** [code/transformer.py](../../../code/transformer.py), line 97: `B, T, _ = x.shape`.
- **Shifted slices for input and target.** [code/17_efficient_attention.py](../../../code/17_efficient_attention.py), line 592: `x, y = full[:, :-1], full[:, 1:]`.
- **A dictionary of counts with tuple keys.** [The tokenizer build, part 3](../../../tutorial/00_tokenizer_build_3_pairs_and_replacement.md) counts adjacent pairs with `counts.get(pair, 0)`, the counting line of this lesson, where `pair` is a tuple of two token ids.
- **Checkpoints kept in memory.** [NN foundations 4A](../../../tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md): `checkpoints[step] = copy.deepcopy(model.state_dict())`, with the explanation that without `deepcopy` the stored entry keeps changing as training goes on.
- **Weight tying explained as two names.** [Chapter 9](../../../tutorial/09_build_it_yourself.md): `self.out.weight = self.embed.weight`.
- **Trace tables for lists, aliases and dictionaries.** [The Python tracing primer](../../../tutorial/00_primer_python_tracing.md), sections T.11, T.12 and T.13.

### A small investigation

**Question.** Which ways of "changing a list" keep the same list object, and which build a new one? The answer decides whether a second name for the list sees the change.

**Prediction, written before running.** The rule from this lesson is: a mutating list method call (such as `append`, `extend`, `sort` or `reverse`), an item or slice assignment, and an augmented assignment (`+=`, `*=`) change the existing list; an assignment of a newly built list to the bare name creates a new object. So the eight operations `append`, `extend`, `sort`, `reverse`, `a[0] = 9`, `a[:] = [9]`, `a += [4]` and `a *= 2` should keep the object, and the six operations `a = a + [4]`, `a = a * 2`, `a = sorted(a)`, `a = a[:]`, `a = list(a)` and `a = a.copy()` should give a new object. The least certain predictions are `a *= 2` (does repetition work in place like `+=`?) and `a[:] = [9]` (an assignment whose left side is a full slice, a form this lesson has not used: it replaces the whole contents of the existing list).

`a.extend([4, 5])` appends each supplied item to `a`, one after another. It produces `[3, 1, 2, 4, 5]`. By contrast, `a.append([4, 5])` appends the list itself as one nested item, producing `[3, 1, 2, [4, 5]]`. The [list-method reference](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists), opened 2026-12-08, defines `extend` as "appending all the items from the iterable".

**Method.** For each operation: build `a = [3, 1, 2]`, bind a second name `watch = a`, apply the operation, and print `a is watch`. `True` means the object was kept, and then `watch` must show the same contents as `a`.

**Criterion, decided before running.** The prediction is confirmed only if all fourteen results match: eight `True`, then six `False`. One mismatch refutes the rule as stated.

<!-- run:033-26 -->
```python
print("predicted to KEEP the object (True expected):")

a = [3, 1, 2]; watch = a; a.append(4)
print("  a.append(4)   ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a.extend([4, 5])
print("  a.extend(...) ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a.sort()
print("  a.sort()      ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a.reverse()
print("  a.reverse()   ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a[0] = 9
print("  a[0] = 9      ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a[:] = [9]
print("  a[:] = [9]    ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a += [4]
print("  a += [4]      ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a *= 2
print("  a *= 2        ", a is watch, a, watch)

print("predicted to BUILD a new object (False expected):")

a = [3, 1, 2]; watch = a; a = a + [4]
print("  a = a + [4]   ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a = a * 2
print("  a = a * 2     ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a = sorted(a)
print("  a = sorted(a) ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a = a[:]
print("  a = a[:]      ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a = list(a)
print("  a = list(a)   ", a is watch, a, watch)
a = [3, 1, 2]; watch = a; a = a.copy()
print("  a = a.copy()  ", a is watch, a, watch)
```
<!-- out:033-26 -->
```text
predicted to KEEP the object (True expected):
  a.append(4)    True [3, 1, 2, 4] [3, 1, 2, 4]
  a.extend(...)  True [3, 1, 2, 4, 5] [3, 1, 2, 4, 5]
  a.sort()       True [1, 2, 3] [1, 2, 3]
  a.reverse()    True [2, 1, 3] [2, 1, 3]
  a[0] = 9       True [9, 1, 2] [9, 1, 2]
  a[:] = [9]     True [9] [9]
  a += [4]       True [3, 1, 2, 4] [3, 1, 2, 4]
  a *= 2         True [3, 1, 2, 3, 1, 2] [3, 1, 2, 3, 1, 2]
predicted to BUILD a new object (False expected):
  a = a + [4]    False [3, 1, 2, 4] [3, 1, 2]
  a = a * 2      False [3, 1, 2, 3, 1, 2] [3, 1, 2]
  a = sorted(a)  False [1, 2, 3] [3, 1, 2]
  a = a[:]       False [3, 1, 2] [3, 1, 2]
  a = list(a)    False [3, 1, 2] [3, 1, 2]
  a = a.copy()   False [3, 1, 2] [3, 1, 2]
```

A semicolon lets several short statements share one line; it is used here so that each experiment is one line of setup and one line of output.

**Result.** All fourteen match: eight `True` followed by six `False`. In the first group `watch` always prints the same contents as `a`, including for the two uncertain cases: `a *= 2` doubled the existing list in place, and `a[:] = [9]` replaced the contents of the existing list. In the second group `watch` always prints the original `[3, 1, 2]`, whatever `a` became.

**What would have changed my mind.** A `False` for `a *= 2` would have shown that "augmented assignment works in place on lists" holds for `+=` and not for `*=`, and the rule would have needed an exception. A `True` in the second group would have shown that Python sometimes reuses the old list when asked for a new one, and then "count the places where an object is built" would not be a safe method. What the investigation does not show: other types. A tuple supports `+=` and `*=` too, and neither can mutate its positions. A different resulting value requires a different object; an unchanged value, as with `t += ()` or `t *= 1`, may reuse the same tuple. The rule is about mutable lists; test each new type before trusting the rule on it.

### Say it in one minute

"A name in Python refers to an object; it does not contain it. Assignment to a bare name moves the name and never copies anything, so `b = a` gives one list two names. A list, a dictionary and a set are mutable: a method such as append, an item assignment or a plus-equals changes the object itself, and every name that refers to it sees the change. Append and sort return None, so I do not assign their results. Pop removes and returns an item; tensor methods such as mul-underscore mutate and return the tensor. I check the return value of each method. If I need an independent list I build one: dot copy, a full slice or list of it gives a shallow copy, which is a new outer list whose items are the same objects. That is enough for a flat list of numbers. For a list of lists the rows are still shared, so I use copy dot deepcopy, or a comprehension that copies each row. I never build a grid by multiplying a row, because that repeats one row object. A tuple fixes which objects it holds and does not freeze them. A dictionary maps hashable keys to values and keeps the order of first arrival; a set keeps membership only. In NumPy and PyTorch the same rules hold and two more: a slice of an array is a view on the same numbers, and plus-equals or a method ending in an underscore writes in place. I test identity with `is`, and for arrays I test shared memory."

## More practice, fully worked

Work each problem on paper before reading its solution. For every problem that has code, draw the names and the objects.

### Problem 1 (routine, by hand)

For `data = [5, 8, 13, 21, 34, 55]`, find `data[-2]`, `data[1:4]`, `data[::3]`, `data[4:1:-1]`, `data[10:]`, `len(data[2:5])`, and the two pieces `data[:-3]` and `data[-3:]`.

**Worked solution.**

1. Number the positions: 5 is index 0, 8 is 1, 13 is 2, 21 is 3, 34 is 4, 55 is 5. The length is 6.
2. `data[-2]`: substitute `6 + (-2) = 4`. Index 4 holds 34. (Rule for a negative index.)
3. `data[1:4]`: the indexes `k` with `1 <= k < 4` are 1, 2, 3. Items: `[8, 13, 21]`. Count check: `4 - 1 = 3` items.
4. `data[::3]`: positive step, so start 0 and stop 6. Indexes 0, 3; the next, 6, is not less than 6. Items: `[5, 21]`.
5. `data[4:1:-1]`: begin at index 4 and move left by 1, stopping before index 1. Indexes 4, 3, 2. Items: `[34, 21, 13]`.
6. `data[10:]`: the start 10 is greater than the length, so use 6. The stop is omitted, so use 6. `6 >= 6`, so the slice is empty: `[]`. No error.
7. `len(data[2:5])`: `5 - 2 = 3`.
8. `data[:-3]`: the stop -3 becomes `6 - 3 = 3`, so this is `data[0:3]`: `[5, 8, 13]`. `data[-3:]`: the start becomes 3, so this is `data[3:6]`: `[21, 34, 55]`.

Check by a different route: the two pieces of step 8 split the list at post 3, so joined in order they must give back all six items: `[5, 8, 13] + [21, 34, 55]` is the original. Then confirm every answer by running it.

<!-- run:033-31 -->
```python
data = [5, 8, 13, 21, 34, 55]
print(data[-2], data[1:4], data[::3], data[4:1:-1], data[10:], len(data[2:5]))
print(data[:-3], data[-3:], data[:-3] + data[-3:] == data)
```
<!-- out:033-31 -->
```text
34 [8, 13, 21] [5, 21] [34, 21, 13] [] 3
[5, 8, 13] [21, 34, 55] True
```

### Problem 2 (by hand, a full trace)

Trace these six lines. Give the final value of `a`, `b` and `c`, and the results of `a is b` and `b is c`.

```text
a = [1, 2]
b = a
c = a[:]
b.append(3)
c.append(4)
a = a + [5]
```

**Worked solution.**

| After line | `a` | `b` | `c` | L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| `a = [1, 2]` | L1 | — | — | `[1, 2]` | — | — |
| `b = a` | L1 | L1 | — | `[1, 2]` | — | — |
| `c = a[:]` | L1 | L1 | L2 | `[1, 2]` | `[1, 2]` | — |
| `b.append(3)` | L1 | L1 | L2 | `[1, 2, 3]` | `[1, 2]` | — |
| `c.append(4)` | L1 | L1 | L2 | `[1, 2, 3]` | `[1, 2, 4]` | — |
| `a = a + [5]` | L3 | L1 | L2 | `[1, 2, 3]` | `[1, 2, 4]` | `[1, 2, 3, 5]` |

1. Line 1 builds L1. Line 2 gives it a second name: no new list. (Assignment does not copy.)
2. Line 3: a full slice builds a new list L2 with the same items. (A slice of a list is a new list.)
3. Line 4: `b` refers to L1, so the append changes L1 to `[1, 2, 3]`. `a` also refers to L1 at this moment.
4. Line 5: `c` refers to L2, so the append changes L2 to `[1, 2, 4]`.
5. Line 6: the right side reads L1, which is `[1, 2, 3]`, and concatenation builds a new list L3 = `[1, 2, 3, 5]`. The bare name `a` is rebound to L3. `b` still refers to L1.
6. Final values: `a` is `[1, 2, 3, 5]`, `b` is `[1, 2, 3]`, `c` is `[1, 2, 4]`. `a is b`: L3 against L1, `False`. `b is c`: L1 against L2, `False`.

The step most often missed is 5: the 3 appended through `b` is in `a`'s final value, because at line 6 the right side read the list that `b` had changed.

### Problem 3 (find and repair the error)

This program should count, for a classifier with 3 classes, how often true class `t` was predicted as class `p`. The pairs are `(true, predicted)`. Its output is wrong. Find the error, explain the output, and repair it.

```text
table = [[0] * 3] * 3
for true_class, predicted in [(0, 0), (1, 1), (2, 1), (2, 2)]:
    table[true_class][predicted] += 1
```

**Worked solution.**

1. Count the row objects. `[0] * 3` is evaluated once, so one row exists. `[row] * 3` repeats the reference: `table` has three positions that refer to one row. (Idea 7.)
2. Trace the loop. Every `table[true_class]` is the same row, whatever `true_class` is. So the four pairs add 1 to that row's positions 0, 1, 1 and 2. The row ends as `[1, 2, 1]`.
3. Printing `table` shows the one row three times: `[[1, 2, 1], [1, 2, 1], [1, 2, 1]]`. The total of all entries is 12, although only 4 pairs were counted. A total that is a multiple of the true count is a quick sign of a repeated row.
4. Repair: `table = [[0] * 3 for unused in range(3)]`. Now each pair changes its own row.
5. Expected correct table: row 0 gets the pair (0, 0): `[1, 0, 0]`. Row 1 gets (1, 1): `[0, 1, 0]`. Row 2 gets (2, 1) and (2, 2): `[0, 1, 1]`. Total 4.

`sum(sum(row) for row in table)` uses a generator expression. Read it as "for each row in table, supply its sum; then add those row sums". The inner `sum` totals one row. The outer `sum` consumes those totals one at a time, so no intermediate list or square brackets are needed.

<!-- run:033-27 -->
```python
pairs = [(0, 0), (1, 1), (2, 1), (2, 2)]

table = [[0] * 3] * 3
for true_class, predicted in pairs:
    table[true_class][predicted] += 1
print("BUG  ", table, " total:", sum(sum(row) for row in table), " rows are one object:", table[0] is table[2])

table = [[0] * 3 for unused in range(3)]
for true_class, predicted in pairs:
    table[true_class][predicted] += 1
print("FIXED", table, " total:", sum(sum(row) for row in table), " rows are one object:", table[0] is table[2])
```
<!-- out:033-27 -->
```text
BUG   [[1, 2, 1], [1, 2, 1], [1, 2, 1]]  total: 12  rows are one object: True
FIXED [[1, 0, 0], [0, 1, 0], [0, 1, 1]]  total: 4  rows are one object: False
```

The loop header `for true_class, predicted in pairs:` unpacks each tuple of the list into two names on every pass. `sum(sum(row) for row in table)` adds the row totals. The run confirms steps 3 and 5.

### Problem 4 (explain aloud)

Without writing, explain to a colleague the difference between `b = a`, `b = a.copy()` and `b = copy.deepcopy(a)` when `a = [[1], [2]]`. Say what `b[0].append(9)` and `b.append([3])` do to `a` in each case. Speak for about forty seconds. Then compare with the model answer.

**Model answer.** "With `b = a` there is one outer list and two names for it. Nothing is copied. Anything I do through `b`, to the outer list or to a row, I am doing to `a`, so both the appended nine and the appended row show in `a`. With `b = a.copy()` I get a new outer list, but its two positions refer to the same two row objects as `a`'s positions. That is a shallow copy. Appending a row to `b` changes only `b`'s outer list, so `a` does not see it. Appending nine to `b[0]` changes a row object that `a` also holds, so `a` does see it. With `b = copy.deepcopy(a)` I get a new outer list and new rows. Nothing mutable is shared, so neither change shows in `a`. I can tell the three apart without changing anything by testing `b is a` and `b[0] is a[0]`: true and true for the alias, false and true for the shallow copy, false and false for the deep copy."

Check your spoken answer against five points: it said how many outer lists exist in each case; it said whether the rows are shared; it gave the effect of both operations in each case; it used the words alias, shallow and deep correctly; it named the two `is` tests.

### Problem 5 (coding)

Write a program that rescales every row of a table so that the row's largest entry becomes 1.0, stores the result in a new table, and leaves the original table unchanged. Prove the original is unchanged with a check that would fail if a row were shared. Use `table = [[2.0, 4.0], [5.0, 10.0, 20.0]]`.

**Worked solution.** The plan, before any code: (1) keep an independent snapshot of the input to compare against at the end; (2) build the new table row by row, each new row built by a comprehension so that it is a new list; (3) check values, check that the input equals the snapshot, and check that no row object is shared.

For the final check, `zip(scaled, table)` supplies pairs of rows at matching positions; it stops when either input ends. The names `new, old` unpack each pair. In `any(new is old for new, old in zip(scaled, table))`, the generator supplies one identity test per pair. `any` reports whether any test is true. Read it as "is any new row the same object as its matching old row?" Both tables here are built with the same row count.

<!-- run:033-28 -->
```python
import copy

table = [[2.0, 4.0], [5.0, 10.0, 20.0]]
snapshot = copy.deepcopy(table)

scaled = []
for row in table:
    largest = max(row)
    new_row = [entry / largest for entry in row]
    scaled.append(new_row)
    print(f"row {row}: largest {largest}, new row {new_row}")

print("scaled:", scaled)
print("input unchanged:", table == snapshot)
print("any row shared:", any(new is old for new, old in zip(scaled, table)))

scaled[0][0] = -1.0
print("after writing into scaled, input still unchanged:", table == snapshot)
```
<!-- out:033-28 -->
```text
row [2.0, 4.0]: largest 4.0, new row [0.5, 1.0]
row [5.0, 10.0, 20.0]: largest 20.0, new row [0.25, 0.5, 1.0]
scaled: [[0.5, 1.0], [0.25, 0.5, 1.0]]
input unchanged: True
any row shared: False
after writing into scaled, input still unchanged: True
```

Line by line.

- `snapshot = copy.deepcopy(table)` is an independent copy made before any work. A shallow copy would not do as a snapshot: if the program wrongly changed a row in place, a shallow snapshot would change with it and the comparison at the end would pass.
- `scaled = []` starts the output table.
- `for row in table:` visits each row object of the input. `max(row)` is the largest entry of the row.
- `[entry / largest for entry in row]` is a comprehension: it builds a new list holding each entry divided by the largest. It reads `row`; it does not change it.
- `scaled.append(new_row)` puts the new row into the output table.
- The checks: `table == snapshot` is `True`, so the input's values are intact. `zip(scaled, table)` pairs each new row with the old row in the same position (`zip` supplies tuples of matching items from two sequences), and `any(...)` is `True` if at least one pair is the same object; it prints `False`.
- The last two lines are the test that could fail: write into the output and compare the input with the snapshot again. Still `True`.

By hand check of the numbers: row 0 has largest 4.0, so `2.0 / 4.0 = 0.5` and `4.0 / 4.0 = 1.0`. Row 1 has largest 20.0, so `5.0 / 20.0 = 0.25`, `10.0 / 20.0 = 0.5`, `20.0 / 20.0 = 1.0`.

### Problem 6 (connects to machine learning)

A dataset of 4 numbers is stored in a NumPy array. An **epoch** normally means one pass through the training dataset, often in smaller groups called **batches** ([PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html#optimization-loop)). This example examines only the first batch of such a pass. The code takes the first two numbers and subtracts their mean, so that this batch is centred on zero. The programmer expects the dataset itself to stay as loaded. Predict what the dataset holds after processing this batch, explain why, and repair the code.

```text
data = np.array([1.0, 3.0, 10.0, 20.0])
batch = data[0:2]
batch -= batch.mean()
```

**Worked solution.**

1. `data[0:2]` is a slice of an array, so `batch` is a view: a second array object that looks at the first two numbers of `data`'s block. No numbers were copied. (Idea 9, rule 2.)
2. `batch.mean()` is the arithmetic mean of 1.0 and 3.0: `(1.0 + 3.0) / 2 = 2.0`.
3. `batch -= 2.0` is an in-place operation. It writes `1.0 - 2.0 = -1.0` and `3.0 - 2.0 = 1.0` through the view into the shared block. (Idea 9, rule 3.)
4. So `data` now holds -1.0, 1.0, 10.0, 20.0. The dataset has been changed by a line that mentions only `batch`.
5. If the first batch is taken again without reloading the data, its mean is `(-1.0 + 1.0) / 2 = 0.0`, and subtracting it changes nothing, so the damage is done once and then stays hidden in later visits to this batch. This trace does not model a full epoch.
6. Repair, choice A: copy the batch, `batch = data[0:2].copy()`, then centre it in place. Repair, choice B: keep the view and build a new array for the result, `centred = batch - batch.mean()`. Both leave `data` as loaded.

<!-- run:033-29 -->
```python
import numpy as np

data = np.array([1.0, 3.0, 10.0, 20.0])
batch = data[0:2]
batch -= batch.mean()
print("BUG     data:", data, " batch:", batch, " shares memory:", np.shares_memory(batch, data))

data = np.array([1.0, 3.0, 10.0, 20.0])
batch = data[0:2].copy()
batch -= batch.mean()
print("FIXED A data:", data, " batch:", batch, " shares memory:", np.shares_memory(batch, data))

data = np.array([1.0, 3.0, 10.0, 20.0])
batch = data[0:2]
centred = batch - batch.mean()
print("FIXED B data:", data, " centred:", centred, " shares memory:", np.shares_memory(centred, data))
```
<!-- out:033-29 -->
```text
BUG     data: [-1.  1. 10. 20.]  batch: [-1.  1.]  shares memory: True
FIXED A data: [ 1.  3. 10. 20.]  batch: [-1.  1.]  shares memory: False
FIXED B data: [ 1.  3. 10. 20.]  centred: [-1.  1.]  shares memory: False
```

The run confirms step 4 (`data` begins with `-1.` and `1.` in the bug) and both repairs. The research consequence: a preprocessing step that centres, scales or augments "the batch" in place changes the stored dataset when the batch is a view, and then validation data, cached features or later epochs are computed from altered inputs. The result still looks like a number.

### Problem 7 (hard: an error that also changes the data)

Predict the output of this program before running it. Then explain it.

```text
packet = ([1], "tag")
try:
    packet[0] += [2]
except TypeError as error:
    print(type(error).__name__, "-", error)
print(packet)
```

**Worked solution.**

1. `packet[0] += [2]` is an augmented assignment whose target is `packet[0]`. It does two things in order: first the in-place operation on the object that `packet[0]` refers to, then an assignment of the result back to `packet[0]`. (The language reference, quoted in Idea 8: the operation is performed in place when possible, and it is still an assignment.)
2. First part: the object is a list. For a list, `+=` extends the list in place. The list becomes `[1, 2]`. This part succeeds.
3. Second part: assign the result (the same list object) to position 0 of the tuple. A tuple does not support item assignment, whatever object is being assigned. `TypeError`.
4. The error is caught and printed. But the first part already happened. `packet` prints `([1, 2], 'tag')`.
5. So the line raises an error *and* changes the data. The FAQ describes this exact case: "The `__iadd__()` succeeds, and thus the list is extended, but even though `result` points to the same object that `a_tuple[0]` already points to, that final assignment still results in an error, because tuples are immutable" ([Programming FAQ: Why does a_tuple[i] += ['item'] raise an exception when the addition works?](https://docs.python.org/3.13/faq/programming.html#why-does-a-tuple-i-item-raise-an-exception-when-the-addition-works)). `__iadd__` is the internal method that implements `+=`.
6. The repair depends on the intention. To extend the inner list, call the method, which involves no assignment to the tuple: `packet[0].extend([2])` or `packet[0].append(2)`.

<!-- run:033-30 -->
```python
packet = ([1], "tag")
try:
    packet[0] += [2]
except TypeError as error:
    print(type(error).__name__, "-", error)
print("after the failed line:", packet)

packet = ([1], "tag")
packet[0].extend([2])
print("with extend, no error:", packet)
```
<!-- out:033-30 -->
```text
TypeError - 'tuple' object does not support item assignment
after the failed line: ([1, 2], 'tag')
with extend, no error: ([1, 2], 'tag')
```

The lesson of this problem for research code: an exception does not mean "nothing happened". After catching an error from a line that works in place, check the state of the data before continuing.

## Notebook

The companion notebook is [pq033_collections_mutation_and_copying.ipynb](../../../notebooks/prereq_steps/pq033_collections_mutation_and_copying.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the list and the slice bounds, the nested list that is copied three ways, the size of the grid, the names that are counted, the two sets, and the array, its slice and the update rule. The notebook draws this lesson's figures live from your values, adds a names-and-objects picture that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq033_collections_mutation_and_copying.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The Python pages are the documentation for version 3.13, the version installed here (3.13.5). The NumPy pages are the "stable" manual, which was the NumPy v2.5 manual on that date; NumPy 2.5.4 is installed here. The PyTorch pages are the 2.15 documentation; PyTorch 2.15.0 is installed here.

**Primary sources**

1. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. States that lists are mutable sequences and tuples immutable sequences; the table of common sequence operations with its notes on negative indexes, the definition of a slice by `i <= k < j`, the rules for omitted and out-of-range bounds, the step, and the note that items multiplied by `*` "are not copied; they are referenced multiple times"; `append`, `copy` and `sort`; the dictionary operations `d[key]`, `d[key] = value`, `key in d`, `get` and `copy`, insertion order, and keys that compare equal; sets as unordered collections of distinct hashable objects and the three set operators. Used in every "Step by step" part.
2. Python Software Foundation, "The Python Language Reference: Data model", <https://docs.python.org/3.13/reference/datamodel.html>, accessed 2026-12-08. States that every object has an identity, a type and a value; defines mutable and immutable; the parenthesis on an immutable container that refers to a mutable object; how one-item and empty tuples are formed. Used in "lists, tuples, indexes" and "mutation, aliases and copies".
3. Python Software Foundation, "The Python Language Reference: Simple statements", <https://docs.python.org/3.13/reference/simple_stmts.html>, accessed 2026-12-08. States the two jobs of assignment and the in-place behaviour of augmented assignment. Used in "mutation, aliases and copies", Ideas 1 and 8, and Problem 7.
4. Python Software Foundation, "The Python Language Reference: Expressions", <https://docs.python.org/3.13/reference/expressions.html>, accessed 2026-12-08. States the rule for `x in y` on containers, that `is` tests object identity, and that comprehension iteration names have their own scope. Used in "lists, tuples, indexes", Idea 4, and "mutation, aliases and copies", Idea 7. The comprehension rule was checked again for the second review.
5. Python Software Foundation, "`copy` — Shallow and deep copy operations", <https://docs.python.org/3.13/library/copy.html>, accessed 2026-12-08. States that assignment does not copy; defines shallow copy and deep copy; describes the memo and the types that are not copied. Used in "mutation, aliases and copies", Ideas 4 to 6.
6. Python Software Foundation, "The Python Tutorial: An Informal Introduction to Python", <https://docs.python.org/3.13/tutorial/introduction.html>, accessed 2026-12-08. States that slice indices point between items, that `s[:i] + s[i:]` equals `s`, that "Simple assignment in Python never copies data", and that slice operations return a new list. Used in "slices" and "mutation, aliases and copies".
7. Python Software Foundation, "The Python Tutorial: Data Structures", <https://docs.python.org/3.13/tutorial/datastructures.html>, accessed 2026-12-08. States that methods that only modify a list return `None`; list comprehensions; dictionaries as key: value pairs; the empty set spelled `set()`. Used in "mutation, aliases and copies", "dictionaries" and "sets".
8. Python Software Foundation, "The Python Tutorial: Errors and Exceptions", <https://docs.python.org/3.13/tutorial/errors.html>, accessed 2026-12-08. States how the `try` statement works. Used for the `try`/`except` pattern in the snippets.
9. Python Software Foundation, "Built-in Exceptions", <https://docs.python.org/3.13/library/exceptions.html>, accessed 2026-12-08. Defines `IndexError` (with the remark that slice indices are silently truncated), `KeyError` and `AttributeError`. Used where each error is shown.
10. Python Software Foundation, "Built-in Functions", <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. States that `sorted` returns a new sorted list. Used in "mutation, aliases and copies", Idea 2.
11. Python Software Foundation, "Programming FAQ", <https://docs.python.org/3.13/faq/programming.html>, accessed 2026-12-08. The entries "Why did changing list 'y' also change list 'x'?", "How do I copy an object in Python?", "How do I create a multidimensional list?" and "Why does a_tuple[i] += ['item'] raise an exception when the addition works?". Used in "mutation, aliases and copies" and Problem 7.
12. Python Software Foundation, "Glossary", <https://docs.python.org/3.13/glossary.html>, accessed 2026-12-08. Defines hashable. Used in "dictionaries", Idea 3.
13. NumPy Developers, "NumPy quickstart", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/quickstart.html>, accessed 2026-12-08. States that arithmetic operators on arrays apply elementwise, that `+=` and `*=` act in place, that simple assignments make no copy, and that the `copy` method makes a complete copy. Used in "slices", Idea 5, and "mutation, aliases and copies", Idea 9.
14. NumPy Developers, "Copies and views", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.copies.html>, accessed 2026-12-08. Defines a view and a copy. Used in Idea 9 and Problem 6.
15. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.indexing.html>, accessed 2026-12-08. States that NumPy slicing creates a view, unlike slicing of built-in sequences. Used in Idea 9.
16. NumPy Developers, "numpy.shares_memory", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html>, accessed 2026-12-08. "Determine if two arrays share memory." Used in Idea 9 and Problem 6.
17. PyTorch Contributors, "torch.Tensor", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/tensors.html>, accessed 2026-12-08. States that methods which mutate a tensor are marked with an underscore suffix. Used in Idea 9.
18. PyTorch Contributors, "torch.clone", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.clone.html>, accessed 2026-12-08. "Returns a copy of input." Used in Idea 9.
19. PyTorch Contributors, "Module", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html>, accessed 2026-12-08. States that `state_dict` returns a dictionary containing references to the module's state and that the returned object is a shallow copy. Used in "Why a researcher cares" of Idea 9.

20. NumPy Developers, "Glossary", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/glossary.html>, opened 2026-12-08. Defines dtype and stride; used in the explanation of array views.

21. PyTorch Contributors, "torch.Tensor.shape" and "torch.Size", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.shape.html> and <https://docs.pytorch.org/docs/2.15/size.html>, opened 2026-12-08. Shape gives the axis lengths; `torch.Size` is a kind of tuple. Used in the unpacking research example.
22. PyTorch Contributors, "Optimizing Model Parameters", <https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html#optimization-loop>, opened 2026-12-08. An epoch includes a training pass over the dataset. Used to distinguish the first-batch example from a full epoch in Problem 6.

**Secondary sources to expand with**

- Ned Batchelder, "Facts and myths about Python names and values", <https://nedbatchelder.com/text/names.html>: the names-and-values model of this lesson told as a list of facts ("Names refer to values", "Assignment never copies data", "Changes in a value are visible through all of its names"), with diagrams.
- Ned Batchelder, "Python Names and Values", <https://nedbatchelder.com/text/names1.html>: the same material reworked as a conference talk, with more pictures of names pointing at lists.
- Python Tutor, <https://pythontutor.com/>: a tool that runs your code in the browser one step at a time and draws variables, objects and the arrows between them. Paste any snippet of this lesson and compare its drawing with your trace table.
- NumPy Developers, "NumPy: the absolute basics for beginners", <https://numpy.org/doc/stable/user/absolute_beginners.html>: a first tour of arrays; it states the list-slice against array-view difference in one sentence and shows a write through a view.
- This repository, [the Python tracing primer](../../../tutorial/00_primer_python_tracing.md), sections T.11 to T.13: more trace tables for list changes, aliasing and dictionaries.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The original text's links to the Python 3.14 documentation were left as they are; the added text cites the 3.13 pages, which match the Python installed here.

[Previous lesson](032_control_flow_and_invariants.md) · [Next lesson](034_functions_scope_and_contracts.md) · [Course map](../../COURSE_MAP.md)
