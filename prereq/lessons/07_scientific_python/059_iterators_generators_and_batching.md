# 059 Iterators, generators, and batching

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of code, how to think about it, the interpreter's steps traced by hand in a table with no step skipped, the same thing run in Python and explained line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete [Python 031–036](../04_python/031_values_names_and_types.md): names and objects, loops, collections, functions, exceptions, and validated files. You need integer division and remainders, but no new probability theorem. This lesson begins the scientific-Python continuation after [058](../06_probability/058_concentration_and_laws_of_large_numbers.md); it can also be studied directly after the Python foundations. Every Python block below is independently runnable in the course's Python 3.14 environment and uses only the standard library.

## Learning goals

Distinguish an iterable source from an iterator carrying a traversal position. Predict when a generator executes, when an error appears, and what partial consumption leaves behind. Pair aligned records without silently discarding a mismatch. Implement batching whose configuration is checked immediately and whose items are obtained on demand. State precisely what that contract guarantees for finite sources, infinite sources, mutable items, and failing transformations.

## An iterable offers iteration; an iterator carries progress

A list can hold the values `[10,20,30]`. Reading its first item need not remove that item. A separate object can remember that a traversal has already visited the first two positions. These are different responsibilities: the **iterable** supports obtaining an iterator, while the **iterator** supplies successive items and records progress.

`iter(source)` requests an iterator. `next(cursor)` asks that iterator for its next item. With a list source, separate calls to iter make independent traversals. With an iterator, `iter(cursor)` returns that same iterator. Assigning `other = cursor` also shares the same traversal; it does not make a second reading position. The [iterator protocol](https://docs.python.org/3.14/library/stdtypes.html#iterator-types) specifies these operations.

Suppose p and q both refer to the iterator over `[10,20,30]`. Requesting `next(p)` gives ten, then `next(q)` gives twenty. The names differ, but the state being advanced is shared. The source list still holds all three items. Distinguish advancing a traversal from deleting data.

**Exhaustion** means no more items will be supplied. `next(cursor)` then raises StopIteration. `next(cursor, default)` instead returns the supplied default at exhaustion; it does not restart the iterator or handle unrelated exceptions. If None is itself valid data, choosing None as the default cannot distinguish a returned data item from exhaustion. Catch StopIteration explicitly when that distinction matters, or choose an absence marker outside the valid data domain. These are the documented [next and iter contracts](https://docs.python.org/3.14/library/functions.html#next).

A conforming exhausted iterator stays exhausted. However, an iterable need not promise independent traversals merely because iter accepts it: an iterator is itself iterable. Therefore a function requiring two complete passes must state that requirement. One option is to accept a list or tuple. Another is to copy a **known finite** source into a tuple once. That choice consumes the source, uses memory proportional to its length, and cannot complete for an endlessly producing source.

### Step by step: iterables, iterators and exhaustion

This part takes the section above one idea at a time: the two jobs (providing an iterator, tracking a traversal), the two built-in functions `iter` and `next` called by hand, two names for one iterator against two separate iterators, what happens at the end, and the errors that tell you which kind of object you hold. The Python installed for this layer is 3.13, so each language rule below is quoted from the Python 3.13 documentation, with the link. The original text links the 3.14 pages; the added text quotes and links the 3.13 pages.

#### Idea 1: two jobs, two kinds of object

Two definitions come first. Both are quoted from the [Python 3.13 glossary](https://docs.python.org/3.13/glossary.html#term-iterable).

- An **iterable** is "An object capable of returning its members one at a time." A list, a tuple, a string, a dictionary, a set and a `range` are iterables.
- An **iterator** is "An object representing a stream of data. Repeated calls to the iterator’s `__next__()` method (or passing it to the built-in function `next()`) return successive items in the stream."

A **protocol** is a fixed set of operations that an object promises to support. Any object that supports the operations can be used, whatever its type. The **iterator protocol** is two operations: "give me an iterator" (`iter`) and "give me the next item" (`next`).

**Say it aloud.** Read `cursor = iter(source)` symbol by symbol as "cursor equals iter of source". Read it by meaning as "ask source for an iterator, and bind the name cursor to that iterator". Read `next(cursor)` as "next of cursor", and by meaning as "ask the iterator for its next item". Do not say "iter makes a copy of the list": no item is copied. Do not say "next removes an item from the list": the list keeps every item, and only the iterator's position moves. The word "iterable" is said "IT-er-uh-bull" and "iterator" is said "IT-er-ay-ter". They sound alike, so say the job with the word: "the iterable, the thing that provides an iterator" and "the iterator, the thing that tracks this traversal".

**How to think about it.** Ask these questions in order whenever a value is about to be looped over.

1. *What kind of object is this?* It may store items, like a list or tuple; describe a sequence without storing every item, like `range`; or produce items on demand, like an iterator. Each is iterable. For a list, a book and a bookmark are a useful picture: the list stores the items, and its iterator tracks a position.
2. *What are its inputs?* `iter` takes one iterable. `next` takes one iterator, and optionally a default value.
3. *What is fixed and what varies?* In these examples we leave the list unchanged during traversal. Iteration does not freeze it: changing an item before the iterator reaches it changes what that request returns (see snippet 059-22). The iterator's position varies: it moves forward by one at each successful `next`.
4. *What would break it?* Asking a list for `next` (a list is not an iterator). Asking a finished iterator for more. Treating one iterator as if it were two.
5. *What is the smallest example?* `iter([])`: an iterator over no items. Its first `next` already reports the end.
6. *What is it not saying?* It does not say the items live in memory, that the stream ends, or that it can be read twice. An iterator promises one thing: the next item, or a signal that there are no more.

**Picture.** Look first at the top row: the list `source` with its three items. It never changes in this picture. Then look at the middle row. It is one iterator object with two names, `p` and `q`. Two requests have been made through those names, so two cells are hatched grey ("already given") and the blue arrow points at 30, the item its next request will give. The bottom row is a second iterator, `r`, made by a second call to `iter(source)`. One request has been made, so its orange arrow points at 20. Conclude: the items are stored once, in the list; each iterator stores only a position; two names can share one position, and two iterators never do.

![One list of three items drawn above two iterators over it; the first iterator has two names and has given two items, the second has given one](../../figures/059_iterable_vs_iterator.png)

#### Idea 2: the protocol called by hand

The rules, from the [Python 3.13 documentation of iterator types](https://docs.python.org/3.13/library/stdtypes.html#iterator-types) and of the [built-in function `next`](https://docs.python.org/3.13/library/functions.html#next):

- `iterator.__next__()`: "Return the next item from the iterator. If there are no further items, raise the `StopIteration` exception."
- `iterator.__iter__()`: "Return the iterator object itself."
- `next(iterator)`: "Retrieve the next item from the iterator by calling its `__next__()` method. If *default* is given, it is returned if the iterator is exhausted, otherwise `StopIteration` is raised."
- "Once an iterator’s `__next__()` method raises `StopIteration`, it must continue to do so on subsequent calls."

A name with two underscores on each side, such as `__next__`, is a method that Python calls for you when you use a built-in operation. `next(cursor)` calls `cursor.__next__()`. You write the short form. An **exception** (lesson 035) is an object that signals that an operation could not finish in the ordinary way; `raise` sends it and `try`/`except` receives it. `StopIteration` is the exception that means "no more items". It is a signal, not a fault in your program.

**By hand, every step.** In a Python lesson, "by hand" means: play the interpreter. Take one statement at a time, write down the state after it, and name the rule that produced the state. Trace this program on paper before running it.

```text
source = [10, 20, 30]
cursor = iter(source)
next(cursor)   (five times)
```

| Step | Statement | Rule used | Position of `cursor` after the step | Result |
|---|---|---|---|---|
| 1 | `source = [10, 20, 30]` | a list display builds a list; `=` binds a name | no iterator yet | `source` names a list of three items |
| 2 | `cursor = iter(source)` | `iter` of a list returns a new iterator placed before the first item | before index 0 | `cursor` names a `list_iterator` |
| 3 | `next(cursor)` | `__next__` returns the next item and moves on | before index 1 | `10` |
| 4 | `next(cursor)` | same rule | before index 2 | `20` |
| 5 | `next(cursor)` | same rule | past the last item | `30` |
| 6 | `next(cursor)` | "If there are no further items, raise the `StopIteration` exception" | past the last item | `StopIteration` is raised |
| 7 | `next(cursor)` | "it must continue to do so on subsequent calls" | past the last item | `StopIteration` is raised again |

Check by a different route: count. A list of three items allows exactly three successful requests. Steps 3, 4 and 5 are the three. Step 6 is the fourth request, so it must be the first failure. The two routes agree.

**In Python, line by line.** The snippet is plain Python with no imports. It runs the trace above and prints each result.

<!-- run:059-01 -->
```python
source = [10, 20, 30]
cursor = iter(source)
print("type of source:", type(source).__name__)
print("type of cursor:", type(cursor).__name__)

print("request 1:", next(cursor))
print("request 2:", next(cursor))
print("request 3:", next(cursor))

try:
    next(cursor)
except StopIteration as error:
    print("request 4:", type(error).__name__, "with message", repr(str(error)))

try:
    next(cursor)
except StopIteration as error:
    print("request 5:", type(error).__name__, "again")

print("source afterwards:", source)
print("iter(cursor) is cursor:", iter(cursor) is cursor)
print("iter(source) is source:", iter(source) is source)
```
<!-- out:059-01 -->
```text
type of source: list
type of cursor: list_iterator
request 1: 10
request 2: 20
request 3: 30
request 4: StopIteration with message ''
request 5: StopIteration again
source afterwards: [10, 20, 30]
iter(cursor) is cursor: True
iter(source) is source: False
```

1. `source = [10, 20, 30]` builds a list and binds `source` to it. Say: "source is the list ten, twenty, thirty."
2. `cursor = iter(source)` asks the list for an iterator. `cursor` now names a new object. Say: "cursor is an iterator over source."
3. The first two `print` lines show the type names. `type(x).__name__` is the name of the type of `x` as text. The list is a `list`. The iterator is a `list_iterator`: a different type with different abilities.
4. Each `next(cursor)` returns one item and moves the position forward. Requests 1, 2 and 3 print `10`, `20`, `30`.
5. The first `try` block makes request 4. No item is left, so `next` raises `StopIteration`. The line `except StopIteration as error:` receives the exception object and binds the name `error` to it. `type(error).__name__` is the text `StopIteration`. `str(error)` is the exception's message, and `repr(...)` shows it with its quotation marks: `''`, an empty message. Say: "try next of cursor; on StopIteration, report it."
6. The second `try` block makes request 5. The iterator is still exhausted and raises `StopIteration` again, as the rule requires.
7. `print("source afterwards:", source)` shows the list with all three items. Five requests changed the iterator's position and nothing else.
8. `iter(cursor) is cursor` is `True`: asking an iterator for an iterator gives back the same object ("Return the iterator object itself"). `is` (lesson 031) tests whether two expressions name one object.
9. `iter(source) is source` is `False`: asking a list for an iterator gives a new object that is not the list.

Without the `try` block, request 4 would stop the program with a traceback whose last line is `StopIteration`. The checker for this lesson needs every snippet to finish normally, so each error is caught and printed.

#### Idea 3: two names for one iterator, against two iterators

**Say it aloud.** Read `q = p` as "q is another name for the object p names", not "q is a copy of p". Read `r = iter(source)` as "r is a new iterator over source". After these lines say: "p and q share one position; r has its own."

**How to think about it.** Lesson 033 taught that assignment binds a name and never copies. That rule has a sharp consequence here, because an iterator's whole purpose is to change (its position moves). Ask of every name that will be passed to `next` or to a `for` loop: *which iterator object does this name refer to, and who else holds it?* Count objects, not names. One call to `iter` on a list creates one iterator object. Assignments create none.

**By hand, every step.** Trace `source = [10, 20, 30]`, `p = iter(source)`, `q = p`, `r = iter(source)`, then four requests. Call the first iterator object A and the second B.

| Step | Statement | Rule used | Names → objects | Items A has left | Items B has left | Result |
|---|---|---|---|---|---|---|
| 1 | `p = iter(source)` | `iter` of a list makes a new iterator | `p` → A | 10, 20, 30 | — | — |
| 2 | `q = p` | assignment binds a second name, no copy | `p`, `q` → A | 10, 20, 30 | — | — |
| 3 | `r = iter(source)` | a second call makes a second iterator | `p`, `q` → A; `r` → B | 10, 20, 30 | 10, 20, 30 | — |
| 4 | `next(p)` | advance A | same | 20, 30 | 10, 20, 30 | `10` |
| 5 | `next(q)` | `q` is A, so advance A again | same | 30 | 10, 20, 30 | `20` |
| 6 | `next(r)` | advance B, which is still at its start | same | 30 | 20, 30 | `10` |
| 7 | `list(p)` | `list` requests items from A until `StopIteration` | same | none | 20, 30 | `[30]` |

Check by a different route: for each iterator, "items given" plus "items left" must equal three at every step. After step 7, A has given 10, 20 and 30 (three given, none left) and B has given 10 (one given, two left). Both sums are three.

**In Python, line by line.** The snippet imports one helper from the standard library. `operator.length_hint(obj)` returns "an estimated length for the object" ([Python 3.13 documentation](https://docs.python.org/3.13/library/operator.html#operator.length_hint)). For a list iterator in the Python installed here, the estimate is the number of items it has left, as the output shows. Use it to look inside while learning. Do not build program logic on it: the documentation calls it an estimate, and many iterators cannot give one.

<!-- run:059-02 -->
```python
from operator import length_hint

source = [10, 20, 30]
p = iter(source)
q = p
r = iter(source)
print("p is q:", p is q, "| p is r:", p is r)


def show(event):
    print(f"{event:<16} items left for p: {length_hint(p)}   items left for r: {length_hint(r)}")


show("start")
a = next(p)
show(f"next(p) gave {a}")
b = next(q)
show(f"next(q) gave {b}")
c = next(r)
show(f"next(r) gave {c}")
print("list(p):", list(p))
show("after list(p)")
print("source:", source)
```
<!-- out:059-02 -->
```text
p is q: True | p is r: False
start            items left for p: 3   items left for r: 3
next(p) gave 10  items left for p: 2   items left for r: 3
next(q) gave 20  items left for p: 1   items left for r: 3
next(r) gave 10  items left for p: 1   items left for r: 2
list(p): [30]
after list(p)    items left for p: 0   items left for r: 2
source: [10, 20, 30]
```

1. `from operator import length_hint` makes the name `length_hint` available.
2. `p = iter(source)` creates iterator A. `q = p` binds a second name to A. `r = iter(source)` creates iterator B.
3. The first `print` confirms the object count: `p is q` is `True` (one object), `p is r` is `False` (two objects).
4. `def show(event):` defines a helper that prints one row: a label, then how many items A and B have left. The format code `:<16` pads the label to 16 characters so the columns line up.
5. `a = next(p)` gives 10. The row shows A with 2 left and B with 3.
6. `b = next(q)` gives 20, not 10. The request went through the name `q`, and `q` is A. A now has 1 left.
7. `c = next(r)` gives 10. B started from its own beginning. B now has 2 left.
8. `list(p)` collects everything A still has: `[30]`. After it A has 0 left.
9. The last line prints `source` unchanged. Say: "four items returned through three names on two iterators, and the list still holds ten, twenty, thirty."

Every row of the output matches a row of the hand table.

#### Idea 4: the end of a traversal, and the default form of `next`

**Say it aloud.** Read `next(cursor, "done")` as "next of cursor, or the text done if cursor is exhausted". "Exhausted" means "has no more items to give". Do not read the default as "restart" or as "ignore errors": it replaces exactly one event, the end of the items.

**How to think about it.** There are two ways to learn that an iterator is finished: catch `StopIteration`, or supply a default and compare. The default form is shorter. It has one trap: the default must be a value that can never be a real item. Ask: *can my data contain this default?* If the data may contain `None`, then `None` is a bad default, because a returned `None` could be an item or could be the end.

A **sentinel** is a value that exists only to mark "nothing here". The call `object()` creates a new object that is identical to no other object in the program. Bind it to a name such as `MISSING` and test with `is`. No data item can be that object, so the test cannot be fooled.

**In Python, line by line.**

<!-- run:059-03 -->
```python
cursor = iter([None])
first = next(cursor, None)
second = next(cursor, None)
print("with default None:", first, second)

MISSING = object()
cursor = iter([None])
for request in (1, 2):
    item = next(cursor, MISSING)
    if item is MISSING:
        print(f"request {request}: exhausted")
    else:
        print(f"request {request}: data item {item!r}")

cursor = iter([None])
for request in (1, 2):
    try:
        item = next(cursor)
    except StopIteration:
        print(f"request {request}: StopIteration")
    else:
        print(f"request {request}: data item {item!r}")
```
<!-- out:059-03 -->
```text
with default None: None None
request 1: data item None
request 2: exhausted
request 1: data item None
request 2: StopIteration
```

1. `cursor = iter([None])` is an iterator over a list with one item, and the item is `None`.
2. `first = next(cursor, None)` returns the item, which is `None`. `second = next(cursor, None)` finds the iterator exhausted and returns the default, which is also `None`. The printed line shows `None None`: two different events that look the same.
3. `MISSING = object()` creates the sentinel. A new iterator is made, because the old one is exhausted.
4. In the first loop, `item = next(cursor, MISSING)` returns either a real item or the sentinel. `item is MISSING` separates the two cases. Request 1 reports the data item `None`. Request 2 reports exhaustion. `{item!r}` inside an f-string inserts `repr(item)`.
5. The second loop makes the same distinction with `try` and `except StopIteration`. The `else:` branch of a `try` statement runs only when no exception was raised. The output is the same two events, told apart.

**Common mistake.** Treating a list and its iterator as interchangeable. They support different operations, and the error messages name the type you hold. Run the wrong moves and read each message.

<!-- run:059-04 -->
```python
source = [10, 20, 30]

try:
    next(source)
except TypeError as error:
    print("next(source):", type(error).__name__ + ":", error)

cursor = iter(source)
try:
    len(cursor)
except TypeError as error:
    print("len(cursor):", type(error).__name__ + ":", error)

try:
    cursor[0]
except TypeError as error:
    print("cursor[0]:", type(error).__name__ + ":", error)

try:
    iter(5)
except TypeError as error:
    print("iter(5):", type(error).__name__ + ":", error)

print("first pass over cursor: ", list(cursor))
print("second pass over cursor:", list(cursor))
print("first pass over source: ", list(source))
print("second pass over source:", list(source))
```
<!-- out:059-04 -->
```text
next(source): TypeError: 'list' object is not an iterator
len(cursor): TypeError: object of type 'list_iterator' has no len()
cursor[0]: TypeError: 'list_iterator' object is not subscriptable
iter(5): TypeError: 'int' object is not iterable
first pass over cursor:  [10, 20, 30]
second pass over cursor: []
first pass over source:  [10, 20, 30]
second pass over source: [10, 20, 30]
```

1. `next(source)` fails: `'list' object is not an iterator`. A list holds items; it has no position. Repair: `next(iter(source))`, or loop over the list.
2. `len(cursor)` fails: `object of type 'list_iterator' has no len()`. An iterator does not promise to know how many items remain. Repair: take `len` of the list, or count while consuming.
3. `cursor[0]` fails: `'list_iterator' object is not subscriptable`. "Subscriptable" means "supports square-bracket indexing". An iterator gives the next item only. Repair: index the list.
4. `iter(5)` fails: `'int' object is not iterable`. An integer is not a container of items.
5. The last four lines are the mistake that raises no error at all. A second pass over the iterator gives `[]`. A second pass over the list gives all three items again. The [glossary](https://docs.python.org/3.13/glossary.html#term-iterator) says it this way: "A container object (such as a list) produces a fresh new iterator each time you pass it to the `iter()` function or use it in a `for` loop. Attempting this with an iterator will just return the same exhausted iterator object used in the previous iteration pass, making it appear like an empty container."

How to notice: print `type(x).__name__` for the value you loop over. The built-in iterator names here end in `_iterator`; they mean "one pass only". Two more types, `zip` (which pairs streams) and `generator` (which produces items from a paused function), are introduced later in this lesson. Both are iterators too. A type name is a clue; the iterator protocol is the rule.

**Why a researcher cares.** Training reads the same data many times, and evaluation code often reads one stream twice (once for a sum, once for a count). An iterator that was silently used up gives the second reader nothing, and nothing fails. PyTorch's `Module.parameters()` is documented to "Return an iterator over module parameters" ([torch.nn.Module, PyTorch 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)). Run here on 2026-12-08 with torch 2.15.0: binding `params = model.parameters()` for a 3-to-2 linear layer, counting the parameters with `sum(p.numel() for p in params)` (the count is 8), then passing the same `params` to `torch.optim.SGD` raises `ValueError: optimizer got an empty parameter list`. The count used the iterator up. That case is lucky, because it raises. The same slip on a data stream trains for zero steps and reports success. The main tutorial's NumPy model shows where such an iterator comes from: `named_parameters` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 45 to 55, is a generator (the fourth section of this lesson), and [Chapter 15](../../../tutorial/15_backprop_by_hand.md) builds that file.

## A for loop uses a protocol rather than an integer index

Conceptually, `for value in source:` obtains an iterator once, repeatedly requests its next item, binds value to that item, and executes the body. It stops when the request reports exhaustion. It does not require a length or index zero. This explains why the same loop can process lists, file readers, and generators. The [for-statement reference](https://docs.python.org/3.14/reference/compound_stmts.html#the-for-statement) defines that traversal behavior.

Only exhaustion from obtaining the next item is the loop's ordinary stopping signal. An unrelated exception in the body still matters. For example, if the body performs invalid arithmetic, for does not interpret the failure as “there must be no more records.”

`break` exits the loop without exhausting its iterator. If the iterator remains available, a later next continues from its current position. A second for loop over that same iterator continues too. A second loop over the original list normally starts a new traversal. In a training program, reusing one exhausted generator for several epochs can make later epochs process zero observations. An **epoch** here means one intended complete pass through a finite training collection; naming a loop variable epoch does not ensure that pass occurs.

### Step by step: what a for statement does with an iterator

This part writes out the steps a `for` statement performs, runs the same steps by hand with `iter`, `next` and `try`, and then shows the bug the original text warns about: later epochs that process nothing.

#### Idea 1: the for statement, written out

The rule, from the [Python 3.13 language reference, "The for statement"](https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement): "The `starred_list` expression is evaluated once; it should yield an iterable object. An iterator is created for that iterable. The first item provided by the iterator is then assigned to the target list using the standard rules for assignments (see Assignment statements), and the suite is executed. This repeats for each item provided by the iterator. When the iterator is exhausted, the suite in the `else` clause, if present, is executed, and the loop terminates." The "suite" is the indented body. The "target list" is the loop variable, such as `value`. The grammar name `starred_list` means the expression after `in`, such as `source` in `for value in source:`.

**Say it aloud.** Read `for value in source:` as "for value in source". By meaning: "ask source for one iterator; then, again and again, ask that iterator for its next item, bind value to the item and run the body; stop when the iterator reports that it is exhausted." Do not say "for each index": no index is involved. Do not say "loop over the length": the statement never asks for a length.

**How to think about it.**

1. *What does the statement need from `source`?* One thing: `iter(source)` must work. That is why the same statement runs over lists, strings, dictionaries, sets, files and generators.
2. *How many times is `iter` called?* Once, before the first pass through the body.
3. *How many times is `next` called?* For a source with `n` items, if the loop runs to exhaustion without `break`, `return` or another exception: `n + 1` times. The first `n` requests return items. The last request raises `StopIteration`, and that is how the statement learns that it is done.
4. *What stops the loop?* Only `StopIteration` from the request for the next item (or a `break`, a `return`, or an exception from the body). An exception raised by the body is not a stop signal. It passes through the loop to the caller.
5. *What is it not saying?* It does not say the iterator is discarded or rewound afterwards. If you made the iterator yourself and kept a name for it, it stays where the loop left it.

**By hand, every step.** Run `for value in ["a", "b", "c"]: print(value)` as the interpreter does. Call the hidden iterator `it`.

| Step | What the interpreter does | Rule used | `value` after the step | Printed |
|---|---|---|---|---|
| 1 | evaluate `["a", "b", "c"]` | "evaluated once" | not bound yet | |
| 2 | `it = iter(...)` | "An iterator is created for that iterable" | not bound yet | |
| 3 | request 1: `next(it)` returns `"a"`; bind `value` | "assigned to the target list" | `"a"` | |
| 4 | run the body | "the suite is executed" | `"a"` | `a` |
| 5 | request 2: `next(it)` returns `"b"`; bind `value` | "This repeats for each item" | `"b"` | |
| 6 | run the body | same | `"b"` | `b` |
| 7 | request 3: `next(it)` returns `"c"`; bind `value` | same | `"c"` | |
| 8 | run the body | same | `"c"` | `c` |
| 9 | request 4: `next(it)` raises `StopIteration` | "When the iterator is exhausted ... the loop terminates" | `"c"` (unchanged) | |

Check by a different route: count the requests. Three items need `3 + 1 = 4` requests, and the table has requests at steps 3, 5, 7 and 9. After the loop, `value` still names the last item, `"c"`: the failed request bound nothing.

**In Python, line by line.** Plain Python. The first loop is the `for` statement. The second block performs the same steps with a `while` loop (lesson 032) so that each request is visible.

<!-- run:059-05 -->
```python
source = ["a", "b", "c"]

print("with a for statement:")
for value in source:
    print("  body sees", value)

print("the same steps by hand:")
cursor = iter(source)
requests = 0
while True:
    try:
        requests += 1
        value = next(cursor)
    except StopIteration:
        print(f"  request {requests} raised StopIteration: leave the loop")
        break
    print(f"  request {requests} gave {value!r}: body sees", value)
print("value after the loop:", value)

one_member = {"only"}
try:
    one_member[0]
except TypeError as error:
    print("index a set:", type(error).__name__ + ":", error)
for member in one_member:
    print("for over a set still works:", member)
```
<!-- out:059-05 -->
```text
with a for statement:
  body sees a
  body sees b
  body sees c
the same steps by hand:
  request 1 gave 'a': body sees a
  request 2 gave 'b': body sees b
  request 3 gave 'c': body sees c
  request 4 raised StopIteration: leave the loop
value after the loop: c
index a set: TypeError: 'set' object is not subscriptable
for over a set still works: only
```

1. The first three lines of output come from the `for` statement.
2. `cursor = iter(source)` is step 2 of the hand table, done in the open.
3. `while True:` repeats until a `break`. Inside it, `try:` makes one request: `value = next(cursor)`. The counter `requests` is increased first so that the failed request is counted too.
4. `except StopIteration:` receives the end signal, prints which request it was, and `break` leaves the `while` loop. The output shows that request 4 raised `StopIteration`: `n + 1` requests for `n = 3` items.
5. The `print` after the `try` statement is the loop body. It runs only when the request succeeded.
6. `print("value after the loop:", value)` shows `c`, the last item bound.
7. The last lines use a set with one member. `one_member[0]` fails with `'set' object is not subscriptable`: a set has no positions (lesson 033). The `for` loop over the same set works, because a `for` statement asks for an iterator and never for an index.

#### Idea 2: break leaves the iterator where it stopped, and an epoch needs a new traversal

**Say it aloud.** Read "the iterator is exhausted" as "it has given every item it will ever give". Read "a fresh traversal" as "a new iterator, starting before the first item". An **epoch** is one intended complete pass through a finite training collection. Say "each epoch asks the data for a new iterator", not "each epoch loops over the iterator again".

**How to think about it.** Before a loop that will run more than once over data, ask: *what exactly is on the right of `in`?* If it is a container (a list, a tuple, a `range`), every `for` statement asks it for a new iterator and each pass sees everything. If it is an iterator (anything returned by `iter`, including the `zip` and generator objects introduced below), every `for` statement receives the same object, and after the first complete pass there is nothing left. The second case raises no error. An empty loop is a legal loop.

**By hand, every step.** Predict the number of records each epoch sees when one iterator over five records is made before a three-epoch loop.

1. Before the loop: the iterator has 5 items left. (`iter` places it before the first item.)
2. Epoch 0: the inner `for` makes 6 requests. Five return items and the sixth raises `StopIteration`. The body runs 5 times. The iterator has 0 left.
3. Epoch 1: the inner `for` calls `iter` on the iterator and receives the same object ("Return the iterator object itself"). Its first request raises `StopIteration` ("it must continue to do so on subsequent calls"). The body runs 0 times.
4. Epoch 2: the same as epoch 1. The body runs 0 times.
5. Totals: 5 + 0 + 0 = 5 records, where the program intended 5 + 5 + 5 = 15.

Check by a different route: an iterator over 5 items can give at most 5 items in its whole life, however many loops read it. So the three epochs together cannot see more than 5.

**In Python, line by line.**

<!-- run:059-06 -->
```python
records = [3, 1, 4, 1, 5]

cursor = iter(records)
for value in cursor:
    if value == 4:
        break
print("first loop stopped at", value)
print("second loop over the same cursor sees", list(cursor))
print("a loop over the list sees", list(records))

print("bug: one iterator made before the epoch loop")
stream = iter(records)
for epoch in range(3):
    count = 0
    total = 0
    for value in stream:
        count += 1
        total += value
    print(f"  epoch {epoch}: saw {count} records, sum {total}")

print("repair: a new iterator inside the epoch loop")
for epoch in range(3):
    stream = iter(records)
    count = 0
    total = 0
    for value in stream:
        count += 1
        total += value
    print(f"  epoch {epoch}: saw {count} records, sum {total}")
```
<!-- out:059-06 -->
```text
first loop stopped at 4
second loop over the same cursor sees [1, 5]
a loop over the list sees [3, 1, 4, 1, 5]
bug: one iterator made before the epoch loop
  epoch 0: saw 5 records, sum 14
  epoch 1: saw 0 records, sum 0
  epoch 2: saw 0 records, sum 0
repair: a new iterator inside the epoch loop
  epoch 0: saw 5 records, sum 14
  epoch 1: saw 5 records, sum 14
  epoch 2: saw 5 records, sum 14
```

1. `cursor = iter(records)` makes one iterator. The first `for` loop reads from it and executes `break` when it meets 4. Three items (3, 1, 4) have been given.
2. `list(cursor)` reads what is left: `[1, 5]`. A `break` does not exhaust and does not rewind. A loop over the list itself, on the next line, sees all five records, because the list gives a new iterator.
3. In the bug, `stream = iter(records)` is on the line before `for epoch in range(3):`. It runs once.
4. Each epoch sets `count` and `total` to zero, then loops over `stream`. Epoch 0 sees 5 records with sum 14. Epochs 1 and 2 see 0 records with sum 0. Nothing raised.
5. In the repair, the line `stream = iter(records)` is inside the epoch loop. It runs once per epoch, so each epoch has its own iterator. Every epoch sees 5 records with sum 14.

**Picture.** Look first at the three hatched bars labelled "bug": 5, then 0, then 0. That is the number of records the loop body saw in each epoch when one iterator was made before the epoch loop. Then look at the dotted bars labelled "repair": 5 in every epoch. The horizontal axis is the epoch number and the vertical axis is the number of records the body saw. The bug and the repair differ in one line's position, and the bug raises no error. Conclude: log the number of records each epoch processed, and compare it with the number you expect.

![Bar chart of records seen in epochs 0, 1 and 2: one reused iterator gives 5, 0, 0 and a new iterator per epoch gives 5, 5, 5](../../figures/059_epoch_exhaustion.png)

**Common mistake.** Believing that a `for` statement treats any `StopIteration`, or any failure, as its end. It reacts only to `StopIteration` from its own request for the next item. An exception from the body passes through.

<!-- run:059-07 -->
```python
labels = iter(["cat"])
try:
    for value in [1, 2]:
        label = next(labels)
        print("paired", value, label)
    print("loop finished normally")
except StopIteration:
    print("StopIteration came out of the BODY: the for statement did not treat it as its own end")

try:
    for value in [4, 0, 2]:
        print("  8 //", value, "=", 8 // value)
except ZeroDivisionError as error:
    print("the body failed:", type(error).__name__ + ":", error)
```
<!-- out:059-07 -->
```text
paired 1 cat
StopIteration came out of the BODY: the for statement did not treat it as its own end
  8 // 4 = 2
the body failed: ZeroDivisionError: integer division or modulo by zero
```

1. `labels = iter(["cat"])` is an iterator with one item. The loop runs over `[1, 2]`, and the body calls `next(labels)` once per pass.
2. Pass 1 prints `paired 1 cat`. In pass 2, `next(labels)` raises `StopIteration` inside the body. The `for` statement does not absorb it. The line `loop finished normally` is never printed, and the `except StopIteration:` around the whole loop receives the exception.
3. The second block divides 8 by each value. At the value 0 the body raises `ZeroDivisionError`. The loop does not continue to the value 2 and does not end quietly. The error reaches the `except` clause.

How to notice: a loop that pairs two streams by calling `next` in its body will stop the program with a bare `StopIteration` traceback when the second stream is shorter. The repair is the subject of the next section: `zip(..., strict=True)`, which reports the mismatch with a message that names it.

**Why a researcher cares.** A training loop that runs zero steps in epochs 1 onward still writes checkpoints, still prints a loss (the last one, or zero) and still finishes. The loss curve goes flat, and the usual first guess is the learning rate, not the data. The training loops in this repository avoid the trap by never holding a one-pass iterator across epochs. [code/06_finetune_classifier.py](../../../code/06_finetune_classifier.py), lines 72 to 76, builds a new permutation and a new `range(0, len(texts), 8)` inside `for epoch in range(6):`. [code/00_foundations.py](../../../code/00_foundations.py), lines 429 to 432, draws a new permutation whenever its position counter `pos` reaches the end of the data. [Chapter 44](../../../tutorial/44_debugging_training_runs.md), case (o), shows a data-loading fault of the same family in the main tutorial: loader workers that repeat the same random windows while the loss looks normal.

## Pairing two streams has a length contract

`zip(left, right)` supplies tuples pairing successive items. By default it ends when the shortest input ends. For features `[4,8]` and targets `[1]`, the only pair is `(4,1)`; the second feature does not become a complete example. If equal lengths are part of the dataset contract, truncation can hide missing labels.

`zip(left, right, strict=True)` instead reports unequal exhaustion with ValueError. It still produces pairs lazily. Creating the zip object does not prove that all pairs exist; a mismatch appears when consumption reaches it. Stopping after one pair can therefore leave a later mismatch undiscovered. [PEP 618](https://peps.python.org/pep-0618/) explains the strict option's intended length check.

Nor does a failed request undo consumption. Zip obtains components in input order; detecting an incomplete pair can already have advanced an input iterator. Treat a failure as an error in the attempted traversal, not as a transaction that restores every source. A numerical routine should validate known sequence lengths before updating parameters when that is feasible, then retain strict pairing as an additional check. For a stream of unknown length, decide how partial work will be handled before consuming it.

### Step by step: zip, truncation and strict pairing

This part pairs two streams by hand, shows where the default `zip` drops data without a word, shows the error `strict=True` raises and when, and shows what a failed request has already consumed.

#### Idea 1: zip is two iterators advanced together

The rules, from the [Python 3.13 documentation of `zip`](https://docs.python.org/3.13/library/functions.html#zip):

- "Iterate over several iterables in parallel, producing tuples with an item from each one."
- "`zip()` is lazy: The elements won’t be processed until the iterable is iterated on, e.g. by a `for` loop or by wrapping in a `list`."
- "By default, `zip()` stops when the shortest iterable is exhausted. It will ignore the remaining items in the longer iterables, cutting off the result to the length of the shortest iterable".
- With `strict=True`: "Unlike the default behavior, it raises a `ValueError` if one iterable is exhausted before the others".
- "Without the `strict=True` argument, any bug that results in iterables of different lengths will be silenced, possibly manifesting as a hard-to-find bug in another part of the program."

**Lazy** means "does the work when the result is asked for, not when the object is created". **Eager** means "does the work at once". These two words are used through the rest of the lesson.

**Say it aloud.** Read `zip(features, targets)` as "zip of features and targets". By meaning: "an iterator of pairs: the first item of each, then the second item of each, and so on". Read `zip(a, b, strict=True)` as "pair successive items, and raise an error if one input ends before the other, when consumption reaches that point". Do not say "zip checks that the lengths match": the default form checks nothing, and the strict form checks only as far as it is consumed.

**How to think about it.**

1. *What kind of object is `zip(a, b)`?* An iterator. It can be read once.
2. *What does it hold?* One iterator over `a` and one iterator over `b`. It holds no pairs in advance.
3. *What does one request do?* It asks the first iterator for an item, then the second, and returns the two as a tuple.
4. *What would break it?* Inputs of different lengths. The default form hides the difference. The strict form reports it.
5. *What is the smallest example?* `zip([4], [1])` gives the one pair `(4, 1)`.
6. *What is it not saying?* A pair `(x, y)` says "these two items had the same position". It does not say that they belong together. If one stream lost a record in the middle, every later pair is wrong and no length check sees it unless the totals differ.

**By hand, every step.** Pair `features = [4, 8]` with `targets = [1]` the way the default `zip` does. Call the two hidden iterators `left` and `right`.

1. Request 1, part 1: `next(left)` returns 4. (`left` has 8 remaining.)
2. Request 1, part 2: `next(right)` returns 1. (`right` has nothing remaining.)
3. Request 1 returns the tuple `(4, 1)`. (One item from each.)
4. Request 2, part 1: `next(left)` returns 8. (`left` is now past its last item.)
5. Request 2, part 2: `next(right)` raises `StopIteration`. (`right` was exhausted at step 2.)
6. The default `zip` stops here. It reports its own end. The 8 that step 4 took from `left` is in no pair and is not given back.

Result: one pair, `(4, 1)`. The second feature was read and dropped.

Check by a different route: the number of pairs from the default `zip` is the smaller length, `min(2, 1) = 1`. One pair, as found.

Now the same data with `strict=True`. Steps 1 to 5 are identical. At step 6 the strict form raises `ValueError` and names which argument was shorter.

**In Python, line by line.**

<!-- run:059-08 -->
```python
features = [4, 8]
targets = [1]
print("default zip:", list(zip(features, targets)))

left = iter(features)
right = iter(targets)
request = 0
while True:
    request += 1
    try:
        a = next(left)
    except StopIteration:
        print(f"request {request}: left is exhausted, stop")
        break
    try:
        b = next(right)
    except StopIteration:
        print(f"request {request}: took {a} from left, then right is exhausted, stop; {a} is dropped")
        break
    print(f"request {request}: pair {(a, b)}")

pairs = zip(features, targets, strict=True)
print("strict zip created; no error yet")
print("first pair:", next(pairs))
try:
    next(pairs)
except ValueError as error:
    print(type(error).__name__ + ":", error)
```
<!-- out:059-08 -->
```text
default zip: [(4, 1)]
request 1: pair (4, 1)
request 2: took 8 from left, then right is exhausted, stop; 8 is dropped
strict zip created; no error yet
first pair: (4, 1)
ValueError: zip() argument 2 is shorter than argument 1
```

1. `list(zip(features, targets))` prints `[(4, 1)]`: one pair, no warning.
2. `left = iter(features)` and `right = iter(targets)` are the two hidden iterators, made visible.
3. The `while True:` loop is one request per pass. The first `try` asks `left`. The second `try` asks `right`.
4. Request 1 prints the pair `(4, 1)`.
5. In request 2, `left` gives 8 and then `right` raises `StopIteration`. The message printed is the fact the default `zip` hides: 8 was taken and dropped.
6. `pairs = zip(features, targets, strict=True)` creates the strict iterator. The next line prints "no error yet": creating it reads nothing, so it cannot have compared lengths.
7. `next(pairs)` returns `(4, 1)`.
8. The second `next(pairs)` raises `ValueError`. The message is `zip() argument 2 is shorter than argument 1`. Arguments are counted from 1 in this message: argument 1 is `features` and argument 2 is `targets`.

#### Idea 2: a failed request does not give items back

**Say it aloud.** "A failure is not a rewind." Read the original sentence "Nor does a failed request undo consumption" as "items that were taken from an iterator before the error stay taken".

**How to think about it.** After any error in a pipeline of iterators, ask: *where is each input iterator now?* Not "where was it when the last good result came out", but "where is it after the failed attempt". The answer depends on the order in which the inputs were asked, and `zip` asks them from left to right. The documentation states the order as a guarantee: "The left-to-right evaluation order of the iterables is guaranteed."

**In Python, line by line.**

<!-- run:059-09 -->
```python
left = iter([2, 4, 6])
right = iter([10, 20])
pairs = zip(left, right, strict=True)
print(next(pairs), next(pairs))
try:
    next(pairs)
except ValueError as error:
    print(type(error).__name__ + ":", error)
print("left after the failure: ", list(left))
print("right after the failure:", list(right))

left = iter([2, 4, 6])
right = iter([10, 20])
print("short one second:", list(zip(left, right)), "left keeps", list(left))

left = iter([2, 4, 6])
right = iter([10, 20])
print("short one first: ", list(zip(right, left)), "left keeps", list(left))

features = [2, 4, 6]
targets = [10, 20]
if len(features) != len(targets):
    print(f"checked before any work: {len(features)} features but {len(targets)} targets")
```
<!-- out:059-09 -->
```text
(2, 10) (4, 20)
ValueError: zip() argument 2 is shorter than argument 1
left after the failure:  []
right after the failure: []
short one second: [(2, 10), (4, 20)] left keeps []
short one first:  [(10, 2), (20, 4)] left keeps [6]
checked before any work: 3 features but 2 targets
```

1. `left` has three items and `right` has two. Two requests give `(2, 10)` and `(4, 20)`.
2. The third request asks `left` first and takes 6. Then it asks `right`, which is exhausted, and raises `ValueError`.
3. `list(left)` afterwards is `[]`. The 6 was consumed by the request that failed. `list(right)` is `[]` too.
4. The next two blocks use the default `zip` to show that the order of the arguments decides what is lost. With the short input second, `zip(left, right)` takes 6 from `left` before it discovers that `right` is finished: `left keeps []`. With the short input first, `zip(right, left)` asks `right` first, finds it finished and never touches `left` again: `left keeps [6]`.
5. The last three lines are the safer design when both inputs are lists: compare `len(features)` with `len(targets)` before any pair is used. Lists know their lengths. The comparison costs nothing and happens before any parameter is updated.

**Common mistake.** Writing `zip(features, labels)` over a features file and a labels file of different lengths, and trusting the result because the loop ran. With 1,000 features and 990 labels, the loop runs 990 times and ends normally. Ten examples are missing and no message says so. Two repairs, used together: check the lengths first when both inputs have a length, and write `strict=True` so that a mismatch found later is an error and not a short dataset. One limit remains. If the loop stops early (a `break` after the first batch, or a small test run), the strict check has not yet reached the end and has proved nothing about the full lengths.

**Why a researcher cares.** Supervised learning is pairs: an input and its target. Every example whose pair is wrong teaches the model a false fact. A features list that is one record longer than the labels list is the mild case, because the lengths differ and a strict pairing catches it. The severe case is equal lengths with a shift inside, and only a content check catches that: print three pairs and read them. The main tutorial's translation pipeline keeps the two sides of each sentence pair together by index, not by two separate streams: see the loop in [Chapter 23, "A `DataLoader`-free loop"](../../../tutorial/23_reproducing_the_paper.md), where one index list `idx` selects from both `train["src"]` and `train["tgt"]`. This lesson's shuffling snippet (059-19, below) shows the same design at small scale.

## A generator suspends a function between results

A function whose body contains `yield` is a **generator function**. Calling it produces a generator iterator. On a request for the next item, its body runs until yield supplies one value and suspends execution. A later request resumes after that yield, with local names and the execution position retained. Reaching the end, or executing return without another yield, finishes the generator. The [yield-expression reference](https://docs.python.org/3.14/reference/expressions.html#yield-expressions) describes that suspension.

This differs from an ordinary function returning a list. The generator can produce a first item before calculating later ones. It does not run in a background thread, and suspension does not independently schedule more work. The caller's requests drive execution.

Argument expressions are still evaluated when making the call. In `squares(make_values())`, make_values runs to provide the argument before squares receives it. It is the generator body's work that waits. Likewise, a check written inside a generator body waits until iteration begins, even if that check appears textually before the first yield.

Predict this complete trace, including the order of the diagnostic prints:

```python
source = [10, 20, 30]
cursor = iter(source)
alias = iter(cursor)
print(cursor is alias)
print(next(cursor), next(alias))
print(list(cursor))
print(next(cursor, "done"))
print(list(source))

pairs = zip(["a", "b"], [1], strict=True)
print("zip created")
print(next(pairs))
try:
    next(pairs)
except ValueError:
    print("length rejected")

def marked_squares(values):
    print("generator started")
    for value in values:
        print("read", value)
        yield value * value
    print("generator finished")

stream = marked_squares([2, 3])
print("generator created")
print("first", next(stream))
print("rest", list(stream))
print("again", list(stream))
```

Expected output:

```text
True
10 20
[30]
done
[10, 20, 30]
zip created
('a', 1)
length rejected
generator created
generator started
read 2
first 4
read 3
generator finished
rest [9]
again []
```

The first list(cursor) consumes only the remaining thirty. The later list(source) obtains a fresh list traversal. The argument next(stream) must finish before print can display “first”; thus “read 2” precedes “first 4.” The second list(stream) cannot replay the squares. Calling marked_squares again would create another generator, though a reused iterator argument might itself already be exhausted.

A generator expression, such as `(x*x for x in values)`, is a compact lazy producer. Its outer iterable is evaluated and its iterator obtained when the expression is created; later item work happens during consumption. A named generator function is clearer when the process needs checks, several statements, or an explanation of where state changes.

### Step by step: a generator paused and resumed

This part defines a generator function, traces one with its local names shown at every pause, draws its timeline, shows what runs when (the call, the first request, the last request), and then treats the generator expression. The original trace above is not repeated; the snippets here isolate one fact each.

#### Idea 1: `yield` changes what calling the function means

The rules, from the [Python 3.13 language reference, "Yield expressions"](https://docs.python.org/3.13/reference/expressions.html#yield-expressions):

- "Using a `yield` expression in a function’s body causes that function to be a generator function".
- "When a generator function is called, it returns an iterator known as a generator. That generator then controls the execution of the generator function. The execution starts when one of the generator’s methods is called. At that time, the execution proceeds to the first yield expression, where it is suspended again, returning the value of `yield_list` to the generator’s caller".
- "By suspended, we mean that all local state is retained, including the current bindings of local variables, the instruction pointer, the internal evaluation stack, and the state of any exception handling."

The "instruction pointer" is the interpreter's record of which instruction runs next. The [glossary](https://docs.python.org/3.13/glossary.html#term-generator) notes that the single word "generator" is used for both the function and the iterator it returns. This layer says **generator function** for the `def` and **generator** for the iterator.

**Say it aloud.** Read `yield total` as "yield total". By meaning: "hand total to whoever asked, and pause here until asked again". Do not read it as "return total": `return` ends a function and discards its local names, and `yield` pauses it and keeps them. Read `gen = running_total([5, 7, 9])` as "gen is a generator made from running total; its body has not started". Do not say "gen is the running totals": no total has been computed yet.

**How to think about it.**

1. *What kind of object does the call return?* A generator: an iterator. Everything from the first section applies. It has a position, it is read with `next`, it raises `StopIteration` at the end, it can be read once.
2. *Where is its position stored?* In the paused function body: the line it stopped on, and the values of its local names.
3. *Who makes it run?* The caller, by calling `next` (directly, or through a `for` statement, `list`, `sum` and so on). Between requests the generator does nothing. It is not a background thread.
4. *What is fixed and what varies?* The code of the body is fixed. The local names and the paused line vary from request to request.
5. *What would break it?* Expecting the body to run at the call. Reading it twice. Expecting a check at the top of the body to run before the first request.
6. *What is the smallest example?* A body that is the single statement `yield 1`. The first `next` returns 1. The second `next` raises `StopIteration`.

#### Idea 2: the local state at every pause

**By hand, every step.** Trace this generator function for the call `gen = running_total([5, 7, 9])`.

```text
def running_total(values):
    total = 0
    for value in values:
        total = total + value
        yield total
```

| Step | Caller's action | What the body does | Rule used | Locals when control is back with the caller | Caller receives |
|---|---|---|---|---|---|
| 1 | `gen = running_total([5, 7, 9])` | nothing; the parameter is bound | a call returns a generator; the body has not started | `values=[5, 7, 9]` | a generator |
| 2 | `next(gen)` | `total = 0`; loop gives `value = 5`; `total = 0 + 5`; reaches `yield` | "proceeds to the first yield expression, where it is suspended" | `values`, `total=5`, `value=5` | `5` |
| 3 | `next(gen)` | resumes after the `yield`; loop gives `value = 7`; `total = 5 + 7`; reaches `yield` | "all local state is retained" (`total` was still 5) | `values`, `total=12`, `value=7` | `12` |
| 4 | `next(gen)` | resumes; loop gives `value = 9`; `total = 12 + 9`; reaches `yield` | same | `values`, `total=21`, `value=9` | `21` |
| 5 | `next(gen)` | resumes; the loop finds `values` exhausted; the body reaches its end | "If the generator exits without yielding another value, a `StopIteration` exception is raised" | none: the body is finished | `StopIteration` |

Check by a different route: the yielded values must be the partial sums of 5, 7, 9. `5`; `5 + 7 = 12`; `5 + 7 + 9 = 21`. The last equals `sum([5, 7, 9]) = 21`. The table agrees.

**In Python, line by line.** The snippet uses two inspection functions from the standard library module `inspect`. `inspect.getgeneratorstate(gen)` returns one of four names: "`GEN_CREATED`: Waiting to start execution. `GEN_RUNNING`: Currently being executed by the interpreter. `GEN_SUSPENDED`: Currently suspended at a yield expression. `GEN_CLOSED`: Execution has completed." `inspect.getgeneratorlocals(gen)` returns "the mapping of live local variables in generator to their current values" ([Python 3.13 documentation of `inspect`](https://docs.python.org/3.13/library/inspect.html#inspect.getgeneratorstate)). They are tools for looking, used here so that the pause is visible. Ordinary programs do not need them.

<!-- run:059-10 -->
```python
import inspect


def running_total(values):
    total = 0
    for value in values:
        total = total + value
        yield total


gen = running_total([5, 7, 9])


def report(event):
    state = inspect.getgeneratorstate(gen)
    local_names = inspect.getgeneratorlocals(gen)
    print(f"{event:<22} {state:<14} {local_names}")


report("created")
print("first next gave", next(gen))
report("paused at yield")
print("second next gave", next(gen))
report("paused at yield")
print("third next gave", next(gen))
report("paused at yield")
try:
    next(gen)
except StopIteration:
    print("fourth next raised StopIteration")
report("finished")
print("type:", type(gen).__name__, "| iter(gen) is gen:", iter(gen) is gen)
```
<!-- out:059-10 -->
```text
created                GEN_CREATED    {'values': [5, 7, 9]}
first next gave 5
paused at yield        GEN_SUSPENDED  {'values': [5, 7, 9], 'total': 5, 'value': 5}
second next gave 12
paused at yield        GEN_SUSPENDED  {'values': [5, 7, 9], 'total': 12, 'value': 7}
third next gave 21
paused at yield        GEN_SUSPENDED  {'values': [5, 7, 9], 'total': 21, 'value': 9}
fourth next raised StopIteration
finished               GEN_CLOSED     {}
type: generator | iter(gen) is gen: True
```

1. `import inspect` loads the inspection module.
2. The `def running_total(values):` block defines the generator function. The `yield` inside it is what makes it one.
3. `gen = running_total([5, 7, 9])` calls it. The body does not run.
4. `def report(event):` defines a helper. It reads the generator's state and its local names and prints them in one row.
5. `report("created")` prints `GEN_CREATED` and the locals `{'values': [5, 7, 9]}`. Only the parameter exists. `total` does not exist yet, because the line `total = 0` has not run. This is the proof that the call did not start the body.
6. `next(gen)` runs the body to its first `yield`. The caller prints 5. `report` shows `GEN_SUSPENDED` with `total` 5 and `value` 5.
7. The second `next(gen)` resumes. The locals show `total` 12 and `value` 7. The 12 is `5 + 7`: the 5 survived the pause.
8. The third `next(gen)` gives 21 with `value` 9.
9. The fourth `next(gen)` lets the loop end. The body reaches its last line and the request raises `StopIteration`.
10. `report("finished")` prints `GEN_CLOSED` and `{}`: the paused body and its locals are gone.
11. The last line shows the type name `generator` and that `iter(gen) is gen` is `True`: a generator is an iterator, and an iterator is its own iterator.

**Picture.** Read the picture from left to right; the horizontal axis is time, counted in steps of control passing from one side to the other. The upper lane is the caller and the lower lane is the generator's body. A thick bar means "this side is running". The dotted line on the lower lane means "paused". Look first at step 0 to 1: the caller creates the generator and the lower lane stays dotted, because the body has not started. At step 1 a downward arrow labelled `next(gen)` passes control to the body. The body runs (thick orange bar) until an upward arrow labelled `yield 5` passes control and the value back. The box under the paused lane shows the two changing locals: `total=5`, `value=5`. The parameter `values=[5, 7, 9]` also survives every pause; the boxes omit it because it stays the same. The same pattern repeats for 12 and 21. The last downward arrow leads to a body that ends, and the dashed arrow going up is `StopIteration`. Conclude: in this trace exactly one side runs at a time. Each `next` runs the body until it yields or finishes; the final orange interval ends with `StopIteration`, not a yield. An uncaught error can also end a request.

![Timeline with two lanes, caller above and generator body below; control passes down at each next and up at each yield of 5, 12 and 21, and the last request comes back as StopIteration](../../figures/059_generator_timeline.png)

#### Idea 3: what runs at the call, at the first request and at the last

**Say it aloud.** "Arguments are evaluated at the call. The body waits for the first next." And for the end: "a return in a generator ends it; the end reaches the caller as StopIteration."

**How to think about it.** Three moments are easy to confuse. Ask of each line of code: *at which of the three does it run?*

1. *The call* `squares(make_values())`. Python evaluates the argument expression `make_values()` first, as for any call (lesson 034). Then it creates the generator. No line of the body runs.
2. *The first request.* The body runs from its first line to its first `yield`. A check written at the top of the body runs now, not at the call.
3. *The last request.* The body runs from its last `yield` to its end. Any lines after the loop run now. Then `StopIteration` is raised. The rule for `return` in a generator, from the [Python 3.13 reference, "The return statement"](https://docs.python.org/3.13/reference/simple_stmts.html#the-return-statement): "In a generator function, the `return` statement indicates that the generator is done and will cause `StopIteration` to be raised. The returned value (if any) is used as an argument to construct `StopIteration` and becomes the `StopIteration.value` attribute."

**In Python, line by line.** The snippet prints a lettered line before each action of the caller, and the body prints an indented line whenever it runs. Read the output as a record of who ran when.

<!-- run:059-11 -->
```python
def make_values():
    print("   make_values runs")
    return [2, 3]


def squares(values):
    print("   body: started")
    if len(values) == 0:
        raise ValueError("no values")
    for value in values:
        print("   body: about to yield", value * value)
        yield value * value
        print("   body: resumed after the yield of", value * value)
    print("   body: reached its end")
    return "summary text"


print("A. call the generator function")
stream = squares(make_values())
print("B. the call returned a", type(stream).__name__)
print("C. first next")
print("   caller received", next(stream))
print("D. second next")
print("   caller received", next(stream))
print("E. third next")
try:
    next(stream)
except StopIteration as error:
    print("   StopIteration; its value attribute is", repr(error.value))
print("F. a fourth next")
print("   with a default:", next(stream, "nothing left"))
print("G. a check inside the body waits")
bad = squares([])
print("   the call returned; no error yet")
try:
    next(bad)
except ValueError as error:
    print("   first next raised", type(error).__name__ + ":", error)
```
<!-- out:059-11 -->
```text
A. call the generator function
   make_values runs
B. the call returned a generator
C. first next
   body: started
   body: about to yield 4
   caller received 4
D. second next
   body: resumed after the yield of 4
   body: about to yield 9
   caller received 9
E. third next
   body: resumed after the yield of 9
   body: reached its end
   StopIteration; its value attribute is 'summary text'
F. a fourth next
   with a default: nothing left
G. a check inside the body waits
   the call returned; no error yet
   body: started
   first next raised ValueError: no values
```

1. After `A`, the only line printed is `make_values runs`. The argument was evaluated. The body's first line (`body: started`) did not print.
2. `B` confirms that the call returned a `generator`.
3. After `C`, the body prints `started` and `about to yield 4`, and then the caller prints `caller received 4`. The order matters: `next(stream)` must finish before `print` can show its result.
4. After `D`, the first line is `body: resumed after the yield of 4`. The body continued from the line after its `yield`, not from its top.
5. After `E`, the body resumes, the loop ends, the body prints `reached its end` and executes `return "summary text"`. The caller's `next` raises `StopIteration`, and `error.value` is the returned text. A `for` statement or `list` would discard that value; reading it by hand is rarely needed, and it is shown here so that `return` inside a generator is not a mystery.
6. After `F`, a further request with a default returns the default. The generator stays finished.
7. After `G`, `squares([])` is called with an empty list. The call returns and prints "no error yet", although the body contains the check `if len(values) == 0: raise ValueError`. The check runs at the first `next`, where the `ValueError` appears. This is the fact behind the design in the sixth section: a check that must run at the call cannot live in a generator body.

#### Idea 4: generator expressions, and the list that is not a list

The rule, from the [Python 3.13 reference, "Generator expressions"](https://docs.python.org/3.13/reference/expressions.html#generator-expressions): "Variables used in the generator expression are evaluated lazily when the `__next__()` method is called for the generator object (in the same fashion as normal generators). However, the iterable expression in the leftmost `for` clause is immediately evaluated, and the iterator is immediately created for that iterable".

**Say it aloud.** Read `(x * x for x in values)` as "the generator of x times x for x in values". Read `[x * x for x in values]` as "the list of x times x for x in values". The words differ by one, and so do the brackets. Round brackets: lazy, one pass. Square brackets (a list comprehension, lesson 033): eager, a list you can read many times.

**How to think about it.** Ask two questions about any expression of this shape. *When is the work done?* For the list form, at once and completely. For the generator form, one item per request. *How many times can I read the result?* The list, any number of times. The generator, once.

**In Python, line by line.** The function `square` records each call in the list `calls`, so the output shows when the work happens.

<!-- run:059-12 -->
```python
calls = []


def square(x):
    calls.append(x)
    return x * x


eager = [square(x) for x in range(5)]
print("list comprehension built:", eager, "| calls so far:", calls)

calls.clear()
lazy = (square(x) for x in range(5))
print("generator expression built:", type(lazy).__name__, "| calls so far:", calls)
print("next:", next(lazy), "| calls so far:", calls)
print("next:", next(lazy), "| calls so far:", calls)
print("the rest:", list(lazy), "| calls so far:", calls)

losses = (x * x for x in [3, 1, 2])
total = sum(losses)
print("sum:", total)
try:
    worst = max(losses)
except ValueError as error:
    print("max of the same generator:", type(error).__name__ + ":", error)

losses = [x * x for x in [3, 1, 2]]
print("with a list: sum", sum(losses), "max", max(losses))
```
<!-- out:059-12 -->
```text
list comprehension built: [0, 1, 4, 9, 16] | calls so far: [0, 1, 2, 3, 4]
generator expression built: generator | calls so far: []
next: 0 | calls so far: [0]
next: 1 | calls so far: [0, 1]
the rest: [4, 9, 16] | calls so far: [0, 1, 2, 3, 4]
sum: 14
max of the same generator: ValueError: max() iterable argument is empty
with a list: sum 14 max 9
```

1. `eager = [square(x) for x in range(5)]` builds a list. The record `calls` already holds all five inputs: the work is done.
2. `calls.clear()` empties the record. `lazy = (square(x) for x in range(5))` builds a generator. The record is still `[]`: no work has been done.
3. Each `next(lazy)` performs one call. The record grows by one each time: `[0]`, then `[0, 1]`.
4. `list(lazy)` requests the rest. It returns `[4, 9, 16]`, the three items not yet given, and the record now holds all five inputs.
5. `losses = (x * x for x in [3, 1, 2])` is a generator of three squares. `sum(losses)` reads all of it and returns 14.
6. `max(losses)` then asks the same generator, which is exhausted. The real error message is `max() iterable argument is empty`.
7. The repair on the last two lines: build a list with square brackets, and read it twice.

**Common mistake.** Computing two statistics from one generator, as in steps 5 and 6. The error message says "empty", which sends you to look for missing data, when the data was present and was read by the line before. A worse variant raises nothing: `sum` of an exhausted generator is 0, and the number of items in it is 0. How to notice: the second statistic is zero, or an "empty" error appears on data you know is not empty. The repair: if the results are finite and fit in memory, store them in a list once. If they do not fit, make one pass and update every statistic inside that pass.

**Why a researcher cares.** Generators are how large datasets are read without loading them: a file object gives one line at a time, and a streaming dataset gives one record at a time. [Chapter 46](../../../tutorial/46_huggingface_ecosystem.md) of the main tutorial describes a streaming reader whose "records are obtained through iteration, not ordinary table indexing", with map and filter steps that "execute as records are consumed". A reader who thinks of that object as a list will try to index it, take its length or read it twice. In this repository's own code, `Module.named_parameters` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) (lines 45 to 55) is a generator function: it contains `yield` and `yield from`. (`yield from other` hands out every item of another iterable in turn, as a loop with `yield` in its body would.) Its caller `zero_grad`, defined directly after it (lines 57 to 59), makes a new call each time it needs the parameters, which is the correct habit.

## Functions can be arguments without being called immediately

A **callable** is an object that supports a call using parentheses. An ordinary function is callable. `transform = square` binds a function object to another name; `transform = square(3)` instead calls square immediately and stores its result. A function passed to another function for later use is often called a **callback**.

Our batcher accepts a transform callback and calls it once after each successful item retrieval. The callback may itself raise an exception. `callable(transform)` checks that calling is supported, not that it accepts one argument, preserves units, returns a number, or avoids effects. A function requiring two arguments can pass callable and fail when used with one. Its mathematical domain and its signature—the parameters it accepts—remain additional obligations.

An identity function returns its argument unchanged. As the batcher's default transformation it makes the same batching logic usable without a numerical conversion. The default function object is selected when batches is defined, following lesson034's default-argument rule; no transformation is performed merely by storing that default.

### Step by step: passing a function without calling it

This part separates two expressions that differ by a pair of parentheses, `square` and `square(3)`, shows what `callable` does and does not check, and shows the error each wrong move produces.

#### Idea 1: the function object against the result of a call

The rule for `callable`, from the [Python 3.13 documentation](https://docs.python.org/3.13/library/functions.html#callable): "Return `True` if the *object* argument appears callable, `False` if not. If this returns `True`, it is still possible that a call fails, but if it is `False`, calling *object* will never succeed."

**Say it aloud.** Read `transform = square` as "transform is the function square" (no call happens). Read `result = square(3)` as "result is square of three" (a call happens now, and `result` is the number 9). When you speak about code, say "pass square" for the first and "pass square of three" for the second. If you hear yourself say "pass the square function of three", stop: that sentence does not say which one you mean.

**How to think about it.**

1. *What kind of object is `square`?* A function object. A `def` statement creates it and binds the name (lesson 034). It can be bound to other names, stored in a list and passed as an argument, like any object.
2. *What kind of object is `square(3)`?* Whatever the function returns: here, the integer 9.
3. *What do parentheses after a name mean?* "Call this now." No parentheses: "this object, to be called later by someone else". A function passed to be called later is a **callback**.
4. *What does `callable(f)` establish?* Only that `f` supports being called in some way. It says nothing about how many arguments `f` needs, what it accepts or what it returns.
5. *What would break it?* Passing the result of a call where a function was expected. Passing a function that needs two arguments to code that calls it with one.
6. *What is the smallest example?* The identity function, `def identity(value): return value`. It is the callback that changes nothing.

**In Python, line by line.**

<!-- run:059-13 -->
```python
def square(x):
    return x * x


transform = square
result = square(3)
print("transform is square:", transform is square)
print("type of transform:", type(transform).__name__, "| type of result:", type(result).__name__)
print("transform(4):", transform(4))
print("callable(transform):", callable(transform), "| callable(result):", callable(result))


def apply_to_each(values, transform):
    out = []
    for value in values:
        out.append(transform(value))
    return out


print("pass the function:", apply_to_each([1, 2, 3], square))
try:
    apply_to_each([1, 2, 3], square(3))
except TypeError as error:
    print("pass a call's result:", type(error).__name__ + ":", error)


def add(a, b):
    return a + b


print("callable(add):", callable(add))
try:
    apply_to_each([1, 2, 3], add)
except TypeError as error:
    print("wrong number of parameters:", type(error).__name__ + ":", error)
print("empty input never calls it:", apply_to_each([], add))


def identity(value):
    return value


print("identity:", apply_to_each([1, 2, 3], identity))
```
<!-- out:059-13 -->
```text
transform is square: True
type of transform: function | type of result: int
transform(4): 16
callable(transform): True | callable(result): False
pass the function: [1, 4, 9]
pass a call's result: TypeError: 'int' object is not callable
callable(add): True
wrong number of parameters: TypeError: add() missing 1 required positional argument: 'b'
empty input never calls it: []
identity: [1, 2, 3]
```

1. `def square(x): return x * x` creates a function object and binds `square` to it.
2. `transform = square` binds a second name to the same function object. `transform is square` prints `True`. Nothing was called.
3. `result = square(3)` calls the function. `result` is 9.
4. The type names differ: `function` for `transform`, `int` for `result`. `transform(4)` calls through the second name and gives 16.
5. `callable(transform)` is `True` and `callable(result)` is `False`: an integer cannot be called.
6. `def apply_to_each(values, transform):` defines a function that receives a callback and calls it once per item: `out.append(transform(value))`. This is the shape of the batcher's use of `transform` in the next section.
7. `apply_to_each([1, 2, 3], square)` passes the function. The result is `[1, 4, 9]`.
8. `apply_to_each([1, 2, 3], square(3))` passes the integer 9. The failure appears inside `apply_to_each`, at the first attempt to call it: `'int' object is not callable`.
9. `def add(a, b):` defines a function with two parameters. `callable(add)` is `True`.
10. `apply_to_each([1, 2, 3], add)` fails at the first call: `add() missing 1 required positional argument: 'b'`. `callable` could not have predicted this.
11. `apply_to_each([], add)` returns `[]` with no error. With no items, the callback is never called, so its wrong signature is never discovered. A **signature** is the list of parameters a function accepts.
12. `apply_to_each([1, 2, 3], identity)` returns the items unchanged.

**Common mistake.** Writing `transform=square(3)` when `transform=square` was meant (steps 7 and 8). The message `'int' object is not callable` appears far from the line with the mistake: it is raised where the callback is used, not where it was passed. How to notice: read the message as "something that should be a function is an int", then search for the place where that argument was passed and look for parentheses that should not be there. The opposite slip, forgetting the parentheses when you do want the result, gives output such as `<function square at 0x...>` where a number was expected.

**Why a researcher cares.** Model code passes operations as arguments all the time. In [code/transformer.py](../../../code/transformer.py), line 140, `SublayerConnection.forward(self, x, sublayer)` receives a callable named `sublayer` and calls it on line 142 or 143. Line 159 passes one without calling it: `self.sub2(x, self.ffn)`. Line 158 passes `lambda y: self.self_attn(y, y, y, src_mask)`. A **lambda** is a function written inline as one expression: `lambda y: E` is a function that takes `y` and returns `E`. If line 159 read `self.ffn(x)` in place of `self.ffn`, the feed-forward layer would run too early, on the wrong input, and `sublayer(...)` would then try to call a tensor. [Transformer line by line, part 4](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md), section 4.7, reads `SublayerConnection` one line at a time. Data pipelines use the same idea: a dataset takes a `transform` callback, and a loader takes a function that joins examples into a batch.

## Separate eager configuration checks from lazy item processing

Our contract accepts an iterable, a strictly positive integer batch size excluding bool, and a callable transform. Invalid size or callback is rejected at the batches call. Iterability is requested there too. Items are obtained and transformed only when the returned generator is consumed. For arbitrary custom sources, even obtaining an iterator may execute source-defined code; the batcher cannot promise that every source has a side-effect-free iter operation.

The public batches function contains no yield. It validates configuration and returns a separate generator helper. The leading underscore on `_batch_iterator` marks it as an implementation helper by convention, not as an access restriction. Using two top-level functions avoids introducing closures or relying on hidden enclosing state.

```python
def identity(value):
    return value

def _batch_iterator(iterator, size, transform):
    pending = []
    for value in iterator:
        pending.append(transform(value))
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)

def batches(values, size, transform=identity):
    if type(size) is not int or size <= 0:
        raise ValueError("batch size must be a positive integer")
    if not callable(transform):
        raise TypeError("transform must be callable")
    iterator = iter(values)
    return _batch_iterator(iterator, size, transform)

def twice(value):
    return 2 * value

def natural_numbers():
    number = 0
    while True:
        yield number
        number += 1

stream = batches(range(5), 2, transform=twice)
print("first", next(stream))
print("remaining", list(stream))
print("empty", list(batches([], 3)))
try:
    batches([1, 2], 0)
except ValueError:
    print("size rejected at call")
try:
    batches([1, 2], 2, transform=7)
except TypeError:
    print("callback rejected at call")
endless = batches(natural_numbers(), 3)
print("infinite prefix", next(endless), next(endless))
```

Expected output:

```text
first (0, 2)
remaining [(4, 6), (8,)]
empty []
size rejected at call
callback rejected at call
infinite prefix (0, 1, 2) (3, 4, 5)
```

The tuple conversion fixes each emitted batch's outer membership. Rebinding pending to a new list does not change an earlier tuple. If a transformed item is itself mutable, however, the tuple still references that item. This is not a deep copy or an immutable snapshot of all reachable data.

### Step by step: building the batcher one line at a time

**A correction to the text above.** The sentence about two top-level functions uses “closures” before defining the term. A **closure** is an inner function that keeps access to variables from an enclosing function, even after that enclosing call has returned. That retained state is what “hidden enclosing state” means here. This batcher instead passes `iterator`, `size` and `transform` explicitly to a separate helper.

This part builds batching in three versions, each fixing a limit of the one before: slices of a list, a generator over any iterable, and the two-function design of the original text with its checks at the call. Then it runs the classic data-pipeline bugs for real: a batch list that overwrites itself, a lost remainder, a short last batch that distorts an average, shuffling without a seed, shuffling inputs and targets separately, and a loader that serves one epoch only. It ends by connecting the batcher to a training loop.

A **batch** is a group of consecutive items handled together. The **batch size** is the largest number of items a batch may hold; this lesson writes it `k` in mathematics and `size` in code. **Batching** is cutting a stream into consecutive batches.

#### Idea 1: version 1, slices of a list

**Say it aloud.** Read `range(0, len(items), size)` as "range from zero to the length of items in steps of size": the start index of each batch. Read `items[start:start + size]` as "items from start up to, not including, start plus size".

**How to think about it.** With a list in hand, batching is arithmetic on indices. Batch `j` starts at index `j * size`. A slice that runs past the end of a list is cut off at the end without an error (lesson 033), so the last batch is short when the length is not a multiple of the size. Ask what this version requires: a length and slicing. An iterator has neither. So version 1 works for lists and fails for streams.

**By hand, every step.** Batch `[1, 2, 3, 4, 5, 6, 7]` with `size = 3`.

1. `len(items)` is 7. (Count the items.)
2. `range(0, 7, 3)` gives the starts 0, 3, 6. (Start at 0; add 3 while the result is below 7: 0, 3, 6; the next, 9, is not below 7.)
3. Start 0: stop is `0 + 3 = 3`. The slice `items[0:3]` holds indices 0, 1, 2: `[1, 2, 3]`.
4. Start 3: stop is `3 + 3 = 6`. The slice `items[3:6]` holds indices 3, 4, 5: `[4, 5, 6]`.
5. Start 6: stop is `6 + 3 = 9`. The list ends at index 6, so the slice `items[6:9]` holds index 6 only: `[7]`.
6. Convert each list slice with `tuple(...)`: `tuple([1, 2, 3])` gives `(1, 2, 3)`, `tuple([4, 5, 6])` gives `(4, 5, 6)`, and `tuple([7])` gives `(7,)`. The comma marks a one-item tuple; `(7)` alone is just the integer 7.
7. Result: three batches of lengths 3, 3, 1.

Check by a different route: the lengths must add to the number of items. `3 + 3 + 1 = 7`. And joining the batches in order gives back `1, 2, 3, 4, 5, 6, 7` with nothing missing and nothing twice.

#### Idea 2: version 2, a generator that needs only the next item

**Say it aloud.** Read `pending.append(value)` as "append value to pending". Read `if len(pending) == size:` as "if pending is full". Read `yield tuple(pending)` as "hand out a tuple copy of pending and pause here". Read `pending = []` as "bind pending to a new empty list". Read the final `if pending:` as "if anything is left over". An empty list counts as false in an `if` and a non-empty list counts as true: the [Python 3.13 documentation of truth value testing](https://docs.python.org/3.13/library/stdtypes.html#truth-value-testing) lists "empty sequences and collections" among the objects considered false.

**How to think about it.** Give up the length and the slices. Keep one small list, `pending`, that collects items until it is full. Ask at each line: *what does `pending` hold now, and what has already been handed out?* Four facts guide the design.

1. The source is read with a `for` statement, so any iterable works, including one that never ends.
2. A full `pending` is handed out with `yield`, so the consumer receives one batch at a time. `pending` holds at most `size` item references; the source can have its own storage.
3. The batch is handed out as a tuple. This fixes its outer membership: resetting `pending` cannot replace its members. It does not freeze the objects those members reference. A source that reuses and edits one list can change the contents seen through an earlier batch. The ownership example in snippet 059-22 shows this distinction.
4. After the loop, a non-empty `pending` is the short last batch. It must be yielded too, or its items are lost.

**By hand, every step.** Trace `batches_one_at_a_time(iter([1, 2, 3, 4, 5, 6, 7]), 3)`, consumed by a `for` statement. The table lists every pass through the generator's loop.

| Step | Item read | `pending` after `append` | `len(pending) == 3`? | Action | `pending` after the action | Batches given so far |
|---|---|---|---|---|---|---|
| 1 | 1 | `[1]` | no | read on | `[1]` | none |
| 2 | 2 | `[1, 2]` | no | read on | `[1, 2]` | none |
| 3 | 3 | `[1, 2, 3]` | yes | yield `(1, 2, 3)`; pause; on resuming, `pending = []` | `[]` | `(1, 2, 3)` |
| 4 | 4 | `[4]` | no | read on | `[4]` | 1 batch |
| 5 | 5 | `[4, 5]` | no | read on | `[4, 5]` | 1 batch |
| 6 | 6 | `[4, 5, 6]` | yes | yield `(4, 5, 6)`; pause; on resuming, `pending = []` | `[]` | 2 batches |
| 7 | 7 | `[7]` | no | read on | `[7]` | 2 batches |
| 8 | source exhausted | `[7]` | — | loop ends; `if pending:` is true; yield `(7,)` | `[7]` | 3 batches |
| 9 | — | — | — | the body reaches its end: `StopIteration` | — | 3 batches |

Check by a different route: version 1 gave `(1, 2, 3)`, `(4, 5, 6)`, `(7,)` for the same input. Version 2 gives the same three batches by a method that never asked for a length.

**In Python, line by line.** Both versions, with a `print` at each event. Lines indented by four spaces are printed by the generator's body. Lines indented by two are printed by the consumer.

<!-- run:059-14 -->
```python
def batches_by_slices(items, size):
    out = []
    for start in range(0, len(items), size):
        stop = start + size
        print(f"  start={start} stop={stop} slice={items[start:stop]}")
        out.append(tuple(items[start:stop]))
    return out


def batches_one_at_a_time(values, size):
    pending = []
    for value in values:
        pending.append(value)
        print(f"    read {value}: pending={pending}")
        if len(pending) == size:
            print(f"    full: yield {tuple(pending)}")
            yield tuple(pending)
            pending = []
            print(f"    resumed: pending={pending}")
    if pending:
        print(f"    source ended with a remainder: yield {tuple(pending)}")
        yield tuple(pending)
    print("    source ended: the generator finishes")


records = [1, 2, 3, 4, 5, 6, 7]
print("version 1, slices of a list:")
print(" ", batches_by_slices(records, 3))

print("version 2, a generator over any iterable:")
stream = batches_one_at_a_time(iter(records), 3)
print("  generator created; nothing read yet")
number = 0
for batch in stream:
    print(f"  consumer received batch {number}: {batch}")
    number += 1
print("  batches received:", number)
```
<!-- out:059-14 -->
```text
version 1, slices of a list:
  start=0 stop=3 slice=[1, 2, 3]
  start=3 stop=6 slice=[4, 5, 6]
  start=6 stop=9 slice=[7]
  [(1, 2, 3), (4, 5, 6), (7,)]
version 2, a generator over any iterable:
  generator created; nothing read yet
    read 1: pending=[1]
    read 2: pending=[1, 2]
    read 3: pending=[1, 2, 3]
    full: yield (1, 2, 3)
  consumer received batch 0: (1, 2, 3)
    resumed: pending=[]
    read 4: pending=[4]
    read 5: pending=[4, 5]
    read 6: pending=[4, 5, 6]
    full: yield (4, 5, 6)
  consumer received batch 1: (4, 5, 6)
    resumed: pending=[]
    read 7: pending=[7]
    source ended with a remainder: yield (7,)
  consumer received batch 2: (7,)
    source ended: the generator finishes
  batches received: 3
```

Version 1:

1. `for start in range(0, len(items), size):` visits the starts 0, 3, 6.
2. `stop = start + size` is the index one past the last index wanted.
3. The printed rows show the three slices, the last one cut off at the end of the list (`stop=9`, slice `[7]`).
4. `out.append(tuple(items[start:stop]))` stores each batch, and the function returns the whole list of batches. It is eager: all batches exist before the caller sees the first.

Version 2:

5. `stream = batches_one_at_a_time(iter(records), 3)` creates the generator. The line "generator created; nothing read yet" prints before any `read` line: the body has not started. `iter(records)` is passed to make the point that an iterator, which has no length, is enough.
6. The `for batch in stream:` statement makes the first request. The body reads 1, 2, 3 (three `read` lines), finds `pending` full and yields.
7. The consumer prints `received batch 0` before the body prints `resumed`. The body is paused on its `yield` line while the consumer works.
8. At the next request the body resumes, executes `pending = []` and reads on. The same pattern gives batch 1.
9. After reading 7 the source is exhausted. The `for` loop inside the body ends, `if pending:` is true, and the body yields the remainder `(7,)`.
10. At the last request the body resumes after that `yield`, prints that it finishes, and ends. The consumer's `for` statement receives `StopIteration` and stops. It received 3 batches.

**Picture.** Look first at the row of seven boxes: the items `x0` to `x6` in the order the source gives them. The fill pattern of a box shows its batch: diagonal lines for batch 0, dots for batch 1, crosses for batch 2. Above each box is the number of items `pending` holds after that item is read: 1, 2, 3, then 1, 2, 3, then 1. Where it reaches 3 the label is bold and marked "full: yield". The last item leaves `pending` holding 1 when the source ends, marked "source ends: yield the rest". Below the boxes, the double arrows mark each batch with its index range. Conclude from the title line: `7 = 2 × 3 + 1` gives two full batches and one short one, and batch `j` holds the indices from `j·k` up to `min((j+1)·k, n) − 1`.

![Seven items in a row cut into batches of three, three and one, with the size of the pending list above each item and the index range of each batch below](../../figures/059_batching_partition.png)

**Common mistake.** Two wrong versions of the generator, each one line away from the correct one. Both run without an error.

<!-- run:059-15 -->
```python
def clears_the_same_list(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield pending
            pending.clear()
    if pending:
        yield pending


def forgets_the_remainder(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []


def correct(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


records = [1, 2, 3, 4, 5, 6, 7]
print("correct:              ", list(correct(records, 3)))

collected = list(clears_the_same_list(records, 3))
print("clears the same list: ", collected)
print("  all three are one object:", collected[0] is collected[1] is collected[2])
print("  used one batch at a time:", [sum(batch) for batch in clears_the_same_list(records, 3)])

short = list(forgets_the_remainder(records, 3))
print("forgets the remainder:", short)
print("  items in:", len(records), "| items out:", sum(len(batch) for batch in short))
```
<!-- out:059-15 -->
```text
correct:               [(1, 2, 3), (4, 5, 6), (7,)]
clears the same list:  [[7], [7], [7]]
  all three are one object: True
  used one batch at a time: [6, 15, 7]
forgets the remainder: [(1, 2, 3), (4, 5, 6)]
  items in: 7 | items out: 6
```

1. `clears_the_same_list` yields the list `pending` itself and then empties it with `pending.clear()`. Every batch it hands out is the same list object. `list(...)` collects three references to that one list, and by the time `list` finishes, the list holds only the last remainder. The collected result is `[[7], [7], [7]]`: three batches, all wrong, and `collected[0] is collected[1] is collected[2]` is `True`. This is a chained identity test. It means `(collected[0] is collected[1]) and (collected[1] is collected[2])`, with the middle expression evaluated only once. Say: “the first is the second, and the second is the third.” It does not compare the Boolean result of the first test with the third list.
2. The next line shows why this bug survives testing. A consumer that uses each batch before asking for the next one (`sum(batch)` inside a comprehension) gets the right sums, `[6, 15, 7]`. The fault appears only when batches are kept: stored in a list, or queued for another worker. Repair: yield a tuple with its own outer membership (`tuple(pending)`), and bind `pending` to a new list. Mutable members are still shared; this repair prevents the outer-list bug shown here.
3. `forgets_the_remainder` has no `if pending:` after its loop. Seven items go in and six come out. The last item is never used, in any epoch, and nothing reports it. How to notice: count. Items in must equal items out.

#### Idea 3: version 3, checks at the call and work at the request

**Say it aloud.** "Configuration is checked eagerly, at the call. Items are processed lazily, at each request." **Configuration** means the arguments that set up the work: the batch size and the callback. Read `type(size) is not int` as "the type of size is not exactly int".

**How to think about it.** Version 2 has no size check. With size 0, `len(pending)` grows through 1, 2, 3 and never equals 0; a finite source `[1, 2, 3]` therefore becomes one batch `(1, 2, 3)` at exhaustion. An endless source keeps accumulating items without yielding. Adding a check inside that generator, as `lazy_checks` does below, rejects the size only at the first request. That request may be far from the bad call. To reject the size at the call, divide the work between two functions.

1. The public function `batches` has no `yield`. It is an ordinary function, so it runs at the call. It checks `size`, checks `transform`, calls `iter(values)` (which fails at once if `values` is not iterable), and returns a generator made by the helper.
2. The helper `_batch_iterator` contains the `yield`. It assumes its arguments are valid.

Why `type(size) is not int` and not a looser test? Because `True` is an instance of `int` in Python (lesson 031: `bool` is a kind of `int`, and `True == 1`). A batch size of `True` is almost certainly a slip, such as a flag passed in the wrong position. The exact-type test rejects `True` and `2.0`; the test `size <= 0` rejects zero and negative integers. The `or` checks its left side first. If `type(size) is not int` is true, it skips the right side: this is **short-circuit evaluation**. Thus `"3"` and `None` reach our `ValueError` without attempting an invalid comparison with zero. Only an exact integer reaches `size <= 0`.

**In Python, line by line.** The first three definitions are the original text's code, unchanged. `lazy_checks` is the flawed alternative: the same check, placed inside one generator function.

<!-- run:059-16 -->
```python
def identity(value):
    return value


def _batch_iterator(iterator, size, transform):
    pending = []
    for value in iterator:
        pending.append(transform(value))
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def batches(values, size, transform=identity):
    if type(size) is not int or size <= 0:
        raise ValueError("batch size must be a positive integer")
    if not callable(transform):
        raise TypeError("transform must be callable")
    iterator = iter(values)
    return _batch_iterator(iterator, size, transform)


def lazy_checks(values, size, transform=identity):
    if type(size) is not int or size <= 0:
        raise ValueError("batch size must be a positive integer")
    pending = []
    for value in values:
        pending.append(transform(value))
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


for size in (0, True, 2.0, -1):
    try:
        batches([1, 2, 3], size)
    except ValueError as error:
        print(f"batches(..., {size!r}): rejected at the call: {error}")

try:
    batches(5, 2)
except TypeError as error:
    print("batches(5, 2): rejected at the call:", error)

stream = lazy_checks([1, 2, 3], 0)
print("lazy_checks(..., 0): the call returned a", type(stream).__name__)
try:
    next(stream)
except ValueError as error:
    print("lazy_checks(..., 0): rejected only at the first next:", error)

print("isinstance(True, int):", isinstance(True, int), "| type(True) is int:", type(True) is int)
print("accepted:", list(batches([1, 2, 3], 1)))
```
<!-- out:059-16 -->
```text
batches(..., 0): rejected at the call: batch size must be a positive integer
batches(..., True): rejected at the call: batch size must be a positive integer
batches(..., 2.0): rejected at the call: batch size must be a positive integer
batches(..., -1): rejected at the call: batch size must be a positive integer
batches(5, 2): rejected at the call: 'int' object is not iterable
lazy_checks(..., 0): the call returned a generator
lazy_checks(..., 0): rejected only at the first next: batch size must be a positive integer
isinstance(True, int): True | type(True) is int: False
accepted: [(1,), (2,), (3,)]
```

1. The loop tries four bad sizes with `batches`. Each is "rejected at the call": the `ValueError` is raised by the line `batches([1, 2, 3], size)` itself, before any generator exists.
2. `batches(5, 2)` is rejected at the call too, by `iter(values)`: `'int' object is not iterable`. The message comes from Python, not from the batcher.
3. `stream = lazy_checks([1, 2, 3], 0)` returns a generator without complaint. The same bad size was accepted, for now.
4. `next(stream)` raises the `ValueError`. The check ran when the body started.
5. `isinstance(True, int)` is `True` and `type(True) is int` is `False`. (`isinstance(x, T)` asks whether `x` is of type `T` or of a type built on `T`.) This is why the contract uses the exact-type test.
6. `batches([1, 2, 3], 1)` is accepted and gives three one-item tuples.

#### Idea 4: the last short batch

**Say it aloud.** "Seven items in batches of three: three, three, one. The last batch is short." And for averages: "equal batch sizes guarantee that the mean of the batch means equals the mean over examples. Unequal sizes do not give that guarantee."

**How to think about it.** A **per-example loss** is a numerical error score for one prediction against its target; a smaller score means less error under that scoring rule. A **mean loss** is the sum of these scores divided by the number of examples. A short last batch is correct behaviour, and it has three consequences to decide about. Ask each one before training.

1. *Averages.* If a program averages one mean loss per batch, the short batch's examples get more weight each than the others. Lesson 005 called this a mean of rates with unequal denominators. Different weights can still happen to give the same answer: seven losses all equal to 5, in batches of lengths 3, 3, 1, give batch means 5, 5, 5 and both overall means equal 5. Use batch-size weights to obtain the per-example mean for every possible set of losses.
2. *Dropping it.* Many loaders can drop the short batch so that every batch has the same shape. Then some examples are unused in that epoch. Without shuffling, they are the same examples every epoch: the tail of the data is never trained on.
3. *Shape.* Code that assumes every batch has exactly `k` items (a fixed-size array, a division by `k`) is wrong on the short batch.

**By hand, every step.** Seven per-example losses, `[2, 4, 6, 8, 10, 12, 30]`, batch size 3.

1. Batches: `(2, 4, 6)`, `(8, 10, 12)`, `(30,)`. (The grouping rule: three, three, one.)
2. Batch means: `(2 + 4 + 6)/3 = 12/3 = 4`; `(8 + 10 + 12)/3 = 30/3 = 10`; `30/1 = 30`. (Mean = sum divided by count.)
3. Mean of the three batch means: `(4 + 10 + 30)/3 = 44/3`, about 14.67. (Each batch counted once.)
4. Mean over the seven examples: `(2 + 4 + 6 + 8 + 10 + 12 + 30)/7 = 72/7`, about 10.29. (Each example counted once.)
5. The two differ by `44/3 − 72/7 = 308/21 − 216/21 = 92/21`, about 4.38. (Common denominator 21.)
6. The cause: in step 3 the example with loss 30 has weight `1/3`. In step 4 it has weight `1/7`.

Check by a different route: weight each batch mean by its batch size. `(3 × 4 + 3 × 10 + 1 × 30)/(3 + 3 + 1) = (12 + 30 + 30)/7 = 72/7`. The size-weighted mean of the batch means equals the mean over examples, as lesson 005 showed in general.

**In Python, line by line.** `fractions.Fraction` (lesson 035) keeps the arithmetic exact.

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-17 -->
```python
from fractions import Fraction


def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


losses = [2, 4, 6, 8, 10, 12, 30]
size = 3

batch_means = []
for batch in batches(losses, size):
    mean = Fraction(sum(batch), len(batch))
    batch_means.append(mean)
    print(f"batch {batch}: {len(batch)} items, mean {mean}")

mean_of_means = sum(batch_means) / len(batch_means)
example_mean = Fraction(sum(losses), len(losses))
print("mean of batch means:", mean_of_means, "=", float(mean_of_means))
print("mean over examples: ", example_mean, "=", round(float(example_mean), 4))

total = 0
count = 0
for batch in batches(losses, size):
    total += sum(batch)
    count += len(batch)
print("sum and count carried across batches:", Fraction(total, count))

n = len(losses)
full, remainder = divmod(n, size)
print(f"n={n}, k={size}: {full} full batches, remainder {remainder}")
print("drop the short batch: items never used =", remainder)
```
<!-- out:059-17 -->
```text
batch (2, 4, 6): 3 items, mean 4
batch (8, 10, 12): 3 items, mean 10
batch (30,): 1 items, mean 30
mean of batch means: 44/3 = 14.666666666666666
mean over examples:  72/7 = 10.2857
sum and count carried across batches: 72/7
n=7, k=3: 2 full batches, remainder 1
drop the short batch: items never used = 1
```

1. The first loop consumes the batches and prints each with its size and its mean: 4, 10 and 30.
2. `mean_of_means` is `44/3`. `example_mean` is `72/7`. They match steps 3 and 4 of the hand calculation.
3. The second loop is the repair for a stream: carry a running `total` and a running `count` across batches and divide once at the end. It gives `72/7`.
4. `divmod(n, size)` returns the quotient and the remainder of a division as a pair: `divmod(7, 3)` is `(2, 1)`. Two full batches, remainder 1.
5. The last line states the cost of dropping the short batch: one item is never used.

#### Idea 5: shuffling, seeds and pairs

To **shuffle** is to put items into a random order. Training usually shuffles the examples before each epoch so that batch membership can vary from epoch to epoch. A new shuffle can repeat an earlier order. A program cannot produce true randomness by arithmetic; it uses a **pseudo-random number generator**: a procedure that produces a long sequence of numbers that look random and are fully determined by a starting number, the **seed**. (This "generator" is a different thing from a Python generator. The shared word is an accident of naming.) The rules, from the [Python 3.13 documentation of `random`](https://docs.python.org/3.13/library/random.html):

- `random.shuffle(x)`: "Shuffle the sequence *x* in place."
- `random.seed(a=None)`: "If *a* is omitted or `None`, the current system time is used. If randomness sources are provided by the operating system, they are used instead of the system time".
- "By reusing a seed value, the same sequence should be reproducible from run to run as long as multiple threads are not running."
- `random.Random([seed])` is the "Class that implements the default pseudo-random number generator used by the `random` module." Calling `random.Random(0)` makes a separate generator object with seed 0 that has its own `shuffle` method.

**Say it aloud.** Read `rng = random.Random(0)` as "r-n-g is a random number generator seeded with zero". Read `rng.shuffle(order)` as "shuffle order in place, using r-n-g". "In place" means the list itself is rearranged and no new list is returned.

**How to think about it.**

1. *What is shuffled?* The list passed in, in place. To keep the original order, shuffle a copy.
2. *What decides the order?* The seed and the number of random draws made so far. Same seed, same history, same order.
3. *What if no seed is given?* Python uses operating-system randomness, or system time if that source is absent. The starting state is not fixed by your code. Without a recorded seed, saved random-generator state or saved permutation, a later run cannot be expected to reproduce the order. `rng.getstate()` captures the current state; `rng.setstate(saved)` restores it. With the same input list and subsequent calls, restoring that state reproduces the shuffle, even if no explicit seed was supplied.
4. *What must stay together?* An input and its target. Shuffle one list of positions, and use it to read both.
5. *Where is the generator made?* Once, before the epoch loop. Each epoch then continues the same sequence and shuffles again; it can repeat an order by chance. A generator made again with the same seed inside the loop gives every epoch the same order.

**In Python, line by line.**

<!-- run:059-18 -->
```python
import random
from math import factorial

records = list(range(10))


def shuffled_copy(seed):
    rng = random.Random(seed)
    order = list(records)
    rng.shuffle(order)
    return order


print("seed 0:      ", shuffled_copy(0))
print("seed 0 again:", shuffled_copy(0))
print("seed 1:      ", shuffled_copy(1))
print("records untouched:", records)

first = list(range(20))
second = list(range(20))
random.Random(0).shuffle(first)
random.Random(1).shuffle(second)
print("two fixed seeds give the same order:", first == second)
print("both still hold the same items:", sorted(first) == sorted(second))

print("possible orders of 20 items:", factorial(20))
print("uniform independent match probability:", f"{1 / factorial(20):.2e}")

rng = random.Random(7)
saved = rng.getstate()
first = list(range(20))
rng.shuffle(first)
rng.setstate(saved)
second = list(range(20))
rng.shuffle(second)
print("restoring state reproduces the order:", first == second)

rng = random.Random(0)
print("one seeded generator, reused across epochs:")
for epoch in range(3):
    order = list(range(6))
    rng.shuffle(order)
    print(f"  epoch {epoch}: {order}")

print("seeded again inside the loop:")
for epoch in range(3):
    rng = random.Random(0)
    order = list(range(6))
    rng.shuffle(order)
    print(f"  epoch {epoch}: {order}")
```
<!-- out:059-18 -->
```text
seed 0:       [7, 8, 1, 5, 3, 4, 2, 0, 9, 6]
seed 0 again: [7, 8, 1, 5, 3, 4, 2, 0, 9, 6]
seed 1:       [6, 8, 9, 7, 5, 3, 0, 4, 1, 2]
records untouched: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
two fixed seeds give the same order: False
both still hold the same items: True
possible orders of 20 items: 2432902008176640000
uniform independent match probability: 4.11e-19
restoring state reproduces the order: True
one seeded generator, reused across epochs:
  epoch 0: [4, 2, 1, 0, 5, 3]
  epoch 1: [4, 0, 1, 5, 2, 3]
  epoch 2: [5, 3, 0, 2, 1, 4]
seeded again inside the loop:
  epoch 0: [4, 2, 1, 0, 5, 3]
  epoch 1: [4, 2, 1, 0, 5, 3]
  epoch 2: [4, 2, 1, 0, 5, 3]
```

1. `shuffled_copy(seed)` makes a generator with the given seed, copies `records` with `list(records)`, shuffles the copy and returns it.
2. Seed 0 twice gives the same order twice. Seed 1 gives a different order. `records` is untouched, because the copy was shuffled.
3. The next block shuffles two lists of 20 items with seeds 0 and 1. Fixed seeds make this demonstration repeatable: these orders differ, so the comparison prints `False`. This is not a guarantee about arbitrary shuffles. Read `20!` as “twenty factorial”: `20 × 19 × … × 1`. The first position has 20 choices, the next has 19 remaining choices, and so on. Multiplying gives `20! = 2,432,902,008,176,640,000` possible orders (lesson 019); `factorial(20)` from `math` computes that product. Under an independent, uniform shuffle model, exactly one second order matches the first, so the probability is `1/20! ≈ 4.11 × 10⁻¹⁹`, rounded to three significant figures. The format `.2e` prints scientific notation with two digits after its leading digit, so three significant figures. Small is not zero. The next printed comparison restores a saved state and repeats the shuffle of the same initial list: it gives `True`. The code uses a fixed seed to make the whole snippet reproducible; state restoration also works after `random.Random()` with no seed.
4. In the next block one seeded generator is made before the loop. The three epochs receive three different orders, and running the program again prints the same three orders.
5. In the final block the generator is made again with seed 0 inside the loop. Every epoch receives the same order. Reshuffling has been cancelled without any error.

The exact orders printed above are specific to this Python version: the documentation guarantees that the same seed reproduces a run, and warns that "Most of the random module’s algorithms and seeding functions are subject to change across Python versions". Record the Python version with the seed.

<!-- run:059-19 -->
```python
import random

features = [1, 2, 3, 4, 5, 6]
labels = [10, 20, 30, 40, 50, 60]

bad_features = list(features)
bad_labels = list(labels)
random.Random(1).shuffle(bad_features)
random.Random(2).shuffle(bad_labels)
pairs = list(zip(bad_features, bad_labels, strict=True))
print("shuffled separately:", pairs)
print("  pairs still correct:", sum(1 for x, y in pairs if y == 10 * x), "of", len(pairs))

order = list(range(len(features)))
random.Random(1).shuffle(order)
print("one shuffled index list:", order)
pairs = [(features[i], labels[i]) for i in order]
print("indexed by it:", pairs)
print("  pairs still correct:", sum(1 for x, y in pairs if y == 10 * x), "of", len(pairs))
```
<!-- out:059-19 -->
```text
shuffled separately: [(3, 30), (4, 40), (6, 20), (1, 50), (5, 60), (2, 10)]
  pairs still correct: 2 of 6
one shuffled index list: [2, 3, 5, 0, 4, 1]
indexed by it: [(3, 30), (4, 40), (6, 60), (1, 10), (5, 50), (2, 20)]
  pairs still correct: 6 of 6
```

1. Each label is ten times its feature, so a correct pair is easy to recognise.
2. The first block shuffles the features with one generator and the labels with another. (Two different seeds stand in for two unseeded shuffles so that the output is repeatable.) Only 2 of 6 pairs are still correct. The `zip(..., strict=True)` on that line raises nothing: the lengths are equal. A length check cannot see this bug.
3. The repair shuffles one list of indices, `order`, and reads both lists through it: `(features[i], labels[i]) for i in order`. All 6 pairs are correct.
4. `sum(1 for x, y in pairs if y == 10 * x)` counts the correct pairs: a generator expression that gives a 1 for each pair that passes the test.

#### Idea 6: the batcher inside a training loop

**Say it aloud.** "A data loader is something a training loop can ask, once per epoch, for a new stream of batches."

**How to think about it.** Put the pieces together. An epoch needs: an index order, pairs read through that order, and batches of those pairs. In `epoch_batches`, the order is a reusable list, built and shuffled eagerly at the call. The pair generator and batch generator are lazy, one-pass iterators. So the object the training loop holds across epochs must not be the stream of batches. It must be something that makes a new stream each time it is asked: a function to call, or an object whose `iter` returns a new iterator. Ask of any loader: *what happens the second time I loop over it?*

The snippet trains the smallest possible model. The data follow `y = 3x`. The model predicts `w · x` with one adjustable number `w`, starting at 0. For one example the squared error is `(w·x − y)²`, and its derivative with respect to `w` is `2·(w·x − y)·x` (the chain rule, lesson 040). One step of gradient descent (lesson 048) replaces `w` by `w` minus a small step size times the mean of that derivative over the batch. The arithmetic is plain Python; the subject here is the loop around it.

**By hand, every step.** Trace the first update in snippet 059-20, with its fixed seed and batch size.

1. The first batch is `(5, 15)`, `(3, 9)`, `(2, 6)`: each target is three times its input.
2. At `w = 0`, all three predictions are 0. Subtract the targets to get errors −15, −9, −6.
3. Apply `2·(w·x − y)·x`: `2·(−15)·5 = −150`, `2·(−9)·3 = −54`, `2·(−6)·2 = −24`.
4. Add the derivatives: `−150 − 54 − 24 = −228`. Divide by the batch size: `−228/3 = −76`.
5. Multiply by the step size: `0.01·(−76) = −0.76`. Subtract this from the old weight: `0 − (−0.76) = 0.76`.

Check the direction: the weight moves toward 3, which would make `w·x` equal every target. These are exact decimal calculations; the code uses binary floats and continues with the next batches before printing the epoch result.

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-20 -->
```python
import random


def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def epoch_batches(xs, ys, size, rng):
    order = list(range(len(xs)))
    rng.shuffle(order)
    pairs = ((xs[i], ys[i]) for i in order)
    return batches(pairs, size)


def train(make_loader, epochs):
    w = 0.0
    for epoch in range(epochs):
        steps = 0
        seen = 0
        for batch in make_loader():
            gradient = sum(2 * (w * x - y) * x for x, y in batch) / len(batch)
            w = w - 0.01 * gradient
            steps += 1
            seen += len(batch)
        print(f"  epoch {epoch}: {steps} steps, {seen} examples, w = {w:.4f}")
    return w


xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
ys = [3.0 * x for x in xs]

print("bug: the loader is one generator, made once")
rng = random.Random(0)
single = epoch_batches(xs, ys, 3, rng)


def same_generator_every_time():
    return single


train(same_generator_every_time, 3)

print("repair: each epoch asks for a new generator")
rng = random.Random(0)


def new_generator_each_time():
    return epoch_batches(xs, ys, 3, rng)


train(new_generator_each_time, 3)
```
<!-- out:059-20 -->
```text
bug: the loader is one generator, made once
  epoch 0: 3 steps, 7 examples, w = 2.9710
  epoch 1: 0 steps, 0 examples, w = 2.9710
  epoch 2: 0 steps, 0 examples, w = 2.9710
repair: each epoch asks for a new generator
  epoch 0: 3 steps, 7 examples, w = 2.9710
  epoch 1: 3 steps, 7 examples, w = 2.9941
  epoch 2: 3 steps, 7 examples, w = 2.9989
```

1. `batches(values, size)` is the batcher from idea 2.
2. `epoch_batches(xs, ys, size, rng)` builds one epoch: a shuffled index list `order`, a generator expression `pairs` that reads both lists through `order`, and `batches(pairs, size)`. It returns a generator. The index list has already been built and shuffled, advancing `rng`; no feature-label pair has been read yet.
3. `train(make_loader, epochs)` receives a callback, `make_loader`, and calls it once per epoch: `for batch in make_loader():`. For each batch it computes the mean derivative, updates `w`, and counts steps and examples.
4. In the bug, `single = epoch_batches(xs, ys, 3, rng)` makes one generator, and `same_generator_every_time` returns that same object at every call. Epoch 0 runs 3 steps over 7 examples. Epochs 1 and 2 run 0 steps over 0 examples, and `w` stays at 2.9710. The program ends normally.
5. In the repair, `new_generator_each_time` calls `epoch_batches` at every call. Each epoch runs 3 steps over 7 examples, with a new order from the same seeded generator, and `w` moves toward 3: 2.9710, 2.9941, 2.9989.
6. The counts printed for each epoch are the diagnostic. "0 steps, 0 examples" identifies the bug at once. Print them in every training loop.

**Why a researcher cares.** These are the decisions a real loader makes for you, and each has a switch. PyTorch's `DataLoader` documents `shuffle` as "set to `True` to have the data reshuffled at every epoch", `drop_last` as "set to `True` to drop the last incomplete batch, if the dataset size is not divisible by the batch size. If `False` and the size of dataset is not divisible by the batch size, then the last batch will be smaller", and `generator` as the random number generator "used by RandomSampler to generate random indexes" ([torch.utils.data, PyTorch 2.15](https://docs.pytorch.org/docs/2.15/data.html)). A `DataLoader` supports repeated iteration, but a complete new pass requires its dataset to supply a fresh traversal. An `IterableDataset` defines that traversal through `__iter__`; if it returns the same exhausted source iterator, the next epoch can still be empty. Wrapping a one-pass source does not make it replayable. Check the example count in each epoch, as in snippet 059-20. In this repository, [code/00_foundations.py](../../../code/00_foundations.py) line 425 makes one seeded generator before the loop and lines 429 to 432 draw a new permutation from it for each pass. [code/06_finetune_classifier.py](../../../code/06_finetune_classifier.py) lines 74 to 77 shuffle one index list per epoch and read texts and labels through it, and line 84 divides the summed batch losses by 3, which is the example mean only because its 24 texts make three equal batches of 8. [code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py) lines 57 to 61 take a different route with no epochs at all: `get_batch` draws random windows, and its `generator` argument is a seeded random number generator ([Chapter 19, Step 8](../../../tutorial/19_build_a_modern_gpt.md)). [Chapter 39, section 39.6](../../../tutorial/39_data_engineering.md) treats loaders for token files.

## Prove the batching order and identify its limits

Let the finite input items be x₀,…,xₙ₋₁ and let T be a deterministic transformation defined on each item. With size k>0 and nonnegative integer batch number j, batch j contains the values T(xᵢ) for indices `jk ≤ i < min((j+1)k,n)`, whenever jk<n. The notation min chooses the earlier of the next batch boundary and the source end. No batch should be empty, and no item should be skipped or repeated.

Immediately before each source request, after resuming any yield and performing its reset, already emitted tuples followed by pending contain exactly the transformed items processed so far, in their original order, with pending shorter than k. Obtaining, transforming, and appending the next item preserves order. At length k, yielding that tuple and then resetting pending on resumption completes one full group; otherwise it remains the incomplete suffix. When a finite source ends, yielding a nonempty suffix completes the partition. This invariant proves the grouping claim provided source requests and transformations terminate successfully.

Write n=qk+r with 0≤r<k. There are q full batches and one additional batch exactly when r>0. Thus the total is `n//k + (1 if n%k else 0)`, equivalently `(n+k-1)//k`. The form `a if condition else b` is a **conditional expression**: it evaluates the condition, then evaluates only the selected value expression. Here a nonzero remainder selects one. For n=0 the total is zero. For n=7,k=3 the lengths are three, three, and one. This is an independent mathematical prediction for testing the implementation.

For an infinite source that supplies each next item in finite time, and a terminating transform, the batcher can supply any requested finite number of full batches. It never reaches a final partial batch. Calling list on that endless batch iterator attempts to collect an unending result; bounded buffering inside the producer does not bound a consumer that retains every result. The helper keeps O(k) item references, excluding the source's own storage, item sizes, and retained output batches. O(k) means storage grows proportionally to the chosen batch size.

Errors during item retrieval or transformation appear during consumption. Earlier yielded batches and callback effects are not rolled back. If a callback raises after some items have accumulated in the next batch, that incomplete batch is not yielded, and this helper's generator exits. A callback's unexpected StopIteration is also not a valid way to end this transformation; normal generator termination should use return or reach the end. Do not translate an error into an apparently successful shorter dataset.

Finally, laziness does not copy a mutable source. Changing a list between requests can change subsequent observations. Our contract expects the source not to be externally mutated during traversal. A caller needing repeatable passes must retain immutable validated data or provide a documented way to construct a new equivalent source. Random regeneration is not automatically the same dataset merely because it has the same length.

### Step by step: the proof slowed down, and each limit run

This part restates the claim, lists what may be assumed, proves the claim with a loop invariant one step at a time, derives the batch count by hand, checks both against the code for hundreds of cases, and then runs each of the limits the original text names.

#### Idea 1: what is claimed, and what may be assumed

**Say it aloud.** Read `jk ≤ i < min((j+1)k, n)` as "j k is less than or equal to i, and i is less than the smaller of open parenthesis j plus one close parenthesis times k, and n". By meaning: "batch j holds the items whose indices start at j times k and stop before the next multiple of k, or before the end of the data, whichever comes first." Read `T(xᵢ)` as "T of x sub i": the transformed i-th item.

**How to think about it.** A proof about a loop answers one question: *what is true every time the loop reaches a chosen point?* That statement is the **invariant** (lesson 032). Choose the point "immediately before the generator asks the source for its next item". Then the work is three small arguments: the invariant is true the first time; one more pass keeps it true; and when the loop ends, the invariant gives the claim.

To be shown. For a finite source `x₀, …, xₙ₋₁`, an integer size `k > 0` and a transformation `T`: the batches come out in order; for each nonnegative integer `j` with `jk < n`, batch `j` is `(T(x_{jk}), …)` for the indices `i` with `jk ≤ i < min((j+1)k, n)`; no batch is empty; no item is skipped or repeated.

What may be assumed, and where each assumption is used:

1. *The source is finite and each request for its next item finishes.* Used for the end of the proof: the loop must end for the remainder to be yielded.
2. *`T` is deterministic and finishes without raising on every item.* Used in the step: the appended value is exactly `T(xᵢ)`.
3. *`k` is an integer and `k > 0`.* Used in the step: `pending` reaches length `k` after exactly `k` appends, and a full batch is not empty. The public function `batches` enforces this at the call.
4. *Neither the producer nor the consumer mutates the source collection, its items or transformed objects during the traversal.* Used throughout: “the items read so far” must mean the same thing at every step. A tuple fixes references, but cannot enforce this condition on mutable members.

**By hand, every step.** The invariant `I`, stated for the moment before each request to the source:

> `I`: the tuples already yielded, followed by the contents of `pending`, are exactly `T(x₀), …, T(x_{m−1})` in order, where `m` is the number of items read so far; every yielded tuple has length `k`; and `len(pending) < k`.

1. *Start.* Before the first request, nothing has been yielded, `pending = []` and `m = 0`. The sequence "yielded then pending" is empty, which is the first 0 transformed items. `len(pending) = 0 < k` because `k > 0` (assumption 3). `I` holds.
2. *One pass, part 1.* Assume `I` holds with `m` items read and `m < n`, so an unread item remains. The request returns `x_m` (assumption 1). The case `m = n` is the end step below. The body appends `T(x_m)` (assumption 2). Now "yielded then pending" is `T(x₀), …, T(x_m)`: the first `m + 1` transformed items in order. `len(pending)` grew by one, so it is at most `k`.
3. *One pass, part 2, case "not full".* If `len(pending) < k`, the body goes back to the request. `I` holds with `m + 1`.
4. *One pass, part 2, case "full".* If `len(pending) == k`, the body yields `tuple(pending)`, a tuple of length `k`. On resuming it binds `pending` to `[]`. The yielded tuples gained the `k` values that were in `pending`, in order, and `pending` is empty. So "yielded then pending" is still `T(x₀), …, T(x_m)`, every yielded tuple has length `k`, and `len(pending) = 0 < k`. `I` holds with `m + 1`.
5. *End.* The source is finite (assumption 1), so some request reports exhaustion with `m = n`. By `I`, the yielded tuples followed by `pending` are `T(x₀), …, T(x_{n−1})`, with every yielded tuple of length `k` and `len(pending) < k`. If `pending` is not empty, the body yields it as the last tuple, of length between 1 and `k − 1`. If it is empty, nothing more is yielded.
6. *Read off the claim.* The output is the transformed items in their original order, cut after every `k`-th item. So each existing batch `j`, with integer `j ≥ 0` and `jk < n`, starts at index `jk`. It ends before index `(j+1)k` if that many items exist, and before `n` otherwise: the indices `jk ≤ i < min((j+1)k, n)`. Each item is in exactly one batch (nothing skipped, nothing repeated). No batch is empty: full batches have `k ≥ 1` items, and the remainder is yielded only when it is not empty.

Check by a different route: run the invariant on a small case and look at it. The snippet below prints "yielded then pending" after every read for the seven letters `a` to `g` with `k = 3`; the last column must spell the letters read so far, in order, on every row.

#### Idea 2: how many batches

**Say it aloud.** Read `n = qk + r with 0 ≤ r < k` as "n equals q times k plus r, where r is at least zero and less than k": `q` is the quotient and `r` is the remainder when `n` is divided by `k` (lesson 002). Read `n // k` as "n floor-divided by k" and `n % k` as "n mod k". Read `(n + k - 1) // k` as "n plus k minus one, floor-divided by k": the count rounded up.

**How to think about it.** The count is a division with a remainder. Every complete group of `k` items is a full batch. Leftover items, if any, make one more batch. So: `q` batches when `r = 0`, and `q + 1` batches when `r > 0`. The single expression `(n + k − 1) // k` gives the same number in both cases; the hand derivation shows why. In Python, `n // k` is `q` and `n % k` is `r` for a positive `k`.

**By hand, every step.** First with numbers, then with symbols.

`n = 7`, `k = 3`:

1. Divide: `7 = 2 × 3 + 1`. So `q = 2` and `r = 1`. (Division with remainder.)
2. Full batches: `q = 2`. Remainder batch: one, because `r = 1 > 0`. Total: `2 + 1 = 3`.
3. The rounded-up form: `(7 + 3 − 1) // 3 = 9 // 3 = 3`. The same.

`n = 9`, `k = 3`:

1. Divide: `9 = 3 × 3 + 0`. So `q = 3` and `r = 0`.
2. Full batches: 3. Remainder batch: none. Total: 3.
3. The rounded-up form: `(9 + 3 − 1) // 3 = 11 // 3 = 3`, because `11 = 3 × 3 + 2`. The same.

In symbols, show that `(n + k − 1) // k` equals `q` when `r = 0` and `q + 1` when `r > 0`.

1. Substitute `n = qk + r`: `n + k − 1 = qk + r + k − 1`. (Substitution.)
2. Case `r = 0`: `n + k − 1 = qk + (k − 1)`. Since `0 ≤ k − 1 < k`, this is "`q` times `k`, plus a remainder `k − 1`". The quotient is `q`. (Uniqueness of quotient and remainder.)
3. Case `r ≥ 1`: regroup as `n + k − 1 = (q + 1)k + (r − 1)`. (Take one `k` into the first term.) Since `1 ≤ r < k`, we have `0 ≤ r − 1 < k − 1 < k`. So this is "`q + 1` times `k`, plus a remainder `r − 1`". The quotient is `q + 1`.
4. Both cases match the count from the batching rule.

Check by a different route: `n = 0` must give no batches. `(0 + k − 1) // k = (k − 1) // k = 0` for every `k ≥ 1`. Correct.

**In Python, line by line.**

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-21 -->
```python
def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def traced(values, size):
    emitted = []
    pending = []
    print(f"{'event':<12}{'emitted so far':<45}{'pending':<13}emitted + pending")
    for value in values:
        pending.append(value)
        if len(pending) == size:
            emitted.append(tuple(pending))
            pending = []
        flat = [item for batch in emitted for item in batch] + pending
        print(f"{'read ' + str(value):<12}{str(emitted):<45}{str(pending):<13}{flat}")
    if pending:
        emitted.append(tuple(pending))
        pending = []
    print(f"{'source end':<12}{str(emitted):<45}{str(pending):<13}")


traced("abcdefg", 3)

checked = 0
for n in range(0, 41):
    for k in range(1, 10):
        got = list(batches(range(n), k))
        q, r = divmod(n, k)
        assert len(got) == q + (1 if r else 0) == (n + k - 1) // k
        assert [item for batch in got for item in batch] == list(range(n))
        assert all(len(batch) == k for batch in got[:-1])
        assert all(1 <= len(batch) <= k for batch in got)
        for j, batch in enumerate(got):
            assert batch == tuple(range(j * k, min((j + 1) * k, n)))
        checked += 1
print("cases checked:", checked, "| all passed")
for n, k in [(0, 3), (7, 3), (9, 3), (10, 3)]:
    print(f"n={n} k={k}: n//k + (1 if n%k else 0) = {n // k + (1 if n % k else 0)}, (n+k-1)//k = {(n + k - 1) // k}")
```
<!-- out:059-21 -->
```text
event       emitted so far                               pending      emitted + pending
read a      []                                           ['a']        ['a']
read b      []                                           ['a', 'b']   ['a', 'b']
read c      [('a', 'b', 'c')]                            []           ['a', 'b', 'c']
read d      [('a', 'b', 'c')]                            ['d']        ['a', 'b', 'c', 'd']
read e      [('a', 'b', 'c')]                            ['d', 'e']   ['a', 'b', 'c', 'd', 'e']
read f      [('a', 'b', 'c'), ('d', 'e', 'f')]           []           ['a', 'b', 'c', 'd', 'e', 'f']
read g      [('a', 'b', 'c'), ('d', 'e', 'f')]           ['g']        ['a', 'b', 'c', 'd', 'e', 'f', 'g']
source end  [('a', 'b', 'c'), ('d', 'e', 'f'), ('g',)]   []
cases checked: 369 | all passed
n=0 k=3: n//k + (1 if n%k else 0) = 0, (n+k-1)//k = 0
n=7 k=3: n//k + (1 if n%k else 0) = 3, (n+k-1)//k = 3
n=9 k=3: n//k + (1 if n%k else 0) = 3, (n+k-1)//k = 3
n=10 k=3: n//k + (1 if n%k else 0) = 4, (n+k-1)//k = 4
```

1. `traced(values, size)` is the batcher's loop with a list `emitted` in place of `yield`, so that all batches given so far can be printed beside `pending`.
2. `flat = [item for batch in emitted for item in batch] + pending` joins the emitted batches end to end and adds `pending`. It is a list comprehension with two `for` parts: for each batch, for each item in that batch, take the item. This is "yielded then pending" from the invariant.
3. The table has one row per item read. Read down the last column: `['a']`, `['a', 'b']`, `['a', 'b', 'c']` and so on. On every row it is the letters read so far, in order. Read the `pending` column: its length is 1, 2, 0, 1, 2, 0, 1. It is always below 3 when the next request is made. That is the invariant, observed.
4. The nested loops then test 41 values of `n` (0 to 40) against 9 values of `k` (1 to 9): 369 cases. `divmod(n, k)` gives `q` and `r`.
5. The first `assert` (lesson 035: stop with an error if the condition is false) checks the count against both formulas. The second checks that joining the batches gives back the input. The third and fourth check that every batch except possibly the last has length `k` and none is empty. Here `all(...)` returns `True` when every tested condition is true, and also when there are no conditions to test. `got[:-1]` means all batches except the last; for zero or one batch it is `[]`, so the third check passes, just as `all([])` does. The fourth still checks the last batch when one exists. The loop with `enumerate` (which gives the pairs `(0, first batch)`, `(1, second batch)`, …) checks the index range of every batch against `range(j * k, min((j + 1) * k, n))`.
6. All 369 cases pass. The last four lines print the two count formulas side by side for `n = 0, 7, 9, 10`.

A test of 369 cases is evidence, not proof: it cannot cover every `n` and `k`. The invariant argument covers all of them. The test's job is different: it checks that the code is the thing the proof was about.

#### Idea 3: the limits, each one run

**Say it aloud.** "One request to this batcher asks for a batch, not a source item. To fill it, the batcher takes up to `size` source items, then pauses without pulling an item for the next batch. A short batch also needs a request that discovers source exhaustion. An error does not undo earlier work, and tuple conversion leaves mutable items shared."

**How to think about it.** The proof needed four assumptions. Drop each one and ask what happens.

1. *Drop "finite".* The loop never reaches its end, so no remainder is ever yielded. Full batches still arrive, one per request. The consumer must stop by itself.
2. *Drop "items are not changed by others".* A tuple fixes which objects are in the batch. It does not freeze the objects. A list inside a batch can still be changed by anyone who holds it.
3. *Drop "`T` finishes without raising".* The error appears at the request during which it happened. Batches given earlier stay given. The items collected for the unfinished batch are lost with the generator's local state.
4. *Drop "the source is not changed during the traversal".* Later requests read the changed source.

`itertools.islice(iterable, stop)` from the standard library makes "an iterator that returns selected elements from the iterable" ([Python 3.13 documentation](https://docs.python.org/3.13/library/itertools.html#itertools.islice)); with one number it gives at most that many items and then stops. It is the tool for taking a bounded number of batches from an endless stream. `O(k)` is read "order k": the memory the helper needs grows in proportion to `k` and does not grow with `n`.

**In Python, line by line.**

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-22 -->
```python
from itertools import islice


def batches(values, size, transform):
    pending = []
    for value in values:
        pending.append(transform(value))
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def identity(value):
    return value


def natural_numbers():
    number = 0
    while True:
        yield number
        number += 1


endless = batches(natural_numbers(), 4, identity)
print("three batches of an endless source:", list(islice(endless, 3)))
print("the next one continues:", next(endless))

inner = [1, 2]
stream = batches([inner, [3]], 2, identity)
batch = next(stream)
inner.append(99)
print("tuple holds the same inner list:", batch, "| same object:", batch[0] is inner)

seen = []


def reject_three(value):
    seen.append(value)
    if value == 3:
        raise ValueError("cannot transform 3")
    return 10 * value


stream = batches([1, 2, 3, 4, 5], 2, reject_three)
print("first batch:", next(stream))
try:
    next(stream)
except ValueError as error:
    print("second request:", type(error).__name__ + ":", error)
print("values the transform saw:", seen)
print("after the error the generator is finished:", next(stream, "no more batches"))

source = [1, 2, 3, 4]
stream = batches(source, 2, identity)
print("first batch:", next(stream))
source[2] = 300
print("after the source changed:", next(stream))
```
<!-- out:059-22 -->
```text
three batches of an endless source: [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]
the next one continues: (12, 13, 14, 15)
tuple holds the same inner list: ([1, 2, 99], [3]) | same object: True
first batch: (10, 20)
second request: ValueError: cannot transform 3
values the transform saw: [1, 2, 3]
after the error the generator is finished: no more batches
first batch: (1, 2)
after the source changed: (300, 4)
```

1. `natural_numbers()` is a generator that never ends: `while True:` yields 0, 1, 2, … for as long as it is asked.
2. `list(islice(endless, 3))` takes exactly three batches and stops. `next(endless)` then continues with `(12, 13, 14, 15)`: the generator was paused, not finished. `list(endless)` without `islice` would never return.
3. `inner = [1, 2]` is a list used as an item. The first batch is a tuple that contains that same list. After `inner.append(99)` the batch shows `[1, 2, 99]`, and `batch[0] is inner` is `True`. The tuple fixed which objects it holds, not their contents.
4. `reject_three` records every value it is given and raises `ValueError` for 3. The first request returns `(10, 20)`.
5. The second request reads 3, calls the transform, and the `ValueError` comes out of `next(stream)`. `seen` is `[1, 2, 3]`: the value 3 was taken from the source before the failure.
6. A further request returns the default `"no more batches"`. An exception that escapes a generator finishes it. Items 4 and 5 are never read through this generator.
7. In the last block, the source list is changed between two requests. The second batch is `(300, 4)`: the generator read the list as it was at the time of the request.

**Common mistake.** Ending a callback's work by letting a `StopIteration` escape, for example by calling `next` on a helper iterator inside the transform without handling its end. Inside a generator this would look like the generator's own normal end and would silently shorten the data. Python blocks that reading. The rule, from the [Python 3.13 documentation of `StopIteration`](https://docs.python.org/3.13/library/exceptions.html#StopIteration): "If a generator code directly or indirectly raises `StopIteration`, it is converted into a `RuntimeError` (retaining the `StopIteration` as the new exception’s cause)."

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-30 -->
```python
def batches(values, size, transform):
    pending = []
    for value in values:
        pending.append(transform(value))
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


lookup = iter([100, 200])


def next_from_lookup(value):
    return value + next(lookup)


stream = batches([1, 2, 3, 4], 2, next_from_lookup)
print("first batch:", next(stream))
try:
    next(stream)
except RuntimeError as error:
    print(type(error).__name__ + ":", error)
    print("its cause:", type(error.__cause__).__name__)
```
<!-- out:059-30 -->
```text
first batch: (101, 202)
RuntimeError: generator raised StopIteration
its cause: StopIteration
```

1. `lookup = iter([100, 200])` has two items. The transform `next_from_lookup` adds the next lookup value to each item.
2. The first batch uses both lookup values: `(101, 202)`.
3. The second request calls the transform for item 3. `next(lookup)` raises `StopIteration` inside the generator's body. Python converts it: the caller sees `RuntimeError: generator raised StopIteration`, and the error's `__cause__` attribute is the original `StopIteration`.

How to notice: this exact message. The repair: decide what the transform should do when its helper runs out (raise a `ValueError` that names the problem, or use `next(lookup, default)`), and write that decision down in the code.

**Why a researcher cares.** Each limit is a real failure in data work. An endless stream is normal for training on random windows ([code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py), line 57: `get_batch` has no last batch), and the loop that consumes it needs its own stopping rule, a step count. Shared mutable items are how an augmentation step changes "the dataset" for every later epoch. An error halfway through a pass leaves the model updated on the earlier batches, so a rerun does not start from the same state unless the run is restarted from a checkpoint. The standard library has had a batcher with the contract of this section since Python 3.12: `itertools.batched(iterable, n)`, documented as "Batch data from the *iterable* into tuples of length *n*. The last batch may be shorter than *n*", with a `strict` option added in 3.13 that raises `ValueError` "if the final batch is shorter than *n*" ([Python 3.13 documentation](https://docs.python.org/3.13/library/itertools.html#itertools.batched)). Knowing the proof above is what lets you read that one-line description and know exactly what it promises.

## Mental model

Draw the source separately from a cursor, and draw a generator as a paused execution frame with local names. Show which names share a cursor. This model explains consumption, suspension, and partial progress; it does not imply that the source is stored in memory, can be rewound, or will ever finish. Attach the input and error contracts to the picture.

## Speaking the language

Say “obtain an iterator,” “request the next item,” “exhaust this traversal,” and “construct a fresh traversal.” Read `yield tuple(pending)` as “supply this tuple and suspend here,” not “return the whole dataset.” Read `zip(a,b,strict=True)` as “pair successive items and reject unequal exhaustion if consumption reaches it.” Distinguish eager configuration validation from lazy item validation.

## Translation practice

Translate “partition seven ordered records into consecutive groups of at most three” into n=7,k=3, then batch lengths `(3,3,1)`, then consumption of batches(records,3). Add the requirement “square each item once before grouping” by passing a square function, without calling that function in place of passing it.

Repair “a generator is a list that uses no memory”: it is a stateful iterator that can retain arguments, local data, and resources. Repair “strict zip already validated the entire dataset when I created it”: its mismatch check occurs as traversal proceeds. Repair “this generator ran successfully” when only its first yield was requested: only that consumed prefix has been exercised.

## Exercises

1. A list is `[4,7,9]`; p=iter(the_list) and q=p. Request next(p), next(q), then list(p). Give all results and the unchanged list.
2. Now make p=iter(the_list) and q=iter(the_list). Request next(p), next(q), and next(p). Explain the difference from exercise 1.
3. For an iterator over `[None]`, what do two calls to next(cursor,None) return? Give a method for distinguishing data from exhaustion.
4. Strictly zip `[2,4,6]` with `[10,20]`. What do its first two next calls return? When is the length failure detected? Does breaking after the first pair establish equal length?
5. Suppose a generator body prints “begin,” yields five, then prints “end.” State what happens at construction, at the first next, and when the generator is exhausted afterward.
6. Why does moving the size validation directly into `_batch_iterator` change the batches API's failure timing if the outer validation is removed?
7. Predict all batches for input `(1,2,3,4,5,6,7)`, size 3, and T(x)=x². Derive their count without executing Python.
8. Classify size values True, 2.0, −1, and 1 under the given contract. At what time are they accepted or rejected?
9. A callable transform requires two positional arguments. Does batches accept it? When will processing a nonempty source fail? What if the source is empty?
10. A transform raises ValueError on the third item, and batch size is two. What has already been emitted? Can a caller assume that earlier effects or source advances were undone?
11. With an infinite productive source and size four, how many source items are needed for the first three full batches? Why is list(batches(source,4)) unsuitable for collecting only those batches?
12. Design independent tests for batching order, lazy consumption, and mutable-item ownership. Explain what each expected result comes from and which universal claim it does not establish.

## Worked solutions

1. The results are four, seven, and `[9]`; the source remains `[4,7,9]`. Both names advance one iterator, while iterator progress does not remove source elements.
2. The results are four, four, and seven. Separate list iterators carry separate positions. Shared source data does not imply a shared traversal position.
3. Both return None, so their return values alone are ambiguous. Use next(cursor) inside a narrow try/except StopIteration: the first call returns data None and the second raises exhaustion. Do not catch unrelated item-processing errors as exhaustion.
4. The pairs are `(2,10)` and `(4,20)`. The next request attempts another pair and raises ValueError. The six may already have been consumed while detecting the missing partner. Stopping early has not checked the remaining length contract.
5. Construction returns a generator without either print. The first next prints “begin” and supplies five. A later next resumes, prints “end,” and raises StopIteration; consuming that remainder with a for loop ends normally instead. Subsequent requests remain exhausted.
6. A generator body does not execute at creation. The invalid size would remain unnoticed until a next request. The ordinary wrapper exists specifically to establish configuration checks at call time; it does not prevalidate all future items.
7. The output is `(1,4,9)`, `(16,25,36)`, `(49,)`. Since 7=2×3+1, there are two full groups plus one remainder group. Squaring changes values but not the count or input order.
8. True, 2.0, and −1 are rejected immediately: the first two are not exact ints under this API, and −1 is not positive. One is accepted immediately, provided the source is iterable and the callback callable; each consumed item then forms a one-item tuple.
9. The callable check accepts it because it supports calls in some form. The first attempted one-argument transform call raises TypeError. An empty source never invokes it and emits no batches. Successful empty iteration therefore does not establish callback signature compatibility on real items.
10. The first two transformed items have been yielded as a complete tuple. The third source item has been obtained before the transform raises; that error escapes and closes this helper's generator. Nothing restores earlier yielded values, mutations, or consumed items.
11. Twelve items, assuming each retrieval and transformation finishes. List requests exhaustion, which an endless source never supplies. Request three batches explicitly, or stop a consuming loop after three; this limits the consumer as well as the producer.
12. For order, hand-group seven distinct items as three, three, one and check no omissions or duplicates. For laziness, use a test source that records each requested item: creation should request none for an ordinary generator source, and the first full batch should request exactly k. For ownership, batch two lists, mutate one original inner list, and verify the documented shared-item behavior while outer tuple membership stays fixed. These cases support specific invariants and contracts; the loop argument, not a finite test list, explains arbitrary successful finite inputs.

## Checkpoint

Implement a batching consumer that handles a finite record stream and deliberately stops after two batches of an endless stream. Predict the retained items, iterator positions, callback calls, and error timing before execution. Explain which checks occur before returning an iterator and which require consumption. Then state how a fresh epoch would obtain its data. Classes, array storage, numerical-array operations, and training pipelines still need their own contracts; this lesson supplies their iteration prerequisite.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a value is about to be looped over, paired or batched: in your own code, in a library's loader, or in a paper's description of its data pipeline.

1. **Is this a container or an iterator?** Print `type(x).__name__`. A list, tuple or `range` can be read many times. A generator, `zip`, `map`, `enumerate` or `_iterator` object can be read once.
2. **Who else holds this iterator?** Count objects, not names. Every name and every loop that shares the object shares its position.
3. **How many passes does my program need?** If more than one, hold a container, or hold a function that makes a new iterator, and ask it once per pass.
4. **When does each line run: at the call, at the first request, or at a later request?** Checks that must fail early belong in an ordinary function, not in a generator body.
5. **What are the lengths, and who checks them?** For paired data: compare the lengths before any work when they are known, and pair with `strict=True`.
6. **What happens to the last batch?** State `n`, `k`, the quotient and the remainder. Decide whether the short batch is kept or dropped, and how averages are weighted.
7. **Where does the order come from?** Name the seed, where the random number generator is made, and whether inputs and targets are moved by the same index list.
8. **What is the evidence that every epoch saw the data?** A count of batches and examples, printed per epoch and compared with `(n + k − 1) // k` and `n` when the short batch is kept, or with `n // k` and `(n // k) · k` when it is dropped.
9. **After an error, where is each iterator, and what work is already done?** Nothing is rewound and nothing is undone.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **Shuffle at every pass, from one seeded generator.** [code/00_foundations.py](../../../code/00_foundations.py), line 425: `g = torch.Generator().manual_seed(seed)`, made once. Lines 429 to 432: `perm, pos, losses = torch.randperm(n, generator=g), 0, []`, and inside the step loop `if pos >= n: perm, pos = torch.randperm(n, generator=g), 0`. Line 433 slices the batch: `idx = perm[pos:pos + batch]`. This is version 1 of this lesson's batcher (slices), applied to a shuffled index list.
- **One index list for texts and labels.** [code/06_finetune_classifier.py](../../../code/06_finetune_classifier.py), lines 72 to 77: `for epoch in range(6):`, then `perm = torch.randperm(len(texts))`, then `for i in range(0, len(texts), 8):` with `idx = perm[i:i + 8]`. Texts and labels are both read through `idx`.
- **A stream with no last batch.** [code/lab_gpt/train_gpt.py](../../../code/lab_gpt/train_gpt.py), lines 57 to 61: `get_batch` draws `batch_size` random window starts each time it is called. There are no epochs, so the training loop stops by step count. [Chapter 19, Step 8](../../../tutorial/19_build_a_modern_gpt.md) explains it.
- **A generator function in model code.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 45 to 55: `named_parameters` uses `yield` and `yield from`; `zero_grad` on lines 57 to 59 calls it anew for each use. [Chapter 15](../../../tutorial/15_backprop_by_hand.md) builds that file.
- **A callable passed without being called.** [code/transformer.py](../../../code/transformer.py), lines 140 to 143 and 157 to 159: `SublayerConnection.forward(self, x, sublayer)` and `self.sub2(x, self.ffn)`.
- **Batches built by a function called once per epoch.** [Chapter 23, "A `DataLoader`-free loop"](../../../tutorial/23_reproducing_the_paper.md): `batches = bucket_batches(...)` carries the comment `# once per epoch`; the function is defined in [code/wmt14/prepare_data.py](../../../code/wmt14/prepare_data.py), line 138.
- **Streaming records.** [Chapter 46](../../../tutorial/46_huggingface_ecosystem.md): a streaming reader whose records "are obtained through iteration, not ordinary table indexing".
- **Loaders for token files, and a loader fault.** [Chapter 39, section 39.6](../../../tutorial/39_data_engineering.md) and [Chapter 44, case (o)](../../../tutorial/44_debugging_training_runs.md).

### A small investigation

**Question.** How many items does the batcher take from its source before it hands over a given number of batches? The claim "lazy" should be a number, not a word.

**Prediction, written before running.** To hand over `j` batches of size `k`, the batcher pulls exactly `k · j` items from the source, whatever the length `n` of the source. In particular, the first batch of a million-item source costs `k` pulls, not a million.

**Method.** Wrap the source in a generator that records every item it gives (`counting_source`). Take `j` batches with `itertools.islice`, for `n` in 10, 1,000 and 1,000,000, `k` in 1, 4 and 32, and `j` in 0, 1 and 2: 27 rows. Compare the number of recorded pulls with `k · j`. Control: `list()` of every batch of a 1,000-item source must pull all 1,000.

**Criterion, decided before running.** The prediction is confirmed if the pulls equal `k · j` in all 27 rows and the control pulls 1,000. One row that differs refutes it.

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-23 -->
```python
from itertools import islice


def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def counting_source(n, pulled):
    for item in range(n):
        pulled.append(item)
        yield item


def items_pulled(n, k, taken):
    pulled = []
    stream = batches(counting_source(n, pulled), k)
    got = list(islice(stream, taken))
    return len(pulled), len(got)


print(f"{'n':>9} {'k':>3} {'taken':>6} {'pulled':>7} {'k*taken':>8}  first prediction")
rows = 0
failures = 0
for n in (10, 1_000, 1_000_000):
    for k in (1, 4, 32):
        for taken in (0, 1, 2):
            pulled, received = items_pulled(n, k, taken)
            holds = pulled == k * taken
            rows += 1
            failures += 0 if holds else 1
            if not holds or (n == 1_000_000 and taken == 2):
                print(f"{n:>9} {k:>3} {taken:>6} {pulled:>7} {k * taken:>8}  {'holds' if holds else 'FAILS'}")
print("rows:", rows, "| first prediction failed in:", failures)

pulled = []
everything = list(batches(counting_source(1_000, pulled), 4))
print("control, list() of every batch: pulled", len(pulled), "items for", len(everything), "batches")

new_rows = 0
new_failures = 0
for n in (0, 5, 7, 50, 333):
    for k in (2, 3, 8, 100):
        for taken in (0, 1, 2, 3, 10):
            pulled, received = items_pulled(n, k, taken)
            new_rows += 1
            new_failures += 0 if pulled == min(n, k * taken) else 1
print("revised statement min(n, k*taken) on new cases: rows", new_rows, "| failed in:", new_failures)
```
<!-- out:059-23 -->
```text
        n   k  taken  pulled  k*taken  first prediction
       10  32      1      10       32  FAILS
       10  32      2      10       64  FAILS
  1000000   1      2       2        2  holds
  1000000   4      2       8        8  holds
  1000000  32      2      64       64  holds
rows: 27 | first prediction failed in: 2
control, list() of every batch: pulled 1000 items for 250 batches
revised statement min(n, k*taken) on new cases: rows 100 | failed in: 0
```

**Result.** The prediction is refuted in 2 of 27 rows, both with `n = 10` and `k = 32`. Asking for one batch pulled 10 items, not 32, and asking for two batches also pulled 10. The reason is plain once seen: a source of 10 items cannot give 32. The batcher read all 10, found the source exhausted and handed over one short batch. The prediction held in the other 25 rows, including every million-item row (8 pulls for two batches of 4; 64 pulls for two batches of 32), and the control pulled all 1,000 items for 250 batches.

The prediction left out a hypothesis: `n ≥ k · j`. The corrected statement is "the batcher pulls `min(n, k · j)` items". Because that statement was written after seeing the data, it was tested on cases it had not seen: 100 new rows with other values of `n`, `k` and `j`, including `n = 0` and requests for more batches than exist. It held in all 100. That is still a finite test. The reason to believe the corrected statement for all cases is the invariant of the last section: immediately before each source request, after resuming any full-batch yield and resetting `pending`, the items read are exactly the yielded items followed by `pending`. While paused at a full-batch yield, `pending` still holds that batch; adding it to the yielded items then would count that batch twice. At that pause no later items have been pulled. After `j` full batches, exactly `k · j` items have been pulled; if a shorter source runs out first, exactly its `n` items have been pulled. For `j = 0`, no request is made and no item is pulled.

**What would have changed my mind.** A million-item row with more than `k · j` pulls would have shown that the batcher reads ahead, and the word "lazy" would have been wrong for it. A control that pulled fewer than 1,000 would have shown that the counting wrapper was miscounting, and no row could have been trusted. What this investigation does not show: time. Pull counts say how much of the source is touched, not how long each pull takes.

### Say it in one minute

"An iterable can provide an iterator. It may store items or produce them on demand. An iterator holds a position: each next gives one item and moves on, and when nothing is left it raises StopIteration and stays finished. A for statement is that protocol in a loop: one call to iter, then next until StopIteration. So a list can be looped over many times, and an iterator once; a second loop over a used-up iterator runs zero times and raises nothing, which is how a training run gets empty epochs. A generator is an iterator written as a function: calling it does not start its body, each next runs the body until it yields, finishes or raises an uncaught error, and the local names survive a pause. Because the body waits, checks that must fail early go in an ordinary wrapper function, and the generator does the per-item work. A batcher keeps a small pending list, yields a tuple when it is full, and yields the remainder at the end; n items in batches of k give n floor-divided by k full batches plus one more if there is a remainder. For real pipelines I check four things: every epoch gets a new iterator, pairs are zipped strictly and shuffled by one index list, the random generator is seeded once outside the epoch loop, and averages are weighted by batch size when the last batch is short."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`source = [4, 7, 9]`, `p = iter(source)`, `q = p`, `r = iter(source)`. Give the result of each of these, in order: `next(p)`, `next(r)`, `next(q)`, `next(r)`, `list(p)`, `next(q, "empty")`, `list(r)`, and the final `source`.

**Worked solution.** There are two iterator objects. Call the one named by `p` and `q` object A, and the one named by `r` object B.

1. `next(p)`: A is at its start and gives `4`. A has 7, 9 left. (Advance A.)
2. `next(r)`: B is at its start and gives `4`. B has 7, 9 left. (B is a separate object.)
3. `next(q)`: `q` is A. A gives `7`. A has 9 left. (Two names, one position.)
4. `next(r)`: B gives `7`. B has 9 left.
5. `list(p)`: collects all that A has left: `[9]`. A is exhausted.
6. `next(q, "empty")`: `q` is A, and A is exhausted, so the default is returned: `"empty"`.
7. `list(r)`: collects all that B has left: `[9]`.
8. `source` is `[4, 7, 9]`. No request changed the list.

Check by counting: A gave 4, 7, 9 (three items); B gave 4, 7, 9 (three items). Each iterator gave each item exactly once.

<!-- run:059-24 -->
```python
source = [4, 7, 9]
p = iter(source)
q = p
r = iter(source)
print("1:", next(p))
print("2:", next(r))
print("3:", next(q))
print("4:", next(r))
print("5:", list(p))
print("6:", next(q, "empty"))
print("7:", list(r))
print("8:", source)
```
<!-- out:059-24 -->
```text
1: 4
2: 4
3: 7
4: 7
5: [9]
6: empty
7: [9]
8: [4, 7, 9]
```

### Problem 2 (by hand, the batch count)

A dataset has `n = 23` examples and the batch size is `k = 5`. (a) How many batches are there, and what are their lengths? (b) Which indices does batch 3 hold? Batch 4? (c) Check the count with the rounded-up form.

**Worked solution.**

1. Divide with remainder: `23 = 4 × 5 + 3`. So `q = 4` and `r = 3`. (Check: `4 × 5 = 20` and `20 + 3 = 23`; `0 ≤ 3 < 5`.)
2. Full batches: `q = 4`, each of length 5. The remainder `r = 3` is greater than 0, so there is one more batch, of length 3.
3. (a) Five batches, with lengths 5, 5, 5, 5, 3. Check: `5 + 5 + 5 + 5 + 3 = 23`.
4. (b) Batch `j` holds the indices `jk ≤ i < min((j+1)k, n)`. For `j = 3`: `3 × 5 = 15 ≤ i < min(20, 23) = 20`. Indices 15 to 19.
5. For `j = 4`: `4 × 5 = 20 ≤ i < min(25, 23) = 23`. Indices 20 to 22. Three indices, matching the length 3.
6. (c) `(n + k − 1) // k = (23 + 5 − 1) // 5 = 27 // 5 = 5`, because `27 = 5 × 5 + 2`. Five batches.

<!-- run:059-25 -->
```python
def batch_lengths(n, k):
    q, r = divmod(n, k)
    return [k] * q + ([r] if r else [])


n, k = 23, 5
lengths = batch_lengths(n, k)
print("lengths:", lengths, "| count:", len(lengths), "| total:", sum(lengths))
j = 3
print(f"batch {j} holds indices {j * k} to {min((j + 1) * k, n) - 1}")
j = 4
print(f"batch {j} holds indices {j * k} to {min((j + 1) * k, n) - 1}")
print("count by the ceiling form:", (n + k - 1) // k)
```
<!-- out:059-25 -->
```text
lengths: [5, 5, 5, 5, 3] | count: 5 | total: 23
batch 3 holds indices 15 to 19
batch 4 holds indices 20 to 22
count by the ceiling form: 5
```

### Problem 3 (find and repair the error)

An evaluation function returns a generator of squared errors. The caller computes the mean like this, and the program stops with `ZeroDivisionError`. Find the cause and give two repairs.

```text
stream = losses_broken(examples)
total = sum(stream)
count = sum(1 for _ in stream)
print(total / count)
```

**Worked solution.**

1. `stream` is a generator: one pass only. (`losses_broken` returns a generator expression.)
2. `sum(stream)` requests every item. The total is correct, and `stream` is now exhausted.
3. `sum(1 for _ in stream)` loops over the exhausted generator. Its body runs zero times, so the count is 0. (The name `_` is an ordinary name, used by convention for a value that is not needed.)
4. `total / count` divides by zero.
5. Repair 1: one pass that updates both running values. This computes a mean for a finite, nonempty stream. Reject an empty stream before dividing: its total and count would both be 0. An endless stream never reaches the division.
6. Repair 2: store the results in a list once, then read the list twice. This needs finite results that fit in memory, and the same explicit rejection when there are no results.

For the three examples `(3, 1)`, `(2, 2)`, `(0, 4)` the squared errors are `(3 − 1)² = 4`, `(2 − 2)² = 0` and `(0 − 4)² = 16`. Their sum is 20 and their mean is `20/3`, about 6.667.

<!-- run:059-26 -->
```python
def losses_broken(examples):
    return ((prediction - target) ** 2 for prediction, target in examples)


examples = [(3, 1), (2, 2), (0, 4)]

stream = losses_broken(examples)
total = sum(stream)
count = sum(1 for _ in stream)
print("broken: total", total, "| count", count)
try:
    print(total / count)
except ZeroDivisionError as error:
    print("broken:", type(error).__name__ + ":", error)

def mean_one_pass(examples):
    total = 0
    count = 0
    for loss in losses_broken(examples):
        total += loss
        count += 1
    if count == 0:
        raise ValueError("mean requires at least one example")
    return total, count, total / count


def mean_stored(examples):
    stored = list(losses_broken(examples))
    if not stored:
        raise ValueError("mean requires at least one example")
    return sum(stored), len(stored), sum(stored) / len(stored)


print("repair 1, one pass with two running values:", *mean_one_pass(examples))
print("repair 2, store the finite results once:", *mean_stored(examples))
for repair in (mean_one_pass, mean_stored):
    try:
        repair([])
    except ValueError as error:
        print(repair.__name__, "on empty input:", type(error).__name__ + ":", error)
```
<!-- out:059-26 -->
```text
broken: total 20 | count 0
broken: ZeroDivisionError: division by zero
repair 1, one pass with two running values: 20 3 6.666666666666667
repair 2, store the finite results once: 20 3 6.666666666666667
mean_one_pass on empty input: ValueError: mean requires at least one example
mean_stored on empty input: ValueError: mean requires at least one example
```

Both repair functions return a tuple: total, count and mean. In `print(..., *mean_one_pass(examples))`, the `*` expands that tuple into three separate arguments to `print`. The final loop calls each repair with empty input and prints its explicit `ValueError`; neither reaches a division by zero.

The dangerous relative of this bug has no division: a program that reports `count` as "examples evaluated" would print 0 and continue.

### Problem 4 (explain aloud)

A colleague says: "A generator is a list that uses no memory." Without writing, explain in about thirty seconds what is right in that sentence and what is wrong. Then compare with the model answer.

**Model answer.** "What is right: a generator need not store all its results. Its body can produce them on demand, but it can also build and retain a whole result list before yielding. It is not a list: it has no length, no indexing and no second pass after exhaustion. It uses memory for its arguments and local state while paused. Those references can keep a large input list alive. Finishing or successfully closing the generator releases its frame’s references; other references may still keep the data alive. A generator is an iterator whose function body remembers where it paused, not a promise of small memory use."

Snippet 059-10 shows the lifetime distinction: `gen` still exists after exhaustion, but its state is `GEN_CLOSED` and its locals are `{}`. A body that first assigns `results = [x * x for x in values]` and then loops over `results` to yield each square would instead retain the whole result list while paused.

Check your spoken answer against four points: it said "one pass"; it said "no length and no indexing"; it named what the generator keeps (arguments and local names); it gave a corrected sentence.

### Problem 5 (coding)

Write `batched_pairs(features, labels, size, drop_last=False)`. It pairs the two inputs strictly, yields tuples of at most `size` pairs, and drops the short last batch only when `drop_last` is `True`. A bad `size` or `drop_last` must be rejected at the call. Show it on five pairs with size 2, on empty input, on a bad size and on inputs of different lengths.

**Worked solution.**

<!-- run:059-27 -->
```python
def _pair_batches(pairs, size, drop_last):
    pending = []
    for pair in pairs:
        pending.append(pair)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending and not drop_last:
        yield tuple(pending)


def batched_pairs(features, labels, size, drop_last=False):
    if type(size) is not int or size <= 0:
        raise ValueError("batch size must be a positive integer")
    if type(drop_last) is not bool:
        raise TypeError("drop_last must be True or False")
    pairs = zip(features, labels, strict=True)
    return _pair_batches(pairs, size, drop_last)


xs = [1, 2, 3, 4, 5]
ys = ["a", "b", "c", "d", "e"]
print("keep the short batch:", list(batched_pairs(xs, ys, 2)))
print("drop the short batch:", list(batched_pairs(xs, ys, 2, drop_last=True)))
print("empty input:", list(batched_pairs([], [], 2)))

try:
    batched_pairs(xs, ys, 0)
except ValueError as error:
    print("at the call:", type(error).__name__ + ":", error)

stream = batched_pairs(xs, ys[:4], 2)
print("mismatch, first batch:", next(stream))
print("mismatch, second batch:", next(stream))
try:
    next(stream)
except ValueError as error:
    print("mismatch, third request:", type(error).__name__ + ":", error)
```
<!-- out:059-27 -->
```text
keep the short batch: [((1, 'a'), (2, 'b')), ((3, 'c'), (4, 'd')), ((5, 'e'),)]
drop the short batch: [((1, 'a'), (2, 'b')), ((3, 'c'), (4, 'd'))]
empty input: []
at the call: ValueError: batch size must be a positive integer
mismatch, first batch: ((1, 'a'), (2, 'b'))
mismatch, second batch: ((3, 'c'), (4, 'd'))
mismatch, third request: ValueError: zip() argument 2 is shorter than argument 1
```

Step by step:

1. `batched_pairs` has no `yield`, so its two checks run at the call. `type(drop_last) is not bool` rejects a value such as `1` or `"yes"` that would otherwise be read as true.
2. `pairs = zip(features, labels, strict=True)` creates the strict pairing. Nothing is read yet.
3. `_pair_batches` is the generator. It is the batcher of this lesson with one change: the remainder is yielded only `if pending and not drop_last`.
4. Five pairs with size 2 give two full batches and one short batch. With `drop_last=True` the short batch, the pair `(5, 'e')`, is not yielded.
5. Empty input gives no batches and no error.
6. A size of 0 is rejected at the call.
7. With five features and four labels, the first two batches arrive. The third request reads the fifth feature, finds no fifth label, and the strict `zip` raises `ValueError` inside the generator; the caller sees it at that request. The mismatch was reported only when consumption reached it, and two batches had already been used. That is the reason to compare lengths before the loop whenever both inputs have a length.

### Problem 6 (connects to machine learning)

A training set has 50,000 examples and the batch size is 64. (a) How many optimizer steps does one epoch take, and how large is the last batch? (b) If the short batch is dropped, how many steps, and how many examples are unused per epoch? (c) Suppose every full batch has mean loss 2 and the short batch has mean loss 5. Compute the mean of the batch means and the mean over examples, exactly. Which one is "the epoch's mean loss per example"?

**Worked solution.**

(a)

1. Divide: `50,000 = 781 × 64 + 16`. (Check: `781 × 64 = 49,984` and `49,984 + 16 = 50,000`.)
2. Full batches: 781. The remainder 16 is greater than 0, so one more batch of 16 examples.
3. Steps per epoch: `781 + 1 = 782`. Rounded-up form: `(50,000 + 63) // 64 = 50,063 // 64 = 782`.

(b)

1. Dropping the short batch leaves 781 steps.
2. Unused examples per epoch: 16. A new shuffle can change which 16 are unused, but it does not guarantee a different omitted set. Even two different orders can share a tail: swap the first two entries and leave the final 16 in place. Without shuffling they are always the last 16.

(c)

1. Mean of batch means: `(781 × 2 + 5)/782 = 1567/782`, about 2.003836. (Each of the 782 batches counted once.)
2. Mean over examples: `(781 × 64 × 2 + 16 × 5)/50,000 = (99,968 + 80)/50,000 = 100,048/50,000 = 6253/3125 = 2.00096`. (Each example counted once.)
3. The difference is about 0.002876. It is small here because the short batch is 1 of 782 batches. It is not small when there are few batches, as in the seven-example case in the lesson (a difference of `92/21`, about 4.38).
4. The mean over examples is the epoch's mean loss per example. The mean of batch means gives each example in the short batch a weight of `1/(782 × 16)` and each example in a full batch a weight of `1/(782 × 64)`: four times as much weight for the short batch's examples.

<!-- run:059-28 -->
```python
from fractions import Fraction

n = 50_000
k = 64
full, remainder = divmod(n, k)
steps = full + (1 if remainder else 0)
print(f"n={n}, k={k}: {full} full batches, last batch has {remainder}, steps per epoch {steps}")
print("ceiling form:", (n + k - 1) // k)
print("with the short batch dropped:", full, "steps;", remainder, "examples unused per epoch")

batch_losses = [Fraction(2)] * full + [Fraction(5)]
batch_sizes = [k] * full + [remainder]
mean_of_means = sum(batch_losses) / len(batch_losses)
example_mean = sum(loss * size for loss, size in zip(batch_losses, batch_sizes, strict=True)) / sum(batch_sizes)
print("mean of batch means:", mean_of_means, "=", round(float(mean_of_means), 6))
print("mean over examples: ", example_mean, "=", round(float(example_mean), 6))
print("difference:", round(float(mean_of_means - example_mean), 6))
```
<!-- out:059-28 -->
```text
n=50000, k=64: 781 full batches, last batch has 16, steps per epoch 782
ceiling form: 782
with the short batch dropped: 781 steps; 16 examples unused per epoch
mean of batch means: 1567/782 = 2.003836
mean over examples:  6253/3125 = 2.00096
difference: 0.002876
```

When you compare two runs with different batch sizes, compare per-example means. Their batch means are weighted differently.

### Problem 7 (hard: an epoch generator)

Write a generator that yields `(epoch, batch)` for a given number of epochs. Version A receives a stream of batches. Version B receives a function that makes a new stream. Predict the output of each for the records `[1, 2, 3, 4, 5]`, batch size 2 and 2 epochs. Explain the difference, and make version B reject a stream passed by mistake.

**Worked solution.**

1. One epoch of five records with size 2 is `(1, 2)`, `(3, 4)`, `(5,)`: `5 = 2 × 2 + 1`, so two full batches and one short batch.
2. Version A loops over the same stream object in each epoch. Epoch 0 exhausts it. Epoch 1's loop runs zero times. Prediction: three items, all with epoch 0.
3. Version B calls `make_stream()` at the start of each epoch and receives a new generator. Prediction: six items, three with epoch 0 and three with epoch 1.
4. The difference is what is held across epochs: an iterator (one pass) or a callable that makes iterators (any number of passes).
5. To reject a stream passed where a function is needed, check `callable(make_stream)`. A generator object is not callable, so the check catches the slip. The check must run at the call, so it lives in an ordinary function, `epochs_from_factory`, that returns the generator made by the helper `_epochs`. This is the two-function design of the lesson again.

**Scope of this snippet.** The local `batches` below shows only the generator's per-item work. It assumes an iterable and a positive integer size; where it takes `transform`, the caller supplies a callable. It omits the public wrapper's eager checks to keep this example focused. Use version 3 above when invalid arguments must fail at the call.

<!-- run:059-29 -->
```python
def batches(values, size):
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)


def epochs_from_stream(stream, epochs):
    for epoch in range(epochs):
        for batch in stream:
            yield epoch, batch


def epochs_from_factory(make_stream, epochs):
    if not callable(make_stream):
        raise TypeError("make_stream must be callable")
    return _epochs(make_stream, epochs)


def _epochs(make_stream, epochs):
    for epoch in range(epochs):
        for batch in make_stream():
            yield epoch, batch


records = [1, 2, 3, 4, 5]


def make_stream():
    return batches(iter(records), 2)


print("a stream:  ", list(epochs_from_stream(make_stream(), 2)))
print("a factory: ", list(epochs_from_factory(make_stream, 2)))
try:
    epochs_from_factory(make_stream(), 2)
except TypeError as error:
    print("a stream given where a factory is needed:", type(error).__name__ + ":", error)
```
<!-- out:059-29 -->
```text
a stream:   [(0, (1, 2)), (0, (3, 4)), (0, (5,))]
a factory:  [(0, (1, 2)), (0, (3, 4)), (0, (5,)), (1, (1, 2)), (1, (3, 4)), (1, (5,))]
a stream given where a factory is needed: TypeError: make_stream must be callable
```

The first output line has three items where six were intended, with no error. The second has six. The third shows the mistake of line one turned into an immediate `TypeError`. A function such as `make_stream`, whose job is to construct and return a new object each time it is called, is called a **factory**.

## Notebook

The companion notebook is [pq059_iterators_generators_and_batching.ipynb](../../../notebooks/prereq_steps/pq059_iterators_generators_and_batching.ipynb). It follows this lesson in order: the protocol by hand, shared and separate iterators, the `for` statement written out, the empty-epoch bug, strict pairing, a generator with its local names shown at each pause, the batcher built line by line, the short last batch, seeded shuffling and a small training loop. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the source list, the number of requests, the values a generator totals, the number of items and the batch size, the seed and the number of epochs. The notebook draws this lesson's four figures live from your numbers, adds a plot of the batch count against the batch size that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq059_iterators_generators_and_batching.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The Python pages are the 3.13 documentation, which matches the Python installed for this layer (3.13.5). The addresses under `library/` for built-in types, functions and exceptions now redirect to the same pages under `builtins/`; the text quoted is from the page reached.

**Primary sources**

1. Python Software Foundation, "Glossary", Python 3.13 documentation, <https://docs.python.org/3.13/glossary.html>, accessed 2026-12-08. Entries *iterable* ("An object capable of returning its members one at a time"), *iterator* ("An object representing a stream of data"; a container "produces a fresh new iterator each time", and an iterator returns "the same exhausted iterator object ... making it appear like an empty container"), *generator* and *generator iterator*. Used in the first, second and fourth step-by-step parts.
2. Python Software Foundation, "Built-in Types: Iterator Types" and "Truth Value Testing", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html#iterator-types>, accessed 2026-12-08. States `iterator.__iter__()` ("Return the iterator object itself"), `iterator.__next__()` ("If there are no further items, raise the `StopIteration` exception"), "Once an iterator’s `__next__()` method raises `StopIteration`, it must continue to do so on subsequent calls", and that "empty sequences and collections" are false. Used in the first, second and sixth parts.
3. Python Software Foundation, "Built-in Functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. Entries `next` (the default form), `iter`, `zip` (lazy; stops at the shortest; `strict=True` raises `ValueError`; left-to-right order guaranteed), `callable` ("it is still possible that a call fails"), `divmod`, `enumerate` and `isinstance`. Used in the first, third, fifth, sixth and seventh parts.
4. Python Software Foundation, "Compound statements: The `for` statement", Python 3.13 language reference, <https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement>, accessed 2026-12-08. States that the expression "is evaluated once", that "An iterator is created for that iterable", and that the loop terminates "When the iterator is exhausted". Used in the second part.
5. Python Software Foundation, "Expressions: Yield expressions" and "Generator expressions", Python 3.13 language reference, <https://docs.python.org/3.13/reference/expressions.html#yield-expressions>, accessed 2026-12-08. States that a `yield` makes a generator function, that calling it "returns an iterator known as a generator", that execution "proceeds to the first yield expression, where it is suspended", what "suspended" retains, and the evaluation rule for the leftmost `for` clause of a generator expression. Used in the fourth part.
6. Python Software Foundation, "Simple statements: The `return` statement", Python 3.13 language reference, <https://docs.python.org/3.13/reference/simple_stmts.html#the-return-statement>, accessed 2026-12-08. States that in a generator function `return` "will cause `StopIteration` to be raised" and that the returned value "becomes the `StopIteration.value` attribute". Used in snippet 059-11.
7. Python Software Foundation, "Built-in Exceptions: `StopIteration`", Python 3.13 documentation, <https://docs.python.org/3.13/library/exceptions.html#StopIteration>, accessed 2026-12-08. States that a `StopIteration` raised by generator code "is converted into a `RuntimeError`". Used in snippet 059-30.
8. Python Software Foundation, "`inspect` — Inspect live objects", Python 3.13 documentation, <https://docs.python.org/3.13/library/inspect.html#inspect.getgeneratorstate>, accessed 2026-12-08. Lists the four generator states and defines `getgeneratorlocals`. Used in snippet 059-10.
9. Python Software Foundation, "`operator` — Standard operators as functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/operator.html#operator.length_hint>, accessed 2026-12-08. Defines `length_hint` as "an estimated length". Used in snippet 059-02.
10. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States `shuffle` ("Shuffle the sequence *x* in place"), the behaviour of `seed` with no argument, the `Random` class, saving and restoring state with `getstate` and `setstate`, reproducibility by "reusing a seed value", and that algorithms "are subject to change across Python versions". Used in snippets 059-18 to 059-20.
11. Python Software Foundation, "`itertools` — Functions creating iterators for efficient looping", Python 3.13 documentation, <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. Entries `islice` and `batched` ("The last batch may be shorter than *n*"; "Added in version 3.12"; "Changed in version 3.13: Added the *strict* option"). Used in the seventh part and the investigation.
12. Python Software Foundation, "An Informal Introduction to Python", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/introduction.html>, accessed 2026-12-08. States that "out of range slice indexes are handled gracefully when used for slicing". Used for version 1 of the batcher.
13. PyTorch Contributors, "torch.utils.data", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/data.html>, accessed 2026-12-08. States that `DataLoader` "represents a Python iterable over a dataset", documents `shuffle`, `drop_last` and `generator` in the words quoted, and assigns `IterableDataset` traversal to its `__iter__` implementation. Used in "Why a researcher cares" of the sixth part.
14. PyTorch Contributors, "Module", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html>, accessed 2026-12-08. States that `parameters()` will "Return an iterator over module parameters". Used in "Why a researcher cares" of the first part; the error message quoted there was produced by a run here with torch 2.15.0.

**Secondary sources to expand with**

- Python Software Foundation, *The Python Tutorial*, chapter 9, sections 9.8 "Iterators", 9.9 "Generators" and 9.10 "Generator Expressions", <https://docs.python.org/3.13/tutorial/classes.html#iterators>: the same protocol in two pages, with a class that implements `__iter__` and `__next__` by hand (worth reading after lesson 060).
- A. M. Kuchling, "Functional Programming HOWTO", Python 3.13 documentation, <https://docs.python.org/3.13/howto/functional.html>: longer sections on iterators, generator expressions and generators, and how to combine them into pipelines.
- Schemenauer, Peters and Hetland, "PEP 255 – Simple Generators", <https://peps.python.org/pep-0255/>: the proposal that introduced generators and the `yield` statement, with the motivation for suspending a function.
- Brandt Bucher, "PEP 618 – Add Optional Length-Checking To zip", <https://peps.python.org/pep-0618/>: why `strict=True` exists and what the default hides (the original text links it).
- Chris Angelico and Guido van Rossum, "PEP 479 – Change StopIteration handling inside generators", <https://peps.python.org/pep-0479/>: why a `StopIteration` raised inside a generator becomes a `RuntimeError`.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The original text says its code runs "in the course's Python 3.14 environment" and links the 3.14 documentation; the Python installed for this layer is 3.13.5. Both original code blocks were run on 3.13.5 on 2026-12-08 and printed exactly the expected output shown above them, so the text was left as it is. Whether the 3.14 pages word each rule identically was not checked line by line; the added text quotes the 3.13 pages only.

[Previous main lesson](../06_probability/058_concentration_and_laws_of_large_numbers.md) · [Next lesson](060_classes_methods_and_object_contracts.md) · [Course map](../../COURSE_MAP.md)
