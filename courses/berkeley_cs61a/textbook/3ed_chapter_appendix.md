> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/examples

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# Appendix: Examples

Companion code for the text. Each Python file can be downloaded and run on its own; its docstrings include doctests (`python3 -m doctest -v link.py`).

<a id="hog-two-ways"></a>
## Hog Two Ways[¶](3ed_examples.md#hog-two-ways)

[Hog Two Ways](https://www.composingprograms.com/3ed/dice-example) is a Gleam project that replaces the mutable dice functions of a Python Hog game with explicit state handling and with state passing. Download the whole project as [dice.zip](https://www.composingprograms.com/3ed/examples/dice/dice.zip).

<a id="link-py"></a>
## link.py[¶](3ed_examples.md#link-py)

The `Link` data class for linked lists from [Section 2.3](3ed_compound-data.md#linked-lists), with a `__str__` method that formats a linked list as its items within parentheses.

Source: [link.py](https://www.composingprograms.com/3ed/examples/link.py)

To see a linked list as a box-and-pointer diagram, paste its repr or str into the [drawing tool](https://www.composingprograms.com/3ed/draw).

link.py

```python
from __future__ import annotations
from dataclasses import dataclass

type LinkedList[T] = Link[T] | tuple[()]

@dataclass
class Link[T]:
    """A Link has a first value of type T and the rest of the linked list.

    The rest is either another Link or the empty tuple.

    >>> s = Link(3, Link(4, Link(5)))
    >>> s.first
    3
    >>> s.rest.first
    4
    >>> s.rest.rest.first
    5
    >>> s.rest.rest.rest == ()
    True
    >>> s
    Link(first=3, rest=Link(first=4, rest=Link(first=5, rest=())))
    >>> s.rest.rest
    Link(first=5, rest=())
    >>> print(s)
    (3 4 5)
    """
    first: T
    rest: LinkedList[T] = ()  # rest defaults to an empty linked list

    def __str__(self):
        return format_link(self)

def format_link(s: Link):
    """Return a Link s formatted as items within parentheses."""
    string = '(' + str(s.first)
    remaining = s.rest
    while isinstance(remaining, Link):
        string += ' ' + str(remaining.first)
        remaining = remaining.rest
    assert remaining == (), f'{s!r} is not a LinkedList'
    return string + ')'
```

<a id="tree-py"></a>
## tree.py[¶](3ed_examples.md#tree-py)

The `Tree` data class from [Section 2.3](3ed_compound-data.md#trees), with a `__str__` method that prints each branch indented below its label.

Source: [tree.py](https://www.composingprograms.com/3ed/examples/tree.py)

The [drawing tool](https://www.composingprograms.com/3ed/draw) draws a tree from its repr or str.

tree.py

```python
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Tree[T]:
    """A Tree has a label (of type T) and a list of branches, which are trees.

    >>> t = Tree(3, [Tree(1, []), Tree(2, [Tree(1, []), Tree(1, [])])])
    >>> t.branches[0]
    Tree(label=1, branches=[])
    >>> len(t.branches)
    2
    >>> t.branches[1].label
    2
    >>> len(t.branches[1].branches)
    2
    >>> expr = Tree(10, [Tree(6, [Tree(2), Tree('*'), Tree(3)]), Tree('+'), Tree(4)])
    >>> print(expr)
    10
      6
        2
        *
        3
      +
      4
    """
    label: T
    branches: list[Tree[T]] = field(default_factory=list)  # branches defaults to []

    def __str__(self):
        return format_tree(self)

def format_tree(t: Tree, indent='') -> str:
    "Format a tree with each branch indented below its label."
    assert isinstance(t, Tree), f'{t!r} is not a Tree'
    assert isinstance(t.branches, list), f'branches of {t!r} is not a list'
    string = indent + str(t.label)
    for b in t.branches:
        string += '\n' + format_tree(b, indent + '  ')
    return string

def is_leaf(t: Tree) -> bool:
    "Return whether a Tree t is a leaf with no branches."
    return not t.branches
```

[Chapter 2: Data

2.7 Object Abstraction](3ed_object-abstraction.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/functions

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# Functions Reference

The first chapter discusses expressions, names, assignment, control, and functions. This reference section contains the chapter’s most important definitions, along with a list of built-in functions and some mathematical background material that appears in examples.

<a id="expressions"></a>
## Expressions[¶](3ed_functions.md#expressions)

An *expression* is code that can be *evaluated* and therefore has a *value*.

Learning Python involves learning its different forms of expressions and how they are evaluated. Important kinds of expressions include:

- Numbers, which evaluate to themselves: `3.14` evaluates to the number `3.14`

- Names, which evaluate to their values in the current environment

- Call expressions, which call a function on some arguments

<a id="names"></a>
### Names[¶](3ed_functions.md#names)

Programs can have different behavior (such as displaying messages, sending email, etc.), but mostly exist to manipulate values. A *value* is a general term for some piece of data, which could be a single number or a whole document. This course starts by focusing on only a few types of values: numbers, boolean values (`True` and `False`), the `None` value, strings, and functions.

Code includes names, which refer to values. All expressions are evaluated in some *environment*, which is the part of the Python interpreter that tracks which names refer to which values. When a name and value are *bound* together in the environment, the name will evaluate to the value in that environment.

It means the same thing to say that a name is *bound* to a value or to say that a value is *assigned* to a name.

<a id="call-expressions"></a>
### Call Expressions[¶](3ed_functions.md#call-expressions)

Here are two example call expressions and their values:

```python
pow(2, 10)
```

`1024`

```python
pow(1 + 1, min(3, abs(-4)))
```

`8`

A call expression has an expression before its parentheses, which in this course we call the *operator* expression [[ 1 ]](3ed_functions.md#fn-operator). The operator is almost always a name, and it evaluates to the function being called.

A call expression also has expressions within its parentheses separated by commas, which in this course we call *operand* expressions. These evaluate to the arguments of the function.

Python evaluates a call expression by evaluating the operator, then evaluating the operands, then calling the function (the value of the operator) on its arguments (the values of the operands). Calling a function on some arguments returns a value, and the value of the call expression is the value returned by the function called.

For example, in `pow(1 + 1, min(3, abs(-4)))`:

- the operator is the name `pow`, and its value is the built-in `pow` function.

- the operands are `1 + 1` and `min(3, abs(-4))`, and their values are 2 and 3.

- calling the `pow` function on 2 and 3 returns 8, which is the value of the whole expression.

<a id="built-in-functions"></a>
### Built-in Functions[¶](3ed_functions.md#built-in-functions)

Python starts running all programs in the global environment. Initially, a lot of names are bound to built-in functions. For example, the name `max` is initially bound to the built-in max function. The built-in functions used in the first unit of the course are:

- `pow` always takes two numbers. `pow(x, y)` returns `x` raised to the power of `y`. `pow(2, 3)` returns 8.

- `abs` takes a single number and returns its absolute value. `abs(-5)` returns 5.

- `bool` takes a single argument and returns `True` if the argument is a true value (sometimes called a *truthy* value), otherwise it returns `False`. Some false values: `0`, `False`, `''`, `None`. All other numbers and strings are true values, as are all functions.

- `str` returns a string for any value. `str(123)` returns `'123'`.

- `round` takes a number and optionally the number of decimal places to round to, and returns the rounded number. `round(3.14159, 2)` returns 3.14, `round(3.5)` returns 4.

- `max` takes two or more arguments and returns the largest one. `max(1, 5, 3)` returns 5.

- `min` takes two or more arguments and returns the smallest one. `min(1, 5, 3)` returns 1.

- `len` takes one argument that has a length, such as a string. It returns the length of the string. It cannot be called on a number.

In Chapter 2 we’ll learn about other ways to call `max` and `min`. We’ll also learn about many other built-in functions, such as `sum`. A common pitfall: in Python, `sum(2, 3)` does not return 5. Use `add(2, 3)` or `2 + 3`.

Some functions need to be imported. The ones used in the first unit include:

- `add` always takes two arguments, which could both be numbers or both be strings. `add(2, 3)` returns 5 and `add('two', 'three')` returns `twothree`. For any two expressions `x` and `y`, `add(x, y)` has the same value and behavior as `x + y`

- `sub(x, y)` is the same as `x - y`

- `mul(x, y)` is the same as `x * y`

- `floordiv(x, y)` is the same as `x // y`

- `truediv(x, y)` is the same as `x / y`

<a id="numbers"></a>
## Numbers[¶](3ed_functions.md#numbers)

Many examples in this course involve concepts related to numbers, such as multiples and factors.

The definitions that appear on assignments and exams aim to be short, general, and precise rather than intuitive and conversational. For example, when defining the term *multiple*, you won’t see: “The multiples of 10 are 20, 30, 40, 50, and so on. They are what you get by repeatedly adding the same number.” That definition is problematic because “and so on” isn’t precise, and it leaves open a lot of questions, such as whether 0, 10, or -20 are multiples of 10. Instead, you’ll see: “`n` is a multiple of integer `m` if `n` equals `m * b` for some integer `b`.” This definition is shorter and clarifies that 0, 10, and -20 are all multiples of 10, just like 20, 30, 40, and 50.

Here are some useful concepts related to numbers:

A function `f` is *increasing* if `f(y) > f(x)` whenever `y > x`. Some properties of an increasing function `f` include:

- For any `x` and any positive `a`, `f(x + a) > f(x)`.

- `f(max(x, y)) = max(f(x), f(y))`

A closely related concept is *non-decreasing*: A function `f` is *non-decreasing* if `f(y) >= f(x)` whenever `y > x`. The properties are similar for a non-decreasing function `f`:

- For any `x` and any positive `a`, `f(x + a) >= f(x)`.

- `f(max(x, y)) = max(f(x), f(y))`

A positive integer `k` is a *factor* of a positive integer `n` if `n/k` is an integer. When `n/k` is an integer, we say that `k` *evenly divides* `n`. Some properties:

- `k` is a factor of `n` if `n` is a multiple of `k`.

- For any `n`, there are at least two factors: 1 and `n`. If these are the only two factors, then `n` is prime.

The remainder when dividing integer `n` by integer `k` is the smallest `r` such that `k*d + r` equals `n` for some integer `d`. The remainder when dividing `n`...

- by 10 is the last digit of `n`

- by 100 is the last two digits of `n`

- by `pow(10, p)` is the last `p` digits of `n` for positive integer `p`.

Footnotes[¶](3ed_functions.md#footnotes)

- The operator expression has different names in different documentation. For example, in the [Python Docs](https://docs.python.org/3/reference/expressions.html#calls) it is called the *primary*.

[↩](3ed_functions.md#fnref-f2GoOmzZpg)

[Chapter 1: Functions

1.7 Recursive Functions](3ed_recursive-functions.md)[Chapter 2: Data

2.1 Introduction](3ed_data.md)
