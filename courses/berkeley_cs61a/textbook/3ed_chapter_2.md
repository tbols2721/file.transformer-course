> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/data

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.1 Introduction

We concentrated in Chapter 1 on computational processes and on the role of functions in program design. We saw how to use primitive data (numbers) and primitive operations (arithmetic), how to form compound functions through composition and control, and how to create functional abstractions by giving names to processes. We also saw that higher-order functions enhance the expressiveness of a language by enabling us to manipulate, and thereby to reason, in terms of general methods of computation. This is much of the essence of programming.

This chapter focuses on data. The techniques we investigate here will allow us to represent and manipulate information about many different domains. Due to the explosive growth of the Internet, a vast amount of structured information is freely available to all of us online, and computation can be applied to a vast range of different problems. Effective use of built-in and user-defined data types is fundamental to data processing applications.

<a id="native-data-types"></a>
## Native Data Types[¶](3ed_data.md#native-data-types)

Every value in Python has a *class* that determines what type of value it is. Values that share a class also share behavior. For example, the integers `1` and `2` are both instances of the `int` class. These two values can be treated similarly. For example, they can both be negated or added to another integer. The built-in `type` function allows us to inspect the class of any value.

```python
>>> type(2)
<class 'int'>
```

The values we have used so far are instances of a small number of *native* data types that are built into the Python language. Native data types have the following properties:

- There are expressions that evaluate to values of native types, called *literals*.

- There are built-in functions and operators to manipulate values of native types.

The `int` class is the native data type used to represent integers. Integer literals (sequences of adjacent numerals) evaluate to `int` values, and mathematical operators manipulate these values.

```python
>>> 12 + 3000000000000000000000000
3000000000000000000000012
```

Python includes three native numeric types: integers (`int`), real numbers (`float`), and complex numbers (`complex`).

```python
>>> type(1.5)
<class 'float'>
>>> type(1+1j)
<class 'complex'>
```

<a id="floats"></a>
### Floats[¶](3ed_data.md#floats)

The name `float` comes from the way in which real numbers are represented in Python and many other programming languages: a “floating point” representation. While the details of how numbers are represented are not a topic for this text, some high-level differences between `int` and `float` objects are important to know. In particular, `int` objects represent integers exactly, without any approximation or limits on their size. On the other hand, `float` objects can represent a wide range of fractional numbers, but not all numbers can be represented exactly, and there are minimum and maximum values. Therefore, `float` values should be treated as approximations to real values. These approximations have only a finite amount of precision. Combining `float` values can lead to approximation errors; both of the following expressions would evaluate to `7` if not for approximation.

```python
>>> 7 / 3 * 3
7.0

>>> 1 / 3 * 7 * 3
6.999999999999999
```

Although `int` values are combined above, dividing one `int` by another yields a `float` value: a truncated finite approximation to the actual ratio of the two integers divided.

```python
>>> type(1/3)
<class 'float'>
>>> 1/3
0.3333333333333333
```

Problems with this approximation appear when we conduct equality tests.

```python
>>> 1/3 == 0.333333333333333312345  # Beware of float approximation
True
```

These subtle differences between the `int` and `float` class have wide-ranging consequences for writing programs, and so they are details that must be memorized by programmers. Fortunately, there are only a handful of native data types, limiting the amount of memorization required to become proficient in a programming language. Moreover, these same details are consistent across many programming languages, enforced by community guidelines such as the [IEEE 754 floating point standard](https://en.wikipedia.org/wiki/IEEE_floating_point).

<a id="non-numeric-types"></a>
### Non-Numeric Types[¶](3ed_data.md#non-numeric-types)

Values can represent many other types of data, such as sounds, images, locations, web addresses, network connections, and more. Some are represented by native data types, such as the `bool` class for values `True` and `False` and the `str` class for text values such as `'Hello, World!'`. The type for many other values must be defined by programmers using the means of combination and abstraction that we will develop in this chapter.

This chapter introduces many of Python’s native data types, as well as new ones we will create. For those interested in further details, a chapter on [native data types](https://diveintopython3.net/native-datatypes.html) in the online book Dive Into Python 3 gives a pragmatic overview of all Python’s native data types and how to manipulate them, including numerous usage examples and practical tips.

<a id="working-with-types"></a>
## Working with Types[¶](3ed_data.md#working-with-types)

Programming languages vary in their treatment of data types. Python is organized around types, but does not require that those types be written down explicitly in the code. Values of similar types can in many cases be used interchangeably by the same functions (such as `int` and `float` values). However, there are cases when examining, annotating, or conditioning on the type of a value is useful.

<a id="type-inspection"></a>
### Type Inspection[¶](3ed_data.md#type-inspection)

The built-in function `isinstance` takes a value and a class. It returns true if the value is an instance of the class. For example, `show` rounds `float` values before printing them, but prints all other values as they are.

```python
>>> def show(n):
        if isinstance(n, float):
            print(round(n, 2))
        else:
            print(n)
>>> show(100 / 3)
33.33
>>> show(100 > 5)
True
```

<a id="type-coercion"></a>
### Type Coercion[¶](3ed_data.md#type-coercion)

The process of converting a value of one type to an equivalent value of another type is called *type coercion*. A value of one native type can in some circumstances be converted to another. All values can be converted to a `str`. A string containing only a number can be converted to an `int` (if there is no decimal component) or `float`. Call a type on a value to perform the conversion.

```python
>>> str(12)
'12'
>>> float('34.56')
34.56
>>> int(78.0)
78
>>> int('9')
9
```

<a id="type-hints"></a>
### Type Hints[¶](3ed_data.md#type-hints)

Most functions are designed to be called on values of a particular type. A function can be annotated with the intended types of its formal parameters (the names of its arguments), as well as its return value following a `->` symbol. These annotations are called *type hints* in Python. In the example below, the formal parameter `x` and the return value are annotated as `int` values.

```python
>>> def square(x: int) -> int:
        return x * x
>>> square(5)
25
```

Type hints are not restrictions on what the function can take and return, but instead documentation of the function’s intended use. This `square` function could take and return `float` values, despite the type hints, and it would return successfully.

```python
>>> square(1.4142)
1.9999616399999998
```

The `square` function could also be called on `str` arguments, such as `square('three')`, which would cause a `TypeError`, but not because of the type hints. Instead, the call to `square` would be allowed, then an error would occur when the Python interpreter attempted to evaluate `x * x` with `x` bound to a `str` value.

**Union types.** A function that can take either a `str` or a `float` can be annotated with the union type `str | float`. This `double` function doubles a number, converting a `str` argument to a `float` and back.

```python
>>> def double(x: str | float) -> str | float:
        if isinstance(x, str):
            return str(2 * float(x))
        else:
            return 2 * x
>>> double('3')
'6.0'
>>> double(3.5)
7.0
```

**Type aliases.** One way to give a type a name is to use a `type` statement. User-defined types are conventionally capitalized. Once a new type name is introduced, it can be used in type hints.

```python
type Quantity = str | float

def double(x: Quantity) -> Quantity:
    if isinstance(x, str):
        return str(2 * float(x))
    else:
        return 2 * x
```

**Type variables.** A type variable is used to describe a function that takes and returns related types. A name, usually `T`, is used to indicate that the same type is involved in two or more formal parameters or return values. For example, the `identity` function takes an argument of any type and returns it.

```python
def identity[T](x: T) -> T:
    return x
```

Furthermore, a type variable can be constrained to be among a collection of other types. This hint for the `square` function indicates that it can take either an `int` or `float` value, and that its return value is the same type as its argument.

```python
def square[T: (int, float)](x: T) -> T:
    return x * x
```

This syntax for type variables and type aliases was only introduced recently, in Python 3.12 released in 2023. If you try these examples and see a `SyntaxError`, upgrade to a more recent version of Python.

**Type checkers.** Type hints can be *type checked*, which is a process that inspects the code in a Python file without executing it to determine whether names annotated with a type will be bound to compatible values. Likewise, it checks whether all return values of a function will be compatible with the annotated return type of that function. The Visual Studio Code editor with the Microsoft Python extension installed can detect type incompatibilities as you edit a Python source file, but this type checking is turned off by default. To turn it on, select *Settings* from the *Code* menu (Mac) or *Preferences* from the *File* menu (Windows), then change the setting called *Python › Analysis: Type Checking Mode* from `off` to `standard`. Search for “type checking mode” to find the setting. Then, type incompatibilities will be underlined as errors. Type checking for Python is not limited to VS Code and can be configured for many editors.

Type hints are optional and can in some cases make programs more difficult to read. Type checkers can often infer the types of formal parameters and return values even without adding type hints. Type hints are becoming more and more common in large Python programs, but remember that annotating a function with types does not change its behavior.

[Chapter 1: Functions

Functions Reference](3ed_functions.md)[Chapter 2: Data

2.2 Sequences](3ed_sequences.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/sequences

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.2 Sequences

```python
from pytutor import env_diagram
```

A sequence is an ordered collection of values. A sequence is not an instance of a particular built-in type in Python, but instead an abstraction: a collection of behaviors.

**Length.** A sequence has a finite length. An empty sequence has length 0.

**Item selection.** A sequence has an item corresponding to any non-negative integer index less than its length, starting at 0 for the first item.

While sequences are collections of items, which are values, each sequence itself is also a value. That is, a sequence can be given a name, passed as an argument, or returned from a function.

These behaviors are shared among several different data types, the most important of which is the `list`.

<a id="lists"></a>
## Lists[¶](3ed_sequences.md#lists)

A list can be constructed by placing expressions within square brackets separated by commas. Such an expression is called a list literal.

```python
>>> [10, 20]
[10, 20]
```

The items of a list can be accessed in two ways. The first way is via our familiar method of multiple assignment, which unpacks a list into its items and binds each item to a different name.

```python
>>> pair = [10, 20]
>>> pair
[10, 20]
>>> x, y = pair
>>> x
10
>>> y
20
```

A second method for accessing the items in a list is by the item selection operator, also expressed using square brackets. Unlike a list literal, a square-brackets expression directly following another expression does not evaluate to a `list` value, but instead selects an item from the value of the preceding expression.

```python
>>> pair[0]
10
>>> pair[1]
20
```

Lists in Python (and sequences in most other programming languages) are 0-indexed, meaning that the index 0 selects the first item, index 1 selects the second, and so on. One intuition that supports this indexing convention is that the index represents how far an item is offset from the beginning of the list.

The equivalent function for the item selection operator is called `getitem`, and it also uses 0-indexed positions to select items from a list.

```python
>>> from operator import getitem
>>> getitem(pair, 0)
10
>>> getitem(pair, 1)
20
```

A `list` can have any finite length, and modern computers can work with lists that contain millions of items.

The built-in `len` function returns the length of a sequence. Below, `digits` is a list with four items. The item at index 3 is 8.

```python
>>> digits = [1, 8, 2, 8]
>>> len(digits)
4
>>> digits[len(digits) - 1]
8
```

Lists can be added together and multiplied by integers. For sequences, addition and multiplication do not add or multiply items, but instead combine and replicate the sequences themselves. That is, the `+` operator (and the `add` function in the `operator` module) returns a list that is the concatenation of the added list arguments. The `*` operator (and the `mul` function in `operator`) can take a list and an integer `k` to return the list that consists of `k` repetitions of the original list.

```python
>>> [2, 7] + digits * 2
[2, 7, 1, 8, 2, 8, 1, 8, 2, 8]
```

Any values can be included in a list, including another list. Item selection can be applied multiple times in order to select a deeply nested item in a list containing lists.

```python
>>> pairs = [[10, 20], [30, 40]]
>>> pairs[1]
[30, 40]
>>> pairs[1][0]
30
```

Allowing lists to contain other lists enables us to create hierarchical structures --- structures made up of parts, which themselves are made up of parts, and so on.

```python
>>> dog = [['head', ['face', ['nose', 'eyes']], ['ears']], ['body', ['legs', ['paws']]], 'tail']
>>> dog[0]
['head', ['face', ['nose', 'eyes']], ['ears']]
```

We can visualize lists in environment diagrams using *box-and-pointer* notation. A list is depicted as adjacent boxes that contain the items of the list. Primitive values such as numbers, strings, boolean values, and `None` appear within an item box. Compound values, such as function values and other lists, are indicated by an arrow.

```python
env_diagram(r'''
one_two = [1, 2]
nested = [[1, 2], [],
          [[3, False, None],
           [4, lambda: 5]]]
''', cumulative=False)
```

Loading...

<a id="sequence-iteration"></a>
## Sequence Iteration[¶](3ed_sequences.md#sequence-iteration)

In many cases, we would like to iterate over the items of a sequence and perform some computation for each item in turn. This pattern is so common that Python has an additional control statement to process sequential data: the `for` statement.

Consider the problem of counting how many times a value appears in a sequence. We can implement a function to compute this count using a `while` loop.

```python
>>> def count(s, value):
        """Count the number of occurrences of value in sequence s."""
        total, index = 0, 0
        while index < len(s):
            if s[index] == value:
                total = total + 1
            index = index + 1
        return total

>>> count(digits, 8)
2
```

The Python `for` statement can simplify this function body by iterating over the item values directly without introducing the name `index` at all.

```python
>>> def count(s, value):
        """Count the number of occurrences of value in sequence s."""
        total = 0
        for item in s:
            if item == value:
                total = total + 1
        return total

>>> count(digits, 8)
2
```

A `for` statement consists of a single clause with the form:

```python
for <name> in <expression>:
    <suite>
```

A `for` statement is executed by the following procedure:

- Evaluate the header `<expression>`, which must yield an iterable value.

- For each item value in that iterable value, in order: A. Bind `<name>` to that value in the current frame. B. Execute the `<suite>`.

This execution procedure refers to *iterable values*. Lists are a type of sequence, and sequences are iterable values. Their items are considered in their sequential order. Python includes other iterable types, but we will focus on sequences for now; the general definition of the term “iterable” appears in the section on iterators in Chapter 4.

An important consequence of this evaluation procedure is that `<name>` will be bound to the last item of the sequence after the `for` statement is executed (unless the sequence is empty). The `for` loop introduces yet another way in which the environment can be updated by a statement.

<a id="sequence-unpacking"></a>
### Sequence Unpacking[¶](3ed_sequences.md#sequence-unpacking)

A common pattern in programs is to have a sequence of items that are themselves sequences, but all of a fixed length. A `for` statement may include multiple names in its header to “unpack” each item sequence into its respective items. For example, we may have a list of two-item lists.

```python
>>> pairs = [[1, 2], [2, 2], [2, 3], [4, 4]]
```

and wish to find the number of these pairs that have the same first and second item.

```python
>>> same_count = 0
```

The following `for` statement with two names in its header will bind each name `x` and `y` to the first and second items in each pair, respectively.

```python
>>> for x, y in pairs:
        if x == y:
            same_count = same_count + 1

>>> same_count
2
```

This pattern of binding multiple names to multiple values in a fixed-length sequence is called *sequence unpacking*; it is the same pattern that we see in assignment statements that bind multiple names to multiple values.

<a id="ranges"></a>
### Ranges[¶](3ed_sequences.md#ranges)

A `range` is another built-in type of sequence in Python, which represents a range of integers. Ranges are created with `range`, which takes two integer arguments: the first number and one beyond the last number in the desired range.

```python
>>> range(1, 10)  # Includes 1, but not 10
range(1, 10)
```

Calling the `list` constructor on a range evaluates to a list with the same items as the range, so that the items can be easily inspected.

```python
>>> list(range(5, 8))
[5, 6, 7]
```

If only one argument is given, it is interpreted as one beyond the last value for a range that starts at 0.

```python
>>> list(range(4))
[0, 1, 2, 3]
```

Ranges commonly appear as the expression in a `for` header to specify the number of times that the suite should be executed. A common convention is to use a single underscore character for the name in the `for` header if the name is unused in the suite.

```python
>>> for _ in range(3):
        print('Go Bears!')

Go Bears!
Go Bears!
Go Bears!
```

This underscore is just another name in the environment as far as the interpreter is concerned, but has a conventional meaning among programmers that indicates the name will not appear in any future expressions.

<a id="sequence-processing"></a>
## Sequence Processing[¶](3ed_sequences.md#sequence-processing)

Sequences are such a common form of compound data that whole programs are often organized around this single abstraction. Modular components that have sequences as both inputs and outputs can be mixed and matched to perform data processing. Complex components can be defined by chaining together a pipeline of sequence processing operations, each of which is simple and focused.

<a id="list-comprehensions"></a>
### List Comprehensions[¶](3ed_sequences.md#list-comprehensions)

Many sequence processing operations can be expressed by evaluating a fixed expression for each item in a sequence and collecting the resulting values in a result sequence. In Python, a list comprehension is an expression that performs such a computation.

```python
>>> odds = [1, 3, 5, 7, 9]
>>> [x+1 for x in odds]
[2, 4, 6, 8, 10]
```

The `for` keyword above is not part of a `for` statement, but instead part of a list comprehension because it is contained within square brackets. The sub-expression `x+1` is evaluated with `x` bound to each item of `odds` in turn, and the resulting values are collected into a list.

Another common sequence processing operation is to select a subset of values that satisfy some condition. List comprehensions can also express this pattern, for instance selecting all items of `odds` that evenly divide `25`.

```python
>>> [x for x in odds if 25 % x == 0]
[1, 5]
```

The general form of a list comprehension is:

```python
[<map expression> for <name> in <sequence expression> if <filter expression>]
```

To evaluate a list comprehension, Python evaluates the `<sequence expression>`, which must return an iterable value. Then, for each item in order, the item value is bound to `<name>`, the filter expression is evaluated (if present), and if it evaluates to a true value (or there is no filter), the map expression is evaluated. The values of the map expression are collected into a list.

<a id="aggregation"></a>
### Aggregation[¶](3ed_sequences.md#aggregation)

A third common pattern in sequence processing is to aggregate all values in a sequence into a single value. The built-in functions `sum`, `min`, and `max` are all examples of aggregation functions.

By combining the patterns of evaluating an expression for each item, selecting a subset of items, and aggregating items, we can solve problems using a sequence processing approach.

A perfect number is a positive integer that is equal to the sum of its divisors. The divisors of `n` are positive integers less than `n` that divide evenly into `n`. Listing the divisors of `n` can be expressed with a list comprehension.

```python
>>> def divisors(n):
        return [1] + [x for x in range(2, n) if n % x == 0]

>>> divisors(4)
[1, 2]
>>> divisors(12)
[1, 2, 3, 4, 6]
```

Using `divisors`, we can compute all perfect numbers up to 1000 with another list comprehension. (The range begins at 2 because `divisors(1)` is `[1]`, which sums to 1, but 1 is not a perfect number.)

```python
>>> [n for n in range(2, 1000) if sum(divisors(n)) == n]
[6, 28, 496]
```

We can reuse our definition of `divisors` to solve another problem, finding the minimum perimeter of a rectangle with integer side lengths, given its area. The area of a rectangle is its height times its width. Therefore, given the area and height, we can compute the width. We can assert that the height evenly divides the area to ensure that the side lengths are integers.

```python
>>> def width(area, height):
        assert area % height == 0
        return area // height
```

The perimeter of a rectangle is the sum of its side lengths.

```python
>>> def perimeter(width, height):
        return 2 * width + 2 * height
```

The height of a rectangle with integer side lengths must be a divisor of its area. We can compute the minimum perimeter by considering all heights.

```python
>>> def minimum_perimeter(area):
        heights = divisors(area)
        perimeters = [perimeter(width(area, h), h) for h in heights]
        return min(perimeters)

>>> area = 80
>>> width(area, 5)
16
>>> perimeter(16, 5)
42
>>> perimeter(10, 8)
36
>>> minimum_perimeter(area)
36
>>> [minimum_perimeter(n) for n in range(1, 10)]
[4, 6, 8, 8, 12, 10, 16, 12, 12]
```

**Type hints.** It is possible to indicate that a formal parameter or return value is a `list` and also that it is a list of items that all have a common type. For example, the type hint `list[int]` indicates that a name should be used for a list of integers.

A type hint describing `[[1, 2], [3, 4], [5, 6]]` would be `list[list[int]]`, since it is a list containing lists of integers. The fact that each list item contains exactly two integers is not something that a list type hint can specify in Python.

```python
>>> def divisible_by(s: list[int], k: int) -> list[int]:
        "The items in s that are divisible by k."
        return [n for n in s if n % k == 0]

>>> divisible_by([3, 4, 5, 6, 7, 8], 4)
[4, 8]
```

<a id="higher-order-functions"></a>
### Higher-Order Functions[¶](3ed_sequences.md#higher-order-functions)

The common patterns we have observed in sequence processing can be expressed using higher-order functions. First, evaluating an expression for each item in a sequence can be expressed by applying a function to each item.

```python
>>> def apply_to_all(map_fn, s):
        return [map_fn(x) for x in s]
```

Selecting only items for which some expression is true can be expressed by applying a function to each item.

```python
>>> def keep_if(filter_fn, s):
        return [x for x in s if filter_fn(x)]
```

Finally, many forms of aggregation can be expressed as repeatedly applying a two-argument function to the `reduced` value so far and each item in turn.

```python
>>> def reduce(reduce_fn, s, initial):
        reduced = initial
        for x in s:
            reduced = reduce_fn(reduced, x)
        return reduced
```

Using `mul` as the `reduce_fn` and 1 as the `initial` value, `reduce` can be used to multiply together a sequence of numbers.

```python
>>> from operator import mul
>>> reduce(mul, [2, 4, 8], 1)
64
```

We can find perfect numbers using these higher-order functions as well.

```python
>>> def divisors_of(n):
        divides_n = lambda x: n % x == 0
        return [1] + keep_if(divides_n, range(2, n))

>>> divisors_of(12)
[1, 2, 3, 4, 6]
>>> from operator import add
>>> def sum_of_divisors(n):
        return reduce(add, divisors_of(n), 0)

>>> def perfect(n):
        return sum_of_divisors(n) == n

>>> keep_if(perfect, range(2, 1000))
[6, 28, 496]
```

**Conventional names.** In the computer science community, the more common name for `apply_to_all` is `map` and the more common name for `keep_if` is `filter`. In Python, the built-in `map` and `filter` are generalizations of these functions that do not return lists. These functions are discussed in Chapter 2’s section on lazy evaluation. The `apply_to_all` and `keep_if` functions above are equivalent to applying the `list` constructor to the result of built-in `map` and `filter` calls.

```python
>>> apply_to_all = lambda map_fn, s: list(map(map_fn, s))
>>> keep_if = lambda filter_fn, s: list(filter(filter_fn, s))
```

The `reduce` function is built into the `functools` module of the Python standard library. In this version, the `initial` argument is optional.

```python
>>> from functools import reduce
>>> from operator import mul
>>> def product(s):
        return reduce(mul, s)

>>> product([1, 2, 3, 4, 5])
120
```

In Python programs, it is more common to use list comprehensions directly rather than higher-order functions, but both approaches to sequence processing are widely used.

<a id="sequence-abstraction"></a>
## Sequence Abstraction[¶](3ed_sequences.md#sequence-abstraction)

We have introduced two native data types that satisfy the conditions with which we began this section: length and item selection. Python includes two more behaviors of sequence types that extend the sequence abstraction.

**Membership.** A value can be tested for membership in a sequence. Python has two operators `in` and `not in` that evaluate to `True` or `False` depending on whether an item appears in a sequence.

```python
>>> digits
[1, 8, 2, 8]
>>> 2 in digits
True
>>> 1828 not in digits
True
```

**Slicing.** Sequences contain smaller sequences within them. A *slice* of a sequence is any contiguous span of the original sequence, designated by a pair of integers. As with the `range` constructor, the first integer indicates the starting index of the slice and the second indicates one beyond the ending index.

In Python, sequence slicing is expressed similarly to item selection, using square brackets. A colon separates the starting and ending indices. Any bound that is omitted is assumed to be an extreme value: 0 for the starting index, and the length of the sequence for the ending index.

```python
>>> digits[0:2]
[1, 8]
>>> digits[1:]
[8, 2, 8]
```

Enumerating these additional behaviors of the Python sequence abstraction gives us an opportunity to reflect upon what constitutes a useful data abstraction in general. The richness of an abstraction (that is, how many behaviors it includes) has consequences. For users of an abstraction, additional behaviors can be helpful. On the other hand, complicated abstractions take longer for users to learn.

Sequences have a rich abstraction (with length, item selection, membership, and slicing) because they are so ubiquitous in computing that learning a few complex behaviors is justified. In general, most user-defined abstractions should be kept as simple as possible.

**Further reading.** Slice notation admits a variety of special cases, such as negative starting values, ending values, and step sizes. A complete description appears in the subsection called [slicing a list](https://diveintopython3.net/native-datatypes.html#slicinglists) in Dive Into Python 3. In this chapter, we will only use the basic features described above.

<a id="strings"></a>
## Strings[¶](3ed_sequences.md#strings)

Text values are perhaps more fundamental to computer science than even numbers. Python programs are written and stored as text. The native data type for text in Python is called a string, and corresponds to the constructor `str`.

There are many details of how strings are represented, expressed, and manipulated in Python. Strings are another example of a rich abstraction, one that requires a substantial commitment on the part of the programmer to master. This section serves as a condensed introduction to essential string behaviors.

String literals can express arbitrary text, surrounded by either single or double quotation marks.

```python
>>> 'I am string!'
'I am string!'
>>> "I've got an apostrophe"
"I've got an apostrophe"
>>> '您好'
'您好'
```

We have seen strings already in our code, as docstrings, in calls to `print`, and as error messages in `assert` statements.

Strings satisfy the two basic conditions of a sequence that we introduced at the beginning of this section: they have a length and they support item selection.

```python
>>> city = 'Berkeley'
>>> len(city)
8
>>> city[3]
'k'
```

The items of a string are themselves strings that have only a single character. A character is any single letter of the alphabet, punctuation mark, or other symbol. Unlike many other programming languages, Python does not have a separate character type; any text is a string, and strings that represent single characters have a length of 1.

Like lists, strings can also be combined via addition and multiplication.

```python
>>> 'Berkeley' + ', CA'
'Berkeley, CA'
>>> 'Shabu ' * 2
'Shabu Shabu '
```

**Membership.** The behavior of strings diverges from other sequence types in Python. The string abstraction does not conform to the full sequence abstraction that we described for lists and ranges. In particular, the membership operator `in` applies to strings, but has an entirely different behavior than when it is applied to other sequences. It matches substrings rather than items.

```python
>>> 'here' in "Where's Waldo?"
True
```

**Multiline literals.** Strings aren’t limited to a single line. Triple quotes delimit string literals that span multiple lines. We have used this triple quoting extensively already for docstrings.

```python
>>> """The Zen of Python
claims, "Readability counts."
Read more: import this."""
'The Zen of Python\nclaims, "Readability counts."\nRead more: import this.'
```

In the printed result above, the `\n` (pronounced “*backslash en*”) is a single item that represents a new line. Although it appears as two characters (backslash and “n”), it is considered a single character for the purposes of length and item selection.

**String coercion.** A string can be created from any object in Python by calling the `str` constructor function with an object value as its argument. This feature of strings is useful for constructing descriptive strings from objects of various types.

```python
>>> str(1 + 1) + ' is an item of ' + str(digits)
'2 is an item of [1, 8, 2, 8]'
```

**String interpolation.** A string can also be created by inserting the string representation of the values of expressions into a larger template, called an f-string or *formatted string literal*. Preceding a string literal by the letter f directs Python to evaluate all expressions contained within braces and include the string representations of their values.

```python
>>> f'{1 + 1} is an item of {digits}'
'2 is an item of [1, 8, 2, 8]'
```

**Further reading.** Encoding text in computers is a complex topic. In this chapter, we will abstract away the details of how strings are represented. However, for many applications, the particular details of how strings are encoded by computers are essential knowledge. [The strings chapter of Dive Into Python 3](https://diveintopython3.net/strings.html) provides a description of character encodings and Unicode. The [Python tutorial section on f-strings](https://docs.python.org/3/tutorial/inputoutput.html#formatted-string-literals) describes the many ways that the format of values can be specified.

<a id="dictionaries"></a>
## Dictionaries[¶](3ed_sequences.md#dictionaries)

Dictionaries are Python’s built-in data type for storing and manipulating correspondence relationships. A dictionary is an ordered collection of key-value pairs. The purpose of a dictionary is to provide an abstraction for storing and retrieving values that are looked up not by consecutive integers, but by descriptive keys.

Strings commonly serve as keys, because strings are our conventional representation for names of things. This dictionary literal gives the values of various Roman numerals.

```python
>>> numerals = {'I': 1, 'V': 5, 'X': 10}
>>> numerals
{'I': 1, 'V': 5, 'X': 10}
>>> len(numerals)
3
```

Looking up values by their keys uses the item selection operator that we previously applied to sequences.

```python
>>> numerals['X']
10
```

A dictionary can have at most one value for each key. The order of key-value pairs is determined by the order that the keys first appear, but only the last value is retained.

```python
>>> {'X': 11, 'V': 5, 'X': 10}
{'X': 10, 'V': 5}
```

A key of a dictionary cannot be a list or another dictionary (or, more generally, any other [unhashable](https://docs.python.org/3/glossary.html#term-hashable) value). This restriction is tied to the underlying implementation of [dictionaries in Python](https://docs.python.org/3/library/stdtypes.html#dict).

Dictionaries also support ways of iterating over the key-value pairs of a dictionary. The simplest approach iterates over the keys using a `for` statement.

```python
>>> for k in numerals:
        print('key:', k, 'value:', numerals[k])
key: I value: 1
key: V value: 5
key: X value: 10
```

Similarly, it’s possible to create a list of a dictionary’s keys.

```python
>>> list(numerals)
['I', 'V', 'X']
```

Dictionaries can appear in environment diagrams as well.

```python
env_diagram(r'''
numerals = {'I': 1, 'V': 5, 'X': 10}
''', cumulative=False)
```

Loading...

The type hint for a dictionary can be just `dict` or specify a type for the keys and a type for the values. For example, the type hint describing the `numerals` dictionary would be `dict[str, int]`.

<a id="dot-notation"></a>
### Dot Notation[¶](3ed_sequences.md#dot-notation)

Using a *dot expression*, it is also possible to iterate over the values or key-value pairs of a dictionary. A dot expression is a way to access parts of compound data or access behavior that is specific to the type of the value. The many details of dot notation are discussed in section 2.5 on object-oriented programming. For now, it is sufficient to know that `.values()` accesses the values of a dictionary and `.items()` accesses the key-value pairs. These are called *methods* of the dictionary.

```python
>>> for v in numerals.values():
        print(v)
1
5
10
>>> for k, v in numerals.items():
        print(k, v)
I 1
V 5
X 10
```

Another useful method on dictionaries is `get`, which returns either the value for a key, if the key is present, or a default value. The arguments to `get` are the key and the default value.

```python
>>> numerals.get('A', 0)
0
>>> numerals.get('V', 0)
5
```

A list of key-value pairs can be converted into a dictionary by calling `dict`.

```python
>>> dict([[3, 9], [4, 16], [5, 25]])
{3: 9, 4: 16, 5: 25}
```

Dictionaries also have a comprehension syntax analogous to those of lists. A key expression and a value expression are separated by a colon. Evaluating a dictionary comprehension creates a new dictionary object.

```python
>>> {x: x*x for x in range(3,6)}
{3: 9, 4: 16, 5: 25}
```

<a id="tuples"></a>
## Tuples[¶](3ed_sequences.md#tuples)

A tuple is a sequence that can be the key of a dictionary (as long as the tuple contains no disallowed values such as lists or dictionaries). It is created using a tuple literal that separates item expressions by commas. Parentheses are optional but almost always included in practice. Any values can be placed within tuples.

```python
>>> 1, 2 + 3
(1, 5)
>>> ("the", 1, ("and", "only"))
('the', 1, ('and', 'only'))
>>> type( (10, 20) )
<class 'tuple'>
```

Empty and one-item tuples have special literal syntax.

```python
>>> ()    # 0 items
()
>>> (10,) # 1 item
(10,)
```

Like lists, tuples have a finite length and support item selection, slicing, and membership. Their items can also be unpacked using assignment.

```python
>>> code = ('up', 'up', 'down', 'down') + ('left', 'right') * 2
>>> len(code)
8
>>> code[3]
'down'
>>> 'left' in code
True
>>> code[1:3]
('up', 'down')
>>> u, d = code[1:3]
>>> u
'up'
>>> d
'down'
```

The type hint for a tuple can specify the type of value in each position, since tuples are often used to hold multiple types. The example below contains a type hint `tuple[str, int]` for a two-item tuple holding a `str` and then an `int`. This format of type hint differs from list type hints, which only specify one shared type for all the items in the list. As a consequence, the type hint for a tuple can specify the length of a tuple, while the type hint for a list cannot.

```python
>>> def display_age(person: tuple[str, int], year: int) -> None:
        name, year_born = person
        print(name, 'was', year - year_born, 'years old in', year)

>>> keanu = ("Keanu Reeves", 1964)
>>> display_age(keanu, 1999)
Keanu Reeves was 35 years old in 1999
```

If a dictionary needs compound keys, tuples are a common choice. This dictionary distinguishes between Michael Jordan the basketball player and Michael B. Jordan the actor by associating each with his birth year.

```python
>>> top_movies = {
        ('Michael Jordan', 1963): 'Space Jam',
        ('Michael Jordan', 1987): 'Black Panther',
    }
>>> top_movies[('Michael Jordan', 1963)]
'Space Jam'
```

A precise type hint describing the `top_movies` dictionary would be `dict[tuple[str, int], str]`, which describes that the keys are two-element tuples and the values are strings.

[Chapter 2: Data

2.1 Introduction](3ed_data.md)[Chapter 2: Data

2.3 Compound Data](3ed_compound-data.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/compound-data

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.3 Compound Data

```python
from pytutor import env_diagram
```

As we consider the wide set of things in the world that we would like to represent in our programs, we find that most of them have compound structure. For example, a geographic position has latitude and longitude coordinates. A date has a year, month, and day. Introducing dedicated types to represent concepts in the world, such as positions and dates, has proven to be an excellent way to organize complex programs.

<a id="the-object-metaphor"></a>
## The Object Metaphor[¶](3ed_compound-data.md#the-object-metaphor)

An object combines values and behavior. The central characteristic of objects is that they represent information but also *behave* like the information that they represent. When an object is printed, it provides text to describe itself. If an object is a combination of parts, it provides access to those parts. Objects are both information and functionality, bundled together to provide abstract representations.

In Python, all values are objects. Rather than data consisting of only numbers manipulated by functions, data are objects that have types which endow those objects with behavior. Python’s `date` type provides an excellent illustration. While a program could use a list of integers (a year, month, and day) to represent a date, a `date` object bundles in a great deal of date-related functionality.

```python
>>> from datetime import date
>>> date
<class 'datetime.date'>
>>> final = date(2026, 12, 18)
>>> final
datetime.date(2026, 12, 18)
```

The name `date` is bound to a *class*, which represents a kind of value. Individual dates are called *instances* or *objects* of that class. Instances are *constructed* by calling the class on arguments that describe the instance.

While `final` was constructed from primitive numbers, it behaves like a date. For instance, subtracting it from another date will give a time difference, which we can print.

```python
>>> print(date(2026, 12, 21) - final)
3 days, 0:00:00
```

Objects have *attributes*, which are named values that are part of the object. In Python, like many other programming languages, we use dot notation to designate an attribute of an object.

<expression> . <name>

Above, the `<expression>` evaluates to an object, and `<name>` is the name of an attribute for that object.

Attribute names are not available in the global environment. Instead, they are particular to the object instance preceding the dot.

```python
>>> final.year
2026
>>> final.day
18
```

Objects also have *methods*, which are function-valued attributes. Metaphorically, we say that the object “knows” how to carry out those methods. By implementation, methods are functions that compute their results from both their arguments and their object. For example, the `strftime` method (an abbreviation for “string format of time”) of `final` takes a single argument that specifies how to display a date (e.g., `%A` means that the day of the week should be spelled out in full).

```python
>>> final.strftime('%A, %B %d')
'Friday, December 18'
```

Computing the return value of `strftime` requires two inputs: the string that describes the format of the output and the date information bundled into `final`. Date-specific logic is applied within this method to yield this result. We never stated that the 18th of December, 2026, was a Friday, but knowing the corresponding weekday is part of what it means to be a date. By bundling behavior and information together, this Python object offers us a convincing, self-contained abstraction of a date.

Dates are objects, but numbers, strings, lists, and ranges are all objects as well. They represent values, but also behave in a manner that befits the values they represent. They also have attributes and methods. For instance, strings have several methods that facilitate text processing.

```python
>>> '1234'.isnumeric()
True
>>> 'rOBERT dE nIRO'.swapcase()
'Robert De Niro'
>>> 'eyes'.upper().endswith('YES')
True
```

<a id="data-classes"></a>
## Data Classes[¶](3ed_compound-data.md#data-classes)

To represent positions as objects, we would like our programming language to have the capacity to introduce a new class, the `Position`, which couples together a latitude and longitude into a *compound* object that our programs can manipulate as a single conceptual unit, but which also has two coordinates that can be accessed using dot expressions.

We could use a two-element list to represent a position, but then we would have to remember whether the latitude or longitude came first everywhere that we want to access its coordinates.

We can instead create a `Position` type that has attributes called `lat` and `lon` using a `class` statement with a `dataclass` decorator. The `class` statement is used to create new user-defined types. Many more details of `class` statements will be described in Section 2.5 on object-oriented programming. The `dataclass` decorator simplifies the creation of classes for compound data. The lines indented below the `class` header declare that every `Position` object has two attributes `lat` and `lon` that are intended to be numbers.

```python
>>> from dataclasses import dataclass

>>> @dataclass
    class Position:
        "A geographic position."
        lat: float
        lon: float
```

Once this class statement is executed, new `Position` objects can be created by calling `Position` on a pair of numbers. The coordinates of a position are accessed using dot expressions.

```python
>>> sydney = Position(-33.87, 151.21)
>>> sydney.lat
-33.87
>>> sydney.lon
151.21
>>> sydney
Position(lat=-33.87, lon=151.21)
>>> type(sydney) == Position
True
>>> isinstance(sydney, Position)
True
```

A `Position` can be formatted to include cardinal directions (N, S, E, W) by defining a function that takes a `Position` and returns a `str`. [[ 1 ]](3ed_compound-data.md#fn-repr)

```python
>>> def format_pos(p: Position) -> str:
        "Format the position as a string with directional suffixes."
        assert abs(p.lat) <= 90 and abs(p.lon) <= 180, f'{p!r} is not on Earth!'
        if p.lat >= 0:
            lat_dir = "N"
        else:
            lat_dir = "S"

        if p.lon >= 0:
            lon_dir = "E"
        else:
            lon_dir = "W"

        return f"{abs(p.lat)}° {lat_dir}, {abs(p.lon)}° {lon_dir}"

>>> format_pos(sydney)
'33.87° S, 151.21° E'
```

We can redefine the `Position` class to include a `__str__` method, which is a function defined within a class. This special name `__str__` directs Python to call `format_pos` each time any `Position` is printed or passed to `str`. A full description of how to add behavior to classes appears in Section 2.5 on object-oriented programming. For now, we will focus on ensuring that our user-defined data types provide useful information when printed.

```python
>>> @dataclass
    class Position:
        "A geographic position."
        lat: float
        lon: float

        def __str__(self):
            return format_pos(self)
>>> sydney = Position(-33.87, 151.21)
>>> str(sydney)
'33.87° S, 151.21° E'
>>> print('The position of Sydney is', sydney)
The position of Sydney is 33.87° S, 151.21° E
```

<a id="data-abstraction"></a>
## Data Abstraction[¶](3ed_compound-data.md#data-abstraction)

Before continuing with further examples of user-defined types, it is worth observing the role of abstraction in the position example. By defining a class, we can use a `Position`---accessing its named attributes (`lat` and `lon`) or printing it---without needing to specify or decide how its primitive components are stored and combined. Without using a `class` statement, we would need to decide whether a position is represented as a list, a dictionary, or some other way, and each time we wanted to print a position we would need to call `format_pos`.

In fact, all the native classes we have used are also abstractions. A Python list has some way in which its items are stored and combined, but we can use a list---accessing its length and items---without reasoning about its representation in the computer’s memory. We can print a list without thinking about the process that constructs its printed representation. Likewise, dictionaries and strings are abstractions that allow us to interact with compound data while abstracting away the details of exactly how a dictionary looks up a value by its key or how a string can represent letters in many different alphabets. Even `int` and `float` types are abstractions that allow us to work with numbers without always reasoning about the details of how numbers are stored by the transistors of a computer.

Data abstraction involves giving a name to a type of data and interacting with compound data values according to a fixed set of operations that are specific to that type of data, without making assumptions or reasoning about how those operations are implemented. It is analogous to functional abstraction, which involves giving a name to a computational process and using it (by calling a function) without making assumptions or reasoning about how the process is implemented.

Eventually learning about the implementation of data abstractions is both interesting and important for building useful software. But it is also helpful to learn to work with data abstractly. Expert programmers not only understand how numbers, lists, dictionaries, and classes are implemented, but also learn to use these types of objects without always thinking about their implementation. The concept of an object, which is shared by many programming languages, is designed to help separate the use and implementation of compound data.

<a id="linked-lists"></a>
## Linked Lists[¶](3ed_compound-data.md#linked-lists)

So far, we have used only native types to represent sequences. However, we can also develop sequence representations that are not built into Python. For example, a common and useful representation of a sequence is the *linked list*.

A linked list combines a `first` item of a sequence and the `rest` of the sequence. Linked lists have a recursive structure: the rest of a linked list is another linked list. It is possible to represent a linked list just with two-element tuples, using the empty tuple to represent an empty linked list. In this way, we see that any method of combining two values can be used to represent a sequence of any length.

```python
env_diagram(r'''
s = (9, (7, (5, (3, ()))))
''', cumulative=False)
```

Loading...

Linked lists differ from two-item tuples because of their regular structure: each first item has the same type and each second item is another linked list. We can express this structure using a data class for linked lists.

```python
>>> type LinkedList[T] = Link[T] | tuple[()]

>>> @dataclass
    class Link[T]:
        "A Link has a first value of type T and the rest of the linked list."
        first: T
        rest: LinkedList[T] = ()  # rest defaults to an empty linked list
```

The type `tuple[()]` has only one compatible value: the empty tuple.

The examples below demonstrate how to construct a linked list containing the numbers 3, 4, and 5 and how to access its items using `first` and `rest` attributes.

```python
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
```

There is no one standardized way to display a linked list, but a common one is to show the items it contains within parentheses and without commas. This notation was introduced by the Lisp programming language, one of the oldest languages still widely used today.

Adding a `__str__` method to the `Link` class generates this string representation each time a `Link` object is printed or passed to `str`.

```python
>>> def format_link(s: Link):
        """Return a Link s formatted as items within parentheses."""
        string = '(' + str(s.first)
        remaining = s.rest
        while isinstance(remaining, Link):
            string += ' ' + str(remaining.first)
            remaining = remaining.rest
        assert remaining == (), f'{s!r} is not a LinkedList'
        return string + ')'
>>> @dataclass
    class Link[T]:
        "A Link has a first value of type T and the rest of the linked list."
        first: T
        rest: LinkedList[T] = ()  # rest defaults to an empty linked list

        def __str__(self):
            return format_link(self)
>>> s = Link(3, Link(4, Link(5)))
>>> print(s)
(3 4 5)
```

The complete [Link class](https://composingprograms.com/3ed/examples/#link-py) appears in the examples appendix.

The most common way to visualize any linked list, whether created from tuples or a data class, is to use a box-and-pointer diagram in which each `Link` is a pair of boxes holding its `first` and `rest` and the empty list is denoted by a slash through the rest of the final `Link` in a linked list. Here is the diagram for `Link(3, Link(4, Link(5)))`, which would be printed as `(3 4 5)`.

![Box-and-pointer diagram of the linked list (3 4 5)](../assets/textbook/fe6d834da408_77605507bb76b3d77497f09be992e175.svg)

Here are two example functions that take linked lists: `len_link` returns the number of items contained in a linked list and `getitem_link` returns an item by its position.

```python
>>> def len_link(s: LinkedList):
        """Return the length of a linked list."""
        length = 0
        while isinstance(s, Link):
            length += 1
            s = s.rest
        return length
>>> len_link(s)
3

>>> def getitem_link(s: LinkedList, i: int):
        """Return the item at index i of a non-empty linked list."""
        while i > 0:
            assert isinstance(s, Link), 'Index out of range'
            s = s.rest
            i -= 1
        assert isinstance(s, Link), 'Index out of range'
        return s.first
>>> getitem_link(s, 1)
4
```

**Type variables.** Like a `list`, a `LinkedList` typically holds items that all share a type. The `LinkedList[T]` and `Link[T]` types have a type variable `T`, which represents a shared type for all of the items they contain. It can be replaced by any type. For example, a `LinkedList[int]` describes a `LinkedList` that contains `int` values as all of its items. Functions that take or return linked lists can optionally specify the type of items contained within those lists.

```python
>>> def sum_link(s: LinkedList[float]) -> float:
        """Return the sum of the items in a linked list of numbers."""
        total = 0
        while isinstance(s, Link):
            total += s.first
            s = s.rest
        return total
>>> sum_link(s)
12
```

These examples demonstrate a common pattern of computation with linked lists, where each step in an iteration operates on an increasingly shorter suffix of the original list.

**Recursive manipulation.** `len_link`, `getitem_link`, and `sum_link` are iterative. They peel away each `Link` until the end of the list (in `len_link` and `sum_link`) or the desired item (in `getitem_link`) is reached. We can also implement all three using recursion.

```python
>>> four = Link(1, Link(2, Link(3, Link(4))))
>>> print(four)
(1 2 3 4)
>>> def len_link_recursive(s: LinkedList) -> int:
        """Return the length of a linked list s."""
        if not isinstance(s, Link):
            return 0
        return 1 + len_link_recursive(s.rest)
>>> len_link_recursive(four)
4

>>> def getitem_link_recursive(s: LinkedList, i: int):
        """Return the item at index i of linked list s."""
        assert isinstance(s, Link), 'Index out of range'
        if i == 0:
            return s.first
        return getitem_link_recursive(s.rest, i - 1)
>>> getitem_link_recursive(four, 1)
2

>>> def sum_link_recursive(s: LinkedList[float]) -> float:
        """Return the sum of the items in a linked list of numbers."""
        if not isinstance(s, Link):
            return 0
        return s.first + sum_link_recursive(s.rest)
>>> sum_link_recursive(s)
12
```

Recursion is also useful for transforming and combining linked lists.

```python
>>> def extend_link(s: LinkedList, t: LinkedList) -> LinkedList:
        """Return a linked list with the items of s followed by those of t."""
        if not isinstance(s, Link):
            return t
        else:
            return Link(s.first, extend_link(s.rest, t))

>>> print(extend_link(four, four))
(1 2 3 4 1 2 3 4)

>>> def apply_to_all_link(f, s: LinkedList) -> LinkedList:
        """Return a linked list of f applied to each item of s."""
        if not isinstance(s, Link):
            return s
        else:
            return Link(f(s.first), apply_to_all_link(f, s.rest))

>>> print(apply_to_all_link(lambda x: x*x, four))
(1 4 9 16)

>>> def keep_if_link(f, s: LinkedList) -> LinkedList:
        """Return a linked list with the items of s for which f returns a true value."""
        if not isinstance(s, Link):
            return s
        else:
            kept = keep_if_link(f, s.rest)
            if f(s.first):
                return Link(s.first, kept)
            else:
                return kept

>>> print(keep_if_link(lambda x: x%2 == 0, four))
(2 4)

>>> def join_link(s: LinkedList, separator: str) -> str:
        """Return a string of all items in s separated by separator."""
        if not isinstance(s, Link):
            return ""
        elif not isinstance(s.rest, Link):
            return str(s.first)
        else:
            return str(s.first) + separator + join_link(s.rest, separator)

>>> print(join_link(four, ", "))
1, 2, 3, 4
```

**Recursive construction.** Linked lists are particularly useful when constructing sequences incrementally, a situation that arises often in recursive computations.

The `count_partitions` function from Chapter 1 counted the number of ways to partition an integer `n` using parts up to size `m` via a tree-recursive process. With sequences, we can also enumerate these partitions explicitly using a similar process.

We follow the same recursive analysis of the problem as we did while counting: partitioning `n` using integers up to `m` involves either

- partitioning `n-m` using integers up to `m`, or

- partitioning `n` using integers up to `m-1`.

For base cases, we find that 0 has one partition that is empty, while partitioning a negative integer or using parts smaller than 1 is impossible.

```python
>>> def partitions(n: int, m: int) -> list[LinkedList[int]]:
        """Return a list of partitions of n using parts of up to m.
        Each partition is represented as a linked list.
        """
        if n == 0:
            return [()] # A list containing the empty partition
        elif n < 0 or m == 0:
            return []
        else:
            with_m = [Link(m, s) for s in partitions(n-m, m)]
            without_m = partitions(n, m-1)
            return with_m + without_m
```

In the recursive case, we construct two sublists of partitions. The first uses `m`, and so we prepend `m` to each item returned by the recursive call `partitions(n-m, m)` to form `with_m`. This use of linked lists is more efficient than using native Python lists because prepending can be achieved just by constructing one new `Link`.

The result of `partitions` is a (regular Python) list of linked lists. Using `join_link`, we can display each partition in a human-readable manner.

```python
>>> def print_partitions(n: int, m: int) -> None:
        "Print the partitions of n using parts up to size m."
        for p in partitions(n, m):
            print(join_link(p, " + "))
>>> print_partitions(6, 4)
4 + 2
4 + 1 + 1
3 + 3
3 + 2 + 1
3 + 1 + 1 + 1
2 + 2 + 2
2 + 2 + 1 + 1
2 + 1 + 1 + 1 + 1
1 + 1 + 1 + 1 + 1 + 1
```

**Nested linked lists.** The `first` item in a linked list can be any object, including another linked list. Nested structures can be created by placing linked lists within linked lists, and box-and-pointer diagrams are useful for visualizing these structures. Here is the diagram for `Link(Link(3, Link(Link(4))), Link(Link(5, Link(6)), Link(7)))`, which would be printed as `((3 (4)) (5 6) 7)`.

![Box-and-pointer diagram of the linked list ((3 (4)) (5 6) 7)](../assets/textbook/f103442cce32_0cc3e4f23b2b081dbc719c69d3dd881d.svg)

<a id="trees"></a>
## Trees[¶](3ed_compound-data.md#trees)

Nesting lists within lists is a way to create hierarchical structures, but the *tree* is a fundamental data abstraction that imposes regularity on how hierarchical values are structured and manipulated.

A tree has a root label (which can be any value) and a sequence of branches. Each branch of a tree is a tree. A tree with no branches is called a leaf. Any tree contained within a tree is called a sub-tree of that tree (such as a branch of a branch). The root of each sub-tree of a tree is called a node in that tree.

Here is a simple data class for a `Tree`.

```python
>>> from __future__ import annotations  # for Python 3.12 and 3.13
>>> from dataclasses import field
>>> @dataclass
    class Tree[T]:
        "A Tree has a label (of type T) and a list of branches, which are trees."
        label: T
        branches: list[Tree[T]] = field(default_factory=list)  # branches defaults to []
```

For Python versions 3.12 and 3.13, executing `from __future__ import annotations` before this definition is necessary to allow a `Tree` to contain a `list[Tree[T]]` attribute using this type hint syntax. For Python 3.14 and later, this import is unnecessary.

The complicated expression `field(default_factory=list)` is required to provide a default empty list value for the `branches` attribute, rather than just `[]`, due to the concept of mutation that will be discussed in Section 2.4. This expression ensures that each leaf gets its own empty list of branches rather than sharing the same list with other `Tree` objects.

Trees can be constructed by nested expressions. The following `Tree` object `t` has root label 3 and two branches.

```python
>>> t = Tree(3, [Tree(1), Tree(2, [Tree(1), Tree(1)])])
>>> t.branches[0]
Tree(label=1, branches=[])
>>> len(t.branches)
2
>>> t.branches[1].label
2
>>> len(t.branches[1].branches)
2
```

Here we introduce a string representation that shows all of the labels within the tree indented to show how deep within the tree’s branches they appear. The newly added `__str__` method of the `Tree` class ensures that `format_tree` will be called whenever a `Tree` object is printed or passed to `str`.

```python
>>> def format_tree(t: Tree, indent='') -> str:
        "Format a tree with each branch indented below its label."
        assert isinstance(t, Tree), f'{t!r} is not a Tree'
        assert isinstance(t.branches, list), f'branches of {t!r} is not a list'
        string = indent + str(t.label)
        for b in t.branches:
            string += '\n' + format_tree(b, indent + '  ')
        return string
>>> @dataclass
    class Tree[T]:
        "A Tree has a label (of type T) and a list of branches, which are trees."
        label: T
        branches: list[Tree[T]] = field(default_factory=list)  # branches defaults to []

        def __str__(self):
            return format_tree(self)
```

The `is_leaf` function takes a `Tree` and returns whether it is a leaf. It makes programs that use trees easier to follow.

```python
def is_leaf(t: Tree) -> bool:
    "Return whether a Tree t is a leaf with no branches."
    return not t.branches
```

The complete [Tree class](https://composingprograms.com/3ed/examples/#tree-py) appears in the examples appendix.

The example below constructs a tree representing the evaluation of the expression `((2 * 3) + 4)`.

```python
>>> expr = Tree(10, [Tree(6, [Tree(2), Tree('*'), Tree(3)]), Tree('+'), Tree(4)])
>>> print(expr)
10
  6
    2
    *
    3
  +
  4
```

<a id="the-tree-abstraction"></a>
### The Tree Abstraction[¶](3ed_compound-data.md#the-tree-abstraction)

Trees are used to represent a variety of hierarchical structures, such as the organizational charts of institutions, the structure of web pages, and even Python code. There are two complementary and compatible ways to view a tree. The recursive description matches our `Tree` class and uses arboreal terminology: trees have branches and leaves.

A tree can also be described as a collection of *nodes*, which are the `Tree` objects. Each node has a label and relations to other nodes. Genealogical terminology applies to this description: the parent of a node is the `Tree` that contains it as a branch, and the children of a node are the `Tree` objects in its list of branches. The ancestors of a node include its parent and the parent of any ancestor. The descendants of a node include its children and any children of its descendants.

Both ways of describing a tree use the term *root* to describe the `Tree` object that contains the entire tree, and the *root label* is the label of that object.

A tree is typically visualized by placing each label in a node and drawing an arrow to each child node. The root node is at the top.

![Diagram of the tree Tree(label=10, branches=[Tree(label=6, branches=[Tree(label=2, branches=[]), Tree(label='*', branches=[]), Tree(label=3, branches=[])]), Tree(label='+', branches=[]), Tree(label=4, branches=[])])](../assets/textbook/58fa0138fe83_bb0b6c19cad459b01dd2e422f29ec3b5.svg)

<a id="tree-recursive-functions"></a>
### Tree-Recursive Functions[¶](3ed_compound-data.md#tree-recursive-functions)

Tree-recursive functions can be used to construct trees. For example, the nth Fibonacci tree has a root label of the nth Fibonacci number and, for `n > 1`, two branches that are also Fibonacci trees. A Fibonacci tree illustrates the tree-recursive computation of a Fibonacci number.

```python
>>> def fib_tree(n: int) -> Tree[int]:
        if n == 0 or n == 1:
            return Tree(n)
        else:
            left, right = fib_tree(n-2), fib_tree(n-1)
            fib_n = left.label + right.label
            return Tree(fib_n, [left, right])
>>> print(fib_tree(5))
5
  2
    1
    1
      0
      1
  3
    1
      0
      1
    2
      1
      1
        0
        1
```

This `fib_tree(5)` object can be described recursively: a Fibonacci tree has a Fibonacci number as its label and two Fibonacci trees as its branches. Its contents can also be described in terms of its node relations: the label of each node in a Fibonacci tree is the sum of the labels of its children.

Tree-recursive functions are also used to process trees. For example, the `sum_leaves` function sums the labels of the leaves of a tree.

```python
>>> def sum_leaves(t: Tree) -> int:
        if is_leaf(t):
            return t.label
        else:
            branch_sums = [sum_leaves(b) for b in t.branches]
            return sum(branch_sums)
>>> sum_leaves(Tree(5, [Tree(100), Tree(1000, [Tree(3), Tree(20)])]))
123
>>> sum_leaves(fib_tree(5))
5
>>> sum_leaves(fib_tree(6))
8
```

Footnotes[¶](3ed_compound-data.md#footnotes)

- The `f'{p!r} ...'` syntax directs the f-string to use the built-in representation for a `Position` rather than the one defined by `format_pos`. This directive ensures that generating the error message within `format_pos` won’t trigger another call to `format_pos` once we install `format_pos` as the function that generates the output of calling `str` or `print` on a `Position`.

[↩](3ed_compound-data.md#fnref-eVzljILgkC)

[Chapter 2: Data

2.2 Sequences](3ed_sequences.md)[Chapter 2: Data

2.4 Mutable Data](3ed_mutable-data.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/mutable-data

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.4 Mutable Data

```python
from pytutor import env_diagram
```

We have seen how abstraction is vital in helping us to cope with the complexity of large systems. Effective programming also requires organizational principles that can guide us in formulating the overall design of a program. In particular, we need strategies to help us structure large systems to be modular, meaning that they divide naturally into coherent parts that can be separately developed and maintained.

One powerful technique for creating modular programs is to incorporate data that may change state over time. In this way, a single data object can represent something that evolves independently of the rest of the program. The behavior of a changing object may be influenced by its history, just like an entity in the world. Adding state to data is a central ingredient of a paradigm called object-oriented programming.

<a id="mutable-containers"></a>
## Mutable Containers[¶](3ed_mutable-data.md#mutable-containers)

Instances of primitive built-in values such as numbers are *immutable*. The values themselves cannot change over the course of program execution. Lists and dictionaries, on the other hand, are *mutable*.

Mutable objects can be used to represent values that change over time. A person is the same person from one day to the next, despite having aged, received a haircut, or otherwise changed in some way. Similarly, an object may have changing properties due to *mutation* operations. For example, it is possible to change the contents of a list. Most changes are performed by invoking methods on list objects.

We can introduce many list modification operations through an example that illustrates the history of playing cards (drastically simplified). Comments in the examples describe the effect of each method invocation.

Playing cards were invented in China, perhaps around the 9th century. An early deck had three suits, which corresponded to denominations of money.

```python
>>> chinese = ['coin', 'string', 'myriad']  # A list literal
>>> suits = chinese                         # Two names refer to the same list
```

As cards migrated to Europe (perhaps through Egypt), only the suit of coins remained in Spanish decks (*oro*).

```python
>>> suits.pop()             # Remove and return the final item
'myriad'
>>> suits.remove('string')  # Remove the first item that equals the argument
```

Three more suits were added (they evolved in name and design over time),

```python
>>> suits.append('cup')              # Add an item to the end
>>> suits.extend(['sword', 'club'])  # Add all items of a sequence to the end
```

and Italians called swords *spades*.

```python
>>> suits[2] = 'spade'  # Replace an item
```

giving the suits of a traditional Italian deck of cards.

```python
>>> suits
['coin', 'cup', 'spade', 'club']
```

The French variant used today in the U.S. changes the first two suits:

```python
>>> suits[0:2] = ['heart', 'diamond']  # Replace a slice
>>> suits
['heart', 'diamond', 'spade', 'club']
```

Methods also exist for inserting, sorting, and reversing lists. All of these mutation operations change the value of the list; they do not create new list objects.

**Sharing and Identity.** Because we have been changing a single list rather than creating new lists, the object bound to the name `chinese` has also changed, because it is the same list object that was bound to `suits`!

```python
>>> chinese  # This name co-refers with "suits" to the same changing list
['heart', 'diamond', 'spade', 'club']
```

This behavior is new. Previously, if a name did not appear in a statement, then its value would not be affected by that statement. With mutable data, methods called on one name can affect another name at the same time.

The environment diagram for this example shows how the value bound to `chinese` is changed by statements involving only `suits`. Step through each line of the following example to observe these changes.

```python
env_diagram(r'''
chinese = ['coin', 'string', 'myriad']
suits = chinese
suits.pop()
suits.remove('string')
suits.append('cup')
suits.extend(['sword', 'club'])
suits[2] = 'spade'
suits[0:2] = ['heart', 'diamond']
''', step=3, cumulative=False)
```

Loading...

Lists can be copied using the `list` constructor function. Changes to one list do not affect another, unless they share structure.

```python
>>> nest = list(suits)  # Bind "nest" to a second list with the same items
>>> nest[0] = suits     # Create a nested list
```

According to this environment, changing the list referenced by `suits` will affect the nested list that is the first item of `nest`, but not the other items.

```python
>>> suits.insert(2, 'Joker')  # Insert an item at index 2, shifting the rest
>>> nest
[['heart', 'diamond', 'Joker', 'spade', 'club'], 'diamond', 'spade', 'club']
```

And likewise, undoing this change in the first item of `nest` will change `suits` as well.

```python
>>> nest[0].pop(2)
'Joker'
>>> suits
['heart', 'diamond', 'spade', 'club']
```

Stepping through this example line by line will show the representation of a nested list.

```python
env_diagram(r'''
suits = ['heart', 'diamond', 'spade', 'club']
nest = list(suits)
nest[0] = suits
suits.insert(2, 'Joker')
joke = nest[0].pop(2)
''', step=0, cumulative=False)
```

Loading...

Because two lists may have the same contents but in fact be different lists, we require a means to test whether two objects are the same. Python includes two comparison operators, called `is` and `is not`, that test whether two expressions in fact evaluate to the identical object. Two objects are identical if they are equal in their current value, and any change to one will always be reflected in the other. Identity is a stronger condition than equality.

```python
>>> suits is nest[0]
True
>>> suits is ['heart', 'diamond', 'spade', 'club']
False
>>> suits == ['heart', 'diamond', 'spade', 'club']
True
```

The final two comparisons illustrate the difference between `is` and `==`. The former checks for identity, while the latter checks for the equality of contents.

**List comprehensions.** A list comprehension always creates a new list. For example, the `unicodedata` module tracks the official names of every character in the Unicode alphabet. We can look up the characters corresponding to names, including those for card suits.

```python
>>> from unicodedata import lookup
>>> [lookup('WHITE ' + s.upper() + ' SUIT') for s in suits]
['♡', '♢', '♤', '♧']
```

This resulting list does not share any of its contents with `suits`, and evaluating the list comprehension does not modify the `suits` list.

You can read more about the Unicode standard for representing text in the [Unicode section](https://diveintopython3.net/strings.html#one-ring-to-rule-them-all) of Dive into Python 3.

**Tuples.** Tuples are immutable sequences. A new tuple can be created based on an existing one, but modifications cannot be made to an existing tuple’s length or the identity of the items it contains.

While it is not possible to change which items are in a tuple, it is possible to change the value of a mutable item contained within a tuple.

```python
env_diagram(r'''
nest = (10, 20, [30, 40])
nest[2].pop()
''', cumulative=False)
```

Loading...

Tuples are used implicitly in multiple assignment. An assignment of two values to two names creates a two-item tuple and then unpacks it.

**Dictionaries.** Dictionaries are mutable. Adding new key-value pairs and changing the existing value for a key can both be achieved with assignment statements.

```python
>>> numerals = {'I': 'one', 'V': 5, 'X': 10}
>>> numerals['I'] = 1
>>> numerals['L'] = 50
>>> numerals
{'I': 1, 'V': 5, 'X': 10, 'L': 50}
>>> numerals.pop('X')
10
>>> numerals
{'I': 1, 'V': 5, 'L': 50}
```

Notice that `'I'` kept its position in the output above even though its value changed, while the new key `'L'` was added to the end. Dictionaries preserve insertion order: when we print a dictionary, keys appear in the order in which they were first added, and assigning a new value to an existing key does not change its position.

<a id="local-state"></a>
## Local State[¶](3ed_mutable-data.md#local-state)

Lists and dictionaries have *local state*: they are changing values that have some particular contents at any point in the execution of a program. The word “state” implies an evolving process in which that state may change.

Functions can also have local state, which is stored in their parent frame. For instance, let us define a function that models the process of withdrawing money from a bank account. We will create a function called `withdraw`, which takes as its argument an amount to be withdrawn. If there is enough money in the account to accommodate the withdrawal, then `withdraw` will return the amount remaining after the withdrawal. Otherwise, `withdraw` will return the message `'Insufficient funds'`. For example, if we begin with $100 in the account, we would like to obtain the following sequence of return values by calling withdraw:

```python
>>> withdraw(25)
75
>>> withdraw(25)
50
>>> withdraw(60)
'Insufficient funds'
>>> withdraw(15)
35
```

Above, the expression `withdraw(25)`, evaluated twice, yields different values. Thus, this user-defined function is non-pure. Calling the function not only returns a value, but also has the side effect of changing the function in some way, so that the next call with the same argument will return a different result. This side effect is a result of `withdraw` changing the contents of a list that is bound to a name outside of the current frame.

For `withdraw` to make sense, it must be created with an initial account balance. The function `make_withdraw` is a higher-order function that takes a starting balance as an argument. The function `withdraw` is its return value.

```python
>>> withdraw = make_withdraw(100)
```

The implementation of `make_withdraw` below uses a one-element mutable list called `state` to store the state of `withdraw`. When we call `make_withdraw`, we place the `initial_balance` in the `state` list. We then define and return a local function, `withdraw`, which updates and returns the contents of `state` when called.

```python
>>> def make_withdraw(initial_balance):
        """Return a withdraw function whose state starts at initial_balance and decreases with each call."""
        state = [initial_balance]
        def withdraw(amount):
            if amount > state[0]:
                return 'Insufficient funds'
            state[0] = state[0] - amount
            return state[0]
        return withdraw
```

The following environment diagrams illustrate the effects of multiple calls to a function created by `make_withdraw`.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(20)
wd(5)
wd(3)
''', step=6, cumulative=True)
```

Loading...

The first def statement has the usual effect: it creates a new user-defined function and binds the name `make_withdraw` to that function in the global frame. The subsequent call to `make_withdraw` creates and returns a locally defined function `withdraw`, which is bound to the name `wd` in the global frame. In the `make_withdraw` frame, the name `state` is bound to a list containing the starting balance 20. Crucially, there will only be this single binding for the name `state` throughout the rest of this example.

Next, we evaluate an expression that calls this function, bound to the name `wd`, on an amount 5. The body of `withdraw` is executed in a new environment that extends the environment in which `withdraw` was defined.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(20)
wd(5)
wd(3)
''', step=9, cumulative=True)
```

Loading...

Instead of using `initial_balance`, the `withdraw` function uses and updates `state[0]`. An assignment statement with `state[0]` on the left-hand side of `=` does not bind the name `state`. Instead, it looks up `state` in the current environment, finds it in the `make_withdraw` frame, and changes the contents of that list. Updating an item of a list is allowed, even if the name for that list does not appear in the local frame but instead in some non-local or global frame of the current environment.

By virtue of changing the contents of `state`, we have changed the `withdraw` function as well. The next time it is called, `state[0]` will evaluate to 15 instead of 20. Hence, when we call `withdraw` a second time, we see that its return value is 12 and not 17. The change to `state` from the first call affects the result of the second call.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(20)
wd(5)
wd(3)
''', cumulative=True)
```

Loading...

The second call to `withdraw` does create a second local frame, as usual. However, both `withdraw` frames have the same parent. That is, they both extend the environment for `make_withdraw`, which contains the binding for `state`. Hence, they share the contents of this list. Calling `withdraw` has the side effect of altering the environment that will be extended by future calls to `withdraw`. Using a mutable value in the parent allows `withdraw` to change its future behavior.

**Python Particulars.** Python has an unusual restriction regarding the lookup of names: within the body of a function, all instances of a name must refer to the same frame. As a result, Python cannot look up the value of a name in a non-local frame, then bind that same name in the local frame, because the same name would be accessed in two different frames in the same function. This restriction allows Python to pre-compute which frame contains each name before executing the body of a function. When this restriction is violated, a confusing error message results. To demonstrate, the `make_withdraw` example is repeated below without a `state` list.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    balance = initial_balance
    def withdraw(amount):
        if amount > balance:
            return 'Insufficient funds'
        balance = balance - amount
        return balance
    return withdraw

wd = make_withdraw(20)
wd(5)
''', step=8, cumulative=True)
```

Loading...

This `UnboundLocalError` appears because `balance` is assigned locally in line 6, and so Python assumes that all references to `balance` must appear in the local frame as well. This error occurs *before* line 6 is ever executed, implying that Python has considered line 6 in some way before executing line 4. Storing the balance in a `state` list avoids this error, because `withdraw` never changes what object `state` refers to, instead it only changes the contents of that object.

<a id="the-benefits-of-mutation"></a>
## The Benefits of Mutation[¶](3ed_mutable-data.md#the-benefits-of-mutation)

Writing a function that updates its own state is a first step toward viewing a complex program as a collection of independent and autonomous *objects*, which interact with each other but each manage their own internal state.

List mutation has given us the ability to maintain some state that is local to a function, but evolves over successive calls to that function. The `state` associated with a particular withdraw function is shared among all calls to that function. However, this state associated with a particular `withdraw` function is inaccessible to the rest of the program. Only `wd` is associated with the frame for `make_withdraw` in which it was defined. If `make_withdraw` is called again, then it will create a separate frame with a separate binding for `state`.

We can extend our example to illustrate this point. A second call to `make_withdraw` returns a second `withdraw` function that has a different parent. We bind this second function to the name `wd2` in the global frame.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(20)
wd2 = make_withdraw(7)
wd2(6)
wd(8)
''', step=11, cumulative=True)
```

Loading...

Now, we see that there are in fact two bindings for the name `state` in two different frames, and each `withdraw` function has a different parent. The name `wd` is bound to a function whose `state` list contains 20, while `wd2` is bound to a different function whose `state` list contains 7.

Calling `wd2` changes the contents of the `state` list in its parent frame, but does not affect the function bound to the name `wd`. As a result, calling `wd` uses a `state` list that still contains 20.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(20)
wd2 = make_withdraw(7)
wd2(6)
wd(8)
''', step=16, cumulative=True)
```

Loading...

In this way, each instance of `withdraw` maintains its own state, but that state is inaccessible to any other function in the program. Viewing this situation at a higher level, we have created an abstraction of a bank account that manages its own internals but behaves in a way that models accounts in the world: it changes over time based on its own history of withdrawal requests.

<a id="the-cost-of-mutation"></a>
## The Cost of Mutation[¶](3ed_mutable-data.md#the-cost-of-mutation)

Our environment model of computation cleanly extends to explain the effects of mutation. However, mutation introduces some important nuances in the way we think about names and values.

Previously, our values did not change; only our names and bindings changed. When two names `a` and `b` were both bound to the value 4, it did not matter whether they were bound to the same 4 or different 4’s. As far as we could tell, there was only one 4 object that never changed.

However, functions with state do not behave this way. When two names `wd` and `wd2` are both bound to a `withdraw` function, it *does* matter whether they are bound to the same function or different instances of that function. Consider the following example, which contrasts the one we just analyzed. In this case, calling the function named by `wd2` did change the state of the function named by `wd`, because both names refer to the same function.

```python
env_diagram(r'''
def make_withdraw(initial_balance):
    state = [initial_balance]
    def withdraw(amount):
        if amount > state[0]:
            return 'Insufficient funds'
        state[0] = state[0] - amount
        return state[0]
    return withdraw

wd = make_withdraw(12)
wd2 = wd
wd2(1)
wd(1)
''', cumulative=True)
```

Loading...

It is not unusual for two names to co-refer to the same value in the world, and so it is in our programs. But, as values change over time, we must be very careful to understand the effect of a change on other names that might refer to those values.

**Sameness and change.** These subtleties arise because, by introducing non-pure functions that change values referenced from their parent frames, we have changed the nature of expressions. An expression that contains only pure function calls is *referentially transparent*; its value does not change if we substitute one of its subexpressions with the value of that subexpression.

Mutation operations violate the conditions of referential transparency because they do more than return a value; they change the environment. When we introduce mutation, we encounter a thorny epistemological issue: what it means for two values to be the same. In our environment model of computation, two separately defined functions are not the same, because changes to one may not be reflected in the other.

In general, so long as we never modify data objects, we can regard a compound data object to be precisely the totality of its pieces. For example, a geographic position is determined by giving its latitude and longitude. But this view is no longer valid in the presence of change, where a compound data object has an “identity” that is something different from the pieces of which it is composed. A bank account is still “the same” bank account even if we change the balance by making a withdrawal; conversely, we could have two bank accounts that happen to have the same balance, but are different objects.

Despite the complications it introduces, mutation is a powerful tool for creating modular programs. Different parts of a program, which correspond to different environment frames, can evolve separately throughout program execution.

[Chapter 2: Data

2.3 Compound Data](3ed_compound-data.md)[Chapter 2: Data

2.5 Object-Oriented Programming](3ed_object-oriented-programming.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/object-oriented-programming

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.5 Object-Oriented Programming

Object-oriented programming (OOP) is a method for organizing programs that brings together many of the ideas introduced in this chapter. Objects have types that determine their behavior (Section 2.1), objects can contain other objects (Section 2.2), class statements can introduce new types that bundle together data and behavior (Section 2.3), and objects have local mutable state (Section 2.4). Two final components of OOP remain: customizing object behavior and sharing behavior among related types. Together, these ideas allow programs to be organized around creating and manipulating objects and types. Python provides convenient syntax to promote the use of these techniques, and much of this syntax is shared among other object-oriented programming languages.

Object syntax offers more than just convenience. It enables a new metaphor for designing programs in which several independent components interact within the computer. Objects bundle together local state and behavior in a way that provides an abstraction over the details of how the hardware of a computer or the language interpreter stores and manipulates data. Objects communicate with each other, and useful results are computed as a consequence of their interaction. Objects can also share behavior among other objects of the same type and inherit behavior from related types.

<a id="objects-and-classes"></a>
## Objects and Classes[¶](3ed_object-oriented-programming.md#objects-and-classes)

A class serves as a template for all objects whose type is that class. Every object is an instance of some class. User-defined classes can customize many details of how their instances behave. The `@dataclass` decorator for a class provides a reasonable default behavior for how objects behave, but we will now switch to defining every aspect of a class ourselves. A class definition specifies the attributes and methods shared among objects of that class. We can start learning about the details of class definition by revisiting the example of a bank account.

When introducing local state, we saw that bank accounts are naturally modeled as mutable values that have a `balance`. A bank account object should have a `withdraw` method that updates the account balance and returns the requested amount, if it is available. To complete the abstraction: a bank account should be able to return its current `balance`, return the name of the account `holder`, and an amount for `deposit`.

An `Account` class allows us to create multiple instances of bank accounts. The act of creating a new object instance is known as *instantiating* the class. The syntax in Python for instantiating a class is identical to the syntax of calling a function. In this case, we call `Account` with the argument `'Kirk'`, the account holder’s name.

```python
>>> a = Account('Kirk')
```

An *attribute* of an object is a name-value pair associated with the object, which is accessible via dot notation. The attributes specific to a particular object, as opposed to all objects of a class, are called *instance attributes*. Each `Account` has its own balance and account holder name, which are examples of instance attributes. In the broader programming community, instance attributes may also be called *fields*, *member variables*, or *instance variables*.

```python
>>> a.holder
'Kirk'
>>> a.balance
0
```

Functions that operate on the object or perform object-specific computations are called methods. The return values and side effects of a method can depend upon and change other attributes of the object. For example, `deposit` is a method of our `Account` object `a`. It takes one argument, the amount to deposit, changes the `balance` attribute of the object, and returns the resulting balance.

```python
>>> a.deposit(15)
15
```

We say that methods are *invoked* on a particular object. As a result of invoking the `withdraw` method, either the withdrawal is approved and the amount is deducted, or the request is declined and the method returns an error message.

```python
>>> a.withdraw(10)  # The withdraw method returns the balance after withdrawal
5
>>> a.balance       # The balance attribute has changed
5
>>> a.withdraw(10)
'Insufficient funds'
```

As illustrated above, the behavior of a method can depend upon the changing attributes of the object. Two calls to `withdraw` with the same argument return different results.

<a id="defining-classes"></a>
## Defining Classes[¶](3ed_object-oriented-programming.md#defining-classes)

User-defined classes are created by `class` statements, which define the class name, then include a suite of statements to define the attributes and methods of the class:

```python
class <name>:
    <suite>
```

When a class statement is executed, a new class is created and bound to `<name>` in the first frame of the current environment. The suite is then executed. Any names bound within the `<suite>` of a `class` statement, through `def` or assignment statements, create or modify attributes of the class.

Classes are typically organized around manipulating instance attributes, which are the name-value pairs associated with each instance of that class. The class specifies the instance attributes of its objects by defining a method for initializing new objects. For example, part of initializing an object of the `Account` class is to assign it a starting balance of 0.

The `<suite>` of a `class` statement contains `def` statements that define new methods for objects of that class. The method that initializes objects has a special name in Python, `__init__` (two underscores on each side of the word “init”), and is called the *constructor* for the class.

```python
>>> class Account:
        def __init__(self, account_holder):
            self.balance = 0
            self.holder = account_holder
```

The `__init__` method for `Account` has two formal parameters. The first one, `self`, is bound to the newly created `Account` object. The second parameter, `account_holder`, is bound to the argument passed to the class when it is called to be instantiated.

The constructor binds the instance attribute name `balance` to 0. It also binds the attribute name `holder` to the argument named `account_holder`. The formal parameter `account_holder` is a local name in the `__init__` method. On the other hand, the name `holder` that is bound via the final assignment statement persists, because it is stored as an attribute of `self` using dot notation.

Having defined the `Account` class, we can instantiate it.

```python
>>> a = Account('Kirk')
```

This “call” to the `Account` class creates a new object that is an instance of `Account`, then calls the constructor function `__init__` with two arguments: the newly created object and the string `'Kirk'`. By convention, we use the parameter name `self` for the first argument of a constructor, because it is always bound to the object being instantiated. This convention is adopted in virtually all Python code.

Now, we can access the object’s `balance` and `holder` using dot notation.

```python
>>> a.balance
0
>>> a.holder
'Kirk'
```

Unlike a class decorated with `@dataclass`, a standard class statement contains no fixed list of instance attributes. Instead, it is up to `__init__` to add instance attributes to a newly constructed object, and different instances of the same class could have different instance attributes, although it is most common that `__init__` will add the same attributes to every instance of the class.

**Identity.** Each new account instance has its own balance attribute, the value of which is independent of other objects of the same class.

```python
>>> b = Account('Spock')
>>> b.balance = 200
>>> [acc.balance for acc in (a, b)]
[0, 200]
```

To enforce this separation, every object that is an instance of a user-defined class has a unique identity. Object identity is compared using the `is` and `is not` operators.

```python
>>> a is a
True
>>> a is not b
True
```

Binding an object to a new name using assignment does not create a new object. Instead, it gives an additional name to an existing object in the current environment.

```python
>>> c = a
>>> c is a
True
```

Creating another `Account` instance would require calling `Account`.

**Methods.** Object methods are also defined by a `def` statement in the suite of a `class` statement. Below, `deposit` and `withdraw` are both defined as methods on objects of the `Account` class.

```python
>>> class Account:
        def __init__(self, account_holder):
            self.balance = 0
            self.holder = account_holder
        def deposit(self, amount):
            self.balance = self.balance + amount
            return self.balance
        def withdraw(self, amount):
            if amount > self.balance:
                return 'Insufficient funds'
            self.balance = self.balance - amount
            return self.balance
```

While method definitions do not differ from standard function definitions in how they are declared, the fact that they appear within a `class` statement means that they become methods of the class. Methods can then be invoked on an instance of the class using dot notation.

Each method definition again includes a special first parameter `self`, which is bound to the object on which the method is invoked. For example, let us say that `deposit` is invoked on a particular `Account` object and passed a single `int` argument: the amount deposited. The object itself is bound to `self`, while the argument is bound to `amount`. All invoked methods have access to the object via the `self` parameter, and so they can all access and manipulate the object’s state.

To invoke these methods, we again use dot notation, as illustrated below.

```python
>>> spock_account = Account('Spock')
>>> spock_account.deposit(100)
100
>>> spock_account.withdraw(90)
10
>>> spock_account.withdraw(90)
'Insufficient funds'
>>> spock_account.holder
'Spock'
```

When a method is invoked via dot notation, the object itself (bound to `spock_account`, in this case) plays a dual role. First, it determines what the name `withdraw` means; `withdraw` is not a name in the environment, but instead a name that is local to the `Account` class. Second, it is bound to the first parameter `self` when the `withdraw` method is called.

<a id="message-passing-and-dot-expressions"></a>
## Message Passing and Dot Expressions[¶](3ed_object-oriented-programming.md#message-passing-and-dot-expressions)

Methods, which are defined in classes, and instance attributes, which are typically initialized in constructors, are the fundamental elements of object-oriented programming. A useful metaphor is that invoking a method is sending a message to the object, and the return value is its response. Classes define which messages its instances can receives (which methods are available). The central idea in this metaphor of message passing is that objects should have behavior by responding to messages that are relevant to the abstract type they represent.

**Dot expressions.** The code fragment `spock_account.deposit` is called a *dot expression*. A dot expression consists of an expression, a dot, and a name:

```python
<expression> . <name>
```

The `<expression>` can be any valid Python expression, but the `<name>` must be a simple name (not an expression that evaluates to a name). A dot expression evaluates to the value of the attribute with the given `<name>`, for the object that is the value of the `<expression>`.

The built-in function `getattr` also returns an attribute for an object by name. It is the function equivalent of dot notation. Using `getattr`, we can look up an attribute using a string.

```python
>>> getattr(spock_account, 'balance')
10
```

We can also test whether an object has a named attribute with `hasattr`.

```python
>>> hasattr(spock_account, 'deposit')
True
```

The attributes of an object include all of its instance attributes, along with all of the attributes (including methods) defined in its class. Methods are attributes of the class that require special handling.

**Methods and functions.** When a method is invoked on an object, that object is implicitly passed as the first argument to the method. That is, the object that is the value of the `<expression>` to the left of the dot is passed automatically as the first argument to the method named on the right side of the dot expression. As a result, the object is bound to the parameter `self`.

To achieve automatic `self` binding, Python distinguishes between *functions*, which we have been creating since the beginning of the text, and *bound methods*, which couple together a function and the object on which that method will be invoked. A bound method value is already associated with its first argument, the instance on which it was invoked, which will be named `self` when the method is called.

We can see the difference in the interactive interpreter by calling `type` on the returned values of dot expressions. As an attribute of a class, a method is just a function, but as an attribute of an instance, it is a bound method:

```python
>>> type(Account.deposit)
<class 'function'>
>>> type(spock_account.deposit)
<class 'method'>
```

These two results differ only in the fact that the first is a standard two-argument function with parameters `self` and `amount`. The second is a one-argument method, where the name `self` will be bound to the object named `spock_account` automatically when the method is called, while the parameter `amount` will be bound to the argument passed to the method. Both of these values, whether function values or bound method values, are associated with the same `deposit` function body.

We can call `deposit` in two ways: as a function and as a bound method. In the former case, we must supply an argument for the `self` parameter explicitly. In the latter case, the `self` parameter is bound automatically.

```python
>>> Account.deposit(spock_account, 1001)  # The deposit function takes 2 arguments
1011
>>> spock_account.deposit(1000)           # The deposit method takes 1 argument
2011
```

The function `getattr` behaves exactly like dot notation: if its first argument is an object but the name is a method defined in the class, then `getattr` returns a bound method value. On the other hand, if the first argument is a class, then `getattr` returns the attribute value directly, which is a plain function.

**Naming Conventions.** Class names are conventionally written using the CapWords convention (also called CamelCase because the capital letters in the middle of a name look like humps). Method names follow the standard convention of naming functions using lowercased words separated by underscores.

In some cases, there are instance attributes and methods that are related to the maintenance and consistency of an object that we don’t want users of the object to see or use. They are not part of the abstraction defined by a class, but instead part of the implementation. Python’s convention dictates that if an attribute name starts with an underscore, it should only be accessed within methods of the class itself, rather than by users of the class.

**Attribute access.** In some programming languages, accessing or changing attribute values directly (rather than invoking methods) is either discouraged or prohibited. Python also supports this programming style, described in the Python Tutorial section on [private variables](https://docs.python.org/3/tutorial/classes.html#tut-private), in which instance attributes are not accessed directly but instead via methods. But Python programs in the world often do access and update attributes directly.

<a id="class-attributes"></a>
## Class Attributes[¶](3ed_object-oriented-programming.md#class-attributes)

Some attribute values are shared across all instances of a class. Such attributes are associated with the class itself, rather than any individual instance of the class. For instance, let us say that a bank pays interest on the balance of accounts at a fixed interest rate. That interest rate may change, but it is a single value shared across all accounts.

Class attributes are created by assignment statements in the suite of a `class` statement, outside of any method definition. In the broader programming community, class attributes may also be called class variables or static fields. The following class statement creates a class attribute for `Account` with the name `interest`.

```python
>>> class Account:
        interest = 0.02            # A class attribute
        def __init__(self, account_holder):
            self.balance = 0
            self.holder = account_holder
        # Additional methods would be defined here
```

This attribute can still be accessed from any instance of the class.

```python
>>> spock_account = Account('Spock')
>>> kirk_account = Account('Kirk')
>>> spock_account.interest
0.02
>>> kirk_account.interest
0.02
```

However, a single assignment statement to a class attribute changes the value of the attribute for all instances of the class.

```python
>>> Account.interest = 0.04
>>> spock_account.interest
0.04
>>> kirk_account.interest
0.04
```

Methods are also class attributes. They are functions shared by all instances of a class. However, the term class attribute is most often used to describe attributes that are not function-valued, and function-valued class attributes are called methods.

**Attribute names.** We now need to specify how names are resolved to particular attributes, since we could easily have a class attribute and an instance attribute with the same name.

As we have seen, a dot expression consists of an expression, a dot, and a name:

```python
<expression> . <name>
```

To evaluate a dot expression:

- Evaluate the `<expression>` to the left of the dot, which yields the *object* of the dot expression.

- `<name>` is matched against the instance attributes of that object; if an attribute with that name exists, its value is returned.

- If `<name>` does not appear among instance attributes, then `<name>` is looked up in the class, which yields a class attribute value.

- That value is returned unless it is a function, in which case a bound method is returned instead.

In this evaluation procedure, instance attributes are found before class attributes, just as local names have priority over global in an environment. Methods defined within the class are combined with the object of the dot expression to form a bound method during the fourth step of this evaluation procedure.

**Attribute assignment.** All assignment statements that contain a dot expression on their left-hand side affect attributes for the object of that dot expression. If the object is an instance, then assignment sets an instance attribute. If the object is a class, then assignment sets a class attribute. As a consequence of this rule, assignment to an attribute of an object cannot affect the attributes of its class. The examples below illustrate this distinction.

If we assign to the named attribute `interest` of an account instance, we create a new instance attribute that has the same name as the existing class attribute.

```python
>>> kirk_account.interest = 0.08
```

and that attribute value will be returned from a dot expression.

```python
>>> kirk_account.interest
0.08
```

However, the class attribute `interest` still retains its original value, which is returned for all other accounts.

```python
>>> spock_account.interest
0.04
```

Changes to the class attribute `interest` will affect `spock_account`, but the instance attribute for `kirk_account` will be unaffected.

```python
>>> Account.interest = 0.05  # changing the class attribute
>>> spock_account.interest     # changes instances without like-named instance attributes
0.05
>>> kirk_account.interest     # but the existing instance attribute is unaffected
0.08
```

<a id="inheritance"></a>
## Inheritance[¶](3ed_object-oriented-programming.md#inheritance)

When working in the object-oriented programming paradigm, we often find that different types are related and should share behavior. In particular, similar classes may differ in their amount of specialization. Two classes may have similar attributes, but one represents a special case of the other.

For example, here is a checking account that is a bit different from a standard account. A checking account charges an extra $1 for each withdrawal and has a lower interest rate. Here, we demonstrate the desired behavior.

```python
>>> ch = CheckingAccount('Spock')
>>> ch.interest     # Lower interest rate for checking accounts
0.01
>>> ch.deposit(20)  # Deposits are the same
20
>>> ch.withdraw(5)  # withdrawals decrease balance by an extra charge
14
```

A `CheckingAccount` is a specialization of an `Account`. In OOP terminology, the generic account will serve as the base class of `CheckingAccount`, while `CheckingAccount` will be a subclass of `Account`. (The terms *parent class* and *superclass* are also used for the base class, while *child class* is also used for the subclass.)

A subclass *inherits* the class attributes of its base class, but may *override* certain attributes, including certain methods. With inheritance, we only specify what is different between the subclass and the base class. Anything that we leave unspecified in the subclass is automatically assumed to behave just as it would for the base class.

Inheritance also has a role in our object metaphor, in addition to being a useful organizational feature. Inheritance is meant to represent *is-a* relationships between classes, which contrast with *has-a* relationships. A checking account *is-a* specific type of account, so having a `CheckingAccount` inherit from `Account` is an appropriate use of inheritance. On the other hand, a bank *has-a* list of bank accounts that it manages, so neither should inherit from the other. Instead, a list of account objects would be naturally expressed as an instance attribute of a bank object.

<a id="using-inheritance"></a>
## Using Inheritance[¶](3ed_object-oriented-programming.md#using-inheritance)

First, we give a full implementation of the `Account` class, which includes docstrings for the class and its methods.

```python
>>> class Account:
        """A bank account that has a non-negative balance."""
        interest = 0.02
        def __init__(self, account_holder):
            self.balance = 0
            self.holder = account_holder
        def deposit(self, amount):
            """Increase the account balance by amount and return the new balance."""
            self.balance = self.balance + amount
            return self.balance
        def withdraw(self, amount):
            """Decrease the account balance by amount and return the new balance."""
            if amount > self.balance:
                return 'Insufficient funds'
            self.balance = self.balance - amount
            return self.balance
```

A full implementation of `CheckingAccount` appears below. We specify inheritance by placing an expression that evaluates to the base class in parentheses after the class name.

```python
>>> class CheckingAccount(Account):
        """A bank account that charges for withdrawals."""
        withdraw_charge = 1
        interest = 0.01
        def withdraw(self, amount):
            return super().withdraw(amount + self.withdraw_charge)
```

Here, we introduce a class attribute `withdraw_charge` that is specific to the `CheckingAccount` class. We assign a lower value to the `interest` attribute. We also define a new `withdraw` method to override the behavior defined in the `Account` class. With no further statements in the class suite, all other behavior is inherited from the base class `Account`.

```python
>>> checking = CheckingAccount('Sam')
>>> checking.deposit(10)
10
>>> checking.withdraw(5)
4
>>> checking.interest
0.01
```

The expression `checking.deposit` evaluates to a bound method for making deposits, which was defined in the `Account` class. When Python resolves a name in a dot expression that is not an attribute of the instance, it looks up the name in the class. In fact, the act of “looking up” a name in a class tries to find that name in every base class in the inheritance chain for the original object’s class. We can define this procedure recursively. To look up a name in a class.

- If it names an attribute in the class, return the attribute value.

- Otherwise, look up the name in the base class, if there is one.

In the case of `deposit`, Python would have looked for the name first on the instance, and then in the `CheckingAccount` class. Finally, it would look in the `Account` class, where `deposit` is defined. According to our evaluation rule for dot expressions, since `deposit` is a function looked up in the class for the `checking` instance, the dot expression evaluates to a bound method value. That method is invoked with the argument 10, which calls the deposit method with `self` bound to the `checking` object and `amount` bound to 10.

The class of an object stays constant throughout. Even though the `deposit` method was found in the `Account` class, `deposit` is called with `self` bound to an instance of `CheckingAccount`, not of `Account`.

**Calling ancestors.** Attributes that have been overridden are still accessible via `super()`, which returns a variant of `self` that finds class attributes in ancestor classes, skipping the class in which the method is defined. For instance, we implemented the `withdraw` method of `CheckingAccount` by calling `super().withdraw`, which evaluates to a bound method for the `Account.withdraw` function. Since `CheckingAccount` is a subclass of `Account`, calling `super().withdraw(x)` within a `CheckingAccount` method is equivalent to calling `Account.withdraw(self, x)`. The `super()` version is now the preferred syntax in Python, since it doesn’t repeat the base class name and often won’t require updating when class names or inheritance patterns change.

**Extensibility.** We used `self.withdraw_charge` rather than the equivalent `CheckingAccount.withdraw_charge`. The benefit of the former over the latter is that a class that inherits from `CheckingAccount` might override the withdrawal charge. If that is the case, we would like our implementation of `withdraw` to find that new value instead of the old one. In general, it is best to look up class attributes via `self` so that a subclass can later override the class attribute value without having to override the methods that use it as well.

**Interfaces.** It is extremely common in object-oriented programs that different types of objects will share the same attribute names. An *object interface* is a collection of attributes and conditions on those attributes. For example, all accounts must have `deposit` and `withdraw` methods that take numerical arguments, as well as a `balance` attribute. The classes `Account` and `CheckingAccount` both implement this interface. Inheritance specifically promotes name sharing in this way. In some programming languages such as Java, interface implementations must be explicitly declared. In others such as Python, Ruby, and Go, any object with the appropriate names implements an interface.

The parts of your program that use objects (rather than implementing them) are most robust to future changes if they do not make assumptions about object types, but instead only about their attribute names. That is, they use the object abstraction, rather than assuming anything about its implementation.

For example, let us say that we run a lottery, and we wish to deposit $5 into each of a list of accounts. The following implementation does not assume anything about the types of those accounts, and therefore works equally well with any type of object that has a `deposit` method:

```python
>>> def deposit_all(winners, amount=5):
        for account in winners:
            account.deposit(amount)
```

The function `deposit_all` above assumes only that each `account` satisfies the account object abstraction, and so it will work with any other account classes that also implement this interface. Assuming a particular class of account would violate the abstraction barrier of the account object abstraction. For example, the following implementation will not necessarily work with new kinds of accounts:

```python
>>> def deposit_all(winners, amount=5):
        for account in winners:
            Account.deposit(account, amount)
```

<a id="multiple-inheritance"></a>
## Multiple Inheritance[¶](3ed_object-oriented-programming.md#multiple-inheritance)

Python supports the concept of a subclass inheriting attributes from multiple base classes, a language feature called *multiple inheritance*.

Suppose that we have a `SavingsAccount` that inherits from `Account`, but charges customers a small fee every time they make a deposit.

```python
>>> class SavingsAccount(Account):
        deposit_charge = 2
        def deposit(self, amount):
            return super().deposit(amount - self.deposit_charge)
```

Then, a clever executive conceives of an `AsSeenOnTVAccount` account with the best features of both `CheckingAccount` and `SavingsAccount`: withdrawal fees, deposit fees, and a low interest rate. It’s both a checking and a savings account in one! “If we build it,” the executive reasons, “someone will sign up and pay all those fees. We’ll even give them a dollar.”

```python
>>> class AsSeenOnTVAccount(CheckingAccount, SavingsAccount):
        def __init__(self, account_holder):
            self.holder = account_holder
            self.balance = 1           # A free dollar!
```

In fact, this implementation is complete. Both withdrawal and deposits will generate fees, using the function definitions in `CheckingAccount` and `SavingsAccount` respectively.

```python
>>> such_a_deal = AsSeenOnTVAccount("John")
>>> such_a_deal.balance
1
>>> such_a_deal.deposit(20)            # $2 fee from SavingsAccount.deposit
19
>>> such_a_deal.withdraw(5)            # $1 fee from CheckingAccount.withdraw
13
```

Non-ambiguous references are resolved correctly as expected:

```python
>>> such_a_deal.deposit_charge
2
>>> such_a_deal.withdraw_charge
1
```

But what about when the reference is ambiguous, such as the reference to the `withdraw` method that is defined in both `Account` and `CheckingAccount`? The figure below depicts an *inheritance graph* for the `AsSeenOnTVAccount` class. Each arrow points from a subclass to a base class.

![](../assets/textbook/42b5a5a77d79_multiple_inheritance-a34894f241a5c9e66c7adb7c853966bf.png)

For a simple “diamond” shape like this, Python resolves names from left to right, then upwards. In this example, Python checks for an attribute name in the following classes, in order, until an attribute with that name is found:

```python
AsSeenOnTVAccount, CheckingAccount, SavingsAccount, Account, object
```

There is no correct solution to the inheritance ordering problem, as there are cases in which we might prefer to give precedence to certain inherited classes over others. However, any programming language that supports multiple inheritance must select some ordering in a consistent way, so that users of the language can predict the behavior of their programs.

**Further reading.** Python resolves this name using a recursive algorithm called the C3 Method Resolution Ordering. The method resolution order of any class can be queried using the `mro` method on all classes.

```python
>>> [c.__name__ for c in AsSeenOnTVAccount.mro()]
['AsSeenOnTVAccount', 'CheckingAccount', 'SavingsAccount', 'Account', 'object']
```

The precise algorithm for finding method resolution orderings is not a topic for this text, but is [described by Python’s primary author](https://python-history.blogspot.com/2010/06/method-resolution-order.html) with a reference to the original paper.

<a id="the-role-of-objects"></a>
## The Role of Objects[¶](3ed_object-oriented-programming.md#the-role-of-objects)

The Python object system is designed to make data abstraction and message passing both convenient and flexible. The specialized syntax of classes, methods, inheritance, and dot expressions all enable us to adopt the object metaphor in our programs, which improves our ability to organize large programs.

In particular, we would like our object system to promote a *separation of concerns* among the different aspects of the program. Each object in a program encapsulates and manages some part of the program’s state, and each class statement defines the functions that implement some part of the program’s overall logic.

Object-oriented programming is particularly well-suited to programs that model systems that have separate but interacting parts. For instance, different users interact in a social network, different characters interact in a game, and different shapes interact in a physical simulation. When representing such systems, the objects in a program often map naturally onto objects in the system being modeled, and classes represent their types and relationships.

On the other hand, classes may not provide the best mechanism for implementing certain abstractions. Functional abstractions provide a more natural metaphor for representing relationships between inputs and outputs. One should not feel compelled to fit every bit of logic in a program within a class, especially when defining independent functions for manipulating data is more natural. Functions can also enforce a separation of concerns.

Multi-paradigm languages such as Python allow programmers to match organizational paradigms to appropriate problems. Learning to identify when to introduce a new class, as opposed to a new function, in order to simplify or modularize a program, is an important design skill in software engineering that deserves careful attention.

[Chapter 2: Data

2.4 Mutable Data](3ed_mutable-data.md)[Chapter 2: Data

2.6 Implementing Classes and Objects](3ed_implementing-classes-and-objects.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/implementing-classes-and-objects

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.6 Implementing Classes and Objects

When working in the object-oriented programming paradigm, we use the object metaphor to guide the organization of our programs. Most logic about how to represent and manipulate data is expressed within class declarations. In this section, we see that classes and objects can themselves be represented using just functions and dictionaries. The purpose of implementing an object system in this way is to illustrate that using the object metaphor does not require a special programming language. Programs can be object-oriented, even in programming languages that do not have a built-in object system.

In order to implement objects, we will abandon dot notation (which does require built-in language support), but create dictionaries that behave in much the same way as built-in classes and instances. Mirroring Python’s built-in object system, we will send messages between instances, classes, and base classes. In our implementation, the messages are strings rather than attribute names, and the attributes themselves are stored in dictionaries.

Our implementation is not meant to follow every detail of the Python type system, but instead to capture the core functionality that supports object-oriented programming.

<a id="dispatch-dictionaries"></a>
## Dispatch Dictionaries[¶](3ed_implementing-classes-and-objects.md#dispatch-dictionaries)

Our implementation will be designed around *dispatch dictionaries*, which are dictionaries with string keys and function values that are used to respond to messages. An example of a dispatch dictionary appears below. This one responds to messages `"add"` and `"subtract"` that manipulate a count stored as the item in a one-item list.

```python
>>> def counter():
        state = [0]
        def add(k):
            state[0] += k
            return state[0]
        def subtract(k):
            state[0] -= k
            return state[0]
        return {"add": add, "subtract": subtract}
>>> first = counter()
>>> first["add"](3)
3
>>> first["add"](3)
6
>>> first["subtract"](2)
4
>>> second = counter()
>>> second["add"](5)
5
>>> second["add"](5)
10
>>> first["subtract"](2)
2
>>> second["subtract"](3)
7
```

<a id="instances"></a>
## Instances[¶](3ed_implementing-classes-and-objects.md#instances)

We begin with instances. An instance has named attributes, such as the balance of an account, which can be set and retrieved. We implement an instance using a dispatch dictionary that responds to messages that “get” and “set” attribute values. Attributes themselves are stored in a local dictionary called `attributes`.

To begin our implementation, we assume that we have a class implementation that can look up any names that are not part of the instance. We pass in a class to `make_instance` as the parameter `cls`.

```python
>>> def make_instance(cls):
        """Return a new object instance, which is a dispatch dictionary."""
        def get_value(name):
            if name in attributes:
                return attributes[name]
            else:
                value = cls['get'](name)
                return bind_method(value, instance)
        def set_value(name, value):
            attributes[name] = value
        attributes = {}
        instance = {'get': get_value, 'set': set_value}
        return instance
```

The `instance` is a dispatch dictionary that responds to the messages `get` and `set`. The `set` message corresponds to attribute assignment in Python’s object system: all assigned attributes are stored directly within the object’s local attribute dictionary. In `get`, if `name` does not appear in the local `attributes` dictionary, then it is looked up in the class. If the `value` returned by `cls` is a function, it must be bound to the instance.

**Bound method values.** The `get_value` function in `make_instance` finds a named attribute in its class with `get`, then calls `bind_method`. Binding a method only applies to function values, and it creates a bound method value from a function value by inserting the instance as the first argument:

```python
>>> def bind_method(value, instance):
        """Return a bound method if value is callable, or value otherwise."""
        if callable(value):
            def method(*args):
                return value(instance, *args)
            return method
        else:
            return value
```

The `def method(*args)` syntax allows `method` to take any number of arguments and binds the name `args` to a tuple containing all of the arguments passed in. Similarly, the `value(instance, *args)` syntax calls `value` on multiple arguments, including `instance` as the first argument and each item within `args` as an additional argument. The built-in `callable` function returns whether its argument can be called.

When a method is called, the first parameter `self` will be bound to the value of `instance` by this definition.

<a id="classes"></a>
## Classes[¶](3ed_implementing-classes-and-objects.md#classes)

A class is also an object, both in Python’s object system and the system we are implementing here. For simplicity, we say that classes do not themselves have a class. (In Python, classes do have classes; almost all classes share the same class, called `type`.) A class can respond to `get` and `set` messages, as well as the `new` message:

```python
>>> def make_class(attributes, base_class=None):
        """Return a new class, which is a dispatch dictionary."""
        def get_value(name):
            if name in attributes:
                return attributes[name]
            elif base_class is not None:
                return base_class['get'](name)
        def set_value(name, value):
            attributes[name] = value
        def new(*args):
            return init_instance(cls, *args)
        cls = {'get': get_value, 'set': set_value, 'new': new}
        return cls
```

Unlike an instance, the `get` function for classes does not query its class when an attribute is not found, but instead queries its `base_class`. No method binding is required for classes.

**Initialization.** The `new` function in `make_class` calls `init_instance`, which first makes a new instance, then invokes a method called `__init__`.

```python
>>> def init_instance(cls, *args):
        """Return a new object with type cls, initialized with args."""
        instance = make_instance(cls)
        init = cls['get']('__init__')
        if init:
            init(instance, *args)
        return instance
```

This final function completes our object system. We now have instances, which `set` locally but fall back to their classes on `get`. After an instance looks up a name in its class, it binds itself to function values to create methods. Finally, classes can create `new` instances, and they apply their `__init__` constructor function immediately after instance creation.

In this object system, the only function that should be called by the user is `make_class`. All other functionality is enabled through message passing. Similarly, Python’s object system is invoked via the `class` statement, and all of its other functionality is enabled through dot expressions and calls to classes.

<a id="using-implemented-objects"></a>
## Using Implemented Objects[¶](3ed_implementing-classes-and-objects.md#using-implemented-objects)

We now return to use the bank account example from the previous section. Using our implemented object system, we will create an `Account` class, a `CheckingAccount` subclass, and an instance of each.

The `Account` class is created through a `make_account_class` function, which has structure similar to a `class` statement in Python, but concludes with a call to `make_class`.

```python
>>> def make_account_class():
        """Return the Account class, which has deposit and withdraw methods."""
        interest = 0.02
        def __init__(self, account_holder):
            self['set']('holder', account_holder)
            self['set']('balance', 0)
        def deposit(self, amount):
            """Increase the account balance by amount and return the new balance."""
            new_balance = self['get']('balance') + amount
            self['set']('balance', new_balance)
            return self['get']('balance')
        def withdraw(self, amount):
            """Decrease the account balance by amount and return the new balance."""
            balance = self['get']('balance')
            if amount > balance:
                return 'Insufficient funds'
            self['set']('balance', balance - amount)
            return self['get']('balance')
        return make_class(locals())
```

The final call to `locals` returns a dictionary with string keys that contains the name-value bindings in the current local frame.

The `Account` class is finally instantiated via assignment.

```python
>>> Account = make_account_class()
```

Then, an account instance is created via the `new` message, which requires a name to go with the newly created account.

```python
>>> kirk_account = Account['new']('Kirk')
```

Then, `get` messages passed to `kirk_account` retrieve properties and methods. Methods can be called to update the balance of the account.

```python
>>> kirk_account['get']('holder')
'Kirk'
>>> kirk_account['get']('interest')
0.02
>>> kirk_account['get']('deposit')(20)
20
>>> kirk_account['get']('withdraw')(5)
15
```

As with the Python object system, setting an attribute of an instance does not change the corresponding attribute of its class.

```python
>>> kirk_account['set']('interest', 0.04)
>>> Account['get']('interest')
0.02
```

**Inheritance.** We can create a subclass `CheckingAccount` by overloading a subset of the class attributes. In this case, we change the `withdraw` method to impose a fee, and we reduce the interest rate.

```python
>>> def make_checking_account_class():
        """Return the CheckingAccount class, which imposes a $1 withdrawal fee."""
        interest = 0.01
        withdraw_fee = 1
        def withdraw(self, amount):
            fee = self['get']('withdraw_fee')
            return Account['get']('withdraw')(self, amount + fee)
        return make_class(locals(), Account)
```

In this implementation, we call the `withdraw` function of the base class `Account` from the `withdraw` function of the subclass, as we would in Python’s built-in object system. We can create the subclass itself and an instance, as before.

```python
>>> CheckingAccount = make_checking_account_class()
>>> spock_acct = CheckingAccount['new']('Spock')
```

Deposits behave identically, as does the constructor function. withdrawals impose the $1 fee from the specialized `withdraw` method, and `interest` has the new lower value from `CheckingAccount`.

```python
>>> spock_acct['get']('interest')
0.01
>>> spock_acct['get']('deposit')(20)
20
>>> spock_acct['get']('withdraw')(5)
14
```

Our object system built upon dictionaries is quite similar in implementation to the built-in object system in Python. In Python, an instance of any user-defined class has a special attribute `__dict__` that stores the local instance attributes for that object in a dictionary, much like our `attributes` dictionary. Python differs because it distinguishes certain special methods that interact with built-in functions to ensure that those functions behave correctly for arguments of many different types. Functions that operate on different types are the subject of the next section.

[Chapter 2: Data

2.5 Object-Oriented Programming](3ed_object-oriented-programming.md)[Chapter 2: Data

2.7 Object Abstraction](3ed_object-abstraction.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/object-abstraction

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 2.7 Object Abstraction

The object system allows programmers to build and use abstract data representations. A final step in designing the behavior of user-defined classes is to specify how their instances can use built-in Python syntax, such as printing, displaying, adding, calling, and indexing into objects.

A central concept in object abstraction is a *generic function*, which is a function that can accept values of multiple different types. Python’s most common way of implementing generic functions is through shared interfaces.

<a id="string-conversion"></a>
## String Conversion[¶](3ed_object-abstraction.md#string-conversion)

To represent data effectively, an object value should behave like the kind of data it is meant to represent, including producing a string representation of itself. String representations of data values are especially important in an interactive language such as Python that automatically displays the string representation of the values of expressions in an interactive session.

String values provide a fundamental medium for communicating information among humans. Sequences of characters can be rendered on a screen, printed to paper, read aloud, converted to braille, or broadcast as Morse code. Strings are also fundamental to programming because they can represent Python expressions.

Python stipulates that all objects should produce two different string representations: one that is human-interpretable text and one that is a Python-interpretable expression. The constructor function for strings, `str`, returns a human-readable string. Where possible, the `repr` function returns a Python expression that evaluates to an equal object. The docstring for *repr* explains this property:

```python
repr(object) -> string

Return the canonical string representation of the object.
For most object types, eval(repr(object)) == object.
```

The result of calling `repr` on the value of an expression is what Python prints in an interactive session.

```python
>>> 12e12
12000000000000.0
>>> print(repr(12e12))
12000000000000.0
```

In cases where no representation exists that evaluates to the original value, Python typically produces a description surrounded by angled brackets.

```python
>>> repr(min)
'<built-in function min>'
```

The `str` constructor often coincides with `repr`, but provides a more interpretable text representation in some cases. For instance, we see a difference between `str` and `repr` with dates.

```python
>>> from datetime import date
>>> tues = date(2011, 9, 12)
>>> repr(tues)
'datetime.date(2011, 9, 12)'
>>> str(tues)
'2011-09-12'
```

Defining the `repr` function presents a new challenge: we would like it to apply correctly to all data types, even those that did not exist when `repr` was implemented. We would like it to be a generic or *polymorphic function*, one that can be applied to many (*poly*) different forms (*morph*) of data.

The object system provides an elegant solution in this case: the `repr` function always invokes a method called `__repr__` on its argument.

```python
>>> tues.__repr__()
'datetime.date(2011, 9, 12)'
```

By implementing this same method in user-defined classes, we can extend the applicability of `repr` to any class we create in the future. This example highlights another benefit of dot expressions in general, that they provide a mechanism for extending the domain of existing functions to new object types.

The `str` constructor is implemented in a similar manner: it invokes a method called `__str__` on its argument.

```python
>>> tues.__str__()
'2011-09-12'
```

These polymorphic functions are examples of a more general principle: certain functions should apply to multiple data types. Moreover, one way to create such a function is to use a shared method name with a different definition in each class.

<a id="special-methods"></a>
## Special Methods[¶](3ed_object-abstraction.md#special-methods)

In Python, certain *special names* are invoked by the Python interpreter in special circumstances. For instance, the `__init__` method of a class is automatically invoked whenever an object is constructed. The `__str__` method is invoked automatically when printing, and `__repr__` is invoked in an interactive session to display values.

There are special names for many other behaviors in Python. Some of those used most commonly are described below.

**True and false values.** We saw previously that numbers in Python have a truth value; more specifically, 0 is a false value and all other numbers are true values. In fact, all objects in Python have a truth value. By default, objects of user-defined classes are considered to be true, but the special `__bool__` method can be used to override this behavior. If an object defines the `__bool__` method, then Python calls that method to determine its truth value.

As an example, suppose we want a bank account with 0 balance to be false. We can add a `__bool__` method to the `Account` class to create this behavior.

```python
>>> Account.__bool__ = lambda self: self.balance != 0
```

We can call the `bool` constructor to see the truth value of an object, and we can use any object in a boolean context.

```python
>>> bool(Account('Spock'))
False
>>> if not Account('Spock'):
        print('Spock is broke')
Spock is broke
```

**Sequence operations.** We have seen that we can call the `len` function to determine the length of a sequence.

```python
>>> len('Go Bears!')
9
```

The `len` function invokes the `__len__` method of its argument to determine its length. All built-in sequence types implement this method.

```python
>>> 'Go Bears!'.__len__()
9
```

Python uses a sequence’s length to determine its truth value, if it does not provide a `__bool__` method. Empty sequences are false, while non-empty sequences are true.

```python
>>> bool('')
False
>>> bool([])
False
>>> bool('Go Bears!')
True
```

The `__getitem__` method is invoked by the item selection operator, but it can also be invoked directly.

```python
>>> 'Go Bears!'[3]
'B'
>>> 'Go Bears!'.__getitem__(3)
'B'
```

**Callable objects.** In Python, functions are first-class objects, so they can be passed around as data and have attributes like any other object. Python also allows us to define objects that can be “called” like functions by including a `__call__` method. With this method, we can define a class that behaves like a higher-order function.

As an example, consider the following higher-order function, which returns a function that adds a constant value to its argument.

```python
>>> def make_adder(n):
        def adder(k):
            return n + k
        return adder

>>> add_three = make_adder(3)
>>> add_three(4)
7
```

We can create an `Adder` class that defines a `__call__` method to provide the same functionality.

```python
>>> class Adder:
        def __init__(self, n):
            self.n = n
        def __call__(self, k):
            return self.n + k

>>> add_three_obj = Adder(3)
>>> add_three_obj(4)
7
```

Here, the `Adder` class behaves like the `make_adder` higher-order function, and the `add_three_obj` object behaves like the `add_three` function. We have further blurred the line between data and functions.

**Arithmetic.** Special methods can also define the behavior of built-in operators such as `+` and `*` when applied to user-defined objects. In order to provide this generality, Python follows specific protocols to apply each operator. For example, to evaluate expressions that contain the `+` operator, Python checks for special methods on both the left and right operands of the expression. First, Python checks for an `__add__` method on the value of the left operand, then checks for an `__radd__` method on the value of the right operand. If either is found, that method is invoked with the value of the other operand as its argument. An example follows below. For readers interested in further details, the Python documentation describes the exhaustive set of [method names for operators](https://docs.python.org/py3k/reference/datamodel.html#special-method-names). Dive into Python 3 has a chapter on [special method names](https://diveintopython3.net/special-method-names.html) that describes how many of these special method names are used.

<a id="example-ratios"></a>
## Example: Ratios[¶](3ed_object-abstraction.md#example-ratios)

A ratio of integers, also called a rational number, is an important kind of number. A rational number such as `1/3` or `17/29` is typically written as:

```python
<numerator>/<denominator>
```

where both the `<numerator>` and `<denominator>` are placeholders for integer values. Both parts are needed to exactly characterize the value of the ratio. Actually dividing integers produces a `float` approximation, losing the exact precision of integers.

```python
>>> 1/3
0.3333333333333333
>>> 1/3 == 0.33333333333333330123456789  # Dividing integers yields an approximation
True
```

However, we can create an exact representation for ratios using a class. The class defined below stores the ratio in lowest terms, dividing both the passed in numerator and denominator by their greatest common divisor. The special methods provide appropriate behavior when displaying, adding, and multiplying ratios.

```python
>>> from __future__ import annotations
>>> import math
>>> class Ratio:
        "A ratio of integers: numer / denom"
        def __init__(self, n: int, d: int):
            g = math.gcd(n, d)
            self.numer = n // g
            self.denom = d // g
        def __str__(self):
            return f'{self.numer}/{self.denom}'
        def __repr__(self):
            return f'Ratio({self.numer}, {self.denom})'
        def __add__(self, other: Ratio):
            return Ratio(self.numer * other.denom + other.numer * self.denom, self.denom * other.denom)
        def __mul__(self, other: Ratio):
            return Ratio(self.numer * other.numer, self.denom * other.denom)
```

```python
>>> half = Ratio(2, 4)
>>> half
Ratio(1, 2)
>>> print(half)
1/2
>>> fifth = Ratio(1, 5)
>>> print(half * fifth)
1/10
>>> print(fifth + fifth)
2/5
```

As the example above shows, our rational number implementation reduces ratios to lowest terms each time one is constructed, so `fifth + fifth` is two fifths, rather than ten twenty-fifths.

[Chapter 2: Data

2.6 Implementing Classes and Objects](3ed_implementing-classes-and-objects.md)[Chapter 2: Data

Appendix: Examples](3ed_examples.md)
