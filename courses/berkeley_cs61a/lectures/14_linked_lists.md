# Lecture 14: Linked Lists

> [from docs] Source: https://cs61a.org/fa26/lectures/14-linked-lists/; retrieved 2026-10-06.

## Published lecture page




# Lecture 14 - Linked Lists




Presented
    
    
    on September 28th, 2026



[YouTube Recording](https://www.youtube.com/watch?v=LbqHl278hcQ&list=PLO9sS0wuGDK0)



## Materials




- [Slides (PDF)](../assets/lectures/14-Linked_Lists.pdf)


- [Code](../code/upstream/14.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/14-Linked_Lists.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Linked Lists
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Tree Recursion with Lists
```

### Slide 4

```text
=
def longest(s: list[int], n: int) -> list[int] | None:   A list of integers or None
    """Return the longest sublist of s that sums to n, or None if none exists.

    >>> longest([4, 1, 3, -1, 2, -1], 5) Concepts that are useful for this problem:
    [4, 1, -1, 2, -1]                    • A list can be viewed as a first item s[0] & the rest s[1:]
    >>> longest([3, 1, 4], 6)
                                         • Tree recursion is good for searching & counting variants
    None
    """                                  • To find a sublist, try including/excluding the first item
    if len(s) == 0:                      • Use isinstance(s, list) to test whether s is a list
        if n == 0:
                                         • The max function can pick the longer of two lists
            return []
        else:
            return None
    minus_first = longest(s[1:], _________)    [1, -1, 2, -1] is the longest way in s[1:] to make 1
    without_first = longest(s[1:], n)          [1, 3, -1, 2] is the longest way in s[1:] to make 5
    if ______________________________:
        with_first = _________ minus_first    [4, 1, 3, -1, 2] is a way to make 5
        if isinstance(without_first, list):
            return ________________________________________
        else:
            return with_first
    else:
        return without_first
                                                                                                  4
```

### Slide 5

```text
Viewing a Sequence as the First Item and the Rest
def longest(s: list[int], n: int) -> list[int] | None:   A list of integers or None
    """Return the longest sublist of s that sums to n, or None if none exists.

   >>> longest([4, 1, 3, -1, 2, -1], 5) Concepts that are useful for this problem:
   [4, 1, -1, 2, -1]                    • A list can be viewed as a first item s[0] & the rest s[1:]
   >>> longest([3, 1, 4], 6)
                                        • Tree recursion is good for searching & counting variants
   None
   """                                  • To find a sublist, try including/excluding the first item
   if len(s) == 0:                      • Use isinstance(s, list) to test whether s is a list
       if n == 0:
                                        • The max function can pick the longer of two lists
           return []
       else:
           return None
                                 n - s[0]
   minus_first = longest(s[1:], _________)    [1, -1, 2, -1] is the longest way in s[1:] to make 1
   without_first = longest(s[1:], n)          [1, 3, -1, 2] is the longest way in s[1:] to make 5
       isinstance(minus_first, list)
   if ______________________________:
                     [s[0]] + minus_first
       with_first = _________                 [4, 1, 3, -1, 2] is a way to make 5
       if isinstance(without_first, list):
                   max(with_first, without_first, key=len)
           return ________________________________________
       else:
           return with_first
   else:
       return without_first
                                                                                                 5
```

### Slide 6

```text
Linked Lists
```

### Slide 7

```text
Linked List Structure

A linked list is either empty or a first value and the rest of the linked list

   A linked list                                                          We will use an empty tuple
     is a pair                            3   4    5                       as an empty linked list


  Link instance          Link instance             Link instance

    first:    3            first:    4                 first:         5

     rest:                  rest:                      rest:
                                                                                    ()
  The first item is            Link(3, Link(4, Link(5, ())))
  an attribute value                                                            The rest of the items
                                              OR                                   are stored in a
                                                                                     linked list
                               Link(3, Link(4, Link(5           )))


   How to draw it:                                      How to print it: (3 4 5)

                                                                                                        7
```

### Slide 8

```text
Linked List Data Class

The Link data class describes a non-empty LinkedList: one link in the chain


                                                The type of an empty tuple
   type LinkedList[T] = Link[T] | tuple[()]

   @dataclass
                      A Link object is never empty: it has first and rest
   class Link[T]:
       first: T
       rest: LinkedList[T] = () # rest defaults to ()

                      The type variable T describes
                          the type of the items
                      contained in the linked list



        This is a Link[int]    Link(3, Link(4, Link(5    )))
        or a LinkedList[int]
          (or a Link or a
            LinkedList)                   (Demo)

                                                                              8
```

### Slide 9

```text
Linked List Processing
```

### Slide 10

```text
How to Work with Linked Lists

For a LinkedList s, check if it's a Link before accessing its first and/or rest attributes
   if isinstance(s, Link):                   if not isinstance(s, Link):
       ...                                       ...
                   In here you can access    else:
                     s.first and s.rest          ...
                                                           Also in here

Each time you call Link on 2 arguments, the second operand must evaluate to a linked list!
• Link(4, ()) or Link(4, Link(...))
• Link(4, s) as long as s is a name for a linked list
• Link(4, f(...)) as long as f returns a linked list

Construct the rest of the linked list, then add to the front:   3      4       5 /
   >>> s = ()
                                                          Link(3, Link(4, Link(5)))
   >>> s = Link(5, s)
   >>> s = Link(4, s)
   >>> s = Link(3, s)
   >>> print(s)
   (3 4 5)
                                                                                             10
```

### Slide 11

```text
Iteration and Recursion for Linked List Processing
Two approaches to range_link(3, 6) == Link(3, Link(4, Link(5)))

 def range_link(start, end):      def range_link_recursive(start, end):
     s = ()                           if start >= end:
     k = end - 1                          return ()
     while start <= k:                else:
         s = Link(k, s)                   return Link(start, range_link_recursive(start+1, end))
         k = k - 1
     return s

Can recursion start from     k = end - 1   and work backward using   k = k - 1 ?

    def range_link(start: int, end: int) -> LinkedList[int]:
        def f(s, k):
            if __________:
                return s
            else:
                return ___________________
        return _____________
                                                                                              11
```

### Slide 12

```text
Iteration and Recursion for Linked List Processing
Two approaches to range_link(3, 6) == Link(3, Link(4, Link(5)))

 def range_link(start, end):      def range_link_recursive(start, end):
     s = ()                           if start >= end:
     k = end - 1                          return ()
     while start <= k:                else:
         s = Link(k, s)                   return Link(start, range_link_recursive(start+1, end))
         k = k - 1
     return s

Can recursion start from     k = end - 1   and work backward using   k = k - 1 ?

    def range_link(start: int, end: int) -> LinkedList[int]:
        def f(s, k):
               k < start
            if __________:
                return s
            else:
                        f(Link(k, s), k-1)
                return ___________________
                f((), end-1)
        return _____________
                                                                                              12
```

### Slide 13

```text
Example: Partitions
```

### Slide 14

```text
Partitions as Linked Lists
partitions(n,m): list ways to make n by summing positive pieces up to m in increasing order
Summing to n using pieces up to size m involves either:
• (using an m, then) summing to n-m using pieces up to size m, or    Useful concepts
• (not using m, then) summing to n using pieces up to size m-1
                                                                     •   partitions returns a list
                                                                     •   List comprehensions
def partitions(n: int, m: int) -> list[LinkedList[int]]:
                                                                         create lists from lists
    """Return a list of partitions of n using parts of up to m.
    Each partition is represented by a linked list.
                                                                     •   Each partition is a
    """                                                                  LinkedList of integers
    if n == 0:                                                       •   Add to a partition p with
        return [()]   # A list containing just the empty partition       Link(___, p), putting an
                                                                         integer in the blank
    elif n < 0 or m == 0:
        return []     # An empty list with no partitions at all
    else:
        with_m = _________________________________________
        without_m = partitions(n, m-1)
        return with_m + without_m   # Adding lists creates a longer list of all items in both
                                                                                                   14
```

### Slide 15

```text
Partitions as Linked Lists
partitions(n,m): list ways to make n by summing positive pieces up to m in increasing order
Summing to n using pieces up to size m involves either:
• (using an m, then) summing to n-m using pieces up to size m, or      Useful concepts
• (not using m, then) summing to n using pieces up to size m-1
                                                                       •   partitions returns a list
                                                                       •   List comprehensions
def partitions(n: int, m: int) -> list[LinkedList[int]]:
                                                                           create lists from lists
    """Return a list of partitions of n using parts of up to m.
    Each partition is represented by a linked list.
                                                                       •   Each partition is a
    """                                                                    LinkedList of integers
    if n == 0:                                                         •   Add to a partition p with
        return [()]     # A list containing just the empty partition       Link(___, p), putting an
                                                                           integer in the blank
    elif n < 0 or m == 0:
        return []       # An empty list with no partitions at all
    else:   sums to n                 sums to n-m (not n)
                 [Link(m, p) for p in partitions(n-m, m)]
        with_m = _________________________________________
        without_m = partitions(n, m-1)
        return with_m + without_m    # Adding lists creates a longer list of all items in both
                                                                                                     15
```


## Source examples

[Python file](../code/upstream/14.py)

```python
from __future__ import annotations
from dataclasses import dataclass

type LinkedList[T] = Link[T] | tuple[()]

@dataclass
class Link[T]:
    "A Link has a first value of type T and the rest of the linked list."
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


def longest(s: list[int], n: int) -> list[int] | None:
    """Return the longest sublist of s that sums to n, or None if none exists.

    >>> count_sums([4, 1, 3, 2], 6)
    [1, 3, 2]
    >>> count_sums([5, 1, 2, 2], 5)
    [1, 2, 2]
    >>> count_sums([3, 1, 4], 6)
    None
    """
    if len(s) == 0:
        if n == 0:
            return []
        else:
            return None
    minus_first = longest(s[1:], n - s[0])
    without_first = longest(s[1:], n)
    if isinstance(minus_first, list):
        with_first = [s[0]] + minus_first
        if isinstance(without_first, list):
            return max(with_first, without_first, key=len)
        else:
            return with_first
    else:
        return without_first



def examples():
    """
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
    >>> print(Link(s))
    ((3 4 5))
    >>> print(Link(3, Link(Link(4, Link(5)), Link(6))))
    (3 (4 5) 6)
    """

def len_link(s: LinkedList):
    """Return the length of a linked list.

    >>> len_link(Link(3, Link(4, Link(5))))
    3
    """
    length = 0
    while isinstance(s, Link):
        length += 1
        s = s.rest
    return length

def getitem_link(s: LinkedList, i: int):
    """Return the item at index i of a non-empty linked list.

    >>> getitem_link(Link(3, Link(4, Link(5))), 1)
    4
    """
    while i > 0:
        assert isinstance(s, Link), 'Index out of range'
        s = s.rest
        i -= 1
    assert isinstance(s, Link), 'Index out of range'
    return s.first

def sum_link(s: LinkedList[float]) -> float:
    """Return the sum of the items in a linked list of numbers.

    >>> sum_link(Link(3, Link(4, Link(5))))
    12
    """
    total = 0
    while isinstance(s, Link):
        total += s.first
        s = s.rest
    return total

four = Link(1, Link(2, Link(3, Link(4))))

def len_link_recursive(s: LinkedList) -> int:
    """Return the length of a linked list s.

    >>> len_link_recursive(four)
    4
    """
    if not isinstance(s, Link):
        return 0
    return 1 + len_link_recursive(s.rest)

def getitem_link_recursive(s: LinkedList, i: int):
    """Return the item at index i of linked list s.

    >>> getitem_link_recursive(four, 2)
    3
    """
    assert isinstance(s, Link), 'Index out of range'
    if i == 0:
        return s.first
    return getitem_link_recursive(s.rest, i - 1)

def sum_link_recursive(s: LinkedList[float]) -> float:
    """Return the sum of the items in a linked list of numbers.

    >>> sum_link_recursive(four)
    10
    """
    if not isinstance(s, Link):
        return 0
    return s.first + sum_link_recursive(s.rest)

def range_link(start: int, end: int) -> LinkedList[int]:
    """Return a linked list containing the items of range(start, end).

    >>> print(range_link(3, 7))
    (3 4 5 6)
    """
    s = ()
    k = end - 1
    while start <= k:
        s = Link(k, s)
        k = k - 1
    return s

def range_link_tail(start: int, end: int) -> LinkedList[int]:
    def f(k, s):
        if k < start:
            return s
        else:
            return f(k-1, Link(k, s))
    return f(end-1, ())


def extend_link(s: LinkedList, t: LinkedList) -> LinkedList:
    """Return a linked list with the items of s followed by those of t.

    >>> print(extend_link(four, Link(5, Link(6))))
    (1 2 3 4 5 6)
    """
    if not isinstance(s, Link):
        return t
    else:
        return Link(s.first, extend_link(s.rest, t))

def range_link_recursive(start: int, end: int) -> LinkedList[int]:
    """Return a linked list containing the items of range(start, end).

    >>> print(range_link_recursive(3, 7))
    (3 4 5 6)
    """
    if start >= end:
        return ()
    else:
        return Link(start, range_link_recursive(start + 1, end))

def map_link(f, s: LinkedList) -> LinkedList:
    """Return a linked list of f applied to each item of s.

    >>> print(map_link(lambda x: x * x, four))
    (1 4 9 16)
    """
    if not isinstance(s, Link):
        return s
    else:
        return Link(f(s.first), map_link(f, s.rest))

def filter_link(f, s: LinkedList) -> LinkedList:
    """Return a linked list with the items of s for which f returns a true value.

    >>> print(filter_link(lambda x: x % 2 == 0, range_link(1, 10)))
    (2 4 6 8)
    """
    if not isinstance(s, Link):
        return s
    else:
        kept = filter_link(f, s.rest)
        if f(s.first):
            return Link(s.first, kept)
        else:
            return kept

def join_link(s: LinkedList, separator: str) -> str:
    """Return a string of all items in s separated by separator.

    >>> join_link(four, " + ")
    '1 + 2 + 3 + 4'
    """
    if not isinstance(s, Link):
        return ""
    elif not isinstance(s.rest, Link):
        return str(s.first)
    else:
        return str(s.first) + separator + join_link(s.rest, separator)

def partitions(n: int, m: int) -> list[LinkedList[int]]:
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

def print_partitions(n: int, m: int) -> None:
    """Print the partitions of n using parts up to size m.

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
    """
    for p in partitions(n, m):
        print(join_link(p, " + "))

```
