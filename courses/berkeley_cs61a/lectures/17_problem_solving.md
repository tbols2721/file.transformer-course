# Lecture 17: Problem Solving

> [from docs] Source: https://cs61a.org/fa26/lectures/17-problem-solving/; retrieved 2026-10-06.

## Published lecture page




# Lecture 17 - Problem Solving




Presented
    
    
    on October 5th, 2026




## Materials




- [Slides (PDF)](../assets/lectures/17-Problem_Solving.pdf)


- [Code](../code/upstream/17.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/17-Problem_Solving.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Problem Solving
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Tree Processing
```

### Slide 4

```text
Using the Tree Abstraction

For a tree t, you can only:                                           An example tree t:

•Get the label for the root of the tree: t.label
                                                                                  2
•Get the list of branches for the tree: t.branches
                                                                        1                  1
                                                                  [           ,                        ]
•Get the branch at index i, which is a Tree: t.branches[i]
                                                                                      0        1
•Determine whether the tree is a leaf: is_leaf(t)

•Treat t as a value: return t, f(t), [t], s = t, etc.



Create a tree by calling Tree on a label and a list of branches

t = Tree(2, [Tree(1), Tree(1, [Tree(0), Tree(1)])])

isinstance(t, Tree) evaluates to True


                                                                                                   4
```

### Slide 5

```text
Solving Tree Problems

Implement bigs, which takes a Tree instance t containing integer labels. It returns the
number of nodes in t whose labels are larger than all labels of their ancestor nodes.
(Assume the root label is always larger than all its ancestors, since it has no ancestors.)
def bigs(t: Tree[int]):
    """Return the number of nodes in t that are larger than all their ancestors.       1 ☑

   >>> a = Tree(1, [Tree(4, [Tree(4), Tree(5)]), Tree(3, [Tree(0, [Tree(2)])])])         3 ☑
   >>> bigs(a)
   4                                                                            4 ☑
                                                                                         0

                                                                                 4   5 ☑ 2

  if is_leaf(t):                                             Somehow track a
      return ___                                            list of ancestors
  else:
                                               if node.label > max(ancestors):
      return ___([___ for b in t.branches])
                                                            Somehow track the
            Somehow increment                               largest ancestor
             the total count
                                               if node.label > max_ancestor:
                                                                                               5
```

### Slide 6

```text
Solving Tree Problems

Implement bigs, which takes a Tree instance t containing integer labels. It returns the
number of nodes in t whose labels are larger than all labels of their ancestor nodes.
(Assume the root label is always larger than all its ancestors, since it has no ancestors.)
def bigs(t: Tree[int]):
    """Return the number of nodes in t that are larger than all their ancestors.

   >>> a = Tree(1, [Tree(4, [Tree(4), Tree(5)]), Tree(3, [Tree(0, [Tree(2)])])])
   >>> bigs(a)
   4
   """                                                                                1 ☑
   def f(a, x):
                                                                                       3 ☑
       if _____________________________________________________:
                                                                                4 ☑
           return 1 + _________________________________________                        0

       else:                                                                4      5 ☑ 2

           return _____________________________________________

   return _____________________________________________________
                                                                                              6
```

### Slide 7

```text
Solving Tree Problems

Implement bigs, which takes a Tree instance t containing integer labels. It returns the
number of nodes in t whose labels are larger than all labels of their ancestor nodes.
(Assume the root label is always larger than all its ancestors, since it has no ancestors.)
def bigs(t: Tree[int]):
    """Return the number of nodes in t that are larger than all their ancestors.

   >>> a = Tree(1, [Tree(4, [Tree(4), Tree(5)]), Tree(3, [Tree(0, [Tree(2)])])])
   >>> bigs(a) Somehow track the
   4                                                                             f( ,0)
                 largest ancestor
   """                                                                               1 ☑
   def f(a, x):                                                                           f( ,1)
  A node        max_ancestor               node.label > max_ancestor
                             a.label > x                                   f( ,1)       3 ☑
         if _____________________________________________________:
                                                                                          f( ,3)
                                                                               4 ☑
                          sum([f(b, a.label) for b in a.branches])
             return 1 + _________________________________________                       0
                                                                                            f( ,3)
       else:           Somehow increment the total count                       4    5 ☑ 2
                       sum([ f(b, x) for b in a.branches] )                f( ,4) f( ,4)
           return _____________________________________________
           f(t, t.label - 1 )  Root label is always larger than its ancestors
   return _____________________________________________________
                 Some initial value for the largest ancestor so far...                          7
```

### Slide 8

```text
How to Design Programs
```

### Slide 9

```text
Problem Solving Process from How to Design Programs

 From Problem Analysis to Data Definitions
 Identify the information that must be represented and how it is represented in the chosen
 programming language. Formulate data definitions and illustrate them with examples.

 Signature, Purpose Statement, Header
 State what kind of data the desired function consumes and produces. Formulate a concise
 answer to the question what the function computes. Define a stub that lives up to the
 signature.

 Functional Examples
 Work through examples that illustrate the function’s purpose.

 Function Template
 Translate the data definitions into an outline of the function.

 Function Definition
 Fill in the gaps in the function template. Exploit the purpose statement and the examples.

 Testing
 Articulate the examples as tests and ensure that the function passes all. Doing so
 discovers mistakes. Tests also supplement examples in that they help others read and
 understand the definition when the need arises—and it will arise for any serious program.

   https://htdp.org/2026-5-28//Book/part_preface.html#%28part._sec~3asystematic-design%29     9
```

### Slide 10

```text
Applying the Design Process
```

### Slide 11

```text
61A Fall 2015 Final Question 3 [Extended Remix]

Definition. A path through a Tree is a list of adjacent node labels that starts with the
root label and ends with a leaf label.


def count_big(t, n): Signature: (Tree, minimum path sum) -> number of paths    def one(b):
    """Return the number of paths in t that have a sum larger or equal to n.       if b:
                                                                                       return 1
   >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])                         else:
   >>> count_big(t, 3)                                                                 return 0
   3
   >>> count_big(t, 6)
                                                                                        1
   2
   >>> count_big(t, 9)                                                              2           3
   1
   """
   if is_leaf(t):                                                                           4       5
       return one(________________________________________________________)
   else:
       return _____________________________________________________________



                                                                                                    11
```

### Slide 12

```text
61A Fall 2015 Final Question 3 [Extended Remix]

Definition. A path through a Tree is a list of adjacent node labels that starts with the
root label and ends with a leaf label.


def count_big(t, n): Signature: (Tree, minimum path sum) -> number of paths    def one(b):
    """Return the number of paths in t that have a sum larger or equal to n.       if b:
                                                                                       return 1
   >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])                         else:
   >>> count_big(t, 3)                                                                 return 0
   3
   >>> count_big(t, 6)
                                                                                        1
   2
   >>> count_big(t, 9)                                                              2           3
   1
   """
   if is_leaf(t):                                                                           4       5
                                        t.label >= n
       return one(________________________________________________________)
   else:
                   sum([count_big(b, n-t.label) for b in t.branches])
       return _____________________________________________________________



                                                                                                    12
```

### Slide 13

```text
61A Fall 2015 Final Question 3 [Extended Remix]
def print_big(t, n):
    """Print the paths in t that have a sum larger or equal to n.

   >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])
   >>> print_big(t, 3)
   [1, 2]
   [1, 3, 4]
   [1, 3, 5]
   >>> print_big(t, 6)                                                              1
   [1, 3, 4]
   [1, 3, 5]                                                                      2     3
   >>> print_big(t, 9)
   [1, 3, 5]                                                                          4   5
   """
                            Signature: (Tree, list[int]) -> None
   def helper(t, p):
       ___________________ "For a node & partial path, extend the path & maybe print it"
       if is_leaf(t):
           if ______________:
               print(p)
       else:
           ____________________:
               __________________________________________________
   helper(t, ____)
                                                                                         13
```

### Slide 14

```text
61A Fall 2015 Final Question 3 [Extended Remix]
def print_big(t, n):
    """Print the paths in t that have a sum larger or equal to n.

   >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])
   >>> print_big(t, 3)
   [1, 2]
   [1, 3, 4]
   [1, 3, 5]
   >>> print_big(t, 6)                                                                1
   [1, 3, 4]
   [1, 3, 5]                                                                        2     3
   >>> print_big(t, 9)
   [1, 3, 5]                                                                            4   5
   """
                             Signature: (Tree, list[int]) -> None
   def helper(t, p):
        p = p + [t.label]
       ___________________   "For a node & partial path, extend the path & maybe print it"
       if is_leaf(t):
                 sum(p) >= n
           if ______________:
                print(p)
       else:
            for b in t.branches
           ____________________:
                                    helper(b, p)
                __________________________________________________
               []
   helper(t, ____)
                                                                                           14
```

### Slide 15

```text
t:
Only Paths (Fall 2023 61A Midterm 2)

Implement only_paths, which takes a Tree of integers t and an int n.
It returns a Tree with only the nodes of t that are on a path from the            e         e
root to a leaf with labels that sum to n, or None if no path sums to n.     Non       Non


def only_paths(t: Tree[int], n: int) -> Tree[int] | None:

   if ____________________________:
       return t                                                        only_paths(t, 7):

   new_branches = [___________________________ for b in t.branches]
   if __________________:
       return Tree(t.label, [b for b in new_branches if __________])



        u:                               only_paths(u, 2):   None




                                                                                                15
```

### Slide 16

```text
t:
Only Paths (Fall 2023 61A Midterm 2)

Implement only_paths, which takes a Tree of integers t and an int n.
It returns a Tree with only the nodes of t that are on a path from the            e         e
root to a leaf with labels that sum to n, or None if no path sums to n.     Non       Non


def only_paths(t: Tree[int], n: int) -> Tree[int] | None:

       is_leaf(t) and t.label == n
   if ____________________________:
       return t                                                        only_paths(t, 7):
                    only_paths(b, n - t.label) for b in t.branches]
   new_branches = [___________________________
       any(new_branches)
   if __________________:
                                                         b != None
       return Tree(t.label, [b for b in new_branches if __________])



        u:                               only_paths(u, 2):   None




                                                                                                16
```


## Source examples

[Python file](../code/upstream/17.py)

```python
# Problem Solving

from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Tree[T]:
    """A Tree has a label (of type T) and a list of branches, which are trees.

    >>> t = Tree(2, [Tree(1), Tree(1, [Tree(0), Tree(1)])])
    >>> isinstance(t, Tree)
    True
    >>> t.label
    2
    >>> t.branches[1].label
    1
    >>> print(t)
    2
      1
      1
        0
        1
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
    return not t.branches

# Solving Tree Problems

def bigs(t: Tree[int]):
    """Return the number of nodes in t that are larger than all their ancestors.

    >>> a = Tree(1, [Tree(4, [Tree(4), Tree(5)]), Tree(3, [Tree(0, [Tree(2)])])])
    >>> bigs(a)
    4
    """
    def f(a, x):
        if a.label > x:
            return 1 + sum([f(b, a.label) for b in a.branches])
        else:
            return sum([f(b, x) for b in a.branches])
    return f(t, t.label - 1)

# Applying the Design Process

def one(b):
    if b:
        return 1
    else:
        return 0

def count_big(t, n):
    """Return the number of paths in t that have a sum larger or equal to n.

    >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])
    >>> count_big(t, 3)
    3
    >>> count_big(t, 6)
    2
    >>> count_big(t, 9)
    1
    """
    if is_leaf(t):
        return one(t.label >= n)
    else:
        return sum([count_big(b, n - t.label) for b in t.branches])

def print_big(t, n):
    """Print the paths in t that have a sum larger or equal to n.

    >>> t = Tree(1, [Tree(2), Tree(3, [Tree(4), Tree(5)])])
    >>> print_big(t, 3)
    [1, 2]
    [1, 3, 4]
    [1, 3, 5]
    >>> print_big(t, 6)
    [1, 3, 4]
    [1, 3, 5]
    >>> print_big(t, 9)
    [1, 3, 5]
    """
    def helper(t, p):
        p = p + [t.label]
        if is_leaf(t):
            if sum(p) >= n:
                print(p)
        else:
            for b in t.branches:
                helper(b, p)
    helper(t, [])

def only_paths(t: Tree[int], n: int) -> Tree[int] | None:
    """Return a Tree with only the nodes of t that are on a path from the root
    to a leaf with labels that sum to n, or None if no path sums to n.

    >>> t = Tree(3, [Tree(4), Tree(1, [Tree(3, [Tree(2)]), Tree(2, [Tree(1)]), Tree(5), Tree(3)])])
    >>> print(only_paths(t, 7))
    3
      4
      1
        2
          1
        3
    >>> u = Tree(3, [Tree(4), Tree(5, [Tree(6)]), Tree(7), Tree(8, [Tree(9), Tree(10)])])
    >>> print(only_paths(u, 2))
    None
    """
    if is_leaf(t) and t.label == n:
        return t
    new_branches = [only_paths(b, n - t.label) for b in t.branches]
    if any(new_branches):
        return Tree(t.label, [b for b in new_branches if b != None])

```
