# Lecture 15: Trees

> [from docs] Source: https://cs61a.org/fa26/lectures/15-trees/; retrieved 2026-10-06.

## Published lecture page




# Lecture 15 - Trees




Presented
    
    
    on September 30th, 2026



[YouTube Recording](https://www.youtube.com/watch?v=pTPDmMH9dbs&list=PLCWEE1T0BmmA)



## Materials




- [Slides (PDF)](../assets/lectures/15-Trees.pdf)


- [Code](../code/upstream/15.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/15-Trees.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Trees
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Trees
```

### Slide 4

```text
Tree Abstraction
               Root of the whole tree or Root Node
                                                                    Nodes
                               Root label        3
                                                                         Labels
           Root of a branch

                   Branch               1                   2
               (also a tree)
                                   0        1         1         1

                                  Leaf
                                                            0        1
                                 (also a tree)       Path

Recursive description (wooden trees):                     Relative description (family trees):
A tree has a root label and a list of branches            Each location in a tree is called a node
Each branch is a tree                                     Each node has a label that can be any value
A tree with zero branches is called a leaf                One node can be the parent/child of another
A tree starts at the root                                 The top node is the root node

 People often refer to labels by their locations: "each parent is the sum of its children"
                                                                                                     4
```

### Slide 5

```text
Using the Tree Abstraction

For a tree t, you can only:                                         An example tree t:

•Get the label for the root of the tree: t.label
                                                                                2
•Get the list of branches for the tree: t.branches
                                                                      1                  1
                                                              [             ,                        ]
•Get the branch at index i, which is a tree: t.branches[i]
                                                                                    0        1
•Determine whether the tree is a leaf: is_leaf(t)

•Treat t as a value: return t, f(t), [t], s = t, etc.




                                           (Demo)
                          https://composingprograms.com/3ed/draw/
                                                                                                 5
```

### Slide 6

```text
Tree Data Class

 @dataclass                                             def is_leaf(t: Tree) -> bool:
                  The type variable T describes the
 class Tree[T]:                                            return not t.branches
                   type of the labels in the tree
     label: T
     branches: list[Tree[T]] = field(default_factory=list) # branches defaults to []

  • A tree has a root label   This is a   t = Tree(2, [Tree(4), Tree(6, [Tree(8), Tree(10)])])
    and a list of branches    Tree[int]
                              or a Tree                       >>> print(t)
  • Each branch is a tree                                     2
                                                                4
 >>> print(Tree(1, [t, t]))                                     6
 1                                                                8
   2                                                              10
     4
     6
       8
       10
   2
     4
     6
       8
       10
                                                                                           6
```

### Slide 7

```text
Trees vs Linked Lists

 @dataclass                                             def is_leaf(t: Tree) -> bool:
 class Tree[T]:                                            return not t.branches
     label: T
     branches: list[Tree[T]] = field(default_factory=list) # branches defaults to []

  • A tree has a root label        • A linked list is either empty
    and a list of branches           or a first value and the rest
  • Each branch is a tree          • The rest is a linked list




 type LinkedList[T] = Link[T] | tuple[()]                  What's similar?
                                                           • A Tree in which each node has
 @dataclass
 class Link[T]:                                              at most one child is just like
     first: T                                                a linked list
     rest: LinkedList[T] = ()   # rest defaults to ()      What's different?
                                                           • Trees can have many branches

                                                           • Trees can't be empty
                                                             (course-specific decision)

                                                                                              7
```

### Slide 8

```text
Tree Processing
```

### Slide 9

```text
Writing Recursive Functions

Make sure you can answer the following before you start writing code:

• What   small initial choice can I make?
  • For    trees, often: which branch to explore?

• What   recursive call for each option?

• How    can you combine the results of those recursive calls?
  • What    type of values do they return?
  • What    do the possible return values mean?
  • How    can you use those return values to complete your implementation? E.g.,
        • Look    to see if any option evaluated to true
        • Add    up the results from each option




                                                                                    9
```

### Slide 10

```text
Tree Processing Uses Recursion

Small, initial choice:   which branch’s leaves to count?

Recursive call for each option: for each branch b, count_leaves(b)
                                                                     Number of leaves
Combine results: add up all of the counts                              on branch b

    What type of values do they return?
    What do the possible return values mean?
    How can you use those return values to complete your implementation?

def count_leaves(t):
   """Count the leaves of a tree."""
   if is_leaf(t):
                       Processing a
       return 1        leaf is often
                       the base case
   else:
        branch_counts = [count_leaves(b) for b in t.branches]
       return sum(branch_counts)

                                                                                        10
```

### Slide 11

```text
Example: Largest Label

Small, initial choice:    which branch to look for the largest label on?

Recursive call for each option: for each branch b, largest_label(b)

Combine results:

   What type of values do they return?
   What do the possible return values mean?
   How can you use those return values to complete your implementation?


        def largest_label(t):

            """Return the largest label in tree t."""

            if is_leaf(t):

                   return __________

            else:
                           max
                   return ____([_________________ for b in t.branches] + ___________)
                                                                                        11
```

### Slide 12

```text
Example: Largest Label

Small, initial choice:    which branch to look for the largest label on?

Recursive call for each option: for each branch b, largest_label(b)        A label that’s
                                                                           the largest one
Combine results:    Return the largest of                                   from branch b
                   these and the root label
   What type of values do they return?
   What do the possible return values mean?
   How can you use those return values to complete your implementation?


        def largest_label(t):

            """Return the largest label in tree t."""

            if is_leaf(t):                 What would
                                        happen if we got
                           t.label
                   return __________      rid of this?

            else:
                           max   largest_label(b) for b in t.branches] + ___________)
                   return ____([_________________                         [t.label]
                                                                                             12
```

### Slide 13

```text
Example: Largest Path Sum

Small, initial choice:   which branch contains the rest of the largest path sum?

Recursive call for each option: for each branch b, largest_path_sum(b)

Combine results:

   What type of values do they return?
   What do the possible return values mean?
   How can you use those return values to complete your implementation?


  def largest_path_sum(t):

      """Return the largest sum of the labels along a path from the root to a leaf."""

      if is_leaf(t):

          return __________

      else:

          return _________________________________________________________
                                                                                         13
```

### Slide 14

```text
Example: Largest Path Sum

Small, initial choice:   which branch contains the rest of the largest path sum?

Recursive call for each option: for each branch b, largest_path_sum(b)

Combine results:

   What type of values do they return?
   What do the possible return values mean?
   How can you use those return values to complete your implementation?


  def largest_path_sum(t):

      """Return the largest sum of the labels along a path from the root to a leaf."""

      if is_leaf(t):
                  t.label
          return __________

      else:
                  t.label + max([largest_path_sum(b) for b in t.branches])
          return _________________________________________________________
                                                                                         14
```

### Slide 15

```text
Example: Above Root

Small, initial choice:    Which branch to look at for labels to print?

Recursive call for each option: For each branch b, process(b)

Combine results:   Don’t need to combine the recursive return call!
                   Do need to print this label, if it’s larger than the root

          def above_root(t):

              """Print all the labels of t that are larger than the root label."""

              def process(u):

                   if ____________________:

                         print(_________)

                   for b in ___________:

                         process(b)

              process(t)
                                                                                     15
```

### Slide 16

```text
Example: Above Root

Small, initial choice:    Which branch to look at for labels to print?

Recursive call for each option: For each branch b, process(b)

Combine results:   Don’t need to combine the recursive return call!
                   Do need to print this label, if it’s larger than the root

          def above_root(t):

              """Print all the labels of t that are larger than the root label."""

              def process(u):
                       u.label > t.label
                   if ____________________:
                                u.label
                         print(_________)
                             u.branches
                   for b in ___________:

                         process(b)

              process(t)
                                                                                     16
```

### Slide 17

```text
Min Practice
```

### Slide 18

```text
Example: Minimum x

Given these two related lists of the same length:
xs = list(range(-10, 11))
Write an expression that evaluates to the x in xs for which x*x - 2*x + 1 is smallest:




>>> xs
[-10,    -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4,       5,   6,   7,   8,   9, 10]
>>> [x*x - 2*x + 1 for x in xs]
[121, 100, 81, 64, 49, 36, 25, 16,      9,   4, 1, 0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
>>> ... some expression involving min ...
1




                                                                                               18
```


## Source examples

[Python file](../code/upstream/15.py)

```python
# Trees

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
    return not t.branches

t = Tree(1, 
         [Tree(9, [
             Tree(2, [
                 Tree(5, [
                     Tree(6), 
                     Tree(7)]), 
                 Tree(8), 
                 Tree(3)]), 
             Tree(4)])])

def print_leaves(t):
    """print the leaf labels of Tree t."""
    if is_leaf(t):
        print(t.label)
    else:
        for b in t.branches:
            print_leaves(b)

def count_leaves(t: Tree) -> int:
    """The number of leaves in tree.

    >>> count_leaves(t)
    5
    """
    if is_leaf(t):
        return 1
    else:
        return sum([count_leaves(b) for b in t.branches])

def largest_label(t: Tree):
    """Return the largest leaf label in t.

    >>> largest_label(Tree(6, [Tree(4), Tree(5), Tree(3)]))
    6
    """
    if is_leaf(t):
        return t.label
    else:
        return max([largest_label(b) for b in t.branches] + [t.label])

def largest_path_sum(t: Tree):
    """Return the largest sum of the labels along a path from the root to a leaf.

    >>> largest_path_sum(t)
    24
    """
    if is_leaf(t):
        return t.label
    else:
        return t.label + max([largest_path_sum(b) for b in t.branches])

```
