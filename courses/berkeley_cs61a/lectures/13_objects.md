# Lecture 13: Objects

> [from docs] Source: https://cs61a.org/fa26/lectures/13-objects/; retrieved 2026-10-06.

## Published lecture page




# Lecture 13 - Objects




Presented
    
    
    on September 25th, 2026



[YouTube Recording](https://www.youtube.com/watch?v=Q-CewobDFZM&list=PLF3WGnKY88iQ)



## Materials




- [Slides (PDF)](../assets/lectures/13-Objects.pdf)


- [Code](../code/upstream/13.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/13-Objects.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Objects
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Dictionaries




  {'Dem': 0}
```

### Slide 4

```text
Dictionary Comprehensions

          {<key exp>: <value exp> for <name> in <iter exp> if <filter exp>}


          Short version: {<key exp>: <value exp> for <name> in <iter exp>}




                                                                              4
```

### Slide 5

```text
Example: Multiples

Implement multiples, which takes two lists of positive numbers s and factors. It returns a
dictionary in which each element of factors is a key, and the value for each key is a list
of the elements of s that are multiples of the key.
def multiples(s, factors):
    """Create a dictionary where each factor is a key and each value
    is the elements of s that are multiples of the key.

    >>> multiples([3, 4, 5, 6, 7, 8], [2, 3])
    {2: [4, 6, 8], 3: [3, 6]}
    >>> multiples([1, 2, 3, 4, 5], [2, 5, 8])
    {2: [2, 4], 5: [5], 8: []}
    """

    return {d: [x for x in ________ if ___________] for d in ________}




                                                                                             5
```

### Slide 6

```text
Example: Multiples

Implement multiples, which takes two lists of positive numbers s and factors. It returns a
dictionary in which each element of factors is a key, and the value for each key is a list
of the elements of s that are multiples of the key.
def multiples(s, factors):
    """Create a dictionary where each factor is a key and each value
    is the elements of s that are multiples of the key.

    >>> multiples([3, 4, 5, 6, 7, 8], [2, 3])
    {2: [4, 6, 8], 3: [3, 6]}
    >>> multiples([1, 2, 3, 4, 5], [2, 5, 8])
    {2: [2, 4], 5: [5], 8: []}
    """

                               s
    return {d: [x for x in ________     x % d == 0 for d in ________}
                                    if ___________]          factors




                                                                                             6
```

### Slide 7

```text
Data Classes
```

### Slide 8

```text
Objects

Python is an object-oriented language

• Objects represent information
• They consist of data and behavior, bundled together to create abstractions
Dictionaries are objects:

• A correspondence between keys and values is what a dict represent: d = {3: 9, 4: 16}
• d.get(4) (which evaluates to 16) is part of how a dict behaves
• get is called a method: it's a function invoked on the dictionary
• Its type is dict
• When you print a dict, the format looks like a dict
All values in Python are objects: each has data as well as behavior determined by its type




                                                                                             8
```

### Slide 9

```text
Class Statements Create User-Defined Types

A class statement creates a new type; the @dataclass decorator simplifies class statements

In a data class, each name with a type hint creates an attribute for instances of the type

from dataclasses import dataclass                              >>> c = Line(3, 4)
                                                               >>> c.slope
@dataclass                                                     3
class Line:               __str__ determines what              >>> c.intercept
    slope: float           happens when you call               4
    intercept: float      print or str on a Line               >>> c
    def __str__(self):                                         Line(slope=3, intercept=4)
        return format_line(self)                               >>> type(c) == Line
                                                               True
                                                               >>> isinstance(c, Line)
def parallel(c: Line, d: Line) -> bool:
                                                               True
    return c.slope == d.slope
                                                               >>> print(c)
                                                               y = 3x + 4
def format_line(c: Line) -> str:
    return 'y = ' + str(c.slope) + 'x + ' + str(c.intercept)
 OR return f'y = {c.slope}x + {c.intercept}'
                                                                                             9
```

### Slide 10

```text
Partitions with Restrictions
```

### Slide 11

```text
Recursion so far

double_eights(s: list[int]) -> bool:
  Strategy: Check if the first two elements are both 8s
            Call double_eights on everything except the first element
                                                                               Deal with one
streak(n: int) -> bool:                                                       item or digit;
      Return whether n is a dice integer in which all digits the same         recurse for the
  Strategy: Check if last digit is a dice integer, and matches the previous        rest
            Call streak on everything except the last digit

reverse(s: list) -> list:
  Strategy: Get the first element into place
            Call reverse on the rest



count_partitions(n: int, m: int) -> int:                                      Tree recursion:
      Return how many ways we can count to n, using pieces of up to size m      Make a SMALL
  Strategy: Use a piece of size m; recurse for the rest                           choice;
                                   AND                                        for each option,
            Don’t use any pieces of size m; recurse for the rest                  recurse


                                                                                          11
```

### Slide 12

```text
Count Partitions Review
count_partitions
cp(n, m): count the ways to make n by summing positive pieces up to m in increasing order

def cp(n, m):
    if n == 0:                                 cp(4,2) ➡3
        return 1
    elif n < 0 or m == 0:
        return 0
    return cp(n-m, m) + cp(n, m-1)                                         cp(4,1) ➡1

 cp(4, 2) ➡ 3 ways
                                     cp(2,2) ➡2                         cp(3,1) ➡1      cp(4,0)➡0
    choose at least 1 m=2
    cp(4-2, 2) ➡ 2 ways
      2+2 = 4                cp(0,2)➡1         cp(2,1)➡1              cp(2,1) ➡1     cp(3,0)➡0

      1+1+2 = 4
                                         cp(1,1)➡1     cp(2,0)➡0    cp(1,1) ➡1     cp(2,0)➡0
    choose no more m=2:
    cp(4, 1) ➡ 1 way
      1+1+1+1 = 4                 cp(0,1) ➡1      cp(1,0) ➡0       cp(0,1) ➡1    cp(1,0) ➡0
                                                                                                 12
```

### Slide 13

```text
Count Partitions Variants
count_partitions
cp(n, m): count the ways to make n by summing positive pieces up to m in increasing order

 def cp(n, m):                              Adding base cases can skip work
     if n == 0:
                                                elif m == 1:
         return 1
     elif n < 0 or m == 0:
                                                    return 1
         return 0
     return cp(n-m, m) + cp(n, m-1)         Avoiding base cases by varying recursive calls

 cp(4, 2) ➡ 3 ways                              def cp(n, m):
                                                    if n == 0:
    choose at least 1 m=2                               return 1
    cp(4-2, 2) ➡ 2 ways                             elif n < 0 or m == 0:
                                                        return 0
       2+2 = 4                                      if m > n:
       1+1+2 = 4                                                      n
                                                        return cp(n, m-1)
                                                    return cp(n-m, m) + cp(n, m-1)
    choose no more m=2:
    cp(4, 1) ➡ 1 way
       1+1+1+1 = 4
                                                                                             13
```

### Slide 14

```text
Tracking State
count_partitions
cp(n, m): count the ways to make n by summing positive pieces up to m in increasing order
using at most 3 total pieces in the sum: 2 + 2 + 2 is fine, but 1 + 1 + 2 + 2 is not

Original implementation:                     Revised implementation:

def cp(n, m):                                def cp_3total(n, m):
    if n == 0:                                   return cpk(n, m, 3)
        return 1
                                             def cpk(n, m, k):
    elif n < 0 or m == 0:                                         At most k pieces total
                                                 if n == 0:
        return 0                                     return 1
    return cp(n-m, m) + cp(n, m-1)               elif n < 0 or m == 0:
                                                     return 0
There is no way to add a base case for           elif k == 0:
using too many pieces, because we don't              return 0
know how many pieces we've used.                 return cpk(n-m, m, k-1) + cpk(n, m-1, k)



Lesson: To add a constraint, add arguments that track whether the constraint was violated

                                                                                            14
```

### Slide 15

```text
Discussion Question
count_partitions
cp(n, m): count the ways to make n by summing positive pieces up to m in increasing order
using each piece at most 3 times: 1 + 1 + 2 + 2 is fine, but 1 + 1 + 1 + 1 + 2 is not

Original implementation:                     Revised implementation:

def cp(n, m):                                def cp_3_of_each_piece(n, m):
    if n == 0:                                   return cpk(n, m, 3, 3)
        return 1
                                             def cpk(n, m, k, t):   At most k of m & at most
    elif n < 0 or m == 0:
                                                 if n == 0:         t of each smaller piece
        return 0                                     return 1
    return cp(n-m, m) + cp(n, m-1)               elif n < 0 or m == 0:
                                                     return 0
There is no way to add a base case for
using too many pieces, because we don't          no_m = cpk(_____, _____, _____, _____)
know how many pieces we've used.                 if k == 0:
                                                     return no_m
                                                 return cpk(n-m, m, k-1, t) + no_m

Lesson: To add a constraint, add arguments that track whether the constraint was violated

                                                                                            15
```

### Slide 16

```text
Discussion Question
count_partitions
cp(n, m): count the ways to make n by summing positive pieces up to m in increasing order
using each piece at most 3 times: 1 + 1 + 2 + 2 is fine, but 1 + 1 + 1 + 1 + 2 is not

Original implementation:                     Revised implementation:

def cp(n, m):                                def cp_3_of_each_piece(n, m):
    if n == 0:                                   return cpk(n, m, 3, 3)
        return 1
                                             def cpk(n, m, k, t):   At most k of m & at most
    elif n < 0 or m == 0:
                                                 if n == 0:         t 3 of each smaller piece
        return 0                                     return 1
    return cp(n-m, m) + cp(n, m-1)               elif n < 0 or m == 0:
                                                     return 0
There is no way to add a base case for                        n     m-1     t 3 _____)
                                                                                   t
using too many pieces, because we don't          no_m = cpk(_____, _____, _____,
know how many pieces we've used.                 if k == 0:
                                                     return no_m
                                                 return cpk(n-m, m, k-1, t) + no_m

Lesson: To add a constraint, add arguments that track whether the constraint was violated

                                                                                            16
```

### Slide 17

```text
More Tree Recursion Practice
```

### Slide 18

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
Definition. When parking vehicles in a row, a motorcycle takes up 1 parking spot and a car
takes up 2 adjacent parking spots. A string of length n can represent n adjacent parking
spots using % for a motorcycle, <> for a car, and . for an empty spot.
For example: '.%%.<><>' (Thanks to the Berkeley Math Circle for introducing this question.)
Implement count_park, which returns the number of ways that vehicles can be parked in n
adjacent parking spots for positive integer n. Some or all spots can be empty.

def count_park(n):
    """Count the ways to park cars and motorcycles in n adjacent spots.
    >>> count_park(1) # '.' or '%'
    2
    >>> count_park(2) # '..', '.%', '%.', '%%', or '<>'
    5
    >>> count_park(4) # some examples: '<><>', '.%%.', '%<>%', '%.<>'
    29
    """


        We haven’t parked anything yet.   What’s a first choice we can make?



                                                                                              18
```

### Slide 19

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
                       Choice: how do
3 spaces                we fill the                  (Haven’t parked anything)
  left                  first space?



2 spaces
  left
           count_park(n-1)   %                   .
                                   count_park(n-1)




1 space
 left
                                                                    count_park(n-2)   <>




                                                                                           19
```

### Slide 20

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
Definition. When parking vehicles in a row, a motorcycle takes up 1 parking spot and a car
takes up 2 adjacent parking spots. A string of length n can represent n adjacent parking
spots using % for a motorcycle, <> for a car, and . for an empty spot.
For example: '.%%.<><>' (Thanks to the Berkeley Math Circle for introducing this question.)
Implement count_park, which returns the number of ways that vehicles can be parked in n
adjacent parking spots for positive integer n. Some or all spots can be empty.
def count_park(n):
    """Count the ways to park cars and motorcycles in n adjacent spots.
    >>> count_park(1) # '.' or '%'                                            count_park(3):
    2                                                                           %%%
    >>> count_park(2) # '..', '.%', '%.', '%%', or '<>'                         %%.
    5                                                                           %.%
    >>> count_park(4) # some examples: '<><>', '.%%.', '%<>%', '%.<>'           %..
    29                                                                          %<>
    """                                                                         .%%
    if n < 0:                                                                   .%.
        return ____________                                                     ..%
    elif n == 0:                                                                ...
        return ____________                                                     .<>
    else:                                                                       <>%
        return ____________________________________________________             <>.
                                                                                              20
```

### Slide 21

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
Definition. When parking vehicles in a row, a motorcycle takes up 1 parking spot and a car
takes up 2 adjacent parking spots. A string of length n can represent n adjacent parking
spots using % for a motorcycle, <> for a car, and . for an empty spot.
For example: '.%%.<><>' (Thanks to the Berkeley Math Circle for introducing this question.)
Implement count_park, which returns the number of ways that vehicles can be parked in n
adjacent parking spots for positive integer n. Some or all spots can be empty.
def count_park(n):
    """Count the ways to park cars and motorcycles in n adjacent spots.
    >>> count_park(1) # '.' or '%'                                            count_park(3):
    2                                                                           %%%
    >>> count_park(2) # '..', '.%', '%.', '%%', or '<>'                         %%.
    5                                                                           %.%
    >>> count_park(4) # some examples: '<><>', '.%%.', '%<>%', '%.<>'           %..
    29                                                                          %<>
    """                                                                         .%%
    if n < 0:                    One way to think about these base cases:       .%.
        return ____________     which recursive calls lead to these cases,      ..%
    elif n == 0:                     and what should their values be?           ...
        return ____________                                                     .<>
    else:                                                                       <>%
                count_park(n-1) + count_park(n-1) + count_park(n-2)             <>.
        return ____________________________________________________
                                                                                              21
```

### Slide 22

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
                         Choice: how do
3 spaces                  we fill the                  (Haven’t parked anything)
  left                    first space?



2 spaces
  left
             count_park(n-1)   %                   .
                                     count_park(n-1)




1 space                                         (Omitted for
 left          %%              %.                 brevity)
                                                                      count_park(n-2)   <>

0 spaces
  left      %%% %%.       %.% %..           %<>                            <>% <>.

-1 spaces
  left                    %%<>            %.<>                                           <><>
                                                                                             22
```

### Slide 23

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
Definition. When parking vehicles in a row, a motorcycle takes up 1 parking spot and a car
takes up 2 adjacent parking spots. A string of length n can represent n adjacent parking
spots using % for a motorcycle, <> for a car, and . for an empty spot.
For example: '.%%.<><>' (Thanks to the Berkeley Math Circle for introducing this question.)
Implement count_park, which returns the number of ways that vehicles can be parked in n
adjacent parking spots for positive integer n. Some or all spots can be empty.
def count_park(n):
    """Count the ways to park cars and motorcycles in n adjacent spots.
    >>> count_park(1) # '.' or '%'                                            count_park(3):
    2                                                                           %%%
    >>> count_park(2) # '..', '.%', '%.', '%%', or '<>'                         %%.
    5                                                                           %.%
    >>> count_park(4) # some examples: '<><>', '.%%.', '%<>%', '%.<>'           %..
    29                                                                          %<>
    """                                                                         .%%
    if n < 0:                    One way to think about these base cases:       .%.
                     0
        return ____________     which recursive calls lead to these cases,      ..%
    elif n == 0:                     and what should their values be?           ...
                     1
        return ____________                                                     .<>
    else:                                                                       <>%
                count_park(n-1) + count_park(n-1) + count_park(n-2)             <>.
        return ____________________________________________________
                                                                                              23
```

### Slide 24

```text
Spring 2023 Midterm 2 Question 5(a) [modified a bit]
                           Choice: how do
3 spaces                    we fill the                  (Haven’t parked anything)
  left                      first space?



2 spaces
  left
             count_park(n-1)   %                     .
                                       count_park(n-1)




1 space                                           (Omitted for
 left          %%              %.                   brevity)
                                                                        count_park(n-2)   <>

0 spaces
  left      %%% %%.        %.% %..            %<>                            <>% <>.
            What choices
            did we make?
-1 spaces
  left
             motorcycle
             motorcycle
                           %%<>             %.<>                                           <><>
             motorcycle                                                                        24
```


## Source examples

[Python file](../code/upstream/13.py)

```python
# Dictionaries

def dict_demos():
    numerals = {'I': 1, 'V': 5, 'X': 10}
    numerals['X']
    # numerals['X-ray']
    # numerals[10]
    len(numerals)
    list(numerals)
    numerals.values()
    list(numerals.values())
    sum(numerals.values())
    dict([[3, 9], [4, 16]])
    numerals.get('X', 0)
    numerals.get('X-ray', 0)
    numerals.get('X-ray')
    {1: 2, 1: 3}
    {[1]: 2}
    {1: [2]}


def multiples(s, factors):
    """Create a dictionary where each factor is a key and each value 
    is the elements of s that are multiples of the key.
    
    >>> multiples([3, 4, 5, 6, 7, 8], [2, 3])
    {2: [4, 6, 8], 3: [3, 6]}
    >>> multiples([1, 2, 3, 4, 5], [2, 5, 8])
    {2: [2, 4], 5: [5], 8: []}
    """
    return {d: [x for x in s if x % d == 0] for d in factors}
    

# Partitions

def cp(n, m):
    """Count the ways to make n by summing positive pieces 
    up to m in increasing order.

    >>> cp(6, 4)
    9
    >>> cp(4, 2)
    3
    """
    if n == 0:
        return 1
    elif n < 0 or m == 0:
        return 0
    return cp(n-m, m) + cp(n, m-1)

def cp_fast(n, m):
    """Count the ways to make n by summing positive pieces 
    up to m in increasing order.

    >>> cp_fast(6, 4)
    9
    >>> cp_fast(4, 2)
    3
    """
    if n == 0:
        return 1
    elif m == 0:
        return 0
    if m > n:
        return cp_fast(n, m-1)
    return cp_fast(n-m, m) + cp_fast(n, m-1)

def cp_3total(n, m):
    """Count the ways to make n by summing positive pieces 
    up to m in increasing order using at most 3 pieces in the sum

    >>> cp_3total(6, 4)
    5
    >>> cp_3total(4, 2)
    2
    """
    return cp_3total_helper(n, m, 3)

def cp_3total_helper(n, m, k):
    """Count partitions of n using up to k pieces of size m or less."""
    if n == 0:
        return 1
    elif n < 0 or m == 0:
        return 0
    elif k == 0:
        return 0
    return cp_3total_helper(n-m, m, k-1) + cp_3total_helper(n, m-1, k)

def cp_3_of_each_piece(n, m):
    """Count the ways to make n by summing positive pieces 
    up to m in increasing order using at most 3 of any piece.

    >>> cp_3_of_each_piece(6, 4)
    7
    >>> cp_3_of_each_piece(4, 2)
    2
    """
    return cp_3_of_each_piece_helper(n, m, 3, 3)

def cp_3_of_each_piece_helper(n, m, k, t):
    """Count partitions of n using pieces of size m or less.
    At most k of m and at most t of each of the rest."""
    if n == 0:
        return 1
    elif n < 0 or m == 0:
        return 0
    if k == 0:
        return cp_3_of_each_piece_helper(n, m-1, t, t)
    return cp_3_of_each_piece_helper(n-m, m, k-1, t) + \
           cp_3_of_each_piece_helper(n, m-1, t, t)


# Data Classes

from dataclasses import dataclass

@dataclass
class Line:
    """A Line representation

    >>> c = Line(3, 4)
    >>> c.slope
    3
    >>> c.intercept
    4
    >>> c
    Line(slope=3, intercept=4)
    >>> type(c) == Line
    True
    >>> isinstance(c, Line)
    True
    >>> print(c)
    y = 3x + 4
    """
    slope: float
    intercept: float

    def __str__(self):
        return format_line(self)

def parallel(c: Line, d: Line) -> bool:
    return c.slope == d.slope

def format_line(c: Line) -> str:
    return 'y = ' + str(c.slope) + 'x + ' + str(c.intercept)


```
