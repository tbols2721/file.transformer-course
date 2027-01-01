# Lecture 11: Sequences

> [from docs] Source: https://cs61a.org/fa26/lectures/11-sequences/; retrieved 2026-10-06.

## Published lecture page




# Lecture 11 - Sequences




Presented
    
    
    on September 21st, 2026



[Askademia Recording](https://www.askademia.org/compsci61a/fa26/playlists/sequences)


[YouTube Recording](https://www.youtube.com/watch?v=-Q45UcQ2XJk&list=PL6BsET-8jgYVfI7chdrXciKy8CP10tOcl)



## Materials




- [Slides (PDF)](../assets/lectures/11-Sequences.pdf)


- [Code](../code/upstream/11.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/11-Sequences.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Sequences
```

### Slide 2

```text
Announcements




Exam Prep Sections!
```

### Slide 3

```text
Lists




['Demo']
```

### Slide 4

```text
List Indexing


                            digits = [8, 0, 8, 1]
                                                         >>> digits[2]
                              Index      0   1   2   3
                                                         8
                  Index (negative)       -4 -3 -2 -1
                                                         >>> digits[-1]
                                                         1


x = [3, 1, [4, 1, [5, 2], 6, 5], 3, 5]



Write an expression to get the 2: ________________




                                                                          4
```

### Slide 5

```text
List Indexing


                                 digits = [8, 0, 8, 1]
                                                            >>> digits[2]
                                   Index    0   1   2   3
                                                            8
                         Index (negative)   -4 -3 -2 -1
           x[1]                                             >>> digits[-1]
                                                            1
    x[0]          x[2]


x = [3, 1, [4, 1, [5, 2], 6, 5], 3, 5]



Write an expression to get the 2: ________________




                                                                             5
```

### Slide 6

```text
List Indexing


                                    digits = [8, 0, 8, 1]
                                                              >>> digits[2]
                                      Index   0   1   2   3
                                                              8
                       Index (negative)       -4 -3 -2 -1
                                                              >>> digits[-1]
                                                              1
                x[2]    x[2][2]

x = [3, 1, [4, 1, [5, 2], 6, 5], 3, 5]

                       x[2][2][1]
                                     x[2][2][1]
Write an expression to get the 2: ________________




                                                                               6
```

### Slide 7

```text
For Loops




  (Demo)
```

### Slide 8

```text
Ranges
```

### Slide 9

```text
The Range Type

   A range is a sequence of consecutive integers.*

                      ..., -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, ...



                                           range(-2, 2)

  Length: ending value - starting value
                                                                                     (Demo)
  Element selection: starting value + index


        >>> list(range(-2, 2))             List constructor
        [-2, -1, 0, 1]

        >>> list(range(4))         Range with a 0 starting value
        [0, 1, 2, 3]


                 * Ranges   can actually represent more general integer sequences.
                                                                                              9
```

### Slide 10

```text
List Comprehensions




       (Demo)
```

### Slide 11

```text
List Comprehensions




                          A name you choose


               [<map exp> for <name> in <iter exp> if <filter exp>]


                Short version: [<map exp> for <name> in <iter exp>]




                                                                      11
```

### Slide 12

```text
Example: Evens

def evens(n: int) -> list[int]:
    """Return a list of the first n even numbers.

   >>> evens(0)
   []
   >>> evens(3)                                Write down an example!
   [0, 2, 4]
   """
   return __________________________                evens(3):

                                             list(range(3)): [0, 1, 2]

                                             Return value: [0, 2, 4]




                                                                         12
```

### Slide 13

```text
Example: Evens

def evens(n: int) -> list[int]:
    """Return a list of the first n even numbers.

   >>> evens(0)
   []
   >>> evens(3)                                Write down an example!
   [0, 2, 4]
   """
          [2 * x for x in range(n)]
   return __________________________                evens(3):

                                             list(range(3)): [0, 1, 2]

                                             Return value: [0, 2, 4]




                                                                         13
```

### Slide 14

```text
Example: Promoted
```

### Slide 15

```text
First in Line

Implement promoted, which takes a sequence s and a one-argument function f. It returns a
list with the same elements as s, but with all elements e for which f(e) is a true value
ordered first. Among those placed first and those placed after, the order stays the same.

def promoted(s, f):
    """Return a list with the same elements as s, but with all
    elements e for which f(e) is a true value placed first.

     >>> promoted(range(10), odd) # odds in front
     [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]
     """
     return _____________________________________________________

                                      Started with: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9

       Write down an example!           Result: [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]




                                                                                            15
```

### Slide 16

```text
First in Line

Implement promoted, which takes a sequence s and a one-argument function f. It returns a
list with the same elements as s, but with all elements e for which f(e) is a true value
ordered first. Among those placed first and those placed after, the order stays the same.

def promoted(s, f):
    """Return a list with the same elements as s, but with all
    elements e for which f(e) is a true value placed first.

     >>> promoted(range(10), odd) # odds in front
     [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]
     """
             [e for e in s if f(e)] + [e for e in s if not f(e)]
     return _____________________________________________________

                                      Started with: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9

       Write down an example!           Result: [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]




                                                                                            16
```

### Slide 17

```text
Lists, Slices, & Recursion
```

### Slide 18

```text
A List is a First Element and the Rest of the List

For any list s, the expression s[1:] is called a slice from index 1 to the end (or 1 onward)

• The value of s[1:] is a list whose length is one less than the length of s

• It contains all of the elements of s except s[0]

• Slicing s doesn't affect s

 >>> s = [2, 3, 6, 4]
 >>> s[1:]
 [3, 6, 4]
 >>> s
 [2, 3, 6, 4]

In a list s, the first element is s[0] and the rest of the elements are s[1:].




                                                                                           18
```

### Slide 19

```text
Recursion Example: Reverse

def reverse(s):
    """Return s in reverse order.

   >>> reverse([4, 6, 2])                Write down an example!
   [2, 6, 4]
   """
   if not s:                         reverse([4, 6, 2])
                                                             What happens if you call
       return []                                            the function on everything
   return _______________________                           except the first element?

                                    reverse([6, 2]) + [4]         reverse([6, 2])
                                         [2, 6]                   returns [2, 6]


                                      returns [2, 6, 4]




                                                                                    19
```

### Slide 20

```text
Recursion Example: Reverse

def reverse(s):
    """Return s in reverse order.

   >>> reverse([4, 6, 2])                Write down an example!
   [2, 6, 4]
   """
   if not s:                         reverse([4, 6, 2])
                                                             What happens if you call
       return []                                            the function on everything
          reverse(s[1:]) + [s[0]]
   return _______________________                           except the first element?

                                    reverse([6, 2]) + [4]         reverse([6, 2])
                                         [2, 6]                   returns [2, 6]


                                     returns [2, 6, 4]




                                                                                    20
```

### Slide 21

```text
Recursion Example: All Possible Sums
 def sums(n: int) -> list[list[int]]:
     """Return a list of all of the possible lists of
     positive integers whose elements add up to n.
                                                            Write down an example!
     >>> sums(3)
     [[1, 1, 1], [1, 2], [2, 1], [3]]
     """
     result = []                          result: []
     for first in range(1, n): 1, 2        first: 1

         result = result + ___________________________________________
                                          Make some return values
     return result + [[n]]                   where 1 is first?

                                           [[1, 1, 1], [1, 2]]
                                                       sums(2): [[1, 1], [2]]
                                                                                   sums(2)
                             What expression can we write ________________________________
                                          that results in [1, 1, 1], [1, 2]?

                                                                                        21
```

### Slide 22

```text
Recursion Example: All Possible Sums
 def sums(n: int) -> list[list[int]]:
     """Return a list of all of the possible lists of
     positive integers whose elements add up to n.
                                                            Write down an example!
     >>> sums(3)
     [[1, 1, 1], [1, 2], [2, 1], [3]]
     """
     result = []                          result: []
     for first in range(1, n): 1, 2        first: 1

         result = result + [[first] + rest for rest in sums(n - first ) ]
                           ___________________________________________
                                          Make some return values
     return result + [[n]]                   where 1 is first?

                                           [[1, 1, 1], [1, 2]]
                                                       sums(2): [[1, 1], [2]]
                                                           [[1] + rest for rest in sums(2)]
                             What expression can we write ________________________________
                                          that results in [1, 1, 1], [1, 2]?

                                                                                        22
```


## Source examples

[Python file](../code/upstream/11.py)

```python
def demo1():
    """
    >>> x = 6
    >>> digits = [1, 8, 0, 8]
    >>> digits
    [1, 8, 0, 8]
    >>> digits[2] # Get one element out of the list. List indices start at 0!
    0
    >>> def get_index():
    ...   return 1
    ...
    >>> digits[get_index()]
    8
    >>> def get_list(n):
    ...   return [n, n + 1, n + 2]
    ...
    >>> get_list(3)
    [3, 4, 5]
    >>> get_list(3)[get_index()]
    4
    >>> 1 in digits
    True
    >>> 2 in digits
    False
    >>> [1, 8] in digits
    False
    >>> other_digits = [1, 2, [1, 8]]
    >>> [1, 8] in other_digits
    True
    >>> digits + other_digits
    [1, 8, 0, 8, 1, 2, [1, 8]]
    >>> len(digits)
    4
    >>> type(digits)
    <class 'list'>
    >>> digits2: list[int] = [1, 4, 5]
    """
    return

def demo2():
    """
    >>> digits = [1, 8, 0, 8]
    >>> i = 0
    >>> while i < len(digits):
    ...   print(digits[i])
    ...   i += 1
    ...
    1
    8
    0
    8
    >>> for d in digits:
    ...   print(d)
    ...
    1
    8
    0
    8
    """
    return

def range_demo():
    """
    >>> range(3)
    range(0, 3)
    >>> for x in range(3):
    ...   print(x)
    ...
    0
    1
    2
    >>> digits = [1, 0, 1, 8]
    >>> for i in range(len(digits)):
    ...   print(digits[i])
    ...
    1
    0
    1
    8
    >>> [100 * d for d in digits]
    [100, 0, 100, 800]
    >>> [100 * d for d in digits if d < 5]
    [100, 0, 100]
    """
    return
```
