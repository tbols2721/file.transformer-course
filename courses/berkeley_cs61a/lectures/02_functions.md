# Lecture 2: Functions

> [from docs] Source: https://cs61a.org/fa26/lectures/02-functions/; retrieved 2026-10-06.

## Published lecture page




# Lecture 2 - Functions




Presented
    
    
    on August 28th, 2026



[Askademia Recording](https://www.askademia.org/compsci61a/fa26/playlists/functions)


[YouTube Recording](https://www.youtube.com/watch?v=gNv81_4X0uU&list=PL6BsET-8jgYULSxiV2garZ0FxbnXR08MP&index=1)



## Materials




- [Slides (PDF)](../assets/lectures/02-Functions.pdf)


- [Code](../code/upstream/02.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/02-Functions.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Functions
```

### Slide 2

```text
Assignment Statements
```

### Slide 3

```text
Assignment Statements

    An assignment statement          assigns the value of the expression on the right

   to the name on the left      x = 1 + 2

                             1 + 2 = x
                             x - 1 = 2


The expression (right) is evaluated, and its value is assigned to the name (left).

>>> x = 2
>>> y = x + 1
>>> y
3
>>> x = 5                                           (Demo)
>>> x
5
>>> y
3
                                                                                        3
```

### Slide 4

```text
Functions, Values, and Calling

                     Values




         ‘are you human’
                                         Can assign a name
               String



         6                               Can call using parentheses
                          func pow...

      Number                  Function

                 7

               Number


                                                                      4
```

### Slide 5

```text
Lecture 1: Anatomy of a Call Expression


                   Call Expression


                           max       (       1 + 1       ,      3       )

                         Operator           Operand           Operand




                    (1) Evaluate operator            (2) Evaluate each operand
     Evaluation
      Procedure
      for call            function                           argument
     expressions

                          (3) Apply the function to the arguments



                                                                                 5
```

### Slide 6

```text
(1)Evaluate operator
Lecture 1: Anatomy of a Call Expression             (2)Evaluate each operand
                                                    (3)Apply the function to
                                                      the arguments




                               >>> max = pow
                                      1024
                               >>> max(2, 5 + 5)



                        func pow...    2      10




                                           (Demo)




                                                                               6
```

### Slide 7

```text
Environment Diagrams
```

### Slide 8

```text
Environment Diagrams




                       (Demo)




                                8
```

### Slide 9

```text
Frames

Frame: Holds name-value bindings; looks like a box; no repeated names allowed!

Lookup: Find the value for a name by looking in each frame of an environment

A name (which is a type of expression) such as x is evaluated by looking it up




                                                                                 9
```

### Slide 10

```text
User defined functions




                         (Demo)




                                  10
```

### Slide 11

```text
Calling User-Defined Functions
 Procedure for calling/applying user-defined functions (version 1):
       1. Add a local frame, forming a new environment
       2. Bind the function's formal parameters to its arguments in that frame
       3. Execute the body of the function in that new environment




                                                                                                               Local frame




             http://pythontutor.com/composingprograms.html#code=from%20operator%20import%20mul%0Adef%20square%28x%29%3A%0A%20%20%20%20return%20mul%28x,%20x%29%0Asquare%28-2%29&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
                                                                                                                                                                                                                                                                                  11
```

### Slide 12

```text
Calling User-Defined Functions
 Procedure for calling/applying user-defined functions (version 1):
       1. Add a local frame, forming a new environment
       2. Bind the function's formal parameters to its arguments in that frame
       3. Execute the body of the function in that new environment




                                                                                                               Local frame


                                                                                               Formal parameter
                                                                                               bound to argument



             http://pythontutor.com/composingprograms.html#code=from%20operator%20import%20mul%0Adef%20square%28x%29%3A%0A%20%20%20%20return%20mul%28x,%20x%29%0Asquare%28-2%29&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
                                                                                                                                                                                                                                                                                  12
```

### Slide 13

```text
Calling User-Defined Functions
 Procedure for calling/applying user-defined functions (version 1):
       1. Add a local frame, forming a new environment
       2. Bind the function's formal parameters to its arguments in that frame
       3. Execute the body of the function in that new environment




                                                                                                               Local frame


                                                                                               Formal parameter
                                                                                               bound to argument



             http://pythontutor.com/composingprograms.html#code=from%20operator%20import%20mul%0Adef%20square%28x%29%3A%0A%20%20%20%20return%20mul%28x,%20x%29%0Asquare%28-2%29&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
                                                                                                                                                                                                                                                                                  13
```

### Slide 14

```text
Calling User-Defined Functions
 Procedure for calling/applying user-defined functions (version 1):
       1. Add a local frame, forming a new environment
       2. Bind the function's formal parameters to its arguments in that frame
       3. Execute the body of the function in that new environment

                                                                                                                                                                                                                                               Built-in function



                                                                                                    Original name of
                                                                                                    function called

                                                                                                                                                                                                                                                         User-defined
                                                                                                               Local frame                                                                                                                                 function


                                                                                               Formal parameter
                                                                                               bound to argument
                                                                                                                                                                                                                                                   Return value
                                                                                                                                                                                                                                                 (not a binding!)

             http://pythontutor.com/composingprograms.html#code=from%20operator%20import%20mul%0Adef%20square%28x%29%3A%0A%20%20%20%20return%20mul%28x,%20x%29%0Asquare%28-2%29&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
                                                                                                                                                                                                                                                                                  14
```

### Slide 15

```text
Frames & Environments

Frame: Holds name-value bindings; looks like a box; no repeated names allowed!

Lookup: Find the value for a name by looking in each frame of an environment

A name (which is an expression) such as x is evaluated by looking it up


Global frame: The frame with built-in names (min, pow, etc.)

Environment: A sequence of frames that always ends with the global frame

A sequence of frames always has a first frame:

 •   If the first frame is the global frame, that's the only frame in the environment

 •   Otherwise, the first frame is local and is followed by the rest of the frames

 •   Every frame is the first frame of an environment (therefore: one environment per frame)


                                                                                               15
```

### Slide 16

```text
A Sequence of Frames

   An environment is a sequence of frames.
   A name evaluates to the value bound to that name in the earliest frame of the
   current environment in which that name is found.


               Global Frame
                              The global frame is
                    ...         always the last
     later




                                place you look

               f1                   Even though all three frames are in the same diagram,
                    ...             they might not be in the same environment
     earlier




               f2
                    ...

                                             (Demo)
                                                                                            16
```

### Slide 17

```text
Frames & Environments

Why organize information this way?

• Local context before global context

• Calling or returning changes the local context

• Assignment within a function's local frame doesn't affect other frames




                                           (Demo)


                                                                           17
```

### Slide 18

```text
Print and None


     (Demo)
```

### Slide 19

```text
Small Expressions
```

### Slide 20

```text
Problem Definition
From Discussion 0:
                                                               How do you get to   2026?
Imagine you can call only the following three functions:
                                                                     5➡9➡10➡19➡20
- f(x): increment an integer x to get x+1
                                                                    f(g(f(g(5) ) ) )
- g(x): double then decrement an integer x to get 2*x-1

- h(x, y): Concatenates the digits of two different                   5➡6➡7➡13➡25➡26
positive integers x and y. For example, h(789, 12)
evaluates to 78912 and h(12, 789) evaluates to 12789.             f(g( g(f(f(5) ) ) ) )

Definition: A small expression is a call expression that
contains only f, g, h, the number 5, and parentheses. All     h(f(g(f(g(5)))),f(g(g(f(f(5))))))
of these can be repeated. For example, h(f(g(5)), f(f(5)))
evaluates to 107.

What's the shortest small expression you can find that       Effective problem solving:
evaluates to 2026?                                           • Understand the problem
                              Fewest calls?
                                                             • Come up with ideas
                      Shortest length when written?
                                                             • Turn those ideas into solutions
                                                                                            20
```

### Slide 21

```text
Search




A common strategy: try a bunch of options to see which is best
Computer programs can evaluate many alternatives by repeating simple operations
                                                                                  21
```

### Slide 22

```text
A Computational Approach

  Try all the small expressions with 3 function calls , then 4 calls, then 5 calls, etc.
f(f(f(5))) -> 8    f(f(h(5,5))) -> 57       h(5,f(f(5))) -> 57         h(g(5),f(5)) -> 96
g(f(f(5))) -> 13   g(f(h(5,5))) -> 111      h(5,g(f(5))) -> 511        h(g(5),g(5)) -> 99
f(g(f(5))) -> 12   f(g(h(5,5))) -> 110      h(5,f(g(5))) -> 510        h(g(5),h(5,5)) -> 955
g(g(f(5))) -> 21   g(g(h(5,5))) -> 217      h(5,g(g(5))) -> 517        h(h(5,5),f(5)) -> 556
f(f(g(5))) -> 11   f(h(5,f(5))) -> 57       h(5,f(h(5,5))) -> 556      h(h(5,5),g(5)) -> 559
g(f(g(5))) -> 19   g(h(5,f(5))) -> 111      h(5,g(h(5,5))) -> 5109     h(h(5,5),h(5,5)) -> 5555
f(g(g(5))) -> 18   f(h(5,g(5))) -> 60       h(5,h(5,f(5))) -> 556      h(f(f(5)),5) -> 75
g(g(g(5))) -> 33   g(h(5,g(5))) -> 117      h(5,h(5,g(5))) -> 559      h(g(f(5)),5) -> 115
                   f(h(5,h(5,5))) -> 556    h(5,h(5,h(5,5))) -> 5555   h(f(g(5)),5) -> 105
                   g(h(5,h(5,5))) -> 1109   h(5,h(f(5),5)) -> 565      h(g(g(5)),5) -> 175
                   f(h(f(5),5)) -> 66       h(5,h(g(5),5)) -> 595      h(f(h(5,5)),5) -> 565
                   g(h(f(5),5)) -> 129      h(5,h(h(5,5),5)) -> 5555   h(g(h(5,5)),5) -> 1095
                   f(h(g(5),5)) -> 96       h(f(5),f(5)) -> 66         h(h(5,f(5)),5) -> 565
                   g(h(g(5),5)) -> 189      h(f(5),g(5)) -> 69         h(h(5,g(5)),5) -> 595
                   f(h(h(5,5),5)) -> 556    h(f(5),h(5,5)) -> 655      h(h(5,h(5,5)),5) -> 5555
                   g(h(h(5,5),5)) -> 1109                              h(h(f(5),5),5) -> 655
                                                                       h(h(g(5),5),5) -> 955
                                                                       h(h(h(5,5),5),5) -> 5555
        Reminder: f(x) increments; g(x) doubles then decrements; h(x, y) concatenates
                                                                                              22
```

### Slide 23

```text
A Computational Approach

Try all the small expressions with 3 function calls, then 4 calls, then 5 calls, etc.


f(g(h(f(g(5)),g(f(f(5)))))) -> 2026 has 8 calls
        10           13

f(g(f(f(h(f(g(5)),g(f(5))))))) -> 2026 has 9 calls
f(g(f(h(f(g(5)),f(g(f(5))))))) -> 2026 has 9 calls
f(g(h(f(g(5)),f(f(g(f(5))))))) -> 2026 has 9 calls
         10           13

f(h(f(g(f(f(h(g(5),g(5)))))),5)) -> 2026 has 9 calls
h(f(g(f(f(h(g(5),g(5)))))),f(5)) -> 2026 has 9 calls
                                                                           2026
              202               6
                                                               5➡9➡10➡19➡20
h(f(g(f(g(5)))),f(g(g(f(f(5)))))) -> 2026 has 10 calls
                                                                 5➡6➡7➡13➡25➡26
        20                 26

      Reminder: f(x) increments; g(x) doubles then decrements; h(x, y) concatenates
                                                                                        23
```

### Slide 24

```text
A Computational Approach

Try all the small expressions with 3 function calls, then 4 calls, then 5 calls, etc.
 def f(x):
     return x + 1     Functions
 def g(x):
     return 2 * x - 1
                                                                  def smalls(n):               Generators
                                                                      if n == 0:
 def h(x, y):                                                             yield Number(5)
     return int(str(x) + str(y)) Containers                           else:
                                                                          for operand in smalls(n-1):    Recursion
 class Number:                                                                yield Call(f, [operand])
     def __init__(self, value):
         self.value = value        Classes                                    yield Call(g, [operand])
                                                                                                                     Tree
                                                                          for k in range(n):
    def __str__(self):
                                                                              for first in smalls(k):
                                                                                  for second in smalls(n-k-1):
                                                                                                                  Recursion
        return str(self.value)          Objects                                       if first.value > 0 and second.value > 0:
                                                                                          yield Call(h, [first, second])
    def calls(self):
        return 0
                                                                                                                          Control
                                                                  result = []
 class Call:                                                      for i in range(9):
     """A call expression."""                                         result.extend([e for e in smalls(i) if e.value == 2025])
     def __init__(self, f, operands):
         self.f = f
         self.operands = operands                                                     Mutation
         self.value = f(*[e.value for e in operands])   Sequences
    def __str__(self):
        return f'{self.f.__name__}({",".join(map(str, self.operands))})'   Higher-Order Functions
    def calls(self):
        return 1 + sum(o.calls() for o in self.operands)   Lazy Evaluation             By Midterm 3, you can do this.
                                                                                                                                 24
```


## Source examples

[Python file](../code/upstream/02.py)

```python
# Assignment

def ex():
    """
    >>> pow(2, 10)
    1024
    >>> max = pow
    >>> pow(2, 10)
    1024
    >>> pow = max
    >>> pow(2, 10)
    1024

    >>> def g(y):
    ...     x = 2 * y
    ...     return x + 1
    ... 
    >>> x = 2
    >>> g(x)
    5
    >>> g(3 * x) + 3
    16
    >>> x
    2
    >>> y = 3
    >>> g(y)
    7
    >>> y
    3
    """

# https://pythontutor.com/cp/composingprograms.html#code=def%20g%28y%29%3A%0A%20%20%20%20x%20%3D%202%20*%20y%0A%20%20%20%20return%20x%20%2B%201%0A%20%20%20%20%0Ax%20%3D%202%0Aprint%28g%28x%29%29%0Aprint%28g%283%20*%20x%29%20%2B%203%29%0A&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D

# Name conflicts

from operator import mul

def square(square):
    return mul(square, square)
square(3)

# https://pythontutor.com/cp/composingprograms.html#code=from%20operator%20import%20mul%0Adef%20square%28square%29%3A%0A%20%20%20%20return%20mul%28square,%20square%29%0Aprint%28square%283%29%29&cumulative=true&curInstr=0&mode=display&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D

# Print and None

def triple(x):
    return 3 * x # versus print(x)

def noisy(x):
    """
    >>> noisy(noisy(2) + noisy(3))
    NOISY 2
    NOISY 3
    NOISY 7
    8
    """
    print('NOISY', x)
    return x + 1

# Small expressions

def f(x):
    return x + 1
def g(x):
    return 2 * x - 1
def h(x, y):
    return int(str(x) + str(y))

class Number:
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return str(self.value)

    def calls(self):
        return 0

    def chars(self):
        return 1

class Call:
    """A call expression."""
    def __init__(self, f, operands):
        self.f = f
        self.operands = operands
        self.value = f(*[e.value for e in operands])

    def __str__(self):
        return f'{self.f.__name__}({",".join(map(str, self.operands))})'

    def calls(self):
        return 1 + sum(o.calls() for o in self.operands)

    def chars(self):
        return 3 + sum(o.chars() for o in self.operands) + (len(self.operands) - 1)

def smalls(n):
    if n == 0:
        yield Number(5)
    else:
        for operand in smalls(n-1):
            yield Call(f, [operand])
            yield Call(g, [operand])
        for k in range(n):
            for first in smalls(k):
                for second in smalls(n-k-1):
                    if first.value > 0 and second.value > 0:
                        yield Call(h, [first, second])

def print_smallest():
    result = []
    for i in range(10):
        result.extend([e for e in smalls(i) if e.value == 2026])

    for e in result:
        assert eval(str(e)) == e.value
        print(e, '->', e.value, 'has', e.calls(), 'calls and', e.chars(), 'characters.')

```
