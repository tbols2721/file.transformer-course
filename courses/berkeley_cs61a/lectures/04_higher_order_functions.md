# Lecture 4: Higher-Order Functions

> [from docs] Source: https://cs61a.org/fa26/lectures/04-higher-order-functions/; retrieved 2026-10-06.

## Published lecture page




# Lecture 4 - Higher-Order Functions




Presented
    
    
    on September 2nd, 2026



[Askademia Recording](https://www.askademia.org/compsci61a/fa26/playlists/higher-order-functions)


[YouTube Recording](https://www.youtube.com/watch?v=pveIuZT0GJE&list=PL6BsET-8jgYXvcnnEX7x2_USaYug9xZFv)



## Materials




- [Slides (PDF)](../assets/lectures/04-Higher-Order_Functions.pdf)


- [Code](../code/upstream/04.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/04-Higher-Order_Functions.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Higher-Order Functions
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Evaluating Boolean Expressions

False values in Python:    False, 0, '', None    (more to come)

To evaluate the expression <left> and <right>:
 1. Evaluate the subexpression <left>.
 2. If the result is a false value v, then the expression evaluates to v.
 3. Otherwise, the expression evaluates to the value of the subexpression <right>.

To evaluate the expression <left> or <right>:
 1. Evaluate the subexpression <left>.
 2. If the result is a true value v, then the expression evaluates to v.
 3. Otherwise, the expression evaluates to the value of the subexpression <right>.

To evaluate the expression not <exp>:
 1. Evaluate the subexpression <exp>.
 2. The value is True if the result is a false value, and False otherwise


Python stops evaluating it when it knows the answer (“short circuiting”), and returns
the value of the most recent subexpression it evaluated

                                        (Demo)
                                                                                        3
```

### Slide 4

```text
Designing Functions
```

### Slide 5

```text
Describing Functions

                                                          def square(x):
                                                              """Return x * x.”""



A function's domain is the set of all inputs it might     x is a number
possibly take as arguments.




A function's range is the set of output values it might   square returns a non-
possibly return.                                          negative real number




A pure function's behavior is the relationship it         square returns the
creates between input and output.                         square of x




                                                                                    5
```

### Slide 6

```text
A Guide to Designing Functions

Give each function exactly one job, but make it apply to many related situations


 >>> round(1.23)    >>> round(1.23, 1)      >>> round(1.23, 0)     >>> round(1.23, 5)
 1                  1.2                     1                      1.23




Don’t repeat yourself (DRY):   Implement a process just once, but execute it many times




                                            (Demo)




                                                                                          6
```

### Slide 7

```text
Higher-Order Functions
```

### Slide 8

```text
Values and Expressions

Expressions describe a computation, evaluate to a value

  Call Expression: f()




                               Boolean

Values: 2, 3.14, ’are you a human’, False , func pow...

     Number           String                  Functions are just another
                                                        value!




                                         (Demo)
                                                                           8
```

### Slide 9

```text
return total
Summation Example
           def identity(k):
               return k
                                         Function of a single argument
          def cube(k):                        (not called "term")
              return pow(k, 3)
                                       A formal parameter that will
          def summation(n,       term): be bound to a function
              """Sum the first n terms of a sequence.
              >>> summation(5, cube)
              225
                                The cube function is passed
              """                  as an argument value
              total, k = 0, 1
              while k <= n:
                  total, k = total + term(k), k + 1
              return total
                                         The function bound to term
           0 + 1 + 8 + 27 + 64 + 125
          def pi_term(k):                     gets called here
              return 8 / (k * 4  3) / (k * 4  1)
                                                                         9
```

### Slide 10

```text
Evaluation Procedure Cheat Sheet

                    Parens, e.g., f(x)
Call expressions:
1. Evaluate the operator (function)
2. Evaluate the operands, from left to right (arguments)
3. Apply the function to the arguments

   Calling user defined functions:
       1. Add a local frame, forming a new environment
       2. Bind the function's formal parameters to its arguments in that frame
       3. Execute the body of the function in that new environment


              = sign, e.g., x = 1 + 2
Assignment:
  The expression (right) is evaluated, and its value is assigned to the name (left)


Boolean expressions: and, or, not (see earlier slide for rule)

                                                                                      10
```

### Slide 11

```text
return total
 def identity(k):
 Summation Example, slowly!
     return k
 def cube(k):
     return pow(k, 3)
 def summation(n, term):
     """Sum the first n terms of a sequence.
               >>> summation(5, cube)
               225
               """
               total, k = 0, 1
               while k <= n:
                   total, k = total + term(k), k + 1
               return total

 def pi_term(k):
     return 8 / (k * 4  3) / (k * 4  1)


 # Local function definitions; returning functions

 def make_adder(n):
     """Return a function that takes one argument k and returns k + n.

               >>> add_three = make_adder(3)
               >>> add_three(4)
               7
               """
               def adder(k):
                   return k + n
               return adder
https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   11
 def compose1(f, g):
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
```

### Slide 12

```text
Summation Example, slowly!

                                                                                      Parens, e.g., f(x)
   Call expressions:
   1. Evaluate the operator (function)
   2. Evaluate the operands, from left to right (arguments)
   3. Apply the function to the arguments

                 Calling user defined functions:
                                1. Add a local frame, forming a new environment
                                2. Bind the function's formal parameters to its arguments in that frame
                                3. Execute the body of the function in that new environment


                                                              = sign, e.g., x = 1 + 2
   Assignment:
           The expression (right) is evaluated, and its value is assigned to the name (left)


   Boolean expressions: and, or, not (see earlier slide for rule)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   12
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
```

### Slide 13

```text
Summation Example, slowly!

                                                                                      Parens, e.g., f(x)
   Call expressions:
   1. Evaluate the operator (function)
     hof.py                                                                                                                                                                                                                                                                               Page 2
   2. Evaluate the operands, from left to right (arguments)                                                                                                                                                                                func summation...                                                            5              func cube...
                   return total
   3. Apply the function to the arguments
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k * 4  3) / (k * 4  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   13
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 14

```text
Summation Example, slowly!
    Calling user defined functions:
                  1. Add a local frame, forming a new environment
         2. Bind the function's formal parameters to its
     hof.py arguments in that frame                                                                                                                                                                                                                                                       Page 2
                  3. Execute                                                                                                                                                                                                               func summation...                                                            5              func cube...
                  return totalthe body of the function in that new
                     environment
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k * 4  3) / (k * 4  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   14
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 15

```text
Summation Example, slowly!

                                                                                      Parens, e.g., f(x)
   Call expressions:
   1. Evaluate the operator (function)
     hof.py                                                                                                                                                                                                                                                                               Page 2
   2. Evaluate the operands, from left to right (arguments)                                                                                                                                                                                func summation...                                                            5              func cube...
                   return total
   3. Apply the function to the arguments
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:             1
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k *func
                         4  cube...
                             3) / (k * 14  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   15
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 16

```text
Summation Example, slowly!

                                                                                      Parens, e.g., f(x)
   Call expressions:
   1. Evaluate the operator (function)
     hof.py                                                                                                                                                                                                                                                                               Page 2
   2. Evaluate the operands, from left to right (arguments)                                                                                                                                                                                func summation...                                                                               343
                                                                                                                                                                                                                                                                                                                          5
                   return total
   3. Apply the function to the arguments                                                                                                                                                                                                                                                                                                cube(7)
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
                                                                                                                                                                                                                                                                                                           func cube...                                                  7
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k * 4  3) / (k * 4  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   16
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 17

```text
Summation Example, slowly!
    Calling user defined functions:
                  1. Add a local frame, forming a new environment
         2. Bind the function's formal parameters to its
     hof.py arguments in that frame                                                                                                                                                                                                                                                       Page 2
                  3. Execute                                                                                                                                                                                                               func summation...                                                              5                343
                  return totalthe body of the function in that new
                     environment                                                                                                                                                                                                                                                                                                         cube(7)
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
                                                                                                                                                                                                                                                                                                           func cube...                                                  7
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k * 4  3) / (k * 4  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   17
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 18

```text
Summation Example, slowly!
   Calling user defined functions:
                        Parens, e.g., f(x)
  Call 1.
        expressions:
          Add a local frame, forming a new environment
  1. Evaluate   thefunction's
       2. Bind the  operator (function)
                              formal parameters to its
  2.      arguments
      Evaluate
   hof.py       the in that frame
                    operands, from left to right (arguments)                                                                                                                                                                                                                              Page 2
      3. Execute  the bodyto
                           ofthe
                              thearguments
                                  function in that new                                                                                                                                                                                     func summation...                                                              5                343
  3. Apply
      returnthe  function
             total
         environment                                                                                                                                                                                                                                                                                                                     cube(7)
     def identity(k):
         return k
     def cube(k):
         return pow(k, 3)
                                                                                                                                                                                                                                                                                                           func cube...                                                  7
     def summation(n, term):
         """Sum the first n terms of a sequence.
                   >>> summation(5, cube)
                   225
                   """
                   total, k = 0, 1
                   while k <= n:
                       total, k = total + term(k), k + 1
                   return total

     def pi_term(k):
         return 8 / (k * 4 343
                             3) / (k * 14  1)

https://pythontutor.com/cp/composingprograms.html#code=def%20cube%28k%29%3A%0A%20%20%20%20return%20pow%28k,%203%29%0A%20%20%20%20%0Adef%20summation%28n,%20term%29%3A%0A%20%20%20%20%22%22%22Sum%20the%20first%20n%20terms%20of%20a%20sequence.%0A%20%20%20%20%0A%20%20%20%20%3E%3E%3E%20summation%285,%20cube%29%0A%20%20%20%20225%0A%20%20%20%20%22%22%22%0A%20%20%20%20total,
                                                                                                                                                                                                                                                                                                                                                                                   18
%20k%20%3D%200,%201%0A%20%20%20%20while%20k%20%3C%3D%20n%3A%0A%20%20%20%20%20%20%20%20total,%20k%20%3D%20total%20%2B%20term%28k%29,%20k%20%2B%201%0A%20%20%20%20return%20total&cumulative=true&mode=edit&origin=composingprograms.js&py=3&rawInputLstJSON=%5B%5D
     # Local function definitions; returning functions
```

### Slide 19

```text
Program Design




                      Modularity

                      Abstraction

                 Separation of Concerns




                                          19
```

### Slide 20

```text
Modularity, Abstraction, and Separation of Concerns

                                                         Abstraction: I only
                               I put it in the mailbox   provide the address

                               Postal worker collects it, brings it to a distribution center

                               Truck carries letter from distribution center to airport
    Grandma Hanson
    …                          Letter goes on an airplane from SFO to Columbia Metro Airport

    Columbia, South Carolina
                               Truck carriers letter from airport to Columbia post office

                               Postal worker drives letter to Grandma’s house


Modularity: Pilot pilots the
          airplane
                                       Separation of Concerns: Postal worker
                                        does not know how to pilot airplane

                                                                                            20
```

### Slide 21

```text
Modularity, Abstraction, and Separation of Concerns

                                                      Abstraction: Go get the
                            curl https://cs61a.org     data at this address


    Modularity: How do we break
    this into different pieces?


               Where is the computer located that has this data?
                               How do we get there?
                      How do we send this text over a wire?
                  How do we share that wire with other users?




                                                                                21
```

### Slide 22

```text
Twenty-One Rules

Two players alternate turns, on which they can add 1, 2, or 3 to the current total

The total starts at 0

The game end whenever the total is 21 or more

The last player to add to the total loses

                                            (Demo)




                                                                                     22
```

### Slide 23

```text
Functions within other functions




                                   (Demo)




                                            23
```


## Source examples

[Python file](../code/upstream/04.py)

```python
def get_name(first_name, last_name):
    """
    >>> first_name = 'Kay'
    >>> first_name and True
    True
    >>> get_name("", "Ousterhout")
    'Ousterhout'
    """
    if first_name != "":
        return first_name
    else:
        return last_name


def same_length(a, b):
    """
    Return whether a and b have the same number of digits.

    >>> same_length(4, 8)
    True
    >>> same_length(100, 657)
    True
    >>> same_length(4, 100)
    False
    """
    a_digits = 0
    while a > 0:
        a_digits = a_digits + 1
        a = a // 10

    b_digits = 0
    while b > 0:
        b_digits = b_digits + 1
        b = b // 10

    return a_digits == b_digits


def cube(k):
    return pow(k, 3)


def summation(n, term):
    """Sum the first n terms of a sequence.

    >>> summation(5, cube)
    225
    """
    total, k = 0, 1
    while k <= n:
        total, k = total + term(k), k + 1
    return total


def simple_strategy(score):
    if score < 15:
        return 3
    return 2


def interactive_strategy(score):
    print("Current score", score, "What do you want to play (1-3)?")
    next_play = int(input())
    return next_play


def make_heckling_strategy(strategy, heckle):
    def heckling_strategy(s):
        print(heckle)
        return strategy(s)

    return heckling_strategy


def play(strategy0, strategy1):
    current_score = 0
    player0 = 0
    player1 = 1
    current_player = player0
    while current_score < 21:
        if current_player == player0:
            # Do player 0's turn
            current_score = current_score + strategy0(current_score)
            current_player = player1
        else:
            # Do player 1's turn
            current_score = current_score + strategy1(current_score)
            current_player = player0
    # Current score has reached 21
    print("Player", current_player, "wins the game")


play(
    make_heckling_strategy(simple_strategy, "you're going down!"),
    make_heckling_strategy(simple_strategy, "thanks for playing with me!"),
)

```
