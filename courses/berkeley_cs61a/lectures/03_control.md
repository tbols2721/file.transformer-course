# Lecture 3: Control

> [from docs] Source: https://cs61a.org/fa26/lectures/03-control/; retrieved 2026-10-06.

## Published lecture page




# Lecture 3 - Control




Presented
    
    
    on August 31st, 2026



[Askademia Recording](https://www.askademia.org/compsci61a/fa26/playlists/control)


[YouTube Recording](https://www.youtube.com/watch?v=IPec2A7j2bY&list=PL6BsET-8jgYVCz97Y75GRXSWbb4sTpDIR)



## Materials




- [Slides (PDF)](../assets/lectures/03-Control.pdf)


- [Code](../code/upstream/03.py)




## Slides: text outline

> [addition] PDF text extracted in page order; layout and figures require the [original PDF](../assets/lectures/03-Control.pdf). Code indentation follows PDF extraction and is not runnable evidence.

### Slide 1

```text
Control
```

### Slide 2

```text
Announcements
```

### Slide 3

```text
Print and None


     (Demo)
```

### Slide 4

```text
Example: Printing and Returning
  def f(x):
      return x + 1
  How are the following functions different?


              (A)               (B)                  (C)                     (D)
          def h(x):       def h(x):            def h(x):                def h(x):
              f(x)            print(f(x))          return print(f(x))       return f(x)
 h(3)


Prints     (nothing)             4                    4                   (nothing)




Returns       None             None                  None                    4

                                                 Return value of
 Default return value   Default return value
                                                   print(f(x))
                                                                                          4
```

### Slide 5

```text
Example: Print Then Return

Implement a function h(x) that first prints, then returns, the value of f(x).

      def h(x):                         def h(x):                  def h(x):
          return print(f(x))                print(f(x))                y = f(x)
                                            return f(x)                print(y)
                                                                       return y

                   (A)                         (B)                      (C)
                                                                     pollev.com/denero
What's a function f for which implementations (B) and (C) would have different behavior?


                                            >>> h(2)                 >>> h(2)
      ...      print(...):                  ...                      ...
                                None

            Non-pure function has
                side effects!
            Happen twice for (C)           (Demo)
                                                                                           5
```

### Slide 6

```text
Control
```

### Slide 7

```text
Conditional Statements

Conditional statements (often called "If" Statements) contain statements that may or may
not be evaluated.
                                                      x=10         x=1        x=-1

if x > 2:
    print('big')         Two separate (unrelated)   big
                                                                positive
if x > 0:                conditional statements     positive
    print('positive')

if x > 2:                One statement with two
    print('big')         clauses: if and elif
                                                    big         less big
elif x > 0:              Only one body can ever
    print(‘less big’)    be executed

if x > 2:
                         One statement with three
    print('big')
                         clauses: if, elif, else
elif x > 0:                                         big         less big    not pos
    print(‘less big')    Only one body can ever
else:                    be executed
    print(‘not pos')
                                                                                           7
```

### Slide 8

```text
Boolean Values and Expressions

                                      Values that evaluate to
False values: False, 0, None, ‘’
                                     false in a boolean context



Comparison operators: >, <, >=, <=, ==, !=




Boolean operators: or, and, not




                                             (Demo)
                                                                  George Boole




                                                                                 8
```

### Slide 9

```text
While Statements

While statements contain statements that are repeated as long as some condition is true.

Important considerations:

• How many separate names are needed and what do they mean?

• The while condition must eventually become a false value for the statement to end
  (unless there is a return statement inside the while body).

• Once the while condition is evaluated, the entire body is executed.



 Names and their initial values
                                                         The while condition is evaluated
                                                              before each iteration

   A name that appears in the while
        condition is changing
                                                              Executed even when is set to 3


                                                                                               9
```

### Slide 10

```text
Example: Prime Factorization
```

### Slide 11

```text
Prime Factorization

Each positive integer n has a set of prime factors: primes whose product is n

...
8 = 2 * 2 * 2
9 = 3 * 3
10 = 2 * 5
11 = 11
12 = 2 * 2 * 3
...

How can we determine whether a number is divisible by another?

One approach: Find the smallest prime factor of n, then divide by it



                      858   = 2 * 429   = 2 * 3 * 143   = 2 * 3 * 11 * 13


                                            (Demo)

                                                                                11
```


## Source examples

[Python file](../code/upstream/03.py)

```python
# Print and None

def triple(x):
    return 3 * x # versus print(3 * x)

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

def h(x):
    """
    >>> h(2)
    3
    3
    >>> f = print
    """
    y = f(x)
    print(y)
    return y

# Prime factorization

def prime_factors(n):
    """Print the prime factors of positive integer n
       in non-decreasing order.

    >>> prime_factors(8)
    2
    2
    2
    >>> prime_factors(9)
    3
    3
    >>> prime_factors(10)
    2
    5
    >>> prime_factors(11)
    11
    >>> prime_factors(12)
    2
    2
    3
    >>> prime_factors(858)
    2
    3
    11
    13
    """
    while n > 1:
        k = smallest_factor(n)
        print(k)
        n = n // k

def smallest_factor(n):
    """Return the smallest factor of n greater than 1."""
    k = 2
    while n % k != 0:
        k = k + 1
    return k


```
