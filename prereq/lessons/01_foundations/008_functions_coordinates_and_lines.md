# Functions coordinates and straight lines

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Every program marked with a `run` comment was run to produce the output shown under it. Type each one into a file, predict its output on paper, then run it yourself.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

The Python in this layer uses the words that the step-by-step layer of [lesson 007](007_expressions_equations_and_inequalities.md) introduced: assignment (`x = 4`), lists, `for` loops, `if`, `def` and `return`, `try` and `except`, and the packages NumPy and SymPy. Each is recalled in one line where it is used again, and new words are explained where they first appear.

A function connects an input to a well defined output. A model prediction, a loss, and a training schedule will all be functions. Coordinates and straight lines give a first way to see and calculate these relationships.

## Prerequisites

[Lesson 007](007_expressions_equations_and_inequalities.md). You should be able to substitute a value, solve a linear equation, and distinguish a formula's algebraic domain from its contextual domain.

## Learning goals

Read function notation, identify domain and range, calculate coordinates, derive slope and intercept, fit a line through two distinct horizontal positions, compose simple functions, and distinguish interpolation from extrapolation.

## A function is a rule with one output per input

A **function** assigns exactly one output to each input in its domain. Write `f(x)` for the output of f at input x. The parentheses indicate input, not multiplication. For `f(x) = 2x + 1`, `f(3) = 7`.

The **domain** contains the allowed inputs. The **range** contains the outputs actually produced. If the domain of `f(x) = x^2` is all real numbers, its range is the nonnegative real numbers. If the domain is restricted to `{0, 1, 2}`, its range is `{0, 1, 4}`. Curly braces here list a set, an unordered collection of distinct elements.

Different inputs may have the same output: squaring positive two and negative two gives four. That still defines a function. A rule assigning both positive and negative square roots as alternative outputs to one positive input is not a single valued real function unless you select a branch or specify a different output object. The square root function selects the nonnegative root.

An **inverse function** reverses a function on a suitable domain. `f(x) = 2x + 1` has inverse `f^(-1)(y) = (y - 1)/2`, since solving `y = 2x + 1` gives that expression for x. Here the superscript minus one denotes an inverse function, not a reciprocal. Squaring over all real inputs has no inverse function because the output alone cannot distinguish the positive input from the negative one. Restricting the input domain to nonnegative values resolves this ambiguity.

### Step by step: what a function is, its domain and range, and its inverse

A **branch** chooses one of the possible inverse solutions, as in lesson 006: the square-root function chooses the nonnegative root. At input 4 it returns 2, not both 2 and −2.

This section has five ideas: (1) the definition of a function, (2) the notation `f(x)`, (3) domain and range, (4) "two inputs may share an output, but one input may not have two outputs", (5) the inverse function.

**Say it aloud.**

- `f(x)`: "f of x". By meaning: "the output of the function f at the input x".
- `f(x) = 2x + 1`: "f of x equals two x plus one". By meaning: "f is the rule that doubles its input and then adds one". The letter x here is a placeholder for whatever input is given; `f(t) = 2t + 1` defines the same function.
- `f(3) = 7`: "f of three equals seven". By meaning: "f sends the input three to the output seven".
- `{0, 1, 4}`: "the set containing zero, one and four".
- `f^(-1)(y)`: "f inverse of y". By meaning: "the input that f sends to y".
- How NOT to say it: `f(x)` is not "f times x". And `f^(-1)` is not "f to the power negative one" and not "one over f". In lesson 006, `a^(-1)` for a number a meant the reciprocal `1/a`. For a function, the same raised −1 means "the function that undoes f". The context (is the base a number or a function name?) tells you which.

**How to think about it.**

1. *What kind of object is a function?* A rule together with a set of allowed inputs. It is not a number and not a single formula. The formula `2x + 1` is one way to describe a rule; a table, a list of pairs or a program can describe a rule too.
2. *What is the test for "is this a function"?* Take any allowed input. Is there exactly one output for it? If yes for every allowed input, it is a function. "Exactly one" has two halves: at least one (every allowed input gets an output) and at most one (no input gets two).
3. *What are f, x and f(x)?* Three different things. f is the function (the whole rule). x is an input (a number). `f(x)` is an output (a number). People often say "the function f(x)"; it is common shorthand, but keep the three apart in your head.
4. *What is fixed and what varies?* The rule is fixed. The input varies over the domain. The output follows from the input.
5. *What is the domain, and who chooses it?* The domain is part of the definition, chosen by whoever defines the function. If only a formula is given, the usual convention is "every real number for which the formula makes sense" (lesson 007 called this the algebraic domain). The same formula with a different domain is a different function.
6. *What is the range?* The set of outputs that are really produced when the input runs over the whole domain. To find it, ask "which values can come out?" It depends on the domain: `x^2` on all real numbers has range "every real number that is zero or more"; `x^2` on `{0, 1, 2}` has range `{0, 1, 4}`.
7. *What is allowed and what is not?* Allowed: two different inputs with the same output (`(−2)^2 = 2^2 = 4`). Not allowed: one input with two different outputs ("the square roots of 4 are 2 and −2" is not a function of the input 4 until you choose one of them).
8. *When can a function be undone?* When no output is shared by two inputs. Then each output points back to exactly one input, and "go back" is itself a function: the inverse. If an output is shared (squaring: 4 comes from 2 and from −2), going back is ambiguous, and there is no inverse function unless the domain is cut down.
9. *What is a smallest example with at least one input?* The function with domain `{1}` and rule `f(1) = 5`: one input, one output. Its range is `{5}` and its inverse sends 5 back to 1.

**By hand, every step.** Evaluate `f(3)` for `f(x) = 2x + 1`.

1. Write the rule with the placeholder: `f(x) = 2 × x + 1`.
2. Replace every x by 3, on both sides: `f(3) = 2 × (3) + 1`. (Substitution, lesson 007.)
3. Multiply first: `2 × 3 = 6`.
4. Add: `6 + 1 = 7`. So `f(3) = 7`.

Check by a different route: f doubles and adds one. Double 3 is 6; one more is 7.

Find the range of `g(x) = x^2` on the domain `{0, 1, 2}`.

1. List the outputs, one per input: `g(0) = 0 × 0 = 0`; `g(1) = 1 × 1 = 1`; `g(2) = 2 × 2 = 4`.
2. Collect the outputs into a set: `{0, 1, 4}`.

Find the range of `g(x) = x^2` on the domain `{−2, −1, 0, 1, 2}`.

1. Outputs: `g(−2) = 4`, `g(−1) = 1`, `g(0) = 0`, `g(1) = 1`, `g(2) = 4`.
2. Collect into a set. A set lists each member once, so the two 4s count once and the two 1s count once: `{0, 1, 4}`.

Five inputs gave three outputs. That is allowed: g is still a function, because each input had exactly one output.

Why is the range of `x^2` on all real numbers "every real number that is zero or more"? Two things must be shown.

1. No output is negative. A positive number times itself is positive; a negative number times itself is positive (lesson 003); zero times zero is zero. So every output is zero or more.
2. Every number that is zero or more is an output. Take any `y ≥ 0`. Its square root `√y` is a real number (lesson 006), and `(√y)^2 = y`. So y is the output at the input `√y`.

Find the inverse of `f(x) = 2x + 1`.

1. Name the output: `y = 2x + 1`. The question is: given y, which x produced it?
2. Subtract 1 from both sides: `y − 1 = 2x`. (Reversible.)
3. Divide both sides by 2: `(y − 1)/2 = x`. (2 is not zero.)
4. So the input is `x = (y − 1)/2`, and it is the only one, because each step was reversible. The inverse is `f^(-1)(y) = (y − 1)/2`.

Check by feeding the output of one rule into the other, in both orders. Later in this lesson this is called **composition**. Start with the input 3: `f(3) = 7`, then `f^(-1)(7) = (7 − 1)/2 = 6/2 = 3`. Back at 3. Start with the output 10: `f^(-1)(10) = (10 − 1)/2 = 9/2`, then `f(9/2) = 2 × 9/2 + 1 = 9 + 1 = 10`. Back at 10.

Read `f^(-1)(f(x))` from the inside out: apply f to x first, then apply the inverse to that output. Check with symbols: `f^(-1)(f(x)) = ((2x + 1) − 1)/2 = 2x/2 = x`.

Why squaring on all real numbers has no inverse function: solve `y = x^2` for x at `y = 4`. Both `x = 2` and `x = −2` work. One output, two candidate inputs: "the input that produced 4" is not a single number. On the domain "x ≥ 0" only `x = 2` remains, and the inverse there is the square root function, which lesson 006 defined as the nonnegative root.

**In Python, line by line.** Plain Python (standard library only).

<!-- run:008-01 -->
```python
def f(x):
    return 2 * x + 1


print("f(3) =", f(3))
print("f(-2) =", f(-2))
print("f is a", type(f).__name__, "and f(3) is an", type(f(3)).__name__)

domain = [0, 1, 2]
outputs = [x ** 2 for x in domain]
print("outputs in order:", outputs, "| range as a set:", sorted(set(outputs)))

domain = [-2, -1, 0, 1, 2]
outputs = [x ** 2 for x in domain]
print("outputs in order:", outputs, "| range as a set:", sorted(set(outputs)))
```

<!-- out:008-01 -->
```text
f(3) = 7
f(-2) = -3
f is a function and f(3) is an int
outputs in order: [0, 1, 4] | range as a set: [0, 1, 4]
outputs in order: [4, 1, 0, 1, 4] | range as a set: [0, 1, 4]
```

Line by line:

- `def f(x):` defines a function named `f` with one **parameter** `x` (lesson 007's layer introduced `def`). The indented `return 2 * x + 1` is the rule. Say: "define f of x: return two x plus one".
- `f(3)` **calls** the function: Python assigns 3 to the parameter x, evaluates `2 * 3 + 1`, and the call has the value 7. The 3 in the call is the **argument**. This matches the mathematical reading "f of three".
- `type(f).__name__` and `type(f(3)).__name__` print the kinds of the two objects: `f` is a `function` and `f(3)` is an `int` (a whole number). This is point 3 of the thinking list in code: the rule and its output are different kinds of thing.
- `[x ** 2 for x in domain]` builds the list of outputs, one per input, in order.
- `set(outputs)` turns the list into a Python **set**, which keeps each value once. `sorted(...)` returns the members in increasing order as a list, so that the printed order is always the same.

Read the output: for the domain `[0, 1, 2]` the outputs are `[0, 1, 4]` and the range is the same three numbers. For the five-input domain the outputs are `[4, 1, 0, 1, 4]`, with repeats, and the range is still `[0, 1, 4]`.

The second program tests the "exactly one output" rule on rules given as lists of pairs, and checks the inverse.

<!-- run:008-02 -->
```python
from fractions import Fraction
import math


def is_function(pairs):
    """True if no input appears with two different outputs."""
    seen = []
    for x, y in pairs:
        for x_old, y_old in seen:
            if x == x_old and y != y_old:
                return False
        seen.append((x, y))
    return True


squares = [(-2, 4), (-1, 1), (0, 0), (1, 1), (2, 4)]
both_roots = [(4, 2), (4, -2), (1, 1), (1, -1)]
print("squares is a function:", is_function(squares))
print("both_roots is a function:", is_function(both_roots))


def f(x):
    return 2 * x + 1


def f_inverse(y):
    return Fraction(y - 1, 2)


for x in [3, 0, -5]:
    print("x =", x, "| f(x) =", f(x), "| f_inverse(f(x)) =", f_inverse(f(x)))
print("f(f_inverse(10)) =", f(f_inverse(10)))
print("reciprocal 1/f(3) =", Fraction(1, f(3)), "| inverse f_inverse(3) =", f_inverse(3))
print("(-2)**2 == 2**2:", (-2) ** 2 == 2 ** 2, "| math.sqrt(4) =", math.sqrt(4))
```

<!-- out:008-02 -->
```text
squares is a function: True
both_roots is a function: False
x = 3 | f(x) = 7 | f_inverse(f(x)) = 3
x = 0 | f(x) = 1 | f_inverse(f(x)) = 0
x = -5 | f(x) = -9 | f_inverse(f(x)) = -5
f(f_inverse(10)) = 10
reciprocal 1/f(3) = 1/7 | inverse f_inverse(3) = 1
(-2)**2 == 2**2: True | math.sqrt(4) = 2.0
```

Line by line:

- `is_function(pairs)` takes a list of `(input, output)` pairs. Each pair is a tuple (lesson 007's layer).
- `seen = []` starts an empty list of the pairs already examined.
- `for x, y in pairs:` takes one pair at a time and assigns its two parts to `x` and `y`.
- The inner loop compares the current pair with every earlier pair. `x == x_old and y != y_old` is `True` when the same input appears with a different output. `and` is `True` only when both comparisons are `True`. In that case the function returns `False` at once.
- If no conflict is found, the pair is appended to `seen`, and after the last pair the function returns `True`.
- `squares` holds the five pairs of the squaring rule; `both_roots` gives the input 4 two outputs and the input 1 two outputs.
- `f_inverse(y)` returns the exact fraction `(y − 1)/2`. Here and in the later exact-fraction helpers, use integers or `Fraction` values as inputs: for example `Fraction(1, 2)`, not `0.5`. The two-argument form `Fraction(numerator, denominator)` requires rational-number objects; Python floats do not meet that input contract.
- The loop checks `f_inverse(f(x))` for three inputs: each returns the starting x.
- The next line checks the other order at the output 10.
- The line after that prints the reciprocal of `f(3)`, which is `1/7`, beside `f_inverse(3)`, which is 1. They are different numbers: the inverse function is not the reciprocal.
- The last line shows why squaring cannot be undone on all real numbers: −2 and 2 have the same square, and `math.sqrt(4)` returns only the nonnegative root, `2.0` (a float, a binary floating-point number displayed here in decimal).

**Picture.**

![Two mapping diagrams. Left: inputs minus two, minus one, zero, one, two in circles, each with one arrow to an output box four, one or zero; two arrows arrive at four and two at one. Right: the inputs four and one each have two arrows, one solid and one dashed, to the outputs two and minus two, and one and minus one.](../../figures/008_mapping_diagram.png)

Look at the left panel first and count the arrows that LEAVE each circle: always one. That is the definition of a function. Then count the arrows that ARRIVE at each box: two at 4, two at 1, one at 0. Arriving arrows may be many; it does not matter for being a function. It matters for the inverse: to go back from the box 4 you would have to choose between two circles, so squaring on this domain has no inverse function. In the right panel two arrows leave the circle 4 (one solid, one dashed): one input with two outputs. That rule is not a function. Circles are inputs, squares are outputs.

**Common mistake.** Reading `f(3)` as multiplication, or `f^(-1)` as a reciprocal. In Python the first mistake shows up when a name that holds a number is "called".

<!-- run:008-03 -->
```python
f = 2
try:
    print(f(3))
except TypeError as e:
    print(type(e).__name__, "-", e)

print("multiplication needs the sign:", f * 3)


def g(x):
    return 2 * x + 1


print("the function applied to 3:", g(3))
print("1 / g(3) =", 1 / g(3), "| the input that g sends to 3:", (3 - 1) / 2)
```

<!-- out:008-03 -->
```text
TypeError - 'int' object is not callable
multiplication needs the sign: 6
the function applied to 3: 7
1 / g(3) = 0.14285714285714285 | the input that g sends to 3: 1.0
```

When `f` is the number 2, `f(3)` is not `2 × 3`. Python reports `TypeError - 'int' object is not callable`: parentheses after a name mean "call this as a function", and a whole number cannot be called. How to notice: the word "callable" in the message. The repair: write `f * 3` for multiplication, and keep function names for functions. The last line shows the second confusion with numbers: `1 / g(3)` is about 0.143 (one seventh), while the inverse of g at 3 is 1.0, because `g(1) = 3`.

**Why a researcher cares.** The neural-network examples here are **deterministic**: with their parameters (weights and biases) and other internal state fixed, the same input gives the same output. A program that makes fresh random choices also depends on those choices. For example, **dropout** randomly sets some internal values to zero during training; fixing the weights alone does not fix its output. The smallest piece of our deterministic examples is one neuron. In this repository, [code/03_affine_examples.py](../../../code/03_affine_examples.py), lines 11 to 13, defines `neuron(x, w, b)`, which returns the score `np.dot(x, w) + b` and the score passed through a second function, `relu`. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.1, computes it by hand. The domain question is practical: a model is trained on inputs from some set, and a question about its behaviour outside that set is a question about a part of the domain that the training never examined. The inverse question is practical too: many functions in a network send different inputs to the same output (the `relu` function sends every negative number to 0), so the input cannot be recovered from the output. Information is lost at that step, in exactly the sense of "squaring has no inverse".

## Coordinates and graphs

A coordinate pair `(x, y)` locates a point. The horizontal axis is the x axis, and the vertical axis is the y axis. Their intersection is the **origin**, `(0, 0)`. Positive x points right; positive y points upward. The order is meaningful: `(2, 5)` and `(5, 2)` are different points.

To plot `(-2, -3)`, start at the origin, move two units left along the horizontal direction, then three units down. To plot `(2, -1)`, move two units right, then one down. The grid below uses one unit per column and row; A is `(-2, -3)` and B is `(2, -1)`:

```text
                    y
                    ↑
  2       ·    ·    |    ·    ·
  1       ·    ·    |    ·    ·
  0       ──────── (0,0) ─────────→ x
 -1       ·    ·    |    ·    B
 -2       ·    ·    |    ·    ·
 -3       A    ·    |    ·    ·
         -2   -1    0    1    2
```

A **graph** of a function is the collection of points `(x, f(x))` for allowed x. For `f(x) = 2x + 1`, a few points are:

| x | f(x) |
| --- | --- |
| -2 | -3 |
| -1 | -1 |
| 0 | 1 |
| 1 | 3 |
| 2 | 5 |

Draw axes on paper, label the scale, mark these points, and connect them with a straight line if the domain includes all the intermediate real x values. If x is a discrete count, the allowed points are discrete; connecting them is a visual aid or an extension of the model, not proof that fractional counts exist.

A graph needs units and scale. Changing the vertical scale can make an unchanged relationship appear steeper or flatter. Read axis labels before interpreting visual impressions.

### Step by step: coordinate pairs, plotting a point, and the graph of a function

**Say it aloud.**

- `(x, y)`: "the ordered pair x, y", or "the point x comma y". By meaning: "the point reached from the origin by moving x along the horizontal direction and y along the vertical direction".
- `(−2, −3)`: "the point negative two, negative three". By meaning: "two to the left and three down".
- `(0, 0)`: "the origin".
- `(x, f(x))`: "the point with horizontal coordinate x and vertical coordinate f of x". By meaning: "the point that sits above (or below) the input x at the height of its output".
- "The graph of f": the whole set of such points, one for each allowed x.
- How NOT to say it: do not read `(2, 5)` as "two point five" or as an interval "from two to five". Lesson 007 used `(a, b)` for an open interval; here the same symbols mean a point. The context tells you: a point has a horizontal and a vertical coordinate; an interval is a stretch of one number line.

**How to think about it.**

1. *What kind of object is `(2, 5)`?* An **ordered pair**: two numbers with a first and a second. "Ordered" means that the positions matter. Swapping unequal entries changes the pair: `(2, 5)` and `(5, 2)` are different points. Swapping equal entries leaves the pair unchanged: `(2, 2)` stays `(2, 2)`. Compare a set, where order does not matter: `{2, 5}` and `{5, 2}` are the same set.
2. *What does each number do?* The first, the **x-coordinate**, says how far to move horizontally from the origin: right if positive, left if negative. The second, the **y-coordinate**, says how far to move vertically: up if positive, down if negative.
3. *What are the axes?* Two number lines that cross at their zeros, at a right angle. The horizontal one is the x-axis; the vertical one is the y-axis. Each is the number line of lesson 003; the plane is what you get from two of them.
4. *What kind of object is a graph?* A set of points. For a function f it is the set of all `(x, f(x))` with x in the domain. It is a picture of the whole rule at once: every input and its output.
5. *How does "exactly one output" look on a graph?* Above each input x there is exactly one point of the graph. So a vertical line drawn through any allowed x meets the graph exactly once. If some vertical line meets a drawn curve twice, the curve is not the graph of a function of x.
6. *What is the difference between the table and the graph?* The table lists a few points. The graph (for a domain of all real numbers) has a point for every real x, infinitely many. Joining the table's points with a line is a claim about all the inputs in between; it is justified when you know the rule (here `2x + 1`) and the domain includes those inputs.
7. *What would mislead me?* The scale. The same points drawn with a stretched or squeezed axis look steeper or flatter. Read the numbers on the axes before judging steepness. The next section's picture shows this.
8. *What is it NOT saying?* A graph of a few measured points does not say what happens between or beyond them. That is the subject of the section on interpolation.

**By hand, every step.** Plot `A = (−2, −3)`.

1. Put the pencil on the origin `(0, 0)`.
2. Read the first coordinate: −2. Negative means left. Move 2 units to the left along the x-axis. The pencil is at `(−2, 0)`.
3. Read the second coordinate: −3. Negative means down. Move 3 units straight down. The pencil is at `(−2, −3)`.
4. Mark the point and label it A.

Plot `B = (2, −1)`.

1. Start at the origin.
2. First coordinate 2: move 2 units right, to `(2, 0)`.
3. Second coordinate −1: move 1 unit down, to `(2, −1)`.
4. Mark and label B.

Check by reading back: from A, drop a vertical line to the x-axis; it meets the axis at −2. Draw a horizontal line to the y-axis; it meets it at −3. So A is `(−2, −3)`. Reading a point is plotting in reverse.

Build the table for `f(x) = 2x + 1`, one row at a time.

1. `x = −2`: `2 × (−2) + 1 = −4 + 1 = −3`. Point `(−2, −3)`.
2. `x = −1`: `2 × (−1) + 1 = −2 + 1 = −1`. Point `(−1, −1)`.
3. `x = 0`: `2 × 0 + 1 = 0 + 1 = 1`. Point `(0, 1)`.
4. `x = 1`: `2 × 1 + 1 = 3`. Point `(1, 3)`.
5. `x = 2`: `2 × 2 + 1 = 5`. Point `(2, 5)`.

Check by a different route: from each row to the next, x rises by 1, and the output should rise by the coefficient 2 (lesson 007). The outputs are −3, −1, 1, 3, 5: each is 2 more than the one before. The table is consistent.

Notice that the first row is the point A from the lesson's grid: `(−2, −3)` lies on the graph of f. The point B, `(2, −1)`, does not: `f(2) = 5`, not −1. To test whether a point `(p, q)` lies on the graph of f, compute `f(p)` and compare it with q.

**In Python, line by line.** First plain Python.

<!-- run:008-04 -->
```python
print("(2, 5) == (5, 2):", (2, 5) == (5, 2))
print("{2, 5} == {5, 2}:", {2, 5} == {5, 2})


def describe(point):
    x, y = point
    horizontal = "stay" if x == 0 else (str(abs(x)) + (" right" if x > 0 else " left"))
    vertical = "stay" if y == 0 else (str(abs(y)) + (" up" if y > 0 else " down"))
    return horizontal + ", then " + vertical


for name, point in [("A", (-2, -3)), ("B", (2, -1)), ("origin", (0, 0)), ("C", (0, 4))]:
    print(name, point, ":", describe(point))


def f(x):
    return 2 * x + 1


table = [(x, f(x)) for x in [-2, -1, 0, 1, 2]]
print(table)
for p, q in [(-2, -3), (2, -1)]:
    print("is", (p, q), "on the graph of f?", f(p) == q)
```

<!-- out:008-04 -->
```text
(2, 5) == (5, 2): False
{2, 5} == {5, 2}: True
A (-2, -3) : 2 left, then 3 down
B (2, -1) : 2 right, then 1 down
origin (0, 0) : stay, then stay
C (0, 4) : stay, then 4 up
[(-2, -3), (-1, -1), (0, 1), (1, 3), (2, 5)]
is (-2, -3) on the graph of f? True
is (2, -1) on the graph of f? False
```

Line by line:

- `(2, 5) == (5, 2)` compares two tuples. Python tuples are ordered, like coordinate pairs, so the result is `False`.
- `{2, 5} == {5, 2}` compares two sets. Sets ignore order, so the result is `True`.
- `x, y = point` unpacks the pair into two names.
- `"stay" if x == 0 else (...)` is a **conditional expression**: it has the first value when the condition is true and the value after `else` otherwise. Here it chooses the words for the horizontal move. `abs(x)` is the absolute value, the size of the move without its sign; `str` turns it into text.
- The loop prints the moves for four points. The pair `("A", (-2, -3))` is a tuple holding a name and a point.
- `table = [(x, f(x)) for x in [...]]` builds the list of points `(x, f(x))`: the table of the lesson as a list of pairs.
- The last loop tests whether A and B lie on the graph: compute `f(p)` and compare with q.

Now the same table with NumPy, which works on all the inputs at once.

<!-- run:008-05 -->
```python
import numpy as np

xs = np.array([-2, -1, 0, 1, 2])
ys = 2 * xs + 1
print("xs:", xs)
print("ys:", ys)
print("steps in y:", np.diff(ys))
print("first point:", (int(xs[0]), int(ys[0])), "| last point:", (int(xs[-1]), int(ys[-1])))
```

<!-- out:008-05 -->
```text
xs: [-2 -1  0  1  2]
ys: [-3 -1  1  3  5]
steps in y: [2 2 2 2]
first point: (-2, -3) | last point: (2, 5)
```

Line by line:

- `xs = np.array([...])` makes a NumPy array from a list (lesson 007's layer introduced arrays).
- `ys = 2 * xs + 1` applies the rule to every entry at once. `ys` is a new array of the same length. This one line is the whole table.
- `np.diff(ys)` gives the differences between neighbouring entries: `ys[1] - ys[0]`, `ys[2] - ys[1]`, and so on. All are 2. Here `xs` also increases by a constant 1 each time, so y rises by 2 for each 1-unit step in x. This constant change per unit input is the **slope**, `2/1 = 2`, which the next section develops. The points fall on a straight line. Equal output steps alone would not show that if the input steps differed.
- `xs[0]` is the first entry (Python counts positions from 0) and `xs[-1]` is the last. `int(...)` turns a NumPy number into a plain Python whole number, so that it prints as `-2` and not in NumPy's own form.

Plotting libraries take exactly these two arrays: the horizontal coordinates and the vertical coordinates, in matching order. The companion notebook draws them.

**Picture.**

![Two panels. Left: a coordinate grid with the origin marked; a solid arrow goes two left and then three down to a square labelled A at minus two, minus three; a dashed arrow goes two right and one down to a triangle labelled B at two, minus one; diamonds mark the different points two, five and five, two. Right: the line of f of x equals two x plus one with five round markers at the table's points.](../../figures/008_points_and_line.png)

Look at the left panel first. Find the origin, where the two dark axis lines cross. Follow the solid blue arrows: 2 left, then 3 down, ending at the square A. Follow the dashed orange arrows: 2 right, then 1 down, ending at the triangle B. The horizontal axis is x and the vertical axis is y; one grid square is one unit in each direction. The two green diamonds are `(2, 5)` and `(5, 2)`: the same two numbers in a different order give different places. Then look at the right panel: the five round markers are the five rows of the table, and the line through them is the graph of f for every real x. Above each x there is exactly one point of the line.

**Common mistake.** Swapping the coordinates: plotting `(x, y)` as "y across, x up", or passing the two lists to a plotting function in the wrong order.

<!-- run:008-06 -->
```python
def f(x):
    return 2 * x + 1


right = [(x, f(x)) for x in [0, 1, 2]]
swapped = [(f(x), x) for x in [0, 1, 2]]
print("right:  ", right)
print("swapped:", swapped)
for p, q in swapped:
    print((p, q), "on the graph of f?", f(p) == q, "| on the graph of the inverse (y - 1)/2?", (p - 1) / 2 == q)
```

<!-- out:008-06 -->
```text
right:   [(0, 1), (1, 3), (2, 5)]
swapped: [(1, 0), (3, 1), (5, 2)]
(1, 0) on the graph of f? False | on the graph of the inverse (y - 1)/2? True
(3, 1) on the graph of f? False | on the graph of the inverse (y - 1)/2? True
(5, 2) on the graph of f? False | on the graph of the inverse (y - 1)/2? True
```

The swapped points are not on the graph of f: for example `(1, 0)` would need `f(1) = 0`, but `f(1) = 3`. How to notice: test one plotted point against the rule, or check the point where `x = 0`: the graph of `2x + 1` must pass through `(0, 1)`, not `(1, 0)`. The last column shows what the swapped points are: they lie on the graph of the inverse function `(y − 1)/2`. When a function has an inverse function, swapping the coordinates of every point of its graph draws that inverse. The condition matters: for squaring on all real numbers, `(−2, 4)` and `(2, 4)` swap to `(4, −2)` and `(4, 2)`. Those give two outputs for input 4, so they cannot belong to a function of x. To avoid swapping coordinates by accident, say "x first, then y; across, then up" each time, and label both axes.

**Why a researcher cares.** Every training curve is a graph in this sense: a set of points (step, loss), with the step on the horizontal axis and the loss (the number that measures how wrong the model is) on the vertical axis. Reading one correctly needs the habits of this section: which quantity is on which axis, what the units are, and what the scale is. [Math 1C: Graphing](../../../tutorial/00_math_foundations_1c_graphing.md) in the main tutorial builds these skills at length: section C.3 plots a first point, section C.5 covers the graph of a function, and section C.16 ("Scale and honesty") is about how axis limits change what a figure seems to say. A common error in reports is to compare two curves drawn with different vertical scales and to conclude from their appearance that one falls faster.

## Slope as change per unit input

For two points with different x coordinates, **slope** is vertical change divided by horizontal change:

```text
m = (y_2 - y_1)/(x_2 - x_1), with x_2 ≠ x_1
```

For `(1, 3)` and `(4, 9)`, the vertical change is six and the horizontal change is three, so slope is two. If y measures seconds and x measures records, slope has units seconds per record. A positive slope increases y as x increases; a negative slope decreases it. Zero slope gives a horizontal line.

A vertical line has constant x and cannot use this slope formula because the denominator is zero. It is not the graph of y as a single valued function of x when it contains multiple y values at that x.

### Step by step: slope, its sign, its units, and the vertical line

**Say it aloud.**

- `m = (y_2 − y_1)/(x_2 − x_1)`: "m equals the quantity y two minus y one, divided by the quantity x two minus x one". By meaning: "the slope is the change in output divided by the change in input", or "rise over run".
- `x_1`: "x one" or "x sub one". The small lowered number is a **subscript**: a label that says which point the coordinate belongs to. `x_1` is the x-coordinate of the first point. It is not "x times one" and not "x to the power one".
- `x_2 ≠ x_1`: "x two is not equal to x one". By meaning: "the two points are not one above the other".
- "2 seconds per record": say the unit every time. "Per" means "divided by" and "for each".
- How NOT to say it: "the slope is the y-values over the x-values". It is the CHANGE in y over the CHANGE in x. For the points `(1, 3)` and `(4, 9)`, dividing y by x gives `3/1 = 3` and `9/4`, neither of which is the slope 2.

**How to think about it.**

1. *What kind of object is a slope?* A single number with a unit: (unit of y) per (unit of x). It is a rate, as in lesson 005.
2. *What are its inputs?* Two points with different x-coordinates. Four numbers go in, one comes out.
3. *What does it answer?* "When x increases by 1, by how much does y change?" A slope of 2 seconds per record says: each extra record adds 2 seconds.
4. *What does the sign say?* Positive: y goes up as x goes right. Negative: y goes down as x goes right. Zero: y does not change; the line is horizontal.
5. *Does the order of the two points matter?* No, provided that the same order is used on the top and on the bottom. Swapping the points multiplies both differences by −1. The two factors cancel, because `(−1)/(−1) = 1`, so a positive, negative or zero slope keeps its value. Mixing the orders (top one way, bottom the other) reverses the sign of a nonzero slope; a zero slope stays zero.
6. *What would break it?* `x_2 = x_1`. Then the bottom is zero, and division by zero is undefined. This is the domain restriction of the slope formula. If their y-coordinates differ, the two points determine a vertical line. If their y-coordinates also agree, they are the same point repeated and do not determine a unique line.
7. *Why is a vertical line not a function of x?* It has many points above one x (for example `(2, 1)` and `(2, 5)`), so the input 2 would have more than one output.
8. *Is the slope the same wherever I measure it?* On a nonvertical straight line, yes: any two points with different x-coordinates give the same slope. That constancy is what "straight" means here. On a curve the number depends on which two points are chosen; calculus later asks what happens as the two points approach each other.
9. *What is it NOT saying?* A slope computed from two measurements says nothing about what lies between them or beyond them unless the relationship is known to be a straight line.

**By hand, every step.** The slope through `(1, 3)` and `(4, 9)`.

1. Name the coordinates: first point `x_1 = 1`, `y_1 = 3`; second point `x_2 = 4`, `y_2 = 9`.
2. Check the condition: `x_2 ≠ x_1`, because 4 is not 1. The formula applies.
3. Vertical change (rise): `y_2 − y_1 = 9 − 3 = 6`.
4. Horizontal change (run): `x_2 − x_1 = 4 − 1 = 3`.
5. Divide: `m = 6/3 = 2`.
6. Units, if y is in seconds and x in records: `6 seconds / 3 records = 2 seconds per record`.

Check by a different route, with the points in the other order: rise `3 − 9 = −6`, run `1 − 4 = −3`, slope `(−6)/(−3) = 2`. The same.

Check by a third route, the meaning: start at `(1, 3)` and step x by 1 three times, adding the slope 2 each time: `(2, 5)`, `(3, 7)`, `(4, 9)`. The walk lands on the second point.

A negative slope: through `(0, 5)` and `(2, 1)`.

1. Rise: `1 − 5 = −4`.
2. Run: `2 − 0 = 2`.
3. Slope: `−4/2 = −2`. y falls by 2 for each unit of x.

A zero slope: through `(1, 4)` and `(6, 4)`.

1. Rise: `4 − 4 = 0`.
2. Run: `6 − 1 = 5`.
3. Slope: `0/5 = 0`. Zero divided by a nonzero number is zero. The line is horizontal.

A vertical line: through `(2, 1)` and `(2, 5)`.

1. Rise: `5 − 1 = 4`.
2. Run: `2 − 2 = 0`.
3. Slope: `4/0`. Undefined. The formula's condition `x_2 ≠ x_1` fails.

Keep the last two apart: `0/5` is zero (horizontal line, slope zero); `4/0` is undefined (vertical line, no slope).

Now the general fact that the order does not matter, with symbols:

1. Swapped order gives `(y_1 − y_2)/(x_1 − x_2)`.
2. `y_1 − y_2 = −(y_2 − y_1)` and `x_1 − x_2 = −(x_2 − x_1)`. (The negative of a difference reverses it, lesson 007.)
3. So the swapped slope is `−(y_2 − y_1) / −(x_2 − x_1)`.
4. Multiply the top and the bottom by −1 (allowed: it does not change a fraction): `(y_2 − y_1)/(x_2 − x_1)`. The original slope.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:008-07 -->
```python
from fractions import Fraction


def slope(p, q):
    """Slope of the line through the points p and q, as an exact fraction."""
    x1, y1 = p
    x2, y2 = q
    rise = y2 - y1
    run = x2 - x1
    return Fraction(rise, run)


print("through (1, 3) and (4, 9):", slope((1, 3), (4, 9)))
print("points swapped:           ", slope((4, 9), (1, 3)))
print("through (0, 5) and (2, 1):", slope((0, 5), (2, 1)))
print("through (1, 4) and (6, 4):", slope((1, 4), (6, 4)))
print("through (1, 3) and (2, 6):", slope((1, 3), (2, 6)), "| through (1, 3) and (3, 4):", slope((1, 3), (3, 4)))

try:
    print(slope((2, 1), (2, 5)))
except ZeroDivisionError as e:
    print("through (2, 1) and (2, 5):", type(e).__name__, "-", e)

points = [(0, 1), (1, 3), (2, 5), (10, 21)]
print("slopes between neighbours on y = 2x + 1:", [str(slope(points[i], points[i + 1])) for i in range(3)])
```

<!-- out:008-07 -->
```text
through (1, 3) and (4, 9): 2
points swapped:            2
through (0, 5) and (2, 1): -2
through (1, 4) and (6, 4): 0
through (1, 3) and (2, 6): 3 | through (1, 3) and (3, 4): 1/2
through (2, 1) and (2, 5): ZeroDivisionError - Fraction(4, 0)
slopes between neighbours on y = 2x + 1: ['2', '2', '2']
```

Line by line:

- `def slope(p, q):` takes two points. `x1, y1 = p` unpacks the first into its coordinates and `x2, y2 = q` the second. The names follow the formula's subscripts.
- `rise = y2 - y1` and `run = x2 - x1` are the two changes, computed in the same order.
- `Fraction(rise, run)` is the exact quotient. If `run` is zero, `Fraction` raises `ZeroDivisionError`.
- The five `print` lines compute the slopes from the hand work and two more: `(1, 3)` to `(2, 6)` has slope 3, and `(1, 3)` to `(3, 4)` has slope `1/2`, a slope that is not a whole number.
- The `try` block catches the vertical case and prints the error's name and message, `Fraction(4, 0)`: rise 4 over run 0.
- The last line takes four points of `y = 2x + 1`, unevenly spaced, and computes the slope between each neighbouring pair. `points[i]` is the entry at position i. `range(3)` supplies 0, 1 and 2, stopping before 3. Thus the pairs of indices are `(0, 1)`, `(1, 2)` and `(2, 3)`. Four points have those three neighbouring pairs. Using i = 3 would ask for `points[4]`, beyond the last index, 3. All three slopes are 2, although the last pair is 8 units apart in x: on a straight line, every pair gives the same slope.

**Picture.**

![Two panels with the same line through the points one, three and four, nine. Left: a dashed horizontal segment labelled run, four minus one equals three records, and a dotted vertical segment labelled rise, nine minus three equals six seconds; a box says slope equals six over three equals two seconds per record. Right: the same line on a vertical axis that runs to sixty, where it looks much flatter.](../../figures/008_slope_triangle.png)

Before opening the moving picture, meet the line's second number. In `y = mx + b`, m is the slope and b is the **vertical intercept**, the output at `x = 0`, since `m × 0 + b = b`. Say "y equals m x plus b: slope times input, plus the output at zero". The next section derives how to find b; use this meaning for the slider below.

**Moving picture.** [A slope triangle that keeps its ratio](../../viz/pages/008_slope_and_intercept.html) The triangle starts at (1, 3) and (4, 9), with run 3, rise 6 and slope 2. Slide and enlarge it, then change m and b separately and inspect the vertical line through (2, 1) and (2, 5). Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for m, b, the first input and the run, plus switches for the triangle and the vertical case, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate (9 − 3)/(4 − 1) by hand and find b from 3 = 2 × 1 + b.

Return to the static two-panel figure above the Moving picture link. Look at its left panel first. The two round markers are the points `(1, 3)` and `(4, 9)`. The dashed green segment is the run: how far x moved, 3 records. The dotted red segment is the rise: how far y moved, 6 seconds. The slope is the rise divided by the run. The horizontal axis is x in records and the vertical axis is y in seconds. Then look at the right panel: it shows the same line and the same two points, but the vertical axis now runs from 0 to 60 instead of 0 to 12 in the same height. That compresses the vertical scale: each unit takes one fifth as much height. The line looks nearly flat. Its slope is still 2 seconds per record; read the numbers on the axis to see it. Conclusion: steepness on the page depends on the scale; the slope does not.

**Common mistake.** Subtracting in one order on the top and the other order on the bottom, or dividing run by rise.

<!-- run:008-08 -->
```python
from fractions import Fraction

x1, y1 = 1, 3
x2, y2 = 4, 9
print("correct (y2 - y1)/(x2 - x1):", Fraction(y2 - y1, x2 - x1))
print("mixed   (y2 - y1)/(x1 - x2):", Fraction(y2 - y1, x1 - x2))
print("upside down (x2 - x1)/(y2 - y1):", Fraction(x2 - x1, y2 - y1))
print("values, not changes y2/x2:", Fraction(y2, x2))
print("walk from (1, 3) with the correct slope for 3 steps:", y1 + 3 * Fraction(y2 - y1, x2 - x1))
print("walk from (1, 3) with the mixed slope for 3 steps:  ", y1 + 3 * Fraction(y2 - y1, x1 - x2))
```

<!-- out:008-08 -->
```text
correct (y2 - y1)/(x2 - x1): 2
mixed   (y2 - y1)/(x1 - x2): -2
upside down (x2 - x1)/(y2 - y1): 1/2
values, not changes y2/x2: 9/4
walk from (1, 3) with the correct slope for 3 steps: 9
walk from (1, 3) with the mixed slope for 3 steps:   -3
```

The mixed order gives −2: the right size with the wrong sign. The upside-down version gives `1/2`: records per second where seconds per record was wanted. Dividing the values gives `9/4`, which is not a slope at all. How to notice: (1) look at the points; y rises as x rises, so the slope must be positive; (2) say the units; "seconds per record" needs seconds on the top; (3) do the walk: starting at `(1, 3)` and moving 3 units of x with the correct slope lands on 9, the second point's y. With the mixed slope the walk lands on −3. The repair: write the two differences on separate lines, both as "second point minus first point", before dividing.

**Why a researcher cares.** Slope is the first form of the most used idea in machine learning: the rate at which an output changes when an input changes. Training a network uses the slope of the loss with respect to each weight to decide how to change the weight; that slope is called a derivative, and the list of all of them is the gradient. [Math 3A: From a change to a gradient](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) starts from exactly this section's calculation: its sections B.1 to B.3 take the rule `2x + 3` at the inputs 2 and 5, compute the changes 3 and 6, and divide them to get the average rate, with units. The practical uses are immediate too: throughput in tokens per second, cost in dollars per million tokens and loss decrease per thousand steps are all slopes, and each one is misreported when the units of the top and the bottom are not stated.

## Intercept and the equation of a line

Write a nonvertical straight line as `y = mx + b`, where m is slope and b is the **vertical intercept**, the y value at x equal to zero. For `y = 2x + 1`, each one unit increase in x raises y by two, and the line crosses the vertical axis at one.

To find a line through `(2, 7)` and `(5, 13)`, calculate slope `(13 - 7)/(5 - 2) = 2`. Substitute the first point to find the intercept: `7 = 2 × 2 + b`, so `b = 3`. The line is `y = 2x + 3`. Check the second point: `2 × 5 + 3 = 13`.

In elementary mathematics, the affine form `mx + b` is often called linear. In later linear algebra, a **linear transformation** must send zero to zero, so a nonzero b makes this an **affine** map. Knowing the convention prevents a later terminology surprise.

### Step by step: the intercept, the equation of a line through two points, and "linear" versus "affine"

**Say it aloud.**

- `y = mx + b`: "y equals m x plus b". By meaning: "the output is the slope times the input, plus the value at input zero".
- "The vertical intercept b": also called the **y-intercept**. By meaning: "the height at which the line crosses the vertical axis", which is the output at `x = 0`.
- `y = 2x + 3`: "y equals two x plus three". By meaning: "start at three when x is zero, and rise by two for every unit of x".
- "Affine": say "uh-FINE", with stress on the second syllable, which rhymes with "fine". "An affine function" is one of the form `mx + b`.
- How NOT to say it: do not call b "the starting point". b is a number (a height), and the point is `(0, b)`. And do not say "the line equals 2x + 3": the line is a set of points; the equation `y = 2x + 3` is the test that decides whether a point `(x, y)` belongs to it.

**How to think about it.**

1. *What kind of object is `y = mx + b`?* An equation in two variables. A point `(x, y)` either satisfies it or does not. The line is the set of all points that satisfy it. Read as a function, it is `f(x) = mx + b`, and the line is the graph of f.
2. *What is fixed and what varies?* m and b are fixed numbers, called **parameters**: they choose which line. x and y vary along the line. Finding "the line through two points" means solving for the two unknown parameters m and b. In that task the roles swap: the coordinates of the two points are known numbers, and m and b are the unknowns.
3. *How many conditions are needed?* Two unknowns need two conditions. Each known point gives one equation (`y = mx + b` with that point's x and y put in). Two points with different x give two equations, enough to fix m and b.
4. *What is the plan?* (a) Slope first, from the two points. (b) Then put the slope and ONE point into `y = mx + b` and solve the resulting linear equation for b (lesson 007). (c) Check with the OTHER point. The check uses information that step (b) did not use, so it can catch an error.
5. *Why is b the value at zero?* Put `x = 0` into `mx + b`: `m × 0 + b = b`.
6. *What would break it?* Two points with the same x. Different y-coordinates give a vertical line, which is not a function of x. Identical points do not determine a unique line. From `y_1 = m × x_1 + b`, subtract `m × x_1` from both sides to get `y_1 − m × x_1 = b`. A check at the point used to find b cannot test the chosen slope: if `b = y_1 − m × x_1` was calculated correctly, that point fits even with a wrong m. It can still catch an arithmetic error in b, as the common-mistake example below shows.
7. *What does "linear" mean?* Two different things, depending on the subject. In school algebra, `mx + b` is called linear because its graph is a line. In linear algebra, a linear map must satisfy `f(0) = 0` (and more: `f(u + v) = f(u) + f(v)` and `f(c × u) = c × f(u)`). `mx + b` with `b ≠ 0` fails that. Its exact name is **affine**: "linear plus a constant shift".
8. *What is it NOT saying?* The equation of the line through two measured points does not say that the process that produced the measurements follows the line. The next section takes this up.

**By hand, every step.** The line through `(2, 7)` and `(5, 13)`.

1. Condition: the x-coordinates 2 and 5 differ. A nonvertical line exists.
2. Rise: `13 − 7 = 6`.
3. Run: `5 − 2 = 3`.
4. Slope: `m = 6/3 = 2`.
5. Write the line with the slope filled in: `y = 2x + b`. One unknown is left.
6. Substitute the first point, `x = 2` and `y = 7`: `7 = 2 × 2 + b`.
7. Multiply: `7 = 4 + b`.
8. Subtract 4 from both sides: `3 = b`.
9. The line is `y = 2x + 3`.

Check with the second point, which step 6 did not use: `2 × 5 + 3 = 10 + 3 = 13`. Equal to its y. 

Check by a different route: find b from the second point instead. `13 = 2 × 5 + b` gives `13 = 10 + b`, so `b = 3`. The same intercept. Either point may be used; they must agree, because both points are on the line.

Check by a third route, the meaning: walk back from `(2, 7)` to `x = 0`. That is 2 units to the left, and each unit to the left lowers y by the slope 2: `7 − 2 × 2 = 3`. So the line crosses the vertical axis at 3.

The general formulas, from the same steps with symbols. Given `(x_1, y_1)` and `(x_2, y_2)` with `x_1 ≠ x_2`:

1. `m = (y_2 − y_1)/(x_2 − x_1)`. (Uses `x_1 ≠ x_2`.)
2. From `y_1 = m × x_1 + b`, subtract `m × x_1` from both sides: `b = y_1 − m × x_1`.

With the numbers: `b = 7 − 2 × 2 = 3`. The same as step 8.

Why `2x + 3` is affine and not linear in the linear-algebra sense. Test the three properties with numbers.

1. `f(0) = 2 × 0 + 3 = 3`. A linear map needs `f(0) = 0`. Fails.
2. `f(1 + 2) = f(3) = 9`, but `f(1) + f(2) = 5 + 7 = 12`. A linear map needs these equal. Fails. (The constant 3 was counted twice on the right.)
3. `f(2 × 4) = f(8) = 19`, but `2 × f(4) = 2 × 11 = 22`. Fails.

The same three tests for `g(x) = 2x`: `g(0) = 0`; `g(1 + 2) = 6` and `g(1) + g(2) = 2 + 4 = 6`; `g(2 × 4) = 16` and `2 × g(4) = 2 × 8 = 16`. All these numerical checks pass, but they do not prove a rule for every input. One failure disproves a universal rule; passing a few examples does not prove it. Check with arbitrary real numbers u, v and c:

1. `g(0) = 2 × 0 = 0`.
2. `g(u + v) = 2(u + v) = 2u + 2v = g(u) + g(v)`, by distribution.
3. `g(cu) = 2(cu) = c(2u) = c g(u)`, by regrouping and reordering multiplication.

These identities hold for every real u, v and c. Thus `2x` is linear in both senses, and `2x + 3` only in the school sense.

**In Python, line by line.** Plain Python with exact fractions, then one NumPy call.

<!-- run:008-09 -->
```python
from fractions import Fraction


def line_through(p, q):
    """Slope m and intercept b of the line through p and q (different x)."""
    x1, y1 = p
    x2, y2 = q
    m = Fraction(y2 - y1, x2 - x1)
    b = y1 - m * x1
    return m, b


m, b = line_through((2, 7), (5, 13))
print("m =", m, "| b =", b)
print("check at the second point:", m * 5 + b, "| should be 13")
print("b from the second point instead:", 13 - m * 5)
print("value at x = 0:", m * 0 + b)

m2, b2 = line_through((1, 4), (3, 10))
print("through (1, 4) and (3, 10): m =", m2, "| b =", b2)
m3, b3 = line_through((2, 9), (6, 17))
print("through (2, 9) and (6, 17): m =", m3, "| b =", b3)
m4, b4 = line_through((0, 1), (4, 3))
print("through (0, 1) and (4, 3): m =", m4, "| b =", b4)
```

<!-- out:008-09 -->
```text
m = 2 | b = 3
check at the second point: 13 | should be 13
b from the second point instead: 3
value at x = 0: 3
through (1, 4) and (3, 10): m = 3 | b = 1
through (2, 9) and (6, 17): m = 2 | b = 5
through (0, 1) and (4, 3): m = 1/2 | b = 1
```

Line by line:

- `line_through(p, q)` follows the hand method: unpack the points, compute the slope as an exact fraction, then the intercept from the first point with `b = y1 - m * x1`.
- `return m, b` returns two values as a pair. `m, b = line_through(...)` unpacks them.
- The next three lines are the three checks of the hand work: the second point, the intercept from the second point, and the value at zero.
- The last three calls solve other examples: exercise 3 of this lesson (`y = 3x + 1`), the checkpoint (`y = 2x + 5`), and a line with a fractional slope, `1/2`, whose first point is already on the vertical axis, so its intercept is that point's y.

<!-- run:008-10 -->
```python
import numpy as np


def f(x):
    return 2 * x + 3


def g(x):
    return 2 * x


for name, h in [("f(x) = 2x + 3", f), ("g(x) = 2x", g)]:
    print(name, "| h(0) =", h(0), "| h(1 + 2) =", h(1 + 2), "| h(1) + h(2) =", h(1) + h(2),
          "| h(2 * 4) =", h(2 * 4), "| 2 * h(4) =", 2 * h(4))

coefficients = np.polyfit([2, 5], [7, 13], 1)
print("np.polyfit gives slope and intercept:", np.round(coefficients, 6))
```

<!-- out:008-10 -->
```text
f(x) = 2x + 3 | h(0) = 3 | h(1 + 2) = 9 | h(1) + h(2) = 12 | h(2 * 4) = 19 | 2 * h(4) = 22
g(x) = 2x | h(0) = 0 | h(1 + 2) = 6 | h(1) + h(2) = 6 | h(2 * 4) = 16 | 2 * h(4) = 16
np.polyfit gives slope and intercept: [2. 3.]
```

Line by line:

- `for name, h in [("f(x) = 2x + 3", f), ("g(x) = 2x", g)]:` loops over two pairs. Each pair holds a piece of text and a function. A function can be put in a list and given another name (`h`) like any other value; `h(0)` then calls whichever function `h` refers to in that pass.
- Each printed row shows the three tests: the value at 0; `h(1 + 2)` beside `h(1) + h(2)`; `h(2 * 4)` beside `2 * h(4)`. For f the pairs differ (9 and 12; 19 and 22). For g they agree (6 and 6; 16 and 16).
- `np.polyfit([2, 5], [7, 13], 1)` is NumPy's routine for fitting a polynomial to points. A **polynomial** is a finite sum of constant multiples of nonnegative whole-number powers of x, including a constant term. Its **degree** is the highest power with a nonzero coefficient. For `mx + b` with `m ≠ 0`, that power is 1: `mx` means `m × x^1`. The arguments are the x-values, the y-values and the requested degree. Passing 1 fits the form `mx + b`; it also permits a horizontal line if the fitted m is zero. It returns the coefficients with the highest power first: the slope, then the intercept. It works with floats, so `np.round(..., 6)` rounds to six decimal places before printing. With these two points it reproduces the line through them, `2` and `3`. With more points it returns the line that fits them best in a sense that later lessons on regression define.

**Picture.**

![A graph with a shaded band between x equals two and x equals five. A solid straight line y equals two x plus three passes through the black points two, seven and five, thirteen; a square marks its intercept three at x equals zero. A dashed curve passes through the same two points. Triangles mark the line and the curve at x equals four, where they are eleven and ten, and at x equals eight, where they are nineteen and twenty-eight.](../../figures/008_line_through_two_points.png)

Look first at the two black points, `(2, 7)` and `(5, 13)`, and at the solid blue line through them. Follow the line to the left edge: the blue square at `x = 0` is at height 3, the intercept b. The horizontal axis is the input x and the vertical axis is the output y. For this section that is all: two points, one straight line, slope 2, intercept 3. The dashed curve, the shaded band and the triangles belong to the next section.

**Common mistake.** Finding b without multiplying the slope by x, or "checking" with the same point that was used to find b.

<!-- run:008-11 -->
```python
m = 2
b_wrong = 7 - m
b_right = 7 - m * 2
print("wrong intercept:", b_wrong, "| right intercept:", b_right)
print("wrong line at the first point (2, 7): ", m * 2 + b_wrong)
print("wrong line at the second point (5, 13):", m * 5 + b_wrong)

m_bad = 3
b_bad = 7 - m_bad * 2
print("with a wrong slope 3, intercept from the first point:", b_bad)
print("check at the first point: ", m_bad * 2 + b_bad, "(passes, cannot check the slope)")
print("check at the second point:", m_bad * 5 + b_bad, "(fails, as it should)")
```

<!-- out:008-11 -->
```text
wrong intercept: 5 | right intercept: 3
wrong line at the first point (2, 7):  9
wrong line at the second point (5, 13): 15
with a wrong slope 3, intercept from the first point: 1
check at the first point:  7 (passes, cannot check the slope)
check at the second point: 16 (fails, as it should)

```

The first slip writes `b = 7 − 2 = 5`, forgetting that the 2 must be multiplied by `x = 2`. The resulting line gives 9 at the first point and 15 at the second: wrong at both, each time by 2. The second part shows why the check must use the other point. With a wrong slope of 3, the intercept computed from the first point is 1, and the line `3x + 1` passes through the first point by construction, so a check there always succeeds. At the second point it gives 16, not 13, and the error is caught. How to notice: always substitute the point that was not used. The repair: write `y_1 = m × x_1 + b` with the numbers in place before solving for b.

**Why a researcher cares.** The affine form is the basic building block of neural networks: a layer computes "weights times input, plus bias". The repository's [code/03_affine_examples.py](../../../code/03_affine_examples.py), lines 20 and 21, defines `affine(x, w, b)` as `x @ w + b` (the `@` is matrix multiplication, the many-number version of `m × x`), and [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.1, calls the b a **bias**: it is the intercept, the output when every input is zero. The naming point of this section matters when you read: machine-learning papers and libraries call such a layer "linear" (PyTorch's class is `Linear`) although, with a nonzero bias, it is affine. If a proof needs `f(0) = 0` or `f(u + v) = f(u) + f(v)`, it applies to the layer only without its bias.

## Interpolation and extrapolation

**Interpolation** estimates between known input positions. On the line through `(2, 7)` and `(5, 13)`, the value at x equal to four is eleven. **Extrapolation** extends outside the known positions, such as predicting at x equal to fifty.

If the underlying rule really is a straight line everywhere in the relevant domain, both calculations follow the rule. If you inferred the line from two measurements, neither calculation alone proves the real process follows it. Extrapolation often requires a stronger assumption because it moves away from observations. Measurement error, changing overhead, saturation, and domain changes can break a naive extension.

Two points with different x coordinates determine one straight line, but they do not establish that a line is the right model. Later regression estimates a model from multiple observations and evaluates its errors.

### Step by step: interpolation, extrapolation, and what two points cannot tell you

**Say it aloud.**

- "Interpolation": in-TER-po-LAY-shun. "Estimate between known inputs."
- "Extrapolation": ex-TRA-po-LAY-shun. "Estimate outside the known inputs."
- "On the line through (2, 7) and (5, 13), the value at x equal to four is eleven": by meaning, "IF the rule is that straight line, then the output at four is eleven". Say the "if".
- How NOT to say it: "the data show that at fifty the value is one hundred and three". The data are two points. The line says 103; the data say nothing about 50. Say: "the fitted line predicts 103 at 50; that is an extrapolation."

**How to think about it.**

1. *What are the objects?* There are three, and they must be kept apart. (a) The **observations**: the known points. (b) The **model**: a function chosen to pass through or near them, here the line `y = 2x + 3`. (c) The **true rule**: whatever really produced the observations. It may or may not be the model.
2. *What is a prediction?* The model's proposed output at an input, whether or not that input was observed. It is a statement about the model. It becomes a statement about the world only to the extent that the model matches the true rule at that input.
3. *What separates interpolation from extrapolation?* Only where the new input lies relative to the observed inputs. Here the observed inputs are 2 and 5. An input strictly between 2 and 5 is interpolation; an input below 2 or above 5 is extrapolation. At 2 or 5 the input is already observed, which is the separate label our programs use. The arithmetic is identical: substitute into `2x + 3`.
4. *Why is extrapolation usually riskier?* Between two observations the true rule is pinned at both ends, so a rule that does not swing wildly cannot move far from the line. Beyond the last observation it is pinned on one side only, and any difference between the true rule and the model can grow without limit as the input moves away.
5. *Is interpolation safe, then?* No. It is less exposed, not safe. A rule that bends between the observations gives a different value there too. The example below differs from the line by 1 at `x = 4`.
6. *How many functions pass through two given points?* Exactly one straight line (with different x). But infinitely many other functions: the picture shows one curve, and the hand work below builds a whole family. So "the model passes through the data" is a weak statement about the model. Evidence for the form of the model has to come from more observations or from knowledge of the process.
7. *What would make me trust a prediction?* A third observation that was not used to build the model and that the model predicts well; a reason from the process why it should be a line; and a new input that is not far from the observed ones.

**By hand, every step.** Interpolate at `x = 4` on `y = 2x + 3`.

1. Is 4 between the known inputs 2 and 5? `2 ≤ 4 ≤ 5`: yes. Interpolation.
2. Substitute: `2 × 4 + 3`.
3. Multiply: `8 + 3`.
4. Add: 11.

Check by a different route, by proportion: 4 is two thirds of the way from 2 to 5 (`(4 − 2)/(5 − 2) = 2/3`). The output should be two thirds of the way from 7 to 13: `7 + (2/3) × (13 − 7) = 7 + (2/3) × 6 = 7 + 4 = 11`. The same.

Extrapolate at `x = 50`.

1. Is 50 between 2 and 5? No, `50 > 5`. Extrapolation, and 45 units beyond the last observation, when the observations span only 3 units.
2. Substitute: `2 × 50 + 3 = 100 + 3 = 103`.

Now build a different rule through the same two points, to see how much room the two points leave. Take `q(x) = 2x + 3 + (x − 2)(x − 5)/2`.

1. At `x = 2`: the factor `(x − 2)` is `0`, so the added part is `0 × (−3)/2 = 0`, and `q(2) = 2 × 2 + 3 + 0 = 7`. It passes through `(2, 7)`.
2. At `x = 5`: the factor `(x − 5)` is `0`, so the added part is 0, and `q(5) = 13`. It passes through `(5, 13)`.
3. At `x = 4`: the added part is `(4 − 2)(4 − 5)/2 = (2)(−1)/2 = −1`. So `q(4) = 11 − 1 = 10`. The line says 11.
4. At `x = 8`: the added part is `(8 − 2)(8 − 5)/2 = (6)(3)/2 = 9`. So `q(8) = 19 + 9 = 28`. The line says 19.
5. At `x = 50`: the added part is `(50 − 2)(50 − 5)/2 = (48)(45)/2 = 2160/2 = 1080`. So `q(50) = 103 + 1080 = 1183`. The line says 103.

The two rules agree exactly at both observations. They differ by 1 inside the observed interval, by 9 a short way outside, and by 1080 far outside. Nothing in the two observations favours one rule over the other.

The construction is general: the added part `(x − 2)(x − 5)` is zero at both observed inputs (zero-product property, lesson 007), so any multiple of it can be added to the line without disturbing the two points. Write the family as `q_c(x) = 2x + 3 + c × (x − 2)(x − 5)`, where c is any fixed real number. Say "q sub c of x": c labels which rule you chose. The example uses `c = 1/2`; `c = 0` gives the line itself. At `x = 4`, the rule gives `11 − 2c`, so different c values give different functions. That is why there are infinitely many. Vary the multiplying coefficient c; replacing the denominator 2 by zero would make the expression undefined.

**In Python, line by line.** Plain Python with exact fractions, then NumPy's interpolation routine.

<!-- run:008-12 -->
```python
from fractions import Fraction


def line(x):
    return 2 * x + 3


def curve(x):
    return 2 * x + 3 + Fraction((x - 2) * (x - 5), 2)


print("x | line | curve | difference | kind")
for x in [2, 5, 4, 3, 8, 50]:
    kind = "interpolation" if 2 <= x <= 5 else "extrapolation"
    if x in [2, 5]:
        kind = "observed"
    print(x, "|", line(x), "|", curve(x), "|", curve(x) - line(x), "|", kind)
```

<!-- out:008-12 -->
```text
x | line | curve | difference | kind
2 | 7 | 7 | 0 | observed
5 | 13 | 13 | 0 | observed
4 | 11 | 10 | -1 | interpolation
3 | 9 | 8 | -1 | interpolation
8 | 19 | 28 | 9 | extrapolation
50 | 103 | 1183 | 1080 | extrapolation
```

Line by line:

- `line(x)` is the straight-line model. `curve(x)` is the second rule; `Fraction(..., 2)` keeps the division by 2 exact.
- `kind = "interpolation" if 2 <= x <= 5 else "extrapolation"` classifies the input by a chained comparison (lesson 007's layer): inside the closed interval from 2 to 5, or not.
- The `if x in [2, 5]:` line relabels the two observed inputs.
- The `print` shows both models and their difference.

Read the table: the difference is 0 at the two observed inputs, −1 at `x = 4` and at `x = 3`, 9 at `x = 8`, and 1080 at `x = 50`.

<!-- run:008-13 -->
```python
import numpy as np

known_x = [2, 5]
known_y = [7, 13]
for x in [4, 3.5, 2, 5, 8, 50, 0]:
    print("x =", x, "| np.interp:", float(np.interp(x, known_x, known_y)), "| line 2x + 3:", float(2 * x + 3))
```

<!-- out:008-13 -->
```text
x = 4 | np.interp: 11.0 | line 2x + 3: 11.0
x = 3.5 | np.interp: 10.0 | line 2x + 3: 10.0
x = 2 | np.interp: 7.0 | line 2x + 3: 7.0
x = 5 | np.interp: 13.0 | line 2x + 3: 13.0
x = 8 | np.interp: 13.0 | line 2x + 3: 19.0
x = 50 | np.interp: 13.0 | line 2x + 3: 103.0
x = 0 | np.interp: 7.0 | line 2x + 3: 3.0
```

Line by line:

- `np.interp(x, known_x, known_y)` is NumPy's one-dimensional linear interpolation: it joins the known points by straight segments and reads off the value at x. `float(...)` turns the result into a plain Python float for printing.
- For 4, 3.5, 2 and 5 it agrees with the line.
- For 8, 50 and 0 it does NOT follow the sloping line. Outside the known inputs `np.interp` returns the nearest end value: 13 for inputs above 5 and 7 for inputs below 2. Its documentation states this default. This is **constant extrapolation**: the input is outside the observed interval, and the output stays at the nearest endpoint value. The sloping extension and the constant extension are both extrapolations; they use different rules beyond the observations.

This is a real trap: a program that calls `np.interp` with an input outside the known range gets a number back, with no warning, and that number is neither the line's value nor an error.

**Picture.**

![The same graph as in the previous section: a solid straight line and a dashed curve through the two black points two, seven and five, thirteen; a shaded band between x equals two and x equals five labelled interpolation, the region to its right labelled extrapolation; triangles at x equals four showing eleven and ten, and at x equals eight showing nineteen and twenty-eight.](../../figures/008_line_through_two_points.png)

Look at the shaded band between `x = 2` and `x = 5`: that is where interpolation happens. Inside it the solid line and the dashed curve stay close; at `x = 4` the up-pointing triangle (line, 11) and the down-pointing triangle (curve, 10) are 1 apart. Now look to the right of the band. The two models separate quickly: at `x = 8` the triangles are at 19 and 28, 9 apart, and the gap keeps widening. Both models pass exactly through the two black points, so the observations cannot choose between them. Line style and triangle direction, not only colour, tell the two models apart. Conclusion: agreement at the observed points says little about agreement elsewhere, and least of all far away.

**Common mistake.** Reporting an extrapolated value with the same confidence as an observed one, or trusting a library's "interpolation" outside the data.

<!-- run:008-14 -->
```python
import numpy as np

x = 50
line_value = 2 * x + 3
interp_value = float(np.interp(x, [2, 5], [7, 13]))
print("line extended to x = 50:", line_value)
print("np.interp at x = 50:    ", interp_value)
print("inside the observed range?", 2 <= x <= 5)
print("distance beyond the last observation:", x - 5, "| width of the observed range:", 5 - 2)
```

<!-- out:008-14 -->
```text
line extended to x = 50: 103
np.interp at x = 50:     13.0
inside the observed range? False
distance beyond the last observation: 45 | width of the observed range: 3
```

Two different numbers come back for the same question, 103 and 13.0, and neither is an observation. How to notice: before using any prediction, compute where the input lies relative to the observed inputs, as the third line does. Here it is 45 units beyond a range that is 3 units wide. The repair: report the prediction together with its kind ("extrapolated, 45 units beyond the data") and the assumption it rests on ("if the time stays linear in the number of records").

**Why a researcher cares.** Almost every claim about a model's behaviour on new inputs is an interpolation or an extrapolation from the inputs it was trained or tested on, and the two deserve different confidence. The main tutorial returns to this distinction where it matters most. [Chapter 64](../../../tutorial/64_ai_research_as_science.md), section 64.4, sets the reader the task "Separate a paper's fitted relationship from its explanation and its untested extrapolation" and notes that a high goodness-of-fit statistic "does not validate all extrapolations". [Chapter 49](../../../tutorial/49_reproducing_papers.md), section 49.4, fits a line to measured losses and then states "We report neither a confidence interval nor an extrapolation". Scaling studies (how loss falls as models grow) are fits of exactly this kind; the research question is always how far beyond the measured sizes the fitted line can be trusted.

## Composition and piecewise rules

**Composition** applies one function and then another. Let `f(x) = x + 1` and `g(x) = 2x`. Then `g(f(x)) = 2(x + 1)`, while `f(g(x)) = 2x + 1`. At x equal to three they give eight and seven. The order matters. A composed function also needs every intermediate output to lie in the next function's domain.

A **piecewise function** uses different rules on different input regions. Absolute value is x when `x ≥ 0` and negative x when `x < 0`. There is still exactly one output for each real input. Such rules will later represent activations and schedules. Their boundaries need explicit inclusion rules to avoid ambiguity.

### Step by step: composition (one function after another) and piecewise rules

**Say it aloud.**

- `g(f(x))`: "g of f of x". By meaning: "apply f to x first, then apply g to the result".
- `f(g(x))`: "f of g of x". By meaning: "apply g first, then f".
- The reading order and the working order are opposite. You READ `g(f(x))` from left to right: g, then f. You COMPUTE it from the inside out: f first, then g. The function written nearest to x acts first.
- A second notation for the same thing is `(g ∘ f)(x)`, read "g composed with f, at x" or "g after f, at x". The function alone, `g ∘ f`, is read "g after f". The small circle is not multiplication.
- `|x|`: "the absolute value of x". As a piecewise rule: "x if x is zero or more; negative x if x is negative".
- How NOT to say it: `g(f(x))` is not "g times f times x". And "negative x" in the second piece of `|x|` does not mean a negative number: when x is negative, `−x` is positive (`−(−3) = 3`).

**How to think about it.**

1. *What kind of object is `g(f(x))`?* For a fixed x it is a number. As x varies it defines a new function, the **composition** of g with f. Two functions go in; one function comes out.
2. *What are the steps?* A pipeline: x goes into f; the output `f(x)` becomes the input of g; the output of g is the final value. The value `f(x)` in the middle is called the **intermediate** value.
3. *Does the order matter?* In general, yes. "Add one, then double" and "double, then add one" are different rules: `2(x + 1) = 2x + 2`, while `2x + 1` is one less for every x. Putting on socks and then shoes is not the same as shoes and then socks.
4. *What is the domain of the composition?* An input x is allowed when two things hold: x is in the domain of f (so that `f(x)` exists), and `f(x)` is in the domain of g (so that g accepts it). The lesson's sentence "every intermediate output [must] lie in the next function's domain" is the second condition.
5. *What would break it?* An intermediate value that the next function cannot accept. Example: `f(x) = x − 2` and `g(u) = 1/u`. Then `g(f(x)) = 1/(x − 2)`, and `x = 2` is not allowed, although 2 is a perfectly good input for f.
6. *What kind of object is a piecewise function?* One function whose rule is given by different formulas on different parts of the domain. Each allowed input must fall in at least one part, and all formulas that apply there must give the same output. Nonoverlapping parts are one way to ensure this. Overlap can also work: absolute value written as x for `x ≥ 0` and −x for `x ≤ 0` has both formulas at zero, but both give 0.
7. *What must I check for a piecewise rule?* (a) Do the parts cover every allowed input? (b) Do any two parts overlap? If they overlap and the formulas disagree there, an input would have two outputs, and it would not be a function. (c) Which parts include each boundary, and do their outputs agree if more than one applies? That is what "explicit inclusion rules" means: `x ≥ 0` includes 0; `x < 0` excludes it.
8. *How do composition and inverse fit together?* An inverse is the function that makes the composition do nothing: `f^(-1)(f(x)) = x`.

**By hand, every step.** With `f(x) = x + 1` and `g(x) = 2x`, compute `g(f(3))`.

1. Find the innermost call: `f(3)`.
2. Evaluate it: `f(3) = 3 + 1 = 4`. This is the intermediate value.
3. Replace `f(3)` by its value: `g(f(3)) = g(4)`.
4. Evaluate: `g(4) = 2 × 4 = 8`.

Compute `f(g(3))`.

1. Innermost call: `g(3) = 2 × 3 = 6`.
2. Replace: `f(g(3)) = f(6)`.
3. Evaluate: `f(6) = 6 + 1 = 7`.

The results are 8 and 7. The same two functions, the same input, a different order, a different output.

Now with the symbol x, to get a formula for each composition.

`g(f(x))`:

1. `f(x) = x + 1`.
2. g doubles its input, whatever that input is. Its input is now the whole expression `x + 1`, so write it in parentheses: `g(x + 1) = 2(x + 1)`.
3. Distribute: `2x + 2`.

`f(g(x))`:

1. `g(x) = 2x`.
2. f adds one to its input: `f(2x) = 2x + 1`.

Check with `x = 3`: `2 × 3 + 2 = 8` and `2 × 3 + 1 = 7`. The formulas agree with the step-by-step values.

Check by a different route: the difference of the two formulas is `(2x + 2) − (2x + 1) = 1` for every x. So the two compositions are never equal; `g(f(x))` is always exactly 1 more. At `x = 3`: `8 − 7 = 1`.

The step that causes mistakes is step 2 of the first derivation: the parentheses. "g of (x + 1)" doubles the whole `x + 1`. Writing `2x + 1` there forgets them.

Absolute value as a piecewise rule: evaluate `|x|` at 5, at −3 and at 0.

1. `x = 5`: is `5 ≥ 0`? Yes. Use the first piece: the output is x, which is 5.
2. `x = −3`: is `−3 ≥ 0`? No. Is `−3 < 0`? Yes. Use the second piece: the output is `−x = −(−3) = 3`.
3. `x = 0`: is `0 ≥ 0`? Yes. Use the first piece: the output is 0. (The second piece would give `−0 = 0`, the same value. For absolute value the two formulas agree at the boundary, so the function has no jump there. The rule still assigns the boundary to exactly one piece.)

Check by a different route: lesson 003 defined `|a|` as the distance of a from zero. The distances of 5, −3 and 0 from zero are 5, 3 and 0. The same.

A piecewise rule where the boundary matters: let `s(x)` be 1 when `x > 0` and 0 when `x ≤ 0`.

1. `s(2) = 1`, because `2 > 0`.
2. `s(−2) = 0`, because `−2 ≤ 0`.
3. `s(0) = 0`, because `0 ≤ 0`: the boundary belongs to the second piece.

If the rule had been written "1 when `x ≥ 0`, 0 when `x < 0`", then `s(0)` would be 1. The two versions differ at exactly one input. Whether that matters depends on whether the input 0 occurs; in computation with exact zeros it does.

**In Python, line by line.** Plain Python and SymPy.

<!-- run:008-15 -->
```python
import sympy as sp


def f(x):
    return x + 1


def g(x):
    return 2 * x


x = 3
inner = f(x)
print("f(3) =", inner, "| g(f(3)) =", g(inner))
inner = g(x)
print("g(3) =", inner, "| f(g(3)) =", f(inner))

for x in [-2, 0, 3, 10]:
    print("x =", x, "| g(f(x)) =", g(f(x)), "| f(g(x)) =", f(g(x)), "| difference =", g(f(x)) - f(g(x)))

s = sp.symbols("x")
print("g(f(x)) as a formula:", sp.expand(g(f(s))))
print("f(g(x)) as a formula:", sp.expand(f(g(s))))


def reciprocal(u):
    return 1 / u


def shift(x):
    return x - 2


for x in [3, 2]:
    try:
        print("reciprocal(shift(", x, ")) =", reciprocal(shift(x)))
    except ZeroDivisionError as e:
        print("reciprocal(shift(", x, ")) fails:", type(e).__name__, "because the intermediate value is", shift(x))
```

<!-- out:008-15 -->
```text
f(3) = 4 | g(f(3)) = 8
g(3) = 6 | f(g(3)) = 7
x = -2 | g(f(x)) = -2 | f(g(x)) = -3 | difference = 1
x = 0 | g(f(x)) = 2 | f(g(x)) = 1 | difference = 1
x = 3 | g(f(x)) = 8 | f(g(x)) = 7 | difference = 1
x = 10 | g(f(x)) = 22 | f(g(x)) = 21 | difference = 1
g(f(x)) as a formula: 2*x + 2
f(g(x)) as a formula: 2*x + 1
reciprocal(shift( 3 )) = 1.0
reciprocal(shift( 2 )) fails: ZeroDivisionError because the intermediate value is 0
```

Line by line:

- `inner = f(x)` stores the intermediate value in a name, so that it can be printed. `g(inner)` then applies the second function. The two-line form shows the pipeline; `g(f(x))` does the same in one expression, and Python evaluates the inner call first, as the mathematics does.
- The loop compares the two orders at four inputs and prints their difference, which is 1 every time.
- `s = sp.symbols("x")` makes a SymPy symbol. Calling the ordinary Python functions `f` and `g` with a symbol in place of a number produces formulas: Python carries out `s + 1` and `2 * (...)` on symbols. `sp.expand` distributes. The results are `2*x + 2` and `2*x + 1`.
- `reciprocal(shift(x))` is the composition `1/(x − 2)`. At `x = 3` the intermediate value is 1 and the result is `1.0`. At `x = 2` the intermediate value is 0, outside the domain of `reciprocal`; the `except` block reports it.

<!-- run:008-16 -->
```python
import numpy as np


def absolute(x):
    if x >= 0:
        return x
    return -x


def relu(x):
    if x > 0:
        return x
    return 0


for x in [5, -3, 0]:
    print("x =", x, "| absolute(x) =", absolute(x), "| built-in abs(x) =", abs(x), "| relu(x) =", relu(x),
          "| max(0, x) =", max(0, x))

xs = np.array([-2, -1, 0, 1, 2])
print("np.abs:       ", np.abs(xs))
print("np.maximum(0):", np.maximum(0, xs))


def step_a(x):
    return 1 if x > 0 else 0


def step_b(x):
    return 1 if x >= 0 else 0


print("step_a and step_b differ at:", [x for x in [-2, -1, 0, 1, 2] if step_a(x) != step_b(x)])
```

<!-- out:008-16 -->
```text
x = 5 | absolute(x) = 5 | built-in abs(x) = 5 | relu(x) = 5 | max(0, x) = 5
x = -3 | absolute(x) = 3 | built-in abs(x) = 3 | relu(x) = 0 | max(0, x) = 0
x = 0 | absolute(x) = 0 | built-in abs(x) = 0 | relu(x) = 0 | max(0, x) = 0
np.abs:        [2 1 0 1 2]
np.maximum(0): [0 0 0 1 2]
step_a and step_b differ at: [0]
```

Line by line:

- `absolute(x)` is the piecewise rule written with `if`: when `x >= 0` it returns x and stops; otherwise execution continues to `return -x`. Each input takes exactly one of the two paths. This is how a piecewise function looks in code.
- `relu(x)` is another piecewise rule: x when x is positive, 0 otherwise. It is the function `max(0, x)`, "the larger of zero and x". Its name is short for "rectified linear unit"; neural networks use it constantly.
- The loop compares the hand-written versions with Python's built-in `abs` and `max`.
- `np.abs(xs)` and `np.maximum(0, xs)` apply the same two rules to every entry of an array at once. (`np.maximum` compares two arrays entry by entry; here the 0 is used against every entry.)
- `step_a` and `step_b` are the two versions of the step rule. In `[x for x in [-2, -1, 0, 1, 2] if step_a(x) != step_b(x)]`, the `for` takes each candidate x in order. The trailing `if` keeps x only when the two outputs differ; otherwise it skips x. At −2 both outputs are 0, so −2 is skipped. At 0 the outputs are 0 and 1, so 0 is kept. The resulting list is `[0]`. Say: "list each x for which the two rules disagree".

**Picture.**

![Two panels. Left: two parallel lines, a solid one for g of f of x equals two times the quantity x plus one, and a dashed one for f of g of x equals two x plus one, always one unit apart; triangles at x equals three mark the values eight and seven. Right: the absolute value drawn as a dashed piece for negative x and a solid piece for x zero or more, with a wide pale band showing the maximum of zero and x, and a black dot at the boundary zero.](../../figures/008_composition_piecewise.png)

Look at the left panel first. The solid blue line is `g(f(x))` and the dashed orange line is `f(g(x))`. They never meet: the solid one is 1 above the dashed one at every x. At `x = 3` the up-pointing triangle is at 8 and the down-pointing triangle is at 7. The horizontal axis is the input and the vertical axis is the output of the composition. Then look at the right panel. The absolute value is drawn in two styles because it has two rules: dashed for `x < 0` (the rule `−x`, falling to the right) and solid for `x ≥ 0` (the rule x, rising). The black dot at `(0, 0)` is the boundary; it belongs to the solid piece. The wide pale green band is `max(0, x)`: flat at height 0 for negative inputs, and equal to x for positive inputs, where it lies on top of the solid line. Conclusion: a piecewise function can have a corner where its rule changes, and it still has one output above every input.

**Common mistake.** Applying the functions in the reading order (left to right) and not from the inside out, or dropping the parentheses around the inner output.

<!-- run:008-17 -->
```python
def f(x):
    return x + 3


def g(x):
    return 4 * x


x = 2
print("g(f(2)): inner first, f(2) =", f(x), "then g gives", g(f(x)))
print("wrong order (g first):", f(g(x)))
print("as one arithmetic expression, with parentheses:   4 * (2 + 3) =", 4 * (2 + 3))
print("as one arithmetic expression, without parentheses: 4 * 2 + 3 =", 4 * 2 + 3)
```

<!-- out:008-17 -->
```text
g(f(2)): inner first, f(2) = 5 then g gives 20
wrong order (g first): 11
as one arithmetic expression, with parentheses:   4 * (2 + 3) = 20
as one arithmetic expression, without parentheses: 4 * 2 + 3 = 11
```

This is exercise 9 of the lesson. `g(f(2))` is 20: add three first (5), then multiply by four. Doing g first gives 11, which is `f(g(2))`, a different quantity. Writing the composition as arithmetic without the parentheses also gives 11, because Python (and written mathematics) then multiplies before adding. How to notice: name the intermediate value aloud ("f of two is five") before applying the outer function. The repair: evaluate the innermost call, replace it by its value, and repeat; when writing a formula, keep the inner output in parentheses.

**Why a researcher cares.** A deep network is a composition of functions, written exactly as in this section: the output is `layer_3(layer_2(layer_1(x)))`, the innermost layer acting first. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.4 ("A network = layers stacked"), draws this pipeline. Section 3.2 of the same chapter shows why the pieces cannot all be affine: it composes `s = 2x + 1` with `y = 3s − 4` and gets `y = 6x − 1`, one affine map again, so stacking affine maps gains nothing. The repair is to put a piecewise function between them: `relu`, defined in [code/03_affine_examples.py](../../../code/03_affine_examples.py), lines 7 and 8, as `np.maximum(0, z)`. Learning-rate schedules are piecewise too: `lr_schedule` in [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 298 to 305, uses one formula while `step < warmup` and another afterwards, and the comparison in its `if` is the "explicit inclusion rule" that decides which formula owns the boundary step. The domain condition of a composition is the everyday form of a shape or type error: one layer's output must be something the next layer accepts.

## Calculator experiment

The assignments below name the two coordinates; they are Python instructions. The mathematical calculations still determine what each line means.

```python
from fractions import Fraction

x1, y1 = 2, 7
x2, y2 = 5, 13
m = Fraction(y2 - y1, x2 - x1)
b = y1 - m * x1
print(m)
print(b)
print(m * 4 + b)
print(2 * (3 + 1))
print(2 * 3 + 1)
```

The results are 2, 3, 11, 8, and 7. Tuple assignment such as `x1, y1 = 2, 7` gives each name its corresponding value; the Python sequence will explain this syntax fully. Here it makes the point coordinates visible.

### Step by step: the calculator experiment, one line at a time

**Say it aloud.**

- `x1, y1 = 2, 7`: "assign two to x one and seven to y one".
- `m = Fraction(y2 - y1, x2 - x1)`: "m gets the fraction with numerator y two minus y one and denominator x two minus x one". By meaning: "m is the slope, kept exact".
- `b = y1 - m * x1`: "b gets y one minus m times x one". By meaning: "b is the intercept".
- `print(m * 4 + b)`: "print m times four plus b". By meaning: "the line's value at x equal to four".
- `2 * (3 + 1)` and `2 * 3 + 1`: "two times the quantity three plus one" and "two times three, plus one". These are `g(f(3))` and `f(g(3))` for `f(x) = x + 1` and `g(x) = 2x`.

**How to think about it.**

1. *What does the program compute?* Counting the blank line as line 2, lines 3 to 9 find the line through `(2, 7)` and `(5, 13)` and evaluate it at 4. Lines 10 and 11 are the two compositions of the previous section, at the input 3, written as plain arithmetic.
2. *What kind of value is each name?* `x1`, `y1`, `x2`, `y2` are whole numbers (type `int`). `m` is a `Fraction`. `b` is a `Fraction` too, because an `int` minus a `Fraction` times an `int` is a `Fraction`.
3. *Why `Fraction` and not `/`?* `Fraction(6, 3)` is the exact rational number 2. The division `6 / 3` in Python gives the float `2.0`. Here the two agree in value. For a slope such as `1/3`, the fraction stays exact and the float does not.
4. *What does the program establish?* The numbers 2, 3, 11, 8 and 7 for these inputs. It does not check that the line passes through the second point; one more line of code does that (below).
5. *What is the mathematics behind each line?* `m` is the slope formula; `b` is `y_1 = m x_1 + b` solved for b; `m * 4 + b` is substitution at `x = 4`.

**By hand, every step.** Predict each printed value before running.

1. `m`: rise `13 − 7 = 6`, run `5 − 2 = 3`, `6/3 = 2`. Prediction: `2`.
2. `b`: `7 − 2 × 2 = 7 − 4 = 3`. Prediction: `3`.
3. `m * 4 + b`: `2 × 4 + 3 = 8 + 3 = 11`. Prediction: `11`.
4. `2 * (3 + 1)`: parentheses first, `3 + 1 = 4`; then `2 × 4 = 8`. Prediction: `8`.
5. `2 * 3 + 1`: multiplication first, `2 × 3 = 6`; then `6 + 1 = 7`. Prediction: `7`.

Check by a different route: the lesson's text states the results as 2, 3, 11, 8 and 7, and the run below prints the same.

**In Python, line by line.** The lesson's program with a label on each `print` and four lines added.

<!-- run:008-18 -->
```python
from fractions import Fraction

x1, y1 = 2, 7
x2, y2 = 5, 13
m = Fraction(y2 - y1, x2 - x1)
b = y1 - m * x1
print("slope m:", m)
print("intercept b:", b)
print("value at 4:", m * 4 + b)
print("g(f(3)) as arithmetic:", 2 * (3 + 1))
print("f(g(3)) as arithmetic:", 2 * 3 + 1)

print("check at the second point:", m * x2 + b == y2)
print("types:", type(x1).__name__, type(m).__name__, type(b).__name__)
print("with / instead of Fraction:", (y2 - y1) / (x2 - x1))
print("a slope that is not whole:", Fraction(4 - 3, 3 - 0), "| with /:", (4 - 3) / (3 - 0))
```

<!-- out:008-18 -->
```text
slope m: 2
intercept b: 3
value at 4: 11
g(f(3)) as arithmetic: 8
f(g(3)) as arithmetic: 7
check at the second point: True
types: int Fraction Fraction
with / instead of Fraction: 2.0
a slope that is not whole: 1/3 | with /: 0.1234567890053333
```

Line by line, with the value of every name after each line:

- `x1, y1 = 2, 7`: **tuple assignment**. The right side `2, 7` is a pair; Python assigns its first part to `x1` and its second to `y1`. After the line: `x1` is 2, `y1` is 7.
- `x2, y2 = 5, 13`: `x2` is 5, `y2` is 13.
- `m = Fraction(y2 - y1, x2 - x1)`: Python first evaluates the two arguments, `13 - 7` to 6 and `5 - 2` to 3, then builds `Fraction(6, 3)`, which it reduces to 2. After the line: `m` is the fraction 2. It prints as `2`, not `2/1`.
- `b = y1 - m * x1`: `m * x1` is `2 × 2 = 4`; `7 − 4 = 3`. After the line: `b` is the fraction 3.
- The five `print` lines show 2, 3, 11, 8 and 7.
- `m * x2 + b == y2` is the check that the lesson's program leaves out: does the line pass through the second point? It prints `True`.
- The `types` line prints `int Fraction Fraction`.
- `(y2 - y1) / (x2 - x1)` uses ordinary division and prints `2.0`: the same value as a float.
- The last line computes a slope that is not a whole number, through `(0, 3)` and `(3, 4)`: the fraction is exactly `1/3`; the float prints as `0.1234567890053333`, a rounded value.

**Common mistake.** A tuple assignment with the wrong number of values, or a slope written without the parentheses.

<!-- run:008-19 -->
```python
try:
    x1, y1 = 2, 7, 9
except ValueError as e:
    print(type(e).__name__, "-", e)

x1, y1 = 2, 7
x2, y2 = 5, 13
print("with parentheses:   ", (y2 - y1) / (x2 - x1))
print("without parentheses:", y2 - y1 / x2 - x1)
```

<!-- out:008-19 -->
```text
ValueError - too many values to unpack (expected 2)
with parentheses:    2.0
without parentheses: 9.6
```

The first error: three values on the right, two names on the left. Python reports `ValueError - too many values to unpack (expected 2)`. The second is silent and worse: `y2 - y1 / x2 - x1` is read as `13 − (7/5) − 2`, because division is done before subtraction, and it prints `9.6`, not the slope 2.0. How to notice: the slope of a line through `(2, 7)` and `(5, 13)` cannot be 9.6, because rising 9.6 per unit over 3 units would raise y by 28.8, not by 6. The repair: put parentheses around the whole top and the whole bottom, or build the slope with `Fraction(top, bottom)`, where the comma separates them.

**Why a researcher cares.** Fitting a line to two measurements by hand, as this program does, is the smallest case of fitting a model to data, and the same three lines (slope, intercept, prediction) are how one makes a quick estimate from two runs of an experiment: two model sizes and their costs, two batch sizes and their speeds. The habit that carries over is the added check line: after computing the parameters, test them on a point, and prefer a point that was not used to compute them. [Chapter 60](../../../tutorial/60_testing_ml_code.md) is about checks of that kind for machine-learning code.

## Worked example

A hypothetical process takes seven seconds for two records and thirteen seconds for five records. Assuming an affine time model, the slope is two seconds per record and the intercept is three seconds. Its prediction for four records is eleven seconds.

An observed time of twelve seconds for four records would have predicted minus observed error `11 - 12 = -1` second and absolute error one second. That mismatch could reflect measurement noise or an incorrect model. A line through the first two observations does not decide which explanation is right. Additional measurements and controlled conditions are needed.

### Step by step: a model from two timings, a prediction, and its error

**Say it aloud.**

- "An affine time model": "time equals slope times records plus intercept", `t = mn + b`.
- "Two seconds per record": the slope with its unit. "Three seconds": the intercept with its unit.
- "Predicted minus observed": `11 − 12 = −1`. Say "the model predicted one second too little" or "the error is negative one second". State the order of the subtraction; the opposite convention (observed minus predicted) is also in use and gives `+1`.
- "Absolute error one second": the size of the error without its sign, `|−1| = 1`.
- How NOT to say it: "the model is wrong by one second, so the process is not linear". One mismatch does not decide between "noise in the measurement" and "wrong model". Say: "the third timing differs from the prediction by one second; I cannot yet tell why."

**How to think about it.**

1. *What are the quantities and units?* n: number of records, a whole number. t: time in seconds. Slope m: seconds per record. Intercept b: seconds (the time for zero records, the setup).
2. *What is assumed?* That time is an affine function of the record count. The lesson says "assuming an affine time model". The whole calculation is conditional on that word.
3. *What is known and what is unknown?* Known: two observations, `(2, 7)` and `(5, 13)`. Unknown: the parameters m and b. Two observations determine two parameters exactly, with nothing left over to test the assumption.
4. *What is a prediction error?* The difference between what the model says and what was measured, at an input where both exist. Here: predicted 11, observed 12.
5. *What can cause an error?* (a) **Measurement noise**: the same job timed twice gives slightly different times. (b) **Model error**: the true relationship is not affine. (c) A mistake in the data or the arithmetic. One error value cannot separate (a) from (b).
6. *What would help separate them?* Repeat measurements at all three record counts under controlled conditions. Stable readings near 12 at four records show that the fitted line misses there, but the original fitting measurements could contain noise. For example, a true affine rule `t(n) = 2n + 4` gives 8, 14 and 12 seconds at 2, 5 and 4 records. Errors of −1 second in the first two readings give the observed 7 and 13, hence the fitted line `2n + 3`. Repeating only the four-record timing would not expose those errors. Compare repeats at every count, then add more counts to check for a pattern of errors that an affine model cannot explain. Repeats provide evidence; they do not by themselves prove that noise is the only cause.
7. *What is it NOT saying?* That the line through the first two timings is "the" right line. Any two of the three timings give a line, and the three lines differ (the program below computes them).

**By hand, every step.**

1. Observations: 2 records took 7 seconds; 5 records took 13 seconds. As points `(n, t)`: `(2, 7)` and `(5, 13)`.
2. Slope: `(13 − 7)/(5 − 2) = 6/3 = 2`. Units: `seconds / records`, so 2 seconds per record.
3. Intercept: `7 = 2 × 2 + b`, so `b = 7 − 4 = 3`. Units: seconds.
4. Model: `t = 2n + 3`.
5. Check with the second observation: `2 × 5 + 3 = 13`. Equal.
6. Prediction at `n = 4`: `2 × 4 + 3 = 11` seconds. (Interpolation: 4 lies between 2 and 5.)
7. Observation at `n = 4`: 12 seconds.
8. Error, predicted minus observed: `11 − 12 = −1` second.
9. Absolute error: `|−1| = 1` second.

Check by a different route: the units. Every term of `2n + 3` must be in seconds: `(2 seconds/record) × (n records)` is seconds, and 3 is in seconds. The error `11 s − 12 s` is in seconds. Consistent.

What the three timings say together. Take each pair of observations and find its line.

1. `(2, 7)` and `(5, 13)`: slope 2, intercept 3 (above).
2. `(2, 7)` and `(4, 12)`: slope `(12 − 7)/(4 − 2) = 5/2`; intercept `7 − (5/2) × 2 = 7 − 5 = 2`.
3. `(4, 12)` and `(5, 13)`: slope `(13 − 12)/(5 − 4) = 1`; intercept `12 − 1 × 4 = 8`.

Three pairs, three different lines: slopes 2, `5/2` and 1; intercepts 3, 2 and 8. If the three points lay on one line, all three pairs would give the same slope. They do not, so no single line passes through all three. Either the measurements carry noise, or the relationship is not affine, or both.

**In Python, line by line.** Plain Python with exact fractions, then NumPy.

<!-- run:008-20 -->
```python
from fractions import Fraction


def line_through(p, q):
    x1, y1 = p
    x2, y2 = q
    m = Fraction(y2 - y1, x2 - x1)
    return m, y1 - m * x1


observations = [(2, 7), (5, 13), (4, 12)]
m, b = line_through(observations[0], observations[1])
print("model from the first two timings: t =", m, "* n +", b)

for n, observed in observations:
    predicted = m * n + b
    error = predicted - observed
    print("n =", n, "| predicted", predicted, "| observed", observed, "| error", error, "| absolute error", abs(error))

for i, j in [(0, 1), (0, 2), (2, 1)]:
    slope, intercept = line_through(observations[i], observations[j])
    print("line through", observations[i], "and", observations[j], ": slope", slope, "| intercept", intercept)
```

<!-- out:008-20 -->
```text
model from the first two timings: t = 2 * n + 3
n = 2 | predicted 7 | observed 7 | error 0 | absolute error 0
n = 5 | predicted 13 | observed 13 | error 0 | absolute error 0
n = 4 | predicted 11 | observed 12 | error -1 | absolute error 1
line through (2, 7) and (5, 13) : slope 2 | intercept 3
line through (2, 7) and (4, 12) : slope 5/2 | intercept 2
line through (4, 12) and (5, 13) : slope 1 | intercept 8
```

Line by line:

- `observations` is a list of three `(n, t)` pairs. `observations[0]` is the first, `observations[1]` the second.
- `m, b = line_through(...)` builds the model from the first two.
- The first loop goes through all three observations. For each it computes the model's prediction, the error (predicted minus observed) and the absolute error. The first two rows have error 0: they check that the calculated line passes through its fitting points, but cannot test whether the process is affine, because any two points with different inputs determine a line. The third row has error −1 on an observation not used in fitting.
- The second loop takes three pairs of positions, `(0, 1)`, `(0, 2)` and `(2, 1)`, and prints the line through each pair of observations.

<!-- run:008-21 -->
```python
import numpy as np

n = np.array([2, 5, 4])
t = np.array([7, 13, 12])
slope, intercept = np.polyfit(n, t, 1)
print("least-squares fit to all three: slope", round(float(slope), 4), "| intercept", round(float(intercept), 4))
predicted = slope * n + intercept
print("errors (predicted - observed):", np.round(predicted - t, 4))
```

<!-- out:008-21 -->
```text
least-squares fit to all three: slope 2.0714 | intercept 3.0714
errors (predicted - observed): [ 0.2143  0.4286 -0.6429]

```

Line by line:

- `np.polyfit(n, t, 1)` with three points cannot pass through all of them. It returns the one line that makes the sum of the squared errors as small as possible, called the **least-squares** line. This is the "later regression" that the lesson mentions; the method is taught later, and here it is only shown.
- `round(float(slope), 4)` rounds to four decimal places for printing.
- The last line prints the three errors of that line. None is zero: the line passes near all three points and exactly through none. Compare with the two-point model, whose errors were 0, 0 and −1.

**Picture.**

![A graph of time in seconds against number of records. A straight line passes through two black points at two records, seven seconds and five records, thirteen seconds. At four records a triangle on the line marks the prediction eleven seconds, and a cross above it marks the observation twelve seconds; a short thick segment joins them, labelled error equals predicted minus observed equals eleven minus twelve equals minus one second.](../../figures/008_time_model.png)

Look first at the two black points: they are the timings used to build the model, and the line passes exactly through them. Then look at `n = 4`. The blue triangle is the model's prediction, 11 seconds. The orange cross is the later observation, 12 seconds. The short thick vertical segment between them is the error; its length is the absolute error, 1 second, and the cross lies above the line because the model predicted too little. The horizontal axis is the number of records and the vertical axis is the time in seconds. Conclusion: an observation held out of fitting checks a prediction on new data. Errors on fitting observations, called **residuals**, can still reveal calculation errors or poor fit. These two fitting points cannot test the affine assumption: their fit is perfect by construction. With three points, unequal pairwise slopes already rule out an exact, noise-free affine relationship, even if all three are used for fitting.

**Common mistake.** Treating a model's error on fitting points as evidence of its accuracy on new data.

<!-- run:008-22 -->
```python
fit_points = [(2, 7), (5, 13)]
new_point = (4, 12)
errors_on_fit_points = [2 * n + 3 - t for n, t in fit_points]
error_on_new_point = 2 * new_point[0] + 3 - new_point[1]
print("errors on the two points used to build the model:", errors_on_fit_points)
print("error on the point not used:", error_on_new_point)
```

<!-- out:008-22 -->
```text
errors on the two points used to build the model: [0, 0]
error on the point not used: -1
```

The errors on the two fitting points are `[0, 0]`. Reporting "zero error on these two fitting points" checks agreement there, but gives no evidence that the process is affine: any two points with different inputs are fitted exactly by some line. The error on the point that was held back is −1; here it is the only error on data not used to choose the line. How to notice: ask of every reported error "was this point used to choose the parameters?" The repair: check the fit for calculation errors, then assess predictions on observations kept aside before fitting.

**Why a researcher cares.** To assess performance on new data, measure errors on observations that were not used for training or model selection. Training errors remain useful for checking the fit and the calculation. A network with millions of parameters can fit its training data very closely, as the line fits its two points exactly, and that fit says little about new inputs. [Chapter 42](../../../tutorial/42_evaluation.md) explains how to evaluate performance on held-out data. The other habit from this example is to state the sign convention of an error (predicted minus observed, or the reverse) wherever a number is reported, because the two conventions differ by a sign and both appear in papers and libraries.

## Mental model

Think of a function as a mapping from each allowed input to exactly one output. Its graph records the mapping as coordinate pairs; a line is a special case with constant change per unit input. Composition connects mappings in a chosen order. A measured model is a proposed mapping whose agreement with reality needs evidence.

## Speaking the language

Read `f(x)` as “f of x,” then explain it as “the output of function f at input x.” Read `g(f(x))` as “g of f of x”: apply f first, then g. Say **domain** for allowed inputs and **range** for attained outputs. Say **slope** for change in output per unit input and **intercept** for the output at zero in this affine line. Do not confuse an inverse function with a reciprocal.

## Translation practice

Translate the mathematical output `f(4)` for `f(x) = 2x + 3` to the expression `2 * 4 + 3`. Translate the line's units into words: if input counts records and output measures seconds, its slope measures seconds per record. Repair “two fitting points prove the model”: two points with different x coordinates determine the fitted nonvertical straight line, but additional observations and assumptions are needed to validate the process model.

## Exercises

1. For `f(x) = 3x - 4`, find `f(0)`, `f(2)`, and `f(-1)`.
2. Give the real domain and range of `f(x) = x^2`, then repeat with domain restricted to `{0, 2, 3}`.
3. Find slope and intercept for the line through `(1, 4)` and `(3, 10)`.
4. Find the predicted y value at x equal to two on that line. Is it interpolation or extrapolation relative to the two given points?
5. Why does the line through `(2, 1)` and `(2, 5)` fail to define y as a function of x?
6. Let `f(x) = x - 2` and `g(x) = x^2`. Calculate `g(f(3))` and `f(g(3))`.
7. Solve for the inverse of `f(x) = 4x - 8` over the real numbers.
8. A process has `t(n) = 5 + 0.5n` seconds for nonnegative integer n. Interpret both constants and compute `t(6)`. Does the formula imply that the measured process must follow this rule for arbitrarily large n?
9. Let `f(x) = x + 3` and `g(x) = 4x`. Read `g(f(2))` aloud, describe its operation order, and translate it into one Python arithmetic expression. Contrast it with `f(g(2))`.

## Worked solutions

1. `f(0) = -4`, `f(2) = 2`, and `f(-1) = -7`.
2. For all real inputs, the range is all nonnegative real numbers. For domain `{0, 2, 3}`, the range is `{0, 4, 9}`.
3. Slope is `(10 - 4)/(3 - 1) = 3`. Using the first point, `4 = 3 × 1 + b`, so `b = 1`. The line is `y = 3x + 1`.
4. `y = 3 × 2 + 1 = 7`. Since two lies between one and three, it is interpolation.
5. Input two would have two distinct outputs, one and five. The horizontal change is zero, so the finite slope formula also has an undefined denominator.
6. `f(3) = 1`, so `g(f(3)) = 1`. `g(3) = 9`, so `f(g(3)) = 7`. The composition order changes the result.
7. Set `y = 4x - 8`, add eight, and divide by four: `x = (y + 8)/4`. Therefore `f^(-1)(y) = (y + 8)/4`. Composing either way recovers the original input.
8. Five seconds is fixed setup; 0.5 seconds per record is the assumed marginal time. `t(6) = 8` seconds. The algebra extends, but observations and contextual assumptions determine the real range where the model is credible.
9. “g of f of two”: first add three to two, then multiply by four. Python is `4 * (2 + 3)`, giving twenty. The reverse composition uses `4 * 2 + 3` and gives eleven. The notation's outer function is applied last.

**A correction to the text above.** Worked solution 5 says the slope formula "has an undefined denominator". The denominator is defined: `2 − 2 = 0`. The numerator is `5 − 1 = 4`, so it is the quotient `4/0`, and thus the slope, that is undefined.

**A correction to the text above.** Worked solution 8 says "seconds per record", but exercise 8 does not say what n counts. The slope is 0.5 seconds per unit of n; it is seconds per record only if n counts records. "Marginal time" means the added time for one extra unit: `t(n + 1) − t(n) = (5 + 0.5n + 0.5) − (5 + 0.5n) = 0.5` seconds. The fixed time is `t(0) = 5` seconds, and `t(6) = 5 + 0.5 × 6 = 8` seconds.

## Checkpoint

Derive the line through `(2, 9)` and `(6, 17)`, predict its output at x equal to four, and give the inverse rule. The line is `y = 2x + 5`, the prediction is thirteen, and the inverse is `(y - 5)/2`. Explain why a good fit to two points alone does not validate extrapolation. Then complete the [foundation assessment](../../assessments/01_foundations.md).

**Worked explanation for the checkpoint.** Try the explanation yourself before reading this answer. Two points with different x-coordinates always determine one nonvertical line. A perfect fit at those two inputs therefore does not establish that the process is affine. For these points, the line is `2x + 5`. Build another rule by adding `(x − 2)(x − 6)`.

1. At x = 2, the added term has factor `2 − 2 = 0`, so the output is still `2 × 2 + 5 = 9`.
2. At x = 6, the added term has factor `6 − 6 = 0`, so the output is still `2 × 6 + 5 = 17`.
3. At x = 8, the line gives `2 × 8 + 5 = 21`. The added term is `(8 − 2)(8 − 6) = 6 × 2 = 12`, so the other rule gives `21 + 12 = 33`.

Both rules fit the observations and disagree at an unobserved input. Multiplying the added term by any fixed real number leaves both fitting points unchanged. At any fixed input outside `[2, 6]`, the product is nonzero, so its multiples can make the prediction differ from the line by any amount. More observations or assumptions about the process are needed. Notebook Try it 5 checks these numbers; Problem 5 below gives an oral version of the argument.

[Previous lesson](007_expressions_equations_and_inequalities.md) · [Course map](../../COURSE_MAP.md)

Continue with [sets intervals and logic](../02_algebra/009_sets_intervals_and_logic.md) after the foundation assessment.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a function, a graph or a fitted line appears.

1. **What is the function, as a mapping?** What goes in (kind of object, units), what comes out (kind, units), and is there exactly one output for each allowed input?
2. **What is the domain?** Which inputs are allowed by the formula, and which by the context? Which inputs have actually been observed?
3. **What is the range, and is information lost?** Do two inputs share an output? If so, the function cannot be undone.
4. **On a graph: what is on each axis, in which units, at which scale?** Read the axis numbers before judging steepness.
5. **For a line: what are the slope and the intercept, with units?** Slope: output units per input unit. Intercept: the output at input zero. Is input zero even inside the domain that makes sense?
6. **Where did the parameters come from?** From a definition, or from fitting to observations? If fitted: to which points, and how many more points than parameters were there?
7. **Is this prediction an interpolation or an extrapolation?** How far is the new input from the observed inputs, compared with their spread?
8. **For a composition: what is the order, and does each intermediate value lie in the next function's domain?**
9. **For a piecewise rule: do the pieces cover the domain, and do formulas agree wherever pieces overlap?** Check which pieces include each boundary.
10. **What do the fitting residuals check, and what was tested on observations kept out of fitting?** Separate checking the fit from assessing predictions on new data.

### Where this lives in real systems

Each pointer below was opened and read for this lesson.

- **A function with one output per input, built by composition.** [code/03_affine_examples.py](../../../code/03_affine_examples.py): `relu` (lines 7 and 8), `neuron` (lines 11 to 13) and `affine` (lines 20 and 21). A neuron is `relu(affine(x))`: a piecewise function applied after an affine one. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), sections 3.1, 3.2 and 3.4, builds a network from these.
- **A piecewise function with an explicit boundary rule.** [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 298 to 305: `lr_schedule` returns `peak * (step + 1) / warmup` while `step < warmup` and another formula afterwards.
- **A piecewise function written with `min`.** [code/transformer.py](../../../code/transformer.py), lines 318 to 321: `noam_lr` takes the smaller of two expressions. [Chapter 10](../../../tutorial/10_training_and_inference.md), section 10.5, reads it as two pieces: for small steps the second term is smaller and the rate "rises linearly"; for large steps the first term is smaller; the two are equal at `step = warmup`.
- **Slope as change in output per change in input.** [Math 3A](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), sections B.1 to B.3, with this lesson's own numbers (the rule `2x + 3` at the inputs 2 and 5).
- **Plotting, scale and honest axes.** [Math 1C: Graphing](../../../tutorial/00_math_foundations_1c_graphing.md), sections C.2, C.3, C.7, C.8 and C.16.
- **Fitted relationship versus extrapolation.** [Chapter 64](../../../tutorial/64_ai_research_as_science.md), section 64.4, and [Chapter 49](../../../tutorial/49_reproducing_papers.md), section 49.4.

### A small investigation

**Question.** The lesson says that extrapolation "often requires a stronger assumption". How much worse is it, in numbers, when the true rule is almost a line but not exactly?

**Setup.** Suppose the true time for n records is `t(n) = 3 + 2n + n^2/100` seconds: the lesson's model plus a small extra term (for example, a per-record cost that grows slowly as the job gets larger). A person measures at `n = 2` and `n = 5` only, fits the straight line through those two points, and uses it to predict.

**Prediction (written before running).** The extra term is small near the measurements (`5^2/100 = 0.25` seconds), so inside the measured range the line should be off by a few hundredths of a second at most. At `n = 50` the extra term alone is `2500/100 = 25` seconds, so the line should be off by more than 10 seconds.

**Method.** Compute the fitted line exactly with fractions. Actual record counts are integers. To inspect the curve between them, extend the same formula to real n and sample it at half-steps inside the range (2, 2.5, 3, 3.5, 4, 4.5, 5). These fractional inputs are curve samples, not record counts. Report the whole-record errors separately. Also test outside inputs 0, 10, 50 and 100.

**Criterion (decided before running).** The prediction holds if the largest absolute error on the chosen inside grid is below 0.05 seconds and the absolute error at `n = 50` is above 10 seconds.

<!-- run:008-23 -->
```python
from fractions import Fraction


def true_time(n):
    return 3 + 2 * n + Fraction(n * n, 100)


x1, x2 = 2, 5
m = (true_time(x2) - true_time(x1)) / (x2 - x1)
b = true_time(x1) - m * x1
print("fitted line: slope", m, "=", float(m), "| intercept", b, "=", float(b))

inside = [Fraction(k, 2) for k in range(4, 11)]
errors_inside = [m * n + b - true_time(n) for n in inside]
print("errors inside the range:", [float(e) for e in errors_inside])
print("largest absolute error on the half-step grid:", float(max(abs(e) for e in errors_inside)))
record_counts = list(range(2, 6))
record_errors = [m * n + b - true_time(n) for n in record_counts]
largest_record_error = max(abs(e) for e in record_errors)
print("whole-record errors:", [(n, float(e)) for n, e in zip(record_counts, record_errors)])
print("largest absolute whole-record error:", float(largest_record_error),
      "| at n =", [n for n, e in zip(record_counts, record_errors) if abs(e) == largest_record_error])

for n in [0, 10, 50, 100]:
    error = m * n + b - true_time(n)
    print("n =", n, "| line", float(m * n + b), "| true", float(true_time(n)), "| error", float(error))
```

<!-- out:008-23 -->
```text
fitted line: slope 207/100 = 2.07 | intercept 29/10 = 2.9
errors inside the range: [0.0, 0.0125, 0.02, 0.0225, 0.02, 0.0125, 0.0]
largest absolute error on the half-step grid: 0.0225
whole-record errors: [(2, 0.0), (3, 0.02), (4, 0.02), (5, 0.0)]
largest absolute whole-record error: 0.02 | at n = [3, 4]
n = 0 | line 2.9 | true 3.0 | error -0.1
n = 10 | line 23.6 | true 24.0 | error -0.4
n = 50 | line 106.4 | true 128.0 | error -21.6
n = 100 | line 209.9 | true 303.0 | error -93.1
```

How to read the program: `inside` is the list of the seven inputs 2, 2.5, …, 5 as exact fractions (`Fraction(k, 2)` for k from 4 to 10). `errors_inside` holds line minus true rule at each of them. `max(abs(e) for e in errors_inside)` is the largest of their absolute values. `record_counts` lists the integers 2 through 5; `zip` pairs each with its error. The last list uses the same trailing `if` filter as the step-rule example: it keeps an input n only if `abs(e) == largest_record_error` is true. `float(...)` converts an exact fraction to binary floating point for decimal display.

**Result.** The prediction held by the criterion decided in advance. On the sampled half-step grid, the largest absolute error is 0.0225 seconds at `n = 3.5`. For whole record counts from 2 through 5, the largest absolute error is 0.02 seconds, at n = 3 and n = 4. At `n = 50` the line predicts 106.4 seconds and the true time is 128 seconds: an error of −21.6 seconds. At `n = 100` the error is −93.1 seconds. The fitted slope, 2.07, and intercept, 2.9, are both close to the "true" 2 and 3, which is exactly why the line looks trustworthy near the data.

Derive the error before interpreting it. Error means fitted line minus true rule:

1. Subtract: `(2.07n + 2.9) − (3 + 2n + n^2/100)`.
2. Remove the parentheses and collect terms: `−0.01n^2 + (2.07 − 2)n + (2.9 − 3) = −0.01n^2 + 0.07n − 0.1`.
3. Put every term over 100: `(−n^2 + 7n − 10)/100 = −(n^2 − 7n + 10)/100`.
4. The error is zero at the two fitted inputs, 2 and 5. That suggests the factors `(n − 2)` and `(n − 5)`: each is zero at one of those inputs. Their product has leading term `n^2`, matching the polynomial inside the parentheses. Check this proposed product by expanding: `(n − 2)(n − 5) = n^2 − 5n − 2n + 10 = n^2 − 7n + 10`.
5. Therefore the error is `−(n − 2)(n − 5)/100`. These steps use exact decimal numbers, not rounded coefficients.

**What this shows and what it does not.** The error formula is zero at both measurements, small between them, and growing like the square of the distance outside them. (You can check: at `n = 50`, `−(48)(45)/100 = −21.6`.) The run shows how a deviation that is invisible inside the measured range becomes large outside it. It does not show that extrapolation always fails; if the true rule were exactly affine, every error would be zero. It also does not show that interpolation is always this good: a true rule that oscillates between the measurements would make the interpolation poor too.

**What would have changed my mind.** An inside error comparable to the outside error. That would have meant that distance from the data is not what drives the error for this kind of rule.

### Say it in one minute

"A function is a rule that gives exactly one output for each allowed input. The allowed inputs are its domain; the outputs it really produces are its range. Two inputs may share an output, but then the function cannot be undone; an inverse exists only when each output comes from one input. A graph is the set of points with the input as the horizontal coordinate and the output as the vertical one. A straight line that is not vertical is y equals m x plus b. The slope m is the change in output per unit change in input, rise over run, and it carries units: output units per input unit. The intercept b is the output at input zero. Two points with different x fix exactly one such line: slope first, then the intercept from one point, then a check with the other. But two points do not show that the real process is a line. Predicting between the known inputs is interpolation, beyond them is extrapolation. Extrapolation often requires a stronger assumption because it extends away from observations; neither kind is guaranteed accurate. Composing functions means feeding one's output to the next; in g of f of x, f acts first, and the order matters. A piecewise function uses different formulas on different regions, with explicit boundary inclusion and agreement wherever regions overlap. The neural-network examples in this lesson compose affine functions with the piecewise ReLU function."

## More practice, fully worked

Try each problem on paper before reading its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Find the equation of the line through `(−1, 5)` and `(3, −3)`. Check it.

*Solution.*

1. The x-coordinates −1 and 3 differ, so a nonvertical line exists.
2. Rise: `−3 − 5 = −8`.
3. Run: `3 − (−1) = 3 + 1 = 4`. (Subtracting a negative adds, lesson 003.)
4. Slope: `m = −8/4 = −2`.
5. Intercept from the first point: `5 = (−2) × (−1) + b`, so `5 = 2 + b`, so `b = 3`.
6. The line is `y = −2x + 3`.
7. Check with the second point: `−2 × 3 + 3 = −6 + 3 = −3`. Equal to its y.

A second check, by meaning: the slope is negative, and y does fall (from 5 to −3) as x rises (from −1 to 3). And at `x = 0`, one unit to the right of the first point, y should be `5 − 2 = 3`: the intercept.

**Problem 2 (by hand, inverse).** For `f(x) = 5 − 3x`, find `f(0)`, `f(2)` and `f(−1)`, then find the inverse function and check it.

*Solution.*

1. `f(0) = 5 − 3 × 0 = 5`.
2. `f(2) = 5 − 3 × 2 = 5 − 6 = −1`.
3. `f(−1) = 5 − 3 × (−1) = 5 + 3 = 8`.
4. For the inverse, name the output: `y = 5 − 3x`.
5. Add `3x` to both sides: `y + 3x = 5`.
6. Subtract y from both sides: `3x = 5 − y`.
7. Divide both sides by 3: `x = (5 − y)/3`. So `f^(-1)(y) = (5 − y)/3`.
8. Check with the values above: `f^(-1)(−1) = (5 + 1)/3 = 2`, and `f(2)` was −1. `f^(-1)(8) = (5 − 8)/3 = −1`, and `f(−1)` was 8. `f^(-1)(5) = 0`, and `f(0)` was 5.
9. Check with symbols: `f^(-1)(f(x)) = (5 − (5 − 3x))/3 = (3x)/3 = x`.

An inverse exists because every step from `y = 5 − 3x` to `x = (5 − y)/3` was reversible: each output comes from exactly one input. Note also that `1/f(2) = 1/(−1) = −1` while `f^(-1)(2) = (5 − 2)/3 = 1`: the reciprocal and the inverse are different.

**Problem 3 (domain, range, invertibility).** Let `h(x) = x^2 + 1`. (a) Give its range on the domain `{−1, 0, 1, 2}`. (b) Give its range on all real numbers. (c) Does h have an inverse function on the domain of part (a)? On the domain `{0, 1, 2}`?

*Solution.*

(a) Outputs: `h(−1) = 1 + 1 = 2`; `h(0) = 0 + 1 = 1`; `h(1) = 1 + 1 = 2`; `h(2) = 4 + 1 = 5`. As a set, with the repeated 2 listed once: `{1, 2, 5}`.

(b) A square is zero or more, so `x^2 + 1` is one or more: no output is below 1. And every `y ≥ 1` is an output: take `x = √(y − 1)`, which is a real number because `y − 1 ≥ 0`; then `x^2 + 1 = (y − 1) + 1 = y`. So the range is every real number that is 1 or more, written `y ≥ 1`.

(c) On `{−1, 0, 1, 2}`: no. The output 2 comes from two inputs, −1 and 1, so "the input that gives 2" is not a single number. On `{0, 1, 2}`: the outputs are 1, 2 and 5, all different. Each output comes from exactly one input, so the inverse exists: it sends 1 to 0, 2 to 1 and 5 to 2. Restricting the domain removed the ambiguity, as the lesson says about squaring.

**Problem 4 (find and repair the error).** A solution reads: "Line through `(1, 2)` and `(3, 8)`. Slope `= (3 − 1)/(8 − 2) = 2/6 = 1/3`. Intercept: `b = 2 − 1/3 × 1 = 5/3`. Line: `y = x/3 + 5/3`." Find the error, show how a check would have caught it, and repair it.

*Solution.*

1. The slope is upside down: the solution divided the change in x (`3 − 1`) by the change in y (`8 − 2`). Slope is rise over run: the change in y on the top.
2. The intercept step is carried out correctly for the slope that was used; the error is inherited.
3. A check at the first point passes: `1/3 + 5/3 = 6/3 = 2`. It must pass, because b was computed from that point.
4. A check at the second point fails: `3/3 + 5/3 = 8/3`, which is not 8. This is the check that catches the error.
5. A sanity check would also have caught it: from `x = 1` to `x = 3`, y rises by 6 over 2 units, so the slope must be 3, well above 1.
6. Repair: `m = (8 − 2)/(3 − 1) = 6/2 = 3`. Then `2 = 3 × 1 + b` gives `b = −1`. The line is `y = 3x − 1`.
7. Check at the second point: `3 × 3 − 1 = 8`. Equal.

**Problem 5 (explain aloud).** Explain to a colleague, in under a minute and without writing, why two measured points determine a straight line but do not show that the process is linear.

*Model answer.* "A straight line that is not vertical has two free numbers: its slope and its intercept. Each measured point gives me one equation in those two unknowns. With two points at different inputs I have two equations and two unknowns, and there is exactly one solution: one line. So the line is determined. But notice what that means: for ANY two points I would have found a line, whatever process produced them. The fit is perfect by construction, so it is no evidence that the process is a line. Many curves also pass through the same two points and disagree with the line elsewhere. This lesson's curve differs a little between the points and a lot far outside them. That is an example, not a guarantee: two observations alone place no bound on the error between them or beyond them. For this two-point fit, a third measurement kept out of fitting tests a prediction on new data. The three points also let me check the exact affine assumption: if their pairwise slopes differ, no line passes through all three, even if I later fit a line using them all. Noise can still explain the mismatch, so I need repeated measurements. These checks concern the inputs I measured."

A good answer distinguishes a perfect two-point fit, a check of the exact affine assumption with three points, and a prediction checked on data kept out of fitting. It also states why measurement noise needs investigation.

**Problem 6 (coding).** Write a function `predict(p, q, x)` that returns the value at x of the line through the points p and q, together with the word "observed", "interpolation" or "extrapolation". Use integer or `Fraction` coordinates and prediction input. It should refuse two points with the same x-coordinate, distinguishing identical points from a vertical pair.

*Solution.* Think first: the slope formula needs different x-coordinates, so test that first and raise an error with a clear message otherwise. The kind depends only on where x lies relative to the two known inputs, whichever of them is smaller.

<!-- run:008-24 -->
```python
from fractions import Fraction


def predict(p, q, x):
    """Predict from distinct x-coordinates; all inputs must be integers or Fractions."""
    x1, y1 = p
    x2, y2 = q
    if x1 == x2:
        if y1 == y2:
            raise ValueError("the two points are identical; they do not determine a unique line")
        raise ValueError("the two points have the same x but different y; no function of x passes through both")
    m = Fraction(y2 - y1, x2 - x1)
    b = y1 - m * x1
    low, high = min(x1, x2), max(x1, x2)
    if x == x1 or x == x2:
        kind = "observed"
    elif low < x < high:
        kind = "interpolation"
    else:
        kind = "extrapolation"
    return m * x + b, kind


for x in [2, 4, 5, 50, 0]:
    print("x =", x, "->", predict((2, 7), (5, 13), x))
print("points given in the other order:", predict((5, 13), (2, 7), 4))
print("exercise 4 of the lesson:", predict((1, 4), (3, 10), 2))

for p, q in [((2, 1), (2, 5)), ((2, 5), (2, 5))]:
    try:
        predict(p, q, 3)
    except ValueError as e:
        print(type(e).__name__, "-", e)
```

<!-- out:008-24 -->
```text
x = 2 -> (Fraction(7, 1), 'observed')
x = 4 -> (Fraction(11, 1), 'interpolation')
x = 5 -> (Fraction(13, 1), 'observed')
x = 50 -> (Fraction(103, 1), 'extrapolation')
x = 0 -> (Fraction(3, 1), 'extrapolation')
points given in the other order: (Fraction(11, 1), 'interpolation')
exercise 4 of the lesson: (Fraction(7, 1), 'interpolation')
ValueError - the two points have the same x but different y; no function of x passes through both
ValueError - the two points are identical; they do not determine a unique line
```

How to read it: `raise ValueError(...)` stops the function with an error that carries the message; it is how a function refuses an input outside its domain. `elif` means "else, if": it is tested only when the `if` above it was false. `min` and `max` put the two known inputs in order, so the function works whichever point is given first. The output shows a pair for each call: the predicted value as a `Fraction` and the kind. `Fraction(11, 1)` is the number 11; Python shows a `Fraction` inside a tuple in this long form. The value at 4 is 11 (interpolation), at 50 it is 103 (extrapolation), and at 0 it is 3 (extrapolation: the intercept lies outside the observed inputs 2 to 5). The two final calls show different failures. A vertical pair would give one input two outputs. Identical points allow many lines: both `y = x + 3` and `y = 2x + 1` pass through `(2, 5)`, so the prediction is not uniquely determined.

**Problem 7 (connects to machine learning).** A neuron with one input computes `a(x) = relu(2x − 4)`, where `relu(z) = max(0, z)`. (a) Compute `a(1)`, `a(2)`, `a(3)` and `a(5)`. (b) Write `a` as a composition of two named functions and say which acts first. (c) Write `a` as a piecewise function of x. (d) Does `a` have an inverse function on all real numbers?

*Solution.*

(a) Work from the inside out each time.

1. `x = 1`: inner `2 × 1 − 4 = −2`; `max(0, −2) = 0`. So `a(1) = 0`.
2. `x = 2`: inner `2 × 2 − 4 = 0`; `max(0, 0) = 0`. So `a(2) = 0`.
3. `x = 3`: inner `2 × 3 − 4 = 2`; `max(0, 2) = 2`. So `a(3) = 2`.
4. `x = 5`: inner `2 × 5 − 4 = 6`; `max(0, 6) = 6`. So `a(5) = 6`.

(b) Let `z(x) = 2x − 4` (affine: slope 2, intercept −4). Then `a(x) = relu(z(x))`. The affine function z acts first; relu acts on its output.

(c) `relu(z)` is z when `z > 0` and 0 otherwise. So the rule for a changes where `2x − 4` changes sign. Solve `2x − 4 > 0`: add 4, `2x > 4`; divide by positive 2, `x > 2`. Therefore `a(x) = 2x − 4` for `x > 2`, and `a(x) = 0` for `x ≤ 2`. The boundary `x = 2` belongs to the second piece; both formulas give 0 there, so the graph has a corner at `(2, 0)` and no jump.

(d) No. Every input `x ≤ 2` gives the output 0 (for example `a(1) = a(2) = 0`), so the output 0 does not determine the input. On the restricted domain `x > 2`, multiply by positive 2 and subtract 4 to get `y = 2x − 4 > 0`. Conversely, each `y > 0` gives `x = (y + 4)/2 > 2`. Thus the restricted function's range, and the inverse's input domain, is `y > 0`. Its inverse is `a^(-1)(y) = (y + 4)/2` on that domain. Input `y = 0` is excluded: the formula would return `x = 2`, outside the restricted domain.

<!-- run:008-25 -->
```python
import numpy as np


def z(x):
    return 2 * x - 4


def relu(v):
    return np.maximum(0, v)


xs = np.array([1, 2, 3, 5])
print("x:        ", xs)
print("z(x):     ", z(xs))
print("relu(z(x)):", relu(z(xs)))


def piecewise(x):
    return 2 * x - 4 if x > 2 else 0


print("piecewise formula:", [piecewise(int(x)) for x in xs])
print("inverse on x > 2, applied to the outputs 2 and 6:", (2 + 4) / 2, (6 + 4) / 2)
```

<!-- out:008-25 -->
```text
x:         [1 2 3 5]
z(x):      [-2  0  2  6]
relu(z(x)): [0 0 2 6]
piecewise formula: [0, 0, 2, 6]
inverse on x > 2, applied to the outputs 2 and 6: 3.0 5.0
```

The array version and the piecewise formula agree: 0, 0, 2, 6. The same `relu`, defined with `np.maximum(0, z)`, is in [code/03_affine_examples.py](../../../code/03_affine_examples.py), lines 7 and 8, and `neuron` in lines 11 to 13 of that file is this composition with several inputs. The corner at `x = 2` is what a network gains from the piecewise function: [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.2, shows that without it a stack of affine maps is still one affine map.

**Problem 8 (hard: composing two affine functions).** Let `f(x) = m_1 x + b_1` and `g(x) = m_2 x + b_2`. (a) Show that `g(f(x))` is affine, and give its slope and intercept. (b) Check the formula on Chapter 3's example, `s = 2x + 1` followed by `y = 3s − 4`. (c) When are `g(f(x))` and `f(g(x))` the same function?

*Solution.*

(a) Work from the inside out with symbols.

1. `f(x) = m_1 x + b_1`.
2. g multiplies its input by `m_2` and adds `b_2`. Its input is the whole expression `m_1 x + b_1`: `g(f(x)) = m_2 (m_1 x + b_1) + b_2`.
3. Distribute `m_2`: `m_2 m_1 x + m_2 b_1 + b_2`.
4. Group: `(m_2 m_1) x + (m_2 b_1 + b_2)`.

This has the form "number times x plus number", so it is affine. Its slope is `m_2 m_1`: the slopes multiply. Its intercept is `m_2 b_1 + b_2`: the first intercept is scaled by the second slope, and then the second intercept is added.

(b) Here `m_1 = 2`, `b_1 = 1`, `m_2 = 3`, `b_2 = −4`. Slope: `3 × 2 = 6`. Intercept: `3 × 1 + (−4) = −1`. So the composition is `6x − 1`, which is what Chapter 3, section 3.2, gets by substitution. Check with a number, `x = 2`: `s = 2 × 2 + 1 = 5`, then `y = 3 × 5 − 4 = 11`; and `6 × 2 − 1 = 11`. Equal.

(c) By the same steps with the roles swapped, `f(g(x)) = (m_1 m_2) x + (m_1 b_2 + b_1)`. The slopes are equal, because `m_2 m_1 = m_1 m_2`. So the two compositions are the same function exactly when the intercepts are equal: `m_2 b_1 + b_2 = m_1 b_2 + b_1`. For the lesson's pair, `f(x) = x + 1` and `g(x) = 2x`: the left side is `2 × 1 + 0 = 2` and the right side is `1 × 0 + 1 = 1`. Not equal, so the order matters, and the difference `2 − 1 = 1` is the constant gap seen earlier. An example where the order does not matter: `f(x) = x + 1` and `g(x) = x + 5`; both intercepts are `1 × 1 + 5 = 6` and `1 × 5 + 1 = 6`, and both compositions are `x + 6`.

Why this matters: the slope rule "slopes multiply under composition" is the one-input form of the chain rule, which later lessons on calculus state for curved functions, and which is the arithmetic behind training a network.

**Problem 9 (hard: a schedule as a piecewise affine function).** A **training step** is one update of a model's weights using data. The **learning rate** is the number that scales the update; it is not a speed in steps per second. A **schedule** chooses that number for each step. Here `peak` is the target learning rate, and `warmup` counts the initial steps over which the rate rises to that target. We express the output in learning-rate units: an intercept has those units, and a slope has learning-rate units per training step.

The warmup rule in [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 300 to 305, without its cosine option, is: `rate(step) = peak × (step + 1)/warmup` when `step < warmup`, and `rate(step) = peak` otherwise. The domain is the nonnegative integer steps `0, 1, 2, …`. Take `peak = 0.01` and `warmup = 200`. (a) Write the first piece in the form `m × step + b` and interpret m and b with units. (b) Which piece owns `step = 200`? (c) Does the rate change between the last warmup step and the first step after it?

*Solution.*

(a) Distribute: `peak × (step + 1)/warmup = (peak/warmup) × step + peak/warmup`. With the numbers, `peak/warmup = 0.01/200 = 0.00005`. So the first piece is `0.00005 × step + 0.00005`. The slope m is 0.00005 of learning rate per step: each step raises the rate by that amount. The intercept b is 0.00005: the rate at step 0, the first step. (The intercept is not 0 because of the `+ 1`: the schedule never uses a rate of exactly zero.)

(b) The condition of the first piece is `step < 200`, a strict inequality. 200 does not satisfy it, so step 200 belongs to the second piece, and `rate(200) = 0.01`.

(c) Because steps are integers, 199 is the last input in the first piece. Compare it with the first input in the second piece, 200. At `step = 199`: `0.00005 × 199 + 0.00005 = 0.00005 × 200 = 0.01`. At `step = 200`: 0.01. Those consecutive integer steps have equal rates: warmup reaches the peak at step 199. This is a statement about the discrete schedule. If the formulas were extended to real inputs, they would disagree at the boundary 200: `0.00005 × 200 + 0.00005 = 0.01005`, whereas the second formula gives 0.01. The difference is `0.01 − 0.01005 = −0.00005`.

<!-- run:008-26 -->
```python
from fractions import Fraction


def rate(step, peak, warmup):
    """lr_schedule of code/12_optimization_experiments.py without the cosine option."""
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    return peak


peak, warmup = Fraction(1, 100), 200
m = rate(1, peak, warmup) - rate(0, peak, warmup)
b = rate(0, peak, warmup)
print("slope per step:", m, "=", float(m), "| value at step 0:", b, "=", float(b))
print("same slope later in the warmup:", rate(150, peak, warmup) - rate(149, peak, warmup))
print("rate at steps 198, 199, 200, 201:", [str(rate(s, peak, warmup)) for s in [198, 199, 200, 201]])
print("first piece's formula at 199:", m * 199 + b, "| slope after the warmup:", rate(301, peak, warmup) - rate(300, peak, warmup))
```

<!-- out:008-26 -->
```text
slope per step: 1/20000 = 5e-05 | value at step 0: 1/20000 = 5e-05
same slope later in the warmup: 1/20000
rate at steps 198, 199, 200, 201: ['199/20000', '1/100', '1/100', '1/100']
first piece's formula at 199: 1/100 | slope after the warmup: 0
```

In `if warmup and step < warmup:`, Python treats zero as false and nonzero numbers as true. `and` tests the second part only if the first is true. Thus `warmup = 0` skips the division and returns `peak`; a positive warmup uses the first piece only before its boundary.

The run agrees: the slope is `1/20000` per step everywhere in the warmup (Python prints the float as `5e-05`, which is scientific notation for 0.00005, lesson 006), the value at step 0 is the same number, the rate reaches `1/100` at step 199 and stays there, and the slope after the warmup is 0. A piecewise function with affine pieces is described completely by its domain, the region where each piece applies (including boundary locations and which piece includes each boundary), and the slope and intercept of each piece.

## Notebook

The companion notebook [pq008_functions_coordinates_and_lines.ipynb](../../../notebooks/prereq_steps/pq008_functions_coordinates_and_lines.ipynb) is the workbench for this lesson. It follows the same order and runs selected calculations with values that you can change (marked `# <- edit me`). Run the remaining calculations, including the three-point least-squares fit, the small investigation and the warmup schedule, from their Python blocks in this lesson. The notebook generates the six lesson figures, adds a plot of the line through two points with different x-coordinates that you choose, labels your prediction input as observed, interpolation or extrapolation, and ends with five "Try it" exercises with worked answers that run. Its source is the plain-text file `pq008_functions_coordinates_and_lines.py` beside it; [notebooks/README.md](../../../notebooks/README.md#running-them-locally) explains how to open it and keep the pair in step.

Run Step 0 once at the start of a Python session. After editing a marked value, rerun its cell and the cells below it. If you change f in Step 1, derive and update its inverse in Step 2 before rerunning; the checks and Step 3's graph use your current f. The lesson figures show the supplied examples, while the plots in Steps 3, 5 and 8 follow your edits. Step 0 keeps the generated PNG contents in memory before removing its temporary folder, so the image cells can run again after a complete pass. The notebook's explanations describe the supplied values; compare your edited outputs with your new predictions.

## Sources

**Primary sources**

All were opened on 2026-12-08. The file runs/prereq_steps_20261208/008_sources_checked.md (local/historical artifact omitted) records, for each one, the claim it supports and the phrase on the page.

1. Jay Abramson, *College Algebra 2e*, OpenStax, section 3.1 "Functions and Function Notation". <https://openstax.org/books/college-algebra-2e/pages/3-1-functions-and-function-notation>. Supports: a function gives exactly one output for each input; domain and range; parentheses in `f(x)` do not mean multiplication; the vertical line test; one-to-one functions (sections "A function is a rule with one output per input" and "Coordinates and graphs").
2. *College Algebra 2e*, section 2.1 "The Rectangular Coordinate Systems and Graphs". <https://openstax.org/books/college-algebra-2e/pages/2-1-the-rectangular-coordinate-systems-and-graphs>. Supports: axes, origin, ordered pairs, plotting by moving along x and then along y (section "Coordinates and graphs").
3. *College Algebra 2e*, section 4.1 "Linear Functions". <https://openstax.org/books/college-algebra-2e/pages/4-1-linear-functions>. Supports: slope as change in output over change in input; `f(x) = mx + b` with b the value at zero; units of slope; the slope of a vertical line is undefined and a vertical line is not a function (sections "Slope as change per unit input" and "Intercept and the equation of a line").
4. *College Algebra 2e*, section 4.3 "Fitting Linear Models to Data". <https://openstax.org/books/college-algebra-2e/pages/4-3-fitting-linear-models-to-data>. Supports: the definitions of interpolation and extrapolation and the caution about predicting outside the data (section "Interpolation and extrapolation").
5. *College Algebra 2e*, section 3.4 "Composition of Functions". <https://openstax.org/books/college-algebra-2e/pages/3-4-composition-of-functions>. Supports: `f(g(x))` is read "f of g of x"; the two orders are in general different functions; the domain of a composition (section "Composition and piecewise rules").
6. *College Algebra 2e*, section 3.2 "Domain and Range". <https://openstax.org/books/college-algebra-2e/pages/3-2-domain-and-range>. Supports: the definition of a piecewise function; absolute value written in two pieces (same section).
7. *College Algebra 2e*, section 3.7 "Inverse Functions". <https://openstax.org/books/college-algebra-2e/pages/3-7-inverse-functions>. Supports: `f^(-1)(f(x)) = x`; the raised −1 is not an exponent; restricting the domain of the square function to get an inverse (section "A function is a rule with one output per input").
8. Wikipedia, "Linear function". <https://en.wikipedia.org/wiki/Linear_function>. Supports: the two meanings of "linear function" and the name "affine function" for the first (section "Intercept and the equation of a line").
9. Python Software Foundation, *The Python Tutorial* (3.13), chapter 5 "Data Structures". <https://docs.python.org/3.13/tutorial/datastructures.html>. Supports: tuple packing and sequence unpacking need as many names as values; a set is an unordered collection with no duplicate elements (sections "Calculator experiment" and "Coordinates and graphs").
10. Python Software Foundation, *The Python Standard Library* (3.13), "fractions — Rational numbers" and "Built-in Types". <https://docs.python.org/3.13/library/fractions.html> and <https://docs.python.org/3.13/library/stdtypes.html>. Supports: exact rational arithmetic and the zero-denominator error; `abs(x)` is the absolute value.
11. NumPy Developers, *NumPy v2.5 Manual*, `numpy.interp`. <https://numpy.org/doc/2.5/reference/generated/numpy.interp.html>. Supports: linear interpolation between sample points; outside them the default return value is the first or last sample value (section "Interpolation and extrapolation").
12. NumPy Developers, *NumPy v2.5 Manual*, `numpy.polyfit` and `numpy.maximum`. <https://numpy.org/doc/2.5/reference/generated/numpy.polyfit.html> and <https://numpy.org/doc/2.5/reference/generated/numpy.maximum.html>. Supports: least-squares polynomial fit with coefficients highest power first; element-wise maximum (sections "Intercept and the equation of a line", "Worked example", "Composition and piecewise rules").
13. PyTorch Contributors, *PyTorch 2.15 documentation*, `torch.nn.ReLU`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html>. Supports: the rectified linear unit is `max(0, x)` (section "Composition and piecewise rules").
14. Ashish Vaswani and seven co-authors, "Attention Is All You Need", arXiv:1706.03762 (submitted 12 June 2017; version 7 read at <https://arxiv.org/html/1706.03762v7>), section 5.3. Supports: the learning rate rises linearly for the first warmup steps and then decreases (the schedule cited under "Where this lives in real systems").

**Secondary sources to expand with**

- *College Algebra 2e*, OpenStax (free online), chapters 3 and 4: many graded exercises on function notation, domain and range, slope, linear models, composition and inverses, with answers.
- [Math 1C: Graphing](../../../tutorial/00_math_foundations_1c_graphing.md) in this repository: sixteen small units on the coordinate plane, tables, slope, lines and honest axes, each with a plot to make yourself.
- [Math 3A: From a change to a gradient](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) in this repository: continues from the slope between two points to the slope at one point.

**Unverified**

- Nothing in the added text is left unverified. The wording of error messages (`'int' object is not callable`, `too many values to unpack (expected 2)`) is as printed by Python 3.13.5 on the machine where the snippets were run; other versions may word them differently.

[Previous lesson](007_expressions_equations_and_inequalities.md) · [Course map](../../COURSE_MAP.md)

**Sources reopened for the review repairs (2026-12-08).**

- [Python 3.13 fractions](https://docs.python.org/3.13/library/fractions.html): "numerator and denominator are instances of" `numbers.Rational`. This supports the integer-or-Fraction contract for the two-argument constructor.
- [Python 3.13 built-in types](https://docs.python.org/3.13/library/stdtypes.html): false values include "zero of any numeric type"; `and` "only evaluates the second argument if the first one is true". This supports the warmup explanation. For an omitted range step, "it defaults to `1`"; for an omitted start, "it defaults to `0`". This supports the neighbouring-pair indices.
- [Python 3.13 floating-point tutorial](https://docs.python.org/3.13/tutorial/floatingpoint.html): numbers are "represented in computer hardware as base 2 (binary) fractions". This supports the corrected float descriptions.

**Sources opened for the second review repairs (2026-12-08).**

- [SciPy, “Extrapolation tips and tricks”](https://docs.scipy.org/doc/scipy/tutorial/interpolate/extrapolation_examples.html): “uses constant extrapolation”. This describes the default endpoint extension by `numpy.interp`.
- [NumPy 2.5, `numpy.interp`](https://numpy.org/doc/2.5/reference/generated/numpy.interp.html): “Value to return for x < xp[0], default is fp[0].” The right-hand default is the last sample value.
- [NumPy 2.5, `numpy.polyfit`](https://numpy.org/doc/2.5/reference/generated/numpy.polyfit.html): “Polynomial coefficients, highest power first.” This supports the degree argument and returned coefficient order.
- [PyTorch 2.15, `torch.nn.Dropout`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html): “The zeroed elements are chosen independently for each forward call”. This supports the distinction between fixed parameters and fixed random choices.
- [Cambridge Dictionary, pronunciation of “affine”](https://dictionary.cambridge.org/pronunciation/english/affine): “/əˈfaɪn/” for UK and US English. The stressed syllable is “fine”.

**Sources opened for the third review repairs (2026-12-09).**

- [Python 3.13, `tempfile`](https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory): “The directory can be explicitly cleaned up by calling the `cleanup()` method.” This explains why retaining filenames after cleanup broke the notebook's second pass.
- [IPython, `Image`](https://ipython.readthedocs.io/en/stable/api/generated/IPython.display.html#IPython.display.Image): “Create a PNG/JPEG/GIF/WEBP image object given raw data.” The notebook now retains PNG bytes and displays them with `Image(data=...)` after removing the temporary files.


**Sources opened for the check after the third repair (2026-12-09).**

- [Python 3.13, list comprehensions](https://docs.python.org/3.13/tutorial/datastructures.html#list-comprehensions): a comprehension has “zero or more `for` or `if` clauses”. Its example keeps pairs “if they are not equal”. This supports the explanation of the trailing filter in `008-16` and `008-23`.
- [NumPy 2.5, `numpy.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html): “Returns num evenly spaced samples, calculated over the interval [start, stop].” This supports the notebook's revised plotting intervals.
- [SymPy, Core](https://docs.sympy.org/latest/modules/core.html): “SymPy cannot determine the mathematical ordering of symbolic expressions.” This explains why ordinary Python `if` and `max` are excluded from the notebook's symbolic composition cell. The permitted polynomial edits run on both numbers and symbols.
