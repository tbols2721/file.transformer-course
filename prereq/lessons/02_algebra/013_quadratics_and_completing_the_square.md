# 013 Quadratics and completing the square

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same calculation in Python explained line by line, and a picture. Every snippet marked as runnable was run to produce the output shown under it. Run each one yourself, and predict its output first.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 012. You need polynomial expansion and factoring, the zero-product property, principal square roots, and real domains. Recall that `√u` denotes the nonnegative real root when u≥0, and `√(x²)=|x|`.

## Learning goals

Solve quadratic equations by factoring, completing the square, and the quadratic formula. Derive the formula rather than only memorize it. Read vertex form to find extrema and classify real roots. Interpret squared error as an objective and distinguish exact results from numerical approximations.

## Quadratic expressions and quadratic equations

A real **quadratic polynomial** has the form `q(x)=ax²+bx+c`, with fixed real coefficients and `a≠0`. A **quadratic equation** sets such a polynomial equal to zero. If a=0, the equation is linear or constant, and division by a is invalid.

When a factored form is available, use it. `x²-5x+6=0` becomes `(x-2)(x-3)=0`, giving two or three. But `x²-2x-1=0` does not have integer roots. We need a method that does not depend on guessing integer factors.

The key identity is `(x+h)²=x²+2hx+h²`. The middle coefficient tells you which square to create: h must be half that coefficient when the x² coefficient is one.

### Step by step: what a quadratic is, and how factoring solves one

This part slows the section down. It covers four ideas in order: the form `ax²+bx+c`, the difference between an expression and an equation, solving by factoring, and the identity `(x+h)²=x²+2hx+h²` that the rest of the lesson depends on.

#### Idea 1: the form `q(x)=ax²+bx+c`

**Say it aloud.** Read `q(x)=ax²+bx+c` symbol by symbol: "q of x equals a x squared, plus b x, plus c." Read it by meaning: "to get the output, square the input and scale that by a; scale the input by b; add both to the constant c." Read `a≠0` as "a is not zero."

Two readings are wrong, and both are common:

- `ax²` is not "a x, all squared." The exponent belongs only to the symbol directly before it, so `ax²` means `a·(x²)`. With a=2 and x=3, `a·(x²)` is `2·9=18`. The other reading, `(ax)²`, is `6²=36`. Say "a times x squared" and pause before "squared" only if you mean `(ax)²`, which must then be written with parentheses.
- `x²` is not "x times two." With x=3, `x²` is `3·3=9` and `2x` is `6`. Lesson 006 made this distinction; it matters in every line below.

**How to think about it.** Ask these questions in this order.

1. *What kind of object is each symbol?* The letters a, b and c are **coefficients**: fixed numbers chosen before any calculation starts. The letter x is the **input**: it varies. The letter q names a **function**: a rule that gives one output for each allowed input. `q(x)` is a number, the output at the input x.
2. *Which names go with which term?* `ax²` is the **quadratic term** and a is the **quadratic coefficient**, also called the **leading coefficient**. `bx` is the **linear term** and b is the **linear coefficient**. `c` is the **constant term**. The constant term is the output at input zero, because `q(0)=a·0+b·0+c=c`.
3. *What is fixed and what varies?* In `q(x)=2x²-8x+5` the numbers 2, -8 and 5 are fixed. Only x moves.
4. *What would break it?* If a=0 the quadratic term disappears and `q(x)=bx+c` is a line. Every later step that divides by a would then divide by zero. That is why the definition demands `a≠0`. It places no demand on b or c: `x²` alone (a=1, b=0, c=0) is a quadratic.
5. *What is the smallest example?* `q(x)=x²`. Its outputs at -2, -1, 0, 1, 2 are 4, 1, 0, 1, 4. The outputs fall, reach zero, and rise again. A line cannot do that. This turn is the whole reason quadratics matter.
6. *What is it not saying?* The form says nothing about whether the quadratic has roots, or where its lowest point is. Those facts are hidden in a, b and c. The rest of the lesson is a method to make them visible.

Reading the coefficients needs care with signs. Write the polynomial with plus signs between terms first, then read off. For `x²-5x+6`, rewrite as `1·x² + (-5)·x + 6`. So a=1, b=-5, c=6. The coefficient b is -5, not 5: the sign belongs to the coefficient.

#### Idea 2: an expression is not an equation

**Say it aloud.** `x²-5x+6` is "x squared minus five x plus six." It is an **expression**: it has a value once x is given. `x²-5x+6=0` is "x squared minus five x plus six equals zero." It is an **equation**: a statement that is true for some inputs and false for others.

**How to think about it.** An expression answers "how much?" An equation asks "for which x?" The answer to an equation is a **solution set**: the set of all allowed inputs that make the statement true. A number in that set is called a **solution** of the equation and a **root** or **zero** of the polynomial. This difference decides which moves are legal:

- To an *equation* you may do the same *reversible* thing to both sides: an operation that can be undone, such as adding 9 to both sides (undone by subtracting 9) or dividing both sides by a nonzero number (undone by multiplying by it again). The solution set is preserved. An operation that cannot be undone can change the solution set. Start from `x=2`, whose solution set is `{2}`. Multiplying both sides by 0 gives `0=0`, which is true for every real x. Squaring both sides gives `x²=4`, which is also true at x=-2. Taking the principal square root of both sides is reversible when both sides are nonnegative (squaring undoes it there), which is why the next section may take the square root of both sides of `(x-1)²=2`.
- To an *expression* there are no two sides. The only legal move is to rewrite it as something equal for every x (add 9 and subtract 9). The value is preserved.

The next section uses both moves, and mixing them up is the most common error there.

#### Idea 3: solving `x²-5x+6=0` by factoring

The original text says the equation "becomes `(x-2)(x-3)=0`, giving two or three." Here is every step inside that sentence.

**By hand, every step.**

1. Write the goal. Find every real x with `x²-5x+6=0`.
2. Look for a factored form `(x+m)(x+n)`. Expand it with the distributive law (lesson 011): `(x+m)(x+n) = x² + nx + mx + mn = x² + (m+n)x + mn`.
3. Match coefficients. The expansion must equal `x² - 5x + 6` for every x, so the x coefficients agree, `m+n=-5`, and the constants agree, `mn=6`.
4. List integer pairs whose product is 6: `(1,6)`, `(2,3)`, `(-1,-6)`, `(-2,-3)`.
5. Compute each sum: `1+6=7`, `2+3=5`, `-1-6=-7`, `-2-3=-5`. Only the last pair has sum -5.
6. So m=-2 and n=-3, and `x²-5x+6=(x-2)(x-3)`.
7. Check the factoring by expanding: `(x-2)(x-3) = x² - 3x - 2x + 6 = x² - 5x + 6`. It matches.
8. Rewrite the equation: `(x-2)(x-3)=0`.
9. Apply the **zero-product property** (lesson 011): a product of real numbers is zero exactly when at least one factor is zero. So `x-2=0` or `x-3=0`.
10. Solve each: add 2 to both sides of the first, giving x=2. Add 3 to both sides of the second, giving x=3.
11. State the solution set: `{2, 3}`.
12. Check by a different route, substitution into the original left side. At x=2: `2²-5·2+6 = 4-10+6 = 0`. At x=3: `3²-5·3+6 = 9-15+6 = 0`. Both are zero.

"Giving two or three" means: x equals two or x equals three. The word "or" is the logical or of lesson 009. It does not mean the answer is uncertain. Both numbers are solutions.

**In Python, line by line.** This is plain Python, with no imports. It evaluates the polynomial two ways at six inputs.

<!-- run:013-01 -->
```python
def q(x):
    return x**2 - 5*x + 6

for x in range(0, 6):
    expanded = q(x)
    factored = (x - 2) * (x - 3)
    print(x, expanded, factored, expanded == 0)
```
<!-- out:013-01 -->
```text
0 6 6 False
1 2 2 False
2 0 0 True
3 0 0 True
4 2 2 False
5 6 6 False
```

Three Python words here are new in this course, so each is defined at its first use.

- `def q(x):` starts a **function definition**. It makes a rule named `q` with one input named `x`. Nothing is calculated yet. The indented line below it is the rule's body. Say: "define q of x."
- `return x**2 - 5*x + 6` is the body. When the rule is used, Python computes this expression and hands the value back to the caller. `**` is the power operator and `*` is multiplication; Python never multiplies by juxtaposition, so `5x` would be an error. Say: "return x to the power two, minus five times x, plus six."
- `for x in range(0, 6):` starts a **loop**. `range(0, 6)` produces the integers 0, 1, 2, 3, 4, 5. It starts at the first number and stops *before* the second. The indented lines below run once for each value, with the name `x` bound to that value. Say: "for x in range zero to six, six not included."
- `expanded = q(x)` **calls** the function: it runs the rule with the current x and binds the result to the name `expanded`. On the first pass x is 0 and `expanded` is 6.
- `factored = (x - 2) * (x - 3)` computes the factored form at the same x. On the first pass it is `(-2)·(-3)=6`.
- `print(x, expanded, factored, expanded == 0)` shows four values on one line. `expanded == 0` is a comparison. Its value is `True` or `False`. Remember: one `=` assigns a name, two `==` ask a question.

Read the output as a table. Column two always equals column three, so the two forms agree at these six inputs. The last column is `True` only at x=2 and x=3. The outputs 6, 2, 0, 0, 2, 6 also read the same forwards and backwards. That mirror pattern is the symmetry studied in the vertex section.

Six agreeing inputs do not prove the two forms equal for every real x. Step 7 above proves it, by algebra. The run is a check that would have caught a slip.

#### Idea 4: the identity `(x+h)²=x²+2hx+h²`

**Say it aloud.** "The square of x plus h equals x squared, plus two h x, plus h squared." By meaning: "squaring a sum gives the two squares and twice the product of the parts." The word **identity** means the two sides are equal for every value of x and h, not only for some.

**How to think about it.** Read the identity from right to left, because that is how the lesson uses it. Suppose an expression starts `x² + (some number)·x`. Compare with `x² + 2h·x`. The number in front of x is `2h`, so h is *half* of it. The square is then complete once `h²` is present. That is the sentence in the original text: "h must be half that coefficient when the x² coefficient is one." The condition "when the x² coefficient is one" matters. If the expression starts `2x²`, the comparison with `x²+2hx` fails, and the leading coefficient must be factored out first.

**By hand, every step.** First with numbers, x=10 and h=3.

1. Left side: `(10+3)² = 13² = 169`.
2. Right side, first term: `10² = 100`.
3. Right side, second term: `2·3·10 = 60`.
4. Right side, third term: `3² = 9`.
5. Add: `100+60+9 = 169`. The sides agree.

Now with symbols.

1. `(x+h)²` means `(x+h)(x+h)`. This is the definition of squaring.
2. Distribute the first parenthesis over the second: `x·(x+h) + h·(x+h)`. Distributive law.
3. Distribute again inside each part: `x·x + x·h + h·x + h·h`. Distributive law, twice.
4. Reorder the factors of the third product: `h·x = x·h`. Multiplication is commutative.
5. Collect the two equal middle terms: `x·h + x·h = 2hx`.
6. Write the squares: `x² + 2hx + h²`.

Check by a different route: put h=-1 into the result. It gives `x² - 2x + 1`. Expand `(x-1)(x-1)` directly: `x² - x - x + 1 = x² - 2x + 1`. The same.

**In Python, line by line.** This snippet uses `fractions.Fraction` from the standard library, as lessons 011 and 012 did, so the arithmetic is exact.

<!-- run:013-02 -->
```python
from fractions import Fraction

x = Fraction(7, 2)
h = Fraction(-5, 2)
left = (x + h)**2
right = x**2 + 2*h*x + h**2
print("x =", x, " h =", h)
print("x + h =", x + h)
print("(x + h)**2 =", left)
print("x**2 =", x**2, " 2*h*x =", 2*h*x, " h**2 =", h**2)
print("x**2 + 2*h*x + h**2 =", right)
print(left == right)
```
<!-- out:013-02 -->
```text
x = 7/2  h = -5/2
x + h = 1
(x + h)**2 = 1
x**2 = 49/4  2*h*x = -35/2  h**2 = 25/4
x**2 + 2*h*x + h**2 = 1
True
```

- `from fractions import Fraction` makes the name `Fraction` available. A `Fraction` stores an exact ratio of two integers.
- `x = Fraction(7, 2)` binds x to seven halves. `h = Fraction(-5, 2)` binds h to negative five halves. A negative, non-integer h is chosen on purpose: an identity must survive awkward inputs.
- `left = (x + h)**2` adds first, because of the parentheses: `7/2 - 5/2 = 1`. Then it squares: 1.
- `right = x**2 + 2*h*x + h**2` computes the three terms and adds them. The fourth printed line shows the pieces: `49/4`, `-35/2` and `25/4`. By hand, with denominator 4: `49/4 - 70/4 + 25/4 = 4/4 = 1`.
- `print(left == right)` shows `True`.

**Common mistake.** Writing `(x+h)² = x² + h²`, with the middle term `2hx` left out. The run below shows how wrong that is at x=10, h=3.

<!-- run:013-03 -->
```python
x, h = 10, 3
print("(x + h)**2          =", (x + h)**2)
print("x**2 + h**2         =", x**2 + h**2)
print("the missing 2*h*x   =", 2*h*x)
print("x**2 + 2*h*x + h**2 =", x**2 + 2*h*x + h**2)
```
<!-- out:013-03 -->
```text
(x + h)**2          = 169
x**2 + h**2         = 109
the missing 2*h*x   = 60
x**2 + 2*h*x + h**2 = 169
```

The wrong version gives 109 and the true value is 169. The difference is exactly the missing middle term, 60. How to notice the mistake: test any claimed identity at one input where neither x nor h is zero. (At h=0 the wrong version agrees by accident, which is why a test at zero proves nothing.) The repair: write the square as a product of two parentheses and distribute, as in the symbol steps above.

**Why a researcher cares.** The quadratic is the first function in this course whose graph turns around, so it is the first one that can have a lowest point. Training a model means finding inputs (the parameters) that make an error function low, and the most used error function for predicting numbers is a sum of squares. The main tutorial's first chapter fits a line by lowering exactly such a function: see `line_loss` at lines 54–57 of [`code/00_foundations.py`](../../../code/00_foundations.py), used by [Foundations: what AI, machine learning and deep learning are](../../../tutorial/00_foundations_ai_ml_deep_learning.md). The identity is used there too. Expand one squared error with p for the prediction and y for the target: `(p-y)² = p² - 2py + y²`. The middle term `-2py` is the only term in which the prediction meets the data. The mistake above deletes that term and leaves an error function that no longer compares the two.

## Complete a square while preserving equality

Solve `x²-2x-1=0`:

```text
x² - 2x = 1
x² - 2x + 1 = 2        add one to both sides
(x-1)² = 2
x-1 = √2 or x-1 = -√2
x = 1+√2 or x = 1-√2.
```

The ± symbol abbreviates both choices: `x=1±√2`. It is not an extra operation performed once with an unspecified sign. Taking a square root of both sides yields `|x-1|=√2`; resolving that absolute value supplies the two possibilities. The principal square root itself is only the nonnegative value.

For an expression rather than an equation, add and subtract the same constant inside the expression:

```text
x² + 6x + 2
= (x² + 6x + 9) - 9 + 2
= (x+3)² - 7.
```

This rewriting identity is called **completing the square**. It exposes a minimum without taking any derivative: a square is nonnegative, so the expression is at least -7, attained at x=-3.

### Step by step: completing the square, on an equation and on an expression

The section above does two different jobs with the same idea. First it solves an *equation*, `x²-2x-1=0`. Then it rewrites an *expression*, `x²+6x+2`. This part takes them one at a time, then looks at the symbols `√` and `±`, because most errors with quadratics are errors in reading those two symbols.

#### The picture first: why it is called "completing the square"

**Picture.** Look at the blue square first. Its sides have length x, so its area is `x²`. The two orange strips are each 3 wide and x long, so together they have area `3x+3x=6x`. Blue and orange together have area `x²+6x`. They form a square with one corner missing. The hatched corner, drawn with a dashed border, is the missing piece: it is 3 by 3, with area 9. Adding it makes one large square with side `x+3` and area `(x+3)²`. Conclude: `x²+6x+9=(x+3)²`, and the number to add is the square of *half* the x coefficient, because the `6x` was split into two equal strips.

![A blue square of side x, two orange strips of 3 by x along its top and right sides, and a hatched 3 by 3 corner with a dashed border that completes one large square of side x plus 3](../../figures/013_area_model.png)

**Moving picture.** [The missing corner completes the square](../../viz/pages/013_completing_the_square.html) Split the 6x rectangle into strips of width 3 and move one to the top of the x² square; the missing corner has area 9. This gives x² + 6x + 2 = (x + 3)² − 7 and, by algebra for all real x, the minimum −7 at x = −3. The area picture uses positive lengths. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for positive x and b, 2 questions to answer before you look, and a Python program that prints the same numbers. First halve 6, square the result, and rewrite x² + 6x + 2 by hand without changing its value.

The picture uses positive lengths. The algebra holds for every real x and every real coefficient, including negative ones, because it rests on the identity `(x+h)²=x²+2hx+h²`, which was proved above with the distributive law and no picture.

#### Job 1: solve the equation `x²-2x-1=0`

**Say it aloud.** Read the plan in one sentence before any algebra: "Move the constant to the right, add the square of half the x coefficient to both sides, write the left side as a square, then undo the square." Read `(x-1)²=2` as "the square of x minus one equals two," and by meaning: "the number x minus one, multiplied by itself, gives two."

**How to think about it.** Ask in order.

1. *What kind of problem is this?* An equation. So the legal move is "do the same reversible thing to both sides" (Idea 2 above).
2. *Can it be factored with integers?* Try: the pairs with product -1 are `(1,-1)` only, and their sum is 0, not -2. No. So a method that does not guess is needed.
3. *What do I want the left side to look like?* A square, `(x+h)²`, because an equation of the form "a square equals a number" can be solved by a square root.
4. *What is h?* Half of the x coefficient. The x coefficient is -2, so h=-1.
5. *What is missing?* `h²=1`.
6. *What must stay true?* Whatever is added to the left is added to the right.

**By hand, every step.**

1. Start: `x² - 2x - 1 = 0`.
2. Add 1 to both sides, to move the constant: `x² - 2x = 1`. Adding the same number to both sides keeps the solution set.
3. Read the x coefficient: -2. Take half: `-2/2 = -1`. This is h.
4. Square it: `(-1)² = 1`. This is the number that completes the square.
5. Add 1 to both sides: `x² - 2x + 1 = 1 + 1`.
6. Simplify the right side: `x² - 2x + 1 = 2`.
7. Recognise the left side. With h=-1 the identity reads `(x-1)² = x² - 2x + 1`. So the equation is `(x-1)² = 2`.
8. Take the principal square root of both sides. Both sides are nonnegative, and equal nonnegative numbers have equal principal square roots: `√((x-1)²) = √2`.
9. Simplify the left side with the rule from the prerequisites, `√(u²)=|u|`: `|x-1| = √2`.
10. Unpack the absolute value (lesson 003: `|u|` is the distance of u from zero). A number at distance `√2` from zero is `√2` or `-√2`. So `x-1 = √2` or `x-1 = -√2`.
11. Add 1 to both sides of each: `x = 1+√2` or `x = 1-√2`.
12. Check by substitution, a different route. For `x=1+√2`: `x² = (1+√2)² = 1 + 2√2 + 2 = 3+2√2`, by the identity with h=√2. Then `x² - 2x - 1 = (3+2√2) - (2+2√2) - 1 = 0`. For `x=1-√2`: `x² = 1 - 2√2 + 2 = 3-2√2`, and `x² - 2x - 1 = (3-2√2) - (2-2√2) - 1 = 0`. Both check.

Steps 8 to 10 are the ones that are usually done silently and usually done wrong. The square root in step 8 is one operation with one nonnegative result. The two solutions appear in step 10, from the absolute value, not from the square root.

**Say it aloud.** Read `x=1±√2` as "x equals one plus or minus the square root of two," then say what it abbreviates: "x equals one plus root two, or x equals one minus root two." Read `√2` as "the square root of two" or "root two," meaning the one positive number whose square is two, about 1.414. Do not say "the square root of two is plus or minus 1.414." `√2` is one number. The equation `u²=2` has two solutions, `√2` and `-√2`; the symbol `√2` names only the first.

**In Python, line by line.** The snippet follows the hand steps for any equation of the form `x² + p·x + r = 0` that has real roots. If `right_side` comes out negative (for example p=0, r=1, which is `x²+1=0`), no real number squares to it and `math.sqrt` stops the program with `ValueError: math domain error`; the formula section below shows that error and how to test for the case first. The exact part uses `Fraction`. The square root uses `math.sqrt`, which returns a **float**: a number stored in binary with about 16 significant decimal digits, so usually a close approximation and not the exact value.

<!-- run:013-04 -->
```python
from fractions import Fraction
import math

# x**2 + p*x + r = 0 with p = -2 and r = -1
p = Fraction(-2)
r = Fraction(-1)

right_side = -r                    # move the constant: x**2 + p*x = -r
half = p / 2                       # half of the x coefficient
square = half**2                   # the number that completes the square
right_side = right_side + square   # add it to both sides
print("half of p     :", half)
print("its square    :", square)
print("(x + half)**2 =", right_side)

size = math.sqrt(right_side)       # a float: the principal square root
root_plus = float(-half) + size
root_minus = float(-half) - size
print("sqrt          :", size)
print("roots         :", root_plus, root_minus)
for x in (root_plus, root_minus):
    print("residual at", round(x, 6), "is", x**2 + float(p)*x + float(r))
```
<!-- out:013-04 -->
```text
half of p     : -1
its square    : 1
(x + half)**2 = 2
sqrt          : 1.4142135623730951
roots         : 2.414213562373095 -0.41421356237309515
residual at 2.414214 is 0.0
residual at -0.414214 is 2.220446049250313e-16
```

- `import math` makes the functions of the `math` module available, here `math.sqrt`.
- A line that starts with `#` is a **comment**. Python ignores it. Text after `#` on a code line is also a comment.
- `p = Fraction(-2)` and `r = Fraction(-1)` hold the x coefficient and the constant exactly. With one argument, `Fraction(-2)` is the fraction -2/1.
- `right_side = -r` is hand step 2. After it, `right_side` is 1.
- `half = p / 2` is hand step 3. After it, `half` is -1. Say: "half is p divided by two."
- `square = half**2` is hand step 4: 1.
- `right_side = right_side + square` is hand step 5. The name `right_side` is **rebound**: the right side of the `=` is computed first with the old value, 1+1, and the name then refers to the new value 2. In mathematics `r = r + 1` is a false statement; in Python it is an instruction.
- The third printed line, `(x + half)**2 = 2`, is hand step 7 with the numbers filled in: `(x-1)²=2`.
- `size = math.sqrt(right_side)` is hand step 8. It converts the fraction 2 to a float and returns `1.4142135623730951`. That is not exactly `√2`; no float is, because `√2` is irrational (lesson 010) and every float is a ratio of integers.
- `root_plus = float(-half) + size` and `root_minus = float(-half) - size` are hand steps 10 and 11. `float(-half)` turns the fraction 1 into the float `1.0`.
- The last loop substitutes each root into the original left side, `x**2 + float(p)*x + float(r)`, written with p and r so that it stays right when you change them. This value is called the **residual**. `round(x, 6)` returns x rounded to six decimal places for display; it does not change `x`.

Look at the two residuals. One is `0.0`. The other is `2.220446049250313e-16`, which means `2.22…×10^(-16)`. It is not zero, although the mathematics says the residual of an exact root is zero. The float `-0.41421356237309515` is a neighbour of `1-√2`, not `1-√2` itself. The last section of the lesson deals with how to judge such a residual.

#### Job 2: rewrite the expression `x²+6x+2`

**How to think about it.** This is an expression. There is no second side, so nothing can be "added to both sides." The value must not change. The only way to bring in the needed 9 is to add 9 and subtract 9 in the same expression, which adds zero in total.

**By hand, every step.**

1. Start: `x² + 6x + 2`.
2. Read the x coefficient: 6. Half of it: 3. Square of that: 9.
3. Add zero in the form `9 - 9`: `x² + 6x + 9 - 9 + 2`. Adding zero does not change a value.
4. Group the first three terms: `(x² + 6x + 9) - 9 + 2`. Addition is associative.
5. Recognise the group with the identity, h=3: `(x+3)² - 9 + 2`.
6. Combine the constants: `-9 + 2 = -7`. Result: `(x+3)² - 7`.
7. Check at two inputs. At x=0: the original gives `0+0+2=2`; the result gives `3²-7=2`. At x=1: `1+6+2=9` and `4²-7=9`.

Now read the minimum from the rewritten form. This is a short proof, so each claim is stated with its reason.

1. *To show:* for every real x, `x²+6x+2 ≥ -7`, and the value -7 is reached only at x=-3.
2. For every real x, `(x+3)² ≥ 0`. Reason: a real number times itself is never negative (positive times positive is positive, negative times negative is positive, zero times zero is zero).
3. Subtract 7 from both sides: `(x+3)² - 7 ≥ -7`. Subtracting the same number from both sides keeps an inequality.
4. The left side equals `x²+6x+2` for every x, by steps 1 to 6 above. So `x²+6x+2 ≥ -7`.
5. Equality holds exactly when `(x+3)²=0`, which holds exactly when `x+3=0` (zero-product property with two equal factors), that is, x=-3.
6. Check: at x=-3 the original gives `9-18+2=-7`.

The word "attained" in the original matters. "The expression is at least -7" is a bound. "Attained at x=-3" says the bound is reached. Both together make -7 the **minimum value**, and -3 the **minimizer**. A bound that is never reached is not a minimum.

**In Python, line by line.**

<!-- run:013-05 -->
```python
for x in range(-5, 3):
    original = x**2 + 6*x + 2
    completed = (x + 3)**2 - 7
    print(x, original, completed, original == completed)
```
<!-- out:013-05 -->
```text
-5 -3 -3 True
-4 -6 -6 True
-3 -7 -7 True
-2 -6 -6 True
-1 -3 -3 True
0 2 2 True
1 9 9 True
2 18 18 True
```

- `for x in range(-5, 3):` runs the indented lines with x equal to -5, -4, …, 2. The stop value 3 is not included.
- `original = x**2 + 6*x + 2` is the expression as given. `completed = (x + 3)**2 - 7` is the rewritten form.
- The last column is `True` on every line: the two forms agree at these eight integers.

Read the second column down: -3, -6, -7, -6, -3, 2, 9, 18. The smallest value, -7, is on the line for x=-3, as the proof says. The values on either side of that line match in pairs (-6 and -6, -3 and -3). Eight inputs are evidence, not proof; the proof is the six steps above.

**Common mistake.** Adding the completing number to one side of an equation only. For `x²-2x=1`, someone writes `x²-2x+1=1`, hence `(x-1)²=1`, hence x=2 or x=0. The run below substitutes both pairs of candidates into the original equation.

<!-- run:013-06 -->
```python
import math

# Wrong: add 1 to the left side only.   x**2 - 2*x + 1 = 1   so (x - 1)**2 = 1
wrong_roots = (1 + math.sqrt(1), 1 - math.sqrt(1))
# Right: add 1 to both sides.           x**2 - 2*x + 1 = 2   so (x - 1)**2 = 2
right_roots = (1 + math.sqrt(2), 1 - math.sqrt(2))

for name, roots in (("wrong", wrong_roots), ("right", right_roots)):
    for x in roots:
        residual = x**2 - 2*x - 1
        print(name, round(x, 6), "residual", round(residual, 12))
```
<!-- out:013-06 -->
```text
wrong 2.0 residual -1.0
wrong 0.0 residual -1.0
right 2.414214 residual 0.0
right -0.414214 residual 0.0
```

How the program is built: `wrong_roots` and `right_roots` are each a **tuple**: a fixed, ordered sequence of values written in parentheses, here two values each. (A tuple can hold any number of values: `(2, -3, -2)` holds three.) The outer loop runs twice, first with `name` bound to the text `"wrong"` and `roots` to the wrong pair, then with `"right"` and the right pair. The inner loop, indented one level deeper, runs once for each x in the current pair. So four lines are printed. `round(residual, 12)` rounds the residual to twelve decimal places for display.

The wrong candidates 2 and 0 both leave a residual of -1: the left side of `x²-2x-1=0` is -1 there, not 0. The right candidates leave 0 (after rounding the residual to twelve decimal places). How to notice: always substitute the final answers into the *original* equation, not into a later line that may already contain the slip. The repair: write "+1" under both sides in the same step before simplifying either side.

A second common mistake is to keep only one sign: from `(x-1)²=2` write `x-1=√2` and stop. That loses the solution `1-√2`. The repair is to write the absolute-value line, `|x-1|=√2`, every time. It forces both cases onto the page.

A third is the mirror image of the first, for expressions: writing `x²+6x+2 = (x+3)²+2`. That silently adds 9. At x=0 the left side is 2 and the right side is 11. On an expression, every `+9` needs its `-9`.

**Why a researcher cares.** Completing the square is how closed-form answers in machine learning are derived whenever the objective is quadratic. The least-squares solution in [Classical ML foundations, item 3](../../../tutorial/00_classical_ml_foundations.md#least_squares) is the many-variable version of "write the loss as a square plus a constant, then read off where the square is zero." A researcher who cannot complete a square by hand cannot check such a derivation and has to trust it.

## Derive the general formula

Start with `ax²+bx+c=0`, where a≠0. Divide by a and isolate the constant. Then add the square of half the x coefficient to both sides:

```text
x² + (b/a)x = -c/a
x² + (b/a)x + (b/(2a))² = -c/a + b²/(4a²)
(x + b/(2a))² = (b²-4ac)/(4a²).
```

Define `Δ=b²-4ac`, the **discriminant**. Because `4a²>0`, the sign of the right side is the sign of Δ.

If Δ<0, no real square can equal that negative value, so there are no real roots. If Δ=0, the square must be zero, giving the single distinct root `x=-b/(2a)`. If Δ>0, there are two distinct real roots. Taking square roots produces `√Δ/(2|a|)` for the positive magnitude. The ± pair allows the sign of a to be absorbed into the two choices, yielding the usual formula:

```text
x = (-b ± √(b²-4ac))/(2a), with a ≠ 0 and Δ ≥ 0 for real roots.
```

Writing `√(4a²)=2a` without restricting a to positive values would be wrong; it equals `2|a|`. The formula's final ± pair works for negative a as well. We will teach complex numbers later; “no real roots” does not mean the equation has no roots in every possible number system.

For `2x²-3x-2=0`, Δ is `9+16=25`. The roots are `(3+5)/4=2` and `(3-5)/4=-1/2`. Factoring confirms `(2x+1)(x-2)=0`. For `x²+2x+1=0`, Δ=0 and `(x+1)²=0`. Negative one is a **repeated root**, because its factor occurs twice; it is one distinct input, not two different solutions.

### Step by step: the quadratic formula, derived with no step skipped

The quadratic formula is not a new fact. It is the result of completing the square once, with letters in place of numbers, so that the work never has to be repeated. This part does the derivation three times: with numbers, with letters, and in Python.

**Say it aloud.** Read `x = (-b ± √(b²-4ac))/(2a)` symbol by symbol: "x equals negative b, plus or minus the square root of b squared minus four a c, all over two a." The words "all over" matter: the whole numerator, including `-b`, is divided by `2a`. Read it by meaning: "the two roots sit at equal distances on either side of the centre `-b/(2a)`; the distance is `√Δ/(2|a|)`."

Read `Δ=b²-4ac` as "delta equals b squared minus four a c," and name it: "the discriminant." `Δ` is the capital Greek letter delta. Here it is one name for one number. It does not mean "a change in" something, which is another common use of the same letter.

How not to say it: "negative b plus or minus the square root of b squared, minus four a c, over two a." Spoken with those pauses it describes `-b ± √(b²) - 4ac/(2a)`, a different expression. Say "the square root of the quantity b squared minus four a c."

**How to think about it.** Ask in order.

1. *What are the objects?* a, b, c are three fixed real numbers with `a≠0`. x is unknown. Δ is a number computed from a, b, c only; it does not contain x.
2. *What does the formula produce?* Zero, one or two real numbers, depending on the sign of Δ. So compute Δ first, look at its sign, and only then compute roots.
3. *Where is each hypothesis used?* `a≠0` is used twice: to divide by a, and to know `4a²>0`. `Δ≥0` is used once: to take a real square root.
4. *What would break it?* a=0 (division by zero). Δ<0 with real numbers only (no real square root).
5. *What is the smallest example?* `x²=4`, with a=1, b=0, c=-4. Then `Δ=0+16=16`, and `x=(0±4)/2`, giving 2 or -2. The formula agrees with what is already known.
6. *What is it not saying?* It does not say every quadratic has two roots. It does not say "no real roots" means "no roots of any kind." Lesson 018 introduces a larger number system in which negative numbers have square roots.

**By hand, every step.** First with numbers: solve `2x²-3x-2=0` by completing the square. Here a=2, b=-3, c=-2.

1. Start: `2x² - 3x - 2 = 0`.
2. Divide both sides by 2, so that the x² coefficient becomes one: `x² - (3/2)x - 1 = 0`. Dividing both sides by a nonzero number keeps the solution set.
3. Add 1 to both sides: `x² - (3/2)x = 1`.
4. Half of the x coefficient: `(-3/2)/2 = -3/4`.
5. Its square: `(-3/4)² = 9/16`.
6. Add `9/16` to both sides: `x² - (3/2)x + 9/16 = 1 + 9/16`.
7. Right side with a common denominator: `16/16 + 9/16 = 25/16`.
8. Left side as a square: `(x - 3/4)² = 25/16`.
9. Principal square root of both sides: `|x - 3/4| = √(25/16) = 5/4`.
10. Two cases: `x - 3/4 = 5/4` or `x - 3/4 = -5/4`.
11. Add `3/4`: `x = 8/4 = 2` or `x = -2/4 = -1/2`.
12. Check by substitution. At x=2: `2·4 - 3·2 - 2 = 8-6-2 = 0`. At x=-1/2: `2·(1/4) - 3·(-1/2) - 2 = 1/2 + 3/2 - 2 = 0`.
13. Check by a second route, the formula: `Δ = (-3)² - 4·2·(-2) = 9+16 = 25`, `√Δ=5`, so `x = (3±5)/4`, giving `8/4=2` or `-2/4=-1/2`. The same pair.

Notice in step 13 that `-b` is `-(-3)=+3`. A wrong sign there is the most common arithmetic slip with the formula.

Now with letters. *To show:* if `a≠0` and x is a real number with `ax²+bx+c=0`, then `Δ=b²-4ac` is not negative and `x=(-b+√Δ)/(2a)` or `x=(-b-√Δ)/(2a)`. *May be assumed:* a, b, c real and `a≠0`.

1. Start: `ax² + bx + c = 0`.
2. Divide both sides by a: `x² + (b/a)x + c/a = 0`. Allowed because `a≠0`. This is the first use of that hypothesis.
3. Subtract `c/a` from both sides: `x² + (b/a)x = -c/a`.
4. Half of the x coefficient: `(b/a)/2 = b/(2a)`.
5. Its square: `(b/(2a))² = b²/(4a²)`. Square the numerator and the denominator; `(2a)²=4a²`.
6. Add it to both sides: `x² + (b/a)x + b²/(4a²) = -c/a + b²/(4a²)`.
7. Left side as a square, by the identity with `h=b/(2a)`: `(x + b/(2a))²`. Check the middle term: `2·h·x = 2·(b/(2a))·x = (b/a)x`. It matches.
8. Right side with the common denominator `4a²`. Multiply the first fraction's numerator and denominator by `4a`: `-c/a = -4ac/(4a²)`. Then `-4ac/(4a²) + b²/(4a²) = (b²-4ac)/(4a²)`.
9. So `(x + b/(2a))² = (b²-4ac)/(4a²)`. Name the numerator: `Δ = b²-4ac`.
10. The denominator `4a²` is positive, because `a≠0` makes `a²>0`. This is the second use of the hypothesis. A fraction with a positive denominator has the sign of its numerator, so the right side has the sign of Δ.
11. Case Δ<0. The left side is a square of a real number, so it is at least zero. The right side is negative. No real x makes them equal. There are no real roots.
12. Case Δ=0. The equation is `(x + b/(2a))² = 0`, so `x + b/(2a) = 0`, so `x = -b/(2a)`. One distinct root.
13. Case Δ>0. Take the principal square root of both sides: `|x + b/(2a)| = √Δ/√(4a²)`. The square root of a quotient of positive numbers is the quotient of the square roots.
14. Simplify the denominator: `√(4a²) = √((2a)²) = |2a| = 2|a|`. This is the rule `√(u²)=|u|` with u=2a. It is `2|a|`, not `2a`.
15. So `|x + b/(2a)| = √Δ/(2|a|)`, which means `x + b/(2a) = √Δ/(2|a|)` or `x + b/(2a) = -√Δ/(2|a|)`.
16. Remove the absolute value around a. If a>0 then `|a|=a` and the two values are `+√Δ/(2a)` and `-√Δ/(2a)`. If a<0 then `|a|=-a` and the two values are `√Δ/(-2a) = -√Δ/(2a)` and `-√Δ/(-2a) = +√Δ/(2a)`. Either way the *pair* of values is `{+√Δ/(2a), -√Δ/(2a)}`. Only the order differs. This is what the original text means by "the ± pair allows the sign of a to be absorbed."
17. Subtract `b/(2a)` from both sides: `x = -b/(2a) + √Δ/(2a)` or `x = -b/(2a) - √Δ/(2a)`.
18. One denominator: `x = (-b ± √Δ)/(2a)`.

The argument shows that a root, if there is one, must have this form. To finish, the candidates must be shown to be roots. For Δ≥0, substitute either candidate into the left side of step 9:

1. `((-b ± √Δ)/(2a) + b/(2a))²`. Substitute for x.
2. `= ((-b ± √Δ + b)/(2a))²`. Combine fractions with the same nonzero denominator.
3. `= (±√Δ/(2a))²`. The terms -b and b cancel.
4. `= Δ/(4a²)`. Either sign has the same square, and `(√Δ)²=Δ`.

This is the right side of step 9. Every step from 1 to 9 can be run backwards (subtract the added square, add `c/a`, multiply by a), so these candidates satisfy the original equation. At Δ=0 they coincide.

Check the result on a case with negative a, where step 16 matters: `-x²+6x-8=0`, so a=-1, b=6, c=-8. `Δ = 36 - 4·(-1)·(-8) = 36-32 = 4`, `√Δ=2`. `x = (-6±2)/(-2)`: the plus sign gives `-4/(-2)=2`, the minus sign gives `-8/(-2)=4`. Substitute: `-4+12-8=0` and `-16+24-8=0`. With negative a, the plus sign produced the *smaller* root. The formula still gives the correct pair.

**Say it aloud.** For the three cases, say: "Delta is negative, so there are no real roots." "Delta is zero, so there is one repeated root, negative b over two a." "Delta is positive, so there are two distinct real roots." The word **distinct** means "different from each other." A **repeated root** is one input whose factor appears twice, as in `x²+2x+1=(x+1)(x+1)`. Count it as one distinct root.

**Picture.** Look first at the three square markers: they are the lowest points of the three curves, all above the same input, x=1. The green one is on the horizontal line, inside a large open circle. The three curves are the same bowl, `(x-1)²`, moved down by 2, not moved, and moved up by 1.5. The horizontal black line is the height zero. Roots are the inputs where a curve meets that line, marked with circles. The solid blue curve dips below the line and crosses it twice (two filled circles): Δ>0. The dashed green curve touches the line at one point (the large open circle around the green square, because this curve's lowest point is its root): Δ=0. The dotted orange-red curve stays above the line: Δ<0, no real root. The line style repeats what the colour says, so the picture can be read without colour. Conclude: the sign of Δ answers "does the bowl reach the axis?" before any root is computed.

![Three upward parabolas with the same shape and the same lowest input x equals 1: a solid one that crosses the horizontal axis twice, a dashed one that touches it once, and a dotted one that stays above it](../../figures/013_three_cases.png)

For the three curves, Δ can be computed by hand from the expanded forms. `(x-1)²-2 = x²-2x-1`: `Δ=4+4=8`. `(x-1)² = x²-2x+1`: `Δ=4-4=0`. `(x-1)²+1.5 = x²-2x+2.5`: `Δ=4-10=-6`.

**In Python, line by line.** The function below follows the derivation: it rejects a=0, computes Δ exactly, and then branches on its sign. An **if statement** runs its indented block only when its condition is true.

<!-- run:013-07 -->
```python
from fractions import Fraction
import math


def solve_quadratic(a, b, c):
    if a == 0:
        raise ValueError("a is zero: this is not a quadratic equation")
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    delta = b**2 - 4*a*c
    centre = -b / (2*a)
    if delta < 0:
        return delta, []
    if delta == 0:
        return delta, [float(centre)]
    offset = math.sqrt(delta) / float(2*a)
    return delta, sorted([float(centre) - offset, float(centre) + offset])


for a, b, c in [(2, -3, -2), (1, 2, 1), (3, 2, 1), (-1, 6, -8)]:
    delta, roots = solve_quadratic(a, b, c)
    print(f"a={a} b={b} c={c}  delta={delta}  roots={roots}")

try:
    solve_quadratic(0, 2, -6)
except ValueError as e:
    print(type(e).__name__, e)
```
<!-- out:013-07 -->
```text
a=2 b=-3 c=-2  delta=25  roots=[-0.5, 2.0]
a=1 b=2 c=1  delta=0  roots=[-1.0]
a=3 b=2 c=1  delta=-8  roots=[]
a=-1 b=6 c=-8  delta=4  roots=[2.0, 4.0]
ValueError a is zero: this is not a quadratic equation
```

- `def solve_quadratic(a, b, c):` defines a function with three inputs.
- `if a == 0:` tests the hypothesis of the derivation. `raise ValueError("...")` stops the function and reports an **error** with the given message. A function that divides by a must refuse a=0 instead of returning something meaningless.
- `a, b, c = Fraction(a), Fraction(b), Fraction(c)` rebinds the three names to exact fractions (tuple assignment, as in lesson 012).
- `delta = b**2 - 4*a*c` is step 9 of the derivation. It is exact. Say: "delta is b squared minus four a c."
- `centre = -b / (2*a)` is the number `-b/(2a)`. The parentheses are required: `-b / 2*a` would divide by 2 and then *multiply* by a.
- `if delta < 0: return delta, []` is step 11. `[]` is an empty **list**: an ordered collection with no items. The function returns two things, Δ and the list of real roots.
- `if delta == 0: return delta, [float(centre)]` is step 12: a list with one item.
- `offset = math.sqrt(delta) / float(2*a)` is `√Δ/(2a)`. It is negative when a is negative. That is harmless, because the next line uses both `centre - offset` and `centre + offset`: the pair is the same, as in step 16.
- `sorted([...])` returns the list in increasing order, so the smaller root is always first, whatever the sign of a.
- `for a, b, c in [...]:` loops over a list of four triples and unpacks each triple into three names.
- `print(f"...")` uses an **f-string**: text in which each `{name}` is replaced by the value of that name.
- `try:` … `except ValueError as e:` runs the indented call and, if it raises a `ValueError`, runs the `except` block instead of stopping the program. `type(e).__name__` is the name of the error type and `e` prints as its message.

Read the four result lines against the text. `(2,-3,-2)`: Δ=25, roots -0.5 and 2, the worked example. `(1,2,1)`: Δ=0, one root -1, the repeated root. `(3,2,1)`: Δ=-8, an empty list. `(-1,6,-8)`: Δ=4, roots 2 and 4, the negative-a check done by hand above. The last line shows the refusal for a=0.

**Common mistake.** Simplifying `√(4a²)` to `2a`. That is correct only when a is not negative. The run uses a=-3, and also shows what Python does when asked for the real square root of a negative number.

<!-- run:013-08 -->
```python
import math

a = -3
print("4*a*a           =", 4*a*a)
print("math.sqrt(4*a*a) =", math.sqrt(4*a*a))
print("2*a             =", 2*a)
print("2*abs(a)        =", 2*abs(a))
print(math.sqrt(4*a*a) == 2*a, math.sqrt(4*a*a) == 2*abs(a))

try:
    math.sqrt(-8)
except ValueError as e:
    print(type(e).__name__, e)
```
<!-- out:013-08 -->
```text
4*a*a           = 36
math.sqrt(4*a*a) = 6.0
2*a             = -6
2*abs(a)        = 6
False True
ValueError math domain error
```

`4a²` is 36 and its principal square root is 6. `2a` is -6. `2|a|` is 6. So `√(4a²)=2|a|` is true here and `√(4a²)=2a` is false. How to notice: a principal square root is never negative, so any simplification of `√(…)` that can come out negative is wrong. The repair: write `√(u²)=|u|` and remove the absolute value only with a stated sign condition.

The last line of the output is the second lesson of this run. `math.sqrt(-8)` does not return a number. It raises `ValueError` with the message `math domain error`: the input is outside the function's **domain**, the set of inputs it accepts. This is the program's form of "Δ<0, no real roots," and it is why `solve_quadratic` tests the sign of Δ *before* it calls `math.sqrt`.

Two more slips, both sign errors, are worth a deliberate check each time: computing `-b` when b is already negative (for b=-3, `-b=3`), and computing `-4ac` when c is negative (for a=2, c=-2, `-4ac=+16`).

**Why a researcher cares.** The same three-case function is in this repository: `quadratic_roots` at line 81 of [`code/math/graphing.py`](../../../code/math/graphing.py) returns an empty tuple, one root or two sorted roots according to the sign of the discriminant, and [Math 1C, unit C.10](../../../tutorial/00_math_foundations_1c_graphing.md#c10) plots what it returns. In research the habit behind it matters more than the formula: decide from a cheap quantity (the sign of Δ) which case applies before running the expensive or fragile step (the square root). Code that skips the case check fails with a `math domain error`, or in NumPy returns `nan` ("not a number") that then spreads silently through every later calculation.

## Vertex form describes the whole graph

Completing the square without setting the polynomial to zero gives:

```text
q(x) = a(x-h)² + k
h = -b/(2a)
k = c - b²/(4a) = -Δ/(4a).
```

This is **vertex form**. The **vertex** is the point `(h,k)`. If a>0, q(x)≥k for every real x, so the vertex is a global minimum. If a<0, multiplying a nonnegative square by a nonpositive number gives q(x)≤k; the vertex is a global maximum. Equality is attained only at x=h. The graph is a **parabola**, symmetric about the vertical line x=h: inputs h+t and h-t give the same output because both yield t².

For `q(x)=2x²-8x+5`:

```text
q(x)=2(x²-4x)+5
    =2[(x-2)²-4]+5
    =2(x-2)²-3.
```

The vertex is `(2,-3)` and the minimum value is -3. Roots satisfy `(x-2)²=3/2`, giving `2±√(3/2)`. A few points make the symmetry visible:

| x | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| q(x) | 5 | -1 | -3 | -1 | 5 |

The table illustrates the derived symmetry; it is not a proof over every real input. The graph descends toward the vertex and rises on the other side, but calculus will later provide a more general language for change.

### Step by step: vertex form, the minimum, and the mirror line

The original section packs four things into a few lines: how to get vertex form when the leading coefficient is not one, the formulas for h and k, the proof that the vertex is the lowest or highest point, and the proof of symmetry. Each is taken slowly here.

**Say it aloud.** Read `q(x)=a(x-h)²+k` symbol by symbol: "q of x equals a times the square of x minus h, plus k." Read it by meaning: "the output is k plus a times the squared distance of x from h. It rises away from k when a is positive and falls away from k when a is negative." Read `(h,k)` as "the point h comma k": input h, output k. Read `h=-b/(2a)` as "h equals negative b over two a."

How not to say it: do not call h "the minimum." h is an input. If a>0, h is the **minimizer** (the input where the lowest output occurs) and k is the **minimum value** (that lowest output). "The minimum is at x equals h and its value is k" is a correct full sentence.

**How to think about it.** Ask in order.

1. *What kind of object is each symbol?* a, h, k are fixed numbers. x varies. `(x-h)²` is a number that is never negative. `(h,k)` is a point in the coordinate plane.
2. *What does each number control?* h slides the graph left or right. k slides it up or down. a sets how steeply it opens, and its sign sets the direction: up for a>0, down for a<0.
3. *Why is the sign in `(x-h)` a minus?* Because the square is zero when `x-h=0`, that is, when x=h. In `2(x-2)²-3` the square is zero at x=2, so h=2. In `(x+3)²-7`, rewrite `x+3` as `x-(-3)`: h=-3. Always ask "which x makes the parenthesis zero?"
4. *What would break the conclusion?* A restricted domain. "The vertex is the global minimum" is a statement over all real x. If only x≥4 is allowed, as in exercise 8, the vertex at x=2 is not available.
5. *What is the smallest example?* `x²`, with a=1, h=0, k=0: the vertex is the origin.
6. *What is it not saying?* It does not say the quadratic has roots. Vertex form shows the lowest point when a>0 and the highest point when a<0. Whether that point is above, on or below the axis is the sign of k alone: the point is `(h,k)`, at height k. Whether the curve *reaches* the axis depends on k and a together: `a(x-h)²+k=0` means `(x-h)²=-k/a`, which has a real solution exactly when `-k/a≥0`, that is, when k=0 or k and a have opposite signs. For example `-(x-3)²+1` has k=1 above the axis and a=-1, so the hill comes down through the axis (at x=2 and x=4).

**By hand, every step.** First with numbers: put `q(x)=2x²-8x+5` into vertex form.

1. Start: `2x² - 8x + 5`.
2. Factor the leading coefficient 2 out of the two terms that contain x: `2(x² - 4x) + 5`. Check by distributing: `2·x² - 2·4x = 2x² - 8x`. The constant 5 stays outside.
3. Inside the parenthesis, read the x coefficient: -4. Half: -2. Square: 4.
4. Inside the parenthesis, add zero as `4 - 4`: `2(x² - 4x + 4 - 4) + 5`.
5. Group and recognise the square, h=-2 in the identity: `2[(x-2)² - 4] + 5`.
6. Distribute the 2 over the bracket: `2(x-2)² - 8 + 5`. The -4 is *inside* the bracket, so it is multiplied by 2 and becomes -8.
7. Combine constants: `-8 + 5 = -3`. Result: `2(x-2)² - 3`.
8. Read off: a=2, h=2, k=-3. The vertex is `(2,-3)`.
9. Check with the formulas. `h = -b/(2a) = -(-8)/(2·2) = 8/4 = 2`. `k = c - b²/(4a) = 5 - 64/8 = 5 - 8 = -3`. The same.
10. Check by evaluation at an input that is not the vertex, x=0: the original gives `0-0+5=5`; vertex form gives `2·(-2)²-3 = 8-3 = 5`.
11. Check `k = q(h)`: `q(2) = 2·4 - 8·2 + 5 = 8-16+5 = -3`.

Step 11 is the fastest way to get k in practice: compute h from `-b/(2a)`, then substitute.

Now with letters. *To show:* for `a≠0`, `ax²+bx+c = a(x-h)²+k` for every real x, with `h=-b/(2a)` and `k=c-b²/(4a)`.

1. Start: `ax² + bx + c`.
2. Factor a out of the first two terms: `a(x² + (b/a)x) + c`. Allowed because `a≠0`.
3. Half of the x coefficient inside: `b/(2a)`. Its square: `b²/(4a²)`.
4. Add zero inside: `a(x² + (b/a)x + b²/(4a²) - b²/(4a²)) + c`.
5. Recognise the square: `a[(x + b/(2a))² - b²/(4a²)] + c`.
6. Distribute a: `a(x + b/(2a))² - a·b²/(4a²) + c`.
7. Cancel one factor a in the middle term: `a·b²/(4a²) = b²/(4a)`. Result: `a(x + b/(2a))² + c - b²/(4a)`.
8. Compare with `a(x-h)²+k`. `x + b/(2a) = x - (-b/(2a))`, so `h=-b/(2a)`. And `k=c-b²/(4a)`.
9. Rewrite k over the denominator `4a`: `k = 4ac/(4a) - b²/(4a) = (4ac-b²)/(4a) = -(b²-4ac)/(4a) = -Δ/(4a)`.

The last line connects this section to the previous one. For a>0: if Δ>0 then k<0 (lowest point below the axis, two roots); if Δ=0 then k=0 (lowest point on the axis, one root); if Δ<0 then k>0 (lowest point above the axis, no real root). That is the three-curve picture again.

Next, the proof that the vertex is the lowest point when a>0. *To show:* if a>0 then `q(x)≥k` for every real x, with equality only at x=h.

1. For every real x, `(x-h)² ≥ 0`. A real square is never negative.
2. Multiply both sides by a. Because a>0, the direction of the inequality is kept: `a(x-h)² ≥ 0`. This is where the hypothesis a>0 is used.
3. Add k to both sides: `a(x-h)² + k ≥ k`. The left side is `q(x)`.
4. Equality holds exactly when `a(x-h)²=0`. Since `a≠0`, that is exactly when `(x-h)²=0`, that is, x=h.

When a<0, step 2 changes: multiplying an inequality by a negative number reverses it (lesson 007), so `a(x-h)² ≤ 0` and `q(x) ≤ k`. The vertex is then the highest point. If the hypothesis on the sign of a is dropped, neither conclusion can be drawn. Example with a<0: `-(x-3)²+1` has value 1 at x=3 and value 0 at x=2, so its vertex is a maximum.

Last, symmetry. *To show:* for every real t, `q(h+t)=q(h-t)`.

1. Substitute `x=h+t` into vertex form: `a((h+t)-h)² + k = a·t² + k`.
2. Substitute `x=h-t`: `a((h-t)-h)² + k = a·(-t)² + k`.
3. `(-t)² = ((-1)t)² = (-1)²t² = t²`. Square both factors; `(-1)²=1`. This holds for positive, zero and negative t.
4. So both are `a·t²+k`. They are equal.

With numbers: h=2, t=1 gives inputs 3 and 1, and the table shows -1 at both. t=2 gives inputs 4 and 0, and the table shows 5 at both. The original text is careful to say the table "illustrates" the symmetry and is "not a proof over every real input." The four lines above are the proof.

Roots from vertex form, for the same example: `2(x-2)²-3=0`. Add 3: `2(x-2)²=3`. Divide by 2: `(x-2)²=3/2`. Square root and absolute value: `|x-2|=√(3/2)`. So `x=2+√(3/2)` or `x=2-√(3/2)`, about 3.225 and 0.775. The roots are symmetric about h=2, as the symmetry proof requires.

**Picture.** Look first at the square marker at `(2,-3)`: the vertex, the lowest point of the curve. Then look at the dashed vertical line through it, x=2: the **axis of symmetry**. The horizontal axis is the input x and the vertical axis is the output q(x). The five black dots are the five table points from the original text; the one at `(2,-3)` is drawn on top of the square marker. The two orange double-headed arrows join points at the same height: one joins the inputs `2-1` and `2+1`, the other joins `2-2` and `2+2`. The two green diamonds are the roots, also at equal distances from the dashed line. Conclude: once h is known, the left half of the graph is the mirror image of the right half, and nothing on the graph is lower than k.

![An upward parabola for 2 x squared minus 8 x plus 5 with its lowest point marked at 2 comma negative 3, a dashed vertical mirror line at x equals 2, five labelled table points, two horizontal arrows joining points of equal height, and two diamond markers where the curve crosses the horizontal axis](../../figures/013_vertex.png)

**In Python, line by line.** First in plain Python with exact fractions.

<!-- run:013-09 -->
```python
from fractions import Fraction

a, b, c = Fraction(2), Fraction(-8), Fraction(5)
h = -b / (2*a)
k = c - b**2 / (4*a)
print("h =", h, " k =", k)


def q(x):
    return a*x**2 + b*x + c


def vertex_form(x):
    return a*(x - h)**2 + k


for x in range(0, 5):
    print(x, q(x), vertex_form(x))

for t in (Fraction(1, 2), Fraction(3), Fraction(10)):
    print("t =", t, " q(h+t) =", q(h + t), " q(h-t) =", q(h - t))
```
<!-- out:013-09 -->
```text
h = 2  k = -3
0 5 5
1 -1 -1
2 -3 -3
3 -1 -1
4 5 5
t = 1/2  q(h+t) = -5/2  q(h-t) = -5/2
t = 3  q(h+t) = 15  q(h-t) = 15
t = 10  q(h+t) = 197  q(h-t) = 197
```

- `h = -b / (2*a)` computes `-(-8)/(4) = 2`. `k = c - b**2 / (4*a)` computes `5 - 64/8 = -3`. Python applies `**` before `/` before `-`, the same order as in mathematics, so no extra parentheses are needed around `b**2 / (4*a)`.
- The two `def` blocks define the standard form and the vertex form as two functions. Both read the names a, b, c, h, k that were bound above them.
- The first loop prints x, `q(x)` and `vertex_form(x)` for x from 0 to 4. The two columns agree, and they reproduce the table in the original text: 5, -1, -3, -1, 5.
- The second loop tests the symmetry for three values of t that are not in the table: one half, 3 and 10. `q(h+t)` and `q(h-t)` agree each time. For t=1/2 both are `-5/2`: by hand, `2·(1/2)² - 3 = 1/2 - 3 = -5/2`.

Now the same function in **NumPy**. NumPy is a library, not part of plain Python. Its central object is the **array**: a block of numbers of one type, on which arithmetic acts on every entry at once. The numbers are floats, so results are approximate in general.

<!-- run:013-10 -->
```python
import numpy as np

x = np.linspace(0.0, 4.0, 9)
y = 2*x**2 - 8*x + 5
print(x)
print(y)
i = np.argmin(y)
print(i, x[i], y[i])
```
<!-- out:013-10 -->
```text
[0.  0.5 1.  1.5 2.  2.5 3.  3.5 4. ]
[ 5.   1.5 -1.  -2.5 -3.  -2.5 -1.   1.5  5. ]
4 2.0 -3.0
```

- `import numpy as np` loads the library under the short name `np`.
- `x = np.linspace(0.0, 4.0, 9)` makes an array of 9 evenly spaced numbers from 0 to 4, both ends included. The spacing is `(4-0)/(9-1)=0.5`. Say: "x is lin-space from zero to four with nine points." The "lin" is short for *linear*: the points are evenly spaced, as on a ruler, in contrast to `np.logspace` and `np.geomspace`, whose points are evenly spaced on a logarithmic scale (next lesson).
- `y = 2*x**2 - 8*x + 5` has no loop. Each operation acts on all nine entries. After it, `y` holds the nine outputs.
- `i = np.argmin(y)` returns the **index** (position, counted from zero) of the smallest entry of `y`. It is 4. Say: "i is the arg min of y": the argument, meaning the position, of the minimum.
- `x[i]` and `y[i]` read entry number 4 of each array: the input 2.0 and the output -3.0.

`argmin` found the vertex here only because the grid happens to contain x=2. A grid search can only return a grid point. With a grid that skips the vertex, it returns the nearest grid neighbour, not the true minimizer. The formula `h=-b/(2a)` is exact; the grid is an approximation whose quality depends on the spacing. The notebook lets you change the grid and see this.

**Common mistake.** Two slips, both in the hand steps above. The first is forgetting to multiply the subtracted square by the leading coefficient in step 6, which gives `2(x-2)²+1`. The second is reading the vertex of `2(x-2)²-3` as `(-2,-3)`. The run tests both against the original polynomial.

<!-- run:013-11 -->
```python
def q(x):
    return 2*x**2 - 8*x + 5


def slip(x):
    return 2*(x - 2)**2 - 4 + 5      # the -4 was not multiplied by 2


def correct(x):
    return 2*(x - 2)**2 - 8 + 5


for x in (0, 1, 2):
    print(x, q(x), slip(x), correct(x))

print("q(-2) =", q(-2), "  q(2) =", q(2))
```
<!-- out:013-11 -->
```text
0 5 9 5
1 -1 3 -1
2 -3 1 -3
q(-2) = 29   q(2) = -3
```

Compare the second column (`q`) with the third (`slip`): 5 against 9, -1 against 3, -3 against 1. The `slip` column is 4 too high at every input, because the -4 should have become -8. The fourth column (`correct`) matches `q`. How to notice: evaluate both forms at x=0, which takes seconds. The last line settles the second slip: `q(-2)` is 29 and `q(2)` is -3, so the low point is at x=2. The repair for the sign: ask which x makes the parenthesis zero.

**Why a researcher cares.** For a>0 over all real inputs, `h=-b/(2a)` is a closed-form minimizer: a formula that gives the best input directly, with no search. `quadratic_vertex` at line 75 of [`code/math/graphing.py`](../../../code/math/graphing.py) computes exactly this h and then `q(h)`. The comparison between the exact vertex and `np.argmin` on a grid is a small model of a daily research decision: derive the optimum when the objective is simple enough, search when it is not, and know that a search answer is limited by its grid. In [Math 3, item 23](../../../tutorial/00_math_foundations_3_calculus_optimization.md#descent), gradient descent is analysed on the bowl `f(x)=x²` for the same reason this lesson uses bowls: the exact answer is known, so the behaviour of the method can be checked against it.

## Quadratic inequalities use signs and endpoints

Solve `x²-5x+6 ≤ 0`. Factor as `(x-2)(x-3)`. Below two, both factors are negative and their product positive. Between two and three, the first is positive and the second negative, so the product is negative. Above three both are positive. At each root the product is zero. The solution is `[2,3]`.

For strict `<0`, exclude the roots and get `(2,3)`. For `≥0`, take `(-∞,2] ∪ [3,∞)`. You are classifying a sign over intervals, not replacing a product inequality by separate identical inequalities on each factor.

When a quadratic has no real roots, its sign can still be determined. `x²+1` is always positive. `-x²-1` is always negative. Vertex form or the discriminant and leading sign explain why there is no crossing.

### Step by step: a quadratic inequality is a question about signs

**Say it aloud.** Read `x²-5x+6 ≤ 0` as "x squared minus five x plus six is less than or equal to zero," and by meaning: "for which inputs is the output negative or zero?" Read the answer `[2,3]` as "the closed interval from two to three": every real number from 2 to 3 with both ends included (lesson 009). Read `(2,3)` as "the open interval from two to three": the ends are left out. Read `(-∞,2] ∪ [3,∞)` as "the union of the interval from negative infinity up to and including two, with the interval from three, included, to infinity": every real x with x≤2 or x≥3. The symbol `∞` is not a number; a round bracket always stands next to it.

How not to say it: an inequality is not "solved for x equals." Its answer is a set of numbers, usually an interval or a union of intervals, not one or two numbers.

**How to think about it.** Ask in order.

1. *What kind of object is the answer?* A set of real numbers.
2. *What decides the sign of a product?* The signs of its factors: positive times positive is positive, negative times negative is positive, and a product with one factor of each sign is negative. So factor first.
3. *Where can a sign change?* Only where a factor is zero. `x-2` changes sign only at x=2 and `x-3` only at x=3. These two roots cut the number line into three intervals: below 2, between 2 and 3, above 3. Inside one interval no factor changes sign, so the product has one sign throughout it.
4. *How many tests are needed?* One input per interval, plus the roots themselves.
5. *Do the roots belong?* At a root the product is zero. Zero satisfies `≤0` and `≥0`. Zero does not satisfy `<0` or `>0`. So the roots are included for the non-strict signs and excluded for the strict ones.
6. *What would break the method?* Applying it to something that is not a product compared with zero. `x²-5x ≤ -6` must first be rewritten as `x²-5x+6 ≤ 0`.

**By hand, every step.** Solve `x²-5x+6 ≤ 0`.

1. Factor (done in the first section): `(x-2)(x-3) ≤ 0`.
2. Mark the roots 2 and 3 on a number line. They give the intervals `x<2`, `2<x<3`, `x>3`.
3. Test the interval `x<2` with x=1: `x-2 = -1` (negative), `x-3 = -2` (negative), product `(-1)(-2) = 2` (positive). Positive is not `≤0`. The interval is excluded.
4. Test the interval `2<x<3` with x=5/2: `x-2 = 1/2` (positive), `x-3 = -1/2` (negative), product `-1/4` (negative). Negative is `≤0`. The interval is included.
5. Test the interval `x>3` with x=4: `x-2 = 2`, `x-3 = 1`, product 2 (positive). Excluded.
6. Test the roots: at x=2 the product is `0·(-1)=0`, and `0≤0` is true. At x=3 the product is `1·0=0`, true. Both included.
7. Collect: `2<x<3` together with x=2 and x=3 is `2≤x≤3`, the interval `[2,3]`.
8. Check by a different route, vertex form. `x²-5x+6 = (x-5/2)² - 25/4 + 6 = (x-5/2)² - 1/4`. So the inequality is `(x-5/2)² ≤ 1/4`. Principal square roots keep the order of nonnegative numbers, so `|x-5/2| ≤ 1/2`: the distance from x to 5/2 is at most 1/2. That is `2 ≤ x ≤ 3`. The same set.

The sign chart as a table:

| Interval or point | x<2 | x=2 | 2<x<3 | x=3 | x>3 |
| --- | --- | --- | --- | --- | --- |
| sign of `x-2` | − | 0 | + | + | + |
| sign of `x-3` | − | − | − | 0 | + |
| sign of the product | + | 0 | − | 0 | + |

From this one table all four answers can be read. `≤0`: where the last row is − or 0, `[2,3]`. `<0`: where it is −, `(2,3)`. `≥0`: where it is + or 0, `(-∞,2] ∪ [3,∞)`. `>0`: where it is +, `(-∞,2) ∪ (3,∞)`.

When there are no real roots, the number line is not cut at all, so the quadratic has one sign everywhere. Test one input. `x²+1` at x=0 is 1: positive everywhere. `-x²-1` at x=0 is -1: negative everywhere. In terms of the previous sections: `x²+1` has `Δ=0-4=-4<0` and a=1>0, so its lowest value `k=-Δ/(4a)=1` is above the axis.

**Picture.** Look first at the two round markers on the horizontal axis, at 2 and 3: the roots, where the curve meets height zero. The horizontal axis is the input x and the vertical axis is the value of the product. Left of 2 and right of 3 the curve is above the axis; the labels there give the factor signs, `(−)(−)=+` and `(+)(+)=+`. Between the roots the curve dips below the axis; that region is hatched as well as shaded, so it is marked by more than colour. The thick bar under the curve, with a filled dot at each end, is the solution set `[2,3]` drawn as a piece of the number line; the filled dots say the ends are included. Conclude: solving the inequality means reading off the part of the input axis where the curve is on or below the height zero.

![The curve of x squared minus 5 x plus 6 crossing the horizontal axis at 2 and 3, with the region below the axis between the crossings hatched, sign labels in the three regions, and a thick bar from 2 to 3 with filled end dots marking the solution set](../../figures/013_sign_chart.png)

**In Python, line by line.** Plain Python with exact fractions. The first loop reproduces the sign chart. The second part tests many inputs.

<!-- run:013-12 -->
```python
from fractions import Fraction


def product(x):
    return (x - 2) * (x - 3)


def sign(value):
    if value > 0:
        return "+"
    if value < 0:
        return "-"
    return "0"


for x in (1, 2, Fraction(5, 2), 3, 4):
    print(f"x={x}:  (x-2) is {sign(x - 2)}  (x-3) is {sign(x - 3)}  product is {sign(product(x))}  value {product(x)}")

grid = [Fraction(n, 4) for n in range(0, 21)]
inside = [x for x in grid if product(x) <= 0]
print("smallest solution on the grid:", min(inside))
print("largest solution on the grid :", max(inside))
print("all of them:", [str(x) for x in inside])
```
<!-- out:013-12 -->
```text
x=1:  (x-2) is -  (x-3) is -  product is +  value 2
x=2:  (x-2) is 0  (x-3) is -  product is 0  value 0
x=5/2:  (x-2) is +  (x-3) is -  product is -  value -1/4
x=3:  (x-2) is +  (x-3) is 0  product is 0  value 0
x=4:  (x-2) is +  (x-3) is +  product is +  value 2
smallest solution on the grid: 2
largest solution on the grid : 3
all of them: ['2', '9/4', '5/2', '11/4', '3']
```

- `def sign(value):` defines a helper that returns one of three **strings** (pieces of text): `"+"`, `"-"` or `"0"`. Python checks `value > 0` first. If that is false it checks `value < 0`. If both are false, the value is zero and the last line returns `"0"`.
- The first loop visits the five test inputs of the hand solution and prints the sign of each factor and of the product. Compare each line with a column of the table.
- `grid = [Fraction(n, 4) for n in range(0, 21)]` is a **list comprehension**: it builds a list by running an expression once for each n. Here it builds the 21 fractions 0, 1/4, 2/4, …, 20/4, that is, 0 to 5 in steps of one quarter. Say: "the list of n over four, for n in range zero to twenty-one."
- `inside = [x for x in grid if product(x) <= 0]` keeps only the grid values where the inequality is true.
- `min(inside)` and `max(inside)` are the smallest and largest kept values: 2 and 3. The last line lists all five kept values: 2, 9/4, 5/2, 11/4, 3. In that line, `str(x)` turns each fraction into its text form, so the list prints `'9/4'` and not `Fraction(9, 4)`; the quotation marks in the output show that the items are text.

The grid supports the hand answer: on this grid, the solutions are exactly the grid points from 2 to 3. It cannot prove that every real number between 2 and 3 works. The sign argument does that.

**Common mistake.** Treating a product inequality like a product equation. For `(x-2)(x-3)=0` it is correct to say "`x-2=0` or `x-3=0`." It is tempting to copy the pattern and say "`(x-2)(x-3)≤0`, so `x-2≤0` and `x-3≤0`," which gives x≤2. The run compares that rule with the truth at four inputs. The Python word `and` joins two conditions and is true only when both are.

<!-- run:013-13 -->
```python
from fractions import Fraction

for x in (0, 2, Fraction(5, 2), 3):
    value = (x - 2) * (x - 3)
    wrong_rule = (x - 2 <= 0) and (x - 3 <= 0)
    truth = value <= 0
    print(f"x={x}: product={value}  wrong rule says {wrong_rule}  truth is {truth}")
```
<!-- out:013-13 -->
```text
x=0: product=6  wrong rule says True  truth is False
x=2: product=0  wrong rule says True  truth is True
x=5/2: product=-1/4  wrong rule says False  truth is True
x=3: product=0  wrong rule says False  truth is True
```

The wrong rule fails in both directions. At x=0 it says `True`, but the product is 6, which is not `≤0`. At x=5/2 and at x=3 it says `False`, but the product is `-1/4` and 0, which are. It agrees with the truth only at x=2. How to notice: test one input from each interval in the original inequality. The repair: a product is negative when the factors have *opposite* signs, so classify signs interval by interval. The zero-product property has no direct copy for inequalities.

**Why a researcher cares.** Conditions for a training method to be stable are often quadratic inequalities in a setting such as the learning rate. [Math 3, item 23](../../../tutorial/00_math_foundations_3_calculus_optimization.md#descent) shows that gradient descent on `f(x)=x²` with learning rate η multiplies x by `1-2η` at every step. η is the Greek letter eta (say "AY-tuh"); here it is the number that sets the size of each step. The values that x takes, one after each step, are called the **iterates**. Starting from any nonzero x, the iterates shrink toward the minimizer exactly when `|1-2η|<1`. (Starting at x=0, the minimizer itself, they stay at 0 for every η, since `(1-2η)·0=0`.) Squaring both nonnegative sides gives `(1-2η)²<1`, that is `4η²-4η<0`, that is `4η(η-1)<0`. By the sign method the solution is the open interval `0<η<1`. The chapter's four rates fit: 0.25 and 0.75 are inside and converge; 1 is an excluded endpoint and oscillates; 1.25 is outside and diverges. Problem 7 below derives the repeated-update formula and explains why this condition is necessary and sufficient before solving the inequality. A researcher who solves such a condition with the "both factors" mistake gets a wrong stable range and then misreads a diverging run.

## Squared error is a quadratic objective

Suppose you must predict a single real number θ for two observed values two and six. Define the total squared error:

```text
L(θ) = (θ-2)² + (θ-6)²
     = 2θ² - 16θ + 40
     = 2(θ-4)² + 8.
```

θ is the **parameter** you choose; L is an **objective**, a function used to compare choices. To **minimize** L means find an allowed θ attaining the smallest value. Here the minimum is eight at θ=4. The **minimizer** is four; the **minimum value** is eight. These are different objects.

The two residuals, predicted minus observed, are two and negative two at θ=4. Their sum is zero, and the square of that sum is `(2−2)²=0`. The sum of their squares is instead `2²+(−2)²=8`, so opposite errors do not disappear from this objective. If the observations carry units seconds, θ and the residuals carry seconds and L carries seconds squared. Dividing L by the number of observations gives mean squared error, changing the objective's scale but preserving this minimizer.

This tiny example prepares for least squares and optimization. It does not prove every training loss is quadratic or easy to minimize. The model, domain, and error criterion define the problem.

### Step by step: the squared-error objective, from two observations to a bowl

This section is the bridge from algebra to machine learning. Everything in it is a quadratic of the kind already studied; only the names of the letters change. The input is now called θ and the function is called L.

**Say it aloud.** Read `L(θ) = (θ-2)² + (θ-6)²` symbol by symbol: "L of theta equals the square of theta minus two, plus the square of theta minus six." θ is the Greek letter theta. Read it by meaning: "the total squared error of the single guess theta against the two observed values two and six." Read `2(θ-4)²+8` as "two times the square of theta minus four, plus eight."

Say the conclusion in full: "The minimizer is four. The minimum value is eight." Do not say "the minimum is four." Four is a value of θ, the thing being chosen. Eight is a value of L, the thing being measured. They even have different units, as shown below.

**How to think about it.** Ask in order.

1. *What kind of object is each symbol?* The **observations** 2 and 6 are data: fixed numbers. θ is the **parameter**: the one number we are free to choose. `θ-2` and `θ-6` are the **residuals**: predicted minus observed, one per observation. L is a function of θ, called the **objective**: a rule that gives each choice of θ a score, where lower is better.
2. *What is fixed and what varies?* The data are fixed. θ varies. This is the reverse of the usual reading of a formula, where the "data" would be the input. In training, the data are constants and the parameter is the variable.
3. *Why square the residuals?* Three reasons, each visible in this example. A square is never negative, so errors in opposite directions cannot cancel. A square treats +2 and -2 alike. For this model, which predicts θ itself for every observation, the sum of squares is a quadratic in θ, so its lowest point can be found exactly by completing the square.
4. *What is the smallest example?* One observation, y=2: `L(θ)=(θ-2)²`, minimized at θ=2 with minimum 0. With one observation the best guess is that observation and the error is zero.
5. *What would change the answer?* A restricted domain for θ; a different error criterion (for example absolute values in place of squares); weights on the observations. The original text says so: "The model, domain, and error criterion define the problem."
6. *What is it not saying?* It does not say that losses in machine learning are quadratic in general. A neural-network loss need not be quadratic in its parameters and can have many low points. The prediction rule matters: predicting θ² against target 1 gives `(θ²-1)² = θ⁴-2θ²+1`, which is not quadratic in θ. Predicting 2θ against targets 2 and 6 gives `(2θ-2)²+(2θ-6)² = 8θ²-32θ+40 = 8(θ-2)²+8`. Its minimizer is 2, although the targets' mean is 4. A network consisting of one linear output neuron whose only parameter is its bias θ (a trainable constant added to the output) predicts θ itself; against target 2 its loss `(θ-2)²` is quadratic.

**By hand, every step.** Expand and complete the square.

1. Start: `L(θ) = (θ-2)² + (θ-6)²`.
2. Expand the first square with the identity, h=-2: `(θ-2)² = θ² - 4θ + 4`.
3. Expand the second square, h=-6: `(θ-6)² = θ² - 12θ + 36`.
4. Add like terms. Squares: `θ²+θ² = 2θ²`. Linear terms: `-4θ-12θ = -16θ`. Constants: `4+36 = 40`. So `L(θ) = 2θ² - 16θ + 40`.
5. This is `aθ²+bθ+c` with a=2, b=-16, c=40. Factor 2 out of the first two terms: `2(θ² - 8θ) + 40`.
6. Half of -8 is -4; its square is 16. Add zero inside: `2(θ² - 8θ + 16 - 16) + 40`.
7. Recognise the square: `2[(θ-4)² - 16] + 40`.
8. Distribute the 2: `2(θ-4)² - 32 + 40`.
9. Combine: `2(θ-4)² + 8`.
10. Read off, using the vertex section with a=2>0: `L(θ) ≥ 8` for every real θ, with equality only at θ=4. Minimizer 4, minimum value 8.
11. Check with the vertex formulas: `h = -b/(2a) = 16/4 = 4`. `k = c - b²/(4a) = 40 - 256/8 = 40 - 32 = 8`.
12. Check by direct evaluation in the original form: `L(4) = (4-2)² + (4-6)² = 2² + (-2)² = 4+4 = 8`. And one other point: `L(3) = 1² + (-3)² = 10`, while vertex form gives `2·(-1)² + 8 = 10`.

Notice what the minimizer is: `4 = (2+6)/2`, the arithmetic mean of the two observations (lesson 005). That is not a coincidence. For this same model with n≥1 observations `y₁, …, yₙ`, expanding gives a quadratic in θ with `a=n` and `b=-2(y₁+…+yₙ)`, so `h = -b/(2a) = (y₁+…+yₙ)/n`. When every observation receives the same unrestricted prediction θ, the total squared error is lowest at the mean. Problem 6 in the extra practice proves this in full.

Now the residuals at the minimizer.

1. Residuals at θ=4: `4-2 = 2` and `4-6 = -2`.
2. Their sum: `2 + (-2) = 0`.
3. The square of their sum: `0² = 0`.
4. The sum of their squares: `2² + (-2)² = 4+4 = 8`.

Lines 3 and 4 are different quantities with similar names. "The square of the sum" adds first and then squares: the opposite errors cancel before the squaring and the result is 0. "The sum of the squares" squares first and then adds: nothing cancels and the result is 8. L is the sum of the squares.

Units. Suppose the observations are times in seconds. Then θ is in seconds, each residual is in seconds, each squared residual is in seconds squared, and L is in seconds squared. So "minimizer 4" means 4 seconds and "minimum value 8" means 8 seconds squared. The two cannot be compared or added.

Mean squared error. Divide L by the number of observations, 2: `L(θ)/2 = (θ-4)² + 4`. Dividing a function by a positive constant divides every output by it and does not move the input where the lowest output occurs. The minimizer is still 4. The minimum value is now 4, in seconds squared. This is why papers can report "sum" or "mean" losses and train to the same parameters, while the loss values they print differ by a factor.

**Picture.** Look first at the two black triangles on the horizontal axis: the observations, 2 and 6. The horizontal axis is the parameter θ; the vertical axis is squared error. The dashed green curve is the error on the first observation alone, `(θ-2)²`; it touches zero at θ=2. The dotted pink curve is the error on the second alone, `(θ-6)²`; it touches zero at θ=6. No θ makes both zero. The solid blue curve is their sum, L. Its lowest point, the square marker, is at θ=4, halfway between the triangles, at height 8. The small black dot shows that at θ=4 each separate curve has height 4, and `4+4=8`. Conclude: adding two bowls gives a bowl; its lowest point is a compromise between the two observations, and its height there is the error that no choice of θ can remove.

![Two dashed and dotted parabolas that touch zero at theta equals 2 and at theta equals 6, their solid sum with its lowest point marked at theta equals 4 and height 8, and two triangles on the horizontal axis at the observations 2 and 6](../../figures/013_squared_error.png)

**In Python, line by line.** First plain Python with a loop and exact fractions.

<!-- run:013-14 -->
```python
from fractions import Fraction

observations = [2, 6]


def total_squared_error(theta):
    total = 0
    for y in observations:
        residual = theta - y
        total = total + residual**2
    return total


for theta in (2, 3, Fraction(7, 2), 4, Fraction(9, 2), 5, 6):
    expanded = 2*theta**2 - 16*theta + 40
    completed = 2*(theta - 4)**2 + 8
    print(theta, total_squared_error(theta), expanded, completed)

residuals = [4 - y for y in observations]
print("residuals at 4:", residuals)
print("sum:", sum(residuals), " square of the sum:", sum(residuals)**2)
print("sum of squares:", sum(r**2 for r in residuals))
```
<!-- out:013-14 -->
```text
2 16 16 16
3 10 10 10
7/2 17/2 17/2 17/2
4 8 8 8
9/2 17/2 17/2 17/2
5 10 10 10
6 16 16 16
residuals at 4: [2, -2]
sum: 0  square of the sum: 0
sum of squares: 8
```

- `observations = [2, 6]` is a list holding the data.
- Inside `total_squared_error`, `total = 0` starts a running total. The loop `for y in observations:` visits each observation. `residual = theta - y` is predicted minus observed. `total = total + residual**2` adds its square to the running total. This pattern, start at zero and add inside a loop, is called **accumulation**. `return total` hands back the sum. Say the loop aloud: "for each y in the observations, add the square of theta minus y."
- The second loop evaluates three forms of L at seven values of θ: the definition (through the function), the expanded form and the completed-square form. The three columns agree on every line. The smallest value, 8, is on the line for θ=4, and the values are symmetric about that line: 10 at θ=3 and θ=5, 17/2 at θ=7/2 and θ=9/2, 16 at θ=2 and θ=6.
- `residuals = [4 - y for y in observations]` builds the list `[2, -2]`.
- `sum(residuals)` is 0 and `sum(residuals)**2` is 0. `sum(r**2 for r in residuals)` is 8: the expression inside `sum(...)` produces `r**2` for each r in the list, one after another, and `sum` adds them. These are the "square of the sum" and the "sum of the squares" from the hand steps.

Now with NumPy, which is how the same calculation is written in real training code.

<!-- run:013-15 -->
```python
import numpy as np

y = np.array([2.0, 6.0])
thetas = np.linspace(0.0, 8.0, 17)
losses = np.array([np.sum((theta - y)**2) for theta in thetas])
i = np.argmin(losses)
print("grid step       :", thetas[1] - thetas[0])
print("best theta      :", thetas[i])
print("smallest loss   :", losses[i])
print("mean of the data:", np.mean(y))
print("mean squared error at the best theta:", losses[i] / len(y))
```
<!-- out:013-15 -->
```text
grid step       : 0.5
best theta      : 4.0
smallest loss   : 8.0
mean of the data: 4.0
mean squared error at the best theta: 4.0
```

- `y = np.array([2.0, 6.0])` makes an array from a list. The data are now floats.
- `thetas = np.linspace(0.0, 8.0, 17)` makes 17 candidate values of θ from 0 to 8, spaced 0.5 apart.
- `(theta - y)**2` subtracts every entry of `y` from the single number `theta` and squares each result: for theta=4 it is the array `[4., 4.]`. `np.sum(...)` adds the entries. The list comprehension does this for every candidate, and `np.array(...)` turns the list of 17 losses into an array.
- `np.argmin(losses)` is the position of the smallest loss. `thetas[i]` is the **minimizer** on the grid, 4.0. `losses[i]` is the **minimum value** on the grid, 8.0. Two different arrays hold the two different objects: `thetas` holds inputs and `losses` holds outputs.
- `np.mean(y)` is 4.0: the mean of the data equals the minimizer.
- `losses[i] / len(y)` divides by the number of observations: the mean squared error at the best θ is 4.0.

**Common mistake.** Reporting the wrong one of the two objects. `min` gives the minimum value; `argmin` gives the position of the minimizer. The run shows what each returns.

<!-- run:013-16 -->
```python
import numpy as np

thetas = np.linspace(0.0, 8.0, 17)
losses = 2*(thetas - 4)**2 + 8
print("np.min(losses)            :", np.min(losses))
print("np.argmin(losses)         :", np.argmin(losses))
print("thetas[np.argmin(losses)] :", thetas[np.argmin(losses)])
```
<!-- out:013-16 -->
```text
np.min(losses)            : 8.0
np.argmin(losses)         : 8
thetas[np.argmin(losses)] : 4.0
```

Three different numbers come out: 8.0 is the minimum value of L; 8 is an index, a position in the array, with no meaning as a value of θ or of L; 4.0 is the minimizer. It is an accident of this grid that the index 8 looks like the minimum value 8.0. How to notice: say the unit of every number you report. The minimum value is in squared units of the data, the minimizer is in the units of the data, and an index has no unit. The repair: name the variables `best_theta` and `best_loss`, never `best`.

A second mistake is to use the square of the summed residuals as the objective. `(θ-2 + θ-6)² = (2θ-8)²` is zero at θ=4, which looks perfect. But it would also be zero at θ=4 for the observations 0 and 8, or -100 and 108: it only measures whether errors cancel, not whether they are small.

**Why a researcher cares.** This is the smallest complete training problem: data, one parameter, an objective, and an exact minimizer. The repository's first real one is the same thing with two parameters: `line_loss` at lines 54–57 of [`code/00_foundations.py`](../../../code/00_foundations.py) returns `np.mean((guess - y) ** 2)`, the mean squared error of a line, and lines 111–114 of the same file compare the trained answer with the exact least-squares answer from `np.linalg.lstsq`. The theory is in [Classical ML foundations, item 3](../../../tutorial/00_classical_ml_foundations.md#least_squares). Three research consequences follow from the algebra above. A model trained with squared error is pulled toward the *mean* of the targets it cannot tell apart, which is why such models give blurred, averaged predictions when the data have several distinct answers. Squared error grows with the square of a residual, so one very wrong target can dominate the objective. And the minimum value 8 is not zero: no choice of θ removes it. Separating "error the model could remove" from "error it cannot" is a daily task when reading loss curves.

## Numerical root checks

Exact symbolic roots can have irrational values. `math.sqrt` returns a floating-point approximation. `math.isclose` compares numbers within stated tolerances. An **absolute tolerance** bounds the permitted difference near zero; here it is `10^(-12)`. A **residual** is the original equation's left side after substitution, when its right side is zero.

In a function call, `rel_tol=0.0` and `abs_tol=1e-12` are **keyword arguments**: they supply values to named parameters, rather than assign names in the caller. Setting relative tolerance to zero disables the scale-dependent allowance here. Comparing to zero therefore asks whether `abs(residual) <= 1e-12`.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
import math

a, b, c = 1, -2, -1
discriminant = b**2 - 4 * a * c
root = (-b + math.sqrt(discriminant)) / (2 * a)
residual = a * root**2 + b * root + c
print(discriminant)
print(round(root, 6))
print(math.isclose(residual, 0.0, rel_tol=0.0, abs_tol=1e-12))
theta = 4
print((theta - 2)**2 + (theta - 6)**2)
```

Expect `8`, `2.414214`, `True`, `8`. `round(root,6)` returns a rounded value for `print`; it does not change `root`. The residual uses the unrounded floating-point root. `1e-12` means `10^(-12)` in Python. This code chooses the plus root of an example with a≠0 and positive discriminant; it does not handle all quadratic cases. The [official math documentation](https://docs.python.org/3.14/library/math.html#math.isclose) gives the full comparison rule.

The quadratic formula is exact in real arithmetic but can lose accuracy in floating-point arithmetic when subtracting almost equal quantities. Numerical methods will later derive a more stable implementation and explain why a small residual alone may not imply a small error in a sensitive problem. At this stage, keep the exact derivation and the approximate check distinct.

### Step by step: exact roots, floating-point roots, and what a small residual means

The original section contains a short program and several careful sentences about it. This part explains what a float is, walks the program line by line, shows how `math.isclose` decides, and then shows the loss of accuracy that the last paragraph of the section warns about.

**Say it aloud.** Read `math.sqrt(discriminant)` as "math dot s q r t of discriminant": the function `sqrt` from the module `math`, applied to the value named `discriminant`. Read `1e-12` as "one e minus twelve," meaning `1×10^(-12)`, one millionth of one millionth. The `e` here stands for "times ten to the power"; it is not the constant e of the next lesson. Read `math.isclose(residual, 0.0, rel_tol=0.0, abs_tol=1e-12)` as "is close: residual and zero, with relative tolerance zero and absolute tolerance one e minus twelve," and by meaning: "is the residual within `10^(-12)` of zero?"

How not to say it: do not say "the residual is zero" when the program printed `True` for `isclose`. Say "the residual is within the tolerance." Do not say "the root is exact." Say "the float is a root to within rounding."

**How to think about it.** Ask in order.

1. *What kind of object is `root`?* A **float**: one of a finite set of numbers the machine can store, each a ratio of an integer to a power of two, with 53 binary digits of precision, about 16 significant decimal digits. `1+√2` is irrational, so it is not in that set. `root` is the stored number nearest to the computed result.
2. *What is a residual?* The left side of the equation, evaluated at the candidate. For an exact root it is exactly zero. For a float near a root it is a small number, produced by two things: the candidate is slightly off, and the evaluation itself rounds.
3. *What does "close" mean?* Nothing until a **tolerance** is stated. An **absolute tolerance** is a fixed allowed distance. A **relative tolerance** is an allowed distance that scales with the size of the numbers being compared.
4. *What would break the check?* A tolerance chosen with no thought for scale. Near zero, a relative tolerance allows almost nothing. Near `10^20`, adjacent binary64 floats (the format used here) are 16,384 apart: `2^66 < 10^20 < 2^67`, so their spacing is `2^(66-52)=2^14=16384`. An absolute tolerance of `10^(-12)` with relative tolerance zero therefore requires identical stored values there. It can pass: `math.isclose(1e20, 1e20, rel_tol=0.0, abs_tol=1e-12)` is `True`, because the difference is zero. It cannot accept two distinct nearby floats at that scale.
5. *What is it not saying?* A small residual does not prove that the candidate is close to a true root. For some problems a tiny residual can sit beside a large error in the root. The original text says this is for a later lesson; the end of this part shows a first case where a formula that is exact on paper gives a wrong float.

**In Python, line by line.** This is the original program, extended to both roots and with every intermediate value printed.

<!-- run:013-17 -->
```python
import math

a, b, c = 1, -2, -1
discriminant = b**2 - 4 * a * c
print("discriminant:", discriminant)
for sign in (+1, -1):
    root = (-b + sign * math.sqrt(discriminant)) / (2 * a)
    residual = a * root**2 + b * root + c
    print("root        :", root)
    print("  rounded to 6 places     :", round(root, 6))
    print("  residual                :", residual)
    print("  residual == 0.0         :", residual == 0.0)
    print("  isclose, abs_tol=1e-12  :", math.isclose(residual, 0.0, rel_tol=0.0, abs_tol=1e-12))
    print("  isclose, default        :", math.isclose(residual, 0.0))
```
<!-- out:013-17 -->
```text
discriminant: 8
root        : 2.414213562373095
  rounded to 6 places     : 2.414214
  residual                : 0.0
  residual == 0.0         : True
  isclose, abs_tol=1e-12  : True
  isclose, default        : True
root        : -0.41421356237309515
  rounded to 6 places     : -0.414214
  residual                : 2.220446049250313e-16
  residual == 0.0         : False
  isclose, abs_tol=1e-12  : True
  isclose, default        : False
```

- `a, b, c = 1, -2, -1` binds three names at once (tuple assignment). These are Python integers, which are exact.
- `discriminant = b**2 - 4 * a * c` computes `(-2)² - 4·1·(-1) = 4+4 = 8`. Still an exact integer. Note that `b**2` with b holding -2 is 4: the value -2 is squared. (Typing the literal text `-2**2` is different: Python applies `**` before the minus sign and gives -4. With a name there is no such trap.)
- `for sign in (+1, -1):` runs the block twice, once for each choice in `±`. This is the program's way of "explicitly resolving two candidates."
- `root = (-b + sign * math.sqrt(discriminant)) / (2 * a)` is the quadratic formula. `math.sqrt(8)` returns a float near 2.8284271247461903. From here on everything is a float. The outer parentheses make the whole numerator the dividend; `(2 * a)` keeps the denominator together.
- `residual = a * root**2 + b * root + c` substitutes the unrounded float into the left side of the equation.
- `round(root, 6)` returns a new float rounded to six decimal places. `root` itself is unchanged; the residual on the line above did not use the rounded value.
- `residual == 0.0` asks for exact equality of two floats.
- The two `math.isclose` calls ask the same question with different tolerances. `rel_tol=0.0` and `abs_tol=1e-12` are keyword arguments, as the original text explains.

Now read the output. For the plus root, the residual happens to be exactly `0.0`: the rounding errors cancelled. All three tests say `True`. For the minus root, the residual is `2.220446049250313e-16`. Exact equality says `False`. The test with the absolute tolerance says `True`. The test with default settings says `False`.

**By hand, every step.** Why do the two `isclose` calls disagree for the minus root? The documentation gives the rule: `isclose(a, b)` is true when `|a-b| ≤ max(rel_tol·max(|a|,|b|), abs_tol)`. Apply it with a = 2.22×10^(-16) (the residual, rounded for this hand calculation) and b = 0.

First call, `rel_tol=0.0`, `abs_tol=1e-12`:

1. Left side: `|a-b| = |2.22×10^(-16) - 0| = 2.22×10^(-16)`.
2. Relative allowance: `rel_tol·max(|a|,|b|) = 0·2.22×10^(-16) = 0`.
3. Absolute allowance: `10^(-12)`.
4. The larger allowance: `max(0, 10^(-12)) = 10^(-12)`.
5. Compare: is `2.22×10^(-16) ≤ 10^(-12)`? Yes: `10^(-16)` is ten thousand times smaller than `10^(-12)`. Result: `True`.

Second call, defaults `rel_tol=1e-09`, `abs_tol=0.0`:

1. Left side: `2.22×10^(-16)`, as before.
2. Relative allowance: `10^(-9)·max(2.22×10^(-16), 0) = 2.22×10^(-25)`.
3. Absolute allowance: 0.
4. The larger allowance: `2.22×10^(-25)`.
5. Compare: is `2.22×10^(-16) ≤ 2.22×10^(-25)`? No. Result: `False`.

The second result is general: with the default settings, a nonzero number is never "close" to zero, because the allowance is a tiny fraction of the number itself. When comparing with zero, an absolute tolerance must be given. Check by a different route: the Python documentation states this case directly, and the run agrees with the hand calculation.

Where does `2.220446049250313e-16` come from? It is `2^(-52)`, the gap between 1 and the next larger float. The terms in the residual, `root**2`, `b*root` and `c`, have sizes near 1, so each is stored to within about that gap, and their sum can be off from zero by about one such gap. A residual of this size is the smallest nonzero error this calculation can show. It says "consistent with a root, to the last stored digit."

**Common mistake.** Writing a power the way mathematics does, with `^`. In Python `^` is a different operator (bitwise exclusive or, which acts on the binary digits of integers). It does not raise an error on integers, so the mistake is silent.

<!-- run:013-18 -->
```python
a, b, c = 1, -2, -1
print("b^2  gives", b^2)
print("b**2 gives", b**2)
print("wrong discriminant:", b^2 - 4*a*c)
print("right discriminant:", b**2 - 4*a*c)
```
<!-- out:013-18 -->
```text
b^2  gives -4
b**2 gives 4
wrong discriminant: -8
right discriminant: 8
```

`b^2` with b=-2 gives -4, not 4, and the "discriminant" comes out as -8 when the true value is 8. Worse, the precedence is also different: `^` is applied after subtraction, so `b^2 - 4*a*c` is read as `b ^ (2 - 4*a*c)`. A program with this slip would report "no real roots" for an equation that has two. How to notice: check the discriminant of one equation by hand. The repair: `**` is the power operator.

A second mistake is to compare floats with `==`. The output above shows `residual == 0.0` is `False` for a perfectly good root. Use a tolerance, and choose it from the size of the numbers involved.

#### When the exact formula gives a wrong float

The last paragraph of the original section says the formula "can lose accuracy in floating-point arithmetic when subtracting almost equal quantities." Here is that loss, measured. Take the family `x² - b·x + 1 = 0` with a large positive b. Its roots are `(b+√Δ)/2` and `(b-√Δ)/2` with `Δ=b²-4`. For large b, `√Δ` is very close to b, so the second root subtracts two nearly equal numbers.

A note on the letters: in this family the x coefficient is `-b`, so the letter b here is the *negative* of the b in `ax²+bx+c`. With a=1, linear coefficient -b and constant 1, the formula `(-(-b) ± √Δ)/2` gives the two roots above, and `Δ=(-b)²-4·1·1=b²-4`.

There is a second route to the small root that avoids the subtraction. Multiply the two roots, using the difference-of-squares identity `(u+v)(u-v)=u²-v²` (expand: `u²-uv+vu-v² = u²-v²`).

1. `r₁·r₂ = ((b+√Δ)/2)·((b-√Δ)/2)`. The two roots from the formula.
2. `= (b+√Δ)(b-√Δ)/4`. Multiply the numerators and the denominators.
3. `= (b² - (√Δ)²)/4`. Difference of squares with u=b, v=√Δ.
4. `= (b² - Δ)/4`. `(√Δ)²=Δ` because Δ>0 here.
5. `= (b² - (b²-4))/4 = 4/4 = 1`. Substitute Δ=b²-4.

The same steps for a general `ax²+bx+c` with Δ≥0 give `((-b)² - Δ)/(4a²) = (b² - b² + 4ac)/(4a²) = c/a`: the product of the roots is c/a. Here c/a is 1. So the small root is 1 divided by the large root. The large root uses addition of positive quantities, which avoids this cancellation but still permits ordinary floating-point rounding. For b=10 the exact large root is `5+2√6`, an irrational number that no float can represent exactly.

<!-- run:013-19 -->
```python
import math

# x**2 - b*x + 1 = 0 has two positive roots whose product is 1.
for k in (1, 4, 7, 8, 9):
    b = 10.0**k
    root_delta = math.sqrt(b*b - 4.0)
    big = (b + root_delta) / 2.0
    small_naive = (b - root_delta) / 2.0     # subtracts two nearly equal numbers
    small_stable = 1.0 / big                 # uses: product of the roots is c/a = 1
    print(f"b=1e{k}  naive={small_naive:.6e}  stable={small_stable:.6e}")
```
<!-- out:013-19 -->
```text
b=1e1  naive=1.010205e-01  stable=1.010205e-01
b=1e4  naive=1.000000e-04  stable=1.000000e-04
b=1e7  naive=9.965152e-08  stable=1.000000e-07
b=1e8  naive=7.450581e-09  stable=1.000000e-08
b=1e9  naive=0.000000e+00  stable=1.000000e-09
```

- `b = 10.0**k` is the float `10^k`.
- `root_delta = math.sqrt(b*b - 4.0)` is `√Δ`.
- `big` is the large root, by addition. `small_naive` is the small root by the textbook formula. `small_stable` is the small root by the product rule.
- In the f-string, `{small_naive:.6e}` prints the value in scientific notation with six digits after the point.

For b=10 and b=10⁴ the two columns agree to the digits shown. For b=10⁷ the textbook value is `9.965152e-08` where the stable value is `1.000000e-07`: only two digits are right. "Two digits right" means: rounded to two significant digits, `9.965152e-08` becomes `1.0e-07`, the true value, but rounded to three it becomes `9.97e-08`, not `1.00e-07`. The leading digits look different only because the error carried the value across a power of ten. The relative error, `|9.965152×10⁻⁸ - 10⁻⁷|/10⁻⁷ ≈ 3.5×10⁻³`, says the same thing; snippet 013-20 below prints it. For b=10⁸ the textbook value is wrong in its first digit. For b=10⁹ it is `0.000000e+00`: the formula returns zero for a root that is not zero. Both columns come from the same exact mathematics.

**By hand, every step.** Why zero at b=10⁹?

1. `b·b = 10^18`.
2. Floats near `10^18` are spaced 128 apart. The reason: `2^59 ≈ 5.8×10^17` is below `10^18` and `2^60 ≈ 1.15×10^18` is above it, so every float between them is `2^59` times a number from 1 to 2 written with 52 binary digits after the point. One step in the last of those digits is `2^59 × 2^(-52) = 2^7 = 128`. (`math.ulp(1e18)` returns `128.0`, the gap from `10^18` to the next float.) The exact value `10^18 - 4` is not a float. It is rounded to the nearest float, which is `10^18` itself.
3. So `b*b - 4.0` evaluates to `10^18`, and its square root is `10^9` exactly.
4. `b - root_delta = 10^9 - 10^9 = 0`.
5. `0/2 = 0`. The information about the root was lost in step 2, before the subtraction happened. The subtraction only exposed the loss.

**Picture.** Look first at the two dotted horizontal lines. The lower one is at `2.2×10^(-16)`, the spacing of floats near 1: a relative error near this line means "as accurate as a float can be." The upper one is at relative error 1: "every digit wrong." Both axes are logarithmic: each step along an axis multiplies by a fixed factor, which is the right scale for quantities that range over many powers of ten (the next lesson explains such axes). The horizontal axis is the coefficient b. The vertical axis is the relative error of the computed small root, `|computed - true|/true`, measured against a 50-digit reference. The blue squares joined by a dashed line (the stable route) stay at or below the lower dotted line for every b. The red circles joined by a solid line (the textbook formula) climb from near the lower line at b=10 to the upper line at b=10⁹. Conclude: the two programs agree on paper and disagree by sixteen orders of magnitude in practice. In this problem the residual of the equation does expose the bad root, as the next run shows.

![A plot with logarithmic axes: the relative error of the textbook formula rises steadily from about ten to the minus fifteen at b equals ten to one at b equals ten to the ninth, shown as circles on a solid line, while the error of the stable route stays near ten to the minus sixteen, shown as squares on a dashed line](../../figures/013_cancellation.png)

**In Python, line by line.** The residual of each computed small root, for the three largest b of snippet 013-19.

<!-- run:013-25 -->
```python
import math

# The residual x**2 - b*x + 1 at each computed small root.
for k in (7, 8, 9):
    b = 10.0**k
    root_delta = math.sqrt(b*b - 4.0)
    big = (b + root_delta) / 2.0
    small_naive = (b - root_delta) / 2.0
    small_stable = 1.0 / big
    residual_naive = small_naive**2 - b*small_naive + 1.0
    residual_stable = small_stable**2 - b*small_stable + 1.0
    print(f"b=1e{k}  naive residual={residual_naive:.4e}  stable residual={residual_stable:.4e}")
```
<!-- out:013-25 -->
```text
b=1e7  naive residual=3.4848e-03  stable residual=0.0000e+00
b=1e8  naive residual=2.5494e-01  stable residual=1.1102e-16
b=1e9  naive residual=1.0000e+00  stable residual=0.0000e+00
```

- `residual_naive` and `residual_stable` substitute each candidate into the left side `x² - b·x + 1`.
- `{residual_naive:.4e}` prints the value in scientific notation with four digits after the point.

The bad root shows a large residual: about 0.0035, 0.25 and 1 for b=10⁷, 10⁸ and 10⁹, while the stable root's residual is 0 or about 10⁻¹⁶. These residuals are close to the relative errors printed by snippet 013-20 below (`3.5e-03`, `2.5e-01`, `1.0e+00`). That is no accident. Write the computed root as the true root r plus an error e.

1. `(r+e)² - b(r+e) + 1 = r² + 2re + e² - br - be + 1`. Expand with the identity and the distributive law.
2. `= (r² - br + 1) + e(2r - b + e)`. Regroup the terms.
3. `= e(2r - b + e)`. The first group is zero, because r is a root.
4. Here r is near `1/b`, and e is no larger than r in size (at b=10⁹ the bad root is 0, so e=-r). Both are tiny next to b, so `2r - b + e` is close to `-b`. The residual is about `-b·e`.
5. The relative error is `|e|/r ≈ |e|·b`, because `r ≈ 1/b`. So the size of the residual is about the relative error.

The warning in item 5 of "How to think about it" above needs a different example. The factor `2r-b+e` depends on both the selected root r and the error e. For small e it is close to `2r-b`. At the roots `r=(b±√Δ)/2`, substitution gives `2r-b=±√Δ`, so nearly equal roots can make the residual much smaller than the error relative to a selected root. At the repeated root of `x²-2x+1=(x-1)²`, substituting `x=1+e` gives residual `e²`: for e=1/1000, the error is 1/1000 but the residual is only 1/1000000.

Do not infer nearly equal roots from a small `2r-b+e` alone. For `x²-(5/2)x+1=(x-1/2)(x-2)`, choose r=1/2 and e=3/2. Then `2r-b+e=0`, but `2r-b=-3/2`. The residual is zero because the candidate r+e=2 is the other root. An error measured from one selected root is not the same as the distance to the nearest root.

**Why a researcher cares.** Subtracting nearly equal floats is called **catastrophic cancellation**, and it is one of the main ways a correct formula becomes a wrong program. The main tutorial treats it in [chapter 40, Numerics and mixed precision](../../../tutorial/40_numerics_and_mixed_precision.md#catastrophic-cancellation-and-stable-reformulations), with a variance computed two ways in 32-bit floats: one way gives zero for data whose true variance is about 0.667. The cure there is the cure here: rearrange the algebra so the subtraction of large, nearly equal numbers never happens. The same idea protects softmax and cross-entropy in every deep-learning library, which the next lesson begins to prepare. A researcher who checks only that "the formula is right" and never looks at the sizes of the numbers will sooner or later publish a number produced by rounding.

## Mental model

Think of completing the square as separating a quadratic into a centered square plus a vertical offset. The centered square shows symmetry and where the optimum is attained; setting it equal to a constant shows whether zero, one, or two real roots exist. A “bowl” picture applies to a positive leading coefficient over the real line. A negative coefficient flips it, and a restricted domain may exclude the vertex.

## Speaking the language

Say “quadratic coefficient,” “discriminant,” “vertex,” “repeated root,” and “two distinct real roots.” Read `±` as “plus or minus,” explicitly resolving two candidates. Read `L(θ)` as “L of theta, the objective value at parameter theta.” Say “the minimizer is four and the minimum value is eight.” An optimum depends on both a function and its allowed domain.

## Translation practice

“The sum of squared residuals” becomes `Σ_{i=1}^2 (θ-y_i)²`, where `y₁=2` and `y₂=6` are the two observations. Read “the sum, for i from one through two, of the square of theta minus y sub i.” Python uses `(theta - 2)**2 + (theta - 6)**2`. Repair “the square root gives both signs”: the principal square root is nonnegative; solving a squared equation introduces the two sign choices. Repair “a tiny residual proves an exact root”: the computation supplies an approximate consistency check with a chosen tolerance.

**A note on the notation above (step-by-step layer).** `Σ` is the capital Greek letter sigma, "add up every term," introduced in lesson 005. The numbers attached to it say which terms: below it (written after `_`) the starting value of the index, `i=1`; above it (after `^`) the last value, 2. So `Σ_{i=1}^2 (θ-y_i)²` means: write the term once with i=1 and once with i=2, then add. Step by step: `Σ_{i=1}^2 (θ-y_i)² = (θ-y₁)² + (θ-y₂)² = (θ-2)² + (θ-6)²`, which is `L(θ)`.

## Exercises

1. Complete the square for `x²-10x+7`. Give its minimum and minimizer over the reals.
2. Solve `x²+4x-5=0` by completing the square, then factor to check.
3. For `3x²+2x+1=0`, compute Δ and classify the real roots.
4. For `-x²+6x-8`, give vertex form, the maximum, and both roots.
5. Solve `x²-4 < 0` and `x²-4 ≥ 0` over the reals.
6. Minimize `(θ-1)²+(θ-5)²` by completing the square. State the minimizer, minimum total squared error, and minimum mean squared error.
7. Does the formula `(-b±√Δ)/(2a)` apply when a=0? Solve `0x²+2x-6=0` separately.
8. Find the minimum of `(x-2)²` on the restricted domain `[4,∞)`. Does the unconstrained vertex belong to that domain?
9. Read `x=3±√5` aloud, list the two candidates, and translate their computation into two Python expressions using `math.sqrt`. Explain why replacing both by `3+√5` loses a possible solution.

## Worked solutions

1. `(x-5)²-18`; minimum -18 attained at x=5 because the square is nonnegative and can be zero there.
2. `(x+2)²=9`, so `x+2=±3`, giving x=1 or x=-5. Factoring yields `(x-1)(x+5)=0`.
3. `Δ=2²-4(3)(1)=-8`. There are no real roots. Completing the square gives `3(x+1/3)²+2/3`, always positive.
4. `-(x-3)²+1`; maximum one at x=3. Zero requires `(x-3)²=1`, giving x=2 or x=4.
5. First `(-2,2)`. Second `(-∞,-2] ∪ [2,∞)`. The strict inequality excludes roots; the non-strict one includes them.
6. `2θ²-12θ+26 = 2(θ-3)²+8`. Minimizer three; minimum total eight; minimum mean four after dividing by two observations.
7. No: the formula divides by zero. The remaining linear equation `2x-6=0` gives x=3.
8. For x≥4, x-2≥2, so the square is at least four, attained at x=4. The vertex x=2 is excluded. The domain changes the minimizer.
9. “x equals three plus or minus the square root of five”: candidates `3+√5` and `3-√5`. After `import math`, Python expressions are `3 + math.sqrt(5)` and `3 - math.sqrt(5)`. A square equation fixes a magnitude, so retaining only its positive sign discards the other candidate unless an additional domain restriction excludes it.

## Checkpoint

Derive, solve, and interpret `L(θ)=(θ-2)²+(θ-8)²`. It is `2(θ-5)²+18`, with minimizer five and minimum eighteen over all real θ. Solve `L(θ)=20`: `(θ-5)²=1`, hence θ=4 or θ=6. Explain why minimizing an objective and solving an objective equal to a target value are different tasks.

[Previous lesson](012_simultaneous_equations.md) · [Next lesson](014_exponentials_and_logarithms.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a quadratic appears: in an exercise, in a derivation in a paper, or in code.

1. **Is it a quadratic at all?** Write it as `ax²+bx+c` and read off a, b, c with their signs. Confirm `a≠0`. If a can be zero for some setting, treat that setting as a separate case.
2. **Expression or equation?** For an expression, the legal move is "add and subtract the same thing." For an equation, it is "do the same reversible thing to both sides": add or subtract a number, multiply or divide by a nonzero number. Squaring both sides can add solutions, so check every candidate in the original equation. Multiplying both sides by zero gives `0=0`, true for every input in the original domain. It loses the original constraint: `x=2` becomes `0=0`, which admits every real x, including 2. For an inequality, also track the direction when multiplying by a negative number.
3. **What is the question?** Roots (where is the output zero?), extremum (where is the output lowest or highest, and how low or high?), or sign (where is the output negative?). Each has its own tool: factoring or the formula, vertex form, the sign chart.
4. **What does the discriminant say?** Compute `Δ=b²-4ac` first. Its sign gives the number of real roots before any square root is taken.
5. **Where is the vertex?** `h=-b/(2a)`, `k=q(h)`. The sign of a says whether it is a minimum or a maximum.
6. **What is the domain?** The vertex is the global optimum over all real inputs. If the allowed inputs are restricted, check whether h is allowed. If it is not, and the allowed set is an interval, the quadratic only rises or only falls across it. Then the optimum on the side of the vertex (the minimum for a>0, the maximum for a<0) is at the end of the interval nearest h, provided that end is included; if that end is open, there is no optimum. For example, `q(x)=(x-2)²` on `[4,∞)` has minimum 4 at x=4, but on `(4,∞)` it has no minimum: its values come as close to 4 as you like without reaching it. In this case where h is excluded, the other kind of optimum (the maximum for a>0, the minimum for a<0) is at the end farthest from h only if that end is finite and included. It does not exist on `[4,∞)`, or at an excluded far endpoint: `(x-2)²` on `[4,5)` approaches 9 but never reaches it. For any allowed x there, `z=(x+5)/2` is also allowed, with x<z<5, and `q(z)-q(x)=(z-x)(z+x-4)>0`.
7. **Minimizer or minimum value?** Say which one is being reported, and its unit.
8. **Exact or float?** If the answer came from `math.sqrt` or NumPy, it is approximate. State the tolerance used in any check. If two nearly equal numbers were subtracted, distrust the result and look for a rearrangement.
9. **Was the answer checked by a different route?** Substitute into the original equation; compare the formula with completing the square; compare vertex form with the standard form at x=0.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- **Mean squared error as a training objective.** `line_loss` at lines 54–57 of [`code/00_foundations.py`](../../../code/00_foundations.py) returns `float(np.mean((guess - y) ** 2))`. Lines 111–114 of the same file compute the exact least-squares line with `np.linalg.lstsq` to compare with the trained one. The chapter is [Foundations: what AI, machine learning and deep learning are](../../../tutorial/00_foundations_ai_ml_deep_learning.md).
- **Least squares in closed form.** [Classical ML foundations, item 3, "Least squares from calculus and the normal equations"](../../../tutorial/00_classical_ml_foundations.md#least_squares) is this lesson's squared-error section with many parameters in place of one.
- **A penalty that pulls a parameter toward zero.** [Classical ML foundations, item 6, "Ridge regression and the geometry of a penalty"](../../../tutorial/00_classical_ml_foundations.md#ridge). Problem 8 below is the one-parameter case.
- **Gradient descent on a bowl and its stable range.** [Math 3, item 23, "Gradient descent and the exact quadratic threshold"](../../../tutorial/00_math_foundations_3_calculus_optimization.md#descent). Problem 7 below solves its stability condition as a quadratic inequality.
- **Vertex and roots as code.** `quadratic_vertex` (line 75) and `quadratic_roots` (line 81) in [`code/math/graphing.py`](../../../code/math/graphing.py), plotted in [Math 1C, unit C.10](../../../tutorial/00_math_foundations_1c_graphing.md#c10).
- **Cancellation.** [Chapter 40, "Catastrophic cancellation and stable reformulations"](../../../tutorial/40_numerics_and_mixed_precision.md#catastrophic-cancellation-and-stable-reformulations).

### A small investigation

**Question.** For `x² - b·x + 1 = 0`, how fast does the textbook formula for the small root lose accuracy as b grows, and does the product-of-roots route avoid the loss?

**Prediction, written before running.** The true small root is close to `1/b`. The textbook formula computes it as half the difference of two numbers of size b. A float carries about 16 significant digits, so the difference of two numbers of size b is uncertain by about `b×10^(-16)`. Relative to a root of size `1/b`, that is an error of about `b²×10^(-16)`. So the relative error should grow by a factor of about 100 for every factor of 10 in b, and reach 1 (no correct digits) near b=10⁸. The stable route uses one addition, one square root and one division, each accurate to about `10^(-16)`, so its relative error should stay near `10^(-16)` for every b.

**Method.** For b = 10¹, 10², …, 10⁹, compute the small root both ways in floats. Compute a reference value with 50 significant digits using the standard-library module `decimal`, which does decimal arithmetic at a precision the program chooses. Report `|computed - reference| / reference` for both routes.

**Criterion, decided before running.** The prediction is supported if (a) the stable route's relative error is below `10^(-15)` for all nine values of b, and (b) the textbook route's relative error is above `10^(-3)` at b=10⁷ and at least 0.1 at b=10⁸.

<!-- run:013-20 -->
```python
import math
from decimal import Decimal, getcontext

getcontext().prec = 50          # work with 50 significant digits for the reference value

print("  b      naive rel. error   stable rel. error")
for k in range(1, 10):
    b = 10.0**k
    root_delta = math.sqrt(b*b - 4.0)
    big = (b + root_delta) / 2.0
    naive = (b - root_delta) / 2.0
    stable = 1.0 / big
    B = Decimal(10)**k
    exact = (B - (B*B - 4).sqrt()) / 2
    err_naive = abs(Decimal(naive) - exact) / exact
    err_stable = abs(Decimal(stable) - exact) / exact
    print(f"1e{k}     {float(err_naive):.1e}            {float(err_stable):.1e}")
```
<!-- out:013-20 -->
```text
  b      naive rel. error   stable rel. error
1e1     4.3e-15            3.5e-17
1e2     1.2e-13            2.2e-17
1e3     2.1e-11            5.9e-17
1e4     1.1e-09            5.7e-17
1e5     3.4e-07            1.1e-16
1e6     7.6e-06            8.9e-17
1e7     3.5e-03            1.3e-17
1e8     2.5e-01            7.9e-17
1e9     1.0e+00            6.1e-17
```

How to read the program: `getcontext().prec = 50` sets the working precision of `decimal` to 50 significant digits. `Decimal(10)**k` is the exact integer `10^k` as a `Decimal`. `(B*B - 4).sqrt()` is `√Δ` to 50 digits; with that many digits the subtraction `B - √Δ` still leaves more than 30 correct digits, so `exact` is a trustworthy reference. `Decimal(naive)` converts a float to a `Decimal` with no rounding.

**Result.** (a) The stable column is between `1.3e-17` and `1.1e-16`: below `10^(-15)` at every b. (b) The naive column is `3.5e-03` at b=10⁷ and `2.5e-01` at b=10⁸. Both parts of the criterion are met. The size of the growth was predicted less well. From `4.3e-15` at b=10 to `1.0e+00` at b=10⁹ is a factor of about `2.3×10^14` over eight steps. Spread evenly, that is a factor of about 62 per step: the number which, multiplied by itself eight times, gives `2.3×10^14`, that is, its eighth root, `(2.3×10^14)^(1/8) ≈ 62`. (Dividing `2.3×10^14` by 8 would be wrong: the steps multiply the error, they do not add to it.) So the average growth was about 60 per step, not 100. The growth is also uneven: from 10⁵ to 10⁶ the error grows only by a factor of about 22, and from 10⁶ to 10⁷ by about 460. The prediction of a smooth factor of 100 was too tidy. Rounding error depends on the particular digits that are lost, so it follows a trend with scatter, not a formula.

**What would have changed my mind.** If the stable route had also lost accuracy, the explanation "the subtraction is the cause" would be wrong, and the square root would be the next suspect. If the naive error had stayed flat, the model "error of about `b×10^(-16)` in the difference" would be wrong. Neither happened. One thing the run does not show: that the product-of-roots route is safe for every quadratic. When b is negative the roles swap, and the root to compute by addition is the other one.

### Say it in one minute

"A quadratic is `a x squared plus b x plus c` with a not zero. Its graph is a parabola: a bowl if a is positive, a hill if a is negative. The key move is completing the square: factor a out of the two terms that contain x, take half of the x coefficient left inside the parentheses, square it, add and subtract it inside the parentheses, and the quadratic becomes a times a perfect square plus a constant. That one form answers three questions. The square is zero at h equals negative b over two a, so that is where the lowest or highest output is, and the constant k is that output. Setting the form to zero and taking a square root gives the quadratic formula, and the quantity under the root, the discriminant b squared minus four a c, tells you by its sign whether there are two real roots, one repeated root, or none. For an inequality, the roots cut the number line into intervals and the sign is constant on each. For the model in this lesson, which predicts the same unrestricted number theta for every observation, the sum of squared residuals is a quadratic in theta. Completing the square shows that its minimizer is the mean of the observations. On a computer the formula is evaluated in floats, so I check roots with a stated tolerance, and I avoid subtracting nearly equal numbers because that destroys digits."

## More practice, fully worked

Eight new problems, from routine to hard. Try each before reading its solution.

### Problem 1 (by hand, routine)

Complete the square for `x²+8x+3`. Give the minimum value and the minimizer over the real numbers.

**Solution.**

1. The x coefficient is 8. Half is 4. Its square is 16.
2. Add zero as `16-16`: `x² + 8x + 16 - 16 + 3`.
3. Recognise the square: `(x+4)² - 16 + 3`.
4. Combine: `(x+4)² - 13`.
5. `(x+4)² ≥ 0` for every real x, so the expression is at least -13.
6. Equality when `x+4=0`, x=-4. Minimizer -4, minimum value -13.
7. Check: at x=-4, `16 - 32 + 3 = -13`. At x=0: original 3; completed form `16-13=3`.

### Problem 2 (by hand, leading coefficient not one)

Solve `3x²-12x+9=0` by completing the square. Check with the quadratic formula.

**Solution.**

1. Divide both sides by 3 (nonzero): `x² - 4x + 3 = 0`.
2. Subtract 3 from both sides: `x² - 4x = -3`.
3. Half of -4 is -2; its square is 4. Add 4 to both sides: `x² - 4x + 4 = 1`.
4. Left side as a square: `(x-2)² = 1`.
5. Principal square root: `|x-2| = 1`.
6. Two cases: `x-2=1` or `x-2=-1`. So x=3 or x=1.
7. Check with the formula on the original equation, a=3, b=-12, c=9: `Δ = 144 - 108 = 36`, `√Δ=6`, `x = (12±6)/6`, giving `18/6=3` or `6/6=1`.
8. Check by substitution: `3·9 - 36 + 9 = 0` and `3 - 12 + 9 = 0`.

### Problem 3 (find and repair the error)

A solution reads: "`x²+6x=7`. Complete the square: `(x+3)²=7`. So `x=-3±√7`." Find the error, repair it, and show that the repaired answer is right and the given one is wrong.

**Solution.** The error is in the second sentence. `(x+3)²` equals `x²+6x+9`, so the left side was increased by 9 while the right side was left at 7. The repair is to add 9 to both sides.

1. `x² + 6x = 7`.
2. Add 9 to both sides: `x² + 6x + 9 = 16`.
3. `(x+3)² = 16`.
4. `|x+3| = 4`.
5. `x+3=4` or `x+3=-4`: x=1 or x=-7.
6. Check the repaired answers in the original: `1+6=7` and `49-42=7`. Both true.
7. Check the given answer `x=-3+√7`: `x+3=√7`, so `(x+3)²=7`, so `x²+6x+9=7`, so `x²+6x=-2`, not 7. It fails.

### Problem 4 (explain aloud)

Explain aloud, to someone who knows how to complete a square, why the sign of `b²-4ac` tells how many real roots `ax²+bx+c=0` has. Do not use the quadratic formula in the explanation.

**Model answer.** "Divide the equation by a, which is allowed because a is not zero, and complete the square. The equation becomes: the square of x plus b over two a equals delta over four a squared, where delta is b squared minus four a c. The left side is the square of a real number, so it is zero or positive. The denominator on the right, four a squared, is positive, again because a is not zero. So the right side has the same sign as delta. If delta is negative, a nonnegative number would have to equal a negative one, which is impossible, so there is no real root. If delta is zero, the square must be zero, which happens at exactly one x, negative b over two a. If delta is positive, the square equals a positive number, and exactly two real numbers have a given positive square, one positive and one negative, so there are two values of x plus b over two a and therefore two roots."

What makes this answer complete: it names where `a≠0` is used (twice), it gives a reason for each of the three cases, and it never says "plus or minus" without saying where the two cases come from.

### Problem 5 (coding)

Write a function `vertex(a, b, c)` that returns the vertex of `ax²+bx+c` exactly, says whether it is a minimum or a maximum, and refuses a=0. Test it on `x²-10x+7`, `-x²+6x-8` and `3x²+2x+1`, and check each result by evaluating the polynomial at h.

**Solution.**

<!-- run:013-21 -->
```python
from fractions import Fraction


def vertex(a, b, c):
    if a == 0:
        raise ValueError("a is zero: no vertex")
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    h = -b / (2*a)
    k = c - b**2 / (4*a)
    kind = "minimum" if a > 0 else "maximum"
    return h, k, kind


for a, b, c in [(1, -10, 7), (-1, 6, -8), (3, 2, 1)]:
    h, k, kind = vertex(a, b, c)
    check = a*h**2 + b*h + c
    print(f"a={a} b={b} c={c}: vertex ({h}, {k}) is a {kind}; q(h) = {check}")
```
<!-- out:013-21 -->
```text
a=1 b=-10 c=7: vertex (5, -18) is a minimum; q(h) = -18
a=-1 b=6 c=-8: vertex (3, 1) is a maximum; q(h) = 1
a=3 b=2 c=1: vertex (-1/3, 2/3) is a minimum; q(h) = 2/3
```

Line by line: the `if a == 0` test enforces the hypothesis. The three coefficients become fractions, so h and k are exact. `h = -b / (2*a)` and `k = c - b**2 / (4*a)` are the formulas of the vertex section. `kind = "minimum" if a > 0 else "maximum"` is a **conditional expression**: it has the value before `if` when the condition is true and the value after `else` when it is false. The loop prints the vertex and, as a check by a different route, `q(h)` computed from the standard form. The check equals k on every line. The three results agree with exercises 1, 4 and 3 of the original set: `(5,-18)` minimum, `(3,1)` maximum, and `(-1/3, 2/3)` minimum, which is positive, so `3x²+2x+1` has no real root.

### Problem 6 (connects to machine learning: the mean minimizes squared error)

Let `y₁, …, yₙ` be n≥1 real observations. Predict the same unrestricted real number θ for each one, with `L(θ) = (θ-y₁)² + … + (θ-yₙ)²`. Show by completing the square that L is minimized exactly at the mean `m = (y₁+…+yₙ)/n`, and that the minimum value is `(y₁²+…+yₙ²) - n·m²`. Then confirm with seven random integers.

**Solution.** Write S for the sum `y₁+…+yₙ` and Q for the sum of squares `y₁²+…+yₙ²`. Then `m=S/n`.

1. Expand one term with the identity: `(θ-yᵢ)² = θ² - 2yᵢθ + yᵢ²`.
2. Add the n terms. The `θ²` terms give `nθ²`. The linear terms give `-2(y₁+…+yₙ)θ = -2Sθ`. The constants give Q. So `L(θ) = nθ² - 2Sθ + Q`.
3. This is a quadratic with `a=n`, `b=-2S`, `c=Q`. Since n≥1, a>0: the vertex is a minimum.
4. Minimizer: `h = -b/(2a) = 2S/(2n) = S/n = m`. The mean.
5. Minimum value: `k = c - b²/(4a) = Q - 4S²/(4n) = Q - S²/n`.
6. Rewrite `S²/n` with `S=n·m`: `S²/n = n²m²/n = n·m²`. So `k = Q - n·m²`.
7. Vertex form: `L(θ) = n(θ-m)² + (Q - n·m²)`. So moving θ a distance t away from the mean raises L by exactly `n·t²`.
8. Check on the lesson's data, 2 and 6: n=2, S=8, Q=4+36=40, m=4, `k = 40 - 2·16 = 8`. This matches `2(θ-4)²+8`.

<!-- run:013-22 -->
```python
from fractions import Fraction
import random

random.seed(0)
ys = [random.randint(-9, 9) for _ in range(7)]
n = len(ys)
mean = Fraction(sum(ys), n)
print("observations:", ys)
print("n =", n, " sum =", sum(ys), " sum of squares =", sum(y*y for y in ys))
print("mean =", mean)


def loss(theta):
    return sum((theta - y)**2 for y in ys)


print("loss at the mean      :", loss(mean))
print("formula sum(y*y) - n*mean**2:", sum(y*y for y in ys) - n*mean**2)
for step in (Fraction(-1), Fraction(-1, 100), Fraction(1, 100), Fraction(1)):
    print("loss at mean +", step, "minus loss at mean =", loss(mean + step) - loss(mean), " n*step**2 =", n*step**2)
```
<!-- out:013-22 -->
```text
observations: [3, 4, -8, -1, 7, 6, 3]
n = 7  sum = 14  sum of squares = 184
mean = 2
loss at the mean      : 156
formula sum(y*y) - n*mean**2: 156
loss at mean + -1 minus loss at mean = 7  n*step**2 = 7
loss at mean + -1/100 minus loss at mean = 7/10000  n*step**2 = 7/10000
loss at mean + 1/100 minus loss at mean = 7/10000  n*step**2 = 7/10000
loss at mean + 1 minus loss at mean = 7  n*step**2 = 7
```

`random.seed(0)` fixes the sequence of random numbers, so the run is the same every time. `random.randint(-9, 9)` returns a random integer from -9 to 9, both included; the comprehension draws seven of them (the name `_` is a convention for a loop variable that is not used). The mean is 2. The loss at the mean, 156, equals the formula `Q - n·m² = 184 - 7·4 = 156`. The last four lines test step 7: moving a distance t from the mean, in either direction, raises the loss by exactly `7t²`, even for the small step 1/100. Every nearby θ is worse than the mean.

### Problem 7 (connects to machine learning: a stable range for the learning rate)

[Math 3, item 23](../../../tutorial/00_math_foundations_3_calculus_optimization.md#descent) shows that one step of gradient descent on `f(x)=x²` with learning rate η replaces x by `(1-2η)x`. (The derivation needs calculus; take the update rule as given here.) η is the Greek letter eta. Starting from any nonzero x, the method approaches the minimizer 0 exactly when `|1-2η|<1`; starting at x=0 it stays at 0 for every η. Find all such η by solving a quadratic inequality, then check the chapter's four rates 1/4, 3/4, 1 and 5/4.

**Solution.** First justify the convergence condition. Write m for the fixed multiplier `1-2η`, and `x_n` (say "x sub n") for x after n steps; `x_0` is the starting value.

1. One update gives `x_1=m x_0`. Two give `x_2=m x_1=m²x_0`. Each further update adds one factor m, so `x_n=m^n x_0` for every integer n≥1. Say: "after n steps, multiply the starting value by the nth power of m."
2. Taking absolute values gives `|x_n|=|m|^n |x_0|`. For m=1/2 and x_0=1, the sizes are 1/2, 1/4, 1/8, and so on. For m=-1/2 the sizes are the same, but the signs alternate.
3. If m=0, the first update reaches zero and all later values stay there. If `0<|m|<1`, put `d=1/|m|-1`, so d>0 and `|m|=1/(1+d)`. Repeated multiplication gives `(1+d)^n≥1+nd`: it holds at n=1, and multiplying the bound by 1+d gives `1+(n+1)d+nd²≥1+(n+1)d` for the next step. Therefore `|m|^n≤1/(1+nd)`. By taking n large enough, this upper bound becomes smaller than any chosen positive number. Thus `|x_n|` approaches zero.
4. If `|m|=1`, the size stays `|x_0|`. If `|m|>1`, the size grows at each step. Neither case approaches zero when x_0≠0. If x_0=0, every update stays zero for every m.

So for a nonzero start the exact condition is `|m|<1`, or `|1-2η|<1`. Now solve it.

1. Both sides of `|1-2η|<1` are nonnegative. For nonnegative numbers, u<v exactly when u²<v². So the condition is `(1-2η)²<1`.
2. Expand with the identity: `1 - 4η + 4η² < 1`.
3. Subtract 1 from both sides: `4η² - 4η < 0`.
4. Factor: `4η(η-1) < 0`.
5. Divide by 4 (positive, direction kept): `η(η-1) < 0`.
6. Roots of the product: η=0 and η=1. Three intervals.
7. η<0, test η=-1: `(-1)(-2)=2`, positive. Excluded.
8. 0<η<1, test η=1/2: `(1/2)(-1/2)=-1/4`, negative. Included.
9. η>1, test η=2: `2·1=2`, positive. Excluded.
10. The inequality is strict, so the roots are excluded. Solution: `0<η<1`, the open interval `(0,1)`.
11. Check by a different route, directly from the absolute value: `|1-2η|<1` means `-1 < 1-2η < 1`. Subtract 1: `-2 < -2η < 0`. Divide by -2 and reverse both inequalities: `1 > η > 0`. The same interval.

<!-- run:013-23 -->
```python
from fractions import Fraction

for eta in (Fraction(1, 4), Fraction(3, 4), Fraction(1), Fraction(5, 4)):
    multiplier = 1 - 2*eta
    x = Fraction(1)
    path = [x]
    for step in range(4):
        x = multiplier * x
        path.append(x)
    inside = 0 < eta < 1
    print(f"eta={eta}: multiplier={multiplier}  0<eta<1 is {inside}  x after 0..4 steps: {[str(v) for v in path]}")
```
<!-- out:013-23 -->
```text
eta=1/4: multiplier=1/2  0<eta<1 is True  x after 0..4 steps: ['1', '1/2', '1/4', '1/8', '1/16']
eta=3/4: multiplier=-1/2  0<eta<1 is True  x after 0..4 steps: ['1', '-1/2', '1/4', '-1/8', '1/16']
eta=1: multiplier=-1  0<eta<1 is False  x after 0..4 steps: ['1', '-1', '1', '-1', '1']
eta=5/4: multiplier=-3/2  0<eta<1 is False  x after 0..4 steps: ['1', '-3/2', '9/4', '-27/8', '81/16']
```

For each rate the program starts at x=1 and applies the update four times; `path.append(x)` adds the new value to the end of the list `path`. `0 < eta < 1` is a chained comparison, true when both parts are. For η=1/4 the values halve toward 0. For η=3/4 they also shrink toward 0, changing sign each step. Both rates are inside `(0,1)`. For η=1, an excluded endpoint, the value flips between 1 and -1 and never shrinks. For η=5/4, outside the interval, the size grows by a factor 3/2 each step. This is the behaviour the chapter reports for its four rates.

### Problem 8 (hard: a penalty moves the minimizer)

Add a penalty `λθ²` with λ≥0 (λ is the Greek letter lambda, said "LAM-duh"; here a fixed number that sets the strength of the penalty) to the lesson's objective: `L_λ(θ) = (θ-2)² + (θ-6)² + λθ²`. Find the minimizer and the minimum value as formulas in λ. Evaluate for λ = 0, 2, 6 and 38. What happens to the minimizer as λ grows, and why can it never reach 0?

**Solution.**

1. From the lesson, `(θ-2)² + (θ-6)² = 2θ² - 16θ + 40`.
2. Add the penalty: `L_λ(θ) = (2+λ)θ² - 16θ + 40`.
3. Coefficients: `a=2+λ`, `b=-16`, `c=40`. Since λ≥0, a≥2>0: a quadratic with a minimum, for every allowed λ.
4. Minimizer: `h = -b/(2a) = 16/(2(2+λ)) = 8/(2+λ)`.
5. Minimum value: `k = c - b²/(4a) = 40 - 256/(4(2+λ)) = 40 - 64/(2+λ)`.
6. λ=0: `h=8/2=4`, `k=40-32=8`. The lesson's answer, as it must be.
7. λ=2: `h=8/4=2`, `k=40-16=24`.
8. λ=6: `h=8/8=1`, `k=40-8=32`.
9. λ=38: `h=8/40=1/5`, `k=40-64/40=40-8/5=192/5`.
10. As λ grows, the denominator `2+λ` grows and `h=8/(2+λ)` shrinks toward 0. It never equals 0, because a fraction with numerator 8 is not zero. The data keep pulling θ toward 4 and the penalty pulls it toward 0; the minimizer is the balance point, and no finite λ removes the data's pull.
11. The minimum value grows toward 40, which is `L_λ(0)`: the cost of ignoring the data.

<!-- run:013-24 -->
```python
from fractions import Fraction

for lam in (0, 2, 6, 38):
    a = Fraction(2 + lam)
    b = Fraction(-16)
    c = Fraction(40)
    theta = -b / (2*a)
    value = c - b**2 / (4*a)
    print(f"lambda={lam}: minimizer {theta}, minimum value {value}")
```
<!-- out:013-24 -->
```text
lambda=0: minimizer 4, minimum value 8
lambda=2: minimizer 2, minimum value 24
lambda=6: minimizer 1, minimum value 32
lambda=38: minimizer 1/5, minimum value 192/5
```

The name `lam` is used because `lambda` is a reserved word in Python and cannot be a variable name. The four printed lines match steps 6 to 9. This penalty is the one-parameter form of ridge regression, or **L2 regularisation**: adding a multiple of the squared parameter to the loss. See [Classical ML foundations, item 6](../../../tutorial/00_classical_ml_foundations.md#ridge). **Weight decay** instead shrinks a parameter as part of each training update. With plain gradient descent the two give the same update after matching coefficient conventions. They are not equivalent in general for adaptive optimizers: training methods that scale updates using past gradients, the slopes of the loss with respect to the parameters. [Chapter 18, section 18.3(e)](../../../tutorial/18_optimization_deep_dive.md) develops that distinction; source 9 below supplies the primary reference. The algebra here shows its two effects in the smallest case: it shrinks the parameter toward zero, and it raises the training error that is reached.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pq013_quadratics_and_completing_the_square.ipynb`](../../../notebooks/prereq_steps/pq013_quadratics_and_completing_the_square.ipynb) (its source of truth is the paired `.py` file beside it). It follows the lesson's order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice." It redraws all six figures of this lesson, adds a parabola whose coefficients a, b and c you can change (with the vertex, roots and discriminant recomputed), lets you change the grid of the `argmin` search to see it miss the true vertex, and ends with five "Try it" exercises whose answer cells run. Values meant to be changed are marked `# <- edit me`.

## Sources

Every URL below was opened on 2026-12-08 and checked to say what is cited. The initial checks and supporting phrases are in `runs/prereq_steps_20261208/013_sources_checked.md`; the additional check for source 9 is in `runs/prereq_steps_20261208/second_pass/013_disposition.md`.

**Primary sources**

1. *math — Mathematical functions*, Python 3.13 documentation, Python Software Foundation. <https://docs.python.org/3.13/library/math.html> (accessed 2026-12-08). States the rule for `math.isclose`, `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)`, its defaults `rel_tol=1e-09` and `abs_tol=0.0`, the advice to pass an absolute tolerance when comparing with zero, that the current implementation raises `ValueError` for invalid operations such as `sqrt(-1.0)`, and that `math.ulp(x)` returns "the value of the least significant bit of x, such that the first float bigger than x is x + ulp(x)". Used in: the formula section (`math domain error`) and the numerical root checks section (the spacing of floats near `10^18`).
2. *6. Expressions*, The Python Language Reference 3.13, Python Software Foundation. <https://docs.python.org/3.13/reference/expressions.html> (accessed 2026-12-08). States that `^` "yields the bitwise XOR (exclusive OR) of its arguments" and that the power operator binds more tightly than a unary minus on its left, so `-1**2` is `-1`. Used in: the numerical root checks section.
3. *Built-in Functions*, Python 3.13 documentation. <https://docs.python.org/3.13/library/functions.html> (accessed 2026-12-08). Documents `round(number, ndigits)` as returning a rounded value. Used in: completing the square and numerical root checks.
4. *fractions — Rational numbers*, Python 3.13 documentation. <https://docs.python.org/3.13/library/fractions.html> (accessed 2026-12-08). The `Fraction` constructor and exact rational arithmetic. Used in every exact snippet.
5. *decimal — Decimal fixed-point and floating-point arithmetic*, Python 3.13 documentation. <https://docs.python.org/3.13/library/decimal.html> (accessed 2026-12-08). States that the module "has a user alterable precision," that construction from a float "performs an exact conversion," and documents `sqrt()`. Used in: the small investigation.
6. *15. Floating-Point Arithmetic: Issues and Limitations*, The Python Tutorial 3.13. <https://docs.python.org/3.13/tutorial/floatingpoint.html> (accessed 2026-12-08). States that floats are binary fractions and that almost all platforms map Python floats to IEEE 754 binary64 values with 53 bits of precision. Used in: the numerical root checks section.
7. *numpy.linspace*, *numpy.argmin* and *numpy.sqrt*, NumPy v2.5 Manual. <https://numpy.org/doc/2.5/reference/generated/numpy.linspace.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.argmin.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.sqrt.html> (accessed 2026-12-08). `linspace` returns evenly spaced numbers with the stop value included by default, and its "See also" list contrasts it with `geomspace`, "numbers spaced evenly on a log scale"; `argmin` returns the index of the minimum, the first one if there are several; `sqrt` returns `nan` for negative real inputs. Used in: the vertex, squared-error and formula sections.
8. David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic," *Computing Surveys*, March 1991, reprinted as Appendix D of the *Numerical Computation Guide*. <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html> (accessed 2026-12-08). Its section "Cancellation" defines catastrophic cancellation, uses the quadratic formula as its example, and gives the rearranged formula that avoids the subtraction. Used in: the numerical root checks section and the small investigation.

9. Ilya Loshchilov and Frank Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019. <https://arxiv.org/abs/1711.05101> (accessed 2026-12-08). The abstract states that L2 regularisation and weight decay are "equivalent for standard stochastic gradient descent" but "not" for "adaptive gradient algorithms, such as Adam." Used in: Problem 8, to separate an L2 penalty from an optimizer's weight-decay update. The second-review disposition records this source check.

**Secondary sources to expand with**

- *College Algebra 2e*, OpenStax (Rice University), section 2.5 "Quadratic Equations." <https://openstax.org/books/college-algebra-2e/pages/2-5-quadratic-equations> (accessed 2026-12-08). A free textbook treatment with many more worked examples of factoring, the square root property, completing the square, the formula and the discriminant.
- *College Algebra 2e*, OpenStax, section 5.1 "Quadratic Functions." <https://openstax.org/books/college-algebra-2e/pages/5-1-quadratic-functions> (accessed 2026-12-08). Vertex, axis of symmetry, and maximum and minimum problems with graphs. Note that it calls `a(x-h)²+k` the "standard form"; this lesson calls it vertex form.
- *NumPy: the absolute basics for beginners*, NumPy v2.5 Manual. <https://numpy.org/doc/2.5/user/absolute_beginners.html> (accessed 2026-12-08). What an array is and how arithmetic on arrays works, for the NumPy snippets here.

**Unverified**

- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms* (SIAM) is the standard reference for rounding-error analysis and is often cited for the stable quadratic formula. The publisher's page refused automated access on 2026-12-08, so its contents were not checked and nothing in this lesson relies on it.
