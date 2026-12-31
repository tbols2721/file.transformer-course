# Expressions equations and inequalities

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Every program marked with a `run` comment was run to produce the output shown under it. Type each one into a file, predict its output on paper, then run it yourself, as [lesson 001](001_learning_and_running_python.md) showed.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

The Python in this layer uses a few words that earlier lessons did not teach. Each one is explained at the place where it first appears: a **name** and **assignment** (`x = 4`), a **list** (`[1, 2, 3]`), a **`for` loop**, an **`if` statement**, a **function definition** (`def`), and **`try` / `except`**. You do not need to know them in advance.

Algebra represents unknown or changing quantities with symbols. Its purpose is to reason about a relationship once rather than recalculate every possible case. Every transformation must preserve the claim's meaning and its allowed inputs.

## Prerequisites

[Lesson 006](006_powers_roots_and_scale.md). You should understand signed numbers, fractions, powers, operation order, and comparison symbols.

## Learning goals

Substitute into an expression, combine like terms, expand and factor simple expressions, solve linear equations, classify equations with no or infinitely many solutions, solve inequalities, and identify transformations that can lose or introduce solutions.

## Variables and expressions

A **variable** is a symbol representing a quantity whose value may be unknown or may vary. In `3x + 2`, x is the variable, 3 is its **coefficient**, and 2 is a constant. Written multiplication may omit the sign: `3x` means `3 × x`. Python requires `3 * x`.

An expression does not make a truth claim until placed in a relationship. `3x + 2` is an expression. `3x + 2 = 11` is an equation. For a **substitution**, replace x with a value consistently. At `x = 4`, `3x + 2 = 3 × 4 + 2 = 14`.

The **domain** is the set of allowed inputs. The expression `1/x` has real domain excluding zero because division by zero is undefined. An expression can have further restrictions from context: a record count is a nonnegative integer even if an algebraic formula can accept other real values.

### Step by step: variables, expressions, substitution and domain

This section has four ideas. Take them one at a time: (1) a letter that stands for a number, (2) an expression, (3) substitution, (4) the domain.

**Say it aloud.** Read `3x + 2` two ways.

- Symbol by symbol: "three x plus two".
- By meaning: "take the number x, multiply it by three, then add two".

The second reading tells you the order of the work: multiply first, then add. That order comes from the operation order of [lesson 003](003_signed_numbers_and_order.md): multiplication is done before addition unless parentheses say otherwise.

Do not say "thirty x" or read `3x` as a two-digit number. In `3x` the 3 and the x are two separate things with a hidden multiplication sign between them. `34` means thirty-four; `3x` at `x = 4` means `3 × 4`, which is twelve, not thirty-four.

Read `1/x` as "one over x" (symbols) and as "one divided by the nonzero number x" (meaning). The word "nonzero" is part of the meaning reading, because it states the restriction.

Read `x = 4` in mathematics as "x equals four". When it is used for substitution, say the whole instruction: "evaluate three x plus two at x equal to four".

**How to think about it.** Ask these questions about `3x + 2`, in this order.

1. *What kind of object is it?* It is an **expression**: a recipe that produces a number once x is given. It is not a number yet, and it is not a statement. You cannot ask "is `3x + 2` true?", in the same way that you cannot ask "is 14 true?".
2. *What are its parts?* The **variable** is x. The **coefficient** is 3: the number that multiplies the variable. The **constant** is 2: the part that does not change when x changes. A part joined to the others by `+` or `−` is called a **term**; this expression has two terms, `3x` and `2`.
3. *What is fixed and what varies?* The 3 and the 2 are fixed. The x varies. Each choice of x gives one value of the expression.
4. *What inputs are allowed?* For `3x + 2`, every real number: you can always multiply by three and add two. For `1/x`, every real number except zero.
5. *What is the smallest example?* Put `x = 0`: `3 × 0 + 2 = 2`. At zero only the constant is left. Put `x = 1`: `3 × 1 + 2 = 5`. Going from 0 to 1 raised the value by 3, the coefficient.
6. *What is it NOT saying?* It does not say that x has a particular value. It does not say that x is unknown for ever. It only describes a calculation that works for any allowed x.

A second point about the word "variable". The lesson says a variable's value "may be unknown or may vary". These are two different uses of the same letter.

- In `3x + 2 = 11` the letter x is an **unknown**: there is a specific number that we are trying to find.
- In "total time is `6 + 2n` seconds" the letter n **varies**: we want the formula for every count n.

The algebra is the same for both uses. The question that you answer is different.

**By hand, every step.** Evaluate `3x + 2` at `x = 4`.

1. Write the expression with the hidden multiplication sign shown: `3 × x + 2`. (Rule: written multiplication may omit the sign.)
2. Replace every x by the value, in parentheses: `3 × (4) + 2`. (Rule: substitution replaces each occurrence of the variable by the same value.)
3. Multiply first: `3 × 4 = 12`, so the expression is now `12 + 2`. (Rule: multiplication before addition.)
4. Add: `12 + 2 = 14`.

Check by a different route. The expression means "three copies of x, and then two more". Three copies of 4 is `4 + 4 + 4 = 12`. Two more is 14. The two routes agree.

Now a value that needs the parentheses of step 2. Evaluate `3x + 2` at `x = −5`.

1. `3 × x + 2`.
2. `3 × (−5) + 2`. Without the parentheses you would write `3 × −5 + 2`, which is still correct here but is easy to misread. With a power it is not safe at all, as the common mistake below shows.
3. `3 × (−5) = −15`. (Rule from lesson 003: a positive number times a negative number is negative.)
4. `−15 + 2 = −13`. (Start at −15 on the number line and move 2 to the right.)

Check by a different route: at `x = −5` the value should be `3 × 9 = 27` lower than at `x = 4`, because x dropped by 9 and each unit of x is worth 3. `14 − 27 = −13`. The routes agree.

Now the domain of `1/x`. Try four inputs:

1. `x = 2`: `1/2`. Allowed.
2. `x = −4`: `1/(−4) = −1/4`. Allowed.
3. `x = 1/3`: `1 ÷ (1/3) = 1 × 3 = 3`. Allowed. (Rule from [lesson 004](004_fractions.md): to divide by a fraction, multiply by its reciprocal.)
4. `x = 0`: `1/0` asks for a number q with `q × 0 = 1`. Every number times zero is zero, so no such q exists. Not allowed.

So the real domain of `1/x` is "every real number except zero".

**In Python, line by line.** This program is plain Python: it uses only what comes with the language (the standard library), no extra packages.

<!-- run:007-01 -->
```python
from fractions import Fraction

x = 4
print("x =", x, "gives", 3 * x + 2)

for x in [-5, 0, 1, 4, Fraction(1, 3)]:
    value = 3 * x + 2
    print("x =", x, "gives", value)

for x in [2, -4, Fraction(1, 3), 0]:
    try:
        print("1/x at x =", x, "is", Fraction(1) / x)
    except ZeroDivisionError as e:
        print("1/x at x =", x, "is undefined:", type(e).__name__)
```

<!-- out:007-01 -->
```text
x = 4 gives 14
x = -5 gives -13
x = 0 gives 2
x = 1 gives 5
x = 4 gives 14
x = 1/3 gives 3
1/x at x = 2 is 1/2
1/x at x = -4 is -1/4
1/x at x = 1/3 is 3
1/x at x = 0 is undefined: ZeroDivisionError
```

Line by line:

- `from fractions import Fraction` makes exact fractions available, as in lesson 004. Say: "from the fractions module, import Fraction".
- `x = 4` is an **assignment**: it makes the **name** `x` refer to the value 4. Say: "assign four to x". It is an instruction that is carried out now. It is not the mathematical claim "x equals four".
- `print("x =", x, "gives", 3 * x + 2)` first works out `3 * x + 2` with the current value of x. Python needs the `*`; it does not accept `3x`. Then `print` shows its four items with one space between them. The text inside quotation marks is shown as written; the name `x` outside quotation marks is replaced by its value.
- `[-5, 0, 1, 4, Fraction(1, 3)]` is a **list**: several values in order, between square brackets, separated by commas.
- `for x in [...]:` is a **`for` loop**. It takes the values of the list one at a time. For each one it assigns the value to `x` and then runs the indented lines below it. Say: "for each x in the list, do the following". The colon and the indentation (four spaces) mark which lines belong to the loop.
- `value = 3 * x + 2` evaluates the expression at the current x and assigns the result to the name `value`. After the first pass, `x` is −5 and `value` is −13.
- The second loop tries `1/x`. `Fraction(1) / x` is the exact number one divided by x.
- `try:` … `except ZeroDivisionError as e:` means: "try the indented line; if it stops with the error called ZeroDivisionError, do not stop the program; run the lines under `except` instead". The name `e` refers to the error, and `type(e).__name__` is the name of the kind of error.

Compare the output with the hand work: 14 at 4, −13 at −5, 2 at 0 (only the constant), 5 at 1, and 3 at one third (`3 × 1/3 + 2 = 1 + 2`). The last line shows that Python refuses `1/0`, as the mathematics does.

**Picture.**

![A table with three rows: the input x from minus two to six, the value of three x plus two for each input, and the constant eleven. The column for x equals three is shaded and hatched because both lower rows show eleven there.](../../figures/007_substitution_table.png)

Look first at the top two rows. Each column is one substitution: the top cell is the input x and the cell below it is the value of `3x + 2` at that input. Move one column to the right and the value rises by 3 every time: that is the coefficient at work. The third row and the shaded column belong to the next section but one (solving); for now, use the picture to see that an expression has a whole row of values, one for each input.

**Common mistake.** Two mistakes, each with what really happens.

The first is to type mathematics into Python unchanged. The program below asks Python to read the text `3x + 2` as code, and reports the error instead of stopping. (`compile` checks the syntax and prepares code without running it. `"<demo>"` is a label for the source text in error reports, not a file to open. `"eval"` says the text contains one expression. `e.msg` reads the error object's message attribute: the text explaining the syntax error.)

<!-- run:007-02 -->
```python
try:
    compile("3x + 2", "<demo>", "eval")
except SyntaxError as e:
    print(type(e).__name__, "-", e.msg)

x = -2
print("wrong:", -2 ** 2)
print("right:", (-2) ** 2)
print("with the name:", x ** 2)
```

<!-- out:007-02 -->
```text
SyntaxError - invalid decimal literal
wrong: -4
right: 4
with the name: 4
```

Python reads `3x` as the start of a number that then goes wrong, so the message is "invalid decimal literal" (a **literal** is a value written directly in the code, such as `3`). How to notice: this caught error prints its type, `SyntaxError`, and its message, without a line number. An uncaught syntax error in a file also identifies the offending line. `SyntaxError` means "this is not valid Python", not "your arithmetic is wrong". The repair: write `3 * x + 2`.

The second mistake is to substitute a negative number without parentheses. `-2 ** 2` gives −4, because Python (like written mathematics) does the power before the minus sign: it computes `2 ** 2 = 4` and then negates. The value of `x^2` at `x = −2` is `(−2) × (−2) = 4`. How to notice: a square of a real number can never be negative, so −4 must be wrong. The repair: always put a substituted value in parentheses, `(-2) ** 2`. When the value is stored in a name, `x ** 2` is safe, because Python substitutes the whole value −2.

**Why a researcher cares.** Every formula in machine learning is an expression with a domain, and real code has to keep the inputs inside it. The layer normalization of the Transformer (taught in [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.10c) divides by a square root: the formula there is `(x − μ)/√(σ² + ε)`. Here x is one of the numbers being normalized. μ ("mu") is their mean: add the numbers and divide by their count. σ² ("sigma squared") is their variance: the mean of the squared differences from μ. σ ("sigma") is its nonnegative square root. ε ("epsilon") is a small positive constant. For equal inputs, such as 3 and 3, μ is 3, each `x − μ` is 0, and σ² is 0. Without ε the fraction would be `0/0`, outside its domain. Adding ε keeps the denominator positive and limits the scaling when the variance is very small; it changes the formula rather than cancelling a factor. You can see the same thing in this repository's NumPy Transformer, [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 187: `self.rstd = 1.0 / np.sqrt(var + self.eps)`. In this preview, `np` is the short name for NumPy, a package for numerical calculations, and `np.sqrt` takes the nonnegative square root of each input. The name `self` refers to the current layer object; the dot reads or writes a named value attached to it. Here `self.eps` holds epsilon, and the assignment stores the computed reciprocal square root in `self.rstd`. When a training run prints `nan` ("not a number"), the first question an experienced person asks is the one from this section: which expression received an input outside its domain?

## Like terms and distribution

**Like terms** have the same variable part. Three copies of x plus two copies of x give five copies of x:

```text
3x + 2x - 4 + 7 = 5x + 3
```

But `x + x^2` cannot be combined into `2x^2` or `2x`; the terms represent different relationships. Substituting `x = 3` quickly disproves either proposed equality.

The distributive law expands grouped terms:

```text
4(x - 2) = 4x - 8
-(x + 3) = -x - 3
```

The second expression multiplies the entire group by negative one. Forgetting to change both signs changes the expression. **Factoring** reverses distribution: `6x + 9 = 3(2x + 3)`. You can verify an expansion or factorization by distributing and by trying several substitutions. Several successful substitutions are useful checks, but a general identity needs a valid general derivation.

### Step by step: like terms, distribution and factoring

This section has four ideas: (1) combining like terms, (2) why unlike terms do not combine, (3) the distributive law used to expand, (4) the same law read backwards, which is factoring.

**Say it aloud.**

- `3x + 2x = 5x`: "three x plus two x equals five x". By meaning: "three copies of a number and two more copies of the same number are five copies of it".
- `x^2`: "x squared". By meaning: "x multiplied by x".
- `4(x − 2)`: "four times the quantity x minus two". Say the words "the quantity" every time, because they tell the listener where the parentheses are. "Four times x minus two" without them means `4x − 2`, a different expression.
- `−(x + 3)`: "the negative of the quantity x plus three", or "minus the quantity x plus three". By meaning: "negative one times the whole group".
- `6x + 9 = 3(2x + 3)`: "six x plus nine equals three times the quantity two x plus three". By meaning: "three is a factor of both terms, so it can be written once, outside".

How not to say it: do not read `4(x − 2)` as "four of x minus two" in the sense of a function "four" applied to an input. The parentheses here mean multiplication. Lesson 008 introduces `f(x)`, where the same parentheses mean something else; the context tells you which.

**How to think about it.**

1. *What kind of statement is `3x + 2x − 4 + 7 = 5x + 3`?* It is an **identity**: a statement that two expressions have the same value for every allowed x. That is a much stronger claim than an equation that holds for one x. So the question to ask is: "what law makes this true for all x at once?"
2. *What law?* The **distributive law**: for all numbers a, b and c, `a(b + c) = ab + ac`. [Lesson 002](002_numbers_and_place_value.md) used it for whole numbers (`7 × 13 = 7 × 10 + 7 × 3`). Read from right to left, it says `ab + ac = a(b + c)`: a common factor can be collected. Combining like terms is this law with the common factor x: `3x + 2x = (3 + 2)x = 5x`.
3. *What is a "like term"?* Two terms are like terms when their variable parts are exactly the same: `3x` and `2x` (both have x), or `4x^2` and `−x^2` (both have x squared), or two constants such as −4 and 7 (neither has a variable). Only the coefficients differ.
4. *What would break it?* Terms with different variable parts. In `x + x^2` the first term has variable part x and the second has x squared. No common variable part can be collected so that only a number is left inside the parentheses. (You can write `x + x^2 = x(1 + x)`, but that is factoring: the group `1 + x` still contains x. The two terms have not merged into one.)
5. *What is the smallest test?* A substitution. One input where two expressions differ proves that they are not identical. This is a **counterexample**: one case that shows a claim about every case is false.
6. *What is it NOT saying?* A few substitutions that agree do not prove an identity. The lesson says so, and the program below shows a false identity that passes two tests.

**By hand, every step.** Simplify `3x + 2x − 4 + 7`.

1. Group the like terms: `(3x + 2x) + (−4 + 7)`. (Rule: addition may be regrouped and reordered. Subtracting 4 is the same as adding −4, from lesson 003, so every term can be treated as added.)
2. Collect the common factor x in the first group: `3x + 2x = (3 + 2)x`. (Distributive law, read right to left.)
3. Add the coefficients: `(3 + 2)x = 5x`.
4. Add the constants: `−4 + 7 = 3`. (Start at −4, move 7 to the right.)
5. Result: `5x + 3`.

Check by a different route: substitute `x = 2` into the original and into the result. Original: `3 × 2 + 2 × 2 − 4 + 7 = 6 + 4 − 4 + 7 = 13`. Result: `5 × 2 + 3 = 13`. They agree. This check cannot prove the identity, but a slip in steps 2 to 4 would almost surely have shown here.

Expand `4(x − 2)`.

1. Write the subtraction as adding a negative: `4(x + (−2))`.
2. Distribute the 4 over both terms: `4 × x + 4 × (−2)`. (Distributive law.)
3. Multiply: `4x + (−8)`.
4. Write adding a negative as subtraction: `4x − 8`.

Expand `−(x + 3)`.

1. A minus sign in front of a group means multiplication by −1: `(−1)(x + 3)`.
2. Distribute the −1 over both terms: `(−1) × x + (−1) × 3`. (Distributive law.)
3. Multiply: `−x + (−3)`.
4. Rewrite: `−x − 3`.

Check both at `x = 5`. `4(5 − 2) = 4 × 3 = 12` and `4 × 5 − 8 = 12`. `−(5 + 3) = −8` and `−5 − 3 = −8`.

Factor `6x + 9`.

1. Find a number that divides both coefficients. 6 = 3 × 2 and 9 = 3 × 3, so 3 divides both.
2. Rewrite each term with that factor shown: `3 × 2x + 3 × 3`.
3. Collect the common factor: `3(2x + 3)`. (Distributive law, read right to left.)

Check by the opposite operation: distribute. `3 × 2x + 3 × 3 = 6x + 9`. This returns the starting expression, so the factoring is right.

Show that `x + x^2` is not `2x^2` and is not `2x`, at `x = 3`.

1. `x + x^2` at 3: `3 + 3 × 3 = 3 + 9 = 12`.
2. `2x^2` at 3: `2 × (3 × 3) = 2 × 9 = 18`. (The power is done before the multiplication by 2.)
3. `2x` at 3: `2 × 3 = 6`.
4. 12 is not 18 and 12 is not 6. One counterexample is enough: neither proposed identity is true.

**In Python, line by line.** The first program is plain Python. It tests the proposed identities at several inputs.

<!-- run:007-03 -->
```python
print("x | 3x+2x-4+7 | 5x+3 | x+x^2 | 2x^2 | 2x")
for x in [-2, 0, 1, 3, 10]:
    print(x, "|", 3 * x + 2 * x - 4 + 7, "|", 5 * x + 3, "|", x + x ** 2, "|", 2 * x ** 2, "|", 2 * x)

agree = []
for x in range(-10, 11):
    if x + x ** 2 == 2 * x ** 2:
        agree.append(x)
print("x + x^2 and 2x^2 agree only at:", agree)
```

<!-- out:007-03 -->
```text
x | 3x+2x-4+7 | 5x+3 | x+x^2 | 2x^2 | 2x
-2 | -7 | -7 | 2 | 8 | -4
0 | 3 | 3 | 0 | 0 | 0
1 | 8 | 8 | 2 | 2 | 2
3 | 18 | 18 | 12 | 18 | 6
10 | 53 | 53 | 110 | 200 | 20
x + x^2 and 2x^2 agree only at: [0, 1]
```

Line by line:

- The first `print` shows a heading so that the columns can be read. The bar `|` is only a separator inside the text.
- The loop evaluates five expressions at each x. `x ** 2` is Python for x squared. Python does `**` before `*`, and `*` before `+`, as in written mathematics, so `2 * x ** 2` means `2 × (x^2)`.
- `agree = []` assigns an empty list to the name `agree`.
- `range(-10, 11)` produces the integers from −10 through 10. The second number, 11, is the first one that is NOT produced. Say: "the integers from minus ten up to, but not including, eleven".
- `if x + x ** 2 == 2 * x ** 2:` is an **`if` statement**. `==` compares two values and gives `True` or `False`. When the comparison is `True`, the indented line runs; otherwise it is skipped.
- `agree.append(x)` adds the current x to the end of the list.

Read the table. Columns two and three are equal in every row: consistent with the identity `3x + 2x − 4 + 7 = 5x + 3`. Columns four, five and six differ at `x = 3` (12, 18, 6), as in the hand work. Now look at the rows `x = 0` and `x = 1`: there `x + x^2`, `2x^2` and `2x` are all equal. A person who tested only 0 and 1 would "confirm" a false identity. The last line states it exactly: of the 21 integers tried, the false identity holds at two.

The second program uses **SymPy**, a Python package for exact algebra with symbols. It is not part of the standard library; it is installed in this project. Use it to check algebra that you have done by hand, not in place of doing it.

<!-- run:007-04 -->
```python
import sympy as sp

x = sp.symbols("x")
print(sp.expand(4 * (x - 2)))
print(sp.expand(-(x + 3)))
print(sp.factor(6 * x + 9))
print(sp.simplify(3 * x + 2 * x - 4 + 7))
print(sp.expand(x + x ** 2 - 2 * x ** 2))
print(sp.expand(3 * (2 * x + 3) - (6 * x + 9)))
```

<!-- out:007-04 -->
```text
4*x - 8
-x - 3
3*(2*x + 3)
5*x + 3
-x**2 + x
0
```

Line by line:

- `import sympy as sp` loads the package and gives it the short name `sp`.
- `x = sp.symbols("x")` makes the Python name `x` refer to a **symbol**: a SymPy `Symbol` object that stands for an unspecified mathematical number. The Python name still has a value: that object. SymPy can build expressions with it without choosing a numerical value for the number it represents.
- `sp.expand(...)` distributes and collects like terms. `sp.factor(...)` collects common factors.
- SymPy prints `4*x - 8` with the `*` shown, because it prints valid Python.
- `sp.simplify(...)`, the fourth `print` line (line 7 of the snippet), simplifies `3x + 2x − 4 + 7` to `5x + 3`.
- The fifth `print` line (line 8 of the snippet) expands the difference `x + x^2 − 2x^2`. If the two expressions were identical the difference would be `0`. It is `-x**2 + x`, which is not the zero expression, so they are not identical.
- The sixth `print` line (line 9 of the snippet) expands the difference `3(2x + 3) − (6x + 9)` and prints `0`. A difference that simplifies to zero, by the laws of arithmetic applied to symbols, is a general derivation. This is the kind of evidence that substitutions cannot give.

**Picture.**

![Two panels. Left: a rectangle of height three and width two x plus three, split into a dotted part of area six x and a cross-hatched part of area nine. Right: a strip one by x with area x beside a square x by x with area x squared.](../../figures/007_area_distribution.png)

Look at the left panel first. The area of a rectangle is height times width: a rectangle 3 units high and 5 units wide holds `3 × 5 = 15` unit squares (lesson 002 counted four rows of six items the same way). The whole rectangle has height 3 and width `2x + 3`, so its area is `3(2x + 3)`. It is also made of two parts with areas `6x` (dotted, blue) and `9` (cross-hatched, orange). The same area counted two ways gives `3(2x + 3) = 6x + 9`. Reading the picture from the parts to the whole is factoring; reading it from the whole to the parts is expanding. The right panel shows why `x` and `x^2` are not like terms: one is a strip of height 1, the other is a square whose height is also x. You cannot say how many strips make the square until you know x. The picture is drawn with a positive length for x; the algebra holds for negative x too, where an area picture no longer applies.

**Common mistake.** Dropping the sign of the second term when a minus stands in front of a group: writing `−(x + 3) = −x + 3`.

<!-- run:007-05 -->
```python
for x in [0, 1, 5]:
    original = -(x + 3)
    wrong = -x + 3
    right = -x - 3
    print("x =", x, "| -(x + 3) =", original, "| -x + 3 =", wrong, "| -x - 3 =", right)
```

<!-- out:007-05 -->
```text
x = 0 | -(x + 3) = -3 | -x + 3 = 3 | -x - 3 = -3
x = 1 | -(x + 3) = -4 | -x + 3 = 2 | -x - 3 = -4
x = 5 | -(x + 3) = -8 | -x + 3 = -2 | -x - 3 = -8
```

The wrong version differs from the original at every input tried, by exactly 6 each time: the 3 should have been subtracted and was added, an error of `3 + 3`. How to notice: substitute `x = 0`. The original gives `−(0 + 3) = −3` and the wrong version gives `+3`. The repair: write the step `(−1)(x + 3)` and distribute the −1 to both terms. The same mistake appears in `5x − 2(x + 3)`: the −2 multiplies both x and 3, giving `5x − 2x − 6`, not `5x − 2x + 6`.

**Why a researcher cares.** Reading a paper means checking identities: an author writes one expression, and two lines later a rearranged one, and you must decide whether they are equal for all inputs or only look alike. The habit from this section is a fast first test: substitute several inputs, including values other than 0 and 1, into both. The sign error above is caught even at 0 or 1: the wrong expression is always 6 greater than the original. Other wrong expressions can agree at special inputs. The earlier false identity `x + x^2 = 2x^2` passes at both 0 and 1. In code, vary the test inputs for the same reason. The test file for this repository's NumPy Transformer, [code/test_numpy_backprop.py](../../../code/test_numpy_backprop.py), compares hand-derived formulas for slopes against a second, independent calculation on random inputs.

**Before the next section.** A **linear equation in one variable** uses constant multiples of that variable and constants, joined by addition or subtraction. Parentheses can group these terms. For example, `3x + 2 = 11` is linear; `x^2 = x` is not, because the squared term remains. Expanding parentheses and collecting terms puts the equations here into the form `ax + b = c`, where a, b and c are fixed numbers. For example, `2(x + 3) = 5x − 9` expands to `2x + 6 = 5x − 9`. Subtracting `5x` from both sides gives `−3x + 6 = −9`, so a is −3, b is 6 and c is −9. The next two sections also handle cases where the x terms cancel, leaving a equal to zero.

## Solving a linear equation

A **solution** is an allowed input that makes an equation true. To solve `3x + 2 = 11`, perform the same operation on both sides:

```text
3x + 2 = 11
3x = 9              subtract 2 from both sides
x = 3               divide both sides by nonzero 3
```

Check in the original equation: `3 × 3 + 2 = 11`. The goal is not moving symbols according to a mnemonic; it is preserving equality while isolating the unknown.

Adding or subtracting the same value is reversible. Multiplying or dividing by the same nonzero value is reversible. Reversible operations preserve the exact solution set. Multiplying by zero erases information; it turns both sides into zero regardless of their original equality.

### Step by step: solving one linear equation and why each move is allowed

**Say it aloud.**

- `3x + 2 = 11`: "three x plus two equals eleven". By meaning: "which number x, multiplied by three and then increased by two, gives eleven?" An equation with an unknown is a question.
- `3x = 9`: "three x equals nine". By meaning: "three copies of the number make nine".
- `x = 3`: "x equals three". As the last line of a solution it means: "the only number that answers the question is three".
- Say the operation, not a movement: "subtract two from both sides", "divide both sides by three". Do not say "move the two over and change its sign". That phrase describes what the page looks like afterwards; it hides the operation, and it gives no guidance when the operation is a division or a multiplication.

**How to think about it.**

1. *What kind of object is `3x + 2 = 11`?* A statement with a blank in it. For each x it is either true or false. At `x = 0` it says `2 = 11`: false. At `x = 3` it says `11 = 11`: true.
2. *What is being asked?* The **solution set**: the collection of all allowed x that make the statement true. "Solve" means "find the whole solution set", not "find one number that works".
3. *What does a step do?* It replaces the equation by a new equation. The step is safe when the new equation has exactly the same solution set as the old one. Two equations with the same solution set are called **equivalent**.
4. *Which steps are safe?* A step that can be undone. If you add 2 to both sides, you can get back by subtracting 2 from both sides. So any x that makes the old equation true makes the new one true, and (using the undo step) any x that makes the new one true makes the old one true. Nothing is gained and nothing is lost. The same holds for multiplying or dividing both sides by a number that is not zero.
5. *What would break it?* Multiplying both sides by zero. It cannot be undone, because undoing it would mean dividing by zero. Dividing by zero is not an operation at all.
6. *In what order do I undo things?* Look at what was done to x, in order: first multiplied by 3, then 2 was added. Undo in the reverse order: first remove the 2, then remove the 3. This is the same as taking off shoes before socks: the last thing put on is the first thing taken off.
7. *What is it NOT saying?* The line `x = 3` does not assign a new value to x. It reveals a condition already required by `3x + 2 = 11`: both equations are true for exactly the same input. The derivation changes the way we write that condition, not which x makes it true.

**By hand, every step.** Solve `3x + 2 = 11`.

1. Start: `3x + 2 = 11`.
2. Subtract 2 from both sides: `3x + 2 − 2 = 11 − 2`. (Rule: subtracting the same number from both sides keeps the solution set, because adding 2 back undoes it.)
3. Simplify the left side: `2 − 2 = 0`, and `3x + 0 = 3x`. (Rule: adding zero leaves a number unchanged; zero is the **additive identity**, as defined in [lesson 002](002_numbers_and_place_value.md). Here "identity" names a number with this property, rather than an equation true for every allowed input.)
4. Simplify the right side: `11 − 2 = 9`. The equation is now `3x = 9`.
5. Divide both sides by 3: `3x / 3 = 9 / 3`. (Rule: dividing both sides by the same nonzero number keeps the solution set, because multiplying by 3 undoes it. Here 3 is not zero.)
6. Simplify the left side: `3x / 3 = (3/3)x = 1x = x`. (Rule: multiplying by one leaves a number unchanged; one is the **multiplicative identity**, also defined in lesson 002.)
7. Simplify the right side: `9 / 3 = 3`. The equation is now `x = 3`.
8. The solution set is the single number 3.

Check in the ORIGINAL equation (not in a later line, which may already carry a slip): left side `3 × 3 + 2 = 9 + 2 = 11`; right side 11. Equal.

Check by a different route: undo the operations on the number 11 directly. The left side says "multiply by 3, then add 2". Reverse it on 11: subtract 2 to get 9, divide by 3 to get 3. The same answer, found without writing an equation.

Now the same steps with general symbols, to see where the condition "nonzero" is used. Solve `ax + b = c` for x, where a, b and c are given numbers and a is not zero.

1. Start: `ax + b = c`.
2. Subtract b from both sides: `ax = c − b`. (Always allowed.)
3. Divide both sides by a: `x = (c − b)/a`. (Allowed only because `a ≠ 0`. This is the one place where the hypothesis is used.)

With `a = 3`, `b = 2`, `c = 11`: `x = (11 − 2)/3 = 9/3 = 3`. The same answer as before, so the general formula agrees with the worked case.

Why multiplying by zero is not a safe step: take the false statement `2 = 11` (the equation at `x = 0`).

1. Multiply both sides by 0: `2 × 0 = 11 × 0`.
2. Simplify: `0 = 0`. True.

A false statement became a true one. So after multiplying `3x + 2 = 11` by zero, every x "solves" the new equation `0 = 0`. The solution set grew from one number to all numbers. The information about which x works has been erased.

**In Python, line by line.** Plain Python with exact fractions. The program carries out each step on both sides for a chosen x and shows whether the two sides are equal after each step. It does this for the solution (3) and for a non-solution (5).

<!-- run:007-06 -->
```python
from fractions import Fraction

for x in [Fraction(3), Fraction(5)]:
    left, right = 3 * x + 2, Fraction(11)
    print("x =", x)
    print("  start:        ", left, "and", right, "equal?", left == right)
    left, right = left - 2, right - 2
    print("  subtract 2:   ", left, "and", right, "equal?", left == right)
    left, right = left / 3, right / 3
    print("  divide by 3:  ", left, "and", right, "equal?", left == right)
    left, right = left * 0, right * 0
    print("  multiply by 0:", left, "and", right, "equal?", left == right)

a, b, c = Fraction(3), Fraction(2), Fraction(11)
solution = (c - b) / a
print("formula (c - b)/a gives", solution)
print("check in the original:", a * solution + b == c)
```

<!-- out:007-06 -->
```text
x = 3
  start:         11 and 11 equal? True
  subtract 2:    9 and 9 equal? True
  divide by 3:   3 and 3 equal? True
  multiply by 0: 0 and 0 equal? True
x = 5
  start:         17 and 11 equal? False
  subtract 2:    15 and 9 equal? False
  divide by 3:   5 and 3 equal? False
  multiply by 0: 0 and 0 equal? True
formula (c - b)/a gives 3
check in the original: True
```

Line by line:

- `left, right = 3 * x + 2, Fraction(11)` assigns two names at once: the first value goes to `left`, the second to `right`. Say: "assign three x plus two to left, and eleven to right".
- `left == right` is a comparison; it prints as `True` or `False`.
- `left, right = left - 2, right - 2` computes both new values from the old ones, then assigns them. This is "subtract two from both sides" in code: the same operation is applied to each side.
- `left / 3` with a `Fraction` stays exact. For `x = 5` the right side becomes `Fraction(9, 3)`, which Python reduces to 3, and the left side becomes 5.
- The last four lines use the general formula `(c − b)/a` and then test the result in the original equation.

Read the output for `x = 3`: the two sides are equal at the start and stay equal after each reversible step. Read it for `x = 5`: the two sides are unequal at the start (17 and 11) and stay unequal after each reversible step (15 and 9, then 5 and 3). That is what "preserves the solution set" means: true stays true and false stays false. The last step is different. After multiplying by zero, both runs print `equal? True`. The non-solution 5 now looks like a solution.

**Picture.**

![The same table as before: inputs from minus two to six in the top row, three x plus two in the middle row, eleven in the bottom row. Only the column for x equals three, shaded and hatched, has equal middle and bottom entries.](../../figures/007_substitution_table.png)

**When to use this preview.** For now, solve `3x + 2 = 11` on paper and use only the first three page steps to check it. Save the other steps, the inequality button and the second prediction for after [Inequalities](#inequalities), including the hand calculation requested below. For the page's later wording, **slope** is the change in height for one unit increase in x. **Parallel** lines have the same slope and different heights, so they never cross; **coincident** lines lie on top of each other. For example, `2x + 3` and `2x + 4` both rise by 2 when x increases by 1, but their heights differ by 1. [Lesson 008](008_functions_coordinates_and_lines.md#coordinates-and-graphs) teaches how to build these graphs.

**Moving picture.** [Two sides and the sign flip](../../viz/pages/007_two_sides_and_the_sign_flip.html) The lines for 3x + 2 and 11 keep their crossing at x = 3 when both sides subtract 2 and divide by 3. Other lines show no solution or every real input; turning over the lines for 2x + 1 < 7 reverses the sign while keeping the interval x < 3. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an input slider and a button to divide both sides of −3x ≥ 12 by −3, 2 questions to answer before you look, and a Python program that prints the same numbers. By hand first, solve 3x + 2 = 11 and −3x ≥ 12, and state which inequality endpoint is included.

**What the button shows.** The horizontal axis gives the input x; the vertical height y gives each expression's value. Equal heights mean the equation is true. After studying the Inequalities section and doing the button's problem by hand, compare your calculation with the page's words: divide both sides of `−3x ≥ 12` by −3 and reverse the comparison, giving `x ≤ 12/(−3) = −4`. The “Try −3x ≥ 12: divide by −3” button changes the graph and readouts; the panel then shows the title “Try it: −3x ≥ 12”, an explanation of this example and its spoken line. When the animation finishes, teal shows `y = x` and orange shows `y = −4`. The filled circle at −4 marks an included endpoint: −4 belongs to the solution set because `−3 × (−4) = 12` satisfies `≥ 12`. Compare your spoken explanation with the page's: “Divide both sides by negative three and reverse the comparison: x is less than or equal to negative four.” The page also explains that the animation passes through a zero multiplier; that intermediate picture is not an equivalent algebra step. Back returns to the numbered step you were on.

Return to the static substitution table above the moving-picture link. Look at its middle and bottom rows. The equation `3x + 2 = 11` is true in a column where those two cells hold the same number. Scan the columns: −4 and 11, −1 and 11, 2 and 11, 5 and 11, 8 and 11, then 11 and 11 at `x = 3` (shaded and hatched), then 14, 17, 20, which are already past 11. The middle row rises by 3 in every column and never comes back, so no other column can match. Solving by algebra finds the shaded column directly, without building the table, and it also covers the inputs between and beyond the columns shown, which a table cannot do.

**Common mistake.** Doing an operation to one term instead of to the whole side. From `3x + 2 = 11` a learner divides by 3 first and writes `x + 2 = 11/3`.

<!-- run:007-07 -->
```python
from fractions import Fraction

wrong = Fraction(11, 3) - 2
print("wrong candidate:", wrong)
print("left side at the wrong candidate:", 3 * wrong + 2)

right = (Fraction(11) - 2) / 3
print("right candidate:", right)
print("left side at the right candidate:", 3 * right + 2)
```

<!-- out:007-07 -->
```text
wrong candidate: 5/3
left side at the wrong candidate: 7
right candidate: 3
left side at the right candidate: 11
```

The wrong route gives `x = 5/3`, and the original left side at `5/3` is 7, not 11. How to notice: the check in the original equation fails. Why it is wrong: dividing a side by 3 divides every term of that side. `(3x + 2)/3 = x + 2/3`, not `x + 2`. The repair: either subtract 2 first, as the lesson does, or divide every term: `x + 2/3 = 11/3`, then `x = 11/3 − 2/3 = 9/3 = 3`. Both valid routes reach 3.

**Why a researcher cares.** Solving a linear equation for a setting is daily work. Example from this repository: the warmup schedule in [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 300 and 301, sets the learning rate (the size of each training step) to `peak * (step + 1) / warmup` while `step < warmup`. [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.4, runs it with `warmup = 200`. To ask "at which step has the rate reached half of its peak?" you solve `peak × (step + 1)/200 = peak/2` for `step`: divide both sides by `peak` (allowed because the peak rate is not zero), multiply both sides by 200, subtract 1, and get `step = 99`. The "More practice" section at the end works this through. A person who can only read the code, and cannot solve it for the unknown, has to find such numbers by trial runs.

## Variables on both sides

Solve `2(x + 3) = 5x - 9`:

```text
2x + 6 = 5x - 9
6 = 3x - 9          subtract 2x
15 = 3x             add 9
x = 5               divide by 3
```

Substitution gives left side `2 × 8 = 16` and right side `25 - 9 = 16`. Expanding first can make the relationship easier to inspect, but it is not the only valid route.

A general linear equation can be written `ax + b = c`.

- If `a ≠ 0`, it has unique real solution `x = (c - b)/a`.
- If `a = 0` and `b = c`, every allowed x is a solution.
- If `a = 0` and `b ≠ c`, there is no solution.

For example, `2x + 3 = 2x + 3` is true for every real x. `2x + 3 = 2x + 4` reduces to `3 = 4`, so it has no solution. Do not divide by the zero coefficient after canceling the x terms.

### Step by step: variables on both sides, and the three possible outcomes

**Say it aloud.**

- `2(x + 3) = 5x − 9`: "two times the quantity x plus three equals five x minus nine". By meaning: "for which x do these two recipes give the same number?"
- `a ≠ 0`: "a is not equal to zero", or "a is nonzero".
- `x = (c − b)/a`: "x equals the quantity c minus b, divided by a". Say "the quantity" so that the listener knows the subtraction happens before the division. "c minus b over a" would be heard as `c − b/a`.
- "Every allowed x is a solution": also said as "the equation is an identity" or "it holds for all x".
- "There is no solution": also said as "the equation is inconsistent" or "the solution set is empty". Do not say "x equals nothing" or "x is zero". Zero is a number, and "x = 0" would be a solution. "No solution" means that no number works.

**How to think about it.**

1. *What is new compared with the last section?* The unknown appears on both sides. The plan: use reversible steps to collect every x-term on one side and every constant on the other. Then the equation has the form `ax = d` (a number times x equals a number), and one division finishes it, provided that a is not zero.
2. *Why may I subtract `2x` from both sides when I do not know x?* Because whatever number x is, `2x` is some definite number, and subtracting the same number from both sides is reversible (add `2x` back). The step does not need the value.
3. *What are all the possible outcomes?* After collecting, look at the coefficient a of x.
   - `a ≠ 0`: exactly one solution. One division gives it.
   - `a = 0` and the two constants are equal: the x has disappeared, and what is left is a true statement such as `3 = 3`. It is true whatever x is, so every allowed x is a solution.
   - `a = 0` and the constants differ: what is left is a false statement such as `3 = 4`. It is false whatever x is, so no x is a solution.
4. *What would break it?* Dividing by the coefficient without looking at it. If it is zero, the division is not allowed, and the answer is one of the other two cases.
5. *What is the smallest example of each case?* `x = 1` (one solution), `x = x` (all), `x = x + 1` (none).
6. *What is it NOT saying?* When x cancels, it does not mean that you made an error or that "x = 0". It means that the equation never depended on x.

**By hand, every step.** Solve `2(x + 3) = 5x − 9`.

1. Start: `2(x + 3) = 5x − 9`.
2. Expand the left side: `2 × x + 2 × 3 = 2x + 6`. The equation is `2x + 6 = 5x − 9`. (Distributive law. This rewrites one side without changing its value, so the solution set is unchanged.)
3. Subtract `2x` from both sides: left `2x + 6 − 2x = 6`; right `5x − 9 − 2x = 3x − 9`. The equation is `6 = 3x − 9`. (Reversible: add `2x` to undo.)
4. Add 9 to both sides: left `6 + 9 = 15`; right `3x − 9 + 9 = 3x`. The equation is `15 = 3x`. (Reversible: subtract 9 to undo.)
5. Divide both sides by 3: left `15/3 = 5`; right `3x/3 = x`. The equation is `5 = x`. (Reversible because 3 is not zero.)
6. `5 = x` says the same as `x = 5`. (Equality can be read in either direction.)

Check in the original. Left: `2 × (5 + 3) = 2 × 8 = 16`. Right: `5 × 5 − 9 = 25 − 9 = 16`. Equal.

Check by a different route: collect the x-terms on the left instead. From `2x + 6 = 5x − 9`, subtract `5x`: `−3x + 6 = −9`. Subtract 6: `−3x = −15`. Divide by −3: `x = (−15)/(−3) = 5`. (A negative divided by a negative is positive.) The same answer. The lesson subtracted the smaller x-term (`2x`) so that the coefficient stayed positive; that is a convenience, not a rule.

Why did the lesson subtract `2x` and not `5x`? Either is valid. Subtracting the smaller one avoids negative coefficients, which are where sign slips happen.

Now the two special cases.

`2x + 3 = 2x + 3`:

1. Subtract `2x` from both sides: `3 = 3`.
2. This statement has no x in it and it is true. So the original is true for every real x.

Check with two different inputs. At `x = 0`: `3 = 3`. At `x = −7`: `−14 + 3 = −11` on both sides.

`2x + 3 = 2x + 4`:

1. Subtract `2x` from both sides: `3 = 4`.
2. This statement has no x in it and it is false. So the original is false for every real x. There is no solution.

Check with two different inputs. At `x = 0`: `3` and `4`. At `x = 10`: `23` and `24`. The right side is always 1 more than the left.

In the form `ax + b = c`, the second example is `0x + 3 = 4` after the subtraction (the x-terms cancelled, so `a = 0`, `b = 3`, `c = 4`). The formula `x = (c − b)/a` would be `(4 − 3)/0 = 1/0`. That is the "do not divide by the zero coefficient" warning: the formula was derived under the hypothesis `a ≠ 0` and says nothing when `a = 0`.

**In Python, line by line.** Plain Python. This program introduces a **function definition**: a named block of code that takes inputs and gives back a result.

<!-- run:007-08 -->
```python
from fractions import Fraction


def solve_linear(a, b, c):
    """Describe real solutions of a*x + b = c; a, b, c must be int or Fraction."""
    if a != 0:
        return "one solution: x = " + str(Fraction(c - b, a))
    if b == c:
        return "every real x is a solution"
    return "no solution"


print(solve_linear(3, 2, 11))
print(solve_linear(-3, 6, -9))
print(solve_linear(0, 3, 3))
print(solve_linear(0, 3, 4))

for x in [-7, 0, 5, 10]:
    print("x =", x, "|", 2 * (x + 3) == 5 * x - 9, "|", 2 * x + 3 == 2 * x + 3, "|", 2 * x + 3 == 2 * x + 4)
```

<!-- out:007-08 -->
```text
one solution: x = 3
one solution: x = 5
every real x is a solution
no solution
x = -7 | False | True | False
x = 0 | False | True | False
x = 5 | True | True | False
x = 10 | False | True | False
```

Line by line:

- `def solve_linear(a, b, c):` starts the definition of a function named `solve_linear` with three inputs, called **parameters**: `a`, `b` and `c`. Say: "define solve linear of a, b, c". Nothing runs yet; Python only stores the indented block under this name.
- The line in triple quotation marks is a **docstring**: a description of the function for the human reader.
- `if a != 0:` tests the first case. `!=` is Python for "is not equal to".
- `return ...` ends the function and hands the value back to the place that called it. `str(...)` turns a number into text, and `+` between two pieces of text joins them.
- `Fraction(c - b, a)` is the exact value of `(c − b)/a` for integer or `Fraction` inputs a, b and c. This two-argument form requires rational arguments. A float such as `0.5` is outside this function's input contract: `solve_linear(0.5, 1, 2)` raises `TypeError`. Use `Fraction(1, 2)` for an exact half; `solve_linear(Fraction(1, 2), 1, 2)` gives x equal to 2. It is only reached when `a` is not zero, because of the `if` above it. The order of the tests in the code is the order of the cases in the mathematics.
- `if b == c:` is reached only when `a` is zero. It separates "true for all" from "true for none".
- `print(solve_linear(3, 2, 11))` **calls** the function: it runs the stored block with `a = 3`, `b = 2`, `c = 11` and prints what comes back.
- The second call, `solve_linear(-3, 6, -9)`, is the equation `−3x + 6 = −9` from the second route of the hand work.
- The final loop tests the three equations of the section at four inputs each and prints three truth values per input.

Read the last four lines of the output as a table with three columns of `True`/`False`. Column one (`2(x + 3) = 5x − 9`) is `True` only at `x = 5`. Column two (`2x + 3 = 2x + 3`) is `True` in every row. Column three (`2x + 3 = 2x + 4`) is `False` in every row. Four inputs are not a proof for all real x; the hand derivation (`3 = 3`, `3 = 4`) is the proof, and the table is a check that agrees with it.

**Common mistake.** Reaching `0x = 1` and dividing anyway, or reaching `3 = 3` and reporting "x = 3" because a 3 is visible.

<!-- run:007-09 -->
```python
from fractions import Fraction

a, b, c = 0, 3, 4
try:
    print(Fraction(c - b, a))
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)

print("is x = 3 a solution of 2x + 3 = 2x + 4?", 2 * 3 + 3 == 2 * 3 + 4)
print("is x = 3 the only solution of 2x + 3 = 2x + 3?", [x for x in range(-2, 5) if 2 * x + 3 == 2 * x + 3])
```

<!-- out:007-09 -->
```text
ZeroDivisionError - Fraction(1, 0)
is x = 3 a solution of 2x + 3 = 2x + 4? False
is x = 3 the only solution of 2x + 3 = 2x + 3? [-2, -1, 0, 1, 2, 3, 4]
```

Python refuses the division: `ZeroDivisionError - Fraction(1, 0)`. How to notice the first mistake: you are about to divide by a coefficient that is zero. How to notice the second: the line `3 = 3` has no x in it, so it cannot be telling you a value of x. The last line of the output lists the integers from −2 to 4 that satisfy `2x + 3 = 2x + 3`: all seven of them, not only 3. (The expression `[x for x in range(-2, 5) if ...]`, called a **list comprehension**, builds a list of every x in the range that passes the test. It is a short form of the loop with `append` used earlier.) The repair: when x cancels, stop and ask "is the remaining statement true or false?", then report "all x" or "no x".

**Why a researcher cares.** The three cases come back whenever unknowns are found from data. Fitting a model means solving for unknown numbers, and the first question is the one from this section: do the data determine the unknown uniquely, not at all, or in many ways? With one unknown the test is "is the coefficient a zero?". With many unknowns the single number a becomes a table of numbers (a matrix, taught in the linear-algebra lessons from lesson 021 on), and the same three outcomes appear: one solution, none, or infinitely many. Software reports the case `a = 0` with messages such as "singular matrix". Reporting one arbitrary answer in the "infinitely many" case is a research error, because another person with the same data can get a different number and both are equally supported.

## Fractions and domain restrictions

Solve `x/3 + 1 = 5` by subtracting one and multiplying by three: `x/3 = 4`, so `x = 12`. The denominator is a nonzero constant, so this transformation is safe for every real x.

In `(x^2 - 1)/(x - 1) = 2`, the original domain excludes `x = 1`. To factor the numerator, distribute twice: `(x - 1)(x + 1) = x(x + 1) - 1(x + 1) = x^2 + x - x - 1 = x^2 - 1`. Therefore the fraction simplifies to `x + 1` for `x ≠ 1`. Solving `x + 1 = 2` gives candidate `x = 1`, which is outside the original domain. Therefore the original equation has no solution.

Simplification can produce an expression that is defined at inputs where the original was undefined. Keep the original restriction written down; never let a shorter expression silently change the question.

### Step by step: fractions, and an equation whose only candidate is not allowed

**Say it aloud.**

- `x/3 + 1 = 5`: "x over three, plus one, equals five". By meaning: "a third of the number, increased by one, is five".
- `(x^2 − 1)/(x − 1) = 2`: "the quantity x squared minus one, divided by the quantity x minus one, equals two". The words "the quantity" mark the numerator and the denominator as groups.
- `x ≠ 1`: "x is not equal to one". State it as part of the problem: "for x not equal to one, the fraction equals x plus one".
- `(x − 1)(x + 1)`: "the quantity x minus one, times the quantity x plus one", or "the product of the quantity x minus one and the quantity x plus one".
- Do not say "the x minus ones cancel, so it is x plus one" and stop there. Say: "for x not equal to one, the common factor cancels and leaves x plus one". The condition is part of the sentence.

**How to think about it.**

1. *Where is x allowed to be, before I touch anything?* Read the original expression and find every operation with a restriction. Here there is one division. Its denominator is `x − 1`, which is zero exactly when `x = 1`. So the domain is every real number except 1. Write "x ≠ 1" beside the equation and carry it to the end.
2. *What is a candidate?* A value produced by the algebra that has not yet been checked against the original equation and its domain. A candidate becomes a solution only after that check.
3. *Why can the fraction be simplified?* A fraction keeps its value when the numerator and the denominator are divided by the same nonzero number (lesson 004: `6/8 = 3/4`). The numerator is `(x − 1)(x + 1)`. Dividing the numerator and the denominator by `x − 1` is allowed exactly when `x − 1` is not zero.
4. *What is the difference between the two expressions?* `(x^2 − 1)/(x − 1)` and `x + 1` give the same value at every x except 1. At `x = 1` the first is undefined and the second is 2. They are different expressions with different domains.
5. *What would break it?* Forgetting step 1. The simplified equation `x + 1 = 2` has the solution `x = 1`, and nothing in the simplified equation warns you that 1 was excluded.
6. *What is it NOT saying?* It does not say that simplifying is wrong. Simplifying is correct on the domain. The rule is: simplify, solve, then test each candidate against the original domain.

**By hand, every step.** Solve `x/3 + 1 = 5`.

1. Domain: the only division is by the constant 3, which is never zero. Every real x is allowed.
2. Subtract 1 from both sides: `x/3 = 4`.
3. Multiply both sides by 3: `(x/3) × 3 = 4 × 3`. (Reversible because 3 is not zero: divide by 3 to undo.)
4. Simplify: `x = 12`.

Check in the original: `12/3 + 1 = 4 + 1 = 5`. Equal.

Expand `(x − 1)(x + 1)`, slowly. The lesson says "distribute twice".

1. Treat the second group `(x + 1)` as one number for a moment and distribute it over the first group: `(x − 1)(x + 1) = x(x + 1) − 1(x + 1)`. (Distributive law, with `x + 1` as the common factor.)
2. Distribute the x in the first part: `x(x + 1) = x × x + x × 1 = x^2 + x`.
3. Distribute the −1 in the second part: `−1(x + 1) = −x − 1`. (Both signs change, as in the earlier section.)
4. Put the parts together: `x^2 + x − x − 1`.
5. Combine the like terms `x` and `−x`: `x − x = 0`. Result: `x^2 − 1`.

Check at `x = 4`: `(4 − 1)(4 + 1) = 3 × 5 = 15`, and `4^2 − 1 = 16 − 1 = 15`. Equal.

Solve `(x^2 − 1)/(x − 1) = 2`.

1. Domain: the denominator `x − 1` must not be zero, so `x ≠ 1`. Write it down.
2. Factor the numerator using the expansion above: `x^2 − 1 = (x − 1)(x + 1)`. The equation is `(x − 1)(x + 1)/(x − 1) = 2`, with `x ≠ 1`.
3. Divide the numerator and the denominator by `x − 1`: the left side is `x + 1`. (Allowed because `x ≠ 1` makes `x − 1` nonzero. This is where the domain restriction is used.) The equation is `x + 1 = 2`, with `x ≠ 1`.
4. Subtract 1 from both sides: `x = 1`. This is a candidate.
5. Test the candidate against the domain: the domain excludes 1. The candidate is rejected.
6. No candidate remains. The original equation has no solution.

Check by a different route: is there any allowed x at which the fraction is 2? For `x ≠ 1` the fraction equals `x + 1`. `x + 1 = 2` only when `x = 1`. So for every allowed x, the fraction is not 2. Values close to 1 give values close to 2 (at `x = 0.9` the fraction is 1.9; at `x = 1.1` it is 2.1), but 2 itself is never reached.

**In Python, line by line.** Plain Python with exact fractions first, then SymPy.

<!-- run:007-10 -->
```python
from fractions import Fraction

for x in [Fraction(9, 10), Fraction(99, 100), Fraction(1), Fraction(101, 100), Fraction(11, 10), Fraction(4)]:
    try:
        original = (x ** 2 - 1) / (x - 1)
    except ZeroDivisionError:
        original = "undefined"
    print("x =", x, "| (x^2 - 1)/(x - 1) =", original, "| x + 1 =", x + 1)
```

<!-- out:007-10 -->
```text
x = 9/10 | (x^2 - 1)/(x - 1) = 19/10 | x + 1 = 19/10
x = 99/100 | (x^2 - 1)/(x - 1) = 199/100 | x + 1 = 199/100
x = 1 | (x^2 - 1)/(x - 1) = undefined | x + 1 = 2
x = 101/100 | (x^2 - 1)/(x - 1) = 201/100 | x + 1 = 201/100
x = 11/10 | (x^2 - 1)/(x - 1) = 21/10 | x + 1 = 21/10
x = 4 | (x^2 - 1)/(x - 1) = 5 | x + 1 = 5
```

Line by line:

- The list holds six exact inputs: two below 1, the value 1 itself, two above 1, and 4.
- `original = (x ** 2 - 1) / (x - 1)` evaluates the original fraction. The parentheses around the numerator and the denominator are required; without them Python would compute `x ** 2 - 1 / x - 1`, a different expression.
- At `x = 1` the denominator is zero. The division raises `ZeroDivisionError`; the `except` block then assigns the text `"undefined"` to `original`, so that the program can continue.
- The `print` line shows the original fraction beside the simplified expression `x + 1`.

Read the output: in five of the six rows the two columns are equal (`19/10` and `19/10`, and so on). In the row `x = 1` the original is undefined and the simplified expression is 2. This row is the whole point of the section.

<!-- run:007-11 -->
```python
import sympy as sp

x = sp.symbols("x")
fraction = (x ** 2 - 1) / (x - 1)
print(sp.cancel(fraction))
print(sp.solve(sp.Eq(sp.cancel(fraction), 2), x))
print(sp.solve(sp.Eq(fraction, 2), x))
print(fraction.subs(x, 1))
```

<!-- out:007-11 -->
```text
x + 1
[1]
[]
nan
```

Line by line:

- `fraction = (x ** 2 - 1) / (x - 1)` builds the expression with the symbol x. No number has been substituted.
- `sp.cancel(fraction)` cancels the common factor and prints `x + 1`. SymPy does not print "for x ≠ 1". The restriction is lost at this line unless you keep it yourself.
- `sp.Eq(left, right)` builds an equation object (SymPy cannot use `=` for that, because `=` is assignment, and `==` already means comparison). `sp.solve(equation, x)` returns a list of solutions.
- Solving the cancelled equation gives `[1]`: the false candidate.
- Solving the original equation gives `[]`, the empty list: no solution. SymPy checked the candidate against the original expression.
- `fraction.subs(x, 1)` substitutes 1 into the original. SymPy prints `nan`, "not a number", which is how it reports `0/0`.

**Picture.**

![Three rows of number-line pairs. Row one: x equals minus three on the left; after squaring, minus three and an extra candidate three marked with a cross. Row two: solutions zero and one on the left; after dividing by x, only one remains and zero is marked lost. Row three: a hole at one and no solutions on the left; after cancelling, a false candidate at one marked with a cross.](../../figures/007_solution_sets.png)

Look at the bottom row. The left number line shows the original equation `(x^2 − 1)/(x − 1) = 2`: it has no filled circle, because it has no solution, and a hollow circle at 1 marks the hole in the domain. The right number line shows the equation after cancelling, `x + 1 = 2`: it offers the value 1, drawn as a cross because it is a false candidate. A filled circle means "true solution of the original", a cross means "offered by the changed equation but not a solution of the original", and a hollow circle means "missing". The top two rows belong to the section "Operations that require extra checks" below.

**Common mistake.** Reporting the candidate without the domain test. Here is what the "answer" `x = 1` does in the original equation in ordinary Python numbers:

<!-- run:007-12 -->
```python
x = 1
try:
    print((x ** 2 - 1) / (x - 1) == 2)
except ZeroDivisionError as e:
    print("checking x = 1 in the original:", type(e).__name__, "-", e)

x = 1.000001
print("close to 1:", (x ** 2 - 1) / (x - 1))
```

<!-- out:007-12 -->
```text
checking x = 1 in the original: ZeroDivisionError - division by zero
close to 1: 2.0000010000889006
```

The check does not print `False`; it cannot be carried out at all. How to notice: always substitute the candidate into the ORIGINAL equation, where the forbidden division is still visible. The second part shows why the mistake is tempting: beside 1 the fraction is as close to 2 as you like. The digits after `2.000001` in that line are not exact: `1.000001` is a **float**, Python's built-in binary floating-point approximation to a real number, and float arithmetic carries small rounding errors ([lesson 005](005_ratios_percentages_and_units.md) introduced decimals; a later lesson treats floats fully). "Close to 2 nearby" and "equal to 2 at the point" are different claims. The repair: write the domain first and test each candidate against it last.

**Why a researcher cares.** A denominator that can become zero calls for a choice. If a common factor cancels, an algebraically simplified expression can agree with the original on its domain, as `x + 1` does above. Adding a positive ε instead modifies the formula. Layer normalization uses `(x − μ)/√(σ² + ε)` instead of `(x − μ)/σ`, with the symbols defined in the first section. For `σ > 0` and `ε > 0`, the new denominator is larger, so a nonzero numerator gives a different value. For example, with numerator 1, σ equal to 1 and ε equal to 3, the value changes from 1 to `1/√4 = 1/2`; ε is deliberately large here to make the change visible. Small ε need not have a small relative effect when σ is very small. Adam, an optimizer (the rule that changes model parameters at each training step), divides by `√v̂ + ε`. Here v̂ ("v hat", `v_hat` in the code) is a running average of squared gradients, corrected for starting that average at zero; a gradient measures how the loss changes with a parameter. See [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 449, and [Chapter 10](../../../tutorial/10_training_and_inference.md), section 10.4. Both epsilon terms keep their denominators positive. Neither is algebraic cancellation. When cancelling a factor, keep the original domain restriction; when adding ε, state the changed formula.

## Inequalities

An inequality describes an ordering rather than equality. For example, `2x + 1 < 7` asks which inputs make the left side smaller than seven. Subtract one and divide by positive two to obtain `x < 3`.

Adding the same value preserves order. Multiplying by a positive value preserves order. Multiplying by a negative value reverses order: since `2 < 5`, multiplying both by negative one gives `-2 > -5` on the number line.

For `-3x ≥ 12`, divide by negative three and reverse the comparison: `x ≤ -4`. Check a boundary and an interior value. At `x = -4`, the left side is twelve and equality holds. At `x = -5`, the left side is fifteen and the inequality holds. At `x = -3`, it is nine and fails.

The interval `a ≤ x ≤ b` includes both endpoints. `a < x < b` excludes them. The notation `[a, b]` is a closed interval and `(a, b)` is an open interval; the surrounding context distinguishes an interval from an ordered coordinate pair. Mixed brackets indicate one included endpoint. Later set lessons develop this notation fully.

### Step by step: inequalities, the sign flip, and interval notation

**Say it aloud.**

- `2x + 1 < 7`: "two x plus one is less than seven". By meaning: "for which x is the left side strictly below seven?"
- `x < 3`: "x is less than three". By meaning: "every number to the left of three on the number line; three itself is not included".
- `−3x ≥ 12`: "negative three x is greater than or equal to twelve".
- `x ≤ −4`: "x is less than or equal to negative four". By meaning: "negative four and everything to its left".
- `a ≤ x ≤ b`: "x is between a and b, inclusive", or "a is less than or equal to x, and x is less than or equal to b". It is two inequalities that must both hold.
- `[a, b]`: "the closed interval from a to b". `(a, b)`: "the open interval from a to b". `[a, b)`: "the interval from a to b, closed at a and open at b".
- `<` is read "is less than". Do not read it as "is smaller than" when negative numbers are involved if "smaller" could be heard as "smaller in size": `−5 < −2` is true, although 5 is the larger size. "Less than" means "further left on the number line".
- A help for reading the symbols: the small, pointed end of `<` points at the lesser number, and the wide, open end faces the greater one.

**How to think about it.**

1. *What kind of object is `2x + 1 < 7`?* A statement with a blank, like an equation. For each x it is true or false.
2. *What does its solution set look like?* Usually not a single number but a whole stretch of the number line: infinitely many numbers. So the answer is written as a simpler inequality (`x < 3`) or as an interval, not as a list.
3. *Which steps keep the solution set?* The same reversible steps as for equations, with one change. Adding or subtracting the same number: the comparison stays as it is. Multiplying or dividing by a positive number: stays as it is. Multiplying or dividing by a negative number: the comparison must be reversed.
4. *Why does adding keep the order?* Adding a number c slides every point of the number line the same distance in the same direction. Two points that slide together keep their left-to-right order.
5. *Why does multiplying by a positive number keep the order?* It stretches (or shrinks) the line away from zero by the same factor everywhere. Left stays left.
6. *Why does multiplying by a negative number reverse it?* Multiplying by −1 reflects every point through zero: 2 goes to −2 and 5 goes to −5. A mirror swaps left and right. The point that was further right (5) lands further left (−5). Multiplying by −3 is "reflect, then stretch by 3", so it reverses too.
7. *What about the endpoint?* A **strict** inequality (`<` or `>`) excludes the boundary value. A **non-strict** one (`≤` or `≥`) includes it. The steps never change which kind it is.
8. *What would break it?* Multiplying or dividing by an expression whose sign you do not know, such as x itself. Then you do not know whether to reverse. Split the original domain into positive, negative and zero cases for that expression. In the positive case, keep the comparison; in the negative case, reverse it. In the zero case, test the original inequality without multiplying or dividing by that expression. Multiplication by zero erases information, and division by zero is undefined. Neither is a reversible step, but a zero value can still solve the original inequality.
9. *How do I check an answer that has infinitely many members?* Test three inputs: the boundary, one value inside the claimed set and one outside it. This is the lesson's "check a boundary and an interior value" with the outside value added.

For example, solve `x(x − 1) ≤ 0` over the real numbers by splitting before dividing by x.

1. If `x > 0`, divide by the positive x: `x − 1 ≤ 0`. Add 1 to both sides: `x ≤ 1`. Keep the case condition too: `0 < x ≤ 1`.
2. If `x < 0`, divide by the negative x and reverse: `x − 1 ≥ 0`. Add 1: `x ≥ 1`. No x is both negative and at least 1, so this case has no solution.
3. If `x = 0`, test the original: `0 × (0 − 1) = 0`, and `0 ≤ 0` is true. Include zero.
4. Combine the cases: `0 ≤ x ≤ 1`. Omitting the zero case would lose a solution.

**By hand, every step.** Solve `2x + 1 < 7`.

1. Start: `2x + 1 < 7`.
2. Subtract 1 from both sides: `2x < 6`. (Subtracting the same number keeps the order.)
3. Divide both sides by 2: `x < 3`. (2 is positive, so the order is kept.)

Check three inputs in the original. Boundary `x = 3`: `2 × 3 + 1 = 7`, and `7 < 7` is false. Correct, because the inequality is strict and 3 is excluded. Inside, `x = 2`: `5 < 7`, true. Outside, `x = 4`: `9 < 7`, false. All three agree with `x < 3`.

Show the reversal with numbers before using it with x. Start from the true statement `2 < 5`.

1. Multiply both sides by −1: the left becomes `−2` and the right becomes `−5`.
2. Compare on the number line: −5 is to the left of −2. So `−5 < −2`, which is the same as `−2 > −5`.
3. If the symbol had been kept, the line would read `−2 < −5`. That is false.

A second way to see it, using only moves that are already known to be safe. Start from `2 < 5`.

1. Subtract 2 from both sides: `0 < 3`.
2. Subtract 5 from both sides: `−5 < −2`.

Only subtraction was used, which never changes the order, and the result is `−5 < −2`: the numbers have changed sign and have changed sides. In general, from `a < b`, subtracting a and then b from both sides gives `−b < −a`. This is a short proof that negating both sides reverses the order.

Solve `−3x ≥ 12`.

1. Start: `−3x ≥ 12`.
2. Divide both sides by −3 and reverse the comparison: `x ≤ 12/(−3)`. (Dividing by a negative number reverses the order.)
3. Compute: `12/(−3) = −4`. Result: `x ≤ −4`.

Check three inputs in the original. Boundary `x = −4`: `−3 × (−4) = 12`, and `12 ≥ 12` is true, so the boundary is included, as `≤` says. Inside, `x = −5`: `−3 × (−5) = 15`, and `15 ≥ 12` is true. Outside, `x = −3`: `−3 × (−3) = 9`, and `9 ≥ 12` is false.

Check by a different route that avoids dividing by a negative number. From `−3x ≥ 12`:

1. Add `3x` to both sides: `0 ≥ 12 + 3x`.
2. Subtract 12 from both sides: `−12 ≥ 3x`.
3. Divide both sides by 3, which is positive, so the order is kept: `−4 ≥ x`.
4. `−4 ≥ x` says the same as `x ≤ −4`. (Reading an inequality from the other end turns the symbol round with it.)

The same answer, with no reversal rule used. When you are unsure of a flip, use this route.

Intervals, with one example of each kind, for `a = 2` and `b = 5`:

1. `[2, 5]` is `2 ≤ x ≤ 5`. It contains 2, 3.7 and 5.
2. `(2, 5)` is `2 < x < 5`. It contains 3.7 but not 2 and not 5.
3. `[2, 5)` is `2 ≤ x < 5`. It contains 2 and 4.999, but not 5.
4. `(2, 5]` is `2 < x ≤ 5`. It contains 5, but not 2.

A square bracket means "this endpoint is included"; a round parenthesis means "excluded". The solution sets above have no endpoint on one side. `x < 3` is written `(−∞, 3)` and `x ≤ −4` is written `(−∞, −4]`. The symbol `∞` is read "infinity"; `−∞` here means only "no lower bound". It is not a number, so it always takes a round parenthesis. Lesson 009 develops this notation.

**In Python, line by line.** First plain Python.

<!-- run:007-13 -->
```python
print(2 < 5, -2 < -5, -2 > -5)

for x in [2, 3, 4]:
    print("x =", x, "| 2x + 1 =", 2 * x + 1, "| 2x + 1 < 7 is", 2 * x + 1 < 7, "| x < 3 is", x < 3)

for x in [-5, -4, -3]:
    print("x =", x, "| -3x =", -3 * x, "| -3x >= 12 is", -3 * x >= 12, "| x <= -4 is", x <= -4)

x = 3.7
print(2 <= x <= 5, 2 < x < 5, 2 <= 5 < 5, 2 <= 2 < 5)
```

<!-- out:007-13 -->
```text
True False True
x = 2 | 2x + 1 = 5 | 2x + 1 < 7 is True | x < 3 is True
x = 3 | 2x + 1 = 7 | 2x + 1 < 7 is False | x < 3 is False
x = 4 | 2x + 1 = 9 | 2x + 1 < 7 is False | x < 3 is False
x = -5 | -3x = 15 | -3x >= 12 is True | x <= -4 is True
x = -4 | -3x = 12 | -3x >= 12 is True | x <= -4 is True
x = -3 | -3x = 9 | -3x >= 12 is False | x <= -4 is False
True True False True
```

Line by line:

- `print(2 < 5, -2 < -5, -2 > -5)` prints three truth values. A comparison in Python is an expression whose value is `True` or `False`.
- The first loop tests the boundary 3 and one value on each side. For each x it prints the original inequality's truth value and the solved form's truth value.
- The second loop does the same for `−3x ≥ 12`. Python writes `≥` as `>=` and `≤` as `<=`: the `=` always comes second.
- `2 <= x <= 5` is a **chained comparison**: Python reads it as "`2 <= x` and `x <= 5`", which is the mathematical meaning of `2 ≤ x ≤ 5`.
- The last `print` tests membership of intervals: 3.7 in `[2, 5]`, 3.7 in `(2, 5)`, 5 in `[2, 5)` and 2 in `[2, 5)`.

Read the output. Line one: `True False True`, so keeping the symbol after negating gives a false statement and reversing it gives a true one. In both loops the last two truth values of each row are equal: the original inequality and the solved form agree at the boundary, inside and outside. In the last line the third value is `False` (5 is not in `[2, 5)`) and the fourth is `True` (2 is).

Now the same test on many inputs at once with **NumPy**, a package for arrays of numbers. It is not part of the standard library; it is installed in this project. An **array** holds many numbers, and an operation on the array is applied to every number in it.

<!-- run:007-14 -->
```python
import numpy as np

xs = np.arange(-7, 1)
print(xs)
print(-3 * xs)
holds = -3 * xs >= 12
print(holds)
print(xs[holds])
print(np.array_equal(holds, xs <= -4))
```

<!-- out:007-14 -->
```text
[-7 -6 -5 -4 -3 -2 -1  0]
[21 18 15 12  9  6  3  0]
[ True  True  True  True False False False False]
[-7 -6 -5 -4]
True
```

Line by line:

- `import numpy as np` loads NumPy under the short name `np`.
- `xs = np.arange(-7, 1)` makes an array of the integers from −7 up to, but not including, 1. Say: "xs is the array of integers from minus seven to zero".
- `-3 * xs` multiplies every entry by −3 and gives a new array. No loop is written; NumPy does the loop inside.
- `holds = -3 * xs >= 12` compares every entry with 12 and gives an array of `True`/`False` values, one per input. Such an array is called a **mask**.
- `xs[holds]` keeps the entries of `xs` at the positions where the mask is `True`.
- `np.array_equal(holds, xs <= -4)` asks whether the mask of the original inequality and the mask of the solved form are the same at every one of the eight inputs. It prints `True`.

The kept inputs are −7, −6, −5 and −4: everything at or to the left of −4, as the algebra said.

**Picture.**

![Three number lines from minus seven to seven. Top: a thick arrow from an open circle at three pointing left, for x less than three. Middle: a thick arrow from a filled circle at minus four pointing left, for x less than or equal to minus four. Bottom: a filled square at two and a filled triangle at five, with curved arrows carrying them to a hollow square at minus two and a hollow triangle at minus five.](../../figures/007_inequality_number_lines.png)

Look at the top line first. The thick arrow covers every solution of `x < 3`; the arrowhead on the left says "and so on without end". The circle at 3 is open (hollow): 3 is not a solution. On the middle line the circle at −4 is filled: −4 is a solution of `x ≤ −4`. Open or filled is the picture form of strict or non-strict. Then look at the bottom line. The filled square (2) is to the left of the filled triangle (5). Each curved arrow shows multiplication by −1 as a reflection through 0. After the reflection the hollow triangle (−5) is to the left of the hollow square (−2): the order of the two shapes has swapped. Shapes, not only colours, tell the two numbers apart.

**Common mistake.** Dividing by a negative number and keeping the symbol: from `−3x ≥ 12` writing `x ≥ −4`.

<!-- run:007-15 -->
```python
for x in [-10, -5, -4, -3, 0, 5]:
    original = -3 * x >= 12
    wrong = x >= -4
    right = x <= -4
    print("x =", x, "| original:", original, "| x >= -4:", wrong, "| x <= -4:", right)
```

<!-- out:007-15 -->
```text
x = -10 | original: True | x >= -4: False | x <= -4: True
x = -5 | original: True | x >= -4: False | x <= -4: True
x = -4 | original: True | x >= -4: True | x <= -4: True
x = -3 | original: False | x >= -4: True | x <= -4: False
x = 0 | original: False | x >= -4: True | x <= -4: False
x = 5 | original: False | x >= -4: True | x <= -4: False
```

The wrong form disagrees with the original at every tested input except the boundary −4, where both `≥` and `≤` hold. That exception is why a check at the boundary alone is not enough. How to notice: test one value on each side of the boundary in the original inequality. `x = 0` is convenient: `−3 × 0 = 0`, and `0 ≥ 12` is false, so 0 must not be in the answer; `x ≥ −4` contains 0, so it is wrong. The repair: reverse the symbol in the same step as the division, or use the route that adds `3x` to both sides and never divides by a negative number.

**Why a researcher cares.** Conditions in training code are inequalities, and their boundary behaviour decides what happens at one exact step. In [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), line 300, the warmup branch runs `if warmup and step < warmup`. In this condition an integer counts as true when it is nonzero, and 0 counts as false. `and` tests the second part only if the first is true; the branch runs only when both parts are true. Here `warmup` is a nonnegative count, so 0 disables warmup and avoids division by zero. Read it as "if warmup is enabled and step is less than warmup". With `warmup = 200` and steps counted from 0, the strict `<` makes the branch true for steps 0 to 199: exactly 200 steps. A `<=` there would make it 201 steps and would push the rate above the peak for one step: at `step = 200` the formula `peak * (step + 1) / warmup` gives `peak × 201/200`. Gradient clipping is an inequality too: [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.6, states the rule for the gradient (the list of numbers that tells training how to change each weight of the model; Chapter 3 introduces it): it is rescaled only if its norm (its length) exceeds a threshold c, written `‖g‖ > c`. An "off by one" at a boundary of this kind seldom crashes; it quietly changes a result, which is why the three-point check (boundary, inside, outside) is worth making a habit.

## Operations that require extra checks

Squaring both sides preserves the truth of an equation but can introduce extra candidates. From `x = -3`, squaring gives `x^2 = 9`, whose solutions include positive three. Positive three does not solve the original equation. Always check candidates against the original relationship.

Dividing by a variable can lose a solution if it can be zero. For `x^2 = x`, dividing by x gives `x = 1`, but zero was also a solution. Instead factor: `x(x - 1) = 0`. A product of real numbers is zero only if at least one factor is zero, so `x = 0` or `x = 1`.

These examples show why domains and reversibility matter. Later optimization derivations also depend on assumptions such as differentiability, invertibility, and nonzero probabilities.

### Step by step: operations that can add or remove solutions

**Say it aloud.**

- `x^2 = 9`: "x squared equals nine". By meaning: "which numbers, multiplied by themselves, give nine?" The plural "numbers" is deliberate: there are two.
- `x^2 = x`: "x squared equals x". By meaning: "which numbers are equal to their own square?"
- `x(x − 1) = 0`: "x times the quantity x minus one equals zero". By meaning: "a product of two numbers is zero".
- "x = 0 or x = 1": say the word "or". The solution set has two members. Do not say "x equals zero and one": no single number is both.
- An extra candidate is called an **extraneous solution** in many textbooks: "extraneous" means "coming from outside". It is a solution of a later equation that does not solve the original.

**How to think about it.**

1. *What is the general rule?* A step keeps the solution set when it can be undone on the original domain. Squaring over all real values loses sign information. Dividing by x can be undone by multiplying by x on the restricted domain `x ≠ 0`, but that domain omits zero and may omit a solution.
2. *Why can squaring not be undone?* Because two different numbers have the same square: `3^2 = 9` and `(−3)^2 = 9`. Given only the 9, you cannot tell which one it came from. Squaring both sides of a true equation gives a true equation, so no solution is lost. But a false statement such as `3 = −3` becomes the true statement `9 = 9`. So squaring can add candidates. It never removes solutions.
3. *When can dividing by x lose a solution?* Dividing by x is allowed only when x is not zero. On that domain, multiplying by x undoes the division. If zero was allowed in the original equation, restricting to `x ≠ 0` removes it before any division occurs. If zero was a solution, that solution is lost unless tested separately. Division by x adds no candidates when this restriction is retained.
4. *What is the safe replacement for dividing by x?* Move everything to one side and factor. Then use the **zero-product property**: for real numbers p and q, if `p × q = 0`, then `p = 0` or `q = 0` (or both). Why it is true: if p is not zero, divide both sides of `p × q = 0` by p, which is allowed, and get `q = 0`. So at least one of the two must be zero.
5. *What would break the zero-product property?* A right side that is not zero. From `p × q = 6`, neither factor's value is determined uniquely: `1 × 6`, `2 × 3`, `(−12) × (−1/2)` all work. Both factors must be nonzero, because a zero factor would make the product zero, not 6. The zero-product property does not apply because its hypothesis, a zero product, is absent.
6. *What is the repair in both cases?* For a step that can add candidates: test every candidate in the original equation and discard the ones that fail. For a step that can remove solutions: do not take the step; or take it and treat the excluded case (`x = 0`) separately.
7. *What is it NOT saying?* It does not forbid squaring. It says that after squaring, the list you hold is a list of candidates.

**By hand, every step.** The squaring example. The original equation is `x = −3`. Its solution set is the single number −3.

1. Square both sides: `x^2 = (−3)^2`.
2. Compute the right side: `(−3) × (−3) = 9`. The new equation is `x^2 = 9`.
3. Find every number whose square is 9: `3 × 3 = 9` and `(−3) × (−3) = 9`. Candidates: 3 and −3.
4. Test the candidate −3 in the original `x = −3`: `−3 = −3`. True. Keep it.
5. Test the candidate 3 in the original: `3 = −3`. False. Discard it.
6. Solution set: −3 only.

Solve `x^2 = x` the wrong way and the right way.

Wrong way:

1. Divide both sides by x: `x^2 / x = x / x`, which gives `x = 1`.
2. Reported answer: 1. (The step assumed `x ≠ 0` without saying so.)

Right way:

1. Start: `x^2 = x`.
2. Subtract x from both sides: `x^2 − x = 0`. (Reversible.)
3. Factor the left side: both terms contain the factor x. `x^2 − x = x × x − x × 1 = x(x − 1)`. The equation is `x(x − 1) = 0`. (Distributive law, read right to left. This rewrites one side without changing its value.)
4. Use the zero-product property: `x = 0` or `x − 1 = 0`.
5. Solve the second: add 1 to both sides, `x = 1`.
6. Solution set: 0 and 1.

Check both in the original `x^2 = x`. At 0: `0 × 0 = 0`. True. At 1: `1 × 1 = 1`. True.

Check by a different route, that there are no others: the right way used only reversible steps and the zero-product property, which is an "if and only if" (if either factor is zero, the product is zero; if the product is zero, a factor is zero). So the solution set consists of exactly 0 and 1, written `{0, 1}`: curly braces list the members of a set. A table agrees for the integers nearby: at −1, `1 ≠ −1`; at 2, `4 ≠ 2`; at 3, `9 ≠ 3`.

The wrong way can be repaired without factoring: split into two cases before dividing.

1. Case `x = 0`: test it directly in the original. `0^2 = 0`. True. So 0 is a solution.
2. Case `x ≠ 0`: now dividing by x is allowed. `x = 1`.
3. Join the cases: 0 and 1.

**In Python, line by line.** Plain Python. The program finds solutions by trying every integer in a range, then repeats the search on the changed equation.

<!-- run:007-16 -->
```python
candidates = [x for x in range(-5, 6) if x ** 2 == 9]
print("x^2 = 9 offers:", candidates)
print("of these, x = -3 is true for:", [x for x in candidates if x == -3])

original = [x for x in range(-5, 6) if x ** 2 == x]
print("x^2 = x is true for:", original)

after_division = []
for x in range(-5, 6):
    try:
        if x ** 2 / x == x / x:
            after_division.append(x)
    except ZeroDivisionError:
        print("at x =", x, "the division cannot be done, so this x is never tested")
print("after dividing by x:", after_division)

for p, q in [(0, 7), (4, 0), (0, 0), (2, 3)]:
    print("p =", p, "q =", q, "| p*q == 0:", p * q == 0, "| p == 0 or q == 0:", p == 0 or q == 0)
```

<!-- out:007-16 -->
```text
x^2 = 9 offers: [-3, 3]
of these, x = -3 is true for: [-3]
x^2 = x is true for: [0, 1]
at x = 0 the division cannot be done, so this x is never tested
after dividing by x: [1]
p = 0 q = 7 | p*q == 0: True | p == 0 or q == 0: True
p = 4 q = 0 | p*q == 0: True | p == 0 or q == 0: True
p = 0 q = 0 | p*q == 0: True | p == 0 or q == 0: True
p = 2 q = 3 | p*q == 0: False | p == 0 or q == 0: False
```

Line by line:

- `[x for x in range(-5, 6) if x ** 2 == 9]` builds the list of integers from −5 to 5 whose square is 9. The result is assigned to `candidates`.
- The next line filters the candidates by the original equation `x = −3`. Only −3 passes.
- `original` holds the integers from −5 to 5 that satisfy `x^2 = x`.
- The loop then tests the divided equation `x^2/x = x/x` at each integer. At `x = 0` Python raises `ZeroDivisionError`; the `except` block prints a message. Zero is never added to the list, although it solves the original.
- `for p, q in [(0, 7), ...]:` takes pairs of values. Each pair in parentheses is a **tuple**: a fixed group of values. The loop assigns the first to `p` and the second to `q`.
- `p == 0 or q == 0` is `True` when at least one of the two comparisons is `True`. This is the "or" of the zero-product property, and it includes the case where both are zero.

Read the output: squaring offered `[-3, 3]` and the check kept `[-3]`. The original `x^2 = x` holds at `[0, 1]`; after the division only `[1]` is left, and the message shows where 0 went. In the last four lines the two truth values are equal in every row: the product is zero exactly when a factor is zero.

**Picture.**

![The same three rows of number-line pairs as in the earlier section: squaring adds the false candidate three; dividing by x loses the solution zero; cancelling offers the excluded value one.](../../figures/007_solution_sets.png)

Look at the top two rows now. Top row: the original equation `x = −3` has one filled circle. After squaring, the right-hand line has the same filled circle and a cross at 3: a candidate was added. Middle row: the original `x^2 = x` has filled circles at 0 and 1. After dividing by x, the right-hand line has only the circle at 1, and a hollow circle labelled "lost" at 0: a solution was removed. Compare the left and right line of each row every time you take a step that cannot be undone: any difference is an error unless you correct it by checking candidates or by handling the excluded case.

**Common mistake.** "Cancelling x" on both sides of an equation without the zero case, in a problem with different numbers: `x^2 = 4x` (exercise 7 of this lesson).

<!-- run:007-17 -->
```python
print("true solutions among -10..10:", [x for x in range(-10, 11) if x ** 2 == 4 * x])
print("after cancelling x on both sides, the equation is x = 4, which gives:", [4])
print("is the lost value a solution?", 0 ** 2 == 4 * 0)
```

<!-- out:007-17 -->
```text
true solutions among -10..10: [0, 4]
after cancelling x on both sides, the equation is x = 4, which gives: [4]
is the lost value a solution? True
```

The search finds 0 and 4. Cancelling gives only 4. How to notice: before dividing by anything that contains the unknown, ask "can this be zero, and if it is zero, is the equation true?" Here `x = 0` gives `0 = 0`, true, so 0 is a solution that the division would discard. The repair: `x^2 − 4x = 0`, `x(x − 4) = 0`, so `x = 0` or `x = 4`.

**Why a researcher cares.** A derivation is valid under its assumptions. Dividing by an expression requires it to be defined and nonzero. Squaring both sides of a real equation needs no new domain assumption, but can introduce extra candidates: `x = −3` implies `x^2 = 9`, while the new candidate 3 fails the original equation. Track domain restrictions and possible changes to the solution set separately. Two places where assumptions matter in machine learning follow. First, the loss of a language model (the loss is the number that measures how wrong the model's predictions are; [Chapter 10](../../../tutorial/10_training_and_inference.md), section 10.2 defines it) applies a function called the logarithm to a probability. [Lesson 014](../02_algebra/014_exponentials_and_logarithms.md) teaches it; the only fact needed here is that its domain is the positive numbers, so the formula assumes that the probability is not zero, and code has to guarantee that. Second, when a derivation about training "divides both sides" by a quantity or "cancels a common factor", it has assumed that the quantity is nonzero. The inputs at which it IS zero are often the interesting ones, and the derivation says nothing about them. Keep a written list of domain restrictions, excluded cases to test separately, and candidates to check in the original equation. A reviewer will ask for it.

## Calculator experiment

The lines assigning x give a Python name a value; this is different from asserting a mathematical equation. `==` compares values and produces `True` or `False`. The [official expression reference](https://docs.python.org/3.12/reference/expressions.html#comparisons) defines comparisons.

```python
x = 5
print(2 * (x + 3))
print(5 * x - 9)
print(2 * (x + 3) == 5 * x - 9)
print(-3 * (-5) >= 12)
print(-3 * (-3) >= 12)
```

The results are 16, 16, `True`, `True`, and `False`. The code checks selected substitutions; the algebra proves the solution relationship.

### Step by step: the calculator experiment, one line at a time

**Say it aloud.**

- `x = 5` in Python: "assign five to x", or "x gets five". Do not say "x equals five" for this line: in Python the word "equals" belongs to `==`.
- `2 * (x + 3)`: "two times the quantity x plus three".
- `2 * (x + 3) == 5 * x - 9`: "two times the quantity x plus three, is equal to, five x minus nine?" Say it as a question, because the result is `True` or `False`. Many programmers read `==` as "equals equals" or "is equal to".
- `-3 * (-5) >= 12`: "negative three times negative five is greater than or equal to twelve?"

**How to think about it.**

1. *What kind of thing is each line?* `x = 5` is a **statement**: an instruction that changes what the name x refers to. `2 * (x + 3)` is an **expression**: it has a value. `2 * (x + 3) == 5 * x - 9` is also an expression; its value is a truth value. `print(...)` displays a value.
2. *What is fixed and what varies?* After `x = 5`, the name x refers to 5 until another assignment changes it. The program runs from top to bottom; each line uses the values that the names have at that moment.
3. *What does the program establish?* Lines 2 to 4 establish one fact: at `x = 5`, both sides of `2(x + 3) = 5x − 9` are 16. They do not establish that 5 is the only solution. Lines 5 and 6 establish two facts about `−3x ≥ 12`: it is true at −5 and false at −3.
4. *What does it NOT establish?* Nothing about any other input. The algebra in the earlier sections is what shows that 5 is the only solution and that the solution set of the inequality is `x ≤ −4`. The lesson's sentence "The code checks selected substitutions; the algebra proves the solution relationship" states this division of work.
5. *What would break it?* Writing `=` where `==` is meant, or the reverse. The common mistake below shows both.

**By hand, every step.** Predict each printed line before running the program. Use `x = 5`.

1. Line 2 prints `2 * (x + 3)`. Parentheses first: `5 + 3 = 8`. Then `2 × 8 = 16`. Prediction: `16`.
2. Line 3 prints `5 * x - 9`. Multiplication first: `5 × 5 = 25`. Then `25 − 9 = 16`. Prediction: `16`.
3. Line 4 prints the comparison of those two values: `16 == 16`. Prediction: `True`.
4. Line 5 prints `-3 * (-5) >= 12`. Multiplication first: `(−3) × (−5) = 15`. Then `15 ≥ 12`. Prediction: `True`.
5. Line 6 prints `-3 * (-3) >= 12`. Multiplication first: `(−3) × (−3) = 9`. Then `9 ≥ 12`. Prediction: `False`.

Check by a different route: the lesson's text lists the results as 16, 16, `True`, `True`, `False`, and the run below prints the same.

**In Python, line by line.** The lesson's program, with a label added to each `print` and three lines added at the end.

<!-- run:007-18 -->
```python
x = 5
print("left side:", 2 * (x + 3))
print("right side:", 5 * x - 9)
print("equal at x = 5?", 2 * (x + 3) == 5 * x - 9)
print("inequality at -5?", -3 * (-5) >= 12)
print("inequality at -3?", -3 * (-3) >= 12)

x = 6
print("after x = 6:", 2 * (x + 3), 5 * x - 9, 2 * (x + 3) == 5 * x - 9)
print(type(2 * (x + 3) == 5 * x - 9).__name__)
```

<!-- out:007-18 -->
```text
left side: 16
right side: 16
equal at x = 5? True
inequality at -5? True
inequality at -3? False
after x = 6: 18 21 False
bool
```

Line by line, with the value of every name after each line:

- `x = 5`: x refers to 5.
- `print("left side:", 2 * (x + 3))`: Python evaluates `x + 3` to 8, then `2 * 8` to 16, then displays the label and 16. x is still 5; `print` changes nothing.
- `print("right side:", 5 * x - 9)`: 25, then 16.
- `print("equal at x = 5?", ...)`: both sides are evaluated again (16 and 16), then compared. The value is `True`.
- The two inequality lines contain no x at all: the values −5 and −3 are typed directly in place of x. The parentheses around `-5` and `-3` are the "substitute in parentheses" habit from the first section.
- `x = 6`: x now refers to 6. This is **rebinding**: the same name, a new value. The earlier printed lines do not change; they were produced when x was 5.
- The next `print` evaluates both sides at 6: 18 and 21, so the comparison is `False`. Six is not a solution.
- `type(...).__name__` shows the kind of value that a comparison produces: `bool`, short for Boolean, the type with the two values `True` and `False`.

**Common mistake.** Mixing up `=` and `==`. There are two directions, and they fail differently.

In the source string below, `\n` creates a newline before the indented `print`. The outer double quotes contain the text of the program; the inner single quotes around `yes` belong to that program, so they do not end the outer string. `"exec"` tells `compile` to accept statements such as `if`, rather than the single expression accepted by `"eval"`. It still does not run the code. The error mentions `:=`, an **assignment expression**, which both assigns a value and returns it. That is not the comparison wanted here: repair `=` to `==`.

<!-- run:007-19 -->
```python
try:
    compile("if x = 5:\n    print('yes')", "<demo>", "exec")
except SyntaxError as e:
    print(type(e).__name__, "-", e.msg)

x = 5
x == 7
print("after the line x == 7, x is still", x)
x = 7
print("after the line x = 7, x is", x)

try:
    compile("3 * x + 2 = 11", "<demo>", "exec")
except SyntaxError as e:
    print(type(e).__name__, "-", e.msg)
```

<!-- out:007-19 -->
```text
SyntaxError - invalid syntax. Maybe you meant '==' or ':=' instead of '='?
after the line x == 7, x is still 5
after the line x = 7, x is 7
SyntaxError - cannot assign to expression here. Maybe you meant '==' instead of '='?
```

- Direction one: `=` where a comparison is needed (`if x = 5:`). Python refuses to run the program and suggests the repair in the message.
- Direction two: `==` where an assignment is meant (`x == 7` on a line by itself). This is the dangerous one, because nothing is reported. Python compares 5 with 7, gets `False`, and discards the result. x is still 5. How to notice: print the name after the line.
- The last case tries to type the equation `3x + 2 = 11` as a Python statement. Python reads `=` as assignment and reports that an expression such as `3 * x + 2` is not something a value can be assigned to. A mathematical equation is not a Python statement. To test it for a given x, write `3 * x + 2 == 11`; to solve it, do the algebra (or use a tool such as SymPy's `solve`).

The repair in all three cases is the lesson's rule: assignment `=` gives a name a value; comparison `==` asks a question about two values. The official Python documentation describes [comparisons](https://docs.python.org/3.13/reference/expressions.html#comparisons) and [assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements).

**Why a researcher cares.** An experiment's code is a long chain of assignments, and an evaluation is a chain of comparisons. A comparison whose result is thrown away, as in direction two, is the pattern behind a check that never checks: the program runs, prints nothing alarming, and the claimed property was never tested. The companion pattern is the difference this section draws between testing and proving. A unit test (a small program that checks one behaviour, the subject of [Chapter 60](../../../tutorial/60_testing_ml_code.md)) is a set of selected substitutions. It can show that code is wrong. It cannot show that code is right for inputs that were not tried.

## Worked example

A process has a fixed setup cost of six seconds and takes two seconds per record. If n is the number of records, total time is `t = 6 + 2n` seconds. You have at most twenty six seconds:

```text
6 + 2n ≤ 26
2n ≤ 20
n ≤ 10
```

Context also requires n to be a nonnegative integer. Thus allowed record counts are zero through ten. A fractional count like 9.5 satisfies the real inequality but is not an allowed count of whole records. The model also assumes constant per record time and no additional overhead.

### Step by step: from a sentence to an inequality to an answer in context

**Say it aloud.**

- `t = 6 + 2n`: "t equals six plus two n". By meaning: "the total time in seconds is six seconds of setup plus two seconds for each of the n records".
- `6 + 2n ≤ 26`: "six plus two n is less than or equal to twenty-six". By meaning: "the total time is within the budget".
- `n ≤ 10`: "n is at most ten". "At most" is the everyday phrase for `≤`; "at least" is the phrase for `≥`; "fewer than" is `<`; "more than" is `>`.
- With units: "two seconds per record times n records is two n seconds". Say the units aloud once; it is the fastest check that a formula makes sense.

**How to think about it.**

1. *What are the quantities and their units?* n is a count of records (no fraction of a record). t is a time in seconds. The 6 is in seconds. The 2 is in seconds per record. Check the units of `6 + 2n`: `seconds + (seconds/record) × records = seconds + seconds`. Both terms are seconds, so they can be added. (Adding seconds to records would have no meaning; lesson 001 made the same point with notebooks and seconds.)
2. *Which words become which symbols?* "fixed setup cost of six seconds" becomes the constant 6. "two seconds per record" becomes the coefficient 2 of n. "at most twenty-six seconds" becomes `≤ 26`. Translate the comparison words with care: "at most" includes the boundary.
3. *What is the algebraic domain, and what is the contextual domain?* The expression `6 + 2n` accepts any real n. The situation accepts only whole numbers 0, 1, 2, and so on. The lesson's first section called this a restriction "from context".
4. *What is the answer to the algebra, and what is the answer to the question?* The algebra gives `n ≤ 10` over the real numbers. The question "which record counts are allowed?" has the answer: the whole numbers from 0 to 10. There are 11 of them, not 10, because 0 counts.
5. *What does the model assume?* That every record takes exactly 2 seconds and that nothing else costs time. If real records vary, the formula is an approximation, and the boundary case (10 records in exactly 26 seconds) is the first to fail.
6. *What would change the answer?* A strict budget ("less than 26 seconds") would exclude `n = 10`, because 10 records take exactly 26.

**By hand, every step.**

1. Write the model: `t = 6 + 2n`, with t in seconds and n a whole number that is 0 or more.
2. Write the requirement: `t ≤ 26`.
3. Substitute the model into the requirement: `6 + 2n ≤ 26`. (Replace t by the expression that equals it.)
4. Subtract 6 from both sides: `2n ≤ 20`. (Order kept.)
5. Divide both sides by 2: `n ≤ 10`. (2 is positive: order kept.)
6. Apply the context: n is a whole number and `n ≥ 0`. So `0 ≤ n ≤ 10`, n whole: n is one of 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.

Check three inputs in the original requirement. Boundary `n = 10`: `6 + 2 × 10 = 26`, and `26 ≤ 26` is true. Inside, `n = 9`: `6 + 18 = 24`, and `24 ≤ 26` is true. Outside, `n = 11`: `6 + 22 = 28`, and `28 ≤ 26` is false.

Check by a different route, without algebra: after the setup, `26 − 6 = 20` seconds remain. At 2 seconds per record, `20 / 2 = 10` records fit. The same number, reached by reasoning about the situation.

The value `n = 9.5`: `6 + 2 × 9.5 = 6 + 19 = 25`, and `25 ≤ 26` is true, so 9.5 satisfies the real inequality. It is not a count of whole records, so it is not an answer to the question.

**In Python, line by line.** Plain Python.

<!-- run:007-20 -->
```python
from fractions import Fraction
from math import floor

setup = 6      # seconds
per_record = 2 # seconds per record
budget = 26    # seconds

if setup < 0 or budget < 0 or per_record <= 0:
    raise ValueError("Use nonnegative setup and budget, and positive per_record.")
largest = floor(Fraction(budget - setup, per_record))
allowed = []
for n in range(max(1, largest + 2)):
    t = setup + per_record * n
    if t <= budget:
        allowed.append(n)
    if n in [0, largest - 1, largest, largest + 1]:
        print("n =", n, "| t =", t, "seconds | within budget:", t <= budget)

print("allowed counts:", allowed)
print("how many:", len(allowed))
print("largest:", max(allowed) if allowed else "none")

n = 9.5
print("n = 9.5 | t =", setup + per_record * n, "| within budget:", setup + per_record * n <= budget,
      "| whole number:", n >= 0 and n == int(n))
```

<!-- out:007-20 -->
```text
n = 0 | t = 6 seconds | within budget: True
n = 9 | t = 24 seconds | within budget: True
n = 10 | t = 26 seconds | within budget: True
n = 11 | t = 28 seconds | within budget: False
allowed counts: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
how many: 11
largest: 10
n = 9.5 | t = 25.0 | within budget: True | whole number: False
```

Line by line:

- The imports provide exact fractions and `floor`, which returns the largest integer at or below its input. The next three lines name the times. Use integers or `Fraction` values when changing them; use `Fraction(1, 2)` for half a second. Text after `#` is a **comment**: Python ignores it; here it records the units.
- The `if` checks the time assumptions: setup and budget must be nonnegative, and time per record must be positive. `raise ValueError(...)` stops with the displayed explanation if they are violated.
- `Fraction(budget - setup, per_record)` is the exact real upper bound on n. `floor` rounds it down to an integer: for these inputs the bound is 10; with budget 25 it is `19/2`, whose floor is 9.
- `allowed = []` starts an empty list.
- `max(1, largest + 2)` returns the larger of its two arguments. With one argument, `range(stop)` starts at 0 and excludes stop. A bound of 10 gives `max(1, 12) = 12`, so `range(12)` tries counts 0 through 11: every whole count up to the bound and one above it. With budget 5, the bound is `(5 − 6)/2 = −1/2`, so `largest = −1`, `largest + 2 = 1`, and `range(1)` tries only n = 0. Even that count costs 6 seconds, so no count passes. With budget 0, `largest = −3` and `largest + 2 = −1`; `max(1, −1) = 1` still keeps n = 0 in the search. The search also grows when you increase the budget: with budget 40, the bound is `(40 − 6)/2 = 17`, and all eighteen allowed counts appear.
- `t = setup + per_record * n` is the model `t = 6 + 2n`.
- `if t <= budget:` is the requirement `t ≤ 26`. When it holds, n is appended to `allowed`.
- `if n in [0, largest - 1, largest, largest + 1]:` prints only the searched counts in that list: zero, one below the bound, the bound and one above it. `n in [...]` is `True` when n is one of the listed values. With budget 40, these sample rows become 0, 16, 17 and 18, so you can inspect the new boundary. If a listed count is negative, the search never reaches it; if it appears twice, it still prints only once.
- `len(allowed)` is the number of entries in the list. The expression `max(allowed) if allowed else "none"` uses the largest entry only when the list is nonempty; otherwise it prints `none`. An empty list counts as false in this condition. There is no largest allowed count when setup alone exceeds the budget.
- The last part evaluates the model at 9.5. For the finite numbers used here, `int(n)` truncates towards zero (9.5 becomes 9), so `n == int(n)` tests whether n has no fractional part. That test also accepts negative integers: at −1 it compares −1 with −1 and gives `True`. Whole numbers here are 0, 1, 2, and so on. The combined test `n >= 0 and n == int(n)` requires both a nonnegative value and no fractional part; it rejects −1 and 9.5.

Read the output: 10 records take 26 seconds (within budget, because `≤` includes the boundary) and 11 take 28 (not within). The allowed list runs from 0 to 10 and has 11 entries. The last line shows the lesson's point about 9.5: within the budget as a real number, and not a whole number.

**Picture.**

![A bar chart. Horizontal axis: n, the number of records, from zero to thirteen. Vertical axis: total time in seconds. Bars rise by two seconds per record from six seconds at n equals zero. A dashed horizontal line marks the budget of twenty-six seconds. Bars for n from zero to ten are plain; bars for eleven to thirteen are hatched.](../../figures/007_budget_counts.png)

Look first at the dashed line: it is the budget, 26 seconds. Each bar is one record count n (written under it), and its height is the total time `6 + 2n` (written above it). The first bar, outlined in green, has height 6 although n is 0: that is the setup cost, the constant of the expression. Each next bar is 2 higher: that is the coefficient. Plain blue bars are within the budget; hatched orange bars are over it. The bar at `n = 10` touches the line exactly, which is the boundary case `26 ≤ 26`. There are no bars between the whole numbers, because a fraction of a record is not in the contextual domain.

**Common mistake.** Translating "at most" as `<`, or counting the allowed values as 10.

<!-- run:007-21 -->
```python
strict = [n for n in range(0, 14) if 6 + 2 * n < 26]
at_most = [n for n in range(0, 14) if 6 + 2 * n <= 26]
print("with <  :", strict, "count", len(strict))
print("with <= :", at_most, "count", len(at_most))
```

<!-- out:007-21 -->
```text
with <  : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] count 10
with <= : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] count 11
```

With `<` the count 10 is lost, although 10 records fit the budget exactly. How to notice: test the boundary value in the words of the problem ("is 26 seconds at most 26 seconds?" Yes). The second slip is a count: the whole numbers from 0 to 10 are 11 values, because both ends are included (`10 − 0 + 1 = 11`). The repair: write the comparison word beside the symbol when you translate, and count a list from a to b inclusive as `b − a + 1`.

**Why a researcher cares.** Budgets are inequalities of exactly this shape: a fixed cost plus a cost per item must stay under a limit, and the unknown is a whole number. "How large a batch fits in memory?" is `fixed + per_example × batch ≤ memory`, solved for a whole number `batch`. [Chapter 22](../../../tutorial/22_scaling_and_systems.md) works with memory and compute estimates of this kind. Two habits from this example carry over directly: state the units of every term before adding, and round the real-number answer in the direction that keeps the inequality true (down, for a limit that must not be exceeded).

## Mental model

Solving is a search for the allowed inputs that satisfy a relationship. Reversible transformations preserve that solution set. Nonreversible transformations can enlarge or shrink it, so carry the original domain and check candidates. A balance metaphor helps remember doing the same operation to both sides, but the domain and reversibility determine whether the step is valid.

## Speaking the language

Say “evaluate the expression at x equal to three” when substituting, and “solve the equation for x” when finding its permitted inputs. A **coefficient** multiplies a variable part; a **constant** is fixed in the stated expression. Say “subtract two from both sides” rather than “move two across the equals sign.” Say “reverse the inequality because we divide by a negative number.”

## Translation practice

Mathematical `3x + 2 = 11` is a relationship to solve. Python `3 * x + 2 == 11` tests that relationship for an already supplied value of x; it does not solve it. Python `x = 3` assigns a value to a name. Repair “use equals in Python to check the equation”: use comparison `==` for this test, and keep assignment `=` distinct.

## Exercises

1. Evaluate `2x^2 - 3x + 1` at `x = -2`.
2. Simplify `5x - 2(x + 3) + 4`.
3. Solve `4x - 7 = 13` and check the answer.
4. Solve `3(x - 2) = x + 8`.
5. Classify `0x + 4 = 4` and `0x + 4 = 5` over the real numbers.
6. Solve `-2x + 3 < 11`.
7. Find all real solutions to `x^2 = 4x` without losing a zero solution.
8. A setup requires five seconds and each record three seconds. Within a twenty second budget, which nonnegative integer counts are allowed?
9. Solve `(x - 2)/(x - 2) = 1`, preserving the original domain.
10. Translate “check whether an already assigned x satisfies four x plus one equals nine” into Python. Explain how this differs from solving the equation and from assigning x equal to two.

## Worked solutions

1. `2 × (-2)^2 - 3 × (-2) + 1 = 8 + 6 + 1 = 15`. Parentheses preserve the negative input when squaring.
2. `5x - 2x - 6 + 4 = 3x - 2`.
3. Add seven: `4x = 20`. Divide by four: `x = 5`. Check `20 - 7 = 13`.
4. Expand: `3x - 6 = x + 8`. Subtract x and add six: `2x = 14`, so `x = 7`. Check both sides equal fifteen.
5. The first reduces to `4 = 4`, true for all real x. The second reduces to `4 = 5`, false for all real x, so there is no solution.
6. Subtract three: `-2x < 8`. Divide by negative two and reverse the sign: `x > -4`. The boundary is excluded because the original inequality is strict.
7. `x^2 - 4x = x(x - 4) = 0`. Therefore `x = 0` or `x = 4`. Both satisfy the original equation.
8. `5 + 3n ≤ 20` gives `n ≤ 5`. Context gives the allowed counts 0, 1, 2, 3, 4, and 5.
9. The fraction equals one for every real x except two. At two it is `0/0`, undefined. The solution set is all real numbers excluding two.
10. Use `4 * x + 1 == 9` after supplying x. It tests a selected value; the mathematical solution requires solving `4x = 8` to find x equal to two. Python `x = 2` assigns the value two and does not itself assert that the equation is satisfied.

## Checkpoint

Solve `5 - 2x ≥ 13`, state its boundary behavior, and check one valid and one invalid input. Then explain why dividing `x^2 = x` by x requires a separate zero case. The inequality gives `x ≤ -4`; both explanations must identify the assumption that makes the transformation valid.

[Previous lesson](006_powers_roots_and_scale.md) · [Next lesson](008_functions_coordinates_and_lines.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an expression, an equation or an inequality appears, in a textbook or in code.

1. **What kind of object is it?** An expression (has a value), an equation or inequality with an unknown (a question), an identity (true for every allowed input), or a Python statement (an instruction).
2. **What is the domain?** Find every division, and later every root and logarithm, and write down the inputs that are not allowed. Add the restrictions that come from the context (a count is a whole number; a time is not negative).
3. **What is asked?** A value at a given input (evaluate), all inputs that make a statement true (solve), or a different form of the same expression (simplify, expand, factor).
4. **Is each step reversible?** Adding or subtracting the same number, or an expression defined throughout the original domain: yes. For example, adding `1/x` to both sides of `x = 0` would lose its only solution, because the new equation is undefined at 0. Multiplying or dividing by a known nonzero number: yes. Multiplying by zero, dividing by something that could be zero, squaring both sides: no. For an inequality: did I multiply or divide by a negative number, and did I reverse the symbol? If the multiplier or divisor contains the unknown, separate its positive, negative and zero cases; test the zero case in the original inequality.
5. **What do I hold at the end?** After only reversible steps: the solution set. After any non-reversible step: a list of candidates, or a possibly incomplete list.
6. **Have I checked in the original?** Substitute every candidate into the first line, not a later one. For an inequality test the boundary, one inside value and one outside value.
7. **Does the answer fit the context?** Units, whole numbers, the sign, and whether the boundary is included.
8. **What have I shown, and what have I only tested?** A derivation covers every allowed input. A substitution or a program run covers the inputs that were tried.

### Where this lives in real systems

Each pointer below was opened and read for this lesson.

- **A linear expression with a strict inequality as its condition.** [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 298 to 305, the function `lr_schedule`: `if warmup and step < warmup: return peak * (step + 1) / warmup`. The expression is linear in `step`; the condition decides for which steps it applies. [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.4, runs the experiment.
- **A domain restriction enforced in code.** [code/transformer.py](../../../code/transformer.py), lines 318 to 321, the function `noam_lr`: its first line is `step = max(step, 1)`. The formula on the next line raises `step` to the power −0.5. Lesson 006 said that zero to a negative power is undefined, so step 0 is outside the domain; `max(step, 1)` replaces it by 1. [Chapter 10](../../../tutorial/10_training_and_inference.md), section 10.5, explains the schedule.
- **A denominator kept away from zero.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 187 (`1.0 / np.sqrt(var + self.eps)`, layer normalization) and line 449 (`... / (np.sqrt(v_hat) + self.eps)`, the Adam update).
- **An inequality as a rule.** [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.6: the gradient is rescaled only if its norm exceeds the threshold c.

### A small investigation

**Question.** The lesson says that several successful substitutions do not prove an identity. How badly can substitution mislead, and which test inputs are the weakest?

**Prediction (written before running).** Test four claimed identities at the 21 integers from −10 to 10. Claim A, `3(x + 2) = 3x + 6`, is true and will agree at all 21. Claim B, `x + x^2 = 2x^2`, is false and agrees at exactly 0 and 1 (seen earlier). Claim C, `(x − 1)(x − 2)(x − 3) + x = x`, is false; it should agree exactly where the product is zero, at 1, 2 and 3. Claim D, `(x + 1)^2 = x^2 + 1`, is false. Write the square as `(x + 1)(x + 1)`. Distribute the second group: `x(x + 1) + 1(x + 1)`. Distribute within each part: `x^2 + x + x + 1`. Collect the two x terms: `x^2 + 2x + 1`. Equating this to `x^2 + 1` and subtracting `x^2` from both sides gives `2x + 1 = 1`. Subtract 1: `2x = 0`. Divide by 2: `x = 0`. It should agree only there.

**Method.** For each claim, list the integers from −10 to 10 at which the two sides are equal.

**Criterion (decided before running).** A false claim counts as "caught by the grid" if at least one of the 21 inputs disagrees. A false claim counts as "passing a habit test" if it agrees at all of the inputs 1, 2 and 3, the values a person in a hurry tends to try.

<!-- run:007-22 -->
```python
inputs = list(range(-10, 11))
a = [x for x in inputs if 3 * (x + 2) == 3 * x + 6]
b = [x for x in inputs if x + x ** 2 == 2 * x ** 2]
c = [x for x in inputs if (x - 1) * (x - 2) * (x - 3) + x == x]
d = [x for x in inputs if (x + 1) ** 2 == x ** 2 + 1]
print("inputs tried:", len(inputs))
print("A agrees at", len(a), "inputs")
print("B agrees at", b)
print("C agrees at", c)
print("D agrees at", d)
print("C at x = 4: left", (4 - 1) * (4 - 2) * (4 - 3) + 4, "right", 4)
```

<!-- out:007-22 -->
```text
inputs tried: 21
A agrees at 21 inputs
B agrees at [0, 1]
C agrees at [1, 2, 3]
D agrees at [0]
C at x = 4: left 10 right 4
```

**How to read the program.** `range(-10, 11)` supplies the integers from −10 to 10. `list(...)` collects them into a list in that order and assigns it to `inputs`. A loop can use the range directly; the list is a convenient explicit collection here, not a requirement for repeating the tests. Each following list comprehension keeps the inputs for which its claim holds.

**Result.** Every prediction held. The true claim agrees at all 21 inputs. Each false claim is caught by the grid: B fails at 19 inputs, C at 18, D at 20. But claim C passes the habit test completely: it agrees at 1, 2 and 3. If we test positive integers in order, it first fails at 4, where the left side is 10 and the right side is 4. On the full grid it already fails at −10 (left −1726, right −10) and at every integer through 0.

**What this shows and what it does not.** A false identity can agree at several inputs, and those inputs can be exactly the "natural" ones. Small whole numbers, and above all 0 and 1, are weak tests, because many different expressions take the same value there. The run does not show that a grid of 21 integers always catches a false identity: claim C was built to pass three chosen inputs, and the same construction with 21 factors would pass all 21. Only a derivation covers every input.

**What would have changed my mind.** If a false claim of this simple kind had agreed at all 21 integers, the conclusion "a modest grid is a useful first filter" would have been wrong for this family, and the method would need non-integer or random inputs.

### Say it in one minute

"An expression is a recipe: give it an allowed input and it gives a value. Its domain is the set of inputs it accepts; division by zero is the first thing that removes inputs. An equation with an unknown is a question: which allowed inputs make the two sides equal? I answer it by replacing the equation with simpler ones that have the same solution set. Adding or subtracting the same expression, defined throughout the original domain, and multiplying or dividing by a nonzero number, can be undone, so they keep the solution set. A linear equation ends in one of three ways: one solution, every input, or no input. Inequalities work the same way, except that multiplying or dividing by a negative number reverses the comparison, because it mirrors the number line. Squaring both sides can add false candidates, and dividing by something that might be zero can lose solutions, so after such a step I check every candidate in the original equation and I treat the zero case separately. In Python, one equals sign assigns a value to a name, and two equals signs ask whether two values are equal. A program run tests the inputs I chose; only the algebra covers all of them."

## More practice, fully worked

Try each problem on paper before reading its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Solve `7 − 2(x − 4) = 3x` and check the answer.

*Solution.*

1. Domain: no division, so every real x is allowed.
2. Distribute the −2 over the group: `−2 × x = −2x` and `−2 × (−4) = +8`. The equation is `7 − 2x + 8 = 3x`.
3. Combine the constants on the left: `7 + 8 = 15`. The equation is `15 − 2x = 3x`.
4. Add `2x` to both sides: `15 = 5x`. (Reversible.)
5. Divide both sides by 5: `3 = x`. (5 is not zero.)
6. Check in the original. Left: `7 − 2 × (3 − 4) = 7 − 2 × (−1) = 7 + 2 = 9`. Right: `3 × 3 = 9`. Equal. The solution is `x = 3`.

The step where slips happen is step 2: the −2 multiplies the −4 as well, and a negative times a negative is positive.

**Problem 2 (by hand, fractions).** Solve `x/2 + x/3 = 10`.

*Solution.*

1. Domain: the denominators are the constants 2 and 3, never zero. Every real x is allowed.
2. Multiply both sides by 6, a common multiple of 2 and 3: `6 × (x/2 + x/3) = 6 × 10`. (Reversible because 6 is not zero.)
3. Distribute the 6 on the left: `6 × x/2 + 6 × x/3 = 3x + 2x`. The equation is `3x + 2x = 60`.
4. Combine like terms: `5x = 60`.
5. Divide both sides by 5: `x = 12`.
6. Check in the original: `12/2 + 12/3 = 6 + 4 = 10`. Equal.

A second route as a check: add the fractions first. `x/2 + x/3 = 3x/6 + 2x/6 = 5x/6`. Then `5x/6 = 10` gives `5x = 60` and `x = 12`. The same answer.

**Problem 3 (classify).** For each equation say whether it has one solution, every real number as a solution, or no solution: (a) `3(x + 2) − x = 2x + 6`; (b) `4x − (x − 5) = 3x + 2`.

*Solution.*

(a) Expand the left side: `3x + 6 − x = 2x + 6`. The equation is `2x + 6 = 2x + 6`. Subtract `2x` from both sides: `6 = 6`. This is true and contains no x, so every real number is a solution. Check at two inputs. At `x = 0`: left `3 × 2 − 0 = 6`, right 6. At `x = −4`: left `3 × (−2) + 4 = −2`, right `−8 + 6 = −2`.

(b) Expand the left side; the minus sign in front of the group changes both signs: `4x − x + 5 = 3x + 5`. The equation is `3x + 5 = 3x + 2`. Subtract `3x` from both sides: `5 = 2`. This is false and contains no x, so there is no solution. Check at two inputs. At `x = 0`: left `0 − (−5) = 5`, right 2. At `x = 1`: left `4 − (−4) = 8`, right 5. The left side is always 3 more than the right.

**Problem 4 (find and repair the error).** A solution reads: "`5 − 2x > 11`. Subtract 5: `−2x > 6`. Divide by −2: `x > −3`." Find the error, repair it, and show by a test that the original answer was wrong.

*Solution.*

1. The first step is correct: subtracting 5 from both sides keeps the order, and `11 − 5 = 6`.
2. The second step divides by −2, a negative number, and keeps the symbol `>`. That is the error. Dividing by a negative number reverses the comparison.
3. Repair: `x < 6/(−2)`, which is `x < −3`.
4. Test the wrong answer `x > −3` with `x = 0`: `5 − 2 × 0 = 5`, and `5 > 11` is false. So 0 is not a solution, but `x > −3` contains it. The wrong answer is refuted.
5. Test the repaired answer. Inside, `x = −4`: `5 − 2 × (−4) = 5 + 8 = 13`, and `13 > 11` is true. Boundary, `x = −3`: `5 + 6 = 11`, and `11 > 11` is false, which fits the strict `<`. Outside, `x = 0`: false, as computed.

A route with no flip, as a second check: add `2x` to both sides of `5 − 2x > 11` to get `5 > 11 + 2x`; subtract 11 to get `−6 > 2x`; divide by positive 2 to get `−3 > x`, which is `x < −3`.

**Problem 5 (explain aloud).** Explain to a colleague, in under a minute and without writing, why adding the same number to both sides of an equation can never change its solution set, while squaring both sides can.

*Model answer.* "A step is safe when I can undo it. If I add seven to both sides, I can get the old equation back by subtracting seven from both sides. So any x that makes the old equation true makes the new one true, and, going backwards, any x that makes the new one true makes the old one true. The two equations are true for exactly the same x. Squaring is different because I cannot undo it: three squared and negative three squared are both nine, so from the squares I cannot recover which numbers I started with. If the two sides were equal, their squares are equal, so I never lose a solution. But if the two sides were opposites, like three and negative three, they were not equal and their squares still are. So the squared equation can be true for an x that made the original false. That x is an extra candidate, and I remove it by testing every candidate in the original equation."

A good answer names three things: "undo" (reversibility), the direction in which squaring is safe (no solution lost), and the repair (check in the original).

**Problem 6 (coding).** For integer or `Fraction` inputs a, b and c, write a function `solve_inequality(a, b, c)` that describes the real solution set of `ax + b ≤ c` in all cases, and test it against a direct check on the integers from −20 to 20.

*Solution.* Think first. Subtract b: `ax ≤ c − b`. If `a > 0`, divide and keep the symbol: `x ≤ (c − b)/a`. If `a < 0`, divide and reverse: `x ≥ (c − b)/a`. If `a = 0`, the statement is `b ≤ c`, with no x: true for every x or for none.

<!-- run:007-23 -->
```python
from fractions import Fraction


def solve_inequality(a, b, c):
    """For int or Fraction a, b, c, describe a*x + b <= c as (kind, boundary)."""
    if a > 0:
        return ("x <=", Fraction(c - b, a))
    if a < 0:
        return ("x >=", Fraction(c - b, a))
    if b <= c:
        return ("all x", None)
    return ("no x", None)


def in_described_set(x, kind, boundary):
    if kind == "x <=":
        return x <= boundary
    if kind == "x >=":
        return x >= boundary
    return kind == "all x"


for a, b, c in [(2, 1, 7), (-3, 0, -12), (-2, 5, 11), (0, 4, 4), (0, 4, 3)]:
    kind, boundary = solve_inequality(a, b, c)
    agree = True
    for x in range(-20, 21):
        if (a * x + b <= c) != in_described_set(x, kind, boundary):
            agree = False
    print(a, b, c, "->", kind, boundary, "| agrees with a direct check on 41 integers:", agree)
```

<!-- out:007-23 -->
```text
2 1 7 -> x <= 3 | agrees with a direct check on 41 integers: True
-3 0 -12 -> x >= 4 | agrees with a direct check on 41 integers: True
-2 5 11 -> x >= -3 | agrees with a direct check on 41 integers: True
0 4 4 -> all x None | agrees with a direct check on 41 integers: True
0 4 3 -> no x None | agrees with a direct check on 41 integers: True
```

As in `solve_linear`, use `Fraction(1, 2)` for an exact half, not the float `0.5`: the two-argument `Fraction` call rejects float arguments.

How to read it: `solve_inequality` returns a pair, the kind of answer and the boundary. `in_described_set` turns that description back into a test for one x. The loop then compares, for each of 41 integers, the original inequality with the described set; `!=` between two truth values is `True` when they differ. `None` is Python's value for "nothing here"; the function returns it as the boundary when there is no boundary. All five cases agree. The second case is `−3x ≤ −12`, which gives `x ≥ 4`: the division by −3 reversed the symbol. The test covers 41 integers per case; the three-case argument above is what covers all real x.

**Problem 7 (connects to machine learning).** The warmup rule in [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py) (lines 300 and 301) sets the learning rate to `peak × (step + 1)/warmup` for `step < warmup`, with steps counted from 0. Take `peak = 0.01` and `warmup = 200`, the values used in Chapter 18, section 18.4. (a) At which step is the rate exactly half of the peak? (b) For which warmup steps is the rate at least 0.008?

*Solution.*

(a) The unknown is `step`. The equation is `0.01 × (step + 1)/200 = 0.005`.

1. Domain from the context: `step` is a whole number with `0 ≤ step < 200`.
2. Divide both sides by 0.01 (not zero): `(step + 1)/200 = 0.5`.
3. Multiply both sides by 200: `step + 1 = 100`.
4. Subtract 1 from both sides: `step = 99`.
5. Check the domain: 99 is a whole number between 0 and 199. Accepted.
6. Check in the original: `0.01 × (99 + 1)/200 = 0.01 × 100/200 = 0.01 × 0.5 = 0.005`. Equal.

Notice the `+ 1`: because steps are counted from 0, the rate is half the peak at step 99, the 100th step, not at step 100.

(b) The inequality is `0.01 × (step + 1)/200 ≥ 0.008`.

1. Divide both sides by 0.01, which is positive, so the order is kept: `(step + 1)/200 ≥ 0.8`.
2. Multiply both sides by 200 (positive): `step + 1 ≥ 160`.
3. Subtract 1: `step ≥ 159`.
4. Apply the context: whole numbers with `159 ≤ step ≤ 199`. That is `199 − 159 + 1 = 41` steps.
5. Check the boundary: at step 159 the rate is `0.01 × 160/200 = 0.008`, and `0.008 ≥ 0.008` is true. Inside, step 199: `0.01 × 200/200 = 0.01`, true. Outside, step 158: `0.01 × 159/200 = 0.00795`, and `0.00795 ≥ 0.008` is false.

The program below copies the two lines of the rule and checks both answers with exact fractions (`Fraction(1, 100)` is exactly 0.01).

<!-- run:007-24 -->
```python
from fractions import Fraction


def warmup_rate(step, peak, warmup):
    """The warmup branch of lr_schedule in code/12_optimization_experiments.py."""
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    return peak


peak, warmup = Fraction(1, 100), 200
half = [step for step in range(warmup) if warmup_rate(step, peak, warmup) == peak / 2]
high = [step for step in range(warmup) if warmup_rate(step, peak, warmup) >= Fraction(8, 1000)]
print("rate is half the peak at step:", half)
print("rate >= 0.008 from step", high[0], "to step", high[-1], "which is", len(high), "steps")
print("rates at steps 158, 159, 199:", warmup_rate(158, peak, warmup), warmup_rate(159, peak, warmup),
      warmup_rate(199, peak, warmup))
print("rate at step 200 (warmup over):", warmup_rate(200, peak, warmup))
```

<!-- out:007-24 -->
```text
rate is half the peak at step: [99]
rate >= 0.008 from step 159 to step 199 which is 41 steps
rates at steps 158, 159, 199: 159/20000 1/125 1/100
rate at step 200 (warmup over): 1/100
```

In `if warmup and step < warmup:`, `and` requires both conditions to be true: the count `warmup` is nonzero, and the step is below it. With `warmup = 0` the branch is skipped.

The run agrees with the algebra: step 99; steps 159 to 199, 41 of them. (`range(warmup)` with one number starts at 0, so it produces 0 to 199. `high[0]` is the first entry of the list and `high[-1]` is the last.) The printed fractions are `159/20000 = 0.00795`, `1/125 = 0.008` and `1/100 = 0.01`.

**Problem 8 (hard: a domain restriction that removes the only candidate).** Solve `x/(x − 2) = 2/(x − 2) + 3`.

*Solution.*

1. Domain: both denominators are `x − 2`, which is zero at `x = 2`. So `x ≠ 2`. Write it down.
2. Multiply both sides by `x − 2`. (This is reversible only because `x ≠ 2` makes `x − 2` nonzero. The domain restriction is what allows the step.) Left: `(x/(x − 2)) × (x − 2) = x × ((x − 2)/(x − 2)) = x × 1 = x`. On the right, distribute first: `(2/(x − 2)) × (x − 2) + 3(x − 2)`. The first term is `2 × ((x − 2)/(x − 2)) = 2 × 1 = 2`. Thus the right side is `2 + 3(x − 2)`. Each cancellation uses `x − 2 ≠ 0`.
3. Expand: `3(x − 2) = 3x − 6`. The equation is `x = 2 + 3x − 6`.
4. Combine the constants: `2 − 6 = −4`. The equation is `x = 3x − 4`.
5. Subtract `3x` from both sides: `−2x = −4`.
6. Divide both sides by −2: `x = 2`. This is a candidate.
7. Test the candidate against the domain: `x = 2` is excluded. Rejected.
8. No candidate remains: the equation has no solution.

Check by a different route. For `x ≠ 2`, subtract `2/(x − 2)` from both sides: `x/(x − 2) − 2/(x − 2) = 3`. The fractions have the same denominator, so the left side is `(x − 2)/(x − 2)`, which is 1 for every allowed x. The equation says `1 = 3`. False for every allowed x. No solution, as before.

**Problem 9 (hard: "un-squaring" loses a solution).** Solve `(x − 1)^2 = (x + 3)^2`. Then explain what is wrong with this short solution: "Take the square root of both sides: `x − 1 = x + 3`, so `−1 = 3`; no solution."

*Solution.*

1. Domain: every real x.
2. Expand the left side: `(x − 1)(x − 1) = x^2 − x − x + 1 = x^2 − 2x + 1`.
3. Expand the right side: `(x + 3)(x + 3) = x^2 + 3x + 3x + 9 = x^2 + 6x + 9`.
4. The equation is `x^2 − 2x + 1 = x^2 + 6x + 9`.
5. Subtract `x^2` from both sides: `−2x + 1 = 6x + 9`. (Reversible.)
6. Add `2x` to both sides: `1 = 8x + 9`.
7. Subtract 9 from both sides: `−8 = 8x`.
8. Divide both sides by 8: `x = −1`.
9. Check in the original: left `(−1 − 1)^2 = (−2)^2 = 4`; right `(−1 + 3)^2 = 2^2 = 4`. Equal. The solution is `x = −1`.

Taking the square root of both sides is valid here: both sides are nonnegative squares, and squaring the roots recovers the original equation. The error is dropping the absolute values. [Lesson 006](006_powers_roots_and_scale.md#square-roots) gives `√(u^2) = |u|` for every real u. Apply it to each side: `√((x − 1)^2) = √((x + 3)^2)` becomes `|x − 1| = |x + 3|`. Say: "the absolute value of the quantity x minus one equals the absolute value of the quantity x plus three". It does not become `x − 1 = x + 3`.

Two real numbers with equal absolute values are equal OR are opposites: from `p^2 = q^2` it follows that `p = q` or `p = −q`. The short solution kept only the first case. The second case is `x − 1 = −(x + 3)`, that is `x − 1 = −x − 3`. Add x to both sides: `2x − 1 = −3`. Add 1 to both sides: `2x = −2`. Divide both sides by 2: `x = −1`. This recovers the solution that was lost. At `x = −1` the two sides before squaring are −2 and 2: opposites, with equal squares. The square roots of those squares are both 2, so the absolute-value equation keeps this solution. This is the squaring example of the lesson read in the other direction.

## Notebook

The companion notebook [pq007_expressions_equations_and_inequalities.ipynb](../../../notebooks/prereq_steps/pq007_expressions_equations_and_inequalities.ipynb) is the workbench for this lesson. It follows the same order, repeats the core calculations with values that you can change (marked `# <- edit me`), draws the five figures live, plots linear inequalities of the form `ax + b ≤ c` or `ax + b < c`, and ends with five "Try it" exercises with worked answers that run. The integer searches, exact solvers and time-budget experiment state their input restrictions. Its source is the plain-text file `pq007_expressions_equations_and_inequalities.py` beside it; [notebooks/README.md](../../../notebooks/README.md#the-py-file-is-the-source-of-truth) explains how the pair is kept in step. After changing a value, rerun its cell and the cells below it. The temporary figures remain available for these reruns until normal kernel shutdown.

## Sources

**Primary sources**

Sources 1–16 retain their access records from 2026-12-08. The file runs/prereq_steps_20261208/007_sources_checked.md (local/historical artifact omitted) records the initial source checks; the dated entries below record later checks. Sources 17–18 were opened on 2026-12-09 during the preceding repair. Source 19 records the pages opened for this check on 2026-12-09.

1. Lynn Marecek, MaryAnne Anthony-Smith and Andrea Honeycutt Mathis, *Elementary Algebra 2e*, OpenStax, section 2.7 "Solve Linear Inequalities". <https://openstax.org/books/elementary-algebra-2e/pages/2-7-solve-linear-inequalities>. Supports: adding or subtracting keeps the order; multiplying or dividing by a negative number reverses it; parenthesis and bracket for excluded and included endpoints (section "Inequalities").
2. Jay Abramson, *College Algebra 2e*, OpenStax, section 2.2 "Linear Equations in One Variable". <https://openstax.org/books/college-algebra-2e/pages/2-2-linear-equations-in-one-variable>. Supports: identity, conditional and inconsistent equations (section "Variables on both sides"); a value that makes a denominator of the original equation zero must be excluded (section "Fractions and domain restrictions").
3. *Elementary Algebra 2e*, OpenStax, section 7.6 "Quadratic Equations". <https://openstax.org/books/elementary-algebra-2e/pages/7-6-quadratic-equations>. Supports: the zero-product property (section "Operations that require extra checks").
4. Jay Abramson, *College Algebra 2e*, OpenStax, section 2.6 "Other Types of Equations". <https://openstax.org/books/college-algebra-2e/pages/2-6-other-types-of-equations>. Supports: raising both sides to a power can produce extraneous solutions; checking each answer in the original equation confirms the true ones (same section).
5. Python Software Foundation, *The Python Language Reference* (3.13), chapter 6 "Expressions". <https://docs.python.org/3.13/reference/expressions.html>. Supports: comparisons yield `True` or `False`; chained comparisons; the power operator binds more tightly than a minus sign on its left, so `-2 ** 2` is −4 (sections "Variables and expressions", "Inequalities", "Calculator experiment").
6. Python Software Foundation, *The Python Language Reference* (3.13), chapter 7 "Simple statements", assignment statements. <https://docs.python.org/3.13/reference/simple_stmts.html>. Supports: assignment binds a name to a value (section "Calculator experiment").
7. Python Software Foundation, *The Python Standard Library* (3.13), "fractions — Rational numbers". <https://docs.python.org/3.13/library/fractions.html>. Supports: exact rational arithmetic; a zero denominator raises `ZeroDivisionError`. Reopened 2026-12-08 for this repair: the two-argument form requires "numerator and denominator are instances of" `numbers.Rational`; hence the integer-or-`Fraction` input contracts of the two solvers.
8. Python Software Foundation, *The Python Tutorial* (3.13), chapter 4 "More Control Flow Tools". <https://docs.python.org/3.13/tutorial/controlflow.html>. Supports: `for` iterates over the items of a sequence in order; the end point of `range` is never part of the sequence; `def` introduces a function definition; `return` returns a value.
9. Python Software Foundation, *The Python Tutorial* (3.13), chapter 8 "Errors and Exceptions". <https://docs.python.org/3.13/tutorial/errors.html>. Supports: how `try` and `except` work; `ZeroDivisionError: division by zero`.
10. Python Software Foundation, *The Python Standard Library* (3.13), "Built-in Functions". <https://docs.python.org/3.13/library/functions.html>. Supports: `compile` raises `SyntaxError` for invalid source; `int` truncates a float towards zero; `len` and `max`.
11. NumPy Developers, *NumPy v2.5 Manual*, `numpy.arange` and "Indexing on ndarrays". <https://numpy.org/doc/2.5/reference/generated/numpy.arange.html> and <https://numpy.org/doc/2.5/user/basics.indexing.html>. Supports: `arange` generates values in the half-open interval from start to stop; indexing with a Boolean array returns the entries at its `True` positions (section "Inequalities").
12. SymPy Development Team, *SymPy 1.14.0 documentation*, "Simplification" and "Solvers". <https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html> and <https://docs.sympy.org/latest/modules/solvers/solvers.html>. Supports: what `expand`, `factor` and `cancel` do; `solve` checks solutions and excludes those that make a denominator zero (sections "Like terms and distribution" and "Fractions and domain restrictions").

13. Python Software Foundation, *The Python Tutorial* (3.13), ["Floating-Point Arithmetic: Issues and Limitations"](https://docs.python.org/3.13/tutorial/floatingpoint.html). Opened 2026-12-08: "Floating-point numbers are represented in computer hardware as base 2 (binary) fractions." Supports the description after `007-12`.
14. Python Software Foundation, *The Python Standard Library* (3.13), ["Built-in Types"](https://docs.python.org/3.13/library/stdtypes.html). Opened 2026-12-08: false values include "zero of any numeric type"; for `and`, "it only evaluates the second argument if the first one is true". Supports warmup conditions and `list(range(...))`.
15. Python Software Foundation, *The Python Language Reference* (3.13), ["Lexical analysis"](https://docs.python.org/3.13/reference/lexical_analysis.html) and ["Assignment expressions"](https://docs.python.org/3.13/reference/expressions.html#assignment-expressions). Opened 2026-12-08: string literals use "matching single quotes" or "double quotes"; an assignment expression acts "while also returning the value". Supports the explanation before `007-19`. The [built-in functions page](https://docs.python.org/3.13/library/functions.html#compile), reopened 2026-12-08, distinguishes "a sequence of statements" from "a single expression" for the two `compile` modes; the [exceptions page](https://docs.python.org/3.13/library/exceptions.html#SyntaxError), opened 2026-12-08, describes the syntax error and its attributes.

16. SymPy Development Team, *SymPy 1.14.0 documentation*, ["Gotchas", Symbols](https://docs.sympy.org/latest/tutorials/intro-tutorial/gotchas.html#symbols). Opened 2026-12-08: `symbols` "creates Symbols out of them. We can then assign these to variable names." Supports the distinction between a Python name's value and the unspecified mathematical number represented by a symbol, after `007-04`.

17. Python Software Foundation, *The Python Standard Library* (3.13), [`math.floor`](https://docs.python.org/3.13/library/math.html#math.floor). Opened 2026-12-09: “the largest integer less than or equal to x”. Supports the budget search's integer upper bound in `007-20` and notebook Step 11.
18. Python Software Foundation, *The Python Standard Library* (3.13), [`TemporaryDirectory`](https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory). Opened 2026-12-09: “The directory can be explicitly cleaned up by calling the `cleanup()` method.” The notebook keeps this object alive for cell reruns and leaves cleanup to normal kernel shutdown.

19. Documentation opened 2026-12-09 for this check: Python 3.13 [fractions](https://docs.python.org/3.13/library/fractions.html), [ranges](https://docs.python.org/3.13/library/stdtypes.html#ranges), [`max`](https://docs.python.org/3.13/library/functions.html#max), [list comprehensions](https://docs.python.org/3.13/tutorial/datastructures.html#list-comprehensions) and [classes](https://docs.python.org/3.13/tutorial/classes.html#random-remarks); NumPy 2.5 [`arange`](https://numpy.org/doc/2.5/reference/generated/numpy.arange.html) and [`sqrt`](https://numpy.org/doc/2.5/reference/generated/numpy.sqrt.html). These support the notebook input contracts, the exact trial conversion, the budget-loop explanation and the brief code-preview definitions. The disposition (local/historical artifact omitted) records the supporting phrases.

The exact error messages shown in this lesson (`invalid decimal literal`, the suggestion to use `==`, `Fraction(1, 0)`) are the output of Python 3.13.5 on the machine where the snippets were run; they are observations of this version, and other versions may word them differently.

**Secondary sources to expand with**

- *Elementary Algebra 2e*, OpenStax (free online; preface at <https://openstax.org/books/elementary-algebra-2e/pages/preface>): chapters 2 and 7 give several hundred graded practice problems on the topics of this lesson, with answers.
- I. M. Gelfand and A. Shen, *Algebra* (first published 1993; catalogue entry found through <https://openlibrary.org/search?q=gelfand+shen+algebra>): short sections that ask why each rule of algebra holds, which suits a reader who wants reasons more than drills.
- Paul Dawkins, *Paul's Online Notes: Algebra* (<https://tutorial.math.lamar.edu/Classes/Alg/SolveLinearEqns.aspx>): worked examples of linear equations, including equations with rational expressions.
- Wikipedia, "Extraneous and missing solutions" (<https://en.wikipedia.org/wiki/Extraneous_and_missing_solutions>): more examples of both failures of the section "Operations that require extra checks", including a solution lost by dividing by x.

**Unverified**

- The description of the Gelfand and Shen book ("asks why each rule holds") is from memory of the book; only its title, first author and year were confirmed online on 2026-12-08.
- The author name "Paul Dawkins" for Paul's Online Notes was not shown on the page that was opened.

[Previous lesson](006_powers_roots_and_scale.md) · [Next lesson](008_functions_coordinates_and_lines.md)
