# Reading mathematical notation and Python expressions

Use this reference when a symbol interrupts your reading. Lessons introduce notation before using it; later topics will extend this file. A formula is a compact sentence. Read it in words before manipulating it.

## First stage notation

| Symbol or form | Read it as | Meaning and example |
| --- | --- | --- |
| `=` | equals | Both expressions have the same value: `3 + 2 = 5` |
| `≠` | does not equal | `3 ≠ 4` |
| `<`, `>` | less than, greater than | `-2 < 1` |
| `≤`, `≥` | less than or equal, greater than or equal | `x ≥ 0` includes zero |
| `≈` | approximately equals | `1/3 ≈ 0.333` |
| `a/b` | a divided by b | A fraction; `b` must be nonzero |
| `ab`, `a × b`, `a · b` | a times b | Ordinary multiplication in the early lessons |
| `a^n` | a to the power n | Repeated multiplication for positive integer `n` |
| `√a` | the square root of a | Nonnegative square root for real `a ≥ 0` |
| `\|a\|` | absolute value of a | Distance from zero: `\|-3\| = 3` |
| `f(x)` | f of x | Output of function `f` for input `x` |
| `(x, y)` | ordered pair x and y | Horizontal coordinate followed by vertical coordinate |
| `x_i` | x sub i | The observation with index `i`; an index is a label |
| `Σ` | sum | Add the indexed values; bounds state which indices to use |
| `n!` | n factorial | For positive integer `n`, product `1 × 2 × ... × n`; define `0! = 1`. Ordinary factorial has nonnegative integer domain |

For example, `Σ from i=1 to n of x_i` means `x_1 + x_2 + ... + x_n`. If `n=3` and the values are 2, 4, 9, the sum is 15. In Python, a list usually uses indices 0 through `n-1`; translate the indexing convention explicitly.

## Numbers and sets

A **set** is a collection considered without order or duplicates. `x ∈ S` means x belongs to set S. Common names are natural numbers (the inclusion of zero varies by author), integers (negative whole numbers, zero, positive whole numbers), rational numbers (ratios of integers with nonzero denominator), and real numbers (points on the continuous number line). This course uses natural numbers including zero and says positive integers when it means 1, 2, 3, and so on.

`∀` means “for every”; `∃` means “there exists.” These symbols appear in the later proof lessons. Quantifiers specify the claim's scope. “There is a working input” is much weaker than “every allowed input works.”

## Python is a different language

| Mathematics | Python | Important distinction |
| --- | --- | --- |
| Equality | `a == b` | Python `a = b` assigns a value to a name |
| Multiplication | `a * b` | Python requires the operator; `2x` is invalid |
| Power | `a ** n` | `^` is a different Python operator |
| Square root | `math.sqrt(a)` | Import the `math` module first |
| Absolute value | `abs(a)` | A function call |
| A fraction | `Fraction(a, b)` | First use `from fractions import Fraction`; this form takes integer `a` and nonzero integer `b`. `a / b` on integers produces a float |
| Chained inequality | `0 <= x < 1` | Both comparisons must hold |

An **expression** produces a value. A **statement** performs an action such as assignment or branching. A **function call** passes input values to a named operation and receives a result. A **type** describes a kind of value and its supported operations.

## Units and shapes

Write `4 seconds` or `4 s`, not an unexplained `4`, when measuring time. `8 records / 2 s` has units records per second. A formula adding seconds to records is not meaningful without an explicitly defined conversion.

Later, arrays and tensors will have **shapes**, ordered lists of dimension sizes. A table of 3 examples with 2 measurements each has shape `(3, 2)`. Shape and unit checks catch different mistakes. Neither proves that the data or experiment is valid.
