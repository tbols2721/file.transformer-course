# Speaking and thinking in mathematics and Python

> **In this repository (note of 2026-12-09).** One sentence below, in the part about names and lists, promises
> "later memory management lessons" that compare Python's names with C pointers. Those lessons were planned by
> the author and are not part of this course. What this course does teach on the subject: lesson 033 (collections
> and copying), lesson 061 (how an array is stored) and lesson 064 (NumPy's types and ownership rules).

Learning the language means recognizing what a statement refers to, what it permits you to do, and what evidence would establish it. This guide gives you a repeatable way to read a formula or a program without reducing it to memorized symbol manipulation. Use the first sections alongside lesson 001. The later Python examples are fully explained previews; they do not postpone the mathematics sequence.

## Meaning words notation and code

Start with a concrete quantity. “There are three items in each of four boxes” describes objects and equal groups. Say the operation: “Multiply four groups by three items per group.” Write `4 × 3 = 12` items. Then implement the expression as `4 * 3` in Python.

These are connected representations, but they are not interchangeable without interpretation. A Python integer such as 12 does not carry an items unit. Your code or data schema must preserve that meaning. If three is a price rather than an item count, the same arithmetic has a different interpretation.

For every formula, ask what each object is, which operation acts on it, what inputs are allowed, what the output means, and which assumption makes the operation valid. Then ask whether you are calculating a value, stating a relationship, proving a claim, or describing an observation.

## Syntax and semantics

**Syntax** is the structure a language permits. **Semantics** is its meaning. `2 + 3 * 4` is valid Python syntax. Its arithmetic meaning follows the grouping rules and gives fourteen. `(2 + 3) * 4` is also valid but means something different and gives twenty.

A syntactically valid calculation can still represent the wrong question. `correct_a / count_a + correct_b / count_b` adds two group rates; it does not compute pooled accuracy. The intended meaning determines the appropriate expression. Debugging therefore includes both “Can the language execute this?” and “Does it calculate the quantity I meant?”

Mathematical notation also has syntax and conventions. `f(x)` means function application in ordinary function notation; `3(x + 1)` means multiplication. Context tells you what the symbols denote. Python does not allow you to omit multiplication in `3 * (x + 1)`.

## Expressions relations and claims

An **expression** denotes a value once its required inputs are given. `3x + 2` is an expression. An **equation** states equality: `3x + 2 = 11`. A **solution** is an allowed input that makes it true. An **identity** holds for every input in its stated domain, such as `3(x + 2) = 3x + 6` for real x.

The difference concerns scope. Checking x equal to three establishes a selected case of an equation or identity. A derivation using arithmetic laws can establish an identity for its whole domain. A single counterexample disproves a claim that says every input works.

Read an equality as “the expression on the left has the same value as the expression on the right.” Avoid using equals to mean “and then I did this.” If a computation changes from 10 to 5 by division, write `10 / 2 = 5`; do not write `10 = 5` to describe the next step.

An **assumption** states a condition being used. A **definition** assigns meaning to a term. A **theorem** is a claim proved under stated conditions. An **observation** records a measured or computed outcome. A **hypothesis** is a claim to investigate. A model that fits two timings is an observation about that fit; it does not prove a theorem about every workload.

## Reading formulas aloud

| Notation | Spoken reading | Semantic reading |
| --- | --- | --- |
| `a/b` | a divided by b, or a over b | Divide a by nonzero b |
| `a^2` | a squared | Multiply a by itself |
| `a^(-2)` | a to the negative second power | Take the reciprocal of a squared, with a nonzero |
| `\|a - b\|` | the absolute value of the quantity a minus b | Distance between the two real values |
| `f(x)` | f of x | Output of f at the allowed input x |
| `x ≤ 3` | x is less than or equal to three | Include every allowed value at or below three |
| `Σ x_i` | the sum of x sub i over the stated indices | Add the indexed values using the stated bounds |

Pronounce parentheses when a grouping could be misunderstood: “the quantity a plus b, divided by c” refers to `(a + b)/c`. “a plus b divided by c” ordinarily refers to `a + b/c`. If you are dictating code, say the literal grouping explicitly.

The subscript i in `x_i` labels an observation. It is not the imaginary unit or multiplication unless the context defines it that way. Symbols do not have universal meanings independent of a definition. Later chapters will teach their notation before using it in a derivation.

## Mathematical variables and Python names

In the equation `y = 2x + 1`, x and y are quantities constrained by a relationship. In a Python assignment, the right side is evaluated now and its result is assigned to a name. Changing x later does not automatically recalculate a previous assignment to y. Python's [assignment specification](https://docs.python.org/3.14/reference/simple_stmts.html#assignment-statements) describes that binding behavior.

```python
x = 3
y = 2 * x + 1
x = 10
print(x)
print(y)
```

The output is 10 and 7. At the second line, x had value three, so the calculated result was seven. The third line rebinds x to ten. It does not establish a reactive spreadsheet formula for y.

| Step | Name x refers to value | Name y refers to value |
| --- | --- | --- |
| After `x = 3` | 3 | Not yet assigned |
| After `y = 2 * x + 1` | 3 | 7 |
| After `x = 10` | 10 | 7 |

Say “assign three to x” or “bind the name x to the value three.” Say “compare x with three” for `x == 3`. Python `=` performs assignment; `==` compares values. A program has an execution order and changing state. A mathematical equation expresses a relationship under its domain and assumptions.

## Values types objects and names

A **value** is the information represented, such as the number three or the text `"three"`. A **type** determines supported behavior. Integer three and the string `"3"` have different types even though their printed forms may look similar. An **object** is the Python entity that has identity, type, and value. A **name** can refer to an object. See the [Python data model](https://docs.python.org/3.14/reference/datamodel.html#objects-values-and-types).

For early arithmetic, the mental model “a name refers to a value” is enough. When several names refer to one changeable object, the identity distinction becomes essential. Do not assume every assignment copies the referred data.

An **immutable** object cannot be changed in place; an integer is an example. A **mutable** object can change; a Python list is an example. A list is an ordered collection written with square brackets. A **method** is an operation called through an object, such as the list operation in `b.append(3)`. The method `append` adds an element to that same list.

```python
a = [1, 2]
b = a
b.append(3)
print(a)
print(b)
```

Both outputs are `[1, 2, 3]`. Assignment to b made another name refer to the same list; it did not copy the list. The operation changed the list, which both names can observe. **Rebinding** changes what a name refers to. **Mutation** changes an existing object. Later memory management lessons will compare this model with C pointers and allocation, without pretending they have identical ownership rules.

## Equality identity and truth values

For ordinary built in numeric values and lists in these examples, `==` compares values. `is` asks whether two references identify the same object. Two independently constructed lists can compare equal without being identical:

```python
a = [1, 2]
b = [1, 2]
print(a == b)
print(a is b)
```

The results are `True` and `False`. Use value comparison for an arithmetic result. Do not use `is` as a substitute for numeric equality. Later array libraries have their own comparison semantics, which the scientific Python lessons must explain separately.

A **Boolean** value is `True` or `False`. Python also interprets objects in conditions through their truth value: numeric zero and empty containers are false, while nonempty text such as `"0"` is true. The function `bool(value)` converts a value to its Boolean truth value. `None` conventionally represents an absent value and is distinct from numeric zero. See [truth value testing](https://docs.python.org/3.14/library/stdtypes.html#truth-value-testing).

```python
print(bool(0))
print(bool("0"))
print(None == 0)
```

The results are `False`, `True`, and `False`. Say “no answer supplied” for a worksheet's `None`; say “the answer is zero” for a numeric zero. These different meanings need different checks.

## Functions parameters arguments and effects

The formula `f(x) = 2x + 1` can be implemented by a Python function definition. `def` introduces the definition; the indented `return` specifies the value given back when it is called. x is a **parameter**, a local name describing an input. Three in the call `f(3)` is an **argument**, the supplied input value.

```python
def f(x):
    return 2 * x + 1

result = f(3)
print(result)
```

The result is seven. Define, call, return, and display are separate actions. A return value is not the same thing as printed text. An **effect** is an observable action such as changing a list or writing a file. This example's f depends only on its numerical argument; other Python functions can depend on external state or produce effects. The [function definition reference](https://docs.python.org/3.14/reference/compound_stmts.html#function-definitions) describes how definitions and calls create this behavior.

## Thinking in domains units and representations

For every operation, identify its **contract**, the conditions for its intended use. Dividing success count by trial count requires a nonzero denominator, and an accuracy interpretation requires valid counts. Taking a real square root requires a nonnegative input. A count of records is an integer even if an algebraic expression can produce fractions.

Distinguish the intended mathematical number from its representation. `Fraction(1, 10)` denotes an exact rational tenth in Python; an ordinary float literal `0.1` uses a binary floating point representation. A type name does not supply physical units, and exact arithmetic does not remove measurement uncertainty.

Later tensor work will add shapes and indexing conventions. “A batch of n examples with d features” is a semantic statement. Shape `(n, d)` is its array representation. A dimensionally valid multiplication can still use the wrong examples or a leaked target. Type, shape, unit, and scientific meaning checks solve different problems.

## Practice precision in speech

Repair “the model is better” into a statement such as “On this held out set of 100 questions, correct answers increased from 60 to 75, a fifteen percentage point difference.” Statistical uncertainty and selection effects will be added when their methods are taught. Precision includes acknowledging what has not been established.

Repair “move the three across the equals sign” into “subtract three from both sides, which preserves the solution set.” Repair “x equals ten now, so y updates” into “rebinding x does not rerun the earlier expression assigned to y.” Repair “the code works” into “the displayed examples and specified boundary cases passed; these other inputs remain unchecked.”

For a new concept, give a small example, read it aloud, define the terms, translate it into notation or code, and identify one failure case. Use [the language assessment](../assessments/01_language.md) to practice. Each lesson's language section should make this a routine part of learning rather than an optional glossary exercise.
