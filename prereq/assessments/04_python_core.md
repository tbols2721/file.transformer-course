# Python foundations assessment: values, state, contracts, and data

This assessment covers lessons 031–036. It checks whether you can predict behavior, write small operations, explain their assumptions, and reject invalid inputs. It does not establish mastery of advanced classes, iterator protocols, numerical arrays, command-line application design, or profiling.

First work without executing code or reading the solutions. Record your predicted outputs and explanations. Then run the examples in the course's Python 3.14 environment, compare the results, and explain every disagreement. For written functions, state the contract before implementing it. A passing test supplies evidence about its cases and properties; it does not by itself prove a universal claim or validate the measurements being processed.

## 1. Trace names and returned values

Predict every line and explain which statements recompute an expression.

```python
x = 2
y = x + 5
x = 8

def shift(value):
    value += 1
    return value

print(x, y)
print(shift(x))
print(x)
```

Explain why the parameter name value does not change x. Would the same “caller remains unchanged” conclusion automatically hold if the function appended an item to a supplied list?

## 2. Separate type, value, and truth

For each expression, state its result and what question it asks: `"4" + "2"`, `4 + 2`, `4 / 2`, `True == 1`, `type(True) is int`, `bool("0")`, and `None == 0`.

A record-count API requires a nonnegative integer and explicitly excludes bool. Explain why testing only `count >= 0` is insufficient. Translate the complete condition into Python, ordering the checks so arbitrary text is rejected without an invalid numeric comparison.

## 3. Quotients and grouping

Compute −11 divided by four using Python's `//` and `%`. Verify the reconstruction identity. Compare that quotient with `int(-11 / 4)` and explain the difference.

Translate “the square of the mean of a and b” and “the mean of their squares” into distinct Python expressions. Use a=−2,b=4 to demonstrate that they differ. State the role of parentheses rather than merely naming an operator-precedence rule.

## 4. Trace a conditional accumulation

Predict the output. State an invariant at the end of each iteration and explain the empty-input case.

```python
total = 0
count = 0
for value in (0, 4, -2, 3):
    if value <= 0:
        continue
    total += value
    count += 1
print(total, count)
```

Does the code reject negative values, or exclude them? Explain why that distinction matters in a scientific data pipeline. Under what condition would calculating `total / count` be permitted?

## 5. Justify a while loop

A batching loop starts with remaining=n and repeatedly subtracts `min(size, remaining)` while remaining is positive. Both n and size are integers, with n≥0 and size>0.

State an invariant connecting remaining and processed. Give a termination measure. Explain separately what changes at n=0, size=0, and size<0. Do not use “it obviously finishes” as the termination argument.

## 6. Draw aliasing and copying

Predict the three outputs. Draw which outer and inner objects are shared.

```python
rows = [[1, 2], [3, 4]]
copy_rows = rows.copy()
copy_rows[0][1] = 9
copy_rows.append([5, 6])
print(rows)
print(copy_rows)
print(rows is copy_rows, rows[0] is copy_rows[0])
```

Construct a three-row, two-column grid whose rows can be mutated independently. Explain why `[[0, 0]] * 3` fails that requirement. For a flat list of integers, when is a shallow copy sufficient?

## 7. Choose containers and preserve meaning

Choose suitable containers for: an ordered sequence of measurements where repetitions count; the set of record IDs already seen; a map from unique ID to one validated record; and a fixed ordered pair `(width,height)`.

What does dictionary membership test? How does `record.get("duration", 0)` obscure the difference between missing duration and a measured zero? Why is sorting a set for display different from claiming the set itself has a first element?

## 8. Write a pure transformation with a contract

Write `square_counts(values)` accepting a list of nonnegative integers, excluding bool. It must return a new list of their squares, preserve the input, allow the empty list, and raise ValueError for a wrong container type or invalid element. Do not accept a numeric string by silently converting it.

Give ordinary, empty, wrong-type, negative, and Boolean test cases. State what properties prove nonmutation for this flat integer-list contract and what would need reconsideration for nested mutable elements.

## 9. Repair a mutable default

A function is defined as `def remember(value, history=[]):`, appends value to history, and returns history. Explain what two calls `remember("a")` and `remember("b")` return when each is printed immediately after the call.

Repair the definition using None so omitted history starts fresh. Then decide explicitly whether a caller-supplied list is mutated. State how your implementation would change if the contract promised to preserve that supplied list too.

## 10. Build meaningful tests

Write a unittest suite for square_counts. Include an independently expected ordinary result, the empty case, invalid inputs, and input preservation. Explain what each test catches. Ensure the test method count is nonzero and known.

Would comparing the result with another comprehension containing the same formula be an independent oracle? Explain how a mistaken cube operation might survive an insufficient fixture. Do not rely on bare assert statements to enforce external-input validation.

## 11. Handle failure while preserving state

A numerical checker temporarily replaces `parameters[0]`, evaluates a function that can raise ValueError, and then should restore the original value. Describe the required try/finally structure. Where should reporting an expected failure occur so restoration still happens?

Why is an except block that substitutes zero for any exception a poor repair? Distinguish reporting a failure, repairing state, and proving that a numerical derivative is correct.

## 12. Explain imports and execution

Compare `import math`, `from math import sqrt`, and `import math as m`. Explain which expression calls square root in each case. State why naming your file `math.py` can be confusing and why a reusable script's main call should sit under its main guard.

Does a type annotation such as `duration: float` check that a value is finite or measured in seconds? Name the additional mechanisms required.

## 13. Read files without changing the source

Write a function `read_ids(path)` for a UTF-8 CSV whose sole header is exactly `record_id`. Require at least one data row; reject missing or extra fields, empty IDs, surrounding whitespace, and duplicates. Return the IDs in file order without modifying the source. Use csv rather than splitting at commas.

Demonstrate it with files created inside TemporaryDirectory. Include one valid file, one duplicate-ID file, and one empty-data file. State that record numbering is logical CSV-record numbering if fields can contain newlines.

## 14. Validate after parsing

A JSON contract requires exactly the keys `schema` and `durations`; schema must have exact type int with value one; durations must be a nonempty list of finite nonnegative int or float values, excluding bool.

Classify these independent payloads: `{"schema":1,"durations":[0,2.5]}`, `{"schema":true,"durations":[1]}`, `{"schema":1,"durations":[true]}`, and `{"schema":1,"durations":[]}`. Also explain why duplicate object names and a numeric token `1e999` need deliberate handling. What can `allow_nan=False` guarantee when writing, and what does it not validate when reading someone else's file?

## 15. Interpret the evidence honestly

A program loads a file, prints an average, and exits without a traceback. Its test report says zero failures, zero errors, and zero executed tests. A separate checksum matches the expected source file. Which claims are established, and which are not?

List the provenance needed to reproduce a measurement summary. Distinguish reproducing the same computation from establishing instrument accuracy, data representativeness, or valid generalization to a population.

## Readiness criterion

Advance when you can explain the name/object distinction, trace branch and loop boundaries, preserve or intentionally mutate collections, implement a stated contract, and distinguish parsing from validation. Correct any failed prediction before adding more syntax. A completed assessment is evidence about these foundations; the broader Python and research sequences remain further work.

[Worked solutions](04_python_core_solutions.md) · [Python foundations](../lessons/04_python/031_values_names_and_types.md) · [Course map](../COURSE_MAP.md)
