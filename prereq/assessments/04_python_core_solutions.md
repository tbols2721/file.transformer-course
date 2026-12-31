# Worked solutions: Python foundations assessment

Use these after writing predictions and attempting the implementations. Each Python block is independent. The examples supply deterministic outputs, and file demonstrations create all their data inside temporary directories. These solutions establish the stated contracts and selected checks, not the completion of the advanced Python curriculum.

## 1. Names and return values

The outputs are `8 7`, `9`, and `8`. y was computed when x was two. Changing x does not rerun that expression. Calling shift binds its local value parameter to the supplied integer, calculates nine, and returns it. The caller's x remains bound to eight. A function that appends to a supplied list can change the caller-visible object because passing it does not automatically copy it.

## 2. Types and truth

The results are text `"42"`, integer six, float `2.0`, True, False, True, and False. Concatenation differs from numeric addition; numeric equality differs from exact type identity; nonempty text is true regardless of its apparent numeral; absence differs from zero.

Use `type(count) is int and count >= 0` for the stated strict count contract. With arbitrary text, the first condition is false, so and does not attempt the numeric comparison. A rejection-oriented check is `if type(count) is not int or count < 0:` followed by a raised exception. The choice to exclude bool is part of this API's meaning.

## 3. Division and grouping

The quotient is −3 and the remainder one: `-11 = 4 * (-3) + 1`. Floor division rounds toward negative infinity. `int(-11 / 4)` gives −2 because int truncates the fractional part toward zero; it answers a different question.

The square of the mean is `((a + b) / 2)**2`, giving one for −2 and four. The mean of squares is `(a**2 + b**2) / 2`, giving ten. The first square acts on a whole averaged expression; the second squares each value before adding. Their difference is mathematical, not a display convention.

## 4. Conditional accumulation

The result is `7 2`. After each iteration, total is the sum of strictly positive values in the processed prefix and count is their number. The prefixes give `(0,0)`, `(4,1)`, `(4,1)`, and `(7,2)`. Empty input gives two zeros because initialization already represents the empty prefix.

The program excludes nonpositive values; it does not report negative input as invalid. Such an exclusion policy can change a dataset's represented population. Division is permitted only when count is positive, or after another explicitly defined empty-selection policy has handled zero.

## 5. Invariant and termination

Use `remaining + processed == n`, with both counts nonnegative. At each iteration, take is positive and at most remaining, so transferring take from remaining to processed preserves the sum. Remaining strictly decreases through nonnegative integers and therefore eventually reaches zero.

At n=0, the body runs zero times, as intended. With size zero and positive n, take is zero and the state never progresses. With negative size, take is negative, so remaining increases and processed becomes invalid. The invariant's equation alone can still hold while its nonnegativity and termination requirements fail. This shows why an invariant must state its whole claim.

## 6. Shared rows

Outputs are `[[1, 9], [3, 4]]`, `[[1, 9], [3, 4], [5, 6]]`, and `False True`. The shallow copy is a distinct outer list, but its first two rows are shared with rows. Inner assignment therefore appears through both outer objects, whereas appending a third row changes only the copy's outer membership.

`[[0, 0] for unused in range(3)]` evaluates a new row list three times. `[[0,0]] * 3` repeats the same row reference. A shallow copy is sufficient when independence of outer membership and positions is all that is required and the shared elements are immutable integers. Nested mutable contents require a more specific copying policy.

## 7. Container selection

Use a list for the ordered measurements, a set for IDs already seen, a dictionary for ID-to-record associations, and a tuple for the fixed ordered pair. These choices preserve different information: a set discards multiplicity and order; a dictionary imposes a unique key association; a tuple fixes its own element references.

Dictionary membership tests keys. A get call with default zero returns zero both for absence and for a present zero, so use membership when the distinction matters. Sorting a set produces a separate ordered list; it does not add positional semantics to the original set.

## 8. Pure transformation and its domain

This implementation accepts only the requested container and element types. It creates a new list and never assigns into the input. Invalid elements raise ValueError instead of being converted or omitted.

```python
def square_counts(values):
    if type(values) is not list:
        raise ValueError("expected a list")
    result = []
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer counts")
        result.append(value**2)
    return result

data = [0, 2, 3]
answer = square_counts(data)
print(answer)
print(data, answer is data)
print(square_counts([]))
for invalid in ((1, 2), ["2"], [-1], [True]):
    try:
        square_counts(invalid)
    except ValueError:
        print("rejected")
```

Expect `[0, 4, 9]`, `[0, 2, 3] False`, `[]`, and four lines each containing `rejected`. The output identity check establishes that this returned outer list is distinct. Comparing the original contents before and after checks preservation for this fixture. Reasoning over the loop shows that the function reads input integers, appends computed integers only to result, and does not mutate values. For nested mutable elements, neither this contract nor its simple integer reasoning would apply.

## 9. Default values

The immediately printed results are `['a']` and `['a', 'b']` because the default list is created once when the definition executes. Use `history=None`, then create `history = []` inside the function when history is None.

If a supplied list may be mutated, append directly after that test and document the effect. If the contract promises to preserve the supplied outer list, create a new list with `history.copy()` in the non-None case before appending. For this flat text history, immutable strings can be shared safely. The None default alone does not guarantee nonmutation of explicitly supplied objects.

## 10. Meaningful checks

The following suite uses the hand-computed result `[0,4,9]`, making cubes fail at two and three. A fixture containing only zero and one would fail to distinguish squaring from cubing. The suite also checks an empty result, the stated rejection policy, preservation, and distinct output identity.

```python
import unittest

def square_counts(values):
    if type(values) is not list:
        raise ValueError("expected a list")
    result = []
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer counts")
        result.append(value**2)
    return result

class SquareTests(unittest.TestCase):
    def test_hand_result(self):
        self.assertEqual(square_counts([0, 2, 3]), [0, 4, 9])

    def test_empty(self):
        self.assertEqual(square_counts([]), [])

    def test_rejections(self):
        for invalid in ((1, 2), ["2"], [-1], [True]):
            with self.assertRaises(ValueError):
                square_counts(invalid)

    def test_preservation(self):
        source = [2, 3]
        result = square_counts(source)
        self.assertEqual(source, [2, 3])
        self.assertIsNot(result, source)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(SquareTests)
result = unittest.TestResult()
suite.run(result)
print(result.testsRun)
print(len(result.failures), len(result.errors))
print(result.wasSuccessful())
```

Expect `4`, `0 0`, and `True`. `assertIsNot` verifies distinct object identity. This assertion method is the test-framework counterpart of an `is not` comparison. The selected cases and loop reasoning support different parts of the assessment; four passing methods alone are not a proof over every possible Python object or execution environment.

## 11. Restoration and failure reporting

Save the original parameter value before the try. Perform the perturbation and evaluation in the try body, and restore the saved value in finally. An outer handler can report the expected ValueError after restoration. The cleanup operation should not return a replacement result that suppresses the exception.

Substituting zero can make a failed evaluation look like a valid loss or derivative, contaminating later comparisons. Reporting preserves the evidence of failure; restoring repairs the temporarily altered state; neither operation establishes that the derivative formula is correct. That needs independent mathematical and numerical checks at specified inputs.

## 12. Imports and annotations

The calls are `math.sqrt(9)`, `sqrt(9)`, and `m.sqrt(9)` respectively. The import statements bind different names. A local file named math.py may be imported instead of the intended standard-library module, depending on search context. A main guard prevents the reusable module's directly executed workflow from automatically running when its definitions are imported.

A float annotation does not enforce type, finiteness, or seconds. Runtime schema checks must enforce accepted types and finite ranges; a data contract and provenance must establish units. Renaming a variable to duration_seconds does not independently establish the measurement unit either.

## 13. CSV validation in a disposable directory

This function checks the header before interpreting rows, rejects malformed field counts, and validates identity before appending. It preserves the input file and returns IDs in source order. Its contract rejects an empty data section; it does not quietly produce an empty accepted dataset.

```python
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

def read_ids(path):
    identifiers = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["record_id"]:
            raise ValueError("unexpected header")
        for row in reader:
            if None in row or row["record_id"] is None:
                raise ValueError("wrong field count")
            identifier = row["record_id"]
            if not identifier or identifier.strip() != identifier:
                raise ValueError("invalid ID")
            if identifier in seen:
                raise ValueError("duplicate ID")
            seen.add(identifier)
            identifiers.append(identifier)
    if not identifiers:
        raise ValueError("no IDs")
    return identifiers

with TemporaryDirectory() as directory:
    root = Path(directory)
    fixtures = (
        ("valid.csv", ["r2", "r1"]),
        ("duplicate.csv", ["r1", "r1"]),
        ("empty.csv", []),
    )
    for name, identifiers in fixtures:
        path = root / name
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_id"])
            for identifier in identifiers:
                writer.writerow([identifier])
        before = path.read_bytes()
        try:
            print(read_ids(path))
        except ValueError:
            print("rejected", name)
        print(path.read_bytes() == before)
```

Expect `['r2', 'r1']`, `True`, `rejected duplicate.csv`, `True`, `rejected empty.csv`, and `True`. `read_bytes()` obtains the file's bytes; comparing them before and after verifies preservation for these fixtures. Source order is retained rather than silently sorted. To extend diagnostics with record numbers, enumerate parsed records and label them as logical CSV records; quoted newlines mean these numbers need not match physical line numbers.

The three executed fixtures illustrate normal operation and two rejection cases. Further tests should independently cover malformed headers, extra fields, missing fields, whitespace, and an explicitly empty quoted ID. An ordinary blank line may be skipped by the CSV reader; if physical blank lines must themselves be rejected, that is an additional format policy requiring corresponding handling and tests.

## 14. JSON schema decisions

The first payload is valid under the stated schema. The second has a Boolean version, the third a Boolean duration, and the fourth an empty duration list; all three are rejected. Numeric equality to one cannot establish an exact-type requirement.

Duplicate object names can be collapsed by the default decoder before an ordinary dictionary-level validator sees them. A duplicate-rejecting object_pairs_hook can preserve that evidence and reject it during decoding. A token `1e999` can become positive infinity, so schema validation must check floating-point finiteness even when nonstandard NaN/Infinity constants are separately rejected.

When writing with allow_nan=False, the serializer rejects nonfinite floating-point constants instead of emitting its nonstandard representations. That option does not validate someone else's input file, reject duplicate input keys, check schema versions, or establish measurement units. Reader hooks and a post-parse schema perform those distinct tasks.

## 15. Scope of the evidence

The program printed a result and no traceback was observed. Successful process completion also requires checking the exit status: for example, SystemExit(1) can terminate with a failing status and no traceback. The checksum matches the reference bytes, subject to the checksum method's limitations. The test report establishes that no tests ran, so zero failures is not evidence that the intended behaviors were checked. None of these facts by itself proves the average used valid inputs, the correct denominator, the correct units, or a representative sample.

Record input bytes or a retained source version with checksum, encoding, schema version, units, validation and exclusion rules, retained/excluded counts, code revision, runtime and dependency versions, configuration, and relevant processing order. For stochastic work, record the random procedure and required state too. Reproducing an erroneous computation can yield exactly the same result; instrument validity, sampling validity, and population claims need their own evidence.

[Assessment](04_python_core.md) · [Python foundations](../lessons/04_python/031_values_names_and_types.md) · [Course map](../COURSE_MAP.md)
