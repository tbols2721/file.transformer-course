# Scientific Python assessment: iteration, objects, and exact arrays

## Prerequisites and instructions

Complete [059 Iterators and batching](../lessons/07_scientific_python/059_iterators_generators_and_batching.md), [060 Classes and object contracts](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md), [061 Array storage](../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), and [062 Array derivatives](../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md). Python 031–036, linear algebra through 030, and calculus through 046 supply the earlier prerequisites. Read the [exact-array project guide](../projects/05_array_algebra/README.md) and [protocol](../projects/05_array_algebra/PROTOCOL.md).

Attempt these sixteen multipart problems before reading the [worked solutions](07_scientific_python_solutions.md). State contracts, shapes, ownership, and the point in execution where each error occurs. Preserve exact fractions. All array calculations concern finite real logical entries; no NumPy package, GPU, timing experiment, or random sampling is required.

The fenced text specimens below are complete Python programs supplied as **trace questions**. Predict their output and effects first; they are not pseudocode. The solutions explain their traces. An exception message's incidental wording is not part of an answer unless requested. For project operations, use the project's exact API rather than assuming another library's behavior.

## Iteration and object contracts

### 1. One source, two traversals, and one shared cursor

Predict every output line of this program and explain the state after the break. Which objects share progress, and which merely share underlying values?

```python
events = []

def produce():
    for value in (3, 6, 9):
        events.append(value)
        yield value + 1

stream = produce()
alias = iter(stream)
print(events)
print(next(alias))
for value in stream:
    print("loop", value)
    break
print(events)
print(list(alias))
print(next(stream, "finished"))
print(list(produce()))
print(events)
```

Would replacing `alias = iter(stream)` with another call to produce create the same relationship? Explain what changes if a valid yielded value is itself the chosen default string: can a next call's return value alone then prove exhaustion?

### 2. Strict pairing detects a failure after partial work

Predict the trace and both iterators' remaining contents. Explain which input values were already consumed when the mismatch was reported.

```python
left = iter([4, 8, 12])
right = iter([1, 2])
paired = zip(left, right, strict=True)
used = []
print("created")
try:
    for x, y in paired:
        used.append(x + y)
except ValueError:
    print("length failure")
print(used)
print(list(left), list(right))
```

Now suppose a consumer stops after the first pair. Has it established equal lengths? If those used values had already been written to an external record, would strict zip roll back that record? Give separate strategies for known finite sequences and for a stream whose eventual length is unknown.

### 3. Batching order, counts, and failure boundaries

Use lesson059's batches contract: eager size/callable/iterability checks, lazy item transformation, complete tuples followed by a final nonempty short tuple, and no rollback on item failure.

For source values 0 through ten, batch size four, and T(x)=x−1, give every batch. Derive the count from division with remainder. State an invariant at a precise execution boundary that proves order and absence of duplicates for successful finite consumption.

Separately, use source values 0 through seven, size three, and a transform that returns its input except that it raises ValueError on five. Which batches can have been yielded? Which values are retained only in an unfinished batch when the error occurs? If the caller still holds the source iterator, what remains in that iterator? Explain why the helper's generator cannot simply resume as if the error had not happened.

### 4. Eager checks and a lazy body are different promises

Examine this complete trace specimen:

```python
def delayed_batches(values, size):
    if type(size) is not int or size <= 0:
        raise ValueError("invalid size")
    pending = []
    for value in values:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)

bad = delayed_batches([7], 0)
print("returned")
try:
    next(bad)
except ValueError:
    print("rejected")
```

Explain its timing, then write a corrected public wrapper using a separate generator helper so invalid size and a noniterable source fail at the public call. A callable check on an optional transform can also be eager: explain why this cannot prove that the transform accepts one argument or succeeds on every item. For an infinite productive source and size five, state how to obtain only two batches and how much batching-buffer storage is needed, excluding the source, item payloads, and stored outputs.

### 5. Shared attributes, shadowing, and bound methods

Trace every printed value. Draw the shared class list separately from instance attributes and explain which instance the saved method targets.

```python
class Ledger:
    unit = "items"
    history = []

    def __init__(self, name):
        self.name = name

    def add(self, value):
        self.history.append((self.name, value))

a = Ledger("A")
b = Ledger("B")
saved = a.add
a = b
saved(2)
b.add(5)
print(Ledger.history)
b.history = []
b.add(7)
print(Ledger.history, b.history)
b.unit = "local"
Ledger.unit = "records"
print(b.unit, Ledger.unit)
```

Repair the class so each newly constructed ledger has its own history. Would that repair itself establish that observations have valid numeric types, or undo the alias created by `a = b`?

### 6. Build a mathematical invariant into an owned object

Implement an ordinary class BalancedTriple. It accepts a plain list or tuple containing exactly three plain integers, excludes bool, and requires their sum to be zero. The constructor and replace(values) method must use the same validation. Store an owned immutable tuple and expose it through values(). A rejected replacement must preserve the previous state. No class-level mutable data or numerical package is needed.

Trace construction from source `[2,-3,1]`, changing source[0] to99 afterward, retaining an old values() result, and then successfully replacing the object with `[4,-4,0]`. Classify replacement candidates `[True,-1,0]`, `[1,2,-2]`, and `(0,0)` separately. Explain precisely which ownership guarantee follows from admitting only immutable integers, and why the underscore convention alone cannot enforce the invariant.

### 7. Equality must preserve the represented meaning

A proposed TaggedCount stores a nonnegative integer count and a unit string. Its comparison method treats two TaggedCount objects as equal whenever their counts agree, ignoring units. Thus objects representing four bytes and four records compare equal.

Explain why that rule is an unsuitable value model here, even though it could be a transitive mathematical relation on counts. Specify a corrected equality rule, including its response to unrelated operand types. Contrast a direct __eq__ call returning NotImplemented with the result of the complete == protocol. State what an informative repr should include.

If the API allows replacing the count, should the class acquire a hash merely because equality was implemented? Explain the intended policy. Finally, show with three numbers why “within absolute tolerance 1/2” is not transitive and should not silently replace ordinary object equality.

### 8. A reusable source is part of an object's contract

An object stores `self.cursor = iter(values)` at initialization. Its read_all method returns `tuple(self.cursor)`. A caller supplies `[2,5,8]` and expects two calls to read_all to return the same complete record.

Predict the actual two results. Give two repairs with distinct contracts: one stores an immutable snapshot of a finite list/tuple; the other stores a zero-argument callable that creates a fresh iterator for each call. Explain why the second repair alone does not guarantee the same data on both passes. Does either specified construction need to consume an endless source? What changes if the snapshot constructor is broadened to call tuple on any iterable? Which read_all attempt cannot finish on an endless source?

Design a test that distinguishes an independent fresh traversal from two aliases of one cursor. Identify why checking only the first returned value would be insufficient, and why an object's class name does not establish its repeatability contract.

## Indexed arrays and reverse derivatives

### 9. Mixed-radix indexing and units

For shape `(3,2,5)`, derive canonical row-major element strides, the entry count, the offset of index `(2,1,4)`, and the index represented by flat offset23. Explain uniqueness using division with remainder.

For a separate fixed-width buffer with two-byte entries and base byte address2048, find the byte address of offset23. State why this calculation does not describe the exact-array project's Fraction-tuple storage.

Compare the entry counts and legal indices of shapes `()`, `(1,1)`, and `(3,0,5)`. Give canonical strides for the last shape and explain why those strides do not make decoding offset zero permissible.

### 10. A view, its transpose, and a materializing reshape

Use the exact project's record `(shape,strides,offset,buffer)`, with a rational buffer containing integers0 through nine. Consider shape `(2,3)`, strides `(5,1)`, and offset two.

Prove storage bounds are valid, list its logical rows, and decide whether its row-major traversal is contiguous. Transpose it: give the shape, strides, offset, logical values, and buffer-sharing relationship. Reshape that transpose to `(2,3)` using the project's policy; give the new rows and explain why that policy does not restore the original rows.

Would shape `(2,3)`, strides `(5,2)`, and offset two fit the same buffer? Are negative strides accepted by this project? If the original rational buffer was constructed from a caller's list, can editing that list later alter this immutable record? Distinguish these project rules from a general mutable numerical-array library.

### 11. Broadcasting is an index map, and its reverse is a sum

Combine shapes `(3,1,2)`, `(4,2)`, and `(1,4,1)`. Then focus on a source of shape `(4,1)` broadcast to that common target. Give the source index used by target index `(2,3,1)` and the number of target positions using each source entry.

Let the upstream array be `Gᵢⱼₖ=1+8i+2j+k`. Compute the source pullback and its exact shape, then compute the pullback for a scalar broadcast to the same target. Verify the broadcast adjoint identity using source values `(1,-1,2,0)` in row-major order.

If the source `(4,1)` is instead broadcast to `(0,4,2)`, what is the source gradient? Explain using empty fibers, not by assigning an empty array to every backward result. Also decide whether lengths zero and one combine to zero or one, and whether zero and two are compatible.

### 12. Reduction axes, denominators, and empty results

Let X have shape `(2,3,2)` and entries `Xᵢⱼₖ=6i+2j+k`. Reduce axes zero and two. Give sum and mean values, shapes with and without keepdims, and the mean denominator. With upstream sensitivity `[2,-1,3]`, give the sum and mean pullbacks at a general input index `(i,j,k)`.

Now take shape `(0,2,0)`. Classify mean over axis zero and mean over axis one, including output shapes and why one is rejected even though its output would have no entries. Give the all-axis sum with and without keepdims. What does reducing an empty tuple of axes do? Under the project contract, are axes `(1,1)`, `(-1,)`, or `(True,)` valid?

### 13. Undo a coordinate map, then account for shared storage

For shape `(2,3,2)`, transpose by p=`(1,2,0)`. Give output shape, canonical-input view strides, and inverse permutation. If output sensitivity is `Gⱼ₀ⱼ₁ⱼ₂=100j₀+10j₁+j₂`, find the input sensitivity at `(1,2,0)`.

Separately reshape the original canonical array to `(4,3)`. An upstream array on that new shape contains one through twelve in row-major order. Which sensitivity returns to input index `(1,2,0)`? Explain why reshaping backward and transposing backward are different coordinate operations.

Finally, a view of shape `(2,3)`, strides `(1,1)`, and offset zero uses only four backing coordinates. Its logical upstream rows are `[1,2,3]` and `[4,5,6]`. Compute derivatives with respect to the four independent backing values. Verify the storage-map adjoint identity for backing values `(2,3,5,7)`. Why would a routine returning six logical sensitivities not yet have differentiated the creation of this overlapping view?

### 14. A nonsquare matrix derivative and its exact remainder

Use

```text
A = [[1,-1,2], [0,3,1]]
B = [[2,1], [-1,4], [3,0]]
G = [[2,-1], [1,3]]
H = [[1,0,-1], [2,-1,0]]
K = [[0,1], [1,0], [-1,2]]
```

Compute AB, the scalar objective `L(A,B)=⟨G,AB⟩`, and both input gradients. Compute the directional derivative for perturbation `(H,K)` both by the output differential `HB+AK` and by pairing the two input gradients with H,K.

Expand `L(A+tH,B+tK)` exactly as a polynomial in t. What is the matrix-valued second-order remainder? Bound its norm relative to the joint perturbation norm to justify a derivative rather than merely a formal coefficient. Explain why coordinate central differences of this objective are exact with rational arithmetic when the other matrix is fixed.

### 15. Shared dense parameters and exactly one objective average

Let

```text
X = [[1,0], [0,2], [1,-1]]
W = [[2,-1], [1,3]]
b = [1,-2]
T = [[1,0], [0,2], [2,-1]]
```

Define `Y=XWᵀ+b` and the mean per-example half-squared error `L=(1/(2N))Σᵢⱼ(Yᵢⱼ−Tᵢⱼ)²`, with N=3. Compute predictions, residuals, L, upstream G, and gradients with respect to X,W,b. Give every shape.

How would these values and gradients scale if the objective averaged all N·H entries instead? If the original three examples are duplicated to form six rows and the objective remains a mean over examples, what happens to loss, shared-parameter gradients, and the gradient of each independently represented input row? Explain why the same answer does not apply to every one of those quantities.

### 16. Contract boundaries and what exact evidence establishes

Classify these independent requests using the project's API, stating the output shape/value or reason for rejection:

- Make scalar shape `()` from `[5]`, then get its value at index `()`.
- Get an array of shape `(1,1)` at index `()`.
- Multiply shapes `(3,0)` and `(0,2)`, then obtain pullbacks using a correctly shaped upstream array.
- Broadcast shape `(1,2)` to `(0,2)`, then pull its empty output gradient back to the source.
- Take mean of shape `(0,2)` over axis one, and separately over axis zero.
- Take inner product of shapes `()` and `(1,)`, each containing five.
- Make shape `(2,)` using `[1,2.0]`.

For a bias of shape `(2,)` broadcast to `(2,2)`, use upstream rows `[2,3]` and `[5,-1]`. Give the correct gradient, the wrong first-row-only gradient, and the wrong additionally averaged gradient. Explain why all-zero fixtures could miss both defects.

The project reports exact identities, coordinate differences, rejection controls, and saved source/runtime evidence. Which claims follow, and which do not follow about nonlinear derivatives, general array AD, NumPy, training, or speed? As a counterexample to “exact rational arithmetic makes every centered difference an exact derivative,” calculate the centered difference for f(x)=x³ at x=1 and nonzero rational step h, and compare it with f′(1).

## Readiness and remediation

A complete answer includes reasoning and domain restrictions, not only matching numbers. Use this gate before building on the array interface:

- For problems1–4, revisit [059](../lessons/07_scientific_python/059_iterators_generators_and_batching.md). Locate each validation and every source advance in execution time; distinguish a checked prefix from a complete traversal.
- For problems5–8, revisit [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) and Python033–035. Draw references, separate class and instance state, and state what survives a failed operation.
- For problems9–10 and the storage portion of13, revisit [061](../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md). Derive addresses with units, check index and storage validity separately, and preserve the intended logical order.
- For problems11–16, revisit [062](../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), calculus045–046, and the [project contracts](../projects/05_array_algebra/README.md). Derive pullbacks from index maps and inner products; keep source shapes and loss denominators explicit.

Before advancing, repair every silent truncation, unintended shared mutation, wrong-axis gradient, and zero-denominator mistake, then solve a changed fixture without copying the answer. This assessment covers 059–062 and the exact-array reference. It does not establish actual NumPy execution, vectorized neural-network equivalence, array-graph autodiff, higher-order derivatives, GPU performance, statistical inference, or completion of the broader course.

[Worked solutions](07_scientific_python_solutions.md) · [Course map](../COURSE_MAP.md)
