# Worked solutions: scientific Python assessment

Read these after attempting the [sixteen problems](07_scientific_python.md). The arguments separate mathematical value maps, Python execution, ownership, and the [exact project's contract](../projects/05_array_algebra/README.md). Rational results are exact; no numerical-array package is needed. Text-fenced Python below is solution material for the implementation questions, with complete definitions and no dependence on an earlier interpreter session.

## 1. One cursor and a new generator

The output is:

```text
[]
4
loop 7
[3, 6]
[10]
finished
[4, 7, 10]
[3, 6, 9, 3, 6, 9]
```

Calling produce first creates a generator without executing its body, so events is empty. Iterating that generator returns the same cursor; alias and stream share progress. The first next appends three and yields four. The for loop then obtains the second item, appends six, prints seven, and stops after the break. The generator is suspended at the second yield, with nine still to be visited.

List(alias) resumes the same generator, appends nine, collects ten, and consumes normal exhaustion. The default string is then returned by next(stream,default). The second produce call creates an independent execution frame over the fixed tuple, so its list has all three transformed items and adds three further entries to events. The frames share the global events list, but not their traversal positions.

Calling produce for alias instead would create a second generator. Consuming alias would not advance stream, although both would still append to the same events object. A returned default that is also valid data cannot alone prove exhaustion. Use a narrow StopIteration handler around next without a default, or a sentinel outside the data domain.

## 2. A length error does not erase history

The output is:

```text
created
length failure
[5, 10]
[] []
```

The first two pairs are (4,1) and (8,2). On the third attempt, zip obtains twelve from the left iterator and then discovers that the right iterator is exhausted. The incomplete pair is not passed to the loop body, so no third sum is appended. Both iterators now have no remaining items. The previously appended sums remain in used.

A consumer stopping after one pair has checked only that pair, not equal eventual lengths. Strict pairing has no mechanism to reverse writes already performed by a caller. For known finite lists or tuples, compare lengths before processing and retain strict pairing to express the assumption in the loop. When output must be published only after complete success, compute into a temporary result and publish afterward. That costs storage and presupposes finite completion.

For a stream of unknown length, state how partial work is handled: for example, explicitly mark an incomplete result on failure or use a transactional destination with its own defined commit behavior. Merely surrounding zip with an exception handler does not create a transaction. No finite prefix can certify equal lengths for arbitrary unending sources.

## 3. Batching preserves order under a successful traversal

The batches are

```text
(-1,0,1,2), (3,4,5,6), (7,8,9).
```

Eleven equals two times four plus three. Thus there are two full groups and one final group, three in total. Immediately before requesting the next source item, after any yielded full batch has resumed and the pending list has been reset, emitted tuples followed by pending contain exactly the transformed processed prefix in order; pending has fewer than four entries. Appending preserves order, yielding at length four completes a group, and the final nonempty suffix completes the partition. This proves neither omission nor duplication under the stated successful-consumption assumptions.

In the separate failure case, `(0,1,2)` has been yielded. Three and four have been accumulated in the next pending list. Five has been retrieved, but its transformation raises before it is appended. The unfinished `(3,4)` group is never yielded. If the caller retains the source iterator, its remaining items are six and seven.

The uncaught error exits this helper's generator, so later requests to that generator find it exhausted. The retained source iterator is a separate object and can still supply its remaining items. Neither source advancement nor prior emitted batches are rolled back. Resuming processing from six would require a new explicit recovery policy; it would not restore the omitted incomplete batch automatically.

## 4. An ordinary wrapper establishes eager checks

The trace prints “returned” before “rejected.” The body of delayed_batches contains yield, so its size check does not execute at construction. The first next request executes the check and raises ValueError.

A corrected implementation is:

```text
def _emit_batches(iterator, size):
    pending = []
    for value in iterator:
        pending.append(value)
        if len(pending) == size:
            yield tuple(pending)
            pending = []
    if pending:
        yield tuple(pending)

def batches(values, size):
    if type(size) is not int or size <= 0:
        raise ValueError("invalid size")
    iterator = iter(values)
    return _emit_batches(iterator, size)
```

The public function is ordinary code with no yield. Its size check runs at the call, followed by the request for an iterator, so a noniterable source raises there. The helper's body waits for consumption. A source's custom iter operation may itself execute source-defined work; the wrapper only controls its own execution order.

Likewise, callable(transform) can reject a noncallable immediately, but a function needing two arguments is callable and still fails when called with one. A callback may also reject a particular later item or cause effects. Shape/signature and item-domain guarantees require additional contracts and execution, not only callable.

For an infinite productive source, retain the batching iterator and request next exactly twice, or stop a consuming loop after its second batch. Ten items are then required, assuming retrieval and transformation terminate. The pending buffer retains O(5) item references, or O(k) for general size k. Calling list on the entire iterator attempts an unending collection; the producer's bounded buffer does not bound that consumer's memory.

## 5. The saved method retains the original receiver

The output is:

```text
[('A', 2), ('B', 5)]
[('A', 2), ('B', 5)] [('B', 7)]
local records
```

Initially both instances find the class history list through attribute lookup. Saved is bound to the original A instance. Rebinding a to b does not redirect saved; saved(2) records A's name. B's first add mutates that same class list, appending B's five.

Assigning b.history=[] creates a separate instance attribute for B. The later add appends to that new list, leaving the class history unchanged. B's unit assignment similarly shadows the class unit, so changing Ledger.unit afterward affects fallback lookup but not B's local label.

The repair is to remove the mutable class history and assign `self.history = []` during every initialization. Each instance then gets its own list. That storage policy does not validate observations; add needs its own domain checks if required. Nor does it prevent a=b from making two names refer to B. Independent construction and subsequent alias assignment are different events.

## 6. Balanced triples and replacement without partial state

One complete implementation is:

```text
class BalancedTriple:
    def __init__(self, values):
        self.replace(values)

    def replace(self, values):
        if type(values) not in (list, tuple) or len(values) != 3:
            raise ValueError("expected a list or tuple of length three")
        candidate = tuple(values)
        if any(type(value) is not int for value in candidate):
            raise ValueError("expected plain integers")
        if sum(candidate) != 0:
            raise ValueError("entries must sum to zero")
        self._values = candidate

    def values(self):
        return self._values
```

The container check short-circuits before len is applied to an unsupported object. Exact type checks exclude bool before sum is used. The candidate is complete and valid before the only assignment to self._values. Consequently rejection preserves an already valid object's prior state; success stores three integers whose sum is zero. Initialization delegates to the same method, avoiding two conflicting validation rules.

The source `[2,-3,1]` is admitted because its sum is zero. The object stores `(2,-3,1)`. Editing source[0] afterward changes the caller's list, not that tuple. A retained values() result remains `(2,-3,1)` after the object successfully replaces its state with `(4,-4,0)`.

`[True,-1,0]` fails the plain-integer condition, even though its numeric sum would be zero. `[1,2,-2]` has admitted element types but sum one, so fails the balance condition. `(0,0)` fails the length condition. All three rejections occur before the commit assignment.

The tuple separates outer membership from a mutable input list, and admitted integers cannot be mutated through shared references. That reasoning would not hold for nested mutable elements without another ownership policy. The underscore is an API convention: a caller can still assign _values directly and violate the invariant outside the supported methods.

## 7. Equality includes units, while hashing needs another contract

The count-only comparison ignores part of the represented meaning. Four bytes and four records answer different measurement questions. An equivalence relation can be mathematically valid yet inappropriate for a particular model.

For this class's supported concrete type, equality should require both counts and unit strings to agree. A comparison with an unrelated operand should return NotImplemented, allowing the overall protocol to ask the other operand. The direct method call can therefore return the sentinel while the complete == expression ultimately returns a Boolean supplied by another comparison or by the equality fallback. It is not valid to assume every declined comparison immediately means False.

An informative representation should identify both fields, for example `TaggedCount(count=4, unit='bytes')`. That display is not itself validation or a serialization guarantee. Equality and repr must reflect the selected public meaning rather than merely whichever field was easiest to print.

If counts can change through supported updates, keep the class unhashable unless a different, carefully justified identity/value model is designed. Python already disables the inherited hash for an ordinary class defining __eq__ without a hash implementation. Mutable value equality is unsuitable for a key whose hash/equality relationship must remain stable while stored. Ordinary equality comparisons still work without hashing.

With absolute tolerance 1/2, zero is close to 2/5, and 2/5 is close to 4/5, but zero is not close to 4/5. Thus this numerical acceptance relation is not transitive. A comparison helper with an explicit tolerance can be useful; quietly substituting that relation for the value object's equality would change its logical behavior.

## 8. Repeatability requires more than an iterable field

The two read_all results are `(2,5,8)` and `()`. Tuple construction exhausts the stored iterator during the first call. The second call sees the same exhausted cursor.

For the finite-snapshot contract, validate an admitted finite list/tuple and store its tuple value during initialization. Each read_all can return that tuple, and each request for traversal can call iter on that tuple. With immutable numeric elements, this supplies repeatable values and independent cursors while preserving an input list against later outer changes.

For the factory contract, store a zero-argument callable, and have each read_all obtain and consume `iter(factory())`. This requests a new source on each call. The callback might still return the same exhausted iterator, or produce different random, time-dependent, or externally edited data. Its additional contract must specify freshness and, if needed, equivalent contents; callable alone proves neither.

Neither specified constructor needs to consume an endless source: the first rejects input outside finite list/tuple containers, and the second stores a callable without invoking it. Broadening the first to `tuple(any_iterable)` would attempt to consume an endless source forever during construction. The factory version can finish construction but its read_all still cannot finish if the supplied source never exhausts.

A discriminating test obtains two cursors, advances the first twice, and verifies that the second begins at the first item and can complete its own full traversal. Also read the entire record twice. A check of just the first value can miss shared progress, later failures, or exhaustion on a later call. The class name communicates intent; it does not execute these guarantees.

## 9. Coordinate digits and byte displacement

For `(3,2,5)`, canonical element strides are `(10,5,1)` and the count is thirty. Index `(2,1,4)` has offset `2·10+1·5+4=29`. Offset23 divides by ten into quotient two and remainder three; three divides by five into quotient zero and remainder three. The index is therefore `(2,0,3)`.

Each division has a unique quotient and remainder within its range. Recursively applying those unique decompositions gives one coordinate tuple, while the stride expression reconstructs the original offset. The range check `0≤offset<30` is essential before decoding.

The separate byte-buffer address is `2048+2·23=2094`. The factor two converts element positions to byte displacement. The exact project stores references to Fraction objects in a tuple; it supplies no fixed two-byte representation for those rational values.

Shape `()` has one entry indexed by `()`. Shape `(1,1)` also has one entry, indexed by `(0,0)`, but has two axes. Shape `(3,0,5)` has no valid indices and zero entries; its canonical strides are `(0,5,1)`. No offset is within `0≤offset<0`, so even zero is invalid for decoding. Metadata can exist without authorizing any read.

## 10. Logical order survives a materializing reshape

The largest reachable position is `2+(2−1)5+(3−1)1=9`, within the ten-entry buffer; all strides and the base are nonnegative. The rows are `[2,3,4]` and `[7,8,9]`. Their flattened traversal skips positions five and six, so it is not contiguous.

Transpose gives shape `(3,2)`, strides `(1,5)`, unchanged offset two, and the same buffer object. Its logical rows are `[2,7]`, `[3,8]`, and `[4,9]`; the flattened order is `(2,7,3,8,4,9)`. The project's reshape materializes this order into a new contiguous representation of shape `(2,3)`, with rows `[2,7,3]` and `[8,4,9]`. Canonical new strides are `(3,1)` and the new offset is zero. Equal final and original shapes do not imply equal coordinate values.

Changing the candidate strides to `(5,2)` gives largest position `2+5+4=11`, outside the buffer, and must be rejected. Negative strides are outside this project's API even if some negative-stride views could be meaningful in another model. Constructor conversion from a caller's list to immutable rational storage prevents later list edits from altering this record. A mutable array library may offer shared writable views, so that library needs a separate ownership contract.

## 11. Fiber sums for a three-axis broadcast

Padding the three input shapes gives `(3,1,2)`, `(1,4,2)`, and `(1,4,1)`. The common shape is `(3,4,2)`. Source shape `(4,1)` pads to `(1,4,1)`, so target `(2,3,1)` reads source `(3,0)`. Each source entry is used for three choices of leading coordinate and two choices of last coordinate, six uses.

For source coordinate `(j,0)`, sum over i and k:

```text
Σ_i Σ_k (1+8i+2j+k)
  = Σ_i (3+16i+4j)
  = 57+12j.
```

Thus the pullback has shape `(4,1)` and row-major values `(57,69,81,93)`. A scalar is used at all twenty-four target positions, so its scalar-shaped gradient is `57+69+81+93=300`.

For b=(1,−1,2,0), the reverse inner product is `57−69+162=150`. In forward order, each b_j multiplies all G entries in its six-position fiber; regrouping that finite sum gives the same150. This equality verifies the adjoint rule for the stated source and sensitivity, while the index regrouping proves it for arbitrary values of those shapes.

The empty target `(0,4,2)` has no coordinates, so every source fiber is empty. Its pullback has shape `(4,1)` and four zeros. It is not an empty input gradient. Aligned lengths zero and one combine to zero; zero and two are incompatible. A maximum-length rule would violate the former case.

## 12. Reduce the specified coordinates and divide once

For fixed j, the four entries over i,k sum to `14+8j`. The reduced sum is `[14,22,30]`; the mean is `[7/2,11/2,15/2]`. The output shape is `(3,)`, or `(1,3,1)` under keepdims, and the mean denominator is `2·2=4`.

With upstream G=[2,−1,3], the sum pullback at `(i,j,k)` is G_j, independent of i and k. The mean pullback is G_j/4: one half, minus one quarter, or three quarters according to j. Broadcasting a sensitivity is not a new averaging operation; the factor one fourth comes from the specified mean.

For shape `(0,2,0)`, mean over axis zero has reduction count zero and is rejected. Its would-be output shape `(2,0)` is empty, but this API still rejects its zero reduction denominator. Mean over axis one has reduction count two and is accepted with shape `(0,0)` and no values.

The all-axis sum is scalar shape `()` containing zero; with keepdims it has shape `(1,1,1)` containing one zero. Reducing no axes preserves shape and values; the empty product denominator for mean is one. Duplicate axes `(1,1)`, negative axes `(-1,)`, and Boolean axes `(True,)` all violate the project's distinct-nonnegative-plain-integer axis contract.

## 13. Coordinate inverses and backing-coordinate accumulation

The original canonical strides are `(6,2,1)`. Permuting axes by `(1,2,0)` gives shape `(3,2,2)`, strides `(2,1,6)`, and inverse permutation `(2,0,1)`. Original coordinate `(1,2,0)` becomes output coordinate `(2,0,1)`. Its input sensitivity is therefore `100·2+10·0+1=201`.

For the separate reshape, the original coordinate's flat offset is `1·6+2·2=10`. In shape `(4,3)` that is coordinate `(3,1)`. Since upstream values are one through twelve by offset, its sensitivity is eleven. Transpose undoes an axis permutation; reshape preserves and then reverses a declared traversal-position correspondence. The two maps need not send a coordinate to the same output position.

The overlapping view's addresses are rows `[0,1,2]` and `[1,2,3]`. Grouping the six logical sensitivities by backing position gives

```text
backing gradient = [1, 2+4, 3+5, 6] = [1,6,8,6].
```

Backing values `(2,3,5,7)` produce view rows `[2,3,5]` and `[3,5,7]`. Their forward pairing with the upstream rows is `2+6+15+12+25+42=102`. The backing pairing is `2·1+3·6+5·8+7·6=102`.

A six-coordinate logical gradient treats six view entries as independent variables. The view's construction ties two pairs of them to shared backing coordinates. Applying that earlier map's adjoint is necessary to obtain the four-coordinate storage gradient. No assertion about six independent writable storage cells would be valid here.

## 14. Matrix gradients and the remaining quadratic term

The product and loss are

```text
AB = [[9,-3], [0,12]],
L = 2·9 + (-1)(-3) + 1·0 + 3·12 = 57.
```

The gradients, with shapes `(2,3)` and `(3,2)`, are

```text
GBᵀ = [[3,-6,6], [5,11,3]],
AᵀG = [[2,-1], [1,10], [5,1]].
```

Compute the differential directly:

```text
HB = [[-1,1], [5,-2]],
AK = [[-3,5], [2,2]],
HB+AK = [[-4,6], [7,0]].
```

Pairing the last matrix with G gives `−8−6+7=−7`. The input pairings independently give `⟨GBᵀ,H⟩=−4` and `⟨AᵀG,K⟩=−3`, totaling −7. Shapes and the two summed-coordinate choices are essential to these matches.

The remaining product is `HK=[[1,−1],[−1,2]]`, whose pairing with G is eight. Hence

```text
L(A+tH,B+tK) = 57 − 7t + 8t².
```

The matrix remainder is t²HK, not zero. Here H and K each have Frobenius norm sqrt(7), as does HK. The joint perturbation norm is sqrt(14)|t|, so the remainder-norm ratio for t≠0 is `|t|/sqrt(2)`, tending to zero. More generally, `‖HK‖_F≤‖H‖_F‖K‖_F≤(‖H‖_F²+‖K‖_F²)/2` establishes the total derivative across arbitrary joint directions, rather than only the selected line.

Holding B fixed, L is affine in each A entry; holding A fixed, it is affine in each B entry. For q(u)=a+cu, the centered difference `(q(u+h)−q(u−h))/(2h)` equals c for every nonzero h. Exact rational arithmetic preserves that identity. This explanation depends on the objective's form, not merely the choice of arithmetic representation.

## 15. A mean objective supplies its scaling through G

N=3, D=2, H=2. X has shape `(3,2)`, W `(2,2)`, and b `(2,)`. Predictions, targets, residuals, and upstream sensitivities have shape `(3,2)`:

```text
Y = [[3,-1], [-1,4], [4,-4]],
E = Y−T = [[2,-1], [-1,2], [2,-3]],
G = E/3 = [[2/3,-1/3], [-1/3,2/3], [2/3,-1]].
```

The squared residual sum is `5+5+13=23`, giving scalar loss `23/6`. Applying the affine pullbacks gives

```text
gradient_W = GᵀX = [[4/3,-4/3], [-4/3,7/3]],   shape (2,2),
gradient_b = [1,-2/3],                         shape (2,),
gradient_X = GW = [[1,-5/3], [0,7/3], [1/3,-11/3]], shape (3,2).
```

Each shared-parameter gradient accumulates contributions from all three rows. G already contains the factor one third. Dividing those sums by three again would differentiate a differently scaled objective.

A mean over all N·H entries introduces one additional factor 1/H=1/2. Its loss is `23/12`, and G and all three gradients above are halved. Predictions and residuals do not change: they are upstream of the choice of objective denominator.

Duplicating every row doubles both the residual-square sum and N, so the original mean-per-example loss is unchanged. For shared W and b, each of two duplicate contributions has half the former weight; their sum reproduces the original parameter gradient. Each independently represented input row, however, now receives half its original input gradient, because the new objective denominator is six. If the two observations were explicitly tied to one underlying input variable, the two contributions to that shared variable would add back to the original. Parameter sharing and equal numeric input values must not be conflated.

## 16. Exact boundaries and evidence limits

The requests have these outcomes:

| Request | Result under this project's contract |
| --- | --- |
| Scalar `make((),[5])` and index `()` | Accepted; one exact rational value five |
| Shape `(1,1)` indexed by `()` | Rejected: two coordinate components are required, even though only one entry exists |
| `(3,0)` multiplied by `(0,2)` | Shape `(3,2)` with six zeros; both pullbacks have their respective empty input shapes `(3,0)` and `(0,2)` |
| `(1,2)` broadcast to `(0,2)` | Accepted empty output; its pullback has shape `(1,2)` and two zeros |
| Mean of `(0,2)` over axis one | Accepted, divisor two, shape `(0,)`, no values |
| Mean of `(0,2)` over axis zero | Rejected, divisor zero, regardless of the would-be output shape `(2,)` |
| Inner product of `()` and `(1,)` | Rejected because inner requires identical shapes, not merely equal element counts |
| `make((2,),[1,2.0])` | Rejected: float is outside the exact integer/Fraction input domain |

For the bias example, the correct pullback is `[7,2]`. Copying the first row gives `[2,3]`; dividing the correct sum by two gives `[7/2,1]`. Both are wrong for the supplied upstream objective. With all-zero upstream data, the correct and both defective routines would return zeros, so such a fixture cannot demonstrate detection of those defects.

The fixed project's evidence establishes its declared exact results, tested identities, input rejections, and detection of the particular wrong-answer controls for the recorded source/runtime. The algebraic derivations justify the associated mathematical rules within their assumptions. Successful finite checks alone do not prove every implementation input correct. The source/runtime record identifies what was executed; it does not convert finite testing into a universal proof.

The project does not execute NumPy, construct a general array autodiff graph, train a network, measure speed, or establish nonlinear floating-point derivative accuracy. Those require their own implementations and experiments. Its coordinate differences are exact because the tested scalar objective is affine in the varied coordinate.

For f(x)=x³ at one,

```text
((1+h)³−(1−h)³)/(2h)
  = (6h+2h³)/(2h)
  = 3+h².
```

The derivative is three. For every nonzero rational h, the difference h² is positive, even though all arithmetic is exact. Exact arithmetic removes rounding error here; it does not remove the truncation error of a finite-step approximation to a nonlinear derivative.

## Completion meaning

Use the [assessment's remediation guide](07_scientific_python.md#readiness-and-remediation) to correct any missed contract or derivation, then change the numbers, axes, or source lifetime and solve again. These answers cover the finite reference's stated scope. Actual array-library execution, vectorized network comparisons, array autodiff, higher-order derivatives, statistical inference, and the full research program remain separate work.

[Assessment](07_scientific_python.md) · [Course map](../COURSE_MAP.md)
