# 05 Building a scalar automatic-differentiation engine

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each idea aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same thing in Python explained line by line, and a picture. The engine is grown one capability at a time: a value that remembers its inputs, addition, multiplication, the graph, the order of the backward pass, accumulation with `+=`, more operations, a small network, and training. Every snippet is a complete program: it re-types the pieces of [`autodiff/engine.py`](autodiff/engine.py) that it needs and says which lines it mirrors. Run every snippet yourself, and write down what you expect before you run it.

## Prerequisites

Read neural-network chapters 01–04, Python lessons 031–036, and calculus lessons 037–046, especially the [multivariable chain rule and reverse mode](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md). You need functions, lists, immutable tuples, loops, indices, local derivatives, and accumulation over a directed acyclic graph. The implementation uses ordinary functions rather than introducing an object-oriented framework before that programming track.

## Learning goals

Represent a differentiable scalar computation as a tape, implement and explain reverse accumulation, and handle shared parameter uses correctly. Distinguish stored values from node handles and local partials from output sensitivities. Build a network out of primitives, check it through independent routes, train it with a rebuilt graph, and state which capabilities a small engine has not established.

## Automatic differentiation applies rules to the executed computation

The earlier manual backward pass contained equations specialized to a dense tanh network. **Automatic differentiation**, abbreviated AD, instead records a computation in differentiable pieces and composes their known local derivatives using the chain rule. A programmer still supplies the derivative of each primitive. Automation concerns organizing and composing those derivatives, not inferring arbitrary mathematics from an unexplained function.

This differs from finite differences, which compare nearby function evaluations, and from symbolic differentiation, which transforms mathematical expressions into other expressions. Our reverse-mode engine evaluates local derivative formulas numerically at the current forward values and accumulates their effects. It does not choose an epsilon for its backward pass. Finite differences remain an external diagnostic.

For literature context after working through the implementation, [Baydin and colleagues' 2018 survey](https://jmlr.org/papers/v18/17-468.html) distinguishes these methods and develops forward and reverse accumulation. The examples and experiments in this chapter are authored for the course; this laboratory is not a completed recreation of that paper.

All arithmetic here uses Python floats. AD removes finite-difference truncation from the derivative computation, but it does not remove rounding, underflow, overflow, or mathematical nondifferentiability. The usual interpretation is differentiation of the modeled smooth operations evaluated at their stored numerical arguments, not the derivative of every discrete rounding decision inside the machine. A saturated tanh can produce a stored derivative of zero even when the exact real derivative is positive and tiny.

### Step by step: three ways to get a derivative, and what "automatic" means

This part slows down four ideas: (1) what the word "automatic" covers and what it does not, (2) the difference between automatic, numerical and symbolic differentiation, shown on one function, (3) what "evaluated at the current forward values" means, (4) what floats can and cannot do.

Two words first. A **primitive** is an operation that the engine treats as one indivisible step, such as "add two numbers" or "take the tanh of a number". A **local derivative** of a primitive is the derivative of its output with respect to one of its own inputs, with its other inputs held fixed. The local derivative knows nothing about the rest of the program.

**Say it aloud.** Read "AD records a computation in differentiable pieces and composes their known local derivatives using the chain rule" in two ways.

- Piece by piece: "A D writes down each small operation that was run, with the derivative of that operation, and then multiplies and adds those small derivatives in the way the chain rule says."
- By meaning: "I know the slope of every small step. The program is a chain of small steps. The slope of the whole chain is built from the slopes of the steps."
- Say "automatic differentiation", or "A D". Do not say "the computer finds the derivative by itself": a person typed the derivative rule of every primitive. Do not say "numerical differentiation" for this: that name belongs to finite differences.
- Read `(f(x+h) − f(x−h)) / (2h)` as "f at x plus h, minus f at x minus h, all divided by two h": the central finite difference of chapter 04.

**How to think about it.**

1. *What kind of object is each method's answer?* Symbolic differentiation returns an **expression** (a formula with the letter x in it). Finite differences and automatic differentiation return a **number**: the derivative at one chosen input.
2. *What does each method need?* Symbolic: the formula as a data structure. Finite differences: only the ability to run f; nothing about its inside. Automatic: the program split into primitives, and a derivative rule for each primitive.
3. *What is fixed and what varies?* The input value is fixed before anything is differentiated. Automatic differentiation differentiates the computation **that was executed at that input**. A different input can execute a different computation (a different branch of an `if`, a different number of loop passes), and then the record is different.
4. *What would break it?* A primitive whose stored derivative rule is wrong: the engine will apply the wrong rule faithfully. A primitive used at a point where it has no derivative. Arithmetic that leaves the range of floats.
5. *What is the smallest example?* One multiplication, `p = x·x` at `x = 2`: the value is 4, and the two slots each have local derivative 2, so the derivative is `2 + 2 = 4`.
6. *What is it not saying?* It is not saying that the result is exact in the sense of real numbers. The local derivatives are floats and the multiplications and additions round. It is saying that there is **no step size** and so no truncation error of the kind chapter 04 measured.

**By hand, every step.** Task A uses whole numbers. Differentiate `p(x) = (x·x)·x` at `x = 2` by the automatic route.

1. Split the program into primitives: `a = x·x`, then `p = a·x`. Two multiplications.
2. Run the first primitive: `a = 2·2 = 4`.
3. Local derivatives of `a = x·x`. The product has two slots, and x sits in both. With respect to the first slot the local derivative is the value in the second slot: 2. With respect to the second slot it is the value in the first slot: 2. (Product rule for one slot at a time: `∂(uv)/∂u = v`.)
4. Run the second primitive: `p = a·x = 4·2 = 8`.
5. Local derivatives of `p = a·x`: with respect to a it is x, which is 2; with respect to the direct x it is a, which is 4.
6. Chain rule along the route x → a → p: there are two edges from x to a, each contributing `(local derivative of p by a) × (local derivative of a by that slot) = 2·2 = 4`. Two edges: `4 + 4 = 8`.
7. Chain rule along the direct route x → p: the contribution is the local derivative 4.
8. Add the routes (sum rule of the multivariable chain rule, lesson 046): `8 + 4 = 12`.
9. Check by a different route: `p(x) = x³`, whose derivative is `3x²`, and `3·2² = 12`. The same.

Task B is the function used in the snippet: `f(x) = tanh(x·x)` at `x = 0.5`.

1. Primitives: `a = x·x`, then `t = tanh(a)`.
2. `a = 0.5·0.5 = 0.25`.
3. Local derivatives of the product: 0.5 for the first slot and 0.5 for the second. Their sum, the derivative of a with respect to x, is `0.5 + 0.5 = 1.0`.
4. `t = tanh(0.25) = 0.244919` (six decimal places, from a calculator).
5. Local derivative of tanh at its stored output: `1 − t² = 1 − 0.059985 = 0.940015`. (Lesson 041 derives `d/dz tanh z = 1 − tanh² z`.)
6. Chain rule: `df/dx = (1 − t²)·(da/dx) = 0.940015·1.0 = 0.940015`.
7. Check by a different route: the snippet below gets `0.940014848806378` from a symbolic formula and from the automatic route, and `0.940014848731241` from a finite difference with `h = 10⁻⁵`.

**In Python, line by line.** One function, three routes. SymPy is the symbolic-algebra library used in the calculus lessons; `math` is the standard library.

<!-- run:NN05-01 -->
```python
import math

import sympy


def f(x):
    return math.tanh(x * x)


x = 0.5

# Route 1: symbolic differentiation. SymPy rewrites the expression into a new expression.
s = sympy.Symbol("x")
expression = sympy.tanh(s * s)
derivative_expression = sympy.diff(expression, s)
print("symbolic expression :", derivative_expression)
exact = float(derivative_expression.subs(s, sympy.Rational(1, 2)).evalf(30))
print("symbolic value      :", repr(exact))

# Route 2: automatic differentiation by hand. Run the program, keep each local derivative, multiply.
a = x * x                 # first piece of the program
da_dx = x + x             # x is used in both slots of the product: x (first slot) + x (second slot)
t = math.tanh(a)          # second piece
dt_da = 1.0 - t * t       # local derivative of tanh at the stored value
automatic = dt_da * da_dx
print("automatic value     :", repr(automatic), " error", abs(automatic - exact))

# Route 3: finite differences. Evaluate f at two nearby inputs and divide.
print("finite differences  :")
for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
    estimate = (f(x + h) - f(x - h)) / (2 * h)
    print(f"  h = {h:.0e}   estimate = {estimate:.15f}   error = {abs(estimate - exact):.1e}")
```

<!-- out:NN05-01 -->
```text
symbolic expression : 2*x*(1 - tanh(x**2)**2)
symbolic value      : 0.940014848806378
automatic value     : 0.940014848806378  error 0.0
finite differences  :
  h = 1e-01   estimate = 0.932827649190110   error = 7.2e-03
  h = 1e-03   estimate = 0.940014131400504   error = 7.2e-07
  h = 1e-05   estimate = 0.940014848731241   error = 7.5e-11
  h = 1e-07   estimate = 0.940014848599402   error = 2.1e-10
  h = 1e-09   estimate = 0.940014871497752   error = 2.3e-08
  h = 1e-11   estimate = 0.940014732719874   error = 1.2e-07
  h = 1e-13   estimate = 0.940081346101351   error = 6.6e-05
```

- `def f(x): return math.tanh(x * x)` is the function as a black box. Route 3 only calls it.
- `s = sympy.Symbol("x")` creates a symbol, an object that stands for the letter x and has no value. `expression = sympy.tanh(s * s)` is a formula, not a number. Say: "expression is tanh of s times s, as a formula."
- `sympy.diff(expression, s)` applies differentiation rules to the formula and returns a new formula. The first output line shows it: `2*x*(1 - tanh(x**2)**2)`. This is **symbolic differentiation**: formula in, formula out.
- `.subs(s, sympy.Rational(1, 2))` substitutes the exact fraction one half for the symbol; `.evalf(30)` evaluates to 30 digits; `float(...)` rounds to a Python float. After this line `exact` holds `0.940014848806378`.
- Route 2 is the automatic route written out by hand. `a = x * x` runs the first primitive. `da_dx = x + x` adds the two slot derivatives. `t = math.tanh(a)` runs the second primitive. `dt_da = 1.0 - t * t` is its local derivative **computed from the stored output t**, not from a formula in x. `automatic = dt_da * da_dx` is the chain rule. No `h` appears anywhere.
- The error printed for the automatic value is `0.0`: on this input the two floats are identical. That is not a general promise (the operations round), but there is no step size to choose.
- Route 3 loops over seven step sizes. For each, `(f(x + h) - f(x - h)) / (2 * h)` is the central difference. Read the error column from top to bottom: `7.2e-03`, `7.2e-07`, `7.5e-11`, then it grows again: `2.1e-10`, `2.3e-08`, `1.2e-07`, `6.6e-05`. Dividing h by 100 divided the error by 10,000 while truncation dominated (error proportional to h², chapter 04). Below about `h = 10⁻⁵` the rounding error in `f(x+h) − f(x−h)` is divided by a smaller and smaller `2h` and takes over.

**Picture.**

![A log-log plot. The horizontal axis is the step h of a central finite difference from 1e-14 to 1e-1. A blue curve with round markers shows the absolute error: it falls from 7e-3 at h = 0.1 to about 1e-12 at h = 1e-6 and then rises to about 1e-3 at h = 1e-14. A dashed orange horizontal line at the bottom edge marks the automatic-differentiation error, which is 0.0 for this input.](../../figures/NN05_three_routes_error.png)

Look first at the V shape of the blue curve. The horizontal axis is the step h; both axes are logarithmic, so each grid line is a factor of 100. On the right arm the step is too large and the error falls by a factor of 10,000 for each factor of 100 in h. On the left arm the step is too small and rounding dominates. The lowest plotted point, about `10⁻¹²` at `h = 10⁻⁶`, is the smallest error among the sampled steps. It is not a lower bound over all steps: the same formula at `h = 3.272·10⁻⁷` gives `0.9400148488063812`, an error of about `3.22·10⁻¹⁵` against the reference `0.940014848806378`. The dashed orange line is the automatic route: it has no h, so it is a horizontal line, and its error on this input is 0.0 (drawn at the bottom edge because a logarithmic axis cannot show zero). Conclude: finite differences need a step, and this sampled curve shows the competing effects of truncation and rounding; automatic differentiation has no such step to choose. That is why this chapter uses finite differences only as an outside check.

**Common mistake.** Believing that "no truncation error" means "exact". Floats still round, saturate and overflow. Run it:

<!-- run:NN05-02 -->
```python
import math

import sympy

# 1. A saturated tanh: the stored local derivative is exactly zero, the real one is not.
z = 20.0
t = math.tanh(z)
print("tanh(20) as a float        :", repr(t))
print("stored partial 1 - t*t     :", repr(1.0 - t * t))
true_value = (1 / sympy.cosh(20) ** 2).evalf(20)
print("real derivative 1/cosh(20)^2:", true_value)

# 2. The same thing one step earlier: still representable.
t5 = math.tanh(5.0)
print("stored partial at z = 5    :", repr(1.0 - t5 * t5))
print("real derivative at z = 5   :", (1 / sympy.cosh(5) ** 2).evalf(20))

# 3. Overflow: the real number e^710 exists; the float does not.
try:
    math.exp(710.0)
except OverflowError as error:
    print("math.exp(710.0) ->", type(error).__name__ + ":", error)
print("math.exp(709.0) =", math.exp(709.0))

# 4. Rounding: three additions done in two orders give two different floats.
print("(0.1 + 0.2) + 0.3 =", repr((0.1 + 0.2) + 0.3))
print("0.1 + (0.2 + 0.3) =", repr(0.1 + (0.2 + 0.3)))
```

<!-- out:NN05-02 -->
```text
tanh(20) as a float        : 1.0
stored partial 1 - t*t     : 0.0
real derivative 1/cosh(20)^2: 1.6993417021166355837e-17
stored partial at z = 5    : 0.0001815832309438603
real derivative at z = 5   : 0.00018158323094380668413
math.exp(710.0) -> OverflowError: math range error
math.exp(709.0) = 8.218407461554972e+307
(0.1 + 0.2) + 0.3 = 0.6000000000000001
0.1 + (0.2 + 0.3) = 0.6
```

Line by line: `math.tanh(20.0)` returns exactly `1.0`, because the real value differs from 1 by about `8.5·10⁻¹⁸`, which is less than half the spacing between the floats just below 1. That spacing is `2⁻⁵³ ≈ 1.11·10⁻¹⁶`, half of Python's `sys.float_info.epsilon` (`2⁻⁵² ≈ 2.2·10⁻¹⁶`, which is the spacing just **above** 1). So a real number below 1 rounds to `1.0` only when it lies within `2⁻⁵⁴ ≈ 5.55·10⁻¹⁷` of 1. At `z = 19` the real gap is `1 − tanh(19) ≈ 6.28·10⁻¹⁷`, a little more than `2⁻⁵⁴`, and `math.tanh(19.0)` is `0.9999999999999999` (the float `1 − 2⁻⁵³`, see the table of NN05-24 below); at `z = 20` the gap `8.5·10⁻¹⁸` is far below `2⁻⁵⁴`. Then `1.0 - t * t` is exactly `0.0`. The real derivative, computed by SymPy to 20 digits, is `1.699…·10⁻¹⁷`: small and positive. At `z = 5` the stored partial `0.0001815832309438603` and the real value `0.00018158323094380668…` agree to 13 significant digits: here rounding is harmless. `math.exp(710.0)` raises `OverflowError` because `e^710` is larger than the largest float, while `e^709` fits. The last two lines show that float addition depends on the order of the operations. How to notice the mistake: a gradient that is exactly `0.0` for a parameter that the loss does depend on. Keeping tanh inputs in a moderate range can reduce saturation (initialization and normalization, chapters 08 and 11). The engine can also preserve this small derivative by evaluating an equivalent formula from the input; NN05-24 below shows how. Here the zero comes from subtracting the square of an output already rounded to 1.0. The positive derivative itself is representable as a float.

**Why a researcher cares.** Every training run in the main tutorial calls `loss.backward()`: `code/03_train_tiny_gpt.py` line 142. That one call is reverse-mode automatic differentiation over the executed computation. Three consequences are used daily. (1) The gradient is the gradient of the code that ran: a branch not taken contributes nothing, so a bug in an untested branch is invisible to a gradient check at this input. (2) A custom operation needs a correct derivative rule from a person; [Chapter 15 of the main tutorial](../../../tutorial/15_backprop_by_hand.md) writes every rule of a Transformer by hand and section 15.10 checks each against finite differences (`numerical_gradient`, `code/09_transformer_numpy_backprop.py` line 457). (3) A stored partial of exactly zero, as for tanh(20), blocks the contribution through that edge. An upstream parameter can still receive a nonzero total gradient through another branch or another example; section 15.13 of that chapter lists where gradients vanish in a Transformer. A researcher who thinks "autograd is exact" will not look for these.

## A tape record separates a value from its identity

The [engine](autodiff/engine.py) stores a **tape**, a Python list of records. Each record is:

```text
(value, ((parent_index, local_partial), ...))
```

The first item is a float. The second is an immutable tuple of dependency occurrences. A **leaf** has no parents and represents an input or constant supplied to this computation. Every primitive forward operation appends a new record and returns its integer position in the list. Composition helpers may append several records or reuse a supplied handle. That integer is a **node handle**, not the node's numerical value.

For a leaf x=2 followed by q=x×x, the records are `(2.0, ())` and `(4.0, ((0,2.0),(0,2.0)))`. The handle zero names x; it does not mean x has value zero. Node one has two parent occurrences because the same input supplies both multiplication slots. Its two local derivatives each equal the other slot's value, two.

The parent index must be strictly smaller than the child's index. This ensures that append order is topological and prevents self-dependencies or forward references. The list itself remains mutable, so immutability of each tuple is not a complete protection against changing history. Users of this small interface must manage it through its operations and rebuild it when input values change.

Handles belong to one tape. A handle from another tape can happen to be an in-range integer here, and this representation cannot detect that mix-up. Keeping the tape and its handles together is part of the calling contract. Larger systems may use objects carrying provenance or other identity mechanisms; this lesson keeps the representation visible.

### Step by step: a value that remembers where it came from

This part slows down five ideas: (1) the tape and one record, (2) a leaf, (3) a handle against a value, (4) parent occurrences and why the same parent may appear twice, (5) the rule "parents come earlier" and what it buys.

**Say it aloud.** Read the record `(4.0, ((0, 2.0), (0, 2.0)))` in two ways.

- Symbol by symbol: "a pair. Its first item is four point zero. Its second item is a tuple of two pairs: zero comma two point zero, and again zero comma two point zero."
- By meaning: "this node's value is four. It was computed from the record at position zero, used twice, and each use has local partial two."
- Read `tape[1][0]` as "tape at one, at zero": the value stored in record one. Read `tape[1][1]` as "tape at one, at one": the parents of record one.
- Say "the handle of x is zero". Do not say "x is zero": x's value is 2.0. The handle is where x lives; the value is what is stored there.
- Say "parent occurrence", not "parent", when counting: record 1 has one distinct parent and two parent occurrences.

**How to think about it.**

1. *What kind of object is the tape?* A Python list. Lists keep their order and can grow with `append` (lesson 033).
2. *What kind of object is a record?* A tuple with two items: a float, and a tuple of `(parent_index, local_partial)` pairs. Tuples cannot be changed after creation (lesson 033), so a record cannot be half-edited.
3. *What kind of object is a handle?* An `int`: a position in one particular list. It carries no value and no link back to its tape.
4. *What is fixed and what varies?* Once appended, a record is fixed. The tape grows only at its end. The handle of a record never changes.
5. *What would break it?* A parent index that is not smaller than the record's own index (a record depending on itself or on a later record). Replacing an element of the list by assignment. Using a handle on a different tape.
6. *What is the smallest example?* One leaf: `[(2.0, ())]`. Its handle is 0.
7. *What is it not saying?* The tape does not store formulas, names, or the kind of operation that produced a record. Record `(4.0, ((0, 2.0), (0, 2.0)))` does not say "this was a multiplication"; it says only what the backward pass needs: which earlier records were used, and with which local partials.

**By hand, every step.** Build the tape for `x = 2`, then `q = x·x`.

1. Start with the empty list `[]`. Its length is 0.
2. Append the leaf record for x: the value is `2.0` and there are no parents, written `()`. The tape is `[(2.0, ())]`.
3. The handle of x is the position of the record appended last: `length − 1 = 1 − 1 = 0`.
4. Compute the value of q: `2.0·2.0 = 4.0`.
5. First parent occurrence of q: x in the first slot. Its index is 0. Its local partial is the value in the other slot, 2.0. The pair is `(0, 2.0)`.
6. Second parent occurrence of q: x in the second slot. Index 0, local partial 2.0 (the value in the first slot). The pair is `(0, 2.0)` again.
7. The record of q is `(4.0, ((0, 2.0), (0, 2.0)))`. Append it. The tape now has length 2.
8. The handle of q is `2 − 1 = 1`.
9. Check the earlier-parent rule: both parent indices are 0, and `0 < 1`. It holds.
10. Check the derivative by a different route: `dq/dx = 2x = 4`, and the two stored partials add to `2.0 + 2.0 = 4.0`.

The general statement: after `n` appends, the handles in use are `0, 1, ..., n−1`, and the record at handle `i` may name only parents with index less than `i`. Because every operation appends after its inputs exist, the list order is a topological order (lesson 020: every edge points forward in the list). No sorting is needed later.

**In Python, line by line.** Plain Python: a list, two tuples, indexing. No functions yet, so that nothing is hidden.

<!-- run:NN05-03 -->
```python
tape = []                                   # the tape: an empty Python list

# A leaf: a value with no parents.
tape.append((2.0, ()))                      # record 0
x = len(tape) - 1                           # the handle of the record appended last
print("handle x =", x, "  record:", tape[x], "  value:", tape[x][0], "  parents:", tape[x][1])

# A product q = x * x: a value that remembers where it came from.
value_of_x = tape[x][0]
record = (value_of_x * value_of_x, ((x, value_of_x), (x, value_of_x)))
tape.append(record)                         # record 1
q = len(tape) - 1
print("handle q =", q, "  record:", tape[q])

print()
print("the whole tape:")
for index, (value, parents) in enumerate(tape):
    kind = "leaf" if parents == () else "operation"
    print(f"  index {index}: value {value}  parents {parents}  ({kind})")

print()
for parent, partial in tape[q][1]:
    print(f"q depends on record {parent} (value {tape[parent][0]}) with local partial {partial}")
print("every parent index is smaller than the child's index:",
      all(parent < q for parent, _ in tape[q][1]))
```

<!-- out:NN05-03 -->
```text
handle x = 0   record: (2.0, ())   value: 2.0   parents: ()
handle q = 1   record: (4.0, ((0, 2.0), (0, 2.0)))

the whole tape:
  index 0: value 2.0  parents ()  (leaf)
  index 1: value 4.0  parents ((0, 2.0), (0, 2.0))  (operation)

q depends on record 0 (value 2.0) with local partial 2.0
q depends on record 0 (value 2.0) with local partial 2.0
every parent index is smaller than the child's index: True
```

- `tape = []` creates the empty list. Say: "tape is an empty list."
- `tape.append((2.0, ()))` appends one record. The inner parentheses build the tuple `(2.0, ())`; `()` is the empty tuple. `append` changes the list in place and returns `None`.
- `x = len(tape) - 1` stores the handle. After this line `x` is the integer `0`. Say: "x is the length of the tape minus one: the position of the record I appended."
- The first print shows `handle x = 0`, the record `(2.0, ())`, the value `tape[x][0]`, which is `2.0`, and the parents `tape[x][1]`, which is `()`.
- `value_of_x = tape[x][0]` reads the value through the handle. This is the only correct way to get from a handle to a number.
- `record = (value_of_x * value_of_x, ((x, value_of_x), (x, value_of_x)))` builds q's record: the value `4.0`, then the two parent occurrences. The same pair is written twice because x is used twice.
- `q = len(tape) - 1` is `1`.
- The loop `for index, (value, parents) in enumerate(tape)` walks the tape; `enumerate` supplies the position, and `(value, parents)` unpacks each record into its two items. A record with `parents == ()` is a leaf.
- `for parent, partial in tape[q][1]` unpacks each parent occurrence. It prints two lines, both for record 0: the loop sees two occurrences.
- The last line checks `parent < q` for every occurrence with `all(...)`. It prints `True`.

**Picture.**

![Four columns, one per tape record: leaf x, leaf y, s = x + y, f = s times x. Each column shows the handle (0, 1, 2, 3), the value (2.0, 3.0, 5.0, 10.0) and the parents tuple. Curved solid blue arrows go from record 2 back to records 0 and 1, each labelled partial 1.0. Curved dashed orange arrows go from record 3 back to record 2, labelled partial 2.0, and to record 0, labelled partial 5.0.](../../figures/NN05_tape_records.png)

Read the picture from left to right: it is the list, position 0 first. The top box of each column is the handle, the middle box is the stored value, the bottom box is the parents tuple exactly as Python prints it. This tape is the one the chapter's next section builds: `x = 2`, `y = 3`, `s = x + y`, `f = s·x`. Every arrow starts at a record and ends at an **earlier** record; no arrow points to the right. Solid arrows belong to record 2 and dashed arrows to record 3, and each carries its local partial as text. Conclude: a record is a value plus arrows to the past, and "append order is topological" is the visible fact that all arrows point left. A note on direction, because the next pictures draw the opposite way: the arrows here are **parent pointers**, drawn from a child to the parent it names, as the record stores them. The computation graph of the next section (and lesson 020's "every edge points forward in the list") draws each edge the other way, from parent to child, in the direction values flow. One pointer from child to parent is one edge from parent to child read backward, so "every parent pointer points left" and "every edge points right, forward in the list" are the same fact.

**Common mistake.** Three mistakes that the representation cannot detect, run for real:

<!-- run:NN05-04 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


# Mistake 1: reading a handle as if it were the value.
tape = []
x = leaf(tape, 2.5)
y = leaf(tape, 4.0)
print("x =", x, " y =", y, "  (handles)")
print("wrong: x + y        =", x + y, "  (adds the handles 0 and 1)")
s = add(tape, x, y)
print("right: add(tape,x,y) gives handle", s, "with value", tape[s][0])

# Mistake 2: a handle used on a tape it does not belong to.
other = []
a = leaf(other, 100.0)
b = leaf(other, 200.0)
c = leaf(other, 300.0)
mixed = add(tape, c, x)          # c is handle 2 of `other`; on `tape`, handle 2 is the sum s
print("handle c =", c, "names 300.0 on its own tape, but on the first tape it names", tape[c][0])
print("add(tape, c, x) =", tape[mixed][0], "  (no error; the wanted answer was 302.5)")

# Mistake 3: append returns None, so returning its result loses the handle.
def broken_leaf(tape, number):
    return tape.append((float(number), ()))


print("broken_leaf returns:", broken_leaf([], 7.0))
```

<!-- out:NN05-04 -->
```text
x = 0  y = 1   (handles)
wrong: x + y        = 1   (adds the handles 0 and 1)
right: add(tape,x,y) gives handle 2 with value 6.5
handle c = 2 names 300.0 on its own tape, but on the first tape it names 6.5
add(tape, c, x) = 9.0   (no error; the wanted answer was 302.5)
broken_leaf returns: None
```

- Mistake 1: `x + y` adds the handles `0` and `1` and prints `1`. No error is raised, because handles are ordinary integers. The correct call goes through the tape: `add(tape, x, y)` appends a record with value `6.5`. Notice it: a result that is a small integer when you expected a float. Repair: only pass handles to engine functions; read numbers with `tape[handle][0]`.
- Mistake 2: handle `c = 2` was made on the tape `other`, where it names `300.0`. On `tape`, position 2 holds the sum `6.5`. `add(tape, c, x)` computes `6.5 + 2.5 = 9.0` and raises nothing; the wanted answer was `302.5`. This is the original text's warning "a handle from another tape can happen to be an in-range integer". Repair: keep each tape and its handles together (for example in one function, as the network builder `mlp_loss_and_gradients` does; it is introduced in the section "Rebuild the neural network from scalar operations" below), and never store handles across rebuilds.
- Mistake 3: `return tape.append(...)` returns `None`, because `append` returns `None`. A primitive that appends one record returns its new index, `len(tape) - 1`. A composition helper returns its result handle, which may already exist: on `[(2.0, ()), (3.0, ())]`, `sum_nodes(tape, [0])` returns 0 without appending, although the last index is 1.

**Why a researcher cares.** PyTorch stores the same information in a different form. Its documentation describes the record as "a directed acyclic graph whose leaves are the input tensors and roots are the output tensors" (Autograd mechanics, source 2). A tensor is the value; its `grad_fn` attribute is the link to the operation that produced it and through it to the parents. The distinction of this section, value against identity, is the reason that copying a tensor's numbers into a new tensor (`torch.tensor(t.tolist())`) or detaching it cuts the gradient path: the numbers are equal, the identity in the graph is different. In the main tutorial's hand-written backward pass the same role is played by each module caching its forward inputs: see the module contract in [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md) and `code/09_transformer_numpy_backprop.py` lines 32 to 35, "Parameters live in self.params, their gradients (same shapes) in self.grads".

## Primitive operations store local derivatives at current values

For z=a+b, store its value and partials one and one. For z=ab, store b on the edge for a and a on the edge for b. For negation the partial is −1. The exponential's local partial equals its output; logarithm requires a positive input and stores 1/input; tanh stores one minus its squared output.

The stable binary-loss primitive takes a logit z and a fixed binary target y. It computes:

```text
loss = max(z,0) − yz + log1p(exp(−|z|))
local partial with respect to z = sigmoid(z)−y.
```

The target is ordinary data, not a node in this API, so no target derivative is returned. The local derivative comes from the smooth mathematical function `ln(1+exp(z))−yz`, as derived in calculus 046. Treating it as a primitive avoids independently assigning arbitrary kink derivatives to max and absolute value in a stable algebraic rewrite. An algebraically equivalent forward program can require care at nonsmooth intermediate operations even when the whole function is smooth.

The engine rejects nonfinite stored values or local derivatives, invalid indices, Boolean values used as numbers, nonbinary targets, and logarithms outside their real domain. A finite positive input can still have an unrepresentably large reciprocal; that logarithm derivative is rejected too. These are explicit representation limits, not statements that the corresponding real mathematical quantity does not exist.

`sum_nodes` builds additions and defines the empty sum as a zero leaf. `mean_nodes` requires a nonempty list, builds its sum, and multiplies by a leaf storing the reciprocal count. Expressing the mean in the graph causes its factor to reach every parameter automatically. The helper does not promise an overflow-resistant average for arbitrary extreme magnitudes; intermediate sums are still subject to the finite-value contract.

### Step by step: each primitive and its local derivatives

This part slows down six ideas: (1) addition, (2) multiplication, (3) the one-input primitives negation, exponential, logarithm and tanh, (4) two primitives that are not in the companion engine, power and ReLU, to show how a new one is added, (5) the binary-loss primitive and why it is one primitive, (6) `sum_nodes` and `mean_nodes`, which are built from primitives.

One pattern covers every primitive. A forward operation does three things: it reads the values of its inputs from the tape, it computes its own value, and it appends one record that holds that value and, for each input occurrence, the pair (input handle, local partial at the current values). Then it returns the new handle.

**Say it aloud.**

- `∂(a+b)/∂a = 1`: "the partial derivative of a plus b with respect to a is one." By meaning: "if a goes up by a small amount and b stays, the sum goes up by the same amount."
- `∂(ab)/∂a = b`: "the partial of a times b with respect to a is b." By meaning: "if a goes up by a small amount, the product goes up by b times that amount."
- `d/dz e^z = e^z`: "the derivative of e to the z is e to the z." In the engine: "the local partial of the exponential is its own output."
- `d/dz ln z = 1/z`, for `z > 0`: "the derivative of the natural log of z is one over z, for positive z."
- `d/dz tanh z = 1 − tanh² z`: "the derivative of tanh of z is one minus tanh squared of z."
- `sigmoid(z) − y`: "sigmoid of z minus y": the predicted probability minus the target.
- Say "local partial **at the current values**". Do not say "the derivative of multiplication is b" without the point: the stored number is b's value at this forward pass, for example 4.0, not the letter b.

**How to think about it.**

1. *What kind of object is a local partial?* One float per input occurrence, stored on the edge from the child to that parent.
2. *What are its inputs?* The current values of the primitive's inputs (and sometimes its output). It does not depend on anything downstream.
3. *What is fixed and what varies?* The rule (for a product: "the other slot's value") is fixed in the code. The stored number varies with the input values, so it is recomputed at every forward pass.
4. *What would break it?* An input outside the primitive's domain (a logarithm of a number that is not positive); a result too large for a float; a point where the primitive has no derivative (ReLU at 0).
5. *What is the smallest example?* Negation: one input, one partial, always −1.
6. *What is it not saying?* A local partial is not the derivative of the final output with respect to that input. That quantity is the **adjoint**, computed later by the backward pass. Local partial: one step. Adjoint: the whole way to the output.

**By hand, every step.** Task A: addition and multiplication at `a = 3`, `b = 4`, from the definition of a partial derivative (change one input by h, hold the other, divide the change of the output by h).

1. Sum, change a: `((3+h)+4) − (3+4) = h`. (Subtract; the 3 and the 4 cancel.)
2. Divide by h: `h/h = 1`. So `∂(a+b)/∂a = 1`, for every a and b.
3. Sum, change b: the same calculation gives 1.
4. Product, change a: `(3+h)·4 − 3·4 = 12 + 4h − 12 = 4h`. (Distributive law, then cancel.)
5. Divide by h: `4h/h = 4`. So `∂(ab)/∂a = 4`, the value of b.
6. Product, change b: `3·(4+h) − 3·4 = 3h`; divided by h it is 3, the value of a.
7. Records: the sum is `(7.0, ((a, 1.0), (b, 1.0)))` and the product is `(12.0, ((a, 4.0), (b, 3.0)))`, where a and b stand for their handles.
8. Check by a different route: the snippet below nudges each input by `10⁻⁶` and prints `1.0, 1.0, 4.0, 3.0`.

Task B: the binary-loss primitive at `z = 2`, `y = 1`.

1. The smooth function is `L(z) = ln(1+e^z) − y z` (derived in chapter 02 and in lesson 046).
2. Differentiate the first term with the chain rule: `d/dz ln(1+e^z) = e^z/(1+e^z)`. (Derivative of ln is one over its argument; the derivative of the argument `1+e^z` is `e^z`.)
3. `e^z/(1+e^z) = 1/(1+e^{−z})`. (Divide numerator and denominator by `e^z`.) This is `sigmoid(z)`.
4. Differentiate the second term: `d/dz (y z) = y`. (y is a fixed number.)
5. So `dL/dz = sigmoid(z) − y`.
6. The stable way to compute the value, for `z ≥ 0`: `ln(1+e^z) = ln(e^z(1+e^{−z})) = z + ln(1+e^{−z})`. (Factor `e^z` out; the log of a product is the sum of the logs.) So `L = z − yz + ln(1+e^{−z})`.
7. For `z < 0`: `ln(1+e^z)` is already safe, and `e^z = e^{−|z|}`.
8. Both cases in one line: `L = max(z,0) − yz + ln(1+e^{−|z|})`.
9. Numbers at `z = 2`, `y = 1`: `max(2,0) = 2`; `yz = 2`; `e^{−2} = 0.135335`; `ln(1.135335) = 0.126928`.
10. `L = 2 − 2 + 0.126928 = 0.126928`.
11. `sigmoid(2) = 1/(1+0.135335) = 0.880797`, so the local partial is `0.880797 − 1 = −0.119203`.
12. Check by a different route: the snippet NN05-07 below prints the smooth form `0.1269280110429727`, the stable form `0.1269280110429725`, and a nudged slope `−0.119202922`.

Task C: the mean of three loss leaves holding 2, 5 and 8.

1. `sum_nodes` adds from left to right: first `2 + 5 = 7`, record `(7.0, ((0, 1.0), (1, 1.0)))` at index 3.
2. Then `7 + 8 = 15`, record `(15.0, ((3, 1.0), (2, 1.0)))` at index 4.
3. `mean_nodes` appends a leaf holding the reciprocal of the count: `1/3 = 0.3333…` at index 5.
4. It multiplies: `15 · (1/3) = 5`. The record is `(5.0, ((4, 0.3333…), (5, 15.0)))` at index 6: the partial for the sum is the other slot's value, `1/3`, and the partial for the reciprocal leaf is 15.
5. The derivative of the mean with respect to each loss: the path from a loss leaf to the mean passes only additions (partial 1) and then the product (partial `1/3`), so it is `1·1·(1/3) = 1/3` for the first two leaves and `1·(1/3) = 1/3` for the third.
6. Check: the mean of three numbers is `(l₁+l₂+l₃)/3`, whose partial with respect to each is `1/3`. The same. The value of the mean is 5; the derivative is `1/3`. They are different things (exercise 7 of the original text).

**In Python, line by line.** Stage one of the engine: a leaf, addition, multiplication. These three functions mirror `leaf`, `add` and `mul` in `autodiff/engine.py` (lines 63 to 73), without the validation that the real `_append` (lines 53 to 60) performs.

<!-- run:NN05-05 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    total = tape[left][0] + tape[right][0]
    tape.append((total, ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


tape = []
a = leaf(tape, 3.0)
b = leaf(tape, 4.0)
s = add(tape, a, b)
p = mul(tape, a, b)
for index, record in enumerate(tape):
    print(index, record)

# Check each stored local partial by nudging one input of the primitive and holding the other.
h = 1e-6
print()
print("add: d(a+b)/da stored", tape[s][1][0][1], " nudged", round(((3.0 + h + 4.0) - (3.0 - h + 4.0)) / (2 * h), 6))
print("add: d(a+b)/db stored", tape[s][1][1][1], " nudged", round(((3.0 + 4.0 + h) - (3.0 + 4.0 - h)) / (2 * h), 6))
print("mul: d(ab)/da  stored", tape[p][1][0][1], " nudged", round(((3.0 + h) * 4.0 - (3.0 - h) * 4.0) / (2 * h), 6))
print("mul: d(ab)/db  stored", tape[p][1][1][1], " nudged", round((3.0 * (4.0 + h) - 3.0 * (4.0 - h)) / (2 * h), 6))

# The same input in both slots: two parent occurrences, not one.
sq = mul(tape, a, a)
print()
print("a*a record:", tape[sq], "-> two occurrences of handle", a)
```

<!-- out:NN05-05 -->
```text
0 (3.0, ())
1 (4.0, ())
2 (7.0, ((0, 1.0), (1, 1.0)))
3 (12.0, ((0, 4.0), (1, 3.0)))

add: d(a+b)/da stored 1.0  nudged 1.0
add: d(a+b)/db stored 1.0  nudged 1.0
mul: d(ab)/da  stored 4.0  nudged 4.0
mul: d(ab)/db  stored 3.0  nudged 3.0

a*a record: (9.0, ((0, 3.0), (0, 3.0))) -> two occurrences of handle 0
```

- `def leaf(tape, number)`: appends `(float(number), ())` and returns `len(tape) - 1`. `float(number)` turns the integer `3` into `3.0`, so every stored value has one type.
- `def add(tape, left, right)`: `left` and `right` are handles. `tape[left][0] + tape[right][0]` reads the two values and adds them. The record's parents are `((left, 1.0), (right, 1.0))`: both local partials are 1. Say: "add appends the sum, with partial one for each input, and returns the new handle."
- `def mul(tape, left, right)`: `a, b = tape[left][0], tape[right][0]` reads both values. The record is `(a * b, ((left, b), (right, a)))`: the partial for the left input is the right value, and the reverse. Say: "each slot's partial is the other slot's value."
- The four printed records are the tape: two leaves, the sum `7.0` with partials `1.0, 1.0`, the product `12.0` with partials `4.0, 3.0`.
- The four check lines compare each stored partial with a central difference of the primitive alone. `tape[s][1][0][1]` reads: record s, its parents, the first occurrence, its partial. The nudged values are `1.0, 1.0, 4.0, 3.0`.
- `sq = mul(tape, a, a)` passes the same handle twice. The record is `(9.0, ((0, 3.0), (0, 3.0)))`: two occurrences of handle 0. Nothing in `mul` treats this case specially; the two slots are recorded independently, and that is what makes `x·x` come out right later.

Stage two: the one-input primitives. `neg`, `exp`, `log` and `tanh` mirror lines 76 to 97 of the engine. `power` and `relu` are **not** in the companion engine; they are added here in the same pattern to show how an engine grows.

<!-- run:NN05-06 -->
```python
import math


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def neg(tape, node):
    tape.append((-tape[node][0], ((node, -1.0),)))
    return len(tape) - 1


def exp(tape, node):
    result = math.exp(tape[node][0])
    tape.append((result, ((node, result),)))          # the partial is the output itself
    return len(tape) - 1


def log(tape, node):
    number = tape[node][0]
    if number <= 0:
        raise ValueError("real logarithm requires a positive input")
    tape.append((math.log(number), ((node, 1.0 / number),)))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


# Two operations that the companion engine does NOT have, written in the same pattern.
def power(tape, node, exponent):
    base = tape[node][0]
    tape.append((base ** exponent, ((node, exponent * base ** (exponent - 1)),)))
    return len(tape) - 1


def relu(tape, node):
    number = tape[node][0]
    tape.append((max(number, 0.0), ((node, 1.0 if number > 0 else 0.0),)))
    return len(tape) - 1


cases = [
    ("neg", neg, lambda v: -v, 1.5),
    ("exp", exp, math.exp, 1.5),
    ("log", log, math.log, 1.5),
    ("tanh", tanh, math.tanh, 1.5),
    ("power 3", lambda t, n: power(t, n, 3), lambda v: v ** 3, 1.5),
    ("relu", relu, lambda v: max(v, 0.0), 1.5),
    ("relu", relu, lambda v: max(v, 0.0), -1.5),
]
h = 1e-6
print("operation  input   value      stored partial  nudged estimate  difference")
for name, operation, plain, at in cases:
    tape = []
    node = operation(tape, leaf(tape, at))
    value, ((parent, partial),) = tape[node]
    estimate = (plain(at + h) - plain(at - h)) / (2 * h)
    print(f"{name:9s} {at:6.2f} {value:10.6f} {partial:15.9f} {estimate:16.9f} {abs(partial - estimate):11.1e}")

print()
tape = []
try:
    log(tape, leaf(tape, -2.0))
except ValueError as error:
    print("log of -2.0 ->", type(error).__name__ + ":", error)
print("tape length after the refused operation:", len(tape), "(the leaf is there, no log record)")

# The kink of relu: the two one-sided slopes differ, so no single derivative exists at 0.
left = (max(0.0, 0.0) - max(-h, 0.0)) / h
right = (max(h, 0.0) - max(0.0, 0.0)) / h
print("relu at 0: slope from the left", left, " slope from the right", right, " this code stores 0.0")
```

<!-- out:NN05-06 -->
```text
operation  input   value      stored partial  nudged estimate  difference
neg         1.50  -1.500000    -1.000000000     -1.000000000     8.2e-11
exp         1.50   4.481689     4.481689070      4.481689070     2.6e-10
log         1.50   0.405465     0.666666667      0.666666667     4.6e-11
tanh        1.50   0.905148     0.180706639      0.180706639     6.7e-12
power 3     1.50   3.375000     6.750000000      6.749999999     6.1e-10
relu        1.50   1.500000     1.000000000      1.000000000     8.2e-11
relu       -1.50   0.000000     0.000000000      0.000000000     0.0e+00

log of -2.0 -> ValueError: real logarithm requires a positive input
tape length after the refused operation: 1 (the leaf is there, no log record)
relu at 0: slope from the left 0.0  slope from the right 1.0  this code stores 0.0
```

- Each function reads its input value, computes its output, and appends `(output, ((node, partial),))`. The trailing comma in `((node, partial),)` makes a tuple with one item; without it, Python would read the parentheses as grouping only.
- `exp` stores `result` as the partial: the derivative of `e^z` is `e^z`, which was already computed. `tanh` stores `1.0 - result * result`, again from the output. Reusing the output saves a second call of the function.
- `log` raises `ValueError` for an input that is not positive, **before** appending. The line "tape length after the refused operation: 1" shows that the tape holds the leaf and no half-made log record.
- `power(tape, node, exponent)` stores `exponent * base ** (exponent - 1)`: the power rule `d/dx xⁿ = n xⁿ⁻¹` (lessons 039 and 041). The exponent is ordinary data, not a node, so no partial is stored for it. This toy `power` states no domain, and it has one. Its real-valued power rule applies for `base > 0` with any real exponent, and for any base when the exponent is a positive integer; float evaluation can still overflow or underflow. At `base = 0` with an exponent below 1 (including exponent 0, where `x⁰ = 1` has derivative 0) the expression `base ** (exponent - 1)` raises `ZeroDivisionError: 0.0 cannot be raised to a negative power`; for a negative base and a non-integer exponent this example produces complex data. At base `-8.0` and exponent `1/3`, the **stored partial** `exponent * base ** (exponent - 1)` is `(-0.04166666666666667-0.07216878364870319j)`. The **forward value** `base ** exponent` is a different number, `(1.0000000000000002+1.7320508075688772j)`. A real engine would check the domain before appending, as `log` does.
- In the list `cases`, `lambda v: -v` is a function with no name (lesson 010): "the function that takes v and returns minus v". The table loop calls every operation with two arguments, `operation(tape, node)`, but `power` needs a third, the exponent. `lambda t, n: power(t, n, 3)` is an adapter: a two-argument function that calls `power` with the exponent fixed at 3.
- `relu` stores 1.0 for a positive input and 0.0 otherwise. ReLU, the "rectified linear unit", is `max(z, 0)`.
- The table compares each stored partial with a central difference with step `10⁻⁶`. The differences are between `0` and `6.1e-10`: agreement to the accuracy that this finite difference has.
- The last line is the kink of ReLU. At 0 the slope from the left is 0.0 and the slope from the right is 1.0, so the derivative does not exist there. This code stores 0.0, which is a **convention**, not a derivative. PyTorch's documentation states its own conventions for such points (source 2, section "Gradients for non-differentiable functions").

Stage three: the binary-loss primitive (`binary_loss`, engine lines 100 to 111).

<!-- run:NN05-07 -->
```python
import math


def naive_loss(z, y):
    p = 1.0 / (1.0 + math.exp(-z))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def stable_loss(z, y):
    return max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))


def stable_sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


print("   z   y   stable loss            naive loss              stored partial sigmoid(z)-y")
for z, y in ((0.0, 1), (2.0, 1), (2.0, 0), (-3.0, 1), (40.0, 0), (-800.0, 1), (800.0, 1)):
    try:
        naive = repr(naive_loss(z, y))
    except (OverflowError, ValueError) as error:
        naive = type(error).__name__
    print(f"{z:6.1f} {y:2d}   {stable_loss(z, y)!r:22s} {naive:23s} {stable_sigmoid(z) - y!r}")

# The stable form and the smooth form ln(1 + e^z) - y z are the same function. Check at z = 2, y = 1.
z, y = 2.0, 1
smooth = math.log(1.0 + math.exp(z)) - y * z
print()
print("smooth form ln(1+e^z) - y z :", repr(smooth))
print("stable form                 :", repr(stable_loss(z, y)))
h = 1e-6
nudged = (stable_loss(z + h, y) - stable_loss(z - h, y)) / (2 * h)
print("nudged slope at z = 2       :", round(nudged, 9), "  sigmoid(2) - 1 =", round(stable_sigmoid(z) - y, 9))
nudged0 = (stable_loss(h, 1) - stable_loss(-h, 1)) / (2 * h)
print("nudged slope at z = 0, y = 1:", round(nudged0, 9), "  sigmoid(0) - 1 =", stable_sigmoid(0.0) - 1)
```

<!-- out:NN05-07 -->
```text
   z   y   stable loss            naive loss              stored partial sigmoid(z)-y
   0.0  1   0.6931471805599453     0.6931471805599453      -0.5
   2.0  1   0.1269280110429725     0.12692801104297263     -0.11920292202211769
   2.0  0   2.1269280110429727     2.1269280110429714      0.8807970779778823
  -3.0  1   3.048587351573742      3.048587351573742       -0.9525741268224333
  40.0  0   40.0                   ValueError              1.0
-800.0  1   800.0                  OverflowError           -1.0
 800.0  1   0.0                    ValueError              0.0

smooth form ln(1+e^z) - y z : 0.1269280110429727
stable form                 : 0.1269280110429725
nudged slope at z = 2       : -0.119202922   sigmoid(2) - 1 = -0.119202922
nudged slope at z = 0, y = 1: -0.5   sigmoid(0) - 1 = -0.5
```

- `naive_loss` computes the probability first and then two logarithms. `stable_loss` is the engine's line `max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))`. `math.log1p(t)` computes `ln(1+t)` accurately when t is small (chapters 02 and 03 use it for the same loss).
- `stable_sigmoid` has two branches so that `math.exp` is only called on a number that is not positive, which cannot overflow.
- Rows 1 to 4 of the table: both forms agree to about 15 digits.
- Row `z = 40, y = 0`: the naive form raises `ValueError`. The float sigmoid of 40 is exactly 1.0, so `1 − p` is 0.0 and `math.log(0.0)` is outside the domain. The stable form returns `40.0`.
- Row `z = −800, y = 1`: the naive form raises `OverflowError` in `math.exp(800)`. The stable form returns `800.0`.
- Row `z = 800, y = 1`: naive `ValueError` again; stable `0.0`, and the stored partial is `0.0`: a saturated loss.
- The two lines "smooth form" and "stable form" differ in the last digit (`…727` against `…725`): the same real function, two float evaluation orders.
- The nudged slope at `z = 2` is `−0.119202922`, equal to `sigmoid(2) − 1`. At `z = 0`, `y = 1` it is `−0.5`, the answer to exercise 9 of the original text. Note that `z = 0` is where `max(z,0)` and `|z|` each have a kink. Their kinks cancel in the sum: the whole function is smooth there, with slope `−0.5`. Differentiating the stable formula term by term with a convention such as "derivative of max at 0 is 0, derivative of |z| at 0 is 0" would give `0 − 1 + 0 = −1`, which is wrong. That is why the engine registers the loss as **one** primitive with the derivative of the smooth function.

Stage four: `sum_nodes` and `mean_nodes` (engine lines 114 to 132), with a first small `backward` to read the derivatives. The backward pass is taught in the next two sections; here it is used only to print the result of Task C.

<!-- run:NN05-08 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def sum_nodes(tape, nodes):
    if not nodes:
        return leaf(tape, 0)
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def mean_nodes(tape, nodes):
    if not nodes:
        raise ValueError("a mean requires a nonempty list or tuple of node indices")
    total = sum_nodes(tape, nodes)
    return mul(tape, total, leaf(tape, 1.0 / len(nodes)))


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


tape = []
losses = [leaf(tape, 2.0), leaf(tape, 5.0), leaf(tape, 8.0)]
mean = mean_nodes(tape, losses)
for index, record in enumerate(tape):
    print(index, record)
gradient = backward(tape, mean)
print("mean value:", tape[mean][0])
print("adjoints  :", gradient)
print("derivative of the mean with respect to each loss leaf:", [gradient[node] for node in losses])

empty = []
zero = sum_nodes(empty, [])
print("empty sum :", empty[zero])
try:
    mean_nodes([], [])
except ValueError as error:
    print("empty mean ->", type(error).__name__ + ":", error)
```

<!-- out:NN05-08 -->
```text
0 (2.0, ())
1 (5.0, ())
2 (8.0, ())
3 (7.0, ((0, 1.0), (1, 1.0)))
4 (15.0, ((3, 1.0), (2, 1.0)))
5 (0.1234567890053333, ())
6 (5.0, ((4, 0.1234567890053333), (5, 15.0)))
mean value: 5.0
adjoints  : [0.1234567890053333, 0.1234567890053333, 0.1234567890053333, 0.1234567890053333, 0.1234567890053333, 15.0, 1.0]
derivative of the mean with respect to each loss leaf: [0.1234567890053333, 0.1234567890053333, 0.1234567890053333]
empty sum : (0.0, ())
empty mean -> ValueError: a mean requires a nonempty list or tuple of node indices
```

- `sum_nodes` starts with `total = nodes[0]` (a handle, no new record) and appends one addition per remaining node. Three nodes give two additions: records 3 and 4. For an empty list it returns a zero leaf: the empty sum is 0.
- `mean_nodes` refuses an empty list (a mean of nothing has no value), builds the sum, appends the reciprocal leaf `0.1234567890053333` (record 5), and multiplies (record 6).
- The adjoints list has one entry per record. Entries 0, 1 and 2, the three loss leaves, are each `0.1234567890053333`. Entry 5, the reciprocal leaf, has adjoint 15.0: the mean would change by 15 per unit change of that constant. The engine computes it because it is a leaf like any other; nobody has to use it.
- Because the mean is **in the graph**, its factor `1/3` reaches everything upstream automatically. A program that computes gradients for a sum of losses and forgets to divide by the count has a gradient three times too large; chapter 04 treats this difference between a sum objective and a mean objective.

**Picture.**

![Two panels. Left: the curve t = tanh(z) from z = -4 to 4 with three tangent lines: a solid orange line at z = 0 with slope 1.0000, a dashed green line at z = 1 with slope 0.4200, and a dotted purple line at z = 2.5 with slope 0.0266. Right: a plot with a logarithmic vertical axis of the local partial against z from 0 to 22. The blue curve, the real derivative 1/cosh(z)^2, falls in a straight line from 1 to about 1e-19. Orange dots, the stored float 1 - t*t, follow the curve down to about 2e-16 near z = 19 and then drop to the bottom edge, meaning a stored value of exactly 0.0.](../../figures/NN05_local_slopes.png)

Left panel first. The blue curve is tanh. Each straight line touches the curve at a black dot and has the slope that the engine stores there: `1 − t²`. At `z = 0` the slope is 1 (solid line), at `z = 1` it is 0.42 (dashed), at `z = 2.5` it is 0.0266 (dotted): the further from zero, the flatter. That is the meaning of "local partial at the current value": the same primitive stores a different number at each input. Right panel: the vertical axis is logarithmic. The blue curve is the real derivative; the orange dots are what the float formula `1 − t·t` stores. They agree until about `z = 19`, where the dots reach the grey dashed line at `2⁻⁵² ≈ 2.2·10⁻¹⁶` (`sys.float_info.epsilon`). That is the smallest nonzero value that `1 − t·t` can take here: at `z = 19` the stored t is `1 − 2⁻⁵³`, its float square is `1 − 2⁻⁵²`, and `1 − (1 − 2⁻⁵²) = 2⁻⁵²`. For larger z the dots are at the bottom edge, which stands for exactly 0.0. Conclude: a stored partial is a float evaluation of a slope, and for a saturated tanh it is zero although the real slope is positive.

**Common mistake.** Storing the local partial of tanh from a formula that is right but unnecessarily fragile, or reading a stored zero as "no dependence". The table below shows the stored partial as z grows, and what a zero does to a parameter behind it.

<!-- run:NN05-24 -->
```python
import math


def tanh_record(z):
    t = math.tanh(z)
    return t, 1.0 - t * t


print("    z    tanh(z)               stored partial 1 - t*t")
for z in (0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 18.0, 19.0, 20.0):
    t, partial = tanh_record(z)
    print(f"{z:5.1f}   {t!r:21s} {partial!r}")

# One path only: this contribution to the weight gradient is exactly zero.
w, x = 20.0, 1.0
t, partial = tanh_record(w * x)
upstream = 0.5                        # some nonzero sensitivity arriving from the loss
gradient_w = upstream * partial * x
print()
print("gradient for w behind tanh(20):", gradient_w, "-> the update w - 0.5 * gradient is", w - 0.5 * gradient_w)

# An equivalent derivative formula avoids subtracting nearly equal numbers.
u = math.exp(-2.0 * abs(w * x))
stable_partial = 4.0 * u / (1.0 + u) ** 2
print("input-based partial at z = 20:", stable_partial)
print("single-path update with this partial:", w - 0.5 * (upstream * stable_partial * x))

# Another path can still carry a gradient: L(w) = w + tanh(w).
gradient_with_branch = 1.0 + partial
print("gradient of w + tanh(w) at w = 20:", gradient_with_branch)
print("update with the direct branch:", w - 0.5 * gradient_with_branch)
```

<!-- out:NN05-24 -->
```text
    z    tanh(z)               stored partial 1 - t*t
  0.0   0.0                   1.0
  1.0   0.7615941559557649    0.41997434161402614
  3.0   0.9950547536867305    0.009866037165440211
  6.0   0.9999877116507956    2.4576547405286142e-05
 10.0   0.9999999958776927    8.244614546626394e-09
 15.0   0.9999999999998128    3.743672039036028e-13
 18.0   0.9999999999999996    8.881784197001252e-16
 19.0   0.9999999999999999    2.220446049250313e-16
 20.0   1.0                   0.0

gradient for w behind tanh(20): 0.0 -> the update w - 0.5 * gradient is 20.0
input-based partial at z = 20: 1.6993417021166355e-17
single-path update with this partial: 20.0
gradient of w + tanh(w) at w = 20: 1.0
update with the direct branch: 19.5

```

The stored partial falls from `1.0` to `8.9e-16` at `z = 18`, `2.2e-16` at `z = 19`, and exactly `0.0` at `z = 20`. In the single-path example the gradient for w is `0.5 · 0.0 · 1.0 = 0.0`, so the update leaves w at `20.0`. This describes that path. For `L(w) = w + tanh(w)`, the direct branch contributes 1: the total is `1 + 0 = 1`, and a step of size 0.5 moves w to `19.5`. Other examples in a batch can also contribute to the same parameter.

The derivative formula can be improved inside the engine. Set `u = exp(−2|z|)`. Squaring removes the sign of tanh, so `tanh²(z) = ((1−u)/(1+u))²`. Subtract from 1 over a common denominator: `1 − tanh²(z) = ((1+u)² − (1−u)²)/(1+u)² = 4u/(1+u)²`. This identity holds in real arithmetic. Evaluating its last form avoids the cancellation in `1 − t·t`; at `z = 20` it gives `1.6993417021166355e-17`. Say: "four u divided by the square of one plus u." The snippet computes it from the input without changing the chapter's reference primitive. Even with this positive partial, the displayed single-path update still rounds to `20.0`: preserving a derivative does not guarantee a representable parameter change. For much larger magnitudes, the exponential can itself underflow. Smaller initial weights and normalized inputs address saturation too.

**Why a researcher cares.** Each `backward` method in the main tutorial's NumPy Transformer is one primitive's local rule: `Linear.backward` at `code/09_transformer_numpy_backprop.py` lines 148 to 155, `ReLU.backward` at line 168, `Softmax.backward` at lines 214 to 217, and the fused `SoftmaxCrossEntropy` at lines 352 to 384. The last one is this section's binary-loss lesson at full size: softmax followed by cross-entropy is registered as one operation with the derivative "probabilities minus targets", because the separate pieces are numerically unsafe; see [Chapter 15, section 15.9](../../../tutorial/15_backprop_by_hand.md). In real research, a hand-written loss that computes `log(softmax(x))` in two steps is a classic source of `nan` in training, and the fused primitive is the repair.

## A small complete example makes the mechanics inspectable

Before tracing the validated library, this standalone program implements only leaves, addition, multiplication, and a reverse scan. All its graph entries are constructed locally with finite small values. It intentionally omits the full engine's validation and ancestor discovery so each line exposes the chain-rule operation; use the actual engine for the laboratory's interface checks.

```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1

def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0],
                 ((left, 1.0), (right, 1.0))))
    return len(tape) - 1

def multiply(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1

def reverse(tape, output, seed=1.0):
    adjoints = [0.0] * len(tape)
    adjoints[output] = seed
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
    return adjoints

tape = []
x = leaf(tape, 2)
y = leaf(tape, 3)
summed = add(tape, x, y)
output = multiply(tape, summed, x)
first = reverse(tape, output)
second = reverse(tape, output, seed=2.0)
print(tape[output][0])
print(first[x], first[y])
print(second[x], second[y])
print(first is second)
```

Expect `10.0`, `7.0 2.0`, `14.0 4.0`, and `False`. Directly, the function is `(x+y)x=x²+xy`, with derivatives 2x+y and x. The x leaf is used both inside the sum and directly by the multiplication, so its two routes must accumulate. The two backward calls create distinct lists. A doubled seed doubles sensitivities without modifying the forward value or the earlier gradient list.

The helper's `return len(tape)-1` returns a handle for the appended node. It does not return the list mutation method's result; `append` itself returns None. Each pair `(parent,partial)` is unpacked in the inner loop. The augmented assignment `+=` updates an existing numeric entry by adding another chain-rule contribution.

### Step by step: the forward pass, the graph, and the backward pass on (x + y)·x

This part slows down the chapter's program: (1) the forward pass as a tape and as a picture, (2) what an adjoint is, (3) the backward pass with the adjoint table filled by hand first, (4) the engine's numbers beside the hand table, (5) the seed, (6) why the update uses `+=`, with the bug produced for real, (7) the same request in PyTorch.

A **computation graph** is the tape drawn as a picture: one box per record, one arrow per parent occurrence, pointing from the parent to the child (the direction in which values flow). The **adjoint** of a node, for a chosen output f and seed 1, is the derivative of f with respect to that node's value: how much f changes per unit change of that node, counting every route from the node to f. This layer writes the adjoint of a node v as `bar_v`, as lesson 046 does. The **seed** is the adjoint given to the output itself before the pass starts; seed 1 asks for the derivative of f, seed c asks for the derivative of `c·f`.

**Say it aloud.**

- `bar_x`: "x bar", or "the adjoint of x". By meaning: "the sensitivity of the output to x."
- `adjoints[parent] += adjoints[child] * partial`: "the adjoint of the parent gets, added to what it has, the adjoint of the child times the local partial." By meaning: "the child tells the parent how much the output cares about the parent through this one use."
- `for child in range(len(tape) - 1, -1, -1)`: "for child from the last index down to zero". The three arguments of `range` are start, stop (not included) and step.
- Say "the adjoint of x is seven". Do not say "the gradient of x": a gradient belongs to a function (the output) and lists its derivatives with respect to the inputs; x has an adjoint, f has a gradient.
- Do not read `+=` as "equals". It is "plus-equals": add to what is there.

**How to think about it.**

1. *What kind of object is the result of `reverse`?* A list of floats, one per tape record, in tape order: the adjoint of every node for the chosen output.
2. *What are the inputs?* The tape (fixed), the handle of the output, and the seed.
3. *What is fixed and what varies?* The values and local partials on the tape are fixed by the forward pass. The backward pass only reads them. What varies is the adjoint list, which starts at zeros.
4. *In which direction does each pass go?* Forward: index 0 upward, values. Backward: last index downward, adjoints. A child must be finished before it reports to its parents.
5. *What would break it?* Overwriting with `=` in place of `+=`; processing a node before all its children have reported; reusing an old adjoint list for a new request.
6. *What is the smallest example with a shared node?* This one: x feeds the sum and the product.
7. *What is it not saying?* The backward pass does not change any value, does not update x or y, and does not need a step size.

**By hand, every step.** The function is `f = (x + y)·x` at `x = 2`, `y = 3`.

Forward pass (build the tape):

1. Record 0, leaf x: `(2.0, ())`.
2. Record 1, leaf y: `(3.0, ())`.
3. Record 2, `s = x + y`: value `2 + 3 = 5`; parents x and y with partial 1 each: `(5.0, ((0, 1.0), (1, 1.0)))`.
4. Record 3, `f = s·x`: value `5·2 = 10`; the partial for s is the value of x, 2; the partial for x is the value of s, 5: `(10.0, ((2, 2.0), (0, 5.0)))`.

Backward pass (fill the adjoint table). The table has one column per record. Write the adjoints as a list `[bar_x, bar_y, bar_s, bar_f]`.

5. Start with zeros and put the seed 1 at the output: `[0, 0, 0, 1]`.
6. Process child 3 (f), first parent occurrence `(2, 2.0)`: `bar_s = 0 + 1·2 = 2`. Table: `[0, 0, 2, 1]`.
7. Child 3, second occurrence `(0, 5.0)`: `bar_x = 0 + 1·5 = 5`. Table: `[5, 0, 2, 1]`.
8. Process child 2 (s), first occurrence `(0, 1.0)`: `bar_x = 5 + 2·1 = 7`. Table: `[7, 0, 2, 1]`. This is the step where the second route into x arrives and is **added**.
9. Child 2, second occurrence `(1, 1.0)`: `bar_y = 0 + 2·1 = 2`. Table: `[7, 2, 2, 1]`.
10. Process child 1 (y) and child 0 (x): they are leaves with no parents; nothing happens.
11. Read the answer: `∂f/∂x = bar_x = 7` and `∂f/∂y = bar_y = 2`.

Check by a different route (expand and differentiate):

12. `f = (x+y)x = x² + xy`. (Distributive law.)
13. `∂f/∂x = 2x + y = 4 + 3 = 7`. `∂f/∂y = x = 2`. The same.

Check by paths (lesson 046: the derivative is the sum over paths of the product of the local partials along each path):

14. Paths from x to f: the direct edge x → f with partial 5, and x → s → f with partials 1 and 2, product 2. Sum: `5 + 2 = 7`.
15. Paths from y to f: only y → s → f, product `1·2 = 2`.

Seed 2:

16. Start from `[0, 0, 0, 2]`. Every later number is the earlier number times 2, because each step multiplies an adjoint by a fixed partial and adds: `[14, 4, 4, 2]`. The forward value 10 does not change.

The hand table and the engine's table, side by side (the engine's column is the output of the snippet below):

| after step | by hand `[bar_x, bar_y, bar_s, bar_f]` | printed by the engine |
|---|---|---|
| seed | `[0, 0, 0, 1]` | `[0.0, 0.0, 0.0, 1.0]` |
| f → s | `[0, 0, 2, 1]` | `[0.0, 0.0, 2.0, 1.0]` |
| f → x | `[5, 0, 2, 1]` | `[5.0, 0.0, 2.0, 1.0]` |
| s → x | `[7, 0, 2, 1]` | `[7.0, 0.0, 2.0, 1.0]` |
| s → y | `[7, 2, 2, 1]` | `[7.0, 2.0, 2.0, 1.0]` |

**Picture.**

![A graph with four boxes. On the left, x with value 2 and below it y with value 3. In the lower middle, s = x + y with value 5. On the right, f = s times x with value 10. Arrows: x to s labelled partial 1, y to s labelled partial 1, s to f labelled partial 2, and x to f labelled partial 5.](../../figures/NN05_graph_forward.png)

Look first at the box x on the upper left: two arrows leave it. One goes down to the sum s, the other goes straight to the product f. Boxes hold forward values. Each arrow is one parent occurrence and carries the local partial that the child stored for that parent (the symbol ∂ on the label). The green boxes are leaves; the blue boxes are results of operations. The text tells them apart without the colour: a leaf box shows only a name and a value (`x`, `value 2`), and an operation box shows the equation that produced it (`s = x + y`, `value 5`). Conclude: the graph and the tape hold the same information, and "x is used twice" is visible as two outgoing arrows.

![Four copies of the same graph, one for each multiply-add step of the backward pass. In each copy the edge in use is drawn thick and orange and the adjoint written next to each box is updated: step 1, f sends 1 times 2 to s; step 2, f sends 1 times 5 to x; step 3, s sends 2 times 1 to x, which is added to the 5 to give 7; step 4, s sends 2 times 1 to y.](../../figures/NN05_reverse_sweep.png)

Read the four panels in order: top left, top right, bottom left, bottom right. In each panel one edge is thick: that is the parent occurrence being used. The bold text beside each box is the adjoint after that step. Information moves **against** the arrows: from f back to s and x, then from s back to x and y. In the third panel the adjoint of x is written `5 + 2·1 = 7`: the 5 that arrived in step 2 is still there, and the new contribution is added to it. Conclude: the backward pass is four multiply-add steps, one per edge, and a node with two outgoing arrows receives two contributions.

**In Python, line by line.** The chapter's program, unchanged in what it computes, with one added option `show` that prints the adjoint list after every update. The functions mirror `leaf`, `add`, `mul` and the loop of `backward` in `autodiff/engine.py` (lines 63 to 73 and 152 to 161).

<!-- run:NN05-09 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1

def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0],
                 ((left, 1.0), (right, 1.0))))
    return len(tape) - 1

def multiply(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1

def reverse(tape, output, seed=1.0, show=False):
    adjoints = [0.0] * len(tape)
    adjoints[output] = seed
    if show:
        print("start                                  adjoints =", adjoints)
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            before = adjoints[parent]
            adjoints[parent] += adjoints[child] * partial
            if show:
                print(f"child {child} -> parent {parent}: {before} + {adjoints[child]} * {partial} = "
                      f"{adjoints[parent]:4}   adjoints =", adjoints)
    return adjoints

tape = []
x = leaf(tape, 2)
y = leaf(tape, 3)
summed = add(tape, x, y)
output = multiply(tape, summed, x)
print("the tape after the forward pass:")
for index, record in enumerate(tape):
    print("  ", index, record)
print()
first = reverse(tape, output, show=True)
second = reverse(tape, output, seed=2.0)
print()
print(tape[output][0])
print(first[x], first[y])
print(second[x], second[y])
print(first is second)
```

<!-- out:NN05-09 -->
```text
the tape after the forward pass:
   0 (2.0, ())
   1 (3.0, ())
   2 (5.0, ((0, 1.0), (1, 1.0)))
   3 (10.0, ((2, 2.0), (0, 5.0)))

start                                  adjoints = [0.0, 0.0, 0.0, 1.0]
child 3 -> parent 2: 0.0 + 1.0 * 2.0 =  2.0   adjoints = [0.0, 0.0, 2.0, 1.0]
child 3 -> parent 0: 0.0 + 1.0 * 5.0 =  5.0   adjoints = [5.0, 0.0, 2.0, 1.0]
child 2 -> parent 0: 5.0 + 2.0 * 1.0 =  7.0   adjoints = [7.0, 0.0, 2.0, 1.0]
child 2 -> parent 1: 0.0 + 2.0 * 1.0 =  2.0   adjoints = [7.0, 2.0, 2.0, 1.0]

10.0
7.0 2.0
14.0 4.0
False
```

- `adjoints = [0.0] * len(tape)` creates a **new** list of zeros, one per record. Say: "adjoints is a fresh list of zeros as long as the tape."
- `adjoints[output] = seed` places the seed. This `=` is correct: it sets the starting value.
- `for child in range(len(tape) - 1, -1, -1)` visits indices 3, 2, 1, 0.
- `for parent, partial in tape[child][1]` unpacks each parent occurrence of that child. Leaves have none, so the inner loop does nothing for them.
- `adjoints[parent] += adjoints[child] * partial` is the whole chain rule. The trace lines show it four times, for example `child 2 -> parent 0: 5.0 + 2.0 * 1.0 =  7.0`: the adjoint of x was 5.0, the adjoint of the child s is 2.0, the partial is 1.0.
- `first = reverse(tape, output, show=True)` and `second = reverse(tape, output, seed=2.0)` are two separate requests. The last four printed lines are the ones the original text announces: `10.0`, then `7.0 2.0`, then `14.0 4.0`, then `False`.
- `first is second` asks whether the two names refer to the same list object (lesson 033). `False` means that each call made its own list, so the second request did not add into the first one's results.

**Common mistake.** Writing `=` where `+=` is needed. The forward value is unaffected, so nothing looks wrong until the gradient is checked.

<!-- run:NN05-10 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def multiply(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def reverse(tape, output, seed=1.0):
    adjoints = [0.0] * len(tape)
    adjoints[output] = seed
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial      # accumulate
    return adjoints


def reverse_with_bug(tape, output, seed=1.0):
    adjoints = [0.0] * len(tape)
    adjoints[output] = seed
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            before = adjoints[parent]
            adjoints[parent] = adjoints[child] * partial       # BUG: overwrite
            if before != 0.0:
                print(f"  child {child} overwrote the adjoint of node {parent}: {before} was replaced by {adjoints[parent]}")
    return adjoints


def build(x_value, y_value):
    tape = []
    x = leaf(tape, x_value)
    y = leaf(tape, y_value)
    output = multiply(tape, add(tape, x, y), x)
    return tape, x, y, output


tape, x, y, output = build(2, 3)
good = reverse(tape, output)
print("with +=   : df/dx =", good[x], "  df/dy =", good[y])
print("with =    :")
bad = reverse_with_bug(tape, output)
print("            df/dx =", bad[x], "  df/dy =", bad[y])

# An outside check that uses neither routine: nudge x, rebuild, divide.
h = 1e-6
up = build(2 + h, 3)
down = build(2 - h, 3)
estimate = (up[0][up[3]][0] - down[0][down[3]][0]) / (2 * h)
print("nudged    : df/dx =", round(estimate, 6))
print("the forward value is the same in both cases:", tape[output][0])
```

<!-- out:NN05-10 -->
```text
with +=   : df/dx = 7.0   df/dy = 2.0
with =    :
  child 2 overwrote the adjoint of node 0: 5.0 was replaced by 2.0
            df/dx = 2.0   df/dy = 2.0
nudged    : df/dx = 7.0
the forward value is the same in both cases: 10.0
```

`reverse_with_bug` is `reverse` with one character removed. It reports the moment of damage: when child 2 (the sum) sends its contribution to node 0 (x), the 5.0 that the product had already delivered is replaced by 2.0. The result is `df/dx = 2.0` in place of `7.0`. `df/dy` is still right (`2.0`), because y is used once: the bug shows only where a node is used more than once. The nudged estimate, computed by rebuilding the tape at `x = 2 ± 10⁻⁶` and dividing, is `7.0` and exposes the bug. How to notice in practice: a gradient check passes for parameters used once and fails for shared ones. The repair is the `+`.

The same requests in PyTorch, for comparison with a production engine (64-bit floats so that the numbers match Python's):

<!-- run:NN05-11 -->
```python
import torch

x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
y = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)

output = (x + y) * x
print("value:", output.item())
output.backward()
print("after one backward call   : x.grad =", x.grad.item(), "  y.grad =", y.grad.item())

# PyTorch keeps one accumulator per leaf. A second request ADDS to it.
output = (x + y) * x
output.backward()
print("after a second call       : x.grad =", x.grad.item(), "  y.grad =", y.grad.item())

# Clearing the accumulators and using seed 2 reproduces the chapter's second call.
x.grad = None
y.grad = None
output = (x + y) * x
output.backward(gradient=torch.tensor(2.0, dtype=torch.float64))
print("cleared, then seed 2      : x.grad =", x.grad.item(), "  y.grad =", y.grad.item())

# By default saved backward tensors are released; this product needs them again.
try:
    output.backward()
except RuntimeError as error:
    print("second backward on the same graph ->", type(error).__name__)

# Addition by a constant needs no saved tensor here, so this graph can be traversed twice.
a = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
b = a + 1.0
b.backward()
print("addition, first backward  : a.grad =", a.grad.item())
b.backward()
print("addition, second backward : a.grad =", a.grad.item())
print("addition grad_fn remains present:", b.grad_fn is not None)
```

<!-- out:NN05-11 -->
```text
value: 10.0
after one backward call   : x.grad = 7.0   y.grad = 2.0
after a second call       : x.grad = 14.0   y.grad = 4.0
cleared, then seed 2      : x.grad = 14.0   y.grad = 4.0
second backward on the same graph -> RuntimeError
addition, first backward  : a.grad = 1.0
addition, second backward : a.grad = 2.0
addition grad_fn remains present: True

```

- PyTorch is used here only as an outside comparison, so a few of its object methods appear although this chapter's own engine uses plain functions. `torch.tensor(2.0, dtype=torch.float64, ...)` makes a tensor holding one 64-bit float. `.item()` returns the single number inside a one-element tensor as a Python float, as for a NumPy array in lesson 023. `x.grad` is an attribute: a value stored on the tensor x, read with a dot.
- `requires_grad=True` marks a leaf whose adjoint is wanted. `output.backward()` runs the reverse pass with seed 1 and stores the leaf adjoints in `x.grad` and `y.grad`: `7.0` and `2.0`, as by hand.
- After a second forward and backward, `x.grad` is `14.0`. PyTorch keeps **one accumulator per leaf** and adds every request into it: the documentation of `Tensor.backward` says "This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it" (source 3). The chapter's engine made the opposite design choice: each call returns a fresh list.
- With the accumulators cleared and `gradient=torch.tensor(2.0, ...)` as the seed, the result is `14.0` and `4.0`: the chapter's seed-2 call.
- PyTorch releases saved tensors needed by backward by default. A second traversal fails if it needs those released tensors, as the product here does. This does not mean all graph structure disappears. The addition `b = a + 1` needs no saved tensor here: both calls succeed, `a.grad` grows from 1.0 to 2.0, and `b.grad_fn` remains present. The tape here is a plain list that nobody frees; calling `reverse` twice is allowed. Source 2 explains saved tensors; this snippet checks both cases.

**Why a researcher cares.** Three places in the main tutorial are this section at full size. (1) A residual connection `y = x + f(x)` uses x twice, so its backward rule is `dx = dy + f.backward(dy)`: [Chapter 15, section 15.8, item (i)](../../../tutorial/15_backprop_by_hand.md). (2) In self-attention, the same input x feeds the query, key and value projections, and the code adds the three gradients: `code/09_transformer_numpy_backprop.py` lines 295 to 298, with the comment "x fed three linear layers, so three gradients flow back into it and add". (3) The base class requires accumulation for parameters: lines 33 to 35, "backward() must ADD into self.grads (so gradients from several uses of a module, e.g. tied weights, sum up)". The price of accumulation in a framework is that old gradients must be cleared before each step: `opt.zero_grad()` at `code/03_train_tiny_gpt.py` line 141, directly before `loss.backward()` at line 142. Forgetting that call makes each update use accumulated gradients. The loss can still fall, so inspect gradient buffers as well as the loss. For `L(w) = exp(w)`, start at `w = 0` with step size 0.1 and an uncleared buffer. The first gradient is 1, giving `w = −0.1`; the next buffer is `1 + exp(−0.1) ≈ 1.904837418`, giving `w ≈ −0.290483742`. The losses fall from 1 to about 0.904837418 and then 0.747901689, despite the unintended accumulation.

## The validated backward pass has a precise contract

The full engine first validates the entire tape's record structure and earlier-parent rule, including disconnected records. It then finds the selected output's ancestors, allocates fresh zero adjoints, and sets that output's seed. Descending list order processes the already topologically ordered graph, skipping nodes outside the ancestor set. For every retained dependency occurrence, it adds `child_adjoint×local_partial` to the parent's adjoint.

The distinction between ancestor discovery and gradient propagation matters. A set is appropriate for recording whether a node has been visited during discovery. It is inappropriate for deleting repeated argument occurrences in a node's derivative rule. The same node may need to be discovered once but receive several numerical contributions.

Every stored node gets one adjoint entry in the result. Unrelated nodes and later descendants of the chosen output remain zero, since the chosen output does not depend on them. Two calls do not accumulate into one shared gradient buffer. A backward pass leaves the tape unchanged even if a nonfinite accumulation triggers an error.

Under ordinary constant-time indexing and set operations, validation, ancestor discovery, and the reverse scan take O(V+E) work for V tape nodes and E dependency occurrences. Memory is also proportional to the recorded graph and adjoint arrays. This statement concerns scalar primitives; a future array primitive must account for its kernel's arithmetic and storage costs separately.

### Step by step: the order of the backward pass, ancestors, and the contract

This part slows down seven ideas: (1) what a topological order is and how to find one by hand, (2) how a depth-first walk finds one, and why that is correct, (3) what goes wrong in a wrong order, on a graph where a node is used twice, (4) why the tape needs no search at all, (5) ancestor discovery and why a set is right there and wrong for parent occurrences, (6) the contract: fresh result, zeros for unrelated nodes, unchanged tape, validation first, (7) the cost O(V+E).

The example graph is the one of lesson 046 and of the chapter's negative control: `q = x·x`, `r = 3q`, `s = q + x`, `L = r + s`, at `x = 2`. The node q is used twice (by r and by s), and x is used three times (twice by q, once by s).

**Say it aloud.**

- "A topological order lists every node once, with every parent before each of its children." By meaning: "an order in which each value can be computed when its turn comes, because everything it needs is already there."
- "Reverse topological order": the same list read backward: every child before each of its parents.
- "Depth-first": "go as far back along the parents as possible before trying the next parent."
- `O(V+E)`: "order V plus E". By meaning: "the work grows in proportion to the number of nodes plus the number of parent occurrences."
- "Ancestor of the output": a node from which the output can be reached by following arrows forward; the output itself is included in the engine's set.
- Do not say "the order does not matter because addition commutes". In exact arithmetic, the order of additions into one node does not affect their sum. With floats, it can change rounding or overflow: `(1e16 + (-1e16)) + 1.0` gives `1.0`, but `(1e16 + 1.0) + (-1e16)` gives `0.0`. Processing a **node** before its children finish is a separate error: it can lose whole contributions.

**How to think about it.**

1. *What kind of object is a topological order?* A list of all the nodes: one arrangement out of many. A graph usually has several valid orders.
2. *What must hold?* For every edge parent → child, the parent's position is smaller than the child's position.
3. *When does one exist?* Exactly when the graph has no directed cycle (lesson 020). A computation cannot contain a cycle, since a value cannot be computed from itself.
4. *What does the backward pass need from it?* When a node is processed, its adjoint must already be complete: every child must have reported. Children come later in a topological order, so reading the order backward processes them first.
5. *What would break it?* Processing a node while one of its children is still unprocessed. The node passes on an incomplete adjoint; the late contribution arrives at the node but is never passed on.
6. *What is the smallest example?* A chain x → q: the order is x, q.
7. *What is it not saying?* A topological order says nothing about the values or the partials. A graph can have a perfect order and wrong derivative rules.

**By hand, every step.** Task A: find a topological order of the graph by hand, by the rule of lesson 020 ("repeatedly take a node none of whose parents remain").

1. List each node with its parents. x: none. three (the constant 3): none. q: x, x. r: three, q. s: q, x. L: r, s.
2. Nodes with no parents: x and three. Take x. Order so far: x.
3. Take three. Order: x, three.
4. Remaining nodes whose parents are all taken: q (its parents are x and x). Take q. Order: x, three, q.
5. Now r (parents three, q) and s (parents q, x) are both available. Take r, then s. Order: x, three, q, r, s.
6. L (parents r, s) is available. Order: x, three, q, r, s, L.
7. Check every edge: x before q; three before r; q before r; q before s; x before s; r before L; s before L. All hold.
8. A different valid order: three, x, q, s, r, L. Topological orders are not unique.

Task B: the depth-first walk. The rule: to visit a node, first visit each of its parents, then write the node down; never visit a node twice.

1. Visit L. Its parents are r and s. Go to r first.
2. Visit r. Its parents are three and q. Go to three.
3. Visit three. No parents. Write: three.
4. Back in r. Go to q.
5. Visit q. Its parents are x and x. Go to x.
6. Visit x. No parents. Write: three, x.
7. Back in q. The second parent is x again: already visited, skip.
8. All parents of q are written. Write: three, x, q.
9. Back in r. All parents written. Write: three, x, q, r.
10. Back in L. Go to s.
11. Visit s. Its parents q and x are both already visited: skip both. Write: three, x, q, r, s.
12. Back in L. Write: three, x, q, r, s, L.
13. The backward pass uses the reverse: L, s, r, q, x, three.

Why the depth-first walk gives a valid order (the proof, slowed down).

- To show: in the written list, every parent appears before its child.
- Assumed: the graph has no directed cycle; the walk follows the rule above.

1. A node is written at the end of its own visit, after the loop over its parents has finished. (That is the rule.)
2. Take any edge p → c (p is a parent of c). During the visit of c, the walk reaches p in the loop. There are two cases.
3. Case 1: p was not visited before. Then the walk visits p now, and that visit ends, with p written, before the loop over c's parents continues. So p is written before c.
4. Case 2: p was visited before. Either its visit has ended, and then p is already written, before c. Or its visit has started and not ended.
5. The second possibility in step 4 cannot occur. If the visit of p were still running while c is being visited, then c was reached from p by following parent links: c would be an ancestor of p. Together with the edge p → c this is a directed cycle. The graph has none. (This is the only place where "no cycle" is used.)
6. So in every case p is written before c. The visited-node guard also ensures each reachable node is written once. Together these facts give a topological order of the selected output's ancestors.
7. The "never visit twice" rule is required for the subsequent accumulating sweep as well as for cost. Without it, this walk writes `three, x, x, q, r, x, x, q, x, s, L`. In reverse, s sends 1 to q and 1 to x; the first processing of q sends `1·2 + 1·2 = 4` to x. Then r raises q's adjoint to 4, and processing q again sends `4·2 + 4·2 = 16`. The result is `1 + 4 + 16 = 21`, instead of 17. With the guard, each node is processed once and each edge is examined once, so the walk costs O(V+E).

Task C: the backward pass in the valid order L, s, r, q, x on the values `x=2, q=4, r=12, s=6, L=18`. Local partials: L has 1 for r and 1 for s; r = 3q has 3 for q (and 4 for the constant); s = q + x has 1 for q and 1 for x; q = x·x has 2 and 2 for x.

1. Seed: `bar_L = 1`.
2. Process L: `bar_r = 0 + 1·1 = 1`; `bar_s = 0 + 1·1 = 1`.
3. Process s (adjoint 1): `bar_q = 0 + 1·1 = 1`; `bar_x = 0 + 1·1 = 1`.
4. Process r (adjoint 1): `bar_q = 1 + 1·3 = 4`; the constant gets `0 + 1·4 = 4`.
5. Process q (adjoint 4, now complete: both children r and s have reported): `bar_x = 1 + 4·2 = 9`, then `bar_x = 9 + 4·2 = 17`.
6. Process x: a leaf. Answer `dL/dx = 17`.
7. Check: `L = 3x² + x² + x = 4x² + x`, so `dL/dx = 8x + 1 = 17`.

Task D: the same pass in the invalid order L, r, q, s, x, where q is processed before its child s.

1. Seed: `bar_L = 1`. Process L: `bar_r = 1`, `bar_s = 1`.
2. Process r: `bar_q = 0 + 1·3 = 3`.
3. Process q with adjoint 3 (incomplete: s has not reported): `bar_x = 0 + 3·2 + 3·2 = 12`.
4. Process s: `bar_q = 3 + 1·1 = 4` and `bar_x = 12 + 1·1 = 13`.
5. q's adjoint is now 4, which is correct, but q has already been processed and is not processed again. The extra 1 that arrived at q was never multiplied by q's partials and sent on to x.
6. Result: `dL/dx = 13`. The missing amount is `1·(2+2) = 4`, and `13 + 4 = 17`.

Why reverse topological order is correct (the proof, slowed down).

- To show: in exact real arithmetic, for a fixed seed c and selected output f, when node v is processed, `bar_v = c·∂f/∂v`.
- Assumed: every primitive is differentiable at its stored inputs and its local partial is correct; the backward pass processes the ancestors of f, including f itself, once in reverse topological order; all adjoints start at zero except `bar_f = c`; every update adds a contribution. This proof concerns exact arithmetic. Float evaluation adds rounding error, as the seed-rule proof in Problem 7 illustrates.

1. For an ancestor v other than f, the multivariable chain rule gives `∂f/∂v = Σ over uses [∂f/∂child × local partial]`. Include every occurrence of v in a child that is an ancestor of f. Other children have no route to f and contribute zero.
2. Start: f is first in this restricted reverse order. Its derivative with respect to itself is 1, so `bar_f = c = c·1`. The claim holds at the output for any c.
3. Induction step: suppose the claim holds for the nodes already processed. Every child of the next node v that can affect f has been processed, because it comes earlier in the reverse order.
4. Each such child adds `c·∂f/∂child × partial` to `bar_v`, once per occurrence of v among its parents.
5. The sum is `c·Σ [∂f/∂child × partial] = c·∂f/∂v`. Thus the claim holds for v.
6. By induction it holds for every ancestor. Non-ancestors stay zero because the restricted sweep never sends a contribution to them. A full reverse tape scan gives the same result in exact arithmetic: nodes after f start with zero and send zero before f is processed. The order is used in step 3, addition in step 4, and the chain rule in steps 1 and 5.

With seed 2 in the earlier example, `bar_x = 14 = 2·7`; the derivative of f itself remains 7. The seed asks for the derivative of `2f`.

**In Python, line by line.** First the depth-first walk, on a graph stored by name. This is the representation used by object-based engines such as micrograd, whose `backward` builds a topological order with a recursive helper before the reverse sweep (source 4). The tape engine of this chapter does not need the walk; it is here so that you can see what the tape's append order replaces.

<!-- run:NN05-12 -->
```python
# The graph of L = 3q + (q + x) with q = x*x, stored by NAME: each node lists its parents.
parents = {
    "L": ["r", "s"],
    "r": ["three", "q"],
    "s": ["q", "x"],
    "q": ["x", "x"],
    "x": [],
    "three": [],
}

order = []          # the topological order being built
visited = set()     # names whose walk has started


def visit(name, depth=0):
    indent = "  " * depth
    if name in visited:
        print(f"{indent}visit {name}: already visited, return")
        return
    print(f"{indent}visit {name}: mark it, then visit its parents {parents[name]}")
    visited.add(name)
    for parent in parents[name]:
        visit(parent, depth + 1)
    order.append(name)
    print(f"{indent}all parents of {name} are placed -> append {name}; order = {order}")


visit("L")
print()
print("topological order        :", order)
print("reverse (backward) order :", order[::-1])

position = {name: i for i, name in enumerate(order)}
ok = all(position[parent] < position[child] for child in parents for parent in parents[child])
print("every parent comes before its child:", ok)
```

<!-- out:NN05-12 -->
```text
visit L: mark it, then visit its parents ['r', 's']
  visit r: mark it, then visit its parents ['three', 'q']
    visit three: mark it, then visit its parents []
    all parents of three are placed -> append three; order = ['three']
    visit q: mark it, then visit its parents ['x', 'x']
      visit x: mark it, then visit its parents []
      all parents of x are placed -> append x; order = ['three', 'x']
      visit x: already visited, return
    all parents of q are placed -> append q; order = ['three', 'x', 'q']
  all parents of r are placed -> append r; order = ['three', 'x', 'q', 'r']
  visit s: mark it, then visit its parents ['q', 'x']
    visit q: already visited, return
    visit x: already visited, return
  all parents of s are placed -> append s; order = ['three', 'x', 'q', 'r', 's']
all parents of L are placed -> append L; order = ['three', 'x', 'q', 'r', 's', 'L']

topological order        : ['three', 'x', 'q', 'r', 's', 'L']
reverse (backward) order : ['L', 's', 'r', 'q', 'x', 'three']
every parent comes before its child: True
```

- `parents` is a dictionary from a node's name to the list of its parents' names. `"q": ["x", "x"]` lists x twice: two occurrences.
- `visited` is a set of names. `order` is the list being built.
- `def visit(name, depth=0)`: if the name is already in `visited`, return at once. Otherwise add it to `visited`, call `visit` on each parent (this is the recursion: the function calls itself, lesson 046), and after the loop append the name to `order`. The parameter `depth` only controls the indentation of the trace: the first call gets the default 0, and each call passes `depth + 1` to the calls it makes, so a parent's lines are indented one step further than its child's.
- Why `order.append(name)` waits: a call of `visit` does not return until every line of its body has run, and the loop in its body makes one inner call per parent. So the call for q, for example, is paused at its loop while the call for x runs to its end (which appends x); only after the loop has finished does the call for q reach `order.append("q")`. In the trace this is the line "all parents of q are placed", which comes after the lines of x and at q's own indentation.
- Read the trace as the hand walk of Task B. The indentation shows how deep the recursion is. A line ending "already visited, return" appears three times: "visit x: already visited, return" once inside q (its second occurrence of x), and inside s once for q ("visit q: already visited, return") and once for x ("visit x: already visited, return").
- `order[::-1]` is the list reversed: a slice with step −1.
- The last three lines build a dictionary `position` from name to index and check with `all(...)` that every parent's position is smaller than its child's. It prints `True`.

What goes wrong without a valid order, on the same graph:

<!-- run:NN05-13 -->
```python
values = {"x": 2.0, "three": 3.0, "q": 4.0, "r": 12.0, "s": 6.0, "L": 18.0}
# For each node: its parent occurrences, each with the local partial at these values.
edges = {
    "L": [("r", 1.0), ("s", 1.0)],
    "r": [("three", 4.0), ("q", 3.0)],
    "s": [("q", 1.0), ("x", 1.0)],
    "q": [("x", 2.0), ("x", 2.0)],
    "x": [],
    "three": [],
}


def sweep(order, show=False):
    adjoint = {name: 0.0 for name in values}
    adjoint["L"] = 1.0
    for child in order:
        if show:
            print(f"  process {child:5s} with adjoint {adjoint[child]}")
        for parent, partial in edges[child]:
            adjoint[parent] += adjoint[child] * partial
    return adjoint


valid = ["L", "s", "r", "q", "three", "x"]       # the reverse of a topological order
invalid = ["L", "r", "q", "s", "three", "x"]     # q is processed before its child s

print("valid order", valid)
good = sweep(valid, show=True)
print("  dL/dx =", good["x"], "  adjoint of q =", good["q"])
print()
print("invalid order", invalid)
bad = sweep(invalid, show=True)
print("  dL/dx =", bad["x"], "  adjoint of q =", bad["q"])
print()
print("direct derivative of 4x^2 + x at x = 2:", 8 * 2.0 + 1)
print("the invalid order lost", good["x"] - bad["x"], "= the contribution that reached q after q had been processed")
```

<!-- out:NN05-13 -->
```text
valid order ['L', 's', 'r', 'q', 'three', 'x']
  process L     with adjoint 1.0
  process s     with adjoint 1.0
  process r     with adjoint 1.0
  process q     with adjoint 4.0
  process three with adjoint 4.0
  process x     with adjoint 17.0
  dL/dx = 17.0   adjoint of q = 4.0

invalid order ['L', 'r', 'q', 's', 'three', 'x']
  process L     with adjoint 1.0
  process r     with adjoint 1.0
  process q     with adjoint 3.0
  process s     with adjoint 1.0
  process three with adjoint 4.0
  process x     with adjoint 13.0
  dL/dx = 13.0   adjoint of q = 4.0

direct derivative of 4x^2 + x at x = 2: 17.0
the invalid order lost 4.0 = the contribution that reached q after q had been processed
```

- `edges` holds, for each node, its parent occurrences with the local partial at `x = 2`. `sweep(order)` is the backward loop, processing nodes in whatever order it is given.
- Valid order: the trace shows q processed with adjoint `4.0`, and `dL/dx = 17.0`.
- Invalid order: q is processed with adjoint `3.0`. At the end the adjoint of q reads `4.0` (the late contribution did arrive), yet `dL/dx = 13.0`. A final table of adjoints can look right at an inner node and be wrong at the leaves.
- The last line names the loss: `4.0`, as in Task D.

There is a second way to be correct without an order: never accumulate at inner nodes, and push every single contribution all the way to the leaves the moment it appears. That computes one product per **path**. The next snippet counts the work on a chain where each node uses the previous one twice.

<!-- run:NN05-14 -->
```python
def chain(doublings):
    """Tape for x, then y1 = x + x, y2 = y1 + y1, ... Each node uses the previous one twice."""
    tape = [(1.0, ())]
    for _ in range(doublings):
        last = len(tape) - 1
        tape.append((tape[last][0] + tape[last][0], ((last, 1.0), (last, 1.0))))
    return tape


def reverse_sweep(tape):
    """One visit per node, in reverse order: each edge is used once."""
    adjoints = [0.0] * len(tape)
    adjoints[-1] = 1.0
    updates = 0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
            updates += 1
    return adjoints[0], updates


def push_every_path(tape):
    """No order: push each contribution all the way down as soon as it appears."""
    adjoints = [0.0] * len(tape)
    updates = 0
    stack = [(len(tape) - 1, 1.0)]
    while stack:
        node, amount = stack.pop()
        adjoints[node] += amount
        for parent, partial in tape[node][1]:
            updates += 1
            stack.append((parent, amount * partial))
    return adjoints[0], updates


print("doublings  dy/dx      updates (reverse sweep)  updates (every path)")
for n in (1, 2, 3, 5, 10, 15, 18):
    tape = chain(n)
    a, cheap = reverse_sweep(tape)
    b, costly = push_every_path(tape)
    print(f"{n:9d} {a:9.1f} {cheap:20d} {costly:22d}   same answer: {a == b}")
```

<!-- out:NN05-14 -->
```text
doublings  dy/dx      updates (reverse sweep)  updates (every path)
        1       2.0                    2                      2   same answer: True
        2       4.0                    4                      6   same answer: True
        3       8.0                    6                     14   same answer: True
        5      32.0                   10                     62   same answer: True
       10    1024.0                   20                   2046   same answer: True
       15   32768.0                   30                  65534   same answer: True
       18  262144.0                   36                 524286   same answer: True
```

- `chain(n)` builds x and then n nodes `y ← y + y`. Each record has two parent occurrences of the previous record.
- `reverse_sweep` is the tape loop; it counts one update per edge: `2n`.
- `push_every_path` keeps a stack of `(node, amount)` pairs and, for each, pushes `amount × partial` to each parent occurrence. It reaches the same `dy/dx = 2ⁿ` but its update count is `2ⁿ⁺¹ − 2`: 524,286 for `n = 18` against 36.
- The lesson: accumulation at a node (`+=`) followed by one outgoing message is what makes reverse mode cost O(V+E). Without it the cost is the number of paths, which can grow exponentially with depth.

![A plot with a logarithmic vertical axis. Horizontal axis: n, the number of doublings, from 1 to 20. Blue round markers joined by a solid line: 2n steps for the reverse topological sweep, reaching 40 at n = 20. Orange square markers joined by a dashed line: 2 to the power n+1, minus 2, steps for pushing every path, reaching about 2 million at n = 20. Annotations mark n = 18: 36 steps and 524,286 steps.](../../figures/NN05_path_count.png)

**Picture.** The horizontal axis is the depth n of the doubling chain; the vertical axis, logarithmic, is the number of multiply-add steps in the backward pass. Look at the two markers above `n = 18`: 36 steps for the sweep (round markers, solid line) and 524,286 for the path method (square markers, dashed line). On a logarithmic axis the dashed line is straight, which is what exponential growth looks like; the solid line bends over because `2n` grows slowly. Both methods return the same derivative. Conclude: the order is what allows each node to be finished once, and that is the difference between linear and exponential work.

![Left: the graph of L = 3q + (q + x) with q = x times x at x = 2. Boxes show each node's value and adjoint: x value 2 adjoint 17; q value 4 adjoint 4; r = 3q value 12 adjoint 1; s = q + x value 6 adjoint 1; L value 18 adjoint 1. Two arrows go from x to q, each with partial 2; q to r has partial 3; q to s has partial 1; x to s has partial 1; r and s to L have partial 1. Right: two bars for the computed dL/dx: 17 for the valid order L, s, r, q, x and 13 for the invalid order L, r, q, s, x, with a dotted line at the true derivative 17.](../../figures/NN05_shared_node_order.png)

**Picture.** Left panel first: find q in the middle. Two arrows enter it from x (x is in both slots of the product) and two arrows leave it (to r and to s). Each box shows the forward value and the correct adjoint; each arrow shows its local partial. The purple line at the top spells out the two sums: `bar_q = 1·3 + 1·1 = 4` and `bar_x = 4·2 + 4·2 + 1·1 = 17`. Right panel: the two bars are the results of the snippet above; the hatched bar is the invalid order. Its height, 13, is `3·2 + 3·2 + 1`: q passed on 3 when it should have waited for 4. Conclude: a node used twice must hear from both users before it speaks.

Now the tape engine's `backward`, mirrored from `autodiff/engine.py` lines 135 to 162 with its record validation and `finite_number`. The tape, output-index and seed checks are written inline here; the library puts the first two in helpers. The tape needs no depth-first walk: every record was appended after its parents, so index order is already topological, and `range(len(tape) - 1, -1, -1)` is a reverse topological order.

<!-- run:NN05-15 -->
```python
import math


def finite_number(number):
    try:
        return type(number) in (int, float) and math.isfinite(number)
    except OverflowError:
        return False


def validate(tape):
    if type(tape) is not list:
        raise ValueError("a tape must be a plain list")
    for index, node in enumerate(tape):
        if (type(node) is not tuple or len(node) != 2 or not finite_number(node[0])
                or type(node[1]) is not tuple):
            raise ValueError(f"invalid node record at index {index}")
        for edge in node[1]:
            if (type(edge) is not tuple or len(edge) != 2
                    or type(edge[0]) is not int or not 0 <= edge[0] < index
                    or not finite_number(edge[1])):
                raise ValueError(f"invalid parent edge at index {index}")


def backward(tape, output, seed=1.0, show=False):
    validate(tape)
    if type(output) is not int or not 0 <= output < len(tape):
        raise ValueError("node index must be an existing nonnegative integer, not a boolean")
    if not finite_number(seed):
        raise ValueError("the backward seed must be finite and numeric")
    ancestors, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node in ancestors:
            continue
        ancestors.add(node)
        pending.extend(parent for parent, _ in tape[node][1])
    if show:
        print("ancestors of node", output, ":", sorted(ancestors))
    gradient = [0.0] * len(tape)
    gradient[output] = float(seed)
    for node in range(len(tape) - 1, -1, -1):
        if node not in ancestors:
            continue
        for parent, partial in tape[node][1]:
            updated = gradient[parent] + gradient[node] * partial
            if not math.isfinite(updated):
                raise ValueError("backward accumulation produced a nonfinite derivative")
            gradient[parent] = updated
    return gradient


# index: 0 x=2   1 y=3   2 u=7 (unrelated leaf)   3 s=x+y   4 f=s*x   5 g=f*u (a later descendant of f)
tape = [(2.0, ()), (3.0, ()), (7.0, ()),
        (5.0, ((0, 1.0), (1, 1.0))),
        (10.0, ((3, 2.0), (0, 5.0))),
        (70.0, ((4, 7.0), (2, 10.0)))]
copy_before = list(tape)

first = backward(tape, 4, show=True)
print("adjoints for output f (node 4):", first)
second = backward(tape, 4, seed=-3.0)
print("same request with seed -3     :", second)
third = backward(tape, 5, show=True)
print("adjoints for output g (node 5):", third)
print("three calls returned three different lists:",
      first is not second and second is not third and first is not third)
print("the tape is unchanged:", tape == copy_before)

edges_used = sum(len(tape[node][1]) for node in (0, 1, 3, 4))
print("work for output f: 4 ancestor nodes,", edges_used, "parent occurrences ->", edges_used, "multiply-add steps")

# A record that points forward (parent index 3 inside record 1) is refused before any arithmetic.
broken = [(2.0, ()), (4.0, ((3, 1.0),)), (1.0, ()), (1.0, ())]
try:
    backward(broken, 1)
except ValueError as error:
    print("forward reference ->", type(error).__name__ + ":", error)

# A boolean is not accepted as a number even though Python lets True act as 1.
try:
    backward([(True, ())], 0)
except ValueError as error:
    print("boolean value     ->", type(error).__name__ + ":", error)

square = [(2.0, ()), (4.0, ((0, 2.0), (0, 2.0)))]
for label, candidate, output, seed in (
    ("tuple tape", tuple(square), 1, 1.0),
    ("negative output", square, -1, 1.0),
    ("boolean output", square, True, 1.0),
    ("nan seed", square, 1, float("nan")),
    ("boolean seed", square, 1, True),
):
    try:
        backward(candidate, output, seed)
    except ValueError as error:
        print(label, "->", type(error).__name__ + ":", error)
```

<!-- out:NN05-15 -->
```text
ancestors of node 4 : [0, 1, 3, 4]
adjoints for output f (node 4): [7.0, 2.0, 0.0, 2.0, 1.0, 0.0]
same request with seed -3     : [-21.0, -6.0, 0.0, -6.0, -3.0, 0.0]
ancestors of node 5 : [0, 1, 2, 3, 4, 5]
adjoints for output g (node 5): [49.0, 14.0, 10.0, 14.0, 7.0, 1.0]
three calls returned three different lists: True
the tape is unchanged: True
work for output f: 4 ancestor nodes, 4 parent occurrences -> 4 multiply-add steps
forward reference -> ValueError: invalid parent edge at index 1
boolean value     -> ValueError: invalid node record at index 0
tuple tape -> ValueError: a tape must be a plain list
negative output -> ValueError: node index must be an existing nonnegative integer, not a boolean
boolean output -> ValueError: node index must be an existing nonnegative integer, not a boolean
nan seed -> ValueError: the backward seed must be finite and numeric
boolean seed -> ValueError: the backward seed must be finite and numeric

```

- `finite_number(number)` accepts only values whose type is exactly `int` or `float` and that are finite. `type(True) is bool`, so a boolean is refused although Python would let `True` act as 1 in arithmetic.
- `validate(tape)` first requires a plain list, then checks every record: a 2-tuple, a finite value, a tuple of edges, each edge a 2-tuple whose parent index is an `int` with `0 <= parent < index`, and a finite partial. It runs **before** any arithmetic and over the whole tape, including records unrelated to the requested output.
- Before discovery, `backward` checks the request: the output must be an existing nonnegative integer index other than a Boolean, and the seed must be a finite `int` or `float` other than a Boolean. The final five lines show invalid requests rejected with `ValueError`.
- Ancestor discovery: `pending` is a list used as a stack, starting with the output. Each pass takes one node; if it is already in the set `ancestors` it is skipped; otherwise it is added and its parents are pushed. For output f (node 4) the set is `[0, 1, 3, 4]`: node 2 (an unrelated leaf u) and node 5 (g, a later node that uses f) are not ancestors.
- `gradient = [0.0] * len(tape)` allocates fresh zeros for **every** record, ancestors or not. `gradient[output] = float(seed)` places the seed.
- The reverse loop skips non-ancestors with `continue`. For the others it computes `updated = gradient[parent] + gradient[node] * partial`, refuses a non-finite result, and stores it. This is `+=` written in two steps so that the check can sit between them.
- First call: `[7.0, 2.0, 0.0, 2.0, 1.0, 0.0]`. The unrelated leaf (index 2) and the later descendant g (index 5) have adjoint 0.0. This is exercise 4 of the original text: f does not depend on u, and f does not depend on g; dependence has a direction.
- Seed −3: every entry is multiplied by −3: `[-21.0, -6.0, 0.0, -6.0, -3.0, 0.0]`.
- Output g: now all six nodes are ancestors. `bar_f = 7`, `bar_u = 10`, and x gets `7·7 = 49`.
- "three calls returned three different lists: True" and "the tape is unchanged: True" are two items of the contract: no shared accumulator, no mutation of the record. The first test compares all three pairs. Two comparisons would not be enough: `is not` does not chain, so `first is not second and second is not third` would still be `True` for a routine that alternated between two buffers and returned the same list on the first and third calls.
- Work for output f: 4 ancestor nodes and 4 parent occurrences, so 4 multiply-add steps. In general: validation looks at each node and edge once, discovery pushes each edge once, the sweep uses each edge once. Each is O(V+E).
- The two refused tapes: a record whose parent index (3) is not smaller than its own index (1) is "invalid parent edge at index 1"; a boolean value is "invalid node record at index 0". Both are refused during validation, before any adjoint is computed.

**Common mistake.** Using a set to remove repeated parent occurrences, because "a set is what you use for visited nodes".

<!-- run:NN05-25 -->
```python
def backward(tape, output, deduplicate=False):
    gradient = [0.0] * len(tape)
    gradient[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        occurrences = tape[node][1]
        if deduplicate:
            occurrences = set(occurrences)          # WRONG: a set keeps one copy of equal pairs
        for parent, partial in occurrences:
            gradient[parent] += gradient[node] * partial
    return gradient


tape = [(2.0, ()), (4.0, ((0, 2.0), (0, 2.0)))]      # x = 2, q = x * x
print("occurrences of q as stored :", tape[1][1])
print("occurrences as a set       :", set(tape[1][1]))
print("dq/dx, every occurrence    :", backward(tape, 1)[0])
print("dq/dx, deduplicated        :", backward(tape, 1, deduplicate=True)[0])

# A set IS the right tool for a different job: remembering which nodes were already discovered.
tape = [(2.0, ()), (4.0, ((0, 2.0), (0, 2.0))), (6.0, ((1, 1.0), (0, 1.0)))]   # s = q + x
ancestors, pending, pops = set(), [2], 0
while pending:
    node = pending.pop()
    pops += 1
    if node in ancestors:
        continue
    ancestors.add(node)
    pending.extend(parent for parent, _ in tape[node][1])
print("ancestors of s:", sorted(ancestors), "  nodes taken from the pending list:", pops)
print("ds/dx with every occurrence:", backward(tape, 2)[0], "  (2 + 2 through q, plus 1 direct)")
```

<!-- out:NN05-25 -->
```text
occurrences of q as stored : ((0, 2.0), (0, 2.0))
occurrences as a set       : {(0, 2.0)}
dq/dx, every occurrence    : 4.0
dq/dx, deduplicated        : 2.0
ancestors of s: [0, 1, 2]   nodes taken from the pending list: 5
ds/dx with every occurrence: 5.0   (2 + 2 through q, plus 1 direct)
```

A set keeps one copy of equal items, so `set(((0, 2.0), (0, 2.0)))` is `{(0, 2.0)}` and the derivative of `x·x` comes out as `2.0` when it is `4.0`. The second half shows the correct use of a set: remembering which nodes have been **discovered**. There the node 0 is reached three times (twice from q, once from s) and taken from the pending list more than once, but added to `ancestors` once; the count of contributions is untouched, and `ds/dx = 5.0`. The rule from the original text, restated: discover a node once, but let it receive one contribution per occurrence.

**Why a researcher cares.** The order and the contract are where real engines differ, and where real bugs live. PyTorch's `backward` computes "the gradient of current tensor wrt graph leaves" (source 3); its notes describe a graph of `Function` objects that the backward pass traverses with the chain rule (source 2); micrograd builds the order with a depth-first helper (source 4); the hand-written Transformer in [Chapter 15](../../../tutorial/15_backprop_by_hand.md) fixes the order in the source code itself: each module's `backward` calls its sub-modules in the reverse of the order in `forward` (compare `forward` and `backward` of `MultiHeadSelfAttention`, `code/09_transformer_numpy_backprop.py` lines 274 to 299). When a custom backward pass calls the pieces in the wrong order, it can return plausible but wrong gradients without raising an error. Shared nodes are not required. On the chain `a = −x`, `f = −a`, start with adjoints `[0, 0, 1]` for `[x, a, f]`. Forward order processes a before f has supplied its adjoint: a sends zero to x, then f sends −1 to a. The result `[0, −1, 1]` gives `df/dx = 0`, although the correct derivative is `(−1)(−1) = 1`. The cost statement matters too: O(V+E) for one scalar output is why training a model with millions of parameters is affordable, and lesson 046, section "Work and storage depend on the requested derivative", explains that the same count applies per output, so a function with many outputs needs many backward passes.

## Rebuild the neural network from scalar operations

The [experiment implementation](autodiff/experiment.py) provides `mlp_loss_and_gradients(parameters, inputs, hidden, examples)`. It returns a dictionary containing mean `loss`, parameter `gradient`, per-example `logits`, and the number of `tape_nodes`. Its parameter order agrees with the manual network: hidden-major input weights, hidden biases, output weights, then the output bias.

For d inputs and h hidden units, there are dh+2h+1 parameter leaves. Each parameter is created once and reused across all examples. For each row, the program creates input leaves, forms products and sums for hidden preactivations, applies tanh, constructs the output logit, and appends its binary-loss node. A final mean computation combines the losses using additions, a reciprocal-count leaf, and multiplication.

This shared graph automatically adds every example's contribution to a parameter. If a programmer instead created unrelated weight leaves for each row, those would be different graph inputs even if their values matched. Extracting only one row's leaf derivatives would not produce the shared model's full gradient. Equal numeric values do not establish parameter tying.

The backward result includes sensitivities for input and constant leaves as well. The optimizer selects only the parameter-leaf indices. A computed derivative does not itself authorize or imply an update to its variable. Labels remain fixed arguments to the loss primitive, and this laboratory does not optimize the observations.

After each gradient-descent update, the experiment builds a fresh tape. The old tape's multiplication partials, activations, and loss signals were calculated at the previous parameter vector. Editing only a leaf value would leave later records stale. There is no automatic invalidation or reusable mutable computation graph in this implementation.

### Step by step: a network made of scalar nodes

This part slows down five ideas: (1) the smallest network, every node by hand, (2) the parameter order and the count `dh+2h+1`, (3) the builder `mlp_loss_and_gradients` line by line and the count of tape nodes, (4) one shared leaf against several equal leaves, (5) why the tape is rebuilt after every update.

The model is the one of chapters 01 to 03. For an input with d numbers `x₁..x_d` and h hidden units: hidden preactivation `a_j = Σ_k w_jk x_k + b_j`, hidden activation `h_j = tanh(a_j)`, logit `z = Σ_j v_j h_j + c`, and the binary loss of z against the target y. A **parameter** is a number that training changes: every `w_jk`, `b_j`, `v_j`, and c.

**Say it aloud.**

- `a_j = Σ_k w_jk x_k + b_j`: "a sub j equals the sum over k of w sub j k times x sub k, plus b sub j." By meaning: "hidden unit j's weighted sum of the inputs, plus its bias."
- `dh+2h+1`: "d h plus two h plus one": the number of parameters. By meaning: "d weights for each of the h hidden units, h hidden biases, h output weights, one output bias."
- `p[j * inputs + k]`: "p at j times inputs plus k": the handle of weight `w_jk` in the flat list. "Hidden-major" order means: all weights of hidden unit 0 first, then all of unit 1, and so on.
- "Parameter tying": using one leaf in several places. Say "the weight is shared across examples", not "the weights are equal across examples": equal values in different leaves are not shared.

**How to think about it.**

1. *What kind of object does the builder return?* A dictionary with four entries: the mean loss (a float), the gradient (a list of floats in parameter order), the logits (one float per example), and the number of tape nodes (an int).
2. *What is created once and what per example?* Parameter leaves: once. Input leaves, products, sums, tanh nodes, the logit and the loss node: once per example. The mean: once at the end.
3. *What is fixed and what varies?* Within one call everything is fixed after the forward pass. Between training steps the parameter values change, so the whole tape is rebuilt.
4. *What would break it?* A new parameter leaf per example (no sharing); reading a gradient from a stale tape; taking the gradient entries of non-parameter leaves and updating them.
5. *What is the smallest example?* `d = 1`, `h = 1`, one example: four parameters and eleven tape nodes when the loss node is the output, with no mean, as in the hand calculation and NN05-16 below. The builder `mlp_loss_and_gradients` always appends the mean, even for one example (a reciprocal leaf `1.0` and one multiplication), so on the same input it builds thirteen nodes: by the count further down, `4 + (1 + 1·3 + 2 + 1) + (1 + 1) = 4 + 7 + 2 = 13`. The extra product multiplies by 1.0, so the gradient is the same.
6. *What is it not saying?* The backward result also contains adjoints for the inputs and for the constant `1/n`. Having a derivative does not mean that the quantity should be updated. Only the parameter handles are read out.

**By hand, every step.** The smallest network: `w = 0.5`, `b = 0`, `v = 2`, `c = −1`, one example `x = 1` with target `y = 1`. Numbers are rounded to six decimal places; the snippet below prints the same table.

Forward:

1. `w·x = 0.5·1 = 0.5`. Partials: for w the value of x, 1; for x the value of w, 0.5.
2. `a = w·x + b = 0.5 + 0 = 0.5`. Partials 1 and 1.
3. `h = tanh(0.5) = 0.462117`. Partial `1 − h² = 1 − 0.213552 = 0.786448`.
4. `v·h = 2·0.462117 = 0.924234`. Partials: for v the value of h, 0.462117; for h the value of v, 2.
5. `z = v·h + c = 0.924234 − 1 = −0.075766`. Partials 1 and 1.
6. Loss: `max(z,0) − y·z + ln(1+e^{−|z|}) = 0 + 0.075766 + ln(1+0.927033) = 0.075766 + 0.655982 ≈ 0.731747`. The last step adds the unrounded terms, `0.07576569 + 0.65598172 = 0.73174741`, and rounds to six places; adding the two rounded terms would give `0.731748`.
7. Partial of the loss with respect to z: `sigmoid(z) − y = 0.481068 − 1 = −0.518932`.

Backward (each line: adjoint of the parent = adjoint of the child × local partial; every node here has one use, so there is nothing to add yet):

8. `bar_loss = 1` (seed).
9. `bar_z = 1·(−0.518932) = −0.518932`.
10. `bar_(v·h) = bar_z·1 = −0.518932` and `bar_c = bar_z·1 = −0.518932`.
11. `bar_v = bar_(v·h)·h = −0.518932·0.462117 ≈ −0.239808` (from the unrounded values, `−0.23980755`; the two rounded factors give `−0.239807`).
12. `bar_h = bar_(v·h)·v = −0.518932·2 ≈ −1.037865` (from the unrounded values, `−1.03786473`; the rounded factor gives `−1.037864`).
13. `bar_a = bar_h·(1−h²) = −1.037865·0.786448 ≈ −0.816226` (from the unrounded values, `−0.81622636`; the two rounded factors give `−0.816227`).
14. `bar_(w·x) = bar_a·1 = −0.816226` and `bar_b = bar_a·1 = −0.816226`.
15. `bar_w = bar_(w·x)·x = −0.816226·1 = −0.816226`.
16. `bar_x = bar_(w·x)·w = −0.816226·0.5 = −0.408113`. This is the sensitivity to the data; it is computed and then ignored.
17. Gradient in parameter order (w, b, v, c): `(−0.816226, −0.816226, −0.239808, −0.518932)`.
18. Check by the manual formulas of chapter 02: output signal `δ = sigmoid(z) − y = −0.518932`; `∂L/∂c = δ`; `∂L/∂v = δ·h = −0.239808`; hidden signal `δ·v·(1−h²) = −0.816226`, which is `∂L/∂b`; times x gives `∂L/∂w = −0.816226`. The same four numbers.

Counting tape nodes, by hand, for d inputs, h hidden units and n examples:

1. Parameter leaves: `dh + 2h + 1`.
2. Per example, input leaves: d.
3. Per example and per hidden unit: d products, then `sum_nodes` over the d products and the bias, which is `d` additions (a sum of `d+1` things needs d additions), then one tanh: `2d + 1` nodes. For h units: `h(2d+1)`.
4. Per example, output: h products, and h additions (a sum of the h products and the bias), then one loss node: `2h + 1`.
5. Per example in total: `d + h(2d+1) + 2h + 1`.
6. The mean: `n − 1` additions, one reciprocal leaf, one product: `n + 1`.
7. For `d = 2`, `h = 3`, `n = 3`: parameters `6 + 6 + 1 = 13`; per example `2 + 3·5 + 6 + 1 = 24`; three examples `72`; mean `4`. Total `13 + 72 + 4 = 89`.
8. For the chapter's XOR graph, `d = 2`, `h = 4`, `n = 4`: parameters `8 + 8 + 1 = 17`; per example `2 + 4·5 + 8 + 1 = 31`; four examples `124`; mean `5`. Total `17 + 124 + 5 = 146`, the number the original text records.

**In Python, line by line.** First the smallest network, node by node, to print the table of the hand calculation.

<!-- run:NN05-16 -->
```python
import math


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    if z >= 0:
        probability = 1.0 / (1.0 + math.exp(-z))
    else:
        exponential = math.exp(z)
        probability = exponential / (1.0 + exponential)
    tape.append((loss, ((logit, probability - target),)))
    return len(tape) - 1


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


# The smallest network: one input, one hidden unit, one example.
tape = []
w = leaf(tape, 0.5)       # input weight
b = leaf(tape, 0.0)       # hidden bias
v = leaf(tape, 2.0)       # output weight
c = leaf(tape, -1.0)      # output bias
x = leaf(tape, 1.0)       # the input of the one example
wx = mul(tape, w, x)
a = add(tape, wx, b)      # hidden preactivation
h = tanh(tape, a)         # hidden activation
vh = mul(tape, v, h)
z = add(tape, vh, c)      # logit
loss = binary_loss(tape, z, 1)

names = ["w", "b", "v", "c", "x", "w*x", "a", "h", "v*h", "z", "loss"]
gradient = backward(tape, loss)
print("index name   value       parents (index, local partial)                adjoint")
for index, ((value, edges), name) in enumerate(zip(tape, names)):
    shown = ", ".join(f"({parent}, {partial:.6f})" for parent, partial in edges)
    print(f"{index:5d} {name:5s} {value:10.6f}   {shown:44s} {gradient[index]:10.6f}")

print()
print("gradient for the four parameters (w, b, v, c):", [round(gradient[node], 6) for node in (w, b, v, c)])
```

<!-- out:NN05-16 -->
```text
index name   value       parents (index, local partial)                adjoint
    0 w       0.500000                                                 -0.816226
    1 b       0.000000                                                 -0.816226
    2 v       2.000000                                                 -0.239808
    3 c      -1.000000                                                 -0.518932
    4 x       1.000000                                                 -0.408113
    5 w*x     0.500000   (0, 1.000000), (4, 0.500000)                  -0.816226
    6 a       0.500000   (5, 1.000000), (1, 1.000000)                  -0.816226
    7 h       0.462117   (6, 0.786448)                                 -1.037865
    8 v*h     0.924234   (2, 0.462117), (7, 2.000000)                  -0.518932
    9 z      -0.075766   (8, 1.000000), (3, 1.000000)                  -0.518932
   10 loss    0.731747   (9, -0.518932)                                 1.000000

gradient for the four parameters (w, b, v, c): [-0.816226, -0.816226, -0.239808, -0.518932]
```

- The five `leaf` calls create w, b, v, c and x at indices 0 to 4. The six operation calls create indices 5 to 10 in the order of the hand calculation.
- `binary_loss(tape, z, 1)` mirrors engine lines 100 to 111: it computes the stable loss and the stable sigmoid and stores the single partial `probability - target`. The target `1` is passed as plain data, so the loss record has one parent, the logit.
- `gradient = backward(tape, loss)` fills one adjoint per record. The printed column "adjoint" is steps 8 to 16 of the hand calculation, to six decimals.
- The last line reads the four parameter adjoints through their handles: `[gradient[node] for node in (w, b, v, c)]`.

Now the full builder, mirroring `initial_parameters` and `mlp_loss_and_gradients` in `autodiff/experiment.py` (lines 44 to 51 and 70 to 91), on the experiment's second fixed case (2 inputs, 3 hidden units, seed 7, three examples).

<!-- run:NN05-17 -->
```python
import math
import random


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    if z >= 0:
        probability = 1.0 / (1.0 + math.exp(-z))
    else:
        exponential = math.exp(z)
        probability = exponential / (1.0 + exponential)
    tape.append((loss, ((logit, probability - target),)))
    return len(tape) - 1


def sum_nodes(tape, nodes):
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def mean_nodes(tape, nodes):
    return mul(tape, sum_nodes(tape, nodes), leaf(tape, 1.0 / len(nodes)))


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def initial_parameters(inputs, hidden, seed):
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(inputs) for _ in range(inputs * hidden)]
            + [0.0] * hidden
            + [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)] + [0.0])


def mlp_loss_and_gradients(parameters, inputs, hidden, examples):
    tape = []
    p = [leaf(tape, number) for number in parameters]
    losses, logits = [], []
    for x, target in examples:
        x_nodes = [leaf(tape, number) for number in x]
        activations = []
        for j in range(hidden):
            products = [mul(tape, p[j * inputs + k], x_nodes[k]) for k in range(inputs)]
            affine = sum_nodes(tape, products + [p[inputs * hidden + j]])
            activations.append(tanh(tape, affine))
        products = [mul(tape, p[inputs * hidden + hidden + j], activations[j]) for j in range(hidden)]
        logit = sum_nodes(tape, products + [p[-1]])
        logits.append(tape[logit][0])
        losses.append(binary_loss(tape, logit, target))
    objective = mean_nodes(tape, losses)
    gradient = backward(tape, objective)
    return {"loss": tape[objective][0], "gradient": [gradient[node] for node in p],
            "logits": logits, "tape_nodes": len(tape)}


inputs, hidden = 2, 3
examples = (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))
parameters = initial_parameters(inputs, hidden, seed=7)
result = mlp_loss_and_gradients(parameters, inputs, hidden, examples)

print("parameter count d*h + 2*h + 1 =", inputs * hidden + 2 * hidden + 1, " list length:", len(parameters))
print("mean loss :", result["loss"])
print("logits    :", [round(z, 6) for z in result["logits"]])
labels = ([f"w[{j}][{k}]" for j in range(hidden) for k in range(inputs)] + [f"b[{j}]" for j in range(hidden)]
          + [f"v[{j}]" for j in range(hidden)] + ["c"])
for label, value, slope in zip(labels, parameters, result["gradient"]):
    print(f"  {label:8s} value {value: .6f}   gradient {slope: .9f}")

n = len(examples)
per_example = inputs + hidden * (2 * inputs + 1) + 2 * hidden + 1
predicted = (inputs * hidden + 2 * hidden + 1) + n * per_example + (n + 1)
print("tape nodes:", result["tape_nodes"], "  predicted by the count:", predicted)
xor = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
print("XOR graph with 4 hidden units:", mlp_loss_and_gradients(initial_parameters(2, 4, 0), 2, 4, xor)["tape_nodes"], "nodes")
```

<!-- out:NN05-17 -->
```text
parameter count d*h + 2*h + 1 = 13  list length: 13
mean loss : 0.7553881174906849
logits    : [-0.218899, 0.250006, 0.127032]
  w[0][0]  value -0.249138   gradient -0.141664291
  w[0][1]  value -0.493774   gradient -0.042711280
  w[1][0]  value  0.213454   gradient  0.002648387
  w[1][1]  value -0.604666   gradient  0.000930971
  w[2][0]  value  0.050745   gradient -0.175866850
  w[2][1]  value -0.189945   gradient -0.058887892
  b[0]     value  0.000000   gradient  0.091745186
  b[1]     value  0.000000   gradient -0.000700823
  b[2]     value  0.000000   gradient  0.078053012
  v[0]     value -0.510379   gradient -0.127767561
  v[1]     value  0.008586   gradient  0.002472502
  v[2]     value -0.534054   gradient -0.004212285
  c        value  0.000000   gradient -0.153538019
tape nodes: 89   predicted by the count: 89
XOR graph with 4 hidden units: 146 nodes
```

- `initial_parameters(inputs, hidden, seed)` draws the `d·h` input weights from a uniform distribution on −1 to 1 divided by `√d`, sets the h hidden biases to 0, draws the h output weights divided by `√h`, and sets the output bias to 0. `random.Random(seed)` is a private generator, so the numbers do not depend on anything else in the program.
- `p = [leaf(tape, number) for number in parameters]` creates the parameter leaves **once**, before the loop over examples. `p` is a list of handles in parameter order. Because these are the first appends, `p` is `[0, 1, ..., 12]`.
- `for x, target in examples:` unpacks one example. `x_nodes` are new input leaves for this example.
- For hidden unit j: `p[j * inputs + k]` is the handle of `w_jk` (hidden-major order). `products` holds the d product handles. `products + [p[inputs * hidden + j]]` appends the bias handle `b_j` to that list (list concatenation, lesson 033), and `sum_nodes` adds them. `tanh` gives the activation handle.
- Output: `p[inputs * hidden + hidden + j]` is the handle of `v_j`; `p[-1]` is the handle of c, the last parameter.
- `logits.append(tape[logit][0])` stores the logit's **value** for reporting; `losses.append(binary_loss(...))` stores the loss node's **handle** for the graph.
- `objective = mean_nodes(tape, losses)` puts the mean in the graph. `gradient = backward(tape, objective)` has one entry per tape node; `[gradient[node] for node in p]` selects the 13 parameter entries.
- Output: 13 parameters; mean loss `0.7553881174906849`; the 13 gradients; `tape nodes: 89`, equal to the hand count; and 146 for the XOR graph.
- Every parameter handle is used in all three examples. The gradient of `w[0][0]`, `−0.141664291`, is the sum of three contributions that arrived at one leaf through `+=`, each already multiplied by the mean's `1/3`.

Shared leaves against equal leaves, and a stale tape:

<!-- run:NN05-18 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


inputs = (1.0, 2.0, 3.0)        # three examples; the model is prediction = w * x, the loss is their sum

# A. One shared weight leaf, reused for every example.
tape = []
w = leaf(tape, 0.5)
predictions = [mul(tape, w, leaf(tape, x)) for x in inputs]
total = add(tape, add(tape, predictions[0], predictions[1]), predictions[2])
shared = backward(tape, total)
print("A. shared leaf   : d(total)/dw =", shared[w], "  (1 + 2 + 3 arrive at one leaf)")

# B. A new equal-valued weight leaf for each example.
tape_b = []
copies, predictions = [], []
for x in inputs:
    copy = leaf(tape_b, 0.5)
    copies.append(copy)
    predictions.append(mul(tape_b, copy, leaf(tape_b, x)))
total_b = add(tape_b, add(tape_b, predictions[0], predictions[1]), predictions[2])
untied = backward(tape_b, total_b)
print("B. three leaves  : derivatives  =", [untied[copy] for copy in copies], "  (three separate coordinates)")
print("   same forward value in A and B:", tape[total][0], tape_b[total_b][0])
print("   reading only the first copy gives", untied[copies[0]], "and the sum of the copies gives", sum(untied[copy] for copy in copies))

# C. A stale tape: change a leaf's value after the forward pass and ask for the gradient.
tape_c = []
x = leaf(tape_c, 2.0)
q = mul(tape_c, x, x)
print("C. built at x = 2: q =", tape_c[q][0], "  dq/dx =", backward(tape_c, q)[x])
tape_c[x] = (3.0, ())                       # edit the leaf only
print("   after editing the leaf to 3: record of q is still", tape_c[q])
print("   stale answer: q =", tape_c[q][0], "  dq/dx =", backward(tape_c, q)[x], "  (correct at x = 3: 9.0 and 6.0)")
fresh = []
x = leaf(fresh, 3.0)
q = mul(fresh, x, x)
print("   rebuilt tape: q =", fresh[q][0], "  dq/dx =", backward(fresh, q)[x])
```

<!-- out:NN05-18 -->
```text
A. shared leaf   : d(total)/dw = 6.0   (1 + 2 + 3 arrive at one leaf)
B. three leaves  : derivatives  = [1.0, 2.0, 3.0]   (three separate coordinates)
   same forward value in A and B: 3.0 3.0
   reading only the first copy gives 1.0 and the sum of the copies gives 6.0
C. built at x = 2: q = 4.0   dq/dx = 4.0
   after editing the leaf to 3: record of q is still (4.0, ((0, 2.0), (0, 2.0)))
   stale answer: q = 4.0   dq/dx = 4.0   (correct at x = 3: 9.0 and 6.0)
   rebuilt tape: q = 9.0   dq/dx = 6.0
```

- Part A: one leaf `w = 0.5`, multiplied by the inputs 1, 2 and 3; the total is their sum. `d(total)/dw = 6.0 = 1 + 2 + 3`: three uses, three contributions, one adjoint.
- Part B: a new leaf holding 0.5 for each example. The forward value is identical (`3.0` in both). The derivatives are `[1.0, 2.0, 3.0]` at three different leaves. Reading one of them gives 1.0. Only their sum, 6.0, equals the shared model's derivative. Equal values do not tie parameters; identity in the graph does. This is exercise 8 of the original text.
- Part C: a tape built at `x = 2` holds `q = 4.0` with partials 2.0 and 2.0. The line `tape_c[x] = (3.0, ())` replaces the leaf record. The record of q does not change, so the "value" is still 4.0 and the "derivative" still 4.0: both describe the old point. At `x = 3` the correct numbers are 9.0 and 6.0, which the rebuilt tape gives. Nothing raised an error. This is exercise 6 of the original text, and the reason that the training loop builds a new tape at every step.

**Common mistake.** Updating everything that has a gradient. The backward result has an entry for every tape node: inputs, the constant `1/n`, and intermediate sums included (look at the row for x in the table of NN05-16: adjoint `−0.408113`). An optimizer that looped over the whole adjoint list would change the training data. The repair is the selection `[gradient[node] for node in p]`: keep the list of parameter handles and read only those.

**Why a researcher cares.** Parameter sharing is the central idea of every modern architecture, and its gradient is always "sum over the uses". A Transformer applies the same weight matrices at every position of the sequence, and the tutorial's tied embedding uses one matrix both to look tokens up and to produce the output scores; its gradient receives both contributions in `code/09_transformer_numpy_backprop.py`: line 83 (`np.add.at(self.grads["W"], self.ids, dout)`, one contribution per occurrence of a token) and line 418 (`self.embed.grads["W"] += ...` from the output side). The stale-tape problem is the reason for PyTorch's define-by-run design: its documentation says "the graph is recreated from scratch at every iteration" (source 2). Reusing a cached intermediate across optimizer steps can use stale values or raise an error when backward needs released saved tensors. For example, the graph of `x*x` raises `RuntimeError` if it is traversed again after the first backward and a parameter update. Recompute intermediates from the current parameters at each step.

## Compare genuinely different implementation routes

The fixed protocol uses three small shapes, with input/hidden widths 1/2, 2/3, and 3/2 and seeds 2, 7, and 19. Their 7, 13, and 11 parameters give 31 checked coordinates. For each state, the test compares the tape gradients with the original network-specific manual formulas and with finite differences of a separate scalar forward expression. That numerical oracle calls neither the tape nor the manual network's forward method.

Manual comparisons use the rule `|a−b|≤10⁻¹²+10⁻¹⁰ max(|a|,|b|)`. Finite differences use a predeclared nominal step 10⁻⁵, actual representable point separation, and allowance `10⁻⁸+10⁻⁵ max(|a|,|b|)`. These tolerances cover the fixed moderate-scale fixtures; they are not universal guarantees for arbitrary dtypes, depths, or coordinates. Chapter 04 explains the numerical oracle's limitations.

The shared-path negative control uses q=x² and L=3q+(q+x) at x=2. The correct value is eighteen and derivative seventeen. A deliberately faulty reverse routine that replaces `+=` with `=` returns six. Detecting that error checks something training loss alone can miss: whether the graph combines all required uses of a value. This faulty routine exists only in the experiment's control, not in the engine implementation.

All routes still encode the same intended mathematical model and depend on finite-precision elementary functions. Separate code reduces common implementation paths but cannot rule out every common conceptual error. Hand examples, graph-structure invariants, domain tests, and later independent framework comparisons serve different evidential purposes.

### Step by step: four routes to one gradient, the tolerance rule, and the negative control

This part slows down five ideas: (1) what makes two routes "genuinely different", (2) the count of 31 checked coordinates, (3) the tolerance rule, evaluated by hand on real numbers, (4) the negative control with `=`, by hand and in code, (5) what agreement does and does not show.

A **route** is one complete way to obtain the gradient. A **tolerance** (or **allowance**) is the largest difference between two routes that the test accepts. A **negative control** is a deliberately broken version of the thing under test, used to show that the test is able to fail.

**Say it aloud.**

- `|a − b| ≤ 10⁻¹² + 10⁻¹⁰·max(|a|, |b|)`: "the absolute value of a minus b is at most ten to the minus twelve plus ten to the minus ten times the larger of the absolute values of a and b." By meaning: "the two numbers may differ by a tiny fixed amount plus a tiny fraction of their size."
- The first term is the **absolute tolerance** ("a-tol"), the factor in the second term is the **relative tolerance** ("r-tol").
- "The control was detected": the broken routine's answer fell outside the allowance, as it should.
- Do not say "the gradients match, so the engine is correct". Say "the engine agrees with these routes on these 31 coordinates within these allowances".

**How to think about it.**

1. *What does each route share with the tape?* The manual formulas share the mathematical model and nothing of the tape mechanism. The finite-difference oracle shares only the forward formula, typed a second time as a plain expression, and uses no derivative rule at all. PyTorch shares the model and has its own engine and its own derivative rules.
2. *What kind of mistake can each comparison catch?* Tape against manual: a mistake in the tape mechanism (order, accumulation, handles) or in a local partial, unless the manual derivation makes the same mistake. Tape against finite differences: any mistake in a derivative, as long as the forward formulas agree. Tape against PyTorch: mistakes in both hand-typed routes that happen to coincide.
3. *What can no comparison here catch?* A model that is not the one intended: all routes encode the same model. A mistake at inputs that were not tested.
4. *Why two different tolerances?* The manual route should agree to rounding error (around `10⁻¹⁶` relative). The finite difference carries truncation and rounding error of its own (the V curve of the first picture), so its allowance must be far wider.
5. *What would make the check worthless?* A tolerance so wide that a wrong gradient passes; a "second route" that calls the first one; a control that cannot fail.
6. *What is the smallest example?* One coordinate, two numbers, one allowance. It is worked below.

**By hand, every step.** Task A: the count 31.

1. Parameter count for d inputs and h hidden units: `dh + 2h + 1`.
2. Widths 1/2: `1·2 + 2·2 + 1 = 7`.
3. Widths 2/3: `2·3 + 2·3 + 1 = 13`.
4. Widths 3/2: `3·2 + 2·2 + 1 = 11`.
5. Total: `7 + 13 + 11 = 31`.

Task B: the finite-difference tolerance on coordinate 0 of the 2/3 case. From the run below: tape `−0.141664291236`, finite difference `−0.141664291231`.

1. Difference: `|−0.141664291236 − (−0.141664291231)| = 0.000000000005 = 5·10⁻¹²`.
2. Larger absolute value: `0.141664`.
3. Relative part: `10⁻⁵ · 0.141664 = 1.41664·10⁻⁶`.
4. Allowance: `10⁻⁸ + 1.41664·10⁻⁶ = 1.42664·10⁻⁶`.
5. Compare: `5·10⁻¹² ≤ 1.42664·10⁻⁶`. It passes.
6. Scaled error (difference divided by allowance): `5·10⁻¹² / 1.42664·10⁻⁶ ≈ 3.5·10⁻⁶`. A scaled error below 1 passes; this one uses about four millionths of the allowance.

Task C: the same rule on coordinate 3, a small gradient. Tape `0.000930971082`, finite difference `0.000930971095`.

1. Difference: `1.3·10⁻¹¹`.
2. Relative part: `10⁻⁵ · 0.000930971 = 9.30971·10⁻⁹ ≈ 9.31·10⁻⁹` (three significant digits kept from here on).
3. Allowance: `10⁻⁸ + 9.31·10⁻⁹ = 1.931·10⁻⁸`. Here the absolute term `10⁻⁸` is the larger part: for a small gradient the absolute tolerance decides.
4. Scaled error: `1.3·10⁻¹¹ / 1.931·10⁻⁸ ≈ 6.7·10⁻⁴`. This is the worst coordinate of the case; computed from the unrounded numbers it is `6.644e-04`, which the run below reports as "largest scaled error < 1e-2: True".
5. What the two tasks show together: the rule adapts. For a gradient of size 0.14 the allowance is `1.4·10⁻⁶`; for a gradient of size 0.0009 it is `1.9·10⁻⁸`. A purely absolute tolerance of `10⁻⁶` would accept about `100·10⁻⁶/0.000930971082 ≈ 0.107415 %` relative error in this small gradient. A 100 % error would fail: its absolute size is about `0.000930971082`, about 931 times that tolerance. A reference gradient of magnitude at most `10⁻⁶` could instead be replaced by zero and still pass that absolute tolerance.

Task D: the negative control, `L = 3q + (q + x)` with `q = x·x` at `x = 2`, on the tape the experiment builds. Records: 0 is x = 2; 1 is q = 4 with parents `(0, 2), (0, 2)`; 2 is the constant 3; 3 is `3q = 12` with parents `(1, 3), (2, 4)`; 4 is `q + x = 6` with parents `(1, 1), (0, 1)`; 5 is `L = 18` with parents `(3, 1), (4, 1)`.

With `+=` (the correct routine), adjoints listed as `[x, q, 3, 3q, q+x, L]`:

1. Seed: `[0, 0, 0, 0, 0, 1]`.
2. Child 5: `bar_3q = 1`, `bar_(q+x) = 1`. `[0, 0, 0, 1, 1, 1]`.
3. Child 4 (`q + x`): `bar_q = 0 + 1·1 = 1`, `bar_x = 0 + 1·1 = 1`. `[1, 1, 0, 1, 1, 1]`.
4. Child 3 (`3q`): `bar_q = 1 + 1·3 = 4`, `bar_3 = 0 + 1·4 = 4`. `[1, 4, 4, 1, 1, 1]`.
5. Child 1 (q): `bar_x = 1 + 4·2 = 9`, then `9 + 4·2 = 17`. `[17, 4, 4, 1, 1, 1]`.
6. `dL/dx = 17`.

With `=` (the faulty routine):

7. Seed and child 5 as before: `[0, 0, 0, 1, 1, 1]`.
8. Child 4: `bar_q = 1`, `bar_x = 1`. `[1, 1, 0, 1, 1, 1]`.
9. Child 3: `bar_q = 1·3 = 3`. The 1 from step 8 is **overwritten**. `bar_3 = 4`. `[1, 3, 4, 1, 1, 1]`.
10. Child 1: `bar_x = 3·2 = 6` (overwriting the 1), then `bar_x = 3·2 = 6` again (overwriting the 6 with another 6). `[6, 3, 4, 1, 1, 1]`.
11. `dL/dx = 6`. Three contributions were lost: the direct 1 from `q + x`, the 1 that q should have added from `q + x`, and one of the two slots of `x·x`.
12. Detection: `|6 − 17| = 11`; the allowance is `10⁻¹² + 10⁻¹⁰·17 ≈ 1.7·10⁻⁹`. `11 > 1.7·10⁻⁹`: the control is detected.

**In Python, line by line.** Four routes on the experiment's 2/3 case (seed 7). The tape route mirrors `mlp_loss_and_gradients`; the manual route mirrors `loss_and_gradients` in `from_scratch/network.py` (lines 83 to 110); the finite-difference route mirrors `independent_loss` and `finite_differences` in `autodiff/experiment.py` (lines 94 to 133); `worst` mirrors `comparison` (lines 136 to 153). The PyTorch route is an addition of this layer: the original text lists framework comparison as later work.

<!-- run:NN05-19 -->
```python
import math
import random

import torch


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exponential = math.exp(z)
    return exponential / (1.0 + exponential)


def binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    tape.append((loss, ((logit, sigmoid(z) - target),)))
    return len(tape) - 1


def sum_nodes(tape, nodes):
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def initial_parameters(inputs, hidden, seed):
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(inputs) for _ in range(inputs * hidden)]
            + [0.0] * hidden
            + [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)] + [0.0])


# Route 1: the tape.
def tape_gradient(parameters, d, h, examples):
    tape = []
    p = [leaf(tape, number) for number in parameters]
    losses = []
    for x, target in examples:
        x_nodes = [leaf(tape, number) for number in x]
        acts = []
        for j in range(h):
            products = [mul(tape, p[j * d + k], x_nodes[k]) for k in range(d)]
            acts.append(tanh(tape, sum_nodes(tape, products + [p[d * h + j]])))
        products = [mul(tape, p[d * h + h + j], acts[j]) for j in range(h)]
        losses.append(binary_loss(tape, sum_nodes(tape, products + [p[-1]]), target))
    objective = mul(tape, sum_nodes(tape, losses), leaf(tape, 1.0 / len(losses)))
    gradient = backward(tape, objective)
    return tape[objective][0], [gradient[node] for node in p]


# Route 2: the network-specific formulas, written out by hand. No tape.
def manual_gradient(parameters, d, h, examples):
    w = [parameters[j * d:(j + 1) * d] for j in range(h)]
    b = parameters[d * h:d * h + h]
    v = parameters[d * h + h:-1]
    c = parameters[-1]
    dw = [[0.0] * d for _ in range(h)]
    db, dv, dc = [0.0] * h, [0.0] * h, 0.0
    n = len(examples)
    for x, target in examples:
        act = [math.tanh(sum(w[j][k] * x[k] for k in range(d)) + b[j]) for j in range(h)]
        z = sum(v[j] * act[j] for j in range(h)) + c
        dz = (sigmoid(z) - target) / n
        dc += dz
        for j in range(h):
            dv[j] += dz * act[j]
            da = dz * v[j] * (1.0 - act[j] * act[j])
            db[j] += da
            for k in range(d):
                dw[j][k] += da * x[k]
    return [number for row in dw for number in row] + db + dv + [dc]


# Route 3: finite differences of a separate forward expression. No tape, no derivative formulas.
def plain_loss(parameters, d, h, examples):
    w = [parameters[j * d:(j + 1) * d] for j in range(h)]
    b = parameters[d * h:d * h + h]
    v = parameters[d * h + h:-1]
    losses = []
    for x, target in examples:
        act = [math.tanh(sum(wk * xk for wk, xk in zip(row, x)) + bias) for row, bias in zip(w, b)]
        z = sum(vj * aj for vj, aj in zip(v, act)) + parameters[-1]
        losses.append(max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z))))
    return sum(losses) / len(losses)


def finite_differences(parameters, d, h, examples, epsilon=1e-5):
    estimates = []
    for index, original in enumerate(parameters):
        plus, minus = list(parameters), list(parameters)
        plus[index], minus[index] = original + epsilon, original - epsilon
        span = plus[index] - minus[index]              # the separation actually represented
        estimates.append((plain_loss(plus, d, h, examples) - plain_loss(minus, d, h, examples)) / span)
    return estimates


# Route 4: PyTorch autograd in 64-bit floats, written with matrices.
def torch_gradient(parameters, d, h, examples):
    p = torch.tensor(parameters, dtype=torch.float64, requires_grad=True)
    W = p[:d * h].reshape(h, d)
    b = p[d * h:d * h + h]
    v = p[d * h + h:-1]
    X = torch.tensor([x for x, _ in examples], dtype=torch.float64)
    y = torch.tensor([target for _, target in examples], dtype=torch.float64)
    logits = torch.tanh(X @ W.T + b) @ v + p[-1]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    return loss.item(), p.grad.tolist()


def worst(actual, reference, atol, rtol):
    absolute = [abs(a - r) for a, r in zip(actual, reference)]
    scaled = [e / (atol + rtol * max(abs(a), abs(r))) for e, a, r in zip(absolute, actual, reference)]
    return max(absolute), max(scaled)


d, h = 2, 3
examples = (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))
parameters = initial_parameters(d, h, seed=7)

loss, g_tape = tape_gradient(parameters, d, h, examples)
g_manual = manual_gradient(parameters, d, h, examples)
g_fd = finite_differences(parameters, d, h, examples)
torch_loss, g_torch = torch_gradient(parameters, d, h, examples)

print("loss: tape", repr(loss), " plain expression", repr(plain_loss(parameters, d, h, examples)), " torch", repr(torch_loss))
print()
print("index   tape               manual             finite difference  torch")
for i in range(len(parameters)):
    print(f"{i:5d}  {g_tape[i]: .12f}   {g_manual[i]: .12f}   {g_fd[i]: .12f}   {g_torch[i]: .12f}")
print()
print("comparison          largest |difference| < 1e-15   largest scaled error < 1e-2   passes (scaled <= 1)")
for name, other, atol, rtol in (("tape vs manual", g_manual, 1e-12, 1e-10),
                                ("tape vs finite diff", g_fd, 1e-8, 1e-5),
                                ("tape vs torch", g_torch, 1e-12, 1e-10)):
    absolute, scaled = worst(g_tape, other, atol, rtol)
    print(f"{name:19s} {str(absolute < 1e-15):29s} {str(scaled < 1e-2):29s} {scaled <= 1}")
```

<!-- out:NN05-19 -->
```text
loss: tape 0.7553881174906849  plain expression 0.755388117490685  torch 0.755388117490685

index   tape               manual             finite difference  torch
    0  -0.141664291236   -0.141664291236   -0.141664291231   -0.141664291236
    1  -0.042711279888   -0.042711279888   -0.042711279885   -0.042711279888
    2   0.002648387162    0.002648387162    0.002648387154    0.002648387162
    3   0.000930971082    0.000930971082    0.000930971095    0.000930971082
    4  -0.175866849768   -0.175866849768   -0.175866849761   -0.175866849768
    5  -0.058887891761   -0.058887891761   -0.058887891757   -0.058887891761
    6   0.091745186223    0.091745186223    0.091745186220    0.091745186223
    7  -0.000700823433   -0.000700823433   -0.000700823427   -0.000700823433
    8   0.078053011961    0.078053011961    0.078053011954    0.078053011961
    9  -0.127767561398   -0.127767561398   -0.127767561398   -0.127767561398
   10   0.002472502356    0.002472502356    0.002472502353    0.002472502356
   11  -0.004212284798   -0.004212284798   -0.004212284804   -0.004212284798
   12  -0.153538019201   -0.153538019201   -0.153538019199   -0.153538019201

comparison          largest |difference| < 1e-15   largest scaled error < 1e-2   passes (scaled <= 1)
tape vs manual      True                          True                          True
tape vs finite diff False                         True                          True
tape vs torch       True                          True                          True
```

- `tape_gradient`: the builder of the previous section, returning the loss and the 13 parameter adjoints.
- `manual_gradient`: no tape. For each example it computes the activations and the logit, then `dz = (sigmoid(z) - target) / n` (the output signal, already divided by the number of examples), and adds into `dc`, `dv[j]`, `db[j]` and `dw[j][k]` with the formulas of chapter 02. The `+=` here is the manual version of "sum over examples".
- `plain_loss`: the forward formula typed again with `zip` and `sum`, with no tape and no derivative. `finite_differences` changes one parameter up and down by `10⁻⁵`, and divides by `span = plus[index] - minus[index]`, the separation that the floats actually have, which can differ from `2·10⁻⁵` in the last digits.
- `torch_gradient`: `p` is a 64-bit tensor of the 13 parameters with `requires_grad=True`. `p[:d * h].reshape(h, d)` views the first six entries as the 3-by-2 weight matrix (`reshape` arranges the same numbers in a new shape, lesson 021); `W.T` is its transpose, the 2-by-3 matrix with rows and columns exchanged (lesson 023); `X @ W.T + b` computes all hidden preactivations for all examples at once (`@` is matrix multiplication, lesson 023); `binary_cross_entropy_with_logits` is PyTorch's fused loss with mean reduction. `loss.backward()` fills `p.grad`; `loss.item()` and `p.grad.tolist()` turn the tensors back into a Python float and a Python list.
- `worst(actual, reference, atol, rtol)` returns the largest absolute difference and the largest scaled error.
- The loss line: the tape gives `0.7553881174906849`; the plain expression and PyTorch give `0.755388117490685`. They differ in the 16th digit because the additions happen in a different order.
- The table: four columns of 13 gradients. Tape, manual and PyTorch agree in all 12 printed decimals. The finite-difference column differs from the 11th decimal on.
- The summary prints three yes-or-no answers per comparison, each against a level decided before the run. Column 1: is the largest absolute difference below `10⁻¹⁵`, that is, at rounding level? (A float64 gradient near 0.1 is stored with a spacing of about `10⁻¹⁷`, so two exact routes that round differently differ by a few times `10⁻¹⁷`.) Column 2: is the largest scaled error below `10⁻²`, that is, does the comparison use less than one hundredth of its allowance? Column 3: does it pass the allowance at all (scaled error at most 1)?
- Reading it: tape against manual and tape against PyTorch agree to rounding level; tape against finite differences does not (its difference is about `10⁻¹¹`, the error of the finite-difference formula itself), and that is expected, which is why it has the wider allowance. All three use less than a hundredth of their allowance, and all three pass.
- Why yes-or-no answers and not the numbers: printed raw, the largest differences were `2.776e-17`, `1.283e-11` and `2.776e-17`, and the largest scaled errors `1.493e-06`, `6.644e-04` and `1.113e-05`, on an x86_64 processor with torch 2.15.0 (2026-12-08). On an aarch64 processor with torch 2.14.1, the same day, the last of these was `1.147e-05`. PyTorch adds the products inside `X @ W.T` in an order of its own choosing, which can differ between processors, and each partial sum is rounded; a rounding-level difference then changes in its last digits from machine to machine. Each answer printed now is at least 15 times away from its level on both machines (the closest is `6.644e-04` against `10⁻²`), so the summary reads the same on both. The 12-decimal table above was also identical on both machines; so was the loss line, although its full-precision PyTorch value is the kind of number that could change in the last digit on a third machine.

The negative control, mirroring `shared_graph_control` (experiment lines 174 to 193):

<!-- run:NN05-20 -->
```python
def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def backward(tape, output):
    gradient = [0.0] * len(tape)
    gradient[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def faulty_backward(tape, output):
    faulty = [0.0] * len(tape)
    faulty[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            faulty[parent] = faulty[node] * partial          # deliberately wrong: overwrite
    return faulty


tape = []
x = leaf(tape, 2)
square = mul(tape, x, x)                       # q = x*x, used twice below
left = mul(tape, square, leaf(tape, 3))        # 3q
right = add(tape, square, x)                   # q + x
output = add(tape, left, right)                # L = 3q + (q + x)

for index, record in enumerate(tape):
    print(index, record)
correct = backward(tape, output)
faulty = faulty_backward(tape, output)
print("value                       :", tape[output][0])
print("adjoints with +=            :", correct)
print("adjoints with =             :", faulty)
print("dL/dx with +=               :", correct[x])
print("dL/dx with =                :", faulty[x])
allowance = 1e-12 + 1e-10 * max(abs(faulty[x]), 17.0)
print("control detected (|6 - 17| > allowance):", abs(faulty[x] - 17.0) > allowance)

# The control must be able to fail too: on a graph with no shared node the bug is invisible.
tape2 = []
a = leaf(tape2, 2)
b = leaf(tape2, 5)
out2 = mul(tape2, a, b)
print("no sharing: += gives", backward(tape2, out2)[:2], " = gives", faulty_backward(tape2, out2)[:2])
```

<!-- out:NN05-20 -->
```text
0 (2.0, ())
1 (4.0, ((0, 2.0), (0, 2.0)))
2 (3.0, ())
3 (12.0, ((1, 3.0), (2, 4.0)))
4 (6.0, ((1, 1.0), (0, 1.0)))
5 (18.0, ((3, 1.0), (4, 1.0)))
value                       : 18.0
adjoints with +=            : [17.0, 4.0, 4.0, 1.0, 1.0, 1.0]
adjoints with =             : [6.0, 3.0, 4.0, 1.0, 1.0, 1.0]
dL/dx with +=               : 17.0
dL/dx with =                : 6.0
control detected (|6 - 17| > allowance): True
no sharing: += gives [5.0, 2.0]  = gives [5.0, 2.0]
```

- The six printed records are the tape of Task D. The adjoint lists `[17.0, 4.0, 4.0, 1.0, 1.0, 1.0]` and `[6.0, 3.0, 4.0, 1.0, 1.0, 1.0]` are the final rows of the two hand tables.
- `control detected ... True`: the faulty answer 6 is outside the allowance around 17.
- The last line is a control on the control. On `a·b`, where no node is used twice, the faulty routine returns the same `[5.0, 2.0]` as the correct one. A test suite whose graphs have no shared node would pass a broken engine.

**Picture.**

![A plot with a logarithmic vertical axis from 1e-19 to 1e3 and the 13 parameters w00 to c on the horizontal axis. Orange squares near 1e-11 show the absolute difference between the tape gradient and the finite difference; an orange dashed line between 1e-8 and 1e-6 shows the finite-difference allowance. Blue circles at or below 1e-16, most of them at the bottom edge, show the difference between the tape and the manual formulas; a blue dotted line near 1e-11 shows the manual allowance.](../../figures/NN05_routes_agreement.png)

Compare each marker only with the line of its own kind. Orange squares (tape against finite difference) must lie below the orange dashed line; they are between about three and six and a half decades below it (3.2 decades at w11, the closest, and 6.5 at v0, where the difference is only `4.0·10⁻¹³`). Blue circles (tape against manual formulas) must lie below the blue dotted line; ten are at the bottom edge, which stands for a difference of exactly 0.0, and three are nonzero, between `4.3·10⁻¹⁹` (w10) and `2.8·10⁻¹⁷` (w20). The manual route is not free of error: it rounds, as every float calculation does, and those three circles are its rounding differences from the tape; what it lacks is the truncation error of a finite step. The vertical axis is logarithmic, so the gap of about six decades between squares and circles is a factor of a million. That gap is the finite difference's own error, not an error of the tape: this is why the two comparisons need different allowances. The dip of both lines at w11 and b1 shows the relative term at work: where the gradient is small, the allowance is small. Conclude: agreement is always "within a stated allowance", and the right allowance depends on the error of the reference route.

**Common mistake.** A check that cannot fail. Three forms: (1) the "independent" loss calls the same forward function as the engine, so a wrong forward formula is wrong on both sides and the difference is still tiny; (2) a tolerance such as `abs(a − b) < 1e-2`, which accepts a gradient of 0.0009 that is wrong by a factor of 10; (3) test graphs with no shared node, as the last line of NN05-20 shows: `+=` and `=` both give `[5.0, 2.0]`. How to notice: break the engine on purpose (change `+=` to `=`, change a partial) and run the test; if it still passes, the test is not testing that. The repair: an oracle typed separately, a tolerance with absolute and relative parts fixed before the run, and a control that includes shared paths.

**Why a researcher cares.** This section is the method of the main tutorial's proof that its hand-written Transformer gradients are right: [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) checks every module against central differences (`numerical_gradient`, `code/09_transformer_numpy_backprop.py` line 457), and section 15.12 compares the whole model with PyTorch autograd. When a paper introduces a custom layer with a hand-derived backward pass, a reviewer's first question is which independent route confirmed it, on which inputs, with which tolerance. And the survey that the original text cites states why finite differences are an oracle and not a training method: numerical differentiation "can be highly inaccurate due to round-off and truncation errors" and "scales poorly for gradients" (source 1, section 1).

## Training is a separate experiment from derivative agreement

The recorded training experiment declares seeds 0–4, two inputs, four hidden units, learning rate 0.5, and 4000 full-batch updates. All four XOR rows are training examples. The success rule requires all four training classifications correct and final mean loss below 0.03 for every seed; no held-out prediction claim is made.

At steps 0, 1, 100, 1000, and 4000, the experiment also evaluates the manual backward formulas at the same autodiff-trained parameter values. Those 25 checks compare local calculations along the observed paths. They are not five independently trained manual trajectories, and they do not establish identical long-run behavior under every arithmetic order.

The observed report (not included in public edition) and raw record (not included in this public edition) preserve all declared runs, protocol values, comparison results, runtime metadata, and source hashes. The current record shows all 31 derivative comparisons passing, the wrong-accumulation control detected, and all five training runs meeting the gate. Each XOR forward/backward evaluation constructs 146 tape nodes. That small graph count is a concrete implementation fact, not a benchmark predicting framework performance.

From the course root, run the experiment and its tests:

```bash
uv run --offline python research/neural_networks/autodiff/experiment.py
uv run --offline python research/neural_networks/autodiff/test_engine.py
```

The test suite includes execution from a temporary directory, avoiding an accidental dependence on the shell's current location. Saved-output matching is scoped to the recorded source and runtime. A different source hash or runtime needs investigation, not automatic replacement of the evidence file merely to make a check green.

### Step by step: training with the engine, and what the result supports

This part slows down five ideas: (1) one gradient-descent update by hand, (2) the training loop and why it rebuilds the tape, (3) the declared gate and how to read the result against it, (4) the 25 same-state checks, (5) which claims follow and which do not.

The data are the four rows of XOR ("exclusive or"): the target is 1 when exactly one of the two inputs is 1. **Full-batch** means that every update uses all four rows. A **gate** is a pass rule written down before the run. A **seed** here is the integer that fixes the random initial parameters.

**Say it aloud.**

- `p ← p − 0.5·g`: "p becomes p minus one half times g." By meaning: "move each parameter a little in the direction that lowers the loss."
- "Seeds zero to four, two inputs, four hidden units, learning rate one half, four thousand full-batch updates."
- "The gate: four of four training cases correct and final mean loss below zero point zero three, for every seed."
- Do not say "the network learned XOR" without the qualifier "on its training rows": all four possible inputs were used for training, so nothing was held out.
- Do not say "training worked, so the gradients are right". Section "Compare genuinely different implementation routes" is the evidence about gradients; this section is evidence about optimization on one table.

**How to think about it.**

1. *What kind of claim is a training result?* An observation: for these seeds, this model, this learning rate and this number of steps, the loss fell below the gate.
2. *What was fixed before the run?* The seeds, the widths, the learning rate, the number of steps and the gate. Fixing them first prevents choosing the rule after seeing which rule passes.
3. *What varies?* Only the seed, which changes the starting point.
4. *What would a wrong gradient do to training?* Often surprisingly little: a gradient with a missing contribution can still point roughly downhill, and the loss can still fall. That is why training loss cannot replace a gradient check.
5. *What would break the experiment?* A stale tape; a learning rate so large that the parameters leave the range of floats; reporting only the seeds that passed.
6. *What is it not saying?* Nothing about inputs outside the table, about other architectures, about speed at scale, or about other tolerances.

**By hand, every step.** One update of the smallest network of the previous section (`w = 0.5`, `b = 0`, `v = 2`, `c = −1`; one example `x = 1`, `y = 1`), learning rate 0.5. The gradient computed there was `(−0.816226, −0.816226, −0.239808, −0.518932)` and the loss was `0.731747`.

1. `w ← 0.5 − 0.5·(−0.816226) = 0.5 + 0.408113 = 0.908113`.
2. `b ← 0 − 0.5·(−0.816226) = 0.408113`.
3. `v ← 2 − 0.5·(−0.239808) = 2 + 0.119904 = 2.119904`.
4. `c ← −1 − 0.5·(−0.518932) = −1 + 0.259466 = −0.740534`.
5. Every gradient entry was negative, so every parameter increased: increasing each of them raises the logit, which is what the target 1 asks for.
6. The old tape is now useless: its products and its tanh partial were computed at the old parameters. Build a new tape at the new parameters.
7. The new loss, from the run below: `0.288594`. It fell from `0.731747`.
8. Check of step 1 by the run: the parameters printed at step 1 are `[0.908113, 0.408113, 2.119904, -0.740534]`.

**In Python, line by line.** First the hand update, continued for four steps on the 11-node tape.

<!-- run:NN05-26 -->
```python
import math


def loss_and_gradient(w, b, v, c, x=1.0, y=1.0):
    """The one-input, one-hidden-unit network on a fresh tape. Returns the loss and (dw, db, dv, dc)."""
    tape = [(w, ()), (b, ()), (v, ()), (c, ()), (x, ())]                    # handles 0..4
    tape.append((w * x, ((0, x), (4, w))))                                  # 5: w*x
    tape.append((tape[5][0] + b, ((5, 1.0), (1, 1.0))))                     # 6: a
    h = math.tanh(tape[6][0])
    tape.append((h, ((6, 1.0 - h * h),)))                                   # 7: h
    tape.append((v * h, ((2, h), (7, v))))                                  # 8: v*h
    tape.append((tape[8][0] + c, ((8, 1.0), (3, 1.0))))                     # 9: z
    z = tape[9][0]
    loss = max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))
    sigmoid = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    tape.append((loss, ((9, sigmoid - y),)))                                # 10: loss
    adjoints = [0.0] * len(tape)
    adjoints[10] = 1.0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
    return loss, adjoints[:4]


parameters = [0.5, 0.0, 2.0, -1.0]
learning_rate = 0.5
for step in range(4):
    loss, gradient = loss_and_gradient(*parameters)
    print(f"step {step}: parameters {[round(p, 6) for p in parameters]}  loss {loss:.6f}")
    print(f"        gradient   {[round(g, 6) for g in gradient]}")
    parameters = [p - learning_rate * g for p, g in zip(parameters, gradient)]
loss, _ = loss_and_gradient(*parameters)
print(f"after 4 updates: loss {loss:.6f}")
```

<!-- out:NN05-26 -->
```text
step 0: parameters [0.5, 0.0, 2.0, -1.0]  loss 0.731747
        gradient   [-0.816226, -0.816226, -0.239808, -0.518932]
step 1: parameters [0.908113, 0.408113, 2.119904, -0.740534]  loss 0.288594
        gradient   [-0.133025, -0.133025, -0.217053, -0.250684]
step 2: parameters [0.974626, 0.474626, 2.22843, -0.615192]  loss 0.224312
        gradient   [-0.088658, -0.088658, -0.179945, -0.200934]
step 3: parameters [1.018954, 0.518954, 2.318403, -0.514725]  loss 0.184048
        gradient   [-0.06574, -0.06574, -0.153272, -0.168104]
after 4 updates: loss 0.156118
```

- `loss_and_gradient` builds the 11 records directly as tuples, in the order of the table in NN05-16, then runs the reverse loop and returns the loss and `adjoints[:4]`, the four parameter adjoints (the parameters are records 0 to 3).
- `*parameters` in the call unpacks the list into the four arguments `w, b, v, c`.
- Each pass of the loop: build and differentiate at the current parameters, print, then `parameters = [p - learning_rate * g for p, g in zip(parameters, gradient)]`: a **new list** of updated numbers. The tape of this pass is dropped when the function returns.
- The loss column reads `0.731747`, `0.288594`, `0.224312`, `0.184048`, then `0.156118`: it falls at every step, and the gradient entries shrink as it does.

Now the chapter's experiment for seed 0, mirroring `train` in `autodiff/experiment.py` (lines 203 to 229).

<!-- run:NN05-21 -->
```python
import math
import random


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def tanh(tape, node):
    result = math.tanh(tape[node][0])
    tape.append((result, ((node, 1.0 - result * result),)))
    return len(tape) - 1


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exponential = math.exp(z)
    return exponential / (1.0 + exponential)


def binary_loss(tape, logit, target):
    z = tape[logit][0]
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    tape.append((loss, ((logit, sigmoid(z) - target),)))
    return len(tape) - 1


def sum_nodes(tape, nodes):
    total = nodes[0]
    for node in nodes[1:]:
        total = add(tape, total, node)
    return total


def backward(tape, output):
    gradient = [0.0] * len(tape)
    gradient[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def loss_and_gradient(parameters, d, h, examples):
    tape = []                                             # a NEW tape on every call
    p = [leaf(tape, number) for number in parameters]
    losses, logits = [], []
    for x, target in examples:
        x_nodes = [leaf(tape, number) for number in x]
        acts = []
        for j in range(h):
            products = [mul(tape, p[j * d + k], x_nodes[k]) for k in range(d)]
            acts.append(tanh(tape, sum_nodes(tape, products + [p[d * h + j]])))
        products = [mul(tape, p[d * h + h + j], acts[j]) for j in range(h)]
        logit = sum_nodes(tape, products + [p[-1]])
        logits.append(tape[logit][0])
        losses.append(binary_loss(tape, logit, target))
    objective = mul(tape, sum_nodes(tape, losses), leaf(tape, 1.0 / len(losses)))
    gradient = backward(tape, objective)
    return tape[objective][0], [gradient[node] for node in p], logits, len(tape)


XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
d, h, seed, steps, learning_rate = 2, 4, 0, 4000, 0.5
rng = random.Random(seed)
parameters = ([rng.uniform(-1, 1) / math.sqrt(d) for _ in range(d * h)] + [0.0] * h
              + [rng.uniform(-1, 1) / math.sqrt(h) for _ in range(h)] + [0.0])

for step in range(steps + 1):
    loss, gradient, logits, nodes = loss_and_gradient(parameters, d, h, XOR)
    if step in (0, 1, 100, 500, 1000, 2000, 4000):
        print(f"step {step:4d}   loss {loss:.10f}")
    if step < steps:
        parameters = [p - learning_rate * g for p, g in zip(parameters, gradient)]

print("tape nodes per rebuilt graph:", nodes)
print("final loss:", repr(loss))
for (x, target), z in zip(XOR, logits):
    p = sigmoid(z)
    print(f"  input {x}  target {int(target)}  logit {z: .4f}  probability {p:.6f}  class {int(p >= 0.5)}")
correct = sum(int(sigmoid(z) >= 0.5) == int(target) for (_, target), z in zip(XOR, logits))
print("correct training cases:", correct, "of 4   gate (4 correct and loss < 0.03):", correct == 4 and loss < 0.03)
```

<!-- out:NN05-21 -->
```text
step    0   loss 0.6941961279
step    1   loss 0.6938744843
step  100   loss 0.5912765713
step  500   loss 0.0120813800
step 1000   loss 0.0036083121
step 2000   loss 0.0013901705
step 4000   loss 0.0006021414
tape nodes per rebuilt graph: 146
final loss: 0.0006021413621125728
  input (0.0, 0.0)  target 0  logit -8.0577  probability 0.000317  class 0
  input (0.0, 1.0)  target 1  logit  7.5494  probability 0.999474  class 1
  input (1.0, 0.0)  target 1  logit  7.2142  probability 0.999265  class 1
  input (1.0, 1.0)  target 0  logit -7.0938  probability 0.000830  class 0
correct training cases: 4 of 4   gate (4 correct and loss < 0.03): True
```

- `loss_and_gradient(parameters, d, h, examples)` starts with `tape = []`: a new tape on every call. That one line is the "rebuilt graph" of the original text.
- The initial parameters are drawn exactly as in `initial_parameters`: eight input weights divided by `√2`, four zero biases, four output weights divided by `√4`, a zero output bias: 17 numbers.
- `for step in range(steps + 1)`: 4001 passes. Each computes the loss and gradient at the current parameters. For `step < steps` it then updates; the last pass (step 4000) only evaluates, so the reported final loss belongs to the final parameters.
- The loss starts at `0.6941961279`, close to `ln 2 ≈ 0.6931`, the loss of a model that answers probability one half for every row. It is `0.5912765713` after 100 updates, `0.0120813800` after 500, and `0.0006021414` after 4000.
- `final loss: 0.0006021413621125728` is digit for digit the `final_loss` recorded for seed 0 in `autodiff/results.json` (not included in this public edition). This re-typed engine and the validated engine perform the same float operations in the same order.
- The four probabilities are `0.000317`, `0.999474`, `0.999265`, `0.000830`; thresholded at 0.5 they give classes 0, 1, 1, 0: all four rows correct. The gate line prints `True`.
- `tape nodes per rebuilt graph: 146`, the number counted by hand in the previous section.

**Picture.**

![A plot with a logarithmic vertical axis. Horizontal axis: full-batch gradient-descent update from 0 to 4000. Five loss curves, one per seed 0 to 4, each with its own line style, start near 0.69, fall steeply between update 100 and 400, cross a horizontal grey line at 0.03 before update 500, and end between 0.0006 and 0.0013. A dotted grey line marks ln 2 = 0.693.](../../figures/NN05_xor_training.png)

Look first at the left edge: all five curves start at the dotted line, `ln 2 ≈ 0.693`, the loss of answering probability 0.5. The horizontal axis is the number of updates; the vertical axis is the mean loss on a logarithmic scale; each seed has its own line style, named in the legend with its final loss. The solid grey line is the gate, 0.03. Every curve crosses it before update 500 and stays below. The curves are close to each other but not identical: the seed changes the path, not the outcome on this table. Conclude: for these five declared seeds the gate is met with a wide margin; the picture says nothing about a sixth seed or about data outside the four rows.

**Common mistake.** Building the tape once and "refreshing" only the leaves inside the training loop.

<!-- run:NN05-27 -->
```python
import math


def build(w, b, v, c, x=1.0, y=1.0):
    tape = [(w, ()), (b, ()), (v, ()), (c, ()), (x, ())]
    tape.append((w * x, ((0, x), (4, w))))
    tape.append((tape[5][0] + b, ((5, 1.0), (1, 1.0))))
    h = math.tanh(tape[6][0])
    tape.append((h, ((6, 1.0 - h * h),)))
    tape.append((v * h, ((2, h), (7, v))))
    tape.append((tape[8][0] + c, ((8, 1.0), (3, 1.0))))
    z = tape[9][0]
    loss = max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))
    sigmoid = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    tape.append((loss, ((9, sigmoid - y),)))
    return tape


def backward(tape):
    adjoints = [0.0] * len(tape)
    adjoints[-1] = 1.0
    for child in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
    return adjoints


parameters = [0.5, 0.0, 2.0, -1.0]
tape = build(*parameters)                      # BUG: built once, outside the loop
print("stale loop (tape built once):")
for step in range(3):
    gradient = backward(tape)[:4]
    parameters = [p - 0.5 * g for p, g in zip(parameters, gradient)]
    for index, p in enumerate(parameters):
        tape[index] = (p, ())                  # "refresh" the leaves only
    true_loss = build(*parameters)[-1][0]
    print(f"  step {step}: tape says loss {tape[-1][0]:.6f}  gradient for w {gradient[0]:.6f}   true loss at the new parameters {true_loss:.6f}")

parameters = [0.5, 0.0, 2.0, -1.0]
print("correct loop (tape rebuilt every step):")
for step in range(3):
    tape = build(*parameters)
    gradient = backward(tape)[:4]
    print(f"  step {step}: loss {tape[-1][0]:.6f}  gradient for w {gradient[0]:.6f}")
    parameters = [p - 0.5 * g for p, g in zip(parameters, gradient)]
```

<!-- out:NN05-27 -->
```text
stale loop (tape built once):
  step 0: tape says loss 0.731747  gradient for w -0.816226   true loss at the new parameters 0.288594
  step 1: tape says loss 0.731747  gradient for w -0.816226   true loss at the new parameters 0.168303
  step 2: tape says loss 0.731747  gradient for w -0.816226   true loss at the new parameters 0.112803
correct loop (tape rebuilt every step):
  step 0: loss 0.731747  gradient for w -0.816226
  step 1: loss 0.288594  gradient for w -0.133025
  step 2: loss 0.224312  gradient for w -0.088658
```

In the stale loop the tape is built before the loop, and each step writes the new parameter values into the leaf records only. The tape keeps reporting loss `0.731747` and gradient `−0.816226` at every step: both belong to the starting point. The parameters do move, by the same step each time, and on this one-example problem the true loss at the new parameters happens to keep falling (`0.288594`, `0.168303`, `0.112803`), because the old gradient still points downhill. But this is no longer gradient descent: the step never shrinks and the reported loss never changes. The symptom to look for is a logged loss that is constant to the last digit. The repair is the correct loop: `tape = build(*parameters)` inside the loop.

**Why a researcher cares.** The structure of this section is the structure of an experimental claim in a paper: a protocol fixed in advance, all runs reported, a gate, and a list of what was not tested. The original text's 25 same-state checks (five seeds times the five steps 0, 1, 100, 1000 and 4000) also carry a lesson used in large-scale work: comparing two implementations **at the same parameters** tests the local calculation, while comparing two separately trained runs tests far more (arithmetic order, accumulated rounding) and usually fails to match digit for digit even when both are right. In the main tutorial, [Chapter 15, section 15.11](../../../tutorial/15_backprop_by_hand.md) trains a model with the hand-written backward pass, and section 15.12 compares gradients with PyTorch at the same parameters for the same reason.

## Mental model

Think of the tape as a receipt of one forward computation: values, dependencies, and local rates at one parameter state. Reverse mode combines that receipt into sensitivities for one selected output. It does not update the parameters, refresh stale records, choose a scientifically appropriate loss, or prove that numerical agreement generalizes beyond the tested cases.

## Speaking the language

Say “node handle,” “stored value,” “local partial,” “output adjoint,” “parent occurrence,” and “shared parameter leaf.” Read `backward(tape, output, seed)` as a derivative request for a fixed recorded computation. Distinguish automatic differentiation, numerical differentiation, and symbolic differentiation.

## Translation practice

“Use one weight for every example” means create one leaf and reuse its handle. “Average the losses once” means put that reduction in the graph before requesting gradients. Repair “the handle is three, so the value is three”: the handle names a record whose value may be different. Repair “the graph is acyclic, so its derivatives must be correct”: topology does not verify primitive derivative formulas or prevent caller mistakes.

## Exercises

1. Write the two tape records for x=3 followed by x×x. Give the output value and derivative.
2. For f=(x+y)x at x=2,y=3, account for the two contributions to the x adjoint.
3. For q=x² and f=q+q+q at x=2, find df/dx. What does deduplicating the three uses lose?
4. If an output has no dependency on leaf y, what should y's adjoint be? What if y is used by a later descendant of that output?
5. Explain why repeated backward calls need fresh accumulators, and predict the effect of seed −3 on a known gradient (2,−1).
6. A programmer changes a leaf's value after forward construction but retains all other records. Give a multiplication example showing why backward becomes stale.
7. For three loss leaves containing 2,5,8, what are the mean node's derivatives with respect to those leaves? Distinguish these derivatives from the loss values.
8. An engineer gives each example a new equal-valued weight leaf. Why is this different from a shared network parameter?
9. What mathematical derivative is registered by the binary-loss primitive at z=0,y=1? Why does it not differentiate max and absolute value separately at zero?
10. Explain which claims follow from the observed five-seed XOR result and which require later experiments.

## Worked solutions

1. `(3.0, ())` and `(9.0, ((0,3.0),(0,3.0)))`. The two input-slot contributions give derivative six.
2. Through the final product's direct x input, the contribution is x+y=5. Through the sum, the upstream factor is x=2 and the sum's local derivative with respect to x is one, adding two. Total seven.
3. Each q use contributes one, so bar_q=3 and df/dx=3×2x=12. Keeping only one use would give four for a different dependency structure.
4. Zero in both cases. A selected output does not depend on unrelated leaves or on computations that occur downstream from it; direction of dependence matters.
5. Otherwise old contributions can contaminate the new request. Seed −3 scales the gradient to (−6,3), without changing the forward value.
6. If q=x² was built at x=2, it stores q=4 and both local partials two. Replacing the leaf with three leaves those records describing the old point; the correct new output is nine and derivative six. Rebuild the tape.
7. Each derivative is 1/3, whereas the mean's value is five. A sensitivity is not the magnitude of the corresponding loss.
8. The leaves are independent graph coordinates. Shared training needs the sum of all uses' contributions to one parameter; equal values alone do not cause that accumulation.
9. Sigmoid(0)−1=−1/2. It uses the derivative of the smooth complete logit loss. The stable expression's individual kink conventions are not automatically a valid derivative rule for their canceling combination.
10. The implementation met the declared training gate on the four-row table for five specified seeds, and the checked derivatives agreed at recorded states. Held-out generalization, scalable performance, additional architectures, higher-order AD, and broad numerical robustness remain unestablished.

**A correction to the text above.** Worked solution 3 needs an explicit graph for "keeping only one use would give four". With `q = x·x` at `x = 2`, keep both multiplication slots, so `dq/dx = 2 + 2 = 4`. If f is one three-input sum node with occurrences `(q,1), (q,1), (q,1)`, deleting two occurrences changes `bar_q` from 3 to 1 and gives `df/dx = 1·4 = 4`. The binary helpers instead build `r = q + q`, then `f = r + q`. Deduplicating only the addition records leaves one occurrence of q in r, plus the direct occurrence of q in f. Then `bar_q = 1 + 1 = 2` and `df/dx = 2·4 = 8`. With no deleted occurrences, either graph gives 12. Deleting a multiplication slot as well is a further error, as NN05-25 shows.

## Checkpoint

Build a small scalar graph yourself, predict its node records and every adjoint, and test a deliberately missing contribution. Then trace one neural-network parameter through the shared batch graph and explain the mean factor. Run the fixed experiment and distinguish its hand checks, numerical comparisons, training observations, and untested claims. Arrays, forward-mode APIs, higher-order derivatives, and framework comparisons remain required later work in the [research program](README.md).

[Previous chapter](04_gradient_audits_and_numerical_failures.md) · [Laboratory guide](autodiff/README.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you read or write code that differentiates a computation.

1. **Request.** Which output is being differentiated, with respect to which leaves, with which seed? Is the output one number?
2. **Record.** What was recorded in the forward pass: which values, which parent occurrences, which local partials? At which input values? Is the record still current, or have the leaves changed since?
3. **Primitives.** For each primitive: what is its domain, where is it not differentiable, and who wrote its derivative rule? Was that rule checked alone?
4. **Sharing.** Which values are used more than once? Does every use contribute, and do the contributions add?
5. **Order.** Is every node processed after all of its children? What guarantees it: append order, a depth-first sort, or the layout of the source code?
6. **Ownership.** Where do the adjoints live: a fresh list per request, or one accumulator per leaf? If accumulators: who clears them, and when?
7. **Floats.** Can a stored partial be exactly zero while the real derivative is not (saturation)? Can any value overflow?
8. **Evidence.** Which independent route confirmed the gradient, on which inputs, within which allowance? Which deliberately broken version did the test catch?
9. **Claim.** Is a statement about derivative agreement being used as a statement about training, or the reverse? Which runs were declared in advance?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- The call that runs reverse mode in the main tutorial's training loop: `code/03_train_tiny_gpt.py` line 142, `loss.backward()`, with `opt.zero_grad()` on line 141 to clear the per-leaf accumulators.
- The chain rule on a three-node graph, by hand, with the same "rates multiply along a chain" reading: [The Transformer, line by line 8, section 8.3](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).
- The module contract (forward caches, backward adds into `grads`): [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md) and `code/09_transformer_numpy_backprop.py` lines 32 to 35.
- Accumulation over uses of one value: `code/09_transformer_numpy_backprop.py` lines 295 to 298 (`dx += ...` for the query, key and value branches), line 83 (`np.add.at` for repeated token ids), line 418 (the tied embedding's second use).
- Finite-difference checking of every module: `numerical_gradient`, `code/09_transformer_numpy_backprop.py` line 457, and [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md).
- The theory this chapter implements: [lesson 046](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), sections "A graph stores local operations and shared dependencies" and "Why reverse topological order works".
- Forward mode, dual numbers and the survey's worked tables, recreated: [`prereq/documents/01_automatic_differentiation/TUTORIAL.md`](../../documents/01_automatic_differentiation/TUTORIAL.md).
- The next step, arrays in place of scalars: [chapter 06](06_array_reverse_mode.md), and the array rules it rests on in [lesson 062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md).
- The validated engine and its tests: [`autodiff/engine.py`](autodiff/engine.py), [`autodiff/test_engine.py`](autodiff/test_engine.py) (the diamond test asserts the derivative 17 on line 27), and a copy with provenance in `code/prereq/scalar_autodiff.py`.

### A small investigation

**Question.** How does the cost of one reverse pass compare with the cost of getting the same gradient by finite differences, as the network grows?

- **Cost model, fixed first.** Count one unit of work per tape node built (forward) and one per parent occurrence used (backward). A tape with V nodes and E parent occurrences costs `V + E` for the loss and the whole gradient. Central finite differences need two forward passes per parameter: `2·P·V` for P parameters.
- **Prediction, written before running.** (a) `E/V` stays below 2 for every width, because each operation has at most two parent occurrences and leaves have none. (b) The ratio (finite-difference cost)/(reverse cost) grows in proportion to P: about `2P/(1 + E/V)`. With `E/V` near 1.6 that is about `0.77·P`.
- **Method.** Use the hand counts of section "Rebuild the neural network from scalar operations" for `d = 2`, `n = 4` (the XOR table) and hidden widths 2 to 128. The formulas for V and E were checked against tapes built by the validated engine for four shapes, (d, h, n) = (2, 4, 4), (2, 8, 4), (3, 2, 4) and (1, 2, 3), giving V = 146, 274, 104, 47 and E = 220, 428, 148, 63; the record of that check is in the step-layer notes file `runs/prereq_steps_20261208/NN05_notes.md`, section "Checks done outside the snippets".
- **Criterion, decided before running.** The prediction passes if `E/V < 2` in every row and if ratio/P lies between 0.7 and 0.9 in every row.

<!-- run:NN05-22 -->
```python
def counts(d, h, n):
    """Nodes V and parent occurrences E of the scalar tape for d inputs, h hidden units, n examples."""
    parameters = d * h + 2 * h + 1
    # per example: d input leaves; per hidden unit d products, d additions, 1 tanh;
    # output: h products, h additions; 1 loss node
    nodes_per_example = d + h * (2 * d + 1) + 2 * h + 1
    edges_per_example = h * (2 * d + 2 * d + 1) + 2 * h + 2 * h + 1
    mean_nodes = (n - 1) + 1 + 1          # n-1 additions, one reciprocal leaf, one product
    mean_edges = 2 * (n - 1) + 2
    V = parameters + n * nodes_per_example + mean_nodes
    E = n * edges_per_example + mean_edges
    return parameters, V, E


print("hidden  parameters P   nodes V   edges E   E/V    reverse cost V+E   finite-diff cost 2*P*V   ratio")
for h in (2, 4, 8, 16, 32, 64, 128):
    P, V, E = counts(2, h, 4)
    reverse = V + E
    finite = 2 * P * V
    print(f"{h:6d} {P:13d} {V:9d} {E:9d} {E / V:6.3f} {reverse:18d} {finite:24d} {finite / reverse:7.1f}")

P, V, E = counts(2, 4, 4)
print()
print("check against the XOR graph of the chapter: V =", V, "(the chapter records 146)")
```

<!-- out:NN05-22 -->
```text
hidden  parameters P   nodes V   edges E   E/V    reverse cost V+E   finite-diff cost 2*P*V   ratio
     2             9        82       116  1.415                198                     1476     7.5
     4            17       146       220  1.507                366                     4964    13.6
     8            33       274       428  1.562                702                    18084    25.8
    16            65       530       844  1.592               1374                    68900    50.1
    32           129      1042      1676  1.608               2718                   268836    98.9
    64           257      2066      3340  1.617               5406                  1061924   196.4
   128           513      4114      6668  1.621              10782                  4220964   391.5

check against the XOR graph of the chapter: V = 146 (the chapter records 146)
```

- **Result.** `E/V` runs from 1.415 to 1.621: below 2 in every row, so (a) passes. The ratio column divided by P: `7.5/9 = 0.83`, `13.6/17 = 0.80`, `25.8/33 = 0.78`, `50.1/65 = 0.77`, `98.9/129 = 0.77`, `196.4/257 = 0.76`, `391.5/513 = 0.76`: all between 0.7 and 0.9, so (b) passes. At 513 parameters, finite differences cost about 392 times as much as one reverse pass. The check line reproduces the chapter's 146 nodes.
- **What would have changed my mind.** A ratio that stayed constant as P grew would have meant that reverse mode has no advantage for many parameters. An `E/V` above 2 would have meant that the count of parent occurrences was wrong.
- **What this shows and does not show.** It shows, in this cost model, the statement of the survey: for a function from n inputs to m outputs the Jacobian costs about `n·c·ops(f)` in forward mode and `m·c·ops(f)` in reverse mode, with a small constant c (source 1, section 3.2); a scalar loss has `m = 1`. It does not measure seconds: the count ignores that a tape append is slower than a float addition, and that a model with a million parameters needs array primitives, the subject of chapter 06. It also says nothing about memory, which for reverse mode grows with the number of recorded operations.

### Say it in one minute

Practise this aloud until you can say it without reading.

"A scalar reverse-mode engine has two parts. The forward part runs the computation one primitive at a time and appends a record for each: the value, and for every input occurrence the handle of the parent and the local partial derivative at the current values. The list of records is the tape, and because every record is appended after its parents, the tape is in topological order. The backward part answers one request: the derivative of the seed times one chosen output with respect to every node. It makes a fresh list of zeros, puts the seed at the output, and walks the tape from the end to the start. For each parent occurrence it adds the child's adjoint times the local partial to the parent's adjoint. The plus-equals matters: a value used twice receives two contributions, and overwriting loses one. The order matters: a node must hear from all its children before it reports to its parents. The cost is proportional to nodes plus edges, for all the derivatives at once. A handle is a position, not a value; equal values in different leaves are not shared parameters; and the tape describes one point, so after a parameter update it must be rebuilt. I trust the gradient because separate routes agree within stated allowances and a deliberately broken version is caught, and I treat a training result as a separate observation about one protocol."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** For `f = a·b + a` at `a = 3`, `b = 4`, write the tape and compute every adjoint for the output f.

*Solution.*

1. Record 0, leaf a: `(3.0, ())`.
2. Record 1, leaf b: `(4.0, ())`.
3. Record 2, `p = a·b`: value 12; partial for a is 4, for b is 3: `(12.0, ((0, 4.0), (1, 3.0)))`.
4. Record 3, `f = p + a`: value 15; partials 1 and 1: `(15.0, ((2, 1.0), (0, 1.0)))`.
5. Backward, adjoints `[bar_a, bar_b, bar_p, bar_f]`. Seed: `[0, 0, 0, 1]`.
6. Child 3, occurrence `(2, 1.0)`: `bar_p = 0 + 1·1 = 1`. `[0, 0, 1, 1]`.
7. Child 3, occurrence `(0, 1.0)`: `bar_a = 0 + 1·1 = 1`. `[1, 0, 1, 1]`.
8. Child 2, occurrence `(0, 4.0)`: `bar_a = 1 + 1·4 = 5`. `[5, 0, 1, 1]`.
9. Child 2, occurrence `(1, 3.0)`: `bar_b = 0 + 1·3 = 3`. `[5, 3, 1, 1]`.
10. Answer: `∂f/∂a = 5`, `∂f/∂b = 3`.
11. Check: `f = ab + a`, so `∂f/∂a = b + 1 = 5` and `∂f/∂b = a = 3`.

**Problem 2 (by hand: a node used twice).** For `q = x·x`, `g = q·q` at `x = 3`, compute `dg/dx` on the tape. Count the paths from x to g.

*Solution.*

1. Record 0: `(3.0, ())`.
2. Record 1, q: value 9, parents `(0, 3.0), (0, 3.0)`.
3. Record 2, g: value 81, parents `(1, 9.0), (1, 9.0)`: q is in both slots, and each slot's partial is the other slot's value, 9.
4. Seed `bar_g = 1`.
5. Child 2: `bar_q = 0 + 1·9 = 9`, then `bar_q = 9 + 1·9 = 18`.
6. Child 1: `bar_x = 0 + 18·3 = 54`, then `bar_x = 54 + 18·3 = 108`.
7. Answer `dg/dx = 108`.
8. Check: `g = x⁴`, `dg/dx = 4x³ = 4·27 = 108`.
9. Paths: two edges from x to q, two edges from q to g: `2·2 = 4` paths, each with product `3·9 = 27`; `4·27 = 108`. The reverse sweep used 4 multiply-add steps (one per edge) for 4 paths; with n squarings the path count is `2ⁿ` and the edge count `2n`.

**Problem 3 (find and repair the error).** A student writes the backward loop as `for child in range(len(tape)):` and gets `∂f/∂x = 5`, `∂f/∂y = 0` for `f = (x+y)·x` at `x = 2`, `y = 3`. Explain each wrong number and repair the loop.

*Solution.*

1. The loop visits children 0, 1, 2, 3: forward order.
2. Children 0 and 1 are leaves: nothing happens.
3. Child 2 (the sum s) is processed while its own adjoint is still 0, because its child f has not been processed. It sends `0·1 = 0` to x and `0·1 = 0` to y.
4. Child 3 (f) sends `1·2 = 2` to s and `1·5 = 5` to x.
5. Final adjoints: `[5, 0, 2, 1]`. x has only its direct contribution; the route through s is missing (2 for x, 2 for y), because s reported before it had heard from f.
6. Repair: `for child in range(len(tape) - 1, -1, -1):`, so that every child is processed before its parents.
7. The run confirms both lists:

<!-- run:NN05-28 -->
```python
tape = [(2.0, ()), (3.0, ()), (5.0, ((0, 1.0), (1, 1.0))), (10.0, ((2, 2.0), (0, 5.0)))]   # f = (x + y) * x


def sweep(tape, order):
    adjoints = [0.0] * len(tape)
    adjoints[-1] = 1.0
    for child in order:
        for parent, partial in tape[child][1]:
            adjoints[parent] += adjoints[child] * partial
    return adjoints


print("student (forward order 0,1,2,3):", sweep(tape, range(len(tape))))
print("repaired (reverse order 3,2,1,0):", sweep(tape, range(len(tape) - 1, -1, -1)))
```

<!-- out:NN05-28 -->
```text
student (forward order 0,1,2,3): [5.0, 0.0, 2.0, 1.0]
repaired (reverse order 3,2,1,0): [7.0, 2.0, 2.0, 1.0]
```

8. How the mistake would be caught without knowing the answer: the nudged estimate of NN05-10 gives 7.0 for x.

**Problem 4 (explain aloud).** A colleague asks: "Why does your backward function return a new list every time, when PyTorch stores gradients on the tensors?" Answer aloud in under a minute.

*Model answer.* "Both are reverse mode, and both must add when a value is used more than once inside one request. They differ in who owns the result. My function allocates a fresh list of zeros for each request, puts the seed at the chosen output, and returns that list, so two requests can never mix: asking twice gives two equal, separate answers. PyTorch keeps one accumulator on each leaf tensor, and each backward call adds into it. That is convenient when one update needs gradients from several losses or several batches, because they sum without extra code. The price is that the accumulators must be cleared before the next update, which is what zero grad does. If I forget it, every step uses the sum of all gradients so far. With a fresh list there is nothing to forget, but if I want a sum of two requests I must add corresponding entries of the two lists myself."

For requests on the same tape, use `[a + b for a, b in zip(g1, g2)]`. For `g1 = [7.0, 2.0]` and `g2 = [14.0, 4.0]`, this gives `[21.0, 6.0]`. Python's `g1 + g2` concatenates the lists, giving `[7.0, 2.0, 14.0, 4.0]`; it does not add adjoints. The lists must have matching node order and length.

**Problem 5 (coding).** Add two primitives, subtraction and division, in the engine's pattern. Division must refuse a divisor whose value is zero. Test them on `f = (x − y)/(x + y)` at `x = 3`, `y = 1` against the formula and against nudging.

*Solution.* Local partials: for `a − b` they are 1 and −1. For `a/b` they are `1/b` (the numerator's slot) and `−a/b²` (the denominator's slot; from `d/db (a·b⁻¹) = −a·b⁻²`). By the quotient rule, `∂f/∂x = 2y/(x+y)²` and `∂f/∂y = −2x/(x+y)²`; at (3, 1) these are `2/16 = 0.125` and `−6/16 = −0.375`.

<!-- run:NN05-23 -->
```python
import math


def leaf(tape, number):
    tape.append((float(number), ()))
    return len(tape) - 1


def mul(tape, left, right):
    a, b = tape[left][0], tape[right][0]
    tape.append((a * b, ((left, b), (right, a))))
    return len(tape) - 1


def add(tape, left, right):
    tape.append((tape[left][0] + tape[right][0], ((left, 1.0), (right, 1.0))))
    return len(tape) - 1


def sub(tape, left, right):
    """left - right: the partial for the right slot is -1."""
    tape.append((tape[left][0] - tape[right][0], ((left, 1.0), (right, -1.0))))
    return len(tape) - 1


def div(tape, left, right):
    """left / right: partials 1/b and -a/b^2. Refuse a zero divisor."""
    a, b = tape[left][0], tape[right][0]
    if b == 0:
        raise ValueError("division by a node whose value is zero")
    tape.append((a / b, ((left, 1.0 / b), (right, -a / (b * b)))))
    return len(tape) - 1


def backward(tape, output, seed=1.0):
    gradient = [0.0] * len(tape)
    gradient[output] = seed
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            gradient[parent] += gradient[node] * partial
    return gradient


def build(x_value, y_value):
    tape = []
    x = leaf(tape, x_value)
    y = leaf(tape, y_value)
    f = div(tape, sub(tape, x, y), add(tape, x, y))      # f = (x - y) / (x + y)
    return tape, x, y, f


tape, x, y, f = build(3.0, 1.0)
gradient = backward(tape, f)
print("f(3, 1) =", tape[f][0])
print("tape   : df/dx =", gradient[x], "  df/dy =", gradient[y])
print("formula: df/dx = 2y/(x+y)^2 =", 2 * 1.0 / 16.0, "  df/dy = -2x/(x+y)^2 =", -2 * 3.0 / 16.0)
h = 1e-6
fx = (build(3.0 + h, 1.0)[0][-1][0] - build(3.0 - h, 1.0)[0][-1][0]) / (2 * h)
fy = (build(3.0, 1.0 + h)[0][-1][0] - build(3.0, 1.0 - h)[0][-1][0]) / (2 * h)
print("nudged : df/dx =", round(fx, 9), "  df/dy =", round(fy, 9))
try:
    build(1.0, -1.0)
except ValueError as error:
    print("x + y = 0 ->", type(error).__name__ + ":", error)
```

<!-- out:NN05-23 -->
```text
f(3, 1) = 0.5
tape   : df/dx = 0.125   df/dy = -0.375
formula: df/dx = 2y/(x+y)^2 = 0.125   df/dy = -2x/(x+y)^2 = -0.375
nudged : df/dx = 0.125   df/dy = -0.375
x + y = 0 -> ValueError: division by a node whose value is zero
```

`sub` and `div` each append one record with two parent occurrences, as `add` and `mul` do. The tape gradient, the formula and the nudged estimate agree: `0.125` and `−0.375`. `build(1.0, -1.0)` makes `x + y = 0` and the division refuses it with `ValueError` before appending. x is used twice (in the numerator and in the denominator), so its adjoint is a sum of two contributions: `(1/4)·1 + (−2/16)·1 = 0.25 − 0.125 = 0.125`.

**Problem 6 (connects to machine learning).** For the experiment's third fixed case (3 inputs, 2 hidden units, 4 examples): how many parameters are there, how many tape nodes does one loss-and-gradient call build, and how many separate contributions does the leaf of weight `w₀₀` receive in the backward pass?

*Solution.*

1. Parameters: `dh + 2h + 1 = 6 + 4 + 1 = 11`.
2. Per example: input leaves 3; per hidden unit `2d + 1 = 7` nodes, two units give 14; output `2h + 1 = 5`. Total `3 + 14 + 5 = 22`.
3. Four examples: `88`.
4. Mean: `n + 1 = 5`.
5. Tape nodes: `11 + 88 + 5 = 104`. The recorded experiment lists `"tape_nodes": 104` for this case in `autodiff/results.json`.
6. `w₀₀` is used once per example, in the product `w₀₀·x₀`. Four examples: four parent occurrences name its handle, so its adjoint receives four contributions through `+=`.
7. Each contribution already includes the factor `1/4` of the mean, because the mean is a node of the graph that every path to the output passes through.
8. If each example had its own copy of `w₀₀`, each copy would receive one contribution, and the shared-weight gradient would be the sum of the four copies' adjoints (snippet NN05-18).

**Problem 7 (hard: prove the seed rule).** Prove that for a fixed tape and output, the adjoints returned with seed c are c times the adjoints returned with seed 1.

*Solution.*

- To show: for every node v, `bar_v(seed c) = c·bar_v(seed 1)`.
- Assumed: the same tape, the same output, the reverse loop with `+=` over every index from `len(tape) − 1` down to 0 (the loop of NN05-09; the ancestor-restricted loop of NN05-15 gives the same lists, because a non-ancestor ends with adjoint 0 in both), and **exact real arithmetic**. With floats the two sides can differ in the last digit, because rounding does not respect the distributive law: on a chain whose partials are 0.1 (output to a) and 0.7 (a to x), seed 3 gives `(3·0.1)·0.7 = 0.21000000000000002`, while 3 times the seed-1 adjoint is `3·(0.1·0.7) = 0.20999999999999996`. The statement is about the algorithm; in floats it holds up to rounding, and it holds exactly if c is a power of 2 (such as the seed 2 of NN05-09) and no value overflows or becomes subnormal, because multiplying by a power of 2 only changes a float's exponent.

1. Write `A_v` for the adjoint of v with seed 1 and `B_v` for the adjoint with seed c, each at the moment the node v is processed (when it is complete).
2. Start of the induction. The nodes with an index larger than the output's are processed first. Only the output receives a seed, and each of these nodes can receive contributions only from nodes with still larger indices, so all of them keep adjoint 0 under both seeds: `A = B = 0`, and `0 = c·0`. Some of them may use the output (a later descendant, such as g in NN05-15), but they send it `0 × partial = 0`. So the output ends with `A = 1` and `B = c`, and `B = c·A`. The claim holds for every node processed so far.
3. Induction step: let v be the next node in reverse order and suppose `B_u = c·A_u` for every node u processed earlier. Every child of v has a larger index than v, so all children of v are among them.
4. By the update rule, `A_v = Σ over uses [A_child × partial]` and `B_v = Σ over uses [B_child × partial]`, with the same partials, because the tape is the same.
5. Substitute step 3: `B_v = Σ [c·A_child × partial]`.
6. Take the common factor c out of the finite sum (distributive law): `B_v = c·Σ [A_child × partial] = c·A_v`.
7. By induction the claim holds for every node of the tape. For a node that is not an ancestor of the output, both adjoints are 0, and `0 = c·0`.
8. Numerical check from this chapter: seed 1 gave `(7, 2)` and seed 2 gave `(14, 4)` (NN05-09); seed −3 gave `(−21, −6)` (NN05-15), and the same rule answers exercise 5 of the original text: seed −3 turns `(2, −1)` into `(−6, 3)`.
9. Remark: the same argument shows that the backward pass is **linear** in the seed. That is the property chapter 06 names a vector–Jacobian product: with several outputs, the seed becomes a vector of weights, one per output.

## Notebook

The companion notebook is [`pqNN05_scalar_autodiff_engine.ipynb`](../../../notebooks/prereq_steps/pqNN05_scalar_autodiff_engine.ipynb) (source: `notebooks/prereq_steps/pqNN05_scalar_autodiff_engine.py`). It is the workbench for this chapter: it builds the tape engine in the same stages, prints the tape and the adjoint table after every step, draws this chapter's figures live from `code/prereq_steps/figures/fNN05.py`, lets you change the expression, the input values, the order of the backward pass and the width of the network, and ends with five "Try it" exercises with worked answers that run. It uses only the standard library, NumPy, Matplotlib and SymPy; the PyTorch comparisons of this chapter are in the snippets above, not in the notebook.

## Sources

Every URL below was opened on 2026-12-08. The file `runs/prereq_steps_20261208/NN05_sources_checked.md` lists, for each, the claim and the supporting phrase found on the page.

**Primary sources**

1. Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, "Automatic Differentiation in Machine Learning: a Survey", *Journal of Machine Learning Research* 18(153):1–43, 2018. <https://jmlr.org/papers/v18/17-468.html> (PDF: <https://jmlr.org/papers/volume18/17-468/17-468.pdf>), accessed 2026-12-08. Used for: the distinction between manual, numerical, symbolic and automatic differentiation (section 1 and Figure 2 of the survey; this chapter's first section); the adjoint and the two-phase reverse mode (section 3.2; the backward-pass sections); the operation-count statement for forward and reverse mode (section 3.2; the investigation).
2. PyTorch documentation, version 2.15, "Autograd mechanics". <https://docs.pytorch.org/docs/2.15/notes/autograd.html>, accessed 2026-12-08. Used for: the graph of `Function` objects with input tensors as leaves and output tensors as roots; "the graph is recreated from scratch at every iteration"; the conventions for points where a function is not differentiable.
3. PyTorch documentation, version 2.15, `torch.Tensor.backward`. <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>, accessed 2026-12-08. Used for: "Computes the gradient of current tensor wrt graph leaves"; accumulation in the leaves and the need to zero `.grad`; the `gradient` argument (the seed). The behaviour was also run here with torch 2.15.0 (snippet NN05-11).
4. Andrej Karpathy, micrograd, file `micrograd/engine.py`. <https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py>, accessed 2026-12-08. Used for: an object-based scalar engine whose `backward` builds a topological order with a recursive helper and then calls each node's backward step in reverse order, with `+=` into each input's `grad` (the section on the order of the backward pass).
5. Python 3.13 documentation, "The Python Tutorial, 5. Data Structures". <https://docs.python.org/3.13/tutorial/datastructures.html>, accessed 2026-12-08. Used for: `list.append`; methods that only modify the list return `None`; tuples are immutable; a one-item tuple needs a trailing comma; a set has no duplicate elements.
6. Python 3.13 documentation, "math — Mathematical functions". <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Used for: `math.log1p` is accurate for x near zero; `math.isfinite`; CPython raises `ValueError` for invalid operations such as `log(0.0)` and `OverflowError` for results that overflow such as `exp(1000.0)`.
7. Python 3.13 documentation, "sys — System-specific parameters and functions", `sys.float_info`. <https://docs.python.org/3.13/library/sys.html>, accessed 2026-12-08. Used for: `epsilon` is the "difference between 1.0 and the least value greater than 1.0 that is representable as a float" (the spacing `2.2·10⁻¹⁶` in the saturation discussion).

**Secondary sources to expand with**

- The course's own recreation of the survey's tables, with forward mode and dual numbers: [`prereq/documents/01_automatic_differentiation/TUTORIAL.md`](../../documents/01_automatic_differentiation/TUTORIAL.md). Adds the forward (tangent) view that this chapter does not build.
- [Chapter 15 of the main tutorial](../../../tutorial/15_backprop_by_hand.md): the same ideas at the size of a whole Transformer, with every backward rule written and checked.
- The micrograd repository's README, <https://github.com/karpathy/micrograd> (opened 2026-12-08), and its `demo.ipynb`, which the README describes as a demo of training a 2-layer network: a compact object-based engine to compare with this chapter's tape. Reading both shows which design choices are essential (accumulation, order) and which are taste (objects or indices).

**Unverified**

- The claim, repeated from the survey, that the reverse-mode cost constant is "guaranteed to be c < 6 and typically c ∼ [2, 3]" is the survey's citation of Griewank and Walther, *Evaluating Derivatives* (SIAM, 2008). The survey's sentence was read; the monograph was not opened, so it is not listed as a source. This chapter's own count (`V + E` with `E/V < 2`) is in a simpler cost model and does not depend on that bound.
