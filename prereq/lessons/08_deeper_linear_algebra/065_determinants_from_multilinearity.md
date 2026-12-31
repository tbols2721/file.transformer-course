# 065 Determinants from multilinearity

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. One 3-by-3 matrix, called B in the added parts, is carried through the whole lesson; its determinant is computed by hand three ways (the signed permutation sum, elimination, and cofactors), then in plain Python with exact fractions, then with NumPy.

## Prerequisites

Read [019 on permutations and finite counting](../02_algebra/019_counting_and_combinatorics.md), [024 on reversible elimination](../03_linear_algebra/024_elimination_and_linear_systems.md), [025 on bases and independence](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), and [026 on determinants and eigenvalues](../03_linear_algebra/026_determinants_and_eigenvalues.md). We use finite sums and products, induction, functions and their composition, the standard basis, and ordinary matrix multiplication. The code additionally uses lists, tuples, comprehensions, loops, functions, and exact rational arithmetic from the Python track.

Lesson 026 stated general determinant properties while explicitly postponing their construction and proofs. This lesson supplies those proofs. It does not assume the general determinant formula, multiplicativity, or the determinant criterion for invertibility. Elimination and the meaning of an inverse were established independently in 024.

Fix a positive integer n. Scalars belong to **K**, meaning either the real numbers R or the complex numbers C, chosen once for the calculation. Vector operations use the usual addition and scalar multiplication in K^n. Complex conjugation is not part of any determinant definition here. The arguments use finite algebra, not real ordering of matrix entries, integration, or complex polynomial root existence. We also define the determinant of the unique empty 0-by-0 matrix as one to handle 1-by-1 cofactors consistently.

## Learning goals

Construct permutation signs without assuming their consistency. Prove existence and uniqueness of the normalized alternating multilinear form on n ordered vectors in K^n. Derive column and row rules, transpose invariance, cofactor expansion, triangular evaluation, and multiplication of determinants in a noncircular order. Prove the inverse criterion and adjugate identity, and distinguish these algebraic facts from numerical conditioning or a theorem guaranteeing complex roots.

## Mental model

Separate three jobs. A permutation records a way to choose one row coordinate from each column without reusing a row. Its sign records the parity of reordering those choices. Multilinearity expands each column into its basis coordinates; alternation cancels selections that repeat a basis direction. Only signed permutation selections survive.

For real matrices, the familiar oriented-area picture motivates the desired behavior: scaling one edge scales the measurement, and exchanging two ordered edges reverses orientation. It is motivation, not our proof of a general volume theorem. Complex matrices have complex determinants, so a positive-versus-negative volume picture does not describe their values. The algebraic construction applies to both chosen scalar systems without relying on that picture.

Keep the logical order visible:

```text
inversion parity → consistent permutation signs
                 → signed sum exists and has the defining properties
                 → every alternating multilinear form is c times that sum
                 → transpose, row/column rules, cofactors, multiplication
                 → adjugate identities and the inverse criterion.
```

No step may appeal backward to a theorem it is meant to establish. In particular, “volumes multiply” cannot serve as the proof of multiplicativity when no general volume construction has been supplied.

## Speaking the language

| Notation or term | Spoken reading | Semantic reading |
| --- | --- | --- |
| `a_ij` | “a sub i j” | Entry in row i and column j; indices in the proofs start at one. |
| `[a_1,...,a_n]` | “the matrix with columns a one through a n” | Each a_j is an entire n-component vector. |
| `S_n` | “S sub n” | The set of bijections of {1,...,n} to itself, called permutations. |
| `p∘q` | “p composed with q” | Apply q first: `(p∘q)(j)=p(q(j))`. |
| `inv(p)` | “the inversion count of p” | Number of pairs j<k whose values satisfy p(j)>p(k). |
| `sgn(p)` | “the sign of p” | The scalar `(-1)^inv(p)`, equal to one or minus one. |
| multilinear | “linear in each argument separately” | Change one column linearly while holding every other column fixed. |
| alternating | “zero whenever two arguments agree” | Two equal columns force the form's value to zero. |
| normalized | “one on the standard ordered basis” | The value at the identity matrix is exactly one. |
| `A_hat(i,j)` | “A with row i and column j deleted” | An ordered (n−1)-by-(n−1) matrix; remaining indices keep their order. |
| `C_ij` | “the i j cofactor” | `(-1)^(i+j) det(A_hat(i,j))`. |
| `adj(A)` | “the adjugate of A” | The transpose of the cofactor matrix, not generally A's inverse. |

A **bijection** is a function that reaches every element of its target exactly once. A permutation can be displayed as the list `p(1),...,p(n)`. The word **sign** here refers to permutation parity; it is not a positivity comparison with the matrix's determinant. “Even permutation” means its inversion count is even, not that its entries are even numbers.

**Vocabulary for the proof below.** An **adjacent descent** is a neighbouring pair in decreasing order: a position r with `p(r) > p(r + 1)`. In (3, 1, 4, 2), positions 1 and 2 hold the descent 3 > 1. If no neighbouring pair decreases, every pair of neighbours increases, so the whole list increases.

## Prove permutation signs before using them

An **inversion** in a permutation list is an out-of-order pair of positions: j<k but p(j)>p(k). For p=(3,1,4,2), the inversions are the value pairs (3,1), (3,2), and (4,2), so inv(p)=3 and sgn(p)=−1. The count is a finite nonnegative integer determined by the list itself.

First exchange values at two adjacent positions r,r+1. Call those values a,b. Every other position lies either before both or after both. Its two comparisons with a and b contribute the same total number of inversions after the exchange: only their order, not their values, has changed. The pair (a,b) itself changes from an inversion to a non-inversion or conversely. Thus the inversion count changes by exactly minus one if a>b and plus one if a<b. Every adjacent exchange changes the sign.

If the list is not increasing, it has an adjacent descent somewhere. Otherwise each consecutive pair would increase, forcing the entire list to be increasing. Swap an adjacent descent; the inversion count decreases by one. This cannot continue indefinitely because that count is a nonnegative integer. When it reaches zero the increasing permutation of {1,...,n} is (1,...,n). We have therefore constructed a sorting procedure using exactly inv(p) adjacent exchanges. Reversing it constructs p from the identity with the same number of exchanges.

This also proves parity is independent of the chosen adjacent-exchange procedure. Starting from the identity, whose inversion count is zero, each exchange changes the count's parity. If any sequence of m adjacent exchanges produces p, then `m` and `inv(p)` have the same parity. Different sequences may have different lengths; they cannot have different parities.

An exchange of arbitrary positions r<s can be performed using adjacent exchanges: move the value at r rightward to s in s−r steps, then move the original value at s, now at position s−1, leftward to r in s−r−1 steps. Values strictly between the endpoints return to their original positions. The total `2(s−r)−1` is odd, so any two-position exchange changes the sign. Such an exchange is a **transposition**. It follows that the parity of any transposition decomposition of p is also determined by p, not chosen by the decomposition.

We need one further identity. Represent q as a sequence of m adjacent position exchanges starting from the identity. Applying that same sequence of position exchanges to the list p gives the list p∘q: swapping positions composes a list-function on the right by the corresponding position permutation. Each exchange reverses sign regardless of the starting values, so

```text
sgn(p∘q) = (-1)^m sgn(p) = sgn(p) sgn(q).
```

This is **multiplicativity of permutation sign**, proved without determinants. Since `p∘p^(-1)` is the identity, `sgn(p)sgn(p^(-1))=1`. Each sign equals its own reciprocal, hence `sgn(p^(-1))=sgn(p)`. The inverse permutation reverses the rearrangement; it is not formed by taking reciprocals of the displayed entries.

### A finite audit of the permutation identities

The program represents one-based permutation values in Python's zero-based tuples. `p[value-1]` implements p(value). The tuple method `p.index(i)` returns the zero-based position holding i, so adding one gives the inverse permutation's value at i. The [Python permutations iterator](https://docs.python.org/3.14/library/itertools.html#itertools.permutations) enumerates rearrangements of the input positions; with our distinct input values, every resulting tuple is a different permutation.

```python
from itertools import permutations

def inversions(p):
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))

def sign(p):
    return (-1) ** inversions(p)

def compose(p, q):
    return tuple(p[value - 1] for value in q)

p, q = (3, 1, 4, 2), (2, 1, 4, 3)
print("p inversions/sign", inversions(p), sign(p))
print("q inversions/sign", inversions(q), sign(q))
print("p after q", compose(p, q), sign(compose(p, q)))
print("q after p", compose(q, p), sign(compose(q, p)))
print("inverse p", tuple(p.index(i) + 1 for i in range(1, 5)))
compositions = swaps = 0
for n in range(5):
    choices = list(permutations(range(1, n + 1)))
    for a in choices:
        for b in choices:
            assert sign(compose(a, b)) == sign(a) * sign(b)
            compositions += 1
        for i in range(n):
            for j in range(i + 1, n):
                changed = list(a)
                changed[i], changed[j] = changed[j], changed[i]
                assert sign(changed) == -sign(a)
                swaps += 1
print("composition cases", compositions)
print("two-position swap cases", swaps)
for n in range(6):
    signs = [sign(a) for a in permutations(range(1, n + 1))]
    print("n/even/odd", n, signs.count(1), signs.count(-1))
```

Expected output:

```text
p inversions/sign 3 -1
q inversions/sign 2 1
p after q (1, 3, 2, 4) -1
q after p (4, 2, 3, 1) -1
inverse p (2, 4, 1, 3)
composition cases 618
two-position swap cases 164
n/even/odd 0 1 0
n/even/odd 1 1 0
n/even/odd 2 1 1
n/even/odd 3 3 3
n/even/odd 4 12 12
n/even/odd 5 60 60
```

There is one permutation of the empty list and its inversion count is zero. For n≥2, pairing each permutation with the result of swapping its first two positions pairs an even permutation with an odd one, with no fixed pair member. This proves the equal counts observed from n=2 onward; observing several equal counts would not prove them for every n. The 618 composition checks cover `(0!)²+...+(4!)²`, not all possible sizes.

### Step by step: permutation signs

This part takes the section above one idea at a time: what a permutation is as a list, how to count its inversions, why one adjacent exchange changes the count by exactly one, why an exchange of two far-apart positions is an odd number of adjacent exchanges, and why signs multiply when permutations are composed.

#### Idea 1: a permutation is a list, and an inversion is a pair that is out of order

**Say it aloud.** Read `p = (3, 1, 4, 2)` as "p is the permutation three, one, four, two". By meaning: "p sends position one to the value three, position two to the value one, position three to the value four and position four to the value two." Read `p(1) = 3` as "p of one equals three". Read `inv(p) = 3` as "the inversion count of p is three". Read `sgn(p) = (-1)^inv(p)` symbol by symbol as "sign of p equals minus one to the power of the inversion count of p", and by meaning as "plus one when the number of out-of-order pairs is even, minus one when it is odd". Do not say "p is negative": p is a list, not a number. Only its sign is the number plus one or minus one.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A permutation of `{1, 2, 3, 4}` is a function from that set to itself that uses every value exactly once. The list `(3, 1, 4, 2)` is a way to write the function: the entry in position j is the output p(j).
2. *What are the inputs and outputs?* Inputs are positions 1 to n. Outputs are values 1 to n. Both are whole numbers; neither has a unit.
3. *What would break it?* A repeated value. `(3, 1, 3, 2)` is not a permutation: the value 3 is used twice and the value 4 is never reached.
4. *What is an inversion?* A pair of positions j < k where the earlier position holds the larger value: p(j) > p(k). It is a property of a pair, so the count runs over pairs, not over single entries.
5. *What is the smallest example?* For n = 2 there are two permutations. `(1, 2)` has no inversion and sign +1. `(2, 1)` has one inversion and sign −1.
6. *What is it not saying?* The inversion count is not "how far the entries moved", and an "even permutation" is not one whose entries are even numbers.

**By hand, every step.** Count the inversions of p = (3, 1, 4, 2). Four positions give `4 × 3 / 2 = 6` pairs of positions (lesson 019: the number of ways to choose 2 things from 4). Go through all six, in a fixed order, so that none is missed.

1. Positions 1 and 2 hold 3 and 1. Is 3 > 1? Yes. One inversion. (Definition of inversion.)
2. Positions 1 and 3 hold 3 and 4. Is 3 > 4? No.
3. Positions 1 and 4 hold 3 and 2. Is 3 > 2? Yes. Two inversions so far.
4. Positions 2 and 3 hold 1 and 4. Is 1 > 4? No.
5. Positions 2 and 4 hold 1 and 2. Is 1 > 2? No.
6. Positions 3 and 4 hold 4 and 2. Is 4 > 2? Yes. Three inversions.
7. `inv(p) = 3`. (Count of the "yes" answers.)
8. `sgn(p) = (-1)^3 = (-1)(-1)(-1) = -1`. (Definition of the sign; an odd power of −1 is −1.)

Check by a different route. Count, for each value, how many larger values stand to its left. Value 3: nothing to its left, 0. Value 1: 3 is to its left and larger, 1. Value 4: nothing larger exists, 0. Value 2: 3 and 4 are to its left and larger, 2. Total `0 + 1 + 0 + 2 = 3`. The check agrees.

**Picture.** Look first at the top row of circles: they are the positions 1 to 4. The bottom row of squares holds the values 1 to 4. A line joins each position j to its value p(j); the four lines use four different line styles so they can be told apart without colour. Two lines cross exactly when the earlier position goes to the larger value, so each star marks one inversion, labelled with the pair of values. Count the stars: three. Conclude that the inversion count is the number of crossings in this diagram.

![Positions 1 to 4 on a top row joined by lines to the values 3, 1, 4, 2 on a bottom row, with the three crossings of the lines marked by stars](../../figures/065_inversions.png)

**In Python, line by line.** Plain Python. Python counts positions from zero, so position j in the mathematics is index `j - 1` in the tuple; the print adds one back so the output reads like the hand count.

<!-- run:065-01 -->
```python
p = (3, 1, 4, 2)
n = len(p)
count = 0
for j in range(n):
    for k in range(j + 1, n):
        out_of_order = p[j] > p[k]
        if out_of_order:
            count = count + 1
        print(f"positions {j + 1} and {k + 1}: values {p[j]} and {p[k]}  inversion? {out_of_order}")
print("inversion count:", count)
print("sign:", (-1) ** count)
```
<!-- out:065-01 -->
```text
positions 1 and 2: values 3 and 1  inversion? True
positions 1 and 3: values 3 and 4  inversion? False
positions 1 and 4: values 3 and 2  inversion? True
positions 2 and 3: values 1 and 4  inversion? False
positions 2 and 4: values 1 and 2  inversion? False
positions 3 and 4: values 4 and 2  inversion? True
inversion count: 3
sign: -1
```

Line by line:

- `p = (3, 1, 4, 2)` binds the name `p` to a **tuple**, a fixed list of values. Say: "p gets the tuple three, one, four, two".
- `n = len(p)` stores the number of entries, 4.
- `count = 0` starts the tally at zero.
- `for j in range(n):` runs the indented block with `j` equal to 0, 1, 2, 3 in turn. Say: "for j in range n".
- `for k in range(j + 1, n):` runs an inner block with `k` from `j + 1` up to 3. Because `k` starts above `j`, each pair of positions is visited once, with the earlier position first.
- `out_of_order = p[j] > p[k]` compares the two values. The result is `True` or `False`. `p[j]` is "p at index j".
- `if out_of_order:` adds one to `count` only for a `True`. `count = count + 1` rebinds `count` to a value one larger.
- The `print` inside the loop shows every pair, so the six lines of output are the six hand steps.
- `(-1) ** count` is minus one to the power `count`. The parentheses matter: `-1 ** 3` without them means `-(1 ** 3)`. For an odd power both give −1, but for an even power `-1 ** 2` is −1 while `(-1) ** 2` is 1.

The original program writes the same count in one line: `sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))`. In Python `True` counts as 1 and `False` as 0 inside `sum`, so adding up the comparisons counts the inversions.

#### Idea 2: one adjacent exchange changes the inversion count by exactly one

**Say it aloud.** "Exchanging two neighbours changes the inversion count by plus one or minus one, never by any other amount." By meaning: "one neighbour swap always flips the sign."

**How to think about it.** This is a proof step, so ask: what is to be shown, what may be used, and which pairs can possibly change? Exchange the values a and b at neighbouring positions r and r + 1. A pair of positions is one of three kinds.

1. *Neither position is r or r + 1.* The two values and their order are untouched. The pair is an inversion after the exchange exactly when it was one before.
2. *One position is r or r + 1 and the other is some outside position m.* Position m is either left of both or right of both, because nothing lies between two neighbours. Before the exchange, m is compared once with a and once with b. After the exchange, m is compared once with b and once with a: the same two comparisons, with the same left-right order relative to m. Their total number of inversions is unchanged. This is the step that uses "adjacent": for non-neighbours a position in between would see one value move from its right to its left.
3. *The pair is (r, r + 1) itself.* Before, the values read a then b. After, b then a. If a > b it was an inversion and is not any more: the count drops by one. If a < b it was not and now is: the count rises by one. (a = b cannot happen; a permutation has no repeats.)

So the total changes by exactly −1 or +1.

**By hand, every step.** Check the argument on p = (3, 1, 4, 2), exchanging positions 3 and 4 (the values 4 and 2).

1. Before: p = (3, 1, 4, 2) with 3 inversions, the value pairs (3,1), (3,2), (4,2). (Idea 1.)
2. The value 3 in position 1 is left of both. Before, it meets 4 then 2: `3 > 4` no, `3 > 2` yes, one inversion. After, it meets 2 then 4: `3 > 2` yes, `3 > 4` no, one inversion. Unchanged. (Kind 2.)
3. The value 1 in position 2 is left of both. Before and after, it is smaller than both 4 and 2: zero inversions. Unchanged. (Kind 2.)
4. The pair (3,1) in positions 1 and 2 is not touched: still one inversion. (Kind 1.)
5. The pair itself: before, 4 then 2, an inversion. After, 2 then 4, not an inversion. Minus one. (Kind 3.)
6. After: (3, 1, 2, 4) has `3 - 1 = 2` inversions.

Check by a different route: count the inversions of (3, 1, 2, 4) directly. The pairs out of order are (3,1) and (3,2). Two. The check agrees.

Now sort the whole list, always exchanging a neighbouring pair that is out of order (a **descent**), and watch the count fall by one each time.

1. (3, 1, 4, 2), 3 inversions. Positions 1, 2 hold 3, 1: a descent. Exchange them: (1, 3, 4, 2), 2 inversions.
2. Positions 3, 4 hold 4, 2: a descent. Exchange them: (1, 3, 2, 4), 1 inversion.
3. Positions 2, 3 hold 3, 2: a descent. Exchange them: (1, 2, 3, 4), 0 inversions.
4. No descent is left, so the list is increasing. Three exchanges were used, equal to inv(p) = 3.

A different order of exchanges may be longer (you may exchange a pair and exchange it back), but its length is always odd for this p: each exchange flips the parity of the count, the count starts at 3 (odd) and must end at 0 (even).

**In Python, line by line.**

<!-- run:065-02 -->
```python
def inversions(p):
    return sum(p[j] > p[k] for j in range(len(p)) for k in range(j + 1, len(p)))

def sort_by_adjacent_swaps(start):
    row = list(start)
    swaps = 0
    print(f"start {row}  inversions {inversions(row)}")
    while True:
        descent = next((r for r in range(len(row) - 1) if row[r] > row[r + 1]), None)
        if descent is None:
            break
        row[descent], row[descent + 1] = row[descent + 1], row[descent]
        swaps = swaps + 1
        print(f"swap positions {descent + 1},{descent + 2} -> {row}  inversions {inversions(row)}")
    print(f"sorted after {swaps} adjacent swaps; sign = (-1)**{swaps} = {(-1) ** swaps}")

sort_by_adjacent_swaps((3, 1, 4, 2))
sort_by_adjacent_swaps((4, 2, 3, 1))
```
<!-- out:065-02 -->
```text
start [3, 1, 4, 2]  inversions 3
swap positions 1,2 -> [1, 3, 4, 2]  inversions 2
swap positions 3,4 -> [1, 3, 2, 4]  inversions 1
swap positions 2,3 -> [1, 2, 3, 4]  inversions 0
sorted after 3 adjacent swaps; sign = (-1)**3 = -1
start [4, 2, 3, 1]  inversions 5
swap positions 1,2 -> [2, 4, 3, 1]  inversions 4
swap positions 2,3 -> [2, 3, 4, 1]  inversions 3
swap positions 3,4 -> [2, 3, 1, 4]  inversions 2
swap positions 2,3 -> [2, 1, 3, 4]  inversions 1
swap positions 1,2 -> [1, 2, 3, 4]  inversions 0
sorted after 5 adjacent swaps; sign = (-1)**5 = -1
```

Line by line:

- `def inversions(p):` defines the counting function from Idea 1 in its one-line form.
- `row = list(start)` copies the tuple into a **list**, because a list can be changed in place and a tuple cannot.
- `descent = next((r for r in range(len(row) - 1) if row[r] > row[r + 1]), None)` finds the first index `r` whose value is larger than its right neighbour. The part in parentheses is a **generator**: it produces candidates one at a time. `next(..., None)` takes the first one, or gives `None` if there is none. Say: "descent gets the first r with row at r greater than row at r plus one, or None".
- `if descent is None: break` leaves the loop when the list is sorted. `is None` asks "is this the special value None?"; it is the right test because the valid index 0 would count as false in a plain `if not descent`.
- `row[descent], row[descent + 1] = row[descent + 1], row[descent]` exchanges two entries in one statement. The right side is evaluated first, then both names on the left are assigned.
- The second call sorts (4, 2, 3, 1), which is (1, 2, 3, 4) with positions 1 and 4 exchanged. It takes 5 adjacent exchanges. The original text predicts `2(s − r) − 1 = 2(4 − 1) − 1 = 5`. The output agrees.

**Common mistake.** Deciding the sign from "how many entries are out of place". In p = (3, 1, 4, 2) all four entries are away from home, and four is even, yet the sign is −1. In (2, 1, 3, 4) two entries are away from home and the sign is −1 too. The number of displaced entries does not decide the parity. Notice the mistake by testing on (2, 1): two displaced entries, one inversion, sign −1. The repair is to count pairs out of order, or to count exchanges while sorting, as the two programs above do.

#### Idea 3: composing permutations multiplies their signs

**Say it aloud.** Read `(p∘q)(j) = p(q(j))` as "p composed with q, at j, equals p of q of j". By meaning: "apply q first, then apply p to the result." Read `sgn(p∘q) = sgn(p) sgn(q)` as "the sign of p after q equals the sign of p times the sign of q". How not to say it: "p times q". Composition is not multiplication of the entries, and `p∘q` and `q∘p` are usually different lists.

**How to think about it.** What is to be shown: the sign of a composite. What may be assumed: every adjacent exchange flips the sign (Idea 2), and q can be built from the identity by some number m of adjacent exchanges of positions (the sorting procedure, run backwards). The key fact is about lists: writing the list of `p∘q` means "read p's list in the order q says". So applying to p's list the same m position exchanges that build q turns p's list into the list of p∘q. Each of the m exchanges flips the sign, wherever it starts from. So `sgn(p∘q) = (-1)^m sgn(p)`, and `(-1)^m = sgn(q)`.

First follow just one exchange. Write `τ = (r s)` for the **transposition** that sends r to s, sends s to r, and fixes every other input. This two-symbol cycle notation names a swap; it is not a two-entry list of all a permutation's values. By the earlier definition of composition, `(p∘τ)(r) = p(s)`, `(p∘τ)(s) = p(r)`, and `(p∘τ)(k) = p(k)` for every other k. Thus composing on the right exchanges the entries at positions r and s.

For p = (3, 1, 4, 2) and τ = (1 2), the new list is (1, 3, 4, 2): the first two positions exchanged. In the other order, `τ∘p` exchanges the output values 1 and 2 wherever they occur, giving (3, 2, 4, 1). These are different operations. Repeat the position operation for each exchange that constructs q from the identity to obtain p∘q. The notation `p∘(r s)` in the existence proof below uses this same rule.

**By hand, every step.** p = (3, 1, 4, 2), q = (2, 1, 4, 3). Compute p∘q.

1. j = 1: q(1) = 2, then p(2) = 1. So (p∘q)(1) = 1. (Apply q first.)
2. j = 2: q(2) = 1, then p(1) = 3. So (p∘q)(2) = 3.
3. j = 3: q(3) = 4, then p(4) = 2. So (p∘q)(3) = 2.
4. j = 4: q(4) = 3, then p(3) = 4. So (p∘q)(4) = 4.
5. p∘q = (1, 3, 2, 4). Its only out-of-order pair is (3, 2): one inversion, sign −1.
6. q = (2, 1, 4, 3) has the out-of-order pairs (2,1) and (4,3): two inversions, sign +1.
7. `sgn(p) sgn(q) = (-1)(+1) = -1`, equal to sgn(p∘q). (The identity to check.)

Check by a different route: q is the identity with positions 1, 2 exchanged and positions 3, 4 exchanged. Do those two exchanges on p's list: (3, 1, 4, 2) → (1, 3, 4, 2) → (1, 3, 2, 4). The same list, reached in two exchanges, so the sign changed twice: `(-1)(-1)(-1) = -1`. Both routes agree.

The inverse permutation undoes p. Read p as a table: 1→3, 2→1, 3→4, 4→2. Turn every arrow around: 3→1, 1→2, 4→3, 2→4. Sort by input: p^(-1) = (2, 4, 1, 3). Its out-of-order pairs are (2,1), (4,1), (4,3): three inversions, sign −1, the same sign as p, as the original text proves.

**In Python, line by line.**

<!-- run:065-03 -->
```python
def inversions(p):
    return sum(p[j] > p[k] for j in range(len(p)) for k in range(j + 1, len(p)))

def sign(p):
    return (-1) ** inversions(p)

def compose(p, q):
    return tuple(p[value - 1] for value in q)

p = (3, 1, 4, 2)
q = (2, 1, 4, 3)
for j in range(1, 5):
    inner = q[j - 1]
    outer = p[inner - 1]
    print(f"j = {j}: q(j) = {inner}, then p({inner}) = {outer}")
pq = compose(p, q)
print("p after q:", pq)
print("signs:", sign(p), sign(q), sign(pq), " product of signs:", sign(p) * sign(q))

try:
    wrong = tuple(p[value] for value in q)
    print(wrong)
except IndexError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:065-03 -->
```text
j = 1: q(j) = 2, then p(2) = 1
j = 2: q(j) = 1, then p(1) = 3
j = 3: q(j) = 4, then p(4) = 2
j = 4: q(j) = 3, then p(3) = 4
p after q: (1, 3, 2, 4)
signs: -1 1 -1  product of signs: -1
IndexError - tuple index out of range
```

Line by line:

- `def compose(p, q): return tuple(p[value - 1] for value in q)` walks through the entries of q. Each entry `value` is a one-based value q(j), so `p[value - 1]` is p(q(j)). The `- 1` converts a one-based value to a zero-based index.
- The `for j in range(1, 5):` loop prints the four hand steps. `q[j - 1]` is q(j).
- `sign(p) * sign(q)` multiplies two numbers that are each +1 or −1.
- The `try:` block runs code that may fail. `except IndexError as e:` catches the failure and binds the error object to `e`, so the program can print it and continue. `type(e).__name__` is the name of the kind of error.

**Common mistake.** Forgetting the `- 1`. The final `try`/`except` block does it on purpose: `p[value]` with `value = 4` asks for index 4 of a tuple whose indices are 0 to 3. Python stops with `IndexError - tuple index out of range`, as the output shows. A worse case is a permutation written with values 0 to n − 1 in one place and 1 to n in another: no error is raised and a wrong composite comes out. Notice it by checking that the composite of p with its inverse is the identity. The repair is to pick one convention per program and convert at one place only.

**Why a researcher cares.** Permutations are the mathematics of "the same things in a different order", and order is exactly what a Transformer cannot see without help: [Chapter 8, section 8.6](../../../tutorial/08_math_deep_dive.md) of the main tutorial proves that self-attention without position information gives the same outputs in permuted order when its input rows are permuted. The sign of a permutation is what the determinant adds to that picture: it records whether a reordering can be undone by an even or an odd number of exchanges, and it is the reason a row swap in elimination flips the determinant. Someone who believes that "an exchange is an exchange, the sign cannot matter" writes a determinant routine that returns 6 where the answer is −6; the original program at the end of this lesson contains that wrong routine as a control.

## Specify the object whose existence must be proved

Let `F(v_1,...,v_n)` take n vectors in K^n and return one scalar in K. It is **multilinear** if, for each argument position j and fixed choices of all other vectors,

```text
F(..., alpha*u + beta*v, ...) = alpha*F(...,u,...) + beta*F(...,v,...)
```

for all vectors u,v and scalars alpha,beta. This implies F is zero when any one argument is zero: linearity gives `F(...,0,...)=0*F(...,v,...)=0`. It does not say that changing several arguments together is one linear operation. For two slots, expanding two sums produces four terms, not two.

F is **alternating** when its value is zero whenever two argument vectors are equal. For n=1 there is no pair to compare, so this requirement adds no restriction. A multilinear alternating F changes sign when any two slots exchange. To prove it, put u+v in both selected slots. Alternation makes the value zero, while multilinearity gives

```text
0 = F(...,u,...,u,...) + F(...,u,...,v,...)
    + F(...,v,...,u,...) + F(...,v,...,v,...).
```

The first and last terms vanish by alternation, leaving the middle terms as negatives of one another. Conversely, over R or C, a sign change under swapping implies zero when two arguments agree: that swap leaves the arguments unchanged, so `F=−F`, hence `2F=0` and F=0. We will use the zero-on-equal-arguments definition, avoiding any ambiguity about what “alternating” promises.

Let e_j denote the jth standard basis column: one in coordinate j and zero elsewhere. **Normalization** requires `F(e_1,...,e_n)=1`. Such an F, if it exists, is the determinant of the matrix with those argument columns. The defining requirements have now been stated; they have not yet established that any function satisfies them.

### Step by step: the three defining properties, checked on numbers

The section above lists three requirements: linear in each column, zero on equal columns, one on the identity. Each is abstract. This part first shows the picture the requirements come from (signed area), then checks every requirement on numbers before any proof uses it. For the checks we need a function to test. We use the 2-by-2 expression `ad − bc`, which the original Worked example 1 derives later; here it is only a candidate that we test, not a fact we rely on.

Notation for this part: `det(u, v)` means "the determinant of the matrix whose first column is u and whose second column is v". For u = (a, c) and v = (b, d) the matrix is `[[a, b], [c, d]]` and the candidate value is `ad − bc`.

#### Idea 1: the picture is signed area (and, in three dimensions, signed volume)

**Say it aloud.** Read `det(u, v) = ad − bc` as "the determinant of the columns u and v equals a d minus b c". By meaning: "the area of the parallelogram with sides u and v, counted as positive when the turn from u to v is counter-clockwise and as negative when it is clockwise." Do not say "the determinant is the area": an area is never negative, and the determinant can be. Say "signed area", or say "the absolute value of the determinant is the area".

**How to think about it.**

1. *What kind of object is this?* One number, made from two column vectors (lesson 021: a vector is an ordered list of numbers, drawn as an arrow from the origin).
2. *What are the inputs?* Two arrows from the origin, u and v, in a fixed order: u first, v second. The **parallelogram spanned by** u and v has the four corners 0, u, u + v and v.
3. *What does the size of the number mean?* The area of that parallelogram. If the coordinates are lengths in metres, the area is in square metres.
4. *What does the sign mean?* Orientation. Stand at the origin and look along u. If v lies to your left (a counter-clockwise turn of less than half a turn takes you from u to v), the sign is plus. If v lies to your right, the sign is minus. Exchanging the two columns exchanges left and right, so it flips the sign.
5. *What would make it zero?* u and v on one line through the origin. The parallelogram is then squashed onto a line segment and has no area.
6. *What is it not saying?* It says nothing about the shape of the parallelogram. A long thin parallelogram and a square can have the same area. The original text's exercise 16 returns to this.

**By hand, every step.** Find the area of the parallelogram spanned by u = (3, 1) and v = (1, 2) without the formula, then compare with `ad − bc`.

1. The corners are 0 = (0, 0), u = (3, 1), u + v = (4, 3) and v = (1, 2). (Vector addition, lesson 021: add coordinates.)
2. Enclose the parallelogram in the rectangle from (0, 0) to (4, 3). Its area is `4 × 3 = 12`. (Area of a rectangle: width times height.)
3. Below the side from 0 to u lies a right triangle with corners (0,0), (3,0), (3,1). Its legs are 3 and 1, so its area is `(3 × 1)/2 = 3/2`. (Area of a right triangle: half the product of the legs.)
4. Above the opposite side, from v to u + v, lies a triangle of the same size with corners (1,2), (4,3), (1,3). Area `3/2`.
5. Left of the side from 0 to v lies a right triangle with corners (0,0), (0,2), (1,2). Its legs are 1 and 2, so its area is `(1 × 2)/2 = 1`.
6. Right of the opposite side, from u to u + v, lies a triangle of the same size with corners (3,1), (4,1), (4,3). Area `1`.
7. Two small squares remain in the corners: from (3,0) to (4,1) and from (0,2) to (1,3). Each has area `1 × 1 = 1`.
8. Area outside the parallelogram: `3/2 + 3/2 + 1 + 1 + 1 + 1 = 7`. (Add the six pieces.)
9. Area of the parallelogram: `12 − 7 = 5`. (Whole minus the parts outside.)
10. Formula: a = 3, c = 1 (the column u), b = 1, d = 2 (the column v). `ad − bc = 3 × 2 − 1 × 1 = 6 − 1 = 5`. The same number.
11. Orientation: from u = (3, 1), which points right and slightly up, to v = (1, 2), which points steeply up, the turn is counter-clockwise. The sign is plus, matching `+5`.

Check by a different route: put the columns in the other order. Now a = 1, c = 2, b = 3, d = 1, and `ad − bc = 1 × 1 − 3 × 2 = 1 − 6 = −5`. The same parallelogram, the same area 5, the opposite orientation.

**Picture.** Look first at the left panel: the solid arrow is the first column a1 = (3, 1), the dashed arrow is the second column a2 = (1, 2), and the striped region is the parallelogram they span. Its title computes `3*2 − 1*1 = 5`. In the second panel the same two arrows are given in the other order; the region is the same but it is drawn cross-hatched and the value is −5: the picture is "flipped", as if the sheet had been turned over. In the third panel a2 = (4, 2) is twice a1 = (2, 1); both arrows lie on one line, the region has collapsed to the thick grey segment, and the value is 0. The fourth panel is the identity matrix: the unit square, value 1. The axes are the two coordinates. Conclude: the size of the determinant is an area, the sign is an orientation, and zero means flat.

![Four panels, each with two arrows from the origin and the parallelogram they span: determinant 5, determinant minus 5 for the same arrows in the other order, determinant 0 for two arrows on one line, and determinant 1 for the unit square](../../figures/065_parallelograms.png)

**In Python, line by line.** Plain Python with exact fractions. The second function measures the signed area in a way that does not use `ad − bc`: it walks around the four corners and adds up `x0*y1 − x1*y0` for each side, then halves the total. This is the "shoelace" rule for the signed area of a polygon whose corners are listed in order; it is used here only as an independent check.

<!-- run:065-04 -->
```python
from fractions import Fraction

def det2(a, b, c, d):
    return a * d - b * c

def shoelace(points):
    total = Fraction(0)
    for i in range(len(points)):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % len(points)]
        total = total + x0 * y1 - x1 * y0
    return total / 2

cases = [("columns (3,1) and (1,2)", (3, 1), (1, 2)),
         ("the same two columns swapped", (1, 2), (3, 1)),
         ("columns (2,1) and (4,2)", (2, 1), (4, 2)),
         ("the identity", (1, 0), (0, 1))]
for name, u, v in cases:
    corner = (u[0] + v[0], u[1] + v[1])
    walk = [(0, 0), u, corner, v]
    print(f"{name}: ad - bc = {det2(u[0], v[0], u[1], v[1])},  signed area by walking the corners = {shoelace(walk)}")
```
<!-- out:065-04 -->
```text
columns (3,1) and (1,2): ad - bc = 5,  signed area by walking the corners = 5
the same two columns swapped: ad - bc = -5,  signed area by walking the corners = -5
columns (2,1) and (4,2): ad - bc = 0,  signed area by walking the corners = 0
the identity: ad - bc = 1,  signed area by walking the corners = 1
```

Line by line:

- `def det2(a, b, c, d): return a * d - b * c` is the candidate formula for the matrix `[[a, b], [c, d]]`.
- `def shoelace(points):` takes a list of corner points. `points[(i + 1) % len(points)]` is the next corner, and the `%` (remainder) wraps the last corner back to the first.
- `total = Fraction(0)` starts an exact sum. `total / 2` stays an exact fraction.
- `cases = [...]` is a list of triples: a label and two columns.
- `for name, u, v in cases:` unpacks each triple into three names.
- `corner = (u[0] + v[0], u[1] + v[1])` is the far corner u + v. `walk = [(0, 0), u, corner, v]` lists the corners in the order 0, u, u + v, v.
- `det2(u[0], v[0], u[1], v[1])` passes a = u[0], b = v[0], c = u[1], d = v[1]: the first column is u, the second is v.

In every row the two numbers agree, including the sign and the zero.

In three dimensions the same idea gives a signed volume: three columns span a slanted box (a **parallelepiped**), and the determinant is its volume with a sign for orientation. The left panel of the next picture shows the box spanned by the three columns of the matrix B that this lesson uses from here on; the right panel replaces the third column by `2*a1 − a2`, which lies in the plane of the first two, and the box collapses into that plane. The legend gives each column's coordinates and line style. We return to the right panel when we study dependent columns.

![Two three-dimensional boxes spanned by three arrows: on the left three independent columns give a box with volume 48, on the right the third column lies in the plane of the first two and the box is flat](../../figures/065_flat_volume.png)

The original text says the area picture "is motivation, not our proof". Keep that in mind: the pictures tell you what the three requirements below should be. The proofs use only the requirements.

#### Idea 2: linear in each column separately (multilinear)

**Say it aloud.** Read `F(..., alpha*u + beta*v, ...) = alpha*F(..., u, ...) + beta*F(..., v, ...)` as "F with alpha u plus beta v in one slot equals alpha times F with u in that slot plus beta times F with v in that slot; the dots are the other slots, and they hold the same vectors on both sides". By meaning: "if you freeze every column but one, the output is a linear function of the one column you let move." Do not say "the determinant is linear". It is linear in one column at a time. The next Common mistake shows what goes wrong.

**How to think about it.**

1. *What kind of object is F?* A function that takes n vectors and returns one number.
2. *What is fixed and what varies?* All columns but one are fixed. One column varies.
3. *What are the two separate claims inside "linear"?* Scaling: multiply the moving column by t and the output is multiplied by t. Adding: put a sum `u + w` in the moving column and the output is the sum of the outputs for u and for w.
4. *Why would signed area behave this way?* Scaling one side by t scales the signed area by t. Ordinary area scales by `|t|`; a negative t also reverses orientation. For adding, fix one side and measure the other side’s height with a sign: positive on one side of the fixed line, negative on the other. These signed heights add. Heights on opposite sides cancel in part; their unsigned lengths do not add.
5. *What is the smallest example?* n = 1: `F(a) = a` is linear in its one slot.
6. *What is it not saying?* It does not say `F(u + x, v + y) = F(u, v) + F(x, y)`. Changing two slots at once gives four terms.

**By hand, every step.** Take u = (3, 1), v = (1, 2), w = (1, −1) and t = 5/2. Use the candidate `det(u, v) = u1*v2 − v1*u2` (first coordinate of u times second of v, minus first of v times second of u).

1. `det(u, v) = 3 × 2 − 1 × 1 = 6 − 1 = 5`.
2. `det(w, v) = 1 × 2 − 1 × (−1) = 2 + 1 = 3`. (Subtracting −1 adds 1.)
3. Scaling in column 1: `t*u = (5/2 × 3, 5/2 × 1) = (15/2, 5/2)`. (Scalar multiple: multiply each coordinate.)
4. `det(t*u, v) = 15/2 × 2 − 1 × 5/2 = 15 − 5/2 = 30/2 − 5/2 = 25/2`.
5. `t × det(u, v) = 5/2 × 5 = 25/2`. Steps 4 and 5 agree: the scaling claim holds for these numbers.
6. Adding in column 1: `u + w = (3 + 1, 1 + (−1)) = (4, 0)`.
7. `det(u + w, v) = 4 × 2 − 1 × 0 = 8`.
8. `det(u, v) + det(w, v) = 5 + 3 = 8`. Steps 7 and 8 agree: the adding claim holds for these numbers.
9. The same two checks in column 2, with u fixed: `det(u, w) = 3 × (−1) − 1 × 1 = −4`; `v + w = (2, 1)`; `det(u, v + w) = 3 × 1 − 2 × 1 = 1`; and `det(u, v) + det(u, w) = 5 + (−4) = 1`. They agree.

Check by a different route: prove the adding claim for all numbers, not only these. With u = (u1, u2), w = (w1, w2), v = (v1, v2): `det(u + w, v) = (u1 + w1)v2 − v1(u2 + w2)`. Distribute: `u1 v2 + w1 v2 − v1 u2 − v1 w2`. Regroup: `(u1 v2 − v1 u2) + (w1 v2 − v1 w2) = det(u, v) + det(w, v)`. Every term contains exactly one coordinate of the moving column, which is why the distributive law is all that is needed.

**Picture.** Look at the left panel first. The striped parallelogram stands on a1 and a2 and has signed area 5. Doubling only a1 (the longer arrow labelled `2*a1`) produces the larger parallelogram, striped and dotted parts together, with signed area 10: twice, not four times. In the middle panel the first column is split as u + w. The striped parallelogram on u and a2 has signed area 5, the dotted one on w and a2 (drawn starting at the tip of u) has signed area 3, and the thick outline on u + w and a2 has signed area 8. The two shaded shapes do not tile the outline: some shading is outside it, and some of its interior is unshaded. Their signed areas add, as the height calculation below explains. In the right panel a multiple of a1 is added to a2: the tip of a2 slides along the dotted line parallel to a1, the base and the height do not change, and the area stays 5. This is a **shear**. Conclude: scaling one column scales the signed area by the same factor, adding inside one column adds signed areas, and adding a multiple of one column to another changes nothing.

![Three panels: doubling one side doubles its area; two shaded parallelograms have signed areas that add to the outlined parallelogram’s area without tiling it; a shear keeps the area](../../figures/065_column_rules.png)

**Moving picture.** [The three properties of signed area](../../viz/pages/065_determinant_three_properties.html) The columns (3, 1) and (1, 2) span signed area 5. Scaling one column, adding inside it, shearing, exchanging columns and collapsing them show the defining rules. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, scaling and shear sliders and two column tips to drag, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute det(u, v), det(w, v) and det(u + w, v) for w = (1, −1) by hand.

**Reading the middle panel by signed heights.** Fix the common side v = a2 = (1, 2), whose length is √5. The perpendicular unit arrow `(2, −1)/√5` points to the side of its line containing u. The dot product with this arrow measures signed height: for a moving first column x, `h(x) = (2x_1 − x_2)/√5`. Thus `h(u) = (2×3 − 1)/√5 = 5/√5`, `h(w) = (2×1 − (−1))/√5 = 3/√5`, and `h(u+w) = (2×4 − 0)/√5 = 8/√5`. The heights add because the dot product is linear. Multiplying each by the fixed base length √5 gives the signed areas 5, 3 and 8. Translating the dotted shape to the tip of u changes neither its edge vectors nor its area. This is an equality of areas, not a claim that the drawn regions fit together.

**In Python, line by line.** Plain Python. `Fraction(5, 2)` is the exact number five halves.

<!-- run:065-05 -->
```python
from fractions import Fraction

def det2(u, v):
    return u[0] * v[1] - v[0] * u[1]

def add(u, w):
    return (u[0] + w[0], u[1] + w[1])

def scale(t, u):
    return (t * u[0], t * u[1])

u, v, w = (3, 1), (1, 2), (1, -1)
t = Fraction(5, 2)

print("det(u, v) =", det2(u, v), "  det(w, v) =", det2(w, v), "  det(u, w) =", det2(u, w))
print("scale column 1:   det(t*u, v) =", det2(scale(t, u), v), "  t*det(u, v) =", t * det2(u, v))
print("add in column 1:  det(u+w, v) =", det2(add(u, w), v), "  det(u, v)+det(w, v) =", det2(u, v) + det2(w, v))
print("scale column 2:   det(u, t*v) =", det2(u, scale(t, v)), "  t*det(u, v) =", t * det2(u, v))
print("add in column 2:  det(u, v+w) =", det2(u, add(v, w)), "  det(u, v)+det(u, w) =", det2(u, v) + det2(u, w))
print("equal columns:    det(u, u) =", det2(u, u), "  det(v, v) =", det2(v, v))
print("identity:         det(e1, e2) =", det2((1, 0), (0, 1)))
print("swap:             det(v, u) =", det2(v, u), "  -det(u, v) =", -det2(u, v))
s = add(u, v)
print("four-term check:  det(u+v, u+v) =", det2(s, s), "=", det2(u, u), "+", det2(u, v), "+", det2(v, u), "+", det2(v, v))
```
<!-- out:065-05 -->
```text
det(u, v) = 5   det(w, v) = 3   det(u, w) = -4
scale column 1:   det(t*u, v) = 25/2   t*det(u, v) = 25/2
add in column 1:  det(u+w, v) = 8   det(u, v)+det(w, v) = 8
scale column 2:   det(u, t*v) = 25/2   t*det(u, v) = 25/2
add in column 2:  det(u, v+w) = 1   det(u, v)+det(u, w) = 1
equal columns:    det(u, u) = 0   det(v, v) = 0
identity:         det(e1, e2) = 1
swap:             det(v, u) = -5   -det(u, v) = -5
four-term check:  det(u+v, u+v) = 0 = 0 + 5 + -5 + 0
```

Line by line:

- `def det2(u, v): return u[0] * v[1] - v[0] * u[1]` takes two columns. `u[0]` is the first coordinate of u (index 0), `u[1]` the second.
- `def add(u, w)` and `def scale(t, u)` build new tuples; they do not change their inputs.
- `u, v, w = (3, 1), (1, 2), (1, -1)` binds three names in one statement.
- Each `print` shows the two sides of one claim next to each other. Read the second line of output as: "the determinant with t u in column one is twenty-five halves, and t times the determinant is twenty-five halves."
- The line `equal columns` evaluates `det2(u, u)`: the same vector in both slots.
- The last line builds `s = u + v` and puts it in both slots. The output `0 = 0 + 5 + -5 + 0` is the four-term expansion used in the swap proof below.

#### Idea 3: alternating, and why that forces a sign change under a swap

**Say it aloud.** "F is alternating" means "F is zero whenever two of its columns are equal". Read `F(u, u) = 0` as "F of u and u equals zero". Read `F(v, u) = −F(u, v)` as "F with the two columns exchanged is minus F". The first is the definition; the second is a consequence that needs a proof.

**How to think about it.** In the area picture two equal columns give a flat parallelogram, so zero is the right value. The proof that a swap flips the sign is short, and each hypothesis is used once. What is to be shown: `F(u, v) + F(v, u) = 0`. What may be assumed: multilinearity and "equal columns give zero". The idea: put the same vector `u + v` in both slots. The result is zero because the slots are equal. Then expand each slot by linearity.

**By hand, every step.** First with symbols, two slots.

1. `F(u + v, u + v) = 0`. (Alternating: the two slots hold the same vector.)
2. Expand the first slot: `F(u + v, u + v) = F(u, u + v) + F(v, u + v)`. (Linear in slot 1, with slot 2 fixed at u + v.)
3. Expand the second slot of each term: `F(u, u + v) = F(u, u) + F(u, v)` and `F(v, u + v) = F(v, u) + F(v, v)`. (Linear in slot 2.)
4. So `0 = F(u, u) + F(u, v) + F(v, u) + F(v, v)`. (Substitute step 3 into step 2 and use step 1.)
5. `F(u, u) = 0` and `F(v, v) = 0`. (Alternating again.)
6. So `0 = F(u, v) + F(v, u)`, which is `F(v, u) = −F(u, v)`. (Subtract F(u, v) from both sides.)

Now with numbers, u = (3, 1) and v = (1, 2), using the candidate.

1. `u + v = (4, 3)`, and `det(u + v, u + v) = 4 × 3 − 4 × 3 = 0`.
2. `det(u, u) = 3 × 1 − 3 × 1 = 0`. `det(v, v) = 1 × 2 − 1 × 2 = 0`.
3. `det(u, v) = 5` (Idea 2, step 1). `det(v, u) = 1 × 1 − 3 × 2 = −5`.
4. The four terms: `0 + 5 + (−5) + 0 = 0`. It matches step 1.

The converse direction in the original text ("a sign change under swapping implies zero on equal arguments") reads: if `F(u, u) = −F(u, u)`, add F(u, u) to both sides to get `2 F(u, u) = 0`, then divide by 2. The division is where "over R or C" is used: 2 is not zero there. (In arithmetic modulo 2, where `1 + 1 = 0`, the step fails, which is why the lesson chooses the "zero on equal columns" form as its definition.)

#### Idea 4: normalized

**Say it aloud.** Read `F(e_1, ..., e_n) = 1` as "F of the standard basis vectors, in order, equals one". By meaning: "the unit square (or unit cube) has signed area (or volume) plus one." This fixes the unit of measurement and the choice of which orientation counts as positive.

**How to think about it.** Without this requirement the first two properties do not pin down one function: if F is multilinear and alternating, so is 5F, and so is the zero function. The original section "Prove uniqueness" shows that the value on the identity is the only freedom left. Smallest check: `det(e1, e2)` with e1 = (1, 0) and e2 = (0, 1) is `1 × 1 − 0 × 0 = 1`.

**Common mistake.** Treating the determinant as linear in the whole matrix: writing `det(A + B) = det(A) + det(B)` or `det(2A) = 2 det(A)`. Run the numbers.

<!-- run:065-06 -->
```python
def det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]

A = [[3, 1], [1, 2]]
B = [[1, 0], [4, 1]]
A_plus_B = [[A[i][j] + B[i][j] for j in range(2)] for i in range(2)]
two_A = [[2 * A[i][j] for j in range(2)] for i in range(2)]
one_column_doubled = [[2 * A[0][0], A[0][1]], [2 * A[1][0], A[1][1]]]

print("det(A) =", det2(A), "  det(B) =", det2(B))
print("det(A + B) =", det2(A_plus_B), "  but det(A) + det(B) =", det2(A) + det2(B))
print("det(2A) =", det2(two_A), "  but 2*det(A) =", 2 * det2(A), "  and 2**2 * det(A) =", 2 ** 2 * det2(A))
print("only column 1 doubled:", det2(one_column_doubled))
```
<!-- out:065-06 -->
```text
det(A) = 5   det(B) = 1
det(A + B) = 7   but det(A) + det(B) = 6
det(2A) = 20   but 2*det(A) = 10   and 2**2 * det(A) = 20
only column 1 doubled: 10
```

For these matrices `det(A + B)` is 7 and `det(A) + det(B)` is 6. Doubling the whole matrix doubles both columns, so the determinant is multiplied by 2 twice: 20, not 10. Doubling one column gives 10. Notice the mistake with the smallest test there is: `det(I + I) = det(2I) = 4` for the 2-by-2 identity, while `det(I) + det(I) = 2`. The repair is to say "linear in one column with the others held fixed", and for a whole-matrix scale to count the columns: `det(tA) = t^n det(A)` for an n-by-n matrix.

**Why a researcher cares.** The main tutorial's linear algebra foundations define the determinant by exactly these three properties ([section 19, "Determinants and volume"](../../../tutorial/00_math_foundations_2_linear_algebra.md#determinant)), and its list of common mistakes there includes "calling negative determinant negative geometric volume". The `t^n` rule is the one that bites in practice: for a d-by-d weight matrix W with `det(W) ≠ 0` and a nonzero scalar t, `log|det(tW)| = d log|t| + log|det W|`, so rescaling a layer by a harmless-looking factor shifts a log-volume term by d times the log of that factor. With d in the hundreds, a factor of 0.9 moves the term by tens of units. A researcher who expects the shift to be `log 0.9` misreads a likelihood by a wide margin. The nonzero conditions make both logarithm arguments positive. If t = 0 or W is singular, the determinant is zero and its real logarithm is undefined; a numerical `-inf` is not a finite real value of this identity.

## Construct a function and prove existence

For an n-by-n matrix A, define the candidate

```text
D(A) = Σ_{p in S_n} sgn(p) ∏_{j=1}^n a_{p(j),j}.
```

This is the **signed permutation formula**, also called the Leibniz formula. In each product, j visits every column once, and the permutation p selects every row once. There are n! products. This construction is a finite polynomial in the entries, so it gives a scalar for every matrix over the chosen K.

It is multilinear in the columns. Fix column j. Every product has exactly one factor from that column; replacing that factor by `alpha*u_{p(j)}+beta*v_{p(j)}` distributes into two terms. Summing gives exactly the required linearity identity, with all other columns fixed.

It is alternating. Suppose columns r and s are equal. Pair a permutation p with the permutation obtained by exchanging p(r) and p(s), namely `p∘(r s)`. These permutations differ because p never repeats a value; exchanging twice returns the original, so the pairing partitions the finite sum into disjoint two-term groups. Their signs are opposite by the transposition result. Their products agree: the factors from equal columns have simply exchanged their selected row values, and scalar multiplication is commutative. Each pair therefore cancels. D(A)=0.

It is normalized. In I_n, a product is nonzero only if p(j)=j for every j. That is the identity permutation, with sign one and product one. Thus D(I_n)=1. We have constructed an alternating multilinear normalized function; existence is proved. For n=1 it gives D([a])=a. The n=0 convention is consistent with one empty permutation, sign one, and an empty product equal to one.

### Step by step: the signed permutation sum, term by term

This part reads the formula slowly, computes it by hand for a 2-by-2 matrix and for the 3-by-3 matrix B with every sign worked out, and then slows down the three proofs (multilinear, alternating, normalized) by watching each one happen on numbers.

The matrix used from here to the end of the lesson:

```text
B = [ 2 -1  3]
    [ 1  4  0]
    [-2  5  1]
```

Its columns are a1 = (2, 1, −2), a2 = (−1, 4, 5), a3 = (3, 0, 1). Its entry in row i and column j is written `b_ij`; for example `b_31 = −2` (row 3, column 1).

#### Idea 1: what the formula says

**Say it aloud.** Read `D(A) = Σ_{p in S_n} sgn(p) ∏_{j=1}^n a_{p(j),j}` symbol by symbol as "D of A equals the sum, over all permutations p in S n, of the sign of p times the product, for j from one to n, of a sub p of j comma j". By meaning: "for every way of choosing one entry from each column so that no two chosen entries share a row, multiply the chosen entries, attach plus or minus according to the parity of the choice, and add up all the results." The capital sigma `Σ` means "add"; the capital pi `∏` means "multiply" (lesson 015 introduced both). Do not read `a_{p(j),j}` as "a times p of j": the subscript is an address, row p(j) and column j, not a multiplication.

**How to think about it.**

1. *What kind of object is D(A)?* One number, computed from the n × n entries of A.
2. *What does one term look like?* A product of n entries, one from column 1, one from column 2, and so on. The permutation p says which row to use in each column: in column j use row p(j).
3. *Why is no row used twice?* Because p is a permutation: its values p(1), ..., p(n) are all different.
4. *How many terms?* One per permutation: n! of them (lesson 019). For n = 2 that is 2, for n = 3 it is 6, for n = 4 it is 24, for n = 10 it is 3,628,800. The formula is for understanding and proving, not for computing large determinants.
5. *What is the sign for?* For n ≥ 2, leaving out the signs preserves multilinearity and normalization but fails alternation in general. On the identity only the diagonal product survives, giving 1 with or without signs. On the 2-by-2 matrix of all ones, the unsigned sum is 2 despite equal columns. The Common mistake below runs the unsigned sum.
6. *What is the smallest example?* n = 1: one permutation, the identity, sign +1, product `a_11`. So D([a]) = a.

**By hand, every step.** First n = 2, for `A = [[a, b], [c, d]]`, so `a_11 = a`, `a_12 = b`, `a_21 = c`, `a_22 = d`.

1. S_2 has two permutations: (1, 2) and (2, 1). (All orderings of two values.)
2. p = (1, 2): no inversion, sign +1. Column 1 uses row p(1) = 1: the entry `a_11 = a`. Column 2 uses row p(2) = 2: the entry `a_22 = d`. Term: `+ a d`.
3. p = (2, 1): one inversion, sign −1. Column 1 uses row p(1) = 2: `a_21 = c`. Column 2 uses row p(2) = 1: `a_12 = b`. Term: `− c b`.
4. Sum: `a d − c b = ad − bc`. (Multiplication of numbers commutes: cb = bc.)

This is the candidate formula that the previous part tested. It now comes out of the general formula.

Now n = 3, for B. S_3 has `3! = 6` permutations. For each one: list the pairs out of order, get the sign, pick the three entries, multiply, attach the sign.

1. p = (1, 2, 3). Pairs out of order: none. Sign `(−1)^0 = +1`. Entries: column 1 row 1 is 2; column 2 row 2 is 4; column 3 row 3 is 1. Product `2 × 4 × 1 = 8`. Term `+8`.
2. p = (1, 3, 2). Pairs out of order: (3, 2). One inversion, sign −1. Entries: column 1 row 1 is 2; column 2 row 3 is 5; column 3 row 2 is 0. Product `2 × 5 × 0 = 0`. Term `−0 = 0`.
3. p = (2, 1, 3). Pairs out of order: (2, 1). One inversion, sign −1. Entries: column 1 row 2 is 1; column 2 row 1 is −1; column 3 row 3 is 1. Product `1 × (−1) × 1 = −1`. Term `−(−1) = +1`.
4. p = (2, 3, 1). Pairs out of order: (2, 1) and (3, 1). Two inversions, sign +1. Entries: column 1 row 2 is 1; column 2 row 3 is 5; column 3 row 1 is 3. Product `1 × 5 × 3 = 15`. Term `+15`.
5. p = (3, 1, 2). Pairs out of order: (3, 1) and (3, 2). Two inversions, sign +1. Entries: column 1 row 3 is −2; column 2 row 1 is −1; column 3 row 2 is 0. Product `(−2) × (−1) × 0 = 0`. Term `0`.
6. p = (3, 2, 1). Pairs out of order: (3, 2), (3, 1), (2, 1). Three inversions, sign −1. Entries: column 1 row 3 is −2; column 2 row 2 is 4; column 3 row 1 is 3. Product `(−2) × 4 × 3 = −24`. Term `−(−24) = +24`.
7. Add the six terms: `8 + 0 + 1 + 15 + 0 + 24 = 48`.

So `D(B) = 48`. This is route one of three. The other two routes (elimination and cofactors) come in later parts and must give 48 too.

Check by a different route, for now a small one: the rule many people memorise for 3-by-3 matrices is "three products down to the right with plus, three products down to the left with minus". Down-right products: `2×4×1 = 8`, `(−1)×0×(−2) = 0`, `3×1×5 = 15`; total 23. Down-left products: `3×4×(−2) = −24`, `2×0×5 = 0`, `(−1)×1×1 = −1`; total −25. `23 − (−25) = 48`. It agrees. That memorised rule is the six-term formula for n = 3 and does not extend to n = 4, where there are 24 terms and not 8.

**Picture.** Each of the six small grids is the matrix B. In each grid three cells are shaded: one in every column and one in every row. Start at the top left grid: the shaded cells are the main diagonal 2, 4, 1; the title gives p = (1, 2, 3), zero inversions, sign +1 and the term +8. Striped shading marks a permutation with sign +1 and cross-hatched shading marks sign −1, so the sign can be read without colour. Go through the other five grids and match each to one of the hand steps above. Conclude that a determinant is a sum over all "one cell per row and per column" patterns, and that the sign belongs to the pattern, not to the numbers in it.

![Six copies of the 3-by-3 matrix B, each with three shaded cells that share no row and no column, labelled with the permutation, its sign and the resulting term; the six terms add to 48](../../figures/065_permutation_terms.png)

**In Python, line by line.** Plain Python, integers only. The standard library function `itertools.permutations` produces every ordering of its input, in sorted order when the input is sorted.

<!-- run:065-07 -->
```python
from itertools import permutations

B = [[2, -1, 3],
     [1, 4, 0],
     [-2, 5, 1]]
n = 3
total = 0
for p in permutations(range(n)):
    pairs = [(p[j] + 1, p[k] + 1) for j in range(n) for k in range(j + 1, n) if p[j] > p[k]]
    sign = (-1) ** len(pairs)
    factors = [B[p[j]][j] for j in range(n)]
    product = factors[0] * factors[1] * factors[2]
    term = sign * product
    total = total + term
    shown = tuple(row + 1 for row in p)
    print(f"p = {shown}  inversions {pairs}  sign {sign:+d}  factors {factors}  product {product:4d}  term {term:+4d}  running total {total}")
print("determinant:", total)
```
<!-- out:065-07 -->
```text
p = (1, 2, 3)  inversions []  sign +1  factors [2, 4, 1]  product    8  term   +8  running total 8
p = (1, 3, 2)  inversions [(3, 2)]  sign -1  factors [2, 5, 0]  product    0  term   +0  running total 8
p = (2, 1, 3)  inversions [(2, 1)]  sign -1  factors [1, -1, 1]  product   -1  term   +1  running total 9
p = (2, 3, 1)  inversions [(2, 1), (3, 1)]  sign +1  factors [1, 5, 3]  product   15  term  +15  running total 24
p = (3, 1, 2)  inversions [(3, 1), (3, 2)]  sign +1  factors [-2, -1, 0]  product    0  term   +0  running total 24
p = (3, 2, 1)  inversions [(3, 2), (3, 1), (2, 1)]  sign -1  factors [-2, 4, 3]  product  -24  term  +24  running total 48
determinant: 48
```

Line by line:

- `from itertools import permutations` makes the function available.
- `B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]` is a list of three rows. `B[i][j]` is the entry in row index i and column index j, both counted from zero. So `B[2][0]` is −2, the entry `b_31`.
- `for p in permutations(range(n)):` runs the block once for each of the six orderings of `(0, 1, 2)`. Here `p[j]` is the zero-based row chosen in zero-based column j.
- `pairs = [(p[j] + 1, p[k] + 1) for j in range(n) for k in range(j + 1, n) if p[j] > p[k]]` is a **list comprehension**: it builds the list of out-of-order value pairs, shown one-based. Subtracting one from every value does not change which pairs are out of order, so the inversion count of the zero-based tuple equals that of the one-based list.
- `sign = (-1) ** len(pairs)` is plus or minus one.
- `factors = [B[p[j]][j] for j in range(n)]` picks the entry in row `p[j]` of column `j`, for each column. This is the Python form of `a_{p(j),j}`.
- `product = factors[0] * factors[1] * factors[2]` multiplies the three chosen entries. `term = sign * product` attaches the sign.
- `total = total + term` accumulates. The printed "running total" is the sum so far.
- In the format `{sign:+d}`, the `+` asks Python to show the sign of a positive number too. A zero term prints as `+0`.

The six printed lines are the six hand steps, and the last line is 48.

#### Idea 2: why the sum is linear in each column

**Say it aloud.** "Every term contains exactly one entry from column j, so replacing column j by a combination splits every term in two."

**How to think about it.** What is to be shown: `D` with `alpha*u + beta*v` in column j equals `alpha*D(with u) + beta*D(with v)`. What may be assumed: the distributive law for numbers. The proof is one observation: each of the n! products has one and only one factor from column j. Watch it in a single term of B. In the term for p = (2, 3, 1), the factor from column 1 is `b_21 = 1`. Write column 1 as `u + w` with u = (2, 0, −2) and w = (0, 1, 0). The factor becomes `u_2 + w_2 = 0 + 1`, and the term `(0 + 1) × 5 × 3` is `0 × 5 × 3 + 1 × 5 × 3`: the same term computed with u in column 1 plus the same term computed with w in column 1. Summing over all six permutations gives `D(u, a2, a3) + D(w, a2, a3)`. The previous part checked this numerically for 2-by-2 matrices; the notebook lets you check it for B.

#### Idea 3: why equal columns give zero (the pairing argument)

**Say it aloud.** "When two columns are equal, the terms cancel in pairs: each permutation has a partner with the opposite sign and the same product."

**How to think about it.** What is to be shown: D(A) = 0 when column r equals column s. The partner of p is p with its values at positions r and s exchanged. Three things must be checked, and the original text checks each: (1) the partner is a different permutation (p(r) and p(s) are different values, so exchanging them changes the list); (2) the partner of the partner is p again, so the permutations split into disjoint pairs; (3) the two signs are opposite (one exchange of two positions flips the sign, by the result on transpositions), and the two products are equal (the two factors that moved come from equal columns).

**By hand, every step.** Let E have equal first and third columns:

```text
E = [2 5 2]
    [1 7 1]
    [4 3 4]
```

1. Take p = (1, 2, 3). Sign +1. Entries: column 1 row 1 is 2; column 2 row 2 is 7; column 3 row 3 is 4. Term `+ 2 × 7 × 4 = +56`.
2. Its partner exchanges p(1) and p(3): (3, 2, 1). Sign −1. Entries: column 1 row 3 is 4; column 2 row 2 is 7; column 3 row 1 is 2. Term `− 4 × 7 × 2 = −56`.
3. The products agree because column 1 and column 3 are the same list (2, 1, 4): p takes row 1 from column 1 and row 3 from column 3; the partner takes row 3 from column 1 and row 1 from column 3. The same two numbers, 2 and 4, in the other order.
4. Pair sum: `56 − 56 = 0`.
5. The other two pairs are (1, 3, 2) with (2, 3, 1), and (2, 1, 3) with (3, 1, 2). The program below prints them: `−6` with `+6`, and `−20` with `+20`.
6. All three pairs cancel. D(E) = 0.

**In Python, line by line.**

<!-- run:065-08 -->
```python
from itertools import permutations

def sign(p):
    return (-1) ** sum(p[j] > p[k] for j in range(len(p)) for k in range(j + 1, len(p)))

E = [[2, 5, 2],
     [1, 7, 1],
     [4, 3, 4]]
seen = set()
for p in permutations(range(3)):
    if p in seen:
        continue
    partner = (p[2], p[1], p[0])
    seen.add(p)
    seen.add(partner)
    term_p = sign(p) * E[p[0]][0] * E[p[1]][1] * E[p[2]][2]
    term_partner = sign(partner) * E[partner[0]][0] * E[partner[1]][1] * E[partner[2]][2]
    show = lambda t: tuple(x + 1 for x in t)
    print(f"{show(p)} gives {term_p:+4d}   partner {show(partner)} gives {term_partner:+4d}   pair sum {term_p + term_partner}")

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
signed = sum(sign(p) * B[p[0]][0] * B[p[1]][1] * B[p[2]][2] for p in permutations(range(3)))
unsigned = sum(B[p[0]][0] * B[p[1]][1] * B[p[2]][2] for p in permutations(range(3)))
print("B with signs:", signed, "  B with the signs forgotten:", unsigned)
```
<!-- out:065-08 -->
```text
(1, 2, 3) gives  +56   partner (3, 2, 1) gives  -56   pair sum 0
(1, 3, 2) gives   -6   partner (2, 3, 1) gives   +6   pair sum 0
(2, 1, 3) gives  -20   partner (3, 1, 2) gives  +20   pair sum 0
B with signs: 48   B with the signs forgotten: -2
```

Line by line:

- `def sign(p):` is the inversion-parity sign in one line.
- `seen = set()` is an empty **set**, a collection that remembers which permutations have been handled. `if p in seen: continue` skips to the next permutation when p was already printed as someone's partner.
- `partner = (p[2], p[1], p[0])` exchanges the first and last entries: the values at the two positions whose columns are equal.
- `term_p` and `term_partner` are the two signed products.
- `show = lambda t: tuple(x + 1 for x in t)` is a small unnamed function that converts zero-based tuples to one-based ones for printing.
- The last three lines compute, for B, the signed sum and the sum with the signs left out.

**Common mistake.** Leaving out the signs and adding all six products. The last line of the output shows the result for B: `−2` and not 48. The unsigned sum has a name, the **permanent**, and it is a different function: it is still linear in each column, but it does not vanish on equal columns (for the 2-by-2 matrix of all ones the signed sum is `1 − 1 = 0` and the unsigned sum is `1 + 1 = 2`). Notice the mistake by testing a matrix with two equal columns: a determinant must return zero. The repair is the sign `(-1) ** inversions`.

#### Idea 4: why the identity gives one

**Say it aloud.** "In the identity matrix only one pattern avoids every zero: the main diagonal."

**How to think about it.** For I_3, a term is nonzero only when every chosen entry is 1. In column j the only nonzero entry is in row j. So p(j) = j for every j: the identity permutation, sign +1, product `1 × 1 × 1`. The other five terms each contain at least one zero factor. D(I_3) = 1.

With Ideas 2, 3 and 4 the sum D has all three required properties, so a determinant exists. The n = 0 remark in the original text: an **empty product** (a product of no factors) is defined as 1, the same way an empty sum is 0, so that multiplying by "nothing more" changes nothing. With one (empty) permutation of sign +1 the formula gives 1 for the 0-by-0 matrix.

**Why a researcher cares.** The formula explains two facts that you will use without thinking later. First, the determinant is a polynomial in the entries, so it is a smooth function of the matrix and automatic differentiation can pass gradients through it. Second, its cost: n! terms makes the formula unusable beyond toy sizes (20! is about 2.4 × 10^18), which is why every library computes determinants by elimination. The NumPy documentation for `numpy.linalg.det` says so directly: "The determinant is computed via LU factorization" (LU factorization is elimination with the steps recorded; lesson 068 studies it). Knowing which algorithm runs tells you its cost (about n³ operations) and its failure modes (rounding, which lessons 063 and 068 treat).

## Prove uniqueness, including the unnormalized case

Suppose F is any alternating multilinear scalar-valued function of n columns in K^n. Set `c=F(e_1,...,e_n)`; do not assume c is nonzero. Write each column as its basis expansion:

```text
a_j = Σ_{i=1}^n a_ij e_i.
```

Expanding F one slot at a time gives

```text
F(a_1,...,a_n)
 = Σ_{i_1=1}^n ... Σ_{i_n=1}^n
     (a_{i_1,1} ... a_{i_n,n}) F(e_{i_1},...,e_{i_n}).
```

If two indices agree, that summand is zero by alternation. If all n indices are distinct, they list {1,...,n} exactly once and therefore define a permutation p with i_j=p(j). Sorting this ordered basis list to `(e_1,...,e_n)` takes inv(p) adjacent exchanges. Each changes F's sign, so

```text
F(e_{p(1)},...,e_{p(n)}) = sgn(p) c.
```

Substitution into the expansion gives `F(A)=c D(A)` for every A. In particular, if F is normalized, c=1 and F=D. Existence and uniqueness are now both proved, and we may write det(A) for D(A).

The stronger conclusion is worth retaining: **every alternating multilinear form of these n columns is its value on I_n times det**. If its value there is zero, it is identically zero. We did not divide by c. This will make the multiplication theorem valid for singular matrices as well as nonsingular ones.

For comparison after completing this argument, [Larry Rolen's determinant notes](https://math.vanderbilt.edu/rolenl/LinearAlgebraNotes8.pdf) introduce the equivalent row-based characterization and permutation formula. The proofs above supply the permutation-parity justification locally rather than treating it as an additional assumption.

### Step by step: uniqueness, by expanding every column in the basis

The section above proves that any alternating multilinear F equals `c D`, where c is F's value on the identity. This part performs the expansion in full for two columns (four terms), counts it for three columns (27 terms), and checks the conclusion on a concrete F that is not normalized.

#### Idea 1: a column is a combination of basis vectors

**Say it aloud.** Read `a_j = Σ_{i=1}^n a_ij e_i` as "column a sub j equals the sum over i from one to n of a sub i j times e sub i". By meaning: "a column is its first entry times the first basis vector, plus its second entry times the second basis vector, and so on." For the first column of B: `(2, 1, −2) = 2 e_1 + 1 e_2 + (−2) e_3`.

**How to think about it.** This is the definition of coordinates (lesson 025): e_1 = (1, 0, 0), e_2 = (0, 1, 0), e_3 = (0, 0, 1), and `2(1,0,0) + 1(0,1,0) − 2(0,0,1) = (2, 1, −2)`. Nothing about determinants is used yet. The point of writing a column this way is that multilinearity can then act on it: a function that is linear in a slot can be evaluated on a sum by evaluating it on each piece.

#### Idea 2: expand slot by slot, discard repeats, sort what is left

**Say it aloud.** Read `F(A) = c D(A)` as "F of A equals c times D of A, for every matrix A", where `c = F(e_1, ..., e_n)`. By meaning: "an alternating multilinear function is completely decided by one number, its value on the identity."

**How to think about it.** What is to be shown: `F(A) = c D(A)`. What may be assumed: F is multilinear and alternating. Not assumed: that c is 1, or that c is not zero. The plan has three moves.

1. *Expand.* Replace every column by its basis expansion and use linearity in each slot. With n slots and n basis vectors per slot this gives `n × n × ... × n = n^n` terms. Each term is a product of n entries of A times F evaluated on a list of basis vectors.
2. *Discard.* If a list of basis vectors repeats one of them, F is zero on it (alternating). Lists with no repeat are permutations of e_1, ..., e_n. So `n!` terms survive out of `n^n`.
3. *Sort.* For a surviving list `(e_{p(1)}, ..., e_{p(n)})`, exchange neighbours until it reads `(e_1, ..., e_n)`. That takes inv(p) exchanges and each one flips the sign of F (the swap result from the section "Specify the object"). So the value is `sgn(p) c`.

What remains is `Σ_p (product of entries) × sgn(p) × c`, which is `c D(A)`.

**By hand, every step.** Two columns: u = (a, c) = `a e_1 + c e_2` and v = (b, d) = `b e_1 + d e_2`. A **bilinear** function is multilinear in two slots; a **trilinear** function is multilinear in three slots. In either case, hold all other slots fixed when testing linearity in one. Let F be any alternating bilinear function and put `k = F(e_1, e_2)`. (The letter k is used here because c is already an entry of the matrix.)

1. `F(u, v) = F(a e_1 + c e_2, v)`. (Write u in the basis.)
2. `= a F(e_1, v) + c F(e_2, v)`. (Linear in slot 1.)
3. `F(e_1, v) = F(e_1, b e_1 + d e_2) = b F(e_1, e_1) + d F(e_1, e_2)`. (Write v in the basis; linear in slot 2.)
4. `F(e_2, v) = b F(e_2, e_1) + d F(e_2, e_2)`. (The same for the other term.)
5. So `F(u, v) = ab F(e_1, e_1) + ad F(e_1, e_2) + cb F(e_2, e_1) + cd F(e_2, e_2)`. (Substitute 3 and 4 into 2: four terms, `2^2`.)
6. `F(e_1, e_1) = 0` and `F(e_2, e_2) = 0`. (Alternating. Two of the four terms are discarded.)
7. `F(e_1, e_2) = k`. (Definition of k.) `F(e_2, e_1) = −k`. (One exchange flips the sign.)
8. `F(u, v) = ad k − cb k = k (ad − bc)`. (Factor out k.)

Step 8 is `F = k D` for n = 2. It is the original Worked example 1, with the unnormalized constant kept. If k = 1 the function is `ad − bc`. If k = 0 the function is zero everywhere, and nothing in the eight steps divided by k.

For n = 3 the same expansion gives `3 × 3 × 3 = 27` terms, one for each choice of a basis vector in each of the three slots. A choice with a repeat (such as e_1, e_1, e_2) contributes zero. The number of choices with no repeat is `3 × 2 × 1 = 6`, so `27 − 6 = 21` terms are discarded and 6 survive. The six survivors are the six signed terms of the determinant’s permutation sum, each multiplied by c. The sign is already part of each determinant term. For p = (3, 2, 1), the product of entries is −24 and the sign is −1, so the signed term is +24. With c = 13 in the program below, its contribution to F(B) is `24 × 13 = 312`, with no second sign factor.

**In Python, line by line.** To test the claim we need an alternating multilinear function that is not the determinant. The program builds one: `F(A)` first mixes the rows of A with a fixed matrix M and then applies D. Mixing with M is a linear map applied to each column, so F is multilinear, and equal columns stay equal after mixing, so F is alternating. Its value on the identity is some number c that is not 1. (This is the same construction that proves `det(AB) = det(A) det(B)` later in the lesson.) The program carries out the 27-term expansion for B and compares.

<!-- run:065-09 -->
```python
from itertools import permutations, product

def sign(p):
    return (-1) ** sum(p[j] > p[k] for j in range(len(p)) for k in range(j + 1, len(p)))

def D(m):
    return sum(sign(p) * m[p[0]][0] * m[p[1]][1] * m[p[2]][2] for p in permutations(range(3)))

def F(m):
    """An alternating multilinear form that is not normalized: mix the rows first, then take D."""
    M = [[1, 2, 0], [0, 1, 3], [2, 0, 1]]
    mixed = [[sum(M[i][k] * m[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return D(mixed)

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

def basis_matrix(rows):
    """The matrix whose column j is the standard basis vector e_(rows[j]+1)."""
    return [[1 if rows[j] == i else 0 for j in range(3)] for i in range(3)]

repeated = distinct = 0
expansion = 0
for rows in product(range(3), repeat=3):
    coefficient = B[rows[0]][0] * B[rows[1]][1] * B[rows[2]][2]
    value = F(basis_matrix(rows))
    if len(set(rows)) < 3:
        repeated += 1
        assert value == 0
    else:
        distinct += 1
        print(f"rows {tuple(r + 1 for r in rows)}: coefficient {coefficient:4d}, F on those basis columns = {value:+d}")
    expansion += coefficient * value
c = F(identity)
print("terms with a repeated basis vector (all zero):", repeated, "  terms that survive:", distinct)
print("c = F(I) =", c, "  D(B) =", D(B), "  c * D(B) =", c * D(B))
print("27-term expansion =", expansion, "  F(B) computed directly =", F(B))
```
<!-- out:065-09 -->
```text
rows (1, 2, 3): coefficient    8, F on those basis columns = +13
rows (1, 3, 2): coefficient    0, F on those basis columns = -13
rows (2, 1, 3): coefficient   -1, F on those basis columns = -13
rows (2, 3, 1): coefficient   15, F on those basis columns = +13
rows (3, 1, 2): coefficient    0, F on those basis columns = +13
rows (3, 2, 1): coefficient  -24, F on those basis columns = -13
terms with a repeated basis vector (all zero): 21   terms that survive: 6
c = F(I) = 13   D(B) = 48   c * D(B) = 624
27-term expansion = 624   F(B) computed directly = 624
```

Line by line:

- `from itertools import permutations, product` imports two iterators. `product(range(3), repeat=3)` produces all 27 triples `(i1, i2, i3)` with each entry 0, 1 or 2: every way to choose a basis vector for each of the three slots.
- `def D(m):` is the signed permutation sum for a 3-by-3 matrix.
- `def F(m):` builds `mixed`, the matrix product of M and m (entry i, j is the sum over k of `M[i][k] * m[k][j]`), and returns `D(mixed)`.
- `def basis_matrix(rows):` returns the matrix whose column j is the basis vector with a one in row `rows[j]`. The expression `1 if rows[j] == i else 0` gives 1 on the chosen row and 0 elsewhere.
- `coefficient = B[rows[0]][0] * B[rows[1]][1] * B[rows[2]][2]` is the product of entries that multilinearity pulls out for this choice: one entry from each column of B.
- `if len(set(rows)) < 3:` detects a repeated basis vector: a set drops duplicates, so fewer than three distinct rows means a repeat. `assert value == 0` stops the program if F is not zero there. It never stops, which is the alternating property observed 21 times.
- For the six choices with no repeat the program prints the coefficient and F's value on those basis columns.
- `expansion += coefficient * value` adds up all 27 terms.

Read the output. The six surviving values are `+13` or `−13`: the constant c = F(I) = 13 times the sign of the permutation. The coefficients are the six products from the hand calculation of D(B): 8, 0, −1, 15, 0, −24. The expansion `8×13 + 0×(−13) + (−1)×(−13) + 15×13 + 0×13 + (−24)×(−13)` is `13 × (8 + 1 + 15 + 24) = 13 × 48 = 624`, and F(B) computed directly is 624.

**Common mistake.** "Normalize F by dividing by c, then use uniqueness of the normalized function." When c = 0 this divides by zero, and the case c = 0 is real: the zero function is alternating and multilinear. The original text avoids the division on purpose, and exercise 11 asks you to find this gap in a proof of the product rule. Notice the mistake by asking of every division in a proof: "can this be zero?" The repair is the statement as proved: `F = c D`, with no restriction on c.

**Why a researcher cares.** Uniqueness is what lets three different algorithms (the permutation sum, cofactor expansion, elimination) be trusted to compute the same number: each is shown to have the three properties, and only one function has them. The same style of argument, "these properties force this object", appears throughout machine learning theory; for example the main tutorial's foundations ([section 19](../../../tutorial/00_math_foundations_2_linear_algebra.md#determinant)) state the determinant's existence and uniqueness as a theorem and cite this lesson for the proof. In practice, when two implementations of one quantity disagree, a uniqueness theorem tells you that at least one of them is wrong, not that there are "two conventions".

## Derive transpose invariance before transferring column rules

The transpose satisfies `(A.T)_ij=a_ji`. Apply the constructed formula:

```text
det(A.T) = Σ_p sgn(p) ∏_j a_{j,p(j)}.
```

For each p, set q=p^(-1). Reindex the product by k=p(j), so j=q(k). The product becomes `∏_k a_{q(k),k}`, while `sgn(p)=sgn(q)`. Inversion is a bijection of S_n with itself, so reindexing the whole finite sum gives exactly det(A). Therefore

```text
det(A.T) = det(A).
```

This proof uses the signed sum and the already proved inverse-sign identity. It does not assume row rules or determinant multiplicativity. It also gives the row-oriented version `det(A)=Σ_p sgn(p)∏_i a_{i,p(i)}`. In complex matrices, `.T` in this mathematical notation means ordinary transpose, with no conjugation.

Column rules now follow from multilinearity and alternation. Multiplying one column by a scalar alpha multiplies det by alpha. Swapping two columns negates it. A zero column or repeated columns force zero. If j≠k, replacing column j by `a_j+t*a_k` gives the original determinant plus t times a determinant with two equal columns; the latter vanishes. Thus adding a multiple of a different column does not change det. The restriction j≠k matters: using the same column would scale it by 1+t instead.

Transpose turns each row operation into the corresponding column operation and preserves determinant, so all these rules hold for rows too. In particular, determinant is separately linear in every row. Scaling the entire n-by-n matrix by alpha scales n columns, hence `det(alpha*A)=alpha^n det(A)`. For n≥2 this is one immediate reason det is not linear as a function of the whole matrix.

### Step by step: transpose, then the rules for column and row operations

This part does three things: it follows one term of the sum through the transpose proof, it derives each column rule from the three properties with the step named, and it checks every rule on numbers by hand (a 2-by-2 matrix) and in Python (the matrix B).

#### Idea 1: the transpose has the same determinant

**Say it aloud.** Read `(A.T)_ij = a_ji` as "the i j entry of A transpose is the j i entry of A". By meaning: "row i of the transpose is column i of the original." Read `det(A.T) = det(A)` as "the determinant of A transpose equals the determinant of A". In this lesson `.T` is the plain transpose; no complex conjugate is taken.

**How to think about it.** What is to be shown: two sums over permutations are equal. They do not match term by term in the same order. The proof matches the term of p in one sum with the term of `q = p^(-1)` in the other. Three facts make that legal: (1) the two terms contain the same n entries; (2) p and its inverse have the same sign (proved in the first section); (3) as p runs through all permutations, so does p^(-1), each exactly once, so the second sum is the first one with its terms listed in a different order.

**By hand, every step.** Follow p = (2, 3, 1) for the matrix B.

1. The transpose of B has rows equal to B's columns: `B.T = [[2, 1, −2], [−1, 4, 5], [3, 0, 1]]`.
2. The term of p in D(B.T) uses, in column j, the entry of B.T in row p(j): `(B.T)_{p(j),j}`. By the definition of transpose this is `b_{j,p(j)}`: the entry of B in row j and column p(j).
3. For p = (2, 3, 1) the three entries are `b_12`, `b_23`, `b_31`, which are −1, 0 and −2.
4. The inverse of p: p sends 1→2, 2→3, 3→1. Turn the arrows around: 2→1, 3→2, 1→3. Sorted by input: q = (3, 1, 2).
5. The term of q in D(B) uses, in column k, the entry of B in row q(k): `b_{q(1),1}`, `b_{q(2),2}`, `b_{q(3),3}`, which are `b_31`, `b_12`, `b_23`: the values −2, −1, 0.
6. Steps 3 and 5 list the same three entries of B, in a different order. Their products are equal (multiplication commutes). Here both products are 0 because one of the entries is 0, which does not affect the argument.
7. sgn(p): the list (2, 3, 1) has the out-of-order pairs (2,1) and (3,1), so sign +1. sgn(q): the list (3, 1, 2) has the out-of-order pairs (3,1) and (3,2), so sign +1. Equal, as proved.

In S_3 the permutations (1,2,3), (1,3,2), (2,1,3) and (3,2,1) are their own inverses, and (2,3,1) and (3,1,2) are inverses of each other. So transposing B exchanges two of the six terms and leaves four in place. The sum cannot change.

Check by a different route: compute D(B.T) by its six terms. Using the rows of B.T above: `2×4×1 = 8` with sign +; `2×0×5 = 0`; `−(−1)×1×1 = +1`; `(−1)×0×(−2) = 0`; `3×1×5 = 15` with sign +; `−3×4×(−2) = +24`. Total `8 + 0 + 1 + 0 + 15 + 24 = 48`. The same as D(B).

From this point every statement about columns is true for rows too, and from here on we write `det` for D, as the original text does.

#### Idea 2: the column rules, each derived from the three properties

**Say it aloud.** Four rules: "scaling one column by alpha multiplies the determinant by alpha"; "exchanging two columns multiplies it by minus one"; "a zero column or two equal columns give zero"; "adding a multiple of one column to a different column leaves it unchanged". Say the last one with the word "different" every time.

**How to think about it.** Each rule is one or two uses of the definition. The only rule that needs an argument is the last, and the argument is short. Replace column j by `a_j + t a_k` with k ≠ j.

1. `det(..., a_j + t a_k, ..., a_k, ...) = det(..., a_j, ..., a_k, ...) + t det(..., a_k, ..., a_k, ...)`. (Linear in slot j: a sum splits, and the scalar t comes out.)
2. In the second determinant, slot j and slot k both hold a_k. It is zero. (Alternating.)
3. So the result is `det(..., a_j, ..., a_k, ...) + t × 0`, the original determinant.

Where is `k ≠ j` used? In step 2. If k = j, the "second determinant" has a_j in slot j and nothing forces two slots to be equal; the operation is then "replace a_j by `(1 + t) a_j`", which is a scaling and multiplies the determinant by `1 + t`.

For the whole matrix: `alpha A` scales each of the n columns by alpha, so the scaling rule applies n times and `det(alpha A) = alpha^n det(A)`.

**By hand, every step.** Use `M = [[3, 1], [1, 2]]`, with `det(M) = 3 × 2 − 1 × 1 = 5`. Apply each row operation and recompute.

1. Multiply row 2 by 7: `[[3, 1], [7, 14]]`. `3 × 14 − 1 × 7 = 42 − 7 = 35`. That is `7 × 5`. (Scaling rule, for rows.)
2. Exchange the rows: `[[1, 2], [3, 1]]`. `1 × 1 − 2 × 3 = 1 − 6 = −5`. That is `−1 × 5`. (Swap rule.)
3. Add 10 times row 1 to row 2: row 2 becomes `(1 + 30, 2 + 10) = (31, 12)`, the matrix is `[[3, 1], [31, 12]]`, and `3 × 12 − 1 × 31 = 36 − 31 = 5`. Unchanged. (Addition rule.)
4. Multiply every entry by 3: `[[9, 3], [3, 6]]`. `9 × 6 − 3 × 3 = 54 − 9 = 45`. That is `3^2 × 5 = 9 × 5`. (Scaling rule twice.)
5. Make the rows equal: `[[3, 1], [3, 1]]`. `3 × 1 − 1 × 3 = 0`. (Alternating.)

Check step 3 by a different route, the splitting argument itself: `det([[3, 1], [31, 12]])` with row 2 written as `(1, 2) + 10 × (3, 1)` splits into `det([[3, 1], [1, 2]]) + 10 × det([[3, 1], [3, 1]]) = 5 + 10 × 0 = 5`.

**In Python, line by line.** Plain Python with exact fractions, on the matrix B (determinant 48).

<!-- run:065-10 -->
```python
from fractions import Fraction
from itertools import permutations

def det(m):
    n = len(m)
    total = Fraction(0)
    for p in permutations(range(n)):
        term = Fraction((-1) ** sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n)))
        for j in range(n):
            term = term * m[p[j]][j]
        total = total + term
    return total

def copy(m):
    return [row[:] for row in m]

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
print("det(B)                          =", det(B))

transpose = [list(column) for column in zip(*B)]
print("det(transpose of B)             =", det(transpose))

m = copy(B); m[1] = [7 * x for x in m[1]]
print("row 2 multiplied by 7           =", det(m))

m = copy(B); m[0], m[2] = m[2], m[0]
print("rows 1 and 3 swapped            =", det(m))

m = copy(B); m[2] = [m[2][k] + 10 * m[0][k] for k in range(3)]
print("row 3 <- row 3 + 10 * row 1     =", det(m))

m = copy(B); m[1] = [x + Fraction(-1, 2) * y for x, y in zip(m[1], m[0])]
print("row 2 <- row 2 - (1/2) * row 1  =", det(m))

m = copy(B); m[1] = [2 * x - y for x, y in zip(m[1], m[0])]
print("row 2 <- 2 * row 2 - row 1      =", det(m), " (not allowed as a 'free' step)")

m = [[3 * x for x in row] for row in B]
print("every entry multiplied by 3     =", det(m), " = 3**3 *", det(B))
```
<!-- out:065-10 -->
```text
det(B)                          = 48
det(transpose of B)             = 48
row 2 multiplied by 7           = 336
rows 1 and 3 swapped            = -48
row 3 <- row 3 + 10 * row 1     = 48
row 2 <- row 2 - (1/2) * row 1  = 48
row 2 <- 2 * row 2 - row 1      = 96  (not allowed as a 'free' step)
every entry multiplied by 3     = 1296  = 3**3 * 48
```

Line by line:

- `def det(m):` is the signed permutation sum for any size. `term = Fraction(...)` starts each term at plus or minus one as an exact fraction; the inner loop multiplies in the chosen entry of each column.
- `def copy(m): return [row[:] for row in m]` builds a new list of new rows. `row[:]` is a copy of a row. Without the copy, changing `m` would change `B` too, because both names would refer to the same lists.
- `transpose = [list(column) for column in zip(*B)]`: `zip(*B)` takes the first entries of all rows together, then the second entries, and so on, which are the columns; each column becomes a row of the transpose.
- `m[1] = [7 * x for x in m[1]]` replaces row 2 (index 1) by 7 times itself.
- `m[0], m[2] = m[2], m[0]` exchanges rows 1 and 3.
- `m[2] = [m[2][k] + 10 * m[0][k] for k in range(3)]` adds 10 times row 1 to row 3.
- `zip(m[1], m[0])` pairs each entry of row 2 with the entry of row 1 in the same column.

Read the output against the rules: 48 for B and for its transpose; `7 × 48 = 336`; `−48` after one exchange; 48 after each of the two row additions; `27 × 48 = 1296` when every entry is tripled.

**Common mistake.** Using a "combined" row operation such as `row 2 ← 2 × row 2 − row 1` during elimination and treating it as free. It is two operations: first scale row 2 by 2 (the determinant doubles), then subtract row 1 (no change). The output line marked "not allowed as a 'free' step" shows 96 where the determinant is 48. People reach for this move to avoid fractions. Notice the mistake by reading each operation as "target row ← 1 × target row + multiple of another row": the coefficient of the target row must be 1. The repair is either to use the fraction (`row 2 ← row 2 − (1/2) row 1`) or to record the factor 2 and divide the final answer by it.

**Why a researcher cares.** These three rules are the complete bookkeeping behind every determinant that a library computes: `numpy.linalg.det` performs row exchanges and row additions (an LU factorization), multiplies the diagonal, and applies one sign per exchange. The rule `det(alpha A) = alpha^n det(A)` also explains a failure you will meet with real matrices: take A = I_500 and scale every entry by the exact decimal 0.1. Its determinant becomes `(1/10)^500 = 10^(−500)`. The next part stores 0.1 as a float, producing a slightly different nonzero determinant that still underflows to `0.0`. The starting determinant matters: scaling A = 10 I_500 by 0.1 instead produces I_500, whose determinant is 1. The dimension and scale factor alone do not establish underflow.

## Triangular matrices and exact elimination now have a proof

A matrix U is **upper triangular** when `u_ij=0` for i>j. In a possibly nonzero term `∏_j u_{p(j),j}`, each selected row must satisfy p(j)≤j. Since p permutes {1,...,n}, `Σ_j p(j)=Σ_j j`. If every p(j)≤j and any is strictly smaller, those sums would differ. Thus all must be equal, leaving only the identity-permutation term:

```text
det(U) = u_11 u_22 ... u_nn.
```

Transpose proves the corresponding lower-triangular rule. The proof does not require nonzero diagonal entries: a zero on the diagonal makes that product zero.

Suppose reversible elimination transforms A to a triangular U, using s row swaps, row scalings by nonzero factors c_1,...,c_r, and additions of multiples of different rows. The proved row rules give

```text
det(U) = (-1)^s (c_1 ... c_r) det(A),
det(A) = (-1)^s det(U) / (c_1 ... c_r).
```

The second line is permitted because the chosen scaling factors are nonzero. An elimination routine that never normalizes pivot rows has no c factors to undo: it tracks swaps and multiplies the final diagonal. A zero pivot candidate does not prove singularity if a nonzero entry below can be swapped into that position. The proof justifies the tracking policy; it does not certify an implementation that forgets a factor.

For exact rational input, a nonzero fraction is a valid pivot. A numerical floating-point implementation needs separate error and pivot-selection analysis. Det(A)≠0 is an algebraic fact about exact A; a tiny computed determinant, a threshold used as zero, and a reliable conditioning estimate are different questions.

### Step by step: triangular matrices and elimination (route two for B)

This part shows why only the diagonal term survives in a triangular matrix, then computes `det(B)` by elimination with every row operation and its effect on the determinant written down, then does the same in Python, and then looks at what NumPy does.

#### Idea 1: a triangular determinant is the product of the diagonal

**Say it aloud.** Read `det(U) = u_11 u_22 ... u_nn` as "the determinant of U equals u one one times u two two, and so on, up to u n n". By meaning: "for a triangular matrix, multiply the diagonal entries; nothing else contributes." It applies only to triangular matrices. For B the diagonal product is `2 × 4 × 1 = 8`, and `det(B)` is 48.

**How to think about it.** U is **upper triangular**: every entry below the main diagonal is zero (`u_ij = 0` when the row number i is larger than the column number j). A term of the permutation sum is nonzero only if none of its chosen entries lies below the diagonal, so in every column j the chosen row p(j) must satisfy p(j) ≤ j. Ask which permutations can do that.

**By hand, every step.** For n = 3.

1. Column 1: the chosen row must be ≤ 1. So p(1) = 1. (Only row 1 is on or above the diagonal in column 1.)
2. Column 2: the chosen row must be ≤ 2, and row 1 is used. So p(2) = 2. (A permutation uses each row once.)
3. Column 3: rows 1 and 2 are used. So p(3) = 3.
4. The only surviving permutation is (1, 2, 3), with sign +1 and product `u_11 u_22 u_33`.

The original text gives the argument for every n in one line by comparing sums: the values p(1), ..., p(n) are 1, ..., n in some order, so they add to the same total as 1 + ... + n; if every p(j) ≤ j and one were strictly smaller, the total would be smaller. A concrete check: `U = [[2, −1, 3], [0, 9/2, −3/2], [0, 0, 16/3]]` has `det(U) = 2 × 9/2 × 16/3`. Compute: `2 × 9/2 = 9`, then `9 × 16/3 = 144/3 = 48`. This U is where elimination takes B, as the next idea shows.

#### Idea 2: elimination with the row-operation rules

**Say it aloud.** Read `det(A) = (-1)^s det(U) / (c_1 ... c_r)` as "the determinant of A equals minus one to the power s, times the determinant of U, divided by the product of the scaling factors", where s is the number of row exchanges. By meaning: "reduce to a triangle, multiply the diagonal, then undo the effect of every exchange and every scaling you performed." If you never scale a row there is nothing to divide by.

**How to think about it.** Elimination uses three kinds of row operation, and the previous part proved what each does to the determinant:

- add a multiple of one row to a different row: no change;
- exchange two rows: multiply by −1;
- multiply a row by a nonzero number c: multiply by c.

Keep a running record beside the matrix: "determinant of the current matrix = (some factor) × determinant of the original". At the end the current matrix is triangular, its determinant is the diagonal product, and you solve for the original determinant. The word **pivot** means the entry on the diagonal that is used to clear the entries below it; it must be nonzero.

**By hand, every step.** Reduce B.

```text
start:        row 1 = ( 2, -1,  3)
              row 2 = ( 1,  4,  0)
              row 3 = (-2,  5,  1)
```

1. Pivot in column 1: `b_11 = 2`, nonzero. No exchange needed.
2. Clear the 1 below it. The multiplier is (entry to clear) ÷ (pivot) = `1/2`. Operation: `row 2 ← row 2 − (1/2) row 1`. Entry by entry: `1 − (1/2)(2) = 1 − 1 = 0`; `4 − (1/2)(−1) = 4 + 1/2 = 9/2`; `0 − (1/2)(3) = −3/2`. New row 2: `(0, 9/2, −3/2)`. Effect on the determinant: none. (Addition rule.)
3. Clear the −2 below the pivot. The multiplier is `−2/2 = −1`. Operation: `row 3 ← row 3 − (−1) row 1`, which is `row 3 + row 1`. Entry by entry: `−2 + 2 = 0`; `5 + (−1) = 4`; `1 + 3 = 4`. New row 3: `(0, 4, 4)`. Effect: none.
4. The matrix is now `[[2, −1, 3], [0, 9/2, −3/2], [0, 4, 4]]`.
5. Pivot in column 2: the entry in row 2 is `9/2`, nonzero. No exchange needed.
6. Clear the 4 below it. The multiplier is `4 ÷ (9/2) = 4 × 2/9 = 8/9`. (Dividing by a fraction multiplies by its reciprocal, lesson 004.) Operation: `row 3 ← row 3 − (8/9) row 2`. Entry by entry: `0 − (8/9)(0) = 0`; `4 − (8/9)(9/2) = 4 − 4 = 0`; `4 − (8/9)(−3/2) = 4 + 24/18 = 4 + 4/3 = 12/3 + 4/3 = 16/3`. New row 3: `(0, 0, 16/3)`. Effect: none.
7. The matrix is upper triangular: `U = [[2, −1, 3], [0, 9/2, −3/2], [0, 0, 16/3]]`.
8. `det(U) = 2 × 9/2 × 16/3 = 48`. (Idea 1.)
9. Record: three row additions, zero exchanges, zero scalings. So `det(B) = (−1)^0 × 48 = 48`.

Check by a different route: route one, the permutation sum, gave 48 in the earlier part. Two routes agree.

Now a matrix that needs an exchange: `P = [[0, 2, 1], [3, 4, 5], [6, 8, 7]]`.

1. Pivot in column 1: `p_11 = 0`. Zero cannot be a pivot. Look below: row 2 has 3 in column 1. Exchange rows 1 and 2: `[[3, 4, 5], [0, 2, 1], [6, 8, 7]]`. Effect: the determinant is multiplied by −1. Record s = 1.
2. Row 2 already has 0 in column 1. Clear the 6 in row 3: multiplier `6/3 = 2`, `row 3 ← row 3 − 2 row 1 = (6 − 6, 8 − 8, 7 − 10) = (0, 0, −3)`. Effect: none.
3. Column 2: pivot 2 in row 2; the entry below it is already 0. Nothing to do.
4. Triangular: `[[3, 4, 5], [0, 2, 1], [0, 0, −3]]`, diagonal product `3 × 2 × (−3) = −18`.
5. Undo the one exchange: `det(P) = (−1)^1 × (−18) = 18`.

Check by a different route, the six-term sum for P: `0×4×7 = 0`; `−0×8×5 = 0`; `−3×2×7 = −42`; `+3×8×1 = 24`; `+6×2×5 = 60`; `−6×4×1 = −24`. Total `0 + 0 − 42 + 24 + 60 − 24 = 18`. It agrees.

And a matrix where no pivot can be found: `[[1, 2, 3], [2, 4, 6], [0, 1, 1]]`. Subtracting 2 × row 1 from row 2 gives the row `(0, 0, 0)`. A zero row makes the determinant zero (the zero-row rule). Row 2 was twice row 1, so the rows were dependent; this is the theme of the last content section.

**In Python, line by line.** Plain Python with exact fractions. The function prints the matrix after every operation.

<!-- run:065-11 -->
```python
from fractions import Fraction

def show(m):
    return "  ".join("[" + " ".join(f"{str(x):>5}" for x in row) + "]" for row in m)

def eliminate(data):
    a = [[Fraction(x) for x in row] for row in data]
    n = len(a)
    swaps = 0
    print("start:", show(a))
    for j in range(n):
        pivot_row = next((i for i in range(j, n) if a[i][j] != 0), None)
        if pivot_row is None:
            print(f"column {j + 1}: no nonzero entry on or below the diagonal, so the determinant is 0")
            return Fraction(0)
        if pivot_row != j:
            a[j], a[pivot_row] = a[pivot_row], a[j]
            swaps = swaps + 1
            print(f"swap rows {j + 1} and {pivot_row + 1}:", show(a))
        for i in range(j + 1, n):
            factor = a[i][j] / a[j][j]
            if factor != 0:
                a[i] = [a[i][k] - factor * a[j][k] for k in range(n)]
                print(f"row {i + 1} <- row {i + 1} - ({factor}) * row {j + 1}:", show(a))
    diagonal = [a[i][i] for i in range(n)]
    product = Fraction(1)
    for d in diagonal:
        product = product * d
    result = (-1) ** swaps * product
    print(f"diagonal {[str(d) for d in diagonal]}, product {product}, swaps {swaps}, determinant {result}")
    return result

eliminate([[2, -1, 3], [1, 4, 0], [-2, 5, 1]])
print()
eliminate([[0, 2, 1], [3, 4, 5], [6, 8, 7]])
print()
eliminate([[1, 2, 3], [2, 4, 6], [0, 1, 1]])
```
<!-- out:065-11 -->
```text
start: [    2    -1     3]  [    1     4     0]  [   -2     5     1]
row 2 <- row 2 - (1/2) * row 1: [    2    -1     3]  [    0   9/2  -3/2]  [   -2     5     1]
row 3 <- row 3 - (-1) * row 1: [    2    -1     3]  [    0   9/2  -3/2]  [    0     4     4]
row 3 <- row 3 - (8/9) * row 2: [    2    -1     3]  [    0   9/2  -3/2]  [    0     0  16/3]
diagonal ['2', '9/2', '16/3'], product 48, swaps 0, determinant 48

start: [    0     2     1]  [    3     4     5]  [    6     8     7]
swap rows 1 and 2: [    3     4     5]  [    0     2     1]  [    6     8     7]
row 3 <- row 3 - (2) * row 1: [    3     4     5]  [    0     2     1]  [    0     0    -3]
diagonal ['3', '2', '-3'], product -18, swaps 1, determinant 18

start: [    1     2     3]  [    2     4     6]  [    0     1     1]
row 2 <- row 2 - (2) * row 1: [    1     2     3]  [    0     0     0]  [    0     1     1]
swap rows 2 and 3: [    1     2     3]  [    0     1     1]  [    0     0     0]
column 3: no nonzero entry on or below the diagonal, so the determinant is 0
```

Line by line:

- `def show(m):` formats a matrix on one line. `f"{str(x):>5}"` writes each entry as text, right-aligned in five characters.
- `a = [[Fraction(x) for x in row] for row in data]` copies the input into exact fractions, so the caller's matrix is never changed and no rounding occurs.
- `for j in range(n):` works on one column at a time, left to right.
- `pivot_row = next((i for i in range(j, n) if a[i][j] != 0), None)` finds the first row at or below the diagonal with a nonzero entry in column j, or `None`.
- `if pivot_row is None:` no pivot exists in this column; the function reports determinant zero and stops. Here j is zero-based. Previous steps cleared every earlier column below its pivot. With no pivot in column j, the first j + 1 columns can have nonzero entries only in the first j rows. Every term of the signed permutation sum must select a different row for each of those j + 1 columns. Only j rows are available, so at least one selected entry is zero and every product is zero. The sum is zero. The swaps and row additions already performed preserve zero versus nonzero determinant, so the input determinant is zero too. This uses the signed sum already proved, without assuming the later theorem about dependent columns.
- `if pivot_row != j:` an exchange is needed. `a[j], a[pivot_row] = a[pivot_row], a[j]` exchanges two rows; `swaps = swaps + 1` records it.
- `factor = a[i][j] / a[j][j]` is the multiplier: entry to clear divided by pivot. With `Fraction` values, `/` is exact.
- `a[i] = [a[i][k] - factor * a[j][k] for k in range(n)]` replaces row i by row i minus factor times row j.
- After the loops, `diagonal` holds the pivots, `product` their product, and `(-1) ** swaps * product` is the determinant.

The first block of output reproduces the hand steps for B: multipliers `1/2`, `−1`, `8/9`, diagonal `2, 9/2, 16/3`, determinant 48. The second block is P: one exchange, diagonal product −18, determinant 18. In the third block an exchange is tried and column 3 still has no pivot: determinant 0.

**Common mistake.** Dividing by the pivot without looking at it, or exchanging rows and forgetting the sign.

<!-- run:065-27 -->
```python
from fractions import Fraction

def careless_determinant(data):
    """Elimination that never exchanges rows and never looks at the pivot before dividing by it."""
    a = [[Fraction(x) for x in row] for row in data]
    n = len(a)
    for j in range(n):
        for i in range(j + 1, n):
            factor = a[i][j] / a[j][j]
            a[i] = [a[i][k] - factor * a[j][k] for k in range(n)]
    result = Fraction(1)
    for i in range(n):
        result = result * a[i][i]
    return result

print("B:", careless_determinant([[2, -1, 3], [1, 4, 0], [-2, 5, 1]]))
try:
    print(careless_determinant([[0, 2, 1], [3, 4, 5], [6, 8, 7]]))
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)

swapped_by_hand = [[3, 4, 5], [0, 2, 1], [6, 8, 7]]
print("rows 1 and 2 exchanged first, sign forgotten:", careless_determinant(swapped_by_hand))
print("with the sign of one exchange:", -careless_determinant(swapped_by_hand))
```
<!-- out:065-27 -->
```text
B: 48
ZeroDivisionError - Fraction(1, 0)
rows 1 and 2 exchanged first, sign forgotten: -18
with the sign of one exchange: 18
```

The careless routine is right for B, where no exchange is needed. For P it divides by the zero in the corner and Python raises `ZeroDivisionError`. Exchanging the rows by hand first avoids the error but gives −18, the determinant of the exchanged matrix; the determinant of P is 18. Notice the mistake by testing any routine on a matrix whose top-left entry is zero and whose determinant you know. The repair is the swap counter in the program above. A related wrong belief: "a zero on the diagonal means the matrix is singular". P has a zero in its corner and determinant 18.

#### Idea 3: what NumPy does, and what floating point changes

Up to here every number was exact. The NumPy arrays below use **float64** (lesson 063): binary floating-point numbers with about 16 significant decimal digits. Results that are not representable must be rounded.

**In Python, line by line.** NumPy.

<!-- run:065-12 -->
```python
import numpy as np

B = np.array([[2.0, -1.0, 3.0], [1.0, 4.0, 0.0], [-2.0, 5.0, 1.0]])
d = np.linalg.det(B)
print("np.linalg.det(B) =", repr(float(d)))
print("equal to 48 exactly?", bool(d == 48.0), "  close to 48?", bool(np.isclose(d, 48.0)))

sign, logabsdet = np.linalg.slogdet(B)
print("slogdet(B): sign", float(sign), " log|det|", float(logabsdet), " exp of it", float(np.exp(logabsdet)))

small = np.eye(500) * 0.1
print("det(0.1 * I_500) =", float(np.linalg.det(small)))
sign, logabsdet = np.linalg.slogdet(small)
print("slogdet(0.1 * I_500): sign", float(sign), " log|det|", float(logabsdet))
print("500 * log(0.1) =", float(500 * np.log(0.1)))
```
<!-- out:065-12 -->
```text
np.linalg.det(B) = 48.00000000000001
equal to 48 exactly? False   close to 48? True
slogdet(B): sign 1.0  log|det| 3.871201010907891  exp of it 48.00000000000001
det(0.1 * I_500) = 0.0
slogdet(0.1 * I_500): sign 1.0  log|det| -1151.2925464970251
500 * log(0.1) = -1151.2925464970228
```

Line by line:

- `import numpy as np` loads NumPy under the short name `np`.
- `B = np.array([[2.0, -1.0, 3.0], ...])` builds a 3-by-3 array of floats.
- `np.linalg.det(B)` computes the determinant by elimination in floating point. `repr(float(d))` shows all the digits Python needs to reproduce the float. The result here is `48.00000000000001`, not exactly 48. Floating-point factorization can round intermediate results. In our hand route, `1/2 = 0.5 = 2⁻¹` is exact in binary, but `8/9` and `16/3` have nonterminating binary expansions and must be rounded. This output does not trace LAPACK’s intermediate operations, so it does not establish which pivots or rounded fractions LAPACK used.
- `d == 48.0` is therefore `False`. `np.isclose(d, 48.0)` asks "equal within a small tolerance?" and is `True`.
- `np.linalg.slogdet(B)` returns two numbers: the sign of the determinant and the natural logarithm of its absolute value. `np.exp(logabsdet)` turns the logarithm back.
- `small = np.eye(500) * 0.1` is the 500-by-500 identity scaled by the stored float nearest 0.1. The intended exact-decimal matrix has determinant `(1/10)^500 = 10^(−500)`. The stored matrix has a slightly different nonzero determinant, still far below the smallest positive binary64 float.
- `np.linalg.det(small)` prints `0.0`. The true value is not zero, but it is smaller than any positive float (the smallest is about `5 × 10^(−324)`), so the product of 500 pivots **underflows** to zero.
- `np.linalg.slogdet(small)` returns sign `1.0` and log `−1151.29...`, which is `500 × log(0.1)`, as the last line confirms to 12 significant digits. Adding 500 logarithms does not underflow.

**Why a researcher cares.** Three facts from this output matter in real work. (1) A float determinant is a rounded number: test it with a tolerance, never with `==`. The original text says the same from the other side: a tiny computed determinant, a threshold used as zero, and a conditioning estimate are different questions. (2) `numpy.linalg.det` "is computed via LU factorization using the LAPACK routine `z/dgetrf`" (NumPy documentation): elimination with pivoting in floating point. The row-operation rules above justify its determinant bookkeeping; the hand example does not trace its pivot choices. (3) Determinants can overflow or underflow, including for large invertible matrices, so machine learning code works with the log-determinant. The NumPy documentation for `slogdet` gives this reason: "If an array has a very small or very large determinant, then a call to `det` may overflow or underflow. This routine is more robust against such issues, because it computes the logarithm of the determinant rather than the determinant itself." For the displayed layer `0.1 * I_500`, calling `np.log(np.linalg.det(small))` returns `-inf` because `det` has already rounded to zero. Use `slogdet` to avoid that intermediate underflow. A 500-dimensional layer need not have this problem: I_500 has determinant 1 and log-determinant 0.

## Derive the cofactor signs rather than drawing a checkerboard

Fix column j. Group the permutation formula according to its selected row i=p(j). Delete row i and column j, retaining the remaining rows and columns in their original increasing order; call that matrix `A_hat(i,j)`. Every permutation with p(j)=i restricts to exactly one permutation q of the remaining n−1 ordered rows among the remaining n−1 ordered columns. Conversely, each q determines exactly one such p.

We must relate their signs. Let a be the number of values smaller than i occurring to the left of position j in p's list. Of the j−1 values to its left, exactly `j−1−a` are larger than i. Of the i−1 values smaller than i in the entire list, exactly `i−1−a` occur to its right. The inversions involving this selected entry therefore number

```text
(j−1−a) + (i−1−a) = i+j−2−2a.
```

All other inversions remain unchanged when the selected position is removed and the remaining values are renamed by their increasing ranks. Those are precisely the inversions of q. Their counts differ by an integer of the same parity as i+j. Consequently

```text
sgn(p) = (-1)^(i+j) sgn(q).
```

This is the source of the alternating cofactor signs. In each group, factor out the selected a_ij. Summing the remaining signed products gives the determinant of the deleted-row-and-column matrix. Thus expansion along any fixed column j is

```text
det(A) = Σ_{i=1}^n a_ij C_ij,
C_ij = (-1)^(i+j) det(A_hat(i,j)).
```

The determinant of the smaller matrix is the **minor** associated with that entry; the signed minor is its **cofactor**. A cofactor need not have the same sign as its checkerboard multiplier because the minor itself may be negative or complex. Apply the column identity to A.T and use transpose invariance for its smaller minors to obtain expansion along any fixed row i:

```text
det(A) = Σ_{j=1}^n a_ij C_ij.
```

For n=1, the deleted matrix is empty, so C_11=1 and the formula returns a_11. Defining its determinant as zero would break this boundary case. Cofactor expansion is now a theorem deduced from the constructed determinant; it was not an unverified recursive definition used to prove its own existence.

### Step by step: cofactor expansion (route three for B)

This part regroups the six terms of `det(B)` to show where an expansion comes from, traces the sign rule `(-1)^(i+j)` on one permutation, and then expands `det(B)` along a row and down a column by hand and in Python.

#### Idea 1: an expansion is the permutation sum, grouped by one column

**Say it aloud.** Read `det(A) = Σ_{i=1}^n a_ij C_ij` (with j fixed) as "the determinant of A equals the sum over rows i of the entry a i j times the cofactor C i j". By meaning: "walk down column j; multiply each entry by the signed determinant of what is left when its row and its column are deleted; add." Read `C_ij = (-1)^(i+j) det(A_hat(i,j))` as "the i j cofactor equals minus one to the power i plus j, times the determinant of A with row i and column j deleted". The value `det(A_hat(i,j))`, before applying the checkerboard multiplier, is the **minor**; multiplying it by `(-1)^(i+j)` gives the **cofactor**. A minor can itself be negative: “before the multiplier” does not mean an absolute value. Do not call the cofactor "the minor".

**How to think about it.** Every term of the permutation sum picks exactly one entry from column j. Sort the n! terms into n groups by the row of that entry. In the group for row i, the common factor `a_ij` can be pulled out. What is left in each term is a product of one entry from each of the other columns, in rows other than i: a term of the determinant of the smaller matrix. The only open question is the sign, which the next idea answers.

**By hand, every step.** Group the six terms of `det(B)` (from the earlier part) by the row chosen in column 1. Column 1 of B is (2, 1, −2).

1. Row 1 chosen in column 1 (entry 2): the permutations (1, 2, 3) and (1, 3, 2), with terms `+8` and `0`. Group total 8.
2. Row 2 chosen in column 1 (entry 1): the permutations (2, 1, 3) and (2, 3, 1), with terms `+1` and `+15`. Group total 16.
3. Row 3 chosen in column 1 (entry −2): the permutations (3, 1, 2) and (3, 2, 1), with terms `0` and `+24`. Group total 24.
4. Pull the common entry out of each group: `8 = 2 × 4`, `16 = 1 × 16`, `24 = (−2) × (−12)`.
5. So `det(B) = 2 × 4 + 1 × 16 + (−2) × (−12) = 8 + 16 + 24 = 48`, and the three numbers 4, 16, −12 must be the cofactors `C_11`, `C_21`, `C_31`.
6. Check `C_21` from its definition. Delete row 2 and column 1 of B: the rows (2, −1, 3) and (−2, 5, 1) lose their first entry, leaving `[[−1, 3], [5, 1]]`. Its determinant is `(−1)(1) − (3)(5) = −1 − 15 = −16`. The sign is `(−1)^(2+1) = (−1)^3 = −1`. So `C_21 = (−1)(−16) = 16`. It matches step 5.

#### Idea 2: where the sign (-1)^(i+j) comes from

**Say it aloud.** Read `sgn(p) = (-1)^(i+j) sgn(q)` as "the sign of p equals minus one to the i plus j, times the sign of q", where q is what remains of p after the entry at position j (whose value is i) is removed and the remaining values are renumbered 1 to n − 1 in order.

**How to think about it.** Removing one entry from the list removes exactly the inversions that involve that entry. So `inv(p) = inv(q) + (number of inversions involving the removed entry)`. Count those. The removed entry has value i and sits at position j. An inversion with it is either a larger value to its left or a smaller value to its right. Let a be the number of smaller values to its left.

- To its left there are j − 1 entries. a of them are smaller, so `j − 1 − a` are larger. Those are inversions.
- In the whole list there are i − 1 values smaller than i. a of them are to the left, so `i − 1 − a` are to the right. Those are inversions.
- Total: `(j − 1 − a) + (i − 1 − a) = i + j − 2 − 2a`.

The numbers `2` and `2a` are even. So this total is even exactly when `i + j` is even: `(−1)^(i + j − 2 − 2a) = (−1)^(i+j)`. The renumbering of the remaining values keeps their relative order, so it does not change inv(q).

**By hand, every step.** Trace it on p = (3, 1, 4, 2), removing position j = 3, whose value is i = 4.

1. Entries to the left of position 3: the values 3 and 1. Both are smaller than 4. So a = 2.
2. Larger values to the left: `j − 1 − a = 3 − 1 − 2 = 0`.
3. Smaller values to the right: `i − 1 − a = 4 − 1 − 2 = 1`. (It is the value 2 in position 4.)
4. Inversions involving the removed entry: `0 + 1 = 1`. Formula: `i + j − 2 − 2a = 4 + 3 − 2 − 4 = 1`. They agree.
5. Remove position 3: the list (3, 1, 2) remains. Its values are already 1, 2, 3, so no renumbering is needed: q = (3, 1, 2).
6. inv(q): the pairs (3,1) and (3,2) are out of order. inv(q) = 2.
7. `inv(p) = inv(q) + 1 = 3`, which matches the count from the first part of this lesson.
8. Signs: `sgn(p) = (−1)^3 = −1`; `(−1)^(i+j) = (−1)^7 = −1`; `sgn(q) = (−1)^2 = +1`. And `−1 = (−1)(+1)`. The relation holds.

The pattern of signs `(−1)^(i+j)` over the positions of a matrix is a checkerboard starting with plus in the top left: `+ − +` in row 1, `− + −` in row 2, `+ − +` in row 3. The checkerboard is a way to remember the result. The inversion count above is the reason for it.

#### Idea 3: expand det(B) along a row and down a column

**By hand, every step.** Along row 1. The entries are `b_11 = 2`, `b_12 = −1`, `b_13 = 3`.

1. `C_11`: delete row 1 and column 1, leaving `[[4, 0], [5, 1]]`. Minor: `4 × 1 − 0 × 5 = 4`. Sign `(−1)^(1+1) = +1`. `C_11 = 4`.
2. `C_12`: delete row 1 and column 2, leaving `[[1, 0], [−2, 1]]`. Minor: `1 × 1 − 0 × (−2) = 1`. Sign `(−1)^(1+2) = −1`. `C_12 = −1`.
3. `C_13`: delete row 1 and column 3, leaving `[[1, 4], [−2, 5]]`. Minor: `1 × 5 − 4 × (−2) = 5 + 8 = 13`. Sign `(−1)^(1+3) = +1`. `C_13 = 13`.
4. `det(B) = b_11 C_11 + b_12 C_12 + b_13 C_13 = 2 × 4 + (−1)(−1) + 3 × 13 = 8 + 1 + 39 = 48`.

Check by a different route: expand down column 3, whose entries are 3, 0, 1.

1. `C_13 = 13`. (Computed above.)
2. `C_23`: delete row 2 and column 3, leaving `[[2, −1], [−2, 5]]`. Minor: `2 × 5 − (−1)(−2) = 10 − 2 = 8`. Sign `(−1)^(2+3) = −1`. `C_23 = −8`.
3. `C_33`: delete row 3 and column 3, leaving `[[2, −1], [1, 4]]`. Minor: `2 × 4 − (−1)(1) = 8 + 1 = 9`. Sign `(−1)^(3+3) = +1`. `C_33 = 9`.
4. `det(B) = 3 × 13 + 0 × (−8) + 1 × 9 = 39 + 0 + 9 = 48`.

All three routes now agree: the permutation sum, elimination and cofactor expansion each give `det(B) = 48`. Notice in step 2 that the entry 0 removes its term although its cofactor, −8, is not zero. Choosing a row or column with zeros saves work.

**In Python, line by line.** Plain Python with exact fractions. The function calls itself on smaller matrices; a function that calls itself is **recursive**.

<!-- run:065-13 -->
```python
from fractions import Fraction

def minor(m, row, column):
    return [[x for j, x in enumerate(values) if j != column] for i, values in enumerate(m) if i != row]

def det(m, depth=0, talk=False):
    if len(m) == 0:
        return Fraction(1)
    total = Fraction(0)
    for j in range(len(m)):
        smaller = minor(m, 0, j)
        sign = (-1) ** j
        value = det(smaller)
        if talk:
            print(f"  entry {m[0][j]:>2} (row 1, column {j + 1}): sign {sign:+d}, delete row 1 and column {j + 1} -> {smaller}, "
                  f"minor {value}, contributes {sign * m[0][j] * value}")
        total = total + sign * m[0][j] * value
    return total

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
print("expansion along row 1:")
print("determinant:", det(B, talk=True))

print("expansion down column 3:")
total = Fraction(0)
for i in range(3):
    sign = (-1) ** (i + 2)
    smaller = minor(B, i, 2)
    value = det(smaller)
    print(f"  entry {B[i][2]:>2} (row {i + 1}, column 3): sign {sign:+d}, minor of {smaller} is {value}, contributes {sign * B[i][2] * value}")
    total = total + sign * B[i][2] * value
print("determinant:", total)
```
<!-- out:065-13 -->
```text
expansion along row 1:
  entry  2 (row 1, column 1): sign +1, delete row 1 and column 1 -> [[4, 0], [5, 1]], minor 4, contributes 8
  entry -1 (row 1, column 2): sign -1, delete row 1 and column 2 -> [[1, 0], [-2, 1]], minor 1, contributes 1
  entry  3 (row 1, column 3): sign +1, delete row 1 and column 3 -> [[1, 4], [-2, 5]], minor 13, contributes 39
determinant: 48
expansion down column 3:
  entry  3 (row 1, column 3): sign +1, minor of [[1, 4], [-2, 5]] is 13, contributes 39
  entry  0 (row 2, column 3): sign -1, minor of [[2, -1], [-2, 5]] is 8, contributes 0
  entry  1 (row 3, column 3): sign +1, minor of [[2, -1], [1, 4]] is 9, contributes 9
determinant: 48
```

Line by line:

- `def minor(m, row, column):` returns the matrix with one row and one column removed. Despite its short name, this helper returns `A_hat`, not the scalar minor: calling `det` on its result computes the minor. The later snippets and original worked program use the same helper name with this same meaning. `enumerate(m)` yields pairs (index, row); the condition `if i != row` drops the unwanted row, and `if j != column` drops the unwanted entry of each kept row.
- `def det(m, depth=0, talk=False):` computes a determinant by expansion along the first row. `talk=False` is a **default argument**: the function prints its steps only when called with `talk=True`.
- `if len(m) == 0: return Fraction(1)` is the base case: the empty matrix has determinant one. This is what makes the 1-by-1 case work: `det([[a]])` is `a` times the determinant of the empty matrix.
- `sign = (-1) ** j` uses the zero-based column index j. The one-based row is 1 and the one-based column is j + 1, so the exponent `1 + (j + 1) = j + 2` has the same parity as j.
- `value = det(smaller)` is the recursive call.
- `total = total + sign * m[0][j] * value` adds entry times cofactor.
- The second half of the program expands down column 3 (index 2). There `sign = (-1) ** (i + 2)`: zero-based row i and zero-based column 2 are one-based row i + 1 and column 3, and `(i + 1) + 3 = i + 4` has the same parity as `i + 2`.

The printed minors and contributions match the hand steps line for line.

**Common mistake.** Two wrong moves, both run below: leaving out the signs, and pairing the entries of one row with the cofactors of a different row.

<!-- run:065-14 -->
```python
def det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]

def minor(m, row, column):
    return [[x for j, x in enumerate(values) if j != column] for i, values in enumerate(m) if i != row]

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
correct = sum((-1) ** j * B[0][j] * det2(minor(B, 0, j)) for j in range(3))
no_signs = sum(B[0][j] * det2(minor(B, 0, j)) for j in range(3))
row2_cofactors = [(-1) ** (1 + j) * det2(minor(B, 1, j)) for j in range(3)]
wrong_terms = [B[0][j] * row2_cofactors[j] for j in range(3)]
wrong_row = sum(wrong_terms)
print("correct row-1 expansion:", correct)
print("signs left out:", no_signs)
print("row-2 cofactors:", row2_cofactors)
print("row-1 entries times row-2 cofactors:", wrong_terms)
print("entries from row 1 with the cofactors of row 2:", wrong_row)
```
<!-- out:065-14 -->
```text
correct row-1 expansion: 48
signs left out: 46
row-2 cofactors: [16, 8, -8]
row-1 entries times row-2 cofactors: [32, -8, -24]
entries from row 1 with the cofactors of row 2: 0
```

Without the signs the row-1 "expansion" of B gives 46, not 48. The row-2 sign exponent is `1 + j`, since its zero-based row index is 1. Its cofactors are `[16, 8, -8]`; the products with row 1 are `[32, -8, -24]`. Their sum is 0. Reversing all three signs would still sum to 0, so inspect the individual products as well as the sum. That zero is not an accident: the entries of row 1 times the cofactors of row 2 is the expansion of a matrix whose row 2 has been replaced by a copy of row 1, and a matrix with two equal rows has determinant zero. The section on the adjugate uses exactly this fact. Notice either mistake by expanding along a second row or column: all expansions of one matrix must agree. The repair for the first is the factor `(-1) ** (i + j)`; for the second, delete the row that the entries come from.

**Why a researcher cares.** Cofactor expansion is the route to use when a matrix has structure: many zeros, or a block pattern. The Jacobian of a "coupling layer" in a normalizing flow is triangular by design, so its determinant is the product of its diagonal and no expansion is needed at all; the next part and Problem 6 at the end work this out. The recursion itself, however, costs about n! steps, the same as the permutation sum, so it is a tool for hand work and for proofs. A researcher who implements a general determinant by recursive expansion has written a program that cannot finish for n = 25.

## Multiplication follows from the stronger uniqueness theorem

Fix any n-by-n A, with no invertibility assumption. For column vectors b_1,...,b_n, define

```text
F_A(b_1,...,b_n) = det(A b_1,...,A b_n).
```

The map b↦Ab is linear, so F_A is multilinear in its input columns. If two b columns agree, their A images agree, so F_A is alternating. Its value on the standard ordered basis is `det(Ae_1,...,Ae_n)=det(A)`, because Ae_j is A's jth column. The unnormalized uniqueness theorem therefore gives

```text
F_A(B) = det(A) det(B).
```

The columns of AB are Ab_1,...,Ab_n by matrix multiplication, so this is exactly

```text
det(AB) = det(A) det(B).
```

This works even if A has determinant zero; then F_A is the zero form. Dividing F_A by det(A) to normalize it would prove only the nonzero case and would leave a gap. The stronger uniqueness statement makes that division unnecessary.

The matrices AB and BA need not agree. Their determinants nevertheless agree because scalar multiplication commutes: `det(A)det(B)=det(B)det(A)`. This equality of one summary does not prove equality of the underlying matrices. If P is invertible, applying multiplicativity to `P^(-1) A P` will show that changes of basis preserve determinant once the inverse formula below is established.

### Step by step: the product rule, and where log-determinants appear in machine learning

This part slows down the proof of `det(AB) = det(A) det(B)`, checks it by hand and in Python (including a singular case), and then follows the rule into its main use in machine learning: the change of variables for probability densities.

#### Idea 1: the determinant of a product is the product of the determinants

**Say it aloud.** Read `det(AB) = det(A) det(B)` as "the determinant of A B equals the determinant of A times the determinant of B". By meaning: "if B multiplies signed volumes by det(B) and then A multiplies them by det(A), the two together multiply them by the product." Do not read it as a statement about sums: `det(A + B)` has no such rule.

**How to think about it.** The proof is three checks and one use of the uniqueness theorem. Fix A. Define a new function of n columns: `F_A(b_1, ..., b_n) = det(A b_1, ..., A b_n)`: multiply each column by A, then take the determinant.

1. *Is F_A linear in each column?* Yes. `b ↦ A b` is linear (lesson 023: `A(alpha u + beta v) = alpha A u + beta A v`), and det is linear in the slot where `A b` sits. A linear function of a linear function is linear.
2. *Is F_A alternating?* Yes. If `b_r = b_s` then `A b_r = A b_s`, so det sees two equal columns and returns zero.
3. *What is F_A on the identity?* `A e_j` is column j of A (lesson 023: multiplying by a basis vector selects a column). So `F_A(e_1, ..., e_n) = det(A)`.
4. *Apply uniqueness in its unnormalized form:* any alternating multilinear F equals `c det`, with `c = F(I)`. Here `c = det(A)`. So `F_A(B) = det(A) det(B)`.
5. *Recognise the left side:* the columns of the product AB are `A b_1, ..., A b_n` (lesson 023). So `F_A(B) = det(AB)`.

Where is each hypothesis used? Linearity of matrix multiplication in check 1. The alternating property of det in check 2. The stronger uniqueness theorem, which allows `c = 0`, in step 4; that is why the proof covers singular A. The program that tested uniqueness earlier (snippet 065-09) used this very F, with a matrix M in the role of A: it found `F(B) = 13 × 48 = 624`.

**By hand, every step.** Let `A = [[2, 1], [3, 2]]` and `N = [[1, 4], [−1, 3]]`. (The second matrix is called N here because B names the 3-by-3 matrix of this lesson.)

1. `det(A) = 2 × 2 − 1 × 3 = 4 − 3 = 1`.
2. `det(N) = 1 × 3 − 4 × (−1) = 3 + 4 = 7`.
3. Product AN, entry by entry (row of A times column of N, lesson 023). Row 1, column 1: `2 × 1 + 1 × (−1) = 1`. Row 1, column 2: `2 × 4 + 1 × 3 = 11`. Row 2, column 1: `3 × 1 + 2 × (−1) = 1`. Row 2, column 2: `3 × 4 + 2 × 3 = 18`. So `AN = [[1, 11], [1, 18]]`.
4. `det(AN) = 1 × 18 − 11 × 1 = 7`.
5. `det(A) det(N) = 1 × 7 = 7`. Steps 4 and 5 agree.

Check by a different route: the other order. `NA`: row 1, column 1: `1 × 2 + 4 × 3 = 14`; row 1, column 2: `1 × 1 + 4 × 2 = 9`; row 2, column 1: `−1 × 2 + 3 × 3 = 7`; row 2, column 2: `−1 × 1 + 3 × 2 = 5`. So `NA = [[14, 9], [7, 5]]`, a different matrix from AN, and `det(NA) = 14 × 5 − 9 × 7 = 70 − 63 = 7`. The matrices differ and their determinants agree, as the original text states.

The singular case: `S = [[1, 2], [2, 4]]` has `det(S) = 4 − 4 = 0`. `SN`: row 1 is `(1 − 2, 4 + 6) = (−1, 10)`; row 2 is `(2 − 4, 8 + 12) = (−2, 20)`. `det(SN) = (−1)(20) − (10)(−2) = −20 + 20 = 0`, and `det(S) det(N) = 0 × 7 = 0`.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:065-15 -->
```python
from fractions import Fraction
from itertools import permutations

def det(m):
    n = len(m)
    total = Fraction(0)
    for p in permutations(range(n)):
        term = Fraction((-1) ** sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n)))
        for j in range(n):
            term = term * m[p[j]][j]
        total = total + term
    return total

def multiply(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

A = [[2, 1], [3, 2]]
B = [[1, 4], [-1, 3]]
AB, BA = multiply(A, B), multiply(B, A)
print("AB =", AB, "  BA =", BA, "  equal?", AB == BA)
print("det(A) =", det(A), " det(B) =", det(B), " det(AB) =", det(AB), " det(BA) =", det(BA))

S = [[1, 2], [2, 4]]
print("singular S: det(S) =", det(S), " det(SB) =", det(multiply(S, B)), " det(S)*det(B) =", det(S) * det(B))

B3 = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
M = [[1, 2, 0], [0, 1, 3], [2, 0, 1]]
print("3 by 3: det(M) =", det(M), " det(B3) =", det(B3), " det(M B3) =", det(multiply(M, B3)))
print("det(A + B) =", det([[A[i][j] + B[i][j] for j in range(2)] for i in range(2)]), " det(A) + det(B) =", det(A) + det(B))
```
<!-- out:065-15 -->
```text
AB = [[1, 11], [1, 18]]   BA = [[14, 9], [7, 5]]   equal? False
det(A) = 1  det(B) = 7  det(AB) = 7  det(BA) = 7
singular S: det(S) = 0  det(SB) = 0  det(S)*det(B) = 0
3 by 3: det(M) = 13  det(B3) = 48  det(M B3) = 624
det(A + B) = 5  det(A) + det(B) = 8
```

Line by line:

- `def det(m):` is the signed permutation sum from the earlier parts.
- `def multiply(a, b):` builds the matrix product. Entry (i, j) is `sum(a[i][k] * b[k][j] for k in range(n))`: row i of a times column j of b.
- `AB, BA = multiply(A, B), multiply(B, A)` computes both orders. In this program the name `B` is the 2-by-2 matrix called N in the hand steps.
- `AB == BA` compares two lists of lists entry by entry. It prints `False`.
- The line for `S` is the singular case: all three numbers are 0.
- The 3-by-3 line multiplies `M` (determinant 13) by the lesson's B (determinant 48) and finds 624.
- The last line is the control: `det(A + B)` is 5 while `det(A) + det(B)` is 8. Sums have no rule.

**Common mistake.** Proving the product rule by "dividing by det(A) to normalize". The original text names this gap, and exercise 11 asks you to repair it. A second mistake is to carry the rule over to sums, which the last output line refutes. A third is to conclude from `det(AB) = det(BA)` that `AB = BA`; the first output line shows two different matrices with equal determinants.

#### Idea 2: log-determinants of Jacobians (change of variables for densities)

**Why a researcher cares.** This is where determinants appear most often in machine learning papers, so it is worth one careful paragraph. A **probability density** p (lesson 057) gives probability per unit of volume: the probability of a small region is about the density there times the region's volume. Suppose z is random with density `p_Z`, and x = f(z), where f is a continuously differentiable bijection from R^d to R^d with a continuously differentiable inverse. This means that both f and its inverse have derivatives that vary continuously. The **Jacobian** `J_f(z)` (lesson 045) is the d-by-d matrix of partial derivatives of f; near z, f acts like the linear map `J_f(z)`. Differentiating `f^(-1)(f(z)) = z` by the chain rule gives `J_(f^(-1))(f(z)) J_f(z) = I`. Taking determinants gives a product equal to 1, so `det J_f(z) ≠ 0`. The inverse’s differentiability is the extra assumption that permits this step. A linear map multiplies volumes by the absolute value of its determinant. So a small region around z with volume V is carried to a region around x with volume `|det J_f(z)| × V`, holding the same probability. Probability per unit volume is therefore divided by that factor: `p_X(x) = p_Z(z) / |det J_f(z)|` with `z = f^(-1)(x)`. At points where `p_Z(z) > 0`, taking logarithms turns the division into a subtraction: `log p_X(x) = log p_Z(z) − log|det J_f(z)|`. This is the rule stated as equation (5) of Rezende and Mohamed, "Variational Inference with Normalizing Flows" (2015), which writes it as `q(z') = q(z) |det ∂f/∂z|^(-1)`. A **normalizing flow** chains K such maps, `z_K = f_K(... f_1(z_0))`. By the chain rule (lesson 046) the Jacobian of a composition is the product of the Jacobians, by the product rule of this section the determinant of that product is the product of the determinants, and the logarithm of a product is the sum of the logarithms. The result is equation (7) of the same paper: `ln q_K(z_K) = ln q_0(z_0) − Σ_{k=1}^K ln |det ∂f_k/∂z_{k−1}|`. Three facts from this lesson are doing the work: the absolute determinant as a volume factor, `det(AB) = det(A) det(B)`, and "det ≠ 0 exactly when invertible" for square matrices (the next section). A nonlinear map having a global inverse does not by itself make its Jacobian invertible. The same paper states the practical problem: for general layers, computing the Jacobian determinant costs on the order of `L D^3` for L layers of width D, which is the cost of elimination from the earlier part. Flow architectures are designed so that the Jacobian is triangular and its determinant is a product of diagonal entries. The main tutorial treats flows in [section 16 of the generative-models foundations](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#flows), with the same formula and the worked case x = 2z + 1; its checked fixture is in [code/nn/nn3.py](../../../code/nn/nn3.py), line 132, where the entry `'logdet': math.log(2)` is the log-determinant of that one-dimensional map. What goes wrong when the term is forgotten: the "density" no longer integrates to one, likelihoods of different models are not comparable, and a model can lower the omitted-term negative log-likelihood by expanding the forward map f, so its inverse contracts the observed data toward a peak of the base density.

**Boundary case: an inverse map need not have a derivative.** The real map `f(z) = z³` is a differentiable bijection, but `f′(z) = 3z²` and `f′(0) = 0`. Its inverse is the real cube root, which has no finite derivative at zero. Thus the displayed density quotient cannot be evaluated at x = 0 by dividing by f′(0). Requiring a differentiable inverse excludes this case and justifies the chain-rule identity above. This distinction is also stated in section 5.1 of the [normalizing-flows review](https://www.jmlr.org/papers/volume22/19-1028/19-1028.pdf).

**Check the direction of the loss failure.** Let the base be a standard normal, the forward map be `f_s(z) = sz` with s > 0, and the observed datum be x = 1. The inverse gives z = 1/s. Omitting the determinant term leaves the loss `L(s) = log(2π)/2 + 1/(2s²)`. At s = 1 its variable part is 1/2; at s = 2 it is 1/8, smaller by 3/8. The forward map expanded while the inverse shrank the latent coordinate. The correct negative log-likelihood also includes `+log s`, which accounts for this expansion.

**How to think about it.** Before trusting a formula like this, test it where everything can be computed. Take d = 2, a linear map `x = A z` with `A = [[2, 1], [0, 1.5]]`, and let z have the standard normal density in two dimensions, `p_Z(z) = (1 / (2π)) exp(−(z_1² + z_2²)/2)` (two independent standard normal coordinates; the factor `1/(2π)` makes the total probability one). For a linear map the Jacobian is A itself at every point, and `det(A) = 2 × 1.5 − 1 × 0 = 3`. Two tests, both chosen before running: (1) a density must integrate to one, so add up `p_X` over a fine grid, once with the log-determinant term and once without; (2) draw many samples, count the fraction that lands in a small box, and compare with density times box area.

**Picture.** Left panel: 1500 samples of z (grey dots) and the unit square with corners (0,0), (1,0), (1,1), (0,1), striped; the samples inside the square are drawn as triangles. Right panel: the same samples after the map x = A z. The square has become a parallelogram of area `|det A| = 3`, and the same triangles are inside it: no sample entered or left. The axes are the two coordinates in both panels, on the same scale. Conclude: the same probability now covers three times the area, so the density is three times lower.

![Two scatter plots on equal axes: samples of a two-dimensional standard normal with the unit square marked, and the same samples after a linear map, with the square carried to a parallelogram of three times the area](../../figures/065_change_of_variables.png)

**From column vectors to stored rows.** The formula `x = A z` uses a column vector z. The sample array below has shape `(200000, 2)`: each row stores one sample's two coordinates. Transpose the column-vector equation: `(A z).T = z.T A.T`. Thus a stored row multiplies A.T on the right. Applying this to all rows gives `x = z @ A.T`, with `x[i, j] = sum(z[i, k] * A[j, k] for k in range(2))`. For the sample (1, 2), the column calculation is `(2×1 + 1×2, 0×1 + 1.5×2) = (4, 3)`; the stored-row calculation gives the same pair.

**In Python, line by line.** NumPy.

<!-- run:065-16 -->
```python
import numpy as np

A = np.array([[2.0, 1.0], [0.0, 1.5]])
A_inv = np.linalg.inv(A)
sign, logabsdet = np.linalg.slogdet(A)
print("det(A) =", round(float(np.linalg.det(A)), 6), "  log|det A| =", round(float(logabsdet), 6), "  log(3) =", round(float(np.log(3.0)), 6))

def log_base(z1, z2):
    """Log density of two independent standard normal coordinates."""
    return -0.5 * (z1 ** 2 + z2 ** 2) - np.log(2 * np.pi)

step = 0.02
grid = np.arange(-16.0, 16.0, step) + step / 2
x1, x2 = np.meshgrid(grid, grid, indexing="ij")
z1 = A_inv[0, 0] * x1 + A_inv[0, 1] * x2
z2 = A_inv[1, 0] * x1 + A_inv[1, 1] * x2

with_term = np.exp(log_base(z1, z2) - logabsdet)
without_term = np.exp(log_base(z1, z2))
cell = step * step
print("total probability with the log-determinant term:   ", round(float(with_term.sum() * cell), 6))
print("total probability without the log-determinant term:", round(float(without_term.sum() * cell), 6))

rng = np.random.default_rng(0)
z = rng.standard_normal((200000, 2))
x = z @ A.T
inside = (np.abs(x[:, 0] - 1.0) < 0.25) & (np.abs(x[:, 1] - 0.5) < 0.25)
z_at = A_inv @ np.array([1.0, 0.5])
density = float(np.exp(log_base(z_at[0], z_at[1]) - logabsdet))
print("fraction of 200000 samples in the box around (1, 0.5):", round(float(inside.mean()), 4))
print("formula density * box area:", round(density * 0.25, 4), "  without the term:", round(density * 3.0 * 0.25, 4))
```
<!-- out:065-16 -->
```text
det(A) = 3.0   log|det A| = 1.098612   log(3) = 1.098612
total probability with the log-determinant term:    1.0
total probability without the log-determinant term: 3.0
fraction of 200000 samples in the box around (1, 0.5): 0.012
formula density * box area: 0.0119   without the term: 0.0356
```

Line by line:

- `A_inv = np.linalg.inv(A)` is the inverse matrix, needed because the formula evaluates the base density at `z = A^(-1) x`.
- `sign, logabsdet = np.linalg.slogdet(A)` gives `log|det A|`, which prints as 1.098612, the same as `log(3)`.
- `def log_base(z1, z2):` is the logarithm of the standard normal density in two dimensions: `−(z_1² + z_2²)/2 − log(2π)`.
- `grid = np.arange(-16.0, 16.0, step) + step / 2` is the list of midpoints of small intervals of width 0.02 from −16 to 16. `np.meshgrid(grid, grid, indexing="ij")` builds two 1600-by-1600 arrays holding the first and second coordinate of every grid point.
- `z1 = A_inv[0, 0] * x1 + A_inv[0, 1] * x2` and the next line compute `z = A^(-1) x` for every grid point at once (NumPy applies the arithmetic to whole arrays).
- `with_term = np.exp(log_base(z1, z2) - logabsdet)` is `p_X` by the change-of-variables rule. `without_term` leaves the term out.
- `with_term.sum() * cell` adds density times cell area over the grid: a numerical integral.
- `rng = np.random.default_rng(0)` is a random generator with a fixed seed, so the run repeats exactly. `rng.standard_normal((200000, 2))` draws the samples; `z @ A.T` applies A to every row.
- `inside` marks the samples whose x lies in the box of side 0.5 centred at (1, 0.5); `inside.mean()` is the fraction of `True` values.
- The last line evaluates the formula at the box centre and multiplies by the box area 0.25.

Read the output. With the term, the total probability is 1.0. Without it, the total is 3.0, which is `|det A|`: the function without the term is not a density. The observed fraction of samples in the box is 0.012; the formula predicts 0.0119; the formula without the term predicts 0.0356, three times too large. Both tests agree with the rule and reject the version without the determinant.

**Vocabulary for the next section.** The choice of scalar numbers K is called the **scalar field**. Here K is R or C: addition, subtraction, multiplication and division by a nonzero scalar stay in that system and follow the usual arithmetic laws. The **characteristic polynomial** is a polynomial formed by taking a determinant with a variable on the diagonal. Here we use `det(tI − A)`. [Lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md) uses `det(A − tI)`; multiplying all n columns by −1 changes it by the factor `(-1)^n`, so both conventions have the same roots. A polynomial is **monic** when its leading coefficient, the coefficient of its highest nonzero power, is 1. For example, `t² + 3t − 2` is monic; `2t² + 3t − 2` is not. Exercise 17 asks you to prove this property for `det(tI − A)`.

## Cofactors construct an inverse when one exists

Form the cofactor matrix C=(C_ij) and define the **adjugate** `adj(A)=C.T`. The transpose is essential. The (i,j) entry of `A adj(A)` is `Σ_k a_ik C_jk`. If i=j, row-i expansion makes this det(A). If i≠j, replace row j of A with row i. The resulting matrix has two equal rows, so determinant zero. Expanding it along its replaced row j gives exactly `Σ_k a_ik C_jk`: deleting row j removes the changed row, so all these cofactors are the original C_jk. Hence

```text
A adj(A) = det(A) I_n.
```

An equally direct column argument gives the reverse-order identity. The (i,j) entry of `adj(A) A` is `Σ_k C_ki a_kj`. For i=j it is column-i expansion. For i≠j it expands the matrix whose column i was replaced by column j, with zero determinant from repeated columns. Thus

```text
adj(A) A = det(A) I_n.
```

These identities hold even for singular A. If det(A)≠0, divide both identities by that scalar to obtain a two-sided inverse:

```text
A^(-1) = adj(A) / det(A).
```

Conversely, if a two-sided inverse B exists, multiplicativity gives `1=det(I_n)=det(AB)=det(A)det(B)`, so det(A) cannot be zero. We have proved the equivalence between invertibility and nonzero determinant without assuming it in the construction or product theorem. The same equation also proves `det(A^(-1))=1/det(A)`.

To connect with 025, dependent columns force zero determinant directly. In a nontrivial dependence `Σ_j x_j a_j=0`, select x_k≠0 and solve for a_k as a combination of the other columns. Multilinearity expresses det(A) as a sum of determinants with a repeated column, all zero. Conversely, independent n columns form a basis of K^n by the finite-dimensional basis result; equivalently, elimination has n pivots and constructs an inverse as in 024. Their determinant is therefore nonzero by the theorem just proved. Thus det(A)=0, dependent columns, rank below n, a nontrivial nullspace, and failure of invertibility describe the same exact square-matrix obstruction.

The field choice still matters when discussing roots of a characteristic polynomial. This construction proves that `det(tI−A)` is a polynomial; it does not prove that every nonconstant complex polynomial has a root. The root-existence and general factorization obligation recorded in 026 remains separate.

### Step by step: the adjugate, the inverse, and why determinant zero means dependent columns

This part builds the adjugate of a 2-by-2 matrix and of B by hand, checks the identity `A adj(A) = det(A) I` entry by entry, and then shows from four directions why "determinant zero" and "dependent columns" are the same condition.

#### Idea 1: the adjugate is the transposed cofactor matrix

**Say it aloud.** Read `adj(A) = C.T` as "the adjugate of A is the transpose of the cofactor matrix". Read `A adj(A) = det(A) I_n` as "A times its adjugate equals the determinant of A times the identity". By meaning: "multiplying A by its adjugate gives a diagonal matrix with det(A) in every diagonal place." Read `A^(-1) = adj(A) / det(A)` as "A inverse equals the adjugate divided by the determinant", and always add "when the determinant is not zero". Do not say "the cofactor matrix is the inverse": two steps are missing, the transpose and the division.

**How to think about it.** The (i, j) entry of the product `A adj(A)` is row i of A times column j of adj(A). Column j of adj(A) is row j of the cofactor matrix (that is what the transpose does). So the entry is "the entries of row i of A, each times the cofactor of the same column in row j".

- When i = j this is the cofactor expansion of det(A) along row i. Value: det(A).
- When i ≠ j this is the expansion, along row j, of the matrix made from A by overwriting row j with a copy of row i. That matrix has two equal rows. Value: 0. (The Common mistake of the cofactor part met this zero: "entries of row 1 with the cofactors of row 2".)

Why are the cofactors of the overwritten matrix the same as those of A? A cofactor of row j deletes row j, and row j is the only row that was changed.

**By hand, every step.** First a 2-by-2 matrix that is not symmetric: `A = [[2, 1], [3, 2]]`.

1. `det(A) = 2 × 2 − 1 × 3 = 1`.
2. `C_11`: delete row 1 and column 1, leaving the 1-by-1 matrix `[2]`; sign `+`. `C_11 = 2`.
3. `C_12`: delete row 1 and column 2, leaving `[3]`; sign `(−1)^(1+2) = −1`. `C_12 = −3`.
4. `C_21`: delete row 2 and column 1, leaving `[1]`; sign `−1`. `C_21 = −1`.
5. `C_22`: delete row 2 and column 2, leaving `[2]`; sign `+`. `C_22 = 2`.
6. Cofactor matrix `C = [[2, −3], [−1, 2]]`.
7. Transpose it (rows become columns): `adj(A) = [[2, −1], [−3, 2]]`.
8. `A adj(A)`: row 1, column 1: `2 × 2 + 1 × (−3) = 1`. Row 1, column 2: `2 × (−1) + 1 × 2 = 0`. Row 2, column 1: `3 × 2 + 2 × (−3) = 0`. Row 2, column 2: `3 × (−1) + 2 × 2 = 1`. The product is `[[1, 0], [0, 1]] = det(A) I`.
9. Since `det(A) = 1`, the inverse is adj(A) itself: `A^(-1) = [[2, −1], [−3, 2]]`.

Check by a different route: use the inverse to solve `A x = (5, 8)`. `x = A^(-1) (5, 8) = (2 × 5 − 1 × 8, −3 × 5 + 2 × 8) = (2, 1)`. Put it back: `A (2, 1) = (2 × 2 + 1 × 1, 3 × 2 + 2 × 1) = (5, 8)`. Correct. For a 2-by-2 matrix `[[a, b], [c, d]]` the same steps give the rule "exchange a and d, negate b and c": `adj = [[d, −b], [−c, a]]`.

Without the transpose step 8 fails: `A C = [[2 × 2 + 1 × (−1), 2 × (−3) + 1 × 2], [3 × 2 + 2 × (−1), 3 × (−3) + 2 × 2]] = [[3, −4], [4, −5]]`, which is not a multiple of the identity.

Now the 3-by-3 matrix B. Nine cofactors are needed, each a 2-by-2 determinant with a sign. Three were found in the cofactor part: `C_11 = 4`, `C_12 = −1`, `C_13 = 13`. The other six, one line each (the deleted row and column are named, then the minor, then the sign):

1. `C_21`: delete row 2, column 1: `[[−1, 3], [5, 1]]`, minor `−1 − 15 = −16`, sign −, `C_21 = 16`.
2. `C_22`: delete row 2, column 2: `[[2, 3], [−2, 1]]`, minor `2 + 6 = 8`, sign +, `C_22 = 8`.
3. `C_23`: delete row 2, column 3: `[[2, −1], [−2, 5]]`, minor `10 − 2 = 8`, sign −, `C_23 = −8`.
4. `C_31`: delete row 3, column 1: `[[−1, 3], [4, 0]]`, minor `0 − 12 = −12`, sign +, `C_31 = −12`.
5. `C_32`: delete row 3, column 2: `[[2, 3], [1, 0]]`, minor `0 − 3 = −3`, sign −, `C_32 = 3`.
6. `C_33`: delete row 3, column 3: `[[2, −1], [1, 4]]`, minor `8 + 1 = 9`, sign +, `C_33 = 9`.

```text
C = [  4  -1  13]        adj(B) = C.T = [  4  16 -12]
    [ 16   8  -8]                       [ -1   8   3]
    [-12   3   9]                       [ 13  -8   9]
```

Check two entries of `B adj(B)`. Row 1 of B times column 1 of adj(B): `2 × 4 + (−1)(−1) + 3 × 13 = 8 + 1 + 39 = 48`. That is det(B), on the diagonal. Row 1 of B times column 2 of adj(B): `2 × 16 + (−1)(8) + 3 × (−8) = 32 − 8 − 24 = 0`. Off the diagonal. The program below checks all nine entries in both orders. Then `B^(-1) = adj(B)/48`; for example its top-left entry is `4/48 = 1/12`.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:065-17 -->
```python
from fractions import Fraction

def det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]

def minor(m, row, column):
    return [[x for j, x in enumerate(values) if j != column] for i, values in enumerate(m) if i != row]

def multiply(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
cofactors = [[(-1) ** (i + j) * det2(minor(B, i, j)) for j in range(3)] for i in range(3)]
for i in range(3):
    for j in range(3):
        print(f"C_{i + 1}{j + 1} = ({(-1) ** (i + j):+d}) * det{minor(B, i, j)} = {cofactors[i][j]}")
adjugate = [list(column) for column in zip(*cofactors)]
print("cofactor matrix:", cofactors)
print("adjugate (its transpose):", adjugate)
print("B times adjugate:", multiply(B, adjugate))
print("adjugate times B:", multiply(adjugate, B))
print("B times the cofactor matrix without the transpose:", multiply(B, cofactors))
determinant = sum(B[0][j] * cofactors[0][j] for j in range(3))
inverse = [[Fraction(x, determinant) for x in row] for row in adjugate]
print("inverse:", [[str(x) for x in row] for row in inverse])
print("B times inverse:", [[str(x) for x in row] for row in multiply(B, inverse)])
```
<!-- out:065-17 -->
```text
C_11 = (+1) * det[[4, 0], [5, 1]] = 4
C_12 = (-1) * det[[1, 0], [-2, 1]] = -1
C_13 = (+1) * det[[1, 4], [-2, 5]] = 13
C_21 = (-1) * det[[-1, 3], [5, 1]] = 16
C_22 = (+1) * det[[2, 3], [-2, 1]] = 8
C_23 = (-1) * det[[2, -1], [-2, 5]] = -8
C_31 = (+1) * det[[-1, 3], [4, 0]] = -12
C_32 = (-1) * det[[2, 3], [1, 0]] = 3
C_33 = (+1) * det[[2, -1], [1, 4]] = 9
cofactor matrix: [[4, -1, 13], [16, 8, -8], [-12, 3, 9]]
adjugate (its transpose): [[4, 16, -12], [-1, 8, 3], [13, -8, 9]]
B times adjugate: [[48, 0, 0], [0, 48, 0], [0, 0, 48]]
adjugate times B: [[48, 0, 0], [0, 48, 0], [0, 0, 48]]
B times the cofactor matrix without the transpose: [[-44, -1, 61], [68, 31, -19], [60, 45, -57]]
inverse: [['1/12', '1/3', '-1/4'], ['-1/48', '1/6', '1/16'], ['13/48', '-1/6', '3/16']]
B times inverse: [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']]
```

Line by line:

- `cofactors = [[(-1) ** (i + j) * det2(minor(B, i, j)) for j in range(3)] for i in range(3)]` builds the 3-by-3 cofactor matrix. With zero-based i and j, `(-1) ** (i + j)` has the same parity as the one-based `(-1)^((i+1)+(j+1))`.
- The double loop prints each cofactor with the 2-by-2 matrix that is left after the deletion.
- `adjugate = [list(column) for column in zip(*cofactors)]` is the transpose.
- `multiply(B, adjugate)` and `multiply(adjugate, B)` are the two products; both print 48 on the diagonal and 0 elsewhere.
- `multiply(B, cofactors)` is the product without the transpose; it prints a matrix with no pattern.
- `inverse = [[Fraction(x, determinant) for x in row] for row in adjugate]` divides every entry by 48, exactly.

**Common mistake.** Forgetting the transpose. For a symmetric matrix the cofactor matrix is symmetric too (the original text's 3-by-3 example is such a case), so the mistake is invisible there and appears with the first matrix that is not symmetric. The output line "without the transpose" shows the result for B. Notice it by multiplying back: `A` times the claimed inverse must be the identity. The repair: transpose, then divide by the determinant, and state that the determinant is nonzero.

#### Idea 2: determinant zero means the columns are dependent, shown four ways

**Say it aloud.** "The determinant is zero exactly when the columns are linearly dependent." **Linearly dependent** (lesson 025) means: some combination of the columns with coefficients that are not all zero equals the zero vector. Equivalent ways to say the same condition for a square matrix: "the matrix has no inverse", "the matrix is singular", "the rank is less than n", "some nonzero vector x has A x = 0".

**How to think about it.** There are two directions, and they use different tools.

- *Dependent columns ⇒ determinant zero.* Tools: multilinearity and the alternating property only.
- *Determinant zero ⇒ dependent columns.* Easier to prove in the form "independent columns ⇒ determinant not zero": n independent columns in K^n form a basis, elimination finds n pivots and builds an inverse (lesson 024), and an invertible matrix has nonzero determinant because `det(A) det(A^(-1)) = det(I) = 1`.

Here is the missing link from independent columns to pivots. Each permitted row operation has an inverse. If a combination of the transformed columns were zero, applying that inverse would give the same combination of the original columns equal to zero. Thus row operations preserve independence. Suppose the first missing pivot has zero-based column index j. As in the earlier elimination argument, the first j + 1 columns then live in just the first j coordinates. That coordinate space has dimension j, so it cannot contain j + 1 independent vectors (the dimension result from lesson 025). This contradicts independence. Therefore each of the n pivot positions gets a nonzero pivot. Divide each pivot row by its nonzero pivot and clear above it; this reduces A to I. If E is the product of these reversible row operations, `EA = I`. E is invertible, so `A = E^(-1)` and E is A's two-sided inverse.

What it is not saying: a zero determinant does not say that `A x = b` has no solution. It says that A cannot be inverted for all b at once; for a particular b there may be no solution or infinitely many (exercise 12 of the original text).

**By hand, every step.** Build a matrix G whose third column depends on the first two: keep the first two columns of B, a1 = (2, 1, −2) and a2 = (−1, 4, 5), and set `a3 = 2 a1 − a2`.

1. `2 a1 = (4, 2, −4)`. (Multiply each coordinate by 2.)
2. `a3 = 2 a1 − a2 = (4 − (−1), 2 − 4, −4 − 5) = (5, −2, −9)`. (Subtract coordinates.)
3. `G = [[2, −1, 5], [1, 4, −2], [−2, 5, −9]]`.

*Way 1, the definition.* `det(a1, a2, 2 a1 − a2) = 2 det(a1, a2, a1) − det(a1, a2, a2)`. (Linear in slot 3.) The first determinant has equal columns in slots 1 and 3; the second in slots 2 and 3. Both are zero. (Alternating.) So `det(G) = 2 × 0 − 0 = 0`. No arithmetic with the entries was needed.

*Way 2, the six terms.* `2×4×(−9) = −72`; `−2×5×(−2) = +20`; `−1×(−1)×(−9) = −9`; `+1×5×5 = +25`; `+(−2)×(−1)×(−2) = −4`; `−(−2)×4×5 = +40`. Sum: `−72 + 20 − 9 + 25 − 4 + 40 = 0`.

*Way 3, a vector that G sends to zero.* The dependence `2 a1 − a2 − a3 = 0` says that G times x = (2, −1, −1) is the zero vector: row 1 gives `2 × 2 + (−1)(−1) + 5 × (−1) = 4 + 1 − 5 = 0`; row 2 gives `1 × 2 + 4 × (−1) + (−2)(−1) = 2 − 4 + 2 = 0`; row 3 gives `−2 × 2 + 5 × (−1) + (−9)(−1) = −4 − 5 + 9 = 0`. If G had an inverse, multiplying `G x = 0` by it would give x = 0. But x is not zero. So G has no inverse.

*Way 4, the picture.* Look again at the right panel of the three-dimensional figure in the earlier part "the three defining properties": the three columns of G span a "box" whose eight corners all lie in the plane of a1 and a2. A flat box has volume zero.

Check by moving the third column off the plane: change its last coordinate from −9 to −8. The program below finds determinant 9. Change it by one thousandth, to −8.999, and the determinant is `9/1000`: small, and not zero. Exact dependence is a knife-edge condition, which is why a float computation cannot decide it by testing `det == 0`.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:065-18 -->
```python
from fractions import Fraction
from itertools import permutations

def det(m):
    n = len(m)
    total = Fraction(0)
    for p in permutations(range(n)):
        term = Fraction((-1) ** sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n)))
        for j in range(n):
            term = term * m[p[j]][j]
        total = total + term
    return total

def from_columns(*columns):
    return [list(row) for row in zip(*columns)]

a1, a2 = (2, 1, -2), (-1, 4, 5)
a3 = tuple(2 * x - y for x, y in zip(a1, a2))
G = from_columns(a1, a2, a3)
print("third column 2*a1 - a2 =", a3)
print("G =", G)
print("det(G) =", det(G))
print("pieces: 2*det(a1,a2,a1) =", 2 * det(from_columns(a1, a2, a1)), "  -1*det(a1,a2,a2) =", -det(from_columns(a1, a2, a2)))
x = (2, -1, -1)
print("G times (2,-1,-1) =", [sum(G[i][j] * x[j] for j in range(3)) for i in range(3)])

for last in [(5, -2, -9), (5, -2, -8), (5, -2, -9 + Fraction(1, 1000))]:
    print("third column", tuple(str(v) for v in last), "-> det", det(from_columns(a1, a2, last)))
```
<!-- out:065-18 -->
```text
third column 2*a1 - a2 = (5, -2, -9)
G = [[2, -1, 5], [1, 4, -2], [-2, 5, -9]]
det(G) = 0
pieces: 2*det(a1,a2,a1) = 0   -1*det(a1,a2,a2) = 0
G times (2,-1,-1) = [0, 0, 0]
third column ('5', '-2', '-9') -> det 0
third column ('5', '-2', '-8') -> det 9
third column ('5', '-2', '-8999/1000') -> det 9/1000
```

Line by line:

- `def from_columns(*columns):` accepts any number of columns (the star collects them into a tuple) and returns the matrix as a list of rows: `zip(*columns)` takes the first entries of all columns together, which is row 1, and so on.
- `a3 = tuple(2 * x - y for x, y in zip(a1, a2))` computes `2 a1 − a2` coordinate by coordinate.
- `det(from_columns(a1, a2, a1))` is the determinant with a repeated column; the "pieces" line prints the two zero pieces of Way 1.
- `[sum(G[i][j] * x[j] for j in range(3)) for i in range(3)]` is the product G x, one entry per row.
- The final loop replaces the third column by three variants and prints each determinant: 0 for the dependent column, 9 and 9/1000 for the two columns off the plane.

**Common mistake.** Reading the size of a determinant as a measure of how close a matrix is to singular. NumPy, with the **singular values** as the measure of stretch (the largest and smallest factors by which the matrix changes the length of a vector; lesson 028 introduced them):

`svd` means **singular value decomposition** (lesson 028). With `compute_uv=False`, NumPy computes only the singular values, omitting the two matrices of singular vectors. It returns these nonnegative stretches from largest to smallest. Thus `stretches[0]` is the largest stretch and `stretches[-1]` is the smallest; a negative index −1 selects the last entry. Their ratio is the condition number used here.

<!-- run:065-19 -->
```python
import numpy as np

small_but_safe = 0.1 * np.eye(10)
large_but_fragile = np.array([[1.0, 1.0], [1.0, 1.0001]]) * 100.0
for name, m in [("0.1 * I_10", small_but_safe), ("100 * [[1, 1], [1, 1.0001]]", large_but_fragile)]:
    stretches = np.linalg.svd(m, compute_uv=False)
    print(f"{name}: det = {float(np.linalg.det(m)):.6g}, largest stretch = {float(stretches[0]):.6g}, "
          f"smallest stretch = {float(stretches[-1]):.6g}, ratio = {float(stretches[0] / stretches[-1]):.6g}")
```
<!-- out:065-19 -->
```text
0.1 * I_10: det = 1e-10, largest stretch = 0.1, smallest stretch = 0.1, ratio = 1
100 * [[1, 1], [1, 1.0001]]: det = 1, largest stretch = 200.005, smallest stretch = 0.00499988, ratio = 40002
```

The first matrix has determinant `10^(−10)`, and it is as far from singular as a matrix can be in the sense that matters for solving equations: it scales every direction by the same factor 0.1 (ratio 1). The second has determinant 1, and it stretches one direction 40,002 times more than another: its two columns are almost parallel. Notice the mistake by rescaling: multiplying a matrix by 10 multiplies its determinant by `10^n` and changes nothing about how hard it is to invert. The repair is to use the ratio of largest to smallest stretch, called the **condition number** (lesson 029), for "close to singular", and to keep the determinant for the exact yes-or-no question. The original text's exercise 16 makes the same point with `diag(t, 1/t)`: this means the diagonal matrix `[[t, 0], [0, 1/t]]`, with zeros off the diagonal. For the exercise’s t ≥ 1, its determinant is `t × (1/t) − 0 × 0 = 1`.

**Why a researcher cares.** Invertibility is a design requirement in several places: a normalizing flow needs every layer's Jacobian to have nonzero determinant (previous part); an orthogonal or rotation matrix, as used for rotary position embeddings in [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md), has determinant +1 or −1 because `det(R.T R) = det(R)^2 = det(I) = 1`; and [section 17.8](../../../tutorial/17_linear_algebra_deeper.md) of the same chapter measures the condition number of a real GPT-2 weight matrix (44.4), not its determinant, to say how unevenly it stretches. A researcher who checks "is this layer invertible?" with `abs(det) > 1e-6` will reject well-behaved wide layers (whose determinants underflow) and accept nearly singular ones.

## Translation practice

“One coordinate is chosen from each column and each row exactly once” becomes the product `∏_j a_{p(j),j}` for a permutation p. In zero-based Python, a tuple p from `permutations(range(n))` yields `A[p[j]][j]` for column j. The inversion parity is unchanged by subtracting one from every displayed permutation value because all relative comparisons remain the same.

“Add three times row one to row two” is the update `R_2←R_2+3R_1`; it leaves the determinant unchanged because the added multilinear term has two copies of row one. “Multiply the matrix by three” changes all n rows and multiplies its determinant by 3^n. These are different operations even though each contains the scalar three.

Repair “the determinant is linear.” Say “it is linear in one selected column with the others held fixed,” or use the equivalent row statement. Repair “zero determinant means no solutions.” It means no unique inverse for every right-hand side; a particular Ax=b may have no solution or many. Repair “the cofactor matrix is the inverse.” Transpose that matrix and divide by the nonzero determinant, and state the nonzero condition.

## Worked examples

### 1. Recover the 2-by-2 expression from the characterization

For columns a=(a,c) and b=(b,d), expand them as `a*e_1+c*e_2` and `b*e_1+d*e_2`. Multilinearity gives four terms. The e_1,e_1 and e_2,e_2 terms vanish. The ordered pair e_1,e_2 has value one; its reversal has value minus one. Therefore the result is `ad−cb=ad−bc`. The formula follows from the properties already constructed, not a separate convention to reconcile later.

For `[[0,2],[3,4]]`, the determinant is −6. Elimination first exchanges the rows to obtain `[[3,4],[0,2]]`, whose diagonal product is six. One exchange means the original determinant is minus that product. A program that multiplies the diagonal but forgets the exchange returns the determinant of the wrong ordered rows.

### 2. Reconcile elimination, a row expansion, and a column expansion

Return to the matrix from 026:

```text
A = [1 2 0]
    [2 5 1]
    [0 1 3].
```

Replace row two by row two minus twice row one, obtaining rows `(1,2,0)`, `(0,1,1)`, `(0,1,3)`. Subtract the new row two from row three to obtain `(0,0,2)`. Only row additions were used, so det(A)=1·1·2=2.

Expansion along the first row gives `1(15−1)−2(6−0)+0(2−0)=14−12=2`. Expansion along the third column gives `0*C_13+1*C_23+3*C_33`. Here C_23=−det([[1,2],[0,1]])=−1 and C_33=det([[1,2],[2,5]])=1, so the result is −1+3=2. A selected zero entry kills its expansion term, not necessarily its cofactor.

The complete cofactor matrix equals

```text
C = [14 -6  2]
    [-6  3 -1]
    [ 2 -1  1].
```

It happens to be symmetric here. That accident must not conceal the transpose in adj(A)=C.T; a nonsymmetric example below distinguishes them. Dividing by two gives the inverse. Multiplying that inverse by b=(1,0,1) gives x=(8,−7/2,3/2). The original rows return 8−7=1, 16−35/2+3/2=0, and −7/2+9/2=1, checking every original equation.

### 3. Derive Cramer's rule as a column replacement

Assume det(A)≠0 and Ax=b. Let A_j(b) replace column j by b. Since `b=Σ_k x_k a_k`, multilinearity in that column gives

```text
det(A_j(b)) = Σ_k x_k det(A with column j replaced by a_k).
```

For k≠j, two columns agree and the term is zero. The k=j term is `x_j det(A)`, so

```text
x_j = det(A_j(b)) / det(A).
```

This is **Cramer's rule**, with its nonzero denominator established by the inverse criterion. For the preceding A and b, the three numerator determinants are 16,−7,3; dividing by two gives the same solution. This derives an exact formula, not a recommendation to compute many large determinants when elimination can solve a system directly.

For a nonsymmetric illustration, take A=`[[2,1],[3,2]]`. Its determinant is one, cofactor matrix is `[[2,−3],[−1,2]]`, and adjugate is `[[2,−1],[−3,2]]`. Only the transposed cofactor matrix multiplies with A to give I. Applying it to (5,8) gives (2,1).

### 4. A complex determinant uses transpose without conjugation

Take A=`[[i,1],[0,2]]`, where i²=−1. Triangular evaluation gives det(A)=2i. Its ordinary transpose has the same determinant. Its **conjugate transpose**, obtained by transposing and replacing every complex entry by its complex conjugate, has determinant −2i. Conjugating a finite signed sum conjugates its products and sum, so generally `det(conjugate(A))=conjugate(det(A))`. Together with transpose invariance this explains the difference.

Nothing in this calculation requires finding the roots of an arbitrary complex polynomial. It uses the already defined complex arithmetic and a finite algebraic formula. Likewise, a complex determinant's sign is not a real orientation category.

### 5. Compare three exact computational routes

The following standalone program will evaluate the signed permutation sum, recursive first-row cofactor expansion, and elimination with swap tracking. It uses rational fixtures, so there is no rounding tolerance. Exact agreement on those fixtures is useful implementation evidence; the preceding proofs establish the identities for all allowed sizes and scalars.

The helpers accept the finite list/tuple row containers used in this example. They reject nonsquare rows and entries other than ordinary Python integers or `Fraction` objects, including Boolean and float entries. They are not a general validator for arbitrary Python objects. A float such as 0.5 happens to represent a rational exactly, but this interface requires the caller to state exact input intentionally. `F(1,2)` constructs the rational one half; [Python's Fraction documentation](https://docs.python.org/3.14/library/fractions.html) specifies exact numerator/denominator arithmetic.

The permutation route chooses one row per column. The cofactor route recurses on first-row minors: zero-based column j gives sign `(-1)^j`, the same as one-based `(-1)^(1+(j+1))`. The elimination route copies the input, finds the first nonzero remaining entry in each pivot column, and eliminates below it without scaling the pivot row. Its helper returns the diagonal product and swap count separately, making an omitted-sign control visible. If no pivot exists in column j, the first j+1 columns are supported in only the first j rows of the current matrix, so they are dependent and the determinant is zero.

`next(iterator, None)` returns the next generated pivot row, or the supplied default None when none exists; the explicit `is None` test distinguishes failure from a valid index zero. `zip(*a)` pairs the first entries of all rows, then the second entries, and so on, constructing transpose columns. `sum(generator, F(0))` starts the sum with an exact rational zero. Matrix multiplication below is an auxiliary helper for the compatible square fixtures, not a separate general matrix API.

```python
from fractions import Fraction as F
from itertools import permutations

def rational_square(data):
    n = len(data)
    if any(len(row) != n for row in data):
        raise ValueError("square rows required")
    if any(type(x) not in (int, F) for row in data for x in row):
        raise ValueError("exact int or Fraction entries required")
    return [[F(x) for x in row] for row in data]

def determinant_permutations(data):
    a = rational_square(data)
    n, total = len(a), F(0)
    for p in permutations(range(n)):
        inversions = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        term = F((-1) ** inversions)
        for j in range(n):
            term *= a[p[j]][j]
        total += term
    return total

def minor(a, row, column):
    return [[x for j, x in enumerate(values) if j != column]
            for i, values in enumerate(a) if i != row]

def determinant_cofactors(data):
    a = rational_square(data)
    if not a:
        return F(1)
    return sum(((-1) ** j * a[0][j] * determinant_cofactors(minor(a, 0, j))
                for j in range(len(a))), F(0))

def elimination_product(data):
    a = rational_square(data)
    n, product, swaps = len(a), F(1), 0
    for j in range(n):
        pivot_row = next((i for i in range(j, n) if a[i][j] != 0), None)
        if pivot_row is None:
            return F(0), swaps
        if pivot_row != j:
            a[j], a[pivot_row] = a[pivot_row], a[j]
            swaps += 1
        pivot = a[j][j]
        product *= pivot
        for i in range(j + 1, n):
            factor = a[i][j] / pivot
            for k in range(j, n):
                a[i][k] -= factor * a[j][k]
    return product, swaps

def determinant_elimination(data):
    product, swaps = elimination_product(data)
    return (-1) ** swaps * product

def multiply(a, b):
    n = len(a)
    return [[sum((a[i][k] * b[k][j] for k in range(n)), F(0))
             for j in range(n)] for i in range(n)]

fixtures = [
    ("empty", [], F(1)),
    ("singleton", [[F(7, 3)]], F(7, 3)),
    ("swap needed", [[0, 2], [3, 4]], F(-6)),
    ("course matrix", [[1, 2, 0], [2, 5, 1], [0, 1, 3]], F(2)),
    ("dependent", [[1, 2, 3], [2, 4, 6], [0, 1, 1]], F(0)),
    ("fractions", [[F(1, 2), F(1, 3)], [F(2, 5), F(3, 7)]], F(17, 210)),
    ("four by four", [[2, 1, 3, 4], [0, -1, 2, 3], [0, 0, 0, 5], [0, 0, 2, 1]], F(20)),
]
for name, a, expected in fixtures:
    snapshot = [row[:] for row in a]
    observed = [function(a) for function in
                (determinant_permutations, determinant_cofactors, determinant_elimination)]
    assert observed == [expected] * 3
    assert a == snapshot
    transpose = [list(column) for column in zip(*a)]
    assert determinant_permutations(transpose) == expected
    print(name, str(expected), "three routes agree")

a = rational_square([[1, 2, 0], [2, 5, 1], [0, 1, 3]])
b = rational_square([[1, 1, 0], [0, 2, 1], [0, 0, -1]])
direct = determinant_permutations(multiply(a, b))
factored = determinant_cofactors(a) * determinant_elimination(b)
assert direct == factored == F(-4)
print("product determinant", str(direct), str(factored))
cofactors = [[(-1) ** (i + j) * determinant_cofactors(minor(a, i, j))
             for j in range(3)] for i in range(3)]
adjugate = [list(column) for column in zip(*cofactors)]
twice_identity = [[F(2 if i == j else 0) for j in range(3)] for i in range(3)]
assert multiply(a, adjugate) == multiply(adjugate, a) == twice_identity
print("adjugate", [[str(x) for x in row] for row in adjugate])
rhs = [F(1), F(0), F(1)]
numerators = []
for j in range(3):
    replaced = [row[:] for row in a]
    for i in range(3):
        replaced[i][j] = rhs[i]
    numerators.append(determinant_permutations(replaced))
solution = [x / determinant_elimination(a) for x in numerators]
assert [sum(a[i][j] * solution[j] for j in range(3)) for i in range(3)] == rhs
print("Cramer numerators", [str(x) for x in numerators])
print("solution", [str(x) for x in solution])

control = rational_square([[0, 2], [3, 4]])
correct = F(-6)
unsigned = F(0)
for p in permutations(range(2)):
    term = F(1)
    for j in range(2):
        term *= control[p[j]][j]
    unsigned += term
untracked_swap = elimination_product(control)[0]
unsigned_cofactors = sum((control[0][j] * determinant_cofactors(minor(control, 0, j))
                          for j in range(2)), F(0))
for name, wrong in (("unsigned sum", unsigned), ("untracked swap", untracked_swap),
                    ("unsigned cofactors", unsigned_cofactors)):
    assert wrong != correct
    print(name, str(wrong), "rejected")
try:
    determinant_permutations([[0.5]])
except ValueError:
    print("inexact input type rejected")
```

Expected output:

```text
empty 1 three routes agree
singleton 7/3 three routes agree
swap needed -6 three routes agree
course matrix 2 three routes agree
dependent 0 three routes agree
fractions 17/210 three routes agree
four by four 20 three routes agree
product determinant -4 -4
adjugate [['14', '-6', '2'], ['-6', '3', '-1'], ['2', '-1', '1']]
Cramer numerators ['16', '-7', '3']
solution ['8', '-7/2', '3/2']
unsigned sum 6 rejected
untracked swap 6 rejected
unsigned cofactors 6 rejected
inexact input type rejected
```

The three formulas share input validation but not their determinant algorithms. The expected constants are supplied separately; agreement among three routes alone could preserve a shared convention error. All inputs are also checked unchanged. The controls deliberately compute an unsigned permutation sum, omit an actual elimination swap correction, and omit cofactor signs. Each returns six instead of minus six for its specified fixture, so the checks demonstrate sensitivity to those named faults. They do not show that every possible wrong implementation will be rejected.

Permutation enumeration has n! terms, each with n selected entries plus the implementation's inversion counting. This recursive cofactor method can also require factorially many subproblems. Elimination uses on the order of n³ rational arithmetic operations. Those are arithmetic-operation comparisons, not timings or constant-bit-cost claims: exact fraction numerators and denominators can grow. The example does not establish floating-point stability or justify choosing a rank threshold.

### Step by step: the worked examples, one operation at a time

The five worked examples above are compact. This part redoes the arithmetic of examples 1 to 4 with every step shown, then puts the three routes for B side by side in one program with NumPy as a fourth opinion.

#### Example 1, slowly

**Say it aloud.** "Expand both columns in the standard basis; multilinearity gives four terms; two vanish because a basis vector repeats; the remaining two differ by one exchange." The result `ad − bc` is read "a d minus b c".

**How to think about it.** The full eight-step derivation is in the part "uniqueness, by expanding every column in the basis" (Idea 2), with the constant `k = F(e_1, e_2)` kept general. Setting k = 1 gives `ad − bc`. The second paragraph of the example is the swap rule at work.

**By hand, every step.** For `[[0, 2], [3, 4]]`:

1. Formula: `0 × 4 − 2 × 3 = 0 − 6 = −6`.
2. Elimination: the pivot position holds 0, so exchange the rows: `[[3, 4], [0, 2]]`. Record one exchange.
3. The exchanged matrix is upper triangular with diagonal product `3 × 2 = 6`.
4. Undo the exchange: `(−1)^1 × 6 = −6`. It matches step 1.

A routine that forgets step 4 returns 6. The original program's control named "untracked swap" is this error.

#### Example 2, slowly

The matrix is `A = [[1, 2, 0], [2, 5, 1], [0, 1, 3]]` from lesson 026.

**By hand, every step.** Elimination.

1. Pivot 1 in the corner. Clear the 2 below it: multiplier `2/1 = 2`, `row 2 ← row 2 − 2 row 1 = (2 − 2, 5 − 4, 1 − 0) = (0, 1, 1)`. No change to the determinant.
2. Row 3 already starts with 0.
3. Pivot 1 in row 2, column 2. Clear the 1 below it: multiplier `1/1 = 1`, `row 3 ← row 3 − row 2 = (0, 1 − 1, 3 − 1) = (0, 0, 2)`. No change.
4. Triangular with diagonal 1, 1, 2. `det(A) = 1 × 1 × 2 = 2`.

Expansion along row 1 (entries 1, 2, 0):

1. `C_11`: delete row 1, column 1: `[[5, 1], [1, 3]]`, minor `15 − 1 = 14`, sign +. `C_11 = 14`.
2. `C_12`: delete row 1, column 2: `[[2, 1], [0, 3]]`, minor `6 − 0 = 6`, sign −. `C_12 = −6`.
3. `C_13`: delete row 1, column 3: `[[2, 5], [0, 1]]`, minor `2 − 0 = 2`, sign +. `C_13 = 2`.
4. `det(A) = 1 × 14 + 2 × (−6) + 0 × 2 = 14 − 12 + 0 = 2`.

Expansion down column 3 (entries 0, 1, 3):

1. `C_23`: delete row 2, column 3: `[[1, 2], [0, 1]]`, minor `1 − 0 = 1`, sign `(−1)^5 = −1`. `C_23 = −1`.
2. `C_33`: delete row 3, column 3: `[[1, 2], [2, 5]]`, minor `5 − 4 = 1`, sign +. `C_33 = 1`.
3. `det(A) = 0 × C_13 + 1 × (−1) + 3 × 1 = 0 − 1 + 3 = 2`.

Check by a different route, the six terms: `+1×5×3 = 15`; `−1×1×1 = −1`; `−2×2×3 = −12`; `+2×1×0 = 0`; `+0×2×1 = 0`; `−0×5×0 = 0`. Sum `15 − 1 − 12 = 2`. Four calculations, one answer.

The solution of `A x = (1, 0, 1)` in the example uses the inverse `adj(A)/2`. Row by row with the cofactor matrix printed in the example (it is symmetric, so adj(A) equals it): `x_1 = (14 × 1 + (−6) × 0 + 2 × 1)/2 = 16/2 = 8`; `x_2 = (−6 × 1 + 3 × 0 + (−1) × 1)/2 = −7/2`; `x_3 = (2 × 1 + (−1) × 0 + 1 × 1)/2 = 3/2`.

#### Example 3 (Cramer's rule), slowly

**Say it aloud.** Read `x_j = det(A_j(b)) / det(A)` as "x sub j equals the determinant of A with column j replaced by b, divided by the determinant of A". By meaning: "to find the j-th unknown, overwrite the j-th column with the right-hand side, take the determinant, and divide by the original determinant." It needs `det(A) ≠ 0`.

**How to think about it.** Why does replacing a column work? `A x = b` says `b = x_1 a_1 + ... + x_n a_n`: b is a combination of the columns with the unknowns as coefficients. Put that combination into slot j and expand by linearity: every term whose column a_k is already present in another slot (k ≠ j) vanishes, and only `x_j det(A)` is left. The determinant acts as a filter that extracts one coefficient.

**By hand, every step.** `A = [[2, 1], [3, 2]]`, `b = (5, 8)`, `det(A) = 1`.

1. Replace column 1 by b: `[[5, 1], [8, 2]]`. Determinant `5 × 2 − 1 × 8 = 2`. So `x_1 = 2/1 = 2`.
2. Replace column 2 by b: `[[2, 5], [3, 8]]`. Determinant `2 × 8 − 5 × 3 = 1`. So `x_2 = 1/1 = 1`.
3. Check in the original equations: `2 × 2 + 1 × 1 = 5` and `3 × 2 + 2 × 1 = 8`. Both hold.

Watch the filter work in step 1: `b = 2 a_1 + 1 a_2`, so `det(b, a_2) = 2 det(a_1, a_2) + 1 det(a_2, a_2) = 2 × 1 + 1 × 0 = 2`.

#### Example 4 (a complex determinant), slowly

**By hand, every step.** `A = [[i, 1], [0, 2]]` with `i² = −1` (lesson 018).

1. `det(A) = i × 2 − 1 × 0 = 2i`. (The same formula; the entries are complex numbers.)
2. Transpose: `[[i, 0], [1, 2]]`. `det = i × 2 − 0 × 1 = 2i`. Unchanged, as transpose invariance says.
3. Conjugate transpose: replace i by its conjugate −i in the transpose: `[[−i, 0], [1, 2]]`. `det = (−i) × 2 − 0 × 1 = −2i`. This is the conjugate of 2i, not 2i.

So "transpose" in the determinant rules means the plain transpose. In NumPy, `A.T` is the plain transpose and `A.conj().T` is the conjugate transpose.

**In Python, line by line.** Cramer's rule for the matrix B with the right-hand side b = (−3, 9, 7), then the complex example. Python writes the imaginary unit as `1j`.

<!-- run:065-21 -->
```python
from fractions import Fraction

def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

B = [[2, -1, 3], [1, 4, 0], [-2, 5, 1]]
b = [-3, 9, 7]
d = det3(B)
solution = []
for j in range(3):
    replaced = [row[:] for row in B]
    for i in range(3):
        replaced[i][j] = b[i]
    numerator = det3(replaced)
    solution.append(Fraction(numerator, d))
    print(f"column {j + 1} replaced by b: {replaced}  determinant {numerator}  x_{j + 1} = {numerator}/{d} = {solution[-1]}")
print("check B x:", [str(sum(B[i][j] * solution[j] for j in range(3))) for i in range(3)])

A = [[1j, 1], [0, 2]]
transpose = [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]
conjugate_transpose = [[x.conjugate() if isinstance(x, complex) else x for x in row] for row in transpose]
det2 = lambda m: m[0][0] * m[1][1] - m[0][1] * m[1][0]
print("complex example:", det2(A), det2(transpose), det2(conjugate_transpose))
```
<!-- out:065-21 -->
```text
column 1 replaced by b: [[-3, -1, 3], [9, 4, 0], [7, 5, 1]]  determinant 48  x_1 = 48/48 = 1
column 2 replaced by b: [[2, -3, 3], [1, 9, 0], [-2, 7, 1]]  determinant 96  x_2 = 96/48 = 2
column 3 replaced by b: [[2, -1, -3], [1, 4, 9], [-2, 5, 7]]  determinant -48  x_3 = -48/48 = -1
check B x: ['-3', '9', '7']
complex example: 2j 2j -2j
```

Line by line:

- `def det3(m):` is the row-1 cofactor expansion of a 3-by-3 matrix written out as one expression.
- `replaced = [row[:] for row in B]` copies B; the inner loop `replaced[i][j] = b[i]` overwrites column j with b.
- `Fraction(numerator, d)` is the exact quotient. The three numerators are 48, 96, −48 and the denominator is `det(B) = 48`, so the solution is (1, 2, −1).
- `sum(B[i][j] * solution[j] for j in range(3))` recomputes B x; the check prints the right-hand side back.
- `A = [[1j, 1], [0, 2]]` holds a complex entry. `x.conjugate()` is the complex conjugate; `isinstance(x, complex)` asks whether x is a complex number, so the plain integers are left alone.
- `det2 = lambda m: ...` is a one-line function for the 2-by-2 formula. The three printed values are `2j`, `2j`, `-2j`.

#### Example 5: three routes and NumPy on one page

**How to think about it.** Agreement between independent methods is evidence that an implementation is right. The methods are independent when they do not share the step that could be wrong. The three exact routes below share only the input; NumPy is a fourth, in floating point.

**In Python, line by line.** Plain Python with exact fractions for the first three routes, NumPy for the fourth.

<!-- run:065-20 -->
```python
from fractions import Fraction
from itertools import permutations

import numpy as np

def det_permutations(m):
    n = len(m)
    total = Fraction(0)
    for p in permutations(range(n)):
        inversions = sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n))
        term = Fraction((-1) ** inversions)
        for j in range(n):
            term = term * m[p[j]][j]
        total = total + term
    return total

def det_cofactors(m):
    if len(m) == 0:
        return Fraction(1)
    total = Fraction(0)
    for j in range(len(m)):
        smaller = [row[:j] + row[j + 1:] for row in m[1:]]
        total = total + (-1) ** j * m[0][j] * det_cofactors(smaller)
    return total

def det_elimination(m):
    a = [[Fraction(x) for x in row] for row in m]
    n = len(a)
    result = Fraction(1)
    for j in range(n):
        pivot_row = next((i for i in range(j, n) if a[i][j] != 0), None)
        if pivot_row is None:
            return Fraction(0)
        if pivot_row != j:
            a[j], a[pivot_row] = a[pivot_row], a[j]
            result = -result
        result = result * a[j][j]
        for i in range(j + 1, n):
            factor = a[i][j] / a[j][j]
            a[i] = [a[i][k] - factor * a[j][k] for k in range(n)]
    return result

matrices = {
    "B": [[2, -1, 3], [1, 4, 0], [-2, 5, 1]],
    "needs a swap": [[0, 2, 1], [3, 4, 5], [6, 8, 7]],
    "dependent columns": [[2, -1, 5], [1, 4, -2], [-2, 5, -9]],
    "fractions": [[Fraction(1, 2), Fraction(1, 3)], [Fraction(2, 5), Fraction(3, 7)]],
}
for name, m in matrices.items():
    exact = [det_permutations(m), det_cofactors(m), det_elimination(m)]
    floats = np.array([[float(x) for x in row] for row in m])
    numpy_det = float(np.linalg.det(floats))
    if exact[0] != 0:
        shown = repr(numpy_det)
    else:
        shown = f"within 1e-12 of 0: {abs(numpy_det) < 1e-12}"
    print(f"{name}: permutations {exact[0]}, cofactors {exact[1]}, elimination {exact[2]}, "
          f"NumPy {shown}")
```
<!-- out:065-20 -->
```text
B: permutations 48, cofactors 48, elimination 48, NumPy 48.00000000000001
needs a swap: permutations 18, cofactors 18, elimination 18, NumPy 17.999999999999996
dependent columns: permutations 0, cofactors 0, elimination 0, NumPy within 1e-12 of 0: True
fractions: permutations 17/210, cofactors 17/210, elimination 17/210, NumPy 0.08095238095238094
```

Line by line:

- `det_permutations` is the signed sum over all n! permutations (route one).
- `det_cofactors` is expansion along the first row, calling itself on smaller matrices (route three). `[row[:j] + row[j + 1:] for row in m[1:]]` builds the deleted-row-and-column matrix `A_hat(1, j + 1)`; its determinant, computed by `det_cofactors(smaller)`, is the scalar minor: `m[1:]` drops row 1, and `row[:j] + row[j + 1:]` joins the part of a row before column j to the part after it.
- `det_elimination` is route two. It keeps the sign in `result` itself: `result = -result` on each exchange, `result = result * a[j][j]` for each pivot.
- `matrices = {...}` is a **dictionary**: it maps a name to a matrix. `matrices.items()` yields (name, matrix) pairs.
- `floats = np.array([[float(x) for x in row] for row in m])` converts the exact entries to floats for NumPy.
- `numpy_det = float(np.linalg.det(floats))` stores NumPy's determinant as a plain Python float.
- `if exact[0] != 0:` asks whether the exact determinant is nonzero. If it is, `shown = repr(numpy_det)` keeps the float with full precision (`repr` is what `!r` asks for in an f-string).
- `else:` is the dependent matrix, whose exact determinant is 0. There `shown` is the sentence `within 1e-12 of 0:` followed by `True` or `False`, the answer to `abs(numpy_det) < 1e-12`. Say it: "is the size of NumPy's answer below one millionth of a millionth?" The reason for printing a test and not the float is in the paragraph after the next one.

Read the output. The three exact routes agree on every matrix: 48, 18, 0 and 17/210. NumPy returns 48.00000000000001 and 17.999999999999996 for the first two: correct to about 15 digits and not equal to the exact values. For the dependent matrix NumPy's answer is within `10⁻¹²` of 0.

Why the dependent row prints a test. An exact zero computed in floats is not guaranteed to come out as `0.0`: rounding can turn it into a tiny nonzero number, and which tiny number depends on the machine. On 2026-12-08 this same program printed `NumPy 0.0` for the dependent matrix on an x86_64 processor (the 64-bit Intel and AMD family) and `NumPy -1.9984014443252916e-15` on an aarch64 processor (the 64-bit ARM family) with the same NumPy version. `np.linalg.det` runs elimination with row exchanges in floats (the "Why a researcher cares" paragraph below); each multiplier, product and difference may require rounding, and the compiled library behind NumPy can order those operations differently, or fuse a product and a sum into one rounded step, on each processor family. One machine's roundings cancelled exactly and the other's left `−2.0 × 10⁻¹⁵`, about one float spacing at the size of the largest entry (the magnitude `|−9| = 9` lies between 8 and 16; near −9, which lies between −16 and −8, binary64 floats are `2⁻⁴⁹ ≈ 1.8 × 10⁻¹⁵` apart). Both are correct answers to "the determinant, to rounding". The test `abs(numpy_det) < 1e-12` is `True` for both (the second value is 500 times smaller than the bound), so the line reads the same on these two machines, and it is the comparison the "Common mistake" below asks for. The first two rows printed the same digits on both machines.

**Common mistake.** Comparing a float determinant with `==`. `np.linalg.det(...) == 18` is `False` for the second matrix although its determinant is 18. Notice it by printing with `repr`. The repair: compare with a tolerance (`np.isclose`), or compute with `Fraction` when the entries are exact and the matrix is small.

**Why a researcher cares.** The cost comparison at the end of the original example decides what is feasible. The permutation sum and the recursive cofactor expansion need on the order of n! steps; elimination needs on the order of n³. For n = 10 that is 3,628,800 terms against about 1,000 row-entry updates; for n = 20 it is about 2.4 × 10^18 against 8,000. Every determinant and log-determinant inside a machine learning library is elimination. The habit shown here, checking a fast method against a slow exact one on small cases with independently known answers, is the same habit the main tutorial uses when it ends its first backpropagation program with a gradient check that compares the computed gradient with a direct numerical measurement ([Chapter 3](../../../tutorial/03_neural_networks_from_zero.md)).

## Exercises

Attempt the derivations before reading the solutions. Keep one-based mathematical indices separate from zero-based code indices, and state when you are using a theorem proved earlier in this lesson.

1. For p=(4,2,1,3), list all inversion pairs, compute its sign, and find p^(-1). Verify its inverse's sign by direct counting. Explain why counting how far entries move is not the definition used here.
2. Show explicitly how exchanging positions one and four can be implemented with five adjacent exchanges on (1,2,3,4). Explain why another decomposition cannot use an even number of transpositions. Distinguish an exact exchange count from its parity.
3. For p=(3,1,4,2) and q=(2,1,4,3), calculate p∘q and q∘p, their signs, and sgn(p)sgn(q). Explain why equal signs do not imply equal permutations. Then prove that for n≥2 exactly half of S_n is even, without assuming a factorial formula for that half beforehand.
4. Using A=B=I_2, disprove `det(A+B)=det(A)+det(B)`. Expand `F(u+x,v+y)` for a two-slot multilinear form, naming all four terms. Derive the whole-matrix scaling rule and explain why scaling one column is a different operation.
5. Reproduce the four-term proof that an alternating multilinear form changes sign under swapping two slots. Prove the converse for real or complex scalars. Explain what the alternating requirement says in the n=1 case and why normalization then forces F([a])=a.
6. An alternating trilinear form on three vectors in K^3 satisfies `F(e_1,e_2,e_3)=5`. Evaluate F on the columns of the worked matrix with determinant two. What if its value on the standard basis is zero? Explain why dividing by that value is an unnecessary and potentially invalid step in uniqueness.
7. Starting with the six permutations in S_3, derive the determinant of `[[a,b,c],[d,e,f],[g,h,i]]`. Identify which three products are positive and which are negative. Check the expression on the matrix from worked example 2 without invoking a cofactor theorem as your starting point.
8. A 4-by-4 upper-triangular U has diagonal 2,−3,4,5. Compute its determinant. Then perform, in order, one row swap, scaling one row by −2, and adding seven times a different row to another. Track the final determinant. Separately compute det(−2U), and explain why it is not the same operation sequence.
9. In p=(2,4,5,1,3), fix position j=2, whose value is i=4. Form the reduced permutation q after deleting that position and renaming the remaining values increasingly. Count a, inv(p), and inv(q), and verify the cofactor parity relation. Then find C_23 for the worked 3-by-3 matrix and expand its determinant along column three.
10. Give the determinant of `[[i,1],[0,2]]`, its ordinary transpose, and its conjugate transpose. Prove the general conjugation identity from the signed formula. Explain why replacing transpose invariance by conjugate-transpose invariance would be false.
11. A proposed multiplication proof defines `G(B)=det(AB)/det(A)` and invokes normalized uniqueness. Identify its missing case and repair it. Test the repaired statement with A=`[[1,2],[2,4]]` and B=`[[0,1],[1,0]]`, computing AB directly.
12. Suppose an n-by-n matrix with n≥3 has column three equal to twice column one minus column two. Prove its determinant is zero from the defining properties. Does a zero determinant imply that every right-hand side has no solution? Supply both a consistent and an inconsistent system using A=`[[1,2],[2,4]]`.
13. For A=`[[2,1],[3,2]]`, calculate its cofactor matrix, adjugate, and inverse, checking both matrix products. Solve Ax=(5,8) and independently compute the two Cramer numerator determinants. State the assumption permitting every division.
14. For singular A=`[[1,2],[2,4]]`, compute adj(A) and verify `A adj(A)=adj(A) A=0`. Is adj(A) necessarily zero when det(A)=0? Explain why these identities do not provide an inverse in this case.
15. Let M be block upper triangular: `M=[[B,C],[0,D]]`, with B k-by-k and D l-by-l, and C k-by-l. Prove `det(M)=det(B)det(D)` directly from permissible permutation terms, including singular blocks. Explain why no inversion pairs cross the two row groups in surviving terms. Apply it to the 4-by-4 exact-code fixture.
16. For real t≥1, compare `A_t=diag(t,1/t)` with I_2. Compute their determinants and their largest-to-smallest length-scaling ratios. Explain what the equality of determinants does and does not reveal about inversion sensitivity. Avoid inferring numerical reliability from algebraic invertibility.
17. Use the signed formula to prove that `det(tI−A)` is a monic degree-n polynomial whose constant term is `(-1)^n det(A)` and whose t^(n−1) coefficient is `−sum_i a_ii`. Explain why a nonidentity permutation cannot contribute that coefficient. Which additional theorem would still be required before claiming a complete list of n complex roots counted with multiplicity for every A?
18. Explain the roles of the empty-matrix determinant, an actual pivot exchange, rational input restrictions, independent expected constants, unchanged-input checks, and the three wrong controls in the exact program. Propose one additional fixed fixture with a hand-derived answer. State why passing any finite collection of examples cannot replace the uniqueness or multiplication proof.

## Worked solutions

1. The out-of-order value pairs are (4,2), (4,1), (4,3), and (2,1). Thus inv(p)=4 and sgn(p)=1. The value one occurs at position three, two at position two, three at position four, and four at position one, giving inverse (3,2,4,1). Its inversion pairs are (3,2), (3,1), (2,1), and (4,1), again four. Inversions count pairwise order disagreements. The sum of absolute travel distances is a different statistic and does not by itself supply the proven adjacent-swap parity argument.
2. Successively swap adjacent positions (1,2), (2,3), (3,4), (2,3), (1,2). The lists are `(2,1,3,4)`, `(2,3,1,4)`, `(2,3,4,1)`, `(2,4,3,1)`, and `(4,2,3,1)`. Only the original endpoints have exchanged in the final list. Every transposition reverses the already defined inversion sign, and this final list has odd sign; therefore every transposition decomposition has odd length. Extra pairs of exchanges can increase the length without changing its parity, so five is a particular adjacent decomposition, not the unique number of arbitrary exchanges.
3. The composites are (1,3,2,4) and (4,2,3,1), respectively. Their inversion counts are one and five, so both signs are −1. Here sgn(p)=−1 and sgn(q)=1, giving product −1 as proved. The two lists remain different despite their same sign. For n≥2, swap the first two positions of any permutation. This pairs it with a distinct permutation of opposite sign, and swapping again reverses the pairing. Every pair has one member of each parity, so the counts are equal and each is n!/2. This argument does not apply when fewer than two positions exist; S_0 and S_1 each contain only the identity.
4. det(I_2+I_2)=det(2I_2)=4, whereas det(I_2)+det(I_2)=2. Separate linearity gives `F(u+x,v+y)=F(u,v)+F(u,y)+F(x,v)+F(x,y)`. The cross terms generally survive. Scaling all n columns by alpha applies one factor of alpha per slot, giving alpha^n det(A). Scaling only one selected column introduces one factor. Neither statement says F is linear when all slots change simultaneously.
5. Evaluate F with u+v in each selected slot. Alternation sets that value to zero; multilinearity expands it into F with selected pairs (u,u), (u,v), (v,u), and (v,v). The equal-pair terms vanish, so the two exchanged terms sum to zero. Conversely, swapping equal arguments changes no input but, under the sign-change hypothesis, negates the result. Thus 2F=0; because two is nonzero and invertible in R and C, F=0. For n=1 there are no two distinct slots, so alternation is vacuous. Linearity and F(e_1)=1 then give F(ae_1)=a.
6. The stronger uniqueness theorem gives F(A)=5 det(A)=10. If its standard-basis value is zero, the basis expansion gives F(A)=0 for every A. This is a valid alternating multilinear form, though not a normalized determinant. The coefficient c multiplies the signed sum directly; dividing by c would discard the identically zero form instead of proving the full statement.
7. The positive products are aei, cdh, and bfg; the negative products are afh, bdi, and ceg. Thus `det(A)=aei+bfg+cdh−ceg−bdi−afh`. For the worked matrix, substitute a=1,b=2,c=0,d=2,e=5,f=1,g=0,h=1,i=3. The positive total is 15 and the negative total is 12+1=13, giving two. Each signed term came from a different assignment of rows to columns; no recursive minor formula was needed to obtain it.
8. Initially the product is −120. The swap changes it to 120. Scaling one row by −2 gives −240. Adding seven times a different row preserves −240. In contrast, det(−2U)=(-2)^4 det(U)=16·(−120)=−1920. The latter scales all four rows, performs no exchange, and has no row-addition step. Tracking the actual operations prevents confusing the scalar in the instruction with its total determinant effect.
9. Removing position two leaves values (2,5,1,3), whose increasing value set is (1,2,3,5); relabeling gives q=(2,4,1,3). Exactly one smaller value lies left of the removed four, so a=1. Direct counts give inv(p)=5 and inv(q)=3. Their difference is two, agreeing with `i+j−2−2a=4+2−2−2=2`. Thus the signs agree, also predicted by `(-1)^(i+j)=(-1)^6=1`. For the worked matrix, the minor at (2,3) is det([[1,2],[0,1]])=1 and C_23=−1. Its third-column expansion is zero plus −1 plus three, giving two.
10. The first two determinants are 2i and 2i; conjugate transpose gives −2i. Conjugation preserves sums and products and fixes the real signs ±1, so conjugating the signed permutation formula gives `det(conjugate(A))=conjugate(det(A))`. Ordinary transpose invariance then yields `det(A*)=conjugate(det(A))` when A* denotes conjugate transpose. That is generally different from det(A), as 2i demonstrates. No claim about arbitrary polynomial roots is involved.
11. The quotient is undefined when det(A)=0, even though the multiplication theorem includes that case. Keep the unnormalized form `F_A(B)=det(Ab_1,...,Ab_n)`. It is alternating multilinear and has value det(A) on I, so the stronger uniqueness theorem gives the product formula directly. In the example, det(A)=0, det(B)=−1, and `AB=[[2,1],[4,2]]` has determinant 4−4=0, agreeing with the product. The example checks the omitted case; the unnormalized proof establishes it generally.
12. Expand the third slot using `a_3=2a_1−a_2`. The first resulting determinant has columns one and three equal, and the second has columns two and three equal. Both vanish, including their scalar factors. Zero determinant does not decide consistency for every b. With the displayed A, b=(0,0) admits all multiples of (−2,1), including zero, so it has infinitely many real solutions. For b=(0,1), subtracting twice the first equation from the second gives 0=1, so no solution exists. Singularity rules out unique reversal for all b, not the existence of any solution.
13. det(A)=4−3=1. The cofactor matrix is `[[2,−3],[−1,2]]`; its transpose is `[[2,−1],[−3,2]]`. Multiplying A by this transpose gives rows `(4−3,−2+2)=(1,0)` and `(6−6,−3+4)=(0,1)`. Multiplication in the reverse order gives `(4−3,2−2)=(1,0)` and `(−6+6,−3+4)=(0,1)`. Division by determinant one leaves that adjugate as the inverse. It maps (5,8) to `(10−8,−15+16)=(2,1)`. Replacing column one gives determinant `det([[5,1],[8,2]])=10−8=2`; replacing column two gives `det([[2,5],[3,8]])=16−15=1`. Both divisions are legal because the original determinant is nonzero.
14. adj(A)=`[[4,−2],[−2,1]]`, which is nonzero. Direct multiplication gives zero in every entry in both orders: for example, the first row of A times the first adjugate column gives 4−4=0. The adjugate identities remain true because det(A)=0, but their right side is the zero matrix rather than I. Dividing by zero is unavailable, and no inverse exists by the already proved criterion. A singular matrix can therefore have a nonzero adjugate.
15. The first k columns have zero entries in the last l rows. A nonzero permutation term must assign all these columns to distinct rows in the first k positions, using that entire row group. The last l columns must then use the remaining l rows. The permutation splits into one permutation within each group. Every selected row in the first group is smaller than every row in the second, and its column position is earlier, so no inversions cross the groups. The full sign is the product of the two internal signs, and each term's entries split into a B product and a D product. Summing all choices factors into det(B)det(D). No nonzero-determinant assumption was made; zero block determinants are allowed. In the fixture, B=`[[2,1],[0,−1]]` has determinant −2 and D=`[[0,5],[2,1]]` has determinant −10, so the full determinant is 20 regardless of the upper-right block's entries.
16. Both determinants equal one: t·(1/t)=1 for A_t and 1 for I_2. For a real vector (x,y), squared output length is `t²x²+t^(-2)y²`. On unit vectors this lies between t^(-2) and t², with endpoints attained on the coordinate axes. Thus the largest and smallest length factors are t and 1/t, with ratio t². I_2 has ratio one. A determinant retains their product and loses their imbalance; an arbitrarily large ratio can coexist with determinant one. Exact invertibility follows for every finite t≥1, while numerical error amplification requires the directional analysis.
17. The determinant formula is a finite sum of products of entries `t*delta_ij−a_ij`, where delta_ij is one for i=j and zero otherwise. Obtaining n factors of t requires choosing diagonal entries in every column, hence the identity permutation; its leading coefficient is one. At t=0 the matrix is −A, whose determinant is (-1)^n det(A). A nonidentity permutation moves at least two indices: if every index but one were fixed, bijectivity would force the remaining index to be fixed too. Each moved index selects an off-diagonal entry with no t, so such terms have degree at most n−2. The identity term `∏_i(t−a_ii)` contributes the entire t^(n−1) coefficient, namely `−Σ_i a_ii`. This includes n=1, where that coefficient is the constant term. A complete complex factorization still requires complex root existence, commonly supplied by the fundamental theorem of algebra together with polynomial division. Neither the finite determinant formula nor the coefficient calculation proves that theorem.
18. Empty determinant one supplies the recursion base and the 1-by-1 cofactor value. A zero leading entry with a nonzero lower candidate tests actual pivot exchange and its sign. Int/Fraction inputs keep the declared rational calculations exact and exclude hidden binary rounding assumptions. Hand-derived expected constants protect against several routes agreeing on the same wrong convention. Snapshot comparisons test that elimination's row updates stay inside its copy. The three controls check sensitivity to three specified sign omissions; they do not constitute exhaustive mutation testing. One extra fixture is `[[1,2,3],[0,−2,4],[0,0,5]]`, with determinant −10 by the independently proved triangular theorem. The real or complex input space and possible dimensions are not exhausted by any finite test set. General uniqueness and multiplication require their symbolic arguments; examples check translations and implementations of those arguments.

## Checkpoint

Reconstruct the proof order without citing an unproved determinant rule: justify signs, construct the finite signed sum, establish the defining properties, and prove the stronger uniqueness statement. Then derive a cofactor sign and multiplicativity, explicitly including det(A)=0. Explain how the adjugate proves the inverse criterion and why that conclusion says nothing by itself about numerical conditioning.

Before continuing, calculate one nontrivial minor of a square matrix, one elimination requiring a swap, and one nonsymmetric cofactor transpose. State which claims follow from your exact calculations, which follow from the general proofs, and which complex-root or numerical-analysis obligations remain outside this lesson.

[Earlier determinant lesson](../03_linear_algebra/026_determinants_and_eigenvalues.md) · [Course map](../../COURSE_MAP.md)

[Next: complex roots and eigenvalues](066_complex_roots_factorization_and_eigenvalues.md) supplies the root-existence and factorization proof deferred here.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a determinant, a "log det" term, a claim of invertibility or a permutation sign appears in a paper, a log or your own code.

1. **What is the matrix, and is it square?** A determinant exists only for a square matrix. Name the size n and the kind of entries (real, complex, exact, float).
2. **What does the number mean here?** A signed volume factor of a linear map? A yes-or-no test for invertibility? A normalizing constant of a density? The answer decides whether the sign, the absolute value or only "zero or not" matters.
3. **Which operation was applied to which columns or rows?** One column scaled (factor t), the whole matrix scaled (factor t^n), two rows exchanged (factor −1), a multiple of one row added to a different row (no change). Count them.
4. **Is the claim about one slot or about the whole matrix?** "Linear" is true for one column with the others fixed. It is false for the whole matrix.
5. **Can a quantity I am about to divide by be zero?** det(A) in an inverse, c in a normalization, a pivot in elimination.
6. **Exact or floating point?** For floats: a computed `det == 0` need not establish exact singularity; very small or large determinants can underflow or overflow; use `slogdet` and a condition number.
7. **How was it computed, and what does that cost?** Permutation sum and cofactor recursion: about n! steps. Elimination: about n³. Triangular structure: n multiplications.
8. **Does an independent route agree?** A second row or column expansion, elimination against the six-term sum, `A` times the claimed inverse, a density that must integrate to one.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The same definition, stated without the proofs.** [Mathematics foundations 2, section 19 "Determinants and volume"](../../../tutorial/00_math_foundations_2_linear_algebra.md#determinant) defines the determinant as "the normalized alternating multilinear function of its columns" and cites this lesson for the construction. Its code item runs `np.linalg.det` on a 2-by-2 matrix, its row-swapped copy and its double.
- **Log-determinant of a Jacobian in a density.** [Neural network foundations 3, section 16 "Normalizing flows"](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#flows) gives `log p_X(x) = log p_Z(f^(-1)(x)) − log|det J_f(z)|` and the affine-coupling Jacobian, which is block triangular.
- **The fixture for that section.** [code/nn/nn3.py](../../../code/nn/nn3.py), line 132: the `flows` item returns `'logdet': math.log(2)` for the map x = 2z + 1.
- **Rotations have determinant one.** [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md) defines orthogonal matrices by `R.T R = I` and uses 2-by-2 rotations for rotary position embeddings; `det(R.T) det(R) = 1` forces `det(R) = ±1`.
- **Conditioning is measured by singular values, not by the determinant.** [Chapter 17, section 17.8](../../../tutorial/17_linear_algebra_deeper.md) computes the condition number 44.4 of a GPT-2 weight matrix.
- **Permutations of the input.** [Chapter 8, section 8.6](../../../tutorial/08_math_deep_dive.md) proves that self-attention without positions is permutation-equivariant, using a permutation matrix P with `P.T P = I`.

### A small investigation

**Question.** A flow with many layers needs the log-determinant of the whole chain. Three ways to get it: (a) multiply the layers' determinants and take the logarithm at the end; (b) add the layers' log-determinants; (c) multiply the layer matrices into one matrix and take its log-determinant. Do they agree in floating point?

**Prediction, written before running.** Use 400 random 2-by-2 layers, each with determinant near 0.12. The exact total log-determinant is then near `400 × log(0.12) ≈ −850`, so the determinant itself is near `e^(−850)`, far below the smallest positive float. I predict: (a) the running product of determinants underflows to exactly 0.0 before layer 400; (b) the sum of logs stays finite and equals the exact value to six decimals; (c) the log-determinant of the composed matrix agrees with (b) to six decimals at every checkpoint, because `slogdet` exists to avoid underflow.

**Method.** Fixed seed. At layers 1, 10, 100, 200 and 400 print all three, plus an exact reference: the product of the layers' determinants computed with `Fraction` from the stored float entries (so it is exact for the matrices the program holds), converted to a logarithm at the end. Also print the ratio of the largest to the smallest stretch of the composed matrix.

**Criterion.** Prediction (a) requires a zero strictly before layer 400. The selected checkpoints can bracket the first zero, but cannot establish this strict timing claim if the first checkpoint showing zero is 400. For (b) and (c), retain the criterion decided before running: agreement in all six printed decimals at all five checkpoints. One disagreement refutes the corresponding prediction.

**Reading the exact reference.** `exact_product` is an exact fraction N/D, with integer numerator N and positive integer denominator D. For a nonzero product, `log|N/D| = log|N| − log D`. The code takes those two integer logarithms separately. Calling `math.log(abs(exact_product))` would first convert the fraction to a float; at layer 400 that conversion underflows to 0.0, and `math.log(0.0)` raises `ValueError`. Python's `math.log` can handle these large integers without first squeezing each whole integer into a finite float. The subtraction therefore avoids that conversion failure. The fraction product is exact; the logarithms and their subtraction are still rounded floats. The six printed decimals check their agreement here, not exact equality of logarithms. The `svd` call uses the same descending order as snippet 065-19; for this 2-by-2 matrix, index 1 is the last and smallest stretch.

**Reading the entries in order.** `layer.ravel()` makes a one-dimensional array in NumPy’s default C index order: row 1 from left to right, then row 2. For `[[a, b], [c, d]]`, the order is a, b, c, d. The generator converts each stored float to its exact `Fraction`, and the assignment unpacks those four values into the four names. Hence `a * d - b * c` is the determinant of this 2-by-2 layer.

<!-- run:065-22 -->
```python
import math
from fractions import Fraction

import numpy as np

rng = np.random.default_rng(0)
layers = [np.array([[0.3, 0.1], [0.0, 0.4]]) + 0.05 * rng.standard_normal((2, 2)) for _ in range(400)]

product_of_dets = 1.0
sum_of_logs = 0.0
exact_product = Fraction(1)
composed = np.eye(2)
for count, layer in enumerate(layers, start=1):
    product_of_dets = product_of_dets * np.linalg.det(layer)
    sum_of_logs = sum_of_logs + np.linalg.slogdet(layer)[1]
    a, b, c, d = (Fraction(float(v)) for v in layer.ravel())
    exact_product = exact_product * (a * d - b * c)
    composed = layer @ composed
    if count in (1, 10, 100, 200, 400):
        exact_log = math.log(abs(exact_product.numerator)) - math.log(exact_product.denominator)
        direct = np.linalg.slogdet(composed)[1]
        stretches = np.linalg.svd(composed, compute_uv=False)
        print(f"layers {count:3d}: product of dets {product_of_dets:.4e}  sum of logs {sum_of_logs:.6f}  "
              f"exact {exact_log:.6f}  slogdet(composed) {direct:.6f}  stretch ratio {stretches[0] / stretches[1]:.1e}")
```
<!-- out:065-22 -->
```text
layers   1: product of dets 1.2113e-01  sum of logs -2.110887  exact -2.110887  slogdet(composed) -2.110887  stretch ratio 1.6e+00
layers  10: product of dets 3.5809e-10  sum of logs -21.750229  exact -21.750229  slogdet(composed) -21.750229  stretch ratio 5.7e+01
layers 100: product of dets 1.8904e-93  sum of logs -213.503637  exact -213.503637  slogdet(composed) -213.503637  stretch ratio 2.8e+09
layers 200: product of dets 5.8464e-186  sum of logs -426.514994  exact -426.514994  slogdet(composed) -426.667176  stretch ratio 2.1e+17
layers 400: product of dets 0.0000e+00  sum of logs -852.596148  exact -852.596148  slogdet(composed) -793.739079  stretch ratio 6.6e+16
```

**Result.** The printed checkpoints show underflow **by** layer 400: the product is nonzero at layer 200 and `0.0` at layer 400. If m is the first zero’s layer number, these observations give `200 < m ≤ 400`. They do not establish prediction (a)’s strict claim "before layer 400"; that would require recording the first zero or another zero checkpoint before 400. Prediction (b) is confirmed: the sum of logs equals the exact reference in all six decimals at every checkpoint. Prediction (c) is refuted. The composed matrix agrees at layers 1, 10 and 100, is off in the first decimal at layer 200 (−426.667 against −426.515 in this output) and is off by about 59 at layer 400 (−793.74 against −852.60 in this output; the paragraph "On another machine" below gives another processor's values). The last column explains it: the composed matrix stretches one direction about `2 × 10^17` times more than another, which is more than the roughly `10^16` relative precision of a float. Its two columns have become parallel to within rounding, so its small stretch, and with it the determinant, consists of rounding error. `slogdet` protects against underflow of the final product. It cannot recover information that the matrix product already lost.

**On another machine.** The `slogdet(composed)` values at layers 200 and 400 belong to the machine that printed this output: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. Why another processor prints other numbers there, step by step. (1) `layer @ composed` is a sum of products for each entry. The compiled library behind NumPy has inner loops written separately for each processor family, so another processor may add the same products in another order, or compute a product and a sum as one fused multiply-add (`a·b + c` with one rounding at the end instead of two). (2) Each result is rounded, and differently rounded steps give results that differ in the last bit, about `10⁻¹⁶` relative to the entry. Over 200 multiplications these differences pile up in the entries of `composed`. (3) The small stretch of `composed` is about `1/(2 × 10¹⁷)` of the large one (the stretch ratio, which is the condition number of `composed`). A change of `10⁻¹⁶` relative to the large stretch is then about 20 times the small stretch itself, so the small stretch, and with it the determinant, is whatever the rounding left. Different rounding leaves a different value. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed every other number of the table identically and these two differently:

| layers | exact | `slogdet(composed)`, x86_64 | `slogdet(composed)`, aarch64 |
|---|---|---|---|
| 200 | `-426.514994` | `-426.667176` | `-426.882426` |
| 400 | `-852.596148` | `-793.739079` | `-793.794491` |

What is the same on both machines: the checkpoints show underflow by layer 400 without locating the first zero, prediction (b) is confirmed with identical digits, and prediction (c) is refuted at the same checkpoints. At layer 200 both values are off in the first decimal (by `0.15` on one machine and `0.37` on the other); at layer 400 both are off by about 59 (`58.86` and `58.80`). The two machines' values disagree with each other already in the first decimal at layer 200: a second way to see that this column holds rounding error, not information about the layers. What does not carry over is the particular digits `−426.667` and `−793.74`, which the Result paragraph now marks as "in this output".

**What would have changed my mind.** If (c) had agreed everywhere, "compose first, then take one log-determinant" would have been a safe design. It is not: the per-layer sum is the only one of the three that is right here. If (b) had drifted from the exact reference, the conclusion would have been that even the sum needs care (for example compensated summation); it did not drift at this size. What this does not show: behaviour for larger matrices or for layers that are themselves badly conditioned; each layer here is well conditioned on its own.

### Say it in one minute

"A determinant is the one function of n columns that is linear in each column separately, zero when two columns are equal, and one on the identity. For real matrices it is a signed volume: the size is how much the matrix scales volume and the sign is orientation. Those three properties force the formula: expand every column in the standard basis, throw away terms with a repeated basis vector, and what is left is a sum over permutations, one entry from every row and column, with a sign that is the parity of the permutation's inversions. Because the function is unique, every valid method must agree: the permutation sum, cofactor expansion along any row or column, and elimination, where adding a multiple of one row to another changes nothing, an exchange flips the sign and scaling a row scales the result. Scaling the whole matrix by t scales the determinant by t to the n, so the determinant is not linear in the matrix. Uniqueness also gives det of AB equals det A times det B, including when A is singular, and the adjugate identity gives the inverse exactly when the determinant is not zero, which is exactly when the columns are independent. In machine learning the determinant appears as the log of the absolute determinant of a Jacobian in the change-of-variables formula for densities. I compute it by elimination, as a log-determinant summed per layer, and I never use its size to judge how close a matrix is to singular; that is the job of the condition number."

## More practice, fully worked

### Problem 1 (routine, by hand)

The columns of a matrix are u = (4, −1) and v = (2, 3). Find the determinant, the area of the parallelogram they span, its orientation, and the area of the triangle with corners 0, u and v.

**Worked solution.**

1. The matrix is `[[4, 2], [−1, 3]]`: u is the first column, v the second. So a = 4, b = 2, c = −1, d = 3.
2. `ad − bc = 4 × 3 − 2 × (−1) = 12 + 2 = 14`.
3. The area of the parallelogram is `|14| = 14`.
4. The sign is plus, so the turn from u to v is counter-clockwise. (u points right and slightly down; v points up and to the right.)
5. The triangle with corners 0, u, v is half of the parallelogram (the diagonal from u to v cuts it into two equal triangles): area `14/2 = 7`.

Check: exchange the columns: `[[2, 4], [3, −1]]`, `2 × (−1) − 4 × 3 = −2 − 12 = −14`. Same size, opposite sign.

### Problem 2 (by hand, two routes)

Compute the determinant of `H = [[1, 3, 2], [0, −2, 4], [5, 1, −1]]` by the six-term sum and by elimination.

**Worked solution.** Six terms. For each permutation p, the entries are row p(1) of column 1, row p(2) of column 2, row p(3) of column 3.

1. p = (1, 2, 3), sign +: `1 × (−2) × (−1) = 2`. Term `+2`.
2. p = (1, 3, 2), one inversion, sign −: `1 × 1 × 4 = 4`. Term `−4`.
3. p = (2, 1, 3), one inversion, sign −: `0 × 3 × (−1) = 0`. Term `0`.
4. p = (2, 3, 1), two inversions, sign +: `0 × 1 × 2 = 0`. Term `0`.
5. p = (3, 1, 2), two inversions, sign +: `5 × 3 × 4 = 60`. Term `+60`.
6. p = (3, 2, 1), three inversions, sign −: `5 × (−2) × 2 = −20`. Term `+20`.
7. Sum: `2 − 4 + 0 + 0 + 60 + 20 = 78`.

Elimination.

1. Pivot 1 in the corner. Row 2 already starts with 0.
2. Clear the 5: multiplier `5/1 = 5`, `row 3 ← row 3 − 5 row 1 = (5 − 5, 1 − 15, −1 − 10) = (0, −14, −11)`. No change.
3. Pivot −2 in row 2. Clear the −14: multiplier `(−14)/(−2) = 7`, `row 3 ← row 3 − 7 row 2 = (0, −14 − 7(−2), −11 − 7 × 4) = (0, 0, −39)`. No change.
4. Diagonal product: `1 × (−2) × (−39) = 78`. No exchanges. `det(H) = 78`.

Both routes give 78. The program for Problem 3 prints the six terms of H as a check.

### Problem 3 (find and repair the error)

A student computes the determinant of `P = [[0, 3, 1], [2, 4, 6], [1, 5, 2]]` as follows. "Exchange rows 1 and 2: `[[2, 4, 6], [0, 3, 1], [1, 5, 2]]`. Halve row 1 to make the numbers smaller: `[[1, 2, 3], [0, 3, 1], [1, 5, 2]]`. Row 3 minus row 1: `(0, 3, −1)`. Row 3 minus row 2: `(0, 0, −2)`. The matrix is triangular with diagonal 1, 3, −2, so the determinant is −6." Find every error and give the correct value.

**Worked solution.** The arithmetic of each row operation is correct, and the final triangular matrix does have determinant `1 × 3 × (−2) = −6`. The errors are in the bookkeeping: two of the four operations change the determinant and neither was recorded.

1. The exchange multiplied the determinant by −1.
2. Halving row 1 multiplied the determinant by 1/2.
3. The two row subtractions changed nothing.
4. So `det(final) = (−1) × (1/2) × det(P)`, that is `−6 = −(1/2) det(P)`.
5. Solve: multiply both sides by −2: `det(P) = 12`.

Check by a different route, expansion along row 1 of P (entries 0, 3, 1): `C_12 = −det([[2, 6], [1, 2]]) = −(4 − 6) = 2`; `C_13 = +det([[2, 4], [1, 5]]) = 10 − 4 = 6`; `det(P) = 0 × C_11 + 3 × 2 + 1 × 6 = 12`. The program prints the determinant of each intermediate matrix.

<!-- run:065-23 -->
```python
from fractions import Fraction
from itertools import permutations

def det(m):
    n = len(m)
    total = Fraction(0)
    for p in permutations(range(n)):
        term = Fraction((-1) ** sum(p[j] > p[k] for j in range(n) for k in range(j + 1, n)))
        for j in range(n):
            term = term * m[p[j]][j]
        total = total + term
    return total

H = [[1, 3, 2], [0, -2, 4], [5, 1, -1]]
for p in permutations(range(3)):
    sign = (-1) ** sum(p[j] > p[k] for j in range(3) for k in range(j + 1, 3))
    factors = [H[p[j]][j] for j in range(3)]
    print(tuple(r + 1 for r in p), f"sign {sign:+d}", "factors", factors, "term", sign * factors[0] * factors[1] * factors[2])
print("det(H) =", det(H))

P = [[0, 3, 1], [2, 4, 6], [1, 5, 2]]
print("Problem 3: det(P) =", det(P))
after_swap = [[2, 4, 6], [0, 3, 1], [1, 5, 2]]
after_halving = [[1, 2, 3], [0, 3, 1], [1, 5, 2]]
after_clearing = [[1, 2, 3], [0, 3, 1], [0, 3, -1]]
triangular = [[1, 2, 3], [0, 3, 1], [0, 0, -2]]
for name, m in [("after the swap", after_swap), ("after halving row 1", after_halving),
                ("after row 3 - row 1", after_clearing), ("triangular", triangular)]:
    print(f"{name}: det {det(m)}")
```
<!-- out:065-23 -->
```text
(1, 2, 3) sign +1 factors [1, -2, -1] term 2
(1, 3, 2) sign -1 factors [1, 1, 4] term -4
(2, 1, 3) sign -1 factors [0, 3, -1] term 0
(2, 3, 1) sign +1 factors [0, 1, 2] term 0
(3, 1, 2) sign +1 factors [5, 3, 4] term 60
(3, 2, 1) sign -1 factors [5, -2, 2] term 20
det(H) = 78
Problem 3: det(P) = 12
after the swap: det -12
after halving row 1: det -6
after row 3 - row 1: det -6
triangular: det -6
```

The determinant goes 12 → −12 (exchange) → −6 (halving) → −6 → −6. The student's −6 is the determinant of the last matrix, not of P.

### Problem 4 (explain aloud)

Explain to a colleague, without writing anything, why `det(3A) = 27 det(A)` for a 3-by-3 matrix A, and why this does not contradict "the determinant is linear".

**Model answer.** "The determinant is linear in one column at a time, with the other columns held fixed. So if I multiply only the first column by three, the determinant is multiplied by three. The matrix three A has all three columns multiplied by three. I can get there in three moves: scale the first column, then the second, then the third. Each move multiplies the determinant by three, so in total it is multiplied by three times three times three, which is twenty-seven. In the volume picture, tripling every edge of a box multiplies its volume by twenty-seven. There is no contradiction with linearity, because 'linear in the whole matrix' was never claimed. If it were true, the factor would be three. The correct general statement is: for an n-by-n matrix, the determinant of t A is t to the power n times the determinant of A."

### Problem 5 (coding)

Write a function that finds the sign of a permutation by putting every value into its home position with exchanges of two entries (not necessarily neighbours) and counting the exchanges. Check it against the inversion-count sign for every permutation of sizes 1 to 6.

**Worked solution.** Any exchange of two positions flips the sign (the transposition result of the first section), so the sign is `(−1)^(number of exchanges)` whatever exchanges are used. The function looks at each position in turn; while the value there is not the position's own number, it exchanges that value with the entry sitting in the value's home position. Each exchange puts at least one value home for good, so the loop ends.

<!-- run:065-24 -->
```python
from itertools import permutations

def sign_by_inversions(p):
    return (-1) ** sum(p[j] > p[k] for j in range(len(p)) for k in range(j + 1, len(p)))

def sign_by_swaps(p):
    """Put each value in its home position with one exchange at a time; count the exchanges."""
    row = list(p)
    swaps = 0
    for position in range(len(row)):
        while row[position] != position + 1:
            home = row[position] - 1
            row[position], row[home] = row[home], row[position]
            swaps += 1
    return (-1) ** swaps, swaps

print(sign_by_swaps((3, 1, 4, 2)), sign_by_inversions((3, 1, 4, 2)))
print(sign_by_swaps((4, 2, 3, 1)), sign_by_inversions((4, 2, 3, 1)))
checked = 0
for n in range(1, 7):
    for p in permutations(range(1, n + 1)):
        assert sign_by_swaps(p)[0] == sign_by_inversions(p)
        checked += 1
print("permutations checked:", checked)
```
<!-- out:065-24 -->
```text
(-1, 3) -1
(-1, 1) -1
permutations checked: 873
```

Reading the code: `home = row[position] - 1` is the zero-based index where the value `row[position]` belongs. The exchange sends that value home and brings a new value to `position`; the `while` repeats until `position` holds its own value. For (3, 1, 4, 2) the function uses 3 exchanges and for (4, 2, 3, 1) it uses 1 (exchange the ends), where sorting by neighbours took 5. The counts 1 and 5 differ and are both odd. The loop over `n` from 1 to 6 checks `1 + 2 + 6 + 24 + 120 + 720 = 873` permutations; `assert` would stop the program at the first disagreement. A finite check supports the implementation; the proof in the first section is what covers every n.

### Problem 6 (connects to machine learning)

A two-dimensional "coupling" map keeps its first coordinate and transforms the second with a scale and a shift that depend on the first: `x_1 = z_1`, `x_2 = z_2 × exp(s(z_1)) + t(z_1)`, with `s(z_1) = 0.5 z_1` and `t(z_1) = z_1²`. Find the Jacobian and `log|det J|` by hand, and confirm numerically at z = (1.2, −0.7).

**Worked solution.** The Jacobian (lesson 045) has the partial derivatives of x_1 in row 1 and of x_2 in row 2; column 1 is the derivative with respect to z_1, column 2 with respect to z_2.

1. `∂x_1/∂z_1 = 1` and `∂x_1/∂z_2 = 0`. (x_1 = z_1 does not involve z_2.)
2. `∂x_2/∂z_2 = exp(0.5 z_1)`. (z_2 is multiplied by a factor that does not depend on z_2.)
3. `∂x_2/∂z_1 = z_2 × 0.5 exp(0.5 z_1) + 2 z_1`. (Chain rule on the exponential, power rule on z_1².)
4. `J = [[1, 0], [0.5 z_2 exp(0.5 z_1) + 2 z_1, exp(0.5 z_1)]]`. It is lower triangular.
5. The determinant of a triangular matrix is the product of its diagonal: `det J = 1 × exp(0.5 z_1) = exp(0.5 z_1)`. The complicated entry below the diagonal does not matter.
6. `log|det J| = 0.5 z_1 = s(z_1)`. At z_1 = 1.2 this is 0.6.

The program builds the Jacobian from central differences (lesson 040: `(f(z + h) − f(z − h)) / (2h)` approximates a derivative) and compares.

<!-- run:065-25 -->
```python
import math

import numpy as np

def flow(z):
    z1, z2 = z
    return np.array([z1, z2 * math.exp(0.5 * z1) + z1 ** 2])

def jacobian_by_differences(f, z, h=1e-6):
    z = np.array(z, dtype=float)
    columns = []
    for j in range(2):
        step = np.zeros(2)
        step[j] = h
        columns.append((f(z + step) - f(z - step)) / (2 * h))
    return np.column_stack(columns)

z = (1.2, -0.7)
J = jacobian_by_differences(flow, z)
by_hand = np.array([[1.0, 0.0], [0.5 * z[1] * math.exp(0.5 * z[0]) + 2 * z[0], math.exp(0.5 * z[0])]])
print("Jacobian by central differences:")
print(np.round(J, 6))
print("Jacobian by hand:")
print(np.round(by_hand, 6))
print("log|det J| numerically:", round(float(np.linalg.slogdet(J)[1]), 6), "  s(z1) = 0.5 * z1 =", 0.5 * z[0])
```
<!-- out:065-25 -->
```text
Jacobian by central differences:
[[1.       0.      ]
 [1.762258 1.822119]]
Jacobian by hand:
[[1.       0.      ]
 [1.762258 1.822119]]
log|det J| numerically: 0.6   s(z1) = 0.5 * z1 = 0.6
```

The numerical Jacobian matches the hand formula to six decimals, and `log|det J|` is 0.6, equal to `s(z_1)`. This is why coupling layers are used in flows: the log-determinant costs nothing beyond reading off the scale `s`, for differentiable functions s and t, because the Jacobian is triangular. Differentiability is needed for those partial derivatives to exist; the positive exponential scale then makes the Jacobian nonsingular. The main tutorial's [flows section](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#flows) states the general form: the log absolute determinant is the sum of the scale outputs.

### Problem 7 (hard: a determinant with letters)

Show that `det([[1, a, a²], [1, b, b²], [1, c, c²]]) = (b − a)(c − a)(c − b)`, and say when the matrix is singular.

**Worked solution.**

1. `row 2 ← row 2 − row 1` gives `(0, b − a, b² − a²)`. `row 3 ← row 3 − row 1` gives `(0, c − a, c² − a²)`. Neither changes the determinant. (Addition rule.)
2. Column 1 is now (1, 0, 0). Expand down column 1: only the first entry contributes, with cofactor `+det([[b − a, b² − a²], [c − a, c² − a²]])`.
3. That 2-by-2 determinant is `(b − a)(c² − a²) − (b² − a²)(c − a)`.
4. Factor the differences of squares (lesson 011): `c² − a² = (c − a)(c + a)` and `b² − a² = (b − a)(b + a)`.
5. Substitute: `(b − a)(c − a)(c + a) − (b − a)(b + a)(c − a)`.
6. Factor out `(b − a)(c − a)`: `(b − a)(c − a)[(c + a) − (b + a)]`.
7. Simplify the bracket: `c + a − b − a = c − b`.
8. Result: `(b − a)(c − a)(c − b)`.

The product is zero exactly when one factor is zero: when two of a, b, c are equal. Then two rows of the matrix are equal, which agrees with the alternating property (for rows).

Check with numbers: a = 1, b = 2, c = 4 gives `(1)(3)(2) = 6`; directly, the matrix is `[[1, 1, 1], [1, 2, 4], [1, 4, 16]]` and its six-term sum is `32 + 4 + 4 − 2 − 16 − 16 = 6`.

<!-- run:065-26 -->
```python
from fractions import Fraction

def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

def vandermonde(a, b, c):
    return [[1, a, a * a], [1, b, b * b], [1, c, c * c]]

for a, b, c in [(1, 2, 4), (-1, 3, 5), (Fraction(1, 2), 2, 2), (0, 1, -1)]:
    print(f"a, b, c = {a}, {b}, {c}: determinant {det3(vandermonde(a, b, c))}, formula {(b - a) * (c - a) * (c - b)}")
```
<!-- out:065-26 -->
```text
a, b, c = 1, 2, 4: determinant 6, formula 6
a, b, c = -1, 3, 5: determinant 48, formula 48
a, b, c = 1/2, 2, 2: determinant 0, formula 0
a, b, c = 0, 1, -1: determinant 2, formula 2
```

This matrix is the 3-by-3 **Vandermonde matrix**. It is the matrix of the linear system for the coefficients of a polynomial `q(x) = k_0 + k_1 x + k_2 x²` of degree at most two that passes through three given points with x-values a, b, c. A nonzero determinant means exactly one such polynomial exists. It is quadratic only when k_2 ≠ 0. For the points (0,0), (1,1), (2,2), the equations give `k_0 = 0`, `k_1 + k_2 = 1`, and `2k_1 + 4k_2 = 2`. Subtracting twice the second equation from the third gives `2k_2 = 0`, so `k_2 = 0`, `k_1 = 1`, and `q(x) = x`. Distinct x-values ensure uniqueness even when the degree is lower. If two x-values coincide, the matrix is singular: conflicting y-values give no solution, while matching y-values repeat a constraint and leave more than one solution. In machine learning terms: a model with three free coefficients fits three distinct inputs exactly, which is the smallest case of interpolation.

## Notebook

The companion notebook is [pq065_determinants_from_multilinearity.ipynb](../../../notebooks/prereq_steps/pq065_determinants_from_multilinearity.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the permutation whose inversions are counted, the two columns of a parallelogram, the 3-by-3 matrix whose determinant is computed three ways, the third column of the flat-box example, and the matrix of the change-of-variables demonstration. The notebook draws this lesson's figures live from your numbers, adds one plot that this page does not have (the determinant as a function of one entry, which is a straight line), and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq065_determinants_from_multilinearity.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The mathematics of this lesson (existence, uniqueness and the rules of the determinant) is proved in the lesson itself and rests on no external source; the sources below support the statements about machine learning practice and about the behaviour of Python and NumPy.

**Primary sources**

1. Danilo Jimenez Rezende and Shakir Mohamed, "Variational Inference with Normalizing Flows", arXiv:1505.05770 (submitted 21 May 2015; version 6 read), <https://arxiv.org/abs/1505.05770>, accessed 2026-12-08. Section 3.1 "Finite Flows", equation (5): the density of z' = f(z) is `q(z') = q(z) |det ∂f^(-1)/∂z'| = q(z) |det ∂f/∂z|^(-1)`; equation (7): `ln q_K(z_K) = ln q_0(z_0) − Σ_k ln|det ∂f_k/∂z_{k−1}|`; section 4: for general invertible layers the Jacobian determinant has a cost "that scales as O(LD^3), where D is the dimension of the hidden layers and L is the number of hidden layers used". Used in "Step by step: the product rule, and where log-determinants appear in machine learning".
2. NumPy Developers, "`numpy.linalg.det`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html>, accessed 2026-12-08. States: "The determinant is computed via LU factorization using the LAPACK routine `z/dgetrf`." Used in the parts on the permutation sum, on elimination and on the worked examples.
3. NumPy Developers, "`numpy.linalg.slogdet`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.slogdet.html>, accessed 2026-12-08. States that it computes "the sign and (natural) logarithm of the determinant", that "a call to `det` may overflow or underflow" for very small or very large determinants and that this routine "is more robust against such issues", and shows the example `np.linalg.det(np.eye(500) * 0.1)` giving `0.0`. Used in snippets 065-12, 065-16 and 065-22.
4. NumPy Developers, "`numpy.linalg.svd`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, accessed 2026-12-08. States that the singular values are returned "sorted in descending order" and that `compute_uv` controls "whether or not to compute u and vh in addition to s". Used in snippets 065-19 and 065-22.
5. Python Software Foundation, "`itertools` — Functions creating iterators for efficient looping", Python 3.13 documentation, <https://docs.python.org/3.13/library/itertools.html>, accessed 2026-12-08. For `permutations`: "The permutation tuples are emitted in lexicographic order according to the order of the input iterable" and "Elements are treated as unique based on their position, not on their value." Used in every snippet that loops over permutations.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator" and that a zero denominator raises `ZeroDivisionError`. Used in every exact snippet, and for the error shown in snippet 065-27.

7. NumPy Developers, "`numpy.ravel`", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.ravel.html>, accessed 2026-12-08 in this second review check. The default is `order='C'`, with "the last axis index changing fastest". Used in the explanation of snippet 065-22.
8. George Papamakarios, Eric Nalisnick, Danilo Jimenez Rezende, Shakir Mohamed and Balaji Lakshminarayanan, "Normalizing Flows for Probabilistic Modeling and Inference", Journal of Machine Learning Research 22(57):1–64, 2021, <https://www.jmlr.org/papers/volume22/19-1028/19-1028.pdf>, accessed 2026-12-08 in this second review check. Section 5.1 specifies a "differentiable invertible transformation with differentiable inverse" and gives the density rule in equation (91). Used for the added hypotheses and boundary case in the change-of-variables part.

**Secondary sources to expand with**

- "Lecture 8: Determinants and permutations", MA1111 Linear Algebra I, Michaelmas 2016 (lecture notes hosted by Larry Rolen, the notes the original text links), <https://math.vanderbilt.edu/rolenl/LinearAlgebraNotes8.pdf>: the same three characterizing properties stated for rows, the four-term swap argument, and the 2-by-2 and a 3-by-3 determinant derived from the properties alone.
- Gilbert Strang, MIT OpenCourseWare 18.06 Linear Algebra (Spring 2010), "Lecture 18: Properties of determinants", <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-18-properties-of-determinants/>: a full lecture that starts from three basic properties and derives the others, including the rule for det(AB).
- Grant Sanderson (3Blue1Brown), "The determinant", chapter 6 of the Essence of Linear Algebra series, <https://www.3blue1brown.com/lessons/determinant>: animations of the determinant as "the factor by which a linear transformation changes areas", of a negative determinant as a flip of orientation, and of determinant zero as space squished onto a line.
- George Papamakarios, Eric Nalisnick, Danilo Jimenez Rezende, Shakir Mohamed and Balaji Lakshminarayanan, "Normalizing Flows for Probabilistic Modeling and Inference", Journal of Machine Learning Research 22(57):1–64, 2021, <https://arxiv.org/abs/1912.02762>: a review of flows; read it after this lesson for how different architectures make the Jacobian determinant cheap.
- Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio, "Density estimation using Real NVP", <https://arxiv.org/abs/1605.08803>: the paper on real-valued non-volume preserving transformations, the family of coupling maps that Problem 6 works by hand.

**Unverified**

- Only the abstract page of Real NVP was opened, not its full text; it remains further reading. The flows review’s full text was opened for the second review check; the specific section now relied on is listed as primary source 8. The coupling-layer formula in Problem 6 is derived in the problem itself and matches the form given in the main tutorial's flows section.
- The original text's links to the Python 3.14 documentation were left as they are; the added text cites the 3.13 pages, which match the Python installed here.

[Earlier determinant lesson](../03_linear_algebra/026_determinants_and_eigenvalues.md) · [Next: complex roots and eigenvalues](066_complex_roots_factorization_and_eigenvalues.md) · [Course map](../../COURSE_MAP.md)
