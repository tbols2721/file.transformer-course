# 025 Vector spaces bases rank and nullspace

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. After each section there is a part named "Step by step". That part slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step left out, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output shown. Each snippet is a complete program: paste it into a new file, or into a Python prompt, and it runs.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

One note about tools. Lessons 021 to 024 used mostly plain Python lists; the step-by-step layers of lessons 023 and 024 showed a few NumPy lines. This layer also shows **NumPy** (a Python library for arrays of numbers) and **SymPy** (a Python library for exact symbolic mathematics). Each NumPy or SymPy line is explained where it first appears, so you do not need to know either library yet. Lessons 061 to 064 teach NumPy in full.

## Prerequisites

Complete lessons 021–024. You need vector arithmetic, matrix multiplication as a map, and elimination with pivot and free variables. The scalars in this lesson are real numbers. Complex vector spaces use analogous ideas but require attention to conjugation when inner products enter.

## Learning goals

Describe a subspace through closure. Distinguish a generating set from an independent set and a basis. Find bases for a column space and nullspace through elimination. Explain rank and nullity, and interpret why parameters may not be identifiable from observations.

## A vector space specifies allowed operations

A **real vector space** is a collection V with vector addition and multiplication by real scalars satisfying these rules. Addition is associative and commutative; there is a zero vector; each vector has an additive inverse. Scalar multiplication satisfies `a(bv)=(ab)v`, `1v=v`, `(a+b)v=av+bv`, and `a(u+v)=au+av`. Both operations produce elements still in V. These requirements allow the familiar algebra of vectors without requiring that a vector be a physical arrow.

The standard example is ℝⁿ, the set of ordered n-component real vectors with componentwise operations. Real m-by-n matrices also form a vector space under their componentwise operations. Polynomials of degree at most two form one: adding or scaling them does not introduce a higher power. Polynomials of degree exactly two do not, since subtraction can cancel their quadratic terms, and the zero polynomial is excluded.

A **subspace** S of a vector space is a subset that is itself a vector space under the inherited operations. It is enough to check that S contains zero and is closed under linear combinations: if u,v belong to S and a,b are real, then au+bv belongs to S. The remaining rules are inherited. The zero set `{0}` and the entire space are subspaces.

In ℝ² the line `y=2x` is a subspace: its vectors are `t(1,2)` for real t, and combining two such vectors gives another. The line `y=2x+1` is not: it lacks zero. The first quadrant also contains zero but is not closed under negative scaling. Checking one closure condition is insufficient.

### Step by step: what a vector space and a subspace are, and how to test for one

This section makes three moves. It lists the rules that define a vector space. It gives examples and one non-example. It gives a short test for a subspace. Each move is slowed down below.

#### The rules, one at a time

**Say it aloud.** Read each rule twice: once as symbols, once as meaning.

| Rule | Symbol by symbol | By meaning |
| --- | --- | --- |
| `u+v=v+u` | "u plus v equals v plus u" | "the order of an addition does not matter" (addition is **commutative**) |
| `(u+v)+w=u+(v+w)` | "u plus v, then plus w, equals u plus the sum of v and w" | "the grouping of an addition does not matter" (addition is **associative**) |
| `v+0=v` | "v plus the zero vector equals v" | "there is a vector that changes nothing when you add it" |
| `v+(−v)=0` | "v plus minus v equals the zero vector" | "every vector has an opposite that cancels it" (the **additive inverse**) |
| `a(bv)=(ab)v` | "a times the vector b v equals the number a b times v" | "scaling twice is the same as scaling once by the product" |
| `1v=v` | "one times v equals v" | "scaling by one changes nothing" |
| `(a+b)v=av+bv` | "a plus b, times v, equals a v plus b v" | "a sum of numbers distributes over one vector" |
| `a(u+v)=au+av` | "a times the sum u plus v equals a u plus a v" | "one number distributes over a sum of vectors" |

The last sentence of the definition, "both operations produce elements still in V", is called **closure**. Say it as "V is closed under addition and under scalar multiplication". Do not say "V is closed" alone: always say closed *under which operation*.

A **scalar** is a single number that multiplies a vector. In this lesson every scalar is a real number.

**How to think about it.** Ask these questions in this order.

1. *What kind of object is a vector space?* It is a set together with two operations. It is not one vector and it is not a list of vectors. ℝ² is a vector space; (1, 2) is one vector in it.
2. *What are the inputs and outputs of the two operations?* Addition takes two vectors and returns one vector. Scalar multiplication takes one number and one vector and returns one vector.
3. *What is fixed and what varies?* The set V and the two operations are fixed. The rules must hold for **every** choice of vectors u, v, w in V and **every** choice of real numbers a, b.
4. *What would break it?* One failure of one rule for one choice. A single counterexample is enough to show that a set is not a vector space.
5. *What is the smallest example?* The set `{0}` that holds only the zero vector. 0+0=0 and a·0=0, so both operations stay inside the set.
6. *What is it NOT saying?* It does not say that vectors are arrows or lists of numbers. Matrices of one fixed shape and polynomials of degree at most two also obey all eight rules, so they are vectors in this sense too.

**By hand, every step.** The original text says that polynomials of degree at most two form a vector space, and polynomials of degree exactly two do not. Check both claims with concrete polynomials.

Take p(x) = x² + x and q(x) = x² (both have degree exactly two).

1. Write the subtraction: p(x) − q(x) = (x² + x) − x². (definition of subtracting polynomials: subtract matching terms)
2. Group the x² terms: (x² − x²) + x. (commutative and associative laws of addition)
3. Subtract: 0 + x. (x² − x² = 0)
4. Drop the zero: x. (adding zero changes nothing)
5. Read the degree of the result: x has degree one, not two.

So the set "degree exactly two" is not closed under subtraction: two members went in and a non-member came out. Subtraction is not one of the two operations in the definition, so connect it to them. Subtracting q means adding (−1)q: p(x) − q(x) = p(x) + (−1)q(x). The scalar multiple (−1)q(x) = −x² still has degree exactly two, so it is in the set; scalar multiplication did not leave the set here. The addition p(x) + (−x²) = x did. So the set fails closure under *addition*, which is one of the stated rules. The set "degree at most two" has no such problem, because x has degree one and one is at most two. Check by a different route: a vector space must contain a zero vector. The zero polynomial has no x² term, so it is not in "degree exactly two". That set fails for a second, independent reason.

The original text also says that real m-by-n matrices form a vector space. Check closure for 2-by-2 matrices with numbers. A matrix is written here as a list of its rows.

1. Add entry by entry: [[1, 2], [3, 4]] + [[0, 1], [1, 0]] = [[1 + 0, 2 + 1], [3 + 1, 4 + 0]] = [[1, 3], [4, 4]]. (componentwise addition)
2. Scale entry by entry: 2 × [[1, 2], [3, 4]] = [[2, 4], [6, 8]]. (a scalar multiplies every entry)
3. Both results are again 2-by-2 matrices of real numbers. The operations stayed inside the set.
4. The zero vector of this space is the zero matrix [[0, 0], [0, 0]]: adding it changes nothing.

So "vector" in this lesson means "member of a vector space". A 2-by-2 matrix is a vector of the space of 2-by-2 matrices, even though it is not a column of numbers.

#### The subspace test

The original text gives this test: S is a subspace when S contains zero and `au+bv` belongs to S whenever u and v belong to S and a and b are real.

**Say it aloud.** `au+bv ∈ S` is read symbol by symbol as "a u plus b v is an element of S". By meaning: "any weighted sum of two members of S is again a member of S". The symbol `∈` is read "is in" or "is an element of" or "belongs to". An expression of the form au+bv is called a **linear combination** of u and v; the next section defines that term for any number of vectors.

**How to think about it.** A subspace test is a test of a *set*, so first write down what membership means: the exact condition a vector must satisfy to be in the set. Then run two checks.

- Check 1 (zero): does the zero vector satisfy the membership condition?
- Check 2 (closure): take two *general* members, written with letters, form au+bv, and test whether the result satisfies the membership condition.

To show a set **is** a subspace you need letters, because the claim is about every member. To show a set **is not** a subspace you need only one counterexample with numbers.

**A correction to the text above.** The original text says that once S contains zero and is closed under linear combinations, "the remaining rules are inherited". Seven of the eight rules are equations about vectors of V: the commutative and associative laws, `v+0=v`, and the four scalar rules. An equation that holds for every vector of V holds in particular for every vector of S, so those seven are inherited (`v+0=v` once zero is known to be in S). The eighth rule is different: it says that an additive inverse **exists**, and for S it must exist *inside S*. That is not inherited. The first quadrant of ℝ² is a subset that contains zero and obeys all seven equations, yet (2, 3) is in it and its inverse (−2, −3) is not. What puts −v inside S is the closure condition itself, with a = −1 and b = 0. The working, one rule per step:

1. 0v = (0 + 0)v = 0v + 0v. (the number 0 equals 0 + 0; the rule `(a+b)v=av+bv`)
2. Add the inverse −(0v) to both sides: 0 = 0v. (inverse in V, associative law, `v+0=v`)
3. v + (−1)v = 1v + (−1)v. (the rule `1v=v`)
4. = (1 + (−1))v = 0v = 0. (the rule `(a+b)v=av+bv`, then step 2)
5. So (−1)v cancels v. A vector has only one inverse: if w and w′ both cancel v, then w = w + (v + w′) = (w + v) + w′ = w′. So (−1)v **is** −v.
6. Take u = v, a = −1, b = 0 in the closure condition: (−1)v + 0v = −v + 0 = −v belongs to S.

So the test in the original text is correct; only its reason for the inverse rule needed the closure condition, with a negative scalar.

**By hand, every step.** *Claim 1: the line y = 2x is a subspace of ℝ².* Membership condition: a point (x, y) is in the set exactly when its second component equals twice its first.

First with numbers. Take u = (1, 2) and v = (3, 6), a = 2, b = −1.

1. u is in the set: 2 = 2 × 1. v is in the set: 6 = 2 × 3. (membership condition)
2. Scale u: 2u = (2 × 1, 2 × 2) = (2, 4). (a scalar multiplies every component)
3. Scale v: (−1)v = (−1 × 3, −1 × 6) = (−3, −6). (same rule)
4. Add: (2, 4) + (−3, −6) = (2 − 3, 4 − 6) = (−1, −2). (add matching components)
5. Test the result: is −2 equal to 2 × (−1)? Yes, −2 = −2. The result is in the set.

Now with letters, which covers every case at once. A general member has the form (s, 2s) for some real s. Take u = (s, 2s) and v = (t, 2t).

1. Zero check: (0, 0) has second component 0 and twice the first component is 2 × 0 = 0. Zero is in the set.
2. Scale u: au = (as, 2as). (a scalar multiplies every component)
3. Scale v: bv = (bt, 2bt). (same rule)
4. Add: au + bv = (as + bt, 2as + 2bt). (add matching components)
5. Factor the second component: 2as + 2bt = 2(as + bt). (distributive law)
6. Compare: the second component is twice the first component, as + bt. So au + bv is in the set.

Both checks pass for every s, t, a, b, so the line y = 2x is a subspace.

*Claim 2: the line y = 2x + 1 is not a subspace.*

1. Zero check: for (0, 0), is 0 equal to 2 × 0 + 1 = 1? No. The set does not contain zero, so it is not a subspace. One failed check is enough.
2. A second route to the same answer: u = (0, 1) and v = (1, 3) are both in the set (1 = 2 × 0 + 1 and 3 = 2 × 1 + 1). Their sum is (0 + 1, 1 + 3) = (1, 4). The set would need 2 × 1 + 1 = 3 as the second component, and 4 ≠ 3. The sum left the set.

**In Python, line by line.** This is plain Python (no libraries). A point is a tuple of two numbers.

<!-- run:025-01 -->
```python
def on_line(p):
    """True when the point p = (x, y) satisfies y = 2x."""
    x, y = p
    return y == 2 * x

def on_shifted_line(p):
    """True when the point p = (x, y) satisfies y = 2x + 1."""
    x, y = p
    return y == 2 * x + 1

def combine(a, u, b, v):
    """The linear combination a*u + b*v, one component at a time."""
    return (a * u[0] + b * v[0], a * u[1] + b * v[1])

u = (1, 2)
v = (3, 6)
print("y = 2x")
print("  zero in the set:", on_line((0, 0)))
print("  u in the set:", on_line(u), "  v in the set:", on_line(v))
for a, b in [(2, -1), (0, 0), (-3, 5), (7, 7)]:
    w = combine(a, u, b, v)
    print(f"  a={a:>2} b={b:>2}  a*u+b*v = {w}  in the set: {on_line(w)}")

u = (0, 1)
v = (1, 3)
print("y = 2x + 1")
print("  zero in the set:", on_shifted_line((0, 0)))
print("  u in the set:", on_shifted_line(u), "  v in the set:", on_shifted_line(v))
w = combine(1, u, 1, v)
print("  u + v =", w, " in the set:", on_shifted_line(w))
```
<!-- out:025-01 -->
```text
y = 2x
  zero in the set: True
  u in the set: True   v in the set: True
  a= 2 b=-1  a*u+b*v = (-1, -2)  in the set: True
  a= 0 b= 0  a*u+b*v = (0, 0)  in the set: True
  a=-3 b= 5  a*u+b*v = (12, 24)  in the set: True
  a= 7 b= 7  a*u+b*v = (28, 56)  in the set: True
y = 2x + 1
  zero in the set: False
  u in the set: True   v in the set: True
  u + v = (1, 4)  in the set: False
```

- `def on_line(p):` defines a function named `on_line` with one input, the point `p`. Say: "define on-line of p".
- `x, y = p` unpacks the tuple: `x` holds the first component and `y` holds the second. Say: "x and y are the two components of p".
- `return y == 2 * x` compares (two equals signs compare; one equals sign assigns) and hands back `True` or `False`. Say: "return whether y equals two times x". This line *is* the membership condition.
- `combine(a, u, b, v)` builds a new tuple. Its first entry is `a * u[0] + b * v[0]`: a times the first component of u plus b times the first component of v. Python counts positions from zero, so `u[0]` is the first component and `u[1]` is the second.
- `for a, b in [(2, -1), (0, 0), (-3, 5), (7, 7)]:` runs the indented lines four times. On the first pass `a` is 2 and `b` is −1; this is the by-hand example, and the output line shows (−1, −2).
- `f"... {w} ..."` is a formatted string: the value of each name inside braces is placed into the text. `{a:>2}` pads `a` to two characters so that the columns line up.
- In the second half, `combine(1, u, 1, v)` is the plain sum u + v. The last output line reports `False`: the sum (1, 4) is not on the shifted line.

What this program does not do: four pairs (a, b) are four cases, not all cases. The program supports the claim; the algebra with letters proves it.

**Picture.**

![Three panels of the plane. Left: the line y equals 2x through the origin with vectors u, v and 2u minus v all on it. Middle: the line y equals 2x plus 1 missing the origin, with u plus v off the line. Right: the shaded first quadrant containing u, with minus u outside it.](../../figures/025_subspace_or_not.png)

Look first at the black dot or red cross at the origin of each panel: it shows whether zero is in the set. Then look at the arrows. Solid green and dashed orange arrows are members u and v; the dotted red arrow is a combination of them. The horizontal axis is the first component x and the vertical axis is the second component y. In the left panel the combination stays on the blue line. In the middle panel the set misses the origin and the sum u + v lands off the line. In the right panel the shaded set contains the origin and contains u, yet (−1)u lands outside. Conclude: a subspace has to pass every check, and each of the two failures breaks a different check.

**Common mistake.** The wrong move is to stop after checking that zero is in the set, or after checking sums only. The first quadrant (all points with x ≥ 0 and y ≥ 0) passes both of those weak checks and is still not a subspace.

<!-- run:025-02 -->
```python
def in_first_quadrant(p):
    """True when both components of p are zero or positive."""
    return p[0] >= 0 and p[1] >= 0

points = [(0, 0), (2, 3), (1, 5), (4, 0)]

weak = in_first_quadrant((0, 0)) and all(
    in_first_quadrant((p[0] + q[0], p[1] + q[1])) for p in points for q in points)
print("weak test (zero, and sums of members):", weak)

scalars = [-1, 0, 2]
failures = [(c, p) for c in scalars for p in points
            if not in_first_quadrant((c * p[0], c * p[1]))]
print("scalings c*p that leave the set, as (c, p):", failures)
```
<!-- out:025-02 -->
```text
weak test (zero, and sums of members): True
scalings c*p that leave the set, as (c, p): [(-1, (2, 3)), (-1, (1, 5)), (-1, (4, 0))]
```

New Python in this snippet, line by line:

- `p[0] >= 0 and p[1] >= 0` is `True` only when both comparisons are `True`. Say: "p zero is at least zero and p one is at least zero".
- `(p[0] + q[0], p[1] + q[1]) for p in points for q in points` is a **generator expression** with two `for` parts. Read the `for` parts from left to right as nested loops: for each p in `points`, run through every q in `points`. With four points that is 4 × 4 = 16 pairs, starting (0, 0) with (0, 0), then (0, 0) with (2, 3), and ending (4, 0) with (4, 0). For each pair it produces the sum p + q and tests it with `in_first_quadrant`.
- `all(...)` returns `True` when every test it receives is `True`, and `False` as soon as one is `False`. Say: "all of the sums are in the first quadrant".
- `weak = in_first_quadrant((0, 0)) and all(...)` combines the zero check with the sums check.
- `failures = [(c, p) for c in scalars for p in points if not ...]` is a **list comprehension** (the same pattern inside square brackets, which builds a list) with the same two nested `for` parts and a filter: it keeps the pair (c, p) only when c·p is *not* in the first quadrant. Three scalars times four points is 12 pairs tested.

The weak test prints `True`, which would lead you to the wrong answer "subspace". The second test tries scalars too, and finds three failures, all with the scalar −1. How to notice: your test never used a negative scalar. The repair: test `au+bv` with a and b free to be *any* real numbers, negative ones included. In the by-hand method this happens by itself when a and b are letters.

**Why a researcher cares.** Machine learning stores data and parameters as vectors, and many arguments begin with "this set of vectors is a subspace, so I can add and scale freely inside it". The claim is false for sets that look similar. One example you will meet: the set of probability vectors (entries zero or positive that sum to one) is not a subspace, because it does not contain the zero vector, and twice a probability vector sums to two. So "the average of two probability vectors is a probability vector" is true, while "any linear combination of probability vectors is a probability vector" is false. The main tutorial uses subspaces when it describes what an attention head reads and writes: see section 17.7 of [Chapter 17: linear algebra, deeper](../../../tutorial/17_linear_algebra_deeper.md).

## Span is everything a set can generate

A **linear combination** of v₁,...,v_k is `c₁v₁+...+c_kv_k` with real coefficients c_i. Their **span** is the set of all such combinations. It is a subspace: choosing all coefficients zero gives zero; adding and scaling combinations combines their coefficients. The span of no vectors is defined as `{0}`, the space containing only the empty sum.

For v₁=(1,0,1) and v₂=(0,1,1), a combination is `(a,b,a+b)`. Their span is the plane `z=x+y` through the origin in ℝ³. The vector (2,−1,1) belongs, using a=2,b=−1. The vector (2,−1,0) does not, because its third coordinate fails the required relation. A plane in three-dimensional space can be a two-dimensional subspace; ambient dimension and subspace dimension differ.

Columns of a matrix A generate its **column space**, denoted col(A). If A is m-by-n, this space is a subspace of ℝᵐ because Ax is an m-component linear combination of columns. The system Ax=b is consistent exactly when b belongs to col(A). This is a statement about which outputs A can produce.

### Step by step: linear combinations, span and column space

#### Linear combination and span

**Say it aloud.** `c₁v₁+...+c_kv_k` is read symbol by symbol as "c one v one, plus, and so on, plus c k v k". By meaning: "scale each of the k vectors by its own number, then add the results". The numbers c₁, ..., c_k are the **coefficients**. The three dots mean "continue the same pattern"; k is how many vectors there are.

`span{v₁, ..., v_k}` is read "the span of v one through v k". By meaning: "the set of every vector you can reach by a linear combination of these vectors, using every possible choice of coefficients".

How not to say it: do not say "the span is v₁ and v₂". A span is the set of all combinations, not a list of its generators. If at least one generator is nonzero, the span is infinite: distinct real multiples of that vector are distinct vectors. If both generators are zero, every combination is a·0 + b·0 = 0, so their span is the one-element set `{0}`.

**How to think about it.**

1. *What kind of object?* A linear combination is one vector. A span is a set of vectors (and, by the argument in the original text, a subspace).
2. *What is fixed and what varies?* The vectors v₁, ..., v_k are fixed. The coefficients vary over all real numbers.
3. *What question does a span answer?* "Which vectors can I build from these parts?" Membership in a span is a question about whether an equation has a solution: w is in the span exactly when there are coefficients with c₁v₁+...+c_kv_k = w.
4. *Smallest examples.* The span of one nonzero vector is the line through zero in its direction. The span of no vectors is `{0}`: with nothing to add, the empty sum is defined as zero.
5. *What is it NOT saying?* It does not say that the coefficients are unique, and it does not say that all k vectors are needed. Those are the subjects of the next section.

**By hand, every step.** Take v₁ = (1, 0, 1) and v₂ = (0, 1, 1). First compute a general combination a·v₁ + b·v₂.

1. Scale v₁ by a: a(1, 0, 1) = (a×1, a×0, a×1) = (a, 0, a). (a scalar multiplies every component)
2. Scale v₂ by b: b(0, 1, 1) = (b×0, b×1, b×1) = (0, b, b). (same rule)
3. Add matching components: (a + 0, 0 + b, a + b) = (a, b, a + b). (vector addition)

Read the result: the first component is a, the second is b, and the third is forced to be their sum. So a vector (x, y, z) is in the span exactly when z = x + y. That is the equation of a plane through the origin.

The original paragraph ends with two words that this lesson defines only later, in the section on dimension. For now read them this way: the **ambient dimension** here is 3, the number of components each vector has; the **subspace dimension** is 2, the number of free coefficients (a and b) needed to reach every point of the plane. The section "Dimension counts independent directions" makes both precise.

*Is w = (2, −1, 1) in the span?* We need numbers a and b with (a, b, a + b) = (2, −1, 1).

1. Match first components: a = 2.
2. Match second components: b = −1.
3. Both coefficients are now decided. Test the third component: a + b = 2 + (−1) = 1. The third component of w is 1. They agree.
4. Conclusion: w = 2v₁ + (−1)v₂, so w is in the span.
5. Check by a different route, computing the combination directly: 2(1, 0, 1) + (−1)(0, 1, 1) = (2, 0, 2) + (0, −1, −1) = (2, −1, 1). This is w.

*Is w = (2, −1, 0) in the span?*

1. Match first components: a = 2.
2. Match second components: b = −1.
3. Test the third component: a + b = 1, and the third component of w is 0. Since 1 ≠ 0, no choice of a and b works.
4. Conclusion: w is not in the span.

Notice the method: two of the three equations decided the coefficients, and the third equation was a test that could pass or fail. That leftover test is why the span is a plane and not all of ℝ³.

*Why a span is a subspace, in steps.* The original text gives this proof in one sentence. Here it is for two vectors; the same steps work for k vectors. Let S = span{v₁, v₂}.

1. Zero check: 0·v₁ + 0·v₂ = 0 + 0 = 0. The zero vector is a combination, so it is in S.
2. Take two members of S: u = c₁v₁ + c₂v₂ and w = d₁v₁ + d₂v₂. (definition of span: each member is some combination)
3. Form a·u + b·w = a(c₁v₁ + c₂v₂) + b(d₁v₁ + d₂v₂). (substitute)
4. Distribute a and b: a·c₁v₁ + a·c₂v₂ + b·d₁v₁ + b·d₂v₂. (the rules `a(u+v)=au+av` and `a(bv)=(ab)v`)
5. Regroup by vector: (a·c₁ + b·d₁)v₁ + (a·c₂ + b·d₂)v₂. (commutative law, then the rule `(a+b)v=av+bv`)
6. This is a combination of v₁ and v₂, with coefficients a·c₁ + b·d₁ and a·c₂ + b·d₂. So a·u + b·w is in S.

Check with numbers: u = 2v₁ − v₂ = (2, −1, 1) and w = v₁ + v₂ = (1, 1, 2), a = 3, b = 1. Then 3u + w = (6 + 1, −3 + 1, 3 + 2) = (7, −2, 5). The new coefficients are 3×2 + 1×1 = 7 and 3×(−1) + 1×1 = −2, and 7v₁ − 2v₂ = (7, −2, 7 − 2) = (7, −2, 5). The two routes agree.

**In Python, line by line.** Plain Python first.

<!-- run:025-03 -->
```python
v1 = (1, 0, 1)
v2 = (0, 1, 1)

def combination(a, b):
    """a*v1 + b*v2, component by component."""
    return tuple(a * p + b * q for p, q in zip(v1, v2))

def in_span(w):
    """Is w = a*v1 + b*v2 for some a, b?  Returns (answer, a, b)."""
    a = w[0]            # first components:  a*1 + b*0 must equal w[0]
    b = w[1]            # second components: a*0 + b*1 must equal w[1]
    return combination(a, b) == tuple(w), a, b

print("2*v1 + (-1)*v2 =", combination(2, -1))
for w in [(2, -1, 1), (2, -1, 0), (0, 0, 0), (5, 7, 12)]:
    answer, a, b = in_span(w)
    print(w, "in the span:", answer, " using a =", a, "b =", b)
```
<!-- out:025-03 -->
```text
2*v1 + (-1)*v2 = (2, -1, 1)
(2, -1, 1) in the span: True  using a = 2 b = -1
(2, -1, 0) in the span: False  using a = 2 b = -1
(0, 0, 0) in the span: True  using a = 0 b = 0
(5, 7, 12) in the span: True  using a = 5 b = 7
```

- `v1 = (1, 0, 1)` binds the name `v1` to a tuple of three numbers. Say: "v one is the vector one, zero, one".
- `zip(v1, v2)` pairs matching components: it yields (1, 0), then (0, 1), then (1, 1). Say: "zip v one with v two".
- `a * p + b * q for p, q in zip(v1, v2)` computes one component of the combination for each pair. `tuple(...)` collects the three results. With a = 2 and b = −1 the three results are 2×1 + (−1)×0 = 2, then 2×0 + (−1)×1 = −1, then 2×1 + (−1)×1 = 1.
- Inside `in_span`, `a = w[0]` and `b = w[1]` are steps 1 and 2 of the by-hand method. They are correct for these two vectors only, because v₁ has first two components (1, 0) and v₂ has (0, 1).
- `combination(a, b) == tuple(w)` is step 3: build the combination and compare all three components with w. The function returns three things: the answer and the two coefficients it tried.
- `answer, a, b = in_span(w)` unpacks those three returned values.
- Read the output: (2, −1, 0) is the only one of the four that is not in the span. (5, 7, 12) is in the span because 12 = 5 + 7.

#### Column space

**Say it aloud.** `col(A)` is read "the column space of A". By meaning: "the set of every output A x that the matrix A can produce". `Ax=b is consistent exactly when b∈col(A)` is read "the system A x equals b has at least one solution exactly when b belongs to the column space of A". "Consistent" means "has at least one solution" (lesson 024). "Exactly when" means both directions hold: if b is in col(A) then there is a solution, and if there is a solution then b is in col(A).

**How to think about it.** Lesson 023 showed that Ax is a combination of the columns of A, with the entries of x as coefficients. So "which b can Ax equal?" and "which b is a combination of the columns?" are the same question. Count shapes: if A has m rows and n columns, then x has n entries (one coefficient per column) and Ax has m entries (each column has m entries). So col(A) lives in ℝᵐ, the output space. It is a statement about outputs, not about inputs.

**By hand, every step.** Put v₁ and v₂ side by side as the columns of a 3-by-2 matrix, and multiply by x = (2, −1).

```text
A = [1 0]        x = [ 2]
    [0 1]            [−1]
    [1 1]
```

1. Row one of A times x: 1×2 + 0×(−1) = 2. (row-times-vector rule from lesson 023)
2. Row two of A times x: 0×2 + 1×(−1) = −1.
3. Row three of A times x: 1×2 + 1×(−1) = 1.
4. So Ax = (2, −1, 1).
5. The column view gives the same vector: 2 × (column one) + (−1) × (column two) = 2(1, 0, 1) + (−1)(0, 1, 1) = (2, −1, 1).

The two views agree, and the result is the vector w from above. So Ax = (2, −1, 1) is consistent, with solution x = (2, −1), and Ax = (2, −1, 0) is inconsistent.

**In Python, line by line.** Now the same product in NumPy. This is the first NumPy snippet of the lesson, so every line is explained.

<!-- run:025-04 -->
```python
import numpy as np

A = np.array([[1, 0],
              [0, 1],
              [1, 1]])
x = np.array([2, -1])
print("shape of A:", A.shape, "  shape of x:", x.shape)
print("A @ x              =", A @ x)
print("column 0 of A      =", A[:, 0])
print("column 1 of A      =", A[:, 1])
print("2*col0 + (-1)*col1 =", 2 * A[:, 0] + (-1) * A[:, 1])
```
<!-- out:025-04 -->
```text
shape of A: (3, 2)   shape of x: (2,)
A @ x              = [ 2 -1  1]
column 0 of A      = [1 0 1]
column 1 of A      = [0 1 1]
2*col0 + (-1)*col1 = [ 2 -1  1]
```

- `import numpy as np` loads the NumPy library and gives it the short name `np`. Say: "import numpy as n p".
- `np.array([[1, 0], [0, 1], [1, 1]])` builds an **array** from a list of three rows. Each inner list is one row of the matrix. The name `A` now holds a 3-by-2 array.
- `A.shape` is the tuple `(3, 2)`: three rows, two columns. `x.shape` is `(2,)`: a one-dimensional array with two entries. The comma in `(2,)` marks a tuple with one entry.
- `A @ x` is the matrix-vector product. The `@` operator is NumPy's matrix multiplication. Say: "A at x" or "A times x". It needs the number of columns of A (two) to equal the length of x (two); the result has one entry per row of A (three).
- `A[:, 0]` selects a column: the colon means "every row" and the 0 means "column number zero", which is the first column. Say: "all rows, column zero".
- `2 * A[:, 0] + (-1) * A[:, 1]` scales each column and adds, component by component. NumPy does the arithmetic on whole arrays, so no loop is written.
- Read the output: `A @ x` and the combination of columns print the same array, `[ 2 -1  1]`. NumPy prints arrays with spaces and no commas.

**Picture.**

![A three-dimensional plot of the plane z equals x plus y through the origin, with arrows for v one and v two lying in the plane, the point (2, minus 1, 1) on the plane and the point (2, minus 1, 0) directly below it, off the plane.](../../figures/025_span_plane.png)

Look first at the two arrows from the origin: green is v₁ = (1, 0, 1) and orange is v₂ = (0, 1, 1). The three axes are the three components x, y and z. The tinted sheet is their span, the plane z = x + y. The round green marker is (2, −1, 1); it lies in the sheet. The red cross is (2, −1, 0); the dashed red segment shows that it sits one unit below the sheet. Conclude: two vectors in three-dimensional space span at most a plane, so most vectors of ℝ³ are not reachable from them.

**Common mistake.** The wrong move is to decide span membership from the first components only. For w = (2, −1, 0), steps 1 and 2 of the method find a = 2 and b = −1 without complaint. If you stop there you report "in the span, with coefficients 2 and −1". The output of snippet 025-03 shows the correct answer, `False`, because the function compares all three components. How to notice: count equations and unknowns. Here there are three equations (one per component) and two unknowns (a and b). Every equation must hold. The repair: after solving for the coefficients, always rebuild the combination and compare it with the target in every component.

## Independence rules out redundant descriptions

Vectors v₁,...,v_k are **linearly independent** when the equation `Σ c_i v_i=0` requires every c_i=0. Otherwise they are **dependent**: a nonzero choice of coefficients gives zero. If one coefficient c_j is nonzero, rearranging expresses v_j as a combination of the others. Dependence therefore means at least one vector is redundant for spanning the same space.

The plane vectors above are independent: `a(1,0,1)+b(0,1,1)=0` forces a=0 from the first coordinate and b=0 from the second. Adding v₃=(1,1,2) creates dependence because `v₁+v₂−v₃=0`. The zero vector cannot occur in an independent list: coefficient one on that vector alone already gives zero.

A **basis** both spans the space and is independent. Spanning provides existence of a coordinate representation; independence provides uniqueness. If `Σ a_i v_i=Σ b_i v_i`, subtraction gives `Σ(a_i−b_i)v_i=0`, and independence implies a_i=b_i for every i. A basis lets you replace an abstract vector by its unique coordinate list.

For the plane basis above, the coordinate list of (2,−1,1) is (2,−1). Those are two basis coefficients, not the original three ambient components. In ℝ², the standard basis is e₁=(1,0),e₂=(0,1). A different basis p=(1,1),q=(1,−1) represents (4,2) as 3p+q, with coordinates (3,1).

### Step by step: independence, dependence, basis and coordinates

#### Linear independence

**Say it aloud.** `Σ c_i v_i = 0 requires every c_i = 0` is read symbol by symbol as "the sum over i of c i times v i equals the zero vector requires every c i to equal zero". By meaning: "the only way to combine these vectors and get the zero vector is to use coefficient zero on every one of them".

Notice the two different zeros. In `Σ c_i v_i = 0` the right side is the zero **vector**. In `c_i = 0` the right side is the **number** zero.

How not to say it: "the vectors are independent when their combination is zero". The combination with all coefficients zero is *always* zero, for any vectors. Independence says there is *no other* way.

**How to think about it.**

1. *What kind of object is "independent"?* It is a property of a **list** of vectors, taken together. It is not a property of one vector alone, and it is not a relation between two of them at a time.
2. *What is the test?* Write the equation c₁v₁ + ... + c_kv_k = 0 with the coefficients as unknowns and solve it. If the only solution is "all zero", the list is independent. If there is any other solution, the list is dependent.
3. *What does dependence give you?* A relation with some nonzero coefficient c_j. Move every other term to the other side and divide by c_j: now v_j is written as a combination of the others. So v_j adds nothing to the span.
4. *Smallest examples.* A list of one vector is independent exactly when that vector is not zero. A list of two vectors is dependent exactly when one is a multiple of the other.
5. *What is it NOT saying?* For three or more vectors, "no vector is a multiple of another" is not enough. The common mistake below shows this.

**By hand, every step.** *Claim: v₁ = (1, 0, 1) and v₂ = (0, 1, 1) are independent.* Suppose a·v₁ + b·v₂ = 0. We must show that a = 0 and b = 0.

1. Compute the left side: a(1, 0, 1) + b(0, 1, 1) = (a, b, a + b). (computed in the section on span)
2. Set it equal to the zero vector: (a, b, a + b) = (0, 0, 0).
3. Two vectors are equal exactly when all matching components are equal. First components: a = 0.
4. Second components: b = 0.
5. Third components: a + b = 0 + 0 = 0. This holds and adds no new information.
6. Conclusion: the only solution is a = 0, b = 0. The list is independent.

*Claim: v₁, v₂ and v₃ = (1, 1, 2) are dependent.* We need coefficients, not all zero, that give the zero vector. Try 1, 1, −1.

1. First components: 1×1 + 1×0 + (−1)×1 = 1 + 0 − 1 = 0.
2. Second components: 1×0 + 1×1 + (−1)×1 = 0 + 1 − 1 = 0.
3. Third components: 1×1 + 1×1 + (−1)×2 = 1 + 1 − 2 = 0.
4. So v₁ + v₂ − v₃ = (0, 0, 0), with coefficients 1, 1, −1 that are not all zero. The list is dependent.
5. Rearrange: add v₃ to both sides to get v₁ + v₂ = v₃. The vector v₃ is a combination of the other two, so it is redundant for the span.
6. Check by a different route: v₁ + v₂ = (1 + 0, 0 + 1, 1 + 1) = (1, 1, 2), which is v₃.

How would you find the coefficients 1, 1, −1 if nobody gave them to you? Solve the system by elimination (lesson 024). The section on dimension below does this with row reduction, and the free variable hands you the relation.

*Claim: a list that contains the zero vector is dependent.* Take the list (v, 0) for any vector v. Use coefficient 0 on v and coefficient 1 on the zero vector: 0·v + 1·0 = 0 + 0 = 0. The coefficient 1 is not zero, so this is a nonzero choice that gives zero.

**Common mistake.** The wrong move: "no vector in the list is a multiple of another, so the list is independent". Run the pairwise test on v₁, v₂, v₃.

<!-- run:025-05 -->
```python
v1, v2, v3 = (1, 0, 1), (0, 1, 1), (1, 1, 2)

def is_multiple(u, v):
    """True when one of u, v is a number times the other (all cross-multiplications agree)."""
    return all(u[i] * v[j] == u[j] * v[i] for i in range(3) for j in range(3))

for name, u, v in [("v1, v2", v1, v2), ("v1, v3", v1, v3), ("v2, v3", v2, v3)]:
    print(name, ": one is a multiple of the other:", is_multiple(u, v))

relation = tuple(1 * a + 1 * b + (-1) * c for a, b, c in zip(v1, v2, v3))
print("1*v1 + 1*v2 + (-1)*v3 =", relation)
```
<!-- out:025-05 -->
```text
v1, v2 : one is a multiple of the other: False
v1, v3 : one is a multiple of the other: False
v2, v3 : one is a multiple of the other: False
1*v1 + 1*v2 + (-1)*v3 = (0, 0, 0)
```

All three pairwise tests print `False`: no vector is a multiple of another. Yet the last line prints the zero vector with coefficients 1, 1, −1, so the list is dependent. How to notice: the pairwise test never combines all three vectors at once. The repair: test the whole list with the equation c₁v₁ + c₂v₂ + c₃v₃ = 0.

A note on `is_multiple`: at least one of two vectors u and v is a multiple of the other exactly when `u[i]*v[j]` equals `u[j]*v[i]` for every pair of positions i, j. Comparing `u[i]*v[j]` with `u[j]*v[i]` is called **cross-multiplication**. It is the same move as checking a/b = c/d by testing a·d = b·c, which lesson 004 calls the "cross-product test" for fractions. It is not the "cross product" of two 3-component vectors, which is a different operation that returns a vector. For u = (1, 2, 3) and v = (2, 4, 6): 1×4 = 2×2, 1×6 = 3×2, 2×6 = 3×4. This avoids division, so it also works when a component is zero. Say "at least one is a multiple of the other", not "they are multiples of each other": for u = (0, 0, 0) and v = (1, 0, 0) every cross-multiplication is 0 = 0 and u = 0·v, but no number c gives c·u = v. The pair is still dependent (1·u + 0·v = 0), so the test answers the dependence question correctly.

#### Basis and unique coordinates

**Say it aloud.** "A basis of V" is read by meaning as "a list of vectors in V that is independent and spans V". The plural of basis is **bases**, said "BAY-seez". "The coordinates of x relative to the basis p, q" means "the coefficients that build x from p and q".

**How to think about it.** A basis has two jobs, and each property does one job.

- *Spanning* gives **existence**: every vector of the space has at least one list of coefficients.
- *Independence* gives **uniqueness**: no vector has two different lists of coefficients.

Together: every vector has exactly one coordinate list. This is what lets you replace a vector by a list of numbers. Also ask: *coordinates relative to which basis?* The same vector has different coordinate lists in different bases. A coordinate list with no basis named is ambiguous.

**By hand, every step.** *The uniqueness proof, slowed down.*

To show: if v₁, ..., v_k are independent and `Σ a_i v_i = Σ b_i v_i`, then a_i = b_i for every i.

What may be assumed: independence of the list, and the vector space rules.

1. Start from the assumption: a₁v₁ + ... + a_kv_k = b₁v₁ + ... + b_kv_k.
2. Subtract the right side from both sides: (a₁v₁ + ... + a_kv_k) − (b₁v₁ + ... + b_kv_k) = 0. (subtracting the same vector from both sides keeps an equality)
3. Regroup so that the two terms with the same vector sit together: (a₁v₁ − b₁v₁) + ... + (a_kv_k − b_kv_k) = 0. (commutative and associative laws of addition)
4. Factor each group: (a₁ − b₁)v₁ + ... + (a_k − b_k)v_k = 0. (the rule `(a+b)v=av+bv`, used with b replaced by −b)
5. This is a linear combination of the list that equals zero. Independence says every coefficient is zero: a_i − b_i = 0 for every i. **This is the only step that uses independence.**
6. Add b_i to both sides: a_i = b_i for every i.

Drop the hypothesis and the conclusion fails: with the dependent list v₁, v₂, v₃ above, the vector v₃ = (1, 1, 2) has coefficient list (0, 0, 1) and also (1, 1, 0). Two different lists, one vector.

*Coordinates of x = (4, 2) relative to p = (1, 1), q = (1, −1).* We need numbers u and v with u·p + v·q = x.

1. Compute the left side: u(1, 1) + v(1, −1) = (u + v, u − v). (scale, then add matching components)
2. Match first components: u + v = 4.
3. Match second components: u − v = 2.
4. Add the two equations: (u + v) + (u − v) = 4 + 2, so 2u = 6. (adding equal quantities to equal quantities)
5. Divide both sides by the nonzero number 2: u = 3.
6. Substitute u = 3 into u + v = 4: 3 + v = 4, so v = 1. (subtract 3 from both sides)
7. The coordinate list relative to (p, q) is (3, 1).
8. Check by a different route, building the vector: 3(1, 1) + 1(1, −1) = (3, 3) + (1, −1) = (4, 2). This is x.

Relative to the standard basis e₁ = (1, 0), e₂ = (0, 1), the same x has coordinate list (4, 2), because x = 4e₁ + 2e₂. The vector did not change; the description did.

*Coordinates inside a subspace.* The plane z = x + y has the basis (v₁, v₂) with v₁ = (1, 0, 1), v₂ = (0, 1, 1). The section on span found (2, −1, 1) = 2v₁ + (−1)v₂. So the coordinate list of (2, −1, 1) relative to (v₁, v₂) is (2, −1). Count the numbers: the vector has three components, because it lives in ℝ³. Its coordinate list has two entries, because the plane has a basis of two vectors. Do not confuse the two lists: (2, −1, 1) says where the vector is in ℝ³; (2, −1) says how to build it from v₁ and v₂.

**In Python, line by line.** The first half is plain Python with exact fractions. The second half asks NumPy to solve the same two equations.

<!-- run:025-06 -->
```python
from fractions import Fraction

p = (Fraction(1), Fraction(1))
q = (Fraction(1), Fraction(-1))
x = (Fraction(4), Fraction(2))

# Unknown coordinates u, v with u*p + v*q = x:
#   first components:   u + v = 4
#   second components:  u - v = 2
u = (x[0] + x[1]) / 2      # add the two equations:      2u = 4 + 2
v = (x[0] - x[1]) / 2      # subtract second from first: 2v = 4 - 2
print("coordinates relative to p, q:", u, v)
rebuilt = (u * p[0] + v * q[0], u * p[1] + v * q[1])
print("u*p + v*q =", rebuilt[0], rebuilt[1])

import numpy as np

P = np.array([[1.0, 1.0],
              [1.0, -1.0]])        # column 0 is p, column 1 is q
c = np.linalg.solve(P, np.array([4.0, 2.0]))
print("NumPy coordinates:", c)
print("P @ c =", P @ c)
```
<!-- out:025-06 -->
```text
coordinates relative to p, q: 3 1
u*p + v*q = 4 2
NumPy coordinates: [3. 1.]
P @ c = [4. 2.]
```

- `from fractions import Fraction` loads Python's exact rational number type (lesson 024 used it). `Fraction(1)` is the exact number one.
- `u = (x[0] + x[1]) / 2` is steps 4 and 5 of the by-hand work: add the two right-hand sides, 4 + 2, and divide by 2. After this line `u` holds `Fraction(3, 1)`, printed as `3`.
- `v = (x[0] - x[1]) / 2` subtracts the second equation from the first: (u + v) − (u − v) = 2v, and 4 − 2 = 2, so v = 1.
- `rebuilt` is the check: it builds u·p + v·q component by component. The output `4 2` is x.
- `P = np.array([[1.0, 1.0], [1.0, -1.0]])` is the matrix whose **columns** are p and q. Read down the first column: (1, 1) is p. Read down the second: (1, −1) is q. The equation u·p + v·q = x is the same as P times (u, v) equals x.
- `np.linalg.solve(P, np.array([4.0, 2.0]))` solves the system "P times c equals (4, 2)" for the unknown vector c. Say: "solve P c equals x for c". `np.linalg` is NumPy's linear algebra module. It needs a square matrix with independent columns, and it works in floating-point numbers, so it prints `3.` and `1.` (a trailing dot marks a float).
- `P @ c` multiplies back as a check and prints `[4. 2.]`.

Why does changing a basis come down to solving a linear system? Because "find the coefficients that build x from the basis vectors" is the equation P c = x, with the basis vectors as the columns of P.

**Picture.**

![Two panels of the plane showing the vector (4, 2). Left: built as 4 steps along e one then 2 steps along e two on the ordinary square grid. Right: built as 3 steps along p equals (1, 1) then 1 step along q equals (1, minus 1) on a diagonal grid.](../../figures/025_basis_coordinates.png)

**Moving picture.** [Span, unique coordinates, and invisible inputs](../../viz/pages/025_span_independence_and_nullspace.html) Build (4, 2) as 3p + q with p = (1, 1) and q = (1, −1), then move q onto p to lose independence. The later steps use the lesson’s nullspace picture, A = [1 2], to show why all solutions of Ax = 4 are (4, 0) + t(−2, 1). Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a choice of space and sliders for the coefficients, the second generator, the null displacement and the translation, 2 questions to answer before you look, and a Python program that prints the same numbers. First solve u + v = 4 and u − v = 2 by hand, then check that A(−2, 1) = 0.

Look first at the black arrow in each panel: it is the same vector x = (4, 2), drawn at the same place. The axes are the ordinary first and second components in both panels. The thick solid green and orange arrows are the two basis vectors of that panel; the dashed arrows are the steps that reach x. On the left the steps are 4 along e₁ and 2 along e₂. On the right the faint diagonal lines form the grid of the basis (p, q), and the steps are 3 along p and 1 along q. Conclude: coordinates are instructions for reaching a vector with a given basis; change the basis and the instructions change while the vector stays where it is.

**Why a researcher cares.** A neural network's hidden vector is stored as a list of numbers, and that list is a coordinate list relative to one particular basis. Nothing forces the meaningful directions inside a model to line up with that stored basis. Research on model internals (interpretability) often looks for a different basis in which the coordinates are easier to read, and a claim such as "neuron 5 means X" is a claim about one basis vector that may not survive a change of basis. Dependence matters as well: if the columns of a feature matrix are dependent, different weight vectors describe the same predictions, as the last sections of this lesson show. The main tutorial treats coordinates and bases in [Math foundations 2: linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md) and uses them in [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md).

## Dimension counts independent directions

For a finite-dimensional space, all bases have the same number of vectors, its **dimension**. The exchange argument behind this fact is useful. If k independent vectors are expressed using a spanning list of r vectors, one can successively replace spanning vectors with the independent ones: at each step independence ensures a new independent vector uses at least one not-yet-replaced spanning vector with a nonzero coefficient, allowing a reversible replacement. This cannot continue more than r times. Thus k≤r. Applying the inequality in both directions to two bases makes their lengths equal.

ℝⁿ has dimension n; our plane in ℝ³ has dimension two; `{0}` has dimension zero and an empty basis. Dimension is not the number of vectors in the space: a nonzero finite-dimensional real space contains infinitely many vectors.

Two finite constructions make the existence of useful bases concrete. Start with a finite spanning list. If it is dependent, a relation with a nonzero coefficient expresses one vector through the others; remove that vector without changing the span. Each removal shortens the list, so the procedure stops with an independent spanning list: a basis. For the zero space, it can stop with the empty list.

Conversely, start with an independent list in a finite-dimensional space and a finite spanning list for that space. If the independent list does not yet span the space, at least one spanning-list vector lies outside its span. Append that vector. Independence is preserved: a dependence with a nonzero coefficient on the new vector would express it through the old ones, contrary to its selection; a zero coefficient would contradict the old independence. Continue until the entire space is spanned. The exchange bound prevents more than the space's dimension independent vectors, so this **basis extension** terminates. Later Gram–Schmidt will turn such a basis into an orthonormal basis without changing its span.

For a matrix, **rank** is the dimension of its column space. To find a basis, row-reduce A and locate its pivot columns, then select those columns from the **original A**. Row operations amount to multiplying by an invertible matrix, so they preserve every linear relation among columns. The pivot columns of the reduced matrix are independent and span its columns; the same index selection therefore works for A. Selecting the reduced columns instead would generally describe a different subspace of the output coordinates.

### Step by step: dimension, the exchange argument, and rank by row reduction

#### Dimension

**Say it aloud.** `dim V` is read "the dimension of V". By meaning: "the number of vectors in any basis of V". `k≤r` is read "k is less than or equal to r"; here it means "an independent list is never longer than a spanning list".

How not to say it: "the dimension of a vector" (a single vector has a number of components, not a dimension), or "the plane has dimension three because its vectors have three components". The plane z = x + y lives in ℝ³ and has dimension two.

**How to think about it.**

1. *What kind of object?* A dimension is a whole number: 0, 1, 2, .... It belongs to a space, not to a vector and not to a list.
2. *Why is it well defined?* A space has many bases. "The number of vectors in a basis" is a meaningful number only if every basis has the same length. The exchange argument proves that.
3. *Two numbers to keep apart.* The **ambient dimension** is the number of components of each vector (3 for the plane above). The **dimension of the subspace** is the length of a basis of it (2 for the plane above).
4. *Smallest example.* `{0}` has the empty list as its basis, so its dimension is zero.
5. *What is it NOT?* It is not the number of vectors in the space. A line through zero has dimension one and contains infinitely many vectors.

Why ℝⁿ has dimension n: the standard vectors e₁ = (1, 0, ..., 0), e₂ = (0, 1, ..., 0), ..., e_n = (0, 0, ..., 1) span ℝⁿ, because (x₁, ..., x_n) = x₁e₁ + ... + x_ne_n. They are independent, because that combination equals the zero vector only when every x_i is zero. So they are a basis with n vectors.

**By hand, every step.** *The exchange argument, slowed down.*

To show: if the list s₁, ..., s_r spans the space V, and the list w₁, ..., w_k is independent in V, then k ≤ r.

What may be assumed: the s-list spans V (so every vector of V is a combination of whatever currently plays the role of the spanning list), and the w-list is independent (so no w is zero, and no w is a combination of other w's).

First watch it happen with numbers. Let V = ℝ², with the spanning list s₁ = (1, 0), s₂ = (0, 1), so r = 2. Take w₁ = (1, 1), w₂ = (1, −1), w₃ = (4, 2). The claim says that these three vectors cannot be independent.

1. Write w₁ with the spanning list: (1, 1) = 1·s₁ + 1·s₂. (the list spans, so this is possible)
2. The coefficient on s₁ is 1, which is not zero. Solve for s₁: s₁ = w₁ − s₂. (subtract s₂ from both sides)
3. So anything built from s₁ and s₂ can be built from w₁ and s₂: replace each s₁ by w₁ − s₂. The list (w₁, s₂) spans V. One s has been exchanged for one w.
4. Write w₂ with the current spanning list (w₁, s₂): we need (1, −1) = c·w₁ + d·s₂ = (c, c + d). First components: c = 1. Second components: 1 + d = −1, so d = −2.
5. The coefficient on s₂ is d = −2, which is not zero. Solve w₂ = w₁ − 2s₂ for s₂: 2s₂ = w₁ − w₂, so s₂ = (w₁ − w₂)/2. (add 2s₂ and subtract w₂ on both sides, then divide by the nonzero number 2)
6. So the list (w₁, w₂) spans V. Both s vectors have been exchanged.
7. Now w₃ = (4, 2) is in V, and (w₁, w₂) spans V, so w₃ is a combination of w₁ and w₂. From the earlier section, w₃ = 3w₁ + 1w₂.
8. That is a relation 3w₁ + w₂ − w₃ = 0 with nonzero coefficients. So w₁, w₂, w₃ are dependent, as claimed.
9. Check by a different route: 3(1, 1) + (1, −1) − (4, 2) = (3 + 1 − 4, 3 − 1 − 2) = (0, 0).

Now the general argument, with the reason for each step.

1. If k ≤ r there is nothing to prove. So suppose, to reach a contradiction, that k > r. Then the w-list has at least r + 1 vectors: w₁, ..., w_{r+1} all exist. (proof by contradiction: assume the opposite and derive something false)
2. The plan is r rounds, numbered m = 1, 2, ..., r. Before round m the current list holds w₁, ..., w_{m−1} and r − (m − 1) of the s vectors, r vectors in all, and it spans V. Before round 1 the current list is the s-list itself (no w's yet), which spans V by assumption.
3. Round m: write w_m as a combination of the current list. (the current list spans V, and w_m is in V)
4. Some coefficient on an *s* vector is not zero. Reason: if every s coefficient were zero, then w_m would be a combination of w₁, ..., w_{m−1} alone, and that is a dependence among the w's. For m = 1 there are no earlier w's, so w₁ would be the empty combination, 0, and an independent list cannot contain the zero vector. **This uses independence.**
5. Pick an s whose coefficient is not zero. Solve the equation of step 3 for it: move the other terms across and divide by that nonzero coefficient. Now this s is a combination of w_m and the other vectors of the current list.
6. Replace this s by w_m. The new list still spans V: wherever a combination used the removed s, substitute its expression from step 5. **This uses spanning.** The new list holds w₁, ..., w_m and r − m of the s vectors, which is the situation step 2 describes before round m + 1.
7. After round r no s is left, and the list w₁, ..., w_r spans V. (If r = 0 there were no rounds; the empty list spans V, so V = `{0}`.)
8. The vector w_{r+1} exists (step 1) and lies in V, so it is a combination of w₁, ..., w_r (for r = 0, the empty combination, 0). That is a dependence among w₁, ..., w_{r+1}, which contradicts independence.
9. So k > r is impossible. Therefore k ≤ r.

Compare with the numbers above: rounds 1 and 2 there are steps 1–3 and 4–6 of the example, and w₃ plays the part of w_{r+1} with r = 2.

*Why all bases have the same length.* Let B₁ have k vectors and B₂ have r vectors, both bases of V.

1. B₁ is independent and B₂ spans, so k ≤ r. (the exchange result)
2. B₂ is independent and B₁ spans, so r ≤ k. (the exchange result with the roles swapped)
3. Two whole numbers with k ≤ r and r ≤ k are equal: k = r.

*Two consequences used later.* Let V have dimension d.

(a) *Any d independent vectors in V span V, so they are a basis.* Let w₁, ..., w_d be independent vectors of V.

1. Suppose, to reach a contradiction, that some z in V is not in span{w₁, ..., w_d}.
2. Then the list w₁, ..., w_d, z is independent. Reason: if c₁w₁ + ... + c_dw_d + c·z = 0 with c ≠ 0, dividing by c and moving terms across writes z as a combination of the w's, against step 1; so c = 0, and then the independence of the w's forces every c_i = 0.
3. That is d + 1 independent vectors in V. A basis of V is a spanning list of d vectors. The exchange bound gives d + 1 ≤ d, which is false.
4. So no such z exists: every vector of V is in the span, and the list is a basis.

(b) *A subspace S of V with dim S = d equals V.* A basis of S is d independent vectors of V, so by (a) it spans V. Every combination of vectors of S stays in S (closure), so V = span(that basis) ⊆ S. And S ⊆ V. So S = V.

In ℝ³ this says: three independent vectors are a basis, and a subspace of dimension three is all of ℝ³. For a matrix with m rows it says: if col(A) has dimension m, then col(A) is all of ℝᵐ.

Where "finite-dimensional" is used: the argument needs a *finite* spanning list to start from. A space with no finite spanning list (all polynomials of every degree, for example) needs a different treatment, which this lesson does not give.

#### Two ways to build a basis

**Say it aloud.** "Remove a redundant vector from a spanning list" (shrinking) and "append a vector from outside the span to an independent list" (basis extension). Say "append" for adding one item to the end of a list.

**How to think about it.** There are two directions of travel toward a basis. A spanning list that is too long is trimmed down: each removal keeps the span and shortens the list. An independent list that is too short is grown: each addition keeps independence and enlarges the span. Both procedures stop, the first because a list cannot have fewer than zero vectors, the second because of the exchange bound k ≤ r.

**By hand, every step.** *Shrinking.* Start with the spanning list v₁ = (1, 0, 1), v₂ = (0, 1, 1), v₃ = (1, 1, 2) of the plane z = x + y.

1. The list is dependent: v₁ + v₂ − v₃ = 0. (shown in the previous section)
2. The coefficient on v₃ is −1, not zero. So v₃ = v₁ + v₂ can be removed.
3. Does the span change? Any combination a·v₁ + b·v₂ + c·v₃ equals a·v₁ + b·v₂ + c(v₁ + v₂) = (a + c)v₁ + (b + c)v₂. (substitute, then distributive law) So every vector reachable with three is reachable with two. The span is unchanged.
4. The remaining list (v₁, v₂) is independent (shown earlier). It spans the plane and is independent: a basis. The plane has dimension two.

*Extending.* Start with the independent list (v₁) = ((1, 0, 1)) in ℝ³, and the standard spanning list e₁ = (1, 0, 0), e₂ = (0, 1, 0), e₃ = (0, 0, 1).

1. Is e₁ in span{v₁}? It would need (1, 0, 0) = c(1, 0, 1) = (c, 0, c). First components give c = 1; third components give c = 0. Contradiction, so e₁ is outside. Append it: the list is (v₁, e₁).
2. Is e₂ in span{v₁, e₁}? A combination a·v₁ + b·e₁ = (a + b, 0, a) always has second component 0, and e₂ has second component 1. So e₂ is outside. Append it: the list is (v₁, e₁, e₂).
3. Is e₃ in the span of the current list? e₃ = (0, 0, 1) = 1·v₁ − 1·e₁ + 0·e₂, because (1, 0, 1) − (1, 0, 0) = (0, 0, 1). It is inside, so do not append it.
4. The list (v₁, e₁, e₂) has three independent vectors in ℝ³ (appending keeps independence, as the paragraph below shows), and ℝ³ has dimension three. By consequence (a) of the dimension section, three independent vectors in a space of dimension three span it, so the list is a basis of ℝ³.
5. Check by a different route, without consequence (a): e₁ and e₂ are in the list, and step 3 put e₃ in its span. Every vector (x, y, z) of ℝ³ equals x·e₁ + y·e₂ + z·e₃, so it is a combination of vectors in the span, and therefore in the span. The list spans ℝ³.

Why appending keeps independence (the argument in the original text, in steps): suppose c₁w₁ + ... + c_kw_k + c·z = 0, where z is the new vector, chosen outside the span of the w's. If c ≠ 0, divide by c and solve for z: then z is a combination of the w's, which contradicts how z was chosen. So c = 0. Then c₁w₁ + ... + c_kw_k = 0, and the old independence forces every c_i = 0.

#### Rank and a basis of the column space

**Say it aloud.** `rank(A)` is read "the rank of A". By meaning: "the dimension of the column space of A", or "the number of independent columns of A". A **pivot column** is a column that holds a pivot after row reduction (lesson 024).

**How to think about it.**

1. *What kind of object?* Rank is one whole number that belongs to a matrix.
2. *How is it bounded?* An m-by-n matrix has n columns, each in ℝᵐ. The rank is at most n (there are only n columns to choose from) and at most m (an independent list in ℝᵐ has at most m vectors, by the exchange bound). So rank ≤ min(m, n).
3. *How do I compute it?* Row-reduce and count the pivots.
4. *How do I get a basis of col(A)?* Note which columns hold pivots, then take those columns **from the original A**.
5. *Why the original?* Row operations can change column vectors and can change the column space. Neither change is required: doubling row one of the 2-by-2 identity changes column one to (2, 0), leaves column two at (0, 1), and keeps the span ℝ². Every (x, y) is still (x/2)(2, 0) + y(0, 1). What row operations always keep is every relation among the columns: if c₁(column 1) + ... + c_n(column n) = 0 holds before a row operation, it holds after, with the same coefficients, and conversely. So the positions of independent and redundant columns are kept, while the columns themselves and their span may change.

**By hand, every step.** Put v₁, v₂, v₃ as the columns of A and row-reduce.

```text
A = [1 0 1]
    [0 1 1]
    [1 1 2]
```

1. Column one: the entry in row one is 1, a nonzero pivot. Clear below it with `R₃←R₃−R₁`: row three becomes (1−1, 1−0, 2−1) = (0, 1, 1).

```text
    [1 0 1]
    [0 1 1]
    [0 1 1]
```

2. Column two: the entry in row two is 1, a nonzero pivot. Clear below it with `R₃←R₃−R₂`: row three becomes (0−0, 1−1, 1−1) = (0, 0, 0).

```text
R = [1 0 1]
    [0 1 1]
    [0 0 0]
```

3. Column three: below row two there is only a zero. No pivot. Column three is a free column.
4. Count: pivots in columns one and two. rank(A) = 2.
5. Basis of col(A): columns one and two of the **original** A, which are (1, 0, 1) and (0, 1, 1).
6. Read the relation from R: in R, column three is (1, 1, 0) = 1·(1, 0, 0) + 1·(0, 1, 0) = column one + column two. The same relation holds in A: (1, 1, 2) = (1, 0, 1) + (0, 1, 1). The coefficients 1 and 1 were found by the reduction; nobody had to guess them.
7. Check by a different route: columns one and two of A are v₁ and v₂, which the earlier sections showed to be independent with span the plane z = x + y, and v₃ = v₁ + v₂ lies in that plane. So the column space is that plane, of dimension two.

Now see what goes wrong with the reduced columns: columns one and two of R are (1, 0, 0) and (0, 1, 0). Their span is the plane z = 0. The vector (1, 0, 1), a column of A, has z = 1, so it is not in the plane z = 0. The reduced pivot columns span a different subspace from col(A).

Why does a row operation keep relations among columns? Lesson 024 showed that each row operation equals multiplication on the left by an invertible matrix E. If A c = 0 then (EA)c = E(Ac) = E0 = 0. If (EA)c = 0 then, multiplying by E⁻¹, A c = 0. So A and EA have exactly the same solutions c of "combination of columns equals zero", and that list of solutions is the list of all relations among the columns.

Why are the pivot columns of R independent, and why do they span every column of R, for any matrix and not only this one? Let R be the reduced row echelon form of an m-by-n matrix, with r pivots in rows 1 to r.

1. In reduced form each pivot equals 1 and every other entry of a pivot column is 0. So the pivot column whose pivot sits in row i is the standard vector e_i of ℝᵐ (1 in position i, 0 in every other position). The r pivot columns are e₁, ..., e_r. (definition of reduced row echelon form, lesson 024)
2. They are independent: c₁e₁ + ... + c_re_r = (c₁, ..., c_r, 0, ..., 0), and that is the zero vector only when every c_i = 0.
3. In reduced form a row with no pivot is a zero row, so rows r + 1 to m of R hold only zeros. Every column of R therefore has the form (y₁, ..., y_r, 0, ..., 0), which equals y₁e₁ + ... + y_re_r. So the pivot columns span all columns of R.
4. Carry both facts back to A with the relation-preserving argument above. A relation among the pivot columns of A would be the same relation among e₁, ..., e_r, so all its coefficients are zero: the pivot columns of A are independent. If column j of R equals y₁e₁ + ... + y_re_r, then column j of A equals the same combination y₁(first pivot column of A) + ... + y_r(last pivot column of A). So the pivot columns of A span col(A), and they are a basis of it.

In the example, r = 2 and m = 3: the pivot columns of R are (1, 0, 0) = e₁ and (0, 1, 0) = e₂, and column three is (1, 1, 0) = e₁ + e₂, which is step 6 of the by-hand reduction above.

**In Python, line by line.** This is plain Python with exact fractions. The function `rref` computes the reduced row echelon form (lesson 024) and records the pivot columns. It is longer than earlier snippets; read it once with the list below.

<!-- run:025-07 -->
```python
from fractions import Fraction

def rref(rows):
    """Reduced row echelon form with exact arithmetic.
    Returns (the reduced rows, the list of pivot column numbers, counted from 0)."""
    m = [[Fraction(value) for value in row] for row in rows]
    n_rows, n_cols = len(m), len(m[0])
    pivots = []
    r = 0                                   # the row where the next pivot will go
    for c in range(n_cols):
        if r == n_rows:
            break                           # every row already holds a pivot
        candidates = [i for i in range(r, n_rows) if m[i][c] != 0]
        if not candidates:
            continue                        # no pivot in this column: a free column
        i = candidates[0]
        m[r], m[i] = m[i], m[r]             # swap that row up into position r
        pivot = m[r][c]
        m[r] = [value / pivot for value in m[r]]                      # scale: the pivot becomes 1
        for k in range(n_rows):
            if k != r and m[k][c] != 0:
                factor = m[k][c]
                m[k] = [a - factor * b for a, b in zip(m[k], m[r])]   # clear the rest of the column
        pivots.append(c)
        r += 1
    return m, pivots

A = [[1, 0, 1],
     [0, 1, 1],
     [1, 1, 2]]
R, pivots = rref(A)
for row in R:
    print(" ".join(str(value) for value in row))
print("pivot columns (counted from 0):", pivots)
print("rank:", len(pivots))
basis = [[row[c] for row in A] for c in pivots]
print("basis of col(A), from the ORIGINAL A:", basis)
```
<!-- out:025-07 -->
```text
1 0 1
0 1 1
0 0 0
pivot columns (counted from 0): [0, 1]
rank: 2
basis of col(A), from the ORIGINAL A: [[1, 0, 1], [0, 1, 1]]
```

- `m = [[Fraction(value) for value in row] for row in rows]` copies the matrix and turns every entry into an exact fraction. The copy means the caller's list `A` is not changed.
- `pivots = []` will collect the pivot column numbers. `r = 0` is the row that will receive the next pivot.
- `for c in range(n_cols):` visits the columns from left to right. `c` is the current column number.
- `candidates = [i for i in range(r, n_rows) if m[i][c] != 0]` lists the rows, from row `r` down, that have a nonzero entry in column `c`. For the example with c = 0 and r = 0 the list is `[0, 2]`.
- `if not candidates: continue` handles a column with no available nonzero entry: it is a free column, so skip to the next column and leave `r` alone. For the example this happens at c = 2.
- `m[r], m[i] = m[i], m[r]` swaps two rows (row operation 1). When `i` equals `r` the swap changes nothing.
- `m[r] = [value / pivot for value in m[r]]` divides the pivot row by the pivot (row operation 2, with a nonzero scalar).
- The inner `for k` loop subtracts `factor` times the pivot row from every other row that has a nonzero entry in this column (row operation 3). For the example with c = 0 it changes row 2 from (1, 1, 2) to (0, 1, 1).
- `pivots.append(c)` records the column, and `r += 1` moves to the next row.
- After the call, `R` holds the reduced rows and `pivots` holds `[0, 1]`. Python counts from zero, so `[0, 1]` means columns one and two.
- `basis = [[row[c] for row in A] for c in pivots]` reads column `c` out of the original `A` (not `R`) for each pivot column: `[row[c] for row in A]` walks down the rows and picks entry `c` of each.

Now compare the libraries on this example. `np.linalg.matrix_rank` returns a numerical rank, using a tolerance as explained below. SymPy's `Matrix(...).rref()` returns two things: the reduced matrix and a tuple of pivot column numbers.

<!-- run:025-08 -->
```python
import numpy as np
import sympy as sp

A = [[1, 0, 1],
     [0, 1, 1],
     [1, 1, 2]]
print("NumPy rank:", int(np.linalg.matrix_rank(np.array(A))))
R, pivots = sp.Matrix(A).rref()
print("SymPy pivot columns:", pivots)
print("SymPy reduced rows:", R.tolist())
```
<!-- out:025-08 -->
```text
NumPy rank: 2
SymPy pivot columns: (0, 1)
SymPy reduced rows: [[1, 0, 1], [0, 1, 1], [0, 0, 0]]
```

- `np.array(A)` turns the list of rows into an array; `np.linalg.matrix_rank(...)` computes its numerical rank; `int(...)` turns NumPy's integer into a plain Python integer for printing.
- `sp.Matrix(A)` builds an exact SymPy matrix. `.rref()` returns the pair (reduced matrix, pivot columns), which the line unpacks into `R` and `pivots`.
- `R.tolist()` turns the SymPy matrix back into a list of rows.
- All three tools agree: rank 2, pivot columns 0 and 1, reduced rows (1, 0, 1), (0, 1, 1), (0, 0, 0).

NumPy does not row-reduce to find the rank. Its documentation says that it counts the singular values that are larger than a tolerance. Singular values are taught in lesson 028. For now it is enough to know that NumPy's rank is a floating-point decision with a threshold, and the common mistake below shows what that means.

**Picture.**

![Two number grids side by side. Left: the original matrix A with rows (1, 0, 1), (0, 1, 1), (1, 1, 2). Right: its reduced form with rows (1, 0, 1), (0, 1, 1), (0, 0, 0). In both, columns one and two are hatched and marked pivot and column three is marked free.](../../figures/025_pivot_columns.png)

Look first at the hatched columns: they are the pivot columns, and they sit in the same positions (columns one and two) in both grids. Hatching and the word "pivot" under the column both carry this information. Then read down column one of each grid: (1, 0, 1) on the left and (1, 0, 0) on the right. The columns themselves changed. Conclude: the reduction tells you *which positions* to keep; the vectors to keep are the ones in the original matrix.

**Common mistake.** Wrong move number one: taking the basis of col(A) from the reduced matrix.

<!-- run:025-09 -->
```python
def in_col_A(w):
    """col(A) for this A is the plane z = x + y, the span of (1, 0, 1) and (0, 1, 1)."""
    return w[2] == w[0] + w[1]

for w in [(1, 0, 1), (0, 1, 1)]:
    print("pivot column of the original A:", w, " in col(A):", in_col_A(w))
for w in [(1, 0, 0), (0, 1, 0)]:
    print("pivot column of the reduced R: ", w, " in col(A):", in_col_A(w))
```
<!-- out:025-09 -->
```text
pivot column of the original A: (1, 0, 1)  in col(A): True
pivot column of the original A: (0, 1, 1)  in col(A): True
pivot column of the reduced R:  (1, 0, 0)  in col(A): False
pivot column of the reduced R:  (0, 1, 0)  in col(A): False
```

The reduced columns are not even members of col(A), so they cannot be a basis of it. How to notice: test one of your basis vectors for membership in the space it is supposed to span. The repair: index into the original matrix, as `basis = [[row[c] for row in A] for c in pivots]` does.

**Common mistake.** Wrong move number two: treating the rank that NumPy reports for a floating-point matrix as an exact fact. The matrix below has independent columns in exact arithmetic. Stored as floats, its last entry rounds to 1.0, and the stored matrix has two equal columns.

<!-- run:025-10 -->
```python
from fractions import Fraction
import numpy as np

tiny = Fraction(1, 10**17)
a, b = Fraction(1), Fraction(1)
c, d = Fraction(1), Fraction(1) + tiny
print("exact a*d - b*c =", a * d - b * c, "(not zero: neither column is a multiple of the other)")

print("as floats, 1.0 + 1e-17 == 1.0:", 1.0 + 1e-17 == 1.0)
stored = np.array([[1.0, 1.0],
                   [1.0, 1.0 + 1e-17]])
print("NumPy rank of the stored matrix:", int(np.linalg.matrix_rank(stored)))

nearly = np.array([[1.0, 1.0],
                   [1.0, 1.0 + 1e-10]])
print("nearly dependent, default tolerance:", int(np.linalg.matrix_rank(nearly)))
print("nearly dependent, tolerance 1e-6:   ", int(np.linalg.matrix_rank(nearly, tol=1e-6)))
```
<!-- out:025-10 -->
```text
exact a*d - b*c = 1/100000000000000000 (not zero: neither column is a multiple of the other)
as floats, 1.0 + 1e-17 == 1.0: True
NumPy rank of the stored matrix: 1
nearly dependent, default tolerance: 2
nearly dependent, tolerance 1e-6:    1
```

Line by line: at least one of the columns (a, c) and (b, d) is a multiple of the other exactly when a·d equals b·c (the cross-multiplication test from snippet 025-05; lesson 026 names a·d − b·c the determinant). With exact fractions the difference is 1/100000000000000000, not zero, so the exact rank is 2. A float cannot hold 1 + 10⁻¹⁷; it stores 1.0, so NumPy sees two equal columns and reports rank 1. The last two lines show that for a nearly dependent matrix the answer depends on the tolerance you pass. How to notice: the rank changes when you change the tolerance or the data type. The repair: for small exact problems use `Fraction` or SymPy; for floating-point data say "numerical rank at tolerance t" and report t. Lesson 029 treats numerical rank.

**Why a researcher cares.** Rank is the number that says how much a matrix can do. Two places in the main tutorial depend on it.

- *Attention heads are low-rank.* Let d be the **model width**, the number of features per token, and let d_k be the **query/key width**, the number of components in each query or key vector of one head. The weight matrices W_Q and W_K each have shape d-by-d_k. Their product W_Q W_Kᵀ has shape d-by-d and rank at most d_k. Section 17.3 of [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md) reports numerical rank 64 for this feature-space product in its example with d = 512 and d_k = 64, using a relative tolerance of 10⁻⁶. The token-to-token score matrix is a different product. For L tokens, put their feature vectors in the rows of an L-by-d matrix X. Then Q = XW_Q and K = XW_K are the L-by-d_k matrices of queries and keys. The unscaled, unmasked scores are QKᵀ = X(W_Q W_Kᵀ)Xᵀ, with shape L-by-L and rank at most min(L, d_k), by the product bound proved in problem 7. Say "L by L scores between tokens" and "d by d product between features" to keep their roles separate.
- *LoRA.* Section 17.9 of the same chapter derives low-rank adaptation: the change to a weight matrix is stored as a product BA whose rank is at most a small number r.

The code for both is [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py). Its function `numerical_rank` (line 54) counts the singular values larger than a relative tolerance times the largest one, which is the kind of tolerance-based decision that snippet 025-10 shows. What goes wrong in research when this is misunderstood: a paper reports "the weight update has rank 12" with no tolerance, a second group uses a different tolerance or a different float precision, and the two numbers disagree with nothing wrong in either measurement.

## Nullspace records invisible input changes

The **nullspace** is `null(A)={x∈ℝⁿ:Ax=0}`. It is a subspace because A maps a combination au+bv to aAu+bAv. Its dimension is the **nullity**. Nullspace vectors are input changes that produce no output change under the fixed map A.

Consider:

```text
A = [1  0  1]
    [0  1  1].
```

There are pivots in columns one and two and a free third variable t. Solving Ax=0 gives `x₁=−t`, `x₂=−t`, `x₃=t`, so the nullspace is the span of (−1,−1,1). Rank is two and nullity one.

For any b=(r,s), Ax=b has solutions `(r−t,s−t,t)`. One particular solution is x_p=(r,s,0); every solution is x_p plus a nullspace vector. In general, if Ax_p=b, then A(x−x_p)=0 exactly when Ax=b. The solution set is a translated subspace, called an **affine subspace**; it need not contain zero.

### Step by step: the nullspace, and why every solution is "particular plus null"

#### The nullspace

**Say it aloud.** `null(A)={x∈ℝⁿ:Ax=0}` is read symbol by symbol as "null of A equals the set of all x in R n such that A x equals zero". The braces mean "the set of". The colon inside the braces is read "such that". By meaning: "the nullspace of A is the set of all input vectors that A sends to the zero output". The dimension of the nullspace is the **nullity**, read "NUL-ih-tee", with stress on the first syllable.

The section "Speaking the language" near the end of the lesson asks you to keep four zeros apart: a zero vector, a zero-dimensional space, a zero matrix, and the scalar zero. Here the zero vector itself comes in two sizes: the zero vector of the input space ℝⁿ (it has n entries) and the zero vector of the output space ℝᵐ (it has m entries). In `Ax=0` the zero is the output zero vector, with m entries. The zero-dimensional space `{0}` is a set that holds one vector, and the scalar zero is a number. The zero matrix appears below as the matrix whose nullspace is all of ℝⁿ.

How not to say it: "the nullspace is empty". A nullspace is never empty: x = 0 always satisfies A0 = 0. When the zero vector is its only member, say "the nullspace is trivial" or "the nullspace is `{0}`".

**How to think about it.**

1. *What kind of object?* A set of **input** vectors. For an m-by-n matrix the nullspace is a subspace of ℝⁿ. The column space is a subspace of ℝᵐ. They live in different spaces unless m = n.
2. *Why is it a subspace?* Zero check: A0 = 0. Closure: if Au = 0 and Av = 0 then A(au + bv) = aAu + bAv = a0 + b0 = 0. The first equals sign uses linearity of the map (lesson 023).
3. *What does a null vector mean?* If Av = 0, then A(x + v) = Ax + Av = Ax. Moving the input by v does not change the output. The map cannot see that change.
4. *How do I compute it?* Solve Ax = 0 by elimination. The free variables become the parameters.
5. *Smallest examples.* An invertible matrix has nullspace `{0}`. The zero matrix with n columns has nullspace ℝⁿ.
6. *What is it NOT saying?* A null vector is invisible to *this* matrix. Another matrix can see it.

**By hand, every step.** Solve Ax = 0 for

```text
A = [1  0  1]
    [0  1  1].
```

1. Write the two equations, one per row: 1·x₁ + 0·x₂ + 1·x₃ = 0 and 0·x₁ + 1·x₂ + 1·x₃ = 0.
2. Drop the terms with coefficient zero: x₁ + x₃ = 0 and x₂ + x₃ = 0.
3. Find the pivots: row one has its first nonzero entry in column one; row two has its first nonzero entry in column two. Columns one and two are pivot columns. Column three has no pivot, so x₃ is a free variable.
4. Give the free variable a name: x₃ = t, where t can be any real number.
5. Solve the first equation for its pivot variable: x₁ = −x₃ = −t. (subtract x₃ from both sides)
6. Solve the second equation for its pivot variable: x₂ = −x₃ = −t. (same step)
7. Collect: x = (−t, −t, t).
8. Factor out t: x = t(−1, −1, 1). (a scalar multiplies every component, read backwards)
9. So the nullspace is the set of all multiples of (−1, −1, 1): the span of that one vector. It is a line through the origin of ℝ³. Its dimension, the nullity, is one.
10. Check by multiplying: row one gives 1×(−1) + 0×(−1) + 1×1 = −1 + 0 + 1 = 0; row two gives 0×(−1) + 1×(−1) + 1×1 = 0 − 1 + 1 = 0. So A(−1, −1, 1) = (0, 0).

Count: rank two (two pivots), nullity one (one free variable), and 2 + 1 = 3 columns. The next section proves that this count always works.

#### Every solution of Ax = b is a particular solution plus a null vector

**Say it aloud.** `x = x_p + v` with `Av = 0`: "x equals x sub p plus v, where v is a null vector". x_p is "a **particular solution**": any one solution of Ax = b that you have found. "A(x − x_p) = 0 exactly when Ax = b" is read "A applied to x minus x p is zero exactly when A x equals b".

**How to think about it.** There are two separate questions about Ax = b.

- *Existence:* is there any solution? That depends on b: it asks whether b is in col(A).
- *Uniqueness:* if there is one solution, are there others? That depends only on A: the others are x_p + v for every null vector v. The nullspace measures how non-unique the solution is.

The solution set of Ax = b, when b ≠ 0, is not a subspace: it does not contain zero, because A0 = 0 ≠ b. What it is depends on existence. If Ax = b is consistent (b is in col(A)), there is a particular solution x_p, and the solution set is the nullspace moved so that it passes through x_p: a subspace that has been moved away from the origin. The name for a moved subspace is **affine subspace**. If Ax = b is inconsistent, the solution set is empty. For example, the 3-by-2 matrix with columns (1, 0, 1) and (0, 1, 1) from the section on span cannot produce b = (2, −1, 0), so that system has no solution at all, and there is no x_p to move the nullspace to.

**By hand, every step.** *The proof, both directions.* Assumption for both: x_p is a solution, so Ax_p = b.

Direction 1. To show: if Ax = b then A(x − x_p) = 0.

1. A(x − x_p) = Ax − Ax_p. (A is linear: it preserves sums and scalar multiples, lesson 023)
2. = b − b. (Ax = b is the hypothesis of this direction; Ax_p = b is the assumption)
3. = 0.

Direction 2. To show: if A(x − x_p) = 0 then Ax = b.

1. Write x = x_p + (x − x_p). (add and subtract x_p)
2. Ax = Ax_p + A(x − x_p). (linearity)
3. = b + 0. (the assumption, and the hypothesis of this direction)
4. = b.

So the solutions of Ax = b are exactly the vectors x_p + v with v in the nullspace.

*With numbers.* Take b = (2, 3) for the matrix A above.

1. The equations are x₁ + x₃ = 2 and x₂ + x₃ = 3.
2. Set the free variable to zero to find one solution: x₃ = 0 gives x₁ = 2 and x₂ = 3. So x_p = (2, 3, 0).
3. Check x_p: row one, 2 + 0 = 2; row two, 3 + 0 = 3. So Ax_p = (2, 3).
4. Add a general null vector t(−1, −1, 1): x = (2 − t, 3 − t, 0 + t) = (2 − t, 3 − t, t).
5. Check the general x: row one, (2 − t) + t = 2; row two, (3 − t) + t = 3. The t cancels in both rows, for every value of t.
6. One member of the family: t = 4 gives x = (2 − 4, 3 − 4, 4) = (−2, −1, 4). Check: −2 + 4 = 2 and −1 + 4 = 3.

**In Python, line by line.** Plain Python. The function `apply_A` writes out the two rows of A.

<!-- run:025-11 -->
```python
def apply_A(x):
    """A = [[1, 0, 1], [0, 1, 1]] acting on x = (x1, x2, x3): one output number per row."""
    return (1 * x[0] + 0 * x[1] + 1 * x[2],
            0 * x[0] + 1 * x[1] + 1 * x[2])

null_vector = (-1, -1, 1)
print("A(null_vector) =", apply_A(null_vector))

x_p = (2, 3, 0)
print("A(x_p) =", apply_A(x_p))
for t in [0, 1, -1, 4, 100]:
    x = tuple(p + t * v for p, v in zip(x_p, null_vector))
    print(f"t={t:>3}  x = {x}  A(x) = {apply_A(x)}")
```
<!-- out:025-11 -->
```text
A(null_vector) = (0, 0)
A(x_p) = (2, 3)
t=  0  x = (2, 3, 0)  A(x) = (2, 3)
t=  1  x = (1, 2, 1)  A(x) = (2, 3)
t= -1  x = (3, 4, -1)  A(x) = (2, 3)
t=  4  x = (-2, -1, 4)  A(x) = (2, 3)
t=100  x = (-98, -97, 100)  A(x) = (2, 3)
```

- `apply_A(x)` returns a tuple of two numbers. The first is row one of A times x; the second is row two of A times x. The coefficients 1, 0, 1 and 0, 1, 1 are written out so that you can see the rows.
- `apply_A(null_vector)` prints `(0, 0)`: the null vector is sent to the zero output.
- `apply_A(x_p)` prints `(2, 3)`: x_p is a particular solution for b = (2, 3).
- `tuple(p + t * v for p, v in zip(x_p, null_vector))` builds x_p + t·v one component at a time. For t = 4 the pairs are (2, −1), (3, −1), (0, 1) and the results are 2 − 4 = −2, 3 − 4 = −1, 0 + 4 = 4.
- Every row of the output ends with `A(x) = (2, 3)`. Five very different inputs give one output.

**Picture.** The matrix above acts on three-dimensional inputs, which are hard to draw. The picture uses the smaller matrix A = [1 2], with one row and two columns. It sends (x, y) to the single number x + 2y. Its nullspace is the line x + 2y = 0, spanned by (−2, 1).

![The plane with three parallel lines: a solid blue line through the origin labelled the nullspace, a dashed orange line labelled the solutions of A x equals 4, and a dotted green line labelled the solutions of A x equals minus 6. A black square marks the particular solution (4, 0), and red arrows step from it along the orange line by the null vector (minus 2, 1).](../../figures/025_solution_lines.png)

Look first at the solid blue line through the black dot at the origin: it is the nullspace. The axes are the two components of the input. The dashed orange line is every input with x + 2y = 4; the dotted green line is every input with x + 2y = −6. The three lines differ in line style as well as colour, and they are parallel. The black square is one particular solution, (4, 0). Each red arrow adds the null vector (−2, 1) and lands on the orange line again: (2, 1), then (0, 2). Conclude: a solution set is the nullspace moved over to pass through a particular solution, and only the blue line, the one through the origin, is a subspace.

**Common mistake.** The wrong move is to treat the solutions of Ax = b like a subspace and add two of them.

<!-- run:025-12 -->
```python
def apply_A(x):
    return (1 * x[0] + 0 * x[1] + 1 * x[2],
            0 * x[0] + 1 * x[1] + 1 * x[2])

x = (2, 3, 0)
y = (1, 2, 1)
print("A(x) =", apply_A(x), "  A(y) =", apply_A(y))
total = tuple(a + b for a, b in zip(x, y))
print("x + y =", total, "      A(x + y) =", apply_A(total))
difference = tuple(a - b for a, b in zip(x, y))
print("x - y =", difference, "     A(x - y) =", apply_A(difference))
middle = tuple((a + b) / 2 for a, b in zip(x, y))
print("(x + y)/2 =", middle, "  A((x + y)/2) =", apply_A(middle))
```
<!-- out:025-12 -->
```text
A(x) = (2, 3)   A(y) = (2, 3)
x + y = (3, 5, 1)       A(x + y) = (4, 6)
x - y = (1, 1, -1)      A(x - y) = (0, 0)
(x + y)/2 = (1.5, 2.5, 0.5)   A((x + y)/2) = (2.0, 3.0)
```

Both x and y solve Ax = (2, 3). Their sum gives output (4, 6), which is twice b, so the sum is not a solution. Their difference gives (0, 0): the difference of two solutions is a null vector, which is Direction 1 of the proof. Their average gives (2.0, 3.0), a solution again (the `/` makes floats). How to notice: plug the new vector into the original equation. The repair: combine solutions of Ax = b only with weights that add up to one (an average is weights ½ and ½), or move from a solution by adding a null vector.

## Rank plus nullity equals input dimension

If an m-by-n matrix has r pivots, it has n−r free variables. Each free variable can be set to one while the other free variables are zero, yielding a nullspace basis vector through back substitution. Those basis vectors are independent because their free-coordinate portions are distinct standard basis vectors. They span every homogeneous solution by assigning arbitrary values to the free coordinates. Therefore:

```text
rank(A)+nullity(A)=n.
```

This is the **rank-nullity theorem** for a matrix map. The right side is the input width n, not the output height m. No nullspace direction means injectivity: Ax=Ay implies A(x−y)=0, hence x=y. Full output rank m means every output in ℝᵐ is reachable. A rectangular map can have one property without the other.

If model predictions depend on θ only through Xθ and X has a nonzero nullspace, several parameter vectors give identical predictions on those inputs. This is a linear example of nonidentifiability. It does not imply the predictions themselves are undefined, nor does adding a selection rule prove that data uniquely determined the selected parameters.

### Step by step: counting pivots and free variables

A reminder of one word from lesson 024: a **homogeneous** system is one whose right-hand side is the zero vector, Ax = 0. A "homogeneous solution" is a solution of Ax = 0, that is, a vector of the nullspace.

**Say it aloud.** `rank(A)+nullity(A)=n` is read "the rank of A plus the nullity of A equals n". By meaning: "the number of input directions that A keeps, plus the number of input directions that A sends to zero, equals the total number of input directions". Here n is the number of **columns** of A, which is the number of entries in an input vector.

How not to say it: "rank plus nullity equals the size of the matrix". A matrix has two sizes. The theorem is about n, the width.

**How to think about it.**

1. *What kind of statement?* An equation between three whole numbers that holds for every matrix. It is a theorem, not a definition.
2. *Why would it be true?* Row reduction sorts the n columns into two kinds: pivot columns and free columns. Every column is one or the other, never both. The rank counts the first kind. The nullity counts the second kind, and that is the part that needs proof.
3. *What does it let me do?* Know one of the two numbers and get the other for free. If a 5-column matrix has rank 3, its nullspace has dimension 2, with no further work.
4. *Two words for two properties.* A map is **injective** (one-to-one, lesson 014) when different inputs always give different outputs. A map from ℝⁿ to ℝᵐ is **surjective** (onto) when every vector of ℝᵐ is an output. For a matrix map: injective exactly when nullity = 0, which means rank = n. Surjective exactly when col(A) = ℝᵐ, which means rank = m. (If col(A) = ℝᵐ its dimension is m. In the other direction, a subspace of ℝᵐ of dimension m is all of ℝᵐ by consequence (b) of the dimension section.)
5. *What is it NOT saying?* It says nothing about m directly. The number of rows enters only through the bound rank ≤ m.

**By hand, every step.** A new example with two free variables.

```text
A = [1 2 0 1]
    [0 0 1 1]
    [1 2 1 2]
```

Here m = 3 rows and n = 4 columns.

*Row-reduce.*

1. Column one: pivot 1 in row one. Clear below with `R₃←R₃−R₁`: row three becomes (1−1, 2−2, 1−0, 2−1) = (0, 0, 1, 1).
2. Column two: rows two and three both have 0 in column two. No pivot. Column two is free.
3. Column three: row two has 1. That is the pivot. Clear below with `R₃←R₃−R₂`: row three becomes (0, 0, 1−1, 1−1) = (0, 0, 0, 0). Row one already has 0 in column three, so nothing above needs clearing.
4. Column four: the only row left is the zero row. No pivot. Column four is free.

```text
R = [1 2 0 1]
    [0 0 1 1]
    [0 0 0 0]
```

5. Pivot columns: one and three. Free columns: two and four. Rank = 2.

*Write the equations of Rx = 0* (they have the same solutions as Ax = 0, because row operations keep the solution set):

6. Row one: x₁ + 2x₂ + x₄ = 0. Row two: x₃ + x₄ = 0.
7. Name the free variables: x₂ = s and x₄ = t.
8. Solve row one for its pivot variable: x₁ = −2s − t.
9. Solve row two for its pivot variable: x₃ = −t.
10. Collect: x = (−2s − t, s, −t, t).

*Build one basis vector per free variable.*

11. Set s = 1, t = 0: x = (−2, 1, 0, 0). Call it n₁.
12. Set s = 0, t = 1: x = (−1, 0, −1, 1). Call it n₂.
13. Every solution is s·n₁ + t·n₂: indeed s(−2, 1, 0, 0) + t(−1, 0, −1, 1) = (−2s − t, s, −t, t), which is the vector in step 10. So n₁, n₂ span the nullspace.
14. They are independent: look only at the free positions, two and four. n₁ has (1, 0) there and n₂ has (0, 1). If a·n₁ + b·n₂ = 0, position two gives a = 0 and position four gives b = 0.
15. So (n₁, n₂) is a basis of the nullspace, and nullity = 2.

*Check with the original A, not R.*

16. A n₁: row one 1×(−2) + 2×1 + 0×0 + 1×0 = 0; row two 0 + 0 + 0 + 0 = 0; row three 1×(−2) + 2×1 + 1×0 + 2×0 = 0.
17. A n₂: row one 1×(−1) + 0 + 0 + 1×1 = 0; row two 0 + 0 + 1×(−1) + 1×1 = 0; row three 1×(−1) + 0 + 1×(−1) + 2×1 = 0.
18. Count: rank + nullity = 2 + 2 = 4 = n. It is not m = 3.

*The general proof, slowed down.*

To show: an m-by-n matrix with r pivots has nullity n − r.

1. Row-reduce A to reduced form R. The solutions of Ax = 0 and Rx = 0 are the same. (row operations preserve the solution set, lesson 024)
2. R has r pivot columns and n − r free columns. (every column is one kind or the other)
3. Each nonzero row of R is one equation: (its pivot variable) + (a combination of free variables) = 0. So once the free variables are chosen, each pivot variable is determined. (in reduced form, a pivot column has a single nonzero entry, so no other pivot variable appears in that row)
4. For each free variable, build a solution: set that free variable to 1, the other free variables to 0, and compute the pivot variables from step 3. This gives n − r solutions.
5. They span the nullspace: a solution with free values s₁, ..., s_{n−r} equals s₁(first built solution) + ... + s_{n−r}(last built solution). Reason: both sides are solutions with the same free values, and step 3 says the free values determine the whole solution.
6. They are independent: in the free positions, the built solutions are the standard basis vectors (1, 0, ..., 0), (0, 1, ..., 0), and so on. A combination that equals zero must have zero in every free position, which forces every coefficient to be zero.
7. So the built solutions are a basis of the nullspace, of length n − r. Nullity = n − r, and rank + nullity = r + (n − r) = n.

*Two consequences, each in steps.*

Injective exactly when the nullspace is `{0}`:

1. Suppose the nullspace is `{0}` and Ax = Ay. Then A(x − y) = Ax − Ay = 0 (linearity), so x − y is in the nullspace, so x − y = 0, so x = y. Different inputs cannot share an output.
2. Suppose instead there is a null vector v ≠ 0. Then A(0 + v) = A0, with 0 + v ≠ 0. Two different inputs share an output. Not injective.

No injective linear map from ℝ⁴ to ℝ³ (exercise 6): a 3-by-4 matrix has rank ≤ 3 (at most one pivot per row). So nullity = 4 − rank ≥ 4 − 3 = 1. There is a nonzero null vector, so the map is not injective.

One property without the other (the last sentence of the original paragraph):

1. The 2-by-3 matrix with rows (1, 0, 1), (0, 1, 1) has rank 2 = m, so every output in ℝ² is reached (surjective). Its nullity is 3 − 2 = 1, so it is not injective.
2. Its transpose, the 3-by-2 matrix with rows (1, 0), (0, 1), (1, 1), has rank 2 = n, so its nullity is 2 − 2 = 0 (injective). Its column space is a plane inside ℝ³, of dimension 2 < 3 = m, so it is not surjective: the output (2, −1, 0) is never reached, as the section on span showed.
3. A square n-by-n matrix cannot split this way: rank = n gives both properties at once, and rank < n loses both.

**In Python, line by line.** Plain Python again. The snippet repeats `rref` from snippet 025-07 (every snippet must run alone) and adds `nullspace_basis`, which carries out steps 4 to 6 of the general proof.

<!-- run:025-13 -->
```python
from fractions import Fraction

def rref(rows):
    m = [[Fraction(value) for value in row] for row in rows]
    n_rows, n_cols = len(m), len(m[0])
    pivots = []
    r = 0
    for c in range(n_cols):
        if r == n_rows:
            break
        candidates = [i for i in range(r, n_rows) if m[i][c] != 0]
        if not candidates:
            continue
        i = candidates[0]
        m[r], m[i] = m[i], m[r]
        pivot = m[r][c]
        m[r] = [value / pivot for value in m[r]]
        for k in range(n_rows):
            if k != r and m[k][c] != 0:
                factor = m[k][c]
                m[k] = [a - factor * b for a, b in zip(m[k], m[r])]
        pivots.append(c)
        r += 1
    return m, pivots

def nullspace_basis(rows):
    """One basis vector of null(A) per free column. Returns (basis, pivot columns, free columns)."""
    R, pivots = rref(rows)
    n_cols = len(rows[0])
    free = [c for c in range(n_cols) if c not in pivots]
    basis = []
    for f in free:
        v = [Fraction(0)] * n_cols
        v[f] = Fraction(1)                      # this free variable is 1, the other free ones are 0
        for row_number, p in enumerate(pivots):
            v[p] = -R[row_number][f]            # pivot variable = minus the entry in the free column
        basis.append(v)
    return basis, pivots, free

def times(rows, v):
    """The matrix-vector product, one row at a time."""
    return [sum(a * b for a, b in zip(row, v)) for row in rows]

A = [[1, 2, 0, 1],
     [0, 0, 1, 1],
     [1, 2, 1, 2]]
basis, pivots, free = nullspace_basis(A)
print("pivot columns:", pivots, " free columns:", free)
for v in basis:
    print("null vector", [str(value) for value in v], " A times it:", [str(value) for value in times(A, v)])

print()
print("matrix                    m  n  rank  nullity  rank+nullity")
examples = {
    "3-by-4 example": A,
    "[[1,0,1],[0,1,1]]": [[1, 0, 1], [0, 1, 1]],
    "[[1,2,3]]": [[1, 2, 3]],
    "[[1,2],[2,4]]": [[1, 2], [2, 4]],
    "identity 3-by-3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
for name, rows in examples.items():
    basis, pivots, free = nullspace_basis(rows)
    m, n = len(rows), len(rows[0])
    print(f"{name:<25} {m}  {n}  {len(pivots):>4}  {len(basis):>7}  {len(pivots) + len(basis):>12}")
```
<!-- out:025-13 -->
```text
pivot columns: [0, 2]  free columns: [1, 3]
null vector ['-2', '1', '0', '0']  A times it: ['0', '0', '0']
null vector ['-1', '0', '-1', '1']  A times it: ['0', '0', '0']

matrix                    m  n  rank  nullity  rank+nullity
3-by-4 example            3  4     2        2             4
[[1,0,1],[0,1,1]]         2  3     2        1             3
[[1,2,3]]                 1  3     1        2             3
[[1,2],[2,4]]             2  2     1        1             2
identity 3-by-3           3  3     3        0             3
```

- `R, pivots = rref(rows)` reduces the matrix and returns the pivot column numbers, as in snippet 025-07.
- `free = [c for c in range(n_cols) if c not in pivots]` lists the columns that are not pivot columns. For the example it is `[1, 3]`: columns two and four.
- `v = [Fraction(0)] * n_cols` starts a vector of n zeros. `v[f] = Fraction(1)` sets the chosen free variable to one. The other free variables stay zero.
- `for row_number, p in enumerate(pivots):` walks through the pivot columns together with a counter: `enumerate` yields (0, first pivot column), (1, second pivot column), and so on. In reduced form, pivot number `row_number` sits in row `row_number`.
- `v[p] = -R[row_number][f]` is back substitution in reduced form. Row `row_number` of Rx = 0 says: x_p plus (its entry in each free column) times (that free variable), summed over all free columns, equals 0. No other pivot variable appears, because a pivot column has zeros outside its pivot row. The line before set x_f = 1 and every other free variable to 0, so only one free term survives: x_p + R[row][f]·1 = 0, and x_p = −R[row][f]. For f = 1 (column two): row 0 of R is (1, 2, 0, 1), which says x₁ + 2x₂ + x₄ = 0; with x₂ = 1 and the other free variable x₄ = 0 it gives x₁ = −2. Row 1 is (0, 0, 1, 1), which says x₃ + x₄ = 0; it gives x₃ = −0 = 0.
- `times(rows, v)` multiplies the **original** matrix by the vector. `sum(a * b for a, b in zip(row, v))` is one row times the vector.
- The first part of the output shows the two basis vectors found by hand, (−2, 1, 0, 0) and (−1, 0, −1, 1), and that A sends each to (0, 0, 0).
- The table then checks rank + nullity for five matrices. In every row the last column equals n. Compare the m and n columns for the first three matrices: the total never equals m unless m happens to equal n.

**Picture.**

![A stacked bar chart for five matrices. Each bar has a solid blue lower part labelled with the rank and a hatched orange upper part labelled with the nullity. The label above each bar gives n, the number of columns, and it equals the height of the bar.](../../figures/025_rank_nullity_bars.png)

Look first at the total height of each bar and the label above it: the height equals n, the number of columns of that matrix. The horizontal axis lists five matrices with their shapes (rows × columns). The vertical axis counts columns. The solid blue part is the rank (pivot columns); the hatched orange part is the nullity (free columns). Solid versus hatched carries the same information as the colours. The last bar has no orange part: the identity has nullity zero. The title says the total is n, not the number of rows m; for the last two matrices, which are square, m = n, so there the total equals m as well. Conclude: every column is counted once, as a pivot column or as a free column, so the two parts always add up to the width.

**Common mistake.** The wrong move is to subtract the rank from the number of rows.

<!-- run:025-14 -->
```python
rows = [[1, 0, 1],
        [0, 1, 1]]
m, n = len(rows), len(rows[0])
rank = 2
print("rows m =", m, "  columns n =", n, "  rank =", rank)
print("wrong: m - rank =", m - rank, " (this would claim that only the zero vector is sent to zero)")
print("right: n - rank =", n - rank)
v = (-1, -1, 1)
print("A times (-1, -1, 1) =", [sum(a * b for a, b in zip(row, v)) for row in rows])
```
<!-- out:025-14 -->
```text
rows m = 2   columns n = 3   rank = 2
wrong: m - rank = 0  (this would claim that only the zero vector is sent to zero)
right: n - rank = 1
A times (-1, -1, 1) = [0, 0]
```

The wrong formula gives nullity 0, which would mean the map is injective. The last line shows a nonzero vector that A sends to zero, so the nullity is at least 1. How to notice: a null vector is an *input*, so the count of null directions must be compared with the number of input components, n. The repair: say the theorem with its meaning each time, "rank plus nullity equals the number of columns".

#### Nonidentifiability: when data cannot tell two parameter vectors apart

**Say it aloud.** `Xθ` is read "X theta": the matrix X times the parameter vector θ (the Greek letter theta). "θ is **identifiable** from the predictions" means "only one θ produces these predictions".

**How to think about it.** Here the roles change, and it helps to say them aloud. X is a table of data: one row per example, one column per feature. θ is the vector of parameters, one per feature. The product Xθ is the vector of predictions, one per example. In the equation Xθ = (predictions), the *unknown* is θ. So the nullspace of X is a set of *parameter changes*. If Xv = 0 with v ≠ 0, then X(θ + v) = Xθ + Xv = Xθ: the parameter vector θ + v predicts the same numbers on these examples. The data in X cannot tell θ from θ + v. By rank-nullity this happens exactly when rank(X) is less than the number of columns (parameters).

What it does not say: the predictions are well defined and unique. Only the parameters behind them are not.

**By hand, every step.** Three examples, two features, and the second feature is a copy of the first.

```text
X = [1 1]
    [2 2]
    [3 3]
```

1. Find a null vector: Xv = (v₁ + v₂, 2v₁ + 2v₂, 3v₁ + 3v₂). All three entries are zero exactly when v₁ + v₂ = 0. Take v = (1, −1).
2. Take θ = (1, 2). Predictions: Xθ = (1×1 + 1×2, 2×1 + 2×2, 3×1 + 3×2) = (3, 6, 9).
3. Move θ by 2v: θ' = (1 + 2×1, 2 + 2×(−1)) = (3, 0).
4. Predictions: Xθ' = (1×3 + 1×0, 2×3 + 2×0, 3×3 + 3×0) = (3, 6, 9). The same.
5. Count: X has n = 2 columns. Its columns are multiples of each other, so rank = 1. Nullity = 2 − 1 = 1. One direction of parameter change is invisible.

**In Python, line by line.** NumPy.

<!-- run:025-15 -->
```python
import numpy as np

X = np.array([[1.0, 1.0],
              [2.0, 2.0],
              [3.0, 3.0]])          # two features that are copies of each other
theta_a = np.array([1.0, 2.0])
v = np.array([1.0, -1.0])
theta_b = theta_a + 2 * v
print("X @ v =", X @ v)
print("theta_a =", theta_a, " predictions:", X @ theta_a)
print("theta_b =", theta_b, " predictions:", X @ theta_b)
rank = int(np.linalg.matrix_rank(X))
print("rank:", rank, " columns:", X.shape[1], " nullity:", X.shape[1] - rank)
```
<!-- out:025-15 -->
```text
X @ v = [0. 0. 0.]
theta_a = [1. 2.]  predictions: [3. 6. 9.]
theta_b = [3. 0.]  predictions: [3. 6. 9.]
rank: 1  columns: 2  nullity: 1
```

- `X` is a 3-by-2 array of floats: three examples (rows), two features (columns).
- `theta_a + 2 * v` scales `v` by 2 and adds it to `theta_a`, entry by entry. `theta_b` holds `[3., 0.]`.
- `X @ v` prints three zeros: v is a null vector of X.
- The two prediction lines print the same array, `[3. 6. 9.]`, for two different parameter vectors.
- `X.shape[1]` is the number of columns. The nullity is computed as columns minus rank, which is the rank-nullity theorem used as a formula.

**Why a researcher cares.** Three concrete places.

- *Duplicate or dependent features.* If one input feature is a combination of others, a linear model's weights are not determined by the data. Different training runs can return different weights with the same predictions, and reading meaning into one weight is then an error. The fully worked problem 6 at the end of this lesson is the standard case: an **intercept** column (a column whose entry is 1 in every row, so its weight is added to every prediction) plus a full set of **one-hot** columns (one column per category, holding 1 in the rows of that category and 0 elsewhere, so each row has exactly one 1 among them). The one-hot columns add up to the intercept column, which is a dependence.
- *More parameters than examples.* If X has more columns than rows, then rank ≤ (number of rows) < (number of columns), so the nullity is at least one, always. A linear model with more parameters than training examples has infinitely many parameter vectors with the same training predictions. Which one an algorithm returns is decided by the algorithm, not by the data. The original text makes this point: adding a selection rule does not prove that the data determined the answer.
- *Null space of a weight matrix.* For an m-by-n weight matrix of rank r, the reachable outputs form a space of dimension r, and the invisible input changes form a nullspace of dimension n − r. Completing a basis of the column space to a basis of ℝᵐ needs m − r more vectors. That output count equals nullity only when m = n; even then the input and output directions need not be the same vectors. This qualifies the wording in section 17.2 of [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md). The lesson's matrix with rows (1, 0, 1) and (0, 1, 1) reaches every (u, v) from input (u, v, 0): it has 2 − 2 = 0 missing output dimensions, yet nullity 3 − 2 = 1, with nullspace spanned by (−1, −1, 1). [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) (lines 68 to 75) builds a rank-one 2-by-2 matrix and shows that it sends the direction (1, −2) to zero. Section 15 of [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md) works the same 2-by-3 matrix as this lesson.

What goes wrong when this is misunderstood: a researcher compares the *weights* of two trained models to decide whether they learned the same thing, when the weights are not identifiable and only the predictions are comparable.

## Python calculation

Predict the result before running. The chosen matrix's equations make its action explicit, so this block does not require a general solver. Lists store coordinate order; `zip` pairs corresponding components.

```python
x_particular = [2, 3, 0]
null_vector = [-1, -1, 1]
t = 4
x = [p + t * v for p, v in zip(x_particular, null_vector)]
print(x)
print([x[0] + x[2], x[1] + x[2]])
print([null_vector[0] + null_vector[2],
       null_vector[1] + null_vector[2]])
```

Expect `[-2, -1, 4]`, `[2, 3]`, `[0, 0]`. Try t=0 and t=−1 and explain why the output stays fixed. These finite checks illustrate the general symbolic solution rather than proving it for every t.

### Step by step: the calculation above, one line at a time

**Say it aloud.** The line `x = [p + t * v for p, v in zip(x_particular, null_vector)]` is read "x is the list of p plus t times v, for each pair p, v taken from x-particular zipped with null-vector". By meaning: "x equals the particular solution plus t times the null vector, computed one component at a time". The mathematics it carries out is x = x_p + t·v.

The line `print([x[0] + x[2], x[1] + x[2]])` is read "print the list holding x zero plus x two, and x one plus x two". By meaning: "print Ax", because row one of A is (1, 0, 1), which adds the first and third components, and row two is (0, 1, 1), which adds the second and third.

**How to think about it.** Before running code that claims to show a mathematical fact, ask four things.

1. *Which mathematical object does each name hold?* `x_particular` is x_p = (2, 3, 0). `null_vector` is v = (−1, −1, 1). `t` is the free parameter. `x` is one member of the solution family.
2. *Where is the matrix?* It never appears as data. Its action is written into the two expressions `x[0] + x[2]` and `x[1] + x[2]`. The code works for this one matrix only.
3. *What should the output be, before I run it?* For t = 4: x = (2 − 4, 3 − 4, 0 + 4) = (−2, −1, 4); Ax = (−2 + 4, −1 + 4) = (2, 3); Av = (−1 + 1, −1 + 1) = (0, 0).
4. *What does a matching output prove?* That the claim holds for the values of t that were run. The algebra (the t cancels) proves it for all t.

**By hand, every step.** Trace the list comprehension for t = 4. `zip` gives three pairs (p, v).

1. First pair (2, −1): p + t·v = 2 + 4×(−1) = 2 − 4 = −2.
2. Second pair (3, −1): 3 + 4×(−1) = 3 − 4 = −1.
3. Third pair (0, 1): 0 + 4×1 = 4.
4. So `x` is `[-2, -1, 4]`.
5. `x[0] + x[2]` = −2 + 4 = 2. `x[1] + x[2]` = −1 + 4 = 3. The second printed line is `[2, 3]`.
6. For the null vector: `null_vector[0] + null_vector[2]` = −1 + 1 = 0 and `null_vector[1] + null_vector[2]` = −1 + 1 = 0. The third printed line is `[0, 0]`.

Why the output stays fixed when t changes (the question the original text asks): with a general t, x = (2 − t, 3 − t, t). Then x[0] + x[2] = (2 − t) + t = 2 and x[1] + x[2] = (3 − t) + t = 3. The −t from the first two components cancels the +t from the third. That cancellation is the statement Av = 0, multiplied by t.

**In Python, line by line.** The original program, with the pairs printed and three values of t in a loop.

<!-- run:025-16 -->
```python
x_particular = [2, 3, 0]
null_vector = [-1, -1, 1]
print("pairs from zip:", list(zip(x_particular, null_vector)))
for t in [4, 0, -1]:
    x = [p + t * v for p, v in zip(x_particular, null_vector)]
    output = [x[0] + x[2], x[1] + x[2]]
    print("t =", t, " x =", x, " A x =", output)
print("A v =", [null_vector[0] + null_vector[2],
                null_vector[1] + null_vector[2]])
```
<!-- out:025-16 -->
```text
pairs from zip: [(2, -1), (3, -1), (0, 1)]
t = 4  x = [-2, -1, 4]  A x = [2, 3]
t = 0  x = [2, 3, 0]  A x = [2, 3]
t = -1  x = [3, 4, -1]  A x = [2, 3]
A v = [0, 0]
```

- `x_particular = [2, 3, 0]` binds a list of three integers. A list keeps its order, so position 0 is the first coordinate.
- `list(zip(x_particular, null_vector))` shows what `zip` produces: the list of pairs `[(2, -1), (3, -1), (0, 1)]`. `zip` alone gives a one-pass stream of pairs; `list(...)` collects them so that they can be printed.
- `for t in [4, 0, -1]:` runs the three indented lines once for each value of t.
- `x = [...]` builds a new list on each pass; the old `x` is replaced. After the first pass `x` is `[-2, -1, 4]`.
- `output = [x[0] + x[2], x[1] + x[2]]` computes Ax for this A. On every pass it is `[2, 3]`.
- With t = 0, x equals x_p. With t = −1, x = (3, 4, −1).
- The last line computes Av and prints `[0, 0]`.

**Common mistake.** The wrong move is to give `zip` two lists of different lengths. `zip` stops at the end of the shorter list and reports nothing.

<!-- run:025-17 -->
```python
x_particular = [2, 3, 0]
short_null = [-1, -1]            # the third component was forgotten
x = [p + 4 * v for p, v in zip(x_particular, short_null)]
print(x, "has", len(x), "components; a vector in this problem has 3")
try:
    x = [p + 4 * v for p, v in zip(x_particular, short_null, strict=True)]
except ValueError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:025-17 -->
```text
[-2, -1] has 2 components; a vector in this problem has 3
ValueError - zip() argument 2 is shorter than argument 1
```

The first print shows a list of two numbers and no error: the third component was dropped without any message. Later code that reads `x[2]` would then fail with an `IndexError`, far from the cause. How to notice: check `len(x)` against the expected number of components. The repair: pass `strict=True` to `zip`. Then Python raises a `ValueError` at the line with the mistake, as the second print shows.

## Mental model

Span describes reachable directions; independence removes redundant directions; a basis gives unique coordinates. A matrix's column space describes visible outputs, while its nullspace describes invisible input changes. A “lost direction” belongs to a particular map; it need not be irrelevant to another map or a different dataset.

## Speaking the language

Read `null(A)` as “the nullspace of A, all input vectors mapped to zero.” Say “a basis for the column space,” “coordinates relative to this basis,” “rank two,” and “nullity one.” Distinguish a zero vector, a zero-dimensional space, a zero matrix, and the scalar zero.

## Translation practice

“Changing parameters by v does not change these outputs” becomes `X(θ+v)=Xθ` when Xv=0. “Find basis coordinates” means solve a linear-combination equation. Repair “three listed vectors mean dimension three”: some may be dependent, and a list may fail to span the intended space.

## Exercises

1. Is `{(x,y):x+y=0}` a subspace of ℝ²? What about x+y=1?
2. Give a basis and dimension for `{(a,b,c):c=2a−b}`.
3. Are (1,2),(2,4) independent? Supply the coefficient relation.
4. Find coordinates of (5,1) relative to (1,1),(1,−1).
5. For A=[1 2 3], find rank and a nullspace basis.
6. An injective map goes from ℝ⁴ into ℝ³. Can it be linear? Use rank-nullity and output dimension.
7. For the displayed 2-by-3 A, solve Ax=(−1,4). State a particular solution and the full family.
8. Explain why selecting pivot columns from a reduced matrix need not return a basis for the original column space.

## Worked solutions

1. The first is the span of (1,−1), so yes. The second excludes zero and is an affine line, not a subspace.
2. `(a,b,2a−b)=a(1,0,2)+b(0,1,−1)`. The two generators are independent by their first two coordinates, so form a basis of dimension two.
3. Dependent: `2(1,2)−(2,4)=0`, with nonzero coefficients.
4. Solve u+v=5 and u−v=1: u=3,v=2. Coordinates are (3,2).
5. Rank one. Set x₂=s,x₃=t, giving x₁=−2s−3t; basis `(−2,1,0),(−3,0,1)`, nullity two.
6. No. Rank cannot exceed three, so nullity is at least one and the map is not injective.
7. Particular (−1,4,0), all solutions `(−1−t,4−t,t)` for real t. Multiplication gives the same output for every t.
8. Row operations transform all output coordinates. They preserve dependence relations and pivot indices but can move the column space itself. Choose the corresponding original columns.

## Checkpoint

Explain why Ax=b can have a unique solution for some b only if the homogeneous system has no nonzero solution. If x_p is a solution and v is a nonzero null vector, x_p+v is a different solution. Then distinguish existence, uniqueness, and the number of independent output directions.

[Previous lesson](024_elimination_and_linear_systems.md) · [Next lesson](026_determinants_and_eigenvalues.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a matrix or a set of vectors appears.

1. **What are the shapes?** For a matrix: m rows, n columns. Inputs have n entries; outputs have m entries. Say which space each vector lives in before doing anything else.
2. **Is this set a subspace?** Does it contain zero? Is it closed under every `au+bv`, negative scalars included? If it is a solution set of Ax = b with b ≠ 0, it is not.
3. **What does this list span?** Which vectors can be reached, and which equation describes them?
4. **Is this list independent?** Solve "combination = zero vector". Do not judge by pairs.
5. **What is the rank?** Row-reduce and count pivots. For floats, at which tolerance?
6. **What is the nullspace?** n − rank free variables; one basis vector per free variable. What input changes are invisible?
7. **Existence or uniqueness?** "Is b reachable?" is about the column space. "Is the solution the only one?" is about the nullspace. Keep the two apart.
8. **Relative to which basis are these coordinates?** A coordinate list means nothing until the basis is named.
9. **Did I check in the original problem?** Multiply the original matrix by each claimed null vector; test each claimed basis vector for membership.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- [Chapter 17, section 17.2](../../../tutorial/17_linear_algebra_deeper.md): column space, rank and null space of a weight matrix, with the picture of a rank-one matrix that flattens the plane onto a line.
- [Chapter 17, section 17.3](../../../tutorial/17_linear_algebra_deeper.md): the rank of a product is at most the smaller rank. It measures the d-by-d feature-space product W_Q W_Kᵀ; the same bound applies to the L-by-L unscaled, unmasked scores QKᵀ, with d, d_k and L defined in the attention-head example above.
- [Chapter 17, section 17.9](../../../tutorial/17_linear_algebra_deeper.md): LoRA, a weight change stored as a product of two thin matrices.
- [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py): `numerical_rank` at line 54; the rank-two and rank-one 2-by-2 examples and the null direction at lines 68 to 75.
- [Math foundations 2, sections 15 to 17](../../../tutorial/00_math_foundations_2_linear_algebra.md): column space, nullspace and rank; independence and bases; change of basis.

### A small investigation

**Question.** If B is a d-by-r matrix and A is an r-by-d matrix, the product BA is d-by-d. What is its rank?

**Prediction, written before running.** The exact product BA has rank at most r, because every output is a combination of the r columns of B (problem 7 below proves the bound). The experiment instead measures the numerical rank of the product computed by NumPy. In Part 1 I predict that its default tolerance will report rank r in every trial: I expect these random factors to have no exact dependence and no rounding effect large enough to change the count. This is a prediction about the calculation, not a consequence of the exact bound. For entries that are only 0 or 1, coincidences are common, so in Part 2 I predict some reported ranks below r.

**Method.** Part 1: d = 8; for each r in 1, 2, 4, 8, draw 20 pairs (B, A) with standard normal entries from a seeded generator, and record the numerical rank of `B @ A` with NumPy's default tolerance. Part 2: d = 4, r = 2, entries 0 or 1 with equal chance, 200 trials; count how often each numerical rank occurs. The small integer products in Part 2 are exact, but the rank calculation still uses a floating-point threshold.

**Criterion, decided before running.** The prediction for Part 1 holds if the set of reported numerical ranks for each r is exactly {r}. The prediction for Part 2 holds if no numerical rank above 2 occurs and at least one below 2 occurs.

<!-- run:025-18 -->
```python
import numpy as np

rng = np.random.default_rng(0)
d = 8
print("Part 1: Gaussian entries, d = 8, 20 trials for each r")
for r in [1, 2, 4, 8]:
    ranks = []
    for trial in range(20):
        B = rng.standard_normal((d, r))
        A = rng.standard_normal((r, d))
        ranks.append(int(np.linalg.matrix_rank(B @ A)))
    print("  r =", r, " ranks seen:", sorted(set(ranks)), " nullity of B @ A:", d - ranks[0])

print("Part 2: entries 0 or 1, d = 4, r = 2, 200 trials")
counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
for trial in range(200):
    B = rng.integers(0, 2, size=(4, 2))
    A = rng.integers(0, 2, size=(2, 4))
    counts[int(np.linalg.matrix_rank(B @ A))] += 1
print("  how often each rank occurred:", counts)
```
<!-- out:025-18 -->
```text
Part 1: Gaussian entries, d = 8, 20 trials for each r
  r = 1  ranks seen: [1]  nullity of B @ A: 7
  r = 2  ranks seen: [2]  nullity of B @ A: 6
  r = 4  ranks seen: [4]  nullity of B @ A: 4
  r = 8  ranks seen: [8]  nullity of B @ A: 0
Part 2: entries 0 or 1, d = 4, r = 2, 200 trials
  how often each rank occurred: {0: 0, 1: 71, 2: 129, 3: 0, 4: 0}
```

New NumPy lines: `np.random.default_rng(0)` makes a random number generator with seed 0, so the same numbers are drawn on every run. `rng.standard_normal((d, r))` draws a d-by-r array of numbers from the standard normal distribution (the bell curve with mean zero and spread one). "Normal" and "Gaussian" are two names for the same distribution, which is why the printed line says "Gaussian entries". `rng.integers(0, 2, size=(4, 2))` draws integers that are at least 0 and less than 2, so each entry is 0 or 1.

**Result.** Part 1: for every r the only numerical rank reported is r. The printed "nullity" is 8 minus that reported rank, a numerical estimate. For r = 2 the estimate is 6. The exact product bound guarantees a nullspace of dimension at least 6; this floating-point run alone does not prove that its exact dimension is 6. Part 2: numerical rank 2 occurred 129 times and numerical rank 1 occurred 71 times out of 200; no rank above 2 occurred. Both criteria are met.

**What would have changed my mind.** A reported numerical rank above r would fail the experimental criterion. It would make me check input representation, multiplication roundoff, the rank calculation and its tolerance, as well as the code. Rounded multiplication can produce a matrix whose rank exceeds the exact product's rank; this does not contradict the theorem about the exact product. A rank below r in Part 1 would make me check exact dependence, rounding and the tolerance before assigning a cause. I would compare an exact product of the stored inputs with the rounded product and inspect the singular values. What the experiment does not show: finite trials do not prove the exact rank bound. The proof is problem 7.

### Say it in one minute

"A subspace is a set of vectors that contains zero and is closed under linear combinations. The span of a list is everything you can build from it. A list is independent when the only combination that gives zero is the all-zero one; a basis is an independent list that spans, and it gives every vector exactly one coordinate list. All bases of a space have the same length, the dimension. For a matrix A with n columns, the column space is the set of reachable outputs and its dimension is the rank; the nullspace is the set of inputs sent to zero and its dimension is the nullity. Row reduction sorts the columns into pivot columns and free columns: the pivot columns of the original A are a basis of the column space, each free variable gives one basis vector of the nullspace, and so rank plus nullity equals n. If Ax = b has a solution, all its solutions are that one plus any null vector. In machine learning a nonzero nullspace of the data matrix means different parameters give the same predictions, and a low rank means a matrix acts through a few directions only."

## More practice, fully worked

### Problem 1 (routine, by hand)

Is S = {(x, y, z) : x − 2y + z = 0} a subspace of ℝ³? If it is, give a basis and the dimension.

**Solution.**

1. Zero check: for (0, 0, 0), 0 − 2×0 + 0 = 0. Zero is in S.
2. Closure. Let u = (u₁, u₂, u₃) and v = (v₁, v₂, v₃) be in S, so u₁ − 2u₂ + u₃ = 0 and v₁ − 2v₂ + v₃ = 0. Let a, b be real.
3. The components of au + bv are (au₁ + bv₁, au₂ + bv₂, au₃ + bv₃).
4. Test membership: (au₁ + bv₁) − 2(au₂ + bv₂) + (au₃ + bv₃).
5. Expand and regroup by a and b: a(u₁ − 2u₂ + u₃) + b(v₁ − 2v₂ + v₃). (distributive law)
6. Each bracket is zero by step 2: a×0 + b×0 = 0. So au + bv is in S. S is a subspace.
7. Basis: solve the equation for x: x = 2y − z. The variables y and z are free. Set y = s, z = t: the general member is (2s − t, s, t).
8. Split by parameter: (2s − t, s, t) = s(2, 1, 0) + t(−1, 0, 1).
9. The two vectors (2, 1, 0) and (−1, 0, 1) span S (step 8). They are independent: in positions two and three they read (1, 0) and (0, 1). So they are a basis, and dim S = 2.
10. Check: 2 − 2×1 + 0 = 0 and −1 − 2×0 + 1 = 0. Both are in S.

S is the nullspace of the one-row matrix [1 −2 1]: rank 1, nullity 3 − 1 = 2, which agrees.

### Problem 2 (by hand)

For the matrix below find the rank, a basis of the column space and a basis of the nullspace.

```text
A = [1 2 3]
    [2 4 6]
    [1 1 1]
```

**Solution.**

1. Column one: pivot 1 in row one. `R₂←R₂−2R₁`: (2−2, 4−4, 6−6) = (0, 0, 0). `R₃←R₃−R₁`: (1−1, 1−2, 1−3) = (0, −1, −2).
2. Column two: row two has 0 there, row three has −1. Swap rows two and three.

```text
    [1  2  3]
    [0 −1 −2]
    [0  0  0]
```

3. Pivots in columns one and two. Rank = 2.
4. Basis of col(A): columns one and two of the original A: (1, 2, 1) and (2, 4, 1).
5. Nullspace: x₃ = t is free. Row two: −x₂ − 2t = 0, so x₂ = −2t. Row one: x₁ + 2x₂ + 3x₃ = 0, so x₁ = −2(−2t) − 3t = 4t − 3t = t.
6. x = (t, −2t, t) = t(1, −2, 1). Basis of the nullspace: (1, −2, 1). Nullity = 1.
7. Check with the original A: row one 1 − 4 + 3 = 0; row two 2 − 8 + 6 = 0; row three 1 − 2 + 1 = 0.
8. Check the count: rank + nullity = 2 + 1 = 3 = n.
9. Read the null vector as a relation among columns: 1·(column 1) − 2·(column 2) + 1·(column 3) = 0, so column 3 = −(column 1) + 2(column 2) = −(1, 2, 1) + (4, 8, 2) = (3, 6, 1). That is column three of A.

### Problem 3 (find and repair the error)

A student writes: "The vectors v₁ = (1, 2, 3), v₂ = (4, 5, 6), v₃ = (7, 8, 9) are independent, because none of them is a multiple of another. So they form a basis of ℝ³."

**Solution.** The reason given is the pairwise test, which is valid for two vectors only. The repair is to test the whole list.

1. Look at differences: v₂ − v₁ = (3, 3, 3) and v₃ − v₂ = (3, 3, 3).
2. The two differences are equal: v₃ − v₂ = v₂ − v₁.
3. Move everything to one side: v₁ − 2v₂ + v₃ = 0.
4. Check: first components 1 − 8 + 7 = 0; second 2 − 10 + 8 = 0; third 3 − 12 + 9 = 0.
5. The coefficients 1, −2, 1 are not all zero, so the list is dependent. It is not a basis of ℝ³.
6. Repaired statement: "The three vectors are dependent, since v₁ − 2v₂ + v₃ = 0. Their span has dimension two, and (v₁, v₂) is a basis of that span (two vectors, neither a multiple of the other)."

The coding problem below confirms this with a program.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and with no symbols on a board, why a basis for the column space is taken from the original matrix and not from the reduced one.

**Model answer.** "Row operations can change column vectors and can move their span. A reduced column need not be an output the original matrix can produce. Some columns can stay fixed, and sometimes the whole column space stays the same. What row operations always preserve is the list of relations among the columns. If the third column equals the first plus the second before reducing, it still does after. So the reduction is a way to find out *which* columns are redundant and which are independent, and that answer is a list of positions. I use those positions to pick columns out of the original matrix. In the lesson's example the reduced pivot columns span the floor plane where the third coordinate is zero, while the real column space is a tilted plane, so using the reduced columns would give a wrong subspace."

### Problem 5 (coding)

Write a function `independent(vectors)` that returns `True` exactly when the list of vectors is linearly independent. Test it on the lists from this lesson and on problem 3.

**Solution.** Put the vectors as the columns of a matrix. The list is independent exactly when the equation "combination = zero" has only the zero solution, which means no free column, which means every column is a pivot column. SymPy's `rref` returns the pivot columns.

<!-- run:025-19 -->
```python
import sympy as sp

def independent(vectors):
    """True when the list of vectors is linearly independent."""
    A = sp.Matrix(vectors).T              # each vector becomes one column
    reduced, pivots = A.rref()            # pivots: the pivot column numbers
    return len(pivots) == len(vectors)    # independent: every column is a pivot column

print(independent([(1, 0, 1), (0, 1, 1)]))
print(independent([(1, 0, 1), (0, 1, 1), (1, 1, 2)]))
print(independent([(1, 2, 3), (4, 5, 6), (7, 8, 9)]))
print(independent([(1, 0), (0, 1), (1, 1)]))
print(independent([(0, 0, 0)]))
print(independent([(2, 3)]))
```
<!-- out:025-19 -->
```text
True
False
False
False
False
True
```

Line by line: `sp.Matrix(vectors)` builds a matrix with one vector per **row**; `.T` is the transpose (lesson 023), which turns rows into columns, so each vector becomes a column. `A.rref()` returns the reduced matrix and the tuple of pivot columns. The comparison asks whether the number of pivot columns equals the number of vectors. Reading the six outputs: the plane basis is independent; adding v₃ = v₁ + v₂ makes it dependent; the list of problem 3 is dependent; three vectors in ℝ² are always dependent (at most two pivots fit in two rows); a list holding only the zero vector is dependent; a list holding one nonzero vector is independent.

### Problem 6 (machine learning)

A linear model predicts a number from three features: an intercept (always 1), `is_cat` (1 for a cat, 0 otherwise) and `is_dog` (1 for a dog, 0 otherwise). Every animal in the data is a cat or a dog, and the data contain at least one cat and at least one dog. Show that the weights are not identifiable, find the nullspace, and repair the design.

**Solution.**

1. For every row, is_cat + is_dog = 1 = intercept. So (column 1) − (column 2) − (column 3) = 0 in every row.
2. That is a null vector of the data matrix X: v = (1, −1, −1). X has 3 columns and its rank is at most 2, so by rank-nullity the nullity is at least 1.
3. The rank is exactly 2. Every row of X is either a cat row (1, 1, 0) or a dog row (1, 0, 1), and both kinds occur. Take one of each: their first and third entries are (1, 0) and (1, 1). Look at columns 1 and 3 only: if a·(column 1) + b·(column 3) = 0, the cat row gives a·1 + b·0 = 0, so a = 0, and the dog row gives a + b = 0, so b = 0. So columns 1 and 3 are independent and rank(X) ≥ 2. With step 2, rank(X) = 2 and nullity(X) = 3 − 2 = 1, so the nullspace is exactly span{(1, −1, −1)}.
4. Meaning: adding c to the intercept weight and subtracting c from both animal weights changes no prediction. For a cat row: (w₀ + c) + (w_cat − c) = w₀ + w_cat.
5. So the question "what is the weight of is_cat?" has no answer from this data: any value is possible, compensated by the other two.
6. Repair: drop one of the dependent columns (for example is_cat). The remaining columns, intercept and is_dog, are columns 1 and 3, which step 3 showed to be independent. So the nullity is zero, and the weights are determined by the predictions.
7. Where the assumption "at least one cat and at least one dog" was used: in step 3. Without it the repair fails. If every row is a cat, then after dropping is_cat the is_dog column is all zeros, and 0·(intercept) + 1·(is_dog) = 0 is a dependence (rank 1, nullity 1). If every row is a dog, the two remaining columns are equal, and 1·(intercept) − 1·(is_dog) = 0 (rank 1, nullity 1). In both cases the full X has rank 1 and nullity 2, so (1, −1, −1) alone does not span its nullspace.

<!-- run:025-20 -->
```python
import numpy as np

# columns: intercept, is_cat, is_dog  (every animal is exactly one of the two)
X = np.array([[1.0, 1.0, 0.0],
              [1.0, 0.0, 1.0],
              [1.0, 1.0, 0.0],
              [1.0, 0.0, 1.0]])
v = np.array([1.0, -1.0, -1.0])
rank = int(np.linalg.matrix_rank(X))
print("X @ v =", X @ v)
print("rank:", rank, " columns:", X.shape[1], " nullity:", X.shape[1] - rank)
theta = np.array([0.0, 4.0, 9.0])
for c in [0.0, 4.0, -10.0]:
    other = theta + c * v
    print("weights", other, " predictions", X @ other)
X_fixed = X[:, [0, 2]]             # keep the intercept and is_dog
print("after dropping is_cat: rank", int(np.linalg.matrix_rank(X_fixed)), " columns", X_fixed.shape[1])
```
<!-- out:025-20 -->
```text
X @ v = [0. 0. 0. 0.]
rank: 2  columns: 3  nullity: 1
weights [0. 4. 9.]  predictions [4. 9. 4. 9.]
weights [4. 0. 5.]  predictions [4. 9. 4. 9.]
weights [-10.  14.  19.]  predictions [4. 9. 4. 9.]
after dropping is_cat: rank 2  columns 2
```

Three very different weight vectors give the same four predictions. `X[:, [0, 2]]` selects every row and the columns numbered 0 and 2. After the repair the rank equals the number of columns, so the nullspace is `{0}`. This situation has a common name in statistics, the "dummy variable trap". The same idea explains why a model with an intercept and a complete set of one-hot columns needs a constraint or a dropped column before its weights can be interpreted.

### Problem 7 (hard: a proof)

Let B have n columns and let A be a matrix for which the product AB is defined. Prove that rank(AB) ≤ rank(B) and rank(AB) ≤ rank(A). Then explain why a product through an r-wide middle has rank at most r.

**Solution.** First a small fact used twice.

*Fact: if S and T are subspaces with every vector of S also in T, and T is finite-dimensional, then S is finite-dimensional and dim S ≤ dim T.* Proof, in two parts.

First, S has a finite basis. (The hypothesis is about T only, so this needs showing.)

1. Any independent list of vectors of S is also an independent list of vectors of T. A basis of T is a spanning list of T with dim T vectors. The exchange bound says the independent list has at most dim T vectors.
2. Build a list inside S: start with the empty list (independent, with span `{0}`). While some vector of S lies outside the span of the current list, append one such vector. Each append keeps the list independent (the argument "Why appending keeps independence" in the dimension section).
3. By step 1 the list never has more than dim T vectors, so the appending stops after at most dim T appends.
4. It stops only when no vector of S lies outside the span, that is, when the list spans S. (Its span is inside S by closure.) So the final list is an independent list that spans S: a finite basis of S.

Second, the bound. The basis of S just built is an independent list of vectors of T, so by step 1 its length, dim S, is at most dim T.

*Part 1: rank(AB) ≤ rank(B).*

1. Take any x in null(B): Bx = 0.
2. Then (AB)x = A(Bx) = A0 = 0. (matrix multiplication is composition, lesson 023; a linear map sends zero to zero)
3. So x is in null(AB). Every vector of null(B) is in null(AB).
4. By the fact: nullity(B) ≤ nullity(AB).
5. B and AB have the same number of columns, n. (the product AB has as many columns as B)
6. Rank-nullity for each: rank(B) = n − nullity(B) and rank(AB) = n − nullity(AB).
7. Subtracting a larger number leaves a smaller result: rank(AB) = n − nullity(AB) ≤ n − nullity(B) = rank(B).

*Part 2: rank(AB) ≤ rank(A).*

1. Take any vector in col(AB). It has the form (AB)x for some x.
2. (AB)x = A(Bx), which is A applied to the vector Bx. So it is in col(A).
3. Every vector of col(AB) is in col(A). By the fact: rank(AB) = dim col(AB) ≤ dim col(A) = rank(A).

*The r-wide middle.* Let B be d-by-r and A be r-by-d, as in the investigation and in LoRA. The product BA is d-by-d. By Part 2 with the roles renamed, rank(BA) ≤ rank(B). B has r columns, so rank(B) ≤ r. Therefore rank(BA) ≤ r, whatever the entries are. Where each hypothesis was used: the exchange bound in the fact; rank-nullity in Part 1, step 6; the equal column counts in Part 1, step 5.

Compare with the investigation: with d = 8 and r = 2, snippet 025-18 reported numerical rank 2 for B @ A in all 20 trials. Those observations agree with the exact bound; they do not prove it.

## Notebook

The companion notebook is the workbench for this lesson: [pq025_spaces_bases_rank_and_nullspace.ipynb](../../../notebooks/prereq_steps/pq025_spaces_bases_rank_and_nullspace.ipynb). It follows the order of the lesson. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. The numbers you can change are marked `# <- edit me`. It draws the six figures of this lesson, adds plots that respond to your own vectors and matrices, and ends with five "Try it" exercises, each with a worked answer cell that runs. The editable source is the paired file `pq025_spaces_bases_rank_and_nullspace.py` in the same folder.

## Sources

Every URL below was opened on 2026-12-08, and the stated fact was confirmed on the page.

**Primary sources**

1. Dan Margalit and Learner Rabinoff, *Interactive Linear Algebra*, section "Subspaces", https://textbooks.math.gatech.edu/ila/subspaces.html (accessed 2026-12-08). States the three-part subspace test, that a span is a subspace, and the definitions of column space (a subspace of ℝᵐ) and null space (a subspace of ℝⁿ). Used in the sections on vector spaces, span and nullspace.
2. The same book, section "Linear Independence", https://textbooks.math.gatech.edu/ila/linear-independence.html (accessed 2026-12-08). States the definition through the trivial solution, that a set is dependent if and only if one vector is in the span of the others, and that a set containing the zero vector is dependent. Used in the section on independence.
3. The same book, section "Basis and Dimension", https://textbooks.math.gatech.edu/ila/dimension.html (accessed 2026-12-08). States that all bases of a subspace have the same number of vectors, that the pivot columns of A form a basis of the column space, the warning that this means the pivot columns of the original matrix and not of its reduced form, and that the vectors attached to the free variables form a basis of the null space. Used in the sections on dimension and rank-nullity.
4. The same book, section "The Rank Theorem", https://textbooks.math.gatech.edu/ila/rank-thm.html (accessed 2026-12-08). States the definitions of rank and nullity and the theorem rank(A) + nullity(A) = n for a matrix with n columns. Used in the section on rank-nullity.
5. NumPy v2.5 Manual, `numpy.linalg.matrix_rank`, https://numpy.org/doc/2.5/reference/generated/numpy.linalg.matrix_rank.html (accessed 2026-12-08). States that the rank is computed with the SVD method as the number of singular values greater than a tolerance, and gives the default tolerance `S.max() * max(M, N) * eps`. Its notes say the threshold accounts for "numerical errors of the SVD computation"; it does not certify an exact product computed before the rank call. Used for snippets 025-08, 025-10, 025-15, 025-18 and 025-20 and the investigation's interpretation.
6. NumPy v2.5 Manual, `numpy.linalg.solve`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html (accessed 2026-12-08). States that it solves a linear matrix equation and that the matrix must be square and of full rank. Used for snippet 025-06.
7. NumPy v2.5 Manual, `numpy.matmul`, https://numpy.org/doc/stable/reference/generated/numpy.matmul.html (accessed 2026-12-08). States that the `@` operator is shorthand for `np.matmul` on arrays and how a one-dimensional argument is treated. Used for every snippet with `@`.
8. Python 3.13 documentation, `fractions`, https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08). States that the module supports rational number arithmetic and that a float argument is converted with its exact binary value. Used for the exact snippets.
9. Python 3.13 documentation, built-in function `zip`, https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). States that `zip` stops when the shortest iterable is exhausted. Used for snippet 025-17.
10. SymPy 1.14.0 documentation, tutorial "Matrices", https://docs.sympy.org/latest/tutorials/intro-tutorial/matrices.html (accessed 2026-12-08). States that `rref` returns a tuple of the reduced matrix and the pivot column indices, and that `nullspace` returns a list of column vectors that span the nullspace. Used for snippets 025-08 and 025-19 and in the notebook.
11. Edward J. Hu and others, "LoRA: Low-Rank Adaptation of Large Language Models", https://arxiv.org/abs/2106.09685 (submitted 17 June 2021; accessed 2026-12-08). The abstract states that LoRA "freezes the pre-trained model weights and injects trainable rank decomposition matrices". Used in "Why a researcher cares" for rank and in the investigation.
12. Merriam-Webster, "nullity", https://www.merriam-webster.com/dictionary/nullity (accessed 2026-12-08). Gives the pronunciation "ˈnə-lə-tē", with stress on the first syllable. Used in the spoken reading in the nullspace section.

**Secondary sources to expand with**

- Sheldon Axler, *Linear Algebra Done Right*, fourth edition, https://linear.axler.net/ (accessed 2026-12-08; the page states that the edition is Open Access). A proof-first treatment of vector spaces, span, independence, bases and dimension for abstract spaces, beyond ℝⁿ.
- Gilbert Strang, MIT OpenCourseWare 18.06 *Linear Algebra* (Spring 2010), https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/ (accessed 2026-12-08). Video lectures on matrix theory; the course page lists systems of equations and vector spaces among its subjects. Adds many worked elimination examples.
- The main tutorial of this repository: [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md), sections 15 to 17, and [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md). They add the machine learning uses.

**Unverified**

- The term "dummy variable trap" in problem 6 is common usage in statistics teaching; no page was opened to confirm a primary source for the name. The mathematics in the problem is checked by snippet 025-20 and does not depend on the name.
- The contents of individual chapters of Axler's book were not opened (only the book's home page was), so no theorem number from it is cited.

[Previous lesson](024_elimination_and_linear_systems.md) · [Next lesson](026_determinants_and_eigenvalues.md) · [Course map](../../COURSE_MAP.md)
