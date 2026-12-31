# 022 Dot products norms and projections

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic and each proof by hand with one operation per step, the same calculation in Python explained line by line (plain loops first, then NumPy with the shape printed), and a picture. Run every snippet yourself and predict its output before you run it. Most examples use the same two vectors, `u=(3,1)` and `v=(1,2)`, so that you can watch one pair go through the dot product, the norm, the angle, the two inequalities and the projection.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 021. You need vector components, scalar multiplication, sums, completing the square, real square roots, and the trigonometry of lesson 017. All vectors in a displayed dot product have the same positive dimension. We use real coordinates; complex inner products require conjugation and will need their own conventions.

## Learning goals

Calculate dot products, Euclidean norms, and distances. Explain orthogonality without confusing it with statistical independence. Prove the Cauchy–Schwarz inequality and use it to justify the triangle inequality. Derive a projection onto one nonzero direction by minimizing squared error, and identify its coefficient, vector, and residual.

## A dot product returns a scalar

For u and v in ℝ^d, define the **dot product**:

```text
u·v = Σ_{k=1}^d u_k v_k.
```

Multiply corresponding components, then sum. With `u=(1,2,−1)` and `v=(3,0,4)`, the dot product is `3+0−4=−1`. The result is one real number, not a vector. The componentwise product `(3,0,−4)` is an intermediate collection, not the dot product itself.

For real vectors, the scalar arithmetic gives:

```text
u·v = v·u
u·(v+w) = u·v+u·w
(au)·v = a(u·v).
```

The second identity follows by expanding each term `u_k(v_k+w_k)` and regrouping finite sums. Combining these identities lets us expand a dot product of sums just as we distribute a product of real expressions, while preserving the distinction between scalar and vector outputs.

A weighted score `w·x` is therefore a dot product. Its numerical value depends on scales and coordinates. If a feature changes from meters to centimeters, keeping its weight unchanged generally changes the score. Maintaining the same model may require changing the weight inversely. An algebraic formula does not choose the correct feature scaling for an application.

### Step by step: a dot product returns a scalar

This part slows down the definition `u·v = Σ u_k v_k`, the three laws, the proof of the second law, and the weighted score `w·x` with its dependence on units.

**Say it aloud.** Read `u·v = Σ_{k=1}^d u_k v_k` in two ways.

- Symbol by symbol: "u dot v equals the sum, for k from one to d, of u sub k times v sub k."
- By meaning: "multiply the two vectors position by position, then add all the products; the answer is one number."
- Say "u dot v". Do not say "u times v": that suggests a result of the same kind as the inputs, and lesson 021 warned that two vectors written side by side have no product defined. The dot is part of the notation and must be written.
- Other names for the same operation, which you will meet in papers and in code: **inner product** and **scalar product**. Some texts write it `uᵀv` ("u transpose v") or `⟨u,v⟩` ("the inner product of u and v").
- Read `(au)·v = a(u·v)` as "the dot product of a u with v equals a times the dot product of u with v": a scalar can be moved out of a dot product.

**How to think about it.**

1. What kind of object is `u·v`? A scalar: one real number. Two vectors go in, one number comes out.
2. When is it defined? Only when u and v have the same number of components, as with addition. Each component needs a partner.
3. What is fixed and what varies? Inside the sum, the index k runs over the positions. Each product uses one position only: `u₁` never multiplies `v₂`.
4. What does the size of the answer tell you? A large positive value means that the big components of u sit in the same positions as big components of v with the same signs. A negative value means that the signs disagree where the components are large. Zero means that the positive and negative products cancel exactly. The section on angles makes this precise.
5. What would change the answer? Scaling either vector (the answer scales by the same factor), changing the units of one feature, or reordering the components of one vector and not the other.
6. What is the smallest example? In `ℝ¹`, `(3)·(4)=12`: ordinary multiplication.
7. What is it not saying? It is not the componentwise product `(u₁v₁,...,u_dv_d)`, which is a vector. It does not measure "similarity" on a fixed scale: scaling u by c multiplies `u·v` by c. If `u·v≠0`, its absolute value grows without bound as `|c|` grows. If `u·v=0`, it stays zero: `(c,0)·(0,1)=c·0+0·1=0` for every real c. With positive c, a negative dot product stays negative.

**By hand, every step.** Use `u=(1,2,−1)` and `v=(3,0,4)`.

Task A: `u·v`.

1. Check the shapes: both have 3 components. The dot product is defined.
2. Position 1: `u₁v₁=1·3=3`.
3. Position 2: `u₂v₂=2·0=0`.
4. Position 3: `u₃v₃=(−1)·4=−4`.
5. Add the three products: `3+0=3`, then `3+(−4)=−1`.
6. Answer: `u·v=−1`.
7. Check by a different route, `v·u`: `3·1+0·2+4·(−1)=3+0−4=−1`. The same number, as the first law says.

Task B: check `u·(v+w)=u·v+u·w` with `w=(2,1,1)`.

1. `v+w=(3+2,0+1,4+1)=(5,1,5)`.
2. Left side: `u·(v+w)=1·5+2·1+(−1)·5=5+2−5=2`.
3. `u·w=1·2+2·1+(−1)·1=2+2−1=3`.
4. Right side: `u·v+u·w=−1+3=2`.
5. Both sides are 2.

Task C: check `(au)·v=a(u·v)` with `a=2`.

1. `2u=(2,4,−2)`.
2. Left side: `(2u)·v=2·3+4·0+(−2)·4=6+0−8=−2`.
3. Right side: `2(u·v)=2·(−1)=−2`.
4. Both sides are −2.

The proof of `u·(v+w)=u·v+u·w`, slowed down.

- What is to be shown: two real numbers are equal.
- What may be assumed: u, v, w are in the same `ℝ^d`; the definitions of vector addition and of the dot product; the distributive law `a(b+c)=ab+ac` for real numbers; and that the terms of a finite sum may be reordered and regrouped (the commutative and associative laws of addition from lesson 002, applied to a sum with finitely many terms).

1. `u·(v+w)=Σ_k u_k (v+w)_k`. (Definition of the dot product, applied to the vectors u and `v+w`.)
2. `(v+w)_k=v_k+w_k`. (Definition of vector addition.)
3. So `u·(v+w)=Σ_k u_k(v_k+w_k)`. (Substitute step 2 into step 1.)
4. `u_k(v_k+w_k)=u_kv_k+u_kw_k` for each k. (Distributive law for real numbers.)
5. So `u·(v+w)=Σ_k (u_kv_k+u_kw_k)`.
6. `Σ_k (u_kv_k+u_kw_k)=Σ_k u_kv_k+Σ_k u_kw_k`. (Regroup a finite sum: add all the first parts, then all the second parts. For d = 2 this says `(a₁+b₁)+(a₂+b₂)=(a₁+a₂)+(b₁+b₂)`.)
7. The two sums on the right are `u·v` and `u·w`. (Definition of the dot product, twice.)
8. Therefore `u·(v+w)=u·v+u·w`.

Where each hypothesis is used: "same d" in steps 1, 2 and 7, where each operation must be defined; the real-number law in step 4; finiteness of the sum in step 6. The first law, `u·v=v·u`, reduces to `u_kv_k=v_ku_k` in each position. The third, `(au)·v=a(u·v)`, reduces to `(au_k)v_k=a(u_kv_k)` and then to taking the common factor a out of the sum.

Task D: the weighted score and units. Let `x=(1.8,12)` be (height in meters, duration in seconds) and let the weights be `w=(2,1/2)`.

1. Score: `w·x=2·1.8+(1/2)·12=3.6+6=9.6`.
2. Now record the same height in centimeters: `x′=(180,12)`.
3. Same weights: `w·x′=2·180+(1/2)·12=360+6=366`. The person did not change. The score changed from 9.6 to 366.
4. To keep the model the same, divide the height weight by 100: `w′=(0.02,1/2)`.
5. `w′·x′=0.02·180+(1/2)·12=3.6+6=9.6`. The original score returns.
6. The rule: if a feature is multiplied by a nonzero number c, dividing its weight by c keeps the product the same, because `(w_k/c)(cx_k)=w_kx_k`. The condition `c≠0` is needed because `w_k/c` does not exist for `c=0`. When the product `w_kx_k` is not zero, dividing by c is the only change of that one weight that keeps the product. (When `x_k=0` the product is 0 whatever the weight is.)

**In Python, line by line.** Plain Python first: a loop with a running total that prints every pass. Then the one-line form.

<!-- run:022-01 -->
```python
u = (1, 2, -1)
v = (3, 0, 4)

total = 0
for k in range(len(u)):
    product = u[k] * v[k]
    total = total + product
    print("k =", k, ":", u[k], "*", v[k], "=", product, "  running total =", total)
print("u . v =", total)

one_line = sum(u[k] * v[k] for k in range(len(u)))
print("one line:", one_line)


def dot(a, b):
    if len(a) != len(b):
        raise ValueError(f"cannot dot: {len(a)} components and {len(b)} components")
    return sum(x * y for x, y in zip(a, b))


w = (2, 1, 1)
v_plus_w = tuple(v[k] + w[k] for k in range(3))
print("v . u =", dot(v, u))
print("u . (v + w) =", dot(u, v_plus_w), "  u . v + u . w =", dot(u, v) + dot(u, w))
print("(2u) . v =", dot(tuple(2 * x for x in u), v), "  2 (u . v) =", 2 * dot(u, v))
try:
    dot((1, 2), (3, 4, 5))
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:022-01 -->
```text
k = 0 : 1 * 3 = 3   running total = 3
k = 1 : 2 * 0 = 0   running total = 3
k = 2 : -1 * 4 = -4   running total = -1
u . v = -1
one line: -1
v . u = -1
u . (v + w) = 2   u . v + u . w = 2
(2u) . v = -2   2 (u . v) = -2
ValueError: cannot dot: 2 components and 3 components
```

- Line 4, `total = 0`: the running total starts at zero, the number that changes nothing when added.
- Line 5: `k` takes the values 0, 1, 2. Python index k is mathematical position k+1.
- Line 6: `product` holds the product for the current position. On the first pass it is `1 * 3`.
- Line 7: the new total is the old total plus the product. Say: "total is assigned total plus product."
- Line 8: prints the pass. Compare the three printed lines with steps 2 to 5 of Task A.
- Line 11: the same calculation in one expression. `sum(...)` adds the values that the generator expression produces. Say: "the sum of u at k times v at k, for k in range of the length of u."
- Lines 15 to 18: a function `dot`. Line 16 checks the lengths; line 17 raises a clear error when they differ. Line 18 pairs the entries with `zip` and adds the products; the check above it is what makes `zip` safe here, because `zip` alone would silently stop at the shorter input.
- Lines 23 to 25: the three laws on these numbers: −1 both ways; 2 on both sides; −2 on both sides.
- Lines 26 to 29: a 2-component and a 3-component vector reach the `raise` line.

Now the same in NumPy, with every shape printed. A dot product takes two arrays of shape `(d,)` and returns one number, whose shape is the empty tuple `()`.

<!-- run:022-02 -->
```python
import numpy as np

u = np.array([1, 2, -1])
v = np.array([3, 0, 4])
print("u shape", u.shape, " v shape", v.shape)

products = u * v
print("u * v =", products, " shape", products.shape)
print("sum of the products =", products.sum())

d1 = np.dot(u, v)
d2 = u @ v
print("np.dot(u, v) =", d1, " shape", d1.shape, " ndim", d1.ndim)
print("u @ v        =", d2)

w = np.array([2.0, 0.5])
x_m = np.array([1.8, 12.0])
x_cm = np.array([180.0, 12.0])
w_fixed = np.array([0.02, 0.5])
print("score, meters              :", round(float(w @ x_m), 10))
print("score, centimeters         :", round(float(w @ x_cm), 10))
print("score, cm with weight / 100:", round(float(w_fixed @ x_cm), 10))
```

<!-- out:022-02 -->
```text
u shape (3,)  v shape (3,)
u * v = [ 3  0 -4]  shape (3,)
sum of the products = -1
np.dot(u, v) = -1  shape ()  ndim 0
u @ v        = -1
score, meters              : 9.6
score, centimeters         : 366.0
score, cm with weight / 100: 9.6
```

- Lines 3 to 5: two one-axis arrays of shape `(3,)`.
- Line 7: for arrays, `*` multiplies matching entries. `products` is the intermediate NumPy array `[ 3  0 -4]`, shape `(3,)` (an array, not a Python list: `u` and `v` were built with `np.array`, and for two Python lists `*` would raise `TypeError`). This is not yet the dot product.
- Line 9: `.sum()` adds the entries: −1.
- Line 11: `np.dot(u, v)` does both steps. For two one-axis arrays it returns their inner product.
- Line 12: the operator `@` between two one-axis arrays gives the same number. Say "u at v" when reading code aloud, or "u dot v" by meaning. Lesson 023 defines what `@` does for tables; `code/transformer.py` uses it.
- Line 13: the result's shape is `()` and its `ndim` is 0: a single number with no axes.
- Lines 16 to 22: Task D. The three scores are 9.6, 366.0 and 9.6. `round(..., 10)` removes float rounding noise in the last digits for display.

**Picture.**

![A table with a row for u = (1, 2, −1), a row for v = (3, 0, 4) and a row of products 3, 0, −4, one column per position k = 1, 2, 3; an arrow leads from the row of products to a single box holding −1, labelled u · v.](../../figures/022_dot_terms.png)

Read the picture column by column first. In each column the top number times the middle number gives the bottom entry: `1·3=3`, `2·0=0`, `(−1)·4=−4`. Then read the bottom row from left to right and add: `3+0+(−4)=−1`, the single box on the right. The columns are the positions k. Conclude: the dot product has two stages, multiply within a position and add across positions, and only the final single number is the dot product.

**Common mistake.** Stopping after the first stage. In NumPy, `u * v` is the componentwise product, a vector. It looks like "u times v", it runs without error, and it is not the dot product. A second trap is a pair of arrays whose lengths differ.

<!-- run:022-03 -->
```python
import numpy as np

u = np.array([1, 2, -1])
v = np.array([3, 0, 4])
print("u * v       =", u * v, " shape", (u * v).shape, " <- a vector, not the dot product")
print("np.dot(u, v) =", np.dot(u, v), " shape", np.dot(u, v).shape, " <- the dot product")

short = np.array([3, 0])
try:
    np.dot(u, short)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:022-03 -->
```text
u * v       = [ 3  0 -4]  shape (3,)  <- a vector, not the dot product
np.dot(u, v) = -1  shape ()  <- the dot product
ValueError: shapes (3,) and (2,) not aligned: 3 (dim 0) != 2 (dim 0)
```

How to notice the first trap: print the shape. A dot product of two vectors has shape `()`. If you see `(3,)`, you have the componentwise product. The repair is `np.dot(u, v)`, `u @ v`, or `(u * v).sum()`. In the second case NumPy raises `ValueError` and names both shapes; "not aligned" means that the lengths that must match do not.

**Why a researcher cares.** The attention score between a query and a key is exactly this dot product. [Chapter 6, section 6.3, Step 2](../../../tutorial/06_attention_intuition.md) writes `S_ij = q_i·k_j` and computes `S₁₂=[2,0]·[2,0]=4` by hand. In `code/transformer.py`, line 57, the expression `q @ k.transpose(-2, -1)` computes that dot product for every query and every key at once, and `code/01_attention_numpy.py` line 43 is the NumPy version. The paper's sentence is: "We compute the dot products of the query with all keys, divide each by √d_k". Here `d_k` (read "d sub k" or "d k") is the number of components of each query and each key; the sentence before it in the paper says "The input consists of queries and keys of dimension d_k". So `√d_k` is one fixed number for the whole model, the same for every pair. Two more places use the same operation: a neuron's score `z=w·x+b` ([Chapter 3, section 3.1](../../../tutorial/03_neural_networks_from_zero.md)), and the output layer, where the score of each word is the dot product of the final vector with that word's embedding ([Chapter 7, section 7.3](../../../tutorial/07_transformer_architecture.md)). Task D is the research warning: a dot-product score depends on the scale of each input feature, so a change in preprocessing (meters to centimeters, or one normalization to another) changes every score while the code and the shapes stay the same.

## The Euclidean norm measures size

The **Euclidean norm** is:

```text
||v|| = √(v·v) = √(Σ_k v_k²).
```

The double bars denote a norm; they do not count set members. Squared components are nonnegative, so the root exists. The norm equals zero exactly when every component is zero. For v=(2,−3,6), `||v||=√49=7`. In geometric coordinates with perpendicular axes and one common length unit, this is the displacement's length.

The **squared norm** is `||v||²=v·v`. It often simplifies an objective because it avoids a square root, but its units are squared. The distance between two coordinate points is `||Q−P||`. For P=(1,−2) and Q=(4,2), the difference is (3,4), giving distance five and squared distance twenty-five.

Scaling obeys `||av||=|a| ||v||`, since the squared norm of av is `a²Σ_k v_k²`. The absolute value is necessary: multiplying by −2 doubles length; it does not create a negative length. For any nonzero v, `v/||v||` has norm one and is called a **unit vector**. The zero vector cannot be normalized this way because its norm is zero.

### Step by step: the Euclidean norm measures size

This part slows down the norm, the squared norm, the distance between two points, the scaling rule `||av||=|a| ||v||` with its proof, and unit vectors.

**Say it aloud.** Read `||v|| = √(v·v) = √(Σ_k v_k²)` in two ways.

- Symbol by symbol: "the norm of v equals the square root of v dot v, which equals the square root of the sum over k of v sub k squared."
- By meaning: "square every component, add the squares, take the square root; the result is the length of v."
- Say "the norm of v" or "the length of v". The full name is **Euclidean norm**; you will also meet "two-norm" and "L two norm" and the notation `||v||₂`. All four mean this formula.
- Do not read the double bars as "absolute value of v". The absolute value `|a|` is for one number. For a vector in `ℝ¹` the two agree, `||(a)||=√(a²)=|a|`, which is why the notations look alike.
- Read `||v||²` as "the squared norm of v" or "norm of v, squared". It equals `v·v`, with no square root.
- Read `||Q−P||` as "the norm of Q minus P": the distance from P to Q.

**How to think about it.**

1. What kind of object is `||v||`? A scalar that is never negative. One vector goes in, one nonnegative number comes out.
2. When is it defined? For every vector. The sum of squares is never negative, so the square root exists.
3. When is it zero? Only for the zero vector. A sum of squares is zero only when every square is zero, because one positive square cannot be cancelled by the others (none is negative).
4. What are its units? If all components are in meters, the norm is in meters and the squared norm in square meters. If the components have different units (meters and seconds), the formula still gives a number, and that number is not a physical length.
5. What does scaling do? `||av||=|a| ||v||`: doubling the vector doubles the norm, and so does multiplying by −2.
6. What is the smallest example? `||(3,4)||=√(9+16)=√25=5`, a right triangle with legs 3 and 4, measured with the distance formula of lesson 016.
7. What is it not saying? The norm keeps no information about direction. `(3,4)`, `(−3,4)`, `(5,0)` and `(0,−5)` all have norm 5.

**By hand, every step.**

Task A: `||v||` for `v=(2,−3,6)`.

1. Square each component: `2²=4`, `(−3)²=9`, `6²=36`. (A negative number squared is positive.)
2. Add the squares: `4+9=13`, then `13+36=49`.
3. Take the square root: `√49=7`, because `7·7=49`.
4. Answer: `||v||=7`, and the squared norm is `||v||²=49`.
5. Check by a different route: the squared norm is `v·v=2·2+(−3)·(−3)+6·6=4+9+36=49`. The same.

Task B: the distance between `P=(1,−2)` and `Q=(4,2)`.

1. Displacement, end minus start: `Q−P=(4−1,2−(−2))=(3,4)`.
2. Squares: `3²=9`, `4²=16`.
3. Sum: `9+16=25`. This is the squared distance.
4. Root: `√25=5`. This is the distance.
5. Check: the distance from Q to P must be the same. `P−Q=(−3,−4)`, squares 9 and 16, sum 25, root 5.

Task C: scaling. Compute `||−2v||` for `v=(2,−3,6)` directly, then by the rule.

1. `−2v=(−4,6,−12)`.
2. Squares: 16, 36, 144.
3. Sum: `16+36+144=196`.
4. Root: `√196=14`, because `14·14=196`.
5. By the rule: `|−2|·||v||=2·7=14`. The same.

The proof of `||av||=|a| ||v||`, slowed down.

- What is to be shown: two nonnegative numbers are equal.
- What may be assumed: a is real; the definitions of scalar multiplication and of the norm; `√(xy)=√x·√y` for nonnegative x and y; and `√(a²)=|a|` for every real a.

1. Component k of `av` is `av_k`. (Definition of scalar multiplication, lesson 021.)
2. Its square is `(av_k)²=a²v_k²`. (A product squared is the product of the squares.)
3. `||av||²=Σ_k a²v_k²`. (Definition of the squared norm.)
4. `Σ_k a²v_k²=a²Σ_k v_k²`. (Take the common factor `a²` out of the sum: distributive law.)
5. So `||av||²=a²||v||²`.
6. Take square roots. Both sides are nonnegative, so the roots exist: `||av||=√(a²||v||²)`.
7. `√(a²||v||²)=√(a²)·√(||v||²)`. (Root of a product of nonnegative numbers.)
8. `√(a²)=|a|` and `√(||v||²)=||v||`. (The first needs the absolute value: for `a=−2`, `√((−2)²)=√4=2`, not −2. The second needs none, because a norm is already nonnegative.)
9. Therefore `||av||=|a| ||v||`.

Task D: the unit vector in the direction of `v=(3,4)`.

1. `||v||=5` (Task B's numbers).
2. `v≠0`, so the norm is not zero and division is allowed.
3. Multiply v by the scalar `1/5`: `(3/5,4/5)`.
4. Check that the result has norm one: squares `9/25` and `16/25`; sum `25/25=1`; root 1.
5. Why it always works: by the scaling rule with `a=1/||v||`, which is positive, `||(1/||v||)v||=(1/||v||)·||v||=1`.
6. For the zero vector the norm is 0, step 2 fails, and `0/0` is not defined. No choice of direction is available for a vector that has none.

**In Python, line by line.** Plain Python with the `math` module, then exact fractions for the unit vector.

<!-- run:022-04 -->
```python
import math
from fractions import Fraction

v = (2, -3, 6)
squares = []
for x in v:
    squares.append(x * x)
    print("component", x, " squared", x * x)
sum_of_squares = sum(squares)
print("sum of squares (the squared norm):", sum_of_squares)
print("norm:", math.sqrt(sum_of_squares))
print("math.hypot gives the same:", math.hypot(*v))


def norm(a):
    return math.sqrt(sum(x * x for x in a))


P = (1, -2)
Q = (4, 2)
diff = tuple(Q[k] - P[k] for k in range(2))
print("Q - P =", diff, " squared distance", sum(x * x for x in diff), " distance", norm(diff))

scaled = tuple(-2 * x for x in v)
print("norm of -2v:", norm(scaled), "  |-2| * norm of v:", abs(-2) * norm(v))

w = (3, 4)
length = Fraction(5)
unit = tuple(Fraction(x) / length for x in w)
print("unit vector:", ", ".join(str(x) for x in unit))
print("its squared norm:", sum(x * x for x in unit))
```

<!-- out:022-04 -->
```text
component 2  squared 4
component -3  squared 9
component 6  squared 36
sum of squares (the squared norm): 49
norm: 7.0
math.hypot gives the same: 7.0
Q - P = (3, 4)  squared distance 25  distance 5.0
norm of -2v: 14.0   |-2| * norm of v: 14.0
unit vector: 3/5, 4/5
its squared norm: 1
```

- Lines 5 to 8: the loop squares one component per pass and stores the square in the list `squares`.
- Line 9: `sum(squares)` adds them: 49.
- Line 11: `math.sqrt(49)` returns the float `7.0`. `math.sqrt` always returns a float, even when the root is a whole number.
- Line 12: `math.hypot` computes the Euclidean norm directly. The star in `*v` unpacks the tuple, so the call is `math.hypot(2, -3, 6)`.
- Lines 15 and 16: a function `norm` for reuse. Say: "norm returns the square root of the sum of x times x, for x in a."
- Lines 19 to 22: the distance of Task B: the displacement `(3, 4)`, the squared distance 25, the distance `5.0`.
- Lines 24 and 25: Task C: both values are `14.0`.
- Lines 27 to 31: Task D with exact fractions. `Fraction(x) / length` divides exactly. The unit vector prints as `3/5, 4/5` and its squared norm is exactly 1.

Now NumPy. The function is `np.linalg.norm` ("n p dot lin alg dot norm"; `linalg` is NumPy's linear-algebra module).

<!-- run:022-05 -->
```python
import numpy as np

v = np.array([2.0, -3.0, 6.0])
print("v shape", v.shape)
print("v * v =", v * v, " sum", (v * v).sum(), " sqrt", np.sqrt((v * v).sum()))
n = np.linalg.norm(v)
print("np.linalg.norm(v) =", n, " shape", n.shape)
print("sqrt(v @ v)       =", np.sqrt(v @ v))

unit = v / n
print("unit vector:", unit, " shape", unit.shape, " its norm:", round(float(np.linalg.norm(unit)), 12))

X = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 1.0]])
print("X shape", X.shape)
row_norms = np.linalg.norm(X, axis=1)
print("norm of each row:", row_norms, " shape", row_norms.shape)
```

<!-- out:022-05 -->
```text
v shape (3,)
v * v = [ 4.  9. 36.]  sum 49.0  sqrt 7.0
np.linalg.norm(v) = 7.0  shape ()
sqrt(v @ v)       = 7.0
unit vector: [ 0.28571429 -0.42857143  0.85714286]  shape (3,)  its norm: 1.0
X shape (3, 2)
norm of each row: [ 5. 10.  1.]  shape (3,)
```

- Line 5: the three stages written out: squares `[ 4.  9. 36.]`, their sum `49.0`, the root `7.0`.
- Line 6: `np.linalg.norm(v)` does all three. For a one-axis array its default is this lesson's Euclidean norm.
- Line 7: the result has shape `()`: one number.
- Line 8: the definition `√(v·v)` gives the same value.
- Line 10: `v / n` divides every component by the number `n`: scalar multiplication by `1/n`. The shape stays `(3,)`.
- Lines 13 to 16: a table of three vectors, one per row, shape `(3, 2)`. `axis=1` tells NumPy to compute one norm along each row. The result has shape `(3,)`: one norm per row, `[5. 10. 1.]`.

**Picture.**

![Left: points P = (1, −2) and Q = (4, 2) joined by an arrow of length 5, with a dashed horizontal leg of 3 and a dash-dot vertical leg of 4 meeting at a right angle. Right: the arrow v = (3, 4) and a short thick arrow (0.6, 0.8) in the same direction, ending on a dotted circle of radius 1.](../../figures/022_norm.png)

Left panel first. The solid arrow from P to Q is the displacement `(3,4)`. The dashed leg is the change in x (3) and the dash-dot leg is the change in y (4); the small square marks the right angle between them. The arrow is the long side of that right triangle, so its length is `√(3²+4²)=5`. The norm formula is the Pythagorean theorem applied to the components. Right panel: the long arrow is `v=(3,4)` with norm 5. The short thick arrow is `v/5=(0.6,0.8)`. It points the same way and ends on the dotted circle, which holds every point at distance 1 from the origin. Conclude: normalizing keeps the direction and sets the length to one.

**Common mistake.** Two of them, both silent in NumPy. First: normalizing a vector that might be the zero vector. Second: asking for the norm of a table of vectors and forgetting `axis`, which returns one number for the whole table.

<!-- run:022-06 -->
```python
import warnings

import numpy as np

zero = np.array([0.0, 0.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = zero / np.linalg.norm(zero)
print("zero / norm(zero) =", result)
for wmsg in caught:
    print(wmsg.category.__name__ + ":", wmsg.message)

X = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 1.0]])
print("norm(X) with no axis:", round(float(np.linalg.norm(X)), 6), " <- one number for the whole table")
print("norm(X, axis=1)     :", np.linalg.norm(X, axis=1), " <- one norm per row")


def normalize(v):
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("cannot normalize the zero vector")
    return v / n


try:
    normalize(zero)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:022-06 -->
```text
zero / norm(zero) = [nan nan]
RuntimeWarning: invalid value encountered in divide
norm(X) with no axis: 11.224972  <- one number for the whole table
norm(X, axis=1)     : [ 5. 10.  1.]  <- one norm per row
ValueError: cannot normalize the zero vector
```

`nan` means "not a number": the result of dividing zero by zero in the NumPy array above. Plain Python's `0.0 / 0.0` instead raises `ZeroDivisionError`. NumPy prints a warning (captured here with the `warnings` module so that the snippet can show its text) and continues; a `nan` propagates through operations such as addition and multiplication, but not every operation. For `n=float("nan")`, `n+1` and `n*2` give `nan`, whereas `n**0` gives `1.0` and `n==0` gives `False`. How to notice: use `np.isnan(n)`, which gives `True` here; a Boolean comparison alone need not expose a `nan`. The repair is a check before dividing, as in `normalize`. Many libraries add a tiny positive number to the denominator instead; that avoids the `nan` and returns a vector whose norm is not one, so it hides the case and does not solve it. For the second mistake: with no `axis`, `np.linalg.norm` treats the table's six entries as one long vector, `√(9+16+36+64+0+1)=√126≈11.225`. How to notice: print the shape of the result; you wanted `(3,)` and got `()`.

**Why a researcher cares.** Norms are how the size of a vector is controlled during training. The **loss** is the number training tries to reduce; model **parameters** are the numbers training adjusts. The **gradient vector** has one entry per parameter. Each entry is the local rate of change of the loss as that parameter changes while the others stay fixed. A positive entry means that sufficiently small positive changes to that parameter increase the loss, with the others held fixed. The training scripts of this repository limit the norm of this vector with `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` (`code/01_first_taste.py` line 236 and `code/03_train_tiny_gpt.py` line 143): if the norm of the whole gradient exceeds 1, the gradient is scaled by a positive scalar so that its norm becomes 1 (up to a tiny safety term in the denominator) and its direction is unchanged. That uses the unit-vector construction of this section. The implemented multiplier is `min(1/(total_norm + 1e-6), 1)`. At `total_norm=1` it is `1000000/1000001≈0.999999000001` (rounded to twelve decimal places), so the safety term also causes a tiny reduction at the limit. The scaling rule explains a detail of `code/transformer.py` line 222: multiplying an embedding by `√d_model` multiplies its norm by exactly `√d_model`. And [Chapter 2, section 2.3](../../../tutorial/02_math_from_zero.md) computes a norm, `√(4+1+9)=√14≈3.74`, on the way to cosine similarity. When a norm is taken over the wrong axis, a model normalizes across the batch where it should normalize each vector, the shapes may still broadcast, and the only symptom is worse results.

## Orthogonality and angles

Two vectors are **orthogonal** when their dot product is zero. For `(1,2)` and `(2,−1)`, the dot product is `2−2=0`. With nonzero geometric vectors in orthonormal coordinates, this means a right angle. Here **orthonormal coordinates** means perpendicular coordinate axes with the same unit scale.

The zero vector is orthogonal to every vector by the algebraic definition. It does not determine a direction, so an angle involving it is undefined. This separates a universally applicable zero-dot-product test from an angle interpretation requiring nonzero inputs.

For nonzero geometric u and v with angle θ between them,

```text
u·v = ||u|| ||v|| cos θ.
```

To justify the geometric formula, place one triangle side of length a along the horizontal axis. A second side of length b at angle θ ends at `(b cos θ,b sin θ)`. Their endpoint separation squared is `(a−b cos θ)²+(b sin θ)²=a²+b²−2ab cos θ`, using `sin²θ+cos²θ=1`. This is the **law of cosines**. Compare it with the dot-product expansion `||u−v||²=||u||²−2u·v+||v||²` to obtain the formula above.

Positive dot product therefore means an angle less than 90 degrees, including zero; negative means an angle greater than 90 degrees, up to 180. Neither sign measures causal influence. In data analysis, orthogonality of coordinate vectors does not by itself establish statistical independence of random variables; that probability concept will be taught later.

### Step by step: orthogonality and angles

This part slows down the definition of orthogonal vectors, the expansion of `||u−v||²`, the law of cosines, the formula `u·v=||u|| ||v|| cos θ`, and how to compute an angle.

**Say it aloud.**

- Read "u and v are orthogonal" by meaning as "the dot product of u and v is zero". In a drawing with perpendicular axes of equal scale, say also "u is perpendicular to v". The symbol `u ⊥ v` is read "u perp v" or "u is orthogonal to v".
- Read `u·v = ||u|| ||v|| cos θ` symbol by symbol: "u dot v equals the norm of u times the norm of v times cosine theta." By meaning: "the dot product is the product of the two lengths, multiplied by the cosine of the angle between the arrows." The cosine is a number from −1 to 1, so it can keep the product (at 0 degrees, cosine 1), shrink it, make it zero (at 90 degrees) or make it negative (above 90 degrees). Do not say "reduced by the cosine": at 0 degrees nothing is reduced, and above 90 degrees the sign changes.
- Read `θ` as "theta": the angle between the two vectors, from 0 to 180 degrees (0 to π radians, lesson 017).
- Do not say "orthogonal means unrelated" or "independent". Orthogonal is a statement about one sum of products being zero. Statistical independence is a different concept, which the probability lessons define.

**How to think about it.**

1. What kind of statement is "u and v are orthogonal"? A yes-or-no statement about a pair of vectors, decided by one number: is `u·v` equal to zero?
2. What kind of object is θ? A real number, an angle. It is defined only when both vectors are nonzero, because the zero vector has no direction.
3. What is fixed and what varies in `u·v=||u|| ||v|| cos θ`? With the two lengths fixed, the dot product depends only on the angle: largest (`+||u|| ||v||`) at 0 degrees, zero at 90 degrees, most negative (`−||u|| ||v||`) at 180 degrees.
4. What does the sign tell you? Positive: the angle is less than 90 degrees. Zero: exactly 90 degrees (or one vector is zero). Negative: more than 90 degrees.
5. What would break the angle formula? A zero vector (division by zero when solving for cos θ), or coordinates whose axes are not perpendicular with equal scale; then the algebra still works and the number is not the angle in the drawing.
6. What is the smallest example? `(1,0)` and `(0,1)`: dot product `1·0+0·1=0`, the two coordinate axes, at a right angle.
7. What is it not saying? A zero dot product does not mean that one of the vectors is zero. `(1,2)` and `(2,−1)` are both nonzero.

**By hand, every step.**

Task A: are `(1,2)` and `(2,−1)` orthogonal?

1. `1·2=2`.
2. `2·(−1)=−2`.
3. `2+(−2)=0`.
4. The dot product is zero, so they are orthogonal.

Before Task B, two more forms of the laws. The laws in the first section each act on one side: the second law, `u·(v+w)=u·v+u·w`, splits a sum in the second slot; the third law, `(au)·v=a(u·v)`, takes a scalar out of the first slot. With the first law, `u·v=v·u`, both also work on the other side:

- Law 2′: `(x+y)·z=x·z+y·z`. Steps: `(x+y)·z=z·(x+y)` (first law) `=z·x+z·y` (second law) `=x·z+y·z` (first law, applied to each term).
- Law 3′: `x·(ay)=a(x·y)`. Steps: `x·(ay)=(ay)·x` (first law) `=a(y·x)` (third law) `=a(x·y)` (first law).
- Check law 3′ with numbers, `x=(1,2)`, `y=(3,1)`, `a=2`: `x·(2y)=(1,2)·(6,2)=6+4=10`, and `2(x·y)=2(3+2)=10`.

So a sum can be split, and a scalar taken out, in either slot. The expansions below and in the later sections use all four forms.

Task B: expand `||u−v||²`. This identity is used three times in this lesson, so every step is written.

1. `||u−v||²=(u−v)·(u−v)`. (Definition of the squared norm.)
2. Write the second `u−v` as `u+(−1)v` (definition of subtraction; `(−1)v=−v`, lesson 021) and split the sum in the second slot: `(u−v)·u+(u−v)·((−1)v)`. (Second law, with `u−v` as the first vector.)
3. Take the factor −1 out of the second slot: `(u−v)·((−1)v)=(−1)((u−v)·v)`. (Law 3′.) So the expression is `(u−v)·u−(u−v)·v`.
4. Split the first part in its first slot: `(u−v)·u=(u+(−1)v)·u=u·u+((−1)v)·u=u·u−v·u`. (Law 2′, then the third law for the factor −1.)
5. The same for the second part: `(u−v)·v=u·v−v·v`. (Law 2′ and the third law.)
6. Put the parts together: `(u·u−v·u)−(u·v−v·v)=u·u−v·u−u·v+v·v`. (Subtracting a difference changes the sign of each of its terms.)
7. `v·u=u·v`. (First law.) So the two middle terms are equal: `−u·v−u·v=−2(u·v)`.
8. `u·u=||u||²` and `v·v=||v||²`. (Definition of the squared norm.)
9. Result: `||u−v||²=||u||²−2(u·v)+||v||²`.
10. Check with numbers, `u=(3,1)`, `v=(1,2)`. Left: `u−v=(2,−1)`, squared norm `4+1=5`. Right: `||u||²=9+1=10`, `u·v=3+2=5`, `||v||²=1+4=5`, so `10−2·5+5=5`. Both sides are 5.

The same steps with a plus sign give `||u+v||²=||u||²+2(u·v)+||v||²`. Compare with `(a−b)²=a²−2ab+b²` for numbers: the vector identity has the same shape, with `u·v` in the place of the product ab.

Task C: the law of cosines, from the text's picture. A triangle has one side of length a along the horizontal axis, from the origin to `(a,0)`, and a second side of length b from the origin at angle θ, ending at `(b cos θ, b sin θ)` (the definition of cosine and sine on a circle of radius b, lesson 017). The third side joins the two endpoints.

1. Difference of the endpoints: `(a−b cos θ, 0−b sin θ)`.
2. Squared length of the third side: `(a−b cos θ)²+(b sin θ)²`. (Squared norm; `(−x)²=x²`.)
3. Expand the first square: `a²−2ab cos θ+b² cos²θ`. (`(x−y)²=x²−2xy+y²`.)
4. The second square is `b² sin²θ`.
5. Add: `a²−2ab cos θ+b² cos²θ+b² sin²θ`.
6. Factor `b²` from the last two terms: `b²(cos²θ+sin²θ)`.
7. `cos²θ+sin²θ=1`. (The squared identity of lesson 017.) So the last two terms equal `b²`.
8. Result: third side squared `=a²+b²−2ab cos θ`. This is the law of cosines.

Task D: the angle formula. Let u and v be nonzero, drawn from one point, with angle θ between them. The triangle with sides u and v has third side `u−v`.

1. By Task C with `a=||u||` and `b=||v||`: `||u−v||²=||u||²+||v||²−2||u|| ||v|| cos θ`.
2. By Task B: `||u−v||²=||u||²+||v||²−2(u·v)`.
3. The left sides are the same quantity, so the right sides are equal.
4. Subtract `||u||²+||v||²` from both: `−2(u·v)=−2||u|| ||v|| cos θ`.
5. Divide both sides by −2: `u·v=||u|| ||v|| cos θ`.

Task E: the angle between `u=(3,1)` and `v=(1,2)`.

1. `u·v=3·1+1·2=5`.
2. `||u||=√(9+1)=√10` and `||v||=√(1+4)=√5`.
3. `||u|| ||v||=√10·√5=√50`.
4. Solve the formula for the cosine (allowed because both norms are nonzero): `cos θ=5/√50`.
5. Simplify: `√50=√(25·2)=5√2`, so `cos θ=5/(5√2)=1/√2≈0.7071`.
6. The angle between 0 and 180 degrees with cosine `1/√2` is 45 degrees (`π/4` radians, a standard value from lesson 017).
7. Check the sign rule: the dot product 5 is positive and 45 is less than 90.

For `u=(3,1)` and `v=(−2,1)`: `u·v=−6+1=−5`, the norms are again `√10` and `√5`, so `cos θ=−1/√2` and `θ=135` degrees: negative dot product, angle greater than 90.

**In Python, line by line.** Plain Python. `math.acos` is the arccosine: it takes a number from −1 to 1 and returns the angle, in radians, between 0 and π that has that cosine. `math.degrees` converts radians to degrees.

<!-- run:022-07 -->
```python
import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(a):
    return math.sqrt(dot(a, a))


def angle_degrees(a, b):
    na = norm(a)
    nb = norm(b)
    if na == 0 or nb == 0:
        raise ValueError("the angle with a zero vector is undefined")
    cosine = dot(a, b) / (na * nb)
    return cosine, math.degrees(math.acos(cosine))


pairs = [((3, 1), (1, 2)), ((1, 2), (2, -1)), ((3, 1), (-2, 1)), ((1, 0), (0, 1)), ((2, 4), (-1, -2))]
for a, b in pairs:
    cosine, degrees = angle_degrees(a, b)
    print(a, b, " dot", dot(a, b), " cosine", round(cosine, 4), " angle", round(degrees, 4), "degrees")

u = (3, 1)
v = (1, 2)
diff = tuple(u[k] - v[k] for k in range(2))
print("||u - v||^2 =", dot(diff, diff), "  ||u||^2 - 2 u.v + ||v||^2 =", dot(u, u) - 2 * dot(u, v) + dot(v, v))

try:
    angle_degrees((0, 0), (1, 2))
except ValueError as e:
    print(type(e).__name__ + ":", e)
print("but the dot product with the zero vector is defined:", dot((0, 0), (1, 2)))
```

<!-- out:022-07 -->
```text
(3, 1) (1, 2)  dot 5  cosine 0.7071  angle 45.0 degrees
(1, 2) (2, -1)  dot 0  cosine 0.0  angle 90.0 degrees
(3, 1) (-2, 1)  dot -5  cosine -0.7071  angle 135.0 degrees
(1, 0) (0, 1)  dot 0  cosine 0.0  angle 90.0 degrees
(2, 4) (-1, -2)  dot -10  cosine -1.0  angle 180.0 degrees
||u - v||^2 = 5   ||u||^2 - 2 u.v + ||v||^2 = 5
ValueError: the angle with a zero vector is undefined
but the dot product with the zero vector is defined: 0
```

- Lines 4 and 5: `dot`, with `strict=True` so that unequal lengths raise an error.
- Lines 8 and 9: the norm written as the definition, `√(a·a)`.
- Lines 12 to 18: `angle_degrees`. Lines 13 and 14 compute the two norms. Line 15 refuses a zero vector. Line 17 solves the angle formula for the cosine. Line 18 returns two values, the cosine and the angle in degrees; Python packs them into a tuple.
- Lines 21 to 24: five pairs. `cosine, degrees = ...` unpacks the returned tuple into two names. The angles are 45, 90, 135, 90 and 180 degrees. The last pair, `(2,4)` and `(−1,−2)`, points in exactly opposite directions.
- Lines 26 to 29: Task B's numerical check: both expressions give 5.
- Lines 31 to 35: the zero vector. The angle is refused, and the dot product itself is defined and equals 0: the zero vector is orthogonal to every vector by the algebraic definition.

**Picture.**

![Three panels, each with a solid arrow u and a dashed arrow v from the origin and an arc marking the angle. Left: u = (3, 1), v = (1, 2), dot product 5, angle 45 degrees. Middle: u = (1, 2), v = (2, −1), dot product 0, a right angle marked with a small square. Right: u = (3, 1), v = (−2, 1), dot product −5, angle 135 degrees.](../../figures/022_dot_sign.png)

Read the three panels from left to right and watch the arc between the arrows open. Left: the arrows lean the same way, the angle is 45 degrees, and the dot product is positive (5). Middle: the arrows meet at a right angle (small square) and the dot product is exactly zero. Right: the arrows lean away from each other, the angle is 135 degrees, and the dot product is negative (−5). The titles show the arithmetic for each case. Conclude: the sign of the dot product tells you on which side of a right angle the pair lies.

**Common mistake.** Passing a computed cosine straight to `math.acos`. The exact cosine is never above 1, but floats round, and a rounded value can land a hair above 1. Here u and v are the same vector, so the exact cosine is 1.

<!-- run:022-08 -->
```python
import math

u = (0.1, 0.1, 0.3)
v = (0.1, 0.1, 0.3)
d = sum(x * y for x, y in zip(u, v))
cosine = d / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v)))
print("computed cosine:", repr(cosine))
try:
    print(math.acos(cosine))
except ValueError as e:
    print(type(e).__name__ + ":", e)

clamped = max(-1.0, min(1.0, cosine))
print("clamped cosine:", clamped, " angle:", math.degrees(math.acos(clamped)), "degrees")
```

<!-- out:022-08 -->
```text
computed cosine: 1.0000000000000002
ValueError: math domain error
clamped cosine: 1.0  angle: 0.0 degrees
```

The computed cosine is `1.0000000000000002`, one rounding step above 1, and `math.acos` refuses it. How to notice: a `ValueError` from `acos` (or, in NumPy, a `nan` angle) for vectors that are equal or nearly parallel. The repair is to clamp the cosine into the interval from −1 to 1 before taking the arccosine: `max(-1.0, min(1.0, cosine))` returns the cosine when it is inside the interval and the nearest end when it is outside. This repairs rounding only. A zero denominator is a different problem, and the check for zero vectors must stay.

**Why a researcher cares.** The formula `u·v=||u|| ||v|| cos θ` says that a dot product mixes two things: how long the vectors are and how well their directions agree. [Chapter 2, section 2.3](../../../tutorial/02_math_from_zero.md) makes this point and notes that attention uses the raw dot product: "It doesn't normalize lengths (it's not cosine similarity); instead it divides by √d_k". So in `code/transformer.py` line 57 a key can receive a high positive score because its direction matches the query closely, or because its norm is large while its dot product with the query is positive. Increasing the key norm at a fixed direction leaves a zero score unchanged and makes a negative score more negative. When you read an attention pattern, both explanations are possible, and separating them needs the norms. The warning about independence matters in practice as well: finding that two learned directions have dot product zero does not show that the features they represent are statistically unrelated in the data.

## Prove Cauchy–Schwarz by completing a square

The **Cauchy–Schwarz inequality** states:

```text
|u·v| ≤ ||u|| ||v||.
```

If v=0, both sides are zero. Suppose v≠0, so `v·v>0`. For every real t, a squared norm is nonnegative. Expand and complete the square:

```text
0 ≤ ||u−tv||²
  = u·u−2t(u·v)+t²(v·v)
  = (v·v)[t−(u·v)/(v·v)]²
    + u·u−(u·v)²/(v·v).
```

Choose `t=(u·v)/(v·v)` to make the square zero. The remaining term must be nonnegative. Multiply by positive v·v to obtain `(u·v)²≤(u·u)(v·v)`, then take nonnegative square roots. This proves the inequality for all real vectors, including the zero case handled separately.

With v≠0, equality holds exactly when `u−tv=0` for that chosen t: u is a scalar multiple of v. The scalar may be negative, which is why the inequality includes an absolute value. For instance `(2,4)` and `(−1,−2)` give dot product −10 and norm product ten.

This inequality also proves that the normalized dot product `(u·v)/(||u|| ||v||)` lies in [−1,1] whenever both vectors are nonzero. It is called **cosine similarity** when used as a numerical comparison rule. Normalization removes magnitude, which is useful only when the application intends to ignore magnitude. Floating-point arithmetic can slightly violate the exact bounds through rounding; an implementation must distinguish that from an invalid zero denominator.

### Step by step: prove Cauchy–Schwarz by completing a square

This part slows down the statement of the inequality, each line of the proof, the equality case, and cosine similarity.

**Say it aloud.** Read `|u·v| ≤ ||u|| ||v||` in two ways.

- Symbol by symbol: "the absolute value of u dot v is less than or equal to the norm of u times the norm of v."
- By meaning: "a dot product can never be larger in size than the product of the two lengths."
- The name is said "KOH-shee SHVARTS". Note the two kinds of bars: single bars around `u·v`, which is a number, and double bars around u and around v, which are vectors.
- Read `(u·v)/(||u|| ||v||)` as "u dot v, divided by the product of the norms": the **cosine similarity** of u and v.
- Do not say "the dot product is less than the product of the norms" and stop there. That drops the absolute value and loses half of the statement: the dot product is also never below `−||u|| ||v||`.

**How to think about it.**

1. What kind of statement is this? An inequality between two nonnegative numbers, claimed for every pair of vectors in the same `ℝ^d`. It is a theorem, not a definition: it needs a proof.
2. What does it give you? A guaranteed range for the dot product: `−||u|| ||v|| ≤ u·v ≤ ||u|| ||v||`. Dividing by the positive number `||u|| ||v||` (for nonzero vectors) gives `−1 ≤ cosine similarity ≤ 1`.
3. Why is that needed? The previous section defined an angle through `cos θ=(u·v)/(||u|| ||v||)`. An arccosine exists only for inputs from −1 to 1. In two dimensions a drawing convinces you. In 512 dimensions there is no drawing, and this theorem is what guarantees that the angle exists.
4. When does equality hold? Exactly when one vector is a scalar multiple of the other (they lie on one line through the origin).
5. What is the idea of the proof? A squared norm is never negative. Apply that fact to the vector `u−tv` and choose the number t well.
6. What is the smallest example? In `ℝ¹`: `|ab| ≤ |a||b|` holds with equality, because `|ab|=|a||b|` for numbers. The theorem has content only from two components on.

**By hand, every step.** First a numerical instance with `u=(3,1)` and `v=(1,2)`.

1. `u·v=5`, so `|u·v|=5`.
2. `||u||²=10` and `||v||²=5`, so `||u|| ||v||=√10·√5=√50≈7.071`.
3. `5 ≤ 7.071`. The inequality holds, and it is strict.
4. The same check with no square roots, in the squared form `(u·v)² ≤ (u·u)(v·v)`: `25 ≤ 10·5=50`. True.

Now the proof, slowed down.

- What is to be shown: `|u·v| ≤ ||u|| ||v||` for all u and v in `ℝ^d`.
- What may be assumed: the three laws of the dot product; a squared norm is nonnegative and is zero only for the zero vector; completing the square (lesson 013).

Case 1: `v=0`.

1. `u·0=Σ_k u_k·0=0`, so the left side is `|0|=0`.
2. `||0||=0`, so the right side is `||u||·0=0`.
3. `0 ≤ 0` is true. The inequality holds, with equality.

Case 2: `v≠0`. Abbreviate three numbers: `A=v·v`, `B=u·v`, `C=u·u`.

1. `A>0`. (The squared norm of a nonzero vector is positive. This is where `v≠0` is used; the proof will divide by A.)
2. For every real number t, `0 ≤ ||u−tv||²`. (A squared norm is a sum of squares.)
3. Expand as in Task B of the previous part, with `tv` in the place of v: `||u−tv||²=u·u−2(u·(tv))+(tv)·(tv)`.
4. `u·(tv)=t(u·v)=tB`. (Law 3′ of the previous part: a scalar comes out of the second slot.) And `(tv)·(tv)=t(v·(tv))=t(t(v·v))=t²A`. (Third law for the first slot, then law 3′ for the second slot.)
5. So `||u−tv||²=C−2Bt+At²`. As a function of t this is a quadratic with positive leading coefficient A.
6. Complete the square. Factor A from the two terms that contain t: `At²−2Bt=A(t²−(2B/A)t)`.
7. Add and subtract the square of half the coefficient of t, which is `(B/A)²`: `t²−(2B/A)t=(t−B/A)²−(B/A)²`. (Check by expanding: `(t−B/A)²=t²−(2B/A)t+(B/A)²`.)
8. Multiply back by A: `At²−2Bt=A(t−B/A)²−B²/A`. (`A·(B/A)²=B²/A`.)
9. Therefore `||u−tv||²=A(t−B/A)²+C−B²/A`. This is the display in the text.
10. Step 2 holds for every t. Choose `t=B/A`. The first term becomes `A·0²=0`.
11. So `0 ≤ C−B²/A`.
12. Multiply both sides by A. Because `A>0`, the direction of the inequality is kept: `0 ≤ AC−B²`.
13. Add `B²` to both sides: `B² ≤ AC`. In full: `(u·v)² ≤ (u·u)(v·v)`.
14. Take square roots of both sides. Both are nonnegative, and the square root keeps the order of nonnegative numbers: `√(B²) ≤ √(AC)`.
15. `√(B²)=|B|=|u·v|`, and `√(AC)=√A·√C=||v|| ||u||`.
16. Therefore `|u·v| ≤ ||u|| ||v||`.

Trace the proof on the numbers. With `u=(3,1)` and `v=(1,2)`: `A=5`, `B=5`, `C=10`. Step 5: `||u−tv||²=10−10t+5t²`. Step 9: `5(t−1)²+10−25/5=5(t−1)²+5`. Check at `t=2`: `u−2v=(1,−3)`, squared norm `1+9=10`; formula: `5·1+5=10`. Step 11: `0 ≤ 10−5=5`. Step 13: `25 ≤ 50`.

The equality case, slowed down (still with `v≠0`).

1. Equality in step 16 means equality in step 11: `C−B²/A=0`. Walk back through steps 15 to 11, each time with "=" in place of "≤". Step 16 with equality says `|B|=√A·√C`. Both sides are nonnegative, so squaring keeps the equality and loses nothing (for nonnegative numbers, `x=y` exactly when `x²=y²`): `B²=AC` (steps 15, 14 and 13). Subtract `B²` from both sides: `0=AC−B²` (step 12). Divide both sides by the positive number A: `0=C−B²/A` (step 11).
2. By step 9 with `t=B/A`, that quantity is `||u−tv||²`. So `||u−tv||²=0`.
3. A squared norm is zero only for the zero vector. So `u−tv=0`, which means `u=tv`.
4. Conversely, if `u=cv` for some real c, then `u·v=c(v·v)` and `||u||=|c| ||v||`, so `|u·v|=|c| ||v||²=||u|| ||v||`: equality.
5. Example with a negative scalar: `u=(2,4)`, `v=(−1,−2)`, so `u=−2v`. `u·v=−2−8=−10`. `||u||²=20`, `||v||²=5`, `||u|| ||v||=√100=10`. `|−10|=10`: equality, and the dot product itself is negative. That is why the statement needs the absolute value.

**In Python, line by line.** Plain Python with whole numbers, so that every comparison is exact. The snippet tests the squared form on every pair of vectors with components from −3 to 3, checks the completed square with fractions, and lists when equality occurs.

<!-- run:022-09 -->
```python
from fractions import Fraction
from itertools import product


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


vectors = list(product(range(-3, 4), repeat=2))
pairs = 0
violations = 0
equalities = 0
equalities_on_one_line = 0
pairs_on_one_line = 0
for u in vectors:
    for v in vectors:
        pairs += 1
        left = dot(u, v) ** 2
        right = dot(u, u) * dot(v, v)
        on_one_line = u[0] * v[1] - u[1] * v[0] == 0
        if on_one_line:
            pairs_on_one_line += 1
        if left > right:
            violations += 1
        if left == right:
            equalities += 1
            if on_one_line:
                equalities_on_one_line += 1
print("vectors:", len(vectors), " pairs tested:", pairs)
print("violations of (u.v)^2 <= (u.u)(v.v):", violations)
print("equality cases:", equalities, " of which u and v lie on one line:", equalities_on_one_line)
print("pairs on one line, among all pairs:", pairs_on_one_line)

u = (3, 1)
v = (1, 2)
A, B, C = dot(v, v), dot(u, v), dot(u, u)
print("A =", A, " B =", B, " C =", C)
for t in (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(-3, 4)):
    direct = dot(tuple(u[k] - t * v[k] for k in range(2)), tuple(u[k] - t * v[k] for k in range(2)))
    completed = A * (t - Fraction(B, A)) ** 2 + C - Fraction(B * B, A)
    print("t =", t, " ||u - t v||^2 =", direct, " completed square =", completed, " equal:", direct == completed)
```

<!-- out:022-09 -->
```text
vectors: 49  pairs tested: 2401
violations of (u.v)^2 <= (u.u)(v.v): 0
equality cases: 289  of which u and v lie on one line: 289
pairs on one line, among all pairs: 289
A = 5  B = 5  C = 10
t = 0  ||u - t v||^2 = 10  completed square = 10  equal: True
t = 1/2  ||u - t v||^2 = 25/4  completed square = 25/4  equal: True
t = 1  ||u - t v||^2 = 5  completed square = 5  equal: True
t = 2  ||u - t v||^2 = 10  completed square = 10  equal: True
t = -3/4  ||u - t v||^2 = 325/16  completed square = 325/16  equal: True
```

- Line 2: `itertools.product` builds every combination. `product(range(-3, 4), repeat=2)` gives every pair of whole numbers from −3 to 3: 49 vectors.
- Lines 15 and 16: two nested loops visit all `49·49=2401` ordered pairs `(u, v)`.
- Lines 18 and 19: the two sides of the squared inequality, as whole numbers. `**` is the power operator.
- Line 20: the test "u and v lie on one line through the origin" for 2-component vectors: `u[0] * v[1] - u[1] * v[0] == 0`, that is, `u₁v₂−u₂v₁=0` in mathematical counting. `on_one_line` holds `True` or `False`. Why the test works, in both directions. If `v=cu` for a number c, then `u₁(cu₂)−u₂(cu₁)=c(u₁u₂−u₂u₁)=0`; the same holds if `u=cv`, and the zero vector is `0` times any vector. Conversely, suppose `u₁v₂−u₂v₁=0`. If `u` is the zero vector, it is `0·v`. Otherwise one component of u is nonzero; say `u₁≠0` (the case `u₂≠0` is the same with the roles of the positions exchanged). Put `c=v₁/u₁`, so `v₁=cu₁`. From `u₁v₂=u₂v₁=u₂cu₁`, divide by `u₁≠0`: `v₂=cu₂`. So `v=cu`. The text has not used this test before, which is why both directions are written out.
- Lines 21 and 22: count every pair on one line, whether or not equality holds.
- Lines 23 and 24: count a violation when the left side is larger. The theorem says this never happens.
- Lines 25 to 28: count the equality cases, and among them the pairs on one line.
- Lines 29 to 32: zero violations; 289 equality cases, all 289 on one line; and 289 pairs on one line in total. The two counts together check both directions of "equality exactly when on one line" on these inputs: every equality pair is on one line (289 of 289), and since there are only 289 pairs on one line, every pair on one line is an equality pair. The equality proof above covers all inputs.
- Lines 34 to 41: the completed square. `direct` computes `||u−tv||²` from the components. `completed` computes `A(t−B/A)²+C−B²/A`. They agree for each of the five values of t.

The test covers 2,401 pairs and finds no violation. It does not prove the theorem: it says nothing about components outside −3 to 3 or about more than two components. The sixteen steps above do.

**Picture.**

![A scatter plot of the absolute dot product against the product of the norms for 600 random pairs of vectors, in three groups with 2, 8 and 64 components shown as circles, triangles and squares. Every point lies on or below the diagonal equality line; the region above the line is shaded.](../../figures/022_cauchy_schwarz.png)

Each marker is one random pair `(u,v)`. The horizontal axis is `||u|| ||v||` and the vertical axis is `|u·v|`; each group is divided by its largest horizontal value so that the three groups fit in one square. The diagonal line is where the two are equal. The shaded region above it is where the inequality would be violated; it is empty. Look next at the three marker shapes: circles (2 components) lie close to the line often, triangles (8 components) less often, and squares (64 components) stay far below it. To connect the picture to cosine, call the positive scale for one group S. Its plotted coordinates are `x=(||u|| ||v||)/S` and `y=|u·v|/S`. For these nonzero vectors, `y/x=(|u·v|/S)/((||u|| ||v||)/S)=|u·v|/(||u|| ||v||)=|cos θ|`: the shared scale cancels. Say: "vertical coordinate divided by horizontal coordinate is absolute cosine." A small vertical coordinate alone is not enough; look for small height relative to the horizontal coordinate. Conclude: no pair crosses the line, and the higher-dimensional pairs shown have smaller ratios, so their cosines are closer to zero. The investigation at the end of this lesson measures that.

**Common mistake.** Squaring both sides of an inequality when one side may be negative. From the true statement `u·v ≤ ||u|| ||v||` someone "squares both sides" to get `(u·v)² ≤ ||u||²||v||²`. The conclusion happens to be true here, but the step is not valid, as plain numbers show.

<!-- run:022-10 -->
```python
a = -3
b = 2
print("a <= b      :", a <= b)
print("a*a <= b*b  :", a * a <= b * b, " (", a * a, "versus", b * b, ")")
print("abs(a) <= b :", abs(a) <= b)

u = (2, 4)
v = (-1, -2)
d = sum(x * y for x, y in zip(u, v))
print("u . v =", d, "  product of norms =", (sum(x * x for x in u) * sum(y * y for y in v)) ** 0.5)
print("u . v <= product of norms:", d <= 10.0, "  |u . v| <= product of norms:", abs(d) <= 10.0)
```

<!-- out:022-10 -->
```text
a <= b      : True
a*a <= b*b  : False  ( 9 versus 4 )
abs(a) <= b : False
u . v = -10   product of norms = 10.0
u . v <= product of norms: True   |u . v| <= product of norms: True
```

`−3 ≤ 2` is true and `9 ≤ 4` is false: squaring keeps the order only when both sides are nonnegative. The third printed line shows what comparing squares really tests: `a² ≤ b²` is the same as `|a| ≤ |b|`, and `3 ≤ 2` is false. That is why the proof squares nothing. It first reaches `B² ≤ AC`, where both sides are nonnegative, and only then takes square roots (step 14). How to notice the mistake in your own work: before you square or take a root of an inequality, write the sign of each side beside it. The last two lines show the equality example: the one-sided statement `u·v ≤ ||u|| ||v||` is true for `u·v=−10` and tells you little; the two-sided statement with the absolute value is the theorem.

**Why a researcher cares.** Cosine similarity is the standard way to compare two embeddings when magnitude should be ignored, and this theorem is the reason it always lies between −1 and 1. [Chapter 2, section 2.3](../../../tutorial/02_math_from_zero.md) computes one: `0.97/(1.208·1.208)≈0.66` for its king and queen vectors. The equality case tells you what the extremes mean: cosine `+1` only for positive multiples (same direction), `−1` only for negative multiples (opposite direction). Two practical consequences follow from the text's last paragraph. First, normalizing discards the norm, and the norm often carries information, so cosine similarity and dot-product similarity can rank the same candidates differently; which one a retrieval system or a loss uses must be stated. Second, a computed cosine can leave the interval by one rounding step, as the previous part showed, and code must treat that differently from a zero norm.

## The triangle inequality follows from the dot bound

Use Cauchy–Schwarz to bound the cross term:

```text
||u+v||² = ||u||²+2u·v+||v||²
          ≤ ||u||²+2||u|| ||v||+||v||²
          = (||u||+||v||)².
```

Taking nonnegative roots gives the **triangle inequality**, `||u+v||≤||u||+||v||`. For points P,Q,R, use `R−P=(Q−P)+(R−Q)` to recover the distance version: the direct distance is no longer than the route through Q. This argument applies in every positive finite dimension, not only to a drawn triangle.

If u·v=0, the expansion instead gives `||u+v||²=||u||²+||v||²`, the vector form of Pythagoras. Omitting the cross term for arbitrary vectors would be wrong. For u=v=(1,0), the left squared norm is four, while the sum of the two squared norms is two.

### Step by step: the triangle inequality follows from the dot bound

This part slows down the three displayed lines, the passage to square roots, the distance version, and the Pythagorean special case.

**Say it aloud.** Read `||u+v|| ≤ ||u||+||v||` in two ways.

- Symbol by symbol: "the norm of u plus v is less than or equal to the norm of u plus the norm of v."
- By meaning: "the length of a sum is at most the sum of the lengths", or, for a walk, "going directly is never longer than going through a corner."
- Listen for where the plus sign is. On the left the plus is inside the norm: add the vectors first, then measure. On the right it is outside: measure each, then add the numbers.
- Read `||u+v||²=||u||²+||v||²` as the Pythagorean statement, and always say its condition with it: "when u and v are orthogonal".

**How to think about it.**

1. What kind of statement is it? An inequality between two nonnegative numbers, for every pair of vectors in the same `ℝ^d`. A theorem.
2. Which earlier facts does it use? The expansion of `||u+v||²` and the Cauchy–Schwarz inequality. Nothing else.
3. Where can it be equal? When the cross term is as large as allowed: `u·v=||u|| ||v||`, which happens when one vector is a nonnegative multiple of the other (same direction), or one is zero.
4. What is the picture? Put v at the tip of u. The three arrows u, v, `u+v` are the sides of a triangle. One side is never longer than the other two together.
5. What does it give in practice? A bound that needs no knowledge of the angle: if you know only the two lengths, you still know that the length of the sum is at most their total.
6. What is it not saying? It gives no equality. `||u+v||` can be far smaller than `||u||+||v||`; for `v=−u` it is zero.

**By hand, every step.** Use `u=(3,1)` and `v=(1,2)`.

Task A: both sides, numerically.

1. `u+v=(4,3)`.
2. `||u+v||=√(16+9)=√25=5`.
3. `||u||=√10≈3.162` and `||v||=√5≈2.236`.
4. `||u||+||v||≈3.162+2.236=5.398`.
5. `5 ≤ 5.398`. The inequality holds, and it is strict.

Task B: the three displayed lines on these numbers.

1. First line: `||u+v||²=||u||²+2(u·v)+||v||²=10+2·5+5=25`. (And indeed `5²=25`.)
2. Second line: replace `u·v=5` by the larger number `||u|| ||v||=√50≈7.071`: `10+2·7.071+5≈29.142`. So `25 ≤ 29.142`.
3. Third line: `(||u||+||v||)²≈5.398²≈29.14`. The same number as in step 2, up to rounding.
4. Take square roots: `5 ≤ 5.398`.

The proof, slowed down.

- What is to be shown: `||u+v|| ≤ ||u||+||v||`.
- What may be assumed: the expansion of a squared norm of a sum; Cauchy–Schwarz; for nonnegative numbers, `x² ≤ y²` implies `x ≤ y`.

1. `||u+v||²=||u||²+2(u·v)+||v||²`. (Expansion, as in Task B of the part on angles, with a plus sign.)
2. `u·v ≤ |u·v|`. (Every real number is at most its absolute value, lesson 010.)
3. `|u·v| ≤ ||u|| ||v||`. (Cauchy–Schwarz. This is the only place the theorem is used.)
4. So `u·v ≤ ||u|| ||v||`, and multiplying by the positive number 2 keeps the order: `2(u·v) ≤ 2||u|| ||v||`.
5. Add `||u||²+||v||²` to both sides: `||u+v||² ≤ ||u||²+2||u|| ||v||+||v||²`.
6. The right side is a perfect square: `||u||²+2||u|| ||v||+||v||²=(||u||+||v||)²`. (`(a+b)²=a²+2ab+b²` with the numbers `a=||u||`, `b=||v||`.)
7. So `||u+v||² ≤ (||u||+||v||)²`.
8. Both `||u+v||` and `||u||+||v||` are nonnegative, so taking square roots keeps the order: `||u+v|| ≤ ||u||+||v||`.

Task C: the distance version. For points P, Q, R: the displacement from P to R is the displacement from P to Q plus the displacement from Q to R.

1. Check the vector identity: `(Q−P)+(R−Q)=Q−P+R−Q=R−P`. The two Q terms cancel.
2. Apply the triangle inequality with `u=Q−P` and `v=R−Q`: `||R−P|| ≤ ||Q−P||+||R−Q||`.
3. In words: the distance from P to R is at most the distance from P to Q plus the distance from Q to R.
4. Numbers: `P=(0,0)`, `Q=(3,1)`, `R=(4,3)` give the same three lengths as Task A: `5 ≤ 3.162+2.236`.

Task D: the Pythagorean case and its failure.

1. If `u·v=0`, the cross term in step 1 of the proof is zero, so `||u+v||²=||u||²+||v||²`.
2. Example: `u=(1,2)`, `v=(2,−1)`, `u·v=0`. `u+v=(3,1)`, squared norm 10. `||u||²+||v||²=5+5=10`. Equal.
3. Without orthogonality: `u=v=(1,0)`. `u+v=(2,0)`, squared norm 4. `||u||²+||v||²=1+1=2`. Not equal; the missing cross term is `2(u·v)=2·1=2`.

**In Python, line by line.** Plain Python, then the same check in NumPy on many random pairs at once.

<!-- run:022-11 -->
```python
import math

import numpy as np


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(a):
    return math.sqrt(dot(a, a))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


cases = [((3, 1), (1, 2)), ((1, 2), (2, -1)), ((1, 0), (1, 0)), ((3, 1), (6, 2)), ((3, 1), (-3, -1))]
for u, v in cases:
    s = add(u, v)
    left = norm(s)
    right = norm(u) + norm(v)
    cross = 2 * dot(u, v)
    print(u, v, " ||u+v|| =", round(left, 4), " ||u||+||v|| =", round(right, 4),
          " cross term 2u.v =", cross, " holds:", left <= right + 1e-12)

rng = np.random.default_rng(0)
U = rng.standard_normal((100000, 5))
V = rng.standard_normal((100000, 5))
left = np.linalg.norm(U + V, axis=1)
right = np.linalg.norm(U, axis=1) + np.linalg.norm(V, axis=1)
print("shapes:", U.shape, left.shape)
print("random pairs where ||u+v|| > ||u||+||v||:", int((left > right).sum()), "of", len(left))
print("largest ratio ||u+v|| / (||u||+||v||):", round(float((left / right).max()), 6))
```

<!-- out:022-11 -->
```text
(3, 1) (1, 2)  ||u+v|| = 5.0  ||u||+||v|| = 5.3983  cross term 2u.v = 10  holds: True
(1, 2) (2, -1)  ||u+v|| = 3.1623  ||u||+||v|| = 4.4721  cross term 2u.v = 0  holds: True
(1, 0) (1, 0)  ||u+v|| = 2.0  ||u||+||v|| = 2.0  cross term 2u.v = 2  holds: True
(3, 1) (6, 2)  ||u+v|| = 9.4868  ||u||+||v|| = 9.4868  cross term 2u.v = 40  holds: True
(3, 1) (-3, -1)  ||u+v|| = 0.0  ||u||+||v|| = 6.3246  cross term 2u.v = -20  holds: True
shapes: (100000, 5) (100000,)
random pairs where ||u+v|| > ||u||+||v||: 0 of 100000
largest ratio ||u+v|| / (||u||+||v||): 0.999006
```

- Lines 18 to 25: five pairs. For each, the loop computes the sum, the left side, the right side and the cross term. The comparison adds `1e-12` (one millionth of a millionth) to the right side so that float rounding in an exact-equality case does not print `False`.
- The five rows show: the main example (5 against 5.3983); an orthogonal pair with cross term 0; the pair `u=v=(1,0)`, where both sides are 2; `v=2u`, same direction, where both sides are equal (9.4868); and `v=−u`, where the left side is 0.
- Line 27: `np.random.default_rng(0)` creates NumPy's random generator with seed 0, so the numbers are the same in every run.
- Lines 28 and 29: `standard_normal((100000, 5))` draws a table of 100,000 rows and 5 columns of random numbers centred on zero: 100,000 random vectors with 5 components, one per row.
- Line 30: `U + V` adds the tables entry by entry, which adds each pair of row vectors. `axis=1` gives one norm per row.
- Line 33: `left > right` compares the two arrays entry by entry and gives an array of `True` and `False` values, shape `(100000,)`, with `True` where the inequality would be violated. `.sum()` adds these values, counting `True` as 1 and `False` as 0, so the sum is the number of violations. (For example, `np.array([1., 3., 2.]) > np.array([2., 1., 2.])` is `[False  True False]`, and its sum is 1.) `int(...)` turns NumPy's integer into a plain Python integer for printing.
- Lines 33 and 34: no pair violates the inequality, and the largest ratio is below 1.

**Picture.**

![The arrow u = (3, 1) from the origin, the dashed arrow v = (1, 2) starting at the tip of u, and the dash-dot arrow u + v = (4, 3) from the origin directly to the end. The three lengths are written beside the arrows: about 3.162, about 2.236, and 5.](../../figures/022_triangle.png)

Follow the solid arrow u and then the dashed arrow v: that is the route through the corner, with total length `3.162+2.236=5.398`. The dash-dot arrow goes directly from the start to the same end and has length 5. Conclude: the direct arrow is shorter than the two-step route, and the two would be equal only if the corner were flattened so that u and v pointed the same way.

**Common mistake.** Turning the plus signs into minus signs: "`||u−v|| ≤ ||u||−||v||`". It looks like the same rule and it is false.

<!-- run:022-12 -->
```python
import math

u = (1, 0)
v = (0, 1)
diff = (u[0] - v[0], u[1] - v[1])
left = math.hypot(*diff)
wrong_bound = math.hypot(*u) - math.hypot(*v)
right_bound = math.hypot(*u) + math.hypot(*v)
lower_bound = abs(math.hypot(*u) - math.hypot(*v))
print("||u - v||           =", round(left, 4))
print("||u|| - ||v||       =", wrong_bound, "  claim ||u-v|| <= this:", left <= wrong_bound)
print("||u|| + ||v||       =", right_bound, "  claim ||u-v|| <= this:", left <= right_bound)
print("| ||u|| - ||v|| |   =", lower_bound, "  claim ||u-v|| >= this:", left >= lower_bound)
```

<!-- out:022-12 -->
```text
||u - v||           = 1.4142
||u|| - ||v||       = 0.0   claim ||u-v|| <= this: False
||u|| + ||v||       = 2.0   claim ||u-v|| <= this: True
| ||u|| - ||v|| |   = 0.0   claim ||u-v|| >= this: True
```

For `u=(1,0)` and `v=(0,1)`: `||u−v||=√2≈1.4142`, while `||u||−||v||=0`. The false rule would say `1.4142 ≤ 0`. The correct statements are these. Upper bound: `||u−v|| ≤ ||u||+||v||`, the triangle inequality applied to u and `−v` (and `||−v||=||v||` by the scaling rule). Lower bound: `||u−v|| ≥ | ||u||−||v|| |`. It takes two applications of the triangle inequality. First, `u=(u−v)+v`, so `||u|| ≤ ||u−v||+||v||`; subtract `||v||`: `||u−v|| ≥ ||u||−||v||`. Second, `v=(v−u)+u`, so `||v|| ≤ ||v−u||+||u||`; and `||v−u||=||(−1)(u−v)||=||u−v||` by the scaling rule; subtract `||u||`: `||u−v|| ≥ ||v||−||u||`. So `||u−v||` is at least each of the two numbers `||u||−||v||` and `||v||−||u||`. One of them is `| ||u||−||v|| |` (the absolute value of a number is the larger of the number and its negative), so `||u−v|| ≥ | ||u||−||v|| |`. How to notice the mistake: a distance bounded above by a difference of lengths can come out negative, and a norm cannot be negative.

**Why a researcher cares.** The triangle inequality is what makes `||x−y||` a distance that behaves as distances should: the detour through a third point is never shorter. Nearest-neighbour search over embeddings relies on this. Inside a Transformer it gives quick bounds without any knowledge of angles. Each sublayer adds its output to its input (`code/transformer.py`, line 143, and [Chapter 7, section 7.5](../../../tutorial/07_transformer_architecture.md)), so the norm after the addition is at most `||x||+||sublayer output||`, and it is at least the absolute difference `| ||x||−||sublayer output|| |`. (The lower bound above was stated for a difference `u−v`. Apply it with `u=x` and `v=−(sublayer output)`: then `u−v` is the sum `x+sublayer output`, and `||v||=||sublayer output||` by the scaling rule.) When you measure how the norm of the hidden vector grows from layer to layer, these two bounds tell you what is possible. The Pythagorean case matters as much: `||u+v||²=||u||²+||v||²` is used whenever a quantity is split into orthogonal parts (the next section), and applying it to parts that are not orthogonal silently drops the cross term `2(u·v)`.

## Projection solves a one-direction approximation problem

Suppose v≠0 is a chosen direction and we want to approximate u by a scalar multiple tv. Minimize the squared error `E(t)=||u−tv||²` over real t. The completed-square calculation above shows that its unique minimizer is:

```text
α=(u·v)/(v·v)
p=αv
r=u−p.
```

The scalar α is a **projection coefficient**. The vector p is the **orthogonal projection** of u onto the line through zero in direction v. The vector r is the **residual**, what remains after the approximation. These are three different objects with three different roles.

The residual is orthogonal to v because `r·v=u·v−α(v·v)=0`. Therefore it is also orthogonal to p, and `||u||²=||p||²+||r||²`. For any alternative coefficient t, the exact error identity is `E(t)=||r||²+(v·v)(t−α)²`. A different t adds a positive term, proving uniqueness without calculus.

Take u=(3,1) and v=(1,2). Their dot product is five and v·v is five, so α=1, p=(1,2), and r=(2,−1). The residual dot direction is `2−2=0`. Original squared norm ten splits into projection squared norm five and residual squared norm five.

Changing the direction's scale does not change the projected vector. Using v′=(2,4) gives coefficient 1/2 and the same p=(1,2). The coefficient depends on how the direction is represented; the closest point on the line does not. Using v=0 is different: the only attainable approximation is zero, every coefficient gives that same point, and the quotient formula is undefined.

### Step by step: projection solves a one-direction approximation problem

This part slows down the problem ("which multiple of v is closest to u?"), the three objects α, p and r, the proof that the residual is orthogonal to v, the split of the squared norm, and the two special cases (a rescaled direction and the zero direction).

**Say it aloud.**

- Read `α=(u·v)/(v·v)` symbol by symbol: "alpha equals u dot v, divided by v dot v." By meaning: "the projection coefficient: how many copies of v give the best approximation of u."
- Read `p=αv` as "p equals alpha times v": "the projection of u onto the line through v", or "the part of u along v".
- Read `r=u−p` as "r equals u minus p": "the residual, the part of u that the approximation leaves out."
- Read `E(t)=||u−tv||²` as "E of t equals the squared norm of u minus t v": "the squared error when u is approximated by t copies of v."
- Read `r·v=0` as "r dot v equals zero": "the residual is orthogonal to the direction."
- Keep three words apart. The **coefficient** α is a number. The **projection** p is a vector. The **residual** r is a vector. Saying "the projection is 1" for this lesson's example is wrong; the coefficient is 1 and the projection is `(1,2)`.

**How to think about it.**

1. What is the problem? Given a vector u and a nonzero direction v, choose one real number t so that `tv` is as close to u as possible. "Close" means small squared error `E(t)=||u−tv||²`.
2. What kind of object is each thing? t and α are scalars. `tv`, p and r are vectors with the same number of components as u. `E(t)` is a nonnegative scalar.
3. What is fixed and what varies? u and v are fixed. Only t varies. So E is a function of one real variable, and by the previous sections it is a quadratic in t.
4. What would break it? `v=0`: then `v·v=0` and the formula divides by zero.
5. How do you check an answer? Two tests together confirm it: the candidate p must be a multiple of v (`p=tv` for some number t), and the residual `r=u−p` must be orthogonal to v (`r·v=0`). The test `r·v=0` alone is not enough. With `u=(3,1)` and `v=(1,2)`, the wrong candidate `p=(5,0)` gives `r=(−2,1)` and `r·v=−2+2=0`, but `(5,0)` is not a multiple of `(1,2)`. With both tests, t is forced: `(u−tv)·v=u·v−t(v·v)=0` gives `t=(u·v)/(v·v)=α`.
6. What does the result give you? A split of u into two orthogonal parts, `u=p+r`, with `||u||²=||p||²+||r||²`.
7. What is it not saying? The coefficient α is not a property of the line: it changes when v is rescaled. The projection p does not change.

**By hand, every step.** Use `u=(3,1)` and `v=(1,2)`.

Task A: α, p and r.

1. `u·v=3·1+1·2=5`.
2. `v·v=1·1+2·2=5`. It is not zero, so the division is allowed.
3. `α=5/5=1`.
4. `p=αv=1·(1,2)=(1,2)`.
5. `r=u−p=(3−1,1−2)=(2,−1)`.
6. Check orthogonality: `r·v=2·1+(−1)·2=2−2=0`.
7. Check the split: `p+r=(1+2,2−1)=(3,1)=u`.
8. Check the squared norms: `||u||²=9+1=10`, `||p||²=1+4=5`, `||r||²=4+1=5`, and `5+5=10`.

Task B: the error for other coefficients, to see that `t=1` is best.

1. `t=0`: `u−0v=(3,1)`, `E(0)=9+1=10`.
2. `t=1/4`: `u−(1/4)v=(3−1/4,1−1/2)=(11/4,1/2)`, `E=121/16+4/16=125/16=7.8125`.
3. `t=1`: `E(1)=||r||²=5`.
4. `t=2`: `u−2v=(1,−3)`, `E(2)=1+9=10`.
5. The formula from the text, `E(t)=||r||²+(v·v)(t−α)²=5+5(t−1)²`, gives the same four values: `5+5·1=10`, `5+5·(9/16)=125/16`, `5+0=5`, `5+5·1=10`.

Why `t=α` is the unique minimizer, slowed down.

1. From the proof of Cauchy–Schwarz (step 9 there): `E(t)=A(t−B/A)²+C−B²/A` with `A=v·v>0`, `B=u·v`, `C=u·u`.
2. `B/A` is the number named α.
3. `(t−α)²≥0` for every t, and it equals 0 only when `t=α`. (A square of a real number.)
4. `A>0`, so `A(t−α)²≥0`, with equality only at `t=α`.
5. Therefore `E(t)≥C−B²/A` for every t, with equality only at `t=α`.
6. At `t=α` the error is `E(α)=||u−αv||²=||r||²`. So `C−B²/A=||r||²`, and `E(t)=||r||²+(v·v)(t−α)²`.
7. Any other t adds the positive amount `(v·v)(t−α)²`. No calculus was used: only "a square is never negative".

Why the residual is orthogonal to v, slowed down.

1. `r·v=(u−αv)·v`. (Definition of r and p.)
2. `=u·v−α(v·v)`. (Law 2′ splits `(u+(−α)v)·v` in the first slot into `u·v+((−α)v)·v`; the third law takes `−α` out: `−α(v·v)`.)
3. `=u·v−(u·v)/(v·v) (not included in public edition)`. (Definition of α.)
4. `=u·v−u·v`. (The factor `v·v` cancels; allowed because `v·v≠0`.)
5. `=0`.

Why the squared norms add, slowed down.

1. `r·p=r·(αv)=α(r·v)=α·0=0`. (Law 3′ from the part on angles, which takes a scalar out of the second slot; then the result above.) So r is orthogonal to p as well.
2. `u=p+r`. (Definition of r.)
3. `||u||²=||p+r||²=||p||²+2(p·r)+||r||²`. (Expansion of a squared norm.)
4. The cross term is zero by step 1, so `||u||²=||p||²+||r||²`.

Task C: rescale the direction. Use `v′=(2,4)=2v`.

1. `u·v′=3·2+1·4=10`.
2. `v′·v′=4+16=20`.
3. `α′=10/20=1/2`. The coefficient changed from 1 to `1/2`.
4. `p′=(1/2)(2,4)=(1,2)`. The projection is the same vector as before.
5. General reason: for `v′=cv` with `c≠0`, `α′=(c·u·v)/(c²·v·v)=α/c`, and `p′=(α/c)(cv)=αv=p`. The factor c cancels.

Task D: the checkpoint's numbers, as a second example. `u=(2,3)`, `v=(1,1)`.

1. `u·v=2+3=5`. `v·v=1+1=2`. `α=5/2`.
2. `p=(5/2,5/2)`.
3. `r=(2−5/2,3−5/2)=(−1/2,1/2)`.
4. `r·v=−1/2+1/2=0`.
5. `||u||²=4+9=13`. `||p||²=25/4+25/4=25/2`. `||r||²=1/4+1/4=1/2`. `25/2+1/2=26/2=13`.

Task E: the zero direction. If `v=(0,0)`, then `tv=(0,0)` for every t, so `E(t)=||u||²` for every t: every coefficient is equally good and no unique minimizer exists. The formula would compute `0/0`: with `u=(3,1)`, `u·v=3·0+1·0=0` and `v·v=0·0+0·0=0`. (Snippet 022-16 below prints `dot = 0  v_squared = 0`.) This is the case the formula does not cover, and a program must refuse it.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:022-13 -->
```python
from fractions import Fraction


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def project(u, v):
    vv = dot(v, v)
    if vv == 0:
        raise ValueError("cannot project onto the zero vector")
    alpha = Fraction(dot(u, v), vv)
    p = tuple(alpha * x for x in v)
    r = tuple(a - b for a, b in zip(u, p, strict=True))
    return alpha, p, r


def show(vec):
    return "(" + ", ".join(str(x) for x in vec) + ")"


u = (3, 1)
for v in ((1, 2), (2, 4), (-1, -2)):
    alpha, p, r = project(u, v)
    print("v =", v, " u.v =", dot(u, v), " v.v =", dot(v, v), " alpha =", alpha,
          " p =", show(p), " r =", show(r), " r.v =", dot(r, v))

alpha, p, r = project(u, (1, 2))
print("||u||^2 =", dot(u, u), " ||p||^2 =", dot(p, p), " ||r||^2 =", dot(r, r))
for t in (Fraction(0), Fraction(1, 4), Fraction(1), Fraction(2)):
    error_vec = tuple(u[k] - t * (1, 2)[k] for k in range(2))
    print("t =", t, " E(t) =", dot(error_vec, error_vec), " formula 5 + 5 (t - 1)^2 =", 5 + 5 * (t - 1) ** 2)

alpha, p, r = project((2, 3), (1, 1))
print("checkpoint: alpha =", alpha, " p =", show(p), " r =", show(r), " r.v =", dot(r, (1, 1)),
      " split:", dot(p, p), "+", dot(r, r), "=", dot(p, p) + dot(r, r))
try:
    project(u, (0, 0))
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:022-13 -->
```text
v = (1, 2)  u.v = 5  v.v = 5  alpha = 1  p = (1, 2)  r = (2, -1)  r.v = 0
v = (2, 4)  u.v = 10  v.v = 20  alpha = 1/2  p = (1, 2)  r = (2, -1)  r.v = 0
v = (-1, -2)  u.v = -5  v.v = 5  alpha = -1  p = (1, 2)  r = (2, -1)  r.v = 0
||u||^2 = 10  ||p||^2 = 5  ||r||^2 = 5
t = 0  E(t) = 10  formula 5 + 5 (t - 1)^2 = 10
t = 1/4  E(t) = 125/16  formula 5 + 5 (t - 1)^2 = 125/16
t = 1  E(t) = 5  formula 5 + 5 (t - 1)^2 = 5
t = 2  E(t) = 10  formula 5 + 5 (t - 1)^2 = 10
checkpoint: alpha = 5/2  p = (5/2, 5/2)  r = (-1/2, 1/2)  r.v = 0  split: 25/2 + 1/2 = 13
ValueError: cannot project onto the zero vector
```

- Lines 8 to 15: the function `project`. Line 9 computes `v·v` once. Line 10 refuses the zero direction before any division. Line 12 builds the exact coefficient: `Fraction(numerator, denominator)`. Line 13 scales v by it. Line 14 subtracts p from u position by position. Line 15 returns the three objects together.
- Lines 18 and 19: a helper that prints a tuple of fractions as `(1, 2)` and not as `(Fraction(1, 1), Fraction(2, 1))`.
- Lines 22 to 26: the same u projected onto three representations of the same line. The coefficient is 1, then `1/2`, then −1. The projection is `(1, 2)` and the residual is `(2, -1)` each time, and `r.v` is 0 each time.
- Lines 28 and 29: the split 10 = 5 + 5.
- Lines 30 to 32: Task B. The error computed from the components and the formula `5+5(t−1)²` agree for each t: 10, `125/16`, 5, 10.
- Lines 34 to 36: the checkpoint's example: `5/2`, `(5/2, 5/2)`, `(-1/2, 1/2)`, 0, and `25/2 + 1/2 = 13`.
- Lines 37 to 40: the zero direction is refused with a clear message.

Now NumPy, with shapes. The projection of a `(d,)` array onto a `(d,)` array is a `(d,)` array; the coefficient has shape `()`.

<!-- run:022-14 -->
```python
import numpy as np

u = np.array([3.0, 1.0])
v = np.array([1.0, 2.0])

alpha = (u @ v) / (v @ v)
p = alpha * v
r = u - p
print("alpha =", alpha, " shape", alpha.shape)
print("p =", p, " shape", p.shape)
print("r =", r, " shape", r.shape)
print("r @ v =", r @ v)
print("||u||^2 =", u @ u, " ||p||^2 + ||r||^2 =", p @ p + r @ r)

unit = v / np.linalg.norm(v)
alpha_unit = u @ unit
print("with a unit direction: coefficient =", round(float(alpha_unit), 6), " projection =", np.round(alpha_unit * unit, 6))
print("norm of p =", round(float(np.linalg.norm(p)), 6), " (equals |coefficient| for a unit direction)")
```

<!-- out:022-14 -->
```text
alpha = 1.0  shape ()
p = [1. 2.]  shape (2,)
r = [ 2. -1.]  shape (2,)
r @ v = 0.0
||u||^2 = 10.0  ||p||^2 + ||r||^2 = 10.0
with a unit direction: coefficient = 2.236068  projection = [1. 2.]
norm of p = 2.236068  (equals |coefficient| for a unit direction)
```

- Line 6: `u @ v` and `v @ v` are dot products (numbers); their quotient is the coefficient.
- Line 7: a number times an array: scalar multiplication. `p` has shape `(2,)`.
- Line 8: array minus array of the same shape.
- Line 12: the orthogonality check, `0.0`.
- Line 13: the split, `10.0` on both sides.
- Lines 15 to 18: the unit-direction form. `unit` is `v/||v||`. For a unit vector `v·v=1`, so the coefficient is the dot product alone, `u @ unit`. Its value is `√5≈2.236068`, a different coefficient from 1, and the projection is the same `[1. 2.]`. With a unit direction, the absolute value of the coefficient equals the length of the projection.

**Picture.**

![The arrow u = (3, 1), the thick arrow p = (1, 2) along the dotted line of all multiples of v, and the dash-dot residual r = (2, −1) from the tip of p to the tip of u, meeting the line at a right angle marked by a small square. Two square markers on the line, for t = 1/4 and t = 2, are joined to the tip of u by longer dashed segments.](../../figures/022_projection.png)

**Moving picture.** [The dot product measures a signed shadow](../../viz/pages/022_dot_product_and_projection.html) It projects u = (3, 1) onto v = (1, 2), giving p = (1, 2) and the perpendicular residual r = (2, −1). Turn u and watch its dot product and signed shadow pass through zero and become negative. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, angle and length sliders, a draggable vector tip and a zero-direction switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute u·v, v·v, p and r·v by hand.

Find the dotted line first: it holds every multiple `tv`. The problem is to pick the point of that line closest to the tip of u. The thick arrow p ends at the chosen point `(1,2)`. The dash-dot arrow r goes from there to the tip of u, and the small square shows that r meets the line at a right angle. The two square markers are other candidates, `t=1/4` and `t=2`; their dashed segments to the tip of u are longer than r. Conclude: the closest point on a line is the one from which the remaining error is perpendicular to the line.

![A parabola, the squared error E(t) = 5(t − 1)² + 5 plotted against the coefficient t from −1 to 3, with its lowest point at t = 1, E = 5 marked by a circle, and square markers at t = 0 (E = 10), t = 0.25 (E = 7.8125) and t = 2 (E = 10).](../../figures/022_error_curve.png)

This is the same problem seen as a function of t. The horizontal axis is the coefficient t and the vertical axis is the squared error `E(t)`. The curve is a parabola that opens upward, and its lowest point (circle) is at `t=α=1` with height `||r||²=5`, the dotted line. The square markers are the candidates of Task B. The height of the curve above the dotted line is the extra error `5(t−1)²`. Conclude: there is exactly one best coefficient, and moving away from it in either direction increases the error by the same amount.

**Common mistake.** Using `α=u·v` and forgetting to divide by `v·v` when v is not a unit vector.

<!-- run:022-15 -->
```python
import numpy as np

u = np.array([3.0, 1.0])
v = np.array([1.0, 2.0])

wrong_alpha = u @ v
wrong_p = wrong_alpha * v
wrong_r = u - wrong_p
print("wrong coefficient:", wrong_alpha, " wrong projection:", wrong_p)
print("wrong residual:", wrong_r, " wrong residual @ v:", wrong_r @ v)
print("squared error with the wrong coefficient:", wrong_r @ wrong_r)

alpha = (u @ v) / (v @ v)
r = u - alpha * v
print("right coefficient:", alpha, " residual @ v:", r @ v, " squared error:", r @ r)
```

<!-- out:022-15 -->
```text
wrong coefficient: 5.0  wrong projection: [ 5. 10.]
wrong residual: [-2. -9.]  wrong residual @ v: -20.0
squared error with the wrong coefficient: 85.0
right coefficient: 1.0  residual @ v: 0.0  squared error: 5.0
```

The wrong coefficient is 5, the wrong "projection" is `(5,10)`, and the wrong residual `(−2,−9)` has dot product −20 with v: not orthogonal. The squared error is 85, against 5 for the correct coefficient. How to notice: always run the check `r·v=0`. The repair: divide by `v·v`, or normalize v first and then use `u·v`. As a rule that must work for every u, the shortcut `α=u·v` is correct exactly when v is a unit vector. Exercise 8 of this lesson proves one direction: a unit vector has `v·v=1`, so `(u·v)/(v·v)=u·v`. The other direction: if the shortcut is right for every u, it is right for `u=v`, which gives `(v·v)/(v·v)=v·v`, that is `1=v·v`, so `||v||=1`. For one particular u the two formulas can agree with a non-unit v, but only when `u·v=0`: with `u=(0,1)` and `v=(2,0)`, both give 0.

**Why a researcher cares.** Projection onto one direction is the first case of three tools you will use repeatedly. (1) Least squares: fitting a model by minimizing a squared error is this section with more directions; lesson 027 does it, and the error identity `E(t)=||r||²+(v·v)(t−α)²` is the one-parameter version of every later least-squares proof. (2) Reading and removing a direction: if a direction v in a model's hidden vectors is believed to carry some feature, then `α=(x·v)/(v·v)` measures how much of it a hidden vector x contains, and `x−αv` is x with that direction removed. [Chapter 17, section 17.7](../../../tutorial/17_linear_algebra_deeper.md) describes what an attention head "sees" as a projection of the hidden vector onto a subspace. (3) Orthogonal splits: `||u||²=||p||²+||r||²` lets you say what fraction of a vector's squared norm lies along a direction, here `5/10`. The usual research error is the one above: using `x·v` as "the amount of v in x" when v is not a unit vector, which makes the measured amount depend on the arbitrary length of v.

## Python calculator experiment

Predict all outputs first. `sum` adds generated component products. `math.sqrt` returns a floating-point square root. `Fraction` preserves exact rational coefficients and residuals in this example. Indices start at zero, matching Python's tuple convention.

```python
import math
from fractions import Fraction

u = (3, 1)
v = (1, 2)
dot = sum(u[k] * v[k] for k in range(2))
v_squared = sum(value * value for value in v)
alpha = Fraction(dot, v_squared)
projected = tuple(alpha * value for value in v)
residual = tuple(u[k] - projected[k] for k in range(2))
print(dot)
print(alpha)
print(" ".join(str(value) for value in projected))
print(" ".join(str(value) for value in residual))
print(sum(residual[k] * v[k] for k in range(2)))
print(math.sqrt(3**2 + 4**2))
```

Expect `5`, `1`, `1 2`, `2 -1`, `0`, `5.0`. The string method `" ".join(...)` displays the components separated by spaces; it changes presentation, not their Fraction values. Explain aloud why the zero dot product verifies orthogonality for these supplied vectors. Then consider v=(0,0) before executing: the Fraction denominator would vanish, so this calculator must reject that input rather than pretend the formula covers it.

### Step by step: the Python calculator experiment

This part reads the program above aloud, traces every name by hand, runs it with intermediate values printed, and then runs the case the text warns about, `v=(0,0)`.

**Say it aloud.** Line by line.

- `dot = sum(u[k] * v[k] for k in range(2))`: "dot is assigned the sum of u at k times v at k, for k in range two."
- `v_squared = sum(value * value for value in v)`: "v squared is assigned the sum of value times value, for each value in v." By meaning: `v·v`, the squared norm of v.
- `alpha = Fraction(dot, v_squared)`: "alpha is assigned the fraction dot over v squared": the exact projection coefficient.
- `projected = tuple(alpha * value for value in v)`: "projected is assigned the tuple of alpha times value, for each value in v": the vector `αv`.
- `residual = tuple(u[k] - projected[k] for k in range(2))`: "residual is assigned the tuple of u at k minus projected at k, for k in range two."
- `print(math.sqrt(3**2 + 4**2))`: "print the square root of three squared plus four squared."

**How to think about it.** For each name, ask its type and its value after the line runs. Here the types change along the way: `dot` and `v_squared` are integers, `alpha` is a `Fraction`, `projected` and `residual` are tuples of `Fraction` values, and the last printed value is a float. Ask also which line can fail: only the one that divides, `Fraction(dot, v_squared)`, and only when `v_squared` is 0.

**By hand, every step.**

1. `u` is `(3, 1)` and `v` is `(1, 2)`.
2. `dot`: k = 0 gives `3 * 1 = 3`; k = 1 gives `1 * 2 = 2`; the sum is 5.
3. `v_squared`: `1 * 1 = 1` and `2 * 2 = 4`; the sum is 5.
4. `alpha`: `Fraction(5, 5)`, which Python reduces to 1.
5. `projected`: `1 * 1 = 1` and `1 * 2 = 2`, so `(1, 2)` (as fractions).
6. `residual`: `3 − 1 = 2` and `1 − 2 = −1`, so `(2, −1)`.
7. The prints: `5`; `1`; `1 2`; `2 -1`.
8. The fifth print: `residual[0] * v[0] + residual[1] * v[1]` is `2 * 1 + (−1) * 2 = 0`. It prints `0`.
9. The sixth print: `3**2 + 4**2` is `9 + 16 = 25`; `math.sqrt(25)` is the float `5.0`.
10. Check by a different route: Task A of the previous part found `α=1`, `p=(1,2)`, `r=(2,−1)` and `r·v=0` for the same vectors.

**In Python, line by line.** The original program with one added print per intermediate name, then the zero-direction case.

<!-- run:022-16 -->
```python
import math
from fractions import Fraction

u = (3, 1)
v = (1, 2)
dot = sum(u[k] * v[k] for k in range(2))
v_squared = sum(value * value for value in v)
alpha = Fraction(dot, v_squared)
projected = tuple(alpha * value for value in v)
residual = tuple(u[k] - projected[k] for k in range(2))
print(dot)
print(alpha)
print(" ".join(str(value) for value in projected))
print(" ".join(str(value) for value in residual))
print(sum(residual[k] * v[k] for k in range(2)))
print(math.sqrt(3**2 + 4**2))

print("--- types and raw values ---")
print("dot:", type(dot).__name__, dot, "  v_squared:", type(v_squared).__name__, v_squared)
print("alpha:", type(alpha).__name__, repr(alpha))
print("projected:", projected)
print("residual:", residual)

print("--- the zero direction ---")
v = (0, 0)
dot = sum(u[k] * v[k] for k in range(2))
v_squared = sum(value * value for value in v)
print("dot =", dot, " v_squared =", v_squared)
try:
    alpha = Fraction(dot, v_squared)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:022-16 -->
```text
5
1
1 2
2 -1
0
5.0
--- types and raw values ---
dot: int 5   v_squared: int 5
alpha: Fraction Fraction(1, 1)
projected: (Fraction(1, 1), Fraction(2, 1))
residual: (Fraction(2, 1), Fraction(-1, 1))
--- the zero direction ---
dot = 0  v_squared = 0
ZeroDivisionError: Fraction(0, 0)
```

- Lines 1 to 16 are the original program. Its six printed lines are `5`, `1`, `1 2`, `2 -1`, `0`, `5.0`, as the trace predicted.
- Lines 19 to 22: the types. `dot` and `v_squared` are `int`. `alpha` is a `Fraction`, shown by `repr` as `Fraction(1, 1)`: the value one, stored as a fraction. The tuples hold `Fraction` objects; `" ".join(str(value) ...)` in the original program only changed how they were displayed.
- Lines 25 to 28: with `v = (0, 0)` both sums are 0.
- Lines 29 to 32: `Fraction(0, 0)` raises `ZeroDivisionError`. The division fails and control passes to the `except` block, which prints the message. Execution then continues after that block; here the snippet ends. The failed assignment gives `alpha` no new value, so it still holds the earlier coefficient 1. That old value is not a coefficient for the zero direction.

**Common mistake.** Replacing the exact `Fraction` by float division and then testing orthogonality with `== 0`. With floats, a residual that is orthogonal in exact arithmetic can have a dot product that is a tiny nonzero number.

<!-- run:022-17 -->
```python
from fractions import Fraction

u = (0.3, 0.1)
v = (0.1, 0.7)
alpha = sum(a * b for a, b in zip(u, v)) / sum(b * b for b in v)
residual = tuple(a - alpha * b for a, b in zip(u, v))
check = sum(r * b for r, b in zip(residual, v))
print("float residual . v =", repr(check))
print("equal to zero?", check == 0)
print("close to zero?", abs(check) < 1e-12)

uf = (Fraction(3, 10), Fraction(1, 10))
vf = (Fraction(1, 10), Fraction(7, 10))
alpha_f = sum(a * b for a, b in zip(uf, vf)) / sum(b * b for b in vf)
residual_f = tuple(a - alpha_f * b for a, b in zip(uf, vf))
print("exact alpha =", alpha_f, "  exact residual . v =", sum(r * b for r, b in zip(residual_f, vf)))
```

<!-- out:022-17 -->
```text
float residual . v = 1.3877787807814457e-17
equal to zero? False
close to zero? True
exact alpha = 1/5   exact residual . v = 0
```

The float check is a number of size about `10⁻¹⁷`, not zero, so `== 0` prints `False` for a residual that is orthogonal in exact arithmetic (the last line shows the exact value 0). How to notice: an orthogonality or equality test that fails for inputs you computed by hand. The repair: with floats, test `abs(check) < tolerance` for a small tolerance chosen for the size of the numbers, or use exact fractions when the inputs are rational, as the original program does.

**Why a researcher cares.** This small program has the structure of a research measurement: compute a coefficient, compute what is left, and verify a property that must hold (`r·v=0`) before trusting the numbers. The verification line is the part people leave out. It costs one line and can expose errors that destroy orthogonality, such as the missing division in snippet 022-15. It cannot confirm that the inputs have their intended roles. For example, swapping `u=(3,1)` and `v=(1,2)` solves a different problem: the coefficient is `5/10=1/2`, the projection is `(3/2,1/2)`, and the residual is `(−1/2,3/2)`. Its dot product with the supplied direction `(3,1)` is `−3/2+3/2=0`, although the intended projection was `(1,2)`. Also check which vector is being approximated, which supplies the direction, and which axes the code uses. The same discipline applies to the attention code: after computing the weights in `code/transformer.py` line 64, each row must sum to one, and [Chapter 6, section 6.3](../../../tutorial/06_attention_intuition.md) states that property ("Each row sums to 1") beside its hand calculation.

## Mental model

The dot product combines matching components into one alignment score. The norm measures size, and projection chooses the closest available multiple of a direction. The shadow picture helps with orthogonal projection in ordinary geometry, but an arbitrary drawing can hide coordinate scaling. The algebra states the objective, its denominator restriction, and its exact optimality condition.

## Speaking the language

Read `u·v` as “u dot v, the sum of corresponding component products.” Read `||v||` as “the Euclidean norm of v.” Read `r·v=0` as “the residual is orthogonal to the direction.” Say “projection coefficient” for α and “projected vector” for αv. Neither is the full original vector unless the residual is zero.

**A correction to the text above.** The last sentence says that neither the projection coefficient α nor the projected vector αv "is the full original vector unless the residual is zero". That is true of αv and misleading about α. The coefficient α is a number, so it is never the vector u, whatever the residual is. The correct statement: the projected vector αv equals u exactly when the residual `r=u−αv` is the zero vector. Working: `u=(2,4)`, `v=(1,2)`: `u·v=2+8=10`, `v·v=1+4=5`, `α=10/5=2`, `αv=(2,4)=u`, and `r=(0,0)`. Here αv is the full vector u, while α is the number 2.

## Translation practice

“The squared length of the error” becomes `||u−p||²=Σ_k(u_k−p_k)²`, or Python `sum((u[k] - p[k])**2 for k in range(len(u)))` after checking shapes. Repair “zero dot product means one input must be zero”: nonzero orthogonal vectors are counterexamples. Repair “normalization is harmless”: it removes magnitude and is undefined at zero.

## Exercises

1. For u=(2,−1,2), v=(1,3,−2), compute u·v and both squared norms.
2. Normalize (3,4). Why is the same instruction undefined for (0,0)?
3. Find all real t making (1,t) orthogonal to (2,−1).
4. For u=(4,2), v=(1,0), find coefficient, projection, residual, and minimum squared error.
5. Repeat question 4 using v=(−2,0). Which result changes?
6. Check Cauchy–Schwarz for u=(1,1) and v=(1,−1). Is equality attained?
7. Expand `||(1,0)+(1,0)||²`. Identify the cross term missing from an attempted Pythagorean argument.
8. Prove that if v is a unit vector, the projection coefficient simplifies to u·v. Explain why that simplification fails for a general nonzero v.

## Worked solutions

1. Dot product `2−3−4=−5`; squared norms `4+1+4=9` and `1+9+4=14`. Their norm product is √126, larger than five as the inequality requires.
2. Divide by norm five to get `(3/5,4/5)`. Its squared norm is 9/25+16/25=1. The zero vector's norm is zero, so the required division is undefined.
3. Dot product 2−t must vanish, hence t=2. The vector (1,2) is nonzero and perpendicular to (2,−1).
4. α=4; projection (4,0); residual (0,2); minimum squared error four. Any other coefficient t gives error `(4−t)²+4`.
5. α=−2 because the dot product is −8 and squared norm four. Multiplying that coefficient by (−2,0) still gives (4,0), so the projected vector, residual, and error are unchanged.
6. Dot product zero; each norm is √2, so the inequality is `0≤2`, strict. The vectors are orthogonal rather than scalar multiples.
7. The sum is (2,0), with squared norm four. Expansion gives `1+2(1)+1`; the cross term is two. Pythagoras requires orthogonality, which these equal nonzero vectors do not have.
8. Unit length gives v·v=1, so `(u·v)/(v·v)=u·v`. Without that hypothesis the denominator need not be one; omitting it changes the closest multiple.

**A correction to the text above.** Solution 8 ends "omitting it changes the closest multiple". That holds whenever `u·v≠0`, and fails when `u·v=0`. For a nonzero v that is not a unit vector, the correct coefficient `(u·v)/(v·v)` and the shortcut `u·v` are equal exactly when `u·v=0`, because `(u·v)/(v·v)−u·v=(u·v)(1/(v·v)−1)` and the second factor is not zero when `v·v≠1`. Working: `u=(0,1)`, `v=(2,0)`: `u·v=0`, `v·v=4`, and both formulas give the coefficient 0 and the closest multiple `(0,0)`. With `u=(3,1)` and the same v: `u·v=6`, the correct coefficient is `6/4=3/2` with closest multiple `(3,0)`, while the shortcut gives 6 and `(12,0)`. So the explanation asked for in exercise 8 is: without `v·v=1` the shortcut is wrong for every u with `u·v≠0`.

## Checkpoint

Project u=(2,3) onto the direction v=(1,1). The coefficient is 5/2, the projection is `(5/2,5/2)`, and the residual is `(−1/2,1/2)`. Verify orthogonality and the split `13=25/2+1/2`. Explain how the completed-square error formula proves this approximation is optimal for every real coefficient, while one successful calculation only checks this instance.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a dot product, a norm, a similarity or a projection appears in a paper or in code.

1. **Objects.** Which two vectors enter? Do they have the same number of components? What does each represent (a query, a key, a weight vector, a feature record)?
2. **Output.** Is the result a scalar (dot product, norm, coefficient, cosine) or a vector (projection, residual, unit vector)? What shape should the code print?
3. **Scale.** Which input is being rescaled? The dot product scales with either vector. For nonzero inputs, cosine similarity is unchanged by positive rescaling of either vector. The projected vector is unchanged by nonzero rescaling of the direction v, but scales with u. Its coefficient also depends on the chosen scale of v. For `u=(3,1)`, `v=(1,2)`, the coefficient is 1 and the projection is `(1,2)`; doubling u gives coefficient 2 and projection `(2,4)`. Which behavior does the application intend?
4. **Units and coordinates.** Are the components comparable? Would rescaling one feature change the answer?
5. **Zero.** Check the actual denominator. Normalizing a vector needs its own norm to be nonzero. Cosine similarity needs both norms to be nonzero. The projection coefficient needs only `v≠0`: for `u=(0,0)` and `v=(1,2)`, `α=0/5=0`, and both the projection and residual are `(0,0)`.
6. **Check.** Which identity must hold? For a projection, verify the intended input roles, that p is a multiple of v, and that `r=u−p` satisfies `r·v=0`; norm one after normalizing; `|u·v| ≤ ||u|| ||v||`; `||u+v|| ≤ ||u||+||v||`.
7. **Floats.** Is a comparison with exactly 0 or exactly 1 being made on rounded numbers? Use a tolerance, and clamp a cosine before `acos`.
8. **Claim.** Is a statement about geometry (orthogonal, aligned) being used as a statement about meaning (unrelated, similar)? What extra evidence would that need?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- The attention score is a dot product: `code/transformer.py` line 57, `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`; the NumPy version is `code/01_attention_numpy.py` line 43. By hand in [Chapter 6, section 6.3, Step 2](../../../tutorial/06_attention_intuition.md): `S_ij = q_i·k_j`.
- Dot product, norm and cosine similarity on small word vectors: [Chapter 2, section 2.3](../../../tutorial/02_math_from_zero.md).
- A neuron's score `z=w·x+b`: [Chapter 3, section 3.1](../../../tutorial/03_neural_networks_from_zero.md).
- The output scores as dot products of the final vector with every word's embedding: [Chapter 7, section 7.3](../../../tutorial/07_transformer_architecture.md).
- A norm used to limit the size of the gradient: `clip_grad_norm_` in `code/01_first_taste.py` line 236 and `code/03_train_tiny_gpt.py` line 143.
- Projections onto subspaces and what an attention head reads: [Chapter 17, section 17.7](../../../tutorial/17_linear_algebra_deeper.md).

The picture below shows the first pointer with Chapter 6's numbers.

![Left: the query arrow q1 = (2, 0) and three dashed key arrows k1 = (0, 1), k2 = (2, 0), k3 = (1, 1), each labelled with its dot product with q1: 0, 4 and 2. Right: a three-by-three table of all dot products of the queries (rows) with the keys (columns): 0 4 2, 1 0 1, 1 2 2.](../../figures/022_attention_scores.png)

**Picture.** Left panel first: the solid arrow is the query `q₁=(2,0)` and the dashed arrows are the three keys. The key `k₁=(0,1)` is at a right angle to the query and scores 0. The key `k₂=(2,0)` points the same way and scores 4. The key `k₃=(1,1)` is at 45 degrees and scores 2. Right panel: the same calculation for all three queries. Row i, column j holds `q_i·k_j`; a darker cell is a larger score, and the number is printed in each cell. The first row, `0 4 2`, is the left panel. This table is the matrix S of Chapter 6, Step 2. Conclude: an attention score table is nothing more than every query dotted with every key.

### A small investigation

The paper divides each attention score by `√d_k` and gives a reason in a footnote: if the components of q and k are independent random numbers with mean 0 and variance 1, then their dot product has mean 0 and variance `d_k`. Variance and standard deviation are taught in the probability lessons; for this experiment you need only this: the **standard deviation** of a list of numbers measures how far they typically lie from their average, and it is the square root of the variance. The **population** means the full distribution from which we draw, not the finite list we happen to observe. Under the stated independence, mean and variance assumptions, the population variance of `q·k` is exactly d and its standard deviation is exactly `√d`. The finite list gives an estimate, which can differ from that value. The experiment tests whether these estimates stay close to `√d`.

**By hand, every step.** Before the larger run, compute the standard deviation of `(-1,1)` using NumPy's default rule.

1. Find the average: `(-1+1)/2=0`.
2. Subtract it from each entry: `-1−0=−1` and `1−0=1`.
3. Square each difference: `(−1)²=1` and `1²=1`.
4. Average those squares: `(1+1)/2=1`. This is the variance of this list.
5. Take the square root: `√1=1`. This is its standard deviation.

**Say it aloud.** "Subtract the mean, square the differences, average the squares, then take the square root." The default `.std()` divides the sum of squared differences by the number of entries (`ddof=0`). It treats this list as the complete set for that calculation; when the list is a random sample, its result only estimates the generating population's standard deviation.

**In Python, line by line.** Check those five steps before drawing the random vectors.

<!-- run:022-21 -->
```python
import numpy as np

values = np.array([-1.0, 1.0])
mean = values.mean()
deviations = values - mean
squared = deviations ** 2
variance = squared.mean()
print("mean:", mean)
print("deviations:", deviations)
print("squared deviations:", squared)
print("mean squared deviation:", variance)
print("square root:", np.sqrt(variance))
print("NumPy std:", values.std())
```

<!-- out:022-21 -->
```text
mean: 0.0
deviations: [-1.  1.]
squared deviations: [1. 1.]
mean squared deviation: 1.0
square root: 1.0
NumPy std: 1.0
```

`values` stores the two inputs; `mean` stores their average. `deviations` subtracts that number from each entry, and `squared` squares each difference. `variance` averages the squares. The last two lines compare its square root with `.std()`; both give `1.0`.

- **Prediction, written before running.** For a finite sample of random vectors with d components, the measured standard deviation of `q·k` is close to `√d`: about 2, 4, 8, 16 and 32 for d = 4, 16, 64, 256 and 1024. After dividing by `√d` it is close to 1 for every d. I also predict that the cosine similarity of two random vectors gets closer to 0 as d grows (the scatter plot in the Cauchy–Schwarz part suggested this), without a predicted formula.
- **Method.** For each d, draw 20,000 pairs of vectors whose components come from NumPy's `standard_normal` (a distribution with mean 0 and variance 1; a finite draw need not have exactly those statistics), seed 0. Compute the 20,000 dot products, their standard deviation, the same after division by `√d`, and the average absolute cosine.
- **Criterion, decided before running.** The prediction passes if the ratio (standard deviation of `q·k`) / `√d` is between 0.95 and 1.05 for every d. A ratio outside that range for any d counts as a failure of the prediction.

<!-- run:022-18 -->
```python
import numpy as np

rng = np.random.default_rng(0)
pairs = 20000
print("    d  std of q.k  sqrt(d)   ratio  std of q.k/sqrt(d)  mean |cosine|")
for d in (4, 16, 64, 256, 1024):
    q = rng.standard_normal((pairs, d))
    k = rng.standard_normal((pairs, d))
    dots = (q * k).sum(axis=1)
    cosines = dots / (np.linalg.norm(q, axis=1) * np.linalg.norm(k, axis=1))
    std = dots.std()
    print(f"{d:5d} {std:11.3f} {np.sqrt(d):8.3f} {std / np.sqrt(d):7.3f} {(dots / np.sqrt(d)).std():19.3f} "
          f"{np.abs(cosines).mean():14.4f}")
print("largest |cosine| among the 20000 pairs at d = 1024:", round(float(np.abs(cosines).max()), 4))
```

<!-- out:022-18 -->
```text
    d  std of q.k  sqrt(d)   ratio  std of q.k/sqrt(d)  mean |cosine|
    4       2.001    2.000   1.001               1.001         0.4268
   16       4.011    4.000   1.003               1.003         0.2036
   64       7.963    8.000   0.995               0.995         0.0996
  256      16.060   16.000   1.004               1.004         0.0501
 1024      31.937   32.000   0.998               0.998         0.0249
largest |cosine| among the 20000 pairs at d = 1024: 0.1207
```

How the snippet works: `q` and `k` are tables of shape `(20000, d)`, one random vector per row. `(q * k).sum(axis=1)` multiplies matching entries and adds along each row: one dot product per pair, shape `(20000,)`. `.std()` applies the subtract–square–average–root calculation above to those numbers, with `ddof=0`. It measures this finite draw, not the entire generating population. The `f"..."` strings format each number to a fixed width so that the columns line up.

- **Result.** The ratio column reads 1.001, 1.003, 0.995, 1.004 and 0.998: inside the range 0.95 to 1.05 for every d, so the prediction passes. The standard deviation of the raw dot product grows from 2.001 at d = 4 to 31.937 at d = 1024; after division by `√d` it stays at 1.0 to within half a percent. The average absolute cosine falls from 0.4268 to 0.0249, and even the largest of 20,000 at d = 1024 is only 0.1207: the sampled high-dimensional pairs are nearly orthogonal.
- **What would have changed my mind.** Any ratio outside 0.95 to 1.05 would fail the experiment's prediction criterion. A ratio near 1 only at small d would prompt checks of sampling variation, the implementation and the assumptions. It would not by itself show that the population identity is approximate. The observed `7.963` at `d=64` already differs from `√64=8`; a finite-sample estimate need not equal the population value.
- **What this shows and does not show.** These samples agree with the exact population identity under the stated assumptions. They illustrate why the divisor `√d_k` controls the typical score size in this model of random inputs; they do not prove the identity. They also do not show that trained queries and keys are independent random vectors. A cosine of 0.5 in 1024 dimensions exceeds this run's largest observed absolute cosine, 0.1207. That comparison is a reason to investigate, not a probability calculation for learned directions or a proof that chance cannot produce it.

### Say it in one minute

Practise this aloud until you can say it without reading.

"The dot product of two vectors with the same number of components is the sum of the products of matching components. It is one number. The norm of a vector is the square root of its dot product with itself: its length. The dot product equals the product of the two norms times the cosine of the angle between the vectors, so it is positive below ninety degrees, zero at ninety, and negative above. Zero dot product is called orthogonal. Cauchy–Schwarz says that the absolute value of the dot product is at most the product of the norms; the proof uses only that the squared norm of u minus t v is never negative, with a well-chosen t. From it follow two things: cosine similarity always lies between minus one and one, and the norm of a sum is at most the sum of the norms, the triangle inequality. To approximate u by a multiple of a nonzero direction v, the best coefficient is u dot v over v dot v. The projection is that coefficient times v, and the residual, u minus the projection, is orthogonal to v, so the squared norms add. I check each denominator: normalization needs its own vector nonzero, cosine needs both nonzero, and the projection coefficient needs only the direction nonzero. With floats I compare with a tolerance. In a Transformer, every attention score is a query dotted with a key, divided by the square root of the key dimension."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** For `a=(1,−2,2)` and `b=(4,0,−3)` compute `a·b`, `||a||`, `||b||`, the cosine of the angle between them, and the distance `||a−b||`. Verify the Cauchy–Schwarz and triangle inequalities for this pair.

*Solution.*

1. `a·b=1·4+(−2)·0+2·(−3)=4+0−6=−2`.
2. `||a||²=1+4+4=9`, so `||a||=3`.
3. `||b||²=16+0+9=25`, so `||b||=5`.
4. Cosine: `(a·b)/(||a|| ||b||)=−2/(3·5)=−2/15≈−0.1333`. It is negative, so the angle is more than 90 degrees (about 97.7 degrees).
5. `a−b=(1−4,−2−0,2−(−3))=(−3,−2,5)`.
6. `||a−b||²=9+4+25=38`, so the distance is `√38≈6.164`.
7. Check step 6 by the expansion: `||a||²−2(a·b)+||b||²=9−2·(−2)+25=9+4+25=38`. The same.
8. Cauchy–Schwarz: `|a·b|=2` and `||a|| ||b||=15`. `2 ≤ 15` holds.
9. Triangle inequality: `a+b=(5,−2,−1)`, `||a+b||²=25+4+1=30`, `||a+b||=√30≈5.477`. `||a||+||b||=8`. `5.477 ≤ 8` holds.

**Problem 2 (by hand: a projection with fractions).** Project `u=(4,3)` onto the direction `v=(2,1)`. Give the coefficient, the projection, the residual, and verify orthogonality and the split of the squared norm.

*Solution.*

1. `u·v=4·2+3·1=11`.
2. `v·v=4+1=5`, not zero.
3. `α=11/5`.
4. `p=(11/5)(2,1)=(22/5,11/5)`.
5. `r=u−p=(20/5−22/5,15/5−11/5)=(−2/5,4/5)`.
6. Orthogonality: `r·v=(−2/5)·2+(4/5)·1=−4/5+4/5=0`.
7. `||u||²=16+9=25`.
8. `||p||²=484/25+121/25=605/25=121/5`.
9. `||r||²=4/25+16/25=20/25=4/5`.
10. Split: `121/5+4/5=125/5=25`. It equals `||u||²`.
11. Check `||p||²` by a different route: `||p||²=α²(v·v)=(121/25)·5=121/5`. The same.

**Problem 3 (find and repair the error).** A student writes: "To normalize `v=(1,2,2)` I divide by the total `1+2+2=5` and get `(1/5,2/5,2/5)`, which is a unit vector." Find the error, show by calculation that the result is not a unit vector, and give the correct one.

*Solution.*

1. The error: a unit vector has Euclidean norm one. Dividing by the sum of the components makes the components sum to one, which is a different condition.
2. Norm of the student's vector: squares `1/25`, `4/25`, `4/25`; sum `9/25`; root `3/5`. The norm is `3/5`, not 1.
3. Correct method: divide by the norm. `||v||²=1+4+4=9`, `||v||=3`.
4. Unit vector: `(1/3,2/3,2/3)`.
5. Check: squares `1/9`, `4/9`, `4/9`; sum `9/9=1`; root 1.
6. How the check would have caught it: compute the norm of the result; it must be 1.
7. Remark: dividing by the sum is a legitimate operation with a different purpose. For a finite list of nonnegative numbers with at least one positive entry, its sum S is positive and dividing each entry by S gives weights whose sum is `S/S=1` (lesson 021's weighted averages). An all-zero list has `S=0`, so this division is undefined. The word "normalize" is used for both, so always ask "normalized to what?".

**Problem 4 (explain aloud).** A colleague says: "The attention score is the cosine similarity between the query and the key, scaled by a constant." Explain aloud, in under a minute, what is right and what is wrong in this sentence.

*Model answer.* "The score is the dot product of the query and the key, divided by the square root of the key dimension. The dot product equals the norm of the query times the norm of the key times the cosine of the angle between them. So the cosine is one of three factors, and the two norms are the others. Cosine similarity would divide by those two norms, which differ from pair to pair. The Transformer divides by one fixed number, the square root of d k, which is the same for every pair. That constant keeps the typical size of the scores from growing with the dimension; it does not remove the lengths. So a key with a large norm gets a larger score from every query that points roughly its way. If I wanted pure direction matching I would have to normalize the query and the key first, and that is a different model."

**Problem 5 (coding).** Write a plain-Python function `cosine_similarity(a, b)` that raises `ValueError` for unequal lengths and for a zero vector, and that clamps its result into the interval from −1 to 1. Test it on the king, queen and apple vectors of Chapter 2 of the main tutorial and compare with NumPy.

*Solution.*

<!-- run:022-19 -->
```python
import math

import numpy as np


def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError(f"{len(a)} components and {len(b)} components")
    d = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity with a zero vector is undefined")
    return max(-1.0, min(1.0, d / (na * nb)))


king = (0.9, 0.8, 0.1, 0.0)
queen = (0.9, 0.1, 0.8, 0.0)
apple = (0.0, 0.0, 0.0, 0.9)
print("king . queen =", round(sum(x * y for x, y in zip(king, queen)), 4))
print("norm of king =", round(math.sqrt(sum(x * x for x in king)), 4))
print("cosine(king, queen) =", round(cosine_similarity(king, queen), 4))
print("cosine(king, apple) =", round(cosine_similarity(king, apple), 4))
print("cosine(king, king)  =", round(cosine_similarity(king, king), 4))
print("cosine(king, -king) =", round(cosine_similarity(king, tuple(-x for x in king)), 4))
print("cosine(king, 10 * queen) =", round(cosine_similarity(king, tuple(10 * x for x in queen)), 4))

k = np.array(king)
q = np.array(queen)
print("NumPy:", round(float(k @ q / (np.linalg.norm(k) * np.linalg.norm(q))), 4))
for bad in ((king, (1.0, 2.0)), (king, (0.0, 0.0, 0.0, 0.0))):
    try:
        cosine_similarity(*bad)
    except ValueError as e:
        print(type(e).__name__ + ":", e)
```

<!-- out:022-19 -->
```text
king . queen = 0.97
norm of king = 1.2083
cosine(king, queen) = 0.6644
cosine(king, apple) = 0.0
cosine(king, king)  = 1.0
cosine(king, -king) = -1.0
cosine(king, 10 * queen) = 0.6644
NumPy: 0.6644
ValueError: 4 components and 2 components
ValueError: cosine similarity with a zero vector is undefined
```

How it works. The function computes the dot product and the two norms with generator expressions, refuses unequal lengths before `zip` could truncate, refuses a zero norm before dividing, and clamps the quotient with `max(-1.0, min(1.0, ...))`. The outputs match Chapter 2: `king·queen=0.97`, the norm of king is 1.2083, and the cosine is 0.6644 (Chapter 2 rounds it to 0.66). King and apple share no nonzero position, so their cosine is 0. A vector with itself gives 1 and with its negative gives −1: the two equality cases of Cauchy–Schwarz. Multiplying queen by 10 leaves the cosine at 0.6644, while the dot product would become ten times larger.

**Problem 6 (connects to machine learning).** In [Chapter 6, section 6.3](../../../tutorial/06_attention_intuition.md) the queries are the rows `q₁=(2,0)`, `q₂=(0,1)`, `q₃=(1,1)` and the keys are `k₁=(0,1)`, `k₂=(2,0)`, `k₃=(1,1)`, with `d_k=2`. (a) Compute the three scores of query 1 by hand, then divide each by `√d_k`. (b) Compute the whole table with plain loops and compare with NumPy's `Q @ K.T` and with the chapter's matrix.

*Solution.*

1. `q₁·k₁=2·0+0·1=0`.
2. `q₁·k₂=2·2+0·0=4`.
3. `q₁·k₃=2·1+0·1=2`.
4. `√d_k=√2≈1.4142`.
5. Scaled scores: `0/1.4142=0`, `4/1.4142≈2.828`, `2/1.4142≈1.414`. These are the first row of the chapter's Step 3.
6. Which key wins and why: `k₂` has the same direction as `q₁` (cosine 1) and norm 2; `k₃` has norm `√2` and cosine `1/√2`, so its score is `2·√2·(1/√2)=2`; `k₁` is orthogonal to `q₁`.

<!-- run:022-20 -->
```python
import math

import numpy as np

Q = [(2, 0), (0, 1), (1, 1)]
K = [(0, 1), (2, 0), (1, 1)]
d_k = 2

S = []
for i in range(len(Q)):
    row = []
    for j in range(len(K)):
        score = sum(Q[i][c] * K[j][c] for c in range(d_k))
        row.append(score)
    S.append(row)
    print("query", i + 1, "scores:", row)
print("row 1 scaled:", [round(s / math.sqrt(d_k), 3) for s in S[0]])

Qa = np.array(Q, dtype=float)
Ka = np.array(K, dtype=float)
print("shapes: Q", Qa.shape, " K", Ka.shape, " K.T", Ka.T.shape)
S_np = Qa @ Ka.T
print("Q @ K.T shape", S_np.shape)
print(S_np)
print("loops and NumPy agree:", np.array_equal(S_np, np.array(S, dtype=float)))
print(np.round(S_np / np.sqrt(d_k), 3))
```

<!-- out:022-20 -->
```text
query 1 scores: [0, 4, 2]
query 2 scores: [1, 0, 1]
query 3 scores: [1, 2, 2]
row 1 scaled: [0.0, 2.828, 1.414]
shapes: Q (3, 2)  K (3, 2)  K.T (2, 3)
Q @ K.T shape (3, 3)
[[0. 4. 2.]
 [1. 0. 1.]
 [1. 2. 2.]]
loops and NumPy agree: True
[[0.    2.828 1.414]
 [0.707 0.    0.707]
 [0.707 1.414 1.414]]
```

How it works. The two nested loops visit every (query, key) pair; the innermost `sum` is the dot product over the `d_k=2` components. The table is `[[0, 4, 2], [1, 0, 1], [1, 2, 2]]`, the matrix S of the chapter. In NumPy, `Ka.T` is the transpose of the key table (lesson 021 introduced `.T`), and `Qa @ Ka.T` computes all nine dot products in one operation: for two tables, `@` puts the dot product of row i of the left table with column j of the right table at position `[i, j]`. Lesson 023 defines this operation, matrix multiplication; here it is used only as "the table of all dot products", and the loops confirm it. The shapes are `(3, 2)`, `(2, 3)` and the result `(3, 3)`: one row per query, one column per key. The last print is the chapter's Step 3 table.

**Problem 7 (hard: a proof).** Prove the parallelogram law: for all u and v in `ℝ^d`, `||u+v||²+||u−v||²=2||u||²+2||v||²`. Check it on `u=(3,1)`, `v=(1,2)`, and say what it means for a parallelogram.

*Solution.*

- What is to be shown: an identity between two numbers, for every pair of vectors.
- What may be assumed: the two expansions from the part on angles.

1. `||u+v||²=||u||²+2(u·v)+||v||²`. (Expansion with a plus sign.)
2. `||u−v||²=||u||²−2(u·v)+||v||²`. (Expansion with a minus sign.)
3. Add the two equations. Left sides: `||u+v||²+||u−v||²`.
4. Right sides: `||u||²+||u||²=2||u||²`; `2(u·v)−2(u·v)=0`; `||v||²+||v||²=2||v||²`.
5. Therefore `||u+v||²+||u−v||²=2||u||²+2||v||²`.

Numbers: `u+v=(4,3)` has squared norm 25. `u−v=(2,−1)` has squared norm 5. Left side: 30. Right side: `2·10+2·5=30`. Equal. Meaning: in the parallelogram with sides u and v (the picture of lesson 021's addition), `u+v` and `u−v` are the two diagonals. The law says that the squares of the two diagonals add up to the squares of the four sides. No hypothesis about the angle was needed; the cross terms cancel whatever `u·v` is.

**Problem 8 (hard: scaling and cosine).** Let u and v be nonzero and let c be a nonzero real number. Prove that the cosine similarity of `cu` and v equals the cosine similarity of u and v when `c>0`, and equals its negative when `c<0`. Then state what happens to the dot product, and what this implies for attention scores.

*Solution.*

1. Numerator: `(cu)·v=c(u·v)`. (Third law of the dot product.)
2. Denominator: `||cu|| ||v||=|c| ||u|| ||v||`. (Scaling rule for the norm.) It is not zero, because `c≠0` and both vectors are nonzero.
3. Quotient: `[c(u·v)]/[|c| ||u|| ||v||]=(c/|c|)·[(u·v)/(||u|| ||v||)]`.
4. If `c>0` then `|c|=c` and `c/|c|=1`: the cosine is unchanged.
5. If `c<0` then `|c|=−c` and `c/|c|=−1`: the cosine changes sign.
6. Check with numbers: `u=(3,1)`, `v=(1,2)`, cosine `1/√2`. With `c=−2`: `cu=(−6,−2)`, `(cu)·v=−6−4=−10`, `||cu||=√40`, `||v||=√5`, `√40·√5=√200=10√2`, cosine `−10/(10√2)=−1/√2`. The sign flipped and the size stayed.
7. The dot product, by step 1, is multiplied by c: it scales with the length of u.
8. For attention: replacing a nonzero key k by `2k` keeps its direction and doubles `q·k/√d_k`. For nonzero queries, the cosine is unchanged. A positive score increases, a zero score stays zero, and a negative score becomes more negative. For example, query `(2,0)` gives raw dot products 2, 0 and −2 for keys `(1,1)`, `(0,1)` and `(−1,1)`; doubling the keys gives 4, 0 and −4. The positive divisor `√d_k` preserves these signs. A larger key norm can therefore raise attention to that token from queries with a positive dot product, with the other keys fixed; it does not raise its score for every query. Reading an attention pattern as "these directions match" ignores the role of length and sign.

## Notebook

The companion notebook is [pq022_dot_products_norms_and_projections.ipynb](../../../notebooks/prereq_steps/pq022_dot_products_norms_and_projections.ipynb) (source of truth: `pq022_dot_products_norms_and_projections.py` in the same folder, in Jupytext percent format). It follows this lesson's order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the vectors u and v, the scalar, the direction of projection, the list of coefficients t, the dimensions and the seed of the investigation. The notebook draws this lesson's eight figures live from `code/prereq_steps/figures/f022.py`, adds a projection plot and an error curve that redraw for your own u and v, checks the completed square symbolically with SymPy, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pq022_dot_products_norms_and_projections.ipynb` from the repository root.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page.

**Primary sources**

1. D. Margalit and J. Rabinoff, *Interactive Linear Algebra*, section 6.1 "Dot Products and Orthogonality". <https://textbooks.math.gatech.edu/ila/dot-product.html>. Accessed 2026-12-08. Defines the dot product, the length of a vector as the square root of `x·x`, the distance between two points as the length of their difference, unit vectors, and orthogonal vectors (dot product zero); states `x·y=y·x`, `(x+y)·z=x·z+y·z`, `(cx)·y=c(x·y)` and that scaling by c scales the length by `|c|`; states "the zero vector is orthogonal to every vector". Used in: the sections on the dot product, the norm, and orthogonality.
2. D. Margalit and J. Rabinoff, *Interactive Linear Algebra*, section "Orthogonal Projection". <https://textbooks.math.gatech.edu/ila/projections.html>. Accessed 2026-12-08. States that the orthogonal projection is "the closest vector" and gives, for a line spanned by u, the formula `x_L = ((u·x)/(u·u)) u`, with the difference orthogonal to the line. Used in: the section on projection.
3. S. Boyd and L. Vandenberghe, *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares*, Cambridge University Press; free PDF from the authors' page <https://web.stanford.edu/~boyd/vmls/> (file `vmls.pdf`). Accessed 2026-12-08. Section 3.4 states the Cauchy–Schwarz inequality `|aᵀb| ≤ ‖a‖‖b‖`, proves it from `0 ≤ ‖βa − αb‖²` (a different choice of vector from this lesson's `u−tv`, with the same idea that a squared norm is nonnegative), states the equality condition, defines the angle through `aᵀb = ‖a‖‖b‖ cos θ` and classifies acute and obtuse angles by the sign of `aᵀb`; section 3.1 states the triangle inequality `‖x+y‖ ≤ ‖x‖+‖y‖` and section 3.2 its distance form. Used in: the sections on angles, Cauchy–Schwarz and the triangle inequality.
4. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762 (first version 12 June 2017; version 7, 2 August 2023). <https://arxiv.org/abs/1706.03762v7>, text read at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Section 3.2.1: "We compute the dot products of the query with all keys, divide each by √d_k"; equation (1); the reason for scaling ("the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients"); the footnote that for components that "are independent random variables with mean 0 and variance 1" the dot product "has mean 0 and variance d_k". Used in: Why a researcher cares (dot product, angles), A small investigation, Problems 4, 6 and 8.
5. NumPy Developers, *NumPy v2.5 Manual*, `numpy.dot`. <https://numpy.org/doc/2.5/reference/generated/numpy.dot.html>. Accessed 2026-12-08. "If both a and b are 1-D arrays, it is inner product of vectors (without complex conjugation)"; raises `ValueError` when the sizes that must match differ. Used in: the section on the dot product.
6. NumPy Developers, *NumPy v2.5 Manual*, `numpy.matmul`. <https://numpy.org/doc/2.5/reference/generated/numpy.matmul.html>. Accessed 2026-12-08. "The matmul function implements the semantics of the @ operator"; "If both arguments are 2-D they are multiplied like conventional matrices"; a 1-D argument is promoted by adding a dimension that is removed afterwards. Used in: `u @ v` throughout; Problem 6.
7. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.norm`. <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.norm.html>. Accessed 2026-12-08. With the default `ord=None` the result is the 2-norm for vectors; "If axis is an integer, it specifies the axis of x along which to compute the vector norms"; "If both axis and ord are None, the 2-norm of x.ravel will be returned" (the whole table treated as one long vector). Used in: the section on the norm and its Common mistake.
8. NumPy Developers, *NumPy v2.5 Manual*, `numpy.seterr`. <https://numpy.org/doc/2.5/reference/generated/numpy.seterr.html>. Accessed 2026-12-08. "Invalid operation: result is not an expressible number, typically indicates that a NaN was produced"; the `warn` mode prints a `RuntimeWarning`. Used in: the Common mistake of the section on the norm. (The page does not list the default mode; that NumPy warns by default here is shown by the snippet's own output, not by the page.)
9. NumPy Developers, *NumPy v2.5 Manual*, "Random Generator". <https://numpy.org/doc/2.5/reference/random/generator.html>. Accessed 2026-12-08. `default_rng(seed)` constructs a generator; a fixed seed gives "reproducible results"; `standard_normal` draws "samples from a standard Normal distribution (mean=0, stdev=1)". Used in: the triangle-inequality snippet and A small investigation.
10. Python Software Foundation, *The Python Standard Library*, version 3.13, "math". <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.sqrt`: "Return the square root of x"; `math.hypot`: "Return the Euclidean norm, sqrt(sum(x**2 for x in coordinates))"; `math.acos`: "Return the arc cosine of x, in radians"; `math.degrees`: "Convert angle x from radians to degrees". Used in: the sections on the norm and on angles.
11. Python Software Foundation, *The Python Standard Library*, version 3.13, "fractions". <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. "If denominator is zero, it raises a ZeroDivisionError." Used in: the calculator experiment.
12. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Functions": `zip`, `sum`. <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. `zip` with `strict=True` "raises a ValueError if one iterable is exhausted before the others". Used in: every `dot` function of this lesson.
13. Python Software Foundation, *The Python Tutorial*, version 3.13, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. "most decimal fractions cannot be represented exactly as binary fractions". Used in: the Common mistakes about a cosine above 1 and about testing `== 0`.
14. PyTorch Contributors, *PyTorch documentation* (version 2.15 pages; this repository's laptop environment has torch 2.15.0), `torch.nn.utils.clip_grad_norm_` and `torch.nn.utils.clip_grads_with_norm_`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html> and <https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grads_with_norm_.html>. Accessed 2026-12-08. "Clip the gradient norm of an iterable of parameters"; it returns the "Total norm of the parameter gradients (viewed as a single vector)"; the scaling is `grad = grad * min(max_norm / (total_norm + 1e-6), 1)`. For a nonnegative limit, this formula has a multiplier below one when `total_norm + 1e-6 > max_norm`. At `total_norm=max_norm=1` it gives `1000000/1000001≈0.999999000001` (twelve decimal places), so it can cause a tiny reduction at or just below the limit. The page also says "gradients are only scaled down when the total norm exceeds max_norm"; that sentence omits the safety term's effect at the boundary. Used in: Why a researcher cares in the section on the norm.

15. NumPy Developers, *NumPy v2.5 Manual*, `numpy.std`. <https://numpy.org/doc/2.5/reference/generated/numpy.std.html>. Opened 2026-12-08 for this repair. The parameter description says "By default ddof is zero"; the Notes compute squared deviations, divide by `N - ddof`, and take a square root. Used in: A small investigation and the notebook's standard-deviation calculation.
16. NumPy Developers, *NumPy v2.5 Manual*, `numpy.isnan`. <https://numpy.org/doc/2.5/reference/generated/numpy.isnan.html>. Opened 2026-12-08 for this repair. "Test element-wise for NaN and return result as a boolean array." Used in: the norm section's Common mistake.
17. Python Software Foundation, *The Python Tutorial*, version 3.13, "Errors and Exceptions", section 8.3. <https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions>. Opened 2026-12-08 for this repair. After a matching handler, "execution continues after the try/except block". Used in: the calculator experiment.

**Secondary sources to expand with**

- G. Sanderson (3Blue1Brown), "Dot products and duality", chapter 9 of the Linear Algebra series, 24 August 2016. <https://www.3blue1brown.com/lessons/dot-products>. Accessed 2026-12-08. Animations of the dot product through projection, including that it is negative when the projection points in the opposite direction. For nonzero v, multiply the signed component `u·(v/||v||)` by `||v||`; an unsigned projection length would lose the sign. For `u=(2,4)` and `v=(−1,−2)`, the projection is u, the length product is `√20·√5=10`, but `u·v=−10`. The signed component is `−2√5`, giving `(−2√5)√5=−10`. This is the geometric side of `u·v=||u|| ||v|| cos θ`.
- The Boyd and Vandenberghe book above (primary source 3), chapter 3. It adds applications of norm and distance: nearest neighbours, the root-mean-square value, standard deviation as a norm, and the angle between documents represented as word-count vectors.
- G. Strang, *18.06 Linear Algebra*, MIT OpenCourseWare, Spring 2010. <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>. Accessed 2026-12-08. A full first course with video lectures, problem sets and exams with solutions. Use it for more practice after this course's lesson 027, which extends this lesson's one-direction projection to projection onto a subspace.
- S. Axler, *Linear Algebra Done Right*, fourth edition, open access. <https://linear.axler.net/>. Accessed 2026-12-08. A proof-based text whose listed topics include inner product spaces: the general setting in which the Cauchy–Schwarz and triangle inequalities are proved once for every inner product, not only the dot product.

**Unverified**

- The pronunciation guide "KOH-shee SHVARTS" is my own approximation of the usual English pronunciation; no source was opened for it.
- That a trained model's queries and keys are far from independent random vectors is stated in the investigation as a general expectation; no measurement of a trained model was made in this lesson.

[Previous lesson](021_vectors_and_shapes.md) · [Next lesson](023_matrices_and_linear_maps.md) · [Course map](../../COURSE_MAP.md)
