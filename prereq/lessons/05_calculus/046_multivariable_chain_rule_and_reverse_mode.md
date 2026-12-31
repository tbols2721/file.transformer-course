# 046 The multivariable chain rule and reverse mode

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. This lesson is backpropagation: the chain rule for several variables, then the reverse sweep done by hand on a graph, then the same sweep as a small engine in plain Python. The pace is slow on purpose. Do the tables on paper.

## Prerequisites

Complete lesson 045, the earlier linear algebra and graph lessons, and Python 031–036. You need total derivatives as local linear maps, Jacobian shapes, dot products, directed acyclic graphs, and elementary derivative rules. The neural-network chapters provide an application; this lesson supplies the general chain-rule structure behind their manual equations.

## Learning goals

Prove the multivariable chain rule from local remainders. Distinguish a Jacobian-vector product from the reverse propagation of output sensitivities. Derive gradient accumulation on a shared graph, explain its traversal order and cost, and obtain batched dense-layer derivatives with explicit axes and mean-loss conventions.

## Composing functions composes their local linear maps

Let g:ℝⁿ→ℝᵐ be differentiable at a, and f:ℝᵐ→ℝᵖ differentiable at b=g(a). Write their local models as:

```text
g(a+h) = b + Ah + r(h),       ‖r(h)‖/‖h‖→0
f(b+k) = f(b) + Bk + s(k),    ‖s(k)‖/‖k‖→0.
```

Here A is m-by-n and B is p-by-m. Put k=Ah+r(h). Because r(h) is smaller than first order, `‖k‖≤C‖h‖` for some fixed C near zero. Substituting into the second model gives:

```text
f(g(a+h)) = f(g(a)) + BAh + Br(h) + s(k).
```

The remainder is smaller than ‖h‖. The first part satisfies `‖Br(h)‖≤‖B‖‖r(h)‖`. For k≠0, the second part divided by ‖h‖ is at most `(‖s(k)‖/‖k‖)C`, which tends to zero because k→0. When k=0, set s(0)=0 from the local model and the same conclusion holds without division by zero. Therefore:

```text
J_{f∘g}(a) = J_f(g(a)) J_g(a) = BA.
```

This proves the **multivariable chain rule**. The rightmost matrix acts first on an input perturbation. Shapes provide a first check: a p-by-m map times an m-by-n map gives a p-by-n map. Differentiability, not just isolated coordinate partials, justifies composing these local approximations.

### Step by step: the chain rule as a product of Jacobians

This part takes the section above one idea at a time: what composing two functions means when each has several inputs and outputs, the shape check, the rule on a small example with every number, the proof with each remainder term visible, a three-stage chain with shapes checked at every step, and the two classic mistakes.

#### Idea 1: composition and the shape check

**Say it aloud.** Read `f∘g` as "f after g" or "f composed with g". By meaning: "first apply g, then apply f to the result." Read `b=g(a)` as "b is g at a": the intermediate point. Read `J_{f∘g}(a) = J_f(g(a)) J_g(a)` as "the Jacobian of f after g, at a, equals the Jacobian of f at g of a, times the Jacobian of g at a". By meaning: "the linear map of the whole is the product of the linear maps of the parts, each taken at the point where that part actually works."

How not to say it: do not say "the derivative of f times the derivative of g" and stop. Two things are missing: *where* each derivative is evaluated, and the *order* of the product. Matrix products do not commute (lesson 023).

**How to think about it.**

1. *What kind of objects are these?* `g` takes `n` numbers to `m` numbers. `f` takes `m` numbers to `p` numbers. The composition takes `n` numbers to `p` numbers.
2. *What must match?* The number of outputs of `g` must equal the number of inputs of `f`. Both are `m`.
3. *What are the Jacobian shapes?* Outputs by inputs (lesson 045). `J_g` is `m`-by-`n`. `J_f` is `p`-by-`m`. The composition's Jacobian must be `p`-by-`n`.
4. *Which product has that shape?* `(p×m)(m×n) = p×n`: the inner sizes `m` meet and cancel. So `J_f J_g`, with `J_f` on the left. The other order, `(m×n)(p×m)`, needs `n=p` even to exist, and when it exists it need not equal the correct product. For example, `J_g=I₂` and `J_f=2I₂` give `2I₂` in either order. The chain rule still prescribes `J_f J_g`; equality in a special case does not justify reversing it.
5. *Why is the first function on the right?* A matrix acts on the vector to its right. In `J_f J_g h`, the change `h` meets `J_g` first, as it meets `g` first.
6. *Where is each Jacobian evaluated?* `J_g` at the input `a`. `J_f` at the intermediate point `b=g(a)`, because that is the input `f` receives.
7. *What is the smallest example?* `n=m=p=1`: the single-variable chain rule of lesson 040, `(f∘g)′(a) = f′(g(a))·g′(a)`. A product of two 1-by-1 matrices.

**By hand, every step.** The lesson's example: `g(x,y)=(x+y, xy)` and `f(u,v)=u²+3v`, at `a=(1,2)`.

1. Shapes. `g:ℝ²→ℝ²`, so `J_g` is 2-by-2. `f:ℝ²→ℝ`, so `J_f` is 1-by-2. The composition is `ℝ²→ℝ`, so its Jacobian is 1-by-2. Check: `(1×2)(2×2) = 1×2`.
2. The intermediate point: `b = g(1,2) = (1+2, 1·2) = (3,2)`.
3. `J_g`, entry by entry. Output 1 is `x+y`: partial derivatives `1` and `1`. Output 2 is `xy`: partial derivatives `y` and `x`. So `J_g(x,y) = [[1,1],[y,x]]`.
4. At `a=(1,2)`: `J_g(1,2) = [[1,1],[2,1]]`.
5. `J_f`, entry by entry. The one output is `u²+3v`: partial derivatives `2u` and `3`. So `J_f(u,v) = [2u  3]`.
6. Evaluate `J_f` at the intermediate point `b=(3,2)`, not at `a`: `J_f(3,2) = [6  3]`.
7. Multiply, row times column. First entry: `6·1 + 3·2 = 6+6 = 12`. Second entry: `6·1 + 3·1 = 6+3 = 9`. So `J_f J_g = [12  9]`.

Check by a different route: write the composition as one formula and differentiate it directly.

8. `f(g(x,y)) = (x+y)² + 3xy`. (Substitute `u=x+y`, `v=xy`.)
9. `∂/∂x`: `2(x+y)·1 + 3y`. At `(1,2)`: `2·3+6 = 12`.
10. `∂/∂y`: `2(x+y)·1 + 3x`. At `(1,2)`: `2·3+3 = 9`.

The gradient is `(12,9)`. The check agrees.

Read step 7 once more as a sentence about rates, for the first entry: "x affects the output through two routes. Through `u`: `u` changes at rate 1 per unit of `x`, and the output changes at rate 6 per unit of `u`; contribution `6·1`. Through `v`: `v` changes at rate 2 per unit of `x`, and the output at rate 3 per unit of `v`; contribution `3·2`. The contributions add." A matrix product is this bookkeeping done for every input and output at once: **multiply along a route, add over routes.**

#### Idea 2: the proof, with every remainder term visible

**Say it aloud.** Read `g(a+h) = b + Ah + r(h)` as "g at a plus h equals b, plus A h, plus r of h", and `f(b+k) = f(b) + Bk + s(k)` as "f at b plus k equals f at b, plus B k, plus s of k". `A` and `B` are the two Jacobians; `r` and `s` are the two remainders; `h` is a change of the first input and `k` is a change of the intermediate point.

**How to think about it.** The proof has one idea. A change `h` in the input causes a change `k` in the intermediate point. That `k` is not chosen freely: it is whatever `g` produces, `k = g(a+h)−g(a) = Ah+r(h)`. Feed that `k` to the local model of `f`. The leading term is `B(Ah)`. Everything else must be shown to be smaller than first order in `h`.

**By hand, every step.** First with the example, so each term can be seen.

1. `g(a+h) = g(1+h₁, 2+h₂) = (3+h₁+h₂, (1+h₁)(2+h₂))`.
2. Expand the second output: `(1+h₁)(2+h₂) = 2+h₂+2h₁+h₁h₂`. (Distributive law.)
3. So `g(a+h) = (3,2) + (h₁+h₂, 2h₁+h₂) + (0, h₁h₂)`. The middle vector is `Ah` with `A=[[1,1],[2,1]]`. The last vector is `r(h) = (0, h₁h₂)`.
4. `f(b+k) = f(3+k₁, 2+k₂) = (3+k₁)² + 3(2+k₂) = 9+6k₁+k₁²+6+3k₂`.
5. So `f(b+k) = 15 + (6k₁+3k₂) + k₁²`. Here `f(b)=15`, `Bk = 6k₁+3k₂` with `B=[6 3]`, and `s(k)=k₁²`.
6. Put `k = Ah+r(h) = (h₁+h₂, 2h₁+h₂+h₁h₂)`. Then `f(g(a+h)) = 15 + B(Ah) + B r(h) + s(k)`.
7. `B(Ah) = 6(h₁+h₂) + 3(2h₁+h₂) = 12h₁+9h₂`. This is the row `[12 9]` applied to `h`.
8. `B r(h) = 6·0 + 3·h₁h₂ = 3h₁h₂`.
9. `s(k) = k₁² = (h₁+h₂)²`.
10. So `f(g(a+h)) = 15 + (12h₁+9h₂) + [3h₁h₂ + (h₁+h₂)²]`. The bracket is the remainder of the composition. Every term in it has two factors of `h`, so it is smaller than first order.

Check: expand `(3+h₁+h₂)² + 3(1+h₁)(2+h₂)` directly. `9 + 6(h₁+h₂) + (h₁+h₂)² + 6 + 3h₂ + 6h₁ + 3h₁h₂ = 15 + 12h₁ + 9h₂ + (h₁+h₂)² + 3h₁h₂`. It matches step 10.

Now the general proof, in the same order.

*To show:* `f(g(a+h)) = f(g(a)) + BAh + R(h)` with `‖R(h)‖/‖h‖→0`.

*May assume:* `g` is differentiable at `a` with Jacobian `A`; `f` is differentiable at `b=g(a)` with Jacobian `B`.

11. Define `k = g(a+h) − g(a) = Ah + r(h)`. Then `g(a+h) = b+k`. (Local model of `g`.)
12. `k` is at most a fixed multiple of `h` in length. `‖Ah‖ ≤ ‖A‖_F‖h‖` (lesson 045, Cauchy–Schwarz on each row). For small `h`, `‖r(h)‖ ≤ ‖h‖` (the ratio tends to 0, so it is eventually below 1). So, by the triangle inequality for vectors (`‖u+w‖ ≤ ‖u‖+‖w‖`, lesson 022) applied to `k = Ah + r(h)`, `‖k‖ ≤ ‖Ah‖ + ‖r(h)‖ ≤ ‖A‖_F‖h‖ + ‖h‖ = C‖h‖` with `C=‖A‖_F+1`. In particular `k→0` when `h→0`.
13. Apply the local model of `f` at this `k`: `f(b+k) = f(b) + Bk + s(k)`. (Differentiability of `f` at `b`. This is why `f` must be differentiable at `g(a)`, not at `a`.)
14. Substitute `k`: `f(g(a+h)) = f(b) + BAh + B r(h) + s(k)`. (Linearity of `B`.) So `R(h) = B r(h) + s(k)`.
15. First part: `‖B r(h)‖/‖h‖ ≤ ‖B‖_F·‖r(h)‖/‖h‖ → 0`. (The bound `‖Bx‖ ≤ ‖B‖_F‖x‖` from lesson 045, then the hypothesis on `g`.) The original text writes `‖B‖` with no subscript. It means a matrix norm, a number that bounds how much `B` can stretch a vector: `‖Bx‖ ≤ ‖B‖‖x‖` for every `x`. The Frobenius norm of lesson 045 (square root of the sum of the squared entries) is one such number, and it is the one used here.
16. Second part, when `k≠0`: `‖s(k)‖/‖h‖ = (‖s(k)‖/‖k‖)·(‖k‖/‖h‖) ≤ (‖s(k)‖/‖k‖)·C`. The first factor tends to 0 because `k→0`. (Hypothesis on `f`, and step 12.)
17. Second part, when `k=0`: the local model of `f` at `k=0` reads `f(b)=f(b)+0+s(0)`, so `s(0)=0` and the term vanishes. No division by `‖k‖` is needed. (This case is why the proof does not divide by `k` at the start, which was the trap in the single-variable proof of lesson 040.)
18. Both parts of `R(h)/‖h‖` tend to 0. By the triangle inequality, `‖R(h)‖/‖h‖ ≤ ‖B r(h)‖/‖h‖ + ‖s(k)‖/‖h‖`, and a nonnegative quantity below a sum of two quantities that tend to 0 tends to 0 (squeeze, lesson 038). That is what the original's short sentence "The remainder is smaller than ‖h‖" means: not `‖R(h)‖ < ‖h‖`, but `‖R(h)‖/‖h‖ → 0`, smaller than first order. The uniqueness of the total derivative (lesson 045) then says the Jacobian of the composition is `BA`.

Where each hypothesis was used: differentiability of `g` at `a` in steps 11, 12 and 15; differentiability of `f` at `g(a)` in steps 13 and 16. Existence of partial derivatives alone would not do: steps 13 and 16 need the model of `f` for a `k` that points in whatever direction `g` sends it, not only along axes.

**In Python, line by line.** The snippet computes the two Jacobians at the correct points, multiplies them, checks the product against a finite-difference gradient of the composition, and then measures the composite remainder with exact fractions.

<!-- run:046-01 -->
```python
from fractions import Fraction
import numpy as np

def g(v):
    x, y = v
    return np.array([x + y, x * y])

def f(w):
    u, v = w
    return u * u + 3 * v

def J_g(v):
    x, y = v
    return np.array([[1.0, 1.0], [y, x]])

def J_f(w):
    u, v = w
    return np.array([[2 * u, 3.0]])

a = np.array([1.0, 2.0])
b = g(a)
A = J_g(a)
B = J_f(b)
print("intermediate point b = g(a):", b)
print("A = J_g(a), shape", A.shape)
print(A)
print("B = J_f(b), shape", B.shape, ":", B)
product = B @ A
print("B @ A, shape", product.shape, ":", product)

step = 1e-6
numeric = np.zeros(2)
for j in range(2):
    e = np.zeros(2)
    e[j] = 1.0
    numeric[j] = (f(g(a + step * e)) - f(g(a - step * e))) / (2 * step)
print("finite differences of the composition:", np.round(numeric, 6))

def composite(x, y):
    return (x + y) ** 2 + 3 * x * y

print("scale   remainder       remainder / scale^2")
for k in range(4):
    t = Fraction(1, 10 ** k)
    h1, h2 = t * Fraction(1, 10), t * Fraction(-1, 5)
    actual = composite(1 + h1, 2 + h2) - composite(Fraction(1), Fraction(2))
    remainder = actual - (12 * h1 + 9 * h2)
    print(f"{str(t):7s} {str(remainder):15s} {remainder / t ** 2}")
```
<!-- out:046-01 -->
```text
intermediate point b = g(a): [3. 2.]
A = J_g(a), shape (2, 2)
[[1. 1.]
 [2. 1.]]
B = J_f(b), shape (1, 2) : [[6. 3.]]
B @ A, shape (1, 2) : [[12.  9.]]
finite differences of the composition: [12.  9.]
scale   remainder       remainder / scale^2
1       -1/20           -1/20
1/10    -1/2000         -1/20
1/100   -1/200000       -1/20
1/1000  -1/20000000     -1/20
```

- `g` takes one array of two numbers and returns an array of two numbers. `f` takes an array of two numbers and returns one number.
- `J_g(v)` and `J_f(w)` return the Jacobian formulas evaluated at a point. `J_f` returns a 1-by-2 array (note the double brackets), so shapes can be read off.
- `b = g(a)` is the intermediate point. `A = J_g(a)` and `B = J_f(b)`: each Jacobian is evaluated where its function works. Say: "B is the Jacobian of f at b."
- `product = B @ A` is the matrix product. The printed shapes read "one by two, times two by two, gives one by two".
- The loop is the column-by-column check of lesson 045 applied to the whole composition `f(g(·))`.
- `composite(x, y)` is the composition as one formula, used with exact fractions. The last loop scales a fixed change by `t` and prints the remainder after subtracting the linear part `12h₁+9h₂`.

What to notice: the product is `[[12. 9.]]` and the finite differences agree. In the last table the remainder divided by `t²` is the same number at every scale. So the composite remainder is exactly proportional to the square of the step, as step 10 of the hand derivation predicts: with `h=(1/10,−1/5)`, `3h₁h₂+(h₁+h₂)² = −6/100+1/100 = −1/20`.

#### Idea 3: a chain of three maps, shapes checked at every step

**Say it aloud.** "Two by three, times three by two, gives two by two. One by two, times two by two, gives one by two." Say every product this way before you compute it.

**How to think about it.** A network is a long chain. The chain rule applies link by link: the Jacobian of the whole chain is the product of all the link Jacobians, the last function's Jacobian on the far left, the first function's on the far right. Each is evaluated at the value that reached that link in the forward computation. So a forward pass must come first, to produce those values.

**By hand, every step.** Three maps with different sizes, so that no shape can be confused with another.

- `g(x,y) = (xy, x+y, y²)`, from 2 inputs to 3 outputs.
- `f(u,v,w) = (uv, v+w)`, from 3 inputs to 2 outputs.
- `k(p,q) = p²+q`, from 2 inputs to 1 output.

At the input `a=(1,2)`.

Forward pass: values.

1. `g(1,2) = (1·2, 1+2, 2²) = (2,3,4)`. Call it `b`.
2. `f(2,3,4) = (2·3, 3+4) = (6,7)`. Call it `c`.
3. `k(6,7) = 36+7 = 43`.

Jacobians, each at the value that reached it.

4. `J_g(x,y) = [[y,x],[1,1],[0,2y]]`: rows for the outputs `xy`, `x+y`, `y²`; columns for `x`, `y`. At `(1,2)`: `[[2,1],[1,1],[0,4]]`. Shape 3-by-2.
5. `J_f(u,v,w) = [[v,u,0],[0,1,1]]`: rows for `uv`, `v+w`; columns for `u`, `v`, `w`. At `b=(2,3,4)`: `[[3,2,0],[0,1,1]]`. Shape 2-by-3.
6. `J_k(p,q) = [2p  1]`. At `c=(6,7)`: `[12  1]`. Shape 1-by-2.

Shape check before multiplying: `(1×2)(2×3)(3×2)`. Adjacent inner sizes agree (2 with 2, 3 with 3). The result is 1-by-2: one output, two inputs. Correct for the gradient of a scalar function of `(x,y)`.

Multiply from the right (the order in which a change travels).

7. `J_f J_g`, a `(2×3)(3×2) = 2×2` product. Row 1 of `J_f` is `[3,2,0]`. With column 1 of `J_g`, `(2,1,0)`: `6+2+0 = 8`. With column 2, `(1,1,4)`: `3+2+0 = 5`. Row 2 of `J_f` is `[0,1,1]`. With column 1: `0+1+0 = 1`. With column 2: `0+1+4 = 5`. So `J_f J_g = [[8,5],[1,5]]`.
8. `J_k (J_f J_g)`, a `(1×2)(2×2) = 1×2` product: `[12·8+1·1, 12·5+1·5] = [97, 65]`.

Multiply from the left (the other grouping; matrix multiplication is associative, so the answer must be the same).

9. `J_k J_f`, a `(1×2)(2×3) = 1×3` product: `[12·3+0, 12·2+1, 0+1] = [36, 25, 1]`.
10. `(J_k J_f) J_g`, a `(1×3)(3×2) = 1×2` product: `[36·2+25·1+1·0, 36·1+25·1+1·4] = [97, 65]`.

Both groupings give `[97, 65]`. Notice the sizes of the intermediate results: grouping from the right carried a 2-by-2 matrix; grouping from the left carried a 1-by-3 row. When the final output is one number, the left grouping only ever carries rows. That observation is the seed of reverse mode, two sections below.

Check by a different route: the composition as one formula. `p = (xy)(x+y) = x²y+xy²`, `q = (x+y)+y²`, and the output is `p²+q`. `∂/∂x = 2p(2xy+y²)+1 = 2·6·(4+4)+1 = 97`. `∂/∂y = 2p(x²+2xy)+1+2y = 2·6·(1+4)+1+4 = 65`. The check agrees.

**In Python, line by line.**

<!-- run:046-02 -->
```python
import numpy as np

def g(v):
    x, y = v
    return np.array([x * y, x + y, y * y])

def f(t):
    u, v, w = t
    return np.array([u * v, v + w])

def k(s):
    p, q = s
    return np.array([p * p + q])

a = np.array([1.0, 2.0])
b = g(a)
c = f(b)
out = k(c)
print("forward values: b =", b, " c =", c, " output =", out)

Jg = np.array([[a[1], a[0]], [1.0, 1.0], [0.0, 2 * a[1]]])
Jf = np.array([[b[1], b[0], 0.0], [0.0, 1.0, 1.0]])
Jk = np.array([[2 * c[0], 1.0]])
print("shapes: Jk", Jk.shape, " Jf", Jf.shape, " Jg", Jg.shape)

right_first = Jf @ Jg
print("Jf @ Jg has shape", right_first.shape)
print(right_first)
print("Jk @ (Jf @ Jg) =", Jk @ right_first)

left_first = Jk @ Jf
print("Jk @ Jf has shape", left_first.shape, ":", left_first)
print("(Jk @ Jf) @ Jg =", left_first @ Jg)

step = 1e-6
numeric = np.zeros((1, 2))
for j in range(2):
    e = np.zeros(2)
    e[j] = 1.0
    numeric[:, j] = (k(f(g(a + step * e))) - k(f(g(a - step * e)))) / (2 * step)
print("finite differences, column by column:", np.round(numeric, 5))
```
<!-- out:046-02 -->
```text
forward values: b = [2. 3. 4.]  c = [6. 7.]  output = [43.]
shapes: Jk (1, 2)  Jf (2, 3)  Jg (3, 2)
Jf @ Jg has shape (2, 2)
[[8. 5.]
 [1. 5.]]
Jk @ (Jf @ Jg) = [[97. 65.]]
Jk @ Jf has shape (1, 3) : [[36. 25.  1.]]
(Jk @ Jf) @ Jg = [[97. 65.]]
finite differences, column by column: [[97. 65.]]
```

- The three functions each take one array and return one array, so they can be chained as `k(f(g(a)))`.
- `b = g(a)`, `c = f(b)`, `out = k(c)` is the forward pass; each value is kept in a name because a Jacobian will need it.
- `Jg` uses `a`; `Jf` uses `b`; `Jk` uses `c`. Read each line and say which point it uses.
- `right_first = Jf @ Jg` and `left_first = Jk @ Jf` are the two groupings. Their shapes, `(2, 2)` and `(1, 3)`, are printed.
- The last loop nudges one input at a time through the whole chain and fills one column of the 1-by-2 result.

What to notice: both groupings print `[[97. 65.]]`, and the finite differences agree. The intermediate result is a 2-by-2 matrix in one grouping and a single row of three numbers in the other.

**Picture.** Look at the top row first. Each box is a space of values, labelled with how many numbers it holds: the input (2 numbers), the first intermediate (3), the second intermediate (2), the output (1). Each arrow is one function, labelled with its name. Under each arrow is that function's Jacobian drawn as a grid of cells, with its shape written as outputs by inputs. The bottom row places the three grids side by side in the order of the product, last function on the left, with double-headed arrows marking the inner sizes that must agree. Conclude: the shape rule is a picture of the chain itself, and reading the product from right to left retraces the forward computation.

![Top: four boxes holding 2, 3, 2 and 1 numbers joined by arrows g, f and k, each arrow with a grid for its Jacobian. Bottom: the three grids in product order with matching inner sizes marked](../../figures/046_chain_shapes.png)

**Common mistake.** Two mistakes, both run below. The first is evaluating the outer Jacobian at the input `a` instead of at `g(a)`. The second is multiplying in the wrong order.

<!-- run:046-03 -->
```python
import numpy as np

def J_g(v):
    x, y = v
    return np.array([[1.0, 1.0], [y, x]])

def J_f(w):
    u, v = w
    return np.array([[2 * u, 3.0]])

a = np.array([1.0, 2.0])
b = np.array([a[0] + a[1], a[0] * a[1]])

print("correct, J_f at g(a):   ", J_f(b) @ J_g(a))
print("mistake 1, J_f at a:    ", J_f(a) @ J_g(a))
try:
    print(J_g(a) @ J_f(b))
except ValueError as e:
    print("mistake 2, wrong order:  ValueError:", e)

S = np.array([[2.0, 0.0], [1.0, 3.0]])
T = np.array([[1.0, 4.0], [0.0, 1.0]])
print("two square Jacobians, outer @ inner:")
print(S @ T)
print("the same two in the wrong order (no error):")
print(T @ S)
```
<!-- out:046-03 -->
```text
correct, J_f at g(a):    [[12.  9.]]
mistake 1, J_f at a:     [[8. 5.]]
mistake 2, wrong order:  ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 1 is different from 2)
two square Jacobians, outer @ inner:
[[2. 8.]
 [1. 7.]]
the same two in the wrong order (no error):
[[ 6. 12.]
 [ 1.  3.]]
```

Mistake 1 prints `[[8. 5.]]` where the answer is `[[12. 9.]]`. No error is raised, since the shapes are right; only the numbers are wrong. How to notice it: for every Jacobian, say aloud at which value it is evaluated, and check that the value is the forward value that entered that function. Mistake 2 raises a `ValueError` here, because a 2-by-2 matrix cannot multiply a 1-by-2 matrix from the left. The last two prints show the dangerous case: for these two square Jacobians, the wrong order runs without an error and gives a different matrix. Other pairs can agree in both orders, as the identity-matrix example above shows. The repair is the spoken shape-and-order check: "last function's Jacobian on the left".

**Why a researcher cares.** A Transformer is a composition of dozens of maps, and the gradient of its loss is one long product of Jacobians, each evaluated at a value saved during the forward pass. [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md) sets the plan every module follows: `forward(x)` computes the output and caches whatever the backward pass will need; `backward` uses the cache. That cache is step 13 of the proof made concrete: the outer derivative is taken at the inner function's output. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), `Linear.forward` stores its input with `self.x = x` (line 142) and `Linear.backward` reads it (line 150). [Line by line part 8, section 8.3](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) works the scalar chain rule on a three-node graph, the 1-by-1 case of this section. A stale cache (calling `backward` after a second `forward` on different data) gives a correct-looking gradient for the wrong point; it is mistake 1 above at scale.

## Forward products propagate a chosen input change

Given an input direction v∈ℝⁿ, first compute Av, then B(Av). This is a **Jacobian-vector product**, often abbreviated JVP. It predicts the first-order output response to that one direction. You can propagate it through many component operations without constructing the full product BA or every intermediate Jacobian explicitly.

For `g(x,y)=(x+y,xy)` and `f(u,v)=u²+3v`, at (1,2) the intermediate point is (3,2). The Jacobians are:

```text
J_g = [1 1],       J_f = [6 3].
      [2 1]
```

Their product is [12 9]. Input direction (1,−1) first gives (0,1), then scalar change three. Directly expanding the composition `(x+y)²+3xy` gives the same gradient (12,9). This comparison verifies both coordinate order and the point where each derivative must be evaluated.

### Step by step: pushing one input change forward

This part takes the section above one idea at a time: what a Jacobian-vector product is, how to compute it without building the product matrix, how to carry it through a program one operation at a time, and what it costs to get a full gradient this way.

#### Idea 1: a Jacobian-vector product answers one question

**Say it aloud.** Read `B(Av)` as "B times the result of A times v". By meaning: "send the input change v through the first map's linear model, then send the result through the second." The abbreviation JVP is said "jay vee pee" and stands for Jacobian-vector product: a Jacobian on the left, a vector on the right. The vector `v` is called the **input direction**, the **tangent** or the **seed** of the forward pass.

**How to think about it.**

1. *What kind of object is `v`?* A vector with one component per input: a direction in which to move the input.
2. *What kind of object is the answer?* A vector with one component per output: how fast each output changes when the input moves along `v`. For one output it is the directional derivative of lesson 045.
3. *What question does it answer?* "If I move the input this way, how do the outputs respond?" One direction, all outputs.
4. *What does it not answer?* How the outputs respond to the other input directions. For those, run it again with another `v`.
5. *Why not form `BA` first?* `B(Av)` is two matrix-vector products. `(BA)v` is a matrix-matrix product and then a matrix-vector product. The matrix-matrix product is the expensive part, and the vector `Av` already contains everything needed.

A warning about names before the numbers. The original text uses the letter `v` for two different things: the input direction `v∈ℝⁿ` (here `v=(1,−1)`, a vector of two numbers) and the second intermediate value in `f(u,v)=u²+3v` (here `v=xy`, one number). The picture of this section labels both with `v` as well. Read the role from the context: "direction `v`" or `Av` means the input direction; "`u` and `v`" or "`v=xy`" means the intermediate value. Snippet 046-04 below avoids the clash by calling the intermediate value `w`.

**By hand, every step.** With `A=J_g(1,2)=[[1,1],[2,1]]`, `B=J_f(3,2)=[6 3]` and `v=(1,−1)`.

1. `Av`: row 1 gives `1·1+1·(−1) = 0`; row 2 gives `2·1+1·(−1) = 1`. So `Av = (0,1)`. (Meaning: moving the input along `(1,−1)` leaves `u=x+y` unchanged to first order and raises `v=xy` at rate 1.)
2. `B(Av) = 6·0+3·1 = 3`. (The output rises at rate 3.)

Check by a different route: the product matrix. `BA=[12 9]` and `[12 9]·(1,−1) = 12−9 = 3`. The check agrees. A second check, from the definition: `f(g(1+t,2−t)) = (3)²+3(1+t)(2−t) = 9+3(2+t−t²) = 15+3t−3t²`, whose slope at `t=0` is 3.

To get the full gradient this way, choose `v=e₁=(1,0)` and then `v=e₂=(0,1)`:

3. `A e₁ = (1,2)` (column 1 of `A`). `B(1,2) = 6+6 = 12`.
4. `A e₂ = (1,1)` (column 2 of `A`). `B(1,1) = 6+3 = 9`.

Two passes give the two entries `(12,9)`. **One forward pass per input.**

#### Idea 2: carrying the change through the program, one operation at a time

**Say it aloud.** "Every value carries a second number beside it: its rate of change along the chosen input direction." A common notation writes a dot over the name, `ẋ` ("x dot"), for that second number.

**How to think about it.** You do not need the Jacobians as matrices at all. Each elementary operation has its own small rule for turning the rates of its inputs into the rate of its output. They are the differentiation rules of lesson 040, applied to rates along `v`:

- sum: if `u=x+y` then `u̇=ẋ+ẏ`;
- product: if `v=xy` then `v̇=ẋy+xẏ`;
- square: if `s=u²` then `ṡ=2u·u̇`;
- constant multiple: if `m=3v` then `ṁ=3v̇`.

Start with `ẋ` and `ẏ` equal to the components of the chosen direction, and apply the rules in the order of the computation. This is **forward mode**.

**By hand, every step.** The same example along the direction `(1,−1)`: set `ẋ=1`, `ẏ=−1`, with `x=1`, `y=2`.

| step | operation | value | rate along the direction |
|---|---|---|---|
| 1 | `x` (input) | 1 | `ẋ = 1` |
| 2 | `y` (input) | 2 | `ẏ = −1` |
| 3 | `u = x+y` | 3 | `u̇ = ẋ+ẏ = 1−1 = 0` |
| 4 | `v = xy` | 2 | `v̇ = ẋy+xẏ = 1·2+1·(−1) = 1` |
| 5 | `s = u²` | 9 | `ṡ = 2u·u̇ = 6·0 = 0` |
| 6 | `m = 3v` | 6 | `ṁ = 3v̇ = 3` |
| 7 | `out = s+m` | 15 | `ȯut = ṡ+ṁ = 0+3 = 3` |

The last rate, 3, is the Jacobian-vector product found before. Rows 3 and 4 hold `Av=(0,1)`.

**In Python, line by line.** The snippet first computes `B @ (A @ v)` with NumPy. Then it carries (value, rate) pairs through the program with plain Python functions, one per operation, and runs one pass per input to assemble the gradient.

<!-- run:046-04 -->
```python
import numpy as np

A = np.array([[1.0, 1.0], [2.0, 1.0]])
B = np.array([[6.0, 3.0]])
v = np.array([1.0, -1.0])
Av = A @ v
print("A @ v =", Av)
print("B @ (A @ v) =", B @ Av)
print("(B @ A) @ v =", (B @ A) @ v)

def add(p, q):
    return (p[0] + q[0], p[1] + q[1])

def mul(p, q):
    return (p[0] * q[0], p[1] * q[0] + p[0] * q[1])

def scale(c, p):
    return (c * p[0], c * p[1])

def program(x, y):
    u = add(x, y)
    w = mul(x, y)
    s = mul(u, u)
    m = scale(3.0, w)
    return add(s, m)

print("along (1, -1): (value, rate) =", program((1.0, 1.0), (2.0, -1.0)))
gradient = []
for seed in [(1.0, 0.0), (0.0, 1.0)]:
    value, rate = program((1.0, seed[0]), (2.0, seed[1]))
    print("seed", seed, "-> value", value, "rate", rate)
    gradient.append(rate)
print("gradient from", len(gradient), "forward passes:", gradient)
```
<!-- out:046-04 -->
```text
A @ v = [0. 1.]
B @ (A @ v) = [3.]
(B @ A) @ v = [3.]
along (1, -1): (value, rate) = (15.0, 3.0)
seed (1.0, 0.0) -> value 15.0 rate 12.0
seed (0.0, 1.0) -> value 15.0 rate 9.0
gradient from 2 forward passes: [12.0, 9.0]
```

- The first block is the matrix version: `A @ v`, then `B @` the result. `(B @ A) @ v` forms the product matrix first; it prints the same number.
- From `def add` on, a quantity is a pair `(value, rate)`. `p[0]` is the value and `p[1]` is the rate.
- `add(p, q)` adds values and adds rates: the sum rule.
- `mul(p, q)` multiplies values, and for the rate computes `p[1] * q[0] + p[0] * q[1]`: "rate of p times value of q, plus value of p times rate of q". That is the product rule.
- `scale(c, p)` multiplies both by a constant.
- `program(x, y)` is the composition `(x+y)²+3xy` written with those functions. `mul(u, u)` computes the square; the product rule gives `u̇u+uu̇ = 2uu̇`.
- `program((1.0, 1.0), (2.0, -1.0))` passes `x` with value 1 and rate 1, and `y` with value 2 and rate −1: the direction `(1,−1)`.
- The loop runs the program twice, once with the seed `(1,0)` and once with `(0,1)`.

What to notice: one pass returns the value 15 and one rate. Two passes were needed for the two gradient entries 12 and 9. A function with a million inputs would need a million passes to get its gradient this way.

**Common mistake.** Believing that one forward pass yields the gradient. One pass yields the derivative along one direction: a single number for a scalar output. To notice the mistake, ask "how many numbers did the pass return, and how many inputs are there?" If the output of the pass is one rate and there are `n` inputs, `n−1` numbers are still missing.

**Why a researcher cares.** Forward mode is the right tool when there are few inputs and many outputs, or when a single directional derivative is wanted (a "how does the loss change along this update direction" question, or a Hessian-vector product in lesson 047). It needs no stored history: each operation's rate is computed and can be discarded as soon as its consumers are done. For training, where one loss depends on millions of parameters, it is the wrong tool, as the cost section of this lesson counts.

## Reverse products propagate a chosen output sensitivity

Suppose a scalar loss depends on an intermediate vector z=F(x). Let `bar_z` denote its gradient with respect to z; the bar here is a name for a sensitivity, not an average or complex conjugate. A small change h in x produces first-order loss change:

```text
bar_zᵀ (J_F h) = (J_Fᵀ bar_z)ᵀ h.
```

Thus the input gradient is `bar_x=J_Fᵀ bar_z`. It travels opposite the forward computation. Many interfaces call this a **vector-Jacobian product**, VJP, writing the equivalent row expression `bar_zᵀ J_F`; with our column-gradient convention it is the transpose of that row result. State the convention when comparing formulas with an API.

For the composition above, start with output loss seed one. At the intermediate point the sensitivity is (6,3). Multiply by `J_gᵀ` to get (12,9) at the input. Forward mode started with an input direction; reverse mode starts with an output sensitivity. They apply the same chain rule in different orders suited to different questions.

### Step by step: pulling one output sensitivity backward

This part takes the section above one idea at a time: what a sensitivity is, the identity that turns "Jacobian acting on a change" into "transposed Jacobian acting on a sensitivity", the example by hand, the row and column conventions, and the mistake of forgetting the transpose.

#### Idea 1: a sensitivity, and the bar notation

**Say it aloud.** Read `bar_z` as "z bar" or "the adjoint of z". By meaning: "the gradient of the final scalar loss with respect to z: how much the loss changes per unit change in each component of z." The word **adjoint** is the standard name in automatic differentiation; **sensitivity** and **upstream gradient** mean the same thing. In code it is usually written `dz` or `z.grad`.

How not to say it: `bar_z` is not "the derivative of z". It is the derivative of the *loss* with respect to `z`. The loss is always the thing being differentiated; the bar names what it is differentiated with respect to.

**How to think about it.**

1. *What kind of object is `bar_z`?* A vector with the same shape as `z`. One number per component of `z`.
2. *What question does it answer?* "If this intermediate value were nudged, how would the final loss respond?"
3. *Where does it start?* At the loss itself: `bar_L = ∂L/∂L = 1`. This starting value is called the **seed** of the reverse pass.
4. *Which way does it travel?* From the output toward the inputs: knowing `bar_z` for a later value, find `bar_x` for an earlier value.

#### Idea 2: the identity `bar_zᵀ(J h) = (Jᵀ bar_z)ᵀ h`

**Say it aloud.** Read `bar_zᵀ (J_F h) = (J_Fᵀ bar_z)ᵀ h` as "z bar transpose, times J h, equals J transpose z bar, all transposed, times h". By meaning: "the loss change caused by an input change `h` can be computed in two ways: push `h` forward through `J` and then weigh the result by the sensitivities of `z`; or first pull the sensitivities back through `Jᵀ` and then weigh `h` by them." Read `bar_x = J_Fᵀ bar_z` as "x bar equals J transpose times z bar".

**How to think about it.**

1. *What is being claimed?* If `z=F(x)` and the loss depends on `x` only through `z`, then the gradient with respect to `x` is the transposed Jacobian applied to the gradient with respect to `z`.
2. *Why a transpose?* `J` has shape (size of `z`) by (size of `x`). It takes an `x`-sized change to a `z`-sized change. A sensitivity travels the other way: from a `z`-sized vector to an `x`-sized vector. The matrix with the right shape for that is `Jᵀ`, with shape (size of `x`) by (size of `z`).
3. *What rule of matrices makes it true?* The transpose of a product reverses the order: `(PQ)ᵀ = QᵀPᵀ` (lesson 023). And a dot product can be written `u·w = uᵀw`.

**By hand, every step.** First the general derivation, then numbers.

1. A small change `h` in `x` changes `z` by `J h`, to first order. (Total derivative of `F`, lesson 045.)
2. A small change `Δz` in `z` changes the loss by `bar_z·Δz = bar_zᵀΔz`, to first order. (Definition of `bar_z` as the gradient of the loss with respect to `z`.)
3. Combine: the loss changes by `bar_zᵀ(J h)`. (Chain rule: substitute step 1 into step 2.)
4. Regroup the product: `bar_zᵀ(J h) = (bar_zᵀJ) h`. (Matrix multiplication is associative.)
5. `bar_zᵀJ = (Jᵀbar_z)ᵀ`. (Transpose of a product, with `(bar_zᵀ)ᵀ=bar_z`.)
6. So the loss changes by `(Jᵀbar_z)ᵀh = (Jᵀbar_z)·h`. This holds for every small `h`.
7. The gradient of the loss with respect to `x` is, by definition, the vector `bar_x` with "loss change `= bar_x·h`" for every small `h`. Comparing with step 6: `bar_x = Jᵀbar_z`. (Uniqueness of the gradient, lesson 045.)

Numbers, with the lesson's example. Here `z=(u,v)=g(x,y)`, `J=J_g(1,2)=[[1,1],[2,1]]`, and the loss is `f(u,v)=u²+3v`, so `bar_z = (∂f/∂u, ∂f/∂v) = (2u, 3) = (6,3)` at `(u,v)=(3,2)`.

8. Left side for a general `h=(h₁,h₂)`: `J h = (h₁+h₂, 2h₁+h₂)`. Then `bar_z·(J h) = 6(h₁+h₂)+3(2h₁+h₂) = 6h₁+6h₂+6h₁+3h₂ = 12h₁+9h₂`.
9. Right side: `Jᵀ = [[1,2],[1,1]]` (rows and columns swapped). `Jᵀbar_z`: row 1 gives `1·6+2·3 = 12`; row 2 gives `1·6+1·3 = 9`. So `Jᵀbar_z = (12,9)` and `(Jᵀbar_z)·h = 12h₁+9h₂`.
10. Both sides agree for every `h`. And `bar_x = (12,9)`, the gradient found twice already.

Read step 9 as a sentence about routes, for the first entry: "x reaches the loss through `u` and through `v`. The sensitivity of `u` is 6, and `u` responds to `x` at rate 1: contribution `6·1`. The sensitivity of `v` is 3, and `v` responds to `x` at rate 2: contribution `3·2`. Add: 12." The transpose is what makes row 1 of the product collect "everything that `x` feeds".

**In Python, line by line.**

<!-- run:046-05 -->
```python
import numpy as np

J = np.array([[1.0, 1.0], [2.0, 1.0]])
z_bar = np.array([6.0, 3.0])
print("x_bar = J.T @ z_bar =", J.T @ z_bar)
print("row form z_bar @ J =", z_bar @ J)

rng = np.random.default_rng(0)
for trial in range(3):
    h = rng.normal(size=2)
    left = z_bar @ (J @ h)
    right = (J.T @ z_bar) @ h
    print(f"h = {np.round(h, 3)}  z_bar.(J h) = {left:.6f}  (J^T z_bar).h = {right:.6f}")

print("mistake, no transpose: J @ z_bar =", J @ z_bar)

J_wide = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]])
w_bar = np.array([1.0, -1.0])
print("a 2-by-3 Jacobian pulls a 2-vector back to a 3-vector:", J_wide.T @ w_bar)
try:
    print(J_wide @ w_bar)
except ValueError as e:
    print("without the transpose: ValueError:", e)
```
<!-- out:046-05 -->
```text
x_bar = J.T @ z_bar = [12.  9.]
row form z_bar @ J = [12.  9.]
h = [ 0.126 -0.132]  z_bar.(J h) = 0.319819  (J^T z_bar).h = 0.319819
h = [0.64  0.105]  z_bar.(J h) = 8.629173  (J^T z_bar).h = 8.629173
h = [-0.536  0.362]  z_bar.(J h) = -3.173677  (J^T z_bar).h = -3.173677
mistake, no transpose: J @ z_bar = [ 9. 15.]
a 2-by-3 Jacobian pulls a 2-vector back to a 3-vector: [ 1. -3.  1.]
without the transpose: ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

- `J.T` is the transpose of `J`. `J.T @ z_bar` is the column form of the reverse product. Say: "J transpose times z bar."
- `z_bar @ J` puts the vector on the left. NumPy treats a 1-D array on the left as a row, so this is the row form `bar_zᵀJ`, and it prints the same two numbers. This is the "vector-Jacobian product", VJP ("vee jay pee"): vector on the left, Jacobian on the right.
- The loop draws three random changes `h` with a fixed seed and prints both sides of the identity.
- `J @ z_bar` is the mistake: the Jacobian without the transpose applied to a sensitivity.
- `J_wide` is 2-by-3: three inputs, two outputs. `J_wide.T @ w_bar` returns three numbers, one per input.

What to notice: both forms give `[12. 9.]`. The identity holds for each random `h` to all printed digits. The mistaken product prints `[ 9. 15.]`: for a square Jacobian no error is raised and the numbers are wrong. For the non-square Jacobian the same mistake raises a `ValueError`. Square layers hide this bug; non-square tests reveal it.

**Picture.** Look at the top lane first. Three boxes stand for the input, the intermediate value and the scalar output, joined left to right by the functions `g` and `f`. In the top lane a change travels with the computation: `v`, then `Av`, then `B(Av)`, each obtained by multiplying by a Jacobian. Now the bottom lane, read from right to left: the seed 1 at the output, then `bar_z = Bᵀ·1`, then `bar_x = Aᵀbar_z`, each obtained by multiplying by a *transposed* Jacobian. The numbers of the lesson's example are written in each lane. Conclude: forward mode starts from one input direction and ends with numbers at the output; reverse mode starts from one output and ends with one number for every input.

![Two lanes over the same chain of three boxes. Top lane, left to right: an input change (1, −1), then (0, 1), then 3. Bottom lane, right to left: the seed 1, then the sensitivity (6, 3), then the gradient (12, 9)](../../figures/046_push_forward_pull_back.png)

**Common mistake.** Comparing a formula from a paper with a library's result without checking the convention. This course writes gradients as columns and the reverse product as `Jᵀbar_z`. Many libraries describe the same operation as a row vector times the Jacobian, `bar_zᵀJ`. The numbers are the same; the written formula looks different, and a derivation that mixes the two conventions gains or loses a transpose. The PyTorch documentation, for example, describes its automatic differentiation engine as "an engine for computing vector-Jacobian product". The repair: before comparing, write down the shapes of the vector and the Jacobian in both sources, and state which side the vector is on.

**Why a researcher cares.** Every `backward` method in the main tutorial is one transposed-Jacobian product, written without ever forming the Jacobian. [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 155: `return dy @ self.params["W"].T`. The layer computed `y = x @ W`, and the sensitivity of `x` is the sensitivity of `y` times `Wᵀ`. Line 217 computes the softmax reverse product as `p * (dp - (dp * p).sum(axis=-1, keepdims=True))`: multiply `dp` by `p` elementwise, sum each row, subtract that row sum from every entry of `dp`, then multiply elementwise by `p` again. That is two elementwise multiplications, one row sum and one broadcast subtraction; [Chapter 15, section 15.6](../../../tutorial/15_backprop_by_hand.md) is titled "Softmax: the row-wise vector–Jacobian product". [Section 15.1](../../../tutorial/15_backprop_by_hand.md) states this section in one line: `backward(dout)` receives `∂L/∂out` and returns `∂L/∂x`, the sensitivity of the module's output in and the sensitivity of its input out. A researcher who cannot say which of JVP and VJP a given line computes cannot debug it.

## A graph stores local operations and shared dependencies

A **computational graph** is a directed acyclic graph whose nodes store values and whose edges identify which earlier values an operation used. Assume every primitive operation is differentiable at its stored forward inputs, so the chain rule applies. If z=uv, the local derivatives are ∂z/∂u=v and ∂z/∂v=u, evaluated at those values. For z=u+v they are both one; for z=tanh(u) the derivative is `1−tanh(u)²`.

The gradient with respect to a value accumulates contributions from every downstream use. If node i is a parent of several operation inputs, then:

```text
bar_i = Σ_over_uses [bar_child × local derivative for that use].
```

The sum is over dependency occurrences, not merely distinct parent labels. In z=x×x, x appears in two argument positions. Those contributions add to x+x=2x. Replacing the dependency list by a set or overwriting the accumulated gradient can lose one path even though the forward value remains correct.

Consider q=x², r=3q, s=q+x, and L=r+s. At x=2, the values are q=4,r=12,s=6,L=18. Starting with bar_L=1 gives bar_r=1 and bar_s=1. The shared q receives three from r and one from s, so bar_q=4. The x node receives one directly from s and two contributions of `bar_q×x=8` through q. Therefore bar_x=17, agreeing with the direct derivative of `4x²+x`.

### Step by step: reverse mode by hand on a graph with a shared value

This part is the centre of the lesson. It takes the section above one idea at a time: what a computational graph is, the local derivative on each edge, the forward table, the adjoint table filled one node at a time, the same answer as a sum over paths, and the two bugs that lose a path. Copy the tables onto paper and fill them yourself before reading each filled row.

#### Idea 1: the computational graph and its local derivatives

**Say it aloud.** "A computational graph has a node for every value and an edge from each value to every operation that uses it." Read `∂z/∂u=v` for `z=uv` as "the local derivative of z with respect to u is v": the rate at which this one operation's output changes per unit of this one input, with the operation's other input held fixed. "Local" means: about one operation only, not about the whole computation.

**How to think about it.**

1. *What kind of object is the graph?* A directed acyclic graph (lesson 020): nodes joined by arrows, with no way to follow arrows round in a circle. Here an arrow `u→z` means "the value `u` was used to compute `z`".
2. *What does each node hold?* After the forward pass, a number: its value. After the reverse pass, a second number: its adjoint (the derivative of the final output with respect to it).
3. *What does each edge hold?* A local derivative: a number computed from forward values.
4. *What is a parent, and what is a child?* If `z` was computed from `u`, then `u` is a **parent** of `z` and `z` is a **child** of `u`. Values flow from parents to children. Adjoints will flow from children to parents.
5. *What is new compared with a chain?* A value can be used more than once. Then it has several children, or the same child through several argument positions. Each use is a separate edge.
6. *What is it not?* The graph is not the formula. It is the record of one evaluation at one input. The local derivatives are numbers valid at that input.

The three local-derivative rules used in this lesson, each from lesson 040 or 041:

- `z=u+v`: `∂z/∂u=1`, `∂z/∂v=1`. (Derivative of a sum; the other term is a constant.)
- `z=uv`: `∂z/∂u=v`, `∂z/∂v=u`. (The other factor is a constant multiplier.) Special case `z=u·u`: two edges from `u`, each with local derivative `u`.
- `z=tanh(u)`: `∂z/∂u=1−tanh(u)²=1−z²`.

The third rule deserves its steps. `tanh(u) = (eᵘ−e⁻ᵘ)/(eᵘ+e⁻ᵘ)` ("tanch u", the hyperbolic tangent). Write `N=eᵘ−e⁻ᵘ` and `D=eᵘ+e⁻ᵘ`. Then `N′=eᵘ+e⁻ᵘ=D` and `D′=eᵘ−e⁻ᵘ=N` (derivative of `eᵘ` is `eᵘ`; of `e⁻ᵘ` is `−e⁻ᵘ`, lesson 041). The quotient rule (lesson 040) gives `(N′D−ND′)/D² = (D²−N²)/D² = 1−(N/D)² = 1−tanh(u)²`. At `u=0`: `tanh(0)=0` and the local derivative is 1.

#### Idea 2: the forward table

The lesson's graph: `q=x²`, `r=3q`, `s=q+x`, `L=r+s`, at `x=2`. Write `q=x·x` to make both uses of `x` visible.

**By hand, every step.** Number the nodes in the order they are computed, and record for each one its operation, its parents, its value and the local derivative on each incoming edge.

| node | name | operation | parents | value | local derivatives (one per incoming edge) |
|---|---|---|---|---|---|
| 0 | `x` | input | none | 2 | none |
| 1 | `q` | `x·x` | `x`, `x` | `2·2 = 4` | `∂q/∂x` (first position) `= x = 2`; `∂q/∂x` (second position) `= x = 2` |
| 2 | `r` | `3·q` | `q` | `3·4 = 12` | `∂r/∂q = 3` |
| 3 | `s` | `q+x` | `q`, `x` | `4+2 = 6` | `∂s/∂q = 1`; `∂s/∂x = 1` |
| 4 | `L` | `r+s` | `r`, `s` | `12+6 = 18` | `∂L/∂r = 1`; `∂L/∂s = 1` |

Count the edges: 2 into `q`, 1 into `r`, 2 into `s`, 2 into `L`. Seven edges. Two values are shared: `q` is used by `r` and by `s`; `x` is used twice by `q` and once by `s`.

Check the forward value by a different route: `L = 3x²+x²+x = 4x²+x`, and `4·4+2 = 18`.

#### Idea 3: the adjoint table, filled one node at a time

**Say it aloud.** Read `bar_i = Σ_over_uses [bar_child × local derivative for that use]` as "the adjoint of node i equals the sum, over every use of node i, of the adjoint of the child times the local derivative of that use". By meaning: "a value's effect on the output is the total of its effects through each place it was used."

**How to think about it.**

1. *What is the goal?* `bar_x = dL/dx`. Along the way every node gets its adjoint.
2. *Where to start?* At the output: `bar_L=1`, because `L` changes by exactly one unit per unit of itself.
3. *In what order?* Backward through the node numbers: 4, 3, 2, 1, 0. When a node's turn comes, each of its children has already had its turn, so every contribution to the node has arrived. (The next section proves this.)
4. *What is done at each turn?* The node **sends**: for each incoming edge, it adds `its own adjoint × the edge's local derivative` to the parent at the other end. A node never computes its own adjoint; it receives it from its children.
5. *What is the one rule that must not be broken?* Contributions **add**. A parent with several uses receives several contributions.

**By hand, every step.** Start with every adjoint at 0 and set the seed `bar_L=1`. Each row below is one turn. The last five columns show the table after that turn; a changed entry shows its arithmetic.

| turn | node visited | it sends | `bar_x` | `bar_q` | `bar_r` | `bar_s` | `bar_L` |
|---|---|---|---|---|---|---|---|
| start | (seed) | | 0 | 0 | 0 | 0 | 1 |
| 1 | `L=r+s`, adjoint 1 | to `r`: `1·1=1`; to `s`: `1·1=1` | 0 | 0 | `0+1=1` | `0+1=1` | 1 |
| 2 | `s=q+x`, adjoint 1 | to `q`: `1·1=1`; to `x`: `1·1=1` | `0+1=1` | `0+1=1` | 1 | 1 | 1 |
| 3 | `r=3q`, adjoint 1 | to `q`: `1·3=3` | 1 | `1+3=4` | 1 | 1 | 1 |
| 4 | `q=x·x`, adjoint 4 | to `x` (first position): `4·2=8`; to `x` (second position): `4·2=8` | `1+8+8=17` | 4 | 1 | 1 | 1 |
| 5 | `x`, adjoint 17 | nothing (no parents) | 17 | 4 | 1 | 1 | 1 |

Read the turns as sentences.

1. Turn 1. `L=r+s`. A unit change in `r` changes `L` by one unit, and likewise for `s`. So `bar_r=1` and `bar_s=1`.
2. Turn 2. `s=q+x` has adjoint 1. It tells `q`: "through me, you move the output at rate `1·1`." It tells `x` the same. Both `bar_q` and `bar_x` are now 1, and both are still **incomplete**: `q` has another child (`r`) that has not yet had its turn, and `x` has another child (`q`).
3. Turn 3. `r=3q` has adjoint 1. It tells `q`: "through me, you move the output at rate `1·3`." Now `bar_q=1+3=4`. Both children of `q` have reported, so `bar_q` is complete.
4. Turn 4. `q=x·x` has adjoint 4. It has two incoming edges from `x`, each with local derivative 2. Each sends `4·2=8`. Now `bar_x=1+8+8=17`.
5. Turn 5. `x` is an input. Nothing to send. The answer is `bar_x=17`.

Check by a different route: `L=4x²+x`, so `dL/dx=8x+1=17` at `x=2`. The check agrees. Check the intermediate adjoints too: `L=3q+q+x=4q+x` as a function of `q` and `x` held separately, so `∂L/∂q=4`. It matches `bar_q`.

Notice what the table did at turn 4. The value `bar_q=4` already contained both routes from `q` to `L`. Multiplying it once by the local derivative handled both routes together. That reuse is the efficiency of reverse mode: **work shared by several paths is done once.**

#### Idea 4: the same answer as a sum over paths

**Say it aloud.** "The derivative of the output with respect to a node is the sum, over every path from the node to the output, of the product of the local derivatives along the path."

**How to think about it.** This is the route reading of a Jacobian product from the first section, on a graph: multiply along a path, add over paths. It is a statement of what the reverse sweep computes. It is not how to compute it: the number of paths can grow very fast, and the sweep never lists them.

**By hand, every step.** List every path from `x` to `L`. An edge is named by its two ends; the two edges from `x` into `q` are different edges.

| path | edges, with local derivatives | product |
|---|---|---|
| 1 | `x→q` (first position, 2), `q→r` (3), `r→L` (1) | `2·3·1 = 6` |
| 2 | `x→q` (second position, 2), `q→r` (3), `r→L` (1) | `2·3·1 = 6` |
| 3 | `x→q` (first position, 2), `q→s` (1), `s→L` (1) | `2·1·1 = 2` |
| 4 | `x→q` (second position, 2), `q→s` (1), `s→L` (1) | `2·1·1 = 2` |
| 5 | `x→s` (1), `s→L` (1) | `1·1 = 1` |

Sum: `6+6+2+2+1 = 17`. The same answer. Five paths, seven edges. The sweep did seven multiply-and-add steps, one per edge; the path list needed 5 products of up to three factors each. On this small graph the difference is small. "A small investigation" near the end of this lesson builds a graph with 40 edges and more than a million paths.

**In Python, line by line.** The snippet is the original block of the next section with a trace added, so that each turn of the table is printed. The original block appears below, in the original text, unchanged.

<!-- run:046-06 -->
```python
names = ["x", "q", "r", "s", "L"]
values = [2, 4, 12, 6, 18]
parents = [(), ((0, 2), (0, 2)), ((1, 3),), ((1, 1), (0, 1)), ((2, 1), (3, 1))]

adjoints = [0] * len(values)
adjoints[-1] = 1
print("start:", dict(zip(names, adjoints)))
for child in range(len(values) - 1, -1, -1):
    for parent, local_derivative in parents[child]:
        contribution = adjoints[child] * local_derivative
        adjoints[parent] += contribution
        print(f"  {names[child]} (adjoint {adjoints[child]}) sends {adjoints[child]} * {local_derivative} = "
              f"{contribution} to {names[parent]}; now {names[parent]} bar = {adjoints[parent]}")
    print(f"after visiting {names[child]}:", dict(zip(names, adjoints)))

def L_of(x):
    return 4 * x * x + x

step = 1e-6
print("finite difference:", round((L_of(2 + step) - L_of(2 - step)) / (2 * step), 6))
```
<!-- out:046-06 -->
```text
start: {'x': 0, 'q': 0, 'r': 0, 's': 0, 'L': 1}
  L (adjoint 1) sends 1 * 1 = 1 to r; now r bar = 1
  L (adjoint 1) sends 1 * 1 = 1 to s; now s bar = 1
after visiting L: {'x': 0, 'q': 0, 'r': 1, 's': 1, 'L': 1}
  s (adjoint 1) sends 1 * 1 = 1 to q; now q bar = 1
  s (adjoint 1) sends 1 * 1 = 1 to x; now x bar = 1
after visiting s: {'x': 1, 'q': 1, 'r': 1, 's': 1, 'L': 1}
  r (adjoint 1) sends 1 * 3 = 3 to q; now q bar = 4
after visiting r: {'x': 1, 'q': 4, 'r': 1, 's': 1, 'L': 1}
  q (adjoint 4) sends 4 * 2 = 8 to x; now x bar = 9
  q (adjoint 4) sends 4 * 2 = 8 to x; now x bar = 17
after visiting q: {'x': 17, 'q': 4, 'r': 1, 's': 1, 'L': 1}
after visiting x: {'x': 17, 'q': 4, 'r': 1, 's': 1, 'L': 1}
finite difference: 17.0
```

- `names`, `values` and `parents` are three lists indexed by node number. `values` is the forward table's value column.
- `parents[child]` is a tuple of pairs `(parent index, local derivative)`: one pair per incoming edge. `parents[1]` is `((0, 2), (0, 2))`: node 1 (`q`) has two edges from node 0 (`x`), each with local derivative 2. A tuple, unlike a set, keeps repeated entries.
- `adjoints = [0] * len(values)` makes a list of five zeros. `adjoints[-1] = 1` sets the last entry, the seed at `L`.
- `for child in range(len(values) - 1, -1, -1):` counts down: 4, 3, 2, 1, 0. Say: "for child from the last index down to zero."
- `for parent, local_derivative in parents[child]:` unpacks each pair.
- `adjoints[parent] += contribution` adds into the existing entry. Say: "the parent's adjoint, plus-equals the contribution."
- The last three lines check the answer against a central difference of `4x²+x`.

What to notice: the printed lines are the turns of the hand table, in the same order, ending with `x bar = 17`. The line for `q` appears twice: one contribution of 8 per argument position.

**Picture.** Look at the left panel first. It is the graph, drawn with inputs at the left and the output at the right. Each node shows its name and its forward value. Each arrow shows its local derivative in a small box. Find the two arrows from `x` to `q` (drawn as two curved arrows) and the two arrows leaving `q`. The right panel is the same graph after the reverse sweep: each node shows its adjoint, and next to each node (below it, or above it for `q`) is the sum that produced it. The dashed arrows point backward, from child to parent, to show the direction in which adjoints flow. Conclude: forward values move left to right along the arrows; adjoints move right to left along the same arrows, each multiplied by the arrow's number, and they add where arrows meet at a parent.

![Left: a graph with nodes x=2, q=4, r=12, s=6, L=18 and a local derivative on each of seven arrows. Right: the same graph with adjoints 17, 4, 1, 1, 1 and the sums that produce them, arrows reversed and dashed](../../figures/046_graph_values_and_adjoints.png)

**Moving picture.** [Reverse mode: every use sends a contribution](../../viz/pages/046_reverse_mode_graph.html) At x = 2, watch q = 4, r = 12, s = 6 and L = 18 appear in the forward pass. Then follow each backward contribution until bar_q = 4 and bar_x = 17. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an input slider, a progress slider and a switch that drops a repeated edge to expose the bug, 2 questions to answer before you look, and a Python program that prints the same numbers. Fill the forward table and add the two contributions of 8 to the direct contribution of 1 by hand first.

**Picture.** This second picture shows the five paths. Each small panel repeats the graph in grey and draws one path from `x` to `L` with thick arrows; the panel's title is the product of the local derivatives along that path. The products are 6, 6, 2, 2 and 1. Look at which panels share thick arrows near `L`: paths 1 and 2 share `q→r→L`, and paths 3 and 4 share `q→s→L`. Conclude: the paths overlap heavily, and the reverse sweep computes each shared stretch once (that is `bar_q`), where a path-by-path sum would recompute it for every path.

![Five small copies of the graph, each with one path from x to L drawn thick, titled with the products 6, 6, 2, 2 and 1, and the total 17](../../figures/046_five_paths.png)

**Common mistake.** Two bugs lose a path while the forward value stays correct. Both are run below. In the first, `+=` is replaced by `=`. In the second, the parent list of `q` is stored as a set, which keeps one copy of the repeated edge.

<!-- run:046-07 -->
```python
values = [2, 4, 12, 6, 18]
parents = [(), ((0, 2), (0, 2)), ((1, 3),), ((1, 1), (0, 1)), ((2, 1), (3, 1))]

def reverse(parent_lists, overwrite=False):
    adjoints = [0] * len(values)
    adjoints[-1] = 1
    for child in range(len(values) - 1, -1, -1):
        for parent, local_derivative in parent_lists[child]:
            if overwrite:
                adjoints[parent] = adjoints[child] * local_derivative
            else:
                adjoints[parent] += adjoints[child] * local_derivative
    return adjoints

print("correct:               ", reverse(parents))
print("bug 1, '=' not '+=':   ", reverse(parents, overwrite=True))
as_sets = [set(edges) for edges in parents]
print("parents of q as a set: ", as_sets[1])
print("bug 2, parents as sets:", reverse(as_sets))
print("forward value in all three cases:", values[-1])
```
<!-- out:046-07 -->
```text
correct:                [17, 4, 1, 1, 1]
bug 1, '=' not '+=':    [6, 3, 1, 1, 1]
parents of q as a set:  {(0, 2)}
bug 2, parents as sets: [9, 4, 1, 1, 1]
forward value in all three cases: 18
```

The correct sweep gives `bar_x=17`. With `=`, each new contribution replaces the previous one: `bar_q` ends as 3 (the contribution from `r` overwrote the one from `s`), and `bar_x` ends as 6 instead of 17. With sets, the two equal pairs `(0, 2)` collapse into one, one of the two edges from `x` to `q` is lost, and `bar_x` is 9. In both cases the program runs without any error and the forward value is still 18. How to notice: a finite-difference check (it gives 17), and the spoken rule "every use is an edge; contributions add". The original text makes the same point: replacing `+=` by `=` "is a mathematical change, not a harmless syntax preference".

**Why a researcher cares.** Shared values are everywhere in a Transformer. A residual connection `y = x + f(x)` uses `x` twice; [Chapter 15, section 15.8, part (i)](../../../tutorial/15_backprop_by_hand.md) states the consequence, "the gradient sums over both branches", and [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) implements it at lines 342 and 344 with `dh = dy + ...` and `return dh + ...`: one contribution from the direct route and one through the sub-layer. A weight matrix applied at every token position is one value with many uses, so the same file accumulates with `self.grads["W"] += X.T @ dY` (line 152). An embedding row looked up several times in a batch receives several contributions; the bug table in [section 15.10](../../../tutorial/15_backprop_by_hand.md) lists "a repeated-index bug (`+=` instead of `np.add.at`)" as the cause of an error "only in some rows/entries". Each is turn 4 of the hand table. These bugs can survive a forward-value check: snippet 046-07 keeps the value 18 while changing the gradient. Check the gradients before interpreting training results.

## Why reverse topological order works

A **topological order** places every dependency before the operation using it. Appending each new operation after its parents supplies such an order automatically. Traverse it backward, starting from a chosen output with sensitivity one. When a node is visited, every downstream child that can affect the output has already been processed, so all contributions to that node have arrived.

The correctness argument can be expressed through paths. Repeated application of the chain rule writes the derivative as the sum, over directed paths from a node to the output, of the product of local derivatives along that path. Partition those paths by their first dependency occurrence. The derivative for each occurrence is its local derivative times the already accumulated derivative of its child. Adding these groups gives exactly the reverse update. Induction in reverse topological order proves the rule for every ancestor.

Nodes not connected to the chosen output have derivative zero for that output. Restricting traversal to ancestors avoids unnecessary work. Each backward call needs fresh zero accumulators and a fresh seed; otherwise an earlier call can contaminate a later result. An output seed c computes c times the output gradient, a VJP with that scalar seed. It does not change the original forward value.

Here is the hand graph above encoded with parent occurrences and their local derivatives. Its constants were calculated at x=2. This block demonstrates propagation, not a general graph-building library.

```python
values = [2, 4, 12, 6, 18]
parents = [(), ((0, 2), (0, 2)), ((1, 3),),
           ((1, 1), (0, 1)), ((2, 1), (3, 1))]
adjoints = [0] * len(values)
adjoints[-1] = 1
for child in range(len(values) - 1, -1, -1):
    for parent, local_derivative in parents[child]:
        adjoints[parent] += adjoints[child] * local_derivative
print(values[-1])
print(adjoints[0])
print(adjoints)
```

Expect `18`, `17`, and `[17, 4, 1, 1, 1]`. The `+=` operation accumulates a contribution into an existing list entry; replacing it with `=` is a mathematical change, not a harmless syntax preference. The two recorded parent occurrences of node zero in node one are intentional. Forward dependencies point from node zero to node one; backward propagation follows them in reverse.

### Step by step: the order of the sweep, and a small reverse-mode engine

This part takes the section above one idea at a time: what a topological order is and why its reverse is the right order, the proof slowed down, the seed and the accumulators, and then the same procedure built as a small engine in plain Python in three stages, checked against finite differences.

#### Idea 1: reverse topological order

**Say it aloud.** "A topological order lists the nodes so that every node comes after all of its parents." "Reverse topological order visits every node after all of its children." Read "ancestor of the output" as "a node from which the output can be reached by following arrows".

**How to think about it.**

1. *What kind of object is a topological order?* A list of the nodes of a directed acyclic graph (lesson 020). It is usually not unique: `x, q, r, s, L` and `x, q, s, r, L` are both topological orders of the lesson's graph.
2. *Where does one come from for free?* From the forward computation itself. A value can only be computed after its inputs exist, so the order in which values were computed is a topological order.
3. *Why visit in reverse?* A node may send its adjoint to its parents only when its own adjoint is complete. It is complete when every child has sent. In reverse topological order every child of a node comes before the node. So the condition holds at every turn.
4. *What would break it?* Visiting a node before one of its children. The node would send an incomplete adjoint, and the late contribution would never be forwarded.
5. *What is it not saying?* It does not say there is one correct order. In exact arithmetic, every reverse topological order gives the same adjoints. Floating-point addition rounds, so different valid orders can give different rounded results.

For example, take `a=10¹⁶x`, `b=−10¹⁶x`, `c=x`, `s=a+b`, `L=s+c` at `x=0`. Both `L,c,s,b,a,x` and `L,s,b,a,c,x` are valid reverse orders. The first adds contributions `1, −10¹⁶, 10¹⁶` to `bar_x`; ordinary Python float `+=` gives `0.0`. The second adds `−10¹⁶, 10¹⁶, 1` and gives `1.0`. Exact arithmetic gives 1 in both cases, since `L=x`. Thus a different numerical answer can come from rounding even when the visiting order is valid.

**By hand, every step.** The proof, slowed down.

*To show:* at the moment a node is visited in reverse topological order, its accumulator equals the derivative of the output with respect to that node.

The proof uses exact arithmetic, including exact local derivatives. The floating-point engine approximates those calculations.

*May assume:* every primitive operation is differentiable at its stored inputs (so the chain rule of the first section applies); the graph is acyclic; the sweep visits only `L` and its ancestors, in reverse topological order (so `L` has no children among the visited nodes and is visited first); the output's accumulator starts at 1 and all others at 0. The restriction to ancestors is what the engine below does (`topological_order(output)` lists only ancestors). If other nodes were visited too, they would hold 0 and send 0, so nothing would change, but the proof would then need a separate case for them.

1. Base case: the output `L`. Its accumulator is the seed 1, and `∂L/∂L=1`. True.
2. Induction hypothesis: the claim holds for every node visited before node `i`.
3. Every child of node `i` is visited before `i`. (Definition of reverse topological order: children come later in the forward order, so earlier in the reverse.)
4. By step 2, each child `c` had the correct accumulator `bar_c=∂L/∂c` at its visit, and at that visit it added `bar_c × (local derivative of that use)` to node `i`. One addition per use.
5. So when node `i` is visited, its accumulator equals `Σ_over_uses bar_c × ∂c/∂i`. (All children have been visited, by step 3; each sent once per use, by step 4; the accumulator started at 0.)
6. That sum is `∂L/∂i`. Reason: the output depends on node `i` only through the operations that use it. Group every path from `i` to `L` by its first edge. The paths that start with a given use contribute (local derivative of that use) × (sum over paths from the child `c` to `L`), and the second factor is `∂L/∂c=bar_c`. Adding over the uses gives the sum in step 5. (This is the chain rule: multiply along a path, add over paths.)
7. So the claim holds for node `i`. By induction it holds for every node that is an ancestor of the output.

A node that is not an ancestor of the output receives nothing and keeps the accumulator 0, which is correct: the output does not depend on it.

Where each hypothesis was used: acyclic, so that a topological order exists; reverse topological order, in step 3; visiting only `L` and its ancestors, in step 1 (`L` is visited first and nothing is sent to it) and step 5 (every node other than `L` started at 0); accumulators starting at 0 and the seed 1, in steps 1 and 5; differentiability of each operation, in step 6.

Three consequences that the original text states, each now a one-line calculation:

- **Seed `c` in place of 1.** Every contribution is a product that contains the seed once, so every adjoint is multiplied by `c`. With seed `−2`, `bar_x = −2·17 = −34`. The forward value 18 is untouched: the reverse pass only reads forward values.
- **Fresh accumulators.** If a second sweep starts with the old adjoints still in place, the old numbers are sent again in addition to the new seed. The results no longer give the derivatives of the specified output, and they need not be twice those derivatives. The snippet below shows the numbers.
- **Only ancestors need visiting.** A node the output does not depend on has adjoint 0 and sends 0.

**Common mistake.** A wrong visiting order, and accumulators that are not reset. Both are run here on the lesson's graph in its list form.

<!-- run:046-08 -->
```python
names = ["x", "q", "r", "s", "L"]
parents = [(), ((0, 2), (0, 2)), ((1, 3),), ((1, 1), (0, 1)), ((2, 1), (3, 1))]

def sweep(order, adjoints):
    for child in order:
        for parent, local_derivative in parents[child]:
            adjoints[parent] += adjoints[child] * local_derivative
    return adjoints

good = sweep([4, 3, 2, 1, 0], [0, 0, 0, 0, 1])
print("reverse topological order L, s, r, q, x:", dict(zip(names, good)))
also_good = sweep([4, 2, 3, 1, 0], [0, 0, 0, 0, 1])
print("another reverse topological order L, r, s, q, x:", dict(zip(names, also_good)))
bad = sweep([4, 2, 1, 3, 0], [0, 0, 0, 0, 1])
print("wrong order L, r, q, s, x (q before its child s):", dict(zip(names, bad)))

adjoints = sweep([4, 3, 2, 1, 0], [0, 0, 0, 0, 1])
adjoints[4] = 1
again = sweep([4, 3, 2, 1, 0], adjoints)
print("second sweep without resetting the accumulators:", dict(zip(names, again)))

scaled = sweep([4, 3, 2, 1, 0], [0, 0, 0, 0, -2])
print("seed -2:", dict(zip(names, scaled)))
```
<!-- out:046-08 -->
```text
reverse topological order L, s, r, q, x: {'x': 17, 'q': 4, 'r': 1, 's': 1, 'L': 1}
another reverse topological order L, r, s, q, x: {'x': 17, 'q': 4, 'r': 1, 's': 1, 'L': 1}
wrong order L, r, q, s, x (q before its child s): {'x': 13, 'q': 4, 'r': 1, 's': 1, 'L': 1}
second sweep without resetting the accumulators: {'x': 67, 'q': 12, 'r': 2, 's': 2, 'L': 1}
seed -2: {'x': -34, 'q': -8, 'r': -2, 's': -2, 'L': -2}
```

- `sweep(order, adjoints)` visits the nodes in the given order and sends along each incoming edge. It changes the list `adjoints` in place and returns it.
- The first two calls use two different reverse topological orders. The third visits `q` (node 1) before `s` (node 3), although `s` is a child of `q`.
- The fourth experiment runs a correct sweep, then sets the seed again and sweeps again without setting the other accumulators back to 0.
- The last call uses the seed `−2`.

What to notice: the two valid orders give the same adjoints here, with `x: 17`; this snippet uses exact integers. The wrong order gives `x: 13`: when `q` was visited its accumulator held only the 3 from `r`, so it sent `3·2` twice, 12; later `s` added 1 to `q` (never forwarded) and 1 to `x`. The second sweep without a reset gives `bar_x = 17+2+12·2+12·2 = 67`, which is neither the specified output's derivative 17 nor twice it, 34. Old adjoints were sent a second time. The seed `−2` multiplies every adjoint by `−2`, giving `x: −34`.

#### Idea 2: the engine, stage 1: a value that remembers how it was made

The list form above was written by hand for one graph at one input. An **engine** builds the lists for you while the forward computation runs. The plan has three stages: (1) a value that records its parents and local derivatives when it is created; (2) a function that finds a topological order; (3) the reverse sweep.

**Say it aloud.** "Each value stores its number, its adjoint, and one pair, parent and local derivative, for every use of a parent."

**How to think about it.**

1. *What does the engine need to know to run the sweep?* For every node: its parents, with one local derivative per incoming edge. That is exactly the `parents` list of the hand-written version.
2. *When is that information known?* At the moment the operation is performed: the inputs are in hand, so the local derivatives can be computed on the spot.
3. *So what is the design?* Wrap every number in an object. Make each arithmetic operation return a new object that stores its result and the pairs. The graph is built as a side effect of doing ordinary arithmetic.

**In Python, line by line.**

<!-- run:046-09 -->
```python
import math

class Value:
    def __init__(self, data, parents=(), op="input"):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.op = op

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)), "+")

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)), "*")

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),), "tanh")

x = Value(2.0)
three = Value(3.0)
q = x * x
r = three * q
s = q + x
L = r + s

for name, node in [("x", x), ("three", three), ("q", q), ("r", r), ("s", s), ("L", L)]:
    locals_ = [local for _, local in node.parents]
    print(f"{name:5s} op {node.op:5s} value {node.data:5.1f}  local derivatives on incoming edges: {locals_}")
print("q's two parents are the same object:", q.parents[0][0] is q.parents[1][0])
```
<!-- out:046-09 -->
```text
x     op input value   2.0  local derivatives on incoming edges: []
three op input value   3.0  local derivatives on incoming edges: []
q     op *     value   4.0  local derivatives on incoming edges: [2.0, 2.0]
r     op *     value  12.0  local derivatives on incoming edges: [4.0, 3.0]
s     op +     value   6.0  local derivatives on incoming edges: [1.0, 1.0]
L     op +     value  18.0  local derivatives on incoming edges: [1.0, 1.0]
q's two parents are the same object: True
```

- `class Value:` defines a new kind of object. `__init__` runs when a `Value` is created. `self` is the object being created.
- `self.data = data` stores the number. `self.grad = 0.0` is the accumulator for the adjoint, starting at zero. `self.parents = parents` stores a tuple of pairs `(parent, local derivative)`; an input has the empty tuple `()`. `self.op` is a label for printing.
- `__add__` is the method Python calls for the `+` sign: `a + b` becomes `a.__add__(b)`. It returns a new `Value` whose number is the sum and whose parents are `(self, 1.0)` and `(other, 1.0)`: both local derivatives of a sum are 1.
- `__mul__` is called for `*`. The pairs are `(self, other.data)` and `(other, self.data)`: the local derivative with respect to each factor is the other factor's number.
- `tanh` is an ordinary method, called as `a.tanh()`. It computes `t` once and stores the local derivative `1 − t²`. The trailing comma in `((self, 1.0 - t * t),)` makes a tuple with one pair.
- `three = Value(3.0)` wraps the constant 3 so that it can take part in `*`. It becomes an input node of the graph; the hand-written list left it out and put its number into the local derivative. Both are correct.
- `q = x * x` calls `x.__mul__(x)`: the pairs are `(x, 2.0)` and `(x, 2.0)`, two edges from the same object.
- The loop prints each node's record. `[local for _, local in node.parents]` collects the second item of every pair; the underscore is a name for "a value I will not use".
- `a is b` asks whether two names refer to the same object.

What to notice: the printed local derivatives are those of the forward table: `[2.0, 2.0]` for `q`, `[4.0, 3.0]` for `r` (with respect to the constant 3 the local derivative is `q=4`, and with respect to `q` it is 3: each is the other factor), `[1.0, 1.0]` for `s` and `L`. No derivative of the whole computation has been taken yet. The forward pass has only recorded what a reverse pass will need.

#### Idea 3: the engine, stage 2: finding a topological order

**Say it aloud.** "Visit a node's parents first, then add the node to the list. Never visit a node twice."

**How to think about it.** The engine did not number the nodes. It needs an order in which every node comes after its parents. A **depth-first search** (lesson 020) produces one: starting from the output, go to a parent, and from there to its parents, as deep as possible; add a node to the list only after all its parents are on the list. A set of already-visited nodes stops a shared node from being listed twice.

**In Python, line by line.**

<!-- run:046-10 -->
```python
class Value:
    def __init__(self, data, parents=(), name=""):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.name = name

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

def topological_order(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    return order

x = Value(2.0, name="x")
three = Value(3.0, name="three")
q = x * x
q.name = "q"
r = three * q
r.name = "r"
s = q + x
s.name = "s"
L = r + s
L.name = "L"

order = topological_order(L)
print("topological order:", [node.name for node in order])
print("reverse order for the sweep:", [node.name for node in reversed(order)])
position = {id(node): i for i, node in enumerate(order)}
ok = all(position[id(parent)] < position[id(node)] for node in order for parent, _ in node.parents)
print("every parent comes before its child:", ok)
print("number of nodes:", len(order), " number of edges:", sum(len(node.parents) for node in order))
```
<!-- out:046-10 -->
```text
topological order: ['three', 'x', 'q', 'r', 's', 'L']
reverse order for the sweep: ['L', 's', 'r', 'q', 'x', 'three']
every parent comes before its child: True
number of nodes: 6  number of edges: 8
```

- This `Value` carries a `name` for printing, set after creation with `q.name = "q"`.
- `topological_order(output)` creates an empty list `order` and an empty set `seen`, then defines a helper function `visit` inside itself. The helper can read and change `order` and `seen`.
- `if id(node) in seen: return` stops at once if this node was already visited. `id(node)` is a number that identifies the object; it is used because two different `Value` objects may hold equal numbers.
- `seen.add(id(node))` marks the node.
- `for parent, _ in node.parents: visit(parent)` visits every parent first. A function that calls itself is **recursive**; each call waits for the calls it made to finish.
- `order.append(node)` runs only after all the parents are on the list.
- `position` maps each node to its place in the list; the `all(...)` line checks the defining property for every edge.

What to notice: the order begins with inputs and ends with `L`, and every parent comes before its child. `x` appears once although three edges leave it. There are 6 nodes (the constant 3 is a node here) and 8 edges (the hand table had 7; the eighth is the edge from the constant).

#### Idea 4: the engine, stage 3: the reverse sweep, and the check

**Say it aloud.** "Zero every accumulator. Set the output's accumulator to the seed. For each node in reverse topological order, for each of its parent pairs, add the node's adjoint times the local derivative to the parent's accumulator."

**By hand, every step.** The second graph below uses a nonlinear shared value: `a=xy`, `b=a+x`, `h=tanh(a)`, `out=h·b`. At `x=1/2`, `y=−3/2`, follow both uses of `a` before sending its adjoint to the inputs.

1. Multiply the inputs: `a=(1/2)(−3/2)=−3/4`.
2. Add `x`: `b=−3/4+1/2=−1/4`. Set `h=tanh(−3/4)`; numerically `h≈−0.635148952` (nine decimal places).
3. Seed `bar_out=1`. The product `out=h·b` sends `bar_h=b` and `bar_b=h`, since the local derivative for each factor is the other factor.
4. The `tanh` operation sends `bar_h(1−h²)=b(1−h²)` to `a`.
5. The sum `b=a+x` sends `bar_b=h` to both `a` and `x`. So `bar_a=b(1−h²)+h`. Both uses of `a` have now contributed.
6. The product `a=xy` sends `y·bar_a` to `x` and `x·bar_a` to `y`. Add the contribution already at `x`: `bar_x=y·bar_a+h`, `bar_y=x·bar_a`.
7. Evaluate using the unrounded `h`: `bar_a≈−0.784295404`, `bar_x≈0.541294154`, `bar_y≈−0.392147702` (nine decimal places). Rounded to six places, the input derivatives are `0.541294` and `−0.392148`, as the engine prints below.
8. Check directly with the product and chain rules on `out=tanh(xy)(xy+x)`: `∂out/∂x=(1−h²)y·b+h(y+1)=y[b(1−h²)+h]+h`; `∂out/∂y=(1−h²)x·b+hx=x[b(1−h²)+h]`. These are exactly the two expressions in step 6.

**In Python, line by line.** The complete engine is about forty lines: a class, an ordering function and a sweep. Below it are two graphs, each checked against central differences.

<!-- run:046-11 -->
```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),))

def topological_order(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    return order

def backward(output, seed=1.0):
    order = topological_order(output)
    for node in order:
        node.grad = 0.0
    output.grad = seed
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative

def graph_one(x):
    q = x * x
    r = Value(3.0) * q
    s = q + x
    return r + s

def graph_two(x, y):
    a = x * y
    b = a + x
    return a.tanh() * b

def numeric_gradient(build, numbers, step=1e-6):
    result = []
    for j in range(len(numbers)):
        up = list(numbers)
        down = list(numbers)
        up[j] += step
        down[j] -= step
        f_up = build(*[Value(v) for v in up]).data
        f_down = build(*[Value(v) for v in down]).data
        result.append((f_up - f_down) / (2 * step))
    return result

x = Value(2.0)
L = graph_one(x)
backward(L)
print("graph one: value", L.data, " dL/dx by the engine", x.grad,
      " by differences", round(numeric_gradient(graph_one, [2.0])[0], 6))
backward(L, seed=-2.0)
print("graph one with seed -2:", x.grad, " value still", L.data)
backward(L)
backward(L)
print("graph one after two more calls:", x.grad)

x, y = Value(0.5), Value(-1.5)
out = graph_two(x, y)
backward(out)
numeric = numeric_gradient(graph_two, [0.5, -1.5])
print("graph two: value", round(out.data, 6))
print("  engine:      ", round(x.grad, 6), round(y.grad, 6))
print("  differences: ", round(numeric[0], 6), round(numeric[1], 6))
print("  largest gap: ", f"{max(abs(x.grad - numeric[0]), abs(y.grad - numeric[1])):.1e}")
```
<!-- out:046-11 -->
```text
graph one: value 18.0  dL/dx by the engine 17.0  by differences 17.0
graph one with seed -2: -34.0  value still 18.0
graph one after two more calls: 17.0
graph two: value 0.158787
  engine:       0.541294 -0.392148
  differences:  0.541294 -0.392148
  largest gap:  2.9e-11
```

The engine:

- `Value` and `topological_order` are stages 1 and 2, unchanged.
- `backward(output, seed=1.0)` is the sweep. `order = topological_order(output)` lists the ancestors of the output, parents first.
- `for node in order: node.grad = 0.0` gives a fresh zero to every accumulator in `order`, that is, to the output and its ancestors. This is the "fresh zero accumulators" rule of the original text; without it a second call would add to old numbers. A node outside `order` (one the output does not depend on) is not reset and keeps whatever an earlier call left in it. For one output that does no harm, since the sweep never reads such a node; it matters when several outputs are differentiated one after another and their results are read from the same input nodes, as Problem 5 below shows.
- `output.grad = seed` sets the seed.
- `for node in reversed(order):` visits in reverse topological order.
- `for parent, local_derivative in node.parents:` takes each incoming edge of the node.
- `parent.grad += node.grad * local_derivative` is the whole of backpropagation in one line: send the node's adjoint, times the local derivative, to the parent, and add.

The tests:

- `graph_one(x)` is the lesson's graph. `Value(3.0) * q` creates the constant on the spot.
- `graph_two(x, y)` computes `a=xy`, `b=a+x` and returns `tanh(a)·b`. The value `a` is shared (used by `b` and by `tanh`), and `x` is shared (used by `a` and by `b`).
- `numeric_gradient(build, numbers)` is the column-by-column check: for each input, rebuild the whole graph with that input moved up and down, and take the central difference of the output numbers. It knows nothing about the engine's internals; it only uses `.data`.
- `build(*[Value(v) for v in up])` wraps each number in a `Value` and passes them as separate arguments.

What to notice: graph one gives the value 18 and `dL/dx=17`, matching the hand table and the differences. With seed `−2` the engine gives `−34` and the value is still 18. After two more calls the gradient is 17, not 34 or 51, because every call starts with fresh zeros. Graph two, which has `tanh` and two shared values, agrees with the differences to better than one part in a hundred million. The engine has no knowledge of the formulas `4x²+x` or `tanh(xy)(xy+x)`; it has three local rules and one accumulation rule.

**Picture.** Look at the top strip first. The six nodes of the engine's graph are placed in a row in the topological order the engine found, parents to the left of children, so every arrow points to the right. The bottom strip is the same row during the reverse sweep: the thick arrow under it shows the visiting direction, right to left. Each node shows its adjoint at the moment it is visited, and under each node is its turn number. The row has six nodes, one more than the hand graph, because the engine stores the constant 3 as a node named `three`. Conclude: because every arrow points right, a node visited in right-to-left order has already heard from every node that used it.

![Six nodes in a row in topological order with all arrows pointing right; below, the same row with a right-to-left sweep arrow and each node's turn number and completed adjoint](../../figures/046_topological_sweep.png)

**Why a researcher cares.** This engine is, in miniature, what a deep-learning framework's automatic differentiation does. The course's own laboratory builds a reusable version: the [scalar automatic-differentiation laboratory](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md) uses a tape (a list that records each operation in the order it runs, which is a topological order for free) with functions `leaf`, `add`, `multiply` and `reverse`. The main tutorial does the same thing at the level of whole arrays and by hand: in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), `DecoderOnlyTransformer.backward` (line 413) calls each module's `backward` in the reverse of the order in which `forward` (line 401) called them, and `zero_grad` (line 57) resets the accumulators before each new sweep. [Chapter 15, section 15.12](../../../tutorial/15_backprop_by_hand.md) checks those hand-written gradients against PyTorch's engine. When a framework reports that a gradient is `None`, or a gradient doubles after a second call, or training changes after a refactor that reuses a tensor, use this part's three rules as first checks: ancestors only, fresh accumulators, every use is an edge. These symptoms alone do not identify the cause.

## Work and storage depend on the requested derivative

For a scalar graph with V nodes and E dependency occurrences, a stored forward pass and a reverse traversal take work proportional to the primitive computations and edges, and storage proportional to the saved graph. In this scalar model, where each primitive has bounded cost, that is O(V+E). Counting a whole matrix multiplication as one primitive would require including its actual arithmetic cost separately.

One reverse pass from a scalar loss supplies derivatives with respect to all its input leaves. One forward directional pass supplies the response to one chosen input direction. For an n-input, m-output map, forming a full Jacobian by straightforward repeated seeds uses n forward directional passes or m reverse output passes. This explains why reverse mode is attractive for many parameters and one scalar training loss, without claiming it is always the best method for every derivative problem.

Saving all intermediate values consumes memory. Later lessons will examine recomputation, checkpointing, vectorized primitives, and higher-order derivatives. Our first scalar tape returns ordinary numeric gradient values; that alone does not preserve a differentiable graph of the backward computation.

### Step by step: counting the work of forward mode and reverse mode

This part takes the section above one idea at a time: what is counted, the count for one evaluation, the count for a gradient by forward mode, the count for a gradient by reverse mode, the memory that reverse mode needs, and the general rule for a Jacobian with `m` rows and `n` columns. The claim "reverse mode gets the whole gradient for about the price of one more pass" is counted here, not asserted.

**Say it aloud.** Read `O(V+E)` as "order V plus E" or "proportional to the number of nodes plus the number of edges". `V` is the number of nodes (values) and `E` is the number of dependency occurrences (edges). By meaning: "the reverse sweep does a fixed amount of work per node and per edge, so its cost grows with the size of the recorded computation. More inputs can make that graph larger; obtaining all their derivatives does not require an additional sweep per input."

**How to think about it.**

1. *What is the unit of work?* One primitive scalar operation: one addition, one multiplication, one `tanh`. For the derivative work: one tangent update (forward mode) or one edge update (reverse mode). Each is a small fixed amount of arithmetic.
2. *What does one evaluation cost?* One value operation per non-input node.
3. *What does one forward-mode pass cost?* It evaluates every node again and, beside each, updates one tangent. So about twice an evaluation. It returns the derivative along **one** input direction.
4. *What does one reverse-mode pass cost?* One evaluation (which must also store every value), then one edge update per edge. A node with two inputs has two incoming edges, so the edge count is at most about twice the node count. It returns the derivative with respect to **every** input.
5. *So for a gradient of a scalar function of `n` inputs?* Forward mode: `n` passes. Reverse mode: one evaluation and one sweep.
6. *What is the price of reverse mode?* Memory. The sweep runs after the evaluation and needs every stored value and every edge.
7. *What is it not saying?* It does not say reverse mode is always better. For a function with one input and many outputs the counts swap.

**By hand, every step.** Count for the function `L = tanh(w₁x₁ + w₂x₂ + … + w_n x_n)` with `n` weights `w_i` as inputs to differentiate and `n` fixed numbers `x_i`.

1. Value operations in one evaluation: `n` multiplications, `n−1` additions, 1 `tanh`. Total `n+(n−1)+1 = 2n`.
2. Edges: each multiplication has 2 incoming edges, `2n`; each addition has 2, `2(n−1)`; the `tanh` has 1. Total `2n+2n−2+1 = 4n−1`.
3. Stored nodes: `n` weights, `n` data values, `2n` operation results. Total `4n`.
4. One forward-mode pass: `2n` value operations and `2n` tangent updates, `4n`. With coordinate seed `e_j` (1 at input `j`, 0 elsewhere), it yields one partial derivative.
5. Gradient by forward mode: `n` passes, `n·4n = 4n²` operations.
6. Gradient by reverse mode: `2n` value operations, then `4n−1` edge updates: `6n−1` operations.
7. Ratio of reverse-mode gradient to one evaluation: `(6n−1)/(2n)`, below 3 for every `n`.
8. Ratio of forward-mode gradient to one evaluation: `4n²/(2n) = 2n`. It grows with the number of inputs.

For `n=128`: one evaluation, 256 operations; reverse-mode gradient, 767; forward-mode gradient, 65,536. For a model with a million weights the forward-mode count would be a million times two evaluations, and the reverse-mode count still under three evaluations.

Check by a different route: the snippet below does not use these formulas. It increments a counter each time an operation actually runs.

**In Python, line by line.** The snippet has a forward-mode number type (`Dual`: a value with its rate), the reverse-mode `Value` from the engine, and a shared counter. It computes the same gradient both ways for growing `n` and prints the counts.

<!-- run:046-12 -->
```python
import math

COUNT = {"value": 0, "tangent": 0, "edge": 0}

class Dual:
    def __init__(self, data, dot=0.0):
        self.data = data
        self.dot = dot

    def __add__(self, other):
        COUNT["value"] += 1
        COUNT["tangent"] += 1
        return Dual(self.data + other.data, self.dot + other.dot)

    def __mul__(self, other):
        COUNT["value"] += 1
        COUNT["tangent"] += 1
        return Dual(self.data * other.data, self.dot * other.data + self.data * other.dot)

    def tanh(self):
        COUNT["value"] += 1
        COUNT["tangent"] += 1
        t = math.tanh(self.data)
        return Dual(t, (1.0 - t * t) * self.dot)

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        COUNT["value"] += 1
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        COUNT["value"] += 1
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def tanh(self):
        COUNT["value"] += 1
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),))

def backward(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    output.grad = 1.0
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            COUNT["edge"] += 1
            parent.grad += node.grad * local_derivative
    return len(order)

def model(ws, xs):
    total = ws[0] * xs[0]
    for w, x in zip(ws[1:], xs[1:]):
        total = total + w * x
    return total.tanh()

def reset():
    for key in COUNT:
        COUNT[key] = 0

print("   n  one evaluation  forward-mode gradient  reverse-mode gradient  stored nodes  same gradient")
for n in [1, 2, 4, 8, 16, 32, 64, 128]:
    w_numbers = [0.1 * ((7 * i) % 5 - 2) for i in range(n)]
    x_numbers = [0.05 * ((3 * i) % 7 - 3) for i in range(n)]

    reset()
    forward_gradient = []
    for j in range(n):
        ws = [Dual(w, 1.0 if i == j else 0.0) for i, w in enumerate(w_numbers)]
        xs = [Dual(x) for x in x_numbers]
        forward_gradient.append(model(ws, xs).dot)
    forward_total = COUNT["value"] + COUNT["tangent"]

    reset()
    ws = [Value(w) for w in w_numbers]
    out = model(ws, [Value(x) for x in x_numbers])
    evaluation = COUNT["value"]
    stored = backward(out)
    reverse_total = COUNT["value"] + COUNT["edge"]

    same = all(abs(a - b.grad) < 1e-12 for a, b in zip(forward_gradient, ws))
    print(f"{n:4d}  {evaluation:14d}  {forward_total:21d}  {reverse_total:21d}  {stored:12d}  {same}")
```
<!-- out:046-12 -->
```text
   n  one evaluation  forward-mode gradient  reverse-mode gradient  stored nodes  same gradient
   1               2                      4                      5             4  True
   2               4                     16                     11             8  True
   4               8                     64                     23            16  True
   8              16                    256                     47            32  True
  16              32                   1024                     95            64  True
  32              64                   4096                    191           128  True
  64             128                  16384                    383           256  True
 128             256                  65536                    767           512  True
```

- `COUNT` is a dictionary of three counters. Each operation adds 1 to the counter for the kind of work it does.
- `Dual` is forward mode: `data` is the value and `dot` is its rate along the chosen input direction. Its three methods are the three rules of the earlier forward-mode table. Each counts one value operation and one tangent update.
- `Value` is the engine's class with one added line per method: it counts one value operation.
- `backward` is the engine's sweep with the ordering function placed inside it. It counts one edge update per incoming edge and returns the number of stored nodes. It has no loop that resets `.grad` to 0, unlike the engine of snippet 046-11. That is safe here only because each graph is built fresh and `backward` is called on it once, so every accumulator still holds the 0 it was created with. The later copies of `backward` in snippets 046-16, 046-17 and 046-19 make the same choice for the same reason. Called twice on one graph, any of them would add the second sweep to the first.
- `model(ws, xs)` computes `tanh(w₁x₁+…+w_n x_n)`. It works for both number types, because both define `+`, `*` and `tanh`.
- `w_numbers` and `x_numbers` are fixed lists of small numbers made by a formula, so every run is identical.
- Forward mode: `for j in range(n):` runs one pass per input. `Dual(w, 1.0 if i == j else 0.0)` gives input `j` the rate 1 and every other input the rate 0: the seed `e_j`. The pass's `.dot` is one partial derivative.
- Reverse mode: one evaluation with `Value` objects, then one call of `backward`.
- `same` checks that the two gradients agree in every component.

What to notice: the columns match the hand formulas `2n`, `4n²`, `6n−1` and `4n`. Each time `n` doubles, the reverse-mode count becomes twice its old value plus one: `6(2n)−1 = 2(6n−1)+1`. The table starts with `5→11`; later it gives `383→767`. The forward-mode count is multiplied by four. At `n=128` the forward-mode gradient costs 65,536 counted operations and the reverse-mode gradient 767, and they are the same gradient. The stored-nodes column is the price: reverse mode kept every one of the `4n` values until the sweep was finished; forward mode kept none beyond the ones in use.

**Picture.** Look at the left panel first. Both axes are logarithmic. The horizontal axis is the number of inputs `n`; the vertical axis is the number of counted operations needed for the full gradient. Three lines: one evaluation of the function (dotted, for reference), the reverse-mode gradient (solid, squares) and the forward-mode gradient (dashed, circles). The reverse-mode count approaches three times the evaluation count: their ratio is `(6n−1)/(2n)=3−1/(2n)`. As `n` grows, the two lines approach parallel on this log-log plot. The forward-mode line is steeper: its gap to the evaluation line widens in proportion to `n`. The right panel shows a Jacobian with 3 rows (outputs) and 5 columns (inputs) twice. In the upper copy one column is hatched: one forward pass, seeded with 1 at that input and 0 elsewhere, fills one column. In the lower copy one row is hatched: one reverse pass, seeded with 1 at that output and 0 elsewhere, fills one row. Conclude: forward mode needs as many passes as there are columns, reverse mode as many as there are rows, and a training loss has one row and millions of columns.

![Left: log-log plot of operation counts against the number of inputs, with reverse mode approaching three times one evaluation and forward mode growing faster. Right: a 3-by-5 Jacobian grid with one column hatched for a forward coordinate unit seed and one row hatched for a reverse coordinate unit seed](../../figures/046_cost_counts.png)

**Common mistake.** Saying "backpropagation is fast because it avoids the chain rule's many paths" or "reverse mode is always cheaper". The first is vague and the second is false. One reverse pass costs a small constant multiple of one evaluation; seeded with 1 at output `i` and 0 at all other outputs, it yields **row `i`** of the Jacobian. One forward pass has comparable cost; seeded with 1 at input `j` and 0 elsewhere, it yields **column `j`**. These are coordinate unit seeds. A general forward seed `v` gives `Jv`, a weighted sum of columns; a general reverse seed `c` gives `cᵀJ`, a weighted sum of rows (or its transpose in column form). The earlier example `[12 9]·(1,−1)=3` is neither column entry. For a map from one input to many outputs, forward mode with seed 1 gets the whole Jacobian in one pass; assembling it by separate reverse coordinate seeds takes one pass per output. To choose between these methods, ask: "how many inputs, how many outputs, and which derivative do I need?"

**Why a researcher cares.** Three practical facts follow from the count. First, the cost of a training step is a small multiple of the cost of inference: [Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md), under "Compute: backward ≈ 2× forward", counts 8 matrix multiplications per block in the forward pass and 16 in the backward pass. Second, training needs far more memory than inference, because every intermediate value is kept for the sweep; the same section, under "Memory: which caches are needed", lists them. The original text names recomputation and checkpointing as later topics; both spend computing time to save some of that memory. Third, finite differences cost one or two evaluations per parameter (the `numerical_gradient` function at line 457 of [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) calls the loss twice per entry), which is why a gradient check is run on a model with about a thousand parameters and never on a full-size one. The survey by Baydin and co-authors cited in the Sources gives the general bound: the cost of one reverse pass is a constant multiple, below 6 and typically 2 to 3, of the operation count of the function.

## Derive a batched dense layer backward pass

Use observation rows: X has shape (B,D), weights W have shape (H,D), bias b has shape (H), and preactivations are `A=XWᵀ+b`, shape (B,H). Suppose a scalar objective supplies upstream derivatives `G_ij=∂L/∂A_ij`, also shape (B,H). The formulas below give gradient contributions through this layer. Other uses of X, W, or b, including a direct parameter regularizer, contribute additional terms that must also accumulate.

The first-order perturbation of A is `ΔX Wᵀ+X ΔWᵀ+Δb`; the product ΔXΔWᵀ is second order and is excluded from the derivative. Its contribution to the loss's local linear change is `Σ_ij G_ij ΔA_ij`. Collect the coefficients of each independent perturbation:

```text
∂L/∂W_jk = Σ_i G_ij X_ik,       gradient_W = GᵀX,       (H,D)
∂L/∂X_ik = Σ_j G_ij W_jk,       gradient_X = GW,        (B,D)
∂L/∂b_j  = Σ_i G_ij,            gradient_b = batch sum, (H).
```

The bias is shared across observations, so its contributions are added over the batch. For an elementwise activation H_values=φ(A), multiply its upstream derivative elementwise by φ′(A) to obtain G. A reduction or broadcast in the forward map changes which uses must accumulate in reverse; copying an upstream array unchanged through every shape operation is generally wrong.

For logits `z_i=Σ_j H_values_ij v_j+c` and binary targets y_i∈{0,1}, define the **binary cross-entropy** loss from a logit by `ℓ(z_i,y_i)=ln(1+exp(z_i))−y_i z_i`. With a nonempty batch B≥1, the mean objective is `L=(1/B)Σ_i ℓ(z_i,y_i)`. Lesson 041 proved that the derivative of the softplus term ln(1+exp(z)) is sigmoid(z). Therefore the output derivative is `δ_i=(sigmoid(z_i)−y_i)/B`. Then:

```text
gradient_v_j = Σ_i δ_i H_values_ij
gradient_c   = Σ_i δ_i
upstream_H_ij = δ_i v_j
G_ij = δ_i v_j (1−H_values_ij²)     for tanh.
```

The factor 1/B is already included in δ. Do not average these accumulated gradients again. The manual network in the research lab uses an equivalent convention: sum unaveraged contributions first, then divide each final gradient once. The scalar tape can express the mean directly in its graph, letting the same chain rule propagate its factor.

### Step by step: the batched dense layer

This part takes the section above one idea at a time: the forward formula entry by entry with shapes, each of the three gradient formulas derived from single entries, a numeric example by hand, the mean binary cross-entropy loss and its `1/B`, and the whole small network in NumPy checked against finite differences.

Five words in the section above come from earlier lessons; here they are again, with where each was taught.

- **Preactivation** (lesson 030, the dense-layer section): the output `A=XWᵀ+b` of the dense layer before the nonlinear function `φ` is applied.
- **Regularizer** (lesson 013, the ridge example): an extra penalty term added to the loss that depends on the parameters directly, such as `λ‖W‖²`. Because it uses `W` a second time, outside this layer, its gradient is one more contribution to add.
- **Reduction** (lesson 030): an operation that combines the entries along an axis into one, such as a sum or a mean over the batch; it removes that axis.
- **Broadcast** (lessons 023 and 030): reusing a smaller array across a larger shape, as `b` is added to every row of `XWᵀ`. In reverse, a broadcast becomes a reduction (the bias gradient is a sum over rows), and a reduction becomes a broadcast.
- **Logits** (lesson 041): raw scores, before a sigmoid or softmax turns them into probabilities. Here `z_i` is example `i`'s single logit.

#### Idea 1: the forward map, with every shape

**Say it aloud.** Read `A=XWᵀ+b` as "A equals X times W transpose, plus b". Read the shapes as "X is B by D: one row per example, one column per input feature. W is H by D: one row per hidden unit. A is B by H: one row per example, one column per hidden unit." Read `A_ij = Σ_k X_ik W_jk + b_j` as "A i j equals the sum over k of X i k times W j k, plus b j". By meaning: "the pre-activation of hidden unit j on example i is the dot product of example i with unit j's weight row, plus unit j's bias."

**How to think about it.**

1. *What do the indices mean?* `i` counts examples (1 to `B`), `j` counts hidden units (1 to `H`), `k` counts input features (1 to `D`). Fix these three letters and never reuse them.
2. *Why `Wᵀ`?* `X` is `(B,D)` and `W` is `(H,D)`. `X W` would need `D=H` and would be the wrong product. `Wᵀ` is `(D,H)`, and `(B,D)(D,H)=(B,H)`.
3. *How does the bias add?* `b` has `H` components. Adding it to a `(B,H)` array adds the same `b` to every row. This is **broadcasting** (one small array reused across a larger one). The bias is therefore a shared value with `B` uses per component.
4. *What is the upstream gradient?* `G` with `G_ij=∂L/∂A_ij`, shape `(B,H)`: the same shape as `A`. It is given, computed by whatever comes after this layer.
5. *What are the unknowns?* `∂L/∂W` with the shape of `W`, `∂L/∂X` with the shape of `X`, `∂L/∂b` with the shape of `b`. The rule "a gradient has the shape of the thing it is taken with respect to" (lesson 045) fixes all three shapes before any algebra.

#### Idea 2: the three gradient formulas, from single entries

**Say it aloud.** Read `∂L/∂W_jk = Σ_i G_ij X_ik` as "the gradient for weight j k is the sum over examples i of G i j times X i k". By meaning: "weight (j,k) is used once per example; each use contributes that example's upstream sensitivity at unit j times that example's feature k; the uses add."

**By hand, every step.** Everything follows from one question: *in which entries of `A` does a given number appear, and with what coefficient?*

For a weight `W_jk`:

1. `A_ij = Σ_k X_ik W_jk + b_j`. The weight `W_jk` appears in `A_ij` for that same `j` and for every example `i`. It does not appear in any `A_ij′` with `j′≠j`.
2. Its coefficient there is `X_ik`: `∂A_ij/∂W_jk = X_ik`. (The sum over `k` has one term containing `W_jk`.)
3. So `W_jk` has `B` uses, one per example. Add over the uses, each weighted by the child's adjoint: `∂L/∂W_jk = Σ_i G_ij X_ik`. (The accumulation rule of the graph section.)
4. As a matrix: entry `(j,k)` of `GᵀX` is `Σ_i (Gᵀ)_ji X_ik = Σ_i G_ij X_ik`. So `gradient_W = GᵀX`. Shape: `(H,B)(B,D)=(H,D)`, the shape of `W`.

For an input entry `X_ik`:

5. `X_ik` appears in `A_ij` for that same `i` and for every hidden unit `j`, with coefficient `W_jk`.
6. So `∂L/∂X_ik = Σ_j G_ij W_jk`, which is entry `(i,k)` of `GW`. Shape: `(B,H)(H,D)=(B,D)`, the shape of `X`.

For a bias `b_j`:

7. `b_j` appears in `A_ij` for that `j` and every example `i`, with coefficient 1.
8. So `∂L/∂b_j = Σ_i G_ij`: the sum of column `j` of `G` over the batch. Shape `(H)`.

The first-order perturbation form in the original text says the same thing in one line: `ΔA = ΔX Wᵀ + X ΔWᵀ + Δb`, with the product `ΔX ΔWᵀ` dropped because it contains two small factors (it is part of the remainder, as `h₁h₂` was in lesson 045).

Now numbers. Use three input features and two hidden units, `D=3` and `H=2`, so that `W` `(2,3)` and `Wᵀ` `(3,2)` have different shapes, with a batch of `B=2`. Not every shape differs: because `B=H=2`, `X` and `W` are both `(2,3)`, and `G` is square, `(2,2)`, so `G` and `Gᵀ` have the same shape. A shape check here catches the mistake `XᵀG` (shape `(3,2)`, not `(2,3)`) but would not catch `GX` in place of `GᵀX` (both `(2,3)`). Snippet 046-14 uses `B=4`, `D=3`, `H=2`, three different numbers, where every one of these mistakes changes a shape.

```text
X = [ 1  2  0 ]      W = [ 2  0  1 ]      b = (1, −1)      G = [ 1  −1 ]
    [ 3 −1  1 ]          [ 1 −1  0 ]                           [ 2   3 ]
  shape (2,3)          shape (2,3)       shape (2)           shape (2,2)
```

9. Forward. `A_11 = (1,2,0)·(2,0,1)+1 = 2+0+0+1 = 3`. `A_12 = (1,2,0)·(1,−1,0)−1 = 1−2+0−1 = −2`. `A_21 = (3,−1,1)·(2,0,1)+1 = 6+0+1+1 = 8`. `A_22 = (3,−1,1)·(1,−1,0)−1 = 3+1+0−1 = 3`. So `A = [[3,−2],[8,3]]`, shape `(2,2)`.
10. `gradient_W = GᵀX`, with `Gᵀ = [[1,2],[−1,3]]`. Row 1: `1·(1,2,0)+2·(3,−1,1) = (7,0,2)`. Row 2: `−1·(1,2,0)+3·(3,−1,1) = (8,−5,3)`. So `gradient_W = [[7,0,2],[8,−5,3]]`, shape `(2,3)`.
11. One entry from first principles, to check step 10: `W_12` (unit 1, feature 2). It appears in `A_11` with coefficient `X_12=2` and in `A_21` with coefficient `X_22=−1`. So `∂L/∂W_12 = G_11·2+G_21·(−1) = 2−2 = 0`. It matches the `(1,2)` entry of step 10.
12. `gradient_X = GW`. Row 1: `1·(2,0,1)+(−1)·(1,−1,0) = (1,1,1)`. Row 2: `2·(2,0,1)+3·(1,−1,0) = (7,−3,2)`. So `gradient_X = [[1,1,1],[7,−3,2]]`, shape `(2,3)`.
13. `gradient_b`: column sums of `G`: `(1+2, −1+3) = (3,2)`, shape `(2)`.

#### Idea 3: the mean loss and its one factor of `1/B`

**Say it aloud.** Read `ℓ(z,y)=ln(1+exp(z))−yz` as "the loss for one example is the natural log of one plus e to the z, minus y times z". Read `δ_i=(sigmoid(z_i)−y_i)/B` as "delta i equals sigmoid of z i minus y i, all over B". By meaning: "the sensitivity of the mean loss to example i's logit is the prediction error on that example, divided once by the batch size."

**By hand, every step.**

1. `d/dz ln(1+exp(z)) = exp(z)/(1+exp(z))`. (Chain rule: derivative of `ln(u)` is `1/u`, times the derivative of `1+exp(z)`, which is `exp(z)`.)
2. Multiply numerator and denominator by `exp(−z)`: `1/(exp(−z)+1)`. This is `sigmoid(z)`, written `σ(z)`. (Lesson 041.)
3. `d/dz (−yz) = −y`. So `∂ℓ/∂z = σ(z)−y`.
4. The mean objective is `L=(1/B)Σ_i ℓ(z_i,y_i)`. Example `i`'s logit `z_i` appears in one term, with the constant factor `1/B` in front. So `∂L/∂z_i = (σ(z_i)−y_i)/B`. Call it `δ_i`.
5. From here on every formula uses `δ`. The `1/B` is inside it and must not be applied a second time.

Numbers: three per-example gradients `∂ℓ_i/∂z_i` of 2, 4 and 6 (as in exercise 8, which is about per-example gradients of a general loss). For binary cross-entropy these could not occur: `σ(z_i)` lies strictly between 0 and 1 and `y_i` is 0 or 1, so `σ(z_i)−y_i` always lies strictly between −1 and 1. The arithmetic of the `1/B` is the same for any loss. `δ = (2/3, 4/3, 2)`. Their sum, the gradient with respect to a shared bias, is `12/3=4`: the mean of 2, 4, 6. Averaging again would give `4/3`, three times too small. With values that binary cross-entropy can produce, for example `−0.2, −0.4, −0.6`, the sum of the `δ_i` is `−1.2/3 = −0.4` (the mean), and averaging again would give `−0.4/3 = −2/15 ≈ −0.1333`.

**In Python, line by line.** First the hand example in NumPy with a finite-difference check of all three formulas. Then the whole small network of the original text: dense layer, `tanh`, output weights, mean binary cross-entropy.

<!-- run:046-13 -->
```python
import numpy as np

X = np.array([[1.0, 2.0, 0.0], [3.0, -1.0, 1.0]])
W = np.array([[2.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
b = np.array([1.0, -1.0])
G = np.array([[1.0, -1.0], [2.0, 3.0]])

A = X @ W.T + b
print("shapes: X", X.shape, " W", W.shape, " b", b.shape, " A", A.shape, " G", G.shape)
print("A =", A.tolist())

grad_W = G.T @ X
grad_X = G @ W
grad_b = G.sum(axis=0)
print("grad_W", grad_W.shape, grad_W.tolist())
print("grad_X", grad_X.shape, grad_X.tolist())
print("grad_b", grad_b.shape, grad_b.tolist())

def probe(X_, W_, b_):
    return float(np.sum(G * (X_ @ W_.T + b_)))

def numeric(array, rebuild, step=1e-6):
    result = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        saved = array[index]
        array[index] = saved + step
        up = rebuild()
        array[index] = saved - step
        down = rebuild()
        array[index] = saved
        result[index] = (up - down) / (2 * step)
    return result

loss = lambda: probe(X, W, b)
for name, array, formula in [("W", W, grad_W), ("X", X, grad_X), ("b", b, grad_b)]:
    gap = np.max(np.abs(numeric(array, loss) - formula))
    print(f"largest gap for {name}: {gap:.1e}")

wrong = X.T @ G
print("the transposed product X.T @ G has shape", wrong.shape, "but W has shape", W.shape)
```
<!-- out:046-13 -->
```text
shapes: X (2, 3)  W (2, 3)  b (2,)  A (2, 2)  G (2, 2)
A = [[3.0, -2.0], [8.0, 3.0]]
grad_W (2, 3) [[7.0, 0.0, 2.0], [8.0, -5.0, 3.0]]
grad_X (2, 3) [[1.0, 1.0, 1.0], [7.0, -3.0, 2.0]]
grad_b (2,) [3.0, 2.0]
largest gap for W: 2.1e-09
largest gap for X: 2.1e-09
largest gap for b: 1.5e-09
the transposed product X.T @ G has shape (3, 2) but W has shape (2, 3)
```

- `A = X @ W.T + b` is the forward map. `W.T` is the transpose. Adding `b` (shape `(2,)`) to a `(2, 2)` array broadcasts: `b` is added to each row.
- `grad_W = G.T @ X`, `grad_X = G @ W`, `grad_b = G.sum(axis=0)` are the three formulas. `axis=0` means "add down the rows", that is over the batch, leaving one number per column.
- `probe(X_, W_, b_)` is a scalar function whose gradient with respect to `A` is exactly `G`: the sum of `G` times `A`, entry by entry. It turns a layer with a matrix output into something with one output, so that finite differences can be used. (Chapter 15 uses the same device.)
- `numeric(array, rebuild)` is the entry-by-entry check. `np.ndindex(array.shape)` produces every index of the array, for example `(0, 0)`, `(0, 1)`, and so on. The entry is changed in place, the loss is recomputed, and the entry is restored.
- `loss = lambda: probe(X, W, b)` makes a small function with no arguments that reads the current arrays. `lambda` creates a function in one expression.
- The last two lines compute the wrong product on purpose and print its shape.

What to notice: the three gradients are the hand results, and each agrees with finite differences to a few parts in a billion. The wrong product `X.T @ G` has shape `(3, 2)` where `W` has shape `(2, 3)`: with `D≠H` the mistake is visible in the shape. With `D=H` both shapes would be square and equal, so a shape check could miss wrong numbers.

<!-- run:046-14 -->
```python
import numpy as np

rng = np.random.default_rng(0)
B, D, H = 4, 3, 2
X = rng.normal(size=(B, D))
y = np.array([1.0, 0.0, 1.0, 1.0])
params = {"W": rng.normal(size=(H, D)), "b": rng.normal(size=H),
          "v": rng.normal(size=H), "c": np.array(0.3)}

def forward(p):
    A = X @ p["W"].T + p["b"]
    Hv = np.tanh(A)
    z = Hv @ p["v"] + p["c"]
    loss = np.mean(np.log(1.0 + np.exp(z)) - y * z)
    return loss, (A, Hv, z)

def backward(p, cache):
    A, Hv, z = cache
    delta = (1.0 / (1.0 + np.exp(-z)) - y) / B
    grads = {"v": Hv.T @ delta, "c": delta.sum()}
    upstream_H = np.outer(delta, p["v"])
    G = upstream_H * (1.0 - Hv ** 2)
    grads["W"] = G.T @ X
    grads["b"] = G.sum(axis=0)
    return grads, delta

loss, cache = forward(params)
grads, delta = backward(params, cache)
print("loss:", round(float(loss), 6))
print("shapes: A", cache[0].shape, " z", cache[2].shape, " delta", delta.shape)

step = 1e-6
for name in ["W", "b", "v", "c"]:
    array = params[name]
    numeric = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        saved = array[index].copy()
        array[index] = saved + step
        up = forward(params)[0]
        array[index] = saved - step
        down = forward(params)[0]
        array[index] = saved
        numeric[index] = (up - down) / (2 * step)
    gap = np.max(np.abs(numeric - grads[name]))
    print(f"{name}: gradient shape {np.shape(grads[name])}, largest gap from differences {gap:.1e}")

twice = {name: g / B for name, g in grads.items()}
print("averaging again divides every gradient by B =", B, ": c gradient", round(float(grads["c"]), 6),
      "becomes", round(float(twice["c"]), 6))
```
<!-- out:046-14 -->
```text
loss: 0.67815
shapes: A (4, 2)  z (4,)  delta (4,)
W: gradient shape (2, 3), largest gap from differences 3.5e-11
b: gradient shape (2,), largest gap from differences 6.3e-11
v: gradient shape (2,), largest gap from differences 5.1e-11
c: gradient shape (), largest gap from differences 1.2e-11
averaging again divides every gradient by B = 4 : c gradient -0.012834 becomes -0.003208
```

- `rng.normal(size=(B, D))` draws a `(4, 3)` array of random numbers with the fixed seed 0. `params` is a dictionary of the four parameter arrays; `c` is a 0-dimensional array so that it can be changed in place like the others.
- `forward(p)` computes `A` (shape `(B,H)`), the hidden values `Hv=tanh(A)`, the logits `z` (shape `(B,)`) and the mean loss. It returns the loss and a tuple of the intermediate values, the **cache**.
- `backward(p, cache)` follows the original text's four lines. `delta` contains the `1/B`. `Hv.T @ delta` is `Σ_i δ_i H_ij`. `np.outer(delta, p["v"])` is the `(B,H)` array with entries `δ_i v_j`. `G` multiplies by the `tanh` local derivative `1−H²`, entry by entry. Then the dense-layer formulas.
- The loop checks every parameter entry by central differences of the loss.
- For the 0-dimensional array `c`, `array.shape` is the empty tuple `()`, and `np.ndindex(())` produces exactly one index, the empty tuple `()`. So `array[()]` reads the single number stored in `c`, and `array[()] = ...` writes it. That is how the same loop handles `W` (indices `(0, 0)`, `(0, 1)`, …), `b` and `v` (indices `(0,)`, `(1,)`) and `c` (index `()`).
- `saved = array[index].copy()` stores the entry before it is changed. Snippet 046-13 wrote `saved = array[index]` without `.copy()`, and both work: with a full index, `array[index]` already returns a separate NumPy number (type `float64`), not a view into the array, so changing the array afterwards does not change `saved`. The `.copy()` is a harmless precaution, needed only if the index selected a whole row or block, which returns a view.
- The last lines show what a second averaging would do.

What to notice: every gradient has the shape of its parameter and agrees with finite differences to better than `1e-10`. A second division by `B=4` scales every gradient by one quarter and preserves its direction. With plain gradient descent at the same parameters and a fixed learning rate, the next parameter update is one quarter as large. This snippet measures no training trajectory. It establishes neither a fourfold slowdown in convergence nor that a finite update lowers the loss; that also depends on the update rule and step size. For example, on `L(θ)=θ²/2` from `θ₀=1` with learning rate 1, the correct gradient reaches `θ₁=0`. Dividing the gradient by four gives `θ_t=(3/4)^t`, so even after four updates `θ₄=81/256=0.31640625`.

**Picture.** Look at the top row first. Each rectangle is an array, drawn with its height and width in proportion to its shape and labelled with its name and shape: `X` (B by D), `Wᵀ` (D by H), their product plus `b` giving `A` (B by H). The bottom row shows the backward pass with the same proportions: `G` (the shape of `A`), `Gᵀ X` giving the gradient for `W` (H by D), `G W` giving the gradient for `X` (B by D), and the column sums of `G` giving the gradient for `b`. Under each rectangle of a product is its shape, so the two inner sizes that must agree can be read side by side; a note under the forward product names them. The picture is drawn with `B=4`, `D=3`, `H=2`, three different sizes (as in snippet 046-14), so that arrays with different symbolic shapes have different proportions; in particular `G` (4 by 2) and `Gᵀ` (2 by 4) look different. Conclude: each gradient rectangle has the same proportions as the array it belongs to, and when `B`, `D` and `H` are all different, that requirement alone determines where the transposes go. (With the hand example's `B=H=2`, `G` would be a square and the picture could not tell `Gᵀ X` from `G X`.)

![Rectangles for X, W transpose, A, G and the three gradients, each labelled with its shape, with the forward product on top and the three backward results below](../../figures/046_dense_shapes.png)

**Common mistake.** Three, all silent when shapes happen to match: (1) the transposed product `XᵀG` in place of `GᵀX`; (2) forgetting to sum the bias gradient over the batch, which leaves a `(B,H)` array where `(H)` is needed, and broadcasting may then hide the error in a later update; (3) dividing by `B` twice. The first is shown in snippet 046-13, the third in 046-14. The repair for all three is the same routine: write the shape of every array beside its line, check that each gradient has its parameter's shape, and run a finite-difference check on a case where `B`, `D` and `H` are three different numbers.

**Why a researcher cares.** This layer, with the transpose convention swapped, is the `Linear` module of the main tutorial. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 141 to 155, the weight has shape `(D_in, D_out)` and the forward map is `y = x @ W`, so the three backward lines read `self.grads["W"] += X.T @ dY`, `self.grads["b"] += dY.sum(axis=0)` and `return dy @ self.params["W"].T`. This lesson stores `W` as `(H,D)` and writes `A=XWᵀ`, so its formulas are `GᵀX`, the batch sum, and `GW`: the same three statements with `W` replaced by its transpose. [Chapter 15, section 15.4, part (c)](../../../tutorial/15_backprop_by_hand.md) gives a worked example in that convention, and [Line by line part 8, section 8.10](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) derives `dW`, `db` and `dx` from single entries, as steps 1 to 8 above do. Reading two sources with opposite conventions is routine in research (PyTorch's `nn.Linear` stores its weight as outputs by inputs, like this lesson; the tutorial's NumPy code uses inputs by outputs). The skill is to re-derive from single entries, not to memorise where the transpose goes. The mean-loss factor is in [section 15.9, part (j)](../../../tutorial/15_backprop_by_hand.md): "Softmax + cross-entropy, averaged over counted tokens".

## A one-neuron hand check fixes signs and coordinates

Take x=2, w=1/2, b=−1, v=3, c=0, and target y=1. Then a=wx+b=0, h=tanh(a)=0, z=vh+c=0, and sigmoid(z)=1/2. For this single example, δ=−1/2. Therefore:

```text
∂L/∂w = δ v(1−h²)x = −3
∂L/∂b = δ v(1−h²)  = −3/2
∂L/∂v = δ h         = 0
∂L/∂c = δ           = −1/2.
```

If x is treated as an input variable, its derivative is δv(1−h²)w=−3/4. Training the four parameters does not require updating x. Which leaves an optimizer changes is a modeling decision separate from which derivatives the graph can compute.

### Step by step: the one-neuron check, as a forward table and an adjoint table

This part redoes the section above the way the graph section did: a forward table, then an adjoint table filled one node at a time, then the engine, then a finite-difference check.

**Say it aloud.** "a equals w x plus b; h equals tanh of a; z equals v h plus c; the loss is log of one plus e to the z, minus y z." Read `∂L/∂w = δ v(1−h²)x` as "the derivative of the loss with respect to w is delta, times v, times one minus h squared, times x". By meaning: "follow the one path from `w` to the loss and multiply the local derivatives along it: `x` (from `a=wx+b`), `1−h²` (from `tanh`), `v` (from `z=vh+c`), `δ` (from the loss)."

**How to think about it.**

1. *How many paths lead from each parameter to the loss?* One each in the tables and picture below. They treat the entire binary-cross-entropy loss, with target `y` fixed, as one primitive operation of `z`, whose local derivative is `σ(z)−y`. At that level the graph is a chain with side inputs. Snippet 046-15 expands the loss into `softplus(z)` and `−y·z`, so `z` has two uses. Their contributions add to `σ(z)−y`: the same single edge derivative used by the tables.
2. *Why is it still a useful check?* It fixes signs (is it `σ−y` or `y−σ`?), it fixes which value multiplies which adjoint, and its numbers are exact fractions that you can verify in your head.
3. *What is special about these numbers?* `a=0`, so `h=tanh(0)=0` and `z=0`. Then `σ(0)=1/2`, and the `tanh` local derivative is `1−0²=1`.
4. *What should surprise you?* `∂L/∂v=0` while `∂L/∂w=−3`. A zero derivative for the output weight does not mean the neuron is "dead": the hidden value `h` is zero at this instant, so changing `v` changes nothing, while changing `w` moves `h` away from zero.

**By hand, every step.** Forward table.

| node | operation | value | local derivatives |
|---|---|---|---|
| `x` | input | 2 | |
| `w` | parameter | 1/2 | |
| `b` | parameter | −1 | |
| `v` | parameter | 3 | |
| `c` | parameter | 0 | |
| `a` | `w·x+b` | `(1/2)·2−1 = 0` | `∂a/∂w = x = 2`; `∂a/∂x = w = 1/2`; `∂a/∂b = 1` |
| `h` | `tanh(a)` | `tanh(0) = 0` | `∂h/∂a = 1−h² = 1` |
| `z` | `v·h+c` | `3·0+0 = 0` | `∂z/∂v = h = 0`; `∂z/∂h = v = 3`; `∂z/∂c = 1` |
| `L` | `ln(1+exp(z))−y·z` with `y=1` | `ln(2)−0 ≈ 0.6931` | `∂L/∂z = σ(z)−y = 1/2−1 = −1/2` |

Adjoint table, one node per turn, from the loss backward.

| turn | node visited | it sends | result |
|---|---|---|---|
| start | seed | | `bar_L = 1` |
| 1 | `L`, adjoint 1 | to `z`: `1·(−1/2)` | `bar_z = −1/2` (this is `δ`) |
| 2 | `z`, adjoint −1/2 | to `v`: `(−1/2)·0`; to `h`: `(−1/2)·3`; to `c`: `(−1/2)·1` | `bar_v = 0`; `bar_h = −3/2`; `bar_c = −1/2` |
| 3 | `h`, adjoint −3/2 | to `a`: `(−3/2)·1` | `bar_a = −3/2` |
| 4 | `a`, adjoint −3/2 | to `w`: `(−3/2)·2`; to `x`: `(−3/2)·(1/2)`; to `b`: `(−3/2)·1` | `bar_w = −3`; `bar_x = −3/4`; `bar_b = −3/2` |

The four parameter derivatives are `−3`, `−3/2`, `0`, `−1/2` for `w`, `b`, `v`, `c`, and the input derivative is `−3/4`: the numbers in the original text.

Check by a different route: one derivative from a difference quotient by hand. Increase `c` by a small `t`: then `z=t`, and the loss is `ln(1+eᵗ)−t`. For small `t`, `eᵗ≈1+t`, so `ln(2+t) = ln(2)+ln(1+t/2) ≈ ln(2)+t/2`, and the loss is about `ln(2)+t/2−t = ln(2)−t/2`. The slope is `−1/2`. It matches `bar_c`.

What the signs say: every nonzero parameter derivative is negative, so a sufficiently small increase in `w`, `b` or `c`, with the other parameters fixed, lowers the loss. That is sensible: the target is `y=1`, the model's probability is `σ(0)=1/2`, and raising the logit `z` raises the probability toward the target.

**In Python, line by line.** The engine with one more operation, `softplus` (the function `ln(1+exp(z))`, whose local derivative is `sigmoid(z)`), run on the neuron and checked.

<!-- run:046-15 -->
```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),))

    def softplus(self):
        sigmoid = 1.0 / (1.0 + math.exp(-self.data))
        return Value(math.log(1.0 + math.exp(self.data)), ((self, sigmoid),))

def backward(output, seed=1.0):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    for node in order:
        node.grad = 0.0
    output.grad = seed
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative

def neuron_loss(x, w, b, v, c, y):
    a = w * x + b
    h = a.tanh()
    z = v * h + c
    return z.softplus() + Value(-1.0) * (y * z)

numbers = {"x": 2.0, "w": 0.5, "b": -1.0, "v": 3.0, "c": 0.0, "y": 1.0}
nodes = {name: Value(number) for name, number in numbers.items()}
loss = neuron_loss(**nodes)
backward(loss)
print("loss:", round(loss.data, 6), " ln 2 =", round(math.log(2.0), 6))

step = 1e-6
print("name  engine    differences")
for name in ["w", "b", "v", "c", "x"]:
    up = dict(numbers)
    down = dict(numbers)
    up[name] += step
    down[name] -= step
    f_up = neuron_loss(**{k: Value(n) for k, n in up.items()}).data
    f_down = neuron_loss(**{k: Value(n) for k, n in down.items()}).data
    print(f"{name:4s}  {nodes[name].grad:7.4f}   {(f_up - f_down) / (2 * step):7.4f}")

rate = 0.1
moved = dict(numbers)
flipped = dict(numbers)
for name in ["w", "b", "v", "c"]:
    moved[name] -= rate * nodes[name].grad
    flipped[name] += rate * nodes[name].grad
print("loss after one step against the gradient:", round(neuron_loss(**{k: Value(n) for k, n in moved.items()}).data, 6))
print("loss after one step with the sign flipped:", round(neuron_loss(**{k: Value(n) for k, n in flipped.items()}).data, 6))
```
<!-- out:046-15 -->
```text
loss: 0.693147  ln 2 = 0.693147
name  engine    differences
w     -3.0000   -3.0000
b     -1.5000   -1.5000
v      0.0000    0.0000
c     -0.5000   -0.5000
x     -0.7500   -0.7500
loss after one step against the gradient: 0.132344
loss after one step with the sign flipped: 2.087791
```

- The class is the engine's `Value` with `softplus` added. `softplus` computes the sigmoid once and stores it as the local derivative; this is step 2 of the mean-loss derivation, `d/dz ln(1+exp(z)) = σ(z)`.
- `backward` is the engine's sweep with the ordering function inside it.
- `neuron_loss(x, w, b, v, c, y)` builds the graph. The loss `ln(1+exp(z))−y·z` is written as `z.softplus() + Value(-1.0) * (y * z)`, because the engine has `+` and `*` and no subtraction. The value `z` is used twice here (by `softplus` and by `y * z`), so the engine adds two contributions into `bar_z`: `σ(z)` and `−y`. Their sum is `σ(z)−y`.
- `nodes = {name: Value(number) for ...}` wraps every number. `neuron_loss(**nodes)` passes the dictionary's entries as named arguments.
- The loop compares each engine gradient with a central difference.
- The last block takes one step of size `0.1` against the gradient and one step with the sign flipped.

What to notice: the loss is `ln 2`. The engine prints `−3`, `−1.5`, `0`, `−0.5` and `−0.75`, the hand values, and the differences agree. One step against the gradient lowers the loss below `ln 2 ≈ 0.6931`; the same step with the sign flipped raises it. A sign error in `δ` (writing `y−σ(z)`) is exactly that flip, and it turns gradient descent into ascent.

**Picture.** This picture uses the table's grouped loss operation: the edge from `z` to `L` already combines the two contributions `σ(z)` and `−y`. Look along the chain from left to right. Each node shows its name and forward value; each arrow shows its local derivative in a box. The parameters `w`, `b`, `v`, `c` and the input `x` enter from below as side inputs. Inside each node, on a second line marked `bar`, is its adjoint. Now read from right to left: start at `bar_L=1`, and at every arrow multiply by the number in its box. Conclude: each parameter's derivative is the product of the boxes on its one path to the loss. The arrow from `v` carries the box `h=0`, which is why `bar_v=0` although the adjoint arriving at `z` is not zero.

![A chain of nodes a, h, z, L with side inputs x, w, b, v, c; each arrow labelled with a local derivative and each node with its forward value and its adjoint](../../figures/046_neuron_graph.png)

**Common mistake.** Reading `∂L/∂v=0` as "this weight does not matter" or "the gradient has vanished". The zero comes from `h=0` at this one input, not from the structure of the network. Change the bias to `b=0` (so `a=1`, `h=tanh(1)≈0.76`) and `∂L/∂v` is no longer zero. To notice the difference between a structural zero and an accidental one, perturb the inputs and recompute. The other classic slip here is treating `x` as a parameter: the graph can compute `∂L/∂x=−3/4`, and an optimiser should update only `w`, `b`, `v`, `c`. Which values receive updates is a modelling decision; which derivatives exist is a property of the graph.

**Why a researcher cares.** A hand check on a network small enough to hold in your head is the first test of any new backward pass. [Line by line part 8, section 8.7](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) sets up "the tiny numbers this lesson differentiates" for the same purpose, and [section 8.13](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md) derives the softmax version of this section's `σ(z)−y`: the gradient of cross-entropy after softmax is `p−y`, prediction minus target. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), `SoftmaxCrossEntropy.backward` (line 374) returns that difference divided by the number of counted tokens: the `δ` of this lesson with more than two classes. Sign and scale errors at this one line corrupt every gradient in the model, since every other adjoint is a multiple of it.

## Mental model

Forward evaluation records local dependencies and values. Reverse evaluation distributes a chosen output sensitivity through those same dependencies, adding every contribution at shared values. The graph organizes repeated chain-rule work; it does not discover whether the chosen objective, data, or model is scientifically appropriate.

## Speaking the language

Say “Jacobian-vector product,” “output sensitivity,” “transpose action,” “reverse topological order,” “shared dependency,” and “accumulate contributions.” Read `J_Fᵀ bar_z` with its shapes. A backward pass computes sensitivities; an optimizer later uses them to choose parameter changes.

## Translation practice

“This parameter influences the loss along three paths” becomes a sum of three chain-rule contributions. “Differentiate the mean loss” includes its denominator in the scalar objective. Repair “the last gradient contribution replaces the old one”: independent downstream uses add. Repair “backpropagation trains the model”: backpropagation supplies derivatives, while an update rule and training protocol govern learning.

## Exercises

1. Compose an n→m map with an m→p map. Give the Jacobian shapes and correct multiplication order.
2. For g(x,y)=(x+y,xy) and f(u,v)=u²+3v, derive the composition's gradient at (1,2) directly and by reverse propagation.
3. Compute the same composition's directional derivative along (1,−1).
4. For the shared graph q=x²,r=3q,s=q+x,L=r+s, derive dL/dx for arbitrary x and evaluate at x=2.
5. What happens to that gradient if the scalar backward seed is −2? Does the forward value change?
6. Why must a backward implementation retain both parent occurrences in x×x?
7. For X=[[1,2],[3,4]], W=[[2,0],[1,−1]], and upstream G=[[1,−1],[2,3]], compute gradients for W, X, and the shared bias.
8. Three per-example gradients are two, four, and six. What is the mean-loss gradient? What error results from averaging it again?
9. State the four parameter derivatives in the one-neuron example and identify which zero derivative follows from the hidden value being zero.
10. Why is a scalar reverse pass attractive when there are a million input parameters but only one scalar objective? State a memory cost that this observation does not eliminate.

## Worked solutions

1. J_g is m-by-n, J_f is p-by-m, and J_{f∘g}=J_f J_g is p-by-n. The derivative of f is evaluated at g's output.
2. Direct differentiation of `(x+y)²+3xy` gives `(2(x+y)+3y,2(x+y)+3x)`, hence (12,9). Reverse propagation starts with intermediate gradient (6,3), then multiplies by [[1,2],[1,1]] to obtain the same result.
3. `(12,9)·(1,−1)=3`. The direction is not unit length; this is change per unit of the path parameter, not per unit Euclidean distance.
4. L=4x²+x, so dL/dx=8x+1, giving seventeen. Both uses of q and both occurrences of x in q contribute.
5. It becomes −34. The backward seed scales the requested sensitivity; the stored forward value remains eighteen.
6. The product rule has one contribution for each argument position. At the shared value they add to 2x; retaining only one would usually give x.
7. `GᵀX=[[7,10],[8,10]]`; `GW=[[1,1],[7,−3]]`; the bias gradient is the batch sum (3,2). G already denotes the derivative of the specified scalar objective, so no extra averaging is implied.
8. The mean is four. Averaging again gives 4/3, a gradient scaled incorrectly for that objective.
9. In order w,b,v,c: −3,−3/2,0,−1/2. The output-weight derivative is zero because it multiplies h=0; the hidden-weight derivative is not zero because tanh has derivative one at zero.
10. One reverse pass gathers the scalar objective's derivatives with respect to every parameter, whereas separate input-direction passes would require many seeds for a full gradient. Saved intermediates and graph edges still consume memory; large primitive operations still have their own costs.

## Checkpoint

Derive a small shared graph on paper, write its forward values and every local derivative, then perform a reverse traversal without overwriting contributions. Check it with a direct symbolic derivative and a numerical perturbation. Finally derive the shapes and batch reductions for a dense layer. Continue to the [scalar automatic-differentiation laboratory](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md) to inspect a reusable implementation.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you read, write or debug a derivative of a composed computation.

1. **What is the scalar being differentiated, and with respect to what?** Name the output (the loss, with its averaging) and the inputs (the parameters). Every adjoint is a derivative of that one scalar.
2. **What is the graph?** List the values in the order they are computed. For each, its parents and the local derivative of each use.
3. **Which values are used more than once?** Each use is an edge. Those are the places where contributions must add: residual connections, shared weights, a value read by two later operations, broadcasting.
4. **What are the shapes?** Each Jacobian is outputs by inputs. Each adjoint has the shape of its value. Say every product with its shapes before computing it.
5. **At which values is each local derivative evaluated?** At the stored forward values of that operation's inputs. Not at the network's input, not at values from a different forward pass.
6. **Forward or reverse?** Count inputs and outputs, then name the seed. A forward pass with coordinate unit seed `e_j` gives column `j` of the Jacobian; a reverse pass with output coordinate unit seed `e_i` gives row `i` (transposed for column gradients). General seeds give weighted combinations of columns or rows.
7. **Is the sweep in reverse topological order, from fresh zero accumulators, with the intended seed?**
8. **Has it been checked?** Against central differences in 64-bit floats, on a small case with unequal sizes, and against a hand calculation on a case with at least one shared value.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The plan "forward left to right, backward right to left".** [Chapter 15, section 15.1](../../../tutorial/15_backprop_by_hand.md): each module's `backward(dout)` receives `∂L/∂out`, returns `∂L/∂x` and adds `∂L/∂W` into its gradient store.
- **Accumulate with `+=`, and zero before each sweep.** [Chapter 15, section 15.2](../../../tutorial/15_backprop_by_hand.md) states both as rules; [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) has `zero_grad` at line 57 and `self.grads["W"] += X.T @ dY` at line 152.
- **Reverse order over modules.** The same file, line 413: `DecoderOnlyTransformer.backward` calls the final layer norm's `backward`, then `for blk in reversed(self.blocks)`, then the positional encoding, then the embedding: the reverse of `forward` at line 401.
- **A shared value: the residual connection.** Lines 342 and 344 (`dh = dy + ...`, `return dh + ...`), and [Chapter 15, section 15.8, part (i)](../../../tutorial/15_backprop_by_hand.md).
- **A shared parameter: tied embedding and output weights.** Line 418: `self.embed.grads["W"] += ...`, commented "second gradient contribution to E (the first comes from the lookup)".
- **A transposed-Jacobian product without the Jacobian.** Line 155 (`dy @ self.params["W"].T`) and line 217 (softmax).
- **The seed and the mean.** Line 374: `SoftmaxCrossEntropy.backward(self, dloss=1.0)`; the default seed is 1, and the division by the number of counted tokens happens once, at line 377.
- **The chain rule on a three-node scalar graph.** [Line by line part 8, section 8.3](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md); across three modules in [section 8.12](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).
- **A reusable scalar engine in this course.** The [scalar automatic-differentiation laboratory](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md).

### A small investigation

**Question.** The derivative is a sum over paths. How many paths can there be, and does the reverse sweep's work grow with the number of paths or with the number of edges?

**Prediction, written before running.** Take the chain `y₀=x`, `y₁=y₀·y₀`, `y₂=y₁·y₁`, …, `y_n=y_{n−1}·y_{n−1}`. Every node is used twice by the next one, so there are two edges between consecutive nodes. A path from `x` to `y_n` picks one of two edges at each of `n` levels: `2ⁿ` paths. The graph has `2n` edges. Prediction: the number of paths doubles with every level; a program that lists paths does work proportional to `2ⁿ`; the reverse sweep does exactly `2n` edge updates; both give the same derivative. With `x=1` every value is 1 and every local derivative is 1, so every path's product is 1 and the derivative should equal the number of paths, `2ⁿ`.

**Method.** Build the chain with the engine. Count paths by walking every one of them and adding its product. Count edge updates in the sweep. Compare the two derivatives.

**Criterion, decided before running.** The prediction is supported if, for every `n` tried, the path count is `2ⁿ`, the sweep's edge count is `2n`, and the two derivatives are equal.

<!-- run:046-16 -->
```python
class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

def backward(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    output.grad = 1.0
    edge_updates = 0
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative
            edge_updates += 1
    return edge_updates

def walk_paths(node, product, tally):
    if not node.parents:
        tally[0] += 1
        tally[1] += product
        return
    for parent, local_derivative in node.parents:
        walk_paths(parent, product * local_derivative, tally)

print(" n   paths walked   derivative by paths   edge updates in the sweep   derivative by the sweep")
for n in [1, 2, 4, 8, 12, 16, 20]:
    x = Value(1.0)
    y = x
    for _ in range(n):
        y = y * y
    tally = [0, 0.0]
    walk_paths(y, 1.0, tally)
    edges = backward(y)
    print(f"{n:2d}   {tally[0]:12d}   {tally[1]:19.1f}   {edges:25d}   {x.grad:23.1f}")
```
<!-- out:046-16 -->
```text
 n   paths walked   derivative by paths   edge updates in the sweep   derivative by the sweep
 1              2                   2.0                           2                       2.0
 2              4                   4.0                           4                       4.0
 4             16                  16.0                           8                      16.0
 8            256                 256.0                          16                     256.0
12           4096                4096.0                          24                    4096.0
16          65536               65536.0                          32                   65536.0
20        1048576             1048576.0                          40                 1048576.0
```

**Result.** For every `n` the path count is `2ⁿ` (1,048,576 at `n=20`), the sweep performed `2n` edge updates (40 at `n=20`), and the two derivatives are equal. The prediction is supported. Forty multiply-and-add steps did the work of more than a million path products, because the adjoint of each node already holds the total over all paths from that node to the output, and it is computed once.

**What would have changed my mind.** A sweep whose edge count exceeded `2n` would show that the implementation or its counter did more updates than this graph requires. Revisiting nodes is one possible cause. Disagreeing derivatives would show a problem in at least one calculation, but would not identify the cause: check local derivatives, repeated edges, accumulation, visiting order, seeds and rounding. Problem 3 below demonstrates a wrong visiting order; snippet 046-07 demonstrates lost contributions with a valid order. At one doubling level with `x=1`, dropping one repeated edge gives 1 instead of `1+1=2`, even if the output is visited before the input.

A caution on scope: with `x=1`, every value and derivative in the tested depths is exactly representable. For `|x|>1`, the exact values `y_k = x^(2ᵏ)` grow, but the depth at which repeated float multiplication overflows depends on `x`. With `x=2`, the mathematical value `y₁₀ = 2^1024` is too large and the multiplication returns `inf`. With `x=1.000001`, the float computation still gives `y₂₀≈2.853583223` (nine decimal places) and first reaches `inf` at depth 30. For `0<|x|<1`, the values shrink instead; with `x=0.5` the float computation first reaches `0.0` at depth 11. For `x=0` every value after `y₀` is 0, and for `x=−1` every value after `y₀` is 1. The path-count experiment at `x=1` does not test these numerical-range limits.

### Say it in one minute

"The derivative of a composition is the product of the Jacobians of its parts, the last function's Jacobian on the left, each evaluated at the value that reached that function in the forward pass. There are two cheap ways to use that product without forming it. Push an input direction through from the right: a Jacobian-vector product. That is forward mode; one pass tells you how every output responds to one input direction. Or pull an output sensitivity through from the left, which in column form is multiplying by transposed Jacobians. That is reverse mode; a seed of 1 at one output and 0 elsewhere tells you how that output responds to every input. A general seed gives the gradient of a weighted sum of outputs. On a graph, reverse mode is one rule: visit nodes in reverse topological order, and at each node send its adjoint times the local derivative to each parent, adding. Adding matters because a value used several times affects the output along several paths; the true derivative is the sum over all paths of the product of local derivatives, and the sweep computes that sum with one multiply-and-add per edge. So a scalar loss with a million parameters costs about two or three evaluations to differentiate by reverse mode, where forward mode or finite differences would cost about a million. The price is memory: every intermediate value is kept until the sweep has used it. Backpropagation is reverse mode applied to a network's loss; it supplies derivatives, and an optimiser decides what to do with them."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Let `g(x,y)=(x², xy, y)` and `f(u,v,w)=u+vw`. Find the gradient of `f∘g` at `(2,1)` by the chain rule, saying every shape, and check it directly.

**Solution.**

1. Shapes: `g:ℝ²→ℝ³`, so `J_g` is 3-by-2. `f:ℝ³→ℝ`, so `J_f` is 1-by-3. The product `J_f J_g` is `(1×3)(3×2)=1×2`.
2. Intermediate point: `g(2,1)=(4,2,1)`.
3. `J_g(x,y)=[[2x,0],[y,x],[0,1]]`. At `(2,1)`: `[[4,0],[1,2],[0,1]]`.
4. `J_f(u,v,w)=[1, w, v]`. At `(4,2,1)`: `[1, 1, 2]`. (Evaluated at the intermediate point.)
5. Product: first entry `1·4+1·1+2·0 = 5`; second entry `1·0+1·2+2·1 = 4`. So the gradient is `(5,4)`.
6. Direct check: `f(g(x,y)) = x²+(xy)(y) = x²+xy²`. `∂/∂x = 2x+y² = 4+1 = 5`. `∂/∂y = 2xy = 4`. It agrees.

### Problem 2 (by hand: reverse mode with two shared values)

For `a=xy`, `b=a+x`, `L=ab` at `x=2`, `y=3`: make the forward table and the adjoint table, find `∂L/∂x` and `∂L/∂y`, and list the paths from `x` to `L`.

**Solution.** Forward table.

| node | operation | value | local derivatives |
|---|---|---|---|
| `x` | input | 2 | |
| `y` | input | 3 | |
| `a` | `x·y` | 6 | `∂a/∂x = y = 3`; `∂a/∂y = x = 2` |
| `b` | `a+x` | 8 | `∂b/∂a = 1`; `∂b/∂x = 1` |
| `L` | `a·b` | 48 | `∂L/∂a = b = 8`; `∂L/∂b = a = 6` |

Adjoint table. A reverse topological order is `L`, `b`, `a`, then the inputs. (`b` must come before `a`, because `b` is a child of `a`.)

| turn | node visited | it sends | `bar_x` | `bar_y` | `bar_a` | `bar_b` |
|---|---|---|---|---|---|---|
| start | seed `bar_L=1` | | 0 | 0 | 0 | 0 |
| 1 | `L=a·b`, adjoint 1 | to `a`: `1·8`; to `b`: `1·6` | 0 | 0 | 8 | 6 |
| 2 | `b=a+x`, adjoint 6 | to `a`: `6·1`; to `x`: `6·1` | 6 | 0 | `8+6=14` | 6 |
| 3 | `a=x·y`, adjoint 14 | to `x`: `14·3=42`; to `y`: `14·2=28` | `6+42=48` | 28 | 14 | 6 |

So `∂L/∂x=48` and `∂L/∂y=28`.

Paths from `x` to `L`: `x→a→L` with product `3·8=24`; `x→a→b→L` with product `3·1·6=18`; `x→b→L` with product `1·6=6`. Sum `24+18+6=48`. It matches.

Direct check: `L = xy(xy+x) = x²y²+x²y`. `∂L/∂x = 2xy²+2xy = 36+12 = 48`. `∂L/∂y = 2x²y+x² = 24+4 = 28`. Both agree.

### Problem 3 (find and repair the error)

A colleague writes a recursive backward pass: "send to each parent, and recurse into a parent the first time it is reached". On the lesson's graph it prints 13 where the answer is 17. Find the error and repair it.

<!-- run:046-17 -->
```python
class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

def build():
    x = Value(2.0)
    q = x * x
    r = Value(3.0) * q
    s = q + x
    return x, r + s

def backward_buggy(output):
    visited = set()

    def send(node):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative
            if id(parent) not in visited:
                visited.add(id(parent))
                send(parent)

    output.grad = 1.0
    send(output)

def backward_repaired(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    output.grad = 1.0
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative

x, L = build()
backward_buggy(L)
print("buggy:   dL/dx =", x.grad)
x, L = build()
backward_repaired(L)
print("repaired: dL/dx =", x.grad)
```
<!-- out:046-17 -->
```text
buggy:   dL/dx = 13.0
repaired: dL/dx = 17.0
```

**Solution.** The buggy version sends from a node the moment the node is first reached, before all of that node's children have contributed. Trace it. `L` sends 1 to `r` and recurses into `r`. `r` sends `1·3=3` to `q` and recurses into `q`. Now `q` sends with adjoint 3, although its other child `s` has not reported: `3·2+3·2=12` goes to `x`. Back at `L`, 1 goes to `s`; `s` sends 1 to `q` (making `bar_q=4`, which is correct but is never sent on, since `q` was already visited) and 1 to `x`. Total `12+1=13`. The missing 4 is the contribution of the paths `x→q→s→L`, two paths of product 2. The error is the order, the same as the wrong order in snippet 046-08. The repair: first list the nodes in topological order, then sweep the list backward, so that a node sends only after every child has sent. Removing the `visited` test alone does not repair it: it gives 29, not 17. Trace it: through `r`, `q` gets 3 and sends `3·2+3·2=12` to `x`; through `s`, `q` gets 1 more, so `q.grad=4`, and `send(q)` runs again with the whole accumulated 4, sending `4·2+4·2=16`; `s` sends 1 to `x`. Total `12+16+1=29`: the 3 from `r` was sent twice. To get 17 by walking every path separately, `send` must carry the single path's product as an argument (`send(parent, contribution)`) instead of reading the accumulated `node.grad`. That version gives 17, at a cost that grows with the number of paths; the investigation above shows why that is not acceptable.

### Problem 4 (explain aloud)

Explain to a colleague, in about a minute and without writing, what the difference is between a Jacobian-vector product and a vector-Jacobian product, and why training uses the second.

**Model answer.** "Take a function with n inputs and m outputs; its Jacobian is m by n. A Jacobian-vector product multiplies the Jacobian by an n-vector on its right. The vector is a direction in input space, and the result is how each of the m outputs changes along it. You compute it by running the program forward, carrying each value's rate of change beside it. One pass, one input direction, all outputs: column j of the Jacobian if the seed is the coordinate unit vector e_j, with 1 at input j and 0 elsewhere. General seeds give weighted sums of columns. A vector-Jacobian product multiplies by an m-vector on the left; in column form, the transposed Jacobian times that vector. The vector is a weighting of the outputs, and the result is the gradient of that weighted output with respect to all n inputs. You compute it by running the program forward once, storing the values, and then sweeping backward. A seed with 1 at output i and 0 elsewhere gives row i of the Jacobian (transposed in column form); a general seed gives a weighted sum of rows. Training has one output, the loss, and millions of inputs, the parameters. The Jacobian is one row, millions of entries long. A single vector-Jacobian product with the seed one gives that whole row. Getting it by Jacobian-vector products would take one pass per parameter."

### Problem 5 (coding)

Compute the full Jacobian of `F(x,y)=(x²+y, xy, x−2y)` at `(2,3)` (the map of lesson 045) in two ways: with forward mode, one coordinate unit seed per input, filling columns; and with the reverse-mode engine, seed 1 at one output at a time, filling rows. Count the passes.

<!-- run:046-18 -->
```python
class Dual:
    def __init__(self, data, dot=0.0):
        self.data = data
        self.dot = dot

    def __add__(self, other):
        return Dual(self.data + other.data, self.dot + other.dot)

    def __mul__(self, other):
        return Dual(self.data * other.data, self.dot * other.data + self.data * other.dot)

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

def backward(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    for node in order:
        node.grad = 0.0
    output.grad = 1.0
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative

def F(x, y, number):
    return [x * x + y, x * y, x + number(-2.0) * y]

columns = []
for seed in [(1.0, 0.0), (0.0, 1.0)]:
    outputs = F(Dual(2.0, seed[0]), Dual(3.0, seed[1]), Dual)
    columns.append([out.dot for out in outputs])
by_columns = [[columns[j][i] for j in range(2)] for i in range(3)]
print("forward mode,", len(columns), "passes (one per input), each fills a column:")
for row in by_columns:
    print("  ", row)

x, y = Value(2.0), Value(3.0)
outputs = F(x, y, Value)
by_rows = []
for out in outputs:
    x.grad = y.grad = 0.0
    backward(out)
    by_rows.append([x.grad, y.grad])
print("reverse mode,", len(by_rows), "passes (one per output), each fills a row:")
for row in by_rows:
    print("  ", row)
print("same Jacobian:", by_columns == by_rows)

p, q = Value(2.0), Value(3.0)
stale = []
for out in [p * q, p * p]:
    backward(out)
    stale.append([p.grad, q.grad])
print("G = (xy, x^2) without resetting the inputs:", stale, " true:", [[3.0, 2.0], [4.0, 0.0]])
```
<!-- out:046-18 -->
```text
forward mode, 2 passes (one per input), each fills a column:
   [4.0, 1.0]
   [3.0, 2.0]
   [1.0, -2.0]
reverse mode, 3 passes (one per output), each fills a row:
   [4.0, 1.0]
   [3.0, 2.0]
   [1.0, -2.0]
same Jacobian: True
G = (xy, x^2) without resetting the inputs: [[3.0, 2.0], [4.0, 2.0]]  true: [[3.0, 2.0], [4.0, 0.0]]
```

**Solution.** `F(x, y, number)` is written once and works for both number types; `number(-2.0)` wraps the constant in whichever type is in use, and `x + number(-2.0) * y` is `x−2y` without a subtraction operator. In forward mode, the seed `(1,0)` makes every output's `.dot` its partial derivative with respect to `x`: the first column `(4,3,1)`. The seed `(0,1)` gives the second column `(1,2,−2)`. Two passes. In reverse mode the graph is built once and `backward` is called once per output; each call zeroes the accumulators of the nodes in its order (the output and its ancestors only), seeds one output with 1 and leaves in `x.grad` and `y.grad` that output's row. Three passes. The line `x.grad = y.grad = 0.0` before each call is needed because `backward` resets only the ancestors of the output it is given. An input that a later output does not depend on is not an ancestor of it, so its accumulator would keep the number left by the previous call. For this `F` every output depends on both inputs, so the line changes nothing here; the last printed line shows a map where it matters. For `G(x,y) = (xy, x²)` the second output does not depend on `y`, so `q.grad` (the snippet's names are `p` for `x` and `q` for `y`) keeps the `2.0` from the first call, and the second row comes out as `[4.0, 2.0]` instead of `[4.0, 0.0]`. Both print `[[4,1],[3,2],[1,−2]]`, the Jacobian of lesson 045. With 2 inputs and 3 outputs forward mode needs fewer passes. With one output and many inputs the count reverses.

### Problem 6 (connects to machine learning)

A residual block computes `y = x + f(x)`. (a) By hand, for the scalar block `y = x + w·x` followed by `L=y²` at `x=3`, `w=2`: find `∂L/∂x` and `∂L/∂w` with an adjoint table and check them. (b) In Python, stack 20 blocks `x ← tanh(w·x)` without the residual and 20 blocks `x ← x + tanh(w·x)` with it, with `w=0.5` in every block and input `0.3`, and compare the derivative of the final value with respect to the input.

**Solution.** (a) The graph: `m = w·x`, `y = x + m`, `L = y·y`. The input `x` is used twice: by `m` and by `y`.

| node | operation | value | local derivatives |
|---|---|---|---|
| `m` | `w·x` | `2·3 = 6` | `∂m/∂w = x = 3`; `∂m/∂x = w = 2` |
| `y` | `x+m` | `3+6 = 9` | `∂y/∂x = 1`; `∂y/∂m = 1` |
| `L` | `y·y` | 81 | two edges from `y`, each `y = 9` |

| turn | node visited | it sends | result |
|---|---|---|---|
| 1 | `L`, adjoint 1 | to `y`: `1·9` and `1·9` | `bar_y = 18` |
| 2 | `y`, adjoint 18 | to `x`: `18·1`; to `m`: `18·1` | `bar_x = 18` (so far); `bar_m = 18` |
| 3 | `m`, adjoint 18 | to `w`: `18·3`; to `x`: `18·2` | `bar_w = 54`; `bar_x = 18+36 = 54` |

Check: `L=(x+wx)²=x²(1+w)²`. `∂L/∂x = 2x(1+w)² = 2·3·9 = 54`. `∂L/∂w = 2x²(1+w) = 2·9·3 = 54`. Both agree. The 18 that `x` received at turn 2 came straight from `y` through the edge with local derivative 1. Whatever the branch `f` does, that contribution arrives undiminished. Chapter 15 calls this the residual highway.

<!-- run:046-19 -->
```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents

    def __add__(self, other):
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1.0 - t * t),))

def backward(output):
    order = []
    seen = set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent, _ in node.parents:
            visit(parent)
        order.append(node)

    visit(output)
    output.grad = 1.0
    for node in reversed(order):
        for parent, local_derivative in node.parents:
            parent.grad += node.grad * local_derivative

def stack(start, depth, residual):
    x = Value(start)
    h = x
    for _ in range(depth):
        branch = (Value(0.5) * h).tanh()
        h = h + branch if residual else branch
    return x, h

print("depth  d(final)/d(input) plain   d(final)/d(input) residual")
for depth in [1, 5, 10, 20]:
    x_plain, out_plain = stack(0.3, depth, residual=False)
    backward(out_plain)
    x_res, out_res = stack(0.3, depth, residual=True)
    backward(out_res)
    print(f"{depth:5d}  {x_plain.grad:23.3e}   {x_res.grad:26.3e}")

step = 1e-6
numeric = (stack(0.3 + step, 20, True)[1].data - stack(0.3 - step, 20, True)[1].data) / (2 * step)
x_res, out_res = stack(0.3, 20, residual=True)
backward(out_res)
print("check at depth 20, residual: engine", round(x_res.grad, 6), " differences", round(numeric, 6))
```
<!-- out:046-19 -->
```text
depth  d(final)/d(input) plain   d(final)/d(input) residual
    1                4.889e-01                    1.489e+00
    5                3.033e-02                    5.801e+00
   10                9.479e-04                    8.221e+00
   20                9.257e-07                    8.254e+00
check at depth 20, residual: engine 8.253919  differences 8.253919
```

(b) In the plain stack each block multiplies the derivative by `w·(1−tanh²)`, a number below `0.5`, so after 20 blocks the derivative with respect to the input is below `0.5²⁰`, which is about `9.5e-7`: the printed value at depth 20 is `9.257e-07`, under one in a million. In the residual stack each block multiplies by `1 + w·(1−tanh²)`. Here `w = 0.5 > 0` and `1−tanh² > 0`, so the factor is greater than 1 and the derivative does not shrink. (For a negative weight the factor can be below 1, zero or negative: `w = −1` at `h = 0` gives `1 + (−1)·1 = 0`. The residual route guarantees the direct contribution 1, not that the total is at least 1.) here it grows and then levels off as the values saturate `tanh`. The last line confirms the engine's value against central differences. This is the mechanism named in [Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md) under "Where gradients vanish or explode": "a copy of $dy$ passes straight through". In the engine it is nothing more than the accumulation rule applied to a value with two uses.

### Problem 7 (hard: a proof about the doubling chain)

For the chain `y₀=x`, `y_{k+1}=y_k·y_k` (`k=0,…,n−1`), prove by the reverse sweep that `dy_n/dx = 2ⁿ·x^(2ⁿ−1)`, and state the adjoint of every node.

**Solution.**

1. Forward values: `y₁=x²`, `y₂=x⁴`, and in general `y_k = x^(2ᵏ)`. (Induction: `y_{k+1} = y_k² = (x^(2ᵏ))² = x^(2·2ᵏ) = x^(2^(k+1))`, by the power-of-a-power rule.)
2. Each node `y_k` with `k<n` has exactly one child, `y_{k+1}`, through two edges, each with local derivative `y_k`.
3. Seed: `bar_{y_n}=1`.
4. Sweep rule at `y_{k+1}`: it sends `bar_{y_{k+1}}·y_k` along each of the two edges. So `bar_{y_k} = 2·y_k·bar_{y_{k+1}}`.
5. Claim: `bar_{y_k} = 2^(n−k)·y_k·y_{k+1}·…·y_{n−1}` (an empty product, equal to 1, when `k=n`).
6. Proof of the claim by induction downward on `k`. For `k=n` it reads `bar_{y_n}=1`: true by step 3. If it holds for `k+1`, then by step 4, `bar_{y_k} = 2y_k·2^(n−k−1)·y_{k+1}·…·y_{n−1} = 2^(n−k)·y_k·y_{k+1}·…·y_{n−1}`. True for `k`.
7. At `k=0`: `bar_x = 2ⁿ·y₀·y₁·…·y_{n−1} = 2ⁿ·x^(1+2+4+…+2^(n−1))`. (Step 1, and adding exponents.)
8. The exponent is a geometric sum (lesson 015): `1+2+…+2^(n−1) = 2ⁿ−1`.
9. So `dy_n/dx = 2ⁿ·x^(2ⁿ−1)`.

Check by a different route: `y_n = x^(2ⁿ)`, and the power rule gives `2ⁿ·x^(2ⁿ−1)` directly. At `x=1` this is `2ⁿ`, the number of paths, as the investigation printed. The factor `2ⁿ` in step 7 (step 6's `2^(n−k)` at `k=0`) is the path count appearing in the algebra: each level doubles the adjoint because each level has two edges.

## Notebook

The companion notebook is [pq046_multivariable_chain_rule_and_reverse_mode.ipynb](../../../notebooks/prereq_steps/pq046_multivariable_chain_rule_and_reverse_mode.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the input point of a chain, an input direction, an output sensitivity, the input of the hand graph, the visiting order of the sweep, the seed, the sizes of the dense layer and the numbers of the one-neuron check. The notebook draws this lesson's figures live, builds the engine in the same three stages, adds a plot of forward-mode against reverse-mode operation counts that you can extend, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq046_multivariable_chain_rule_and_reverse_mode.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, "Automatic differentiation in machine learning: a survey", arXiv:1502.05767 (submitted 20 February 2015, last revised 5 February 2018), abstract at <https://arxiv.org/abs/1502.05767>, full text read at <https://ar5iv.labs.arxiv.org/html/1502.05767>, accessed 2026-12-08. States that the full Jacobian of a map from `n` inputs to `m` outputs takes `n` forward-mode evaluations; that for a scalar function "only one application of the reverse mode is sufficient to compute the full gradient"; that the cost of a reverse pass is a constant multiple of the function's operation count, with the constant "guaranteed to be c<6" and typically about 2 to 3; that the price is "increased storage requirements growing (in the worst case) in proportion to the number of operations"; and that "the backpropagation algorithm is only a special case of AD". It also uses the words tangent (forward mode) and adjoint (reverse mode) as this lesson does. Used in the step-by-step parts on forward products, reverse products and counting the work.
2. Christopher Olah, "Calculus on Computational Graphs: Backpropagation", colah's blog, posted 31 August 2015, <https://colah.github.io/posts/2015-08-Backprop/>, accessed 2026-12-08. States the path rule ("sum over all possible paths from one node to the other, multiplying the derivatives on each edge of the path together"), and the contrast "Forward-mode differentiation tracks how one input affects every node. Reverse-mode differentiation tracks how every node affects one output." Used in the graph section's sum over paths and in "A small investigation".
3. PyTorch documentation, "A Gentle Introduction to `torch.autograd`", <https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html>, accessed 2026-12-08. States "Generally speaking, torch.autograd is an engine for computing vector-Jacobian product" and "In this DAG, leaves are the input tensors, roots are the output tensors". Used for the row-form convention in "Step by step: pulling one output sensitivity backward".
4. PyTorch documentation, "`torch.nn.Linear`", version 2.15, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>, accessed 2026-12-08. States the map `y = xAᵀ + b` and that the weight has shape `(out_features, in_features)`. Used for the remark on conventions in "Step by step: the batched dense layer".
5. JAX documentation, "The Autodiff Cookbook", <https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html>, accessed 2026-12-08. Defines the Jacobian-vector product and the vector-Jacobian product, states that each costs about three times one evaluation of the function, that forward mode builds a Jacobian "one column at a time" and reverse mode "one row at a time", and that forward mode suits "tall" and reverse mode "wide" Jacobians. Used in "Step by step: counting the work of forward mode and reverse mode".
6. Python Software Foundation, "Data model", section "Emulating numeric types", Python 3.13 documentation, <https://docs.python.org/3.13/reference/datamodel.html>, accessed 2026-12-08. States that `__add__`, `__mul__` and the related methods "are called to implement the binary arithmetic operations", and that to evaluate `x + y` where `x` has an `__add__()` method, `type(x).__add__(x, y)` is called. Used in the engine, stage 1.
7. NumPy Developers, "`numpy.matmul`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, accessed 2026-12-08. States the treatment of 1-D arguments (a 1-D first argument is promoted by prepending a 1 to its dimensions, a 1-D second argument by appending a 1) and the `ValueError` for mismatched sizes. Used for `z_bar @ J`, `J.T @ z_bar` and the errors shown in snippets 046-03 and 046-05.
8. NumPy Developers, "Broadcasting", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.broadcasting.html>, accessed 2026-12-08. States that broadcasting "describes how NumPy treats arrays with different shapes during arithmetic operations" and the rule that two dimensions are compatible when they are equal or one of them is 1. Used for the bias in the dense layer.
9. NumPy Developers, "`numpy.ndindex`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.ndindex.html>, accessed 2026-12-08. "An N-dimensional iterator object to index arrays." Used in the finite-difference checks of snippets 046-13 and 046-14.
10. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. Describes `numpy.random.default_rng` and its seed. Used for the fixed seeds in snippets 046-05 and 046-14.

11. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 documentation, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "every float operation can suffer a new rounding error". Used to distinguish the exact-arithmetic reverse-order proof from floating-point accumulation. The two-order counterexample above was also run locally.

**Secondary sources to expand with**

- Andrej Karpathy, `micrograd`, <https://github.com/karpathy/micrograd>: "a tiny scalar-valued autograd engine" that "implements backpropagation (reverse-mode autodiff) over a dynamically built DAG", with an engine of about 100 lines. The natural next step after this lesson's engine: it adds more operations and a small neural-network library on top.
- Wikipedia, "Automatic differentiation", <https://en.wikipedia.org/wiki/Automatic_differentiation>: forward and reverse accumulation side by side, the statement that reverse accumulation "requires the storage of the intermediate variables", and the remark that backpropagation in multilayer perceptrons "is a special case of reverse accumulation".
- The main tutorial: [Chapter 15, backprop by hand](../../../tutorial/15_backprop_by_hand.md) and [Line by line part 8, the backward pass](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md), which apply every rule of this lesson to whole arrays in a working Transformer.
- This course: the [scalar automatic-differentiation laboratory](../../research/neural_networks/05_building_a_scalar_autodiff_engine.md), a tape-based engine with tests.

**Unverified**

- The usual historical citation for backpropagation in neural networks is D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", *Nature* 323 (1986). The publisher's page for it (<https://www.nature.com/articles/323533a0>) redirected to a sign-in page and could not be read on 2026-12-08, so it is listed here and nothing in the lesson rests on it.
- The author name on Olah's post was not printed on the page that was read ("colah's blog"); the name is given from common knowledge.

[Previous lesson](045_multivariable_derivatives_and_jacobians.md) · [Next lesson](047_hessians_extrema_and_the_spectral_theorem.md) · [Course map](../../COURSE_MAP.md)
