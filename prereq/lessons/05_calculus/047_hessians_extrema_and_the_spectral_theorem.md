# 047 Hessians extrema and the spectral theorem

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete mathematics lessons 021–030 and calculus 037–046. We use real completeness, bounded subsequences, continuity, Fermat's theorem, the mean value and Taylor theorems, and multivariable derivatives. Basis extension and Gram–Schmidt provide orthonormal bases without using the spectral theorem. This lesson proves the real symmetric spectral theorem whose existence statement lesson 028 accepted; it does not assume that statement in its proof.

## Learning goals

Construct a Hessian with a declared coordinate order and prove its symmetry under continuous second partial derivatives. Derive second-order local approximations, prove the existence of an orthonormal eigenbasis for every real symmetric matrix, and use its eigenvalues to classify appropriate critical points. Distinguish necessary conditions, sufficient conditions, and inconclusive tests.

## The Hessian differentiates the gradient

Let f be a real-valued function on an open subset of ℝⁿ. A function is **C²**, read “C two,” on a neighborhood when its first and second coordinate partial derivatives exist there and are continuous. The **Hessian** H_f is the Jacobian of its column gradient:

```text
(H_f)_{ij} = ∂/∂x_j (∂f/∂x_i).
```

Thus row i records how the i-th gradient component changes with each input coordinate. The order in this notation is explicit: first differentiate f with respect to x_i, then differentiate the result with respect to x_j. Diagonal entries differentiate twice in one coordinate; off-diagonal entries are **mixed partial derivatives**.

For f(x,y)=3x²+2xy+3y², the gradient is (6x+2y,2x+6y), so its Hessian is the constant matrix `[[6,2],[2,6]]`. Symmetry here follows by calculation. For a general function it needs a theorem with hypotheses; the visual symmetry of a matrix template cannot establish equality of its entries.

### Step by step: the Hessian differentiates the gradient

This part builds a Hessian one entry at a time. First it recalls the three objects the Hessian is made from. Then it computes two Hessians by hand, checks them in Python, and names the most common wrong Hessian.

#### Idea 1: three objects, in order: function, gradient, Hessian

**Say it aloud.** Read `(H_f)_{ij} = ∂/∂x_j (∂f/∂x_i)` symbol by symbol as "H sub f, entry i j, equals the partial derivative with respect to x sub j of the partial derivative of f with respect to x sub i". Read it by meaning as "entry i j of the Hessian is the rate at which the i-th component of the gradient changes when only the j-th input moves". Read `f_xy` as "f sub x y" and by meaning as "differentiate f in x first, then differentiate the result in y". The order of the letters is the order of the work, left to right. Do not say "the second derivative of f" for one entry without naming the two coordinates: with n inputs there are n times n second partial derivatives, not one.

**How to think about it.** Ask these questions in order.

1. *What kind of object is each thing?* The function f takes a point of ℝⁿ (a list of n numbers) and returns one number. The gradient ∇f takes a point and returns a list of n numbers (lesson 045): the n first partial derivatives. The Hessian H_f takes a point and returns a table of n rows and n columns: the n × n second partial derivatives. For n = 2 that is 1 number, then 2 numbers, then 4 numbers.
2. *How is the table built?* Take the gradient. It is a function with n inputs and n outputs. Lesson 045 defined the Jacobian of such a function: row i holds the partial derivatives of output i with respect to each input. The Hessian is that Jacobian. So row i of the Hessian differentiates the i-th gradient component, and column j differentiates with respect to x_j.
3. *What is fixed and what varies?* The point where you evaluate is fixed first. An entry such as f_xy is itself a function of the point. For a quadratic function the entries turn out to be the same at every point; for other functions they change from point to point.
4. *What are the units?* If f is measured in loss units and each input in weight units, a gradient entry is loss per weight, and a Hessian entry is loss per weight per weight.
5. *What is the smallest example?* One input. For f(x) = 3x², the gradient is the one number 6x and the Hessian is the 1 × 1 table [6], the ordinary second derivative.
6. *What is it not saying?* The Hessian is not "the gradient squared" and not "the gradient of the gradient's length". It differentiates each gradient component separately. It also says nothing yet about symmetry: that needs the theorem of the next section.

**By hand, every step.** Find the Hessian of `f(x, y) = 3x² + 2xy + 3y²`. The coordinate order is declared as (x, y): x is coordinate 1 and y is coordinate 2.

1. Differentiate f in x. Treat y as a constant (definition of a partial derivative, lesson 045). The term 3x² gives 6x (power rule). The term 2xy is (2y)·x, a constant times x, and gives 2y. The term 3y² has no x and gives 0. So `f_x = 6x + 2y`.
2. Differentiate f in y. Treat x as a constant. The term 3x² gives 0. The term 2xy is (2x)·y and gives 2x. The term 3y² gives 6y. So `f_y = 2x + 6y`.
3. Write the gradient with its components in the declared order: `∇f = (f_x, f_y) = (6x + 2y, 2x + 6y)`.
4. Row 1, column 1: differentiate the first gradient component in x. `∂/∂x (6x + 2y) = 6`. So `f_xx = 6`.
5. Row 1, column 2: differentiate the first gradient component in y. `∂/∂y (6x + 2y) = 2`. So `f_xy = 2`.
6. Row 2, column 1: differentiate the second gradient component in x. `∂/∂x (2x + 6y) = 2`. So `f_yx = 2`.
7. Row 2, column 2: differentiate the second gradient component in y. `∂/∂y (2x + 6y) = 6`. So `f_yy = 6`.
8. Put the four numbers in the table, row by row: `H_f = [[6, 2], [2, 6]]`.

Check by a different route. A Hessian entry is a rate of change of a gradient component, so a difference of gradients must reproduce it. The gradient at (1, 2) is (6·1 + 2·2, 2·1 + 6·2) = (10, 14). The gradient at (2, 2), one unit further in x, is (6·2 + 2·2, 2·2 + 6·2) = (16, 16). The change is (16 − 10, 16 − 14) = (6, 2), which is column 1 of the table. For a quadratic function this check is exact for any step size, because each gradient component is a first-degree expression.

Now a function whose Hessian changes from point to point. Take `g(x, y) = x²y³` and evaluate at the point (1, 2).

1. Differentiate g in x, with y held constant: y³ is a constant factor, and x² gives 2x. So `g_x = 2xy³`.
2. Differentiate g in y, with x held constant: x² is a constant factor, and y³ gives 3y². So `g_y = 3x²y²`.
3. Row 1, column 1: `g_xx = ∂/∂x (2xy³) = 2y³`. (The factor 2y³ is constant in x; x gives 1.)
4. Row 1, column 2: `g_xy = ∂/∂y (2xy³) = 2x·3y² = 6xy²`. (The factor 2x is constant in y; y³ gives 3y².)
5. Row 2, column 1: `g_yx = ∂/∂x (3x²y²) = 3y²·2x = 6xy²`. (The factor 3y² is constant in x; x² gives 2x.)
6. Row 2, column 2: `g_yy = ∂/∂y (3x²y²) = 3x²·2y = 6x²y`.
7. Substitute x = 1, y = 2 into each entry. `g_xx = 2·2³ = 2·8 = 16`. `g_xy = 6·1·2² = 6·4 = 24`. `g_yx = 24`. `g_yy = 6·1²·2 = 12`.
8. The Hessian at (1, 2) is `[[16, 24], [24, 12]]`. The gradient there is `(2·1·8, 3·1·4) = (16, 12)` and the value is `g(1, 2) = 1·8 = 8`. These three results are used again in later sections.

Check by a different route: at the point (2, 1) the same formulas give `g_xx = 2·1 = 2`, `g_xy = 6·2·1 = 12`, `g_yy = 6·4·1 = 24`. The table changed, as it should for a function that is not quadratic. The second snippet below confirms both points.

**In Python, line by line.** The first snippet uses plain Python and exact fractions. It does not differentiate anything by symbol. It takes the hand-made gradient and measures how that gradient changes, which is the definition of the Hessian.

<!-- run:047-01 -->
```python
from fractions import Fraction


def gradient(x, y):
    """Gradient of f(x, y) = 3x^2 + 2xy + 3y^2, found by hand."""
    return (6 * x + 2 * y, 2 * x + 6 * y)


x, y = Fraction(1), Fraction(2)
step = Fraction(1, 10)

base = gradient(x, y)
moved_x = gradient(x + step, y)
moved_y = gradient(x, y + step)
print("gradient at (1, 2):       ", [str(v) for v in base])
print("gradient at (11/10, 2):   ", [str(v) for v in moved_x])
print("gradient at (1, 21/10):   ", [str(v) for v in moved_y])

column_1 = [(moved_x[i] - base[i]) / step for i in range(2)]
column_2 = [(moved_y[i] - base[i]) / step for i in range(2)]
print("column 1 (x moved):", [str(v) for v in column_1])
print("column 2 (y moved):", [str(v) for v in column_2])

hessian = [[column_1[0], column_2[0]],
           [column_1[1], column_2[1]]]
for row in hessian:
    print("row:", [str(v) for v in row])
```
<!-- out:047-01 -->
```text
gradient at (1, 2):        ['10', '14']
gradient at (11/10, 2):    ['53/5', '71/5']
gradient at (1, 21/10):    ['51/5', '73/5']
column 1 (x moved): ['6', '2']
column 2 (y moved): ['2', '6']
row: ['6', '2']
row: ['2', '6']
```

- `from fractions import Fraction` makes exact rational numbers available. Say: "from fractions import Fraction".
- `def gradient(x, y):` defines a function that returns a pair. After the definition, the name `gradient` holds that function. Say: "gradient of x and y returns the pair six x plus two y, two x plus six y".
- `x, y = Fraction(1), Fraction(2)` binds `x` to the exact number 1 and `y` to the exact number 2. `step = Fraction(1, 10)` is one tenth.
- `base = gradient(x, y)` holds the pair (10, 14): the gradient at the point.
- `moved_x = gradient(x + step, y)` holds the gradient after only x moved by one tenth. `moved_y` holds the gradient after only y moved.
- `column_1 = [...]` is a list built by a loop over the two gradient components. For each component it subtracts the base value and divides by the step: change in gradient per unit change in x. After the line, `column_1` holds [6, 2]. Say: "column one is the change in each gradient component, divided by the step in x".
- `column_2` does the same for the move in y and holds [2, 6].
- `hessian = [[...], [...]]` places the columns side by side. `hessian[0]` is row 1: how the first gradient component changes with x and with y.
- The last loop prints one row per line.

The second snippet uses SymPy, a library that differentiates expressions by symbol. It is not plain Python and it is not NumPy. `sympy.symbols("x y")` creates two symbols; `sympy.diff(expression, x)` returns the partial derivative with respect to x; `.subs({x: 1, y: 2})` substitutes numbers for the symbols.

<!-- run:047-02 -->
```python
import sympy

x, y = sympy.symbols("x y")
g = x**2 * y**3
variables = [x, y]

first = [sympy.diff(g, v) for v in variables]
print("gradient:", first)

for i in range(2):
    for j in range(2):
        entry = sympy.diff(first[i], variables[j])
        at_1_2 = entry.subs({x: 1, y: 2})
        at_2_1 = entry.subs({x: 2, y: 1})
        print(f"row {i + 1}, column {j + 1}: {entry}   at (1, 2): {at_1_2}   at (2, 1): {at_2_1}")
```
<!-- out:047-02 -->
```text
gradient: [2*x*y**3, 3*x**2*y**2]
row 1, column 1: 2*y**3   at (1, 2): 16   at (2, 1): 2
row 1, column 2: 6*x*y**2   at (1, 2): 24   at (2, 1): 12
row 2, column 1: 6*x*y**2   at (1, 2): 24   at (2, 1): 12
row 2, column 2: 6*x**2*y   at (1, 2): 12   at (2, 1): 24
```

- `x, y = sympy.symbols("x y")` binds two names to symbols, not to numbers. `g = x**2 * y**3` is then an expression, not a value.
- `first = [sympy.diff(g, v) for v in variables]` differentiates g once in each variable, in the declared order. `first[0]` is g_x and `first[1]` is g_y.
- The double loop visits row i and column j. `sympy.diff(first[i], variables[j])` differentiates gradient component i with respect to variable j. That is the definition `(H_f)_{ij} = ∂/∂x_j (∂f/∂x_i)`, written in code. Python counts from 0, so the printout adds 1 to show the mathematical row and column numbers.
- `entry.subs({x: 1, y: 2})` evaluates the entry at the point (1, 2).
- The output agrees with the hand results: 16, 24, 24, 12 at (1, 2) and 2, 12, 12, 24 at (2, 1).

**Common mistake.** The wrong move is to read the Hessian off the coefficients of a quadratic. For `f = 3x² + 2xy + 3y²` the coefficients are 3, 2, 3, and the tempting table is `[[3, 2], [2, 3]]`. The correct table is `[[6, 2], [2, 6]]`. Differentiating x² twice gives the factor 2, so the diagonal entries are twice the coefficients. The cross coefficient 2 is shared between the two off-diagonal entries: each of f_xy and f_yx equals the cross coefficient itself. The test is the identity `f(h) = (1/2) hᵀHh`, which holds for a quadratic with no linear or constant term. Run it:

<!-- run:047-03 -->
```python
def f(x, y):
    return 3 * x * x + 2 * x * y + 3 * y * y


def half_quadratic_form(matrix, h):
    image = [matrix[0][0] * h[0] + matrix[0][1] * h[1],
             matrix[1][0] * h[0] + matrix[1][1] * h[1]]
    return (h[0] * image[0] + h[1] * image[1]) / 2


right = [[6, 2], [2, 6]]
wrong = [[3, 2], [2, 3]]
for h in [(1, 0), (0, 1), (1, 1), (1, -1)]:
    print(h, "f =", f(*h),
          " right table gives", half_quadratic_form(right, h),
          " wrong table gives", half_quadratic_form(wrong, h))
```
<!-- out:047-03 -->
```text
(1, 0) f = 3  right table gives 3.0  wrong table gives 1.5
(0, 1) f = 3  right table gives 3.0  wrong table gives 1.5
(1, 1) f = 8  right table gives 8.0  wrong table gives 5.0
(1, -1) f = 4  right table gives 4.0  wrong table gives 1.0
```

The right table reproduces f at every test point. The wrong table gives 1.5 where f is 3, and 5.0 where f is 8. You notice the mistake by this check, or by differentiating: f_xx is the derivative of 6x + 2y in x, which is 6, not 3. The repair is to compute the gradient first and then differentiate each component, as in the numbered steps.

**Why a researcher cares.** The loss of a neural network is a function of all its parameters, and its Hessian measures how the gradient changes as the parameters move. That change sets how large a step an optimizer can take, which is the subject of [lesson 048](048_convexity_smoothness_and_gradient_descent.md). In the main tutorial, [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) studies the function `f(x, y) = (1/2)(x² + 100y²)`. Its Hessian is `[[1, 0], [0, 100]]`, and the chapter's phrase "a direction with curvature λ" means an eigenvector of this table with eigenvalue λ. There is also a size fact to carry everywhere: a model with P parameters has a Hessian with P × P entries. For P = 1,000,000 that is 10¹² entries. At 4 bytes per entry that is 4 × 10¹² bytes, four terabytes, for a model that is tiny by current standards. So in research nobody stores the Hessian of a real model. People compute products of the Hessian with chosen vectors, or estimate its largest eigenvalues. A reader who thinks of the Hessian as a table that can be printed will propose experiments that cannot run.

## Prove mixed-partial equality with a rectangle

Fix two coordinates and hold all others constant. Write their base values as a,b. For nonzero h,k small enough that the whole rectangle stays in the neighborhood, form its four-value quotient:

```text
Q(h,k) = [f(a+h,b+k)−f(a+h,b)
          −f(a,b+k)+f(a,b)] / (hk).
```

Apply the one-variable mean value theorem first in x to the difference `f(x,b+k)−f(x,b)`. Some ξ between a and a+h gives the numerator as `h[f_x(ξ,b+k)−f_x(ξ,b)]`. A second application in y gives `Q(h,k)=f_xy(ξ,η)`, where f_xy means differentiating f_x in y, and η lies between b and b+k.

Reverse the two steps. First apply MVT in y to `f(a+h,y)−f(a,y)`, then in x to its resulting y derivative. This gives `Q(h,k)=f_yx(ξ′,η′)` at possibly different intermediate coordinates in the same rectangle. Negative increments cause no problem: the intermediate point still lies between the corresponding endpoints.

As (h,k)→(0,0), all intermediate points approach (a,b). Continuity of the mixed partials makes the two expressions tend respectively to f_xy(a,b) and f_yx(a,b). Uniqueness of the limit forces equality. Applying this to every coordinate pair proves `H_f=H_fᵀ` for C² functions. The proof uses two MVT orders on one rectangle, not integration or an assumption that the intermediate points coincide. Existence of the two partials only at the base point would not justify these steps.

### Step by step: mixed-partial equality with a rectangle

This part slows the proof down. It first computes the four-value quotient for one function with numbers, then follows the two mean value theorem routes with those numbers, then restates the proof with every hypothesis marked, and last shows a function for which the conclusion fails because a hypothesis fails.

#### Idea 1: the four-value quotient Q(h, k)

**Say it aloud.** Read `Q(h,k) = [f(a+h,b+k) − f(a+h,b) − f(a,b+k) + f(a,b)] / (hk)` as "Q of h and k equals f at a plus h, b plus k, minus f at a plus h, b, minus f at a, b plus k, plus f at a, b, all divided by h times k". By meaning: "take the function's values at the four corners of a rectangle, add the two corners on one diagonal, subtract the two on the other diagonal, and divide by the rectangle's signed area". Read `f_xy(ξ, η)` as "f sub x y at xi, eta": the letters ξ (xi) and η (eta) are Greek letters used for unknown intermediate points.

**How to think about it.** Ask these questions in order.

1. *What kind of object is Q?* For fixed f and fixed base point (a, b), Q is a function of two nonzero numbers h and k. It returns one number.
2. *Why this combination of corners?* A first difference `f(a+h, b) − f(a, b)` measures change in x. Take that same difference at height b + k and at height b, and subtract: you get the change, in y, of a change in x. That is a difference of differences, the finite version of a mixed second derivative. The four signs +, −, −, + come from expanding it.
3. *What is the key property?* The numerator does not care which difference you take first. Grouping the four corner values as (change in x at the top) minus (change in x at the bottom) gives the same number as (change in y on the right) minus (change in y on the left). One number, two readings. The proof reads the same number in both ways.
4. *What would break it?* h = 0 or k = 0 makes the denominator zero, so both must be nonzero. The four corners must lie inside the region where f and its derivatives exist.
5. *What is it not saying?* Q is not a derivative. It is a quotient of finite differences. The derivative statement appears only in the limit as (h, k) → (0, 0).

**By hand, every step.** Use `g(x, y) = x²y³` at the base point (a, b) = (1, 2), with h = 1/2 and k = 1. From the previous section, `g_xy = g_yx = 6xy²`, which equals 24 at (1, 2).

1. Top-right corner: `g(3/2, 3) = (3/2)²·3³ = (9/4)·27 = 243/4`.
2. Bottom-right corner: `g(3/2, 2) = (9/4)·8 = 18`.
3. Top-left corner: `g(1, 3) = 1·27 = 27`.
4. Bottom-left corner: `g(1, 2) = 1·8 = 8`.
5. Numerator: `243/4 − 18 − 27 + 8 = 243/4 − 37 = 243/4 − 148/4 = 95/4`.
6. Denominator: `hk = (1/2)·1 = 1/2`.
7. Quotient: `Q(1/2, 1) = (95/4) ÷ (1/2) = (95/4)·2 = 95/2 = 47.5`.

This rectangle is large, so 47.5 is far from the limit 24. The Python snippet below shrinks the rectangle and the quotient approaches 24.

Now the general symbols for this function. The numerator factors, because g is a product of a function of x and a function of y:

1. Numerator = `(a+h)²(b+k)³ − (a+h)²b³ − a²(b+k)³ + a²b³`.
2. Group the first two terms and the last two terms: `(a+h)²[(b+k)³ − b³] − a²[(b+k)³ − b³]`. (Distributive law, used backwards.)
3. Factor out the common bracket: `[(a+h)² − a²]·[(b+k)³ − b³]`. (Distributive law.)
4. Expand the first bracket: `(a+h)² − a² = 2ah + h² = h(2a + h)`.
5. Expand the second bracket: `(b+k)³ − b³ = 3b²k + 3bk² + k³ = k(3b² + 3bk + k²)`.
6. Divide by hk, which is allowed because h and k are nonzero: `Q(h, k) = (2a + h)(3b² + 3bk + k²)`.
7. Let h → 0 and k → 0: the first factor tends to 2a and the second to 3b². The limit is `6ab²`, which is `g_xy(a, b)`.

Check with the numbers: `(2·1 + 1/2)(3·4 + 3·2·1 + 1) = (5/2)(19) = 95/2`. It agrees with step 7 of the first list.

#### Idea 2: the two mean value theorem routes, with numbers

The mean value theorem (MVT, lesson 042) says: if φ is continuous on a closed interval and differentiable inside it, then `φ(end) − φ(start) = φ′(c)·(end − start)` for at least one point c strictly between the endpoints. The theorem gives existence of c. It does not say where c is.

**By hand, every step.** Follow the proof's first route (x first, then y) for g at (1, 2) with h = 1/2, k = 1.

1. Define the one-variable function `φ(x) = g(x, 3) − g(x, 2)`: the top edge value minus the bottom edge value at horizontal position x. Here `φ(x) = 27x² − 8x² = 19x²`.
2. The numerator of Q is `φ(3/2) − φ(1)`. Check: `19·(9/4) − 19 = 171/4 − 76/4 = 95/4`. It matches.
3. Apply the MVT to φ on [1, 3/2]: `φ(3/2) − φ(1) = φ′(ξ)·(1/2)` for some ξ between 1 and 3/2. Here `φ′(x) = 38x`, so `95/4 = 38ξ·(1/2) = 19ξ`, which gives `ξ = 5/4`. It lies between 1 and 3/2.
4. Read φ′(ξ) by its definition: `φ′(ξ) = g_x(ξ, 3) − g_x(ξ, 2)`. This is a difference of the function `y ↦ g_x(ξ, y)` between y = 2 and y = 3. Its value is `38·(5/4) = 95/2`.
5. Apply the MVT a second time, to `y ↦ g_x(5/4, y)` on [2, 3]: `g_x(5/4, 3) − g_x(5/4, 2) = g_xy(5/4, η)·1` for some η between 2 and 3. Here `g_xy(5/4, η) = 6·(5/4)·η² = (15/2)η²`, so `(15/2)η² = 95/2`, which gives `η² = 19/3` and `η ≈ 2.5166`. It lies between 2 and 3.
6. Collect: numerator `= h·k·g_xy(ξ, η)`, so `Q = g_xy(ξ, η) = g_xy(5/4, 2.5166…) = 95/2`.

The second route (y first, then x) starts from `ψ(y) = g(3/2, y) − g(1, y) = (9/4)y³ − y³ = (5/4)y³`: the right edge minus the left edge at height y.

1. The numerator is `ψ(3) − ψ(2) = (5/4)(27 − 8) = 95/4`. The same number, as promised.
2. MVT on [2, 3]: `95/4 = ψ′(η′)·1 = (15/4)η′²`, so `η′² = 19/3`.
3. `ψ′(η′) = g_y(3/2, η′) − g_y(1, η′)`, a difference in x. MVT on [1, 3/2]: it equals `g_yx(ξ′, η′)·(1/2)`.
4. `g_yx(ξ′, η′) = 6ξ′η′² = 6ξ′·(19/3) = 38ξ′`, so `95/4 = 38ξ′·(1/2) = 19ξ′` and `ξ′ = 5/4`.
5. Collect: `Q = g_yx(ξ′, η′) = 95/2`.

For this product function the two routes found the same intermediate point. In general they do not, and the proof never needs them to. It needs only that both points lie inside the rectangle.

#### Idea 3: the proof, with every hypothesis marked

**How to think about it.** A proof is a chain. For each link ask: what is claimed, and which hypothesis permits it?

- *To show:* `f_xy(a, b) = f_yx(a, b)`.
- *May assume:* f is C² on a neighborhood of (a, b): all first and second partial derivatives (f_x, f_y, f_xx, f_xy, f_yx, f_yy) exist there and are continuous there. The proof uses only three consequences of that hypothesis: f_x and f_y exist near (a, b); f_xy and f_yx exist near (a, b); f_xy and f_yx are continuous at (a, b). These three are less than C²: for `f(x, y) = x|x|` all three hold at the origin (f_x = 2|x|, f_y = 0, f_xy = f_yx = 0 everywhere), yet f_xx(0, 0) does not exist, because the difference quotient of f_x = 2|x| at 0 is +2 from the right and −2 from the left.

1. Form Q(h, k) for nonzero h, k so small that the rectangle with corners (a, b) and (a+h, b+k) lies in the neighborhood. *Uses:* "neighborhood" (lesson 038: every point close enough to (a, b) is in the domain).
2. Route one, first MVT. The function `φ(x) = f(x, b+k) − f(x, b)` is differentiable on the interval between a and a+h. *Uses:* f_x exists at every point of the rectangle, not only at (a, b).
3. Route one, second MVT, applied to `y ↦ f_x(ξ, y)`. *Uses:* f_xy exists at every point of the rectangle. Result: `Q(h, k) = f_xy(ξ, η)`.
4. Route two, the same two steps in the other order. *Uses:* f_y and f_yx exist at every point of the rectangle. Result: `Q(h, k) = f_yx(ξ′, η′)`.
5. So `f_xy(ξ, η) = f_yx(ξ′, η′)`, because both equal the one number Q(h, k). *Uses:* nothing new; this is the "one number, two readings" property.
6. Let (h, k) → (0, 0). The points (ξ, η) and (ξ′, η′) are trapped in the rectangle, and the rectangle shrinks to (a, b), so both points tend to (a, b).
7. Then `f_xy(ξ, η) → f_xy(a, b)` and `f_yx(ξ′, η′) → f_yx(a, b)`. *Uses:* continuity of f_xy and f_yx at (a, b). This is the only place continuity is used, and the proof cannot do without it: the intermediate points are unknown, and continuity is what lets a value at an unknown nearby point stand in for the value at (a, b).
8. Two expressions that are equal for every small (h, k) have the same limit. *Uses:* uniqueness of limits (lesson 038). So `f_xy(a, b) = f_yx(a, b)`.

**In Python, line by line.** The snippet computes Q exactly for g on rectangles that shrink by a factor of ten, and compares it with the factored formula from the hand derivation.

<!-- run:047-04 -->
```python
from fractions import Fraction


def g(x, y):
    return x**2 * y**3


def four_value_quotient(f, a, b, h, k):
    numerator = f(a + h, b + k) - f(a + h, b) - f(a, b + k) + f(a, b)
    return numerator / (h * k)


a, b = Fraction(1), Fraction(2)
print("large rectangle:", four_value_quotient(g, a, b, Fraction(1, 2), Fraction(1)))
for power in range(1, 6):
    h = Fraction(1, 10**power)
    k = -2 * h
    quotient = four_value_quotient(g, a, b, h, k)
    formula = (2 * a + h) * (3 * b * b + 3 * b * k + k * k)
    print(f"h = 1/{10**power}, k = -2h: Q = {float(quotient):.10f}   equals formula: {quotient == formula}"
          f"   distance from 24: {float(abs(quotient - 24)):.2e}")
```
<!-- out:047-04 -->
```text
large rectangle: 95/2
h = 1/10, k = -2h: Q = 22.7640000000   equals formula: True   distance from 24: 1.24e+00
h = 1/100, k = -2h: Q = 23.8796040000   equals formula: True   distance from 24: 1.20e-01
h = 1/1000, k = -2h: Q = 23.9879960040   equals formula: True   distance from 24: 1.20e-02
h = 1/10000, k = -2h: Q = 23.9987999600   equals formula: True   distance from 24: 1.20e-03
h = 1/100000, k = -2h: Q = 23.9998799996   equals formula: True   distance from 24: 1.20e-04
```

- `def g(x, y)` is the function x²y³. With `Fraction` inputs its outputs are exact.
- `four_value_quotient(f, a, b, h, k)` takes a function and four numbers. The line `numerator = ...` adds and subtracts the four corner values with signs +, −, −, +. The `return` line divides by the signed area `h * k`.
- The first `print` reproduces the hand result 95/2.
- In the loop, `h = Fraction(1, 10**power)` is 1/10, then 1/100, and so on. `k = -2 * h` makes k negative on purpose: the lesson says negative increments cause no problem, and the output confirms it.
- `formula = ...` is the factored expression `(2a + h)(3b² + 3bk + k²)`. The comparison `quotient == formula` is exact because both sides are fractions. It prints `True` on every line.
- `float(abs(quotient - 24))` is the distance to the limit. It shrinks by about a factor of ten per line, because the leading error term is proportional to h.

**Picture.** Look first at the four corner dots and their signs: plus at the base corner and at the opposite corner, minus at the other two. That sign pattern is the numerator of Q. Then look at the two arrow styles. The solid arrows run horizontally along the top edge and along the bottom edge: route one takes the change along x on each of those two edges, then subtracts the bottom edge's change from the top edge's (a change along y). The dashed arrows run vertically along the right edge and along the left edge: route two takes the change along y on each of those two edges, then subtracts the left edge's change from the right edge's (a change along x). The square marker inside is the intermediate point (ξ, η) where a mixed partial equals Q exactly; for this function both routes find the same point. The horizontal axis is x and the vertical axis is y. The right panel shows four rectangles that share the base corner: the original one (h = 1/2, k = 1) and three copies shrunk by halving both sides each time. A thin line joins each rectangle to its value of Q, written to the right: as the rectangle closes on the base point, Q moves from 47.5 through about 34.31, 28.82 and 26.33 toward 24 (the figure prints these to three decimals; the exact first one is `(9/4)(61/4) = 549/16 = 34.3125`). Conclude that Q is one number read in two orders, and that the limit of that one number is both mixed partials.

![A rectangle with corner signs plus, minus, minus, plus, two routes of differences marked by solid and dashed arrows, and nested shrinking rectangles labelled with their quotient values approaching 24](../../figures/047_rectangle_quotient.png)

#### Idea 4: what goes wrong without continuity

The lesson's last sentence says that existence of the two mixed partials only at the base point would not justify the steps. Here is a function for which both mixed partials exist at the origin and differ. It is due to Peano (source 1 in the Sources section):

```text
p(x, y) = xy(x² − y²)/(x² + y²)   for (x, y) ≠ (0, 0),      p(0, 0) = 0.
```

**By hand, every step.** Compute the two mixed partials at the origin from their definitions.

1. On both axes p is zero: `p(x, 0) = 0` and `p(0, y) = 0`, because the numerator has the factor xy.
2. For a fixed y ≠ 0, the x-partial at x = 0 is the limit of `[p(h, y) − p(0, y)]/h` as h → 0. (Definition of a partial derivative.)
3. `p(0, y) = 0`, and `p(h, y)/h = y(h² − y²)/(h² + y²)`. (Divide by the nonzero number h.)
4. As h → 0 this tends to `y(−y²)/(y²) = −y`. So `p_x(0, y) = −y`. The same formula holds at y = 0, since p is zero along the x-axis and so `p_x(0, 0) = 0`.
5. Differentiate `y ↦ p_x(0, y) = −y` in y at 0: the result is −1. So `p_xy(0, 0) = −1`.
6. By the mirror-image calculation, `p(x, k)/k = x(x² − k²)/(x² + k²) → x` as k → 0. So `p_y(x, 0) = x`.
7. Differentiate `x ↦ p_y(x, 0) = x` in x at 0: the result is +1. So `p_yx(0, 0) = +1`.

The two mixed partials at the origin are −1 and +1. The theorem is not contradicted: its hypothesis fails. The mixed partials of p exist near the origin but are not continuous at the origin. The four-value quotient shows the failure directly. At the origin, three of the four corner values are zero (they lie on the axes), so `Q(h, k) = p(h, k)/(hk) = (h² − k²)/(h² + k²)`. Along k = h this is 0. Along k = 2h it is `(1 − 4)/(1 + 4) = −3/5`. Along k = h/2 it is `(1 − 1/4)/(1 + 1/4) = 3/5`. The quotient has no single limit as (h, k) → (0, 0).

<!-- run:047-05 -->
```python
from fractions import Fraction


def p(x, y):
    if x == 0 and y == 0:
        return Fraction(0)
    return x * y * (x * x - y * y) / (x * x + y * y)


def four_value_quotient(f, a, b, h, k):
    return (f(a + h, b + k) - f(a + h, b) - f(a, b + k) + f(a, b)) / (h * k)


zero = Fraction(0)
for power in (1, 3, 6):
    h = Fraction(1, 10**power)
    values = [four_value_quotient(p, zero, zero, h, ratio * h) for ratio in (1, 2, Fraction(1, 2))]
    print(f"h = 1/{10**power}:  k = h gives {values[0]},  k = 2h gives {values[1]},  k = h/2 gives {values[2]}")

tiny = Fraction(1, 10**9)
y = Fraction(1, 4)
x = Fraction(1, 4)
print("p_x(0, 1/4) is about", float((p(tiny, y) - p(zero, y)) / tiny), "  (the exact value is -1/4)")
print("p_y(1/4, 0) is about", float((p(x, tiny) - p(x, zero)) / tiny), "   (the exact value is +1/4)")
```
<!-- out:047-05 -->
```text
h = 1/10:  k = h gives 0,  k = 2h gives -3/5,  k = h/2 gives 3/5
h = 1/1000:  k = h gives 0,  k = 2h gives -3/5,  k = h/2 gives 3/5
h = 1/1000000:  k = h gives 0,  k = 2h gives -3/5,  k = h/2 gives 3/5
p_x(0, 1/4) is about -0.25   (the exact value is -1/4)
p_y(1/4, 0) is about 0.25    (the exact value is +1/4)
```

- `p(x, y)` returns 0 at the origin and the formula elsewhere. The `if` line is needed: at the origin the formula would divide zero by zero.
- The loop computes Q at the origin for three shapes of rectangle: square (k = h), tall (k = 2h) and wide (k = h/2). The three printed values, 0, −3/5 and 3/5, do not change as h shrinks from 1/10 to 1/1,000,000. So Q does not approach one number.
- The last two lines estimate `p_x(0, 1/4)` and `p_y(1/4, 0)` by difference quotients with a step of one billionth. They print about −0.25 and +0.25, in agreement with `p_x(0, y) = −y` and `p_y(x, 0) = x`.

**Common mistake.** The wrong move is to write "`f_xy = f_yx` because the Hessian is symmetric". That argues in a circle: the Hessian is symmetric *because* the mixed partials are equal, and they are equal only under a hypothesis. For Peano's function the "Hessian" at the origin would be `[[0, −1], [1, 0]]`, which is not symmetric. You notice the mistake by asking "which theorem gave me symmetry, and did I check its hypothesis?" The repair is to say the hypothesis aloud: "f is C two near the point, so the mixed partials agree there."

**Why a researcher cares.** Every later statement about a Hessian's eigenvalues uses symmetry: the spectral theorem in this lesson applies to symmetric matrices only. The loss functions built from sums, products, exponentials and logarithms are C² wherever those operations are defined, so their Hessians are symmetric. A network that uses the function max(0, x), called ReLU, is different: max(0, x) has no derivative at x = 0, so the loss may fail to be C² where some unit's input is zero. The full composition decides this: kinks can cancel. For example, `r(w) = max(0, w) − max(0, −w)` equals w on both sides of zero. For w ≥ 0 it is w − 0; for w < 0 it is 0 − (−w). Thus the squared loss `L(w) = r(w)² = w²` has continuous second derivative 2 even at zero. If all ReLU inputs are nonzero and all other operations are C² near the parameter point, their composition is locally C² and its Hessian is symmetric. Software that returns a Hessian for such a network returns the value of a formula; whether that value is the Hessian of the function at that point is a separate question. Symmetry also halves the work when a Hessian is computed entry by entry: n(n+1)/2 entries instead of n². For n = 2 that is 3 instead of 4.

## Bounded vector sequences have convergent subsequences

We next establish the existence fact needed to analyze symmetric matrices. A vector sequence converges when its Euclidean distance from its limit tends to zero. This is equivalent to convergence of every coordinate: `|h_i|≤‖h‖≤√n max_i|h_i|`, and a finite number of coordinate thresholds can be replaced by their maximum.

Boundedness in ℝⁿ means one fixed finite K bounds every term's norm. Each coordinate is then a bounded real sequence. Lesson 037 supplies a subsequence on which the first coordinate converges. From that subsequence, extract another on which the second coordinate converges. The first still converges because taking a subsequence preserves an existing limit. Continue for the finitely many coordinates. The final subsequence converges in every coordinate, hence as a vector. Finite dimension matters: we have performed only n extraction steps.

The **unit sphere** is `{x∈ℝⁿ:‖x‖=1}`, with n≥1. Every sequence on it is bounded, so it has a convergent subsequence. Its limit v still has norm one: the reverse triangle inequality gives `|‖x‖−‖v‖|≤‖x−v‖→0`. A set with the property that every sequence in it has a subsequence converging to a point still in the set is **sequentially compact**. We have proved this property for the unit sphere rather than assuming a general compactness theorem.

### Step by step: bounded vector sequences have convergent subsequences

This section is a tool. The next section needs a point where a function is largest, and the only way this course has to produce such a point is to take a sequence of better and better candidates and extract a part of it that settles down. This part shows the extraction on a sequence small enough to write out.

#### Idea 1: a vector converges exactly when each coordinate converges

**Say it aloud.** Read `|h_i| ≤ ‖h‖ ≤ √n max_i |h_i|` as "the absolute value of h sub i is at most the norm of h, which is at most the square root of n times the largest absolute coordinate of h". By meaning: "no single coordinate is longer than the whole vector, and the whole vector is not much longer than its largest coordinate". Read `‖h‖` as "the norm of h" or "the length of h" (lesson 022), never as "absolute value of h": h is a list of numbers, not one number.

**How to think about it.** Ask these questions in order.

1. *What is being compared?* Two ways to say "the vector x_k is close to v". One: the distance `‖x_k − v‖` is small. Two: every coordinate of `x_k − v` is small. The inequality says these are the same thing, up to the fixed factor √n.
2. *Why does that matter?* Lesson 037 proved facts about sequences of real numbers. A coordinate of a vector sequence is a sequence of real numbers. The inequality lets every fact about real sequences be used one coordinate at a time.
3. *What is fixed and what varies?* The dimension n is fixed. That is why √n is a harmless constant. If n could grow without limit the right-hand bound would be useless; the lesson says "finite dimension matters" for this reason.

**By hand, every step.** Check the inequality for h = (3, −4), where n = 2.

1. The absolute coordinates are |3| = 3 and |−4| = 4. The largest is 4.
2. The norm is `‖h‖ = √(3² + (−4)²) = √(9 + 16) = √25 = 5`. (Definition of the Euclidean norm, lesson 022.)
3. Left inequality: 3 ≤ 5 and 4 ≤ 5. True for each coordinate. The reason in general: `h_i²` is one of the nonnegative terms in the sum `‖h‖² = h_1² + … + h_n²`, so `h_i² ≤ ‖h‖²`, and taking nonnegative square roots keeps the order.
4. Right inequality: `√2 · 4 ≈ 5.657`, and 5 ≤ 5.657. True. The reason in general: each of the n terms `h_i²` is at most `(max|h_i|)²`, so the sum is at most `n(max|h_i|)²`; take square roots.

Here is the limit argument behind the equivalence. Write `h_k = x_k − v`, where k is the sequence index and i labels a coordinate.

1. Given ε > 0, convergence of coordinate i supplies an index N_i such that `|(h_k)_i| < ε/√n` whenever k ≥ N_i.
2. Set `N = max(N₁, …, N_n)`. There are only finitely many coordinates, so this is one finite index. For k ≥ N every coordinate bound holds at once.
3. Apply the inequality: `‖h_k‖ ≤ √n max_i |(h_k)_i| < √n·(ε/√n) = ε`. This is convergence in norm.
4. Conversely, if `‖h_k‖ → 0`, then `|(h_k)_i| ≤ ‖h_k‖` makes each coordinate tend to zero.

Say: "Choose a tolerance of epsilon over square root n for each coordinate, then wait until all coordinate thresholds have passed."

#### Idea 2: extract a subsequence one coordinate at a time

A **subsequence** keeps some terms of a sequence, in their original order, and keeps infinitely many of them (lesson 037). A sequence is **bounded** when one fixed number K is at least the norm of every term.

**Say it aloud.** Read `v_{k_j}` as "v sub k sub j": the j-th term that was kept, which was term number k_j of the original sequence. By meaning: "the j-th survivor".

**How to think about it.** The extraction works like a sieve used n times. The first pass keeps terms whose first coordinate settles. The second pass works only on the survivors of the first pass and keeps terms whose second coordinate settles. The question to ask at each pass is "am I choosing from the survivors, or from the original sequence?" It must be from the survivors. Then a fact from lesson 037 does the rest: a subsequence of a convergent sequence converges to the same limit, so earlier passes are not undone.

**By hand, every step.** Take the sequence in ℝ² with terms `x_k = ((−1)^k, (−1)^⌊k/2⌋)` for k = 0, 1, 2, …. The symbol ⌊k/2⌋ is "the floor of k over two": k divided by 2, rounded down to a whole number.

1. Write the first eight terms. k = 0: (1, 1). k = 1: (−1, 1). k = 2: (1, −1). k = 3: (−1, −1). Then the pattern repeats: k = 4: (1, 1). k = 5: (−1, 1). k = 6: (1, −1). k = 7: (−1, −1).
2. Bounded? Every term has norm `√(1 + 1) = √2`. So K = √2 works.
3. Convergent? No. The first coordinate is 1, −1, 1, −1, … and never settles.
4. First pass, first coordinate. Keep the even indices k = 0, 2, 4, 6, 8, …. On these the first coordinate is always 1, so it converges to 1.
5. Look at the second coordinate on the survivors: k = 0 gives 1, k = 2 gives −1, k = 4 gives 1, k = 6 gives −1. It does not settle yet.
6. Second pass, second coordinate, choosing among the survivors only. Keep k = 0, 4, 8, 12, …. On these the second coordinate is always 1.
7. Check the first coordinate again on the final survivors k = 0, 4, 8, …: all are even indices, so it is still 1.
8. The final subsequence is (1, 1), (1, 1), (1, 1), …, which converges to v = (1, 1). Its norm is √2, the same as every term: the limit stayed on the set the terms came from.

Check by a different route: a different choice in step 4 (odd indices) and step 6 gives a subsequence converging to a different limit, for example k = 3, 7, 11, … converging to (−1, −1). The theorem promises that *some* convergent subsequence exists. It does not promise a unique limit.

**In Python, line by line.** Plain Python. A computer cannot hold an infinite sequence, so the snippet shows the first sixteen terms and the index lists of the two passes.

<!-- run:047-06 -->
```python
import math


def term(k):
    return ((-1) ** k, (-1) ** (k // 2))


indices = list(range(16))
print("original:   ", [term(k) for k in indices[:8]])

pass_1 = [k for k in indices if term(k)[0] == 1]
print("pass 1 keeps", pass_1)
print("  first coordinates: ", [term(k)[0] for k in pass_1])
print("  second coordinates:", [term(k)[1] for k in pass_1])

pass_2 = [k for k in pass_1 if term(k)[1] == 1]
print("pass 2 keeps", pass_2)
print("  terms:", [term(k) for k in pass_2])

wrong_pass_2 = [k for k in indices if term(k)[1] == 1]
print("wrong pass 2 (chosen from the original) keeps", wrong_pass_2)
print("  first coordinates: ", [term(k)[0] for k in wrong_pass_2])

h = (3, -4)
norm = math.sqrt(sum(c * c for c in h))
largest = max(abs(c) for c in h)
print("largest |h_i| =", largest, "  norm =", norm, "  sqrt(n) * largest =", round(math.sqrt(len(h)) * largest, 3))
```
<!-- out:047-06 -->
```text
original:    [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
pass 1 keeps [0, 2, 4, 6, 8, 10, 12, 14]
  first coordinates:  [1, 1, 1, 1, 1, 1, 1, 1]
  second coordinates: [1, -1, 1, -1, 1, -1, 1, -1]
pass 2 keeps [0, 4, 8, 12]
  terms: [(1, 1), (1, 1), (1, 1), (1, 1)]
wrong pass 2 (chosen from the original) keeps [0, 1, 4, 5, 8, 9, 12, 13]
  first coordinates:  [1, -1, 1, -1, 1, -1, 1, -1]
largest |h_i| = 4   norm = 5.0   sqrt(n) * largest = 5.657
```

- `term(k)` returns the pair for index k. `(-1) ** k` is (−1) to the power k. `k // 2` is floor division, the ⌊k/2⌋ of the mathematics.
- `pass_1 = [k for k in indices if term(k)[0] == 1]` keeps the indices whose first coordinate equals 1. `term(k)[0]` is the first coordinate, because Python counts positions from 0. After the line, `pass_1` holds the even numbers below 16.
- The next two prints show the two coordinates on the survivors: the first is constant, the second still alternates.
- `pass_2 = [k for k in pass_1 if ...]` loops over `pass_1`, the survivors, not over `indices`. After it, `pass_2` holds 0, 4, 8, 12.
- `wrong_pass_2` loops over `indices` instead. Its first coordinates alternate again: the work of pass 1 was thrown away.
- The last three lines check the norm inequality for h = (3, −4): 4 ≤ 5.0 ≤ 5.657.

**Common mistake.** The wrong move is the one named `wrong_pass_2`: choosing the second subsequence from the original sequence. The output shows the symptom: the indices 0, 1, 4, 5, 8, 9, … make the second coordinate constant but the first coordinate reads 1, −1, 1, −1, …. You notice it by checking every earlier coordinate again after each pass. The repair is to nest the passes: each pass chooses only among the survivors of the pass before.

**Why a researcher cares.** Statements of the form "a minimizer exists" or "a maximizing direction exists" are existence claims, and they need an argument of this kind. Lesson 048 will show a convex function, e^x, whose values get as close to 0 as you like while no input gives 0: there the candidate inputs run off to −∞ and no subsequence converges. Training runs meet the same situation. A loss can keep decreasing while the weights grow without bound, and then "the minimizer the optimizer is approaching" does not exist. When a paper's theorem assumes "a minimizer x* exists", that assumption is doing real work, and a careful reader checks whether it holds for the loss at hand.

## A symmetric quadratic form attains a largest sphere value

Let S be a real symmetric n-by-n matrix, and q(x)=xᵀSx. On the unit sphere, every |x_i|≤1, so `|q(x)|≤Σ_ij |S_ij|`. This finite bound uses no eigenvalues. The sphere is nonempty, since it contains the first coordinate unit vector. Completeness therefore gives a finite supremum M of its q-values.

For each positive integer k, choose a unit vector v_k with `M−1/k<q(v_k)≤M`. Sequential compactness supplies a subsequence v_{k_j}→v on the sphere. The function q is a finite sum of coordinate products, so continuity and the limit laws give q(v_{k_j})→q(v). The displayed bounds also give that limit as M. Therefore q(v)=M: an actual maximizing unit vector exists.

This argument distinguishes boundedness from attainment. A supremum alone need not be a value of a function. Keeping the subsequential limit in the sphere and passing q through the limit are the two additional steps that secure a maximizer.

### Step by step: a symmetric quadratic form attains a largest sphere value

This part computes the quadratic form of one matrix at every point of the unit circle, finds the largest value by hand, and separates two words that sound alike: a bound that the values never pass, and a value that is reached.

#### Idea 1: the quadratic form q(x) = xᵀSx

**Say it aloud.** Read `q(x) = xᵀSx` as "q of x equals x transpose, S, x". By meaning: "multiply the vector by the matrix, then take the dot product of the result with the same vector; the output is one number". Read `|q(x)| ≤ Σ_ij |S_ij|` as "the absolute value of q of x is at most the sum over all i and j of the absolute values of the entries of S".

**How to think about it.** Ask these questions in order.

1. *What kind of object is q?* A function from vectors to numbers. The matrix S is fixed; the vector x varies.
2. *What does it look like written out?* For a 2 × 2 symmetric matrix `S = [[a, b], [b, c]]` and x = (x₁, x₂): `q(x) = a·x₁² + 2b·x₁x₂ + c·x₂²`. Each diagonal entry multiplies a square. The off-diagonal entry appears twice (once as S₁₂ and once as S₂₁), which gives the factor 2 on the cross term.
3. *How does it scale?* `q(2x) = 4q(x)`: doubling x multiplies q by four, because x appears twice. So values of q on all of ℝⁿ are known once they are known on unit vectors. That is the reason for restricting to the unit sphere.
4. *What is the smallest example?* n = 1: S = [s], the unit sphere is the two points 1 and −1, and q = s at both.
5. *What is it not saying?* The largest value of q on the sphere is not the largest entry of S. The example below has largest entry 6 and largest sphere value 8.

**By hand, every step.** Use `S = [[6, 2], [2, 6]]`, the Hessian from the first section. Every unit vector in the plane can be written as x = (cos θ, sin θ) for an angle θ (lesson 017), because cos²θ + sin²θ = 1.

1. Write q out: `q(x) = 6x₁² + 2·2·x₁x₂ + 6x₂² = 6x₁² + 4x₁x₂ + 6x₂²`.
2. Substitute x₁ = cos θ, x₂ = sin θ: `q = 6cos²θ + 4cos θ sin θ + 6sin²θ`.
3. Group the first and third terms: `6(cos²θ + sin²θ) + 4cos θ sin θ`. (Distributive law.)
4. Use cos²θ + sin²θ = 1: `q = 6 + 4cos θ sin θ`. (Pythagorean identity, lesson 017.)
5. Use the double-angle formula `sin(2θ) = 2 sin θ cos θ` (lesson 017), so `4cos θ sin θ = 2 sin(2θ)`: `q = 6 + 2 sin(2θ)`.
6. The sine of any angle lies between −1 and 1. So `4 ≤ q ≤ 8` on the whole unit circle.
7. The value 8 is reached when sin(2θ) = 1, that is 2θ = π/2, θ = π/4 (45 degrees). The unit vector is `(cos π/4, sin π/4) = (√2/2, √2/2) = (1, 1)/√2`.
8. The value 4 is reached when sin(2θ) = −1, that is θ = 3π/4 (135 degrees). The unit vector is `(−1, 1)/√2`.

Check by a different route: compute q at (1, 1)/√2 directly. `S·(1, 1) = (6 + 2, 2 + 6) = (8, 8)`. The dot product with (1, 1) is 16. Dividing by `√2·√2 = 2` for the two normalizing factors gives 8. It agrees.

Now compare with the lesson's bound that "uses no eigenvalues": `Σ_ij |S_ij| = 6 + 2 + 2 + 6 = 16`. The bound says |q| ≤ 16 on the sphere. The true largest value is 8. A bound is allowed to be loose. Its only job in the proof is to show that the set of q-values has *some* finite upper bound, so that completeness (lesson 037) provides a least upper bound M, called the supremum.

Why the bound holds for every n, with each step named. Let x be a unit vector in ℝⁿ.

1. Write the form as a double sum: `q(x) = xᵀSx = Σ_i x_i (Sx)_i = Σ_i x_i Σ_j S_ij x_j = Σ_i Σ_j S_ij x_i x_j`. (Definition of the matrix-vector product, then of the dot product.)
2. `|q(x)| ≤ Σ_i Σ_j |S_ij| |x_i| |x_j|`. (Triangle inequality: the absolute value of a sum is at most the sum of the absolute values; the absolute value of a product is the product of the absolute values.)
3. Each coordinate of a unit vector obeys `|x_i| ≤ ‖x‖ = 1` (the left half of the inequality `|h_i| ≤ ‖h‖` of the previous section). So `|x_i||x_j| ≤ 1·1 = 1` for every pair i, j.
4. Replace each product `|x_i||x_j|` by the larger number 1; the terms `|S_ij|` are nonnegative, so the sum can only grow: `|q(x)| ≤ Σ_i Σ_j |S_ij|`.

For `S = [[6, 2], [2, 6]]` step 4 gives 16, the number above.

#### Idea 2: bounded is not the same as attained

**Say it aloud.** Say "M is the supremum of q on the sphere" for "M is the least number that no value of q on the sphere exceeds". Say "the supremum is attained at v" for "v is on the sphere and q(v) = M". Do not say "the maximum" before attainment is proved: a maximum is a supremum that is attained.

**How to think about it.** The proof has three separate steps, and each can fail in other settings.

1. *Are the values bounded above?* Yes, by 16. So a supremum M exists (completeness).
2. *Is there a sequence of points whose values approach M?* Yes, by the definition of least upper bound: for each k, the number M − 1/k is smaller than M, so it is not an upper bound, so some unit vector v_k has q(v_k) > M − 1/k.
3. *Do those points settle on a point of the sphere, and does q pass through the limit?* Yes: a subsequence converges to a unit vector v (previous section), and q is continuous, so q(v) = M. The last step has two parts, each with its own reason:
   - *q(v_{k_j}) → q(v).* q is a finite sum of products of coordinates, each coordinate of v_{k_j} tends to the matching coordinate of v, and the limit laws (lesson 038) pass sums and products through a limit.
   - *q(v_{k_j}) → M.* The indices of a subsequence increase, k₁ < k₂ < k₃ < …, and they are whole numbers starting at 1 or more, so `k_j ≥ j` and `0 < 1/k_j ≤ 1/j`. The choice of each v_k gives `M − 1/k_j < q(v_{k_j}) ≤ M`. The left end `M − 1/k_j` tends to M because 1/k_j is squeezed between 0 and 1/j, which tends to 0. The right end is the constant M. A sequence trapped between two sequences with the same limit has that limit (the squeeze theorem of lesson 038, used here for sequences; its proof is the same: put both bounds within ε of M, and the trapped term lies there too).
   - One sequence cannot have two different limits (uniqueness of limits, lesson 038). So `q(v) = M`.

The smallest example where step 3 fails: take the same q on the *open* unit disc, the set of x with ‖x‖ < 1. For any nonzero point x in the disc, put `r = ‖x‖` and `u = x/r`. Then 0 < r < 1 and ‖u‖ = 1. By the scaling rule and the circle bound proved above, `q(x) = r²q(u) ≤ 8r² < 8`; at x = 0, q(0) = 0 < 8. So no point of the disc gives 8. Conversely, along the maximizing unit vector v, `q(rv) = 8r² → 8` as r increases to 1. Therefore 8 is the supremum. The candidate points converge to v, whose norm is 1, so v is not in the open disc.

**In Python, line by line.** Plain Python with the `math` module. The snippet samples q around the circle, compares with the hand formula, and then samples three values approaching the unattained supremum on the open disc.

<!-- run:047-07 -->
```python
import math

S = [[6, 2], [2, 6]]


def q(x):
    image = [S[0][0] * x[0] + S[0][1] * x[1], S[1][0] * x[0] + S[1][1] * x[1]]
    return x[0] * image[0] + x[1] * image[1]


print("bound from the entries:", sum(abs(entry) for row in S for entry in row))
for degrees in (0, 30, 45, 60, 90, 135, 180):
    theta = math.radians(degrees)
    x = (math.cos(theta), math.sin(theta))
    print(f"theta = {degrees:3d} degrees   q = {q(x):.6f}   6 + 2 sin(2 theta) = {6 + 2 * math.sin(2 * theta):.6f}")

best = max(q((math.cos(2 * math.pi * i / 3600), math.sin(2 * math.pi * i / 3600))) for i in range(3600))
print("largest of 3600 samples on the circle:", round(best, 6))

v = (1 / math.sqrt(2), 1 / math.sqrt(2))
for k in (10, 100, 1000):
    r = 1 - 1 / k
    print(f"open disc, r = {r}: q = {q((r * v[0], r * v[1])):.6f}   still below 8: {q((r * v[0], r * v[1])) < 8}")
```
<!-- out:047-07 -->
```text
bound from the entries: 16
theta =   0 degrees   q = 6.000000   6 + 2 sin(2 theta) = 6.000000
theta =  30 degrees   q = 7.732051   6 + 2 sin(2 theta) = 7.732051
theta =  45 degrees   q = 8.000000   6 + 2 sin(2 theta) = 8.000000
theta =  60 degrees   q = 7.732051   6 + 2 sin(2 theta) = 7.732051
theta =  90 degrees   q = 6.000000   6 + 2 sin(2 theta) = 6.000000
theta = 135 degrees   q = 4.000000   6 + 2 sin(2 theta) = 4.000000
theta = 180 degrees   q = 6.000000   6 + 2 sin(2 theta) = 6.000000
largest of 3600 samples on the circle: 8.0
open disc, r = 0.9: q = 6.480000   still below 8: True
open disc, r = 0.99: q = 7.840800   still below 8: True
open disc, r = 0.999: q = 7.984008   still below 8: True
```

- `S` is a list of two rows. `q(x)` first computes `image`, the matrix times the vector, one row at a time, then returns the dot product of x with it.
- `sum(abs(entry) for row in S for entry in row)` visits every entry of every row and adds the absolute values: the bound 16.
- In the first loop, `math.radians(degrees)` converts degrees to radians, the unit `math.cos` and `math.sin` expect. `x` is the unit vector at that angle. The two printed columns agree to six decimals at every angle, which confirms the hand formula `6 + 2 sin(2θ)`.
- `best = max(...)` evaluates q at 3600 equally spaced angles and keeps the largest value. One of the samples is exactly 45 degrees, so the result is 8 to six decimals.
- The last loop scales the maximizing direction by r = 0.9, 0.99, 0.999. The values rise toward 8 and the comparison `< 8` prints `True` each time.

**Picture.** Look first at the left panel: the unit circle, with a line segment at each of many directions whose length shows q in that direction. The longest segments point along (1, 1) and the shortest along (1, −1). Then look at the right panel: q against the angle θ in degrees. The curve is `6 + 2 sin(2θ)`; the dashed line at 16 is the entry bound, the dotted line at 8 is the supremum, and the round marker at 45 degrees is the point where the supremum is attained. The square marker at 135 degrees is the minimum, 4. Conclude that the bound 16 is true and loose, the supremum 8 is true and tight, and the maximizer is a specific direction.

![Left: the unit circle with radial segments whose lengths show the quadratic form in each direction. Right: the quadratic form against angle, a sine curve between 4 and 8, with the loose bound 16 and the attained maximum at 45 degrees marked](../../figures/047_sphere_max.png)

**Common mistake.** The wrong move is to write "q is bounded on the sphere, so it has a maximum". Boundedness gives a supremum only. On the open disc the same q is bounded by 8, and the snippet shows three values below 8. The scaling argument in Idea 2 proves that every point of the open disc has value below 8. You notice the gap by asking "which point gives the value?" The repair is the lesson's two extra steps: keep the limit point inside the set (the sphere contains its limit points; the open disc does not) and pass q through the limit (continuity).

**Why a researcher cares.** The largest value of xᵀSx on the unit sphere is the largest eigenvalue of S, as the next sections prove. For a Hessian that number is the largest curvature over all directions. When the Hessian of a quadratic is positive definite (every eigenvalue positive), lesson 048 shows that it sets the largest stable learning rate for gradient descent: convergence from every starting point needs a step size between 0 and two divided by it. The condition matters. For the saddle `x² + 4xy + y²` of the Hessian-test section, the Hessian `[[2, 4], [4, 2]]` has eigenvalues 6 and −2. Along the eigenvector for −2, one gradient-descent step with step size η multiplies the coordinate by `1 − η·(−2) = 1 + 2η`, which is larger than 1 for every η > 0. So no positive step size is stable there: from any start with a nonzero component along that eigenvector the iterates move away from the saddle, and `η < 2/6` does not help. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) states the same rule in the words "SGD is stable only if ηλ < 2 for every direction, so the steepest direction caps the learning rate". The steepest direction there is this section's maximizer.

## A maximizing direction is an eigenvector

Fix any vector w perpendicular to this maximizing v. Consider the normalized curve

```text
c(t) = (v+tw)/‖v+tw‖
     = (v+tw)/√(1+t²‖w‖²).
```

The second expression uses ‖v‖=1 and vᵀw=0. Its denominator is always positive. Differentiating its scalar factor by the rules already proved gives c(0)=v and c′(0)=w; the derivative of the denominator factor at zero is zero. This curve stays on the sphere, so the one-variable function q(c(t)) has a maximum at the interior point t=0.

Fermat's theorem makes its derivative zero. The product rule and symmetry give

```text
0 = [d/dt q(c(t))] at t=0
  = wᵀSv + vᵀSw = 2wᵀSv.
```

Put λ=vᵀSv and choose w=Sv−λv. It is perpendicular to v because vᵀw=λ−λ=0. The preceding identity gives `0=wᵀSv=wᵀ(w+λv)=‖w‖²`, so w=0. Hence `Sv=λv`, with a nonzero real eigenvector and real eigenvalue. A maximizer is not merely a plausible candidate; its constrained directional derivatives force this eigenvector equation.

### Step by step: a maximizing direction is an eigenvector

This part takes the three moves of the section one at a time: the curve that stays on the sphere, the derivative along it, and the choice of w that forces the eigenvector equation. Each is done with numbers for `S = [[6, 2], [2, 6]]`, once at the maximizer and once at a unit vector that is not a maximizer, so that you see the argument both succeed and detect a failure.

#### Idea 1: a curve on the sphere through v with velocity w

**Say it aloud.** Read `c(t) = (v + tw)/‖v + tw‖` as "c of t equals v plus t w, divided by the norm of v plus t w". By meaning: "walk from v in the straight direction w, and at each moment pull the point back onto the unit sphere by dividing by its length". Read `c′(0) = w` as "c prime of zero equals w": "at time zero the curve moves with velocity w".

**How to think about it.** Ask these questions in order.

1. *What kind of object is c?* A function from a real number t to a vector. For every t the output is a unit vector.
2. *Why is a curve needed?* Fermat's theorem (lesson 042) is about a function of one real variable with an interior extremum. The sphere is not an interval. The curve turns "q is largest at v among unit vectors" into "the one-variable function t ↦ q(c(t)) is largest at t = 0".
3. *Why must w be perpendicular to v?* It makes the length formula short: `‖v + tw‖² = 1 + t²‖w‖²`. It is also the only kind of direction a point can move on the sphere at v: moving along v itself changes the length.
4. *What is fixed and what varies?* v and w are fixed. t varies over all real numbers, so t = 0 is an interior point of the domain. That is what Fermat's theorem needs.

**By hand, every step.** First the length formula, in general symbols, using ‖v‖ = 1 and vᵀw = 0.

1. `‖v + tw‖² = (v + tw)ᵀ(v + tw)`. (The squared norm is the dot product of a vector with itself.)
2. `= vᵀv + t·vᵀw + t·wᵀv + t²·wᵀw`. (Distributive law, four products.)
3. `= 1 + 0 + 0 + t²‖w‖²`. (‖v‖ = 1; vᵀw = wᵀv = 0.)
4. So `‖v + tw‖ = √(1 + t²‖w‖²)`, and the quantity under the root is at least 1, so the division is always allowed.

Next, c′(0) = w. Write `c(t) = s(t)·(v + tw)` with the scalar factor `s(t) = (1 + t²‖w‖²)^(−1/2)`.

1. `s(0) = 1^(−1/2) = 1`. So `c(0) = 1·(v + 0) = v`.
2. Differentiate s by the chain rule (lesson 040): `s′(t) = (−1/2)(1 + t²‖w‖²)^(−3/2) · 2t‖w‖²`.
3. At t = 0 the factor 2t is zero, so `s′(0) = 0`.
4. Differentiate c by the product rule: `c′(t) = s′(t)·(v + tw) + s(t)·w`. (The derivative of v + tw in t is w.)
5. At t = 0: `c′(0) = 0·v + 1·w = w`.

With numbers: v = (1, 0) and w = (0, 2), which are perpendicular. `c(t) = (1, 2t)/√(1 + 4t²)`. At t = 1/2: `(1, 1)/√2`, a unit vector. At t = 0: (1, 0).

#### Idea 2: the derivative of q along the curve is 2wᵀSv

**Say it aloud.** Read `0 = wᵀSv + vᵀSw = 2wᵀSv` as "zero equals w transpose S v plus v transpose S w, which equals two w transpose S v". By meaning: "at a maximizer, the rate of change of q in every direction w along the sphere is zero".

**By hand, every step.** The function is `q(c(t)) = c(t)ᵀ S c(t)`.

1. Differentiate by the product rule, treating `c(t)ᵀ` and `S c(t)` as the two factors: `d/dt q(c(t)) = c′(t)ᵀ S c(t) + c(t)ᵀ S c′(t)`. (S is constant.) Why the one-variable product rule may be used on a vector-matrix-vector product: write it out in coordinates, `c(t)ᵀ S c(t) = Σ_i Σ_j S_ij c_i(t) c_j(t)`, a finite sum of terms, each a constant S_ij times a product of two ordinary functions of t. The product rule gives `S_ij [c_i′(t) c_j(t) + c_i(t) c_j′(t)]` for each term. Adding all the first parts gives `c′(t)ᵀ S c(t)`, and adding all the second parts gives `c(t)ᵀ S c′(t)`.
2. At t = 0 substitute c(0) = v and c′(0) = w: `wᵀSv + vᵀSw`.
3. `vᵀSw` is a 1 × 1 result, a number, and a number equals its own transpose: `vᵀSw = (vᵀSw)ᵀ = wᵀSᵀv`. (Transpose of a product reverses the order, lesson 023.)
4. S is symmetric, `Sᵀ = S`, so `wᵀSᵀv = wᵀSv`. This is the place where symmetry is used.
5. So the derivative at 0 is `2wᵀSv`.
6. If v is a maximizer of q on the sphere, then t = 0 is an interior maximum of t ↦ q(c(t)), and Fermat's theorem gives `2wᵀSv = 0`. This holds for every w perpendicular to v.

Numbers, at a vector that is not a maximizer. Take u = (1, 0) and w = (0, 2). `Su = (6, 2)`. `wᵀSu = 0·6 + 2·2 = 4`. The derivative is `2·4 = 8`, not zero. So moving from u toward w increases q at the rate 8: u is not a maximizer. Check by a different route: `q(c(t)) = (1, 2t)S(1, 2t)ᵀ/(1 + 4t²) = (6 + 8t + 24t²)/(1 + 4t²)`. At t = 0 this is 6, and at t = 1/10 it is `(6 + 0.8 + 0.24)/1.04 = 7.04/1.04 ≈ 6.769`. The value rose by about 0.77 over a step of 0.1, consistent with a starting rate of 8 that falls as t grows.

Numbers, at the maximizer. Take v = (1, 1)/√2 and w = (1, −1)/√2. `Sv = (8, 8)/√2`. `wᵀSv = (1·8 + (−1)·8)/2 = 0`. The derivative is zero, as Fermat's theorem requires.

#### Idea 3: the special choice w = Sv − λv

**Say it aloud.** Read `λ = vᵀSv` as "lambda equals v transpose S v": "lambda is the value of q at the unit vector v". Read `w = Sv − λv` as "w equals S v minus lambda v": "what is left of Sv after removing its part along v". Read `Sv = λv` as "S v equals lambda v": "S sends v to a multiple of itself; v is an eigenvector with eigenvalue lambda" (lesson 026).

**How to think about it.** The goal is `Sv = λv`, which is the same as `w = 0`. The proof shows w = 0 by showing its squared length is zero. The questions: Is w perpendicular to v, so that Idea 2 applies to it? What does Idea 2 say for this w? Why is that its squared length?

**By hand, every step.**

1. Perpendicular: `vᵀw = vᵀ(Sv − λv) = vᵀSv − λ·vᵀv`. (Distributive law.)
2. `vᵀSv = λ` by the definition of λ, and `vᵀv = 1`. So `vᵀw = λ − λ = 0`.
3. Idea 2 therefore applies: `wᵀSv = 0`.
4. Rewrite Sv using the definition of w: `Sv = w + λv`. (Add λv to both sides of w = Sv − λv.)
5. Substitute: `0 = wᵀSv = wᵀ(w + λv) = wᵀw + λ·wᵀv`. (Distributive law.)
6. `wᵀv = 0` from step 2, and `wᵀw = ‖w‖²`. So `0 = ‖w‖²`.
7. A vector with zero length is the zero vector (lesson 022). So w = 0, which says `Sv = λv`.
8. v is nonzero because it has length 1. So v is an eigenvector and λ is its eigenvalue, a real number.

Numbers at the non-maximizer u = (1, 0): `λ = uᵀSu = 6`. `w = Su − 6u = (6, 2) − (6, 0) = (0, 2)`. Its squared length is 4, not zero, so u is not an eigenvector. This is the w used in Idea 2, and the rate found there, 8, is `2‖w‖²`: the residual w is the direction in which q increases. Numbers at the maximizer v = (1, 1)/√2: `λ = 8`, `Sv = (8, 8)/√2 = 8v`, so `w = 0`.

**In Python, line by line.** The snippet uses SymPy so that the square roots and the derivative are exact.

<!-- run:047-08 -->
```python
import sympy

t = sympy.symbols("t", real=True)
S = sympy.Matrix([[6, 2], [2, 6]])


def study(name, v, w):
    v = sympy.Matrix(v)
    w = sympy.Matrix(w)
    lam = (v.T * S * v)[0, 0]
    residual = S * v - lam * v
    point = v + t * w
    curve = point / sympy.sqrt((point.T * point)[0, 0])
    value = sympy.simplify((curve.T * S * curve)[0, 0])
    slope = sympy.diff(value, t).subs(t, 0)
    print(name)
    print("  v . w =", (v.T * w)[0, 0], "   lambda = v^T S v =", lam)
    print("  q(c(t)) =", value)
    print("  slope at t = 0:", slope, "   2 w^T S v =", 2 * (w.T * S * v)[0, 0])
    print("  residual S v - lambda v =", list(residual), "   squared length:", (residual.T * residual)[0, 0])


r = sympy.sqrt(2)
study("u = (1, 0), not a maximizer", [1, 0], [0, 2])
study("v = (1, 1)/sqrt(2), the maximizer", [1 / r, 1 / r], [1 / r, -1 / r])
```
<!-- out:047-08 -->
```text
u = (1, 0), not a maximizer
  v . w = 0    lambda = v^T S v = 6
  q(c(t)) = 2*(12*t**2 + 4*t + 3)/(4*t**2 + 1)
  slope at t = 0: 8    2 w^T S v = 8
  residual S v - lambda v = [0, 2]    squared length: 4
v = (1, 1)/sqrt(2), the maximizer
  v . w = 0    lambda = v^T S v = 8
  q(c(t)) = 4*(t**2 + 2)/(t**2 + 1)
  slope at t = 0: 0    2 w^T S v = 0
  residual S v - lambda v = [0, 0]    squared length: 0
```

- `t = sympy.symbols("t", real=True)` creates the symbol t and tells SymPy it is a real number. `S = sympy.Matrix(...)` is an exact matrix.
- Inside `study`, `v.T * S * v` is the product vᵀSv. SymPy returns a 1 × 1 matrix, and `[0, 0]` takes its single entry. After the line, `lam` holds λ.
- `residual = S * v - lam * v` is the vector Sv − λv of Idea 3.
- `point = v + t * w` is the straight-line point, and `curve` divides it by its length: the curve c(t) of Idea 1.
- `value` is q(c(t)) simplified to one fraction. `sympy.diff(value, t).subs(t, 0)` differentiates it in t and then sets t = 0.
- For u the output shows `q(c(t)) = 2*(12*t**2 + 4*t + 3)/(4*t**2 + 1)`, which is the hand result (24t² + 8t + 6)/(4t² + 1) with a factor 2 taken out. The slope at 0 is 8, which equals 2wᵀSu, and the residual is (0, 2) with squared length 4.
- For v the output shows `q(c(t)) = 4*(t**2 + 2)/(t**2 + 1)`, that is (4t² + 8)/(t² + 1), slope 0, and residual (0, 0). The value at t = 0 is 8 and every other t gives less, since `(4t² + 8)/(t² + 1) = 4 + 4/(t² + 1)`.

**Common mistake.** The wrong move is to treat "the slope 2wᵀSv is zero for one perpendicular w" as proof that v is an eigenvector. In the plane there is only one perpendicular direction, so one check is enough there. In ℝ³ there is a whole plane of perpendicular directions, and the slope can vanish along one of them and not along another. For example, with `S = diag(3, 2, 1)` and `v = (1, 1, 0)/√2`: the direction w = (0, 0, 1) gives `wᵀSv = 0`, yet `Sv = (3, 2, 0)/√2` is not a multiple of v. You notice the mistake by computing the residual `Sv − λv`, which tests all directions at once: here λ = 5/2 and the residual is `(1/2, −1/2, 0)/√2`, not zero. The repair is the lesson's choice: use the residual itself as w.

**Why a researcher cares.** The quantity `vᵀSv` for a unit vector v is called the Rayleigh quotient, and the residual `Sv − λv` is how numerical code decides whether a computed eigenvector is good ([lesson 076](../08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) builds algorithms on it). The same idea measures the largest curvature of a loss without forming the Hessian: start from a random unit vector, repeatedly apply the Hessian to it and normalize, and read off vᵀHv. This procedure is called **power iteration**. It needs a condition: it finds the eigenvalue that is largest *in absolute value*, provided that one is strictly larger in absolute value than every other eigenvalue (and the start has a component along its eigenvector, which a random start has with probability one). Recall [lesson 028](../03_linear_algebra/028_symmetric_matrices_and_svd.md): positive semidefinite means `vᵀHv ≥ 0` for every v; indefinite means this form takes both signs. The [Hessian-test section below](#critical-points-and-the-hessian-test) restates these definitions and their eigenvalue tests. For a positive semidefinite Hessian the eigenvalue largest in absolute value is the largest eigenvalue, so under the convergence condition above the procedure finds the largest curvature. For an indefinite Hessian it can find the most negative eigenvalue instead. The usual repair is a shift: apply `H + cI` with a number c large enough that every eigenvalue of `H + cI` is nonnegative, and subtract c from the result. The snippet shows all three cases.

<!-- run:047-19 -->
```python
import numpy as np


def power_iteration(H, start, steps):
    v = start / np.linalg.norm(start)
    for _ in range(steps):
        v = H @ v
        v = v / np.linalg.norm(v)
    return v, v @ H @ v


start = np.array([1.0, 1.0])
for name, H in (("[[6, 2], [2, 6]]   eigenvalues 8, 4  ", np.array([[6.0, 2.0], [2.0, 6.0]])),
                ("diag(2, -10)       eigenvalues 2, -10", np.diag([2.0, -10.0])),
                ("diag(2, -10) + 10I eigenvalues 12, 0 ", np.diag([2.0, -10.0]) + 10 * np.eye(2))):
    v, rayleigh = power_iteration(H, start, 50)
    print(f"{name}: v = {np.round(np.abs(v), 6) + 0.0}   v^T H v = {rayleigh:.6f}")
```
<!-- out:047-19 -->
```text
[[6, 2], [2, 6]]   eigenvalues 8, 4  : v = [0.707107 0.707107]   v^T H v = 8.000000
diag(2, -10)       eigenvalues 2, -10: v = [0. 1.]   v^T H v = -10.000000
diag(2, -10) + 10I eigenvalues 12, 0 : v = [1. 0.]   v^T H v = 12.000000
```

- `power_iteration` divides the start by its length, then 50 times multiplies by H and divides by the new length. It returns the last unit vector and its value vᵀHv.
- For `[[6, 2], [2, 6]]` (both eigenvalues positive) it finds the direction (1, 1)/√2 and the largest eigenvalue 8.
- For `diag(2, −10)` the largest eigenvalue is 2, but it returns −10: the eigenvalue of largest absolute value. Each multiplication scales the second coordinate by 10 and the first by only 2, so the second coordinate wins.
- After the shift by 10 the eigenvalues are 12 and 0, both nonnegative. The procedure returns 12, and 12 − 10 = 2 is the largest eigenvalue of the original matrix.

Each application needs only a product of the Hessian with one vector. When a paper reports "the top Hessian eigenvalue during training", this is the kind of computation behind the number, and the residual is the check that the reported number is an eigenvalue and not a value at an arbitrary direction.

## Induction completes the real spectral theorem

The orthogonal complement v⊥ consists of vectors u with vᵀu=0. Symmetry and Sv=λv imply `vᵀSu=(Sv)ᵀu=λvᵀu=0`. Thus S maps v⊥ into itself. Extend the independent list (v) to a basis of ℝⁿ, then apply Gram–Schmidt, which leaves the initial unit vector v unchanged. Call the remaining orthonormal vectors q₁,…,q_{n−1}. They span v⊥: in this orthonormal basis, a vector perpendicular to v has zero coefficient on v. This also establishes that the complement has dimension n−1.

In those coordinates, the restricted map has matrix `T_ij=q_iᵀSq_j`. It is real symmetric because interchanging i and j leaves the scalar unchanged. Induction on dimension now applies: in dimension one, the single unit coordinate vector is already an eigenvector. For dimension n, the smaller symmetric matrix T has an orthonormal eigenbasis by the induction hypothesis. Converting its coordinate vectors back through the q_i gives orthonormal eigenvectors of S in v⊥. Adjoining v gives n orthonormal eigenvectors.

This proves the **real spectral theorem**. Putting these eigenvectors into the columns of an orthogonal matrix Q and their eigenvalues into a diagonal matrix Λ gives `SQ=QΛ`, hence `S=QΛQᵀ`. Repeated eigenvalues do not obstruct the induction. The proof used completeness, finite-dimensional subsequences, differentiation, and symmetry; no complex polynomial root-existence theorem was needed.

For x=Qz, norm preservation and the decomposition yield `‖x‖²=Σ_i z_i²` and `xᵀSx=Σ_i λ_i z_i²`. In particular,

```text
λ_min ‖x‖² ≤ xᵀSx ≤ λ_max ‖x‖².
```

Both extremes are attained on corresponding unit eigenvectors. This now proves the existence behind the directional bounds used earlier in linear algebra.

### Step by step: induction completes the real spectral theorem

This part first finds the eigenvalues and eigenvectors of a 2 × 2 symmetric matrix completely by hand, assembles `S = QΛQᵀ`, and checks it. Then it walks the induction on that matrix and on a 3 × 3 matrix, so that "restrict to the orthogonal complement" becomes a calculation you can repeat. Last it derives and tests the bounds `λ_min‖x‖² ≤ xᵀSx ≤ λ_max‖x‖²`.

#### Idea 1: eigenvalues and eigenvectors of a 2 × 2 symmetric matrix by hand

**Say it aloud.** Read `S = QΛQᵀ` as "S equals Q, capital lambda, Q transpose". By meaning, reading the factors from right to left as they act on a vector: "express the vector in eigenvector coordinates, scale each coordinate by its eigenvalue, and return to the original coordinates". Read `det(S − λI) = 0` as "the determinant of S minus lambda times the identity equals zero": "lambda is a number for which S − λI sends some nonzero vector to zero" (lesson 026). Say "an orthonormal eigenbasis" for "eigenvectors that have length one, are perpendicular to one another, and are as many as the dimension".

**How to think about it.** Ask these questions in order.

1. *What is asked for?* Numbers λ and nonzero vectors v with Sv = λv. For a 2 × 2 matrix: at most two different numbers and a direction for each.
2. *What is the recipe?* Lesson 026: solve the characteristic equation for λ, then for each λ solve the linear system (S − λI)v = 0 for v.
3. *What is special about a symmetric matrix?* The eigenvalues are real, and eigenvectors for different eigenvalues are perpendicular. The theorem of this section says more: an orthonormal eigenbasis always exists, even when eigenvalues repeat.
4. *What is not unique?* An eigenvector can be multiplied by any nonzero number and stays an eigenvector. A unit eigenvector can still be replaced by its negative. So "the eigenvector" is never quite correct; "an eigenvector" or "the eigen-direction" is.

**By hand, every step.** Use `S = [[6, 2], [2, 6]]`.

1. Form `S − λI = [[6 − λ, 2], [2, 6 − λ]]`. (Subtract λ from each diagonal entry.)
2. Determinant of a 2 × 2 matrix [[a, b], [c, d]] is ad − bc (lesson 026): `(6 − λ)(6 − λ) − 2·2 = (6 − λ)² − 4`.
3. Set it to zero: `(6 − λ)² = 4`.
4. A number whose square is 4 is 2 or −2: `6 − λ = 2` or `6 − λ = −2`.
5. Solve each: `λ = 4` or `λ = 8`.
6. Eigenvector for λ = 8. `S − 8I = [[−2, 2], [2, −2]]`. The first row says `−2v₁ + 2v₂ = 0`, so `v₂ = v₁`. The second row says `2v₁ − 2v₂ = 0`, the same condition. Choose v₁ = 1: the vector (1, 1).
7. Eigenvector for λ = 4. `S − 4I = [[2, 2], [2, 2]]`. Both rows say `2v₁ + 2v₂ = 0`, so `v₂ = −v₁`. Choose v₁ = 1: the vector (1, −1).
8. Check each directly. `S(1, 1) = (6 + 2, 2 + 6) = (8, 8) = 8·(1, 1)`. `S(1, −1) = (6 − 2, 2 − 6) = (4, −4) = 4·(1, −1)`.
9. Perpendicular? `(1, 1)·(1, −1) = 1 − 1 = 0`. Yes.
10. Normalize. Each vector has length `√(1 + 1) = √2`. Divide by it: `q₁ = (1, 1)/√2`, `q₂ = (1, −1)/√2`.
11. Assemble. Put q₁ and q₂ in the columns of Q, and the eigenvalues, in the same order, on the diagonal of Λ: `Q = (1/√2)[[1, 1], [1, −1]]`, `Λ = [[8, 0], [0, 4]]`.

Check by a different route, two of them. First, the trace and determinant (lesson 026): the sum of the eigenvalues, 8 + 4 = 12, equals the trace 6 + 6 = 12; the product, 32, equals the determinant 36 − 4 = 32. Second, multiply out QΛQᵀ. `ΛQᵀ = (1/√2)[[8, 8], [4, −4]]` (row 1 of Qᵀ times 8, row 2 times 4). Then `QΛQᵀ = (1/2)[[1·8 + 1·4, 1·8 + 1·(−4)], [1·8 − 1·4, 1·8 − 1·(−4)]] = (1/2)[[12, 4], [4, 12]] = [[6, 2], [2, 6]]`. It is S.

**In Python, line by line.** The first snippet repeats the check with exact integers in plain Python. It keeps the factor 1/√2 out of the arithmetic: Q = (1/√2)·B with an integer matrix B, so QΛQᵀ = (1/2)·BΛBᵀ.

<!-- run:047-09 -->
```python
from fractions import Fraction


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


S = [[6, 2], [2, 6]]
B = [[1, 1], [1, -1]]
Lam = [[8, 0], [0, 4]]

print("S B      =", matmul(S, B))
print("B Lambda =", matmul(B, Lam))
print("B^T B    =", matmul(transpose(B), B), " so Q^T Q = (1/2) B^T B = identity")
product = matmul(matmul(B, Lam), transpose(B))
print("B Lambda B^T =", product)
print("Q Lambda Q^T =", [[str(Fraction(entry, 2)) for entry in row] for row in product])
print("trace:", S[0][0] + S[1][1], "= 8 + 4      determinant:", S[0][0] * S[1][1] - S[0][1] * S[1][0], "= 8 * 4")
```
<!-- out:047-09 -->
```text
S B      = [[8, 4], [8, -4]]
B Lambda = [[8, 4], [8, -4]]
B^T B    = [[2, 0], [0, 2]]  so Q^T Q = (1/2) B^T B = identity
B Lambda B^T = [[12, 4], [4, 12]]
Q Lambda Q^T = [['6', '2'], ['2', '6']]
trace: 12 = 8 + 4      determinant: 32 = 8 * 4
```

- `matmul(A, B)` multiplies two matrices stored as lists of rows. Entry (i, j) of the product is the sum over k of `A[i][k] * B[k][j]`: row i of A dotted with column j of B (lesson 023).
- `transpose(A)` swaps rows and columns.
- `S B` and `B Lambda` print the same matrix, `[[8, 4], [8, -4]]`. That equality is `SQ = QΛ` with the common factor 1/√2 removed: column 1 says S(1, 1) = 8(1, 1) and column 2 says S(1, −1) = 4(1, −1).
- `B^T B` is `[[2, 0], [0, 2]]`, twice the identity. Dividing by 2 gives QᵀQ = I: the columns of Q are orthonormal. A square matrix with this property is called **orthogonal**; lesson 028 introduced the word, together with the fact that a square Q with QᵀQ = I also has QQᵀ = I (Qᵀ is the inverse of Q). That fact is the step the original text takes from `SQ = QΛ` to `S = QΛQᵀ`: multiply both sides on the right by Qᵀ to get `SQQᵀ = QΛQᵀ`, and replace QQᵀ by I.
- `Fraction(entry, 2)` halves each entry of BΛBᵀ exactly. The result is S.

The second snippet uses NumPy, the array library. `numpy.linalg.eigh` is NumPy's routine for symmetric matrices. Its documentation (source 2) states that it returns the eigenvalues in ascending order, and that column i of the returned matrix is the normalized eigenvector for eigenvalue i.

<!-- run:047-10 -->
```python
import numpy as np

S = np.array([[6.0, 2.0], [2.0, 6.0]])
eigenvalues, Q = np.linalg.eigh(S)
print("eigenvalues:", eigenvalues)
for i in range(2):
    v = Q[:, i]
    if v[0] < 0:
        v = -v
    print(f"eigenvector {i}: {np.round(v, 6)}   S v = {np.round(S @ v, 6)}   lambda v = {np.round(eigenvalues[i] * v, 6)}")
print("Q^T Q is the identity:", np.allclose(Q.T @ Q, np.eye(2)))
print("Q Lambda Q^T equals S:", np.allclose(Q @ np.diag(eigenvalues) @ Q.T, S))
```
<!-- out:047-10 -->
```text
eigenvalues: [4. 8.]
eigenvector 0: [ 0.707107 -0.707107]   S v = [ 2.828427 -2.828427]   lambda v = [ 2.828427 -2.828427]
eigenvector 1: [0.707107 0.707107]   S v = [5.656854 5.656854]   lambda v = [5.656854 5.656854]
Q^T Q is the identity: True
Q Lambda Q^T equals S: True
```

- `np.array([[6.0, 2.0], [2.0, 6.0]])` makes a 2 × 2 array of floating-point numbers. From here on the arithmetic is rounded, not exact.
- `eigenvalues, Q = np.linalg.eigh(S)` returns two things. `eigenvalues` is the array [4, 8], smallest first. `Q` is a 2 × 2 array whose columns are unit eigenvectors in the same order. Note the order: NumPy puts the smallest eigenvalue first, while the hand calculation listed 8 first. Neither is wrong; always check which order a tool uses.
- `Q[:, i]` is column i: "all rows, column i". The `if` line flips the sign when the first component is negative, because a unit eigenvector is determined only up to sign and the library may return either one.
- `S @ v` is the matrix-vector product; `@` is NumPy's multiplication of matrices. The printout shows Sv and λv agree.
- `np.allclose(a, b)` is `True` when all entries agree up to a small rounding tolerance. `np.eye(2)` is the 2 × 2 identity and `np.diag(eigenvalues)` is the diagonal matrix Λ.
- The eigenvector entries 0.707107 are `1/√2` rounded to six decimals.

**Picture.** Look first at the ellipses: they are level curves of the quadratic `(1/2)hᵀSh = 3x² + 2xy + 3y²` in the (x, y) plane, where h = (x, y), each one a set of points with equal value. Then look at the two arrows from the centre. The solid arrow points along the eigenvector (1, 1)/√2 with eigenvalue 8; the dashed arrow points along (1, −1)/√2 with eigenvalue 4. The ellipses are narrow along the solid arrow and long along the dashed arrow: the function rises fastest in the direction of the larger eigenvalue, so a level curve is reached after a shorter distance there. The right panel shows the same function in eigenvector coordinates (z₁, z₂), where it is `4z₁² + 2z₂²` with no cross term, and the ellipse axes lie along the coordinate axes. Conclude that the eigenvectors are the axes of the ellipses, and that a change to eigenvector coordinates removes the cross term.

![Left: elliptical level curves of the quadratic with matrix 6, 2, 2, 6, with a solid arrow along the eigenvector for eigenvalue 8 and a dashed arrow along the eigenvector for eigenvalue 4. Right: the same level curves in eigenvector coordinates, axis-aligned](../../figures/047_eigen_axes.png)

#### Idea 2: the induction, walked on real matrices

**Say it aloud.** Read `v⊥` as "v perp": "the set of all vectors perpendicular to v". Read `T_ij = q_iᵀSq_j` as "T sub i j equals q sub i transpose, S, q sub j": "the matrix of S acting inside v perp, written in the coordinates q₁ to q_{n−1}". Say "S maps v perp into itself" for "if u is perpendicular to v, then Su is also perpendicular to v".

**How to think about it.** Induction on the dimension n is a proof in two parts. The base case shows the statement for n = 1. The step shows: if the statement holds for every symmetric matrix of size n − 1, then it holds for every symmetric matrix of size n. The questions for the step, in order:

1. *Where does the first eigenvector come from?* From the previous two sections: a maximizer v of q on the sphere exists and satisfies Sv = λv.
2. *Why can the problem shrink?* Because S never moves a vector of v⊥ out of v⊥. Proof with reasons: for u with vᵀu = 0, `vᵀ(Su) = (Sᵀv)ᵀu` (transpose of a product) `= (Sv)ᵀu` (symmetry) `= (λv)ᵀu` (eigenvector equation) `= λ·vᵀu = 0`.
3. *What is the smaller problem?* The same matrix S, restricted to v⊥, which has dimension n − 1. In an orthonormal basis of v⊥ it is the (n − 1) × (n − 1) matrix T, and T is symmetric: `T_ji = q_jᵀSq_i = (q_jᵀSq_i)ᵀ = q_iᵀSᵀq_j = q_iᵀSq_j = T_ij`.
4. *What does the induction hypothesis give?* An orthonormal eigenbasis of T. Each eigenvector of T is a list of n − 1 coefficients; using them to combine q₁, …, q_{n−1} gives an eigenvector of S inside v⊥. Why this works is written out, step by step, after the 2 × 2 walk below.
5. *Where is each hypothesis used?* Symmetry is used three times: to get the eigenvector (previous section), to show v⊥ is mapped into itself, and to show T is symmetric. Without symmetry all three fail; lesson 026's matrix `[[1, 1], [0, 1]]` has only one eigen-direction.

**By hand, every step.** Walk the step for `S = [[6, 2], [2, 6]]`, n = 2.

1. The maximizer is `v = (1, 1)/√2` with λ = 8 (earlier sections).
2. v⊥ is the set of (u₁, u₂) with u₁ + u₂ = 0: the line through (1, −1). An orthonormal basis of it is the single vector `q₁ = (1, −1)/√2`.
3. Check that S keeps this line: `S(1, −1) = (4, −4)`, still on the line.
4. The restricted matrix is 1 × 1: `T = q₁ᵀSq₁ = (1, −1)·(4, −4)/2 = (4 + 4)/2 = 4`.
5. Base case: a 1 × 1 matrix [4] has eigenvector (1) with eigenvalue 4.
6. Convert back: coefficient 1 on q₁ gives the eigenvector `q₁ = (1, −1)/√2` of S with eigenvalue 4.
7. Adjoin v: the orthonormal eigenbasis is v, q₁ with eigenvalues 8, 4. It agrees with Idea 1.

**By hand, every step.** The lift in general symbols: why an eigenvector of the small matrix T gives an eigenvector of S. Here (v, q₁, …, q_{n−1}) is an orthonormal basis of ℝⁿ, `T_ij = q_iᵀSq_j`, and c = (c₁, …, c_{n−1}) satisfies `Tc = μc`.

1. Define the lifted vector `u = Σ_j c_j q_j`. It lies in v⊥, because each q_j does and `vᵀu = Σ_j c_j vᵀq_j = 0`. (Distributive law.)
2. Expand Su in the orthonormal basis: `Su = (vᵀSu)v + Σ_i (q_iᵀSu) q_i`. (In an orthonormal basis, the coefficient of a vector on a basis vector is their dot product, lesson 027.)
3. The coefficient on v is zero: u is in v⊥ and S maps v⊥ into v⊥, so `vᵀSu = 0`. *This is the place where "S maps v⊥ into itself" is used.* So `Su = Σ_i (q_iᵀSu) q_i`.
4. Compute each remaining coefficient: `q_iᵀSu = q_iᵀS(Σ_j c_j q_j) = Σ_j (q_iᵀSq_j) c_j = Σ_j T_ij c_j = (Tc)_i`. (Distributive law, then the definition of T, then the definition of a matrix-vector product.)
5. Use `Tc = μc`: `(Tc)_i = μc_i`.
6. Substitute: `Su = Σ_i μc_i q_i = μ Σ_i c_i q_i = μu`. And u ≠ 0 because c ≠ 0 and the q_i are independent. So u is an eigenvector of S with eigenvalue μ.
7. Orthonormality is kept. For two lifted vectors `u = Σ_i c_i q_i` and `u′ = Σ_j c′_j q_j`: `uᵀu′ = Σ_i Σ_j c_i c′_j q_iᵀq_j = Σ_i c_i c′_i = cᵀc′`, because `q_iᵀq_j` is 1 when i = j and 0 otherwise. So orthonormal vectors c lift to orthonormal vectors u.
8. Each lifted vector is perpendicular to v (step 1), and v is a unit vector. So v together with the n − 1 lifted vectors is a list of n orthonormal eigenvectors of S.

Check by a different route with the 2 × 2 walk above: n − 1 = 1, T = [4], c = (1), μ = 4. Step 6 gives `u = 1·q₁ = (1, −1)/√2`, and directly `Su = (4, −4)/√2 = 4u`. The snippet below checks the same steps numerically for a 3 × 3 matrix.

**In Python, line by line.** The snippet performs the same step for a 3 × 3 matrix, where the restricted matrix T is 2 × 2 and the shrinking is visible. It uses NumPy. The call `np.linalg.eigh(S)` computes all three eigenvalues and all three eigenvector columns. The next two lines select the largest eigenvalue and its eigenvector to stand in for the proof's maximizer. The orthonormal basis of v⊥ comes from `numpy.linalg.qr`. Its LAPACK implementation uses Householder reflectors (source 3): linear maps that reflect vectors across a plane, generalized to higher dimensions. This supplies the orthonormal basis that the proof constructs with Gram–Schmidt; it is a different algorithm. The columns of the first output are orthonormal. Its first column is the first input column divided by its length, up to sign.

<!-- run:047-11 -->
```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
S = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]])


def clean(a):
    return np.round(a, 4) + 0.0


values, vectors = np.linalg.eigh(S)
lam = values[-1]
v = vectors[:, -1]
print("top eigenvalue:", clean(lam), "  v:", clean(np.abs(v)))

start = np.column_stack([v, np.eye(3)[:, 0], np.eye(3)[:, 1]])
basis, _ = np.linalg.qr(start)
complement = basis[:, 1:]
print("v^T (complement basis):", clean(np.abs(v @ complement)))
print("v^T S (complement basis):", clean(np.abs(v @ S @ complement)))

T = complement.T @ S @ complement
print("T =")
print(clean(T))
print("T is symmetric:", np.allclose(T, T.T), "  shape:", T.shape)

small_values, small_vectors = np.linalg.eigh(T)
print("eigenvalues of T:", clean(small_values))
for i in range(2):
    lifted = complement @ small_vectors[:, i]
    print(f"  lifted eigenvector {i}: S x - lambda x has norm {np.linalg.norm(S @ lifted - small_values[i] * lifted):.1e},"
          f"  v . x = {abs(v @ lifted):.1e}")
print("all eigenvalues of S:", clean(values))
```
<!-- out:047-11 -->
```text
top eigenvalue: 5.0   v: [0. 0. 1.]
v^T (complement basis): [0. 0.]
v^T S (complement basis): [0. 0.]
T =
[[ 2. -1.]
 [-1.  2.]]
T is symmetric: True   shape: (2, 2)
eigenvalues of T: [1. 3.]
  lifted eigenvector 0: S x - lambda x has norm 0.0e+00,  v . x = 0.0e+00
  lifted eigenvector 1: S x - lambda x has norm 0.0e+00,  v . x = 0.0e+00
all eigenvalues of S: [1. 3. 5.]
```

- `np.set_printoptions(precision=4, suppress=True)` changes how NumPy prints arrays. The NumPy manual (source 3) says `precision` is the "number of digits of precision for floating point output"; with the default `floatmode` it prints "at most `precision` fractional digits" and fewer when fewer suffice, which is why `[0. 0. 1.]` shows no trailing zeros. `suppress=True` prints in fixed-point notation, so a tiny rounding leftover such as 1e-17 prints as `0.`. These options affect printed arrays only: the f-string format `:.1e` in the loop is ordinary Python formatting and still prints `0.0e+00` in scientific notation. `clean` rounds and adds 0.0 so that a rounded negative zero prints as `0.`.
- `values[-1]` and `vectors[:, -1]` take the last eigenvalue and the last column: the largest eigenvalue and its eigenvector, because `eigh` sorts in ascending order. Here λ = 5 and v = (0, 0, 1) up to sign. `np.abs` removes the sign from the printout.
- `np.eye(3)` is the 3 × 3 identity, and `np.eye(3)[:, 0]` and `np.eye(3)[:, 1]` are its first two columns, the coordinate vectors (1, 0, 0) and (0, 1, 0). `np.column_stack([v, np.eye(3)[:, 0], np.eye(3)[:, 1]])` builds a 3 × 3 array whose columns are v and those two coordinate vectors: the "extend to a basis" step of the proof.
- `basis, _ = np.linalg.qr(start)` orthonormalizes those columns. The name `_` receives the second output, which is not needed. `complement = basis[:, 1:]` keeps columns 1 and 2: an orthonormal basis of v⊥, an array with 3 rows and 2 columns.
- `v @ complement` prints zeros: the basis vectors are perpendicular to v. `v @ S @ complement` prints zeros: S maps v⊥ into v⊥.
- `T = complement.T @ S @ complement` is the 2 × 2 matrix with entries `q_iᵀSq_j`. It is symmetric. It prints as `[[2, -1], [-1, 2]]`: the upper-left block `[[2, 1], [1, 2]]` of S, written in a basis in which one basis vector came out of `qr` with a minus sign. The sign of the off-diagonal entry depends on that choice of basis; the eigenvalues of T do not.
- `np.linalg.eigh(T)` solves the smaller problem: eigenvalues 1 and 3. `complement @ small_vectors[:, i]` converts each small eigenvector back to a vector of ℝ³. The printed norms of `S x − λ x` are at rounding level, and each lifted vector is perpendicular to v.
- The last line shows all three eigenvalues of S: 1, 3 and 5. The two found inside v⊥ plus the top one.

#### Idea 3: the eigenvalue bounds on the quadratic form

**Say it aloud.** Read `λ_min ‖x‖² ≤ xᵀSx ≤ λ_max ‖x‖²` as "lambda min times the squared norm of x is at most x transpose S x, which is at most lambda max times the squared norm of x". By meaning: "per unit of squared length, the quadratic form is never below the smallest eigenvalue and never above the largest".

**By hand, every step.** Use S as before and x = (3, 1).

1. Change to eigenvector coordinates: `z = Qᵀx`. `z₁ = q₁ᵀx = (3 + 1)/√2 = 4/√2`. `z₂ = q₂ᵀx = (3 − 1)/√2 = 2/√2`.
2. Squared coordinates: `z₁² = 16/2 = 8`, `z₂² = 4/2 = 2`.
3. Norm preserved: `z₁² + z₂² = 10`, and `‖x‖² = 9 + 1 = 10`. They agree, because Q is orthogonal.
4. The form in eigenvector coordinates: `xᵀSx = λ₁z₁² + λ₂z₂² = 8·8 + 4·2 = 64 + 8 = 72`. Reason: `xᵀSx = xᵀQΛQᵀx = (Qᵀx)ᵀΛ(Qᵀx) = zᵀΛz`, and Λ is diagonal.
5. Check directly: `Sx = (6·3 + 2·1, 2·3 + 6·1) = (20, 12)`, and `xᵀSx = 3·20 + 1·12 = 72`. It agrees.
6. The bounds: replace each eigenvalue by the smallest, 4: `4·8 + 4·2 = 40 ≤ 72`. Replace each by the largest, 8: `8·8 + 8·2 = 80 ≥ 72`. So `4·10 ≤ 72 ≤ 8·10`.

The general argument is step 6 with letters: each `z_i²` is nonnegative, so replacing every `λ_i` by `λ_min` can only lower the sum `Σ λ_i z_i²`, and replacing every one by `λ_max` can only raise it.

**Common mistake.** The wrong move is to pair eigenvalues with the wrong eigenvectors, by sorting the eigenvalues and leaving the columns of Q in their old order. With `Λ = diag(4, 8)` and Q still holding (1, 1)/√2 first, the product is `QΛQᵀ = (1/2)[[4 + 8, 4 − 8], [4 − 8, 4 + 8]] = [[6, −2], [−2, 6]]`: the off-diagonal sign is wrong, and the matrix is not S. You notice it by checking `S @ Q[:, i]` against `eigenvalues[i] * Q[:, i]` for each i, as the NumPy snippet does. The repair is to reorder eigenvalues and columns together, with one index list applied to both.

**Why a researcher cares.** The decomposition `S = QΛQᵀ` is how every statement about "directions of curvature" is made precise. In eigenvector coordinates a quadratic loss separates into independent one-dimensional problems, one per eigenvalue, and that is how lesson 048 analyses gradient descent. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) uses the ratio of largest to smallest eigenvalue, the condition number, which is 100 for its function (lesson 029 defines the condition number as σ_max/σ_min, and for a symmetric matrix the singular values are the absolute values of the eigenvalues, lesson 028; so for a positive definite matrix such as this Hessian it is the ratio of largest to smallest eigenvalue, while for a symmetric matrix with a negative eigenvalue it uses absolute values, `|λ|_max/|λ|_min`, so `[[2, 4], [4, 2]]` with eigenvalues 6 and −2 has condition number 6/2 = 3, not 6/(−2) = −3), to explain why plain gradient descent "zigzags in y and crawls in x". The main tutorial's [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md) develops eigen-decomposition and the singular value decomposition further. A common research error is to report "the eigenvalues of the Hessian" of a matrix that is not symmetric because of an implementation bug, and to get complex numbers or an inconsistent order; checking symmetry and the residuals first prevents it.

## Directional curvature yields vector Taylor approximation

For a C² function f near a and a small fixed increment h, define the one-variable restriction g(t)=f(a+th). Keep the segment, and a neighborhood of it, inside the domain. The multivariable chain rule gives

```text
g′(t) = ∇f(a+th)ᵀh
g″(t) = hᵀH_f(a+th)h
```

This second derivative is the curvature along that straight path, measured using its parameter t. A unit h separates direction from length; scaling h scales the second derivative quadratically.

Apply the one-variable Taylor theorem of degree one between t=0 and t=1. For some θ∈(0,1),

```text
f(a+h) = f(a) + ∇f(a)ᵀh + (1/2)hᵀH_f(a+θh)h
       = f(a) + ∇f(a)ᵀh + (1/2)hᵀH_f(a)h + R(h).
```

This implies `R(h)=o(‖h‖²)`, meaning `|R(h)|/‖h‖²→0` for nonzero h. Indeed, let d(h) be the largest absolute entry difference between H_f(a+θh) and H_f(a). Continuity of its finitely many entries and `‖θh‖≤‖h‖` give d(h)→0, even though θ can depend on h. Then

```text
|R(h)| ≤ (1/2)d(h)(Σ_i |h_i|)²
       ≤ (n/2)d(h)‖h‖².
```

The last inequality is Cauchy–Schwarz. This uniform error control over all small vectors is stronger than checking separate coordinate directions. No third derivatives are needed for this second-order little-o statement.

### Step by step: directional curvature and the vector Taylor approximation

This part reduces a function of several variables to a function of one variable along a line, differentiates it twice with every chain-rule step shown, and then builds the second-order model for `g(x, y) = x²y³` at (1, 2) with numbers. It ends by measuring how the error of the model shrinks.

**A correction to the text above.** "Scaling h scales the second derivative quadratically" needs the evaluation point held fixed. At t = 0 all restrictions pass through a, so `hᵀH_f(a)h` scales quadratically. At a fixed nonzero t, changing h also changes the point a + th where the Hessian is evaluated. Item 4 below gives the full rule.

#### Idea 1: restrict to a line, then differentiate twice

**Say it aloud.** Read `g(t) = f(a + th)` as "g of t equals f at a plus t h": "the value of f at the point reached from a by moving a fraction t of the increment h". Read `g′(t) = ∇f(a + th)ᵀh` as "g prime of t equals the gradient of f at a plus t h, transposed, times h": "the gradient at the current point, dotted with the direction of travel". Read `g″(t) = hᵀH_f(a + th)h` as "g double prime of t equals h transpose, the Hessian of f at a plus t h, h": "the Hessian's quadratic form at the current point, evaluated on the direction of travel". (This letter g is the lesson's name for the one-variable restriction. The worked example below calls its two-variable function `x²y³` by the name g as in earlier sections, and calls the restriction φ to keep the two apart.)

**How to think about it.** Ask these questions in order.

1. *What kind of object is the restriction?* A function of one real number t. The point a and the increment h are fixed. So every one-variable theorem (the mean value theorem, Taylor's theorem of lesson 042) can be applied to it.
2. *What do t = 0 and t = 1 mean?* t = 0 is the base point a. t = 1 is the point a + h. The values between them are the points of the straight segment from a to a + h.
3. *Why must the segment stay in the domain?* The restriction is defined only where f is. The theorems need it on the whole interval from 0 to 1.
4. *What changes if h is doubled?* At t = 0 the first derivative doubles and the second derivative is multiplied by four. Both are evaluated at the same base point a. In general, name the restriction `φ_h(t) = f(a + th)`. Then `φ_{2h}(t) = φ_h(2t)`, so the one-variable chain rule gives `φ′_{2h}(t) = 2φ′_h(2t)` and `φ″_{2h}(t) = 4φ″_h(2t)`. Say: "Doubling the direction means following the same line twice as fast." The argument 2t matters: with f(x) = x³ and a = 1, `φ_h(t) = (1 + th)³`, `φ′_h(t) = 3h(1 + th)²`, and `φ″_h(t) = 6h²(1 + th)`. At t = 1, h = 1 gives derivatives 12 and 12, while h = 2 gives 54 and 72. Those are not two and four times the first pair.
5. *What is it not saying?* `hᵀHh` is not "the curvature" in a single fixed sense. It is the second derivative along this line with this parametrization. Only for a unit vector h is it the curvature per unit distance in that direction.

**By hand, every step.** The derivation, in two variables with a = (a₁, a₂) and h = (h₁, h₂). The point at time t is `(a₁ + th₁, a₂ + th₂)`.

1. `φ(t) = f(a₁ + th₁, a₂ + th₂)`. (Definition of the restriction.)
2. The inner functions are `t ↦ a₁ + th₁` with derivative h₁, and `t ↦ a₂ + th₂` with derivative h₂.
3. Multivariable chain rule (lesson 046): `φ′(t) = f_x(a + th)·h₁ + f_y(a + th)·h₂`. Each partial derivative is multiplied by the rate of its own input.
4. Recognize the dot product: `φ′(t) = ∇f(a + th)ᵀh`.
5. Differentiate again. φ′ is a sum of two terms; h₁ and h₂ are constants. Apply the chain rule to `t ↦ f_x(a + th)`: its derivative is `f_xx·h₁ + f_xy·h₂`, with the second partials evaluated at a + th.
6. Apply the chain rule to `t ↦ f_y(a + th)`: its derivative is `f_yx·h₁ + f_yy·h₂`.
7. Combine: `φ″(t) = (f_xx h₁ + f_xy h₂)h₁ + (f_yx h₁ + f_yy h₂)h₂`.
8. Expand: `φ″(t) = f_xx h₁² + f_xy h₁h₂ + f_yx h₁h₂ + f_yy h₂²`.
9. Recognize the quadratic form: this is `hᵀH_f(a + th)h`. With equal mixed partials (f is C²) the two middle terms merge: `f_xx h₁² + 2f_xy h₁h₂ + f_yy h₂²`.

Now the numbers. For `g(x, y) = x²y³` at a = (1, 2), the first section found `g(a) = 8`, `∇g(a) = (16, 12)` and `H = [[16, 24], [24, 12]]`. Take h = (1/10, 1/10).

1. Linear term: `∇g(a)ᵀh = 16·(1/10) + 12·(1/10) = 1.6 + 1.2 = 2.8`.
2. Quadratic form: `hᵀHh = 16·(1/100) + 2·24·(1/100) + 12·(1/100) = 0.16 + 0.48 + 0.12 = 0.76`.
3. Half of it: `(1/2)·0.76 = 0.38`.
4. First-order model: `8 + 2.8 = 10.8`.
5. Second-order model: `8 + 2.8 + 0.38 = 11.18`.
6. Exact value: `g(1.1, 2.1) = 1.1²·2.1³ = 1.21·9.261 = 11.20581`.
7. Error of the first-order model: `11.20581 − 10.8 = 0.40581`.
8. Error of the second-order model: `11.20581 − 11.18 = 0.02581`. This number is the remainder R(h) of the lesson's formula.

Check by a different route: the first-order error should be close to the quadratic term, since that is the largest thing the first-order model leaves out. It is: 0.40581 against 0.38.

#### Idea 2: the remainder is small compared with ‖h‖²

**Say it aloud.** Read `R(h) = o(‖h‖²)` as "R of h is little o of the squared norm of h". By meaning: "the remainder divided by the squared length of the increment tends to zero as the increment shrinks". Do not read it as "R is about ‖h‖²" or "R is at most ‖h‖²": little-o says R is eventually smaller than *any* fixed multiple of ‖h‖², however small the multiple.

**How to think about it.** Taylor's theorem of lesson 042, applied to φ between t = 0 and t = 1, gives an exact formula with the Hessian evaluated at an unknown point a + θh of the segment. The model uses the Hessian at a instead. So the remainder is exactly `R(h) = (1/2)hᵀ[H(a + θh) − H(a)]h`: half the quadratic form of the *difference* between two Hessians. The question is how large a quadratic form can be when every entry of its matrix is small. The answer is the lesson's two-line bound.

**By hand, every step.** Let D be the difference matrix and d the largest absolute value among its entries.

1. `|hᵀDh| = |Σ_i Σ_j D_ij h_i h_j|`. (Definition of the quadratic form.)
2. `≤ Σ_i Σ_j |D_ij||h_i||h_j|`. (Triangle inequality: the absolute value of a sum is at most the sum of absolute values.)
3. `≤ d · Σ_i Σ_j |h_i||h_j|`. (Each |D_ij| is at most d.)
4. `= d · (Σ_i |h_i|)(Σ_j |h_j|) = d · (Σ_i |h_i|)²`. (A double sum of products factors into a product of sums.)
5. `Σ_i |h_i| = Σ_i |h_i|·1 ≤ √(Σ_i h_i²)·√(Σ_i 1²) = ‖h‖·√n`. (Cauchy–Schwarz, lesson 022, applied to the vector of absolute values and the all-ones vector.)
6. Square it: `(Σ_i |h_i|)² ≤ n‖h‖²`.
7. Combine and halve: `|R(h)| ≤ (1/2)·d·n‖h‖² = (n/2)·d(h)·‖h‖²`.
8. Divide by ‖h‖²: `|R(h)|/‖h‖² ≤ (n/2)·d(h)`. As h → 0, the point a + θh tends to a (because 0 < θ < 1), and the Hessian entries are continuous, so d(h) → 0. This is the place where the C² hypothesis is used. The quotient tends to 0, which is the statement R(h) = o(‖h‖²).

With the numbers above, n = 2 and h = (1/10, 1/10): `‖h‖² = 2/100 = 0.02`, and `|R(h)|/‖h‖² = 0.02581/0.02 = 1.2905`. The snippet below shows this quotient falling toward zero as h shrinks.

**In Python, line by line.** Plain Python with exact fractions. The snippet halves h four times and prints both errors and the quotient `|R(h)|/‖h‖²`.

<!-- run:047-12 -->
```python
from fractions import Fraction


def g(x, y):
    return x**2 * y**3


a = (Fraction(1), Fraction(2))
value = g(*a)
gradient = (2 * a[0] * a[1] ** 3, 3 * a[0] ** 2 * a[1] ** 2)
hessian = [[2 * a[1] ** 3, 6 * a[0] * a[1] ** 2],
           [6 * a[0] * a[1] ** 2, 6 * a[0] ** 2 * a[1]]]
print("value", value, " gradient", [str(c) for c in gradient], " Hessian", [[str(c) for c in row] for row in hessian])

previous = None
for halvings in range(5):
    h = (Fraction(1, 10) / 2**halvings, Fraction(1, 10) / 2**halvings)
    linear = gradient[0] * h[0] + gradient[1] * h[1]
    quadratic = sum(hessian[i][j] * h[i] * h[j] for i in range(2) for j in range(2)) / 2
    exact = g(a[0] + h[0], a[1] + h[1])
    error_1 = exact - (value + linear)
    error_2 = exact - (value + linear + quadratic)
    squared_norm = h[0] ** 2 + h[1] ** 2
    line = (f"h1 = h2 = {float(h[0]):.5f}  first-order error {float(error_1):.7f}"
            f"  second-order error {float(error_2):.8f}  R/|h|^2 = {float(error_2 / squared_norm):.5f}")
    if previous is not None:
        line += f"  ratios {float(previous[0] / error_1):.2f}, {float(previous[1] / error_2):.2f}"
    print(line)
    previous = (error_1, error_2)
```
<!-- out:047-12 -->
```text
value 8  gradient ['16', '12']  Hessian [['16', '24'], ['24', '12']]
h1 = h2 = 0.10000  first-order error 0.4058100  second-order error 0.02581000  R/|h|^2 = 1.29050
h1 = h2 = 0.05000  first-order error 0.0981753  second-order error 0.00317531  R/|h|^2 = 0.63506  ratios 4.13, 8.13
h1 = h2 = 0.02500  first-order error 0.0241438  second-order error 0.00039376  R/|h|^2 = 0.31501  ratios 4.07, 8.06
h1 = h2 = 0.01250  first-order error 0.0059865  second-order error 0.00004902  R/|h|^2 = 0.15688  ratios 4.03, 8.03
h1 = h2 = 0.00625  first-order error 0.0014905  second-order error 0.00000612  R/|h|^2 = 0.07828  ratios 4.02, 8.02
```

- `a = (Fraction(1), Fraction(2))` is the base point. `g(*a)` passes the two entries of `a` as the two arguments; `value` holds 8.
- `gradient` and `hessian` use the formulas derived by hand in the first section: (2xy³, 3x²y²) and [[2y³, 6xy²], [6xy², 6x²y]]. The first `print` shows 8, (16, 12) and [[16, 24], [24, 12]].
- In the loop, `h` is (1/10, 1/10) divided by 1, 2, 4, 8, 16.
- `linear` is ∇g(a)ᵀh. `quadratic` is (1/2)hᵀHh, written as a sum over all four index pairs (i, j); the cross term is counted twice, once as (0, 1) and once as (1, 0).
- `exact` is the true value at a + h. `error_1` and `error_2` are the errors of the two models; `error_2` is R(h).
- `squared_norm` is ‖h‖², and `error_2 / squared_norm` is the quotient that little-o is about.
- `previous` remembers the errors of the line before, so that the ratio "error before halving divided by error after halving" can be printed.
- Reading the output: the first line reproduces the hand values 0.40581 and 0.02581. Each halving of h divides the first-order error by about 4 and the second-order error by about 8. The quotient R/‖h‖² halves each time, on its way to zero.

A ratio of about 8 means the remainder behaves like a multiple of ‖h‖³. That is more than the theorem promises. The theorem promises only o(‖h‖²), because it assumes only C². This g has continuous third derivatives too, and for such functions the remainder is of third order. Do not quote the stronger rate for a function that is only C².

**Picture.** Look first at the two straight lines of markers. The horizontal axis is the length ‖h‖ of the increment and the vertical axis is the absolute error of a model, both on logarithmic scales, so a power law appears as a straight line and its slope is the power. The circles are the first-order model: slope 2. The squares are the second-order model: slope 3. The grey guide lines show exact slopes 2 and 3 for comparison. Conclude two things. The second-order model is more accurate at every length shown. And its advantage grows as h shrinks: each halving of ‖h‖ gains another factor of two.

![Log-log plot of model error against increment length for the function x squared y cubed at the point 1, 2. Circles for the first-order model fall on a line of slope 2 and squares for the second-order model on a line of slope 3](../../figures/047_taylor_error.png)

**Common mistake.** Two wrong moves produce wrong numbers in the quadratic term. The first drops the factor one half: it gives `8 + 2.8 + 0.76 = 11.56`, with error `11.56 − 11.20581 = 0.35419`, about fourteen times the correct model's 0.02581. The second counts the cross term once instead of twice: `(1/2)(0.16 + 0.24 + 0.12) = 0.26`, giving 11.06 with error 0.146. You notice either mistake with the halving test above: a correct second-order model has errors that fall by about 8 per halving, and a model with a wrong quadratic term falls only by about 4, because an error of second order remains. The repair for the cross term is to sum over all index pairs (i, j), as the snippet does, so that (0, 1) and (1, 0) are both counted.

**Why a researcher cares.** The second-order model is the working approximation of optimization theory. Substitute the gradient step `h = −αg` into it: `f(x − αg) ≈ f(x) − α‖g‖² + (α²/2)gᵀHg`. The first correction lowers the loss in proportion to α; the second raises it in proportion to α² when the curvature gᵀHg is positive. For small α the first wins, and for large α the second wins. That one line is the reason a learning rate can be too large, and lesson 048 turns it into the exact threshold. It is also why [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) can make a Transformer fail by starting with a learning rate that is too large and fix it with warmup. The model is local: it describes the loss near the current parameters only. Papers that draw conclusions about a whole training run from one quadratic model at one point are using it outside its range.

## Critical points and the Hessian test

A **local minimum** at a means f(a+h)≥f(a) for all sufficiently small allowed h; it is **strict** when the inequality is strict for nonzero h. Reverse inequalities define a local maximum. A **critical point** here means an interior differentiable point with ∇f(a)=0. At any interior differentiable local extremum, restrict f to each coordinate line and apply Fermat's theorem. All partial derivatives vanish, so criticality is necessary. Boundary extrema or nondifferentiable extrema need separate treatment.

At a C² critical point, Taylor's linear term vanishes. Write H=H_f(a). A symmetric H is **positive definite** when hᵀHh>0 for every nonzero h, **negative definite** when it is always negative, and **indefinite** when it takes both signs. Positive or negative **semidefinite** allows zero as well as its one permitted sign. Spectral coordinates show that positive definiteness is equivalent to all eigenvalues being positive, with analogous sign statements for the other cases.

If H is positive definite, its smallest eigenvalue μ is positive. For sufficiently small h, the Taylor remainder obeys `|R(h)|≤(μ/4)‖h‖²`. Consequently,

```text
f(a+h)−f(a) ≥ (μ/2)‖h‖² − (μ/4)‖h‖²
             = (μ/4)‖h‖² > 0       when h≠0.
```

Thus a is a strict local minimum. Apply this argument to −f for a negative-definite Hessian and a strict local maximum. If H is indefinite, take unit eigenvectors with positive and negative eigenvalues. Along increments t times these vectors, the quadratic term has the respective sign and dominates the o(t²) remainder for small nonzero t. Every neighborhood therefore contains both larger and smaller function values: a is a **saddle point**.

At a local minimum, the Hessian must at least be positive semidefinite: along any fixed direction w, divide `f(a+tw)−f(a)≥0` by t² and let t→0, obtaining `wᵀHw/2≥0`. This necessary condition is not sufficient. At the origin, both `x⁴+y²` and `−x⁴+y²` have Hessian diag(0,2). The first has a strict minimum; the second is a saddle because its x-axis values are negative and y-axis values positive. Zero second-order curvature leaves higher-order terms undecided.

These tests concern a neighborhood. For f(x)=x²−x⁴, zero has positive second derivative and is a strict local minimum, yet f(2)=−12<f(0). A Hessian test at one point proves neither a global optimum nor global convexity. Convexity means lying at or below every chord; a convex domain contains the entire segment between each pair of its points. Here f(−2)=f(2)=−12, while f(0)=0 lies above their chord, so the function is not convex on ℝ.

### Step by step: critical points and the Hessian test

This part states the test as a procedure with its conditions, runs it by hand on three quadratic shapes (a bowl, a saddle, and a trough with one flat direction), draws them, then slows down the three proofs behind the test, and then lists exactly what the test does not decide, with an example for each item.

**A correction to the text above.** The phrase "higher-order terms" means the remainder beyond the quadratic model here. C² guarantees `R(h) = o(‖h‖²)`; it does not guarantee third or higher derivatives or an expansion into integer powers. Problem 4 below gives a C² example with a remainder of order 5/2.

#### Idea 1: the procedure and its conditions

**Say it aloud.** Read `∇f(a) = 0` as "the gradient of f at a equals the zero vector": "every partial derivative is zero at a; a is a critical point". Read `hᵀHh > 0 for every nonzero h` as "h transpose H h is positive for every nonzero h": "the second derivative along every line through the point is positive; H is positive definite". Say "positive semidefinite" when the form is ≥ 0 for every h, so zero is allowed. Say "indefinite" when the form is positive for some h and negative for another. Do not say "the Hessian is positive" for "positive definite": a matrix with all entries positive can be indefinite, as the example `[[2, 4], [4, 2]]` below shows.

**How to think about it.** Ask these questions in order, and stop at the first one that fails.

1. *Is the point interior, and is f C² near it?* If the point is on the boundary of the domain, or f has a kink there, the test does not apply.
2. *Is the gradient zero at the point?* If not, the point is not a local extremum at all (Fermat's theorem along each coordinate line), and the eigenvalues of the Hessian say nothing about extrema there.
3. *What are the signs of the Hessian's eigenvalues at the point?* The Hessian is symmetric, so by the spectral theorem it has n real eigenvalues.
4. *Which row of the table applies?*

| Eigenvalues of H at the critical point | Verdict | Why |
|---|---|---|
| all positive (positive definite) | strict local minimum | the quadratic term is at least (μ/2)‖h‖² with μ the smallest eigenvalue, and the remainder is smaller |
| all negative (negative definite) | strict local maximum | apply the first row to −f |
| at least one positive and at least one negative (indefinite) | saddle point | f rises along one eigenvector and falls along another |
| all ≥ 0, at least one zero, at least one positive | **not decided**: a local minimum or a saddle; not a local maximum | f rises along the positive eigenvector; the remainder can change behavior near the zero directions, including along curved paths |
| all ≤ 0, at least one zero, at least one negative | **not decided**: a local maximum or a saddle; not a local minimum | mirror image of the row above |
| all zero (H is the zero matrix) | **not decided**: anything is possible | the second-order model is flat |

5. *What did the test not tell me?* Even in the first three rows the verdict is local. It says nothing about points far away.

For a 2 × 2 Hessian there is a shortcut that avoids solving for the eigenvalues. Lesson 026 showed that the determinant is the product of the two eigenvalues and the trace is their sum. So: determinant negative means opposite signs (saddle); determinant positive means the same sign, and then the trace gives that sign (positive trace: both positive; negative trace: both negative); determinant zero means at least one zero eigenvalue (not decided). Calculus textbooks state the test for two variables in this form, with the name discriminant for the determinant `D = f_xx·f_yy − (f_xy)²` (source 5). When D > 0 the two diagonal entries have the same sign, so those books check the sign of f_xx where this lesson checks the trace; the two checks agree.

**By hand, every step.** Three quadratic functions, each with its critical point at the origin.

*The bowl:* `f(x, y) = 3x² + 2xy + 3y²`.

1. Gradient: (6x + 2y, 2x + 6y). At (0, 0) it is (0, 0). The origin is a critical point.
2. Hessian: `[[6, 2], [2, 6]]` (first section).
3. Eigenvalues: 8 and 4 (found by hand in the spectral section). Shortcut check: determinant 36 − 4 = 32 > 0 and trace 12 > 0.
4. Both positive. Verdict: strict local minimum.
5. Check by a different route: complete the square. `3x² + 2xy + 3y² = 2(x + y)² + (x − y)²`. Expand to confirm: `2x² + 4xy + 2y² + x² − 2xy + y² = 3x² + 2xy + 3y²`. A sum of two squares that are both zero only when x + y = 0 and x − y = 0, that is, only at the origin. So f > 0 = f(0, 0) everywhere else. The expressions x + y and x − y are not normalized eigenvector coordinates. With `z₁ = (x + y)/√2` and `z₂ = (x − y)/√2`, their squares are `2z₁²` and `2z₂²`. Substitution gives `f = 4z₁² + 2z₂² = (1/2)(8z₁² + 4z₂²)`. The coefficients 4 and 2 in normalized coordinates are half the Hessian eigenvalues 8 and 4.

*The saddle:* `f(x, y) = x² + 4xy + y²`.

1. Gradient: (2x + 4y, 4x + 2y). At (0, 0) it is (0, 0).
2. Hessian: `f_xx = 2`, `f_xy = 4`, `f_yx = 4`, `f_yy = 2`. So `H = [[2, 4], [4, 2]]`. Both diagonal entries are positive.
3. Characteristic equation: `(2 − λ)² − 16 = 0`, so `2 − λ = 4` or `2 − λ = −4`, so `λ = −2` or `λ = 6`. Shortcut check: determinant 4 − 16 = −12 < 0.
4. Eigenvectors: for λ = 6, `H − 6I = [[−4, 4], [4, −4]]` gives v₂ = v₁: (1, 1). For λ = −2, `H + 2I = [[4, 4], [4, 4]]` gives v₂ = −v₁: (1, −1).
5. One positive and one negative. Verdict: saddle point.
6. Check by a different route: evaluate f along the two eigen-directions. `f(t, t) = t² + 4t² + t² = 6t²`, positive for t ≠ 0. `f(t, −t) = t² − 4t² + t² = −2t²`, negative for t ≠ 0. Every neighbourhood of the origin holds both larger and smaller values than f(0, 0) = 0.

*The trough:* `f(x, y) = x² + 2xy + y²`.

1. Gradient: (2x + 2y, 2x + 2y). At (0, 0) it is (0, 0).
2. Hessian: `[[2, 2], [2, 2]]`.
3. Characteristic equation: `(2 − λ)² − 4 = 0`, so `2 − λ = 2` or `2 − λ = −2`, so `λ = 0` or `λ = 4`. Shortcut check: determinant 4 − 4 = 0.
4. Eigenvectors: for λ = 4, (1, 1). For λ = 0, (1, −1).
5. One positive, one zero. The test's verdict: not decided.
6. Decide by other means: `f = (x + y)²`, which is ≥ 0 everywhere and equals 0 on the whole line y = −x. So the origin is a local minimum, but not a strict one: other points arbitrarily close have the same value. The level curves are straight lines parallel to the flat direction (1, −1). Turn the function upside down, `−(x + y)²`, and the trough becomes a ridge: a non-strict local maximum along the same line.

In the trough the quadratic happened to be the whole function. Add a fourth-order term along the flat direction and the Hessian at the origin does not change, while the verdict does: `(x + y)² + (x − y)⁴` has a strict local minimum at the origin, and `(x + y)² − (x − y)⁴` has a saddle there (along y = −x it equals `−(2x)⁴ = −16x⁴ < 0`). This is the lesson's pair `x⁴ + y²` and `−x⁴ + y²`, rotated.

**Picture.** Look at the three panels from left to right. Each shows level curves of one function near its critical point, the black dot at the origin; the horizontal axis is x and the vertical axis is y, and the number on each curve is the function's value there. Two arrows mark the eigen-directions of the Hessian: the solid arrow for the larger eigenvalue and the dashed arrow for the smaller, each labelled with its eigenvalue. In the bowl the curves are closed ellipses around the dot and every label is positive: the function rises in every direction. In the saddle the curves are hyperbolas; labels are positive along the solid arrow (eigenvalue 6) and negative along the dashed arrow (eigenvalue −2), and the two dotted straight lines through the dot are where the function is zero. In the trough the curves are parallel straight lines; along the dashed arrow (eigenvalue 0) the function does not change at all. Conclude that the signs of the eigenvalues, read along the eigen-directions, are the whole second-order picture: closed curves, crossing curves, or parallel lines.

![Three contour plots side by side. A bowl with elliptical level curves and eigenvalues 8 and 4; a saddle with hyperbolic level curves and eigenvalues 6 and minus 2; a trough with parallel straight level curves and eigenvalues 4 and 0. Arrows mark the eigen-directions in each](../../figures/047_three_shapes.png)

**Moving picture.** [Hessian eigenvalues: bowl, dome, saddle, trough](../../viz/pages/047_hessian_bowl_and_saddle.html) Turn the surface and compare its slices along the Hessian eigen-directions. The bowl has eigenvalues 8 and 4, the saddle has 6 and −2, and the trough has 4 and 0; the dome from exercise 7 has −2 and −8. Open the file in a browser (double-click it). The picture is drawn with the three.js library, which the page loads from the internet the first time unless `prereq/viz/vendor/three.min.js` exists; see [the README of the moving pictures](../../viz/README.md). It has 6 steps with a line to say aloud at each, a choice of quadratic and sliders for the Hessian entries a, b and c, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the determinant and trace of the saddle Hessian by hand.

**In Python, line by line.** The snippet classifies a list of symmetric matrices with NumPy. `numpy.linalg.eigvalsh` returns only the eigenvalues of a symmetric matrix, in ascending order. Floating-point eigenvalues are rounded, so "equals zero" is tested as "smaller in size than a tolerance".

<!-- run:047-13 -->
```python
import numpy as np


def classify(hessian, tolerance=1e-9):
    eigenvalues = np.linalg.eigvalsh(np.array(hessian, dtype=float))
    positive = int(np.sum(eigenvalues > tolerance))
    negative = int(np.sum(eigenvalues < -tolerance))
    zero = len(eigenvalues) - positive - negative
    if positive and negative:
        verdict = "saddle point"
    elif zero == 0 and positive:
        verdict = "strict local minimum"
    elif zero == 0 and negative:
        verdict = "strict local maximum"
    elif positive:
        verdict = "not decided: minimum or saddle"
    elif negative:
        verdict = "not decided: maximum or saddle"
    else:
        verdict = "not decided: anything"
    return np.round(eigenvalues, 6) + 0.0, verdict


cases = [("bowl    3x^2 + 2xy + 3y^2", [[6, 2], [2, 6]]),
         ("saddle  x^2 + 4xy + y^2  ", [[2, 4], [4, 2]]),
         ("trough  (x + y)^2        ", [[2, 2], [2, 2]]),
         ("ridge   -(x + y)^2       ", [[-2, -2], [-2, -2]]),
         ("x^4 + y^2                ", [[0, 0], [0, 2]]),
         ("-x^4 + y^2               ", [[0, 0], [0, 2]]),
         ("x^4 + y^4                ", [[0, 0], [0, 0]])]
for name, hessian in cases:
    eigenvalues, verdict = classify(hessian)
    print(f"{name} eigenvalues {eigenvalues}  ->  {verdict}")
```
<!-- out:047-13 -->
```text
bowl    3x^2 + 2xy + 3y^2 eigenvalues [4. 8.]  ->  strict local minimum
saddle  x^2 + 4xy + y^2   eigenvalues [-2.  6.]  ->  saddle point
trough  (x + y)^2         eigenvalues [0. 4.]  ->  not decided: minimum or saddle
ridge   -(x + y)^2        eigenvalues [-4.  0.]  ->  not decided: maximum or saddle
x^4 + y^2                 eigenvalues [0. 2.]  ->  not decided: minimum or saddle
-x^4 + y^2                eigenvalues [0. 2.]  ->  not decided: minimum or saddle
x^4 + y^4                 eigenvalues [0. 0.]  ->  not decided: anything
```

- `np.linalg.eigvalsh(...)` returns the eigenvalues as an array, smallest first. `np.array(hessian, dtype=float)` converts the list of lists to a floating-point array.
- `eigenvalues > tolerance` is an array of `True` and `False`; `np.sum` counts the `True` entries. After these lines `positive`, `negative` and `zero` hold how many eigenvalues have each sign.
- The `if` chain implements the six rows of Idea 1's table, but not in the table's order: it tests row 3 (mixed signs) first. The order matters. The next branch, `elif zero == 0 and positive:`, says "no zero eigenvalue and at least one positive", which is row 1 only because the mixed case has already been taken out; tested first, it would call `[[2, 4], [4, 2]]` (eigenvalues −2 and 6) a strict local minimum. `if positive and negative:` reads "if the count of positive eigenvalues is nonzero and the count of negative ones is nonzero". Python treats a nonzero count as true.
- The function returns the rounded eigenvalues and the verdict. Adding `0.0` turns a negative zero into `0.`.
- Reading the output: the fifth and sixth lines have the same Hessian and receive the same answer, "not decided". The function cannot do better: it is given only the Hessian, and `x⁴ + y²` (a strict minimum) and `−x⁴ + y²` (a saddle) have the same one.

#### Idea 2: the three proofs behind the table, slowed down

**A correction to the text above.** The original sentence "At a local minimum, the Hessian must at least be positive semidefinite" does not repeat two hypotheses it needs: the point a must be an interior point of the domain, and f must be C² near a. The paragraph before it speaks of "a C² critical point", and the section defines a critical point as interior, so these are the intended conditions; without them the sentence is false. Counterexample: on the interval [0, 1], f(x) = −x² is C² and has its minimum at the boundary point 1, since f(1) = −1 and f(x) = −x² > −1 for 0 ≤ x < 1. Its Hessian there is the 1 × 1 matrix [−2], negative definite. What is true: at an interior local minimum near which f is C², the Hessian is positive semidefinite. Proof 3 below proves it and shows where "interior" is used.

**Say it aloud.** Read `f(a + h) − f(a) ≥ (μ/4)‖h‖²` as "f at a plus h, minus f at a, is at least mu over four times the squared norm of h". By meaning: "near a, the function rises at least as fast as a bowl with curvature μ/2". Read `R(tw)/t² → 0` as "R of t w divided by t squared tends to zero": "along the fixed direction w, the remainder becomes small compared with t squared".

**How to think about it.** The three proofs share one formula. At a critical point near which f is C², the vector Taylor formula of the previous section reads `f(a + h) − f(a) = (1/2)hᵀHh + R(h)` with `R(h) = o(‖h‖²)`; the linear term `∇f(a)ᵀh` is gone because `∇f(a) = 0`. Each proof asks which of the two remaining terms wins for small h. The quadratic term has size about an eigenvalue times ‖h‖². The remainder is eventually smaller than *any* fixed positive multiple of ‖h‖² (that is what little-o means). So whenever the quadratic term has a definite sign along the increments being tested, it wins.

**By hand, every step.** *Proof 1: positive definite Hessian gives a strict local minimum.*

- *To show:* there is a δ > 0 with `f(a + h) > f(a)` whenever `0 < ‖h‖ < δ`.
- *May assume:* a is interior, f is C² near a, `∇f(a) = 0`, and H = H_f(a) is positive definite.

1. H is symmetric (f is C², mixed-partial section), so the spectral theorem gives real eigenvalues; let μ be the smallest. Positive definite means every eigenvalue is positive (spectral coordinates, the original text), so μ > 0.
2. The quadratic term is at least `(1/2)μ‖h‖²`. (The eigenvalue bound `λ_min‖x‖² ≤ xᵀSx` of the spectral section, halved.)
3. Use the definition of `R(h) = o(‖h‖²)` with the tolerance ε = μ/4: there is a δ > 0 such that `|R(h)| ≤ (μ/4)‖h‖²` whenever `0 < ‖h‖ < δ`. (Any positive tolerance below μ/2 would do; μ/4 keeps half of the quadratic term.)
4. From `|R(h)| ≤ (μ/4)‖h‖²` it follows that `R(h) ≥ −(μ/4)‖h‖²`. (A number whose absolute value is at most c is at least −c.)
5. Add the two bounds: `f(a + h) − f(a) = (1/2)hᵀHh + R(h) ≥ (μ/2)‖h‖² − (μ/4)‖h‖² = (μ/4)‖h‖²`.
6. For h ≠ 0, ‖h‖² > 0 and μ/4 > 0, so the right side is positive: `f(a + h) > f(a)`. That is a strict local minimum.

Where each hypothesis is used: C² gives symmetry (step 1) and the little-o remainder (step 3); `∇f(a) = 0` removes the linear term; "interior" lets every small h be used and keeps the segment from a to a + h in the domain, which Taylor's formula needs.

With numbers: `f(x, y) = 3x² + 2xy + 3y² + x³` at the origin.

1. Gradient: `(6x + 2y + 3x², 2x + 6y)`, which is (0, 0) at the origin. Critical.
2. Hessian at the origin: `[[6 + 6x, 2], [2, 6]]` at x = 0 is `[[6, 2], [2, 6]]`, so μ = 4 (spectral section).
3. The second-order model is `3h₁² + 2h₁h₂ + 3h₂²`, so the remainder is exactly `R(h) = h₁³`.
4. Step 3 of the proof needs `|h₁|³ ≤ (μ/4)‖h‖² = ‖h‖²`. Since `|h₁| ≤ ‖h‖`, `|h₁|³ ≤ ‖h‖³`, and `‖h‖³ ≤ ‖h‖²` when `‖h‖ ≤ 1`. So every h with `0 < ‖h‖ ≤ 1` qualifies.
5. Step 5 then promises `f(h) ≥ ‖h‖²` for `0 < ‖h‖ ≤ 1`. The snippet below checks this at 316 grid points of that disc, and shows the promise ending outside it: at h = (−3, 0) the value is 0, below ‖h‖² = 9, and at (−4, 0) it is −16, below f(0, 0) = 0. The minimum is local only.

*Proof 2: indefinite Hessian gives a saddle point.*

- *May assume:* as in Proof 1, except that H has an eigenvalue λ₊ > 0 with unit eigenvector u₊ and an eigenvalue λ₋ < 0 with unit eigenvector u₋.

1. Along `h = tu₊`: `(1/2)(tu₊)ᵀH(tu₊) = (1/2)t²·u₊ᵀ(λ₊u₊) = (1/2)λ₊t²`. (Hu₊ = λ₊u₊ and u₊ᵀu₊ = 1.)
2. `‖tu₊‖ = |t|`, so `‖h‖² = t²`, and `R(tu₊)/t² → 0` as t → 0. (Little-o, used along this one family of increments.)
3. Tolerance ε = λ₊/4: for every small enough t ≠ 0, `|R(tu₊)| ≤ (λ₊/4)t²`.
4. So `f(a + tu₊) − f(a) ≥ (λ₊/2)t² − (λ₊/4)t² = (λ₊/4)t² > 0`.
5. Along u₋ with tolerance |λ₋|/4: `f(a + tu₋) − f(a) ≤ (λ₋/2)t² + (|λ₋|/4)t² = −(|λ₋|/4)t² < 0`, because λ₋/2 = −|λ₋|/2.
6. Every neighbourhood of a contains a + tu₊ and a + tu₋ for small enough t ≠ 0. So it contains values above f(a) and values below it: a saddle point.

With numbers: the saddle `x² + 4xy + y²` has λ₊ = 6, u₊ = (1, 1)/√2 and λ₋ = −2, u₋ = (1, −1)/√2, and its remainder is zero. `f(t/√2, t/√2) = (1 + 4 + 1)t²/2 = 3t² = (λ₊/2)t²` and `f(t/√2, −t/√2) = (1 − 4 + 1)t²/2 = −t² = (λ₋/2)t²`.

*Proof 3: at an interior local minimum, the Hessian is positive semidefinite.*

- *To show:* `wᵀHw ≥ 0` for every vector w.
- *May assume:* a is an interior point, f is C² near a, and a is a local minimum.

1. Fermat's theorem along each coordinate line gives `∇f(a) = 0` (original text). *Uses "interior":* the line through a extends to both sides of a.
2. If w = 0 there is nothing to show. Fix w ≠ 0. For every small enough t ≠ 0, of either sign, the point a + tw lies in the neighbourhood where a is a minimum, so `f(a + tw) − f(a) ≥ 0`. *Uses "interior" again:* both signs of t are allowed.
3. Taylor with `h = tw`: `f(a + tw) − f(a) = (1/2)t²·wᵀHw + R(tw)`.
4. Divide by the positive number t², which keeps the direction of the inequality: `0 ≤ (1/2)wᵀHw + R(tw)/t²`.
5. `R(tw)/t² = ‖w‖² · R(tw)/‖tw‖²`, because `‖tw‖² = t²‖w‖²`. As t → 0, tw → 0, so `R(tw)/‖tw‖² → 0`, and the product with the fixed number ‖w‖² tends to 0.
6. Let t → 0 in step 4. A limit of nonnegative numbers is nonnegative (if the limit L were negative, the terms would eventually lie within |L|/2 of L and so be negative). So `0 ≤ (1/2)wᵀHw`, and `wᵀHw ≥ 0`.

Check against the counterexample in the correction: at the boundary point 1 of [0, 1], step 1 fails (f′(1) = −2, not 0) and step 2 allows only t < 0. Then `f(1 + t) − f(1) = −2t − t²`, and for t < 0 the linear term −2t is positive and outweighs everything else. The Hessian never gets a vote.

**In Python, line by line.** Plain Python with exact fractions: the numbers of Proof 1.

<!-- run:047-20 -->
```python
from fractions import Fraction


def f(x, y):
    return 3 * x * x + 2 * x * y + 3 * y * y + x**3


# every point (i/10, j/10) with 0 < length <= 1
points = [(Fraction(i, 10), Fraction(j, 10)) for i in range(-10, 11) for j in range(-10, 11)
          if 0 < i * i + j * j <= 100]
gaps = [f(x, y) - (x * x + y * y) for x, y in points]
print("points checked:", len(points))
print("smallest f(h) - |h|^2 on them:", min(gaps))
print("smallest f(h) / |h|^2 on them:", min(f(x, y) / (x * x + y * y) for x, y in points))
for x in (-1, -2, -3, -4):
    print(f"h = ({x}, 0): f = {f(x, 0)}   |h|^2 = {x * x}")
```
<!-- out:047-20 -->
```text
points checked: 316
smallest f(h) - |h|^2 on them: 19/1000
smallest f(h) / |h|^2 on them: 1461/970
h = (-1, 0): f = 2   |h|^2 = 1
h = (-2, 0): f = 4   |h|^2 = 4
h = (-3, 0): f = 0   |h|^2 = 9
h = (-4, 0): f = -16   |h|^2 = 16
```

- `f` is the bowl `3x² + 2xy + 3y²` plus the cubic term x³, whose only effect near the origin is the remainder `R(h) = h₁³`.
- `points` keeps every grid point (i/10, j/10) whose squared length `(i² + j²)/100` is positive and at most 1: the disc where Proof 1 promised `f(h) ≥ ‖h‖²`. There are 316 of them.
- `gaps` holds `f(h) − ‖h‖²` at each point. Its smallest value, 19/1000, is positive: the promise holds at every checked point. The smallest ratio `f(h)/‖h‖²` is 1461/970, about 1.51, above the promised 1. A grid check is evidence, not the proof; the proof is steps 1 to 5 above.
- The last loop walks out along the negative x-axis. At length 1 and 2 the bound still holds (2 ≥ 1, 4 ≥ 4). At length 3 it fails (0 < 9), and at length 4 the function is below its value at the origin. The proof chose δ = 1 and promised nothing beyond it.

#### Idea 3: exactly what the test does not decide

**How to think about it.** Each item below is a separate limit. For each, ask "which hypothesis or which part of the conclusion is missing?"

1. *A semidefinite Hessian with a zero eigenvalue.* Rows four to six of the table. Example: `x⁴ + y²` and `−x⁴ + y²` at the origin, Hessian diag(0, 2) for both. The second-order model is flat in x; fourth-order terms distinguish these two examples. A zero eigenvalue does not cancel a mixed-sign verdict: `f(x, y, z) = x² − y²` has gradient zero and Hessian diag(2, −2, 0) at the origin. For every t ≠ 0, `f(t, 0, 0) = t² > 0` and `f(0, t, 0) = −t² < 0`. The Hessian test proves a saddle despite its zero eigenvalue.
2. *Global against local.* The verdict is about some neighbourhood of the point, of unknown size. Example: `x² − x⁴` has a strict local minimum at 0 (second derivative 2) and `f(2) = 4 − 16 = −12 < f(0)`.
3. *Points that are not critical.* Example from the lesson's exercises: `e^x + y²` at the origin has Hessian diag(1, 2), positive definite, and gradient (1, 0). The origin is not an extremum: the function decreases as x decreases.
4. *Boundary points.* On the interval [0, 1], f(x) = x has its minimum at 0, where the derivative is 1, not 0. A minimum on the boundary need not be a critical point.
5. *Points where f is not C².* f(x) = |x| has its minimum at 0, where it has no derivative.
6. *Convexity.* A positive definite Hessian at one point says nothing about the Hessian elsewhere. `x² − x⁴` has second derivative `2 − 12x²`, negative when x² > 1/6. For a C² function on an open convex domain, a positive semidefinite Hessian at every point gives convexity (lesson 048). The domain condition matters: f(x) = x² has second derivative 2 everywhere on `U = (−2, −1) ∪ (1, 2)`, but U is not convex. Its points −3/2 and 3/2 have midpoint 0 outside U. On a convex domain the segment from any x to y stays in the domain, so `g(t) = f((1 − t)x + ty)` is defined throughout 0 ≤ t ≤ 1 and `g″(t) = (y − x)ᵀH_f((1 − t)x + ty)(y − x) ≥ 0`. Lesson 048 uses this one-variable inequality to prove the chord inequality.

**In Python, line by line.** The snippet makes items 1 and 2 concrete with exact fractions. For item 1 it evaluates both functions on a small circle around the origin and reports the smallest and largest values.

<!-- run:047-14 -->
```python
from fractions import Fraction


def plus(x, y):
    return x**4 + y**2


def minus(x, y):
    return -x**4 + y**2


r = Fraction(1, 10)
ring = [(r, 0), (0, r), (-r, 0), (0, -r),
        (r * Fraction(3, 5), r * Fraction(4, 5)), (r * Fraction(-4, 5), r * Fraction(3, 5))]
for name, f in (("x^4 + y^2 ", plus), ("-x^4 + y^2", minus)):
    values = [f(x, y) for x, y in ring]
    print(f"{name}: value at origin {f(0, 0)}, smallest on ring {min(values)}, largest on ring {max(values)}")


def local(x):
    return x**2 - x**4


print("x^2 - x^4 near zero:", [str(local(Fraction(k, 10))) for k in (-2, -1, 0, 1, 2)])
print("x^2 - x^4 at 2:", local(2), "  at 0:", local(0))
print("second derivative 2 - 12 x^2 at 0, 1/2, 1:", [str(2 - 12 * x * x) for x in (0, Fraction(1, 2), 1)])
```
<!-- out:047-14 -->
```text
x^4 + y^2 : value at origin 0, smallest on ring 1/10000, largest on ring 1/100
-x^4 + y^2: value at origin 0, smallest on ring -1/10000, largest on ring 1/100
x^2 - x^4 near zero: ['24/625', '99/10000', '0', '99/10000', '24/625']
x^2 - x^4 at 2: -12   at 0: 0
second derivative 2 - 12 x^2 at 0, 1/2, 1: ['2', '-1', '-10']
```

- `plus` and `minus` are the two functions with the same Hessian diag(0, 2) at the origin.
- `ring` is a list of six points at distance 1/10 from the origin: four on the axes and two off the axes. The off-axis points use the fractions 3/5 and 4/5, whose squares add to 1, so they lie exactly on the circle.
- For `x⁴ + y²` the smallest value on the ring is positive: every sampled neighbour is higher than the origin. For `−x⁴ + y²` the smallest sampled value is −1/10000, below the value at the origin. Six sample points do not prove a minimum for the first function (the lesson's argument that the function is positive for every nonzero point does that). One negative sample at distance 1/10 proves less than it seems: only that the origin is not the smallest value on the closed disc of radius 1/10 (the points at distance at most 1/10). A local minimum is allowed to be beaten far away; `x² − 200x⁴ + y²` has a strict local minimum at the origin (gradient zero, Hessian diag(2, 2)) and still takes the value `1/100 − 200/10000 = −1/100` at (1/10, 0). To prove that the origin is not a local minimum of `−x⁴ + y²`, the negative values must come arbitrarily close: `−x⁴ + 0² = −x⁴ < 0` for every nonzero x, however small. That is a statement about all x, not a sample.
- `local` is `x² − x⁴`. Near zero its values are 0 at 0 and positive at ±1/10 and ±2/10. At 2 its value is −12, below the value at 0.
- The last line prints the second derivative at three points: 2, −1, −10. It is positive at 0 and negative at 1/2: the function is not convex.

**Picture.** Look first at the right half of each panel, where x is not small, and compare the two panels. Both functions have the same Hessian at the origin, diag(0, 2), and near the y-axis their level curves look alike. In the left panel, `x⁴ + y²`, the curves close around the origin: a strict minimum. In the right panel, `−x⁴ + y²`, the level curve for the value zero (drawn thick) passes through the origin and separates regions of positive values (above and below) from regions of negative values (left and right, hatched): a saddle. The dashed arrow marks the eigen-direction with eigenvalue 0, the x-axis, along which the second-order model cannot tell the two functions apart. In these two examples the semidefinite Hessian leaves the verdict open, and their x-axis values distinguish the outcomes. In general, checking the zero eigenvector alone is insufficient: mixed terms and curved paths can matter, as the next calculation shows.

![Two contour plots with the same Hessian at the origin. Left: x to the fourth plus y squared, closed level curves, a minimum. Right: minus x to the fourth plus y squared, a thick zero level curve through the origin with hatched negative regions to the left and right, a saddle](../../figures/047_inconclusive.png)

**By hand, every step.** Compare `F(x, y) = x⁴ + y²` with `G(x, y) = x⁴ − 3x²y + y²`.

1. For G, `∇G = (4x³ − 6xy, −3x² + 2y)` and `H_G = [[12x² − 6y, −6x], [−6x, 2]]`. At the origin its gradient is zero and its Hessian is diag(0, 2), the same as F.
2. On the zero eigenvector's axis, both functions equal x⁴. On the y-axis, both equal y². These axis checks cannot distinguish them.
3. F is positive at every nonzero point, since at least one of its two nonnegative terms is positive. So F has a strict minimum at the origin.
4. Follow the curved path `(x, y) = (t, t²)`. Then `G(t, t²) = t⁴ − 3t⁴ + t⁴ = −t⁴ < 0` for t ≠ 0. On the y-axis, `G(0, t) = t² > 0`. Both paths approach the origin, so G has a saddle there.

**In Python, line by line.** SymPy checks the derivatives and the path identities exactly. The identities hold for arbitrary real t; their signs for every nonzero t supply the proof above.

<!-- run:047-21 -->
```python
import sympy as s

x, y, t = s.symbols("x y t", real=True)
F = x**4 + y**2
G = x**4 - 3*x**2*y + y**2
for name, expr in (("F", F), ("G", G)):
    gradient = [s.diff(expr, v).subs({x: 0, y: 0}) for v in (x, y)]
    H = s.hessian(expr, (x, y)).subs({x: 0, y: 0})
    print(name, "gradient at origin:", gradient, "Hessian:", H.tolist())
    print("  x-axis:", expr.subs(y, 0), " y-axis:", expr.subs(x, 0))
print("G(t, t^2) =", s.expand(G.subs({x: t, y: t**2})))
print("G(0, t) =", G.subs({x: 0, y: t}))
```
<!-- out:047-21 -->
```text
F gradient at origin: [0, 0] Hessian: [[0, 0], [0, 2]]
  x-axis: x**4  y-axis: y**2
G gradient at origin: [0, 0] Hessian: [[0, 0], [0, 2]]
  x-axis: x**4  y-axis: y**2
G(t, t^2) = -t**4
G(0, t) = t**2
```

- `s.symbols` creates real symbols; F and G are symbolic expressions.
- The loop differentiates each expression in both coordinates and substitutes the origin. `s.hessian` builds the matrix of second partial derivatives.
- Setting y or x to zero checks the two axes. The last two lines substitute the curved path and the y-axis path. Say: "The same axis values and Hessian can hide different behavior between the axes."

**Common mistake.** The wrong move is to look at the diagonal of the Hessian and conclude "both second derivatives are positive, so this is a minimum". For `x² + 4xy + y²` the diagonal entries are 2 and 2. Run the check:

<!-- run:047-15 -->
```python
def f(x, y):
    return x * x + 4 * x * y + y * y


print("diagonal second derivatives: f_xx = 2, f_yy = 2")
print("along the x-axis:      f(0.1, 0)    =", round(f(0.1, 0.0), 4))
print("along the y-axis:      f(0, 0.1)    =", round(f(0.0, 0.1), 4))
print("along (1, 1):          f(0.1, 0.1)  =", round(f(0.1, 0.1), 4))
print("along (1, -1):         f(0.1, -0.1) =", round(f(0.1, -0.1), 4))
determinant = 2 * 2 - 4 * 4
print("determinant of the Hessian:", determinant, "-> eigenvalues of opposite sign:", determinant < 0)
```
<!-- out:047-15 -->
```text
diagonal second derivatives: f_xx = 2, f_yy = 2
along the x-axis:      f(0.1, 0)    = 0.01
along the y-axis:      f(0, 0.1)    = 0.01
along (1, 1):          f(0.1, 0.1)  = 0.06
along (1, -1):         f(0.1, -0.1) = -0.02
determinant of the Hessian: -12 -> eigenvalues of opposite sign: True
```

Along both axes the function rises, which is all the diagonal entries can see. Along the direction (1, −1) it falls to −0.02. The diagonal entries are the second derivatives along the coordinate axes only; an eigenvector need not be a coordinate axis. You notice the mistake by computing the determinant (here −12) or the eigenvalues. The repair is the lesson's sentence: "every direction has positive second-order curvature" means hᵀHh > 0 for every nonzero h, not positive diagonal entries.

**Why a researcher cares.** A training run stops improving when the gradient is close to zero, and a zero gradient does not distinguish a minimum from a saddle or from a flat region. At a C² critical point, all positive eigenvalues prove a strict minimum, all negative prove a strict maximum, and mixed signs prove a saddle even if other eigenvalues are zero. A semidefinite Hessian with a zero eigenvalue leaves the test undecided. Nearly zero computed values also require care: numerical error can obscure their signs. Dauphin and co-authors (source 4) argue that in high-dimensional non-convex problems saddle points, not poor local minima, are the main obstacle, and that they are surrounded by plateaus that slow learning. The investigation at the end of this lesson measures a small model of why: a random symmetric matrix of even moderate size almost never has all eigenvalues of one sign. In the main tutorial, [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) separates a plateau from a collapse to a trivial solution by looking at the loss and the gradient norm together, which is the practical form of asking "what kind of point is this?"

## Mental model

The gradient supplies the local tilt; the Hessian supplies a quadratic correction. Orthogonal eigenvector coordinates separate that quadratic correction into signed squared coordinates. This picture earns an extremum conclusion only when the point is critical and the remainder cannot overturn the relevant sign. A zero eigenvalue is unresolved information, not a verdict of flatness of the whole function.

## Speaking the language

Read hᵀHh as “h transpose, H, h,” meaning the quadratic form evaluated on increment h. Read `R(h)=o(‖h‖²)` as “the remainder divided by squared increment length tends to zero.” Say “mixed partials are equal under these continuity hypotheses,” “an attained sphere maximum,” and “a strict local minimum.” Distinguish a zero gradient, a zero eigenvalue, and a zero function.

## Translation practice

“Every direction has positive second-order curvature” becomes hᵀHh>0 for every nonzero h, not merely positive diagonal entries. For the earlier quadratic, eigenvalues eight and four bound its Hessian form. Predict the exact outputs below, including the two functions with the same semidefinite Hessian.

```python
from fractions import Fraction

hessian = [[6, 2], [2, 6]]
for vector in ((1, 1), (1, -1)):
    image = [sum(a * b for a, b in zip(row, vector))
             for row in hessian]
    form = sum(a * b for a, b in zip(vector, image))
    squared_norm = sum(a * a for a in vector)
    print(vector, image, Fraction(form, squared_norm))

h = Fraction(1, 10)
print("x-axis", h**4, -h**4)
print("y-axis", h**2, h**2)
```

Expected output:

```text
(1, 1) [8, 8] 8
(1, -1) [4, -4] 4
x-axis 1/10000 -1/10000
y-axis 1/100 1/100
```

The loops compute a matrix-vector product and two finite sums. The quotient is the quadratic form divided by squared vector length; `Fraction` keeps it exact. Explain aloud why these supplied eigenvectors work and why one sampled increment does not prove an extremum. Repair “positive Hessian diagonal entries prove a minimum”: cross terms matter, and criticality and remainder assumptions also matter. The general theorem, not the printed sample, controls every nearby direction.

## Exercises

1. Find the Hessian of f(x,y)=x³y+2xy²+5y at (1,2). Is that point critical?
2. For f(x,y)=x²y, simplify the four-value quotient Q(h,k) at a general base (a,b). What limit gives its mixed partial?
3. Why does extracting a subsequence for a second coordinate preserve convergence already obtained for the first?
4. For v=(1,0), w=(0,2), write c(t) and find c′(0). Must w have unit length?
5. Find orthonormal eigenvectors of S=[[2,1],[1,2]] and the largest and smallest values of xᵀSx on the unit circle.
6. Write the second-order Taylor model of f(x,y)=e^x+y² at the origin. Can a Hessian extremum test classify that point?
7. Classify the origin for x²+4y², −x²−4y², and x²−y².
8. Compare x⁴+y² and −x⁴+y² at the origin, explaining precisely why their common Hessian is inconclusive.
9. Why does the Hessian test at zero for x²−x⁴ not prove a global minimum?
10. At a critical point, suppose the smallest Hessian eigenvalue is two and |R(h)|≤‖h‖²/2 near zero. Give a lower bound on the function increase.

## Worked solutions

1. The Hessian is `[[6xy,3x²+4y],[3x²+4y,4x]]`, giving [[12,11],[11,4]]. The gradient there is (14,14), so the point is not critical. Hessian eigenvalue signs alone cannot apply the critical-point classification there.
2. The numerator is `[(a+h)²−a²]k=(2ah+h²)k`; division by hk gives 2a+h. Its limit is 2a, agreeing with both mixed partials at (a,b).
3. A subsequence eventually passes every threshold for its parent sequence. Finite coordinate extraction keeps earlier limits while adding the next one.
4. `c(t)=(1,2t)/√(1+4t²)`, with c′(0)=(0,2)=w. Perpendicularity is required; unit length is not. Here the curve's speed at zero is two.
5. The vectors (1,1)/√2 and (1,−1)/√2 have eigenvalues three and one. Spectral coordinates make the sphere form 3z₁²+z₂² with z₁²+z₂²=1, so its maximum is three and minimum one.
6. The model is `1+h₁+(1/2)h₁²+h₂²`, with remainder o(‖h‖²). The gradient is (1,0), so the origin is not critical, despite a positive-definite Hessian diag(1,2).
7. The Hessians are diag(2,8), diag(−2,−8), and diag(2,−2). The origin is respectively a strict local minimum, strict local maximum, and saddle. All three gradients vanish there.
8. Both Hessians are diag(0,2). The first function is positive for every nonzero (x,y), giving a strict minimum. The second takes opposite signs on the two axes, giving a saddle. The zero eigenvalue does not control fourth-order changes along x.
9. Its second derivative at zero is two, proving only a strict local minimum. The value at two is −12, below the origin's zero value, explicitly disproving a global minimum there.
10. Taylor and the eigenvalue bound give `f(a+h)−f(a)≥(1/2)·2‖h‖²−‖h‖²/2=‖h‖²/2`. This is positive for every sufficiently small nonzero increment, proving a strict local minimum.

## Checkpoint

Reconstruct the spectral proof's dependency chain: coordinate subsequences, a sphere maximizer, a normalized tangent curve, an eigenvector, and induction on the invariant orthogonal complement. Then derive a Hessian test from vector Taylor with an explicit remainder bound. Explain why zero Hessian eigenvalues and boundary extrema require more reasoning. Real completeness remains the stated axiom; spectral existence is now proved in the finite-dimensional real symmetric setting.

## Thinking like a researcher

### Questions to ask every time

When a Hessian, a curvature or a "kind of critical point" appears in a paper, a talk or your own experiment, ask these in order.

1. Which function is being differentiated, with respect to which variables, in which order? (The loss on which data? All parameters or one layer?)
2. Is the function C² at the point, so that the Hessian is symmetric and the spectral theorem applies?
3. Is the gradient zero at the point? If not, eigenvalue signs do not classify the point.
4. What are the eigenvalue signs? Is any eigenvalue zero, or so close to zero that rounding could change its sign?
5. Was the Hessian formed, or only applied to vectors? How was the reported eigenvalue computed, and what was the residual `‖Hv − λv‖`?
6. Is the claim local or global? A statement from one point's Hessian is local.
7. Is the second-order model being used inside the region where it is accurate? What is the size of the step compared with the scale over which the Hessian changes?

### Where this lives in real systems

- [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) ("A toy landscape") uses `f(x, y) = (1/2)(x² + 100y²)`. Its Hessian is diag(1, 100). The chapter's sentences "along a direction with curvature λ, one SGD step multiplies the coordinate by (1 − ηλ)" and "SGD is stable only if ηλ < 2 for every direction" are statements about this Hessian's eigenvalues and eigenvectors. Lesson 048 derives them.
- [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md) ("Eigenvalues and eigenvectors (briefly)") works the example `[[2, 1], [1, 2]]` and says the eigenvalues of the loss's Hessian are the curvatures that set the usable learning rate.
- `code/transformer.py`, function `noam_lr` (line 318), is the learning-rate schedule of the paper: a rate that rises linearly and then decays. [Line by line 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) reads it line by line. The reason a rate has an upper limit at all is the second-order model of this lesson: the term `(α²/2)gᵀHg` grows with the square of the step.
- [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) ("Reading loss curves") lists what to recognize when a run stalls. "Plateau" and "collapse to a trivial solution" are both regions of small gradient; this lesson's point is that a small gradient alone does not say which kind of point you are near.

### A small investigation

**Question.** If a symmetric matrix is drawn at random, how often are all its eigenvalues positive? This is a toy model, not a model of any real loss. It asks only how the count of sign patterns behaves as the dimension grows.

**Prediction, written first.** For n = 1 the matrix is one random number with a distribution symmetric about zero, so it is positive half the time. If the n eigenvalues behaved like n independent fair coin flips, all would be positive with probability (1/2)ⁿ: 0.5, 0.25, 0.125, 0.0625, 0.03125 for n = 1 to 5. Prediction: for the Gaussian symmetric matrices sampled below, the measured fraction falls with n and lies below (1/2)ⁿ for n ≥ 2. This is a conjecture to test; dependence alone does not establish the direction of the difference. For example, set `S = ZI_n`, where Z is equally likely to be +1 or −1. All eigenvalues equal Z, so their signs are dependent, yet the all-positive probability is 1/2, greater than (1/2)ⁿ for n ≥ 2.

**From a matrix to a critical point.** For each sampled symmetric S define a random quadratic function `f_S(x) = (1/2)xᵀSx` on ℝⁿ. Its gradient is Sx (the two product-rule terms agree by symmetry), and its Hessian is S. The origin is therefore a critical point for every draw. "A random critical point" here means this origin in a randomly chosen quadratic function, not a point sampled from a neural-network loss.

**Method.** For each n from 1 to 6, draw 20,000 matrices A with independent standard normal entries (seed fixed), form the symmetric matrix `S = (A + Aᵀ)/2`, compute its eigenvalues with `numpy.linalg.eigvalsh`, and count how many matrices have all eigenvalues positive, all negative, or mixed signs.

**Criterion, decided before running.** The prediction is confirmed if the fraction with all eigenvalues positive is below (1/2)ⁿ for every n ≥ 2. It is refuted if the fraction is at or above (1/2)ⁿ for some n ≥ 2.

<!-- run:047-16 -->
```python
import numpy as np

rng = np.random.default_rng(0)
trials = 20000
print(" n   all positive   all negative   mixed signs   (1/2)^n")
for n in range(1, 7):
    A = rng.standard_normal((trials, n, n))
    S = (A + np.transpose(A, (0, 2, 1))) / 2
    eigenvalues = np.linalg.eigvalsh(S)
    all_positive = np.mean(np.all(eigenvalues > 0, axis=1))
    all_negative = np.mean(np.all(eigenvalues < 0, axis=1))
    mixed = 1 - all_positive - all_negative
    print(f"{n:2d}   {all_positive:12.4f}   {all_negative:12.4f}   {mixed:11.4f}   {0.5**n:7.4f}")
```
<!-- out:047-16 -->
```text
 n   all positive   all negative   mixed signs   (1/2)^n
 1         0.4980         0.5020        0.0000    0.5000
 2         0.1450         0.1472        0.7077    0.2500
 3         0.0272         0.0254        0.9475    0.1250
 4         0.0024         0.0021        0.9956    0.0625
 5         0.0001         0.0001        0.9999    0.0312
 6         0.0000         0.0000        1.0000    0.0156
```

**Reading the result.** `rng.standard_normal((trials, n, n))` makes 20,000 matrices at once, stacked in one array with three axes. `np.transpose(A, (0, 2, 1))` swaps the last two axes, which transposes every matrix in the stack. `np.linalg.eigvalsh(S)` returns one row of n eigenvalues per matrix. `np.all(eigenvalues > 0, axis=1)` is `True` for a matrix when every one of its eigenvalues is positive, and `np.mean` of the `True`/`False` values is the fraction. For n = 1 the fraction is close to one half. For n = 2 it is about 0.15, below 0.25. By n = 4 fewer than one matrix in a hundred has all eigenvalues positive, and at n = 6 the fraction rounds to 0.0000. The prediction is confirmed under the stated criterion. In this sample at n = 6, almost every drawn quadratic f_S has a saddle at the origin. This is evidence about this sampling procedure, not a proof about all dimensions or other random functions.

**What would have changed my mind.** A fraction at or above (1/2)ⁿ for some n ≥ 2 would have refuted the "faster than independent coins" part. A fraction that stayed level as n grew would have refuted the whole idea. And the toy model itself is the weak point: the Hessian of a trained network at a point of low loss is not a random Gaussian matrix, and the experiment says nothing about it. What the experiment supports is the narrower claim that "all eigenvalues of one sign" is a demanding condition that becomes rarer as dimension grows, which is the starting observation of the argument in source 4.

### Say it in one minute

"The Hessian of a function is the table of its second partial derivatives: entry i j says how the i-th gradient component changes when the j-th input moves. If the second partials are continuous, the table is symmetric; the proof reads one four-corner quotient in two orders. A symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors: that is the spectral theorem, proved by taking the direction that maximizes the quadratic form on the unit sphere, showing it is an eigenvector, and repeating inside the perpendicular complement. In eigenvector coordinates the quadratic form is a sum of eigenvalues times squared coordinates. Near a point, a function is approximately its value, plus gradient times step, plus one half of the step's quadratic form in the Hessian. At a critical point the gradient term is zero, so the eigenvalue signs decide: all positive is a strict local minimum, all negative is a strict local maximum, mixed signs is a saddle. Mixed signs still prove a saddle if another eigenvalue is zero. A semidefinite Hessian with a zero eigenvalue leaves the test undecided, and nothing in the test is global."

## More practice, fully worked

### Problem 1 (routine, by hand)

Find all critical points of `f(x, y) = x³ + xy² − 3x` and classify each with the Hessian test.

**Solution.**

1. `f_x = 3x² + y² − 3`. (x³ gives 3x²; xy² gives y²; −3x gives −3.)
2. `f_y = 2xy`. (x³ and −3x have no y; xy² gives 2xy.)
3. Critical points need both to be zero. From `2xy = 0`: x = 0 or y = 0.
4. Case y = 0: `3x² − 3 = 0`, so x² = 1, x = 1 or x = −1. Points (1, 0) and (−1, 0).
5. Case x = 0: `y² − 3 = 0`, so y = √3 or y = −√3. Points (0, √3) and (0, −√3).
6. Second partials: `f_xx = 6x`, `f_xy = 2y`, `f_yx = 2y`, `f_yy = 2x`. Hessian `[[6x, 2y], [2y, 2x]]`.
7. At (1, 0): `[[6, 0], [0, 2]]`. Diagonal, so the eigenvalues are 6 and 2. Both positive: strict local minimum. Value `f(1, 0) = 1 − 3 = −2`.
8. At (−1, 0): `[[−6, 0], [0, −2]]`. Eigenvalues −6 and −2. Both negative: strict local maximum. Value `f(−1, 0) = −1 + 3 = 2`.
9. At (0, √3): `[[0, 2√3], [2√3, 0]]`. Determinant `0 − (2√3)² = −12 < 0`: eigenvalues of opposite sign (they are 2√3 and −2√3). Saddle point. Value 0.
10. At (0, −√3): `[[0, −2√3], [−2√3, 0]]`. Determinant −12 again. Saddle point. Value 0.
11. None of this is global: `f(x, 0) = x³ − 3x` tends to −∞ as x → −∞ and to +∞ as x → +∞, so f has no global minimum and no global maximum.

Problem 5 checks these four verdicts numerically.

### Problem 2 (by hand: eigenvalues and eigenvectors)

Find the eigenvalues and an orthonormal eigenbasis of `S = [[5, 3], [3, −3]]`, write `S = QΛQᵀ`, and say whether S is positive definite, negative definite or indefinite.

**Solution.**

1. `det(S − λI) = (5 − λ)(−3 − λ) − 3·3`.
2. Expand the product: `(5 − λ)(−3 − λ) = −15 − 5λ + 3λ + λ² = λ² − 2λ − 15`.
3. Subtract 9: `λ² − 2λ − 24`.
4. Factor: two numbers with product −24 and sum −2 are −6 and 4. So `λ² − 2λ − 24 = (λ − 6)(λ + 4)`.
5. Eigenvalues: λ = 6 and λ = −4. Check: sum 2 equals the trace 5 − 3 = 2; product −24 equals the determinant −15 − 9 = −24.
6. For λ = 6: `S − 6I = [[−1, 3], [3, −9]]`. Row 1: `−v₁ + 3v₂ = 0`, so v₁ = 3v₂. Choose v₂ = 1: (3, 1). Check: `S(3, 1) = (15 + 3, 9 − 3) = (18, 6) = 6·(3, 1)`.
7. For λ = −4: `S + 4I = [[9, 3], [3, 1]]`. Row 1: `9v₁ + 3v₂ = 0`, so v₂ = −3v₁. Choose v₁ = 1: (1, −3). Check: `S(1, −3) = (5 − 9, 3 + 9) = (−4, 12) = −4·(1, −3)`.
8. Perpendicular: `(3, 1)·(1, −3) = 3 − 3 = 0`.
9. Normalize: both have length `√(9 + 1) = √10`. `q₁ = (3, 1)/√10`, `q₂ = (1, −3)/√10`.
10. `Q = (1/√10)[[3, 1], [1, −3]]`, `Λ = [[6, 0], [0, −4]]`.
11. One positive and one negative eigenvalue: S is indefinite. The form `xᵀSx` is positive along (3, 1): `(3, 1)·(18, 6) = 60`. It is negative along (1, −3): `(1, −3)·(−4, 12) = −40`.

### Problem 3 (find and repair the error)

A student writes: "For `f(x, y) = x² + 3xy + y²` the gradient at the origin is zero. The Hessian is `[[2, 3], [3, 2]]`. Both second derivatives f_xx = 2 and f_yy = 2 are positive, so the origin is a local minimum."

**Solution.** The gradient `(2x + 3y, 3x + 2y)` is zero at the origin, and the Hessian is correct. The error is the last step: positive diagonal entries do not make a matrix positive definite. The determinant is `2·2 − 3·3 = −5 < 0`, so the eigenvalues have opposite signs. They are the roots of `(2 − λ)² = 9`: λ = 5 and λ = −1, with eigenvectors (1, 1) and (1, −1). A direct check: `f(1, −1) = 1 − 3 + 1 = −1 < 0 = f(0, 0)`, and the same holds for `f(t, −t) = −t²` with t as small as you like. Repaired statement: "The Hessian has eigenvalues 5 and −1, of opposite signs, so the origin is a saddle point."

### Problem 4 (explain aloud)

Explain to a colleague, without writing, why a semidefinite Hessian with a zero eigenvalue at a C² critical point leaves the second-derivative test undecided. Name two functions that show it. Explain why a Hessian with both positive and negative eigenvalues still proves a saddle when another eigenvalue is zero.

**Model answer.** "At a critical point the function's change is, to second order, one half of the Hessian's quadratic form in the step. Along an eigenvector with a positive eigenvalue that form is positive, so the function rises; with a negative eigenvalue it falls. Along an eigenvector with eigenvalue zero the form is zero, so the second-order model predicts no change at all in that direction. What the function does there depends on the remainder beyond second order. C two does not guarantee third or higher derivatives. Two functions can share the same Hessian and differ in that remainder. For a semidefinite Hessian, even checking the zero eigenvector alone need not settle the verdict; mixed terms along curved paths can matter. x to the fourth plus y squared and minus x to the fourth plus y squared both have Hessian diag zero, two at the origin. The first is positive everywhere except the origin, so it has a strict minimum. The second is negative along the x-axis and positive along the y-axis, so it has a saddle. The Hessian is the same, the verdicts differ, so no rule that looks only at this Hessian can decide. But when positive and negative eigenvalues are both present, their directions already prove a saddle, regardless of any zero eigenvalues."

For a C² remainder that is not an integer-order Taylor term, take `f(x, y) = |x|^(5/2) + y²`. The x-partial is `(5/2)sign(x)|x|^(3/2)` for x ≠ 0 and 0 at x = 0; sign(x) is +1 for positive x and −1 for negative x. Differentiating again gives `f_xx = (15/4)|x|^(1/2)` away from zero. At zero its difference quotient gives `f_xx(0, y) = lim_{t→0}(5/2)|t|^(1/2) = 0`. This second partial is continuous, the mixed partials are zero, and f_yy = 2, so f is C². At the origin the quadratic model is y² and the remainder is `R(h) = |h₁|^(5/2)`. Since `|h₁| ≤ ‖h‖`, `0 ≤ R(h)/‖h‖² ≤ ‖h‖^(1/2) → 0`. Yet the third x derivative at zero does not exist: the difference quotient of f_xx is `(15/4)sign(t)/√|t|`, which has no finite limit.

### Problem 5 (coding)

Write a function that estimates the Hessian of any function of two variables by finite differences, and use it to check Problem 1.

**Solution.** The formulas are central differences: for a diagonal entry, `[f(x + s) − 2f(x) + f(x − s)]/s²` along that coordinate; for the mixed entry, the four-value quotient of this lesson on a rectangle centred at the point, `[f(x+s, y+s) − f(x+s, y−s) − f(x−s, y+s) + f(x−s, y−s)]/(4s²)`. The mixed entry is computed once and used in both off-diagonal positions, which is justified because f is C².

Where the two formulas come from. A **central difference** uses points placed symmetrically on both sides of x (lesson 041 used the first-derivative version `[f(x+s) − f(x−s)]/(2s)`).

1. Diagonal entry, one variable at a time. Taylor's theorem of degree one with the remainder at an unknown point (lesson 042, the form the original text uses for g(t) above): `f(x + s) = f(x) + s f′(x) + (s²/2) f″(ξ₁)` for some ξ₁ between x and x + s.
2. The same with −s: `f(x − s) = f(x) − s f′(x) + (s²/2) f″(ξ₂)` for some ξ₂ between x − s and x.
3. Add the two lines; the terms `s f′(x)` and `−s f′(x)` cancel: `f(x + s) + f(x − s) = 2f(x) + (s²/2)[f″(ξ₁) + f″(ξ₂)]`.
4. Subtract 2f(x) and divide by the nonzero number s²: `[f(x + s) − 2f(x) + f(x − s)]/s² = [f″(ξ₁) + f″(ξ₂)]/2`, the average of the second derivative at two points within s of x.
5. As s → 0 both points tend to x, and f″ is continuous (f is C²), so the quotient tends to f″(x). For a partial derivative, hold the other coordinate fixed and apply the same steps.
6. Mixed entry. Take the lesson's four-value quotient with base corner (x − s, y − s) and sides h = 2s, k = 2s. The far corner is (x + s, y + s), the rectangle is centred at (x, y), and the signed area is `hk = (2s)(2s) = 4s²`. That is the denominator. The rectangle proof shows the quotient equals f_xy at a point inside the rectangle, so it tends to f_xy(x, y) as s → 0.

Check with numbers, exactly, for `g(x, y) = x²y³` at (1, 2) with s = 1/10: the diagonal formula gives exactly 16 = g_xx(1, 2) (g is a polynomial of degree two in x, so f″ is constant in x and the average in step 4 is exact), and the mixed formula gives `1201/50 = 24.02`, close to g_xy(1, 2) = 24.

<!-- run:047-17 -->
```python
import math

import numpy as np


def f(x, y):
    return x**3 + x * y**2 - 3 * x


def hessian_by_differences(func, x, y, s=1e-4):
    f_xx = (func(x + s, y) - 2 * func(x, y) + func(x - s, y)) / s**2
    f_yy = (func(x, y + s) - 2 * func(x, y) + func(x, y - s)) / s**2
    f_xy = (func(x + s, y + s) - func(x + s, y - s) - func(x - s, y + s) + func(x - s, y - s)) / (4 * s**2)
    return np.array([[f_xx, f_xy], [f_xy, f_yy]])


def verdict(eigenvalues, tolerance=1e-3):
    if np.all(eigenvalues > tolerance):
        return "strict local minimum"
    if np.all(eigenvalues < -tolerance):
        return "strict local maximum"
    if np.any(eigenvalues > tolerance) and np.any(eigenvalues < -tolerance):
        return "saddle point"
    return "not decided"


for x, y in [(1.0, 0.0), (-1.0, 0.0), (0.0, math.sqrt(3)), (0.0, -math.sqrt(3))]:
    H = hessian_by_differences(f, x, y)
    eigenvalues = np.linalg.eigvalsh(H)
    exact = np.array([[6 * x, 2 * y], [2 * y, 2 * x]])
    print(f"({x:.3f}, {y:.3f})  eigenvalues {np.round(eigenvalues, 3) + 0.0}  {verdict(eigenvalues)}"
          f"   largest entry error {np.max(np.abs(H - exact)):.1e}")
```
<!-- out:047-17 -->
```text
(1.000, 0.000)  eigenvalues [2. 6.]  strict local minimum   largest entry error 1.2e-08
(-1.000, 0.000)  eigenvalues [-6. -2.]  strict local maximum   largest entry error 1.4e-08
(0.000, 1.732)  eigenvalues [-3.464  3.464]  saddle point   largest entry error 1.1e-12
(0.000, -1.732)  eigenvalues [-3.464  3.464]  saddle point   largest entry error 1.1e-12
```

The four verdicts agree with Problem 1. The eigenvalues at the saddles, ±3.464, are ±2√3. The last column compares the estimated entries with the exact Hessian `[[6x, 2y], [2y, 2x]]`; the errors are small but not zero, because floating-point subtraction of nearly equal numbers loses digits, and dividing by s² = 10⁻⁸ magnifies the loss. That is why `verdict` uses a tolerance of 10⁻³ and not 0. A smaller step s does not always help: it reduces the error of the formula and increases the rounding error.

### Problem 6 (connects to machine learning)

A linear model predicts `w₁·a + w₂·b` from two input features (a, b). With three training examples whose features are the rows of `X = [[1, 0], [1, 1], [1, 2]]` and targets y₁, y₂, y₃, the squared-error loss is `L(w) = (1/2)Σ_i (w₁a_i + w₂b_i − y_i)²`. (a) Find the Hessian of L. (b) Show it does not depend on the targets or on w. (c) Decide whether L has a strict minimum at its critical point. (d) Repeat for `X = [[1, 2], [2, 4]]`.

**Solution.**

1. Write the residual of example i as `r_i = w₁a_i + w₂b_i − y_i`. Then `L = (1/2)Σ r_i²`.
2. `∂L/∂w₁ = Σ r_i·a_i` (chain rule: the derivative of (1/2)r² is r times the derivative of r, and `∂r_i/∂w₁ = a_i`). Likewise `∂L/∂w₂ = Σ r_i·b_i`.
3. Differentiate again. `∂²L/∂w₁² = Σ a_i·a_i`. `∂²L/∂w₁∂w₂ = Σ a_i·b_i`. `∂²L/∂w₂² = Σ b_i·b_i`. The targets y_i and the weights have disappeared: they enter r_i with degree one and are gone after two derivatives.
4. These sums are the entries of XᵀX. So the Hessian is `H = XᵀX` at every w. This answers (a) and (b).
5. For the first X: `Σa² = 1 + 1 + 1 = 3`, `Σab = 0 + 1 + 2 = 3`, `Σb² = 0 + 1 + 4 = 5`. `H = [[3, 3], [3, 5]]`.
6. Determinant `15 − 9 = 6 > 0`, trace `8 > 0`: both eigenvalues positive. They are the roots of `λ² − 8λ + 6 = 0`: `λ = 4 ± √10`, about 0.838 and 7.162.
7. First establish that a critical point exists. Step 2 reads in matrix notation as `∇L(w) = Xᵀ(Xw − y)`. Setting it to zero gives `(XᵀX)w = Xᵀy`. Since det(XᵀX) = 6 ≠ 0, the matrix is invertible, and `w* = (XᵀX)⁻¹Xᵀy` exists uniquely for every target vector y. Its Hessian is positive definite, so the test gives a strict local minimum. In fact, expanding the loss gives `L(w* + d) − L(w*) = dᵀXᵀ(Xw* − y) + (1/2)dᵀHd = (1/2)dᵀHd > 0` for every d ≠ 0. The first term vanishes by the critical-point equation. Thus w* is the unique global minimum on ℝ². This answers (c).
8. For the second X: `Σa² = 1 + 4 = 5`, `Σab = 2 + 8 = 10`, `Σb² = 4 + 16 = 20`. `H = [[5, 10], [10, 20]]`. Determinant `100 − 100 = 0`: one eigenvalue is zero; the other is the trace, 25.
9. The zero eigenvector solves `5v₁ + 10v₂ = 0`: v = (2, −1). Moving w along (2, −1) changes every prediction by `2a − b`, which is 0 for both examples (2·1 − 2 = 0 and 2·2 − 4 = 0). The loss is exactly constant along that direction, but we must still find its smallest level. Set `c = w₁ + 2w₂`. The predictions are c and 2c, so `L(c) = (1/2)[(c − y₁)² + (2c − y₂)²]`. Differentiating gives `L′(c) = (c − y₁) + 2(2c − y₂) = 5c − y₁ − 2y₂`. It vanishes at `c* = (y₁ + 2y₂)/5`. Completing the square gives `L(c) − L(c*) = (5/2)(c − c*)² ≥ 0`, with equality exactly at c*. Every c is reachable, for example with w = (c, 0). Therefore the minimizers are exactly the line `w₁ + 2w₂ = c*`, whose direction is (2, −1).
10. Why the Hessian XᵀX can never have a negative eigenvalue: `vᵀXᵀXv = (Xv)ᵀ(Xv) = ‖Xv‖² ≥ 0` for every v.

<!-- run:047-18 -->
```python
import numpy as np

for name, X in (("three examples", np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])),
                ("two collinear examples", np.array([[1.0, 2.0], [2.0, 4.0]]))):
    H = X.T @ X
    eigenvalues, vectors = np.linalg.eigh(H)
    print(name)
    print("  H = X^T X =", H.tolist())
    print("  eigenvalues:", np.round(eigenvalues, 3) + 0.0)
    flat = vectors[:, 0] / np.max(np.abs(vectors[:, 0]))
    print("  direction of smallest curvature (scaled):", np.round(flat, 3) + 0.0, "  X times it:", np.round(X @ flat, 3) + 0.0)
```
<!-- out:047-18 -->
```text
three examples
  H = X^T X = [[3.0, 3.0], [3.0, 5.0]]
  eigenvalues: [0.838 7.162]
  direction of smallest curvature (scaled): [-1.     0.721]   X times it: [-1.    -0.279  0.442]
two collinear examples
  H = X^T X = [[5.0, 10.0], [10.0, 20.0]]
  eigenvalues: [ 0. 25.]
  direction of smallest curvature (scaled): [-1.   0.5]   X times it: [0. 0.]
```

The second case shows the research lesson: when two features carry the same information, the loss has a flat direction, the minimizer is not unique, and the weights an optimizer returns depend on where it started. Large neural networks have many such directions.

### Problem 7 (hard: a whole curve of critical points)

Let `f(x, y) = x²y²`. Find all critical points, compute the Hessian at each, state what the test says, and decide by other means what kind of point each is.

**Solution.**

1. `f_x = 2xy²`, `f_y = 2x²y`.
2. `f_x = 0` needs x = 0 or y = 0. `f_y = 0` needs x = 0 or y = 0. So the critical points are exactly the points of the two axes: every (a, 0) and every (0, b).
3. Second partials: `f_xx = 2y²`, `f_xy = 4xy`, `f_yy = 2x²`. Hessian `[[2y², 4xy], [4xy, 2x²]]`.
4. At (0, b) with b ≠ 0: `[[2b², 0], [0, 0]]`. Eigenvalues 2b² > 0 and 0. Test: not decided (a minimum or a saddle; not a maximum).
5. At (a, 0) with a ≠ 0: `[[0, 0], [0, 2a²]]`. Eigenvalues 0 and 2a². Test: not decided.
6. At (0, 0): the zero matrix. Test: not decided, anything possible.
7. Decide by other means: `f = (xy)² ≥ 0` everywhere, and f = 0 on both axes. So every critical point is a global minimum. None is strict, because other points of the same axis, arbitrarily close, have the same value.
8. The zero eigenvector at (0, b) is (0, 1), the direction along the y-axis: it points along the set of minimizers. That is the general pattern. When minimizers form a curve, the Hessian at each of them has a zero eigenvalue in the direction of the curve, and the second-derivative test cannot return "strict minimum" because the point is not one.
9. Check with a sample: `f(1/10, 1) = 1/100 > 0` and `f(0, 1 + 1/10) = 0`. Moving off the axis raises f; moving along it does not.

## Notebook

The companion notebook is [pq047_hessians_extrema_and_the_spectral_theorem.ipynb](../../../notebooks/prereq_steps/pq047_hessians_extrema_and_the_spectral_theorem.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the function and the point for a Hessian, the size of the rectangle in the four-value quotient, the symmetric matrix whose quadratic form is drawn on the unit circle, the increment of the Taylor model, and the three matrices of the bowl, saddle and trough pictures. The notebook draws this lesson's figures live from your numbers, adds a contour plot of any 2 × 2 symmetric matrix you type in with its eigen-directions, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq047_hessians_extrema_and_the_spectral_theorem.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Wikipedia, "Symmetry of second derivatives", <https://en.wikipedia.org/wiki/Symmetry_of_second_derivatives>, accessed 2026-12-08. States Schwarz's theorem (also called Clairaut's theorem) under the hypothesis of continuous second partial derivatives near the point, and gives the function `xy(x² − y²)/(x² + y²)`, attributed to Peano, whose mixed partials at the origin are −1 and +1. Used in "Step by step: mixed-partial equality with a rectangle", Idea 4. The proof in this lesson is the lesson's own; the page is cited for the names and for the counterexample.
2. NumPy Developers, "`numpy.linalg.eigh`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html>, accessed 2026-12-08. States that the function returns "the eigenvalues in ascending order, each repeated according to its multiplicity" and that column i of the second output is the normalized eigenvector for eigenvalue i. Used in snippets 047-10, 047-11 and 047-18.
3. NumPy Developers, "`numpy.linalg.eigvalsh`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>, accessed 2026-12-08. Eigenvalues of a real symmetric matrix, in ascending order. Used in snippets 047-13, 047-16 and 047-17. Also "`numpy.linalg.qr`", <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08: the returned Q is "A matrix with orthonormal columns". The Notes identify LAPACK routines `dgeqrf`, `zgeqrf`, `dorgqr`, and `zungqr`, and the raw return description names "Householder reflectors". These establish the implementation used in snippet 047-11; it is not Gram–Schmidt. Also "`numpy.set_printoptions`", <https://numpy.org/doc/stable/reference/generated/numpy.set_printoptions.html>, accessed 2026-12-08: `precision` is the "Number of digits of precision for floating point output", the `floatmode` modes `maxprec` and `maxprec_equal` (the default) "Print at most precision fractional digits", and `suppress=True` means "always print floating point numbers using fixed point notation, in which case numbers equal to zero in the current precision will print as zero". Used in the walk-through of snippet 047-11. (Checked here with NumPy 2.5.4: an array holding 1e20 still printed as `1.e+20` with these options, so the line-by-line text claims fixed-point printing only for small numbers.)
4. Yann Dauphin, Razvan Pascanu, Caglar Gulcehre, Kyunghyun Cho, Surya Ganguli and Yoshua Bengio, "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization", arXiv:1406.2572, submitted 10 June 2014, <https://arxiv.org/abs/1406.2572>, accessed 2026-12-08. The abstract argues that the difficulty in high-dimensional non-convex optimization comes from "the proliferation of saddle points, not local minima", and that such saddle points are surrounded by plateaus that slow learning. Used in "Why a researcher cares" of the Hessian-test section and in the investigation. Only the abstract was read.
5. OpenStax, *Calculus Volume 3*, section 4.7 "Maxima/Minima Problems", <https://openstax.org/books/calculus-volume-3/pages/4-7-maxima-minima-problems>, accessed 2026-12-08. States the second derivative test for two variables with the discriminant `D = f_xx f_yy − (f_xy)²`, including "If D = 0, then the test is inconclusive". Used in "Step by step: critical points and the Hessian test", Idea 1.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that the module "provides support for rational number arithmetic". Used in every snippet that builds a `Fraction`.
7. SymPy Development Team, "Calculus", SymPy 1.14.0 documentation, introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html>, accessed 2026-12-08. States "To take derivatives, use the diff() function". Used in snippets 047-02, 047-08 and 047-21. Also the matrix reference, <https://docs.sympy.org/latest/modules/matrices/matrices.html#sympy.matrices.dense.hessian>, accessed 2026-12-08: "Compute Hessian matrix for a function f wrt parameters in varlist". Used for `s.hessian` in snippet 047-21.

**Secondary sources to expand with**

- Sheldon Axler, *Linear Algebra Done Right*, fourth edition, open access at <https://linear.axler.net/>: a full treatment of inner product spaces leading to the finite-dimensional spectral theorem and the singular value decomposition, by a different proof route from this lesson's.
- Gilbert Strang, MIT OpenCourseWare 18.06SC Linear Algebra, session "Symmetric Matrices and Positive Definiteness", <https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/symmetric-matrices-and-positive-definiteness/>: a lecture on the special eigenvalues and eigenvectors of symmetric matrices and on tests for positive definiteness.
- OpenStax, *Calculus Volume 3*, section 4.7 (source 5 above): many more worked classifications of critical points of two-variable functions, with pictures of the surfaces.

**Unverified**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning*, chapter 4 "Numerical Computation", <https://www.deeplearningbook.org/contents/numerical.html>. The chapter is widely cited for the Hessian, the second derivative test and the effect of curvature on gradient steps in machine-learning notation. The page could not be read through the fetch tool on 2026-12-08, so nothing in this lesson rests on it.
- The original text's attribution-free statements (the spectral theorem, Taylor's theorem with remainder, Fermat's theorem) are proved in this course, in this lesson and in lessons 037 to 046; no external source was needed for them.

[Previous lesson](046_multivariable_chain_rule_and_reverse_mode.md) · [Next lesson](048_convexity_smoothness_and_gradient_descent.md) · [Course map](../../COURSE_MAP.md)
