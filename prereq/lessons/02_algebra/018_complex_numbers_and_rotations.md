# 018 Complex numbers and rotations

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output printed here.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 017. You need real-number algebra, pairs of coordinates, roots, sine and cosine, angle addition, and radians. Complex numbers will later describe oscillation and frequency; this lesson develops their arithmetic and geometry first.

## Learning goals

Calculate with complex numbers and their conjugates. Solve a real quadratic whose roots are nonreal. Convert between Cartesian and polar descriptions, explain multiplication as rotation and scaling, and distinguish a complex equation's roots from a chosen principal square root.

## Extend the number system consistently

No real number has square −1. Introduce a new number i satisfying `i²=−1`, and write a **complex number** as `z=a+bi` for real a and b. Equality means equal corresponding components: `a+bi=c+di` exactly when a=c and b=d. The **real part** is a; the **imaginary part** is the real coefficient b, not the quantity bi. A real number is included by taking b=0.

One concrete construction treats complex numbers as ordered pairs with rules:

```text
(a,b)+(c,d) = (a+c,b+d)
(a,b)(c,d) = (ac−bd,ad+bc).
```

The pair (1,0) acts as one; (0,1) acts as i and squares to (−1,0). These rules explain what the new symbol means operationally. They preserve familiar associativity, distributivity, and commutativity of addition and multiplication; they do not invent a real square root of a negative number.

For example, `(2+3i)+(4−i)=6+2i`. Distribute multiplication and replace i² by −1:

```text
(2+3i)(4−i) = 8−2i+12i−3i² = 11+10i.
```

Powers of i cycle: i, −1, −i, 1, then repeat. Therefore i^6=−1. A minus sign on a complex number negates both components: `−(2−3i)=−2+3i`.


### Step by step: one new number, two rules, and nothing else changes

This part slows down four things: what `i` is, why the multiplication rule for pairs has the form it has, how to add and multiply by hand, and why the powers of i repeat.

**Say it aloud.** Read `i² = −1` as "i squared equals minus one". Read `z = a + bi` as "z equals a plus b i"; by meaning: "the complex number with real part a and imaginary part b". Read `(a,b)(c,d) = (ac−bd, ad+bc)` as "the pair a, b times the pair c, d is the pair a c minus b d, a d plus b c". Say "the imaginary part of three plus four i is four", not "is four i": the imaginary part is the real number that multiplies i. Do not say "i is the square root of minus one" as if there were only one: two complex numbers have square −1, namely i and −i. Do not hear "imaginary" as "does not exist": it is a historical name for the second component.

**How to think about it.**

1. *What kind of object is a complex number?* A pair of real numbers (a,b), written a + bi. The first is the **real part**, the second is the **imaginary part**. Both parts are ordinary real numbers.
2. *What is new?* Only the rule for multiplying two pairs. Addition is component by component, as for points or displacements in lesson 016.
3. *When are two complex numbers equal?* Exactly when both parts are equal. One complex equation is therefore two real equations.
4. *Where are the real numbers?* The real number a is the pair (a,0). On pairs of that form the two rules give ordinary addition and multiplication: `(a,0)(c,0) = (ac − 0, 0 + 0) = (ac, 0)`.
5. *What is i?* The pair (0,1). The statement `i² = −1` is then a calculation with the rule, not an assumption about real numbers.
6. *What is fixed and what varies?* The two rules are fixed. The four real numbers a, b, c, d vary.
7. *What is it not saying?* It does not say that some real number has a negative square. No real number does: a positive times a positive is positive, a negative times a negative is positive, and zero times zero is zero. The new number is outside the real line.

**By hand, every step.** First, check `i² = −1` with the pair rule. Take `(a,b) = (0,1)` and `(c,d) = (0,1)`.

1. First component: `ac − bd = 0×0 − 1×1`. (Substitute into the rule.)
2. `= 0 − 1 = −1`. (Multiply, then subtract.)
3. Second component: `ad + bc = 0×1 + 1×0`. (Substitute.)
4. `= 0 + 0 = 0`. (Multiply, then add.)
5. So `(0,1)(0,1) = (−1,0)`, the pair that stands for the real number −1.

Second, where the multiplication rule comes from. Demand that the familiar laws keep working and that `i² = −1`. Then the product of `a+bi` and `c+di` is forced:

1. `(a+bi)(c+di) = a(c+di) + bi(c+di)`. (Distributive law.)
2. `= ac + adi + bic + bidi`. (Distributive law, twice.)
3. `= ac + adi + bci + bd i²`. (Reorder the factors in each term: commutative law of multiplication.)
4. `= ac + adi + bci + bd×(−1)`. (Replace i² by −1.)
5. `= ac − bd + adi + bci`. (`bd×(−1) = −bd`; reorder the terms: commutative law of addition.)
6. `= (ac − bd) + (ad + bc)i`. (Collect the two terms that contain i: distributive law read backwards.)

The real part is `ac−bd` and the imaginary part is `ad+bc`: this is the pair rule. So the rule is not arbitrary: it is the only rule that agrees with the usual laws and with `i² = −1`.

Third, add `(2+3i) + (4−i)`.

1. Real parts: `2 + 4 = 6`.
2. Imaginary parts: `3 + (−1) = 2`. (The imaginary part of `4−i` is −1, because `−i = (−1)i`.)
3. Result: `6 + 2i`.

Fourth, multiply `(2+3i)(4−i)`. Four products, one for each choice of a term from the first factor and a term from the second.

1. `2 × 4 = 8`.
2. `2 × (−i) = −2i`.
3. `3i × 4 = 12i`.
4. `3i × (−i) = −3i²`.
5. `−3i² = −3 × (−1) = 3`. (Replace i² by −1; a negative times a negative is positive.)
6. Add the real terms: `8 + 3 = 11`.
7. Add the terms with i: `−2i + 12i = 10i`.
8. Result: `11 + 10i`.

Check by a different route, the pair rule with a = 2, b = 3, c = 4, d = −1: `ac − bd = 8 − (3)(−1) = 8 + 3 = 11` and `ad + bc = (2)(−1) + (3)(4) = −2 + 12 = 10`. The routes agree.

Fifth, the powers of i. Start from `i⁰ = 1`: any nonzero number to the power zero is 1, the product with no factors (lesson 006).

1. `i¹ = i`.
2. `i² = −1`. (The defining rule.)
3. `i³ = i² × i = (−1) × i = −i`. (Split off one factor.)
4. `i⁴ = i² × i² = (−1) × (−1) = 1`. (Split into two squares.)
5. `i⁵ = i⁴ × i = 1 × i = i`. The list starts again.
6. For any whole number n ≥ 0, divide n by 4: `n = 4q + r`, with a whole-number quotient q and a remainder r that is 0, 1, 2 or 3. Then `iⁿ = i^(4q+r) = (i⁴)^q × iʳ = 1^q × iʳ = iʳ`. (The product rule `a^(m+n) = a^m × a^n` and the power rule `a^(mn) = (a^m)^n` of lesson 006, then `i⁴ = 1` from step 4.) In words: every complete group of four factors multiplies to 1. Example with remainder 0: `8 = 4 × 2 + 0`, so `i⁸ = (i⁴)² × i⁰ = 1 × 1 = 1`.
7. `i⁶`: 6 divided by 4 leaves remainder 2, so `i⁶ = i² = −1`.

Sixth, the minus sign: `−(2−3i) = (−1)(2−3i) = −2 + 3i`. (Distributive law.) Both parts change sign.

**In Python, line by line.** Plain Python first: a complex number is stored as a pair of whole numbers and the two rules are typed as functions, so nothing is hidden. The last line repeats the work with Python's built-in complex type.

<!-- run:018-01 -->
```python
# Plain Python: a complex number a + bi stored as the pair (a, b) of whole numbers.

def add(z, w):
    a, b = z
    c, d = w
    return (a + c, b + d)

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

one = (1, 0)
i = (0, 1)
print("i * i        =", mul(i, i))
print("one * (2, 3) =", mul(one, (2, 3)))

z, w = (2, 3), (4, -1)
print("z + w =", add(z, w))
print("the four products ac, bd, ad, bc:", 2 * 4, 3 * -1, 2 * -1, 3 * 4)
print("z * w =", mul(z, w))
print("w * z =", mul(w, z))

power = one
for n in range(1, 9):
    power = mul(power, i)
    print(f"i^{n} = {power}")

# The same arithmetic with Python's built-in complex type.
print((2 + 3j) + (4 - 1j), (2 + 3j) * (4 - 1j), 1j ** 6)
```
<!-- out:018-01 -->
```text
i * i        = (-1, 0)
one * (2, 3) = (2, 3)
z + w = (6, 2)
the four products ac, bd, ad, bc: 8 -3 -2 12
z * w = (11, 10)
w * z = (11, 10)
i^1 = (0, 1)
i^2 = (-1, 0)
i^3 = (0, -1)
i^4 = (1, 0)
i^5 = (0, 1)
i^6 = (-1, 0)
i^7 = (0, -1)
i^8 = (1, 0)
(6+2j) (11+10j) (-1+0j)
```

- `def add(z, w):` defines a function of two pairs. `a, b = z` unpacks the first pair into its two parts; `c, d = w` unpacks the second. `return (a + c, b + d)` is the addition rule. Say: "return the pair a plus c, b plus d".
- `def mul(z, w):` is the multiplication rule. Its `return` line reads: "return the pair a c minus b d, a d plus b c".
- `one = (1, 0)` and `i = (0, 1)` name the two special pairs. Here `i` is an ordinary Python name for a pair.
- `mul(i, i)` prints `(-1, 0)`: the first hand calculation. `mul(one, (2, 3))` prints `(2, 3)`: multiplying by the pair (1,0) changes nothing.
- `add(z, w)` prints `(6, 2)`, the third hand calculation. The next line prints the four products ac = 8, bd = −3, ad = −2, bc = 12 that the rule combines: `8 − (−3) = 11` and `−2 + 12 = 10`.
- `mul(z, w)` and `mul(w, z)` both print `(11, 10)`: the order of the factors does not matter.
- `power = one` starts a running product at 1. `for n in range(1, 9):` runs with n = 1, 2, …, 8 (`range(1, 9)` stops before 9). Each pass multiplies the running product by i. The printed pairs repeat with period 4: `(0, 1)`, `(-1, 0)`, `(0, -1)`, `(1, 0)`, which are i, −1, −i, 1.
- The last line uses Python's own complex numbers, where the imaginary unit is written `1j`. It prints `(6+2j) (11+10j) (-1+0j)`: the same sum, the same product, and i⁶ = −1.

**Picture.**

![Left: the arrows for 2 plus 3i and 4 minus i placed tip to tail, and the arrow for their sum 6 plus 2i. Right: the arrow for 2 plus i and its three images after multiplying by i once, twice and three times, each a quarter turn further on the same circle.](../../figures/018_add_multiply.png)

The horizontal axis is the real part and the vertical axis is the imaginary part. Look at the left panel first. The solid arrow is z = 2 + 3i. The thick dashed arrow is w = 4 − i moved so that it starts at the tip of z (the thin dashed arrow shows w starting at the origin). The thick solid arrow from the origin to the end of that path is the sum 6 + 2i. In the right panel the solid arrow is z = 2 + i. Each multiplication by i turns the arrow a quarter turn counterclockwise and keeps its length: the four arrows have four different line styles and end on one dotted circle. Conclude: addition moves along arrows; multiplication by i turns.

**Common mistake.** Forgetting that `i²` is −1 in the fourth product, and calling `bi` the imaginary part.

<!-- run:018-02 -->
```python
z_real, z_imag = 2, 3          # z = 2 + 3i
w_real, w_imag = 4, -1         # w = 4 - i

first, outer, inner, last = z_real * w_real, z_real * w_imag, z_imag * w_real, z_imag * w_imag
print("the four products: 8, -2i, 12i, and", last, "times i^2")

correct = (first - last, outer + inner)        # i^2 = -1: the last product changes sign and joins the real part
slip_plus = (first + last, outer + inner)      # slip 1: i^2 treated as +1
slip_drop = (first, outer + inner)             # slip 2: the i^2 term dropped
print("correct, i^2 = -1    :", correct)
print("slip 1, i^2 = +1     :", slip_plus)
print("slip 2, term dropped :", slip_drop)
print("Python                :", (2 + 3j) * (4 - 1j))

z = 2 + 3j
print("z.imag is", z.imag, "of type", type(z.imag).__name__)
print("the quantity bi is", z.imag * 1j, "of type", type(z.imag * 1j).__name__)
```
<!-- out:018-02 -->
```text
the four products: 8, -2i, 12i, and -3 times i^2
correct, i^2 = -1    : (11, 10)
slip 1, i^2 = +1     : (5, 10)
slip 2, term dropped : (8, 10)
Python                : (11+10j)
z.imag is 3.0 of type float
the quantity bi is 3j of type complex
```

The last of the four products is −3 times i². With `i² = −1` it becomes +3 and the product is (11, 10). Treating i² as +1 gives (5, 10). Dropping the term gives (8, 10). All three have the same imaginary part, so a check of that part alone does not catch the slip. How to notice it: compute once more with the pair rule. A second check uses two facts proved later in this lesson: the squared size of a + bi is `a² + b²` (the squared modulus, defined in the magnitude part), and the size of a product is the product of the sizes (proved in the multiplication part). Here `(2² + 3²) × (4² + (−1)²) = 13 × 17 = 221`, and the correct answer gives `11² + 10² = 121 + 100 = 221`, while the slips give `5² + 10² = 125` and `8² + 10² = 164`. The last two lines settle the vocabulary: `z.imag` is `3.0`, a float, a real number. The quantity `bi` is `3j`, a complex number. "Imaginary part" means the first of these.

Two pieces of Python in this snippet are new here. `z.imag` reads the imaginary part stored inside the Python complex number `z` (and `z.real` reads the real part); the Python calculation part near the end of the lesson explains them fully. `type(x).__name__` gives the name of the type of the value `x`, such as `float` or `complex`.

**Why a researcher cares.** Grouping real numbers in pairs and treating each pair as one complex number is a standard move in sequence models. In [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), line 66 of the function `rope` is `x1, x2 = x[..., 0::2], x[..., 1::2]`: it splits a vector into its even-numbered and odd-numbered entries, so that entries 2p and 2p+1 form the pair (x1, x2) for p = 0, 1, 2, … (here p is a whole-number position in the vector, not the imaginary unit), the real and imaginary part of one complex number. Everything that function does next is the multiplication rule of this section. The main tutorial introduces the same pair rule in [item 31, Complex numbers, Euler's formula and RoPE](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#complex). A researcher who knows only "i is the square root of minus one" cannot read that code; one who knows "a pair with a multiplication rule" can.

## Conjugation makes division inspectable

The **complex conjugate** of `z=a+bi` is `conj(z)=a−bi`, also written z with a bar above it. Geometrically it reflects the point across the real axis. Multiplication gives:

```text
z conj(z) = (a+bi)(a−bi) = a²+b².
```

This is a nonnegative real number, zero only when z=0. Thus any nonzero complex number has an inverse `1/z=conj(z)/(a²+b²)`. For division, multiply numerator and denominator by the denominator's conjugate:

```text
(3+2i)/(1−i)
= (3+2i)(1+i)/[(1−i)(1+i)]
= (1+5i)/2 = 1/2+(5/2)i.
```

The multiplication by a conjugate does not authorize division by zero. State that the denominator is nonzero before using the formula. Multiplying the result back by 1−i recovers 3+2i.


### Step by step: the conjugate, and division as one multiplication

**Say it aloud.** Read `conj(z)` as "the conjugate of z", and z with a bar above it as "z bar". By meaning: "the same real part, the opposite imaginary part; the mirror image across the real axis". Read `z conj(z) = a² + b²` as "z times its conjugate equals a squared plus b squared"; by meaning: "a number times its mirror image is real and equals the squared distance from zero". Read `1/z = conj(z)/(a²+b²)` as "one over z equals the conjugate of z, divided by the sum a squared plus b squared": the whole sum `a² + b²` is the denominator. Do not say "the conjugate changes the sign of the number": −z changes both signs; the conjugate changes only the sign of the imaginary part.

**How to think about it.**

1. *What kind of object is the conjugate?* A function from complex numbers to complex numbers: (a,b) goes to (a,−b).
2. *Why is it useful?* The product `z conj(z)` is a real number. Dividing by a real number is component by component, which is already known. So the conjugate turns "divide by a complex number" into "multiply by a complex number, then divide by a real number".
3. *What is fixed and what varies?* In a division z/w the tool is always the conjugate of the denominator w.
4. *What would break it?* w = 0. Then `w conj(w) = 0`, and the last step would divide by zero. State "w is not zero" before dividing.
5. *What is the smallest example?* `1/i`. The conjugate of i is −i, and `i × (−i) = −i² = 1`. So `1/i = −i/1 = −i`.
6. *What is it not saying?* It does not say that `z conj(z)` equals z². For z = i: `z conj(z) = 1` and `z² = −1`.

**By hand, every step.** First, `z conj(z)` in general.

1. `(a+bi)(a−bi) = a×a + a×(−bi) + bi×a + bi×(−bi)`. (Distributive law: four products.)
2. `= a² − abi + abi − b²i²`. (Multiply each pair.)
3. `= a² − b²i²`. (`−abi + abi = 0`: the middle terms cancel.)
4. `= a² − b²×(−1)`. (Replace i² by −1.)
5. `= a² + b²`. (Minus a negative is plus.)

a² and b² are squares of real numbers, so each is ≥ 0, and the sum is 0 only when both a and b are 0. That is the claim "zero only when z = 0".

Second, the division `(3+2i)/(1−i)`. The denominator `1−i` is not zero.

1. The conjugate of the denominator is `1+i`.
2. Multiply the numerator and the denominator by `1+i`: `(3+2i)/(1−i) = [(3+2i)(1+i)] / [(1−i)(1+i)]`. (Multiplying top and bottom by the same nonzero number does not change a quotient: it multiplies by `(1+i)/(1+i) = 1`.)
3. Denominator: `(1−i)(1+i) = 1² + 1² = 2`. (The first calculation with a = 1, b = −1: `a² + b² = 1 + 1`.)
4. Numerator, four products: `3×1 = 3`, `3×i = 3i`, `2i×1 = 2i`, `2i×i = 2i² = −2`.
5. Add the real terms: `3 − 2 = 1`. Add the terms with i: `3i + 2i = 5i`. Numerator: `1 + 5i`.
6. Divide each part by the real number 2: `(1+5i)/2 = 1/2 + (5/2)i`.

Check by multiplying back: `(1/2 + (5/2)i)(1−i)`.

1. Four products: `1/2`, `−(1/2)i`, `(5/2)i`, `−(5/2)i² = +5/2`.
2. Real terms: `1/2 + 5/2 = 6/2 = 3`. Terms with i: `−1/2 + 5/2 = 4/2 = 2`.
3. Result: `3 + 2i`, the numerator we started with. The division is confirmed.

Third, an inverse: `1/(3+4i)`.

1. `3+4i` is not zero. Its conjugate is `3−4i`.
2. `(3+4i)(3−4i) = 9 + 16 = 25`.
3. `1/(3+4i) = (3−4i)/25 = 3/25 − (4/25)i`.
4. Check: `(3+4i)(3−4i)/25 = 25/25 = 1`.

Fourth, a product that the Transformer uses: `z conj(w)` for `z = a+bi` and `w = c+di`.

1. `conj(w) = c − di`.
2. `(a+bi)(c−di) = ac − adi + bci − bdi²`. (Four products.)
3. `= ac + bd + (bc − ad)i`. (`−bdi² = +bd`; collect.)
4. The real part is `ac + bd`: the first parts multiplied, plus the second parts multiplied.

Example: z = 3+4i, w = 1+2i. `ac + bd = 3 + 8 = 11`, and `bc − ad = 4 − 6 = −2`, so `z conj(w) = 11 − 2i`.

**In Python, line by line.** Plain Python with `fractions.Fraction`, so that the quotient stays exact. In this exact implementation, use an integer or a `Fraction` for every coordinate of both pairs, and a nonzero denominator pair. The two-argument constructor `Fraction(numerator, denominator)` needs rational-number types; it does not accept two floats, even ones such as `1.0` and `2.0` (Python 3.13 documentation, source 15). For float coordinates, use Python's built-in complex division instead. The last two lines compare with that division.

<!-- run:018-03 -->
```python
from fractions import Fraction

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

def conj(z):
    a, b = z
    return (a, -b)

def divide(z, w):
    """Exact z / w for pairs of integers or Fractions; w must not be (0, 0)."""
    c, d = w
    size = c * c + d * d                       # w times its conjugate: a real number
    if size == 0:
        raise ZeroDivisionError("division by the complex number zero")
    top = mul(z, conj(w))
    return (Fraction(top[0], size), Fraction(top[1], size))

z, w = (3, 2), (1, -1)
print("conj(w)            =", conj(w))
print("w * conj(w)        =", mul(w, conj(w)))
print("z * conj(w)        =", mul(z, conj(w)))
q = divide(z, w)
print("z / w              =", q, "that is", q[0], "+", q[1], "i")
print("check (z / w) * w  =", mul(q, w))

inverse = divide((1, 0), (3, 4))
print("1 / (3 + 4i)       =", inverse)
print("check times 3 + 4i =", mul(inverse, (3, 4)))

print("Python: (3 + 2j) / (1 - 1j) =", (3 + 2j) / (1 - 1j))
print("Python: 1 / (3 + 4j)        =", 1 / (3 + 4j))
```
<!-- out:018-03 -->
```text
conj(w)            = (1, 1)
w * conj(w)        = (2, 0)
z * conj(w)        = (1, 5)
z / w              = (Fraction(1, 2), Fraction(5, 2)) that is 1/2 + 5/2 i
check (z / w) * w  = (Fraction(3, 1), Fraction(2, 1))
1 / (3 + 4i)       = (Fraction(3, 25), Fraction(-4, 25))
check times 3 + 4i = (Fraction(1, 1), Fraction(0, 1))
Python: (3 + 2j) / (1 - 1j) = (0.5+2.5j)
Python: 1 / (3 + 4j)        = (0.12-0.16j)
```

- `conj(z)` returns the pair with the second part negated. `conj(w)` prints `(1, 1)`: the conjugate of 1 − i is 1 + i.
- In `divide`, `size = c * c + d * d` is the real number `w conj(w)`. For w = (1, −1) it is 2.
- `if size == 0: raise ZeroDivisionError(...)` stops the function with an error when the denominator is the complex number zero. `raise` is how a Python program reports that it cannot continue.
- `top = mul(z, conj(w))` is the numerator times the conjugate: `(1, 5)`, which is 1 + 5i.
- `Fraction(top[0], size)` divides the real part by the real number `size` exactly; `top[0]` is the first item of the pair and `top[1]` the second.
- `q` prints as `(Fraction(1, 2), Fraction(5, 2))`, that is 1/2 + 5/2 i.
- `mul(q, w)` multiplies back and prints `(Fraction(3, 1), Fraction(2, 1))`: 3 + 2i. The function `mul` works on Fractions without change, because Fractions support `*`, `+` and `-`.
- `divide((1, 0), (3, 4))` is the inverse of 3 + 4i: 3/25 − 4/25 i. Multiplying back gives (1, 0).
- Python's own division prints `(0.5+2.5j)` and `(0.12-0.16j)`: the same numbers as floats.

**Picture.**

![The complex plane with the point 3 plus 4i, its real part 3 as a horizontal segment, its imaginary part 4 as a vertical dashed segment, the arrow from the origin of length 5, and the conjugate 3 minus 4i as the mirror image below the real axis.](../../figures/018_complex_plane.png)

Look first at the round marker: it is z = 3 + 4i, the point (3,4). The solid horizontal segment on the real axis is the real part, 3. The dashed vertical segment is the imaginary part, 4. The solid arrow from the origin has length 5, the modulus of the next section. The square marker is the conjugate 3 − 4i: the same horizontal position, the opposite vertical position. Conclude: conjugation is a reflection across the real axis, and it keeps the length of the arrow.

**Common mistake.** Dividing the real parts and the imaginary parts separately, as in addition.

<!-- run:018-04 -->
```python
z, w = 3 + 2j, 1 - 1j

wrong = complex(z.real / w.real, z.imag / w.imag)     # dividing the parts separately
right = z / w
print("parts divided separately:", wrong)
print("correct quotient        :", right)
print("check, wrong * w        :", wrong * w)
print("check, right * w        :", right * w)

try:
    z / (0 + 0j)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

zero = 0 + 0j
print("0 * conj(0) =", zero * zero.conjugate())
```
<!-- out:018-04 -->
```text
parts divided separately: (3-2j)
correct quotient        : (0.5+2.5j)
check, wrong * w        : (1-5j)
check, right * w        : (3+2j)
ZeroDivisionError: complex division by zero
0 * conj(0) = 0j
```

Dividing the parts separately gives 3 − 2i. A quotient must give back the numerator when it is multiplied by the denominator; the wrong value times w is 1 − 5i, not 3 + 2i, and the correct value 0.5 + 2.5i gives 3 + 2i. Multiplication mixes the two parts, so division cannot be done part by part. How to notice the mistake: always multiply back. The `try` block shows the second point of the original text: dividing by the complex number zero raises `ZeroDivisionError: complex division by zero`, and the last line shows why the conjugate cannot help: `0 × conj(0)` is 0, so the real denominator would be 0 as well. Two pieces of Python here are new: `complex(a, b)` makes the complex number a + bi from two real numbers, and `zero.conjugate()` returns the conjugate of `zero`; the Python calculation part near the end of the lesson explains both.

**Why a researcher cares.** The fourth hand calculation is the bridge from complex numbers to attention. An attention score is built from a sum of products of matching entries of two vectors (lesson 022 will name it the dot product). For one pair of entries (a,b) and (c,d) that sum is `ac + bd`, and the calculation shows that it is the real part of `z conj(w)`. The RoFormer paper writes its score this way: its equation 12 contains the real part of a product in which one factor is "the conjugate complex number" of the key. The tutorial states the same in [item 31](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#complex): the "real-coordinate dot product equals Re(q k̄)". The reason the conjugate appears is the reason given in this section: conjugating reverses the angle of one factor, so the product keeps the difference of the two angles. The part on multiplication below makes that exact.

## Magnitude differs from order

Represent a+bi as the point (a,b) in the **complex plane**. The **modulus** or magnitude is `|z|=√(a²+b²)`. It is distance from zero and is a nonnegative real number. For 3−4i the modulus is five, and its squared modulus is 25. Subtract two complex numbers before taking the modulus to get their separation.

There is no ordering of all complex numbers compatible with the usual real-order rules: adding the same value preserves order, products of positive values are positive, and any nonzero value is either positive or negative. In such an order every nonzero square would be positive: either a value or its negation is positive, and their squares agree. But i²=−1 would then be positive even though 1 is positive, a contradiction. You can order magnitudes or sort pairs by a chosen convention, but that does not make z>0 an ordinary complex arithmetic relation.

Conjugation and magnitude interact: `|conj(z)|=|z|`, `|z|²=z conj(z)`. Do not confuse z² with |z|²: for z=i, z²=−1 but |z|²=1. This distinction later matters in complex inner products and energy calculations.


### Step by step: the size of a complex number, and why there is no "greater than"

**Say it aloud.** Read `|z|` as "the modulus of z" or "the absolute value of z"; by meaning: "the distance of the point z from zero". Read `|z| = √(a²+b²)` as "the modulus of z equals the square root of a squared plus b squared". Read `|z|² = z conj(z)` as "the squared modulus of z equals z times its conjugate". Read `|z−w|` as "the modulus of z minus w"; by meaning: "the distance between the points z and w". Do not read `|z|²` as "z squared": for a complex z these are different numbers.

**How to think about it.**

1. *What kind of object is |z|?* A real number that is never negative. The modulus takes a complex number and returns a real one.
2. *Where does the formula come from?* The point (a,b) and the origin are the ends of the hypotenuse of a right triangle with legs |a| and |b|. The distance formula of lesson 016 gives `√(a²+b²)`.
3. *What can be compared?* Moduli are real numbers, so `|z| < |w|` makes sense: z is nearer to zero than w. The complex numbers themselves cannot be put in an order that respects arithmetic; the proof is below.
4. *What is the smallest example?* `|i| = √(0²+1²) = 1`. The number i is at distance 1 from zero, as 1 and −1 are.
5. *What would break it?* Using `z²` where `|z|²` is meant. The first can be negative or nonreal.
6. *What is it not saying?* "No order" does not forbid sorting a list of complex numbers by some chosen rule, for example by modulus. It says that no rule can behave like `<` on the real numbers.

**By hand, every step.** First, the modulus of `3−4i`.

1. a = 3, b = −4.
2. `a² = 9`, `b² = (−4)² = 16`. (A negative number squared is positive.)
3. `a² + b² = 25`. This is the squared modulus.
4. `|z| = √25 = 5`. (The nonnegative square root.)
5. Check with the conjugate: `(3−4i)(3+4i) = 9 + 16 = 25 = |z|²`.

Second, the distance between `1+2i` and `4+6i`.

1. Subtract first: `(1+2i) − (4+6i) = (1−4) + (2−6)i = −3 − 4i`.
2. Then take the modulus: `|−3−4i| = √(9+16) = 5`.
3. Check with the distance formula of lesson 016 for the points (1,2) and (4,6): `√((4−1)² + (6−2)²) = √(9+16) = 5`. The two agree: the modulus of a difference is the distance.

Third, `z²` against `|z|²` for `z = 3−4i`.

1. `z² = (3−4i)(3−4i) = 9 − 12i − 12i + 16i²`. (Four products.)
2. `= 9 − 24i − 16 = −7 − 24i`. (`16i² = −16`.)
3. `|z|² = 25`. (First calculation.)
4. `−7 − 24i` is not 25. They are related in one way only: `|z²| = √(49 + 576) = √625 = 25`.

Fourth, the proof that no arithmetic order exists, slowed down. To show: there is no relation "z > 0" on complex numbers with these two properties. (P1) For every nonzero z, exactly one of `z > 0` and `−z > 0` holds. (P2) If `z > 0` and `w > 0`, then `zw > 0`. The method is proof by contradiction (lesson 010): assume such a relation exists and derive two statements that cannot both be true.

1. Take any nonzero z. By (P1) there are two cases.
2. Case `z > 0`: then `z × z > 0` by (P2). So `z² > 0`.
3. Case `−z > 0`: then `(−z)(−z) > 0` by (P2). And `(−z)(−z) = z²`, because the two minus signs multiply to plus. So `z² > 0`.
4. In both cases `z² > 0`: every nonzero square is positive. (Steps 2 and 3.)
5. Apply step 4 to z = 1: `1² = 1`, so `1 > 0`.
6. Apply step 4 to z = i: `i² = −1`, so `−1 > 0`.
7. Apply (P1) to the nonzero number 1: exactly one of `1 > 0` and `−1 > 0` holds. Steps 5 and 6 say that both hold. Contradiction.
8. So the assumption was false: no such relation exists.

Where each hypothesis is used: (P1) in steps 1 and 7; (P2) in steps 2 and 3; the existence of a number with square −1 in step 6. For the real numbers step 6 is impossible, which is why the real numbers can be ordered.

**In Python, line by line.** Plain Python and the `math` module.

<!-- run:018-05 -->
```python
import math

z = 3 - 4j
print("|z| by hand   :", math.sqrt(3 ** 2 + (-4) ** 2))
print("abs(z)        :", abs(z))
print("|z|^2         :", abs(z) ** 2)
print("z * conj(z)   :", z * z.conjugate())
print("z squared     :", z ** 2)
print("|conj(z)|     :", abs(z.conjugate()))

a, b = 1 + 2j, 4 + 6j
print("distance between 1+2i and 4+6i:", abs(a - b))

print("i squared:", 1j ** 2, "  |i| squared:", abs(1j) ** 2)

try:
    print(1j < 2j)
except TypeError as e:
    print(type(e).__name__ + ":", e)

values = [3 - 4j, 1j, -2 + 0j, 1 + 1j]
print("sorted by modulus:", sorted(values, key=abs))
print("their moduli     :", [round(abs(v), 6) for v in sorted(values, key=abs)])
```
<!-- out:018-05 -->
```text
|z| by hand   : 5.0
abs(z)        : 5.0
|z|^2         : 25.0
z * conj(z)   : (25+0j)
z squared     : (-7-24j)
|conj(z)|     : 5.0
distance between 1+2i and 4+6i: 5.0
i squared: (-1+0j)   |i| squared: 1.0
TypeError: '<' not supported between instances of 'complex' and 'complex'
sorted by modulus: [1j, (1+1j), (-2+0j), (3-4j)]
their moduli     : [1.0, 1.414214, 2.0, 5.0]
```

- `z = 3 - 4j` makes a Python complex number. `4j` is Python's way to write 4i.
- `math.sqrt(3 ** 2 + (-4) ** 2)` is the hand formula; the parentheses around `-4` are needed, because `-4 ** 2` means `−(4²)` in Python.
- `abs(z)` is the built-in modulus. Both print `5.0`.
- `abs(z) ** 2` prints `25.0`, a float. `z * z.conjugate()` prints `(25+0j)`, a complex number whose imaginary part is zero. The values agree; the types differ.
- `z ** 2` prints `(-7-24j)`: the third hand calculation. It is not 25.
- `abs(a - b)` is the distance between two points: subtract, then take the modulus.
- `1j ** 2` is `(-1+0j)` and `abs(1j) ** 2` is `1.0`: the example of the original text.
- `1j < 2j` raises `TypeError: '<' not supported between instances of 'complex' and 'complex'`. Python refuses to order complex numbers, for the reason proved above.
- `sorted(values, key=abs)` sorts the list by a chosen real quantity, the modulus. `key=abs` tells `sorted` to compare `abs(v)` for each item `v`. The result is ordered by distance from zero: 1.0, 1.414214, 2.0, 5.0. This is a convention chosen by the programmer, not an order of the complex numbers.

**Common mistake.** Writing `z ** 2` or `(z - w) ** 2` where a squared size is meant. The snippet above shows the output: for z = 3 − 4i, `z ** 2` is `(-7-24j)` and the squared modulus is `25.0`. A "squared error" computed as `(z - w) ** 2` can be negative or nonreal, and then "make the error small" has no meaning, because complex numbers have no order. How to notice it: a squared size must have a nonnegative real value. A printed `j` alone does not signal an error: the correct `z * z.conjugate()` prints `(25+0j)`, whose imaginary part is zero. Check that the imaginary part is zero, allowing for rounding, and check the formula used; a nonnegative real value alone does not prove that the formula is right. The repair: `abs(z - w) ** 2`, or equivalently the real part of `(z - w) * (z - w).conjugate()`.

**Why a researcher cares.** Training minimizes a loss, and "minimize" needs the comparison "smaller than". By the proof above, a loss must therefore be a real number. Whenever complex numbers appear inside a model or a signal-processing step, the quantity that is compared or minimized is a modulus, a squared modulus, or a real part. One place in this repository where complex values appear: [`code/17_efficient_attention.py`](../../../code/17_efficient_attention.py), lines 442 to 444, calls `torch.fft.rfft`, whose output is an array of complex numbers, multiplies two such arrays, and transforms the product back to real numbers with `torch.fft.irfft`. The products on line 444 are complex multiplications of the kind in this lesson. The error to avoid in your own work is the one in the common mistake: squaring a complex difference instead of taking its squared modulus.

## Polar form separates size from direction

For a nonzero z, let r=|z|>0 and choose an angle θ pointing toward (a,b). Then:

```text
z = r(cos θ+i sin θ).
```

This is **polar form**. θ is an **argument** of z. Arguments are not unique: θ and θ+2kπ describe the same point for every integer k. A chosen interval such as `(−π,π]` selects a principal argument, with a convention at the interval boundary. Under this choice −2 receives angle π, not −π. The selected angle jumps when a point crosses the negative real axis; this selection rule is called a branch. Zero has magnitude zero but no unique direction; do not infer a meaningful angle from a software convention at (0,0).

For 1+i, r=√2 and θ=π/4. For −2, r=2 and θ=π is one choice. To recover coordinates use `a=r cos θ`, `b=r sin θ`. A negative real part alone does not mean the full magnitude is negative.


### Step by step: from (a, b) to (r, θ) and back

The same point of the plane can be given in two ways: by its two coordinates (the **Cartesian** description, a + bi), or by its distance from zero and its direction (the **polar** description). This part shows how to change from one to the other, and why the angle needs a convention.

**Say it aloud.** Read `z = r(cos θ + i sin θ)` as "z equals r times, cos theta plus i sine theta". By meaning: "z is at distance r from zero, in the direction that makes the angle theta with the positive real axis". Call θ "an argument of z", with "an" and not "the": many angles fit. "The principal argument" is the one fitting angle in the chosen interval `(−π, π]`. Read `(−π, π]` as "the interval from minus pi to pi, open at minus pi and closed at pi": the round bracket excludes −π and the square bracket includes π (lesson 009). Do not call a negative real part "a negative magnitude": r is never negative.

**How to think about it.**

1. *What kind of objects are r and θ?* Two real numbers. r is a distance, so r ≥ 0. θ is an angle in radians.
2. *Why does every nonzero z have a polar form?* Divide z by its modulus r > 0. The result z/r has modulus 1, so it is a point of the unit circle. By the definition in lesson 017, every point of the unit circle is `(cos θ, sin θ)` for some angle θ. Multiply back by r.
3. *What is fixed and what varies?* For one z, the number r is determined. θ is determined only up to full turns.
4. *How do I find θ?* Find the quadrant of the point (a,b) from the signs of a and b. Find the related acute angle from the triangle with legs |a| and |b|. Combine the two, as in lesson 017. In code, `atan2(b, a)` does all three steps.
5. *What would break it?* z = 0. Its modulus is 0 and it points in no direction. Software may still return an angle for zero; that number is a convention and carries no information.
6. *What is a branch?* A rule that selects one argument for every nonzero z. Any such rule must jump somewhere, because after a full turn the angle has grown by 2π but the point is back where it started. The usual rule puts the jump on the negative real axis.
7. *What is it not saying?* Polar form is not a different number. `1 + i` and `√2(cos(π/4) + i sin(π/4))` are the same complex number written two ways.

**By hand, every step.** First, `1 + i` to polar form.

1. a = 1, b = 1.
2. `r = √(1² + 1²) = √2`. (Modulus.)
3. Both parts are positive: the point (1,1) is in quadrant I.
4. The triangle has legs 1 and 1: it is the 45 degree triangle of lesson 017, so θ = π/4.
5. `1 + i = √2(cos(π/4) + i sin(π/4))`.
6. Check by going back: `√2 × cos(π/4) = √2 × √2/2 = 2/2 = 1` and `√2 × sin(π/4) = 1`.

Second, `−2` to polar form.

1. a = −2, b = 0. `r = √(4 + 0) = 2`.
2. The point (−2,0) is on the negative real axis: a half turn from the positive real axis. θ = π.
3. Check: `2(cos π + i sin π) = 2(−1 + 0i) = −2`.
4. −π describes the same direction, but the interval `(−π, π]` excludes −π and includes π, so the principal argument is π.

Third, `−1 − i` to polar form.

1. a = −1, b = −1. `r = √(1 + 1) = √2`.
2. Both parts are negative: quadrant III.
3. The related acute angle comes from legs 1 and 1: π/4.
4. Quadrant III is a half turn plus the related angle: `θ = π + π/4 = 5π/4`.
5. Principal argument: 5π/4 is larger than π, so subtract one full turn. `5π/4 − 2π = 5π/4 − 8π/4 = −3π/4`.
6. Check with 5π/4: `√2 cos(5π/4) = √2 × (−√2/2) = −1` and `√2 sin(5π/4) = −1`.

Fourth, from polar to Cartesian: r = 4, θ = 2π/3.

1. `a = r cos θ = 4 cos(2π/3)`. 2π/3 is in quadrant II with related angle π/3, so `cos(2π/3) = −1/2`. `a = −2`.
2. `b = r sin θ = 4 sin(2π/3) = 4 × √3/2 = 2√3 ≈ 3.464102`.
3. `z = −2 + 2√3 i`.
4. Check the modulus: `√((−2)² + (2√3)²) = √(4 + 12) = √16 = 4`.

**In Python, line by line.** Plain Python with `math`, then the ready-made functions of `cmath`, the standard module for complex mathematics.

<!-- run:018-06 -->
```python
import cmath
import math

for z in [1 + 1j, -2 + 0j, -1 - 1j, 3 - 4j]:
    r = math.hypot(z.real, z.imag)             # the modulus, by the distance formula
    theta = math.atan2(z.imag, z.real)         # the principal argument (see the note on -0.0 below)
    back = complex(r * math.cos(theta), r * math.sin(theta))
    print(f"z = {z}:  r = {r:.6f}  theta = {theta:.6f} = {theta / math.pi:.4f} * pi   back: ({back.real:.6f}, {back.imag:.6f})")

print("cmath.polar(1 + 1j):", tuple(round(v, 6) for v in cmath.polar(1 + 1j)))
print("cmath.rect(2, pi)  :", cmath.rect(2, math.pi))

# Arguments are not unique: theta and theta + 2*pi give the same point.
r, theta = math.sqrt(2), math.pi / 4
for k in [-1, 0, 1]:
    angle = theta + 2 * k * math.pi
    print(f"angle {angle:>9.6f}: ({r * math.cos(angle):.6f}, {r * math.sin(angle):.6f})")

# The principal argument jumps across the negative real axis.
print("just above -1:", round(cmath.phase(complex(-1.0, 0.001)), 6))
print("just below -1:", round(cmath.phase(complex(-1.0, -0.001)), 6))
print("exactly -2   :", round(cmath.phase(-2 + 0j), 6))
print("-2, imaginary part -0.0:", round(cmath.phase(complex(-2.0, -0.0)), 6))
print("phase(0)     :", cmath.phase(0j), " abs(0):", abs(0j))
```
<!-- out:018-06 -->
```text
z = (1+1j):  r = 1.414214  theta = 0.785398 = 0.2500 * pi   back: (1.000000, 1.000000)
z = (-2+0j):  r = 2.000000  theta = 3.141593 = 1.0000 * pi   back: (-2.000000, 0.000000)
z = (-1-1j):  r = 1.414214  theta = -2.356194 = -0.7500 * pi   back: (-1.000000, -1.000000)
z = (3-4j):  r = 5.000000  theta = -0.927295 = -0.2952 * pi   back: (3.000000, -4.000000)
cmath.polar(1 + 1j): (1.414214, 0.785398)
cmath.rect(2, pi)  : (-2+2.4492935982947064e-16j)
angle -5.497787: (1.000000, 1.000000)
angle  0.785398: (1.000000, 1.000000)
angle  7.068583: (1.000000, 1.000000)
just above -1: 3.140593
just below -1: -3.140593
exactly -2   : 3.141593
-2, imaginary part -0.0: -3.141593
phase(0)     : 0.0  abs(0): 0.0
```

- The loop visits four numbers. `z.real` and `z.imag` are the two parts, as floats.
- `r = math.hypot(z.real, z.imag)` is `√(a²+b²)` (lesson 016). Say: "r is assigned the hypotenuse of the real part and the imaginary part".
- `theta = math.atan2(z.imag, z.real)` is the principal argument, in `(−π, π]` except for one case with negative zero explained below. The order is imaginary part first, then real part: y, then x (lesson 017).
- `back = complex(r * math.cos(theta), r * math.sin(theta))` rebuilds the number from r and θ. `complex(a, b)` makes the complex number a + bi.
- The four printed rows match the hand work: 1 + i has θ = 0.25π; −2 has θ = π; −1 − i has θ = −0.75π; and 3 − 4i, which has no "nice" angle, has θ = −0.2952π. Each "back" pair equals the starting number.
- `cmath.polar(1 + 1j)` returns the pair (r, θ) in one call: (1.414214, 0.785398).
- `cmath.rect(2, math.pi)` goes the other way. It prints `(-2+2.4492935982947064e-16j)`: the imaginary part should be 0 and is a float leftover of size 10⁻¹⁶, because the float `math.pi` is not exactly π.
- The next loop adds −2π, 0 and 2π to the angle π/4. All three angles give the point (1, 1).
- The two `cmath.phase` lines take two points very near −1, one slightly above the real axis and one slightly below. Their principal arguments are 3.140593 and −3.140593: almost a full turn apart, for two points that are 0.002 apart. That is the jump of the branch. Exactly on the negative real axis the result depends on the sign of the zero in the imaginary part. Floats have two zeros, `0.0` and `-0.0` (negative zero), which are equal as numbers but carry a sign. For `-2 + 0j`, whose imaginary part is `0.0`, the result is π (3.141593). For `complex(-2.0, -0.0)` it is −π (−3.141593): the Python documentation says that the sign of the result is the sign of `z.imag`, "even when `z.imag` is zero", so the range of `cmath.phase` and `math.atan2` is the closed interval `[−π, π]`. Negative zeros arise in ordinary calculations, for example `cmath.rect(-2, 0.0)` in the common mistake below returns `(-2-0j)`. Mathematically −2 has principal argument π; in code, expect −π when the imaginary part is `-0.0`.
- `cmath.phase(0j)` returns `0.0`. This is a convention of the software. Zero has no direction.

**Picture.**

![Left: the arrows for 1 plus i and for minus 1 minus i in the complex plane, with the angle pi over 4 for the first and the two angles minus 3 pi over 4 and 5 pi over 4 for the second, and the negative real axis marked as the branch cut. Right: the principal argument plotted against how far a point has turned around the unit circle; it follows the turn up to pi and then drops by two pi.](../../figures/018_polar_branch.png)

Left panel: both axes are the parts of the number. The solid arrow is 1 + i with its angle π/4. The dashed arrow is −1 − i. Two arcs lead to it: the dashed arc goes clockwise, −3π/4, the principal argument; the dotted arc goes counterclockwise, 5π/4. Both end on the same arrow. The thick grey line on the negative real axis is where the principal argument jumps; it is called the **branch cut**. Right panel: the horizontal axis is how far a point has turned around the unit circle, from 0 to 2π. The dashed line is that turn itself. The thick line is the reported principal argument: it follows the turn up to π (filled dot, included) and then continues from −π (open dot, excluded). Conclude: the jump is a property of the convention, not of the points.

**Common mistake.** Using `atan(b/a)` for the angle, or accepting a negative "radius".

<!-- run:018-07 -->
```python
import cmath
import math

a, b = -1.0, -1.0                      # the point -1 - i, in quadrant III
r = math.hypot(a, b)

wrong_angle = math.atan(b / a)         # the slope b/a is +1: the quadrant is lost
right_angle = math.atan2(b, a)
print("atan(b / a) :", round(wrong_angle, 6), "=", round(wrong_angle / math.pi, 4), "* pi")
print("atan2(b, a) :", round(right_angle, 6), "=", round(right_angle / math.pi, 4), "* pi")

wrong_point = cmath.rect(r, wrong_angle)
right_point = cmath.rect(r, right_angle)
print("rebuilt from the wrong angle:", complex(round(wrong_point.real, 6), round(wrong_point.imag, 6)))
print("rebuilt from the right angle:", complex(round(right_point.real, 6), round(right_point.imag, 6)))

print("negative 'radius':", cmath.rect(-2, 0.0), " its modulus:", abs(cmath.rect(-2, 0.0)))
```
<!-- out:018-07 -->
```text
atan(b / a) : 0.785398 = 0.25 * pi
atan2(b, a) : -2.356194 = -0.75 * pi
rebuilt from the wrong angle: (1+1j)
rebuilt from the right angle: (-1-1j)
negative 'radius': (-2-0j)  its modulus: 2.0
```

For −1 − i the slope b/a is +1, the same as for 1 + i. `atan` returns 0.25π, and the number rebuilt from that angle is 1 + i: the opposite point. `atan2` returns −0.75π and rebuilds −1 − i. How to notice the mistake: always convert back and compare with the number you started from. The last line shows the second slip. `cmath.rect(-2, 0.0)` accepts a negative first argument and returns −2, whose modulus is 2 and whose argument is π, not 0. A polar form with a negative "r" is not a polar form; write −2 as `2(cos π + i sin π)`. (The output shows `-0j` for the imaginary part: floats have a negative zero, and it equals zero. Because of that sign, `cmath.phase` of this value returns −π, not π, as the polar snippet above showed.)

**Why a researcher cares.** Angles that come out of `atan2`, `cmath.phase` or NumPy's `np.angle` are principal arguments, so they jump by 2π at the branch cut. If you subtract two such angles to measure "how far apart are these directions", or average them, or plot them against time, the jump produces false large values. The standard repair is to compare the points and not the angles: divide one complex number by the other and take the argument of the quotient, or work with the cosine and sine directly. The positional methods of the Transformer use sine and cosine directly. They compute angles such as `pos × ω`, where `pos` is the position of a token (0, 1, 2, …) and `ω` (the Greek letter omega) is the angular frequency of one pair of columns, the number of radians the angle grows per position. In [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), line 64 stores these angles in `ang` before line 65 computes their cosine and sine. These are unwrapped angles: they are not reduced to a principal-argument interval. In [`code/transformer.py`](../../../code/transformer.py), the frequency array is called `div`; lines 237 and 238 store `sin(pos × div)` and `cos(pos × div)` in the positional table. The sine and cosine describe a point of the unit circle and have no principal-argument jump. That property does not depend on whether the intermediate angles are stored.

## Multiplication adds angles and multiplies magnitudes

Multiply two polar forms and collect real and imaginary components. The angle addition identities from lesson 017 give:

```text
[r(cos α+i sin α)][s(cos β+i sin β)]
= rs[cos(α+β)+i sin(α+β)].
```

Thus `|zw|=|z||w|`. Multiplication by i adds π/2 to the direction: `i(a+bi)=−b+ai`, sending (a,b) to (−b,a). Multiplying by 2i also doubles lengths. For z=3+4i, iz=−4+3i; both have magnitude five.

Let `cis θ=cos θ+i sin θ` as an abbreviation introduced here. The product rule says `cis α cis β=cis(α+β)`. Repeated multiplication proves **De Moivre's formula** for nonnegative integers n: `(cis θ)^n=cis(nθ)`. For a nonzero radius, `(r cis θ)^n=r^n cis(nθ)`. The exponent law for negative integers follows by inverses.

For a preview of later analysis, complex exponential notation is chosen consistently so that `e^(iθ)=cis θ`, called Euler's formula. A calculus lesson will define the complex exponential via convergent power series and derive the identity. Here every rotation calculation follows from sine, cosine, and their addition formulas; no unproved series manipulation is needed.


### Step by step: multiply the lengths, add the angles

This is the central fact of the lesson. It turns the rotation of lesson 017, which needed two formulas with four products, into one multiplication.

**Say it aloud.** Read `[r cis α][s cis β] = rs cis(α+β)` as "r cis alpha times s cis beta equals r s cis of alpha plus beta". "cis" is an abbreviation of "cos plus i sine"; say it as one short word, or say "cos plus i sine" in full. By meaning: "to multiply two complex numbers, multiply their distances from zero and add their angles". Read `|zw| = |z||w|` as "the modulus of z w equals the modulus of z times the modulus of w". Read `(cis θ)ⁿ = cis(nθ)` as "cis theta to the n equals cis of n theta"; by meaning: "n equal turns in a row make one turn of n times the angle". Read `e^(iθ)` as "e to the i theta"; in this lesson it is another way to write cis θ. Do not say "multiplying by i makes a number imaginary": it turns the number by a quarter turn; `i × i` is real.

**How to think about it.**

1. *What kind of object is cis θ?* A complex number of modulus 1: the point of the unit circle at angle θ.
2. *What does multiplying by cis α do to another number?* It rotates it by α about zero and keeps its length. Multiplying by a positive real number r stretches the length by r and keeps the direction. Multiplying by `r cis α` does both.
3. *What is fixed and what varies?* For "rotate by α" the multiplier cis α is fixed and the number being turned varies.
4. *Why should the angles add?* Because the product formula contains exactly the two angle addition formulas of lesson 017. The proof below shows them appear.
5. *What is the smallest example?* `i × i`. i has modulus 1 and angle π/2. The product has modulus 1 × 1 = 1 and angle π/2 + π/2 = π. That is −1.
6. *What would break it?* Zero has no angle, so the rule "add the angles" does not apply to a product with zero; the product is zero. And added angles can leave the interval `(−π, π]`: the sum is an argument of the product, but perhaps not the principal one.
7. *What is it not saying?* It does not say that addition of complex numbers has a simple polar rule. Add in Cartesian form; multiply in polar form.

**By hand, every step.** First, the proof. To show: `[r cis α][s cis β] = rs cis(α+β)`. May be assumed: the multiplication rule, and the two angle addition formulas of lesson 017.

1. `[r(cos α + i sin α)][s(cos β + i sin β)] = rs (cos α + i sin α)(cos β + i sin β)`. (Reorder the real factors r and s to the front: commutative and associative laws.)
2. Multiply the two brackets, four products: `cos α cos β`, `i cos α sin β`, `i sin α cos β`, `i² sin α sin β`.
3. `i² sin α sin β = −sin α sin β`. (Replace i² by −1.)
4. Real part: `cos α cos β − sin α sin β`. Imaginary part: `cos α sin β + sin α cos β`. (Collect.)
5. Real part `= cos(α+β)`. (Addition formula for cosine, lesson 017.)
6. Imaginary part `= sin(α+β)`. (Addition formula for sine, lesson 017, with its two terms in the other order.)
7. So the product is `rs(cos(α+β) + i sin(α+β)) = rs cis(α+β)`.

Where each hypothesis is used: `i² = −1` in step 3; the addition formulas in steps 5 and 6. Taking the modulus of both sides gives `|zw| = rs = |z||w|`, because cis of any angle has modulus 1.

Second, numbers. Let `z = 2 cis(π/6)` and `w = 3 cis(π/3)`.

1. Polar route: lengths `2 × 3 = 6`; angles `π/6 + π/3 = π/6 + 2π/6 = 3π/6 = π/2`. Product: `6 cis(π/2) = 6(0 + i) = 6i`.
2. Cartesian route. `z = 2(√3/2 + i/2) = √3 + i`. `w = 3(1/2 + i√3/2) = 3/2 + (3√3/2)i`.
3. Real part of the product, `ac − bd`: `√3 × 3/2 − 1 × 3√3/2 = 3√3/2 − 3√3/2 = 0`.
4. Imaginary part, `ad + bc`: `√3 × 3√3/2 + 1 × 3/2 = 9/2 + 3/2 = 12/2 = 6`. (`√3 × √3 = 3`.)
5. Product: `0 + 6i = 6i`. The two routes agree.

Third, multiplying by i is a quarter turn.

1. `i(a+bi) = ai + bi²`. (Distributive law.)
2. `= ai − b = −b + ai`. (`i² = −1`; reorder.)
3. The point (a,b) goes to (−b,a): the quarter-turn rule of lesson 017.
4. Example: `i(3+4i) = 3i + 4i² = −4 + 3i`. Moduli: `√(9+16) = 5` and `√(16+9) = 5`.
5. `2i(3+4i) = 2(−4+3i) = −8 + 6i`, with modulus `√(64+36) = 10`: a quarter turn and a doubling.

Fourth, multiplying by cis α is the rotation formula of lesson 017.

1. `(cos α + i sin α)(x + iy)`, four products: `x cos α`, `iy cos α`, `ix sin α`, `i² y sin α = −y sin α`.
2. Real part: `x cos α − y sin α`. Imaginary part: `x sin α + y cos α`.
3. These are the two coordinates of the rotated point in lesson 017. One complex multiplication is one rotation.

Fifth, De Moivre's formula for n = 1, 2, 3, and then for every n.

1. n = 1: `(cis θ)¹ = cis θ = cis(1θ)`.
2. n = 2: `(cis θ)² = cis θ × cis θ = cis(θ+θ) = cis(2θ)`. (Product rule with α = β = θ.)
3. n = 3: `(cis θ)³ = (cis θ)² × cis θ = cis(2θ) × cis θ = cis(2θ+θ) = cis(3θ)`. (Step 2, then the product rule.)
4. In general: if `(cis θ)ⁿ = cis(nθ)` holds for one n, then `(cis θ)ⁿ⁺¹ = cis(nθ) × cis θ = cis(nθ+θ) = cis((n+1)θ)`. It holds for n = 1, so it holds for 2, then 3, and so on for every positive whole number. For n = 0 both sides are 1.
5. Example, `(1+i)⁴`: `1 + i = √2 cis(π/4)`. Length: `(√2)⁴ = (√2 × √2)² = 2² = 4`. Angle: `4 × π/4 = π`. Result: `4 cis π = −4`.
6. Check by a different route: `(1+i)² = 1 + 2i + i² = 2i`, and `(2i)² = 4i² = −4`.

Sixth, the conjugate reverses the angle, and the inverse of a turn is the opposite turn.

1. `conj(r cis θ) = r(cos θ − i sin θ)`. (Negate the imaginary part.)
2. `cos θ = cos(−θ)` and `−sin θ = sin(−θ)`. (Even and odd rules, lesson 017.)
3. So `conj(r cis θ) = r cis(−θ)`: the same length, the opposite angle.
4. `cis θ × cis(−θ) = cis(θ−θ) = cis 0 = 1`. So `1/cis θ = cis(−θ)`. (A number whose product with cis θ is 1 is the inverse of cis θ.)
5. Negative powers, for a positive whole number n. `(cis θ)⁻ⁿ` means `(1/cis θ)ⁿ`, n factors of the inverse. (Lesson 006: `a⁻ⁿ = 1/aⁿ` for nonzero a; and `1/aⁿ = (1/a)ⁿ`, because n copies of 1/a multiply to 1 divided by n copies of a.) Then `(1/cis θ)ⁿ = (cis(−θ))ⁿ` (step 4) `= cis(n × (−θ))` (De Moivre for positive n, fifth calculation, with the angle −θ) `= cis(−nθ)`. This is De Moivre's formula for negative whole exponents.
6. With a length: for r > 0, `(r cis θ)⁻ⁿ = (1/(r cis θ))ⁿ = ((1/r) cis(−θ))ⁿ = (1/r)ⁿ cis(−nθ) = r⁻ⁿ cis(−nθ)`. (`1/(r cis θ) = (1/r) × (1/cis θ)`; then the n-th power of a product is the product of the n-th powers, because multiplication is commutative.)
7. For `z = r cis α` and `w = s cis β`: `z conj(w) = r cis α × s cis(−β) = rs cis(α−β)`. A product with a conjugate keeps the **difference** of the angles.

**In Python, line by line.** Plain Python, `math` and `cmath`. The function `cis` is the abbreviation of the lesson; `rotate` is copied from lesson 017 for comparison.

<!-- run:018-08 -->
```python
import cmath
import math

def cis(theta):
    """cos(theta) + i sin(theta): the point of the unit circle at angle theta."""
    return complex(math.cos(theta), math.sin(theta))

z = 2 * cis(math.pi / 6)        # modulus 2, angle 30 degrees
w = 3 * cis(math.pi / 3)        # modulus 3, angle 60 degrees
product = z * w
print("z =", complex(round(z.real, 6), round(z.imag, 6)), " w =", complex(round(w.real, 6), round(w.imag, 6)))
print("z * w =", complex(round(product.real, 6), round(product.imag, 6)))
print("moduli:", round(abs(z), 6), "*", round(abs(w), 6), "=", round(abs(z) * abs(w), 6), "; |z * w| =", round(abs(product), 6))
print("angles in degrees:", round(math.degrees(cmath.phase(z)), 6), "+", round(math.degrees(cmath.phase(w)), 6),
      "; angle of z * w =", round(math.degrees(cmath.phase(product)), 6))

# Multiplying by i is a quarter turn: compare with the rotation formula of lesson 017.
def rotate(x, y, alpha):
    return (x * math.cos(alpha) - y * math.sin(alpha), x * math.sin(alpha) + y * math.cos(alpha))

p = 3 + 4j
print("i * (3 + 4i)            =", 1j * p)
print("rotate(3, 4, pi/2)      =", tuple(round(v, 6) for v in rotate(3, 4, math.pi / 2)))
turned = cis(0.7) * p
print("cis(0.7) * (3 + 4i)     =", (round(turned.real, 6), round(turned.imag, 6)))
print("rotate(3, 4, 0.7)       =", tuple(round(v, 6) for v in rotate(3, 4, 0.7)))
print("2i * (3 + 4i)           =", 2j * p, " modulus", abs(2j * p))

# De Moivre: (cis theta)^n = cis(n * theta).
theta = 0.4
for n in [0, 1, 2, 5, -1, -3]:
    left = cis(theta) ** n
    right = cis(n * theta)
    print(f"n = {n:>2}: (cis 0.4)^n = ({left.real:.6f}, {left.imag:.6f})   cis(n * 0.4) = ({right.real:.6f}, {right.imag:.6f})")
print("(1 + i)^4 =", (1 + 1j) ** 4)
```
<!-- out:018-08 -->
```text
z = (1.732051+1j)  w = (1.5+2.598076j)
z * w = 6j
moduli: 2.0 * 3.0 = 6.0 ; |z * w| = 6.0
angles in degrees: 30.0 + 60.0 ; angle of z * w = 90.0
i * (3 + 4i)            = (-4+3j)
rotate(3, 4, pi/2)      = (-4.0, 3.0)
cis(0.7) * (3 + 4i)     = (-0.282344, 4.992022)
rotate(3, 4, 0.7)       = (-0.282344, 4.992022)
2i * (3 + 4i)           = (-8+6j)  modulus 10.0
n =  0: (cis 0.4)^n = (1.000000, 0.000000)   cis(n * 0.4) = (1.000000, 0.000000)
n =  1: (cis 0.4)^n = (0.921061, 0.389418)   cis(n * 0.4) = (0.921061, 0.389418)
n =  2: (cis 0.4)^n = (0.696707, 0.717356)   cis(n * 0.4) = (0.696707, 0.717356)
n =  5: (cis 0.4)^n = (-0.416147, 0.909297)   cis(n * 0.4) = (-0.416147, 0.909297)
n = -1: (cis 0.4)^n = (0.921061, -0.389418)   cis(n * 0.4) = (0.921061, -0.389418)
n = -3: (cis 0.4)^n = (0.362358, -0.932039)   cis(n * 0.4) = (0.362358, -0.932039)
(1 + i)^4 = (-4+0j)
```

- `cis(theta)` returns the complex number with real part cos θ and imaginary part sin θ. Say: "return complex of cosine theta and sine theta".
- `z = 2 * cis(math.pi / 6)` is the number of modulus 2 and angle 30 degrees. It prints as `(1.732051+1j)`: √3 + i, as in the hand work. `w` prints as `(1.5+2.598076j)`: 3/2 + (3√3/2)i.
- `product = z * w` uses Python's complex multiplication, which is the Cartesian rule. It prints `6j`.
- The next two prints confirm the polar rule: moduli 2.0 × 3.0 = 6.0, and angles 30.0 + 60.0 with the angle of the product 90.0.
- `1j * p` prints `(-4+3j)` and `rotate(3, 4, math.pi / 2)` prints `(-4.0, 3.0)`: multiplying by i and the quarter-turn rotation are the same operation.
- `cis(0.7) * p` and `rotate(3, 4, 0.7)` both give (−0.282344, 4.992022): one multiplication by cis α does what the two-line rotation formula does.
- `2j * p` is `(-8+6j)` with modulus 10.0.
- The loop tests De Moivre's formula for six exponents, including 0 and negative ones. `cis(theta) ** n` raises the complex number to the power n; `cis(n * theta)` is the formula. The two columns agree in every row. Six rows are evidence; the proof is the step-by-step argument above.
- `(1 + 1j) ** 4` prints `(-4+0j)`.

**Picture.**

![Three arrows from the origin in the complex plane: z with length 2 at 30 degrees, w with length 3 at 60 degrees, and their product 6i with length 6 at 90 degrees, each with an arc showing its angle.](../../figures/018_product_angles.png)

**Moving picture.** [Complex multiplication turns and scales](../../viz/pages/018_complex_multiplication.html) Multiply z = 2 cis(π/6) by w = 3 cis(π/3) to reach 6i, and compare the triangles 0, 1, w and 0, z, zw. Then watch repeated multiplication by i make quarter turns. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the length and angle of w, 2 questions to answer before you look, and a Python program that prints the same numbers. First work out 2 × 3 and π/6 + π/3 by hand, then check the product in Cartesian form.

Look first at the two shorter arrows: the solid one is z (length 2, angle 30 degrees) and the dashed one is w (length 3, angle 60 degrees). Each arc from the positive real axis shows an angle. The long dash-dot arrow straight up is the product, 6i. Its length is 2 × 3 = 6 and its arc is 30 + 60 = 90 degrees. Conclude: under multiplication the lengths multiply and the angles add.

**Common mistake.** Expecting `phase(z*w)` to equal `phase(z) + phase(w)` as numbers.

<!-- run:018-09 -->
```python
import cmath
import math

z = -1 + 1j
w = -1 + 1j
sum_of_angles = cmath.phase(z) + cmath.phase(w)
angle_of_product = cmath.phase(z * w)
print("phase(z) = phase(w) =", round(cmath.phase(z), 6), "=", round(cmath.phase(z) / math.pi, 4), "* pi")
print("sum of the two phases:", round(sum_of_angles, 6), "=", round(sum_of_angles / math.pi, 4), "* pi")
print("z * w =", z * w)
print("phase(z * w)         :", round(angle_of_product, 6), "=", round(angle_of_product / math.pi, 4), "* pi")
print("difference in full turns:", round((sum_of_angles - angle_of_product) / (2 * math.pi), 6))
print("equal with ==        :", sum_of_angles == angle_of_product)
same_direction = cmath.isclose(cmath.rect(1, sum_of_angles), cmath.rect(1, angle_of_product), rel_tol=0.0, abs_tol=1e-12)
print("same point of the unit circle:", same_direction)
```
<!-- out:018-09 -->
```text
phase(z) = phase(w) = 2.356194 = 0.75 * pi
sum of the two phases: 4.712389 = 1.5 * pi
z * w = -2j
phase(z * w)         : -1.570796 = -0.5 * pi
difference in full turns: 1.0
equal with ==        : False
same point of the unit circle: True
```

Each factor has principal argument 0.75π. Their sum is 1.5π. The product is −2i, whose principal argument is −0.5π. The two numbers differ by exactly one full turn. Both are arguments of the product; only the second is in `(−π, π]`. A test with `==` fails, and a program that compares angles would report a difference of 2π where none exists. The repair is in the last line: compare the points, not the angles. `cmath.rect(1, angle)` is the point of the unit circle at that angle, and the two points agree to within 10⁻¹². `cmath.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)` tests `|a − b| ≤ 10⁻¹²`; the `rel_tol=0.0` is needed because the default relative tolerance, 10⁻⁹ times the larger modulus, would otherwise decide the test for points of modulus 1.

**Why a researcher cares.** This section is the mathematics of rotary position embeddings (RoPE). Take one pair of numbers from a query vector and write it as the complex number q; take the matching pair from a key vector and write it as k. RoPE multiplies q by `cis(mθ)` when the query sits at position m, and k by `cis(nθ)` when the key sits at position n. The score that attention uses for this pair is the real part of "turned q times the conjugate of turned k" (the conjugation part showed that this real part is the sum of the two products of matching entries). By hand:

1. Turned q is `q cis(mθ)`. Turned k is `k cis(nθ)`.
2. `conj(k cis(nθ)) = conj(k) cis(−nθ)`. (The conjugate of a product is the product of the conjugates, and the conjugate reverses the angle: sixth calculation.)
3. `q cis(mθ) × conj(k) cis(−nθ) = q conj(k) × cis(mθ) cis(−nθ)`. (Reorder the factors.)
4. `= q conj(k) cis((m−n)θ)`. (Angles add: `mθ − nθ`.)

The positions m and n appear only as the difference m − n. Two tokens that keep their distance and move together along the sequence get the same score. This is equation 12 of the RoFormer paper, and it is what the tutorial states in [item 31](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#complex) and proves with matrices in [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works); [Chapter 12, section 12.6](../../../tutorial/12_after_the_paper.md#126-rope-rotary-position-embeddings) places it in current model designs. The code is [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), function `rope`: lines 68 and 69, `out[..., 0::2] = x1 * cos - x2 * sin` and `out[..., 1::2] = x1 * sin + x2 * cos`, are the real and imaginary part of `(x1 + i x2)(cos + i sin)`, the fourth calculation above. The property in step 2, "the conjugate of a product is the product of the conjugates", is used here without proof; Problem 6 of the practice section proves it.

![Three panels, each with a solid arrow q and a dashed arrow k from the origin. First: the pair as stored. Second: q turned by 1 times 0.3 radians and k by 3 times 0.3 radians. Third: q turned by 5 times 0.3 and k by 7 times 0.3 radians. In the second and third panels the angle from q to k is 76.1 degrees and the score is 0.4471.](../../figures/018_rope.png)

Each panel shows one pair of a query (solid arrow) and one pair of a key (dashed arrow); the axes are the two numbers of the pair. In the first panel nothing is turned: the angle from q to k is 41.7 degrees and the score is 1.3900. In the second panel the positions are m = 1 and n = 3; in the third they are m = 5 and n = 7. Both arrows have turned much further in the third panel, but the angle between them is 76.1 degrees in both, and the score is 0.4471 in both, because n − m = 2 in both. Conclude: the score depends on where the two tokens are relative to each other, not on where they are in the sequence.

The four numbers in the figure can be checked by hand. The figure uses `q = 1.4 + 0.5i`, `k = 0.6 + 1.1i` and the frequency θ = 0.3 radians per position.

1. Unturned score: `1.4 × 0.6 + 0.5 × 1.1 = 0.84 + 0.55 = 1.39`. (Sum of the products of matching entries.)
2. Unturned angle from q to k: the angle of k minus the angle of q, `atan2(1.1, 0.6) − atan2(0.5, 1.4) ≈ 61.3895° − 19.6538° = 41.7357°`, shown as 41.7 degrees. (Both points are in quadrant I; values rounded to 4 decimals.)
3. Turning q by mθ and k by nθ adds `(n − m)θ = 2 × 0.3 = 0.6` radians to the angle from q to k. In degrees, `0.6 × 180/π ≈ 34.3775°`, so the new angle is `41.7357° + 34.3775° = 76.1132°`, shown as 76.1 degrees.
4. Turned score: by the derivation above it is the real part of `q conj(k) cis((m − n)θ) = q conj(k) cis(−0.6)`. First `q conj(k) = (1.4 + 0.5i)(0.6 − 1.1i) = 0.84 − 1.54i + 0.30i + 0.55 = 1.39 − 1.24i`. The real part of `(1.39 − 1.24i)(cos 0.6 − i sin 0.6)` is `1.39 cos 0.6 − 1.24 sin 0.6`, the real-part rule `ac − bd` with b = −1.24 and d = −sin 0.6.
5. With `cos 0.6 ≈ 0.825336` and `sin 0.6 ≈ 0.564642` (6 decimals): `1.39 × 0.825336 ≈ 1.147217` and `1.24 × 0.564642 ≈ 0.700157`, so the score is `≈ 1.147217 − 0.700157 = 0.447060`, shown as 0.4471.

### Step by step: from cis(θ) to e^(iθ)

The previous part gives a rotation a name, `cis(θ)`. Papers usually write the same number as `e^(iθ)`. We will earn that notation in stages: prove the exponential multiplication law, inspect repeated small multiplications, define the notation, preview its later proof, and use it. All angles in this part are real numbers measured in radians.

#### 1. An exponential turns an input sum into an output product

**Say it aloud.** Read `f(a + b) = f(a) · f(b)` as “f of the quantity a plus b equals f of a times f of b.” By meaning: “adding inputs has the same effect as multiplying outputs.” Read `f(0) = 1` as “f of zero equals one”: no input change gives the multiplication identity. Do not say “f of a plus f of b.” That is a different rule.

**How to think about it.** An exponential is a function that turns addition in its input into multiplication in its output. These two equations express that central algebraic property. For example, the function `f(t) = 2^t` has it. Here the input of `cis` is an angle and its output is a complex number. The angle varies; the radius stays one. Ask whether the multiplication rule you already know has the required form before introducing a new symbol.

The property alone does **not** select the base e. The functions `2^t`, `3^t`, and the constant function `1` all satisfy it. So does `cis(2t)`, with a different angle per unit input. We first prove the law for `cis(t)`; we then examine which familiar exponential extension matches its scale. This is not a claim that these equations alone define one unique function on the real numbers.

**By hand, every step.** Start with a familiar exponential, then a quarter turn.

1. `2^(1+2) = 2^3`. (Add the inputs.)
2. `2^3 = 8`. (Multiply three factors of two.)
3. `2^1 · 2^2 = 2 · 4`. (Evaluate each power separately.)
4. `2 · 4 = 8`. (Multiply.) The two routes agree.
5. `cis(π/2) = 0 + i·1`. (Unit-circle coordinates.)
6. `cis(π/2) = i`. (Simplify.)
7. `cis(π/2) · cis(π/2) = i²`. (Substitute.)
8. `i² = −1`. (The defining rule for i.)
9. Check the angle route: `π/2 + π/2 = π`. (Add fractions.)
10. `cis(π) = −1 + i·0`. (Unit-circle coordinates.)
11. `cis(π) = −1`. (Simplify.) Again, the two routes agree.

Now prove the claim for **every real a and b**. We may use the angle-addition formulas of lesson 017 and `i² = −1`.

1. `cis(a)cis(b) = (cos a + i sin a)(cos b + i sin b)`. (Definition of cis.)
2. `= cos a(cos b + i sin b) + i sin a(cos b + i sin b)`. (Distribute the first bracket.)
3. `= cos a cos b + i cos a sin b + i sin a cos b + i² sin a sin b`. (Distribute the remaining brackets.)
4. `= cos a cos b + i cos a sin b + i sin a cos b − sin a sin b`. (Replace i² by −1.)
5. `= (cos a cos b − sin a sin b) + i(cos a sin b + sin a cos b)`. (Collect real and imaginary parts.)
6. `= cos(a+b) + i(cos a sin b + sin a cos b)`. (Cosine addition formula.)
7. `= cos(a+b) + i sin(a+b)`. (Sine addition formula.)
8. `= cis(a+b)`. (Definition of cis.)
9. `cis(0) = cos 0 + i sin 0`. (Definition.)
10. `= 1 + i·0`. (Unit-circle coordinates at zero.)
11. `= 1`. (Simplify.) Both required properties are proved.

Check the product by a different route with exact coordinates. Choose unit-circle points `z = 3/5 + (4/5)i` and `w = 5/13 + (12/13)i`. Their squared moduli are `(9+16)/25 = 1` and `(25+144)/169 = 1`. Thus each has the form cis of an angle.

1. Real product: `(3/5)(5/13) = 15/65`. (Multiply fractions.)
2. Imaginary-product contribution: `(4/5)(12/13) = 48/65`. (Multiply fractions.)
3. Product real part: `15/65 − 48/65 = −33/65`. (Pair multiplication rule.)
4. First cross product: `(3/5)(12/13) = 36/65`. (Multiply fractions.)
5. Second cross product: `(4/5)(5/13) = 20/65`. (Multiply fractions.)
6. Product imaginary part: `36/65 + 20/65 = 56/65`. (Pair multiplication rule.)
7. Check the squared modulus: `(−33/65)² + (56/65)² = (1089+3136)/4225`. (Square the fractions.)
8. `= 4225/4225`. (Add the numerators.)
9. `= 1`. (Divide.) This checks that this product stays on the unit circle; it does not replace the all-angle proof.

**In Python, line by line.** [run here] means that the snippet was run on the local CPU and its actual output is pasted below. You can run it on your laptop. The exact pair calculation checks the arithmetic. A separate floating-point example checks the addition formulas at two nonspecial angles.

<!-- run:018-17 -->
```python
import math
from fractions import Fraction as F

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

print("2^(1+2), 2^1 * 2^2:", 2 ** (1 + 2), 2 ** 1 * 2 ** 2)
print("two quarter turns:", mul((0, 1), (0, 1)))
z = (F(3, 5), F(4, 5))
w = (F(5, 13), F(12, 13))
product = mul(z, w)
print("rational unit-circle product:", product[0], product[1])
print("squared modulus:", product[0] ** 2 + product[1] ** 2)

def cis(angle):
    return complex(math.cos(angle), math.sin(angle))

a, b = 0.3, -0.8
print("cis sum/product difference < 1e-12:", abs(cis(a + b) - cis(a) * cis(b)) < 1e-12)
print("cis(0):", cis(0))
print("addition would give:", 1j + 1j, "but multiplication gives:", 1j * 1j)
```
<!-- out:018-17 -->
```text
2^(1+2), 2^1 * 2^2: 8 8
two quarter turns: (-1, 0)
rational unit-circle product: -33/65 56/65
squared modulus: 1
cis sum/product difference < 1e-12: True
cis(0): (1+0j)
addition would give: 2j but multiplication gives: (-1+0j)
```

- `import math` loads real trigonometry. `F` is a short name for `Fraction`, which stores exact ratios of integers.
- `mul` unpacks two pairs and returns the pair rule. Say its return line as “a c minus b d, a d plus b c.”
- The first two prints check the powers of two and the two quarter turns.
- `z` and `w` hold the rational pairs above. `product` holds their exact product. Index `0` selects the real part; index `1` selects the imaginary part.
- The squared-modulus print adds their squares. It gives exactly `1`, without converting to floats.
- `cis(angle)` builds a Python complex number from cosine and sine. Those two components are floats.
- `a, b` store the two test angles. The next print asks whether the distance between the two computed answers is less than `1e-12`, meaning one trillionth. This is a numerical check of one case.
- The last two lines show the value at zero and expose the incorrect addition rule.

**Picture.** Revisit the product-angle picture in the preceding part. Its two input arrows turn through angles that add, while their lengths multiply. For cis, set both input lengths to one. Then the product also ends on the unit circle. The picture interprets the algebra; the angle-addition calculation proves it.

**Common mistake.** Replacing the product law by `cis(a+b) = cis(a)+cis(b)`. At two quarter turns the snippet prints `2j` for the sum and `(-1+0j)` for the product. The sum lies above the circle; the product is the half-turn point. Repair the operation before changing the angles.

**Why a researcher cares.** The law lets you combine two successive rotations without expanding coordinates each time. Keep it available when reading the position formulas at the end of this part.

#### 2. Which exponential? Compare repeated small multiplications

**Say it aloud.** Read `(1 + iθ/n)^n` as “one plus the fraction i theta over n, all to the power n.” By meaning: “multiply n copies of one plus a small imaginary increment.” Only `iθ` is divided by n; then one is added; then the whole sum is raised to n. Do not read it as “the quantity one plus i theta, divided by n, all to the power n.” Read `(1 + x/n)^n` as “one plus the fraction x over n, all to the power n.”

**How to think about it.** The law makes cis behave like “some base to the power θ.” It does not tell us which base. Lesson 014 introduced e through repeated real growth: `(1+1/n)^n` approaches e as the positive integer n grows. For a fixed real x the corresponding expression `(1+x/n)^n` approaches `e^x`. Now keep the same construction and replace x by `iθ`.

Here “approaches” means that for every chosen positive tolerance, there is a cutoff N such that the distance from the target stays smaller than that tolerance for **every integer n ≥ N**. Merely returning near the target is not enough: `0, 1, 0, 1, …` reaches zero repeatedly but never stays within `1/2` of zero. The general limit for **fixed complex z**, `(1+z/n)^n → e^z`, is stated in [NIST DLMF 4.4.17](https://dlmf.nist.gov/4.4#E17). We do not prove that limit here. We check finite products against `cos θ + i sin θ` next to the real calculation. That is a **numerical check**, even when each finite product is computed exactly.

The real constant e remains the base of `e^(iθ)`; the input is `iθ`. If you instead regard θ alone as the input, one unit gives the complex multiplier `cis(1)`, which the new notation will call `e^i`. These are two ways of describing the same function, not a claim that `cis(1)` is the real number e. We will use `e^(iθ)` directly and will not introduce arbitrary fractional powers of complex bases.

**By hand, every step.** Set x = θ = 1 and n = 2. All the fractions in the products are exact.

1. Real step: `1 + 1/2 = 3/2`. (Add fractions.)
2. Two real steps: `(3/2)² = 9/4`. (Square numerator and denominator.)
3. Complex step: `1 + i/2`. (Substitute θ = 1 and n = 2.)
4. Two complex steps: `(1+i/2)² = 1 + i/2 + i/2 + i²/4`. (Distributive law.)
5. `= 1 + i/2 + i/2 − 1/4`. (Replace i² by −1.)
6. `= 3/4 + i/2 + i/2`. (Combine the real terms.)
7. `= 3/4 + i`. (Combine the imaginary terms.)
8. Check real part by the pair rule: `1·1 − (1/2)(1/2) = 3/4`.
9. Check imaginary part by the pair rule: `1·(1/2) + (1/2)·1 = 1`.

The finite result is not yet a pure rotation. Its squared modulus is `(3/4)²+1² = 25/16`, greater than one. A single factor `1+iθ/n` also has squared modulus `1+(θ/n)²`. For nonzero θ it both turns and stretches. The experiment asks what the complete product does when n grows while θ stays fixed.

**In Python, line by line.** [run here] Keep x and θ equal to one. Before running, predict which columns will approach a point on the unit circle. The pair loop computes `(1+iθ/n)^n` without built-in floating-point complex multiplication.

<!-- run:018-18 -->
```python
import math
from fractions import Fraction as F

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

theta, x = F(1), F(1)
target = complex(math.cos(float(theta)), math.sin(float(theta)))
print("n    real product   complex real   complex imag   error < 1/n")
for n in [1, 2, 4, 16, 64, 256, 1024]:
    step = (F(1), theta / n)
    value = (F(1), F(0))
    for _ in range(n):
        value = mul(value, step)
    real_value = (F(1) + x / n) ** n
    approx = complex(float(value[0]), float(value[1]))
    print(f"{n:4d} {float(real_value):14.6f} {approx.real:14.6f} {approx.imag:14.6f} {abs(approx - target) < 1/n}")
    if n == 2:
        print("exact n=2: real", real_value, "; complex parts", value[0], value[1])
print(f"targets: {math.exp(float(x)):.6f} {target.real:.6f} {target.imag:.6f}")
print("n=1024: real error < 0.002:", abs(float(real_value) - math.exp(float(x))) < 0.002)
print("n=1024: complex error < 0.001:", abs(approx - target) < 0.001)
print("n=2 squared modulus:", F(3, 4) ** 2 + F(1) ** 2)
```
<!-- out:018-18 -->
```text
n    real product   complex real   complex imag   error < 1/n
   1       2.000000       1.000000       1.000000 True
   2       2.250000       0.750000       1.000000 True
exact n=2: real 9/4 ; complex parts 3/4 1
   4       2.441406       0.628906       0.937500 True
  16       2.637928       0.558547       0.867404 True
  64       2.697345       0.544608       0.848026 True
 256       2.712992       0.541363       0.843113 True
1024       2.716956       0.540566       0.841882 True
targets: 2.718282 0.540302 0.841471
n=1024: real error < 0.002: True
n=1024: complex error < 0.001: True
n=2 squared modulus: 25/16
```

- `theta, x = F(1), F(1)` fixes both inputs as exact rational numbers. `target` is a floating-point trigonometric reference, not an exact representation of cis(1).
- `for n in [...]` changes the number of factors. It does not change the total input θ.
- `step = (F(1), theta / n)` stores `(1, 1/n)`. `value = (F(1), F(0))` starts the product at one.
- `for _ in range(n)` repeats the multiplication n times. The underscore names a loop counter we do not need. `value = mul(value, step)` keeps both components exact throughout.
- `real_value` computes the matching real product as an exact fraction.
- `approx` converts the final pair to floats for display and comparison. The fractions are exact; the printed decimals and library targets are approximate.
- The formatted print shows six decimal places. `abs(approx-target)` measures distance in the complex plane. The `1/n` test reports an observed bound for these rows at θ = 1; we have not proved that bound or asserted it for arbitrary θ.
- `if n == 2` displays the exact hand answers. `targets` displays `e^1`, cos(1), and sin(1).
- The last comparisons show that the n = 1024 real product is within 0.002 of e, and the complex product is within 0.001 of cis(1). The final fraction checks the finite product's squared modulus.

**Picture.**

![Left: endpoints of (1+i/n) to the n approach the point cos(1)+i sin(1) on the unit circle. Middle: the real repeated products approach e. Right: distances from the two targets fall as the number of factors increases.](../../figures/018_euler_bridge.png)

**Moving picture.** [Small complex factors approach a rotation](../../viz/pages/018_compound_rotation.html) Build (1 + iθ/n)ⁿ as a chain of similar triangles with θ = 1 and the table’s n = 1, 2, 4, 16, 64, 256, 1024. The endpoint approaches cos(1) + i sin(1), while its modulus approaches 1. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a factor-count slider and a selector for the table rows, 2 questions to answer before you look, and a Python program that prints the same numbers. First expand (1 + i/2)² by hand and find its modulus.

Start on the left. The horizontal and vertical axes are real and imaginary parts. Blue circles mark the finite complex products, labelled by n; the black star is cis(1). The grey dotted arc is the unit circle. The n = 2 point is outside it. In the middle, the horizontal axis is n on a **logarithmic scale**: equal horizontal steps multiply n by the same factor. Its ticks `10⁰, 10¹, 10², 10³` mean `1, 10, 100, 1000`. The vertical axis is linear: equal vertical steps add the same amount to the real product. Orange squares approach the horizontal target e.

The right panel plots distance from each target against n. Blue circles represent complex products; orange squares represent real products. Both axes are logarithmic here: equal horizontal steps multiply n by the same factor, and equal vertical steps multiply the distance by the same factor. On the vertical axis, `10⁰, 10⁻¹, 10⁻², 10⁻³` mean `1, 1/10, 1/100, 1/1000`. Each labelled step downward divides the distance by ten. The falling curves summarize the observed approach. They do not prove an infinite limit.

**Common mistake.** Calling `1+iθ/n` an exact rotation. At θ = 1 and n = 2 the full product's squared modulus prints `25/16`, not one. Check the modulus before assuming length is preserved. The exact rotation factor is `cis(θ/n)`; the factor in this experiment only approaches it as the step shrinks.

**Why a researcher cares.** An implementation may replace an exact operation by repeated small approximations. Testing its total error and its preservation of length are separate tasks. Here the exponential notation should describe the exact rotation, not the finite approximation.

#### 3. Give the rotation its exponential name

**Say it aloud.**

$$e^{i\theta}=\cos\theta+i\sin\theta.$$

Say “e to the power i times theta equals cosine theta plus i times sine theta.” By meaning: “the complex exponential at the imaginary input i theta is the unit-circle point at angle theta.” Do not say “e times i times theta” or “i times e to theta.” The entire product `iθ` is the exponent.

**How to think about it.** This equality is **Euler's formula**. In this lesson we use it as the **definition of exponential notation on imaginary inputs**, consistent with the product law proved above and the repeated-product evidence checked above. In a development that first defines the complex exponential by its power series, this equality is instead a theorem. [DLMF 4.2.24](https://dlmf.nist.gov/4.2#E24) states the more general real-and-imaginary-part formula; setting the real input part to zero gives this one.

Every symbol has a job. The constant e is the same positive real base as in lesson 014, approximately 2.718282. The number i satisfies `i² = −1`. Theta, written θ, is a real angle in radians. The functions cos and sin return real coordinates. The plus sign joins the real coordinate to i times the imaginary coordinate. The output is a complex number. The notation `exp(iθ)` means the same as `e^(iθ)`.

Nothing in this definition asks you to multiply e by itself an imaginary number of times. Integer powers began as repeated multiplication; this formula extends the notation to an input for which that instruction would have no literal meaning. At θ = 0 it agrees with `e^0 = 1`.

**By hand, every step.** Evaluate the special case `e^(iπ) = −1`.

1. `e^(iπ) = cos π + i sin π`. (The definition above, with θ = π.)
2. `= −1 + i sin π`. (Cosine of a half turn is −1.)
3. `= −1 + i·0`. (Sine of a half turn is zero.)
4. `= −1`. (Multiply by zero.)

Check by another route. A quarter turn has value `e^(iπ/2) = i`, from its unit-circle coordinates. Two quarter-turn multipliers give `i·i = −1`. Their angles add to π, so they give the same half-turn value. Say the result as “e to the i pi equals minus one”; by meaning, “a half turn from the point one lands at minus one.”

**In Python, line by line.** [run here] The official [Python 3.13 cmath documentation](https://docs.python.org/3.13/library/cmath.html#cmath.exp) defines `cmath.exp(z)` as e raised to z. Use `1j` for i. Test exact target values using distances, since the stored value of π is approximate.

<!-- run:018-19 -->
```python
import cmath
import math

print("e rounded to six decimals:", f"{math.e:.6f}")
for name, angle, exact in [("zero", 0.0, 1), ("quarter turn", math.pi / 2, 1j),
                           ("half turn", math.pi, -1)]:
    result = cmath.exp(1j * angle)
    print(name, "exp error < 1e-12:", abs(result - exact) < 1e-12)
print("two exact quarter turns:", 1j * 1j)
try:
    math.exp(1j)
except TypeError as error:
    print(type(error).__name__ + ":", error)
print("exp(i) versus i*exp(1) differ by more than 1:", abs(cmath.exp(1j) - 1j * math.exp(1)) > 1)
```
<!-- out:018-19 -->
```text
e rounded to six decimals: 2.718282
zero exp error < 1e-12: True
quarter turn exp error < 1e-12: True
half turn exp error < 1e-12: True
two exact quarter turns: (-1+0j)
TypeError: must be real number, not complex
exp(i) versus i*exp(1) differ by more than 1: True
```

- `math.e` supplies the real constant; `.6f` displays it to six decimals.
- Each tuple in the loop contains a name, an angle in radians, and its exact unit-circle target: one, i, or minus one.
- `result = cmath.exp(1j * angle)` keeps the angle inside the exponential. Say “complex exponential of one j times angle.”
- Each comparison checks distance below `1e-12`. It avoids printing a rounding-size imaginary remnant as if it were a mathematical coordinate.
- The exact quarter-turn product uses exactly representable components.
- The `try`/`except` block catches the error from passing a complex input to the real-only `math.exp` function and prints it.
- The final line compares `exp(i)` with the incorrect `i exp(1)`. Their distance is larger than one; this is not a rounding discrepancy.

**Picture.** In the left panel of the new figure, the point marked cis(1) now has a second name: `e^i`. It is one radian counterclockwise from one. For the hand example θ = π, place the target at `(−1,0)` instead. The exponent controls the angle; it does not set the arrow's length to e.

**Common mistake.** Calling `math.exp(1j)` produces the printed `TypeError: must be real number, not complex`. Use `cmath.exp(1j)` for a complex input. A different mistake, `1j * math.exp(theta)`, runs but describes a point on the imaginary axis with length `e^theta`. It does not rotate around the unit circle. Keep `1j * theta` inside the function call.

**Why a researcher cares.** You can now translate the expression in a paper directly into code without inventing a new operation: `e^(iθ)` becomes `cmath.exp(1j * theta)`, or the two real functions cos and sin when the implementation stores coordinates separately.

#### 4. Preview the proof that needs Taylor's theorem

**Say it aloud.** A **power series** is an infinite sum of constant multiples of successive powers of an input. A **partial sum** stops after finitely many terms. The factorial `k!`, read “k factorial,” means the product of the integers from one through k, for positive integer k; `0! = 1`. Thus `2! = 1×2 = 2`, `3! = 1×2×3 = 6`, and `4! = 1×2×3×4 = 24`. Lesson 019 will use factorials for counting. Here they are the denominators that define the series. Write the three series as follows:

$$e^z=1+z+\frac{z^2}{2!}+\frac{z^3}{3!}+\frac{z^4}{4!}+\cdots,$$
$$\cos\theta=1-\frac{\theta^2}{2!}+\frac{\theta^4}{4!}-\frac{\theta^6}{6!}+\cdots,$$
$$\sin\theta=\theta-\frac{\theta^3}{3!}+\frac{\theta^5}{5!}-\frac{\theta^7}{7!}+\cdots.$$

Read the first as “e to z equals one plus z plus z squared over two factorial plus z cubed over three factorial plus z to the fourth over four factorial, continuing in this pattern.” Read the second as “cosine theta equals one minus theta squared over two factorial plus theta to the fourth over four factorial minus theta to the sixth over six factorial, continuing with even powers and alternating signs.” Read the third as “sine theta equals theta minus theta cubed over three factorial plus theta to the fifth over five factorial minus theta to the seventh over seven factorial, continuing with odd powers and alternating signs.” By meaning, these expressions recover the functions by adding more polynomial terms. Do not read the dots as “stop here and the answer is exact.”

In the exponential series, z may be complex. In the two trigonometric series above, θ is real and measured in radians. Each stated series converges for every such fixed input: its partial sums approach the stated function. These are sourced statements, not proofs in this part. See [DLMF 4.2.19](https://dlmf.nist.gov/4.2#E19) and [DLMF 4.19.1–2](https://dlmf.nist.gov/4.19).

**How to think about it.** The proof needs [lesson 042, Mean value and Taylor theorems](../05_calculus/042_mean_value_and_taylor_theorems.md), especially its sections on a Taylor polynomial, the remainder, and why a smooth function need not equal its Taylor series. A **remainder** is the difference between the function and a finite polynomial approximation. To turn the displayed pattern into a proof, we need to justify that the remainders tend to zero and that separating the real and imaginary parts gives the indicated limits. Lesson 042 supplies the real-variable approximation tool; it is not itself a completed proof of the complex exponential identity. This is a forward pointer to the machinery needed, not a claim that we have already used it.

What we can establish now is a finite algebraic fact. Substitute `z = iθ` into any finite exponential sum. Powers of i alternate between real and imaginary values, so the even powers collect into a cosine partial sum and the odd powers into i times a sine partial sum. A finite sum may be regrouped by the ordinary addition laws. Passing to an infinite sum needs the later argument.

**By hand, every step.** Start with θ = 1 and stop at power three. Call the finite exponential sum `E₃`; the subscript records its highest power.

1. `E₃ = 1 + i + i²/2! + i³/3!`. (Substitute z = i into the finite sum.)
2. `= 1 + i + i²/2 + i³/3!`. (Evaluate 2!.)
3. `= 1 + i + i²/2 + i³/6`. (Evaluate 3!.)
4. `= 1 + i − 1/2 + i³/6`. (Use i² = −1.)
5. `= 1 + i − 1/2 − i/6`. (Use i³ = −i.)
6. `= (1 − 1/2) + i(1 − 1/6)`. (Collect parts.)
7. `= 1/2 + i(1 − 1/6)`. (Subtract the real fractions.)
8. `= 1/2 + (5/6)i`. (Subtract the imaginary coefficients.)
9. Check separately: the cosine partial sum is `1 − 1/2 = 1/2`.
10. The sine partial sum is `1 − 1/6 = 5/6`. Both parts agree exactly.

Now keep θ symbolic and stop at power four.

1. `E₄ = 1 + iθ + (iθ)²/2! + (iθ)³/3! + (iθ)⁴/4!`. (Substitution.)
2. `= 1 + iθ + i²θ²/2! + i³θ³/3! + i⁴θ⁴/4!`. (Power of a product.)
3. `= 1 + iθ − θ²/2! + i³θ³/3! + i⁴θ⁴/4!`. (Use i² = −1.)
4. `= 1 + iθ − θ²/2! − iθ³/3! + i⁴θ⁴/4!`. (Use i³ = −i.)
5. `= 1 + iθ − θ²/2! − iθ³/3! + θ⁴/4!`. (Use i⁴ = 1.)
6. `= (1 − θ²/2! + θ⁴/4!) + i(θ − θ³/3!)`. (Collect parts.)
7. Check by distributing the i in step 6 and interleaving the real and imaginary terms: this recovers step 5. No infinite operation was used.

**In Python, line by line.** [run here] Compute finite sums exactly at θ = 1. Compare each with the corresponding library function. A nonzero polynomial's **degree** is its highest power with a nonzero coefficient. The zero polynomial has no finite degree. Here `degree = 3` sets the exponential polynomial's highest power: it includes powers zero through three, or four terms. Its cosine part has degree two, and its sine part has degree three, before θ is replaced by the chosen number.

<!-- run:018-20 -->
```python
import cmath
import math
from fractions import Fraction as F

theta = F(1)
print("degree     cosine sum      sine sum     all three errors < bound")
for degree, bound in [(1, 1.0), (3, 0.05), (5, 0.002), (9, 1e-6), (13, 1e-9)]:
    cos_sum = F(0)
    sin_sum = F(0)
    exp_pair = (F(0), F(0))
    i_power = (1, 0)
    for k in range(degree + 1):
        coefficient = theta ** k / math.factorial(k)
        exp_pair = (exp_pair[0] + coefficient * i_power[0],
                    exp_pair[1] + coefficient * i_power[1])
        i_power = (-i_power[1], i_power[0])
        if k % 2 == 0:
            cos_sum += (-1) ** (k // 2) * coefficient
        else:
            sin_sum += (-1) ** ((k - 1) // 2) * coefficient
    assert exp_pair == (cos_sum, sin_sum)
    exp_sum = complex(float(exp_pair[0]), float(exp_pair[1]))
    errors = [abs(exp_sum - cmath.exp(1j * float(theta))),
              abs(float(cos_sum) - math.cos(float(theta))),
              abs(float(sin_sum) - math.sin(float(theta)))]
    print(f"{degree:6d} {float(cos_sum):14.6f} {float(sin_sum):13.6f} {max(errors) < bound} ({bound:g})")
    if degree == 3:
        print("exact degree=3 parts:", cos_sum, sin_sum)
print("all finite exponential sums split into the two exact trigonometric sums")
```
<!-- out:018-20 -->
```text
degree     cosine sum      sine sum     all three errors < bound
     1       1.000000      1.000000 True (1)
     3       0.500000      0.833333 True (0.05)
exact degree=3 parts: 1/2 5/6
     5       0.541667      0.841667 True (0.002)
     9       0.540303      0.841471 True (1e-06)
    13       0.540302      0.841471 True (1e-09)
all finite exponential sums split into the two exact trigonometric sums
```

- `degree` chooses where to stop. `bound` is a chosen comparison threshold for that row, not a remainder estimate derived here.
- `cos_sum` and `sin_sum` start at exact zero. `exp_pair` independently accumulates the two parts of the exponential sum. `i_power` starts at `(1,0)`, which represents i⁰.
- `range(degree + 1)` includes k = 0. `coefficient` holds the exact fraction `θ^k/k!`. Python's `math.factorial(k)` returns the integer factorial. At k = 0, `θ⁰/0! = 1/1 = 1`; this supplies the constant term. At k = 1, `θ¹/1! = θ/1 = θ`; multiplying it by i supplies `iθ`, the term z after substituting `z = iθ`.
- `theta` is a `Fraction`, so its nonnegative integer power is also a `Fraction`. Dividing it by the nonzero integer factorial uses rational arithmetic and returns a `Fraction`: for example, `F(2, 3) / 2` is exactly `F(1, 3)`. Division of two plain integers instead returns a float. The type of the operands matters; `/` does not always produce a float.
- The `exp_pair` assignment adds that coefficient times the current power of i, part by part.
- `i_power = (-i_power[1], i_power[0])` multiplies the old power by i: the quarter-turn pair rule. Python evaluates both right-hand entries before assigning the new pair.
- `k % 2` is the remainder after dividing k by two. Remainder zero selects even powers. For them, `k // 2` is the integer quotient and `(-1) ** (k // 2)` alternates plus and minus.
- The `else` branch selects odd powers and uses `(k-1)//2` for the alternating sign. Each branch adds the appropriate term to its trigonometric sum.
- `assert exp_pair == (cos_sum, sin_sum)` checks exact rational equality. It would raise an error if the finite regrouping failed.
- `exp_sum` converts to floats only for the library comparison. The three entries of `errors` compare the exponential, cosine, and sine partial sums with `cmath.exp`, `math.cos`, and `math.sin` respectively.
- `max(errors) < bound` asks whether all three errors are below the stated threshold. The degree-three line also prints the exact hand answer. The last message is reached only if all exact assertions passed.

Trace the first six passes at θ = 1. Each branch counts its own terms from zero. That count is the exponent on −1:

| k | Exact coefficient `θ^k/k!` | Branch | Exponent on −1 | Sign | Incorrect `(-1) ** k` |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | cosine | `0 // 2 = 0` | +1 | +1 |
| 1 | 1 | sine | `(1−1) // 2 = 0` | +1 | −1 |
| 2 | 1/2 | cosine | `2 // 2 = 1` | −1 | +1 |
| 3 | 1/6 | sine | `(3−1) // 2 = 1` | −1 | −1 |
| 4 | 1/24 | cosine | `4 // 2 = 2` | +1 | +1 |
| 5 | 1/120 | sine | `(5−1) // 2 = 2` | +1 | −1 |

Read only the cosine rows: their signs are `+1, −1, +1`. Read only the sine rows: the same pattern appears. Using `(-1) ** k` would give only plus signs in the cosine branch and only minus signs in the sine branch. It would not alternate within either series.

**Picture.** Think of each exponential term as an arrow. At θ = 1 the first four arrows point right, up, left, and down, with lengths `1`, `1`, `1/2`, and `1/6`. The hand sum ends at `(1/2,5/6)`. The target is the star in the new figure. Unlike the repeated products plotted there, this construction **adds** arrows. Two distinct finite approximations can approach the same target.

**Common mistake.** Saying that `1/2 + (5/6)i` is exactly `e^i` because four terms resemble the two trigonometric formulas. The snippet shows that higher partial sums change both coordinates. The finite regrouping is exact; equality with the function is only approached. A finite table of improving errors cannot establish a result for every number of terms and every angle.

**Why a researcher cares.** Keep “a finite identity,” “an observed approximation,” and “a theorem about an infinite limit” separate in a derivation. A library result matching several partial sums tests the calculation, not all the hypotheses of Taylor's theorem.

#### 5. Read and use the notation

**Say it aloud.** These identities hold for real angles θ and φ, both in radians. Phi, written φ, names the second angle.

| Formula | Read the symbols | Read the meaning |
| --- | --- | --- |
| `e^(iθ) · e^(iφ) = e^(i(θ+φ))` | “e to i theta times e to i phi equals e to i times the quantity theta plus phi” | Successive turns add their angles. |
| `\|e^(iθ)\| = 1` | “the modulus of e to i theta equals one” | This multiplier preserves length. |
| `conj(e^(iθ)) = e^(−iθ)` | “the conjugate of e to i theta is e to minus i theta” | Reflection reverses the turn. |
| `cos θ = (e^(iθ) + e^(−iθ))/2` | “cosine theta equals the quantity e to i theta plus e to minus i theta, divided by two” | Average a point and its reflection to keep the horizontal coordinate. |
| `sin θ = (e^(iθ) − e^(−iθ))/(2i)` | “sine theta equals the quantity e to i theta minus e to minus i theta, divided by two i” | Remove the horizontal coordinate, then remove the factor two i. |

Do not read `e^(−iθ)` as “minus e to i theta.” Conjugation reflects across the real axis; negating changes both coordinates. Do not omit i when saying the denominator of the sine formula.

**How to think about it.** No new exponential theorem is needed for these rules on imaginary inputs. Replace each exponential by cis and use the proven product rule, the unit-circle equation, and reflection. The restriction that θ is real matters: it makes `cos θ` and `sin θ` real coordinates. These modulus and conjugate rules are not claims for an arbitrary complex θ.

**By hand, every step.** First use the quarter-turn values `u = e^(iπ/2) = i` and `v = e^(−iπ/2) = −i`.

1. `u + v = i + (−i)`. (Substitute.)
2. `= 0`. (Additive inverses.)
3. `(u+v)/2 = 0`. (Divide by two.) This agrees with cos(π/2).
4. `u − v = i − (−i)`. (Substitute.)
5. `= 2i`. (Subtract a negative.)
6. `(u−v)/(2i) = 1`. (Divide a nonzero number by itself.) This agrees with sin(π/2).

Now derive the formulas for every real θ and φ.

1. `e^(iθ)e^(iφ) = cis(θ)cis(φ)`. (Definition of the notation.)
2. `= cis(θ+φ)`. (Proven multiplication law.)
3. `= e^(i(θ+φ))`. (Definition.) Check by expanding the coordinates: this is exactly the angle-addition calculation in item 1.
4. `|e^(iθ)|² = cos²θ + sin²θ`. (Squared-modulus formula.)
5. `= 1`. (Unit-circle equation.)
6. `|e^(iθ)| = 1`. (Take the nonnegative square root.) Check geometrically: cis(θ) was defined on a circle of radius one.
7. `conj(e^(iθ)) = cos θ − i sin θ`. (Negate the imaginary coefficient.)
8. `= cos(−θ) − i sin θ`. (Cosine is even.)
9. `= cos(−θ) + i sin(−θ)`. (Sine is odd.)
10. `= e^(−iθ)`. (Definition.) Check by multiplying: the exponents add to zero, so the product is one, as required for a unit number times its conjugate.
11. `e^(iθ) + e^(−iθ) = (cos θ + i sin θ) + (cos θ − i sin θ)`. (Substitute both forms.)
12. `= 2 cos θ`. (Cancel the opposite imaginary terms and collect the real terms.)
13. `(e^(iθ) + e^(−iθ))/2 = cos θ`. (Divide by the nonzero real number two.)
14. `e^(iθ) − e^(−iθ) = (cos θ + i sin θ) − (cos θ − i sin θ)`. (Substitute.)
15. `= cos θ + i sin θ − cos θ + i sin θ`. (Distribute the minus sign.)
16. `= 2i sin θ`. (Cancel the real terms and collect the imaginary terms.)
17. `(e^(iθ) − e^(−iθ))/(2i) = sin θ`. (Divide by nonzero 2i.) Check by multiplying back by 2i: it recovers step 16. The quarter-turn checks above independently test both recovery formulas.

**In Python, line by line.** [run here] Use `cmath.exp` for every exponential. Include zero, a quarter turn, a half turn, a negative angle, and an ordinary positive angle. These are finite checks of the algebraic identities proved above.

<!-- run:018-21 -->
```python
import cmath
import math

angles = [0.0, math.pi / 2, math.pi, -1.0, 0.7]
phi = -0.4
checks = {"product law": [], "unit modulus": [], "conjugate": [], "cosine": [], "sine": []}
for theta in angles:
    plus = cmath.exp(1j * theta)
    minus = cmath.exp(-1j * theta)
    checks["product law"].append(abs(plus * cmath.exp(1j * phi) - cmath.exp(1j * (theta + phi))) < 1e-12)
    checks["unit modulus"].append(abs(abs(plus) - 1) < 1e-12)
    checks["conjugate"].append(abs(plus.conjugate() - minus) < 1e-12)
    checks["cosine"].append(abs((plus + minus) / 2 - math.cos(theta)) < 1e-12)
    checks["sine"].append(abs((plus - minus) / (2j) - math.sin(theta)) < 1e-12)
for name, results in checks.items():
    print(name, "all five errors < 1e-12:", all(results))
print("quarter-turn sine with missing i:", (1j - (-1j)) / 2)
print("quarter-turn sine with 2i:", (1j - (-1j)) / (2j))
```
<!-- out:018-21 -->
```text
product law all five errors < 1e-12: True
unit modulus all five errors < 1e-12: True
conjugate all five errors < 1e-12: True
cosine all five errors < 1e-12: True
sine all five errors < 1e-12: True
quarter-turn sine with missing i: 1j
quarter-turn sine with 2i: (1+0j)
```

- `angles` is the list of real θ values; `phi` fixes the second angle for the product-law check.
- `checks` is a dictionary: each name labels a list of Boolean outcomes, initially empty.
- `plus` and `minus` are the two exponential values. The minus sign belongs inside the exponential input.
- Each `.append(...)` stores one comparison. The product line compares two rotations with a single rotation by the angle sum. The modulus line uses `abs(plus)` to obtain a real length, then `abs(... - 1)` to obtain its error.
- The conjugate line compares the reflected number with the negative-angle exponential.
- The cosine and sine lines implement the fractions in the table. `2j` is `2i`. Each computed complex fraction is compared with its real library target using `abs(computed - target)`, **before** discarding any imaginary part, so a misplaced i cannot hide.
- `checks.items()` supplies each name and its list. `all(results)` returns true only if every comparison for that identity passed.
- The final prints use exact quarter-turn coordinates to show the missing-i error and its repair without rounding remnants.

**Picture.** On the unit circle, `e^(−iθ)` sits directly below `e^(iθ)` when θ is positive and less than π. Their average lies on the horizontal axis at cos θ. Their difference is the purely imaginary number `2i sin θ`, with imaginary coefficient `2 sin θ`. Dividing that whole complex difference by `2i` gives the real number sin θ: `(2i sin θ)/(2i) = sin θ`. Dividing its coefficient instead would give `(2 sin θ)/(2i) = −i sin θ`, a different result. The earlier conjugate picture illustrates the same reflection for a point of radius five instead of one.

**Common mistake.** Dividing the difference by two instead of two i gives `1j` at a quarter turn. Sine of a real angle must be real. The snippet's repair returns `(1+0j)`: a complex representation of the real value one. Checking only `.real` too early would conceal the source of an incorrect result; compare the full complex answer first.

**Why a researcher cares.** Here is how to read the two positional methods without confusing their coordinate order or their operation.

#### 6. Translate the paper's notation into a rotation and a table

For **rotary position embeddings (RoPE)**, take two adjacent entries `(x₁,x₂)` of a query or key, the vectors used to compare tokens in attention. Treat the pair as `z = x₁ + i x₂`. Let m be the integer token position and θ the chosen number of radians per position for this pair. Then

$$z_{\mathrm{turned}}=z\,e^{im\theta}.$$

Say “z turned equals z times e to i m theta”; by meaning, “rotate the pair by m theta radians.” Do not read m as a number of e factors or confuse θ, a frequency here, with the full angle mθ. [RoFormer, equation 12](https://arxiv.org/html/2104.09864v5#S3.SS2.SSS1), uses this multiplier for its two-coordinate query and key. In [tutorial Chapter 12 §12.6](../../../tutorial/12_after_the_paper.md#126-rope-rotary-position-embeddings), the same operation rotates each pair. In [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), function `rope`, lines 63–69 form `position * theta` and store the two parts of the product as `x1*cos − x2*sin` and `x1*sin + x2*cos`. These files were opened for this addition. A missing i in the exponential would turn a length-preserving rotation into real scaling.

For the original Transformer's **sinusoidal positional encoding**, a table of sine and cosine values records token positions. Let D be the even number of columns, and p the pair index, starting at zero. Define the frequency `ωₚ = 10000^(−2p/D)` in radians per position; ω is “omega.” Then

$$u_{m,p}=e^{im\omega_p},\qquad
PE_{m,2p}=\operatorname{Im}(u_{m,p}),\qquad
PE_{m,2p+1}=\operatorname{Re}(u_{m,p}).$$

Say “u sub m p is e to i m omega sub p”; “P E at m, two p is the imaginary part of u sub m p”; and “P E at m, two p plus one is the real part of u sub m p.” By meaning: a pair of table entries stores the same circle point as sine first, cosine second. `Re` and `Im` mean real and imaginary part. Do not call the stored pair `(real, imaginary)` in its original order: it is `(imaginary, real)` under this identification. [Attention Is All You Need §3.5](https://arxiv.org/html/1706.03762v7#S3.SS5) gives that order. It is visible in [tutorial Chapter 7 §7.4](../../../tutorial/07_transformer_architecture.md#74-step-2-positional-encoding-35) and [`code/transformer.py`](../../../code/transformer.py), `PositionalEncoding`, lines 232–238, both opened here. The table is added to embeddings; RoPE rotates query and key pairs. Knowing the common exponential representation does not make those model operations identical.

As a small reading check, take D = 4 and p = 1.

1. `−2p/D = −2·1/4 = −2/4 = −1/2`. (Substitute, then reduce the fraction.)
2. `ω₁ = 10000^(−1/2)`. (Substitute into the frequency formula.)
3. `= 1/10000^(1/2)`. (A negative exponent takes the reciprocal.)
4. `= 1/√10000`. (An exponent of one half is the positive square root.)
5. `= 1/100`. (The positive number 100 squares to 10000.)
6. `= 0.01`. (Write the exact fraction as a decimal.)

At position m = 3 the angle is `3·0.01 = 0.03` radians. The pair occupies row 3, columns `2p = 2` and `2p+1 = 3`. Thus column 2 is sin(0.03), and column 3 is cos(0.03). Check that interpretation against the exponential's two parts:

<!-- run:018-22 -->
```python
import cmath
import math

q = 2 + 3j
m, theta = 3, 0.25
angle = m * theta
turned = q * cmath.exp(1j * angle)
by_coordinates = complex(q.real * math.cos(angle) - q.imag * math.sin(angle),
                         q.real * math.sin(angle) + q.imag * math.cos(angle))
print("RoPE pair formulas agree within 1e-12:", abs(turned - by_coordinates) < 1e-12)
print("squared length preserved within 1e-12:", abs(abs(turned) ** 2 - 13) < 1e-12)
print("turned coordinates:", f"{turned.real:.6f}", f"{turned.imag:.6f}")
D, p, position = 4, 1, 3
omega = 10000 ** (-2 * p / D)
unit_point = cmath.exp(1j * position * omega)
sine_column = math.sin(position * omega)
cosine_column = math.cos(position * omega)
print("PE even column equals imaginary part within 1e-12:", abs(sine_column - unit_point.imag) < 1e-12)
print("PE odd column equals real part within 1e-12:", abs(cosine_column - unit_point.real) < 1e-12)
print("PE stored pair (sin, cos):", f"{sine_column:.6f}", f"{cosine_column:.6f}")
```
<!-- out:018-22 -->
```text
RoPE pair formulas agree within 1e-12: True
squared length preserved within 1e-12: True
turned coordinates: -0.581539 3.558344
PE even column equals imaginary part within 1e-12: True
PE odd column equals real part within 1e-12: True
PE stored pair (sin, cos): 0.029996 0.999550
```

- `q` stores a pair as a complex number. `angle = m * theta` fixes the full rotation angle. `turned` multiplies by the exponential; `by_coordinates` implements the two lines from `rope` separately.
- The first comparisons check the two implementations and the original squared length `2²+3² = 13`. The next print displays the turned coordinates.
- `D, p, position` specify one pair of adjacent table entries: columns `2p` and `2p+1` in row `position`. `omega` evaluates the frequency formula. `unit_point` holds the complex number `u` at that position and pair index. It is a point, not the real angle returned by `cmath.phase` earlier in the lesson.
- `sine_column` and `cosine_column` compute the two real table entries. The comparisons match them to `.imag` and `.real`, in that order. The final print shows the actual stored pair.

What is established here: the addition-to-multiplication law and the five notation identities are proved from real trigonometry and the definition. The finite products and finite partial sums are calculated and checked numerically against library functions. Convergence of the infinite constructions is stated with sources and deferred; the power-series proof needs the tools of lesson 042. The positional examples verify the translation of formulas, not a claim about a trained model's quality.


## Equations may have several complex roots

The equation `z²=−9` has roots 3i and −3i; squaring either gives −9. Completing the square in `z²−2z+5=0` gives `(z−1)²=−4`, so `z=1±2i`. These two candidates satisfy the original equation. “No real roots” from a negative discriminant referred to the domain, not the absence of complex roots.

More generally, to solve `z^n=R cis φ` for R>0 and a positive integer n, magnitude must satisfy `r^n=R`. Angles must satisfy `nθ=φ+2kπ`. Therefore the roots are:

```text
R^(1/n) cis[(φ+2kπ)/n], for k=0,1,...,n−1.
```

They are distinct, equally spaced around a circle. Additional integer k values repeat those roots. For `z³=1`, angles are 0, 2π/3, 4π/3, giving `1`, `−1/2+i√3/2`, and `−1/2−i√3/2`. Zero is the single distinct root of `z^n=0`.

A **principal square root** function chooses one root consistently with a branch convention. It cannot return both roots in one complex number. Distinguish evaluating that function from solving a polynomial equation, which asks for the entire solution set.


### Step by step: finding all the roots, and what a square-root function returns

**A correction to the text above.** The text names a "branch convention" without specifying which root it selects. Use the principal argument `Arg(z)` in `(−π, π]`, as in the polar section. For nonzero z define `sqrt(z) = √|z| cis(Arg(z)/2)`, and define `sqrt(0) = 0`. Here `√|z|` is the nonnegative real square root of the modulus. Say: "take the square root of the length and halve the principal angle." The selected angle lies in `(−π/2, π/2]`. Squaring this value gives `|z| cis(Arg(z)) = z`, by De Moivre's formula. This specifies one root; it does not remove the other solution of the equation.

For −9, work the choice through:

1. `|−9| = 9` and `Arg(−9) = π`. (Modulus and the chosen argument interval.)
2. `√9 = 3`. (Nonnegative real square root.)
3. Halve the selected angle: `π/2`.
4. `sqrt(−9) = 3 cis(π/2) = 3i`. (Quarter-turn coordinates.)
5. The other argument `3π` would give `3 cis(3π/2) = −3i`. It squares to −9 too, but `3π` is outside the chosen argument interval.

Python distinguishes the two sides of the negative real axis with signed zero (source 3). Thus `cmath.sqrt(-9)` and `cmath.sqrt(complex(-9.0, 0.0))` give `3j`, while `cmath.sqrt(complex(-9.0, -0.0))` gives `-3j`. The latter is the lower-side boundary value. Keep this software distinction separate from the mathematical convention just defined; the common-mistake snippet below prints both cases.

**Say it aloud.** Read `z² = −9` as "z squared equals minus nine". Read `z = 1 ± 2i` as "z equals one plus or minus two i"; by meaning: "two solutions, one plus two i and one minus two i". Read `zⁿ = R cis φ` as "z to the n equals R cis phi" (φ is the Greek letter phi). Read `R^(1/n)` as "the n-th root of R": the positive real number whose n-th power is R. Say "the roots of the equation" for the whole solution set and "the principal square root" for the single value that a function returns. Do not say "the square root of minus nine is plus or minus three i" when you mean a function value: a function returns one value.

**How to think about it.**

1. *What kind of question is this?* An equation to solve: find the set of all complex z that make the statement true (lesson 007). The answer is a set.
2. *How many roots should I expect?* For `zⁿ = w` with w ≠ 0: exactly n different roots. The step-by-step below shows why.
3. *Which description fits the problem?* Powers are multiplication, so use polar form: the lengths multiply and the angles add.
4. *Where do the several roots come from?* From the fact that an angle is known only up to full turns. `nθ` must be an argument of the right side, and the right side has the arguments φ, φ + 2π, φ + 4π, … Dividing the first n of these, φ up to φ + 2(n−1)π, by n gives n angles that point in n different directions; from φ + 2nπ on, the directions repeat, because `(φ + 2nπ)/n = φ/n + 2π` is a full turn more than `φ/n`.
5. *What is fixed and what varies?* R, φ and n are given. The whole number k varies and labels the roots.
6. *What would break it?* R = 0: then the only root is 0. And for a quadratic with real coefficients, "no real roots" is a statement about the real numbers only.
7. *What is it not saying?* A principal square-root function is not a solver. `cmath.sqrt(-9)` returns `3j`; the equation `z² = −9` has the two roots 3i and −3i.

**By hand, every step.** First, `z² = −9`.

1. Try z = 3i: `(3i)² = 9i² = −9`. It is a root.
2. Try z = −3i: `(−3i)² = (−3)² i² = 9 × (−1) = −9`. It is a root.
3. There are no others: `z² + 9 = (z − 3i)(z + 3i)` (multiply out: `z² + 3iz − 3iz − 9i² = z² + 9`), and a product of two complex numbers is zero only when one factor is zero (if both factors were nonzero, the modulus of the product, which is the product of the moduli, would be nonzero).

Second, `z² − 2z + 5 = 0` by completing the square (lesson 013).

1. `z² − 2z = −5`. (Subtract 5 from both sides.)
2. Half of the coefficient −2 is −1, and `(−1)² = 1`. Add 1 to both sides: `z² − 2z + 1 = −4`.
3. `(z − 1)² = −4`. (The left side is a perfect square.)
4. The numbers with square −4 are 2i and −2i. (As in the first calculation: `(2i)² = 4i² = −4`.) So `z − 1 = 2i` or `z − 1 = −2i`.
5. `z = 1 + 2i` or `z = 1 − 2i`. (Add 1 to both sides.)
6. Check `z = 1 + 2i`: `z² = 1 + 4i + 4i² = −3 + 4i`. `−2z = −2 − 4i`. Sum with 5: `(−3 − 2 + 5) + (4 − 4)i = 0`. Correct.
7. Check `z = 1 − 2i`: `z² = 1 − 4i + 4i² = −3 − 4i`. `−2z = −2 + 4i`. Sum with 5: `0 + 0i`. Correct.
8. The discriminant of lesson 013 is `b² − 4ac = 4 − 20 = −16`, negative: no real root, and two complex roots that are conjugates of each other.

Third, `z³ = 1`. First, z = 0 is not a root, because `0³ = 0` and 0 is not 1. So every root is nonzero and has a polar form: write `z = r cis θ` with r > 0, and write the right side as `1 = 1 cis 0`.

1. `z³ = r³ cis(3θ)`. (De Moivre.)
2. Equality in polar form. Equality of complex numbers was defined part by part (real parts equal and imaginary parts equal). For two nonzero numbers `r cis α` and `s cis β` this becomes a statement about lengths and angles: (i) equal numbers have equal moduli, so r = s; (ii) dividing both sides by the positive number r leaves `cis α = cis β`, that is `cos α = cos β` and `sin α = sin β` (the two parts); (iii) two angles with the same cosine and the same sine give the same point of the unit circle, so they differ by an integer number of full turns (lesson 017). Applied here: `r³ = 1` and `3θ = 0 + 2kπ` for an integer k (positive, negative or zero).
3. `r = 1`. (r is a positive real number, and 1 is the only positive real number with cube 1.)
4. `θ = 2kπ/3`. (Divide by 3.)
5. k = 0: θ = 0. `z = cis 0 = 1`.
6. k = 1: θ = 2π/3. `z = cos(2π/3) + i sin(2π/3) = −1/2 + (√3/2)i`. (Quadrant II, related angle π/3.)
7. k = 2: θ = 4π/3. `z = −1/2 − (√3/2)i`. (Quadrant III, related angle π/3.)
8. k = 3: θ = 6π/3 = 2π, the same direction as θ = 0. The roots repeat from here. Negative k give the same three as well.
9. The three angles are 2π/3 apart (120 degrees): the roots are the corners of an equilateral triangle on the unit circle.

Check one root by direct multiplication, `w = −1/2 + (√3/2)i`:

1. `w² = (−1/2)² + 2(−1/2)(√3/2)i + (√3/2)² i² = 1/4 − (√3/2)i − 3/4 = −1/2 − (√3/2)i`.
2. `w³ = w² × w = (−1/2 − (√3/2)i)(−1/2 + (√3/2)i)`. This is a number times its conjugate: `(−1/2)² + (√3/2)² = 1/4 + 3/4 = 1`. Correct.

Fourth, a right side that is not 1: `z³ = 8i`.

1. `8i = 8 cis(π/2)`: R = 8, φ = π/2.
2. `r³ = 8`, so `r = 2`. (2 × 2 × 2 = 8.)
3. `3θ = π/2 + 2kπ`, so `θ = π/6 + 2kπ/3`.
4. k = 0: θ = π/6. `z = 2(√3/2 + i/2) = √3 + i`.
5. k = 1: θ = π/6 + 4π/6 = 5π/6. `z = 2(−√3/2 + i/2) = −√3 + i`.
6. k = 2: θ = π/6 + 8π/6 = 9π/6 = 3π/2. `z = 2(0 − i) = −2i`.
7. Check the third: `(−2i)³ = (−2)³ i³ = −8 × (−i) = 8i`. Correct.

**In Python, line by line.** Plain Python with `cmath`. The function `roots` is the formula of the original text, typed as it is written.

<!-- run:018-10 -->
```python
import cmath
import math

def roots(n, R, phi):
    """Approximate the n roots of z^n = R * cis(phi), for R > 0 and positive integer n."""
    radius = R ** (1 / n)
    return [cmath.rect(radius, (phi + 2 * k * math.pi) / n) for k in range(n)]

def show(z):
    return f"({z.real:+.6f}, {z.imag:+.6f})"

print("cube roots of 1:")
for k, z in enumerate(roots(3, 1.0, 0.0)):
    print(f"  k = {k}: {show(z)}   cubed: {show(z ** 3)}")
print("  -1/2 and sqrt(3)/2:", -0.5, round(math.sqrt(3) / 2, 6))
print("  sum of the three roots:", show(sum(roots(3, 1.0, 0.0))))

print("fourth roots of 1:", [show(z) for z in roots(4, 1.0, 0.0)])
print("k = 4 repeats k = 0:", show(cmath.rect(1.0, (0.0 + 2 * 4 * math.pi) / 4)))

print("square roots of -9 (R = 9, phi = pi):", [show(z) for z in roots(2, 9.0, math.pi)])
print("cmath.sqrt(-9):", cmath.sqrt(-9))

# z^2 - 2z + 5 = 0 by completing the square: (z - 1)^2 = -4, so z = 1 + 2i or z = 1 - 2i.
for z in [1 + 2j, 1 - 2j]:
    print(f"z = {z}: z^2 - 2z + 5 = {z ** 2 - 2 * z + 5}")
print("discriminant b^2 - 4ac:", (-2) ** 2 - 4 * 1 * 5)
```
<!-- out:018-10 -->
```text
cube roots of 1:
  k = 0: (+1.000000, +0.000000)   cubed: (+1.000000, +0.000000)
  k = 1: (-0.500000, +0.866025)   cubed: (+1.000000, -0.000000)
  k = 2: (-0.500000, -0.866025)   cubed: (+1.000000, -0.000000)
  -1/2 and sqrt(3)/2: -0.5 0.866025
  sum of the three roots: (-0.000000, +0.000000)
fourth roots of 1: ['(+1.000000, +0.000000)', '(+0.000000, +1.000000)', '(-1.000000, +0.000000)', '(-0.000000, -1.000000)']
k = 4 repeats k = 0: (+1.000000, -0.000000)
square roots of -9 (R = 9, phi = pi): ['(+0.000000, +3.000000)', '(-0.000000, -3.000000)']
cmath.sqrt(-9): 3j
z = (1+2j): z^2 - 2z + 5 = 0j
z = (1-2j): z^2 - 2z + 5 = 0j
discriminant b^2 - 4ac: -16
```

- `radius = R ** (1 / n)` computes a floating-point approximation to the positive n-th root of the positive real number R.
- The `return` line is a list comprehension over k = 0, 1, …, n − 1 (`range(n)` stops before n). For each k it builds the number with modulus `radius` and angle `(phi + 2kπ)/n`, using `cmath.rect`.
- `show(z)` formats a complex number as a pair with six decimals; the `+` in `{z.real:+.6f}` prints the sign always.
- `for k, z in enumerate(...)` gives each root together with its index k. The three cube roots print as (1, 0), (−0.5, 0.866025) and (−0.5, −0.866025), and each cubed is (1, 0). The `-0.000000` values are float leftovers, as in lesson 017.
- The sum of the three roots is (0, 0): arrows to the corners of an equilateral triangle centered at zero cancel.
- The fourth roots of one are 1, i, −1, −i, and the line for k = 4 shows the first root again.
- With R = 9 and φ = π the formula gives the two square roots of −9: 3i and −3i. `cmath.sqrt(-9)` prints `3j`: one of them, the principal one.
- The last loop substitutes both roots of the quadratic and prints `0j` twice; the discriminant prints −16.

**Picture.**

![Three panels in the complex plane. First: the three cube roots of one on the unit circle, 120 degrees apart. Second: the four fourth roots of one, 90 degrees apart. Third: the three cube roots of 8i on the circle of radius 2, 120 degrees apart, starting at 30 degrees.](../../figures/018_roots.png)

Each panel shows the roots of one equation as round markers on a dotted circle, with a line from the origin to each and a dashed polygon joining them; the labels give k and the value. First panel: `z³ = 1`, three roots on the unit circle, the first at angle 0. Second panel: `z⁴ = 1`, four roots, a square. Third panel: `z³ = 8i`, three roots on the circle of radius 2; the first is at 30 degrees, a third of the right side's angle of 90 degrees. Conclude: the n roots always lie on one circle, equally spaced by a turn of 2π/n; the right side sets the radius and the starting angle.

**Common mistake.** Treating a root function as if it returned all roots, or the root you had in mind.

<!-- run:018-11 -->
```python
import cmath
import math

try:
    math.sqrt(-9)
except ValueError as e:
    print("math.sqrt(-9):", type(e).__name__ + ":", e)
print("cmath.sqrt(-9):", cmath.sqrt(-9))
print("both square roots of -9:", cmath.sqrt(-9), -cmath.sqrt(-9))
print("sqrt with imaginary part +0.0:", cmath.sqrt(complex(-9.0, 0.0)))
print("sqrt with imaginary part -0.0:", cmath.sqrt(complex(-9.0, -0.0)))

value = (-8) ** (1 / 3)
print("(-8) ** (1/3) =", complex(round(value.real, 6), round(value.imag, 6)))
print("its cube      =", complex(round((value ** 3).real, 6), round((value ** 3).imag, 6)))
print("the real cube root, (-2) ** 3 =", (-2) ** 3)

root = cmath.sqrt(-4)
print("sqrt(-4) * sqrt(-4) =", root * root)
print("sqrt((-4) * (-4))   =", cmath.sqrt((-4) * (-4)))
```
<!-- out:018-11 -->
```text
math.sqrt(-9): ValueError: math domain error
cmath.sqrt(-9): 3j
both square roots of -9: 3j (-0-3j)
sqrt with imaginary part +0.0: 3j
sqrt with imaginary part -0.0: -3j
(-8) ** (1/3) = (1+1.732051j)
its cube      = (-8+0j)
the real cube root, (-2) ** 3 = -8
sqrt(-4) * sqrt(-4) = (-4+0j)
sqrt((-4) * (-4))   = (4+0j)
```

Three separate points. (1) `math.sqrt` works with real numbers only and raises `ValueError: math domain error` for −9; `cmath.sqrt(-9)` returns the principal root `3j`. To get the solution set of `z² = −9` you must add the other root yourself: `−cmath.sqrt(-9)`. (It prints as `(-0-3j)`: negative zero again.) The next two lines show Python's boundary convention: an imaginary part of `+0.0` selects `3j`, and `-0.0` selects `-3j`. (2) `(-8) ** (1/3)` does not give −2. Python returns an approximation to a complex root, displayed here as 1 + 1.732051i. Its exact target is `2 cis(π/3)`: the root with k = 0 in the formula for `z³ = −8 = 8 cis π`. The computed cube rounds to −8 in the printout; the exact target cubes to −8 by De Moivre's formula. It is not the real root −2, which is the one with k = 1. How to notice: the printed imaginary part is nonzero, not merely written with a `j`. (3) The real-number rule `√a × √b = √(ab)` fails for principal complex roots: `sqrt(-4) * sqrt(-4)` is −4, and `sqrt((-4) * (-4))` is `sqrt(16)` = 4. The repair in all three cases is the same: decide whether you need one function value or the whole solution set, and if you need the set, use the formula with k = 0, …, n − 1.

**Why a researcher cares.** The n-th roots of one are the building blocks of the discrete Fourier transform, the standard tool for finding the frequencies in a sampled signal. NumPy's documentation defines the transform of n numbers `a_0, …, a_(n−1)` as `A_k = Σ_{m=0}^{n−1} a_m exp(−2πi mk/n)`, for k = 0, 1, …, n − 1. Read it as "A sub k equals the sum, for m from 0 to n minus 1, of a sub m times e to the minus two pi i m k over n". The sign Σ (capital sigma) means "add up the terms for every value of m from the lower limit 0 to the upper limit n − 1" (lesson 015), and `exp(x)` is another way to write `e^x` (lesson 014; with an imaginary exponent, `e^(iθ)` is the notation for cis θ from the multiplication part). In the notation of this lesson, `exp(−2πi mk/n)` is `cis(−2πmk/n)`: a power of one n-th root of one. The NumPy snippet in the next part computes a transform by hand in that way and compares it with `np.fft.fft`. In this repository, [`code/17_efficient_attention.py`](../../../code/17_efficient_attention.py) uses the same transform on lines 442 to 444 to compute a convolution quickly. The fact that the roots are equally spaced on the circle, proved here, is what makes the frequencies of that transform equally spaced.

## Python calculation

Python writes the imaginary unit as `1j`, not i. A bare `j` would be an ordinary variable name. `4j` is an imaginary numeric literal equivalent to `4 * 1j`. The attributes `z.real` and `z.imag` provide its coefficients without a function call. `.conjugate()` calls a method associated with the value; parentheses perform the call. It returns a new conjugate value without changing z. `abs(z)` returns its magnitude. `cmath` provides complex mathematical functions, including a principal square root. Predict the outputs, then run and compare them with hand calculations.

```python
import cmath

z = 3 + 4j
print(z.real, z.imag)
print(abs(z))
print(z.conjugate())
print(z * z.conjugate())
print(1j * z)
print((3 + 2j) / (1 - 1j))
print(cmath.sqrt(-9))
print((1 + 2j)**2 - 2 * (1 + 2j) + 5)
```

Expect `3.0 4.0`, `5.0`, `(3-4j)`, `(25+0j)`, `(-4+3j)`, `(0.5+2.5j)`, `3j`, `0j`. These examples use exactly representable components; arbitrary complex floating-point calculations can round. `cmath.sqrt(-9)` returns one root, while both ±3j solve the equation. Consult [Python complex math](https://docs.python.org/3.14/library/cmath.html) for its principal-value and branch conventions. Replace z by a purely imaginary value and predict its conjugate and squared modulus.


### Step by step: the eight printed lines, predicted and then run

**Say it aloud.** Read `z = 3 + 4j` as "z is assigned three plus four j"; in Python the letter j plays the part of i. Read `z.real` as "z dot real": the attribute that holds the real part. Read `z.conjugate()` as "z dot conjugate, called": the parentheses perform the call. Read `abs(z)` as "the absolute value of z", which for a complex number is the modulus. Read `cmath.sqrt(-9)` as "c math dot square root of minus nine": the principal square root. Read `1j * z` as "one j times z": z turned by a quarter turn.

**How to think about it.**

1. *What kind of object is `3 + 4j`?* A value of Python's type `complex`. It stores two floats, the real part and the imaginary part.
2. *What is `4j`?* An imaginary literal: a number followed directly by `j`. It is a complex number with real part 0.0. A bare `j` is not a number; it is a name, and Python looks for a variable called `j`.
3. *What is an attribute, and what is a method?* `z.real` and `z.imag` are **attributes**: stored values, read without parentheses. `z.conjugate` is a **method**: a function attached to the value. It does its work only when called with parentheses, `z.conjugate()`.
4. *Does a method change z?* No. Complex numbers cannot be changed after they are made. `z.conjugate()` returns a new value.
5. *What do the functions return?* `abs(z)` returns a float. `cmath.sqrt` returns a complex number, the principal root.
6. *What is it not saying?* Exact-looking outputs such as `(25+0j)` occur here because 3 and 4 are whole numbers. In general the two parts are floats and carry rounding error.

**By hand, every step.** Predict the eight lines of the original block, with z = 3 + 4i.

1. `print(z.real, z.imag)`: the parts are 3 and 4, stored as floats. Prints `3.0 4.0`.
2. `print(abs(z))`: `√(9+16) = √25 = 5`. Prints `5.0`.
3. `print(z.conjugate())`: negate the imaginary part: 3 − 4i. Prints `(3-4j)`.
4. `print(z * z.conjugate())`: `9 + 16 = 25`, as a complex value. Prints `(25+0j)`.
5. `print(1j * z)`: `i(3+4i) = 3i + 4i² = −4 + 3i`. Prints `(-4+3j)`.
6. `print((3 + 2j) / (1 - 1j))`: the division done by hand in the conjugation part, 1/2 + (5/2)i. Prints `(0.5+2.5j)`.
7. `print(cmath.sqrt(-9))`: the principal root of −9 is 3i. Prints `3j`.
8. `print((1 + 2j)**2 - 2 * (1 + 2j) + 5)`: `(1+2i)² = −3 + 4i`; `−2(1+2i) = −2 − 4i`; adding 5 gives 0. Prints `0j`.

The suggested change, a purely imaginary value such as z = 5i: its conjugate is −5i, and its squared modulus is `0² + 5² = 25`.

**In Python, line by line.** The first snippet is plain Python and shows what the original block leaves implicit: the types, the error for a bare `j`, the fact that `z` is unchanged, and float rounding.

<!-- run:018-12 -->
```python
import cmath

z = 3 + 4j
print(type(z).__name__, type(z.real).__name__, type(4j).__name__)
print("4j == 4 * 1j:", 4j == 4 * 1j)

try:
    w = 3 + 4 * j
except NameError as e:
    print(type(e).__name__ + ":", e)

c = z.conjugate()
print("z after the call:", z, " the returned value:", c)
print("z * c:", z * c, " its real part:", (z * c).real, " abs(z) ** 2:", abs(z) ** 2)

print("the method without parentheses is a method object:", type(z.conjugate).__name__)

print("i * z:", 1j * z, " i * i * z:", 1j * 1j * z)
print("(3 + 2j) / (1 - 1j):", (3 + 2j) / (1 - 1j))
print("cmath.sqrt(-9):", cmath.sqrt(-9), " squared:", cmath.sqrt(-9) ** 2)
print("the other root squared:", (-3j) ** 2)
print("(1 + 2j) ** 2 - 2 * (1 + 2j) + 5 =", (1 + 2j) ** 2 - 2 * (1 + 2j) + 5)

# Purely imaginary input, as the lesson suggests.
p = 5j
print("5j: conjugate", p.conjugate(), " squared modulus", (p * p.conjugate()).real, " square", p ** 2)

# Floats round: components that are not exactly representable.
q = (0.1 + 0.2j) * (0.3 + 0.4j)
print("(0.1 + 0.2j) * (0.3 + 0.4j) =", q)
print("close to -0.05 + 0.1j:", cmath.isclose(q, -0.05 + 0.1j))
```
<!-- out:018-12 -->
```text
complex float complex
4j == 4 * 1j: True
NameError: name 'j' is not defined
z after the call: (3+4j)  the returned value: (3-4j)
z * c: (25+0j)  its real part: 25.0  abs(z) ** 2: 25.0
the method without parentheses is a method object: builtin_function_or_method
i * z: (-4+3j)  i * i * z: (-3-4j)
(3 + 2j) / (1 - 1j): (0.5+2.5j)
cmath.sqrt(-9): 3j  squared: (-9+0j)
the other root squared: (-9+0j)
(1 + 2j) ** 2 - 2 * (1 + 2j) + 5 = 0j
5j: conjugate -5j  squared modulus 25.0  square (-25+0j)
(0.1 + 0.2j) * (0.3 + 0.4j) = (-0.05000000000000002+0.1j)
close to -0.05 + 0.1j: True
```

- `type(z).__name__` is the name of the type of z. The line prints `complex float complex`: z is complex, its real part is a float, and the literal `4j` is complex.
- `4j == 4 * 1j` is `True`: the literal and the product are the same value.
- `w = 3 + 4 * j` raises `NameError: name 'j' is not defined`. Without a digit in front, `j` is a variable name. If your program did define a variable `j`, for example a loop counter, this line would run and silently use that number. Always write `1j`.
- `c = z.conjugate()` stores the returned conjugate. The next line prints z unchanged, `(3+4j)`, and c, `(3-4j)`.
- `z * c` is `(25+0j)`; `.real` takes its real part, the float 25.0; `abs(z) ** 2` is 25.0 as well.
- `type(z.conjugate).__name__` shows what you get if you forget the parentheses: not a number, but a `builtin_function_or_method` object. Printing or multiplying it leads to confusing output or an error.
- `1j * z` is a quarter turn, `(-4+3j)`. `1j * 1j * z` is two quarter turns, a half turn: `(-3-4j)`, which is −z.
- `cmath.sqrt(-9)` is `3j`, and its square is `(-9+0j)`. The other root, `-3j`, has the same square.
- The purely imaginary value `5j` has conjugate `-5j`, squared modulus 25.0 and square `(-25+0j)`. The squared modulus and the square differ in sign here.
- `(0.1 + 0.2j) * (0.3 + 0.4j)` prints `(-0.05000000000000002+0.1j)`. By hand the real part is `0.03 − 0.08 = −0.05` and the imaginary part is `0.04 + 0.06 = 0.1`. The extra digits are float rounding. `cmath.isclose` compares two complex numbers with a tolerance and prints `True`.

The second snippet does the same work on four numbers at once with NumPy, and then uses the roots of one.

**By hand, every step.** Before the Fourier-transform code, expand its four sums. The input list is `x = [1, 2, 0, −1]`, indexed from m = 0 to m = 3. Call its output `X_k`, read "X sub k". With n = 4 the multiplier is `w = cis(−2π/4) = cis(−π/2) = −i`. Its powers are `w⁰ = 1`, `w¹ = −i`, `w² = (−i)² = −1`, `w³ = (−1)(−i) = i`, and `w⁴ = i(−i) = 1`. From there they repeat every four powers. For each fixed k, multiply each input `x_m` by `w^(mk)` and add over m:

1. k = 0 gives exponents 0, 0, 0, 0, so every multiplier is 1. `X_0 = 1·1 + 2·1 + 0·1 + (−1)·1 = 1 + 2 + 0 − 1 = 2`.
2. k = 1 gives exponents 0, 1, 2, 3, so the multipliers are `1, −i, −1, i`. `X_1 = 1·1 + 2·(−i) + 0·(−1) + (−1)·i = 1 − 2i + 0 − i = 1 − 3i`.
3. k = 2 gives exponents 0, 2, 4, 6. Their remainders after division by four are 0, 2, 0, 2, so the multipliers are `1, −1, 1, −1`. `X_2 = 1·1 + 2·(−1) + 0·1 + (−1)·(−1) = 1 − 2 + 0 + 1 = 0`.
4. k = 3 gives exponents 0, 3, 6, 9. Their remainders are 0, 3, 2, 1, so the multipliers are `1, i, −1, −i`. `X_3 = 1·1 + 2·i + 0·(−1) + (−1)·(−i) = 1 + 2i + 0 + i = 1 + 3i`.

The output is `[2, 1−3i, 0, 1+3i]`. In the comprehension below, the inner `sum` performs one of these four sums for a fixed k; the outer loop collects them in order k = 0, 1, 2, 3. The call to `np.fft.fft(x)` checks the result by a separate implementation.

<!-- run:018-13 -->
```python
import numpy as np

z = np.array([3 + 4j, 1j, -2 + 0j, 1 + 1j])
print("dtype:", z.dtype)
print("real parts:", z.real)
print("imag parts:", z.imag)
print("moduli    :", np.abs(z))
print("arguments / pi:", np.round(np.angle(z) / np.pi, 4))
print("conjugates:", np.conj(z))
print("z * conj(z):", z * np.conj(z))
print("i * z     :", 1j * z)

theta = np.array([0.0, np.pi / 6, np.pi / 2, np.pi])
left = np.exp(1j * theta)
right = np.cos(theta) + 1j * np.sin(theta)
print("exp(i theta)           :", np.round(left, 6))
print("cos theta + i sin theta:", np.round(right, 6))
print("largest difference below 1e-15:", bool(np.abs(left - right).max() < 1e-15))

# The four fourth roots of one, and the discrete Fourier transform written with them.
n = 4
root = np.cos(2 * np.pi / n) - 1j * np.sin(2 * np.pi / n)      # cis(-2*pi/n), here -i
x = np.array([1.0, 2.0, 0.0, -1.0])
by_hand = np.array([sum(x[m] * root ** (m * k) for m in range(n)) for k in range(n)])
print("by hand with powers of a root of one:", np.round(by_hand, 6) + 0.0)
print("np.fft.fft                          :", np.round(np.fft.fft(x), 6) + 0.0)
```
<!-- out:018-13 -->
```text
dtype: complex128
real parts: [ 3.  0. -2.  1.]
imag parts: [4. 1. 0. 1.]
moduli    : [5.         1.         2.         1.41421356]
arguments / pi: [0.2952 0.5    1.     0.25  ]
conjugates: [ 3.-4.j  0.-1.j -2.-0.j  1.-1.j]
z * conj(z): [25.+0.j  1.+0.j  4.+0.j  2.+0.j]
i * z     : [-4.+3.j -1.+0.j -0.-2.j -1.+1.j]
exp(i theta)           : [ 1.      +0.j   0.866025+0.5j  0.      +1.j  -1.      +0.j ]
cos theta + i sin theta: [ 1.      +0.j   0.866025+0.5j  0.      +1.j  -1.      +0.j ]
largest difference below 1e-15: True
by hand with powers of a root of one: [2.+0.j 1.-3.j 0.+0.j 1.+3.j]
np.fft.fft                          : [2.+0.j 1.-3.j 0.+0.j 1.+3.j]
```

- `z = np.array([...])` makes an array of four complex numbers. Its `dtype` (the type of its entries) is `complex128`: two 64-bit floats per entry.
- `z.real` and `z.imag` are arrays of the real parts and of the imaginary parts.
- `np.abs(z)` is the array of moduli: 5, 1, 2 and 1.41421356. `np.angle(z)` is the array of principal arguments, in `(−π, π]` (except that an entry on the negative real axis with imaginary part `-0.0` gets −π, as with `cmath.phase` in the polar part); divided by π they are 0.2952, 0.5, 1 and 0.25.
- `np.conj(z)` conjugates every entry. NumPy prints complex numbers with a `.` after whole parts and `j` at the end: `3.-4.j` is 3 − 4i.
- `z * np.conj(z)` multiplies entry by entry and gives the squared moduli 25, 1, 4, 2 as complex numbers with zero imaginary part. `1j * z` turns every entry by a quarter turn.
- `np.exp(1j * theta)` evaluates the complex exponential at four angles, and the next line evaluates `cos θ + i sin θ`. The printed rows are equal, and the largest difference is below 10⁻¹⁵. This checks Euler's formula at four angles. The bridge above proves the exponential multiplication law for cis, explains the definition on imaginary inputs, and checks finite products and partial sums. Its power-series justification needs lesson 042; it is not claimed as proved here.
- `root` approximates `cis(−2π/4) = −i`, one of the fourth roots of one. The trigonometric calls can leave a small real part. `root ** (m * k)` raises that approximation to the indicated power.
- `by_hand` computes the four sums expanded above: NumPy's definition of the discrete Fourier transform, written out. `sum(... for m in range(n))` adds the four terms for one k. The computed result and `np.fft.fft(x)` agree at the six decimal places printed. The `+ 0.0` after rounding turns a negative zero into an ordinary zero, so that the printout does not depend on the sign of a rounding leftover.

**Common mistake.** Three slips shown in the first snippet of this part: writing `j` where `1j` is meant (a `NameError`, or worse, a silent use of some variable `j`); writing `z.conjugate` without parentheses (a method object, not a number); and comparing complex floats with `==` after arithmetic (`(0.1 + 0.2j) * (0.3 + 0.4j)` is not exactly `-0.05 + 0.1j`; use `cmath.isclose`). How to notice each: read the error message and the printed type; if an output shows `builtin_function_or_method` (the type name, as in the snippet) or `<built-in method conjugate of complex object at ...>` (what `print(z.conjugate)` shows), parentheses are missing; if an equality test of computed floats fails, switch to a tolerance.

## Mental model

A complex number can be viewed as a coordinate pair for addition and as a scale-plus-rotation for multiplication. These are two representations of one arithmetic object. “Imaginary” is the historical name of a component, not a statement that it cannot represent measurable quantities. The rotation picture requires a nonzero value for a meaningful direction and supplies no ordinary greater-than ordering.

## Speaking the language

Say “three plus four i,” “real part three,” “imaginary part four,” “conjugate,” “modulus,” “argument,” and “polar form.” Read `|z|²=z conj(z)` as “the squared modulus of z equals z times its conjugate.” Explain why the result is real even though its factors need not be real.

## Translation practice

“Rotate the displacement a+bi counterclockwise by a quarter-turn” becomes `i(a+bi)=−b+ai`, or Python `1j * z`. Repair “the imaginary part is four i”: the imaginary part of 3+4i is four. Repair “square root returns every solution”: a principal-root function selects one, while an equation may have several.

## Exercises

1. Add and multiply `1+2i` and `3−i`.
2. Find the conjugate, modulus, squared modulus, and square of `−3+4i`.
3. Compute `(2+i)/(1−2i)` and verify by multiplication.
4. Find all roots of `z²+4=0` and of `z²+2z+2=0`.
5. Give magnitude and one argument of `−1−i`.
6. Use geometry to evaluate `(1+i)^4`.
7. List all fourth roots of one and explain why they are equally spaced.
8. Translate “squared magnitude of z−w” into complex notation and Python. Explain why `(z-w)**2` expresses a different operation.

## Worked solutions

1. Sum `4+i`; product `3−i+6i−2i²=5+5i`.
2. Conjugate `−3−4i`; modulus five; squared modulus 25; square `9−24i−16=−7−24i`.
3. Multiply by 1+2i: numerator `2+4i+i+2i²=5i`, denominator five, giving i. Check `i(1−2i)=2+i`.
4. First ±2i. Second `(z+1)²=−1`, giving `−1±i`.
5. Magnitude √2; argument −3π/4, or equivalently 5π/4. Adding full turns gives other arguments.
6. Magnitude of 1+i is √2 and its argument π/4. The fourth power has magnitude four and angle π, hence −4. Directly, `(1+i)²=2i` and `(2i)²=−4`.
7. `1, i, −1, −i`. Dividing all full-turn angles `2kπ` by four gives steps π/2; adding another four repeats the first root.
8. `|z−w|²=(z−w)conj(z−w)`; Python `abs(z - w)**2`. Ordinary squaring can remain nonreal or be negative, whereas squared magnitude is nonnegative real.

## Checkpoint

Starting from the pair multiplication rule, prove `|zw|²=(a²+b²)(c²+d²)` for z=a+bi and w=c+di by expanding `(ac−bd)²+(ad+bc)²`. The mixed terms cancel. Taking nonnegative square roots proves `|zw|=|z||w|`. Explain which part is an algebraic identity and which part interprets a size.

[Previous lesson](017_trigonometry_and_radians.md) · [Next lesson](019_counting_and_combinatorics.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these, in this order, whenever a complex number appears in a formula, a paper or a line of code.

1. **Object.** Is this symbol a complex number, a real part, an imaginary part (a real number), a modulus (a nonnegative real number) or an angle?
2. **Description.** Which description suits the operation? Cartesian (a + bi) for addition and subtraction; polar (r and θ) for multiplication, division, powers and roots.
3. **Zero.** Could this number be zero? Then it has no inverse and no direction; division and "the argument" are not available.
4. **Angle convention.** Is this angle a principal argument in `(−π, π]`, or any argument? Could a jump at the negative real axis affect a comparison, a difference or a plot?
5. **One value or all solutions.** Am I evaluating a function such as a principal square root (one value), or solving an equation (a set: n roots for `zⁿ = w` with n a positive integer and w nonzero; the single root 0 when w = 0)?
6. **Which square.** Is `z²` meant, or the squared modulus `|z|² = z conj(z)`? A size, an energy and a loss need the second.
7. **Order.** Is anything being compared with `<`? Only real numbers can be compared: moduli, real parts, angles.
8. **Conjugate.** Where a product of two complex numbers measures agreement, is one factor conjugated? The conjugate turns "sum of angles" into "difference of angles".
9. **Floats.** Where the exact answer has a zero part, what leftover will the float show, and am I comparing with a tolerance?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), function `rope`, lines 60 to 70. Line 63 computes one angular frequency per pair of entries, `theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)`. Line 64 forms the angles `position × theta`. Line 66 splits the vector into pairs (x1, x2). Lines 68 and 69 compute `x1 * cos - x2 * sin` and `x1 * sin + x2 * cos`: the real and imaginary part of `(x1 + i x2) × cis(angle)`. The function contains no complex type; it carries out complex multiplication on pairs of real numbers, as the first part of this lesson does.
- The tutorial's [item 31, Complex numbers, Euler's formula and RoPE](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#complex) states the pair rule, the quarter turn by i, the division of this lesson's example, and the formula "Re(q k̄ e^{i(m−n)θ})" for the rotated score. [Chapter 12, section 12.6](../../../tutorial/12_after_the_paper.md#126-rope-rotary-position-embeddings) describes RoPE in words and reports a measured score that is equal for positions (3, 7) and (10, 14). [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works) proves the same property with rotation matrices. The paper is explained in [the RoFormer explainer](../../../paper/explainers/su_roformer_rope_2104.09864.md).
- [`code/transformer.py`](../../../code/transformer.py), lines 237 and 238, store `sin(pos × div)` and `cos(pos × div)` in neighbouring columns. Read as a complex number with the cosine as real part and the sine as imaginary part, each pair is `cis(pos × div)`, a point of the unit circle, and moving k positions multiplies it by `cis(k × div)`. This is the tutorial's [PE(pos + k) is a linear function of PE(pos)](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#pepos--k-is-a-linear-function-of-pepos) in one multiplication; Problem 7 below runs it.
- [`code/17_efficient_attention.py`](../../../code/17_efficient_attention.py), lines 442 to 444: `torch.fft.rfft` returns complex arrays, line 444 multiplies two of them entry by entry and `torch.fft.irfft` returns real numbers.

### A small investigation

**Question.** Rotary position embedding turns each pair of a query by `position × θ` and each pair of a key in the same way. Does the score between a query at position m and a key at position n depend only on n − m, for the numbers that the two lines 68 and 69 of `code/07_modern_blocks.py` produce? And is the rotation essential: does adding a sinusoidal position vector to q and to k give the same property?

**Prediction, written before running.** From the hand derivation in the multiplication part, the score of one pair is the real part of `q conj(k) cis((m−n)θ)`. It contains m and n only through m − n. So for a fixed offset the score should be the same at every start position, up to float rounding, and it should equal the value of that formula. Adding position vectors should not have this property. Write p_m for the position vector of position m. The score is then the sum of products of matching entries of the two vectors `q + p_m` and `k + p_n` (not a complex product). Multiplying out entry by entry, it splits into four sums: q with k, q with p_n, p_m with k, and p_m with p_n. The two cross sums, "q with p_n" and "p_m with k", depend on one position each, not on n − m.

**Method.** Draw one query vector q and one key vector k of four numbers each from a seeded random generator. Implement the two code lines with NumPy (`rope_real`), and separately implement the same operation as a complex multiplication (`rope_complex`), and check that the two agree. Compute the score, the sum of products of matching entries, for several pairs of positions with offset 4 and one with offset 5. Then scan 200 start positions with offset 4 and record the largest score minus the smallest. Control: the same scan with sinusoidal position vectors added to q and k and no rotation.

**Criterion, decided before running.** The claim passes if the spread over the 200 start positions is below 10⁻¹². The control "does not have the property" if its spread is above 0.1.

<!-- run:018-14 -->
```python
import numpy as np

rng = np.random.default_rng(0)
d = 4                                              # two pairs of numbers per vector
theta = 10000.0 ** (-np.arange(0, d, 2) / d)       # one angular frequency per pair: [1.0, 0.01]
q = rng.normal(size=d)                             # a "query" vector
k = rng.normal(size=d)                             # a "key" vector
print("theta:", theta)
print("q:", np.round(q, 4))
print("k:", np.round(k, 4))

def rope_real(x, position):
    """The two lines 68 and 69 of code/07_modern_blocks.py, for one vector at one position."""
    ang = position * theta
    x1, x2 = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2] = x1 * np.cos(ang) - x2 * np.sin(ang)
    out[1::2] = x1 * np.sin(ang) + x2 * np.cos(ang)
    return out

def rope_complex(x, position):
    """The same thing with complex numbers: each pair (x1, x2) is x1 + i*x2, multiplied by cis(position * theta)."""
    z = x[0::2] + 1j * x[1::2]
    turned = z * (np.cos(position * theta) + 1j * np.sin(position * theta))
    out = np.empty_like(x)
    out[0::2], out[1::2] = turned.real, turned.imag
    return out

print("real and complex forms agree:", bool(np.allclose(rope_real(q, 5), rope_complex(q, 5), rtol=0, atol=1e-12)))

def score(m, n):
    """Sum of products of matching entries of the rotated query (position m) and rotated key (position n)."""
    return float((rope_real(q, m) * rope_real(k, n)).sum())

print("score without any rotation:", round(float((q * k).sum()), 6))
for m, n in [(0, 4), (3, 7), (10, 14), (100, 104), (3, 8)]:
    print(f"m = {m:>3}, n = {n:>3}, offset {n - m}: score {score(m, n):.6f}")

same_offset = [score(m, m + 4) for m in range(0, 200)]
spread = max(same_offset) - min(same_offset)
print("offset 4 at 200 start positions: spread of the score below 1e-12:", spread < 1e-12)

# The formula from the complex view: Re( q * conj(k) * cis((m - n) * theta) ), summed over the pairs.
zq, zk = q[0::2] + 1j * q[1::2], k[0::2] + 1j * k[1::2]
m, n = 3, 7
formula = float((zq * np.conj(zk) * (np.cos((m - n) * theta) + 1j * np.sin((m - n) * theta))).real.sum())
print("formula for offset 4:", round(formula, 6))

# Control: add a sinusoidal position vector instead of rotating.
def pe(position):
    out = np.empty(d)
    out[0::2], out[1::2] = np.sin(position * theta), np.cos(position * theta)
    return out

added = [float(((q + pe(m)) * (k + pe(m + 4))).sum()) for m in range(0, 200)]
print("control, positions added: largest minus smallest score:", round(max(added) - min(added), 6))
```
<!-- out:018-14 -->
```text
theta: [1.   0.01]
q: [ 0.1257 -0.1321  0.6404  0.1049]
k: [-0.5357  0.3616  1.304   0.9471]
real and complex forms agree: True
score without any rotation: 0.819342
m =   0, n =   4, offset 4: score 0.971026
m =   3, n =   7, offset 4: score 0.971026
m =  10, n =  14, offset 4: score 0.971026
m = 100, n = 104, offset 4: score 0.971026
m =   3, n =   8, offset 5: score 0.852898
offset 4 at 200 start positions: spread of the score below 1e-12: True
formula for offset 4: 0.971026
control, positions added: largest minus smallest score: 2.698567
```

How to read the new lines. `np.random.default_rng(0)` makes a random number generator with the fixed seed 0, so every run draws the same numbers. `rng.normal(size=d)` draws d numbers from the standard normal distribution; here they only serve as "some vector". `10000.0 ** (-np.arange(0, d, 2) / d)` is the array of angular frequencies, `[1.0, 0.01]` for d = 4: the same values as `div` in the positional table. `x[0::2]` and `x[1::2]` are the even-numbered and odd-numbered entries, the first and second number of each pair. `np.empty_like(x)` makes an array of the same shape as x to be filled. In `rope_complex`, `x[0::2] + 1j * x[1::2]` builds one complex number per pair, the multiplication turns it, and `.real` and `.imag` take the result apart again. `np.allclose(u, v, rtol=0, atol=1e-12)` is `True` when every entry of u is within 10⁻¹² of the matching entry of v. The `rtol=0` matters: NumPy's test is `|u − v| ≤ atol + rtol × |v|` entry by entry, with a default relative tolerance `rtol = 10⁻⁵`, so without `rtol=0` entries of size about 1 would pass with differences up to about 10⁻⁵, and the `atol=1e-12` would have no effect. `(u * v).sum()` multiplies matching entries and adds the products.

**Result.** The real form and the complex form agree. The score without rotation is 0.819342. With rotation, the four pairs of positions with offset 4, (0, 4), (3, 7), (10, 14) and (100, 104), all give 0.971026, and the pair with offset 5 gives 0.852898, a different value. Over 200 start positions the spread of the offset-4 score is below 10⁻¹²: the criterion is met. The complex formula gives 0.971026 as well. The control has a spread of 2.698567, far above 0.1: adding position vectors does not make the score depend on the offset alone. As a separate check, not part of the snippet, the repository's own `rope()` function was run on the same q and k (in 32-bit floats): it returned 0.9710263 for (3, 7) and for (10, 14).

**What would have changed my mind.** A spread near 10⁻³ or larger would have meant that the two code lines are not a rotation of each pair (for example a sign error in one of them: then each pair is no longer turned and its length changes; in a separate run, not part of the snippet, changing the minus sign of line 68 to plus gave a spread of about 1.52), or that the two vectors were turned with different frequencies. The test has a blind spot: a reflection of each pair across a turning line (two signs changed, `x1 * cos + x2 * sin` and `x1 * sin - x2 * cos`) also gives a score that depends only on n − m, and in the same separate run its spread was below 10⁻¹⁵. So a small spread alone cannot tell a rotation from that reflection; the agreement of `rope_real` with `rope_complex` is what rules it out. A disagreement between `rope_real` and `rope_complex` would have meant that the pairing of entries or the order "real part first" was read wrongly. **What this does not show:** it shows a property of the score formula for fixed q and k. In a real model q and k are computed from the tokens by trained layers; whether a trained model then behaves the same at position 5,000 as at position 5 is an empirical question that this experiment does not touch.

### Say it in one minute

"A complex number is a pair of real numbers, a real part and an imaginary part, written a plus b i, with one new rule: i squared is minus one. Adding works part by part. Multiplying follows the distributive law with i squared replaced by minus one. The conjugate flips the sign of the imaginary part; a number times its conjugate is the real number a squared plus b squared, the squared distance from zero, and that is how division works: multiply top and bottom by the conjugate of the bottom. Every nonzero complex number also has a polar form: a length r and an angle theta. When you multiply two complex numbers the lengths multiply and the angles add, because the product contains the two angle addition formulas. So multiplying by cis alpha, the point of the unit circle at angle alpha, is a rotation by alpha; multiplying by i is a quarter turn. For a positive whole number n and a nonzero w, an equation z to the n equals w has n roots, equally spaced on a circle, while a square-root function returns only one of them. Complex numbers have no order, so anything we minimize must be a real number such as a squared modulus. Rotary position embeddings use all of this: each pair of a query and of a key is turned by its position times a frequency, and the score, the real part of q times the conjugate of k, then depends only on the difference of the two positions."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Compute `(2−i)(3+4i)` and `i²⁰²⁶`.

*Solution.*

1. Four products: `2×3 = 6`, `2×4i = 8i`, `(−i)×3 = −3i`, `(−i)×4i = −4i²`.
2. `−4i² = −4×(−1) = 4`. (Replace i² by −1.)
3. Real terms: `6 + 4 = 10`. Terms with i: `8i − 3i = 5i`.
4. `(2−i)(3+4i) = 10 + 5i`.
5. Check with the pair rule, a = 2, b = −1, c = 3, d = 4: `ac − bd = 6 − (−4) = 10`; `ad + bc = 8 + (−3) = 5`. The routes agree. Check with moduli: `|2−i|² = 5`, `|3+4i|² = 25`, product 125; `|10+5i|² = 100 + 25 = 125`. Correct.
6. For the power, divide 2026 by 4: `4 × 506 = 2024`, remainder 2.
7. `i²⁰²⁶ = (i⁴)⁵⁰⁶ × i² = 1⁵⁰⁶ × (−1) = −1`.

**Problem 2 (by hand).** Compute `(4+3i)/(2−i)` and check the result.

*Solution.*

1. The denominator `2−i` is not zero. Its conjugate is `2+i`.
2. Denominator times conjugate: `2² + (−1)² = 4 + 1 = 5`.
3. Numerator times conjugate, four products: `4×2 = 8`, `4×i = 4i`, `3i×2 = 6i`, `3i×i = 3i² = −3`.
4. Real terms: `8 − 3 = 5`. Terms with i: `4i + 6i = 10i`. Numerator: `5 + 10i`.
5. Divide by 5: `(5+10i)/5 = 1 + 2i`.
6. Check by multiplying back: `(1+2i)(2−i) = 2 − i + 4i − 2i² = 2 + 3i + 2 = 4 + 3i`. Correct.
7. Check with moduli: `|4+3i| = 5`, `|2−i| = √5`, quotient `5/√5 = √5`; `|1+2i| = √(1+4) = √5`. Correct.

**Problem 3 (find and repair the error).** A student writes: "`z = −3 + 3i`. Its modulus is `√(9+9) = 3√2`. Its argument is `arctan(3/(−3)) = arctan(−1) = −π/4`. So `z = 3√2 cis(−π/4)`." Find the error, show that the answer is wrong, and repair it.

*Solution.* The modulus is right. The argument is wrong: the student used the slope b/a alone. The slope −1 belongs to two opposite directions, and arctangent always returns the one in the right half of the plane.

1. Show that it is wrong by converting back: `3√2 cis(−π/4) = 3√2(√2/2 − (√2/2)i) = 3 − 3i`. (`3√2 × √2/2 = 3`.) That is not z; it is −z.
2. Repair. The real part is negative and the imaginary part is positive: quadrant II.
3. The related acute angle has legs 3 and 3: π/4.
4. Quadrant II: `θ = π − π/4 = 3π/4`.
5. `z = 3√2 cis(3π/4)`.
6. Check: `3√2 cos(3π/4) = 3√2 × (−√2/2) = −3` and `3√2 sin(3π/4) = 3√2 × √2/2 = 3`. Correct.

In code the repair is `math.atan2(3, -3)`, which returns 3π/4, where `math.atan(3 / -3)` returns −π/4.

**Problem 4 (coding).** Without `cmath`, write `to_polar(z)`, `from_polar(r, theta)` and `nth_roots(w, n)` for a nonzero complex w. Test the round trip on five numbers, including one on the negative real axis, show what happens for zero, and list the roots of `z⁴ = −16` and of `z³ = 8i`.

*Solution.*

<!-- run:018-15 -->
```python
import math

def to_polar(z):
    """Return (r, theta) for nonzero z, with r > 0 and theta in [-pi, pi].

    On the negative real axis, negative zero in z.imag selects -pi instead of +pi.
    """
    if z == 0:
        raise ValueError("zero has no direction")
    return (math.hypot(z.real, z.imag), math.atan2(z.imag, z.real))

def from_polar(r, theta):
    return complex(r * math.cos(theta), r * math.sin(theta))

def nth_roots(w, n):
    """Approximate all n roots of z^n = w for nonzero w and positive integer n.

    The returned values are complex floats; check abs(z ** n - w) with a tolerance.
    """
    R, phi = to_polar(w)
    radius = R ** (1 / n)
    return [from_polar(radius, (phi + 2 * k * math.pi) / n) for k in range(n)]

for z in [1 + 1j, -2 + 0j, -1 - 1j, 3 - 4j, 5j]:
    r, theta = to_polar(z)
    back = from_polar(r, theta)
    print(f"{str(z):>8}: r = {r:.6f}, theta = {theta / math.pi:+.4f} * pi, round trip within 1e-12: {abs(back - z) < 1e-12}")

try:
    to_polar(0j)
except ValueError as e:
    print(type(e).__name__ + ":", e)

for w, n in [(-16 + 0j, 4), (8j, 3)]:
    print(f"the {n} roots of z^{n} = {w}:")
    for z in nth_roots(w, n):
        print(f"   ({z.real:+.6f}, {z.imag:+.6f})   z^{n} within 1e-12 of the right side: {abs(z ** n - w) < 1e-12}")
print("sqrt(2) =", round(math.sqrt(2), 6), "  sqrt(3) =", round(math.sqrt(3), 6))
```
<!-- out:018-15 -->
```text
  (1+1j): r = 1.414214, theta = +0.2500 * pi, round trip within 1e-12: True
 (-2+0j): r = 2.000000, theta = +1.0000 * pi, round trip within 1e-12: True
 (-1-1j): r = 1.414214, theta = -0.7500 * pi, round trip within 1e-12: True
  (3-4j): r = 5.000000, theta = -0.2952 * pi, round trip within 1e-12: True
      5j: r = 5.000000, theta = +0.5000 * pi, round trip within 1e-12: True
ValueError: zero has no direction
the 4 roots of z^4 = (-16+0j):
   (+1.414214, +1.414214)   z^4 within 1e-12 of the right side: True
   (-1.414214, +1.414214)   z^4 within 1e-12 of the right side: True
   (-1.414214, -1.414214)   z^4 within 1e-12 of the right side: True
   (+1.414214, -1.414214)   z^4 within 1e-12 of the right side: True
the 3 roots of z^3 = 8j:
   (+1.732051, +1.000000)   z^3 within 1e-12 of the right side: True
   (-1.732051, +1.000000)   z^3 within 1e-12 of the right side: True
   (-0.000000, -2.000000)   z^3 within 1e-12 of the right side: True
sqrt(2) = 1.414214   sqrt(3) = 1.732051
```

Line by line:

- `to_polar` refuses zero with a `ValueError`, because zero has no direction; for every other z it returns the modulus from `math.hypot` and the principal argument from `math.atan2` (imaginary part first).
- `from_polar` is `a = r cos θ`, `b = r sin θ`.
- For a positive integer n, `nth_roots` turns the nonzero right side w into polar form, takes the positive real n-th root of its modulus, and lists the n angles `(φ + 2kπ)/n`. Its results are floating-point approximations. The **residual** `abs(z ** n - w)` measures how far a computed n-th power is from w; the printed test uses this residual, not literal equality with `==`.
- The round-trip rows show the angles 0.25π, π, −0.75π, −0.2952π and 0.5π. The number −2 on the negative real axis gets the angle +π, the included end of the interval.
- The four computed roots of `z⁴ = −16` print as `±1.414214 ± 1.414214i`: six-decimal approximations to all four sign combinations of `±√2 ± √2 i`. The exact roots of `z³ = 8i` are `√3 + i`, `−√3 + i` and `−2i`, as found by hand in the roots part. Each computed root raised to its power returns the right side to within 10⁻¹² in this test.

**Problem 5 (explain aloud).** Explain to a colleague, in under a minute and without notes, why multiplying a complex number by i turns it by a quarter turn, and why `z conj(z)` is always a real number.

*Model answer.* "Write the number as a plus b i, the point a, b. Multiply by i: a i plus b i squared, and i squared is minus one, so the result is minus b plus a i, the point minus b, a. Moving from a, b to minus b, a is a quarter turn counterclockwise: the path 'a to the right, b up' has become 'a up, b to the left', and the distance from zero is unchanged because the same two squares are added. In polar terms, i has length one and angle ninety degrees, and multiplying adds angles. For the second claim, the conjugate of a plus b i is a minus b i. Multiply them: a squared, minus a b i, plus a b i, minus b squared i squared. The two middle terms cancel, and minus b squared times minus one is plus b squared. What remains is a squared plus b squared, with no i in it: a real number, and it is the squared distance from zero. In polar terms, for nonzero z, the conjugate has the opposite angle, so the angles add to zero, and angle zero is the positive real axis; for z equal to zero the product is zero, which is real too." What makes this a good answer: it gives the calculation, names the one rule used (i squared is minus one), and adds the geometric reading.

**Problem 6 (proof).** Prove that `conj(zw) = conj(z) conj(w)` for all complex z and w. Then use it to prove `|zw|² = |z|² |w|²`.

*Solution.* Let `z = a+bi` and `w = c+di` with real a, b, c, d.

1. `zw = (ac − bd) + (ad + bc)i`. (Multiplication rule.)
2. `conj(zw) = (ac − bd) − (ad + bc)i`. (Negate the imaginary part.)
3. `conj(z) conj(w) = (a − bi)(c − di)`. (Definition of the conjugate, twice.)
4. Four products: `ac`, `−adi`, `−bci`, `bdi² = −bd`.
5. `conj(z) conj(w) = (ac − bd) − (ad + bc)i`. (Collect.)
6. Steps 2 and 5 give the same real part and the same imaginary part. So `conj(zw) = conj(z) conj(w)`.

Second claim:

1. `|zw|² = (zw) conj(zw)`. (The squared modulus is the number times its conjugate.)
2. `= z w conj(z) conj(w)`. (First claim.)
3. `= (z conj(z)) (w conj(w))`. (Reorder the factors: multiplication is commutative and associative.)
4. `= |z|² |w|²`.

Taking nonnegative square roots gives `|zw| = |z||w|`. This route needs no trigonometry and no expansion of `(ac−bd)² + (ad+bc)²`; the checkpoint of this lesson asks for the expansion route, and the two routes agree. Numerical check with z = 2 − i and w = 3 + 4i from Problem 1: `conj(zw) = conj(10+5i) = 10 − 5i`, and `conj(z)conj(w) = (2+i)(3−4i) = 6 − 8i + 3i − 4i² = 10 − 5i`. Correct.

**Problem 7 (connects to machine learning; coding).** In the positional table of `code/transformer.py` each pair of columns holds `(sin(pos × ω), cos(pos × ω))`, where `pos` is the row (the position) and ω is the angular frequency of that pair of columns: `ω = 10000^(−2p/D)` for pair p = 0, 1, …, D/2 − 1, with D (`d_model` in the code) the number of columns. The code calls the array of these frequencies `div`. (a) Which complex number does a pair represent if the cosine is taken as the real part? (b) By which complex number must the pair be multiplied to move k positions forward, and by which to move k positions back? (c) Check on the table with D = 4. (d) For the first pair (p = 0, so ω = 10000⁰ = 1), the angle at position 7 is `7 × 1 = 7`. Explain why the principal argument of that complex number, the value `np.angle` returns, is not 7.

*Solution, by hand.* (a) `cos(pos × ω) + i sin(pos × ω) = cis(pos × ω)`: the point of the unit circle at angle `pos × ω`. (b) Moving k positions adds `k × ω` to the angle. Angles add under multiplication, so multiply by `cis(kω)`: `cis(pos ω) × cis(kω) = cis((pos+k)ω)`. To move back, multiply by `cis(−kω)`, which is the conjugate of `cis(kω)`. (d) The number 7 is an argument of `cis 7`, but not the principal one: the principal argument lies in `(−π, π]`, and 7 is larger than π ≈ 3.1416. Subtract one full turn: `7 − 2π ≈ 7 − 6.283185 = 0.716815`. The point is the same; the reported angle differs by one full turn.

<!-- run:018-16 -->
```python
import math
import numpy as np

# The positional table of code/transformer.py lines 232 to 238 (D = 4), rebuilt with NumPy.
max_len, d_model = 16, 4
pos = np.arange(max_len, dtype=np.float64).reshape(max_len, 1)
div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
pe = np.zeros((max_len, d_model))
pe[:, 0::2] = np.sin(pos * div)
pe[:, 1::2] = np.cos(pos * div)

# One complex number per pair: real part = the cosine column, imaginary part = the sine column.
z = pe[:, 1::2] + 1j * pe[:, 0::2]
print("shape of z:", z.shape)
print("row 3 as complex numbers:", np.round(z[3], 6))
print("all moduli equal 1:", bool(np.allclose(np.abs(z), 1.0)))
print("arguments of row 3:", np.round(np.angle(z[3]), 6), " expected 3 * div:", np.round(3 * div, 6))

k = 3
step = np.cos(k * div) + 1j * np.sin(k * div)          # cis(k * div), one multiplier per pair
print("multiplier for a shift of 3:", np.round(step, 6))
shifted = z[:-k] * step                                # rows 0..12, each pair multiplied
print("rows 0..12 times the multiplier equal rows 3..15:", bool(np.allclose(shifted, z[k:], rtol=0, atol=1e-12)))

back = z[k:] * np.conj(step)                           # the conjugate turns the other way
print("rows 3..15 times its conjugate equal rows 0..12 :", bool(np.allclose(back, z[:-k], rtol=0, atol=1e-12)))

print("argument of row 7, pair 0:", round(float(np.angle(z[7, 0])), 6), " but 7 * div[0] =", round(float(7 * div[0]), 6),
      " difference in full turns:", round(float((7 * div[0] - np.angle(z[7, 0])) / (2 * np.pi)), 6))
```
<!-- out:018-16 -->
```text
shape of z: (16, 2)
row 3 as complex numbers: [-0.989992+0.14112j   0.99955 +0.029996j]
all moduli equal 1: True
arguments of row 3: [3.   0.03]  expected 3 * div: [3.   0.03]
multiplier for a shift of 3: [-0.989992+0.14112j   0.99955 +0.029996j]
rows 0..12 times the multiplier equal rows 3..15: True
rows 3..15 times its conjugate equal rows 0..12 : True
argument of row 7, pair 0: 0.716815  but 7 * div[0] = 7.0  difference in full turns: 1.0
```

Reading the output. `z` has 16 rows and 2 columns: one complex number per position and pair. `pe[:, 1::2]` is the array of cosine columns and `pe[:, 0::2]` the array of sine columns. Row 3 is `[-0.989992+0.14112j, 0.99955+0.029996j]`: cos 3 + i sin 3 and cos 0.03 + i sin 0.03. Every modulus is 1, and the arguments of row 3 are 3 and 0.03, the position times each frequency. The multiplier for a shift of 3 is `cis(3 × div)`; it equals row 3, because row 0 is the number 1 in each pair and `1 × cis(3ω) = cis(3ω)`. `z[:-k]` means "all rows except the last k" and `z[k:]` means "all rows from row k on". Multiplying rows 0 to 12 by the multiplier gives rows 3 to 15, and multiplying back by the conjugate returns rows 0 to 12, both to within 10⁻¹² in every entry (`rtol=0` switches off NumPy's default relative tolerance, as in the investigation). The last line shows part (d): the reported argument is 0.716815, the angle 7 minus one full turn. What this means for research: the "linear function" of "Attention Is All You Need" (source 8) and the rotation of rotary embeddings are the same operation, multiplication by a point of the unit circle. The first applies it to a table that is added to the input; the second applies it to the queries and keys inside attention.

**Problem 8 (hard).** Find all complex solutions of `z⁴ = −16` by hand. Check one by direct multiplication, and explain why the four solutions add to zero.

*Solution.*

1. Polar form of the right side: `−16 = 16 cis π`. So R = 16 and φ = π.
2. z = 0 is not a solution, because `0⁴ = 0` and 0 is not −16. So write `z = r cis θ` with r > 0. `z⁴ = r⁴ cis(4θ)`. (De Moivre.)
3. Moduli: `r⁴ = 16`, so `r = 2`. (2⁴ = 16, and r is positive.)
4. Angles: `4θ = π + 2kπ`, so `θ = π/4 + kπ/2`.
5. k = 0: θ = π/4. `z = 2(√2/2 + (√2/2)i) = √2 + √2 i`.
6. k = 1: θ = 3π/4. `z = 2(−√2/2 + (√2/2)i) = −√2 + √2 i`.
7. k = 2: θ = 5π/4. `z = −√2 − √2 i`.
8. k = 3: θ = 7π/4. `z = √2 − √2 i`.
9. k = 4 gives θ = 9π/4 = π/4 + 2π, the first root again. There are exactly four roots.
10. Check the first: `(√2 + √2 i)² = 2 + 2×√2×√2 i + 2i² = 2 + 4i − 2 = 4i`. Then `(4i)² = 16i² = −16`. Correct.
11. The sum: the roots for k = 0 and k = 2 are opposite numbers, `√2 + √2 i` and `−√2 − √2 i`, because their angles differ by a half turn; they add to zero. The same holds for k = 1 and k = 3. So all four add to zero. Geometrically they are the corners of a square centered at zero.

The equation `x⁴ = −16` has no real solution, because a fourth power of a real number is never negative. Over the complex numbers it has four. Problem 4 prints six-decimal approximations to these roots, `±1.414214 ± 1.414214i`.

**Problem 9 (by hand: read and undo a quarter turn).** Let `u = e^(iπ/2)` and `z = 2−3i`. Find `conj(u)`, recover cos(π/2) and sin(π/2) using the two-exponential formulas, and find uz. Check the length and reverse the turn.

*Solution.* Read u as “e to the i pi over two,” the unit-circle point one quarter turn from one.

1. `u = i`. (Euler notation and quarter-turn coordinates.)
2. `conj(u) = −i`. (Negate its imaginary coefficient.)
3. `e^(−iπ/2) = conj(e^(iπ/2)) = conj(u) = −i`. (The conjugate rule identifies the second exponential.)
4. `u + conj(u) = i + (−i)`. (Substitute both values.)
5. `= 0`. (Add opposite numbers.)
6. `(u+conj(u))/2 = 0/2 = 0`. (Divide by two.) Hence cos(π/2) = 0.
7. `u − conj(u) = i − (−i)`. (Substitute both values in that order.)
8. `= i + i = 2i`. (Subtract a negative, then add.)
9. `(u−conj(u))/(2i) = (2i)/(2i) = 1`. (Divide a nonzero number by itself.) Hence sin(π/2) = 1. These agree with the unit-circle coordinates, an independent check.
10. `uz = i(2−3i)`. (Substitute.)
11. `= 2i−3i²`. (Distribute.)
12. `= 2i+3`. (Replace i² by −1.)
13. `= 3+2i`. (Reorder.)
14. Check the squared length before: `2²+(−3)² = 4+9 = 13`.
15. Check the squared length after: `3²+2² = 9+4 = 13`. A unit multiplier preserved it.
16. Reverse by the conjugate: `(−i)(3+2i) = −3i−2i²`. (Distribute.)
17. `= −3i+2`. (Replace i² by −1.)
18. `= 2−3i`. (Reorder.) This recovers z.

[run here] An exact coordinate check followed by `cmath.exp`:

<!-- run:018-23 -->
```python
import cmath
import math
from fractions import Fraction as F

# Exact quarter-turn values from the unit circle, followed by a library check.
u, v = (0, 1), (0, -1)
cosine = (F(u[0] + v[0], 2), F(u[1] + v[1], 2))
difference = (u[0] - v[0], u[1] - v[1])
# (a + bi) / (2i) = b/2 - (a/2)i: keep both components.
sine = (F(difference[1], 2), F(-difference[0], 2))
print("cosine recovered exactly (real, imaginary):", cosine[0], cosine[1])
print("sine recovered exactly (real, imaginary):", sine[0], sine[1])
print("quarter turn of 2-3i:", 1j * (2 - 3j))
print("cmath agrees within 1e-12:", abs(cmath.exp(1j * math.pi / 2) * (2 - 3j) - (3 + 2j)) < 1e-12)
print("squared lengths:", 2 ** 2 + (-3) ** 2, 3 ** 2 + 2 ** 2)
```
<!-- out:018-23 -->
```text
cosine recovered exactly (real, imaginary): 0 0
sine recovered exactly (real, imaginary): 1 0
quarter turn of 2-3i: (3+2j)
cmath agrees within 1e-12: True
squared lengths: 13 13
```

`u` and `v` in the code are exact coordinate pairs. `v` represents `conj(u) = e^(−iπ/2)`. Both recovered values print their real part first and imaginary part second. Averaging the coordinates gives `(0,0)`, which represents the real number zero. For sine, `difference` is `(0,2)`, the whole complex number `2i`. Division by `2i` can be written as multiplication by `−i/2`: `(a+bi)/(2i) = (a+bi)(−i)/2 = (b−ai)/2`. Thus the resulting pair is `(b/2,−a/2)`, implemented in `sine`. It gives `(1,0)`, the real number one with zero imaginary part. The `1j` product checks the rotation directly, the next line checks its exponential spelling, and the final line checks the squared lengths with integers.

**Problem 10 (code: recover both trigonometric functions).** Write `trig_from_exp(theta)` using only `cmath.exp` for its function evaluations. Return cos θ and sin θ using the two-exponential identities. Check zero, a negative angle, an ordinary positive angle, and a quarter turn. Then remove i from the sine denominator deliberately and show that a test detects it. State what the tests do not prove.

*Solution.* The unit-circle points `e^(iθ)` and `e^(−iθ)` at opposite angles are conjugate points. The real angles θ and −θ are additive opposites; they are not each other's conjugates unless θ = 0. The sum of the two points keeps twice the real coordinate. Subtracting `e^(−iθ)` from `e^(iθ)` keeps twice i times the imaginary coordinate of `e^(iθ)`. Divide by two for cosine and by two i for sine.

<!-- run:018-24 -->
```python
import cmath
import math

def trig_from_exp(theta):
    plus = cmath.exp(1j * theta)
    minus = cmath.exp(-1j * theta)
    return (plus + minus) / 2, (plus - minus) / (2j)

for theta in [-0.8, 0.0, 0.6, math.pi / 2]:
    cosine, sine = trig_from_exp(theta)
    print(f"theta={theta:.3f}: cos check {abs(cosine - math.cos(theta)) < 1e-12}; sin check {abs(sine - math.sin(theta)) < 1e-12}")
theta = 0.6
wrong_sine = (cmath.exp(1j * theta) - cmath.exp(-1j * theta)) / 2
print("missing i fails by more than 0.1:", abs(wrong_sine - math.sin(theta)) > 0.1)
cosine, sine = trig_from_exp(theta)
print("cos^2 + sin^2 agrees with 1 within 1e-12:", abs(cosine ** 2 + sine ** 2 - 1) < 1e-12)
```
<!-- out:018-24 -->
```text
theta=-0.800: cos check True; sin check True
theta=0.000: cos check True; sin check True
theta=0.600: cos check True; sin check True
theta=1.571: cos check True; sin check True
missing i fails by more than 0.1: True
cos^2 + sin^2 agrees with 1 within 1e-12: True
```

1. `plus` and `minus` evaluate the two complex exponentials. Both use θ in radians.
2. The return line divides their sum by two and their difference by `2j`. It returns two complex values whose exact mathematical imaginary parts are zero.
3. The loop compares each full complex return value with the corresponding real library target. Checking both parts catches a result that has the right real part but an unwanted imaginary part.
4. `wrong_sine` deliberately uses `/ 2`. At θ = 0.6 it fails by more than 0.1, so this is a detectable algebra error, not a rounding-size error.
5. The final line checks the recovered values by another route: the unit-circle identity. It passes within `1e-12`.
6. These checks cover the displayed inputs. They do not prove the identity at all real angles or establish convergence of any infinite series. The algebra in the bridge supplies the general identity under this lesson's definition.


## Notebook

The companion notebook is the workbench for this lesson: [pq018_complex_numbers_and_rotations.ipynb](../../../notebooks/prereq_steps/pq018_complex_numbers_and_rotations.ipynb). It follows the sections in order. Before each code cell it says what the cell does, gives a "Say it aloud" line and asks for a prediction; after the cell it says what to notice. Values that you can change are marked `# <- edit me`. It draws this lesson's figures live, adds a plot of a product of two complex numbers that you can change and a plot of the n-th roots of a number you choose, runs the cis-to-exponential bridge and the rotary-embedding experiment, and ends with six "Try it" exercises with worked answers that run. The file `pq018_complex_numbers_and_rotations.py` beside it is the same notebook as a plain Python script.

## Sources

All pages were opened on 2026-12-08.

**Primary sources**

1. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Types", section "Numeric Types — int, float, complex". https://docs.python.org/3.13/library/stdtypes.html (accessed 2026-12-08). States that "Complex numbers have a real and imaginary part, which are each a floating-point number", that they are read with `z.real` and `z.imag`, that appending `j` to a numeric literal "yields an imaginary number", the table entries for `abs(x)` and `c.conjugate()`, and that the operators `<`, `<=`, `>`, `>=` "raise a TypeError exception when one of the arguments is a complex number". Used in the magnitude part and the Python calculation part.
2. Python Software Foundation, *The Python Language Reference*, version 3.13, "Lexical analysis", section "Imaginary literals". https://docs.python.org/3.13/reference/lexical_analysis.html#imaginary-literals (accessed 2026-12-08). States "An imaginary literal yields a complex number with a real part of 0.0." Used in the Python calculation part.
3. Python Software Foundation, *The Python Standard Library*, version 3.13, "cmath — Mathematical functions for complex numbers". https://docs.python.org/3.13/library/cmath.html (accessed 2026-12-08). States that `phase(z)` "is equivalent to `math.atan2(z.imag, z.real)`", that its result lies in [−π, π] with the branch cut "along the negative real axis", that `polar(z)` "is equivalent to `(abs(z), phase(z))`", that `rect(r, phi)` is equivalent to `complex(r * math.cos(phi), r * math.sin(phi))`, and that `cmath.sqrt()` "has a branch cut along the negative real axis". Used in the polar part, the multiplication part and the roots part. Note: the page gives the closed range [−π, π] because floats have a negative zero; for a number whose imaginary part is the ordinary zero the result on the negative real axis is +π, as the lesson's snippet shows.
4. Python Software Foundation, *The Python Language Reference*, version 3.13, "Expressions", section "The power operator". https://docs.python.org/3.13/reference/expressions.html#the-power-operator (accessed 2026-12-08). States "Raising a negative number to a fractional power results in a complex number" and that `-1**2` results in `-1`. Used in the roots part (`(-8) ** (1/3)`) and the magnitude part (`(-4) ** 2`).
5. NumPy Developers, *NumPy v2.5 Manual*, "numpy.angle". https://numpy.org/doc/stable/reference/generated/numpy.angle.html (accessed 2026-12-08). States that it returns "The counterclockwise angle from the positive real axis on the complex plane in the range `(-pi, pi]`". Used in the Python calculation part and Problem 7.
6. NumPy Developers, *NumPy v2.5 Manual*, "Discrete Fourier Transform (numpy.fft)", section "Implementation details". https://numpy.org/doc/stable/reference/routines.fft.html (accessed 2026-12-08). Defines the transform as `A_k = Σ_{m=0}^{n−1} a_m exp{−2πi mk/n}`. Used in the roots part and the NumPy snippet.
7. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu, "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv:2104.09864 (submitted 20 April 2021). https://arxiv.org/abs/2104.09864 (accessed 2026-12-08; section 3.2 of the PDF was read). Its equation 12 writes the query as `(W_q x_m) e^{imθ}`, the key as `(W_k x_n) e^{inθ}`, and the score as the real part of `(W_q x_m)(W_k x_n)* e^{i(m−n)θ}`, where the star "represents the conjugate complex number"; it describes the method as rotating the transformed word embedding "by amount of angle multiples of its position index". Used in the conjugation part, the multiplication part and the investigation.
8. Ashish Vaswani and seven co-authors, "Attention Is All You Need", arXiv:1706.03762 (submitted 12 June 2017). https://arxiv.org/abs/1706.03762, full text at https://arxiv.org/html/1706.03762v7 (accessed 2026-12-08). Section 3.5 gives the sine and cosine formulas of the positional encoding and the "linear function" sentence. Used in Problem 7 and in "Where this lives in real systems".
9. OpenStax, *Precalculus 2e* (Rice University), section 8.5 "Polar Form of Complex Numbers". https://openstax.org/books/precalculus-2e/pages/8-5-polar-form-of-complex-numbers (accessed 2026-12-08). Gives the polar form "where r is the modulus and θ is the argument", the product rule ("multiplying the moduli and adding the angles"), De Moivre's theorem and the n-th root theorem with k from 0 to n − 1. Used in the polar part, the multiplication part and the roots part.

10. NIST, *Digital Library of Mathematical Functions*, §4.2, equations 4.2.19 and 4.2.24. https://dlmf.nist.gov/4.2 (accessed 2026-12-08). The defining exponential series and the formula `exp(x+iy) = e^x cos y + i e^x sin y` support the series preview and Euler notation. The page states that exp is an “entire function of z”; the bridge uses its series for every fixed complex input, without proving convergence here.
11. NIST, *DLMF*, §4.4, equations 4.4.17–18. https://dlmf.nist.gov/4.4#E17 (accessed 2026-12-08). Gives `(1+z/n)^n → e^z` with the explicit condition “z = constant,” and its z = 1 case. Used to state the fixed-input limit behind the repeated-product experiment; the finite table is labelled a numerical check.
12. NIST, *DLMF*, §4.19, equations 4.19.1–2. https://dlmf.nist.gov/4.19 (accessed 2026-12-08). Displays the sine series `z−z³/3!+z⁵/5!−…` and cosine series `1−z²/2!+z⁴/4!−…`. Used in the forward pointer and exact finite partial sums, restricted here to real angles in radians.
13. NIST, *DLMF*, §4.14, equations 4.14.1–3. https://dlmf.nist.gov/4.14 (accessed 2026-12-08). Displays sine as the difference of opposite-angle exponentials over `2i`, cosine as their sum over `2`, and `cos z ± i sin z = e^(±iz)`. The bridge derives these relationships for real angles using its definition.
14. Python Software Foundation, Python 3.13, `cmath.exp`. https://docs.python.org/3.13/library/cmath.html#cmath.exp (accessed 2026-12-08, reopened for this bridge). States “Return e raised to the power z.” Used in all new complex-exponential checks. The companion `math` page says to use `cmath` for complex inputs.
15. Python Software Foundation, Python 3.13, *fractions — Rational numbers*. https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08). States “support for rational number arithmetic” and that the two-argument constructor represents numerator/denominator. Used for the exact finite products, exact partial sums, and coordinate checks; conversion to floating-point comparisons is explicit.
16. Python Software Foundation, Python 3.13, *math — Mathematical functions*. https://docs.python.org/3.13/library/math.html (accessed 2026-12-08). Describes `factorial(n)` as the “factorial of the nonnegative integer n,” `exp(x)` as e raised to x, and sine/cosine inputs as radians. Used in the factorial definition, real comparison, and trigonometric reference checks.
17. Su and co-authors, *RoFormer*, §3.2.1, equation 12, https://arxiv.org/html/2104.09864v5#S3.SS2.SSS1; Vaswani and co-authors, *Attention Is All You Need*, §3.5, https://arxiv.org/html/1706.03762v7#S3.SS5 (both accessed 2026-12-08, reopened for this bridge). The former writes the query multiplier as `e^(imθ)`; the latter assigns sine to column `2p` and cosine to column `2p+1` (p renames the paper's dimension index). These formulas support the new reading exercise and its coordinate-order check.
18. NumPy Developers, *NumPy v2.5 Manual*, "numpy.allclose". https://numpy.org/doc/stable/reference/generated/numpy.allclose.html (accessed 2026-12-08, reopened for the source-list correction). The signature gives `rtol=1e-05`; the Notes give `absolute(a - b) <= (atol + rtol * absolute(b))`. Used in snippets 018-14 and 018-16: an absolute-only comparison needs `rtol=0` as well as `atol=1e-12`.

**Secondary sources to expand with**

- Tristan Needham, *Visual Complex Analysis* (Oxford University Press, 1997), chapter 1. Builds complex arithmetic from geometry, with rotation and scaling first; the best next reading for the picture behind this lesson. (A book; no web page was opened for it.)
- OpenStax, *Precalculus 2e*, section 8.5 (source 9) and the sections around it: many routine exercises on polar form, products, powers and roots, with answers.
- The repository's own [item 31 of Math 1](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#complex), [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works) and [the RoFormer explainer](../../../paper/explainers/su_roformer_rope_2104.09864.md): the same rotation with matrices, and the paper read slowly.

**Unverified**

- The Needham book is recommended from general knowledge of the book; its pages were not checked today. Euler's formula and the series and limit statements now have opened primary sources (10–13). Their proof by infinite constructions is deferred to the tools introduced in lesson 042, as distinguished from the finite algebra proved in the bridge.

[Previous lesson](017_trigonometry_and_radians.md) · [Next lesson](019_counting_and_combinatorics.md) · [Course map](../../COURSE_MAP.md)
