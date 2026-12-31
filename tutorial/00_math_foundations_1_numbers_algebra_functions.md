# Math Foundations, part 1: Numbers, algebra and functions

> **Level:** 101, beginning with school arithmetic; no calculus assumed.
> **Goal:** Read, calculate, question, and justify the scalar mathematics behind Transformer formulas, then reconstruct it without a calculator.
> **Code:** [math1.py](../code/math/math1.py) and [CPU tests](../code/math/test_math_math1.py) · notebook: [notebooks/nb00m_1_numbers_algebra_functions.ipynb](../notebooks/nb00m_1_numbers_algebra_functions.ipynb).
> **Time:** Several study sessions, with paper exercises between chapters. This is the full textbook treatment, not the ninety-minute on-ramp.

Begin the opening arithmetic with [Arithmetic one idea at a time](00_math_foundations_1a_arithmetic.md): quantities and digits before number systems, and one operation before combinations. This main book retains the formal material and its existing section positions. After the arithmetic route, continue at [variables and equations](#equations). Read the field/completeness paragraph as later structure after [sets](#sets), [logic](#logic) and [proofs](#direct), as explained in the [return route](00_math_foundations_1a_arithmetic.md#return-route).

A formula is a sentence about objects. Before calculating, say what the objects are, which values they may take, and what each operation means. Estimate, calculate on paper, and use Python as a second check. A correct program can still answer the wrong question. A successful numerical example illustrates a theorem; it cannot prove a claim about every real number.

This part expands the [math primer](00_primer_math.md). Its main sources are the imported [course map](../prereq/COURSE_MAP.md), [notation reference](../prereq/references/NOTATION.md), and [language guide](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md). Lessons are linked beside adapted material. Their longer treatments include additional translation practice, remediation, and boundary cases. The next parts develop vectors and matrices, calculus, and probability. Here we teach the scalar grammar on which those subjects depend.

All Python blocks are standalone examples, collected unchanged in the script. From the repository root, run:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/math1.py --item numbers
```

Replace the item name to select another example; `--item all` runs every item and `--item experiment` runs the investigation. Outputs marked **[run here]** were generated on this CPU workstation. `import numpy as np` loads NumPy; `np.array` stores an ordered group of numbers. `print` displays a value. Assignment `=` evaluates its right side now; comparison `==` asks whether values agree. [Lesson 001](../prereq/lessons/01_foundations/001_learning_and_running_python.md) gives a slower shell-to-Python introduction.

## Contents

- [1. Number systems and floats](#numbers)
- [2. Place value and scientific notation](#place)
- [3. Signed numbers and operation order](#signed)
- [4. Fractions and ratios](#fractions)
- [5. Percentages, weighted means and units](#percent)
- [6. Powers, roots and scale](#powers)
- [7. Variables, expressions and equations](#equations)
- [8. Inequalities, floor and ceiling](#inequalities)
- [9. Sets and intervals](#sets)
- [10. Logic, quantifiers and negation](#logic)
- [11. Direct proofs and counterexamples](#direct)
- [12. Contradiction and induction](#contradiction)
- [13. Functions, domains, ranges and graphs](#functions)
- [14. Composition and inverse functions](#composition)
- [15. Piecewise functions, ReLU and extrema](#piecewise)
- [16. Linear functions, slopes and the first derivative](#slopes)
- [17. Simultaneous equations](#systems)
- [18. Polynomials, factoring and domains](#polynomials)
- [19. Quadratics and completing the square](#quadratics)
- [20. Absolute value and distance](#absolute)
- [21. Exponentials, e and stable softmax](#exponentials)
- [22. Logarithms, bases and scales](#logs)
- [23. Log-probabilities, bits and loss](#logloss)
- [24. Indices, sums, products and reading Eq. 1](#notation)
- [25. Sequences, finite sums and geometric convergence](#series)
- [26. Recurrences, fixed points and schedules](#recurrences)
- [27. Counting, factorials and combinations](#counting)
- [28. Geometry, similarity and Pythagoras](#geometry)
- [29. Radians, sine, cosine and periodicity](#trigonometry)
- [30. Angle addition and positional encodings](#rotations)
- [31. Complex numbers, Euler's formula and RoPE](#complex)
- [32. Algorithmic growth and attention's quadratic cost](#growth)

## Chapter A: Quantities and representations

> **Mental model.** Separate a quantity, its representation, an operation, and a claim. Tokens are counted, seconds measured, and a learning rate scales an update. A numeral can serve different roles. The number line orders values; a computer stores selected representations.

<a id="numbers"></a>
### 1. Number systems and floats

For the step-by-step first reading, start at [Arithmetic 1A: quantity](00_math_foundations_1a_arithmetic.md#quantity). Return here afterward for the compact reference.

**Definition.** We use $\mathbb N=\{0,1,2,\ldots\}$ for natural numbers, $\mathbb Z$ for integers, $\mathbb Q=\{a/b:a,b\in\mathbb Z,b\ne0\}$ for rationals, and $\mathbb R$ for the complete ordered field of real numbers. A field obeys the usual addition and multiplication laws, including division by nonzero values. Completeness means every nonempty set bounded above has a least upper bound; it fills gaps in the rational number line.

**Why it exists / intuition.** Counting needs naturals, subtraction needs negative integers, sharing needs fractions, and diagonal lengths need numbers such as $\sqrt2$, which item 12 proves irrational. Real parameters model continuously adjustable weights. Token IDs remain integers. A float is a finite binary representation used to approximate real arithmetic.

```text
naturals inside integers inside rationals inside reals
 counts       debts           shares         continuous lengths
```

**Worked example, by hand.** Exact fractions give $1/10+2/10=3/10$. Binary one tenth repeats indefinitely, so finite storage rounds it; one half terminates. The run compares exact fractions and floats. Rounding also breaks some real identities computationally. If a large positive and negative value cancel first, a later small contribution survives; adding that small contribution to a large value first may round it away.

**In Python.** Item `numbers`:

```python
from fractions import Fraction
import numpy as np
print(Fraction(1, 10) + Fraction(2, 10))
print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
a, b, c = np.float64(1e16), np.float64(-1e16), np.float64(1)
print((a + b) + c, a + (b + c))
```

**[run here]**

```text
3/10
0.30000000000000004 False
1.0 0.0
```

**As evidence:** the question was whether float addition is associative. The last line, `1.0` versus `0.0`, is one counterexample, which rules it out. *When* a small addend is lost is the [🔬 Do](#do) prediction.

**Common mistakes.**

- Calling every infinite decimal irrational; repeating decimals are rational.
- Treating float equality as exact real equality.
- Assuming ML uses only reals; counts, indices, and symbols remain discrete.

**Where you will use this.** Chapter 2.1 notation, Chapter 18.9 precision, and paper §3.2.1's real scores in Eq. 1. [Lesson 002](../prereq/lessons/01_foundations/002_numbers_and_place_value.md) develops arithmetic representations more slowly.

**Exercises.**

1. ★ Give the smallest listed system containing each of $-3$, $2/5$, and $0$.
2. ★ Explain why $7$ is rational.
3. ★★ Does a long decimal display prove irrationality?
4. ★★★ Prove the sum of two rational numbers is rational.

<details><summary>Solutions</summary>

1. Respectively $\mathbb Z$, $\mathbb Q$, and $\mathbb N$. Each also belongs to the larger systems.
2. $7=7/1$, with integer numerator and nonzero integer denominator.
3. No. A finite decimal display is rational, and one third has infinitely many repeating digits. Irrationality excludes every integer ratio, rather than merely a short display.
4. Write the numbers $a/b,c/d$ with nonzero integer denominators. Their sum $(ad+bc)/(bd)$ has integer numerator and denominator, and $bd\ne0$, satisfying the definition.

</details>

The type of number tells us which operations make sense; its digits tell us its scale.

<a id="place"></a>
### 2. Place value and scientific notation

For the step-by-step first reading, start at [Arithmetic 1A: whole-place](00_math_foundations_1a_arithmetic.md#whole-place). Return here afterward for the compact reference.

**Definition.** In base $b$, the digit at position $k$ contributes that digit times $b^k$, with the units place indexed zero. Scientific notation writes a nonzero number as $c10^k$, with integer $k$ and $1\le|c|<10$.

**Why it exists / intuition.** A zero reserves a position. Scientific notation separates leading size from scale so small learning rates and large counts remain readable. Python `1e-3` means $1\times10^{-3}$; its letter is not the constant $e$.

```text
hundreds | tens | ones . tenths | hundredths
    3        0      7       2         5
```

**Worked example, by hand.** Expand $307.25$ as $3(100)+0(10)+7+2/10+5/100$. The fractional part is $25/100=1/4$, giving $307+1/4$. Scientific notation is $3.0725\times10^2$. Likewise $10^{-3}=1/1000$ and $2^{-11}=1/2048$. Item 6 explains why a negative exponent takes a reciprocal. The latter fraction is useful when interpreting binary precision: “small” should always mean small relative to a specified scale, not merely many zeros after a decimal point.

**In Python.** Item `place`:

```python
from fractions import Fraction
import numpy as np
print(3 * 100 + 0 * 10 + 7 + 2 / 10 + 5 / 100)
print(f'{307.25:.4e}', 1e-3)
print(Fraction(1, 2**11), np.float64(2)**-11)
```

**[run here]**

```text
307.25
3.0725e+02 0.001
1/2048 0.00048828125
```

**Common mistakes.**

- Dropping internal zeros and changing other digits' positions.
- Reading a negative exponent as a negative value.
- Equating decimal digits with binary bits of precision.

**Where you will use this.** Chapter 18 optimizer constants, Chapter 40 precision, paper §5.3 optimizer settings. [Lesson 006](../prereq/lessons/01_foundations/006_powers_roots_and_scale.md) extends this to memory estimates.

**Exercises.**

1. ★ Expand $5083$ by place value, adapted from foundation assessment item 1.
2. ★ Write $0.000081$ scientifically.
3. ★★ Explain binary $0.101$ as a fraction.
4. ★★★ Prove shifting every digit one place left multiplies a finite base-$b$ numeral by $b$.

<details><summary>Solutions</summary>

1. $5(1000)+0(100)+8(10)+3$. The zero marks an empty hundreds place.
2. $8.1\times10^{-5}$; the coefficient is between one and ten.
3. $1/2+0/4+1/8=5/8$. The same written digits have different values in different bases.
4. Each contribution $d_kb^k$ becomes $d_kb^{k+1}=b(d_kb^k)$. Adding all contributions factors out the common $b$, including for negative position indices.

</details>

Scale and direction are independent: a tiny number can be positive or negative.

<a id="signed"></a>
### 3. Signed numbers and operation order

For the step-by-step first reading, start at [Arithmetic 1A: negative](00_math_foundations_1a_arithmetic.md#negative). Return here afterward for the compact reference.

**Definition.** The additive inverse $-a$ satisfies $a+(-a)=0$; subtraction is $a-b=a+(-b)$. Parentheses group expressions; powers precede a leading minus; multiplication and division precede addition and subtraction. At each of the latter two levels, evaluate left to right unless grouped otherwise.

**Why it exists / intuition.** A negative gradient component or displacement records direction relative to a reference. Syntax specifies which object receives the sign.

```text
smaller <--- -3 --- -2 --- -1 --- 0 --- 1 ---> larger
```

Theorem: $(-a)(-b)=ab$. Distributivity gives $(-a)b+ab=0$, so $(-a)b=-ab$. Also $(-a)b+(-a)(-b)=(-a)(b-b)=0$. The second term therefore equals $ab$. Sign rules preserve the arithmetic laws rather than adding an unrelated convention.

**Worked example, by hand.** In $-4(3-8)-(-2)^2$, the parentheses give $-5$, multiplication gives $20$, and the squared negative base gives $4$. Subtraction yields $16$. By contrast, $-2^2=-(2^2)=-4$. A division bar also groups: $(a+b)/c$ divides the whole sum, whereas $a+b/c$ divides only $b$.

**In Python.** Item `signed`:

```python
import numpy as np
print(-4 * (3 - 8) - (-2)**2)
print(-2**2, (-2)**2)
print(18 / 3 * 2, 18 / (3 * 2))
print(np.sign([-3, 0, 2]).tolist())
```

**[run here]**

```text
16
-4 4
12.0 3.0
[-1, 0, 1]
```

**Common mistakes.**

- Subtracting a negative as though subtracting its positive magnitude.
- Using Python `^` instead of `**` for a power.
- Using equality to mean “then”; an equality chain must retain the same value.

**Where you will use this.** Chapters 2.11 and 15.4; paper Eq. 1 combines division and function application. See [lesson 003](../prereq/lessons/01_foundations/003_signed_numbers_and_order.md).

**Exercises.**

1. ★ Order $-6,2,-1,0$.
2. ★ Evaluate $5-(-4)$ and $-4^2$.
3. ★★ Explain why $18/3\times2$ differs from $18/(3\times2)$.
4. ★★★ Prove $-(a+b)=-a-b$.

<details><summary>Solutions</summary>

1. $-6<-1<0<2$. Magnitude is different from signed order.
2. $5+4=9$ and $-(4\times4)=-16$.
3. The first is $(18/3)2=12$; the second divides eighteen by six and gives three.
4. Adding $(-a)+(-b)$ to $a+b$ and regrouping gives $(a-a)+(b-b)=0$. Thus it is the additive inverse of $a+b$, which is unique.

</details>

Fractions extend signed arithmetic to exact shares and scaling factors.

<a id="fractions"></a>
### 4. Fractions and ratios

For the step-by-step first reading, start at [Arithmetic 1A: fraction-meaning](00_math_foundations_1a_arithmetic.md#fraction-meaning). Return here afterward for the compact reference.

**Definition.** For $b\ne0$, $a/b$ denotes the unique number that multiplied by $b$ gives $a$. A ratio compares quantities through division, with a stated denominator or reference whole.

**Why it exists / intuition.** Fractions rename equal parts. Addition needs comparable parts; multiplication composes scales. Cancellation removes a common nonzero factor, not a matching term in a sum.

```text
one whole: |--|--|--|--|--|--|
one half:  |--|--|--|
one third: |--|--|
```

Theorem: $a/b+c/d=(ad+bc)/(bd)$ when $b,d\ne0$. Multiply the first fraction by $d/d$ and the second by $b/b$, both equal to one. Their denominators then match, so their numerators count the same-sized parts.

**Worked example, by hand.** Assign half a dataset to training and a third to validation. The assigned fraction is $3/6+2/6=5/6$, leaving $1/6$. For $120$ disjoint records, counts are $60$, $40$, and $20$, which sum to the original total. These proportions teach arithmetic, not how to avoid leakage between related records. Separately $(3/4)/(1/2)=(3/4)2=3/2$: three quarters contains one and a half halves.

**In Python.** Item `fractions`:

```python
from fractions import Fraction
import numpy as np
parts = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
print(sum(parts))
print(np.array([int(120 * p) for p in parts]).tolist())
print(Fraction(3, 4) / Fraction(1, 2))
```

**[run here]**

```text
1
[60, 40, 20]
3/2
```

**Common mistakes.**

- Adding denominators when adding fractions.
- Confusing a fraction of the original total with a fraction of the remainder.
- Using `Fraction(0.1)` when the intended input is exactly `Fraction(1, 10)`.

**Where you will use this.** Chapter 15.9 averages losses; paper §5.4 uses regularization proportions. Adapted from [lesson 004](../prereq/lessons/01_foundations/004_fractions.md), which adds GCD and LCM practice.

**Exercises.**

1. ★ Simplify $54/72$.
2. ★ Add $3/8+5/12$, adapted from foundation assessment item 5.
3. ★★ Remove one third, then one quarter of what remains. What fraction remains?
4. ★★★ Derive $(a/b)/(c/d)=ad/(bc)$ with restrictions.

<details><summary>Solutions</summary>

1. Divide numerator and denominator by eighteen to get $3/4$.
2. $9/24+10/24=19/24$.
3. Keeping $2/3$ and then $3/4$ of that leaves $(2/3)(3/4)=1/2$ of the original.
4. Require $b,d\ne0$ and $c\ne0$. If $x(c/d)=a/b$, multiplying by $d/c$ gives $x=ad/(bc)$. Multiplying back verifies that it is the required quotient.

</details>

Percentages are ratios whose familiar notation can hide the denominator.

<a id="percent"></a>
### 5. Percentages, weighted means and units

For the step-by-step first reading, start at [Arithmetic 1A: percent](00_math_foundations_1a_arithmetic.md#percent). Return here afterward for the compact reference.

**Definition.** $p\%$ means $p/100$. Relative change from nonzero baseline $a$ to $b$ is $(b-a)/a$. For values $x_i$ with nonnegative weights $w_i$ of positive total, the weighted mean is $\sum_iw_ix_i/\sum_iw_i$; the sum sign adds the indexed terms.

**Why it exists / intuition.** “Per” identifies a comparison base. Pooling counts weights records; averaging group rates equally weights groups. Units cancel as factors, but seconds and records cannot be added.

```text
small group: correct / small count
large group: correct / large count
pooled:      total correct / total count
```

**Worked example, by hand.** A rise from $48\%$ to $60\%$ is twelve percentage points; its relative increase is $12/48=1/4=25\%$. Separately, $8/10$ and $20/40$ successes pool to $28/50=56\%$. Equal group averaging instead gives $(80+50)/2=65\%$. Neither formula chooses the scientific question for you. For time conversion, $2.75\,\mathrm{min}\times60\,\mathrm{s}/\mathrm{min}=165\,\mathrm{s}$.

**In Python.** Item `percent`:

```python
from fractions import Fraction
import numpy as np
print(60 - 48, 100 * Fraction(60 - 48, 48))
print(Fraction(8 + 20, 10 + 40))
print(np.average([0.8, 0.5], weights=[10, 40]))
print((80 + 50) / 2, 2.75 * 60)
```

**[run here]**

```text
12 25
14/25
0.56
65.0 165.0
```

**Common mistakes.**

- Reporting improvement without a baseline or metric.
- Equally averaging group rates while claiming equal record weighting.
- Omitting units or treating raw parameter bytes as total training memory.

**Where you will use this.** Chapters 15.9 and 18.1, paper §5.1 token batching. Adapted from [lesson 005](../prereq/lessons/01_foundations/005_ratios_percentages_and_units.md), which treats throughput and storage units further.

**Exercises.**

1. ★ Convert $3/8$ to percent.
2. ★ Find $12.5\%$ of $240$.
3. ★★ Pool $7/10$ and $45/90$, adapted from the prereq worksheet.
4. ★★★ Prove a weighted mean lies between the smallest and largest input.

<details><summary>Solutions</summary>

1. $3/8=0.375=37.5\%$.
2. $12.5/100=1/8$, hence $240/8=30$.
3. $(7+45)/(10+90)=52/100=13/25$, assuming the groups contain disjoint records.
4. Let $m\le x_i\le M$, and let $W=\sum_iw_i>0$. Multiplication by nonnegative weights preserves order. Summing yields $mW\le\sum_iw_ix_i\le MW$. Divide by positive $W$. Negative weights would invalidate the proof.

</details>

Repeated scaling requires powers, rather than repeated addition.

<a id="powers"></a>
### 6. Powers, roots and scale

For the step-by-step first reading, start at [Arithmetic 1A: powers](00_math_foundations_1a_arithmetic.md#powers). Return here afterward for the compact reference.

**Definition.** For positive integer $n$, $a^n$ is a product of $n$ copies of $a$. For $a\ne0$, define $a^0=1$ and $a^{-n}=1/a^n$. For $u\ge0$, $\sqrt u$ is the unique nonnegative real number whose square equals $u$.

**Why it exists / intuition.** Powers count repeated factors or independent dimensions. Roots undo powers on a chosen branch.

```text
side n  -> n rows times n columns -> n² cells
side 2n -> double both dimensions -> 4n² cells
```

Theorem: $a^ma^n=a^{m+n}$ and $(a^m)^n=a^{mn}$ for positive integers. Joining factor lists proves the first; repeating a list of $m$ factors $n$ times proves the second. Reciprocals extend them to integer exponents for nonzero bases. Also $\sqrt{x^2}=|x|$: the absolute value is nonnegative and squares to $x^2$.

**Worked example, by hand.** For key dimension $d_k=4$, a score of six becomes $6/\sqrt4=6/2=3$. A square table grows from $4^2=16$ to $8^2=64$ cells, a factor four. Solving $x^2=9$ gives both signs, whereas $\sqrt9=3$. For positive bases, rational powers use roots: $8^{2/3}=(\sqrt[3]8)^2=2^2=4$. There is no literal instruction to multiply a fractional number of factors. The Python result below is slightly below four because its exponent and power evaluation use floating-point approximations; the exact root calculation remains four.

**In Python.** Item `powers`:

```python
import numpy as np
print(6 / np.sqrt(4))
print(4**2, 8**2, 8**2 / 4**2)
print(np.sqrt((-3)**2), 8**(2 / 3))
print(2**3 * 2**2, (2**3)**2)
```

**[run here]**

```text
3.0
16 64 4.0
3.0 3.9999999999999996
32 64
```

**Common mistakes.**

- Confusing $2^n$ with $2n$.
- Writing $\sqrt{x^2}=x$ without $x\ge0$.
- Distributing a root over addition.

**Where you will use this.** Chapter 8.2 and paper Eq. 1 use $1/\sqrt{d_k}$; Chapter 8.14 counts work. [Lesson 006](../prereq/lessons/01_foundations/006_powers_roots_and_scale.md) is the main source.

**Exercises.**

1. ★ Calculate $3^2\times3^4$.
2. ★ Evaluate $4^{-1/2}$ and solve $x^2=25$.
3. ★★ Derive the storage multiplier when a square array's side triples.
4. ★★★ Prove $\sqrt{uv}=\sqrt u\sqrt v$ for nonnegative inputs; refute the addition version.

<details><summary>Solutions</summary>

1. $3^{2+4}=3^6=729$.
2. $1/\sqrt4=1/2$; the equation has solutions $5$ and $-5$.
3. $(3n)^2=9n^2$, so at fixed bytes per cell storage multiplies by nine.
4. The product of the roots is nonnegative and its square is $uv$, proving the identity by uniqueness. But $\sqrt{9+16}=5$, while $\sqrt9+\sqrt{16}=7$, refuting addition.

</details>

## Chapter B: Algebra and mathematical claims

> **Mental model.** An expression names a value; an equation constrains values; a domain specifies allowed values. Solving must preserve the allowed solutions. A proof explains why a claim holds throughout its domain, while a counterexample identifies one allowed failure.

<a id="equations"></a>
### 7. Variables, expressions and equations

**Definition.** A *variable* is a symbol that stands for a value we have not yet specified. We will use $x$ for that value. Its *domain* is the collection of values we allow it to take. Here the domain is the real numbers, written $x\in\mathbb R$. We say: “$x$ belongs to the real numbers.” This includes integers, fractions and irrational numbers. Stating the domain matters: a value can satisfy the arithmetic of an equation yet be excluded by the problem, as when a count must be a whole number.

An *expression* describes a value using numbers, variables and operations. For example, $5(x-1)$ says to subtract one from the value of $x$ and multiply the result by five. We say: “five times the quantity $x$ minus one.” The parentheses group the subtraction; $5x-1$ would instead subtract one after multiplying. In mathematical notation $5x$ means $5\times x$. In Python we must write the multiplication sign as `5 * x`.

An *equation* states that two expressions have equal values. Consider

$$5(x-1)=2x+10.$$

We say: “five times the quantity $x$ minus one equals twice $x$ plus ten.” The left side and the right side must be evaluated using the **same** value of $x$. Equality means that those two results are the same number. It does not say that the two sides use the same operations or look the same on the page. A *solution* is an allowed value of $x$ that makes the equality true. The *solution set* collects all such values; solving means finding that entire set.

**Why it exists / intuition.** A letter lets us state the relationship before knowing which value makes it true. We can first *substitute* a supplied value: replace every occurrence of $x$ by that value and evaluate. At $x=4$, the left side is $5(4-1)=15$, while the right side is $2(4)+10=18$. These unequal results tell us that four is not a solution. At $x=5$, the sides are $5(5-1)=20$ and $2(5)+10=20$, so five is a solution. Neither check explains how to find the value five. Neither rules out a different solution elsewhere among the real numbers. Substitution answers “does this value work?”; solving answers “which allowed values work?”

In this equation the number two is a *coefficient*: it multiplies $x$ in the term $2x$. The number ten is a *constant* with respect to $x$: its value does not depend on $x$. Later we will write a coefficient as $a$ and constants as $b$ and $c$. A letter can therefore have different roles. A *parameter* is a value held fixed while we solve one particular equation or evaluate one particular function. Changing the parameter gives a different problem; it does not let us change its value halfway through solving the current one.

**Worked example, by hand.** We will solve $5(x-1)=2x+10$ over $\mathbb R$. The aim is to reach a statement that names $x$ alone, while keeping exactly the same solutions at every step. First distribute the five across the subtraction:

$$5x-5=2x+10.$$

The distributive rule says $5(x-1)=5x-5$ for every real $x$, so we have rewritten the left side without changing its value. Now subtract $2x$ from **both** sides:

$$5x-5-2x=2x+10-2x.$$

On the left, $5x-2x=3x$ by the distributive rule read in reverse: $(5-2)x=3x$. On the right, $2x-2x=0$. Thus

$$3x-5=10.$$

We say: “three times $x$, minus five, equals ten.” Add five to both sides to undo the subtraction from $3x$:

$$3x-5+5=10+5,\qquad 3x=15.$$

Finally divide both sides by three. This is permitted because three is nonzero:

$$\frac{3x}{3}=\frac{15}{3},\qquad x=5.$$

We say: “$x$ equals five.” Each operation also works in reverse: multiply by three, subtract five, then add $2x$, and restore the parentheses. Consequently an input satisfies the original equation **if and only if** it equals five. “If and only if” asserts both directions: every original solution must be five, and five satisfies the original equation. The solution set is $\{5\}$, read “the set containing five.” It has exactly one member, so the solution is unique.

Check the answer in the **original** equation: $5(5-1)=20$ and $2(5)+10=20$. This catches arithmetic errors in the derivation. The check verifies that five works; the reversible derivation establishes that no other real value works. These are different pieces of reasoning. Testing a few nearby values is useful evidence about those values, but it cannot establish uniqueness over an infinite domain.

The reason the transformations work is not a rule about “moving” a term across an equals sign. At any fixed allowed input, equal numbers stay equal when we add the same number to each. Conversely, subtracting that number restores the original equality. We may add or subtract an expression involving $x$, such as $2x$, provided it is defined at every input under consideration. The expression then has the same value on both sides at that input, and the inverse operation restores the equation. Thus both equations have exactly the same solutions on that domain.

Likewise, dividing both sides by a fixed nonzero number preserves equality, and multiplying by that same number reverses the division. For a nonzero number $d$, $L=R$ holds if and only if $L/d=R/d$, where $L$ and $R$ denote the values on the left and right. This fails at $d=0$, because division by zero is undefined. Multiplying by zero is defined but loses information: $x=5$ becomes $0=0$, which holds for every real $x$ and no longer identifies five.

A divisor involving the unknown needs a separate zero case. Consider $x^2=6x$, read “$x$ squared equals six times $x$.” Both sides are defined for every real $x$. Dividing by $x$ would give $x=6$, but that division is valid only when $x\ne0$, read “$x$ is not equal to zero.” We must first check the excluded case: at $x=0$, both original sides are zero, so zero is also a solution. For every remaining input $x\ne0$, division by $x$ is reversible and gives the sole remaining solution six. The complete solution set is $\{0,6\}$. Equivalently, subtract $6x$ and factor to obtain $x(x-6)=0$. If $x=0$ the product is zero; if $x\ne0$ divide by $x$ to obtain $x-6=0$. This explains why a real product is zero only when at least one factor is zero. Dividing by a potentially zero expression without handling its zero case can discard solutions.

We can now describe a whole family of equations:

$$ax+b=c,\qquad x\in\mathbb R.$$

We say: “$a$ times $x$, plus $b$, equals $c$.” Here $a$, $b$ and $c$ are fixed real parameters, and $x$ is the unknown. Subtracting $b$ always gives $ax=c-b$. If $a\ne0$, division by $a$ is reversible, giving the unique real solution $x=(c-b)/a$. If $a=0$, the original equation reduces to $b=c$ regardless of $x$. When $b=c$, every real $x$ is a solution; when $b\ne c$, no real $x$ is a solution. For example, $0x+5=5$ accepts every real input, whereas $0x+5=26$ accepts none. There is no division to perform in either zero-coefficient case. If a problem restricts $x$ to a smaller domain, retain only values in that domain: the nonzero-$a$ formula gives a candidate, which might be excluded.

The following Python check reproduces the substitution checks, the solved example, a changed-input problem, and the zero cases. Run it from the repository root with `OMP_NUM_THREADS=4 .venv/bin/python code/math/math1.py --item equations`, or type the snippet.

**In Python.** Item `equations`:

```python
import numpy as np
x = (10 + 5) / (5 - 2)
print(x, 5 * (x - 1), 2 * x + 10)
candidates = np.array([4, 5, 6])
print((5 * (candidates - 1)).tolist(), (2 * candidates + 10).tolist())
print((5 * (candidates - 1) == 2 * candidates + 10).tolist())
x = (13 + 5) / (5 - 2)
print(x, 5 * (x - 1), 2 * x + 13)
x = -2
print(2 * x**2 - 3 * x + 1)
x = (26 - 5) / 3
print(x, 3 * x + 5)
for x in [0, 6]:
    print(x, x**2, 6 * x)
for a, b, c in [(3, 5, 26), (0, 5, 5), (0, 5, 26), (2, 0, 1)]:
    if a != 0:
        print((a, b, c), "one real solution:", (c - b) / a)
    elif b == c:
        print((a, b, c), "every real input")
    else:
        print((a, b, c), "no solution")
```

**[run here]**

```text
5.0 20.0 20.0
[15, 20, 25] [18, 20, 22]
[False, True, False]
6.0 25.0 25.0
15
7.0 26.0
0 0 0
6 36 36
(3, 5, 26) one real solution: 7.0
(0, 5, 5) every real input
(0, 5, 26) no solution
(2, 0, 1) one real solution: 0.5
```

Python's `x = ...` assigns a computed value to a name; it does not ask Python to solve an equation. We derived the formula used on the right of that assignment. Python's `==` compares computed values for equality. The array comparison checks only the three supplied candidates, and the loop checks only the two roots supplied to it. The algebra above justifies completeness. The zero-coefficient branch checks `a != 0` **before** dividing, so the code follows the same cases as the argument. The small integers and the divisions in this example have exact floating-point representations. Later numerical calculations can introduce rounding; a floating-point equality check is then a question about the represented values, not a proof of exact mathematical equality.

**Common mistakes.** Evaluating at one input is not solving over the domain. A correct substitution verifies a candidate without excluding other candidates. Applying an operation to only one side changes the constraint. Dividing by an expression involving $x$ requires checking where that expression is zero and where it is defined. Finally, an assignment in Python stores a value; the mathematical equals sign states a relationship that a value must satisfy.

**Where you will use this.** Chapters 2.11 and 18 use algebra in optimizer updates; paper Eq. 3 relates step number and learning rate. Distinguishing an input variable from a fixed parameter will matter when evaluating a model before changing its parameters. Adapted from [lesson 007](../prereq/lessons/01_foundations/007_expressions_equations_and_inequalities.md) and foundation assessment item 14.

**Exercises.** Use real $x$ unless the question states another domain. These are new inputs and conditions, not requests to repeat the answers above. Try each problem before opening the solutions or running the practice check. The first guides substitution; the second supplies the first solving step; the later problems leave the transformations and case split to you.

1. ★ Evaluate $2x^2-3x+1$ at $x=-3$. Write the substitution with parentheses around $-3$, then evaluate the power before the products. Does this expression alone impose an equation to solve?
2. ★ Solve $4x+7=43$. Start by writing $4x+7-7=43-7$. Finish the derivation, name the solution set, and check the original equation. Explain which part shows uniqueness.
3. ★★ Solve $x^2=-4x$ without losing a solution. State the condition needed for any division you use. Then solve $5(x-1)=2x+14$ and check it. Compare it with the worked equation whose right side was $2x+10$: how does the changed constant affect $x$? Do not assume the new answer is an integer.
4. ★★★ In $(t-2)x+4=10$, $t$ is a fixed real parameter and $x$ is the unknown. Classify the solutions over the reals for every possible $t$. How does the classification change if the right side is replaced by four? Return to the equation with right side ten and restrict $x$ to integers: compare $t=5$ and $t=6$. Explain the domain decision in each case.

<details><summary>Solutions</summary>

1. Substitution gives $2(-3)^2-3(-3)+1=2(9)+9+1=28$. The parentheses ensure that the negative number is squared. The result is the value of an expression at one input; there is no equality constraining $x$ here.
2. Subtracting seven gives $4x=36$. Dividing by nonzero four gives $x=9$, so the solution set is $\{9\}$. In the original equation, $4(9)+7=43$. The check establishes membership; the reversible steps show that any original solution must be nine and that nine works, establishing uniqueness.
3. At $x=0$, both original sides are zero. For $x\ne0$, division by $x$ gives $x=-4$, which gives $16=16$ in the original equation. The cases exhaust the reals, so the solution set is $\{-4,0\}$. For the second equation, distribution gives $5x-5=2x+14$. Subtract $2x$ to get $3x-5=14$, add five to get $3x=19$, and divide by nonzero three to get $x=19/3$. The original sides are $5(19/3-1)=80/3$ and $2(19/3)+14=80/3$. Increasing the constant from ten to fourteen increases $3x$ by four, so $x$ increases by $4/3$: $5+4/3=19/3$. Each step is reversible, proving uniqueness. This answer is real but is not an integer.
4. The coefficient of $x$ is $t-2$. If $t\ne2$, subtract four and divide by nonzero $t-2$ to get the unique real solution $x=6/(t-2)$. If $t=2$, the equation becomes $4=10$, so no input works. With right side four instead, $t\ne2$ gives the unique solution zero, whereas $t=2$ makes $4=4$ true for every real input. For the integer-domain question with right side ten, $t=5$ gives $x=6/3=2$, an allowed integer. At $t=6$ the unique real candidate is $6/4=3/2$, excluded by the integer domain, so there is no integer solution.

**Practice check.** After attempting the problems, run `OMP_NUM_THREADS=4 .venv/bin/python code/math/math1.py --item equation-practice`. The same code follows. `Fraction` keeps the new noninteger answers exact, so equality here does not depend on a rounded decimal representation. The checks verify the supplied candidates; the arguments above establish completeness.

```python
from fractions import Fraction
x = -3
print("evaluation:", 2 * x**2 - 3 * x + 1)
x = Fraction(43 - 7, 4)
print("scaffolded:", x, 4 * x + 7)
for x in [-4, 0]:
    print("quadratic:", x, x**2, -4 * x)
x = Fraction(14 + 5, 5 - 2)
print("changed constant:", x, 5 * (x - 1), 2 * x + 14)
for t in [2, 5, 6]:
    a = t - 2
    if a != 0:
        x = Fraction(10 - 4, a)
        print("parameter:", t, x, a * x + 4, "integer:", x.denominator == 1)
        print("right side four:", t, Fraction(4 - 4, a))
    else:
        print("parameter:", t, "no solution")
        print("right side four:", t, "every real input")
```

**[run here]**

```text
evaluation: 28
scaffolded: 9 43
quadratic: -4 16 16
quadratic: 0 0 0
changed constant: 19/3 80/3 80/3
parameter: 2 no solution
right side four: 2 every real input
parameter: 5 2 10 integer: True
right side four: 5 0
parameter: 6 3/2 10 integer: False
right side four: 6 0
```

</details>

Budget constraints ask for a range of solutions rather than an exact equality.

<a id="inequalities"></a>
### 8. Inequalities, floor and ceiling

**Definition.** $a<b$ means $b-a$ is positive; $\le$ also permits equality. The floor $\lfloor x\rfloor$ is the greatest integer at most $x$; the ceiling $\lceil x\rceil$ is the least integer at least $x$.

**Why it exists / intuition.** A time budget says “at most,” and a capacity requirement says “at least.” Solving over real numbers is only the first step when the answer counts whole updates.

```text
floor(x) <= x <= ceiling(x)
complete batches: round down    enough batches: round up
```

Theorem: multiplication by a negative number reverses an inequality. If $b-a>0$ and $c<0$, then $c(b-a)<0$, so $cb<ca$. This explains the direction change instead of treating it as a memorized exception.

**Worked example, by hand.** Setup takes five seconds and each update three seconds, with a twenty-second budget. Solve $5+3n\le20$: subtract five, divide by positive three, giving $n\le5$. Context adds $n\in\mathbb N$, so counts zero through five are allowed. Separately, $173=15(11)+8$: eleven complete batches fit, but twelve are needed to process every record. The time model assumes constant cost; measured performance may depart from it.

**In Python.** Item `inequalities`:

```python
import numpy as np
n = np.arange(8)
print(n[5 + 3 * n <= 20].tolist())
print(173 // 15, 173 % 15, int(np.ceil(173 / 15)))
print(-7 // 3, int(-7 / 3))
```

**[run here]**

```text
[0, 1, 2, 3, 4, 5]
11 8 12
-3 -2
```

**Common mistakes.**

- Keeping an inequality direction after dividing by a negative.
- Treating floor as truncation toward zero for negative inputs.
- Rounding a minimum required capacity downward.

**Where you will use this.** Chapter 8.14 compute budgets and Chapter 18 schedules; paper §5.2 reports training resources, not a guarantee for your machine. [Lessons 002](../prereq/lessons/01_foundations/002_numbers_and_place_value.md) and [007](../prereq/lessons/01_foundations/007_expressions_equations_and_inequalities.md) give more batch and budget problems.

**Exercises.**

1. ★ Solve $7-3x<16$.
2. ★ Give floor and ceiling of $-7/3$.
3. ★★ Explain why $n=5.5$ cannot be a number of completed updates.
4. ★★★ Prove $\lceil N/B\rceil$ batches suffice for positive integer capacity $B$ and nonnegative integer count $N$.

<details><summary>Solutions</summary>

1. Subtract seven: $-3x<9$. Divide by negative three and reverse: $x>-3$.
2. The quotient lies strictly between $-3$ and $-2$, giving floor $-3$ and ceiling $-2$.
3. It can describe another quantity, such as fractional progress, but it is outside the specified natural-number domain for completed updates.
4. Let $k=\lceil N/B\rceil$. Then $kB\ge N$. Any smaller integer $j<k$ has $j<N/B$, so $jB<N$. Thus $k$ is sufficient and minimal, including $N=0$.

</details>

Domains are sets. Writing them explicitly prevents algebra from quietly changing the problem.

<a id="sets"></a>
### 9. Sets and intervals

**Definition.** A set is a collection determined by membership, without order or multiplicity. $x\in A$ denotes membership; $A\subseteq B$ means every member of $A$ belongs to $B$. We use $A\subsetneq B$ for proper containment; the symbol $\subset$ varies between authors.

**Why it exists / intuition.** A domain is a membership rule. The interval $[a,b)$ includes its left endpoint and excludes its right; it contains all intermediate real values, not only integers. Infinity indicates unboundedness and is never an included real endpoint.

```text
[a,b):     a ●-------------○ b
A union B: in either       A intersection B: in both
```

**Worked example, by hand.** Let $A=\{1,2,4\}$ and $B=\{2,3,4\}$. Their union is $\{1,2,3,4\}$ and intersection $\{2,4\}$. Counting gives $3+3-2=4$: shared members were counted twice before subtracting one copy. The domain of $1/(x-2)$ is $\mathbb R\setminus\{2\}=(-\infty,2)\cup(2,\infty)$. The set difference symbol removes specified members; it is not numerical subtraction.

Theorem: $|A\cup B|=|A|+|B|-|A\cap B|$ for finite sets. Partition the union into members only in $A$, only in $B$, and in both. The right side counts each category once, proving the identity.

**In Python.** Item `sets`:

```python
import numpy as np
a, b = {1, 2, 4}, {2, 3, 4}
print(sorted(a | b), sorted(a & b))
print(len(a) + len(b) - len(a & b))
x = np.array([1.5, 2.0, 2.5])
print((x != 2).tolist())
```

**[run here]**

```text
[1, 2, 3, 4] [2, 4]
4
[True, False, True]
```

**Common mistakes.**

- Confusing $2\in A$ with $\{2\}\subseteq A$.
- Treating $\varnothing$ and $\{0\}$ as equal.
- Restoring an excluded denominator zero after simplifying.

**Where you will use this.** Chapter 8.1 shapes and Chapter 17.2 spaces; paper Eq. 1 requires compatible input domains. [Lesson 009](../prereq/lessons/02_algebra/009_sets_intervals_and_logic.md) develops complements and set-builder notation further.

**Exercises.**

1. ★ Write $-2<x\le4$ as an interval.
2. ★ Find $\{0,2,3\}\setminus\{2,4\}$.
3. ★★ Give the real domain of $1/(x^2-4)$.
4. ★★★ Prove $\varnothing\subseteq A$ for every set $A$.

<details><summary>Solutions</summary>

1. $(-2,4]$. For real inputs it includes nonintegers between the endpoints.
2. Keep members of the first not in the second: $\{0,3\}$.
3. Since $x^2-4=(x-2)(x+2)$, exclude both roots. The domain is $(-\infty,-2)\cup(-2,2)\cup(2,\infty)$.
4. Subset containment fails only if a member of the first set is absent from the second. The empty set has no member, so no such counterexample exists. This is a universally quantified statement over an empty domain.

</details>

Set membership supplies predicates; logic tells us how to combine and quantify them.

<a id="logic"></a>
### 10. Logic, quantifiers and negation

**Definition.** A predicate $P(x)$ is a condition depending on $x$. $\forall x\in D,P(x)$ asserts it for every allowed input; $\exists x\in D,P(x)$ asserts at least one witness. $P\Rightarrow Q$ is false exactly when $P$ is true and $Q$ false; $P\Leftrightarrow Q$ requires both implications.

**Why it exists / intuition.** Research claims differ in scope. “There exists a successful run” does not mean “every run succeeds.” The order of choices matters: a setting chosen separately for each dataset differs from one fixed setting that works for all datasets.

```text
not(all succeed) = at least one fails
not(any succeeds) = all fail
```

Theorem: $\neg\forall x\,P(x)$ is equivalent to $\exists x\,\neg P(x)$, and $\neg\exists x\,P(x)$ to $\forall x\,\neg P(x)$. A universal claim fails precisely when there is a violating input; an existential claim fails precisely when no witness exists. This is also the proof.

**Worked example, by hand.** On $D=\{-1,0,1\}$, squares are $1,0,1$. Every square is nonnegative, but not every square is strictly positive: zero is a counterexample. Some square equals one, with either nonzero input as a witness. Over all reals, $\forall x\,\exists y:y>x$ is true by $y=x+1$. Swapping the quantifiers is false: any proposed fixed $y$ is defeated by $x=y+1$.

**In Python.** Item `logic`:

```python
import numpy as np
x = np.array([-1, 0, 1])
print(bool(np.all(x**2 >= 0)), bool(np.all(x**2 > 0)))
print(bool(np.any(x**2 == 1)))
print(all([]), any([]))
```

**[run here]**

```text
True False
True
True False
```

**Common mistakes.**

- Negating “positive” as “negative,” forgetting zero.
- Proving an implication's converse instead of the implication.
- Mistaking finite tests for a universal statement over the real line.

**Where you will use this.** Chapter 8.6 equivariance and Chapter 17 theorem assumptions; the paper's §3.5 positional claim involves a fixed offset and all positions. See [lesson 009](../prereq/lessons/02_algebra/009_sets_intervals_and_logic.md).

**Exercises.**

1. ★ Negate “every loss is below one.”
2. ★ Negate “some real input has negative square.”
3. ★★ Give the contrapositive of “divisible by four implies even.”
4. ★★★ Prove the contrapositive is logically equivalent to the original implication.

<details><summary>Solutions</summary>

1. “Some loss is at least one.” Equality belongs in the negation.
2. “Every real input has nonnegative square.”
3. “If an integer is not even, it is not divisible by four.” This differs from the converse.
4. $P\Rightarrow Q$ fails only when $P$ is true and $Q$ false. $\neg Q\Rightarrow\neg P$ fails only when $\neg Q$ is true and $\neg P$ false, exactly the same case. Their truth values therefore agree in every case.

</details>

We can now distinguish a numerical illustration from a complete argument.

<a id="direct"></a>
### 11. Direct proofs and counterexamples

**Definition.** A proof is a finite chain of justified reasoning establishing a conclusion from stated assumptions. A counterexample satisfies a universal claim's hypotheses but violates its conclusion. A theorem is a proved claim; a conjecture is a proposed claim not yet established.

**Why it exists / intuition.** Testing suggests patterns and finds failures. Proof covers the entire stated domain. To construct a direct proof, replace words such as “even” with their definitions, then calculate with arbitrary permitted inputs.

```text
assumptions -> definitions -> valid algebra -> conclusion
one permitted failure --------------------> refutation
```

**Worked example, by hand.** Theorem: the sum of two odd integers is even. Let them be $2r+1$ and $2s+1$, where $r,s$ are arbitrary integers. Adding gives $2r+2s+2=2(r+s+1)$. The bracket is an integer, so the sum is even by definition. For illustration, $3+5=8$. In contrast the conjecture $x^2\ge x$ for every real $x$ fails at $x=1/2$, since $1/4<1/2$. The same counterexample cannot refute a claim restricted to integers.

**In Python.** Item `direct`:

```python
from fractions import Fraction
import numpy as np
print(3 + 5, (3 + 5) % 2 == 0)
x = Fraction(1, 2)
print(x**2, x, x**2 >= x)
print(np.square([-2, -1, 0, 1, 2]).tolist())
```

**[run here]**

```text
8 True
1/4 1/2 False
[4, 1, 0, 1, 4]
```

**Common mistakes.**

- Assuming the conclusion and deriving an unrelated true statement.
- Giving an input outside the hypothesis as a counterexample.
- Calling an unexplained pattern a theorem.

**Where you will use this.** Chapter 8.2 variance derivation and Chapter 17 rank bounds; paper footnote 4 offers a short scaling argument whose assumptions matter. Adapted from [lesson 010](../prereq/lessons/02_algebra/010_proofs_and_counterexamples.md) and algebra assessment item 2.

**Exercises.**

1. ★ Identify the hypothesis and conclusion in the odd-sum theorem.
2. ★ Refute “every real square is strictly positive.”
3. ★★ Explain why $\sqrt2\sqrt2$ refutes “irrational products are always irrational.”
4. ★★★ Prove an even integer plus an odd integer is odd.

<details><summary>Solutions</summary>

1. Both inputs are odd integers; their sum is claimed even. The scope includes negative odd integers.
2. Zero is an allowed real input and its square is zero, not strictly positive.
3. Each factor is irrational, as proved next, while the product is the rational integer two. All hypotheses hold and the conclusion fails.
4. Write inputs $2r$ and $2s+1$. Their sum is $2(r+s)+1$. Since $r+s$ is an integer, this matches the definition of odd for every permitted pair.

</details>

Some claims are easier to establish by showing their negations are impossible.

<a id="contradiction"></a>
### 12. Contradiction and induction

**Definition.** A contradiction proof assumes the negation of the desired conclusion and derives an impossibility. Induction proves $P(n)$ for every integer $n\ge n_0$ by establishing $P(n_0)$ and proving $P(k)\Rightarrow P(k+1)$ for arbitrary $k\ge n_0$.

**Why it exists / intuition.** Contradiction exposes incompatible requirements. Induction combines a starting fact with a rule that propagates truth indefinitely; listing several successful cases supplies neither part.

```text
base established -> arbitrary next-step rule -> every later integer
```

**Worked example, by hand.** Theorem: $\sqrt2$ is irrational. Suppose $\sqrt2=a/b$ in lowest terms with positive integers $a,b$. Then $a^2=2b^2$. An odd number $2k+1$ has odd square $2(2k^2+2k)+1$, so an even square requires an even input. Thus $a=2c$. Substitution gives $b^2=2c^2$, so $b$ is even too. This contradicts lowest terms.

Theorem: $1+\cdots+n=n(n+1)/2$ for positive integers. Base $n=1$ holds. Assuming the formula at $k$, adding $k+1$ yields $k(k+1)/2+(k+1)=(k+1)(k+2)/2$, the next case. For $n=6$, $1+2+3+4+5+6=21=6(7)/2$.

**In Python.** Item `contradiction`:

```python
import numpy as np
n = 6
print(sum(range(1, n + 1)), n * (n + 1) // 2)
odd = np.array([-3, -1, 1, 3])
print((odd**2 % 2).tolist())
```

**[run here]**

```text
21 21
[1, 1, 1, 1]
```

**Common mistakes.**

- Using an unreduced fraction in the irrationality contradiction.
- Omitting the induction base.
- Assuming the next case while supposedly proving it.

**Where you will use this.** Chapter 18.3 unrolled optimizer recurrences and Chapter 8 symbolic identities. No standalone paper equation teaches proof methods; they support checking every derived formula. [Lesson 010](../prereq/lessons/02_algebra/010_proofs_and_counterexamples.md) gives longer proof-writing guidance.

**Exercises.**

1. ★ Name the contradictory pair in the irrationality proof.
2. ★ Explain why checking through six does not prove the sum formula.
3. ★★ Why is “$a$ is even” insufficient to prove $\sqrt2$ irrational without addressing the denominator?
4. ★★★ Prove $1+3+\cdots+(2n-1)=n^2$ by induction.

<details><summary>Solutions</summary>

1. The fraction has no common factor greater than one, yet both numerator and denominator have factor two.
2. Infinitely many positive integers remain. The arbitrary-$k$ implication covers them; the finite calculation does not.
3. A reduced fraction may have an even numerator and odd denominator. Both being even is what contradicts reduction.
4. Base $n=1$ gives $1=1^2$. If the first $k$ odd terms sum to $k^2$, the next term is $2k+1$. Adding gives $k^2+2k+1=(k+1)^2$. Base and step establish all positive integer cases.

</details>

## Chapter C: Functions as machines and graphs

> **Mental model.** A function has an input contract and exactly one output for each allowed input. A graph records its input-output pairs. Composition connects machines; an inverse recovers an input only when the output contains enough information.

<a id="functions"></a>
### 13. Functions, domains, ranges and graphs

**Definition.** A function $f:D\to C$ assigns exactly one element $f(x)$ of its codomain $C$ to each $x$ in its domain $D$. Its range is $\{f(x):x\in D\}$, the outputs actually attained. Its graph is the set of pairs $(x,f(x))$.

**Why it exists / intuition.** A function is more than a formula: changing the domain changes the object. Distinct inputs may share an output. One input cannot have two different scalar outputs under a scalar-valued function.

```text
input x -> [apply f] -> output f(x)
graph: horizontal input, vertical output
```

**Worked example, by hand.** For $f(x)=x^2$ on $D=\{-2,-1,0,1,2\}$, the outputs are $4,1,0,1,4$, giving range $\{0,1,4\}$. Over all real inputs, the range instead contains every nonnegative real: squares cannot be negative, and an arbitrary nonnegative $y$ is attained at $x=\sqrt y$. The graph on the finite domain consists of separate points; joining them assumes an extension to intermediate inputs. Label both axes and their units before interpreting a plotted shape.

**In Python.** Item `functions`:

```python
import numpy as np
x = np.array([-2, -1, 0, 1, 2])
y = x**2
print(list(zip(x.tolist(), y.tolist())))
print(sorted(set(y.tolist())))
```

**[run here]**

```text
[(-2, 4), (-1, 1), (0, 0), (1, 1), (2, 4)]
[0, 1, 4]
```

**Common mistakes.**

- Confusing codomain with attained range.
- Reading $f(x)$ as $f$ multiplied by $x$.
- Assuming a sampled graph proves behavior between its samples.

**Where you will use this.** Chapter 2.10 losses as functions and Chapter 15 module contracts. Paper §3.2 defines attention as a function. [Lesson 008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md) includes additional coordinate practice.

**Exercises.**

1. ★ Find $f(0),f(2)$ for $f(x)=3x-4$.
2. ★ State the real domain of $1/x$.
3. ★★ Can a circle be the graph of a single real-valued $y=f(x)$ over its entire boundary?
4. ★★★ Prove the range of $x^2+2$ on $\mathbb R$ is $[2,\infty)$.

<details><summary>Solutions</summary>

1. Substitution gives $-4$ and $6-4=2$.
2. $\mathbb R\setminus\{0\}$ because division by zero is undefined.
3. No for a positive-radius circle: many horizontal coordinates have an upper and lower boundary point. Restricting to one semicircle can define a function.
4. Nonnegativity of squares gives outputs at least two. Conversely every $y\ge2$ is attained by $x=\sqrt{y-2}$. Both containment directions are needed to establish the exact range.

</details>

Layers turn one function's output into another's input. Order matters.

<a id="composition"></a>
### 14. Composition and inverse functions

**Definition.** $(g\circ f)(x)=g(f(x))$ is defined when $x$ belongs to $f$'s domain and $f(x)$ belongs to $g$'s. A function inverse $f^{-1}$ satisfies $f^{-1}(f(x))=x$ and $f(f^{-1}(y))=y$ on the corresponding domains and range.

**Why it exists / intuition.** Recovering an input requires a one-to-one function: equal outputs must imply equal inputs. A bijection is one-to-one and onto its stated codomain; it has an inverse there. Every injective function has an inverse on its range.

```text
x --f--> intermediate --g--> final
final --g inverse--> intermediate --f inverse--> x
```

**Worked example, by hand.** Let $f(x)=x+1$, $g(x)=2x$. At three, $g(f(3))=g(4)=8$, while $f(g(3))=f(6)=7$. For $h(x)=4x-8$, solve $y=4x-8$ by adding eight and dividing by four: $h^{-1}(y)=(y+8)/4$. At input five, $h(5)=12$ and $(12+8)/4=5$. Squaring on all reals is not invertible because opposite inputs collide; restricting to nonnegative inputs permits the principal square root.

**In Python.** Item `composition`:

```python
import numpy as np
f = lambda x: x + 1
g = lambda x: 2 * x
print(g(f(3)), f(g(3)))
x = np.array([-1., 0., 5.])
print(((4 * x - 8 + 8) / 4).tolist())
```

**[run here]**

```text
8 7
[-1.0, 0.0, 5.0]
```

**Common mistakes.**

- Applying the outside function first.
- Reading $f^{-1}(x)$ as $1/f(x)$.
- Ignoring an intermediate value outside the next domain.

**Where you will use this.** Chapters 2.10 and 15.8 layer composition; paper §3.1 stacks sublayers. [Lesson 008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md) supplies further exercises.

**Exercises.**

1. ★ Compose $f(x)=x-2$ then $g(x)=x^2$ at three.
2. ★ Invert $f(x)=2x+3$.
3. ★★ Find the domain of $\sqrt{x-2}$ as a composition.
4. ★★★ Prove $(g\circ f)^{-1}=f^{-1}\circ g^{-1}$ for bijections with matching domains.

<details><summary>Solutions</summary>

1. Subtract first: $f(3)=1$, then square to obtain one.
2. From $y=2x+3$, subtract three and divide by two: $f^{-1}(y)=(y-3)/2$.
3. The first stage outputs $x-2$; the root requires this to be nonnegative. Hence $x\ge2$.
4. Applying the proposed inverse to $g(f(x))$ gives $f^{-1}(g^{-1}(g(f(x))))=x$. Composing the other way gives $y$. Domain compatibility permits each step; the cancellation order reverses the forward order.

</details>

Some functions select a rule according to the input's region.

<a id="piecewise"></a>
### 15. Piecewise functions, ReLU and extrema

**Definition.** A piecewise function specifies rules on regions covering its domain, with consistent outputs wherever regions overlap. $\operatorname{ReLU}(x)=\max(0,x)$ equals zero for $x<0$ and $x$ for $x\ge0$. A maximum is an attained largest output; an argmax is an input attaining it.

**Why it exists / intuition.** A rule can change at a boundary while still assigning one output everywhere. ReLU clips negative values to zero. Learning-rate warmup and decay also switch rules. The winning input and winning value are different objects; ties can give several maximizing inputs.

```text
output
   |    /
   |   /
---+--/---- input
flat at zero for negative input
```

**Worked example, by hand.** Apply ReLU to $-2,0,3$, obtaining $0,0,3$. For scores $[1,4,4]$, the maximum is four, attained at mathematical positions two and three. NumPy's argmax returns the first maximizing zero-based position. This is a software tie convention rather than mathematical uniqueness. An unbounded domain can also have no maximum: the function $f(x)=x$ on the reals has none because any candidate is exceeded at a larger input.

**In Python.** Item `piecewise`:

```python
import numpy as np
x = np.array([-2, 0, 3])
print(np.maximum(0, x).tolist())
scores = np.array([1, 4, 4])
print(scores.max(), int(scores.argmax()))
print(np.flatnonzero(scores == scores.max()).tolist())
```

**[run here]**

```text
[0, 0, 3]
4 1
[1, 2]
```

**Common mistakes.**

- Leaving a boundary uncovered or assigning it conflicting outputs.
- Confusing max with argmax.
- Assuming a largest output exists on every domain.

**Where you will use this.** Chapter 15.4 and paper Eq. 2 use the rectified feed-forward map; Chapter 18.4 and paper Eq. 3 use schedule branches. [Lesson 008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md) introduces piecewise rules.

**Exercises.**

1. ★ Evaluate $\max(0,-5)$ and $\max(0,2)$.
2. ★ Give every argmax position of $[3,3,1]$, using one-based indexing.
3. ★★ Explain why ReLU has no inverse on all reals.
4. ★★★ Prove $\operatorname{ReLU}(cx)=c\operatorname{ReLU}(x)$ for $c\ge0$.

<details><summary>Solutions</summary>

1. The greater values are zero and two.
2. Positions one and two both attain maximum three.
3. All negative inputs and zero produce zero. An inverse could not choose the unique original input because there is no unique original input.
4. If $x\ge0$, both sides equal $cx$. If $x<0$ and $c>0$, both sides are zero. When $c=0$ both sides are zero regardless of $x$. These cases exhaust the hypothesis.

</details>

Straight lines describe constant rates and give our first precise notion of slope.

<a id="slopes"></a>
### 16. Linear functions, slopes and the first derivative

**Definition.** An affine scalar function is $f(x)=mx+b$; its slope between distinct inputs is $\Delta y/\Delta x$. In elementary usage this is often called linear, while linear algebra reserves “linear” for $b=0$. A derivative is the limiting difference quotient as the input increment approaches zero, when that limit exists.

**Why it exists / intuition.** Slope measures output change per input change, with corresponding units. A derivative extends that idea to a rate local to a point. We need no limiting machinery to find the derivative of an affine function because every nonzero increment gives the same quotient.

```text
(2,7) -> move right 3, rise 6 -> (5,13)
rate = rise / run = seconds per record
```

**Worked example, by hand.** The line through $(2,7)$ and $(5,13)$ has slope $(13-7)/(5-2)=6/3=2$. Substitute the first point: $7=2(2)+b$, so $b=3$. Thus $f(4)=2(4)+3=11$. Theorem: for any nonzero $h$, $[f(x+h)-f(x)]/h=[mx+mh+b-mx-b]/h=m$. Consequently the derivative is $m$. The calculation establishes a mathematical property of the fitted line, not that a measured process obeys it outside the observed range.

**In Python.** Item `slopes`:

```python
import numpy as np
m = (13 - 7) / (5 - 2)
b = 7 - m * 2
print(m, b, m * 4 + b)
h = np.array([1., 0.5, 0.25])
print(((2 * (4 + h) + 3 - (2 * 4 + 3)) / h).tolist())
```

**[run here]**

```text
2.0 3.0 11.0
[2.0, 2.0, 2.0]
```

**Common mistakes.**

- Reversing only one of the two coordinate differences.
- Giving a vertical line a finite slope.
- Treating interpolation or extrapolation as automatically validated prediction.

**Where you will use this.** Chapter 2.10 derivatives, Chapter 15.4 affine layers, and paper Eq. 3 linear warmup. [Lesson 008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md) discusses model validation more fully.

**Exercises.**

1. ★ Find slope through $(1,4),(3,10)$.
2. ★ Find its intercept and output at two.
3. ★★ Why is $f(20)$ extrapolation for those observations?
4. ★★★ Prove distinct horizontal coordinates determine a unique affine line.

<details><summary>Solutions</summary>

1. $(10-4)/(3-1)=6/2=3$.
2. $4=3(1)+b$ gives $b=1$; then $f(2)=7$.
3. Twenty lies outside the observed input interval. The formula can be evaluated, but its empirical reliability needs more evidence.
4. Subtracting $y_1=mx_1+b$ from $y_2=mx_2+b$ forces $m=(y_2-y_1)/(x_2-x_1)$. The denominator is nonzero. Then $b=y_1-mx_1$ is forced. Substitution verifies existence, completing uniqueness and existence.

</details>

Finding a line is a small system of equations. The same reasoning extends beyond graph fitting.

<a id="systems"></a>
### 17. Simultaneous equations

**Definition.** A system imposes multiple equations at once; a solution assigns values to all unknowns satisfying every equation. Elimination replaces one equation by itself plus a multiple of another retained equation.

**Why it exists / intuition.** Constraints intersect. Two equations can be independent, repeated, or contradictory; simply counting equations does not ensure a unique solution.

```text
crossing lines: one pair
same line: many pairs
parallel distinct lines: no pair
```

Theorem: the stated elimination operation preserves solutions. If $E_2$ is replaced by $E_2+cE_1$ while $E_1$ remains, subtracting $cE_1$ reconstructs $E_2$. Both transformations are valid, so neither loses nor adds solutions.

**Worked example, by hand.** Solve $x+y=7$ and $2x+y=11$. Subtract the first from the second, retaining the first: $x=4$ and $x+y=7$. Substitute to get $y=3$. Both checks are $4+3=7$ and $8+3=11$. By contrast $x+y=3$ together with $2x+2y=7$ yields $0=1$, so no pair works. Replacing seven by six gives $0=0$, leaving the first equation and infinitely many pairs $(t,3-t)$ for real $t$.

**In Python.** Item `systems`:

```python
import numpy as np
a = np.array([[1., 1.], [2., 1.]])  # (2, 2): equation coefficients
rhs = np.array([7., 11.])  # (2,): right sides
solution = np.linalg.solve(a, rhs)  # (2,): x, y
print(solution.tolist(), (a @ solution).tolist())
```

**[run here]**

```text
[4.0, 3.0] [7.0, 11.0]
```

**Common mistakes.**

- Checking only one equation.
- Adding equations and discarding both originals.
- Confusing unique algebraic determination with accurate measurement.

**Where you will use this.** Chapter 17.2 linear maps, rank and null spaces, and part 2's least squares; paper projection weights in §3.2.2 are a later matrix application, not this scalar solver. [Lesson 012](../prereq/lessons/02_algebra/012_simultaneous_equations.md) goes deeper into determinants, identifiability and sensitivity.

**Exercises.**

1. ★ Solve $x+y=9,x-y=3$.
2. ★ Classify $x-2y=4,3x-6y=12$.
3. ★★ Classify the preceding system with right side thirteen instead of twelve.
4. ★★★ Explain why replacing $x=1,y=2$ solely by $x+y=3$ is not equivalent.

<details><summary>Solutions</summary>

1. Add to get $2x=12$, so $x=6$. Then $y=3$; subtraction also checks.
2. The second repeats three times the first. All $(4+2t,t)$ with real $t$ work.
3. Subtract three times the first from the second: $0=1$. No solution exists.
4. Every original solution satisfies the sum, but $(0,3)$ satisfies the sum without satisfying either original. The implication is only one-way; information was discarded.

</details>

Expressions can be rewritten to expose coefficients, zeros, or efficient evaluation.

<a id="polynomials"></a>
### 18. Polynomials, factoring and domains

**Definition.** A polynomial in $x$ is a finite sum $\sum_{k=0}^n a_kx^k$ with constant coefficients and nonnegative integer exponents. Its degree, when nonzero, is the greatest exponent with nonzero coefficient. Factoring writes an expression as a product.

**Why it exists / intuition.** Expanded form shows coefficients; factored form shows zeros. A rational expression is a quotient of polynomials and retains the exclusions of its original denominator even after cancellation.

```text
expanded: x² - 9  <--> factored: (x - 3)(x + 3)
division by x - 3 requires x different from 3
```

**Worked example, by hand.** Distribute $(2x-3)(x+4)$ term by term: $2x^2+8x-3x-12=2x^2+5x-12$. At $x=3$ this is $18+15-12=21$; the factors give $(6-3)(3+4)=3(7)=21$. Meanwhile $(x^2-9)/(x-3)=x+3$ only for $x\ne3$. The shorter formula at three would have value six, but that does not repair the undefined original quotient.

Theorem: $(u-v)(u+v)=u^2-v^2$. Distribution gives $u^2+uv-vu-v^2$; the middle terms cancel. This is an identity for every real pair, not merely an equation true at a chosen pair.

**In Python.** Item `polynomials`:

```python
import numpy as np
x = 3
print((2 * x - 3) * (x + 4), 2 * x**2 + 5 * x - 12)
allowed = np.array([0., 1., 2., 4.])
print(((allowed**2 - 9) / (allowed - 3)).tolist())
```

**[run here]**

```text
21 21
[3.0, 4.0, 5.0, 7.0]
```

**Common mistakes.**

- Combining terms with different powers.
- Cancelling across addition.
- Restoring a removed denominator zero.

**Where you will use this.** Chapter 18.2 quadratic losses and Chapter 15 symbolic simplification. No separate polynomial equation is asserted by the paper; this supports its derived algebra. [Lesson 011](../prereq/lessons/02_algebra/011_polynomials_factoring_and_domains.md) treats rational expressions further.

**Exercises.**

1. ★ Give the degree of $-2x^3+4x-7$.
2. ★ Factor $x^2-7x+12$.
3. ★★ Solve $(x^2-4)/(x-2)=0$.
4. ★★★ Derive $(u+v)^2=u^2+2uv+v^2$ and explain the cross term.

<details><summary>Solutions</summary>

1. Three; the missing quadratic coefficient is zero.
2. $(x-3)(x-4)$ because the two constants sum to negative seven and multiply to twelve.
3. Exclude $x=2$ first. The numerator factors as $(x-2)(x+2)$, so only $x=-2$ is an allowed zero.
4. Multiply $(u+v)(u+v)$ to get $u^2+uv+vu+v^2$. Commutativity combines the two mixed products as $2uv$. Omitting them discards two contributions.

</details>

Completing the square reveals a quadratic's optimum without calculus.

<a id="quadratics"></a>
### 19. Quadratics and completing the square

**Definition.** A quadratic is $ax^2+bx+c$ with $a\ne0$. Completing the square rewrites it as $a(x-h)^2+k$, where $h=-b/(2a)$ and $k=c-b^2/(4a)$. The point $(h,k)$ is its vertex.

**Why it exists / intuition.** A centered square is nonnegative and vanishes at its center. Its coefficient tells us whether the graph opens upward or downward. The minimizer is an input; the minimum is an output.

```text
positive coefficient: bowl
vertex input h -> smallest output k
```

**Worked example, by hand.** Predict one number $\theta$ for observations two and six. Total squared error is
$$L(\theta)=(\theta-2)^2+(\theta-6)^2
=2\theta^2-16\theta+40
=2[(\theta-4)^2-16]+40
=2(\theta-4)^2+8.$$
Thus the minimum is eight at $\theta=4$. Residuals are two and negative two; their squares sum to eight even though their sum is zero. Dividing by the observation count changes the loss scale but preserves its minimizer.

Theorem: for $a>0$, vertex form has unique global minimum $k$ at $h$, because $a(x-h)^2\ge0$ with equality exactly there. For $a<0$, the same argument gives a maximum. This conclusion assumes the domain contains $h$.

**In Python.** Item `quadratics`:

```python
import numpy as np
theta = np.array([2, 3, 4, 5, 6])
loss = (theta - 2)**2 + (theta - 6)**2
print(loss.tolist())
print((2 * (theta - 4)**2 + 8).tolist())
print(int(theta[loss.argmin()]), int(loss.min()))
```

**[run here]**

```text
[16, 10, 8, 10, 16]
[16, 10, 8, 10, 16]
4 8
```

**Common mistakes.**

- Taking the square of the residual sum instead of summing squares.
- Ignoring a domain that excludes the vertex.
- Assuming all neural-network losses are globally quadratic.

**Where you will use this.** Chapter 18.2 loss surfaces and part 2's least squares; the paper's training objective is not this quadratic toy. Adapted from [lesson 013](../prereq/lessons/02_algebra/013_quadratics_and_completing_the_square.md).

**Exercises.**

1. ★ Complete the square in $x^2-10x+7$.
2. ★ Find its unrestricted minimum.
3. ★★ Minimize $(x-2)^2$ over $x\ge4$.
4. ★★★ Derive the quadratic formula, including the discriminant cases.

<details><summary>Solutions</summary>

1. Add and subtract twenty-five: $(x-5)^2-18$.
2. The square is zero at five, so the minimum is negative eighteen.
3. $x-2\ge2$, so the smallest square is four, attained at four. The unconstrained center is excluded.
4. Divide $ax^2+bx+c=0$ by $a\ne0$, then complete: $(x+b/(2a))^2=(b^2-4ac)/(4a^2)$. Write $\Delta=b^2-4ac$. Negative $\Delta$ gives no real roots, zero gives one distinct root, positive gives two. Taking both signs yields $x=(-b\pm\sqrt\Delta)/(2a)$. The principal denominator root is $2|a|$; the $\pm$ absorbs its sign in the final pair.

</details>

Squared error removes direction; absolute value does so while retaining the original units.

<a id="absolute"></a>
### 20. Absolute value and distance

**Definition.** For real $x$, $|x|=x$ if $x\ge0$ and $|x|=-x$ otherwise. The distance between real points $a,b$ is $|a-b|$.

**Why it exists / intuition.** Subtraction gives signed change; absolute value gives its size. An absolute tolerance $\varepsilon\ge0$ accepts an approximation $\hat x$ when $|\hat x-x|\le\varepsilon$. The hat marks an estimate here, not an exponent.

```text
-2 ●----------------● 3
signed change rightward: positive
endpoint distance: independent of direction
```

**Worked example, by hand.** Prediction negative two and observation three give signed error $-2-3=-5$, absolute error five, squared error twenty-five. For observations measured in seconds, these have units seconds, seconds, and seconds squared. A path from zero to two and back to one travels three units but ends one unit from its start. Distance between endpoints does not measure total traveled path.

Theorem, triangle inequality: $|u+v|\le|u|+|v|$. We have $-|u|\le u\le|u|$ and $-|v|\le v\le|v|$. Adding bounds gives $-(|u|+|v|)\le u+v\le|u|+|v|$, exactly the desired absolute-value bound. Setting $u=a-b,v=b-c$ gives the distance version.

**In Python.** Item `absolute`:

```python
import numpy as np
error = -2 - 3
print(error, abs(error), error**2)
path = np.array([0, 2, 1])
print(int(np.abs(np.diff(path)).sum()), abs(int(path[-1] - path[0])))
```

**[run here]**

```text
-5 5 25
3 1
```

**Common mistakes.**

- Calling a negative signed error a negative distance.
- Confusing $|a+b|$ with $|a|+|b|$.
- Using relative error with a zero reference denominator.

**Where you will use this.** Chapter 15.10 gradient-check tolerances and Chapter 17.8 norms. Paper Eq. 1's scalar scaling changes magnitudes; norms extend this next. [Lesson 003](../prereq/lessons/01_foundations/003_signed_numbers_and_order.md) introduces the number-line picture.

**Exercises.**

1. ★ Compute $|-4-6|$.
2. ★ Solve $|x|<3$.
3. ★★ Refute the triangle inequality for squared distance.
4. ★★★ Prove $||a|-|b||\le|a-b|$.

<details><summary>Solutions</summary>

1. Subtract to obtain negative ten, then take magnitude ten.
2. $-3<x<3$, or $(-3,3)$.
3. On points zero, one, two, squared endpoint distance is four, exceeding the two intermediate squared distances' sum $1+1=2$.
4. Triangle inequality gives $|a|\le|a-b|+|b|$, hence $|a|-|b|\le|a-b|$. Swapping the roles gives its negative bounded by the same quantity. Together these are the absolute-value inequality.

</details>

## Chapter D: Multiplicative change and indexed calculations

> **Mental model.** Exponentials turn additive steps into multiplicative changes; logarithms recover the exponent coordinate. Indices select values, sums accumulate them, and recurrences describe updates. Read the bounds before calculating.

<a id="exponentials"></a>
### 21. Exponentials, e and stable softmax

**Definition.** For fixed $b>0$, an exponential function is $b^x$, defined for rational exponents by positive roots and extended continuously to real exponents. The constant $e$ is $\lim_{n\to\infty}(1+1/n)^n$; $\exp(x)=e^x$. A limit means approaching a value arbitrarily closely, formalized in the calculus part.

**Why it exists / intuition.** Equal input increments multiply the output by a fixed factor. Exponentials therefore model repeated growth or decay. Softmax converts scores $z_i$ into positive weights $p_i=e^{z_i}/\sum_j e^{z_j}$ totaling one.

```text
additive input:         x -> x + h
multiplicative output: e^x -> e^x times e^h
```

The real-extension and exponential-law theorems are cited rather than proved here: continuity supplies $b^{u+v}=b^ub^v$ beyond integer inputs. [From docs: OpenStax, exponential functions](https://openstax.org/books/calculus-volume-1/pages/1-5-exponential-and-logarithmic-functions). A finite check of the defining sequence for $e$ is an approximation, not its limit proof.

**Worked example, by hand.** Scores zero and $\ln2$ exponentiate to one and two, so their weights are $1/3,2/3$. Adding a common thousand gives huge exponentials. Algebraically nothing changes: $e^{z_i-c}/\sum_j e^{z_j-c}$ cancels the common factor $e^{-c}$. Choosing $c=\max_jz_j$ makes every exponent nonpositive. This prevents overflow in these exponentials, although very negative differences can still underflow to zero.

**In Python.** Item `exponentials`:

```python
import numpy as np
z = np.array([0., np.log(2)]) + 1000
with np.errstate(over='ignore'):
    print(np.exp(z).tolist())
weights = np.exp(z - z.max())
print(np.round(weights / weights.sum(), 6).tolist())
print(f'{np.e:.6f}', f'{(1 + 1 / 10000)**10000:.6f}')
```

**[run here]**

```text
[inf, inf]
[0.333333, 0.666667]
2.718282 2.718146
```

**Common mistakes.**

- Calling any fast growth exponential.
- Treating floating-point infinity as an exact real exponential.
- Assuming shifting prevents every possible numerical error.

**Where you will use this.** Chapter 2.9 and paper Eq. 1 softmax; Chapter 16.3 stable logits. [Lesson 014](../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md) develops exponential domains and thresholds.

**Exercises.**

1. ★ List the first three values starting at eighty and halving, including the start.
2. ★ Explain why $e^x$ cannot be negative.
3. ★★ What happens to softmax if every score is equal?
4. ★★★ Prove softmax is invariant under a common finite shift in exact arithmetic.

<details><summary>Solutions</summary>

1. Eighty, forty, twenty: each is the previous multiplied by one half.
2. Positive-base real exponentials have positive range; finite floating underflow to zero is a representation effect.
3. Each numerator is the same positive value and the denominator contains one copy per score. With $n$ scores, every weight is $1/n$.
4. By the exponential addition law, $e^{z_i+c}=e^ce^{z_i}$. Factor $e^c$ from the denominator and cancel its positive value. This proves equality; overflow in a direct implementation can still prevent the computer from realizing it.

</details>

Logarithms reverse this exponent coordinate, so a product becomes easier to inspect as a sum.

<a id="logs"></a>
### 22. Logarithms, bases and scales

**Definition.** For $b>0,b\ne1,y>0$, $\log_b y$ is the unique real $x$ satisfying $b^x=y$. Natural log $\ln$ uses base $e$; $\log_2$ uses base two. This text uses unqualified $\log$ as natural log unless a base is stated.

**Why it exists / intuition.** A logarithm asks “which exponent?” rather than “how much divided by the base?” Equal spacing on a log axis represents equal ratios in the original quantity. A logarithm of a physical measurement should use a dimensionless ratio to a reference measurement.

```text
values:      1   2   4   8
log2 values: 0   1   2   3
```

Theorem: for positive $u,v$, $\log_b(uv)=\log_bu+\log_bv$. Write $u=b^r,v=b^s$. Their product is $b^{r+s}$, so inversion proves the identity. Division subtracts exponents. Taking logarithms of $y=b^x$ in another base gives $\log_b y=\ln y/\ln b$. The denominator is nonzero because $b\ne1$.

**Worked example, by hand.** Since $2^3=8$, $\log_2 8=3$. Since $2^{-2}=1/4$, $\log_2(1/4)=-2$. A count $100\,2^k$ reaches at least one thousand when $2^k\ge10$. Thus $k\ge\log_2 10$; among integers the first candidate is four. Direct checks give eight hundred at three and sixteen hundred at four, verifying the boundary without trusting rounded logs alone.

**In Python.** Item `logs`:

```python
import numpy as np
print(np.log2(8), np.log2(0.25))
threshold = np.log2(10)
k = int(np.ceil(threshold))
print(f'{threshold:.6f}', k, 100 * 2**(k - 1), 100 * 2**k)
print(f'{np.log(8) / np.log(2):.6f}')
```

**[run here]**

```text
3.0 -2.0
3.321928 4 800 1600
3.000000
```

**Common mistakes.**

- Applying real log to zero or a negative argument.
- Inventing $\log(u+v)=\log u+\log v$.
- Forgetting inequality reversal when dividing by $\ln b<0$ for decay.

**Where you will use this.** Chapter 16.7 bits and nats, Chapter 18 log plots; paper §6.2 reports per-wordpiece perplexity, the exponential of an average log loss. [Lesson 014](../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md) adds logarithmic equations and domains.

**Exercises.**

1. ★ Evaluate $\log_2 32$ and $\log_{10}0.01$.
2. ★ Refute the proposed log-of-sum rule.
3. ★★ Solve $\log_2(x-1)+\log_2(x+1)=3$.
4. ★★★ Derive $\ln(u^t)=t\ln u$ for $u>0$.

<details><summary>Solutions</summary>

1. Five and negative two, since the corresponding powers are thirty-two and one hundredth.
2. Use $u=v=1$: $\ln2>0$ but $\ln1+\ln1=0$.
3. Original domains require $x>1$. Combine to obtain $\log_2(x^2-1)=3$, so $x^2=9$. Only positive three survives the domain restriction.
4. Put $r=\ln u$, so $u=e^r$. Then $u^t=e^{rt}$ by the positive-base exponent law, and applying the inverse $\ln$ gives $rt=t\ln u$.

</details>

The logarithm explains the algebra of language-model loss before probability theory supplies its statistical meaning.

<a id="logloss"></a>
### 23. Log-probabilities, bits and loss

**Definition.** For a probability $p$ with $0<p\le1$, negative log loss is $-\ln p$ in nats or $-\log_2p$ in bits. A probability here is a nonnegative weight in a collection totaling one; the probability part develops events and conditioning.

**Why it exists / intuition.** Multiplying many factors below one rapidly makes a tiny product. Logs represent it as a sum. A likely observed outcome gets a smaller penalty because $\ln$ is increasing. This algebra explains the objective transformation; it does not assert that arbitrary probability factors may be multiplied without a probability model.

```text
sequence probability: p1 times p2 times ...
negative log:         loss1 plus loss2 plus ...
```

Theorem: maximizing a positive likelihood $L(\theta)$ is equivalent to minimizing $-\ln L(\theta)$ over the same allowed parameters, if extrema are attained. The increasing logarithm preserves ordering; the minus sign reverses it. Multiplying by a positive averaging constant also preserves minimizers.

**Worked example, by hand.** Conditional factors $1/2$ and $1/4$ yield sequence likelihood $1/8$. In bits, the losses are one and two, summing to three, equal to $-\log_2(1/8)$. In nats the sum is $3\ln2$. Mean token loss divides by two. A zero probability for the observed event has infinite negative log loss as a limit; it is not an ordinary evaluation of $\ln0$. Chapter 16 explains why conditional factors give the sequence likelihood.

**In Python.** Item `logloss`:

```python
import numpy as np
p = np.array([0.5, 0.25])
print(float(p.prod()), (-np.log2(p)).tolist())
print(float(-np.log2(p.prod())))
print(f'{-np.log(p).sum():.6f}', f'{-np.log(p).mean():.6f}')
```

**[run here]**

```text
0.125 [1.0, 2.0]
3.0
2.079442 1.039721
```

**Common mistakes.**

- Confusing a logit with a normalized log-probability.
- Mixing bits and nats without a base conversion.
- Multiplying marginal probabilities without checking the model's dependence assumptions.

**Where you will use this.** Chapters 2.12 and 16.4–16.7; paper §6.1's beam search uses the length penalty of its reference [38], which normalizes a summed log probability (the paper does not print the formula). [Lesson 014](../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md) supplies the log algebra; probability foundations supplies the statistical justification.

**Exercises.**

1. ★ Find bit loss at $p=1/8$.
2. ★ Find loss at $p=1$.
3. ★★ Convert a loss of three bits to nats exactly.
4. ★★★ Derive the average negative log likelihood for positive factors $p_1,\ldots,p_n$.

<details><summary>Solutions</summary>

1. Since $1/8=2^{-3}$, its log is negative three and loss is three.
2. Zero in either base, since any valid base to exponent zero equals one.
3. Change of base gives $3\ln2$ nats.
4. Repeated application of the product log law gives $\ln\prod_i p_i=\sum_i\ln p_i$. Negate and divide by positive $n$ to obtain $-(1/n)\sum_i\ln p_i$. The positivity restriction ensures every log exists; the average requires $n>0$.

</details>

Long formulas need indexed notation so their repeated operations remain legible.

<a id="notation"></a>
### 24. Indices, sums, products and reading Eq. 1

**Definition.** A subscript selects a labeled component: $x_i$ means the value at index $i$. $\sum_{i=a}^b x_i$ adds and $\prod_{i=a}^b x_i$ multiplies terms at every integer index from $a$ through $b$, inclusive. Empty sums equal zero; empty products equal one.

**Why it exists / intuition.** An index is local to its sum; renaming it consistently changes nothing. A free index remains in the answer. Superscripts can mean powers, layer labels, or transpose; definitions decide. In $K^\top$, the superscript means interchange rows and columns, not raise entries to a power.

```text
sum i=1..3 x_i -> x_1 + x_2 + x_3
matrix score (i,j) -> compare query row i with key row j
```

**Worked example, by hand.** With values $2,3,4$, the sum is $2+3+4=9$ and product $2(3)(4)=24$. Paper Eq. 1 is
$$\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}(QK^\top/\sqrt{d_k})V.$$
Read: compare every query row with each key row by multiplying corresponding entries and adding; divide each score by the positive square root of the key width; apply softmax across the keys; use those weights to average value rows. For one scalar query $q=1$, scalar keys zero and one, and scalar values two and four ($d_k=1$, so the scale divides by one), scores are zero and one, weights are $1/(1+e)$ and $e/(1+e)$, and output is $(2+4e)/(1+e)$. Part 2 develops the matrix multiplication hidden in this notation.

**In Python.** Item `notation`:

```python
import numpy as np
x = np.array([2, 3, 4])
print(int(x.sum()), int(x.prod()))
scores = np.array([0., 1.])
weights = np.exp(scores) / np.exp(scores).sum()
print(np.round(weights, 6).tolist())
print(f'{(weights * np.array([2., 4.])).sum():.6f}')
```

**[run here]**

```text
9 24
[0.268941, 0.731059]
3.462117
```

**Common mistakes.**

- Reading a subscript as multiplication.
- Mixing one-based mathematical labels with zero-based Python positions.
- Taking a changing indexed factor outside a sum.

**Where you will use this.** Chapter 2.13, Chapter 8.1 and paper §3.2.1 Eq. 1. [Notation reference](../prereq/references/NOTATION.md) and [lesson 015](../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md) are the source.

**Exercises.**

1. ★ Expand $\sum_{k=2}^4 k$.
2. ★ Expand $\prod_{k=1}^3(k+1)$.
3. ★★ Explain why $\sum_i a_ix_i$ generally differs from $a_j\sum_i x_i$.
4. ★★★ Prove $\sum_{i=1}^n(cu_i+v_i)=c\sum_{i=1}^nu_i+\sum_{i=1}^nv_i$ for constant $c$.

<details><summary>Solutions</summary>

1. $2+3+4=9$; both endpoints are included.
2. $2(3)(4)=24$.
3. The first permits different coefficients at each index. The second uses one chosen coefficient for every term; equality is not guaranteed.
4. Expand the finite sum. Distribute each $c$ and regroup all $cu_i$ terms and all $v_i$ terms. Factor the common constant from the first group. Associativity and distributivity of exact real arithmetic justify each step.

</details>

Summation becomes especially useful when the terms follow a simple pattern.

<a id="series"></a>
### 25. Sequences, finite sums and geometric convergence

**Definition.** A sequence assigns a value to each ordered integer index. An arithmetic sequence has constant difference; a geometric sequence has constant multiplier $r$. An infinite series is the limit of its finite partial sums when that finite limit exists.

**Why it exists / intuition.** A term and a running total are different objects. An infinite sum does not require completing infinitely many additions; it specifies a limit and can come with an exact truncation error.

```text
terms:         1, 1/2, 1/4, 1/8, ...
partial sums:  1, 3/2, 7/4, 15/8, ... approaching 2
```

Theorem: for integer $n\ge1$ and $r\ne1$,
$$G_n=1+r+\cdots+r^{n-1}=\frac{1-r^n}{1-r}.$$
Multiply by $r$ and subtract: all interior terms cancel, leaving $(1-r)G_n=1-r^n$. For $r=1$, the sum is $n$. The empty sum is zero.

For $|r|<1$, $r^n\to0$. To justify this, if $0<|r|<1$, write $1/|r|=1+h$, $h>0$. Induction on the binomial multiplication gives $(1+h)^n\ge1+nh$, hence $|r|^n\le1/(1+nh)\to0$. The zero ratio is immediate. Thus the infinite sum is $1/(1-r)$ and the tail after $n$ terms is $r^n/(1-r)$.

**Worked example, by hand.** For four terms with $r=1/2$, the sum is $1+1/2+1/4+1/8=15/8$. The limit is two and tail is $2-15/8=1/8$. For arithmetic terms three, five, seven, nine, pairing first with last gives average six and four terms total twenty-four.

**In Python.** Item `series`:

```python
from fractions import Fraction
import numpy as np
r = Fraction(1, 2)
s = sum(r**k for k in range(4))
print(s, 2 - s, (1 - r**4) / (1 - r))
print(int(np.array([3, 5, 7, 9]).sum()))
```

**[run here]**

```text
15/8 1/8 15/8
24
```

The question was whether a finite geometric sum can reach its limit. The exact tail `1/8` answers no here, and the theorem extends that to every finite $n$. How a *float* sum behaves once the tail drops below its spacing is measured in the 🔬 block.

**Common mistakes.**

- Counting $n+1$ terms from zero through $n-1$.
- Substituting $r=1$ into a zero denominator.
- Using a convergent-series formula when $|r|\ge1$ and terms do not vanish.

**Where you will use this.** Chapter 18.3 Adam bias correction; paper §5.3 names Adam. [Lesson 015](../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md) is the main source.

**Exercises.**

1. ★ Sum the first six terms starting three and doubling.
2. ★ Find the next unadded term.
3. ★★ Find the tail after three terms for $r=1/3$, starting at one.
4. ★★★ Derive the sum of $n$ arithmetic terms starting at $a$ with difference $d$.

<details><summary>Solutions</summary>

1. $3(2^6-1)/(2-1)=189$.
2. The first term has index zero, so the next has index six: $3(2^6)=192$.
3. The tail is $(1/3)^3/(1-1/3)=(1/27)/(2/3)=1/18$.
4. Write the sum forward and backward. Each paired position totals $2a+(n-1)d$, and there are $n$ such pairs across the two copies. Divide by two: $n[2a+(n-1)d]/2$. The empty case has sum zero directly.

</details>

A recurrence describes the process that produces a sequence rather than giving each term directly.

<a id="recurrences"></a>
### 26. Recurrences, fixed points and schedules

**Definition.** A recurrence defines a term using earlier terms, together with initial conditions. A fixed point $x_*$ of an update $F$ satisfies $F(x_*)=x_*$. For $x_{t+1}=rx_t+b$ and $r\ne1$, the fixed point is $b/(1-r)$.

**Why it exists / intuition.** Recurrent hidden states and optimizer buffers carry information forward. The update alone does not determine a trajectory; initialization matters. Having a fixed point does not imply nearby trajectories approach it.

```text
initial state -> update -> state -> update -> state
distance from fixed point multiplies by r each step
```

**Worked example, by hand.** Start $x_0=0$ with $x_{t+1}=x_t/2+2$. Then $x_1=2$, $x_2=3$, $x_3=7/2$. Solving $x_*=x_*/2+2$ gives four. Subtracting this identity from the recurrence yields $x_{t+1}-4=(x_t-4)/2$, so each step halves the remaining distance.

Theorem: $x_t-x_*=r^t(x_0-x_*)$ for nonzero $r$, proved by base $t=0$ and one substitution for the induction step. For $r=0$, the first update reaches $b$ directly. Thus $|r|<1$ attracts; $|r|>1$ expands any nonzero deviation.

Paper Eq. 3 is a different indexed rule:
$$\eta(s)=d_{\text{model}}^{-1/2}
\min(s^{-1/2},s\,w^{-3/2}),\quad s,w>0.$$
Here $s$ is step, $w$ warmup length and $d_{\text{model}}$ width; the run below uses toy values $d_{\text{model}}=w=4$. At $s=w$ the branches agree. Before it the second branch grows linearly; afterward the first decays. This is not geometric decay.

**In Python.** Item `recurrences`:

```python
from fractions import Fraction
import numpy as np
x, states = Fraction(0), [Fraction(0)]
for _ in range(3):
    x = x / 2 + 2
    states.append(x)
print([str(v) for v in states])
s = np.array([1., 4., 16.])
print((4**-0.5 * np.minimum(s**-0.5, s * 4**-1.5)).tolist())
```

**[run here]**

```text
['0', '2', '3', '7/2']
[0.0625, 0.25, 0.125]
```

**Common mistakes.**

- Omitting the initial condition.
- Updating a variable before using its old value.
- Calling every decay schedule geometric.

**Where you will use this.** Chapter 18.3 optimizer buffers, Chapter 5 recurrent state, and paper §5.3 Eq. 3. [Lesson 015](../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md) develops unrolled recurrences further.

**Exercises.**

1. ★ Find the fixed point of $x_{t+1}=2x_t+1$.
2. ★ Starting at one, compute two updates.
3. ★★ Does this trajectory approach its fixed point?
4. ★★★ Derive $x_t=r^tx_0+b\sum_{k=0}^{t-1}r^k$ for positive $t$.

<details><summary>Solutions</summary>

1. $x_*=2x_*+1$ gives $x_*=-1$.
2. $x_1=3$, then $x_2=7$.
3. No. The deviation from negative one starts at two and doubles each time.
4. For $t=1$ the formula is the update. If it holds at $t$, multiply by $r$ and add $b$: the powers in the sum shift from indices zero through $t-1$ to one through $t$, while the new $b$ supplies index zero. This is the formula at $t+1$. Handle $t=0$ directly as the initial condition.

</details>

## Chapter E: Counting, geometry and rotations

> **Mental model.** Counting asks which arrangements are distinct. Geometry separates location, direction, and size. A rotation changes direction while preserving distance. Algorithmic growth counts work as input size changes, rather than predicting seconds without a machine model.

<a id="counting"></a>
### 27. Counting, factorials and combinations

**Definition.** For nonnegative integer $n$, $n!$ is the product of positive integers through $n$, with $0!=1$. For $0\le k\le n$, the binomial coefficient $\binom nk=n!/[k!(n-k)!]$ counts unordered $k$-element subsets of $n$ distinct objects.

**Why it exists / intuition.** Specify whether order matters and whether repetition is allowed before choosing a formula. A token sequence preserves order and permits repeated tokens, unlike a subset.

```text
two positions, alphabet {A,B}:
AA  AB  BA  BB
AB and BA differ as sequences, but describe the same two-element subset
```

Theorem, product rule: if every first choice admits exactly $b$ second choices and there are $a$ first choices, there are $ab$ ordered outcomes. The branches form $a$ disjoint groups of $b$. Repetition across $L$ positions over $V>0$ symbols therefore gives $V^L$ sequences. Without repetition, ordered choices give $n!/(n-k)!$. Each unordered subset occurs in exactly $k!$ orders, proving the binomial coefficient formula.

**Worked example, by hand.** From five people choose a chair then secretary: $5(4)=20$ choices. A two-person committee has no roles, so divide by the two orders of each pair to obtain ten. Three-token sequences from a two-token vocabulary have $2(2)(2)=8$ possibilities. This counts formal strings, not equally probable natural-language outcomes.

**In Python.** Item `counting`:

```python
import math
import numpy as np
from itertools import product
print(math.factorial(5), math.perm(5, 2), math.comb(5, 2))
print(len(list(product('AB', repeat=3))))
print(int(np.sum([math.comb(5, k) for k in range(6)])))
```

**[run here]**

```text
120 20 10
8
32
```

**Common mistakes.**

- Using $n^k$ for a subset selection.
- Treating counted outcomes as automatically equally probable.
- Applying factorial formulas with negative arguments.

**Where you will use this.** Chapter 16 sequence spaces, Chapter 8 parameter and pair counts, paper Table 1 complexity. [Lesson 019](../prereq/lessons/02_algebra/019_counting_and_combinatorics.md) adds repeated objects, complements and labeled splits.

**Exercises.**

1. ★ Count length-four strings over three symbols.
2. ★ Count two-element subsets of five objects.
3. ★★ Count distinct arrangements of AABB.
4. ★★★ Prove the binomial theorem $(a+b)^n=\sum_{k=0}^n\binom nk a^{n-k}b^k$.

<details><summary>Solutions</summary>

1. $3^4=81$, allowing repetition and distinguishing position.
2. $\binom52=5(4)/2=10$.
3. Temporarily label identical letters, yielding $4!$ arrangements. Each displayed arrangement has $2!2!$ label orders, so $24/4=6$ remain.
4. For $n\ge1$, expand the product of $n$ copies of $(a+b)$. Choosing $b$ in exactly $k$ factors gives $a^{n-k}b^k$, and the chosen positions form one of $\binom nk$ subsets. Sum over all disjoint values of $k$. At $n=0$ both sides denote the constant polynomial one, including zero-base constant factors by polynomial convention.

</details>

Counting square cells explains area scaling; geometry explains why lengths combine through squares.

<a id="geometry"></a>
### 28. Geometry, similarity and Pythagoras

**Definition.** Similar figures have corresponding lengths multiplied by a common positive scale factor. In perpendicular Cartesian coordinates with common units, Euclidean distance between points is the nonnegative length of their displacement.

**Why it exists / intuition.** A point is a location; a displacement is a directed difference; a distance is its size. Scaling a rectangle multiplies both independent sides, so area scales as the square of the length factor.

```text
           * Q (2,6)
           | 4
           |
P (-1,2) *-+ (2,2)
           3 horizontal units from P to the corner
legs have magnitudes 3 and 4; diagonal has length 5
```

Theorem, Pythagoras: a right triangle with legs $a,b$ and hypotenuse $c$ satisfies $a^2+b^2=c^2$. Arrange four copies in an outer square of side $a+b$, with the hypotenuses bounding a central square. Adjacent acute angles add to a right angle, so the central figure is indeed a square. Its area plus the triangles' areas equals the outer area: $c^2+4ab/2=(a+b)^2$. Expanding and cancelling $2ab$ proves the result. This uses elementary Euclidean angle and area rules.

**Worked example, by hand.** From $P=(-1,2)$ to $Q=(2,6)$, displacement is $(2-(-1),6-2)=(3,4)$. Squared length is $9+16=25$ and length is five. The midpoint is $((-1+2)/2,(2+6)/2)=(1/2,4)$. A circle centered at $P$ through $Q$ has equation $(x+1)^2+(y-2)^2=25$. Mixing meters and seconds in these coordinates would require an explicit rescaling model.

**In Python.** Item `geometry`:

```python
import numpy as np
p, q = np.array([-1, 2]), np.array([2, 6])
delta = q - p
print(delta.tolist(), int((delta**2).sum()))
print(float(np.sqrt((delta**2).sum())), ((p + q) / 2).tolist())
```

**[run here]**

```text
[3, 4] 25
5.0 [0.5, 4.0]
```

**Common mistakes.**

- Applying Pythagoras without perpendicular legs.
- Confusing squared distance with distance and its units.
- Combining differently scaled features without specifying the comparison rule.

**Where you will use this.** Chapter 2.3 lengths and Chapter 17.8 norms; paper Eq. 1 uses dot products, whose geometry is developed in part 2. [Lesson 016](../prereq/lessons/02_algebra/016_geometry_distance_and_similarity.md) gives a detailed square construction.

**Exercises.**

1. ★ Find the other leg with hypotenuse ten and leg six.
2. ★ State the area multiplier under a threefold enlargement.
3. ★★ Find the distance between $(-2,1)$ and $(4,9)$.
4. ★★★ Derive the three-coordinate distance formula from two uses of Pythagoras.

<details><summary>Solutions</summary>

1. $\sqrt{10^2-6^2}=\sqrt{64}=8$, choosing the positive length.
2. $(3a)(3b)=9ab$, a factor nine.
3. Differences are six and eight, so distance is $\sqrt{36+64}=10$.
4. First combine perpendicular horizontal components $u,v$ into length $\sqrt{u^2+v^2}$. The third perpendicular component $w$ gives length $\sqrt{(\sqrt{u^2+v^2})^2+w^2}=\sqrt{u^2+v^2+w^2}$. All coordinates must share compatible units.

</details>

A circle supplies a coordinate description of direction through sine and cosine.

<a id="trigonometry"></a>
### 29. Radians, sine, cosine and periodicity

**Definition.** The radian measure of a turn is signed arc length divided by radius. On the unit circle, the point reached from $(1,0)$ after angle $\theta$ is $(\cos\theta,\sin\theta)$. Counterclockwise turns are positive; $\pi$ is circumference divided by diameter.

**Why it exists / intuition.** Sine and cosine are rotation coordinates, not arbitrary calculator buttons. A full turn is $2\pi$ radians, so both coordinates repeat after adding $2\pi$. Right-triangle ratios are the acute-angle portion of the same construction.

```text
           (0,1)
             |
(-1,0) ------+------ (1,0) starting point
             |
           (0,-1)
```

Theorem: $\cos^2\theta+\sin^2\theta=1$, since the chosen point lies on the unit circle. Reflection gives $\cos(-\theta)=\cos\theta$ and $\sin(-\theta)=-\sin\theta$. The notation $\sin^2\theta$ means $(\sin\theta)^2$.

**Worked example, by hand.** Bisect an equilateral triangle of side two. Its right triangle has hypotenuse two, short leg one, and other leg $\sqrt{4-1}=\sqrt3$. At angle $\pi/6$, sine is $1/2$ and cosine $\sqrt3/2$. Convert thirty degrees by multiplying by $\pi/180$, obtaining $\pi/6$. Tangent is the ratio $\sin\theta/\cos\theta$, defined only where cosine is nonzero. Arcsine selects an angle in $[-\pi/2,\pi/2]$ and therefore does not list every solution to a sine equation.

**In Python.** Item `trigonometry`:

```python
import numpy as np
theta = np.pi / 6
print(f'{theta:.6f}', f'{np.sin(theta):.6f}', f'{np.cos(theta):.6f}')
print(f'{np.sin(theta)**2 + np.cos(theta)**2:.6f}')
print(f'{np.arcsin(0.5):.6f}', f'{np.sin(np.pi):.18f}')
```

**[run here]**

```text
0.523599 0.500000 0.866025
1.000000
0.523599 0.000000000000000122
```

**Common mistakes.**

- Passing degrees to a radians API.
- Reading inverse sine as reciprocal sine.
- Treating the approximate sine of floating-point $\pi$ as an exact symbolic zero.

**Where you will use this.** Chapter 8.7 and paper §3.5 positional encodings. [Lesson 017](../prereq/lessons/02_algebra/017_trigonometry_and_radians.md) additionally develops tangent and inverse trigonometric domains.

**Exercises.**

1. ★ Convert a quarter turn to radians.
2. ★ Solve $\sin\theta=1/2$ on $[0,2\pi)$.
3. ★★ Find amplitude and period of $3\sin(2t)+1$.
4. ★★★ Prove $(r\cos\theta,r\sin\theta)$ has length $|r|$.

<details><summary>Solutions</summary>

1. One quarter of $2\pi$ is $\pi/2$.
2. Angles $\pi/6$ and $5\pi/6$ have that height. All real solutions add integer multiples of $2\pi$ to either.
3. Amplitude is three. A period $T>0$ satisfies $2T=2\pi$, so $T=\pi$. The center is one and the range is $[-2,4]$.
4. Squared length is $r^2(\cos^2\theta+\sin^2\theta)=r^2$. Taking the nonnegative root gives $|r|$, not $r$ when $r$ is negative.

</details>

Positional encodings exploit what happens when angles are added.

<a id="rotations"></a>
### 30. Angle addition and positional encodings

**Definition.** Rotation by $\alpha$ sends coordinates $(x,y)$ to $(x\cos\alpha-y\sin\alpha,\ x\sin\alpha+y\cos\alpha)$. Angular frequency $\omega$ specifies angle change per unit position or time; the phase is the starting angle.

**Why it exists / intuition.** A rotation sends the horizontal unit direction to $(\cos\alpha,\sin\alpha)$ and the vertical unit direction to $(-\sin\alpha,\cos\alpha)$. Combining $x$ and $y$ copies gives the formula. In Euclidean coordinates a rotation preserves directed addition and scaling; this geometric property becomes linearity in part 2.

```text
angle beta -> rotate by alpha -> angle alpha + beta
same radius, new coordinates
```

Theorem, angle addition:
$$\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta,$$
$$\sin(\alpha+\beta)=\sin\alpha\cos\beta+\cos\alpha\sin\beta.$$
Apply the rotation rule to $(\cos\beta,\sin\beta)$; the resulting direction is $\alpha+\beta$, so its coordinates prove both identities.

**Worked example, by hand.** A quarter turn has cosine zero and sine one, sending $(3,4)$ to $(-4,3)$. Its squared length remains twenty-five. In the paper's order $(\sin(\omega p),\cos(\omega p))$, a position shift $k$ yields
$$\sin(\omega(p+k))=\sin(\omega p)\cos(\omega k)+\cos(\omega p)\sin(\omega k).$$
The cosine component similarly uses cosine minus the sine cross term. The coefficients depend on $k$ and frequency, not on $p$. Paper §3.5 chooses $\omega_i=10000^{-2i/d_{\text{model}}}$; different component pairs therefore rotate at different rates.

**In Python.** Item `rotations`:

```python
import numpy as np
x, y = 3, 4
print(-y, x, (-y)**2 + x**2)
p, k, omega = 2., 3., 0.1
direct = np.sin(omega * (p + k))
shifted = np.sin(omega * p) * np.cos(omega * k) + np.cos(omega * p) * np.sin(omega * k)
print(f'{direct:.9f}', f'{shifted:.9f}')
```

**[run here]**

```text
-4 3 25
0.479425539 0.479425539
```

**Common mistakes.**

- Swapping sine/cosine coordinate order without changing the rotation formula.
- Adding sine values instead of using angle addition.
- Treating the positional representation identity as a guarantee of learned extrapolation.

**Where you will use this.** Chapter 8.7, Chapter 15.3, paper §3.5. [Lesson 017](../prereq/lessons/02_algebra/017_trigonometry_and_radians.md) gives additional wave examples.

**Exercises.**

1. ★ Rotate $(1,0)$ by a quarter turn.
2. ★ Give the new coordinates after a half turn.
3. ★★ Derive $\sin(2\theta)=2\sin\theta\cos\theta$.
4. ★★★ Prove the rotation formula preserves $x^2+y^2$ by expansion.

<details><summary>Solutions</summary>

1. $(0,1)$ by the coordinate definition.
2. Both directions negate, so $(x,y)$ becomes $(-x,-y)$.
3. Substitute $\alpha=\beta=\theta$ into the sine addition identity and combine the identical terms.
4. Write $c=\cos\alpha,s=\sin\alpha$. Then $(xc-ys)^2+(xs+yc)^2=x^2(c^2+s^2)+y^2(s^2+c^2)$ because the mixed terms cancel. The unit-circle identity makes this $x^2+y^2$.

</details>

Complex multiplication packages the same rotation into a single arithmetic operation.

<a id="complex"></a>
### 31. Complex numbers, Euler's formula and RoPE

**Definition.** A complex number is $z=a+bi$ with real $a,b$ and $i^2=-1$. Its conjugate is $\bar z=a-bi$ and magnitude $|z|=\sqrt{a^2+b^2}$. Pair multiplication is $(a,b)(c,d)=(ac-bd,ad+bc)$.

**Why it exists / intuition.** Addition combines coordinate displacements; multiplication combines scale and direction. Imaginary is a historical name, not a claim that the represented geometry is unreal.

```text
a + bi <-> point (a,b)
multiply by i: (a,b) -> (-b,a), a quarter turn
```

Theorem: multiplication by $\cos\theta+i\sin\theta$ rotates without changing magnitude. Distribute $a+bi$ through it; the resulting real and imaginary coefficients are exactly item 30's rotation formula. Euler's theorem writes this unit complex number as $e^{i\theta}$. Its proof from convergent power series belongs to analysis; the rotation calculations here need only the trigonometric identities. [From docs: NIST DLMF, exponential and trigonometric relation](https://dlmf.nist.gov/4.2.E24).

**Worked example, by hand.** For $z=3+4i$, $iz=3i+4i^2=-4+3i$. Also $z\bar z=(3+4i)(3-4i)=9+16=25$, so both magnitudes are five. Division by a nonzero complex number multiplies by its conjugate and divides by squared magnitude. Thus $(3+2i)/(1-i)=(3+2i)(1+i)/2=(1+5i)/2$.

For RoPE, rotate query $q$ at position $m$ and key $k$ at position $n$. Their real-coordinate dot product equals $\operatorname{Re}(q\bar k)$ before rotation and $\operatorname{Re}(q\bar k e^{i(m-n)\theta})$ afterward. Conjugating the key reverses its angle, so relative position appears. RoPE is a later method, not the original paper's additive encoding.

**In Python.** Item `complex`:

```python
import numpy as np
z = 3 + 4j
print(1j * z, z * z.conjugate(), abs(z))
print((3 + 2j) / (1 - 1j))
theta = np.pi / 2
rotated = z * np.exp(1j * theta)
print(f'{rotated.real:.6f}', f'{rotated.imag:.6f}')
```

**[run here]**

```text
(-4+3j) (25+0j) 5.0
(0.5+2.5j)
-4.000000 3.000000
```

**Common mistakes.**

- Confusing $z^2$ with $|z|^2$.
- Omitting conjugation from a complex expression intended to represent a real dot product.
- Using ordinary real greater-than ordering on complex numbers.

**Where you will use this.** Chapter 17.4 RoPE and Chapter 12 modern architectures; compare paper §3.5 rather than attributing RoPE to Eq. 1. [Lesson 018](../prereq/lessons/02_algebra/018_complex_numbers_and_rotations.md) goes deeper into branches and complex roots.

**Exercises.**

1. ★ Compute $(1+2i)(3-i)$.
2. ★ Give both roots of $z^2=-4$.
3. ★★ Explain why $\operatorname{Re}((a+bi)(c-di))=ac+bd$.
4. ★★★ Prove $|zw|=|z||w|$ by expanding coordinates.

<details><summary>Solutions</summary>

1. $3-i+6i-2i^2=5+5i$.
2. $2i$ and $-2i$ both square to negative four; a principal square-root function selects one.
3. Distribution gives $(ac+bd)+i(bc-ad)$. Taking the real coefficient leaves the real-coordinate dot product.
4. Squared magnitude is $(ac-bd)^2+(ad+bc)^2$. Mixed terms cancel, leaving $(a^2+b^2)(c^2+d^2)=|z|^2|w|^2$. All magnitudes are nonnegative, so taking principal roots proves the result.

</details>

We finish by separating growth of mathematical work from timing a particular implementation.

<a id="growth"></a>
### 32. Algorithmic growth and attention's quadratic cost

**Definition.** For eventually nonnegative $T(n)$ and positive $g(n)$, $T(n)=O(g(n))$ means there exist constants $C>0,n_0$ such that $T(n)\le Cg(n)$ for every integer $n\ge n_0$. $\Omega$ gives a corresponding positive lower bound; $\Theta$ means both bounds hold.

**Why it exists / intuition.** The constants are fixed independently of $n$. This expresses eventual scaling of a stated resource, not an exact count or elapsed time. A function graph plots input-output pairs; a dependency graph instead has nodes for values or operations and directed edges for dependencies. These meanings of “graph” differ.

```text
one visit per token: n
one visit per ordered token pair: n × n
all vocabulary strings: V × V × ... × V = V^L
```

**Worked example, by hand.** With four tokens, full attention has four query rows and four key columns, hence sixteen scores including self-pairs. At eight tokens there are sixty-four. Causal attention permits one, two, three, then four keys, totaling ten for four tokens. Its general allowed-pair count is $n(n+1)/2$, still quadratic. A length-$d_k$ dot product uses $d_k$ multiplications and $d_k-1$ additions under this counting convention; treating a multiply-add as two operations gives approximately $2d_k$ operations per pair. Value aggregation and projections add further work.

Theorem: $3n^2+2n+7=\Theta(n^2)$ for $n\ge1$. Since $n\le n^2$ and $1\le n^2$, it lies between $3n^2$ and $12n^2$, providing explicit constants. Dense attention's pair work scales quadratically when widths and head counts are held fixed. A memory-saving implementation can change stored arrays without changing the mathematical pair count.

**In Python.** Item `growth`:

```python
import numpy as np
n = np.array([4, 8])
print((n**2).tolist(), (n * (n + 1) // 2).tolist())
print([sum(1 for i in range(k) for j in range(k)) for k in n])
print((3 * n**2 + 2 * n + 7).tolist())
```

**[run here]**

```text
[16, 64] [10, 36]
[16, 64]
[63, 215]
```

**Common mistakes.**

- Reading $O(n^2)$ as exactly $n^2$ seconds.
- Calling an upper bound tight without a lower bound.
- Varying width while claiming a sequence-length-only comparison.

**Where you will use this.** Chapter 8.13, Chapter 15.13 and paper Table 1 compare complexity. [Lesson 020](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) goes deeper into graph paths, cycles and dependency ordering.

**Exercises.**

1. ★ Give the full attention pair multiplier when length triples.
2. ★ Give constants proving $5n+9=O(n)$.
3. ★★ Can an $O(n)$ function also be $O(n^2)$?
4. ★★★ Prove $n^2$ is not $O(n)$.

<details><summary>Solutions</summary>

1. $(3n)^2/n^2=9$ for positive $n$, with other dimensions fixed.
2. For $n\ge1$, $5n+9\le14n$. Choose $C=14,n_0=1$.
3. Yes: for $n\ge1$, $n\le n^2$, so an eventual constant-times-$n$ upper bound also gives a constant-times-$n^2$ bound. The latter need not be tight.
4. Suppose fixed $C,n_0$ satisfied $n^2\le Cn$ for all sufficiently large positive integers. Division by $n$ gives $n\le C$. Choose an integer larger than both $C$ and $n_0$ to contradict this. The impossibility depends on requiring one fixed constant for every later input.

</details>

## Reading the downstream chapters without guessing symbols

The scalar operations of Chapters 2, 8 and 15–18 now have a home. Some symbols there introduce new mathematical objects, so use the next foundations parts rather than assigning them a familiar scalar meaning. This map distinguishes an operation's grammar from its full theory.

| Notation in the downstream chapters | Read it in words | Foundation needed |
| --- | --- | --- |
| $x\in\mathbb R^d$, $W\in\mathbb R^{m\times n}$ | a real vector, or a real rectangular array | This part's membership and indexing; part 2 defines vector spaces and shapes |
| $W^\top$, $AB$, $x^\top y$ | transpose, matrix composition, dot product | Part 2; these are not elementwise powers or multiplication |
| $A\odot B$, $A_{ij}$ | elementwise product, entry in row $i$ column $j$ | Item 24's free indices; part 2 defines array operations |
| $\|x\|$, $\operatorname{rank}A$, $\det A$ | size, dimension of the image, determinant | Items 20 and 28 motivate size; part 2 supplies general definitions and proofs |
| $I$, $\delta_{ij}$ | identity map, one if indices match and zero otherwise | Piecewise rules here; part 2 builds the identity matrix |
| $\partial L/\partial x$, $\nabla L$, $J$, $H$ | partial derivative, gradient, Jacobian, Hessian | Item 16 motivates local rate; part 3 teaches all these derivative objects |
| $dx$, $dQ$ in Chapter 15 | backward sensitivity arrays in that chapter's convention | Part 3 and Chapter 15's module contract; not multiplication by a scalar named d |
| $\mathbb E$, $\operatorname{Var}$, $\operatorname{Cov}$ | probability-weighted mean, variance, covariance | Item 5 teaches weighted means; part 4 defines probability and its averages |
| $P(A\mid B)$, $x\sim p$ | conditional probability, a draw from distribution p | Part 4; the vertical bar here is neither absolute value nor divisibility |
| $\propto$, $\approx$, $\equiv$ | proportional, approximately equal, identically equal or defined equal by convention | Check the author's definition; proportionality has a multiplier independent of the variable being compared |
| $\arg\min_\theta L(\theta)$ | parameter choices attaining the smallest loss | Items 15 and 19 distinguish input from output; part 3 studies how to find them |
| $\epsilon,\eta,\beta,\theta$ | epsilon, eta, beta, theta | Names, not operations; definitions determine tolerance, learning rate, decay, parameter, or angle |
| $\hat x,\bar x,x^{(l)},y_{<t}$ | estimated or normalized x, average x, layer-l x, prefix before t | The decorating notation is local; read each chapter's declared meaning |
| $\min(a,b)$, $\max(a,b)$, $\mathbf1[P]$ | smaller value, larger value, indicator of predicate P | Item 15's piecewise logic; an indicator equals one when P is true, zero otherwise |

In particular, Chapter 8.2's variance proof needs independence assumptions from probability. The square-root arithmetic alone does not prove the scaling claim. Chapter 16's product of conditional probabilities needs a probability chain rule, distinct from Chapter 15's derivative chain rule. Chapter 17's rotation matrices build on the coordinate rotation proved here. Chapter 18's Adam expressions combine recurrences, indexed sums, powers, square roots and division; understanding their statistical bias correction additionally needs expectation. These are deliberate bridges to the rest of the textbook, not claims that reading a phrasebook completes those subjects.

<a id="do"></a>
## 🔬 Do: Predict when a float sum stops changing

**Research move:** a model's prediction, tested with a declared tolerance on sampled cases plus an edge case. Items 25 and 1 imply a float running sum of $1+r+r^2+\cdots$ must stop changing. Can you predict where?

**Model (the hypothesis).** With $p$ stored fraction bits ($23$ for binary32, $52$ for binary64), floats in $[2^e,2^{e+1})$ are $\text{ulp}=2^{e-p}$ apart, and an addend below $\text{ulp}/2$ rounds away. Taking $e=\lfloor\log_2 L\rfloor$ for the limit $L=1/(1-r)$, the first term index (counting the term $1$ as $k=0$) that changes nothing is $k^*=\lceil\log(\text{ulp}/2)/\log r\rceil$.

**Prediction: write it in `work/day0/math1/log.md` before running.** (1) For 20 ratios drawn from $(0.05,0.99)$, the model is exact for at least ____ of 20 in each dtype and seed (we use 18). (2) For $r=1/2$ in binary32 the model gives ____ (by hand); measured: ____. (3) $3/4$ and $7/8$ behave like: ____.

**Design.** Arms: 20 seeded random ratios (seeds 0–2); edge ratios $1/2,3/4,7/8$, whose limits are powers of two. Fixed: start one, left-to-right accumulation in one dtype. Metric: measured minus predicted index. Variance source: the sampled ratios across seeds; a rerun must reproduce `stall.txt` exactly.

**[run here]** (under a second; the second command reproduces the chapter's convergence table and figure in your directory):

```bash
mkdir -p work/day0/math1
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/math1/stall.txt
import json, math
import numpy as np
def measured(r, dt):                  # first term index whose addition leaves the sum unchanged
    r, s, t = dt(r), dt(0), dt(1)
    for k in range(100_000):
        if dt(s + t) == s: return k
        s, t = dt(s + t), dt(t * r)
def predicted(r, bits):               # half-ulp model, L = 1/(1-r)
    ulp = 2.0 ** (math.floor(math.log2(1 / (1 - r))) - bits)
    return math.ceil(math.log(ulp / 2) / math.log(r))
rec = {'numpy': np.__version__, 'random': [], 'edge': []}
for seed in (0, 1, 2):
    ratios = np.random.default_rng(seed).uniform(0.05, 0.99, size=20)
    for dt, bits in ((np.float32, 23), (np.float64, 52)):
        d = [measured(float(r), dt) - predicted(float(r), bits) for r in ratios]
        rec['random'].append(dict(seed=seed, dtype=dt.__name__, diffs=d))
        print(f"random seed {seed} {dt.__name__}: exact {d.count(0)}/20, worst |diff| {max(map(abs, d))}")
for r in (0.5, 0.75, 0.875):
    for dt, bits in ((np.float32, 23), (np.float64, 52)):
        m, p = measured(r, dt), predicted(r, bits)
        rec['edge'].append(dict(r=r, dtype=dt.__name__, predicted=p, measured=m))
        print(f"edge r={r} {dt.__name__}: predicted {p}, measured {m}")
json.dump(rec, open('work/day0/math1/stall.json', 'w'), indent=1)
PY
OMP_NUM_THREADS=4 .venv/bin/python code/math/math1.py --item experiment --out work/day0/math1
```

**What would change your mind.** If the random arm misses your threshold, the half-ulp model (or your ulp exponent) is wrong. If only edge ratios miss, the model fails at a boundary: write a corrected rule as a *new* prediction and test it on $15/16$ rather than editing the old one. A seed dependence would surprise most: the model has no seed.

**What this does not show.** Other summation orders (NumPy's pairwise `sum`, GPU reductions), the remaining gap to $L$, or anything about training.

<details><summary>Author's reference run [run here]. Open after scoring.</summary>

All 120 random cases were exact. Every edge case missed in the same direction:

```text
edge r=0.5 float32: predicted 23, measured 25
edge r=0.5 float64: predicted 52, measured 54
edge r=0.75 float32: predicted 54, measured 56
edge r=0.75 float64: predicted 123, measured 126
edge r=0.875 float32: predicted 110, measured 115
edge r=0.875 float64: predicted 260, measured 265
```

When $L$ is a power of two, partial sums sit in the binade *below* $L$, where spacing is half as large. That spacing predicts the $3/4$ and $7/8$ indices exactly. At $r=1/2$ one more step occurs: the term at half that spacing is a tie, so round-to-even lifts the sum to exactly $L=2$. The next term is below half the wider spacing at $2$, so it changes nothing. The chapter's convergence table, saved in runs/math/math1 (local/historical artifact omitted), follows; the plot omits its zero gaps, which mean saturation, not a vanished tail:

```text
terms exact_tail_decimal float32_gap float64_gap
    4 1.250000000e-01 1.250000000e-01 1.250000000e-01
    8 7.812500000e-03 7.812500000e-03 7.812500000e-03
   16 3.051757812e-05 3.051757812e-05 3.051757812e-05
   24 1.192092896e-07 1.192092896e-07 1.192092896e-07
   25 5.960464478e-08 0.000000000e+00 5.960464478e-08
   32 4.656612873e-10 0.000000000e+00 4.656612873e-10
   53 2.220446049e-16 0.000000000e+00 2.220446049e-16
   54 1.110223025e-16 0.000000000e+00 0.000000000e+00
   64 1.084202172e-19 0.000000000e+00 0.000000000e+00
```

![Exact geometric tail and floating-point observed gaps](figures/math/math1_convergence.png)

</details>

## 📓 Act: Record and defend the result

Keep `work/day0/math1/log.md` in the [log format](../code/research/research_log_template.md): Date, Question, Prediction (before running), Setup, Result, Surprise, Prediction score, Next. **Score the prediction**: *hit* (threshold met, edge numbers right), *near* (threshold met, edges expected to match) or *miss*; name the assumption the edge arm broke. Write a 150-word `abstract.md`, and explain aloud why a zero observed gap is not a zero exact tail.

**Done when** this prints PASS (it fails on a fresh clone):

```bash
test -s work/day0/math1/stall.json && grep -Eq '^Result:.*[0-9]' work/day0/math1/log.md && grep -Eiq '^Prediction score:.*(hit|near|miss)' work/day0/math1/log.md && echo "math1 done-when: PASS"
```

Open questions: Does NumPy's pairwise `sum` stall at a predictable index ([Chapter 40 §40.2](40_numerics_and_mixed_precision.md#402-rounding-and-error-where-the-information-disappears))? When would a bfloat16 running loss average stop moving ([Chapter 40](40_numerics_and_mixed_precision.md))? How does finite precision affect real optimizer updates ([Chapter 18](18_optimization_deep_dive.md))?

**Submit for critique** ([MENTOR.md](../MENTOR.md) step 6): render the fixed prompt, paste it with the [rubric](../code/research/rubric.md) attached, and log the critique with a three-line response (agree / disagree with evidence / next test):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math1/log.md ABSTRACT=work/day0/math1/abstract.md RESULTS=work/day0/math1/stall.txt RAW=work/day0/math1/stall.json > work/day0/math1/critique_prompt.txt
```

For spaced practice, attempt the [foundation assessment](../prereq/assessments/01_foundations.md), then the [algebra assessment](../prereq/assessments/02_algebra_core.md), reading their [foundation solutions](../prereq/assessments/01_foundations_solutions.md) and [algebra solutions](../prereq/assessments/02_algebra_core_solutions.md) only after writing your reasoning. The [extra worksheet](../prereq/exercises/foundations.py) and [reference solution](../prereq/solutions/foundations.py) add exact-arithmetic transfer problems.

Proceed when you can state domains before cancelling, distinguish a finite check from a proof, expand an unfamiliar indexed sum, recover a simple inverse, derive a geometric tail, and explain rotation coordinates. If an answer depended on memorizing the final number, choose different inputs and repeat the derivation.

## Sources

All URLs were opened on 2026-12-08. The evidence table is sources_checked_1_numbers_algebra.md (local/historical artifact omitted).

**Primary sources**

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762>: Eq. 1 and footnote 4 (items 6, 11, 24), Eq. 2 (item 15), Eq. 3 and Adam in §5.3 (items 7, 16, 25, 26), §3.5 positional encodings (items 10, 29, 30), Table 1 (items 27, 32), §5.1, §5.2, §5.4 (items 4, 5, 8), the length penalty in §6.1 and the per-wordpiece perplexity note of Table 3 (items 22, 23).
2. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen and Yunfeng Liu, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, arXiv:2104.09864, 2021, <https://arxiv.org/abs/2104.09864>: Eq. 12 (item 31).
3. *NIST Digital Library of Mathematical Functions*, §4.2(iii), <https://dlmf.nist.gov/4.2.E24>: exp z = e^x cos y + i e^x sin y (item 31).
4. OpenStax, *Calculus Volume 1*, [§1.5 Exponential and Logarithmic Functions](https://openstax.org/books/calculus-volume-1/pages/1-5-exponential-and-logarithmic-functions): real exponents, the laws of exponents, e as a limit, logarithm properties and change of base (items 21, 22).
5. Python documentation, Python Software Foundation: [Expressions](https://docs.python.org/3/reference/expressions.html) (`^`, `**`, `//`; items 3, 8), [Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html) (`1e-3`; item 2), [`fractions`](https://docs.python.org/3/library/fractions.html) (item 4), [Floating-Point Arithmetic](https://docs.python.org/3/tutorial/floatingpoint.html) (item 1).
6. *NumPy v2.5 Manual*: [`numpy.argmax`](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html) (item 15), [`numpy.arcsin`](https://numpy.org/doc/stable/reference/generated/numpy.arcsin.html) (item 29), [`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html) (🔬 Do).

**Secondary sources to expand with**

- David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *Computing Surveys*, March 1991, [reprint hosted by Oracle](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): the float model behind item 1 and the 🔬 Do block.
- Ronald L. Graham, Donald E. Knuth and Oren Patashnik, *Concrete Mathematics*, 2nd ed. (Addison-Wesley, 1994), [author's page](https://www-cs-faculty.stanford.edu/~knuth/gkp.html): sums, recurrences, floors and ceilings, binomial coefficients and asymptotic notation (items 8, 24 to 27, 32). Only the author's page was opened.

**Unverified claims**

- Round-half-to-even for float ties (🔬 Do): IEEE 754 is not freely readable; the lesson's recorded run shows the behaviour.
- The convention that ℕ contains 0 and the definition of ℝ as the complete ordered field (item 1): no page opened.
- The definitions of O, Ω and Θ (item 32): standard; no page opened.
- The mathematical convention for empty sums and products (item 24): Python follows it; no mathematics text opened.

Next: [Math Foundations part 2 →](00_math_foundations_2_linear_algebra.md)
