# Math Foundations, Part 3: Calculus and optimization

> **Level:** 101 → 201. Assumes Part 1's functions and algebra and Part 2's vectors, dot products, matrices, and eigenvalues.
> **Goal:** Derive, compute, audit, and use the derivatives that train a Transformer; distinguish a local approximation from an optimization guarantee.
> **Code:** [math3.py](../code/math/math3.py), [CPU tests](../code/math/test_math_math3.py) · notebook: [notebooks/nb00m_3_calculus_optimization.ipynb](../notebooks/nb00m_3_calculus_optimization.ipynb).
> **Time:** Several study sessions, including hand calculations and exercises.

If rates or partial derivatives are new, begin with [Math 3A: From a change to a gradient](00_math_foundations_3a_change_to_gradient.md). It derives one two-input example in small steps, then returns here for the existing rigorous units.

Calculus describes how outputs change; optimization chooses moves. Backpropagation computes derivatives of an objective chosen by a person. An optimizer uses them; a correct derivative does not guarantee a useful update.

This expands the [math primer](00_primer_math.md), using real numbers, natural logs, radians, and Euclidean lengths. Recall: a scalar is one number, a vector an ordered collection, and a matrix a linear map. Transpose is $\top$; $u^\top v=\sum_i u_iv_i$ is a dot product; $\odot$ multiplies corresponding entries. Parameters $\theta$ are adjustable model inputs. A loss is a scalar function of predictions and targets.

Run from the repository root. Python blocks are stored literally in `SNIPPETS`; the runner supplies helpers `Tape`, `network`, `softmax`, `central_jacobian`, and `schedule`, explained where used. For standalone blocks, put `code/math` on your import path and import those helpers from `math3`. Outputs are **[run here]** on CPU; displayed decimals are rounded.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math3.py --item all --save
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math3.py --item softmax
OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -p no:cacheprovider code/math/test_math_math3.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

## Table of contents

- [1. Limits and continuity](#limits)
- [2. The derivative: slope, rate, and a local linear model](#derivative)
- [3. Finite differences: a derivative-checking instrument](#finite_difference)
- [4. Sums, constants, and averages](#sum)
- [5. The product rule](#product)
- [6. The quotient rule and excluded inputs](#quotient)
- [7. The scalar chain rule](#chain)
- [8. Powers and repeated differentiation](#powers)
- [9. The exponential derivative](#exponential)
- [10. Logarithmic derivatives and log loss](#logarithm)
- [11. Reciprocals, square roots, and inverse scales](#roots)
- [12. Sine and cosine: derivatives in radians](#trig)
- [13. Sigmoid and saturation](#sigmoid)
- [14. Hyperbolic tangent](#tanh)
- [15. ReLU and subgradients](#relu)
- [16. Partial derivatives and held-fixed quantities](#partials)
- [17. Gradients and the direction of steepest ascent](#gradient)
- [18. Jacobians: shapes and local linearization](#jacobian)
- [19. Vector chain rules, JVPs, and VJPs](#vector_chain)
- [20. Deriving the softmax Jacobian and cross-entropy gradient](#softmax)
- [21. Hessians, curvature, and conditioning](#hessian)
- [22. First- and second-order Taylor models](#taylor)
- [23. Gradient descent and the exact quadratic threshold](#descent)
- [24. Convexity, stationary points, and what can be guaranteed](#convexity)
- [25. Integrals, antiderivatives, and normalizing constants](#integrals)
- [26. A two-layer, two-by-two network by hand](#backprop)
- [27. Forward and reverse automatic differentiation](#autodiff)
- [28. Step size, cancellation, and a meaningful gradient audit](#numerics)
- [29. Constraints and Lagrange multipliers](#constraints)
- [30. Stochastic gradient descent and batch size](#sgd)
- [31. Momentum as a recurrence](#momentum)
- [32. From accumulated squares to Adam](#adam)
- [33. Warmup, cosine decay, and inverse-square-root decay](#schedules)

## Chapter A: From nearby values to local rates

> **Mental model.** A secant compares two observations. A derivative is the limiting response at one input. A computer evaluates finitely many observations; a proof controls every sufficiently small permitted change. We will use both forms of evidence and say which conclusion each supports.

Adapted from [037, completeness](../prereq/lessons/05_calculus/037_real_numbers_sequences_and_completeness.md), [038, limits](../prereq/lessons/05_calculus/038_limits_and_continuity.md), and [039, local linear maps](../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md), which develop Cauchy sequences, subsequences, and existence proofs further. Real completeness is an accepted axiom, not an experimental observation.

<a id="limits"></a>
### 1. Limits and continuity

**Definition.** At an accumulation point $a$ of a function's domain, $\lim_{x\to a}f(x)=L$ means: for every $\epsilon>0$ there exists $\delta>0$ such that every domain point satisfying $0<|x-a|<\delta$ satisfies $|f(x)-L|<\epsilon$. Continuity at $a$ means $f(a)$ exists and nearby outputs approach that value.

**Why it exists / intuition.** Epsilon is your requested output accuracy; delta is a sufficient input accuracy chosen before the nearby input arrives. An accumulation point has other domain points arbitrarily close. The puncture $x\ne a$ lets a limit describe a missing value.

```text
inputs:    a-delta ---- a ---- a+delta
outputs:   L-epsilon -- L ---- L+epsilon
           every allowed nearby input must land here
```



**Worked example, by hand.** For $x\ne1$, factor
$$(x^2-1)/(x-1)=(x-1)(x+1)/(x-1)=x+1.$$
Thus the output error from two is exactly $|x-1|$. Choose $\delta=\epsilon$ to prove the limit is two. The values at $.9,.99,1.01,1.1$ are $1.9,1.99,2.01,2.1$. Defining the missing value to be two makes a continuous extension; defining it to be seven does not change the limit but breaks continuity.

**In Python.**

`--item limits`

```python
import numpy as np
x = np.array([.9, .99, 1.01, 1.1])  # (4,)
y = (x*x - 1)/(x - 1)  # (4,)
print(np.round(y, 6))
```

**[run here: actual output]**

```text
[1.9  1.99 2.01 2.1 ]
```

**Common mistakes.**

- Substituting the excluded point into a zero denominator.
- Letting delta depend on the particular input after it arrives.
- Treating “eventually close” as “eventually equal.”

**Where you will use this.** Chapter 2 §2.10's derivative and Chapter 15 §15.10's shrinking perturbations; these supply the calculus behind paper Eq. 1, rather than a separate paper limit equation.

**Exercises.**

1. ★ Find the limit of $2x+3$ at $x=1$.
2. ★ Is $f(1)=7$ with the example formula elsewhere continuous?
3. ★★ Give a threshold proving $3/n\to0$.
4. ★★★ Prove $x^2\to9$ as $x\to3$ using an explicit delta. Adapted from lesson 038.

<details><summary>Solutions</summary>

1. The output error from five is $2|x-1|$. Taking $\delta=\epsilon/2$ proves limit five.
2. No: nearby values tend to two, different from the assigned seven. The value and limit answer different questions.
3. Choose an integer $N>3/\epsilon$. Every $n\ge N$ then has $3/n\le3/N<\epsilon$; the same threshold controls the entire tail.
4. Factor $|x^2-9|=|x-3||x+3|$. First require $|x-3|<1$, so $|x+3|<7$. Set $\delta=\min(1,\epsilon/7)$. Every allowed input within delta then has output error below epsilon. This is a sufficient choice, not a largest possible radius.

</details>

We can now let the separation of two observations shrink without dividing by zero.

<a id="derivative"></a>
### 2. The derivative: slope, rate, and a local linear model

**Definition.** For a function defined near $a$, its derivative is the finite limit
$$f'(a)=\lim_{h\to0}\frac{f(a+h)-f(a)}h.$$
Equivalently, $f(a+h)=f(a)+f'(a)h+r(h)$ with $r(h)/h\to0$. We write $r(h)=o(h)$, “little-o of h.”

**Why it exists / intuition.** The increment $h$ is a change in input; $f'(a)h$ predicts a change in output. The derivative itself is a scale factor, not the new output. If input is time and output position, the derivative has position-per-time units. The tangent line includes an offset and is therefore generally affine.

```text
input change h --> multiply by f'(a) --> predicted output change
actual output = old output + predicted change + remainder
```

**Worked example, by hand.** Expand $(3+h)^2=9+6h+h^2$. Subtract nine and divide by nonzero $h$: the secant slope is $6+h$, tending to six. At $h=1/2$, it is $13/2$; at $1/4$, $25/4$; at $-1/4$, $23/4$. The tangent's errors are respectively $1/4,1/16,1/16$. The error divided by $h$ tends to zero even though the error need not vanish at a finite step.

**Theorem: differentiability implies continuity.** The convergent difference quotient is bounded near zero, say by $|f'(a)|+1$. Multiplying by $|h|$ bounds the output change by $(|f'(a)|+1)|h|$, which tends to zero. This proves continuity. The converse fails: $|x|$ is continuous at zero but its left and right slopes disagree.

**In Python.**

`--item derivative`

```python
import numpy as np
h = np.array([.5, .25, -.25])  # (3,)
quotient = ((3+h)**2 - 9)/h  # (3,)
print(quotient)
print(h*h)
```

**[run here: actual output]**

```text
[6.5  6.25 5.75]
[0.25   0.0625 0.0625]
```

**Common mistakes.**

- Confusing $f(a)$, $f'(a)$, and $f(a+h)-f(a)$.
- Calling an arbitrary small finite quotient the exact derivative.
- Reading $f'=0$ as a minimum certificate.

**Where you will use this.** Chapter 2 §2.10 and Chapter 18 §18.2; paper §5.3 uses derivatives through Adam.

**Exercises.**

1. ★ Differentiate $5x-7$ from the definition.
2. ★★ At $a=-2,h=.1$, find the square's predicted and exact changes.
3. ★★ Which are $o(h)$: $h^2$, $3h$, $h^3$?
4. ★★★ Prove a derivative coefficient in a local linear model is unique.

<details><summary>Solutions</summary>

1. The numerator is $5h$; dividing by $h\ne0$ gives five at every step, hence derivative five.
2. The derivative is $-4$. The predicted change is $-.4$; expansion adds $h^2=.01$, giving exact change $-.39$.
3. Divide each by $h$. The ratios are $h,3,h^2$. Only the first and third tend to zero.
4. Suppose coefficients $m,q$ both work. Subtract the two models: $(m-q)h=r_q(h)-r_m(h)$. Divide by nonzero $h$ and take limits. Both remainder ratios vanish, so $m-q=0$.

</details>

A numerical check replaces that limiting process with a controlled finite comparison.

<a id="finite_difference"></a>
### 3. Finite differences: a derivative-checking instrument

**Definition.** The forward difference is $[f(x+h)-f(x)]/h$; the central difference is $D_hf(x)=[f(x+h)-f(x-h)]/(2h)$ for nonzero $h$ whose evaluation points lie in the domain.

**Why it exists / intuition.** Central differences compare points on both sides, canceling some approximation error. This makes them useful as an independent check of backpropagation, although each parameter costs two forward evaluations.

```text
x-h -------- x -------- x+h
        total separation 2h
```

For a vector parameter, $e_j$ means the vector with one in coordinate $j$ and zeros elsewhere. Replace $x\pm h$ by $\theta\pm he_j$ to check the $j$th partial. Keep data, other parameters, and randomness fixed. Otherwise you are comparing different objectives.

**Worked example, by hand.** Cubic expansion gives
$$(2+h)^3=8+12h+6h^2+h^3,$$
$$(2-h)^3=8-12h+6h^2-h^3.$$
Subtracting leaves $24h+2h^3$; dividing by $2h$ gives $12+h^2$. The true derivative is twelve. At $h=1/2,1/4,1/8$, the errors are $1/4,1/16,1/64$. Halving the step quarters this exact truncation error. “Truncation” means omission of higher-order terms, not decimal rounding. Item 28 explains why making $h$ arbitrarily small eventually fails on a computer.

**In Python.**

`--item finite_difference`

```python
import numpy as np
h = np.array([.5, .25, .125])  # (3,)
d = ((2+h)**3 - (2-h)**3)/(2*h)  # (3,)
print(d)
print(d - 12)
```

**[run here: actual output]**

```text
[12.25     12.0625   12.015625]
[0.25     0.0625   0.015625]
```

**Common mistakes.**

- Dividing a central numerator by $h$ rather than $2h$.
- Updating the parameter between the two evaluations.
- Checking only a point where all derivatives vanish.

**Where you will use this.** Chapter 15 §15.10's gradient checker and Chapter 40's numerical analysis; checks of paper Eq. 1's backward pass.

**Exercises.**

1. ★ What is the cubic estimate at $x=1,h=1/2$?
2. ★★ How many scalar-loss evaluations check all $P$ parameters centrally?
3. ★★ Why is $|x|$ at zero a misleading central-difference test?
4. ★★★ Derive the central difference of $ax^2+bx+c$ exactly.

<details><summary>Solutions</summary>

1. The formula is $3x^2+h^2$, hence $3+1/4=13/4$; its error is $1/4$.
2. There are two evaluations per coordinate, so $2P$. This explains why the checker is a diagnostic rather than the training algorithm.
3. The values at $h$ and $-h$ agree, so the estimate is zero. But the ordinary one-sided quotients are one and minus one. A symmetric estimate does not prove a derivative exists.
4. Expanding and subtracting cancels $c$, the base quadratic value, and both $ah^2$ terms. The numerator becomes $4axh+2bh$. Division by $2h$ gives $2ax+b$, exactly the derivative in real arithmetic.

</details>

## Chapter B: Building derivatives from small rules

> **Mental model.** An expression describes dependencies. Addition combines contributions, multiplication has two changing inputs, and composition passes a change through successive functions. Write intermediate names when a nested expression becomes hard to read; those names become the nodes of backpropagation.

Adapted from [040, rules](../prereq/lessons/05_calculus/040_product_quotient_and_chain_rules.md) and [041, elementary derivatives](../prereq/lessons/05_calculus/041_elementary_and_inverse_derivatives.md); 041 further constructs exp and inverse trigonometric derivatives.

<a id="sum"></a>
### 4. Sums, constants, and averages

**Definition.** For differentiable functions $f,g$ and constants $A,B$, the derivative's linearity is $(Af+Bg)'=Af'+Bg'$. “Constant” means independent of the variable being differentiated.

**Why it exists / intuition.** If two output contributions change, their changes add. Dividing by one shared input increment preserves that sum. This is why loss terms and contributions from reused parameters accumulate.

```text
          f(x) -- times A --\
x ------------------------- + --> total
          g(x) -- times B --/
```

**Theorem and proof.** Subtract the old total from the new total, divide by $h$, and distribute:
$$\frac{A[f(x+h)-f(x)]+B[g(x+h)-g(x)]}{h}.$$
Each quotient has its derivative limit, so the finite sum has limit $Af'(x)+Bg'(x)$. A constant's numerator is zero. Repeating the argument covers every finite sum; it does not justify differentiating an arbitrary infinite sum term by term.

**Worked example, by hand.** At $x=2$, $f(x)=4x^2-3x+7$ has value $16-6+7=17$. Its derivative is $4(2x)-3(1)+0=8x-3$, giving thirteen. For a mean $L=(\ell_1+\ell_2)/2$, the factor $1/2$ multiplies both derivative contributions once. It is not an instruction to average already averaged gradients a second time.

**In Python.**

`--item sum`

```python
import numpy as np
x = 2.
value = 4*x*x - 3*x + 7
slope = 8*x - 3
print(value, slope)
```

**[run here: actual output]**

```text
17.0 13.0
```

**Common mistakes.**

- Differentiating a fixed intercept into one rather than zero.
- Treating a changing coefficient as constant because its name is uppercase.
- Confusing a summed objective with a mean objective.

**Where you will use this.** Chapters 15 §15.9 and 18 §18.1: token-averaged losses and minibatch gradients; paper §5's training objective.

**Exercises.**

1. ★ Differentiate $3x^2+2x-4$.
2. ★ Mean-loss contributions are two and six. Find the derivative.
3. ★★ What changes if the batch is duplicated and the mean is recomputed?
4. ★★★ Prove the derivative of a weighted finite sum with fixed weights.

<details><summary>Solutions</summary>

1. Differentiate each term: $3(2x)+2(1)-0=6x+2$.
2. The mean derivative is $(2+6)/2=4$. Dividing four by two again would give the wrong objective's scale.
3. The numerator and count both double. Thus the mean function and its derivative are unchanged, provided the same parameters are shared and evaluated at the same state.
4. For $L=\sum_{i=1}^N a_i\ell_i$, distribute the difference quotient over the finite sum. Each $a_i$ is unchanged, and each quotient converges. Therefore $L'=\sum_i a_i\ell_i'$. Variable weights require the product rule.

</details>

Addition is linear, but multiplying two changing quantities creates another contribution.

<a id="product"></a>
### 5. The product rule

**Definition.** For differentiable scalar functions, $(fg)'=f'g+fg'$: each factor changes once while the other supplies its current value.

**Why it exists / intuition.** Imagine a rectangle with changing width and height. One strip comes from changing width, another from changing height. The tiny corner involves both changes and is second order.

```text
old rectangle | height * change in width
--------------+-------------------------
width * change in height | small corner
```

**Theorem and proof.** Write $f_h=f(x+h)$ and $g_h=g(x+h)$. The exact identity
$$f_hg_h-fg=f_h(g_h-g)+g(f_h-f)$$
separates the two dependencies. Divide by $h$ and take limits. Differentiability implies $f_h\to f$, so the result is $fg'+gf'$. No infinitesimal corner was simply thrown away.

**Worked example, by hand.** Let $f=x^2+1$, $g=3x-2$. At two, $f=5,g=4,f'=4,g'=3$. The product value is twenty; its derivative is $4\cdot4+5\cdot3=16+15=31$. Expanding first gives $3x^3-2x^2+3x-2$; differentiating gives $9x^2-4x+3$, also 31 at two.

For $x\cdot x$, the shared input occupies both positions. Each contributes $x$; deleting one would halve the derivative.

**In Python.**

`--item product`

```python
import numpy as np
x = 2.
f, g = x*x + 1, 3*x - 2
parts = np.array([2*x*g, f*3])  # (2,)
print(f*g, parts, parts.sum())
```

**[run here: actual output]**

```text
20.0 [16. 15.] 31.0
```

**Common mistakes.**

- Using $f'g'$ in place of the required sum.
- Counting only one occurrence of a reused input.
- Assuming scalar multiplication order transfers unchanged to matrices.

**Where you will use this.** Chapter 15 §15.4's linear layers and §15.7's matrix products; paper Eqs. 1 and 2 contain products of trainable quantities.

**Exercises.**

1. ★ Differentiate $x\cdot x$.
2. ★★ Differentiate $(x^2-3)(x^3+1)$.
3. ★★ Explain why $(2f)'=2f'$ agrees with this rule.
4. ★★★ Derive the product rule for three differentiable factors.

<details><summary>Solutions</summary>

1. The two contributions are $1\cdot x+x\cdot1=2x$.
2. The result is $2x(x^3+1)+(x^2-3)3x^2=5x^4-9x^2+2x$.
3. The constant two has derivative zero. Thus $(2f)'=0f+2f'=2f'$; the constant-multiple rule is consistent with the product rule.
4. Treat $fg$ as one function: $((fg)h)'=(f'g+fg')h+fgh'$. Distribute to obtain $f'gh+fg'h+fgh'$. Each term differentiates exactly one factor, accounting for all three first-order routes.

</details>

Division is multiplication by a reciprocal, but its domain needs explicit attention.

<a id="quotient"></a>
### 6. The quotient rule and excluded inputs

**Definition.** Where $g\ne0$, the quotient derivative is
$$(f/g)'=\frac{f'g-fg'}{g^2}.$$
Both functions must be differentiable at the point; the original quotient must be defined nearby.

**Why it exists / intuition.** Increasing the numerator tends to increase a positive ratio; increasing the denominator tends to decrease it. The minus sign records the denominator's influence.

```text
numerator f ---- positive route ----\
                                    ratio
 denominator g -- reciprocal route -/
```

**Theorem and proof.** Continuity and $g(x)\ne0$ keep the denominator nonzero in a sufficiently small neighborhood. Subtract reciprocals:
$$\frac{1/g(x+h)-1/g(x)}h
=-\frac{g(x+h)-g(x)}{h\,g(x+h)g(x)}.$$
Taking limits gives $(1/g)'=-g'/g^2$. Apply the product rule to $f(1/g)$ to obtain the quotient formula. This derivation explains both the squared denominator and the sign.

**Worked example, by hand.** For $q(x)=(x^2+1)/(x-1)$, exclude one. At two the numerator is five and denominator one, so $q(2)=5$. The derivative numerator is $2x(x-1)-(x^2+1)$. At two it is $4-5=-1$; denominator $(2-1)^2=1$, giving slope minus one.

**In Python.**

`--item quotient`

```python
import numpy as np
x = 2.
u, v = x*x+1, x-1
print(u/v, (2*x*v-u)/v**2)
```

**[run here: actual output]**

```text
5.0 -1.0
```

**Common mistakes.**

- Reversing the numerator's subtraction order.
- Forgetting that both numerator and denominator may change.
- Restoring an excluded point merely because an expression simplifies.

**Where you will use this.** Chapter 8 §8.3's softmax Jacobian and Chapter 15 §15.5's normalization; paper Eq. 1 uses normalized exponentials.

**Exercises.**

1. ★ Differentiate $1/x$ and state its domain.
2. ★★ Differentiate $(2x+1)/(x-2)$.
3. ★★ Is the derivative of $(x^2-4)/(x-2)$ defined at two?
4. ★★★ Derive $(1/g)'$ by differentiating the identity $g(1/g)=1$, assuming the reciprocal is differentiable.

<details><summary>Solutions</summary>

1. The numerator is constant: derivative $-1/x^2$, for $x\ne0$.
2. The numerator becomes $2(x-2)-(2x+1)=-5$. Thus the derivative is $-5/(x-2)^2$, with $x\ne2$.
3. No. On its original domain the function equals $x+2$ and has derivative one. Assigning four at two creates a different, extended function with a derivative there.
4. The product rule gives $g'(1/g)+g(1/g)'=0$. Divide by nonzero $g$ and rearrange to get $-g'/g^2$. This checks the formula; unlike the preceding limit proof, it assumes reciprocal differentiability rather than establishing it.

</details>

A nested function is a sequence of dependencies, rather than two factors side by side.

<a id="chain"></a>
### 7. The scalar chain rule

**Definition.** For $u=g(x)$ and $y=f(u)$, with both maps differentiable at their respective inputs, the chain rule is
$$\frac{dy}{dx}=f'(g(x))g'(x)=\frac{dy}{du}\frac{du}{dx}.$$
The outer derivative is evaluated at the inner output.

**Why it exists / intuition.** An input change first changes $u$; the outer map then rescales that change. Multiplying rates is how one influence travels through a network.

```text
x -- local rate 3 --> u -- local rate 14 --> y
             total local rate: 14 * 3
```

**Theorem and proof.** Let $s=g(x+h)-g(x)$. Differentiability gives $s=g'(x)h+o(h)$, so $s/h$ stays bounded and $s\to0$. Write the outer increment as $f'(g(x))s+s\epsilon(s)$, where $\epsilon(s)\to0$ and define $\epsilon(0)=0$. Divide by $h$. The first term tends to $f'(g(x))g'(x)$; the second tends to zero because it is a vanishing factor times bounded $s/h$. This proof still works when $s=0$; it never divides by the inner increment.

**Worked example, by hand.** For $y=(3x+1)^2$ at two, $u=3(2)+1=7$ and $y=49$. The inner rate is three, the outer rate $2u=14$, hence total rate 42. Expanding $y=9x^2+6x+1$ gives derivative $18x+6$, again 42.

**In Python.**

`--item chain`

```python
import numpy as np
x = 2.
u = 3*x + 1
print(u, u*u, 2*u*3)
```

**[run here: actual output]**

```text
7.0 49.0 42.0
```

**Common mistakes.**

- Dropping the inner derivative.
- Evaluating $f'$ at $x$ instead of $g(x)$.
- Dividing by an inner change that might be zero.

**Where you will use this.** Chapter 2 §2.10 and every backward operation in Chapter 15; this is the mechanism behind training paper Eqs. 1 and 2.

**Exercises.**

1. ★ Differentiate $(2x-1)^2$.
2. ★★ Differentiate $(x^2+2)^3$.
3. ★★ If an outer rate is four joules/meter and the inner rate three meters/second, what is the composite rate?
4. ★★★ Prove the three-function chain rule and specify evaluation points.

<details><summary>Solutions</summary>

1. Outer derivative $2(2x-1)$ times inner derivative two gives $4(2x-1)$.
2. Let $u=x^2+2$. Then $3u^2\cdot2x=6x(x^2+2)^2$.
3. Multiply to obtain twelve joules/second. The meter units cancel, checking the kind of rate being computed.
4. For $f(g(k(x)))$, first apply the rule to $f$ and $g\circ k$, then to $g$ and $k$. The result is $f'(g(k(x)))g'(k(x))k'(x)$. Each factor belongs to a different intermediate value. Differentiability at those values and a defined composition nearby are the required hypotheses.

</details>

<a id="powers"></a>
### 8. Powers and repeated differentiation

**Definition.** For a positive integer $n$, the power function multiplies $x$ by itself $n$ times. Its derivative is $nx^{n-1}$. For real $r$, define $x^r=\exp(r\ln x)$ on $x>0$; there the same derivative formula is $rx^{r-1}$.

**Why it exists / intuition.** Every occurrence of $x$ supplies a route through the product. There are $n$ equal routes, each leaving $n-1$ unchanged factors.

```text
x * x * x
^   ^   ^  three changing slots, each contributes x*x
```

**Theorem and proof for integers.** The derivative of $x$ is one by its difference quotient. If $(x^n)'=nx^{n-1}$, the product rule gives $(x^nx)'=nx^{n-1}x+x^n=(n+1)x^n$. Induction proves every positive integer case. The constant $x^0=1$ has derivative zero. Reciprocal differentiation gives negative integer powers on $x\ne0$. The real-exponent statement follows by the chain rule after the exponential and logarithm derivatives below are established.

**Worked example, by hand.** At two, $x^3=8$ and its derivative is $3\cdot2^2=12$. For $x^{-3}=1/x^3$, the value is $1/8$, while the derivative is $-3x^{-4}=-3/16$. Repeatedly differentiating a cubic gives $3x^2$, then $6x$, then six, then zero. The notation $f''$ means a second derivative, not the square of the first derivative.

**In Python.**

`--item powers`

```python
import numpy as np
x, n = 2., 3
print(x**n, n*x**(n-1))
print(x**(-3), -3*x**(-4))
```

**[run here: actual output]**

```text
8.0 12.0
0.125 -0.1875
```

**Common mistakes.**

- Reducing the exponent without multiplying by its old value.
- Using the positive-base real-power argument for arbitrary negative inputs.
- Confusing $f^{(n)}$ with $f^n$.

**Where you will use this.** Chapter 18 §18.2's quadratic losses and §18.3's squared-gradient accumulators; paper Eq. 3's negative powers.

**Exercises.**

1. ★ Differentiate $x^4$ twice.
2. ★ Differentiate $x^{-2}$ with domain.
3. ★★ Find the derivative of $(3x)^3$ in two ways.
4. ★★★ Derive the real-power formula from $\exp(r\ln x)$ once items 9–10 are complete.

<details><summary>Solutions</summary>

1. The first derivative is $4x^3$; the second is $12x^2$.
2. It is $-2x^{-3}$ for $x\ne0$, since the original reciprocal excludes zero.
3. Expanding gives $27x^3$, whose derivative is $81x^2$. The chain rule gives $3(3x)^2\cdot3=81x^2$ too.
4. With constant $r$ and $x>0$, differentiate to get $\exp(r\ln x)r/x=x^rr/x=rx^{r-1}$. The logarithm's domain is the reason this proof uses a positive base.

</details>

The next function turns addition in its input into multiplication of its output.

<a id="exponential"></a>
### 9. The exponential derivative

**Definition.** The natural exponential can be defined by $\exp(x)=\sum_{n=0}^{\infty}x^n/n!$, where $n!$ is the product of positive integers through $n$ and $0!=1$. Its derivative equals itself: $(e^x)'=e^x$.

**Why it exists / intuition.** The current amount is also its growth rate.

```text
x increases by h --> exp(x) multiplied by exp(h)
small h: exp(h) is approximately 1+h
```

**Theorem and proof.** The absolutely convergent series satisfies $E(x+h)=E(x)E(h)$ by the binomial grouping of terms. Absolute convergence justifies that grouping; lesson 041 proves the tail control in full. For $|h|\le1/2$,
$$|E(h)-1-h|\le\sum_{n=2}^{\infty}|h|^n\le2h^2.$$
Thus $(E(h)-1)/h\to1$. The addition law makes the quotient at $x$ equal $E(x)(E(h)-1)/h$, with limit $E(x)$. This establishes the derivative without differentiating an infinite sum term by term.

**Worked example, by hand.** At zero, $e^0=1$. For $f(x)=e^{2x}$, the outer rate is $e^{2x}$ and the inner rate two, so $f'(0)=2$. At one, the exponential and its derivative are both $e$; the displayed decimal below is a computed approximation, not a rational value for $e$.

**In Python.**

`--item exponential`

```python
import numpy as np
x = 0.
print(np.exp(2*x), 2*np.exp(2*x))
print(f"{np.exp(1):.6f}")
```

**[run here: actual output]**

```text
1.0 2.0
2.718282
```

**Common mistakes.**

- Forgetting the factor in $(e^{ax})'=ae^{ax}$.
- Applying $(e^x)'=e^x$ to an arbitrary base without its log factor.
- Assuming a mathematically finite value must fit in floating point.

**Where you will use this.** Chapter 8 §8.3's softmax and Chapter 16 §16.7's perplexity; paper Eq. 1 contains exponential normalization.

**Exercises.**

1. ★ Differentiate $e^{-x}$.
2. ★★ Differentiate $e^{x^2}$.
3. ★★ At what input is the derivative of $e^x$ zero?
4. ★★★ Derive $(b^x)'$ for fixed $b>0$.

<details><summary>Solutions</summary>

1. The inner derivative is minus one, giving $-e^{-x}$.
2. Multiply the outer exponential by $2x$: $2xe^{x^2}$.
3. None: $e^x>0$ at every finite real input. A rounded zero at an extreme negative input is a representation effect.
4. Write $b^x=e^{x\ln b}$. Its derivative is $(\ln b)e^{x\ln b}=(\ln b)b^x$. This includes $b=1$, whose logarithm is zero and whose power function is constant.

</details>

Reversing the exponential reverses its local scale as well.

<a id="logarithm"></a>
### 10. Logarithmic derivatives and log loss

**Definition.** The natural logarithm $\ln:(0,\infty)\to\mathbb R$ is the inverse of $\exp$. Its derivative is $1/x$; for a positive differentiable function $u$, $(\ln u)'=u'/u$.

**Why it exists / intuition.** A log measures multiplicative change additively. Its slope is large near zero: a small probability change can substantially change surprise $-\ln p$.

```text
x -- exp --> y       local rate: y
x <-- ln --- y       inverse local rate: 1/y
```

**Theorem and proof.** Let $y=e^x$ and let $u=\ln(y+h)-\ln y$. Continuity of the inverse gives $u\to0$, and injectivity gives $u\ne0$ for $h\ne0$. Since $h=e^{x+u}-e^x$,
$$\frac{\ln(y+h)-\ln y}{h}
=\frac1{(e^{x+u}-e^x)/u}\longrightarrow\frac1{e^x}=\frac1y.$$
The exponential is continuous, strictly increasing, and covers the positive reals; these properties justify the inverse and its continuity, established in lesson 041.

**Worked example, by hand.** At $x=2$, the slope of $\ln x$ is $1/2$. At probability $p=1/4$, the loss $-\ln p=\ln4$ and the probability-space slope is $-1/p=-4$. The negative sign means increasing the correct-class probability lowers loss locally.

**In Python.**

`--item logarithm`

```python
import numpy as np
x = 2.
print(f"{np.log(x):.6f} {1/x:.6f}")
print(f"{-np.log(.25):.6f} {-1/.25:.6f}")
```

**[run here: actual output]**

```text
0.693147 0.500000
1.386294 -4.000000
```

**Common mistakes.**

- Taking a real logarithm of zero or a negative number.
- Confusing differentiation with respect to probability and to logit.
- Switching logarithm bases without changing the derivative scale.

**Where you will use this.** Chapters 8 §8.4 and 16 §§16.4–16.7, cross-entropy and perplexity; the paper's output softmax is in §3.4.

**Exercises.**

1. ★ Differentiate $-\ln p$ at $p=1/2$.
2. ★★ Differentiate $\ln(x^2+1)$.
3. ★★ State the domain of $\ln(x^2-4)$ and differentiate.
4. ★★★ Derive $(\log_b x)'$ for $b>0,b\ne1$.

<details><summary>Solutions</summary>

1. The derivative is $-1/p=-2$.
2. The inner quantity is always positive. Its rate is $2x$, giving $2x/(x^2+1)$ for every real $x$.
3. Positivity requires $x<-2$ or $x>2$. On those intervals the derivative is $2x/(x^2-4)$; that expression's other evaluable inputs do not enlarge the function's domain.
4. Change of base gives $\log_b x=\ln x/\ln b$. The denominator is fixed and nonzero, so differentiation gives $1/(x\ln b)$ on $x>0$.

</details>

Reciprocal and root derivatives combine in every normalization denominator.

<a id="roots"></a>
### 11. Reciprocals, square roots, and inverse scales

**Definition.** The reciprocal function is $x^{-1}=1/x$ on $x\ne0$, with derivative $-x^{-2}$. The principal square root is the nonnegative number whose square is $x$; its derivative for $x>0$ is $1/(2\sqrt{x})$.

**Why it exists / intuition.** A larger denominator shrinks a ratio; a larger square root grows increasingly slowly. Composing these operations gives $(v+\epsilon)^{-1/2}$, the inverse standard-deviation factor used in normalization.

```text
variance v --> add epsilon --> square root --> reciprocal
                   positive denominator required
```

**Theorem and proof.** The reciprocal follows item 6. Rationalize the root quotient:
$$\frac{\sqrt{x+h}-\sqrt x}{h}
=\frac1{\sqrt{x+h}+\sqrt x}\to\frac1{2\sqrt x}.$$
At zero only right increments are allowed and the quotient is $1/\sqrt h$, with no finite limit.

**Worked example, by hand.** At four, the reciprocal value is $1/4$ and its derivative $-1/16$. The square root is two and its derivative $1/4$. For a positive $v+\epsilon$, composing the reciprocal and square root gives
$$\frac{d}{dv}(v+\epsilon)^{-1/2}=-\tfrac12(v+\epsilon)^{-3/2},$$
with fixed epsilon. If $v$ depends on another input, multiply by its derivative too.

**In Python.**

`--item roots`

```python
import numpy as np
x = 4.
print(1/x, -1/x**2)
print(np.sqrt(x), 1/(2*np.sqrt(x)))
```

**[run here: actual output]**

```text
0.25 -0.0625
2.0 0.25
```

**Common mistakes.**

- Using the root derivative at zero as a finite number.
- Losing the negative sign for an inverse scale.
- Treating a variance that depends on inputs as fixed.

**Where you will use this.** Chapter 15 §15.5's LayerNorm and Chapter 18 §18.3's Adam denominator; paper §3.1's normalization and Eq. 1's fixed $1/\sqrt{d_k}$ scale.

**Exercises.**

1. ★ Differentiate $1/(x+2)$ with domain.
2. ★★ Differentiate $\sqrt{3x+1}$ where its derivative is finite.
3. ★★ Differentiate $1/\sqrt{x}$.
4. ★★★ Derive $d\sqrt{v(x)+\epsilon}/dx$ and name its assumptions.

<details><summary>Solutions</summary>

1. The result is $-1/(x+2)^2$, for $x\ne-2$.
2. Outer rate $1/(2\sqrt{3x+1})$ times inner rate three gives $3/(2\sqrt{3x+1})$, requiring $x>-1/3$.
3. Combine reciprocal and root: $-(\sqrt x)^{-2}/(2\sqrt x)=-1/(2x^{3/2})$ for $x>0$.
4. With differentiable $v$, constant epsilon, and $v(x)+\epsilon>0$ nearby, the chain rule gives $v'(x)/(2\sqrt{v(x)+\epsilon})$. The denominator's positivity is needed for a finite outer derivative.

</details>

Some model functions describe oscillation rather than monotone change.

<a id="trig"></a>
### 12. Sine and cosine: derivatives in radians

**Definition.** On the unit circle, $\cos x$ and $\sin x$ are horizontal and vertical coordinates at radian angle $x$. Their derivatives are $\cos x$ and $-\sin x$, respectively: $(\sin x)'=\cos x$, $(\cos x)'=-\sin x$.

**Why it exists / intuition.** Moving around a circle changes the position in its tangent direction. The coordinates' rates rotate relative to their values.

```text
position: (cos x, sin x)
velocity: (-sin x, cos x)   perpendicular to position
```

**Theorem and proof.** Unit-circle sector and triangle areas give $\cos h\le\sin h/h\le1$ for small positive $h$. Symmetry supplies negative $h$, so $\sin h/h\to1$. Also $(\cos h-1)/h\to0$, by rationalizing with $1+\cos h$. Substitute the angle-addition formulas into each difference quotient: sine's quotient tends to $\sin x\cdot0+\cos x\cdot1$; cosine's tends to $\cos x\cdot0-\sin x\cdot1$. Radians are essential to the sector-area inequality's scale.

**Worked example, by hand.** At zero, sine is zero with slope one; cosine is one with slope zero. If $d$ instead counts degrees, the function is $\sin(\pi d/180)$ and its slope at zero is $\pi/180$. The code prints that conversion factor. For $\sin(\omega x)$ with fixed frequency $\omega$, the slope is $\omega\cos(\omega x)$.

**In Python.**

`--item trig`

```python
import numpy as np
x = 0.
print(np.sin(x), np.cos(x), -np.sin(x))
print(f"{(np.pi/180)*np.cos(x):.6f}")
```

**[run here: actual output]**

```text
0.0 1.0 -0.0
0.017453
```

**Common mistakes.**

- Feeding degree counts into a radian formula.
- Dropping the minus sign in cosine's derivative.
- Omitting a frequency factor through the chain rule.

**Where you will use this.** Chapter 8 §8.7 and Chapter 17 §17.4's positional rotations; paper §3.5's sinusoidal positional encodings.

**Exercises.**

1. ★ Differentiate $\sin(2x)$.
2. ★★ Differentiate $\cos(x^2)$.
3. ★★ Find the second derivative of $\sin x$.
4. ★★★ Prove the circle's position and velocity are perpendicular.

<details><summary>Solutions</summary>

1. Multiply the outer cosine by two: $2\cos(2x)$.
2. Outer rate $-\sin(x^2)$ times $2x$ gives $-2x\sin(x^2)$.
3. Differentiate cosine once more to get $-\sin x$.
4. Their dot product is $\cos x(-\sin x)+\sin x\cos x=0$. Thus the derivative changes angle along the circle rather than moving radially outward to first order.

</details>

Exponentials also build smooth nonlinear gates.

<a id="sigmoid"></a>
### 13. Sigmoid and saturation

**Definition.** The sigmoid is $\sigma(x)=1/(1+e^{-x})$, mapping every finite real input into $(0,1)$; its derivative is $\sigma(x)(1-\sigma(x))$.

**Why it exists / intuition.** Sigmoid converts an unrestricted score into a bounded response. Near the extremes, a score change has little effect: this is saturation, a statement about sensitivity, not prediction correctness.

```text
output 1          ______
                 /
output 0  ______/
             large slopes near the middle
```

**Theorem and derivation.** Differentiate the reciprocal: $-(1+e^{-x})^{-2}$ times the denominator derivative $-e^{-x}$. The two signs cancel, giving $e^{-x}/(1+e^{-x})^2$. Since $1-\sigma=e^{-x}/(1+e^{-x})$, this equals $\sigma(1-\sigma)$. For $p=\sigma(x)$, complete a square: $p(1-p)=1/4-(p-1/2)^2\le1/4$. The slope is positive for every finite input and maximal at zero.

**Worked example, by hand.** Choose $x=\ln3$, so $e^{-x}=1/3$. Then $p=1/(1+1/3)=3/4$ and $p'=3/4\cdot1/4=3/16$. This logarithmic input gives exact rational outputs.

**In Python.**

`--item sigmoid`

```python
import numpy as np
x = np.log(3.)
p = 1/(1+np.exp(-x))
print(f"{p:.6f} {p*(1-p):.6f}")
```

**[run here: actual output]**

```text
0.750000 0.187500
```

**Common mistakes.**

- Confusing $p$ with $p'$.
- Assuming a confident wrong output must have a large activation derivative.
- Calling a rounded endpoint an exact finite-input sigmoid value.

**Where you will use this.** Chapter 3's activation background and Chapter 15's chain-rule practice. The original paper's FFN uses ReLU (Eq. 2), not sigmoid; sigmoid is a useful smooth precursor.

**Exercises.**

1. ★ Calculate sigmoid's value and slope at zero.
2. ★★ Derive $\sigma(-x)=1-\sigma(x)$.
3. ★★ Differentiate $\sigma(2x-1)$.
4. ★★★ Prove the derivative's maximum is $1/4$ and state equality's input.

<details><summary>Solutions</summary>

1. $e^0=1$, so the value is $1/2$ and slope $1/4$.
2. Multiply $1/(1+e^{-x})$ by $e^x/e^x$ to get $e^x/(1+e^x)$. Its complement is $1/(1+e^x)=\sigma(-x)$.
3. The result is $2\sigma(2x-1)[1-\sigma(2x-1)]$.
4. The square-completion identity bounds the slope by $1/4$, with equality exactly at $p=1/2$. Solving $1/(1+e^{-x})=1/2$ gives $e^{-x}=1$, hence $x=0$.

</details>

A related activation centers its output around zero.

<a id="tanh"></a>
### 14. Hyperbolic tangent

**Definition.** Hyperbolic tangent is $\tanh x=(e^{2x}-1)/(e^{2x}+1)$; it maps real inputs into $(-1,1)$ and has derivative $1-\tanh^2x$.

**Why it exists / intuition.** Tanh is a signed, saturating response.

```text
-1 <--------- tanh(x) ---------> 1
              slope 1 at x=0
```

**Theorem and derivation.** Set $u=e^{2x}$, with $u'=2u$. The quotient rule gives
$$\frac{2u(u+1)-(u-1)2u}{(u+1)^2}=\frac{4u}{(u+1)^2}.$$
Meanwhile $1-[(u-1)/(u+1)]^2=[(u+1)^2-(u-1)^2]/(u+1)^2$ has the same numerator $4u$. This proves the convenient derivative formula in terms of the cached output.

**Worked example, by hand.** Let $x=\ln3/2$, so $u=3$. The output is $(3-1)/(3+1)=1/2$. Its derivative is $1-(1/2)^2=3/4$. Backward can reuse the output, although rounding it to an endpoint can erase a small derivative.

**In Python.**

`--item tanh`

```python
import numpy as np
x = np.log(3.)/2
h = np.tanh(x)
print(f"{h:.6f} {1-h*h:.6f}")
```

**[run here: actual output]**

```text
0.500000 0.750000
```

**Common mistakes.**

- Using $1-\tanh x$ instead of $1-\tanh^2x$.
- Squaring the input rather than the activation.
- Forgetting to multiply by the incoming loss derivative.

**Where you will use this.** The prereq neural-network labs and Chapter 15's activation backward pattern; paper Eq. 2 uses a different activation but the same chain-rule structure.

**Exercises.**

1. ★ Find tanh's value and slope at zero.
2. ★★ An upstream derivative is $-2$ and activation $1/2$. Find the input derivative.
3. ★★ Express tanh using sigmoid.
4. ★★★ Prove tanh is odd and its derivative is even.

<details><summary>Solutions</summary>

1. The output is zero and the slope $1-0^2=1$.
2. Multiply the local slope $3/4$ by $-2$, giving $-3/2$.
3. $2\sigma(2x)-1=2e^{2x}/(1+e^{2x})-1=(e^{2x}-1)/(e^{2x}+1)$.
4. Substitute $-x$ in the exponential quotient and multiply top and bottom by $e^{2x}$ to obtain $-\tanh x$. Squaring removes that sign, so $1-\tanh^2(-x)=1-\tanh^2x$.

</details>

A useful activation need not be differentiable at every point, but we must name that exception honestly.

<a id="relu"></a>
### 15. ReLU and subgradients

**Definition.** $r(x)=\max(0,x)$ is ReLU. Its derivative is zero for $x<0$ and one for $x>0$, and does not exist at zero. For a convex scalar function, a subgradient at $a$ is a number $s$ satisfying $f(x)\ge f(a)+s(x-a)$ for every allowed $x$.

**Why it exists / intuition.** ReLU blocks negative preactivations and passes positive ones. A subgradient describes a supporting line at a corner, where there is no unique tangent slope.

```text
          /
         /    right slope 1
--------o
left slope 0   corner at zero
```

**Theorem and proof.** At zero, a ReLU subgradient must satisfy $\max(0,x)\ge sx$. For positive $x$, this requires $s\le1$. For negative $x$, it requires $s\ge0$. Conversely these two bounds make the inequality true on both sides. Thus the subgradient set is $[0,1]$. Selecting zero is a backward convention, not an ordinary derivative or a global subgradient guarantee for a nonconvex network.

**Worked example, by hand.** Inputs $(-2,0,3)$ give outputs $(0,0,3)$ and conventional backward multipliers $(0,0,1)$. Yet the central quotient at zero is $[r(h)-r(-h)]/(2h)=h/(2h)=1/2$ for positive $h$. The disagreement with the chosen zero is not a backward bug: the ordinary derivative is absent.

**In Python.**

`--item relu`

```python
import numpy as np
x = np.array([-2., 0., 3.])  # (3,)
print(np.maximum(x, 0))
print((x > 0).astype(float))
h = .125
print((max(0,h)-max(0,-h))/(2*h))
```

**[run here: actual output]**

```text
[0. 0. 3.]
[0. 0. 1.]
0.5
```

**Common mistakes.**

- Saying ReLU's mathematical derivative at zero is zero.
- Gradient-checking across a corner without noticing the changed branch.
- Assuming a blocked gradient means the entire model cannot learn.

**Where you will use this.** Chapter 15 §15.4 and the paper's FFN, Eq. 2.

**Exercises.**

1. ★ Differentiate ReLU at minus one and at two.
2. ★★ For upstream vector $(2,-3,4)$ and the example inputs, find the conventional backward vector.
3. ★★ Why does a symmetric quotient at zero not settle differentiability?
4. ★★★ Derive the subgradient set of $|x|$ at zero.

<details><summary>Solutions</summary>

1. The first point is inside the constant branch, giving zero; the second is inside the identity branch, giving one.
2. Elementwise multiplication gives $(2,-3,4)\odot(0,0,1)=(0,0,4)$.
3. The derivative definition compares each side with the center. Those slopes are zero and one. Their symmetric average can exist while they disagree.
4. Require $|x|\ge sx$. Positive $x$ gives $s\le1$; negative $x$ gives $s\ge-1$. Every $s\in[-1,1]$ satisfies both, so that interval is exactly the set.

</details>

## Chapter C: Many inputs, many outputs, one loss

> **Mental model.** A derivative maps small input changes to predicted output changes. A Jacobian stores that map. For one scalar output, its coefficients form a gradient. Forward propagation moves a proposed change; reverse propagation moves a loss sensitivity. Transposition connects these two calculations; it does not invert the function.

Sources: [045](../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) proves differentiability conditions; [046](../prereq/lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md) extends batch reductions. The [notation](../prereq/references/NOTATION.md) and [language](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md) guides support translation practice.

<a id="partials"></a>
### 16. Partial derivatives and held-fixed quantities

**Definition.** For $f:\mathbb R^n\to\mathbb R$, the partial derivative with respect to coordinate $j$ at $a$ is
$$\partial_jf(a)=\lim_{t\to0}\frac{f(a+te_j)-f(a)}t,$$
where $e_j$ is the $j$th unit coordinate vector. All other coordinates remain at their values in $a$.

**Why it exists / intuition.** We need to ask which adjustable quantity caused a change. A partial derivative isolates one coordinate, while the total derivative will account for coordinated changes.

```text
(x,y) --> vary x, freeze y --> x-slope
      --> freeze x, vary y --> y-slope
```

**Worked example, by hand.** For $f(x,y)=x^2y+3y$, hold $y$ fixed to obtain $f_x=2xy$. Hold $x$ fixed to obtain $f_y=x^2+3$. At $(2,1)$, $f=7$ and the partials are four and seven. Changing $y$ affects both terms.

Partials alone do not prove good behavior in every direction. Define $q(x,y)=xy/(x^2+y^2)$ off the origin and $q(0,0)=0$. Both axis restrictions are zero, so both origin partials are zero. Along $(t,t)$ the value is $1/2$ for every nonzero $t$, so the function is not even continuous there.

**In Python.**

`--item partials`

```python
import numpy as np
x, y = 2., 1.
print(x*x*y + 3*y)
print(np.array([2*x*y, x*x+3]))  # (2,)
```

**[run here: actual output]**

```text
7.0
[4. 7.]
```

**Common mistakes.**

- Setting the held-fixed coordinates to zero.
- Confusing $\partial f/\partial x$ with a total derivative along $y=y(x)$.
- Inferring continuity from existing coordinate partials.

**Where you will use this.** Chapters 2 §2.10 and 15 §15.10: one derivative per parameter; the weights in paper Eqs. 1–2 are independent coordinates until sharing is explicitly specified.

**Exercises.**

1. ★ Find the partials of $3x^2y+y^3$ at $(1,2)$.
2. ★★ For $f=xy$ with $y=x$, distinguish $f_x$ from the derivative along that path.
3. ★★ What is $\partial\mu/\partial x_j$ for $\mu=d^{-1}\sum_i x_i$?
4. ★★★ Derive $\partial v/\partial x_j$ for $v=d^{-1}\sum_i(x_i-\mu)^2$.

<details><summary>Solutions</summary>

1. The partials are $6xy$ and $3x^2+3y^2$, giving twelve and fifteen.
2. Holding $y$ fixed gives $f_x=y$. Along $y=x$, the function becomes $x^2$, whose derivative is $2x$: both paths change.
3. Only one summand has derivative one, so the result is $1/d$.
4. The chain rule gives $\partial_jv=(2/d)\sum_i(x_i-\mu)(\delta_{ij}-1/d)$, where $\delta_{ij}$ is one if the indices agree and zero otherwise. Since $\sum_i(x_i-\mu)=0$, the mean-dependent correction cancels. The result is $2(x_j-\mu)/d$. This is the statistic derivative needed by LayerNorm.

</details>

Collecting these partials gives a vector whose geometry explains the sign of an update.

<a id="gradient"></a>
### 17. Gradients and the direction of steepest ascent

**Definition.** The gradient is the column vector $\nabla f=(\partial_1f,\ldots,\partial_nf)^\top$. For differentiable $f$, a directional derivative along $u$ is $D_uf=\nabla f^\top u$; if $\|u\|_2=1$, it measures response per unit Euclidean distance.

**Why it exists / intuition.** A gradient combines separate coordinate experiments into one prediction for an arbitrary small move. The norm $\|u\|_2=\sqrt{\sum_j u_j^2}$ lets us compare equally long moves.

```text
            gradient (3,4)
           /
          /  unit direction (3/5,4/5)
origin --+
```

**Theorem: steepest Euclidean ascent.** For nonzero $g=\nabla f$, Cauchy–Schwarz gives $g^\top u\le\|g\|\|u\|=\|g\|$ for every unit $u$. Choosing $u=g/\|g\|$ attains equality, proving it is a maximizer. Its negative attains the minimum $-\|g\|$. If $g=0$, all first-order directional rates are zero; there is no distinguished steepest direction from this information.

**Worked example, by hand.** At $(3,4)$ for $f(x,y)=(x^2+y^2)/2$, the gradient is $(3,4)$ and its norm $\sqrt{9+16}=5$. The unit ascent direction is $(3/5,4/5)$; the directional rate is $9/5+16/5=5$. Negate that direction for rate minus five. This is a local statement. A long move in the descent direction can cross the minimum and increase the function.

**In Python.**

`--item gradient`

```python
import numpy as np
g = np.array([3., 4.])  # (2,)
u = g/np.linalg.norm(g)  # (2,)
print(u)
print(g@u, g@(-u))
```

**[run here: actual output]**

```text
[0.6 0.8]
5.0 -5.0
```

**Common mistakes.**

- Maximizing over directions without fixing their length.
- Treating a gradient as the new parameter vector.
- Forgetting that changing coordinate units changes Euclidean geometry.

**Where you will use this.** Chapter 18 §§18.1–18.3's updates and §18.6's gradient norms; paper §5.3's optimizer consumes these derivatives.

**Exercises.**

1. ★ Find steepest unit descent for gradient $(0,2)$.
2. ★★ For gradient $(3,4)$, find the directional derivative along $(1,-1)$; is it per unit distance?
3. ★★ Can a zero gradient occur at a maximum?
4. ★★★ Derive the global-norm clipping formula as projection onto a Euclidean ball.

<details><summary>Solutions</summary>

1. Normalize and negate: $(0,-1)$, with directional rate minus two.
2. The dot product is $3-4=-1$. The direction has norm $\sqrt2$, so the rate per unit distance is $-1/\sqrt2$.
3. Yes: $f=-x^2-y^2$ has gradient zero at the origin, which is its maximum.
4. To minimize $\|z-g\|$ subject to $\|z\|\le c$, keep $z=g$ if feasible. Otherwise the triangle inequality gives $\|z-g\|\ge\|g\|-\|z\|\ge\|g\|-c$. Taking $z=cg/\|g\|$ attains this bound. Thus clipping is $g\min(1,c/\|g\|)$, with zero handled directly. It bounds the gradient norm, not Adam's eventual parameter-step norm.

</details>

A scalar loss has a gradient; a vector of outputs needs a whole map.

<a id="jacobian"></a>
### 18. Jacobians: shapes and local linearization

**Definition.** For $F:\mathbb R^n\to\mathbb R^m$, its Jacobian has entries $J_{ij}=\partial F_i/\partial x_j$ and shape $(m,n)$. Total differentiability means
$$F(a+h)=F(a)+Jh+r(h),\qquad \|r(h)\|/\|h\|\to0.$$
Output coordinates label rows, input coordinates label columns.

**Why it exists / intuition.** Each output has its own set of input sensitivities. Multiplying the Jacobian by an input perturbation predicts all output changes at once.

```text
h: n inputs --> J: m rows, n columns --> Jh: m output changes
```

**Worked example, by hand.** Set $F(x,y)=(x^2+y,xy,x-2y)$. Its Jacobian is
$$J(x,y)=\begin{bmatrix}2x&1\\y&x\\1&-2\end{bmatrix}.$$
At $(2,3)$ the rows are $(4,1),(3,2),(1,-2)$. For $h=(.1,-.2)$, multiply each row: $.4-.2=.2$, $.3-.4=-.1$, and $.1+.4=.5$. Expansion gives the exact additional terms $(h_1^2,h_1h_2,0)=(.01,-.02,0)$. Each has magnitude at most $\|h\|^2$, so the remainder norm is at most $\sqrt2\|h\|^2$. Dividing by $\|h\|$ proves differentiability in every direction, not just along the axes.

For a scalar output, the Jacobian is one row, $\nabla f^\top$.

**In Python.**

`--item jacobian`

```python
import numpy as np
x, y = 2., 3.
J = np.array([[2*x, 1], [y, x], [1, -2]])  # (3,2)
h = np.array([.1, -.2])  # (2,)
print(J)
print(J@h)
print(np.array([h[0]**2, h[0]*h[1], 0]))  # (3,)
```

**[run here: actual output]**

```text
[[ 4.  1.]
 [ 3.  2.]
 [ 1. -2.]]
[ 0.2 -0.1  0.5]
[ 0.01 -0.02  0.  ]
```

**Common mistakes.**

- Reversing the input and output axes.
- Calling existing partials alone a total derivative.
- Expecting the finite linear prediction to equal a nonlinear output exactly.

**Where you will use this.** Chapters 8 §§8.3, 8.10 and 15 §§15.5–15.6; Jacobians differentiate the normalization in paper Eq. 1.

**Exercises.**

1. ★ Give the Jacobian shape for five inputs and two outputs.
2. ★★ For the example, calculate the linear change for $h=(1,-1)$.
3. ★★ What is the Jacobian of $F(x)=Ax+b$?
4. ★★★ Prove a total derivative, if it exists, is uniquely determined by coordinate partials.

<details><summary>Solutions</summary>

1. It is $(2,5)$, sending a five-component perturbation to two outputs.
2. Row products give $(3,1,3)$. The exact extra terms are $(1,-1,0)$, so the actual change is $(4,0,3)$.
3. Subtract outputs: $F(x+h)-F(x)=Ah$. The remainder is zero, so $J=A$.
4. Set $h=te_j$ in the local model and divide by $t\ne0$. The remainder divided by $t$ tends to zero, so column $j$ must equal the vector of $j$th partials. Every column is fixed; two derivative matrices cannot differ.

</details>

Now compose those maps in the same order as the functions.

<a id="vector_chain"></a>
### 19. Vector chain rules, JVPs, and VJPs

**Definition.** If $G:\mathbb R^n\to\mathbb R^m$ and $F:\mathbb R^m\to\mathbb R^p$ are differentiable, then $J_{F\circ G}(x)=J_F(G(x))J_G(x)$. A Jacobian–vector product (JVP) is $Jv$; a reverse sensitivity is $J^\top w$, the transpose of the row vector–Jacobian product (VJP) $w^\top J$.

**Why it exists / intuition.** Forward mode asks how a chosen input direction changes outputs. Reverse mode asks how every input influences a chosen scalar combination of outputs.

```text
forward change:     v --> A v --> B A v
reverse sensitivity: A^T B^T w <-- B^T w <-- w
```

**Theorem and proof.** Write the inner change as $Ah+r(h)$ with $r=o(\|h\|)$. The outer change is $Bk+s(k)$ with $s=o(\|k\|)$ and $k=Ah+r(h)$. Substitution gives $BAh+Br(h)+s(k)$. Because $\|k\|\le C\|h\|$ near zero, both remainders divided by $\|h\|$ vanish; define the second remainder to be zero at $k=0$. Hence the derivative is $BA$. For a scalar loss change, $w^\top Jh=(J^\top w)^\top h$, proving the reverse formula.

**Worked example, by hand.** Take $G(x,y)=(x+y,xy)$ and $F(u,v)=u^2+3v$. At $(1,2)$, $G=(3,2)$,
$$A=\begin{bmatrix}1&1\\2&1\end{bmatrix},\quad B=\begin{bmatrix}6&3\end{bmatrix}.$$
Thus $BA=(6+6,6+3)=(12,9)$. Direction $(1,-1)$ first becomes $(0,1)$, then three. Reverse seed one first becomes $(6,3)$, then $(12,9)$.

**In Python.**

`--item vector_chain`

```python
import numpy as np
A = np.array([[1., 1.], [2., 1.]])  # (2,2)
B = np.array([[6., 3.]])  # (1,2)
v = np.array([1., -1.])  # (2,)
print(B@A)
print(B@(A@v))
print(A.T@B.T)
```

**[run here: actual output]**

```text
[[12.  9.]]
[3.]
[[12.]
 [ 9.]]
```

**Common mistakes.**

- Multiplying Jacobians in the wrong order.
- Evaluating the outer Jacobian at the original input.
- Reading the transpose as an inverse.

**Where you will use this.** Chapter 15 §§15.6–15.8; these products compose paper Eq. 1's entire backward pass.

**Exercises.**

1. ★ Give the shape of a $p\times m$ times $m\times n$ chain.
2. ★★ With the example, compute the gradient by expanding the scalar function.
3. ★★ What does reverse seed two change?
4. ★★★ Derive the LayerNorm input Jacobian from item 16's statistic derivatives.

<details><summary>Solutions</summary>

1. The chain has shape $p\times n$: original inputs to final outputs.
2. Expand $F\circ G=(x+y)^2+3xy$. Its partials are $2(x+y)+3y$ and $2(x+y)+3x$, giving twelve and nine.
3. It doubles every sensitivity, giving $(24,18)$ at the input, while leaving forward values unchanged.
4. Let $\mu=\sum_i x_i/d$, $v=\sum_i(x_i-\mu)^2/d$, $s=\sqrt{v+\epsilon}>0$, and $\hat x_i=(x_i-\mu)/s$. Item 16 gives $\partial_j\mu=1/d$ and $\partial_jv=2(x_j-\mu)/d$, so $\partial_js=\hat x_j/d$. The quotient rule yields
$$J_{ij}=\frac1s\left(\delta_{ij}-\frac1d-\frac{\hat x_i\hat x_j}{d}\right).$$
For upstream $g$, sum $J_{ij}g_i$ over $i$: $dx=[g-\operatorname{mean}(g)-\hat x\odot\operatorname{mean}(g\odot\hat x)]/s$. Means reduce the feature axis. For $y=\gamma\odot\hat x+\beta$, first set $g=dy\odot\gamma$; shared $\gamma,\beta$ receive summed row contributions. With column vectors the outer product is $\hat x\hat x^\top$. This accounts for every direct, mean, and variance path in Chapter 15 §15.5.

</details>

Softmax is another normalization where changing one input affects every output.

<a id="softmax"></a>
### 20. Deriving the softmax Jacobian and cross-entropy gradient

**Definition.** For finite logits $z\in\mathbb R^n$, softmax has $p_i=e^{z_i}/Z$, where $Z=\sum_k e^{z_k}>0$. Its Jacobian is $J=\operatorname{diag}(p)-pp^\top$. Here $\operatorname{diag}(p)$ places $p$ on a diagonal and zeros elsewhere.

**Why it exists / intuition.** Increasing one score increases its own share and decreases competing shares. Total probability stays one, so changes cannot independently increase every component.

```text
raise z_j --> larger numerator for j
          --> larger shared denominator for every i
```

**Theorem and derivation.** The numerator derivative is $\delta_{ij}e^{z_i}$, and $\partial_jZ=e^{z_j}$. Quotient differentiation gives
$$\partial_jp_i=\frac{\delta_{ij}e^{z_i}Z-e^{z_i}e^{z_j}}{Z^2}
=p_i(\delta_{ij}-p_j).$$
For an upstream column $g$, expand $J^\top g=p\odot[g-(p^\top g)\mathbf1]$, where $\mathbf1$ is the all-ones vector. This computes a VJP without storing the full matrix. Also $J\mathbf1=0$: a common logit shift changes no probabilities.

For target weights $y_i\ge0$ with $\sum_i y_i=1$, cross-entropy is $L=-\sum_i y_i\ln p_i$. Substituting $\ln p_i=z_i-\ln Z$ gives $L=\ln Z-y^\top z$. Differentiating gives $\nabla_zL=p-y$. This includes one-hot labels and smoothed labels. Softmax's small Jacobian near saturation therefore does **not** imply a small logit gradient for a confidently wrong cross-entropy prediction.

**Worked example, by hand.** Choose $z=(0,\ln3)$. The exponentials are $(1,3)$, total four, hence $p=(1/4,3/4)$. Both diagonal derivatives are $3/16$, and both off-diagonals $-3/16$. For target $(1,0)$ the loss gradient is $(-3/4,3/4)$.

**In Python.**

`--item softmax`

```python
import numpy as np
z = np.log(np.array([1., 3.]))  # (2,)
p = softmax(z)  # (2,)
J = np.diag(p)-np.outer(p,p)  # (2,2)
print(p)
print(J)
print(np.allclose(J, central_jacobian(softmax,z), atol=1e-9, rtol=1e-7))
print(p - np.array([1., 0.]))  # (2,)
```

**[run here: actual output]**

```text
[0.25 0.75]
[[ 0.1875 -0.1875]
 [-0.1875  0.1875]]
True
[-0.75  0.75]
```

**Common mistakes.**

- Treating softmax as independent sigmoids.
- Keeping only its diagonal derivatives.
- Differentiating an all-masked row, for which no normalized distribution exists.

**Where you will use this.** Chapters 8 §§8.3–8.5 and 15 §§15.6–15.9; paper Eq. 1 and §3.4's output softmax. Fixed masks restrict the permitted categories before normalization; their excluded logits have zero sensitivity.

**Exercises.**

1. ★ Find $J$ at two equal logits.
2. ★★ Apply the example's Jacobian to $g=(1,0)$.
3. ★★★ Prove shift invariance directly from exponentials.
4. ★★★ For $p_i(\beta)=e^{\beta z_i}/Z(\beta)$, derive $dH/d\beta=-\beta\operatorname{Var}_p(z)$, with $H=-\sum_i p_i\ln p_i$.

<details><summary>Solutions</summary>

1. Then $p=(1/2,1/2)$, so $J$ has diagonal $1/4$ and off-diagonal $-1/4$.
2. The product selects the first column, $(3/16,-3/16)$, whose entries sum to zero.
3. Adding $c$ multiplies every numerator and the denominator by $e^c$. Cancellation leaves every $p_i$ unchanged; its differential form is $J\mathbf1=0$.
4. Write $\mu=\sum_i p_i z_i$. Differentiating the finite sum gives $(\ln Z)'=\mu$ and $p_i'=p_i(z_i-\mu)$. Thus $\mu'=\sum_i p_i z_i^2-\mu^2$, the probability-weighted squared spread called variance. Since $H=\ln Z-\beta\mu$, product differentiation gives $H'=\mu-\mu-\beta\mu'$. Variance is nonnegative, so for $\beta=1/T>0$, entropy decreases with inverse temperature. This is the calculus behind Chapter 16 §16.9; Part 4 develops its probability interpretation.

</details>

## Chapter D: Curvature, finite steps, and accumulation

> **Mental model.** A gradient describes tilt. Curvature describes how that tilt changes as you move. Optimization needs both because a step is finite. Integration accumulates local rates over a whole interval and will also turn probability densities into probabilities and expectations.

The deeper sources are [042, Taylor theorems](../prereq/lessons/05_calculus/042_mean_value_and_taylor_theorems.md), [047, Hessians](../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md), and [048, convex descent](../prereq/lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md). Lesson 047 proves the real symmetric spectral theorem; Part 2 supplies its matrix interpretation here.

<a id="hessian"></a>
### 21. Hessians, curvature, and conditioning

**Definition.** For a scalar function with continuous second partial derivatives, the Hessian is the Jacobian of its gradient, $H_{ij}=\partial_j(\partial_i f)$. Curvature along direction $u$ is $u^\top Hu$, the second derivative of $f(x+tu)$ at $t=0$.

**Why it exists / intuition.** Two directions can have the same current loss but very different sensitivity to a step. Elliptical contours describe this unequal curvature.

```text
shallow x direction: wide bowl
steep y direction:   narrow bowl
one common step size must respect both
```

**Theorem: symmetry.** Continuous mixed second partials are equal. To see why, take the change across a small rectangle, subtracting opposite edges, and divide by the product of its side lengths. Applying the mean value theorem in either order gives a mixed partial at an interior point. As the rectangle shrinks, continuity sends both expressions to the same limit, proving $H=H^\top$.

**Worked example, by hand.** For $f=x^2+4y^2$, $\nabla f=(2x,8y)$ and $H=\operatorname{diag}(2,8)$. The coordinate vectors are eigenvectors with eigenvalues two and eight. The positive-definite condition number is $\kappa=\lambda_{\max}/\lambda_{\min}=4$. Direction $(1,1)$ has curvature $2+8=10$ per squared path-parameter unit; normalize the direction to discuss unit-distance curvature.

**Theorem: local Hessian test.** At a stationary $C^2$ point with positive-definite Hessian, let its least eigenvalue be $\mu>0$. Taylor's theorem (next item) gives increase at least $\mu\|h\|^2/2+o(\|h\|^2)$, positive for sufficiently small nonzero $h$. This proves a strict local minimum. Negating the function gives the maximum test; opposite-sign eigenvalues give opposite changes along their eigenvectors, proving a saddle. Semidefinite cases remain inconclusive.

Large curvature ratios make a common learning rate restrictive in shallow directions. Coordinate rescaling motivates adaptive optimizers, but Adam estimates gradient moments, not Hessian eigenvalues. Warmup controls early step sizes; neither technique automatically removes ill-conditioning or proves convergence.

**In Python.**

`--item hessian`

```python
import numpy as np
H = np.diag([2., 8.])  # (2,2)
eigenvalues = np.linalg.eigvalsh(H)  # (2,)
print(eigenvalues, eigenvalues[-1]/eigenvalues[0])
print(np.array([1.,1.]) @ H @ np.array([1.,1.]))
```

**[run here: actual output]**

```text
[2. 8.] 4.0
10.0
```

**Common mistakes.**

- Ignoring mixed partials.
- Applying a positive-definite condition ratio to a singular or indefinite Hessian.
- Declaring a minimum without checking stationarity.

**Where you will use this.** Chapters 17 §17.8 and 18 §§18.2–18.4; paper §5.3 uses Adam and warmup without a Hessian-based guarantee.

**Exercises.**

1. ★ Find the Hessian of $x^2-y^2$.
2. ★★ Can positive diagonal entries coexist with negative curvature?
3. ★★ What do zero Hessian eigenvalues decide about $x^4$ at zero?
4. ★★★ Prove a symmetric positive-definite quadratic has its unique minimum at zero.

<details><summary>Solutions</summary>

1. It is $\operatorname{diag}(2,-2)$, so the origin has positive and negative curvature directions.
2. Yes: $H=[[2,4],[4,2]]$ sends $(1,-1)$ to $(-2,2)$, giving quadratic form $-4$ despite positive diagonal entries.
3. Nothing decisive: $x^4$ has a strict minimum, while $-x^4$ has a strict maximum, yet both second derivatives vanish there.
4. Write $f(x)=x^\top Hx/2$. Positive definiteness means $x^\top Hx>0$ for every nonzero $x$, while $f(0)=0$. This directly proves uniqueness and global minimality, without relying on a plot.

</details>

Taylor expansion makes the relation between tilt, curvature, and actual change precise.

<a id="taylor"></a>
### 22. First- and second-order Taylor models

**Definition.** The first-order model at $a$ is $f(a)+\nabla f(a)^\top h$; the second-order model adds $h^\top H(a)h/2$. For $C^2$ functions, the remaining error is $o(\|h\|^2)$. Here $C^2$ means continuous first and second partial derivatives nearby.

**Why it exists / intuition.** A tangent plane is a first prediction; a quadratic bowl adds the change of slope. Neither is a global replacement for an arbitrary function.

![First-order and quadratic models of the square near three](figures/math/math3_taylor.png)

**Theorem used.** If a scalar function has continuous derivatives through order $n+1$ on the segment between $a$ and $a+h$, then
$$f(a+h)=\sum_{k=0}^n\frac{f^{(k)}(a)}{k!}h^k+
\frac{f^{(n+1)}(\xi)}{(n+1)!}h^{n+1}$$
for some intermediate $\xi$. This is Taylor's theorem with Lagrange remainder; [from docs: OpenStax, Taylor's theorem](https://openstax.org/books/calculus-volume-2/pages/6-3-taylor-and-maclaurin-series). Lesson 042 proves it by repeated Rolle's theorem. Restricting a multivariable function to $g(t)=f(a+th)$ gives $g'=\nabla f^\top h$ and $g''=h^\top Hh$, deriving the vector models. Continuity of $H$ makes replacing its intermediate-point value by $H(a)$ leave $o(\|h\|^2)$.

**Worked example, by hand.** For $f=x^2$ at three with $h=1/4$, the constant term is nine, linear term $6/4=3/2$, and quadratic term $(2/2)(1/16)=1/16$. The first model is $10.5$; the second is $10.5625$, exactly the actual square. Higher derivatives vanish for this function.

**In Python.**

`--item taylor`

```python
import numpy as np
h = .25
linear = 9 + 6*h
quadratic = linear + h*h
print(linear, quadratic, (3+h)**2)
print(linear - 9, quadratic - linear)
```

**[run here: actual output]**

```text
10.5 10.5625 10.5625
1.5 0.0625
```

**Common mistakes.**

- Omitting the factor $1/2$.
- Confusing an approximation error with floating-point error.
- Assuming a smooth function equals its infinite Taylor series.

**Where you will use this.** Chapters 15 §15.10 and 18 §18.2; Taylor models explain the local reasoning behind the paper's training updates.

**Exercises.**

1. ★ Write the quadratic model of $e^h$ at zero.
2. ★★ Write that of $\ln(1+h)$.
3. ★★★ Bound the latter's error at $h=1/5$. Adapted from calculus assessment 05, problem 7.
4. ★★★ Derive central-difference error order from Taylor's theorem.

<details><summary>Solutions</summary>

1. Every derivative of exp at zero is one, giving $1+h+h^2/2$.
2. The value is zero, first derivative one, second derivative minus one: $h-h^2/2$.
3. The third derivative is $2/(1+h)^3$, positive and at most two on the segment. The polynomial is $9/50$; the positive remainder is at most $2(1/5)^3/6=1/375$. This proves an enclosure, not just numerical agreement.
4. At displacements $\pm h$, constants and quadratic terms cancel on subtraction. If the third derivative magnitude is bounded by $M$, each remainder is at most $M|h|^3/6$. Divide their difference by $2h$ to bound derivative error by $Mh^2/6$.

</details>

The local model suggests a move; a curvature bound makes its benefit provable.

<a id="descent"></a>
### 23. Gradient descent and the exact quadratic threshold

**Definition.** Gradient descent uses $x_{t+1}=x_t-\eta\nabla f(x_t)$ with learning rate $\eta>0$. A gradient is $L$-Lipschitz if $\|\nabla f(y)-\nabla f(x)\|\le L\|y-x\|$ throughout the region in question; optimization calls this $L$-smoothness.

**Why it exists / intuition.** Minimize the first-order prediction plus a movement penalty $\|h\|^2/(2\eta)$. Differentiating this quadratic in $h$ gives $g+h/\eta=0$, hence $h=-\eta g$.

```text
current point --> tangent prediction --> finite step --> recompute gradient
```

**Theorem: descent lemma.** With an $L$-Lipschitz gradient along the step's segment,
$$f(x+h)\le f(x)+g^\top h+(L/2)\|h\|^2.$$
Proof: the fundamental theorem of calculus, taught in item 25, writes the error after the linear term as $\int_0^1[\nabla f(x+sh)-g]^\top h\,ds$. Cauchy–Schwarz bounds its magnitude by $\int_0^1 Ls\|h\|^2ds=L\|h\|^2/2$. Substituting $h=-\eta g$ guarantees decrease by at least $\eta(1-L\eta/2)\|g\|^2$ when $0<\eta<2/L$ and $g\ne0$.

**Worked example, by hand.** For $f(x)=x^2$, $L=2$ and $x_{t+1}=(1-2\eta)x_t$, so induction gives $x_t=(1-2\eta)^tx_0$. From one, rates $.25,.75,1,1.25$ have multipliers $.5,-.5,-1,-1.5$. The first two converge, the third oscillates, and the last diverges. This divergence theorem requires a nonzero initial component; starting at zero stays there.

**In Python.**

`--item descent`

```python
import numpy as np
for lr in (.25, .75, 1., 1.25):
    x = 1.
    history = [x]
    for _ in range(3):
        x -= lr*2*x
        history.append(x)
    print(lr, history)
```

**[run here: actual output]**

```text
0.25 [1.0, 0.5, 0.25, 0.125]
0.75 [1.0, -0.5, 0.25, -0.125]
1.0 [1.0, -1.0, 1.0, -1.0]
1.25 [1.0, -1.5, 2.25, -3.375]
```

The question this run answers is narrow: does the multiplier $1-2\eta$ predict the sign and growth of each iterate? The four histories match it exactly, and the rate-1.0 row rules out the belief that oscillation means divergence. They do not test the threshold anywhere except on this one-dimensional function. The [🔬 Do block](#do) tests it on random rotated quadratics and measures how far a finite experiment can trust it.

**Common mistakes.**

- Calling every oscillation divergence.
- Extending a sufficient smoothness bound into a universal necessary condition.
- Updating coordinates before computing all gradients at the old state.

**Where you will use this.** Chapters 2 §2.11 and 18 §18.2; paper §5.3 uses a more elaborate update with the same need to control finite steps.

**Exercises.**

1. ★ For $f=3x^2$, give $L$ and the stable positive rate interval.
2. ★★ Which rate reaches its minimum in one step?
3. ★★★ Prove the multidimensional positive-definite quadratic threshold.
4. ★★★ Relate gradient descent to Euler's method for gradient flow; adapted from lesson 050.

<details><summary>Solutions</summary>

1. The gradient is $6x$, so $L=6$ and $0<\eta<1/3$.
2. Choose $\eta=1/6$, making multiplier zero.
3. In an orthonormal eigenbasis, each coordinate obeys $e_{i,t+1}=(1-\eta\lambda_i)e_{i,t}$. Every starting point converges exactly when every multiplier magnitude is below one, equivalent to $0<\eta<2/\lambda_{\max}$. Above it, a nonzero component in an unstable eigendirection diverges.
4. Gradient flow is $x'(s)=-\nabla f(x(s))$. Its loss rate is $-\|\nabla f\|^2\le0$ by the chain rule. Euler replaces the continuous motion over time $\eta$ by $x_{t+1}=x_t-\eta\nabla f(x_t)$. A finite Euler step need not preserve continuous decrease, as the quadratic's unstable multiplier shows.

</details>

Local decrease still does not say whether a reached point is globally best.

<a id="convexity"></a>
### 24. Convexity, stationary points, and what can be guaranteed

**Definition.** On a convex domain, a function is convex when
$$f((1-t)x+ty)\le(1-t)f(x)+tf(y),\quad0\le t\le1.$$
A domain is convex if it contains every such segment. Local minima compare nearby points; global minima compare all allowed points. A stationary point has zero gradient.

**Why it exists / intuition.** A convex graph stays below every chord. This global condition rules out a locally best value with a better value elsewhere.

```text
endpoint ------- chord ------- endpoint
              curve below
```

**Theorem.** Differentiable convex functions satisfy $f(y)\ge f(x)+\nabla f(x)^\top(y-x)$. Proof: subtract $f(x)$ in the chord inequality, divide by positive $t$, and let $t\to0$. Thus a zero gradient gives a global minimum. Every local minimum of a convex function is global: if $f(y)<f(x)$, sufficiently short segments toward $y$ would already have lower values, contradicting locality. Convexity does not ensure existence: $e^x$ approaches an unattained infimum zero.

For a $C^2$ function on an open convex domain, convexity is equivalent to a positive-semidefinite Hessian everywhere. Restrict to each line: nonnegative second derivative makes the first derivative nondecreasing and implies the tangent lower bound. Conversely, the tangent lower bound and second-order Taylor expansion force every Hessian quadratic form nonnegative.

**Worked example, by hand.** For $x^2$, chord minus curve equals $t(1-t)(x-y)^2\ge0$. Taking endpoints minus one and three with $t=1/4$ gives middle input zero, curve zero, and chord $3/4+9/4=3$. At zero, both $x^4$ and $-x^4$ have zero gradient and Hessian, yet one is a minimum and the other a maximum.

**In Python.**

`--item convexity`

```python
import numpy as np
x, y, t = -1., 3., .25
chord = (1-t)*x*x + t*y*y
middle = ((1-t)*x+t*y)**2
print(chord, middle, chord-middle)
print(np.array([.1**4, -.1**4]).round(6))  # (2,)
```

**[run here: actual output]**

```text
3.0 0.0 3.0
[ 0.0001 -0.0001]
```

**Common mistakes.**

- Declaring global convexity from one positive Hessian.
- Equating a small gradient with a good prediction model.
- Assuming neural-network objectives are jointly convex in their weights.

**Where you will use this.** Chapter 18 §18.2 and its convergence cautions; the paper does not provide a global-optimality guarantee for its network.

**Exercises.**

1. ★ Classify the origin for $x^2-y^2$.
2. ★★ Why does $x^2-x^4$ refute a global conclusion from positive local curvature?
3. ★★★ Prove a stationary convex point is globally optimal.
4. ★★★ For $f(x)=\lambda x^2/2$, derive its exact objective-gap factor under descent.

<details><summary>Solutions</summary>

1. Along the horizontal axis values increase; along the vertical axis they decrease. Thus it is a saddle, not a minimum.
2. At zero, the derivative vanishes and second derivative is two, giving a strict local minimum. At two the value is $4-16=-12$, below zero.
3. Put $\nabla f(x)=0$ in the proved tangent lower bound. For every allowed $y$, it becomes $f(y)\ge f(x)$, exactly global optimality.
4. Since $x_{t+1}=(1-\eta\lambda)x_t$, substitute into the quadratic: $f(x_{t+1})=(1-\eta\lambda)^2f(x_t)$. The minimum is zero, so this is also the gap factor, valid even when the sequence diverges.

</details>

To accumulate local changes, we need one more operation before returning to networks.

<a id="integrals"></a>
### 25. Integrals, antiderivatives, and normalizing constants

**Definition.** For continuous $f$ on $[a,b]$, the definite integral $\int_a^b f(x)\,dx$ is the limit of tagged sums $\sum_i f(\xi_i)\Delta x_i$ as their largest interval width tends to zero. Here $\xi_i$ lies in interval $i$ and $\Delta x_i$ is its width. The integral is signed accumulation.

**Why it exists / intuition.** A rate times a width gives an amount. Smaller rectangles resolve changing rates; heights alone cannot represent an accumulation.

```text
height f(x)   |__
              |  |__     sum height * width
--------------+-----+---------- x
```

**Theorem: fundamental theorem of calculus.** For continuous $f$, $F(x)=\int_a^x f(t)dt$ satisfies $F'(x)=f(x)$ inside the interval. Proof: its difference quotient is the average of $f$ over the shrinking interval from $x$ to $x+h$; continuity bounds its difference from $f(x)$ by a quantity tending to zero. If $A'=f$, then $(A-F)'=0$; the mean value theorem makes this difference constant. Therefore $\int_a^b f=A(b)-A(a)$. The mean value theorem requires continuity on a closed interval and differentiability inside; [from docs: OpenStax](https://openstax.org/books/calculus-volume-1/pages/4-4-the-mean-value-theorem).

**Worked example, by hand.** For $x^2$ on $[0,1]$ with four equal intervals, lower heights are $0,1/16,1/4,9/16$. Multiplying their sum by $1/4$ gives $7/32$. Right-endpoint heights give $15/32$. The exact integral is $[x^3/3]_0^1=1/3$.

For a probability preview, an unnormalized nonnegative density $q(x)=x$ on $[0,1]$ has $Z=\int q=1/2$. Dividing by $Z$ gives density $p(x)=2x$ with integral one. Its expectation is the weighted accumulation $\mathbb E[X]=\int xp(x)dx=2/3$. Density height is not point probability. On infinite intervals, define improper integrals through limits and require convergence: for example $\int_0^R e^{-x}dx=1-e^{-R}\to1$.

**In Python.**

`--item integrals`

```python
import numpy as np
n = 4
left = np.arange(n)/n  # (4,)
right = np.arange(1,n+1)/n  # (4,)
print(np.mean(left**2), np.mean(right**2))
print(f"integral={1/3:.6f} Z={.5:.6f} E={2/3:.6f}")
```

**[run here: actual output]**

```text
0.21875 0.46875
integral=0.333333 Z=0.500000 E=0.666667
```

**Common mistakes.**

- Omitting interval widths.
- Confusing signed integral with unsigned area.
- Treating infinity as an ordinary endpoint value.

**Where you will use this.** Part 4, Chapter 16 §16.2's expectations, and Chapter 18 §18.1's population loss. Paper Eq. 1 uses a finite normalization sum, the discrete counterpart.

**Exercises.**

1. ★ Integrate three from two to five, with rate units liters/minute.
2. ★★ Normalize $q(x)=x^2$ on $[0,1]$.
3. ★★ Find that distribution's expected value.
4. ★★★ Prove the integral of $x^2$ on $[0,1]$ from rectangle sums.

<details><summary>Solutions</summary>

1. The interval has length three minutes; multiplying gives nine liters.
2. $Z=1/3$, so $p(x)=3x^2$ inside the interval and zero outside.
3. $\mathbb E[X]=\int_0^1 3x^3dx=[3x^4/4]_0^1=3/4$.
4. For $n$ equal intervals, the right sum is $n^{-3}\sum_{k=1}^n k^2=1/3+1/(2n)+1/(6n^2)$. The left sum is $1/3-1/(2n)+1/(6n^2)$. The finite square-sum identity follows by induction. Both bounds tend to $1/3$, trapping the integral there. [Lesson 043](../prereq/lessons/05_calculus/043_integrals_as_limits_of_sums.md) supplies the full lower/upper-sum construction; [044](../prereq/lessons/05_calculus/044_fundamental_theorem_and_integration_methods.md) goes deeper into substitution, integration by parts, and improper limits.

</details>

## Chapter E: A complete backward pass and its audit

> **Mental model.** Save the forward values, seed the scalar loss with one, and work backward. Multiply along each dependency, add wherever paths meet, and update parameters only after all derivatives are ready. An audit checks derivatives, not model usefulness.

These items adapt [NN02, gradients](../prereq/research/neural_networks/02_gradients_and_backpropagation.md), [NN04, audits](../prereq/research/neural_networks/04_gradient_audits_and_numerical_failures.md), and [NN05, scalar autodiff](../prereq/research/neural_networks/05_building_a_scalar_autodiff_engine.md). The [backpropagation recreation](../prereq/documents/04_backpropagation/TUTORIAL.md) goes further into the historical sigmoid/summed-loss experiment and complete optimizer state. The [AD recreation](../prereq/documents/01_automatic_differentiation/TUTORIAL.md) develops dual numbers, seeded traces, and branch failures.

<a id="backprop"></a>
### 26. A two-layer, two-by-two network by hand

**Definition.** A two-layer network here is $a=Wx+b$, $h=\operatorname{ReLU}(a)$, $o=Vh+c$, with column vectors $x,b,h,o,c\in\mathbb R^2$ and weights $W,V\in\mathbb R^{2\times2}$. For target $y$, use scalar loss $L=\|o-y\|^2/2$, summing outputs rather than averaging them.

**Why it exists / intuition.** This is paper Eq. 2 in column convention. A hidden unit gets no prescribed answer; the output loss supplies its sensitivity through the second weight matrix.

```text
x -- W,b --> a -- ReLU --> h -- V,c --> o -- target y --> L
<------------------ sensitivities travel back ----------------
```

**Worked example, by hand.** Set
$$x=\binom12,\quad W=\begin{bmatrix}1&1\\-1&1\end{bmatrix},\quad
V=\begin{bmatrix}1&2\\0&-1\end{bmatrix},\quad b=c=\binom00,\quad y=\binom11.$$
Forward:
$$a=(1+2,-1+2)^\top=(3,1)^\top,\quad h=(3,1)^\top,$$
$$o=(3+2,0-1)^\top=(5,-1)^\top,$$
$$e=o-y=(4,-2)^\top,\qquad L=(16+4)/2=10.$$
Both ReLUs are strictly positive, so the local calculation has no kink.

Seed the loss derivative with one. Differentiating the two half-squares gives $\bar o=e=(4,-2)^\top$, where a bar means “loss derivative with respect to this value.” For the second layer, each $V_{ij}$ influences $o_i$ with rate $h_j$, so
$$\bar V=\bar o h^\top=\begin{bmatrix}4\cdot3&4\cdot1\\-2\cdot3&-2\cdot1\end{bmatrix}
=\begin{bmatrix}12&4\\-6&-2\end{bmatrix},\quad \bar c=(4,-2)^\top.$$
The hidden vector affects both outputs. Add their routes:
$$\bar h=V^\top\bar o=(1\cdot4+0(-2),2\cdot4+(-1)(-2))^\top=(4,10)^\top.$$
The ReLU multipliers are $(1,1)$, hence $\bar a=(4,10)^\top$. Now
$$\bar W=\bar a x^\top=\begin{bmatrix}4&8\\10&20\end{bmatrix},\quad
\bar b=(4,10)^\top,$$
$$\bar x=W^\top\bar a=(4-10,4+10)^\top=(-6,14)^\top.$$
The optimizer may update only $W,b,V,c$ despite computing $\bar x$.

For row batches, transpose conventions carefully: if $A=XW+b$ and upstream $G=\partial L/\partial A$, then $dX=GW^\top$, $dW=X^\top G$, $db=\sum_{\text{rows}}G$. The bias is reused in every row, so its paths add. Mean-loss denominators belong in the scalar objective exactly once.

**In Python.** The `network` helper implements these forward and backward equations with shape comments; tests perturb every input and parameter coordinate independently and compare with CPU PyTorch autograd.

`--item backprop`

```python
import numpy as np
values, gradients = network()
for name, value in values.items():
    print(name, value)
for name, value in gradients.items():
    print("d"+name, value)
```

**[run here: actual output]**

```text
a [3. 1.]
hidden [3. 1.]
output [ 5. -1.]
loss 10.0
dx [-6. 14.]
dw [[ 4.  8.]
 [10. 20.]]
db [ 4. 10.]
dv [[12.  4.]
 [-6. -2.]]
dc [ 4. -2.]
```

**Common mistakes.**

- Updating $V$ before using it in $\bar h$.
- Omitting a path or bias reduction.
- Switching sum and mean loss while keeping the old gradient.

**Where you will use this.** Chapter 15 §§15.4–15.9; paper Eq. 2 and the matrix-product portions of Eq. 1.

**Exercises.**

1. ★ Why does $\bar W_{12}=8$?
2. ★★ If the objective averages the two output half-squares, what changes?
3. ★★★ Derive all attention backward formulas using the matrix and softmax rules.
4. ★★★ Explain why residual addition and tied embeddings require accumulation.

<details><summary>Solutions</summary>

1. Changing $W_{12}$ changes the first preactivation at rate $x_2=2$. Its loss sensitivity is four, giving $4\cdot2=8$.
2. Multiply the loss and every derivative by $1/2$. The forward predictions remain unchanged; an unchanged learning rate now yields a different update.
3. Write $S=QK^\top/\sqrt{d_k}$, $A=\operatorname{softmax}_{row}(S)$, $O=AV$. For upstream $G=dO$, the product rule gives $dV=A^\top G$, $dA=GV^\top$. Apply item 20 rowwise: $dS=A\odot[dA-\operatorname{rowsum}(A\odot dA)]$, broadcasting the sum across columns. Finally $dQ=dSK/\sqrt{d_k}$ and $dK=dS^\top Q/\sqrt{d_k}$. With $Q,K:(n,d_k)$ and $V:(n,d_v)$, every gradient matches its input shape. The dimension $d_k$ is fixed, so its reciprocal-root factor is constant in these derivatives.
4. For $z=x+F(x)$, reverse propagation gives $\bar x=\bar z+J_F^\top\bar z$: one direct path plus one branch path. A shared embedding weight similarly receives contributions from every lookup and from a tied output matrix. Repeated indices require a scatter-add. Reshapes and permutations reverse their index rearrangement; they do not invent a new arithmetic derivative.

</details>

The manual backward pass is a reusable pattern. Automatic differentiation records it at the level of primitive operations.

<a id="autodiff"></a>
### 27. Forward and reverse automatic differentiation

**Definition.** Automatic differentiation (AD) evaluates known primitive derivative rules along a program's dependencies. Forward mode propagates an input tangent; reverse mode accumulates an output sensitivity. Neither approximates derivatives by displaced evaluations.

**Why it exists / intuition.** A graph records dependencies. For one scalar loss and many parameters, one reverse seed recovers all parameter derivatives. Forming a full $m\times n$ Jacobian by independent seeds instead takes $n$ forward directions or $m$ reverse output seeds.

```text
x -----> sum x+y -----> multiply -----> loss
 \----------------------^      y --> sum
x has two routes; add both backward contributions
```

**Worked example, by hand.** Let $f=(x+y)x$ at $(2,3)$. The sum is five and output ten. Reverse seed one sends five directly to $x$, and two to the sum. The sum sends that two to both inputs, yielding $(7,2)$. Forward seed $(1,0)$ gives sum tangent one and product tangent $1\cdot2+5\cdot1=7$. Both modes agree.

**Theorem: graph accumulation.** Each derivative is a sum of products over dependency paths. At a node, group those paths by their first outgoing use: each group's contribution is the local partial times its child's sensitivity. Reverse topological order ensures every child contribution has arrived before the node propagates. Induction proves the reverse algorithm. A shared input occupying two multiplication slots supplies two distinct contributions.

**In Python.** This 30-line scalar engine is adapted from prereq NN05's tape example. Records hold values and `(parent handle, local partial)` pairs. Handles identify records, not values. Append order is topological; reverse order suffices. Calls allocate fresh accumulators and validate finite values and earlier parents.

```python
class Tape:
    def __init__(self):
        self.nodes = []
    def node(self, value, parents=()):
        if not np.isfinite(value):
            raise ValueError('nonfinite value')
        for parent, partial in parents:
            if not 0 <= parent < len(self.nodes) or not np.isfinite(partial):
                raise ValueError('invalid edge')
        self.nodes.append((float(value), tuple(parents)))
        return len(self.nodes) - 1
    def add(self, a, b):
        return self.node(self.nodes[a][0] + self.nodes[b][0], ((a, 1), (b, 1)))
    def mul(self, a, b):
        x, y = self.nodes[a][0], self.nodes[b][0]
        return self.node(x*y, ((a, y), (b, x)))
    def tanh(self, a):
        y = np.tanh(self.nodes[a][0])
        return self.node(y, ((a, 1-y*y),))
    def backward(self, out, seed=1.):
        if not 0 <= out < len(self.nodes) or not np.isfinite(seed):
            raise ValueError('invalid output or seed')
        adj = [0.] * len(self.nodes)
        adj[out] = seed
        for child in range(out, -1, -1):
            if adj[child] == 0:
                continue
            for parent, partial in self.nodes[child][1]:
                adj[parent] += adj[child] * partial
        return adj
```

The following short item uses that engine:

`--item autodiff`

```python
import numpy as np
tape = Tape()
x, y = tape.node(2), tape.node(3)
out = tape.mul(tape.add(x,y),x)
adj = tape.backward(out)
print(tape.nodes[out][0], adj[x], adj[y])
print(tape.backward(out, 2)[:2])
```

**[run here: actual output]**

```text
10.0 7.0 2.0
[14.0, 4.0]
```

The tape must be rebuilt after parameter changes because local partials were evaluated at the old state. It lacks array primitives and higher-order differentiation. One traversal visits each scalar node and dependency; matrix operations have additional arithmetic costs. [From docs: Baydin et al., AD survey](https://jmlr.org/papers/v18/17-468.html), for the broader distinctions and implementations.

**Common mistakes.**

- Replacing `+=` with `=` at a shared node.
- Deduplicating repeated argument positions.
- Calling AD exact while ignoring floating-point arithmetic and branch boundaries.

**Where you will use this.** Chapter 15 §15.12's autograd comparison; all derivatives of paper Eqs. 1–2.

**Exercises.**

1. ★ What are the value and derivative of $x*x$ at three?
2. ★★ What does seed minus two do to the example?
3. ★★ Why are equal-valued independent leaves different from one shared leaf?
4. ★★★ Prove forward-mode multiplication on pairs $(a,\dot a)$, $(b,\dot b)$.

<details><summary>Solutions</summary>

1. The value is nine. Each multiplication slot contributes three, so the derivative is six.
2. It scales the gradient to $(-14,-4)$ without changing output ten. Fresh accumulators prevent contamination by an earlier call.
3. Independent leaves can vary separately and have separate partials. One shared coordinate changes every use together, so its derivative sums their contributions. Equality of current values does not identify the variables.
4. Along an input path, the product rule gives $(ab)'=\dot a b+a\dot b$. Thus the pair result is $(ab,\dot a b+a\dot b)$. Inducting over operations proves forward tangents represent the chosen directional derivative, provided the primitives and executed branch are differentiable locally.

</details>

Numerical evaluation can lose a correct derivative's signal.

<a id="numerics"></a>
### 28. Step size, cancellation, and a meaningful gradient audit

**Definition.** Truncation error is the finite-stencil approximation error; roundoff is error from finite numerical representation. Catastrophic cancellation occurs when subtracting nearby approximate values leaves a small result dominated by errors in the original values.

**Why it exists / intuition.** Smaller steps reduce Taylor error but divide numerical errors by a smaller denominator. There is usually a useful range, not a universally smallest best step.

```text
large h: curvature error <-- useful region --> tiny h: lost digits
```

**Theorem, conditional error bound.** If the exact central difference has error at most $Ah^2$ and each function evaluation has absolute error at most $\delta$, the computed difference has error at most $Ah^2+\delta/|h|$, apart from additional arithmetic rounding. The two evaluation errors contribute at most $2\delta$ to the numerator; division by $2|h|$ proves the second term. Minimizing this model gives $h=(\delta/(2A))^{1/3}$ when both constants are positive, not a universal software setting.

**Worked example, by hand.** For $f(x)=10^{16}+x^2$ at two and $h=1/8$, the exact numerator is $(17/8)^2-(15/8)^2=(289-225)/64=1$. Division by $1/4$ gives four. The large constant cancels in exact arithmetic. In the observed float calculation, the two stored losses coincide and the estimate is zero. Removing the offset recovers four. The exp sweep below separately shows truncation improving and then rounding worsening.

**In Python.**

`--item numerics`

```python
import numpy as np
for h in (1e-2, 1e-5, 1e-8, 1e-16):
    d = (np.exp(1+h)-np.exp(1-h))/(2*h)
    print(f"{h:.0e} {abs(d-np.exp(1)):.3e}")
h = .125
print(((1e16+(2+h)**2)-(1e16+(2-h)**2))/(2*h))
print(((2+h)**2-(2-h)**2)/(2*h))
print(2+1e-20 == 2)
```

**[run here: actual output]**

```text
1e-02 4.530e-05
1e-05 5.859e-11
1e-08 6.603e-09
1e-16 2.718e+00
0.0
4.0
True
```

**Common mistakes.**

- Choosing a tolerance only after seeing the discrepancy.
- Accepting a perturbation that leaves a represented input unchanged.
- Using different dropout masks in the two evaluations.

**Where you will use this.** Chapter 15 §15.10 and [Chapter 40](40_numerics_and_mixed_precision.md). Float64 checks here are diagnostic fixtures, not guarantees about a mixed-precision training run.

**Exercises.**

1. ★ If $\delta=10^{-12},h=10^{-6}$, bound the evaluation-error contribution.
2. ★★ What happens to that bound at $h=10^{-8}$?
3. ★★ Explain why a sign-flipped gradient control is weak at a stationary point.
4. ★★★ Derive an absolute-plus-relative acceptance rule and explain its two regimes.

<details><summary>Solutions</summary>

1. It is $\delta/h=10^{-6}$.
2. It grows to $10^{-4}$ despite the smaller step; this says nothing by itself about the truncation part.
3. Negating zero leaves zero. Use a predeclared fixture with nonzero signal so the control can expose a sign bug.
4. Require $|a-n|\le\mathrm{atol}+\mathrm{rtol}\max(|a|,|n|)$, with positive absolute tolerance and nonnegative relative tolerance. Near zero, the absolute term prevents division by a vanishing scale; at large magnitudes, the relative term scales the allowance. This is a declared comparison policy, not a theorem that agreement proves correctness. Check every coordinate, retain the worst discrepancy, and reject nonfinite values.

</details>

## Chapter F: Choosing and controlling updates

> **Mental model.** An optimizer combines a gradient with constraints, sampling, remembered state, and a step-size function. Specify those choices before interpreting a trajectory. Two algorithms can consume identical gradients and move differently.

<a id="constraints"></a>
### 29. Constraints and Lagrange multipliers

**Definition.** For equality constraint $h(x)=0$, the Lagrangian is $\mathcal L(x,\lambda)=f(x)-\lambda h(x)$. At a regular constrained extremum (independent constraint gradients), multiplier equations are $\nabla f=\lambda\nabla h$ and $h=0$.

**Why it exists / intuition.** Only feasible motion matters. When every tangent direction is realized by a feasible curve, the gradient must be perpendicular to those directions, hence parallel to the constraint normal. For multiple independent constraints, it lies in the span of their normals. This is a necessary condition, not a minimum certificate. The one-constraint theorem, which needs a nonzero constraint gradient, is cited [from docs: OpenStax, Lagrange multipliers](https://openstax.org/books/calculus-volume-3/pages/4-8-lagrange-multipliers). [Boyd and Vandenberghe, §5.5.3](https://web.stanford.edu/~boyd/cvxbook/) derive the same stationarity equation, extended to inequality constraints, under a different hypothesis: zero duality gap.

```text
feasible line: x+y=1       allowed direction: (1,-1)
normal: (1,1)             objective gradient aligns with normal
```

**Worked example, by hand.** Minimize $x^2+y^2$ subject to $x+y=1$. Stationarity gives $2x=\lambda=2y$, hence $x=y=1/2$, $\lambda=1$, value $1/2$. Substitution $y=1-x$ yields $2(x-1/2)^2+1/2$, certifying global minimality.

For softmax, maximize entropy plus expected score,
$$-\sum_i p_i\ln p_i+\sum_i p_i z_i,\quad \sum_i p_i=1.$$
Interior stationarity gives $-\ln p_i-1+z_i-\lambda=0$, so $p_i=e^{z_i}/\sum_j e^{z_j}$. The Hessian is diagonal with entries $-1/p_i$, proving strict concavity inside. The stationary solution is the unique global maximum, including the boundary by continuity with $0\ln0=0$ and the tangent upper bound. With an expected-score constraint instead, its multiplier scales the logits: the maximum-entropy distribution has the same exponential form. Finite logits yield positive probabilities.

**In Python.**

`--item constraints`

```python
import numpy as np
x, y, multiplier = .5, .5, 1.
print(x+y, x*x+y*y, 2*x-multiplier, 2*y-multiplier)
p = softmax(np.log(np.array([1.,3.])))  # (2,)
print(p, p.sum())
```

**[run here: actual output]**

```text
1.0 0.5 0.0 0.0
[0.25 0.75] 1.0
```

**Common mistakes.**

- Forgetting feasibility.
- Treating stationarity as classification.
- Applying regular multiplier equations to a zero constraint gradient.

**Where you will use this.** Chapter 16 §16.3's softmax and Chapter 18's objective reasoning; paper Eq. 1. [Lesson 049](../prereq/lessons/05_calculus/049_constraints_and_lagrange_multipliers.md) supplies local parametrizations and curved-constraint second variations beyond this affine example.

**Exercises.**

1. ★ Check the candidate's constraint.
2. ★★ Minimize $x^2+2y^2$ subject to $x+y=3$.
3. ★★ Why can $x^2+y^2=0$ defeat multiplier equations for minimizing $x$?
4. ★★★ Prove uniform probabilities maximize entropy with only a sum constraint.

<details><summary>Solutions</summary>

1. $1/2+1/2=1$.
2. $2x=\lambda=4y$ gives $x=2y$, then $(x,y)=(2,1)$ and value six. Substitution gives $3(x-2)^2+6$, certifying the minimum.
3. Only the origin is feasible, but the constraint gradient is zero and objective gradient $(1,0)$ is not. No multiplier works; regularity fails.
4. Stationarity gives every $\ln p_i$ equal. Normalization therefore gives $p_i=1/n$. The entropy Hessian is negative definite in the interior; its tangent upper bound and continuous boundary extension prove global maximality. Strict concavity supplies uniqueness.

</details>

Large datasets introduce a different restriction: evaluating every gradient can be too expensive.

<a id="sgd"></a>
### 30. Stochastic gradient descent and batch size

**Definition.** For empirical loss $F(\theta)=N^{-1}\sum_{i=1}^N\ell_i(\theta)$, a uniform independent minibatch of size $B$ gives $g_B=B^{-1}\sum_{b=1}^B\nabla\ell_{I_b}(\theta)$; SGD updates $\theta\leftarrow\theta-\eta g_B$.

**Why it exists / intuition.** A batch buys a cheaper, noisy direction. Expectation is the probability-weighted average over possible batch choices, at fixed parameters.

```text
same theta --> random batch --> gradient estimate
           --> another batch --> different estimate
```

**Theorem and proof.** Uniform selection gives $\mathbb E[\nabla\ell_I]=N^{-1}\sum_i\nabla\ell_i=\nabla F$. Averaging preserves that expectation. For independent draws, centered cross-products have expectation zero, so $\operatorname{Cov}(g_B)=\operatorname{Cov}(g_1)/B$. Covariance records pairwise products of centered coordinates; scalar variance is its one-coordinate case. Population objectives require justified interchange of differentiation and expectation; finite empirical sums need no such limiting theorem.

**Worked example, by hand.** Per-example gradients $(-2,0,2,4)$ average to one. Squared deviations $(9,1,1,9)$ average to five. All sixteen ordered, with-replacement pairs have mean-gradient expectation one and variance $5/2$. Enumeration checks the sampling law exactly rather than estimating it with a few random draws.

**In Python.**

`--item sgd`

```python
import numpy as np
from itertools import product
g = np.array([-2., 0., 2., 4.])  # (4,)
pairs = np.array(list(product(g, repeat=2)))  # (16,2)
means = pairs.mean(axis=1)  # (16,)
print(g.mean(), g.var())
print(means.mean(), means.var())
```

**[run here: actual output]**

```text
1.0 5.0
1.0 2.5
```

**Common mistakes.**

- Calling a biased sampling scheme uniform.
- Assuming independent-draw variance formulas for correlated batches.
- Expecting every stochastic step to lower the full loss.

**Where you will use this.** Chapter 18 §18.1 and paper §5.1's batches.

**Exercises.**

1. ★ What happens to noise standard deviation when $B$ quadruples?
2. ★★ What is the example variance at $B=4$ with replacement?
3. ★★ What if all examples are used once?
4. ★★★ Prove the scalar $1/B$ variance formula.

<details><summary>Solutions</summary>

1. Variance divides by four, so its square root halves.
2. $5/4$, by independence and averaging.
3. At fixed parameters the full empirical gradient is deterministic, so sampling variance is zero; this is not four independent replacement draws.
4. Write centered draws as $X_b$ with mean zero and variance $\sigma^2$. Expand $\mathbb E[(B^{-1}\sum_bX_b)^2]$. The $B$ diagonal terms contribute $B\sigma^2$, and independent cross terms contribute zero. Division by $B^2$ gives $\sigma^2/B$.

</details>

Remembering previous gradients changes the response to that noise and to consistent directions.

<a id="momentum"></a>
### 31. Momentum as a recurrence

**Definition.** Heavy-ball momentum here uses $v_t=\beta v_{t-1}+g_t$, $\theta_t=\theta_{t-1}-\eta v_t$, with $v_0=0$ and $0\le\beta<1$. Here $v$ is a gradient accumulator, not the signed parameter increment used in some other conventions.

**Why it exists / intuition.** Consistently signed gradients reinforce; alternating gradients partly cancel. Unrolling gives $v_t=\sum_{k=1}^t\beta^{t-k}g_k$, proved by substitution and induction.

```text
old accumulator -- times beta --+
current gradient ---------------+--> new accumulator --> step
```

**Worked example, by hand.** Minimize $\theta^2/2$ from one with $\eta=1/4,\beta=1/2$. First $g_1=1,v_1=1,\theta_1=3/4$. Next $g_2=3/4,v_2=1/2+3/4=5/4$, so $\theta_2=3/4-5/16=7/16$. Third $v_3=5/8+7/16=17/16$, so $\theta_3=7/16-17/64=11/64$. Each gradient uses the current position, not the initial one.

**In Python.**

`--item momentum`

```python
import numpy as np
x, velocity = 1., 0.
for t in range(1,4):
    gradient = x
    velocity = .5*velocity + gradient
    x -= .25*velocity
    print(t, gradient, velocity, x)
```

**[run here: actual output]**

```text
1 1.0 1.0 0.75
2 0.75 1.25 0.4375
3 0.4375 1.0625 0.171875
```

**Common mistakes.**

- Mixing accumulator and signed-velocity conventions.
- Resetting momentum when resuming a checkpoint.
- Assuming momentum always improves convergence.

**Where you will use this.** Chapter 18 §18.3; paper §5.3's Adam also remembers gradients. The prereq backpropagation recreation uses the equivalent signed-increment convention for constant learning rate.

**Exercises.**

1. ★ What happens at $\beta=0$?
2. ★★ Does a zero current gradient stop motion?
3. ★★★ Derive the accumulator limit for constant gradient $g$.
4. ★★★ Derive the position-only recurrence on $f=\lambda\theta^2/2$.

<details><summary>Solutions</summary>

1. $v_t=g_t$, recovering ordinary gradient descent.
2. Not if $v_{t-1}\ne0$ and $\beta>0$: the next accumulator is $\beta v_{t-1}$.
3. The geometric sum gives $v_t=g(1-\beta^t)/(1-\beta)$, tending to $g/(1-\beta)$. Persistent gradients therefore amplify the long-run step in this convention.
4. Since $\eta v_{t-1}=\theta_{t-2}-\theta_{t-1}$, substitution gives $\theta_t=(1+\beta-\eta\lambda)\theta_{t-1}-\beta\theta_{t-2}$. Its characteristic equation is $r^2-(1+\beta-\eta\lambda)r+\beta=0$; both root magnitudes must be below one for decay of every initial state. For $0\le\beta<1$, stability is exactly $0<\eta\lambda<2(1+\beta)$. Indeed, the polynomial has product of roots $\beta$, values $P(1)=\eta\lambda$ and $P(-1)=2(1+\beta)-\eta\lambda$. Complex conjugate roots have magnitude $\sqrt\beta<1$. For real roots, positivity at both endpoints and product below one force both inside $(-1,1)$: an outside root would require its partner beyond the same endpoint, contradicting the product bound. Conversely roots inside imply both endpoint values positive. Equality permits a root at an endpoint.

</details>

Exercise 4's stability interval is a prediction, not yet a measurement: momentum with $\beta$ should move the largest stable rate from $2/\lambda$ to $2(1+\beta)/\lambda$. The 🔬 block measures that ratio on ten random quadratics, so you can see whether the algebra survives a finite experiment and what it leaves out, such as noisy gradients.

Adaptive updates also remember gradient scale separately in every coordinate.

<a id="adam"></a>
### 32. From accumulated squares to Adam

**Definition.** Adam stores exponential averages $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, initially zero. Squares, roots, and division are coordinatewise. Set $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$ and update $\theta_t=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$, with $\epsilon>0$.

**Why it exists / intuition.** Adagrad sums past squared gradients to scale coordinates; RMSProp replaces that growing sum with a moving average so old scales fade. Adam combines this scale estimate with a gradient average.

```text
g --> signed average m -----> corrected direction --\
g*g --> square average v --> corrected scale ------- divide --> step
```

**Theorem: initialization bias.** Unrolling $m_t$ gives $(1-\beta_1)\sum_{k=1}^t\beta_1^{t-k}g_k$. If every $g_k$ has the same expectation $\mu$, its expectation is $(1-\beta_1^t)\mu$. Dividing corrects the zero-initialization bias under that assumption. The same proof applies to the second raw moment. It does not make the ratio unbiased or correct changing gradient distributions.

**Worked example, by hand.** Use prescribed gradients $(2,-1,2)$, $\beta_1=\beta_2=1/2$, $\eta=.1$, $\epsilon=10^{-8}$, and initial parameter one. These isolate the recurrence, not a quadratic trajectory. Step one gives $m=1,v=2$, corrected $(2,4)$. Step two gives $m=0,v=3/2$, corrected $(0,2)$. Step three gives $m=1,v=11/4$, corrected $(8/7,22/7)$. Substituting into the update yields the printed positions.

**In Python.**

`--item adam`

```python
import numpy as np
x, m, v = 1., 0., 0.
for t, g in enumerate((2., -1., 2.), 1):
    m, v = .5*m+.5*g, .5*v+.5*g*g
    mh, vh = m/(1-.5**t), v/(1-.5**t)
    x -= .1*mh/(np.sqrt(vh)+1e-8)
    print(f"{t} {m:.6f} {v:.6f} {mh:.6f} {vh:.6f} {x:.6f}")
```

**[run here: actual output]**

```text
1 1.000000 2.000000 2.000000 4.000000 0.900000
2 0.000000 1.500000 0.000000 2.000000 0.900000
3 1.000000 2.750000 1.142857 3.142857 0.835534
```

**Common mistakes.**

- Calling $v$ a variance; it estimates a raw second moment.
- Omitting bias correction or its step counter.
- Treating Adam as an inverse-Hessian method.

**Where you will use this.** Chapter 18 §18.3 and paper §5.3. The algorithm follows [Kingma and Ba, Algorithm 1](https://arxiv.org/abs/1412.6980); this fixture intentionally uses simpler coefficients than the Transformer paper.

**Exercises.**

1. ★ Why can $m$ vanish while $v$ remains positive?
2. ★★ What state must a checkpoint retain?
3. ★★★ Derive the effective average window scale.
4. ★★★ Explain why an L2 penalty differs from AdamW decay.

<details><summary>Solutions</summary>

1. Opposite signed gradients can cancel in $m$, while their squares reinforce in $v$.
2. Parameters, both accumulators, step count, and update/schedule configuration; a stochastic continuation also needs relevant sampler and random-generator state.
3. The weights decay as $\beta^k$. Their infinite sum is $1/(1-\beta)$, suggesting that scale for memory length, not a sharp cutoff. The exponential e-folding age is $-1/\ln\beta$ when $0<\beta<1$.
4. An L2 term $\lambda\|\theta\|^2/2$ adds $\lambda\theta$ to the gradient before Adam's averaging and coordinate scaling. AdamW instead subtracts $\eta\lambda\theta$ directly alongside the adaptive update. Under plain SGD these coincide algebraically; under Adam the nonlinear moments and denominators prevent that equivalence.

</details>

A schedule makes the learning rate itself a function with a declared domain.

<a id="schedules"></a>
### 33. Warmup, cosine decay, and inverse-square-root decay

**Definition.** A learning-rate schedule maps update index $t$ to $\eta(t)$. With peak $a>0$, warmup length $w$, and end $T>w$, linear warmup is $at/w$ on $0\le t\le w$. Thereafter use either constant $a$, cosine $a[1+\cos(\pi(t-w)/(T-w))]/2$, or inverse-root $a\sqrt{w/t}$.

**Why it exists / intuition.** Early small steps and later decay are explicit algorithmic choices. The curves meet at the peak but allocate different amounts of movement afterward.

![Warmup, cosine, and inverse-square-root schedules](figures/math/math3_schedules.png)

**Worked example, by hand.** With $a=1,w=4,T=12$, time two has rate $1/2$ and time four rate one. At eight, cosine has argument $\pi/2$ and rate $1/2$; inverse-root has rate $\sqrt{1/2}$. At twelve, cosine reaches zero while inverse-root remains $1/\sqrt3$. The helper clamps cosine to zero after its end; otherwise an unbounded cosine formula would rise again.

The paper's Eq. 3 is $d_\text{model}^{-1/2}\min(t^{-1/2},t\,w^{-3/2})$ for positive update counts. The branches meet at $t=w$, with peak $1/\sqrt{d_\text{model}w}$. Our normalized inverse-root curve has this shape; set its peak accordingly to recover the paper scale.

**In Python.**

`--item schedules`

```python
import numpy as np
t = np.array([0., 2., 4., 8., 12.])  # (5,)
ramp, cosine, inverse = schedule(t)  # each (5,)
print(ramp)
print(cosine.round(6))
print(inverse.round(6))
```

**[run here: actual output]**

```text
[0.  0.5 1.  1.  1. ]
[0.  0.5 1.  0.5 0. ]
[0.       0.5      1.       0.707107 0.57735 ]
```

**Common mistakes.**

- Confusing token count with optimizer-step count.
- Evaluating the inverse root at zero.
- Assuming warmup proves stability for an unknown changing loss surface.

**Where you will use this.** Chapter 18 §18.4, Chapter 10's schedule, and paper Eq. 3.

**Exercises.**

1. ★ Find the warmup rate halfway to its peak.
2. ★★ Is the joined inverse-root schedule differentiable at $w$?
3. ★★★ Derive the cosine derivative after warmup.
4. ★★★ Prove the paper's branch-switch time and peak.

<details><summary>Solutions</summary>

1. At $t=w/2$, $at/w=a/2$.
2. It is continuous, but the left derivative is $a/w$ and right derivative $-a/(2w)$, so they disagree.
3. Apply the chain rule: $\eta'(t)=-a\pi\sin(\pi(t-w)/(T-w))/(2(T-w))$. It is nonpositive between warmup and end, with zero derivative at both ends of that branch.
4. Equate $t^{-1/2}=tw^{-3/2}$ for positive $t,w$. Rearrangement gives $t^{3/2}=w^{3/2}$, hence $t=w$. The smaller branch rises before that point and falls after it. Substitution gives peak $d_\text{model}^{-1/2}w^{-1/2}$.

</details>

<a id="do"></a>
### 🔬 Do: measure a quadratic's divergence threshold

**Research move:** a theorem turned into a quantitative prediction, tested with a declared tolerance on seeded cases it was not built from, then extended by one controlled intervention (momentum). Item 23 proved stability exactly when $0<\eta<2/\lambda_{\max}$; the chapter's run checks only a hand-built axis-aligned case.

**Question.** On random rotated five-dimensional quadratics $f(x)=\tfrac12x^\top Hx$, does the largest learning rate that does not diverge equal $2/\lambda_{\max}(H)$? And by what factor does heavy-ball momentum with $\beta=0.9$ (item 31's accumulator convention) move that threshold?

**Prediction: write these in `work/day0/math3/log.md` before running.**

1. The measured gradient-descent threshold will be within ____% of $2/\lambda_{\max}$ for all ten quadratics (declare a tolerance; we use 1%).
2. Measured thresholds will sit above / below / on either side of ____ the theoretical value. The criterion is "norm after 2,000 updates exceeds the starting norm", so think about what happens just past the threshold, where the unstable multiplier is barely larger than one.
3. Momentum $\beta=0.9$ multiplies the stable threshold by ____ (a number). If you worked item 31's exercise 4, derive it; otherwise guess, and note whether you expected momentum to make large rates *more* or *less* dangerous.

**Design.** Ten seeded quadratics $H=Q\,\mathrm{diag}(\lambda)Q^\top$ (random orthogonal $Q$, eigenvalues uniform in $[0.5,20]$), all-ones start. Variables: learning rate (40 bisection halvings) and $\beta\in\{0,0.9\}$. Fixed: horizon of 2,000 updates, divergence rule, float64. Metrics: relative error against $2/\lambda_{\max}$, and the momentum/plain ratio. Variance source: the ten seeded spectra; report the range. The first command runs a two-dimensional version of item 23's four-rate baseline. It applies the rates $0.05,0.15,0.2,0.25$ to the two-dimensional quadratic $f(x,y)=(x^2+10y^2)/2$ from $(1,1)$ for 20 updates, so its threshold is $2/10=0.2$.

**[run here]** (about 4 seconds on a laptop CPU):

```bash
mkdir -p work/day0/math3
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math3.py --experiment | tee work/day0/math3/four_rates.txt
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/math3/thresholds.txt
import json
import numpy as np

def diverges(H, eta, beta, steps=2000):
    # item 31's convention; beta = 0 is plain gradient descent
    x = np.ones(H.shape[0]); v = np.zeros_like(x); start = np.linalg.norm(x)
    for _ in range(steps):
        v = beta * v + H @ x; x = x - eta * v
        if not np.isfinite(x).all() or np.linalg.norm(x) > 1e6 * start:
            return True
    return np.linalg.norm(x) > start

def measured_threshold(H, beta, hi):            # bisection on the learning rate, 40 halvings
    lo = 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if diverges(H, mid, beta) else (mid, hi)
    return (lo + hi) / 2

rows = []
for seed in range(10):                          # ten random rotated 5-D quadratics
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    lam = np.sort(rng.uniform(0.5, 20, size=5)); H = Q @ np.diag(lam) @ Q.T
    theory = 2 / lam[-1]
    gd = measured_threshold(H, 0.0, 10 * theory)
    hb = measured_threshold(H, 0.9, 10 * theory)
    rows.append(dict(seed=seed, lam_max=lam[-1], theory=theory, gd=gd, gd_rel_err=gd / theory - 1, hb=hb, ratio=hb / gd))
    print(f"seed {seed}  lambda_max {lam[-1]:7.3f}  2/lambda_max {theory:.5f}  measured GD {gd:.5f}"
          f" ({100 * (gd / theory - 1):+.2f}%)  momentum 0.9 {hb:.5f}  ratio {hb / gd:.3f}")
errs = [100 * r['gd_rel_err'] for r in rows]; ratios = [r['ratio'] for r in rows]
print(f"GD relative error range {min(errs):+.2f}% to {max(errs):+.2f}%;  momentum ratio range {min(ratios):.3f} to {max(ratios):.3f}")
json.dump(rows, open('work/day0/math3/thresholds.json', 'w'), indent=1)
PY
```

**What would change your mind.** Any quadratic outside your tolerance falsifies "the measured threshold is $2/\lambda_{\max}$" for this measurement procedure. Before blaming the theorem, check the procedure: horizon length, the divergence rule and the bisection bracket. A ratio outside $1.9\pm5\%$ would contradict item 31's exercise 4 derivation, $0<\eta\lambda<2(1+\beta)$, for this convention. That points to a convention mismatch in your code first: accumulator versus signed increment, or $\eta$ applied twice. If your prediction 2 was wrong, write down why a finite horizon makes the measurement biased in one direction.

**What this does not show.** These are exact quadratics with a fixed Hessian and full gradients. A neural network's curvature changes as it trains, minibatch gradients add noise, and Adam rescales coordinates, so none of this gives a Transformer learning rate. The thresholds are for divergence, not for fast progress: a rate just below $2/\lambda_{\max}$ converges slowly along the steep direction.

**Author's reference run [run here].** Read it only after scoring your prediction. Excerpt (the four-rate baseline, the worst seed, and the summary line):

```text
lr factor_y loss_after_20 x_after_20 y_after_20
0.05 0.50 0.064256078 0.358485922 0.000000954
0.15 -0.50 0.000751151 0.038759531 0.000000954
0.20 -1.00 5.000066461 0.011529215 1.000000000
0.25 -1.50 55286661.604705088 0.003171212 3325.256730080
seed 1  lambda_max  19.414  2/lambda_max 0.10302  measured GD 0.10319 (+0.16%)  momentum 0.9 0.19575  ratio 1.897
GD relative error range +0.00% to +0.16%;  momentum ratio range 1.897 to 1.900
```

Seed 1 was the worst case; every measured threshold lies at or slightly above the theoretical one. Just past $2/\lambda_{\max}$ the growth per step is tiny, and 2,000 steps cannot always detect it: this is a horizon bias, not a failure of the theorem. Momentum raised the threshold by almost exactly $1+\beta$. The four-rate baseline follows the recurrence $x_t=(1-\eta)^t$, $y_t=(1-10\eta)^t$: below the threshold both magnitudes shrink, at equality the steep coordinate persists, and above it that component grows. The observations illustrate the threshold; the recurrence proves it.

![Quadratic contours and loss traces for four learning rates](figures/math/math3_descent.png)

**Analysis questions.** Which seed had the largest error, and was its $\lambda_{\max}$ close to its second-largest eigenvalue? How would you change the horizon or the divergence rule to shrink the bias you saw, and what would that cost? What does a threshold ratio near $1+\beta$ imply about using momentum with an unchanged learning rate?

### 📓 Act: retain the reasoning and its limits

Keep the entry at `work/day0/math3/log.md` in the [research log format](../code/research/research_log_template.md): date (with timezone); question; prediction (the three lines above, written first); setup (the command, seeds 0–9, horizon, bisection count); result (the range of relative errors, the range of ratios, and the worst seed); surprise; prediction score; next. Add one hand check: for your worst seed, compute $|1-\eta\lambda_{\max}|^{2000}$ at the measured threshold and say whether 2,000 steps could have detected that growth.

**Score each prediction** as *hit*, *near* (right direction, wrong size) or *miss*, with the criterion. Prediction 2 is scored on direction only. Then explain, in two sentences, why oscillation alone did not imply divergence and why a zero gradient alone did not imply a minimum.

**Done when** this prints PASS (it fails on a fresh clone; it needs your run and your scored log):

```bash
test -s work/day0/math3/thresholds.json && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/math3/log.md && grep -Eq '1\.[0-9]{2,}' work/day0/math3/log.md && echo "math3 done-when: PASS"
```

Open questions this leaves:

- Does the $2(1+\beta)/\lambda_{\max}$ rule survive minibatch noise, or does noise lower the usable rate? Follow [Chapter 18](18_optimization_deep_dive.md), which measures optimizers on a real model.
- Does reduced precision hide a useful derivative, or move the measured threshold? See [Chapter 40](40_numerics_and_mixed_precision.md).
- Can a gradient audit catch a missing shared path before a threshold experiment wastes runs? See [Chapter 15](15_backprop_by_hand.md).
- For the continuous view, [lesson 050](../prereq/lessons/05_calculus/050_differential_equations_and_euler_error.md) proves Euler error bounds and local ODE existence beyond our gradient-flow connection.

**Submit for critique.** Write a 150-word abstract containing the objective family, the rates, the measured ranges, the analytic explanation and the limitation. Render the fixed prompt with your files and paste it with the [rubric](../code/research/rubric.md) attached:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math3/log.md ABSTRACT=work/day0/math3/abstract.md RESULTS=work/day0/math3/thresholds.txt RAW=work/day0/math3/thresholds.json > work/day0/math3/critique_prompt.txt
```

Record the critique and your response: agree, disagree with evidence, or propose a next test. Complete the [calculus core assessment](../prereq/assessments/05_calculus_core.md) before reading its [solutions](../prereq/assessments/05_calculus_core_solutions.md); its unfamiliar transfer problems go beyond repeating this book's fixtures.

**Sources.**
All URLs were opened on 2026-12-08. The evidence table is sources_checked_3_calculus_optimization.md (local/historical artifact omitted).

**Primary sources.**

1. Diederik P. Kingma and Jimmy Lei Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980>: Algorithm 1, the bias-correction derivation of §3 and the relation to AdaGrad and RMSProp in §5 (item 32).
2. Ashish Vaswani and others, “Attention Is All You Need”, NIPS 2017, <https://arxiv.org/abs/1706.03762>: Eq. 1 to 3, §3.1, §3.4, §3.5, §5.1 and §5.3 (the “Where you will use this” lines; item 33).
3. Stephen Boyd and Lieven Vandenberghe, *Convex Optimization* (Cambridge University Press, 2004), <https://web.stanford.edu/~boyd/cvxbook/>: §3.1.3 and §3.1.4, first- and second-order conditions for convexity (item 24); §5.5.3, the KKT conditions (item 29).
4. Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, “Automatic Differentiation in Machine Learning: a Survey”, *Journal of Machine Learning Research* 18(153), 2018, pp. 1–43, <https://jmlr.org/papers/v18/17-468.html> (item 27).
5. OpenStax, *Calculus Volume 1*: [§2.5](https://openstax.org/books/calculus-volume-1/pages/2-5-the-precise-definition-of-a-limit) (item 1), [§3.2](https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function) (item 2), [§4.4](https://openstax.org/books/calculus-volume-1/pages/4-4-the-mean-value-theorem) (item 25). *Calculus Volume 2*: [§6.3](https://openstax.org/books/calculus-volume-2/pages/6-3-taylor-and-maclaurin-series) (item 22). *Calculus Volume 3*: [§4.3](https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives) (items 16, 21), [§4.4](https://openstax.org/books/calculus-volume-3/pages/4-4-tangent-planes-and-linear-approximations) (item 16), [§4.6](https://openstax.org/books/calculus-volume-3/pages/4-6-directional-derivatives-and-the-gradient) (item 17), [§4.8](https://openstax.org/books/calculus-volume-3/pages/4-8-lagrange-multipliers) (item 29).
6. *NIST Digital Library of Mathematical Functions*, §4.2(iii), <https://dlmf.nist.gov/4.2.E24>: the exponential series, Eq. 4.2.19 (item 9).

**Secondary sources to expand with.**

- Gabriel Goh, “Why Momentum Really Works”, *Distill*, 2017, <https://distill.pub/2017/momentum/>: the accumulator form of momentum and the step-size range 0 < αλ < 2 + 2β on a quadratic (items 23, 31, 🔬 Do).
- *PyTorch 2.15 documentation: SGD*, <https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html>: the same accumulator convention in the library the later chapters use (item 31).

**Unverified claims.**

- The descent lemma and the 0 < η < 2/L range (item 23), the subgradient definition (item 15), the cosine schedule formula (item 33) and the cube-root step rule (item 28): each is derived or defined in the lesson; no outside page was opened.
- RMSProp replaces the growing sum with a moving average (item 32): confirmed only through the Adam paper's description; the 2012 lecture slide was not opened.
- The xy/(x²+y²) function is not continuous at the origin (item 16): the lesson's own calculation settles it; the OpenStax page is cited only for the partial derivatives and the failure of differentiability.

Next: [Math Foundations part 4 →](00_math_foundations_4_probability_statistics_information.md)
