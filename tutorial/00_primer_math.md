# Day 0 primer: math

> **Time:** ~90 min · **You need:** paper, a terminal on the laptop, the existing `.venv/bin/python`, and optional read-only SSH access to the Spark · **Deep dive:** Chapter 2 §§2.1–2.13; Chapter 8 §§8.1–8.14; Chapters 15–18. · notebook: [notebooks/nb00p_math.ipynb](../notebooks/nb00p_math.ipynb)

You can start the tutorial without remembering school mathematics. Today you need to read a formula without losing your place, estimate the size of a calculation, and check a small answer. You do not need to prove attention's derivatives today. A **formula** is a compact statement of a relationship; the letters stand for quantities that its author must define. Read it as a sentence before trying to calculate it.

This primer uses the course imported from `file.oai`. Its portable home here is [prereq/README.md](../prereq/README.md). Original course commands can mention a different directory or Python environment. For this session use this repository and its root `.venv/bin/python`; do not rebuild the imported course's environment. A **virtual environment**, shortened to venv, is a project directory containing a Python interpreter and its installed packages. The math script uses only Python's standard library, the tools supplied with Python.

Budget the session as a short orientation, a pass through the phrasebook, the guided paper-and-Python exercise, and a final experiment and check. If a symbol stops you, write its name and one example; do not postpone all of Chapter 0 until you have mastered calculus. The deeper lessons are available whenever a particular gap matters.

## 1. Mental model

> ```text
> quantity + unit -> expression -> hand calculation -> Python check -> scoped claim
>                        ^                                  |
>                        +-------- investigate disagreement-+
> ```
> **One-sentence model:** Mathematics describes quantities and relationships; Python checks a chosen numerical instance of your description.
> **Misconception:** A program returning a number proves that you asked the right question. It can execute the wrong formula perfectly.
> **One-command proof [run here]:** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic percent`
> **Actual output [run here]:** `points=12; relative=25.0%`

The proof shows that the same change has different valid descriptions. A **percentage point** is a difference between percentages. A **relative increase** divides the change by the starting value. Ask which question you mean before choosing a denominator, the bottom of a fraction. This habit comes from [prereq/references/LANGUAGE_AND_MENTAL_MODELS.md](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md); this primer adapts its quantity → words → notation → code protocol, without copying its prose.

Before evaluating a formula, circle the output, name every input, write units, and identify allowed inputs. The **domain** is the collection of inputs for which an operation is defined. Division needs a nonzero divisor. A real logarithm needs a positive input. A square matrix may still be impossible to invert. Shape and unit checks catch different errors: matching shapes do not tell you whether your features are in the right order.

## 2. The 20 things you will use every day

Each entry gives a notation you will meet in the chapters, a tiny numerical example, a one-line Python check, its observed output, and one trap. A **symbol** is a written mark such as a letter or operator. A **scalar** is one number. An **index** labels a position. The command launches the supplied script, and `--topic` selects one example; type the command in Bash, the terminal's command interpreter. Do not type Markdown backticks.

The occurrences below were checked against formulas in Chapters 2, 6, 8, 10, and 15–18. This is a reading vocabulary, not a claim that each symbol has one universal meaning. In particular, the letter `D` can mean different things in different formulas. [The notation reference](../prereq/references/NOTATION.md) is your longer phrasebook.

### 1. Equality: $=$, approximation: $\approx$

Equality says both sides have the same value; approximation says they are close under a stated tolerance, the allowed difference. On paper: $2+3=5$. A rounded decimal for $1/3$ is $0.333$, not an exact equality.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic equals`

**[run here: actual output]** `(True, True)`

**Gotcha:** Python `=` assigns a name; `==` compares values. A close comparison needs a tolerance. **Used:** Chapter 2 §2.1; Chapter 8 §8.14.

Full treatment: [Math Foundations part 1, §7](00_math_foundations_1_numbers_algebra_functions.md#7-variables-expressions-and-equations).

### 2. Subscript: $x_i$

A subscript labels one component or observation, rather than multiplying by the letter underneath. Take $x=[10,20,30]$. The second component is twenty; the list position is `1` in Python.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic subscript`

**[run here: actual output]** `20`

**Gotcha:** Mathematical indexing often begins at one; Python lists begin at zero. Read the stated bounds. **Used:** Chapter 2 §2.1; Chapter 6 §6.2.

Full treatment: [Math Foundations part 1, §24](00_math_foundations_1_numbers_algebra_functions.md#24-indices-sums-products-and-reading-eq-1).

### 3. Sum: $\Sigma$, or $\sum_{i=1}^n x_i$

Sigma means add the terms selected by the bounds, the first and last indices. For $x=[1,2,3]$, expand it as $1+2+3$. The result is a scalar.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic sum`

**[run here: actual output]** `6`

**Gotcha:** A missing index range is missing information. In matrices, identify which axis is summed. **Used:** Chapter 2 §2.3; Chapter 18 §18.1.

Full treatment: [Math Foundations part 1, §24](00_math_foundations_1_numbers_algebra_functions.md#24-indices-sums-products-and-reading-eq-1).

### 4. Product: $\Pi$, or $\prod_i p_i$

Capital pi means multiply all selected terms. Lowercase pi can instead name the circle constant. For the selected values, write $1\times2\times3$. Multiplication combines factors, the quantities being multiplied.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic product`

**[run here: actual output]** `6`

**Gotcha:** Do not confuse a product with a sum. Products of many small probabilities can become hard to represent. **Used:** Chapter 16 §16.4.

Full treatment: [Math Foundations part 1, §24](00_math_foundations_1_numbers_algebra_functions.md#24-indices-sums-products-and-reading-eq-1).

### 5. Membership: $\in$

Membership says a value belongs to a set, a collection of allowed values. Write $2\in\{1,2,3\}$. This is a claim about inclusion, not arithmetic.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic membership`

**[run here: actual output]** `True`

**Gotcha:** A set does not preserve list positions. Membership alone says nothing about probability. **Used:** Chapter 8 §8.1; Chapter 17 §17.2.

Full treatment: [Math Foundations part 1, §9](00_math_foundations_1_numbers_algebra_functions.md#9-sets-and-intervals).

### 6. Real vector: $\mathbb R^n$

Real numbers are values on the continuous number line; this notation describes a list of n real components. An element of $\mathbb R^3$ has three entries, such as $[1,2,3]$. A vector is that ordered list.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic real_vector`

**[run here: actual output]** `[1.0, 2.0, 3.0]`

**Gotcha:** The superscript here counts components ($\mathbb R^3$ is the set of all ordered triples of reals); it does not cube a number. Feature order still matters. **Used:** Chapter 8 §8.1; Chapter 17 §17.2.

Full treatment: [Math Foundations part 2, §1](00_math_foundations_2_linear_algebra.md#1-vectors-lists-arrows-functions-shapes).

### 7. Function: $f(x)$

A function is a rule assigning one output to each allowed input; parentheses mean apply the rule. Use $f(x)=2x+1$. Input one produces three; pairs of input and output become points on a graph.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic function`

**[run here: actual output]** `[(0, 1), (1, 3), (2, 5)]`

**Gotcha:** Python needs explicit multiplication: `2*x`, not `2x`. Not all functions are straight lines. **Used:** Chapter 2 §2.10; Chapter 18 §18.2.

Full treatment: [Math Foundations part 1, §13](00_math_foundations_1_numbers_algebra_functions.md#13-functions-domains-ranges-and-graphs).

### 8. Maximizing input: $\arg\max$

Argmax asks which input or position attains the largest output. Max asks for the output itself. In $[1,2,3]$ the winning value is three. Its zero-based list position is two.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic argmax`

**[run here: actual output]** `2`

**Gotcha:** A tie needs a rule, and greedy choices at individual positions need not maximize a whole sequence. **Used:** Chapter 10 §10.8; Chapter 16 §16.9.

Full treatment: [Math Foundations part 1, §15](00_math_foundations_1_numbers_algebra_functions.md#15-piecewise-functions-relu-and-extrema).

### 9. Absolute value: $|x|$

Absolute value is a scalar distance from zero, so its result cannot be negative. The number negative three lies three units from zero. Write $|-3|=3$.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic absolute`

**[run here: actual output]** `3`

**Gotcha:** Vertical bars also appear in conditional probability; read the context before choosing absolute value. **Used:** Chapter 2 §2.1; Chapter 16 §16.2.

Full treatment: [Math Foundations part 1, §20](00_math_foundations_1_numbers_algebra_functions.md#20-absolute-value-and-distance).

### 10. Length: $\lVert x\rVert$

A norm measures vector size. Here the Euclidean norm squares entries, adds them, then takes a square root. For $[3,4]$, compute $\sqrt{3^2+4^2}=\sqrt{25}$. Its length is five.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic norm`

**[run here: actual output]** `5.0`

**Gotcha:** Different norms measure size differently. Arbitrary feature coordinates need not have physical length units. **Used:** Chapter 2 §2.3; Chapter 17 §17.8.

Full treatment: [Math Foundations part 2, §5](00_math_foundations_2_linear_algebra.md#5-norms-and-unit-vectors).

### 11. Expectation: $\mathbb E[\cdot]$

Expectation is a probability-weighted mean, the sum of each possible value times its probability. Values zero and four have probabilities a quarter and three quarters. Compute $0(0.25)+4(0.75)$.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic expectation`

**[run here: actual output]** `3.0`

**Gotcha:** An expected value need not be a possible individual outcome; an average is not a promise. **Used:** Chapter 16 §16.5; Chapter 18 §18.1.

Full treatment: [Math Foundations part 4, §9](00_math_foundations_4_probability_statistics_information.md#9-expectation-and-linearity).

### 12. Natural logarithm, $\exp$, and $e$

Exp raises the natural base e to an input; the natural logarithm reverses it for positive outputs. Evaluate $\exp(1)$ and then $\log(e)$. The displayed decimal for e is rounded.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic log_exp`

**[run here: actual output]** `e=2.718282; exp(1)=2.718282; log(e)=1.000000`

**Gotcha:** `math.log` is natural log; `math.log2` uses base two. Zero and negative real inputs are excluded. **Used:** Chapter 2 §2.7; Chapter 16 §16.7.

Full treatment: [Math Foundations part 1, §22](00_math_foundations_1_numbers_algebra_functions.md#22-logarithms-bases-and-scales).

### 13. Fractions: $a/b$

A fraction divides a numerator, the top value, by a nonzero denominator. Combine fractions using a common denominator. From `prereq/assessments/01_foundations.md`, item 5: convert three eighths and five twelfths to twenty-fourths. Add nine and ten twenty-fourths.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic fractions`

**[run here: actual output]** `19/24`

**Gotcha:** Adding tops and bottoms separately is wrong. Use `Fraction` when you want exact rational arithmetic. **Used:** Chapter 2 §2.8; Chapter 10 §10.7.

Full treatment: [Math Foundations part 1, §4](00_math_foundations_1_numbers_algebra_functions.md#4-fractions-and-ratios).

### 14. Percent: $\%$

Percent means per hundred. Compare a percentage difference with a change relative to the original quantity. Assessment item 8 starts at 48 percent and ends at 60 percent. Subtract, then divide that change by the starting percent.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic percent`

**[run here: actual output]** `points=12; relative=25.0%`

**Gotcha:** A relative increase is undefined when the baseline is zero. Always name the baseline. **Used:** Chapter 10 §10.9; Chapter 18 §18.4.

Full treatment: [Math Foundations part 1, §5](00_math_foundations_1_numbers_algebra_functions.md#5-percentages-weighted-means-and-units).

### 15. Powers, scientific notation, and $\log_2$

A power repeats multiplication; scientific notation combines a coefficient and a power of ten. Log base two counts doublings. `1e-3` is one thousandth, not e minus three. Ten doublings of one reach the displayed power of two.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic scale`

**[run here: actual output]** `1e-3=0.001; 2**10=1024; log2(1024)=10.0`

**Gotcha:** Python power is `**`; `^` means a different bit operation. The `e` in a literal is not the natural base. **Used:** Chapter 10 §10.4; Chapter 8 §8.14.

Full treatment: [Math Foundations part 1, §6](00_math_foundations_1_numbers_algebra_functions.md#6-powers-roots-and-scale).

### 16. Slope: $\Delta y/\Delta x$

Delta means change. A slope measures output change per input change; a derivative is the local limiting rate. Between $(0,5)$ and $(4,13)$, divide the vertical change by the horizontal change. For squaring, inspect a tiny step near three.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic slope`

**[run here: actual output]** `secant=2.0; local=6.000100`

**Gotcha:** A finite difference approximates a derivative. A long-range average slope need not match the slope at a point. **Used:** Chapter 2 §2.10; Chapter 18 §18.2.

Full treatment: [Math Foundations part 3, §2](00_math_foundations_3_calculus_optimization.md#2-the-derivative-slope-rate-and-a-local-linear-model).

### 17. Partial derivative $\partial$ and gradient $\nabla$

A partial derivative varies one input while holding others fixed. A gradient collects the partial derivatives into a vector. For $f(x,y)=x^2+y^2$, the partials are $2x$ and $2y$. Evaluate at $(3,4)$.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic gradient`

**[run here: actual output]** `partial_x=6; gradient=[6, 8]`

**Gotcha:** The gradient points toward local increase. Subtracting a small multiple seeks decrease; it gives no global guarantee. **Used:** Chapter 2 §2.10; Chapter 15 §15.10; Chapter 18 §18.1.

Full treatment: [Math Foundations part 3, §17](00_math_foundations_3_calculus_optimization.md#17-gradients-and-the-direction-of-steepest-ascent).

### 18. Dot product: $a\cdot b$, $a^\top b$

Multiply matching components and add. Transpose, the superscript top, exchanges matrix rows and columns. For $[1,2,3]$ and $[4,5,6]$, calculate $1(4)+2(5)+3(6)$. The vector pair becomes one score.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic dot`

**[run here: actual output]** `32`

**Gotcha:** Equal component counts are required. A raw dot product also depends on the vectors' norms (entry 10), not just alignment. **Used:** Chapter 2 §2.3; Chapter 6 §6.2.

Full treatment: [Math Foundations part 2, §4](00_math_foundations_2_linear_algebra.md#4-dot-products-and-similarity).

### 19. Matrix product: $AB$, $(m\times k)(k\times n)$

A matrix is a rectangular table; matrix multiplication pairs each left row with each right column using dot products. Use $A=[[1,2],[3,4]]$, $B=[[5,6],[7,8]]$. The upper-left entry is $1(5)+2(7)$; repeat for the other slots.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic matmul`

**[run here: actual output]** `[[19, 22], [43, 50]]`

**Gotcha:** Inner dimensions must match; the result is m by n. Python list `*` is not matrix multiplication. **Used:** Chapter 2 §2.6; Chapter 8 §8.5; Chapter 17 §17.3.

Full treatment: [Math Foundations part 2, §10](00_math_foundations_2_linear_algebra.md#10-matrixmatrix-multiplication-and-cost).

### 20. Mean $\mu$, variance $\sigma^2$, and probability $p$

Mean is total divided by count. Population variance averages squared deviations from the mean. A probability is a proportion in a defined model. For $[1,2,3,4,5]$, center at the mean and average the squared distances. Three successes out of four give the displayed proportion.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --topic statistics`

**[run here: actual output]** `mean, population variance=(3.0, 2.0); proportion=0.75; softmax=[0.090031, 0.244728, 0.665241]`

**Gotcha:** Population variance divides by count; a common sample estimator divides by count minus one. Say which you report. Researchers use variance to answer one recurring question: is a difference between two runs bigger than the wobble you would see between two runs of the *same* setup? The evidence that answers it is a spread measured across seeds; the 🔬 experiment below measures how that spread depends on the number of values averaged. **Used:** Chapter 2 §§2.8–2.9; Chapter 16 §16.2; Chapter 18 §18.1.

Full treatment: [Math Foundations part 4, §11](00_math_foundations_4_probability_statistics_information.md#11-variance-and-standard-deviation).

## 3. Do it now: paper first, Python second

Spend about thirty minutes on this sequence. Stay in the laptop terminal unless the label explicitly says Spark. A **working directory** is the folder relative paths start from. The laptop's checkout in this session is `/home/learner/Research/file.transformer`; the Spark's checkout is `~/file.transformer`. The tilde abbreviates the logged-in user's home directory. Do not assume the two full paths match.

**[run here]**

```bash
cd /home/learner/Research/file.transformer
OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py
```

Do the paper work before reading the transcript below. Make a page with columns headed prediction, hand calculation, Python observation, and explanation. This adapts the closed-book → check → repair protocol from [prereq/assessments/01_foundations.md](../prereq/assessments/01_foundations.md). A discrepancy is useful evidence of a specific gap, not a verdict on your ability.

**First task: softmax of the scores `[1,2,3]`.** A **score** is an unnormalized number; **softmax** converts a finite list of scores into positive weights summing to one. Exponentiate each score and divide each exponential by their total. The stable equivalent subtracts the largest score before exponentiating; doing so cancels a common factor from top and bottom. On paper write `exp(-2)`, `exp(-1)`, `exp(0)`, their sum, and the three divisions. Predict that the largest score receives the largest weight. You may leave the exponentials symbolic until the Python check; memorizing a decimal for e is unnecessary.

**Second task: dot product.** Use the two vectors in entry 18. Write a separate product for each aligned component, then add. Circle the final scalar and explain why it is not a new vector. If you get a different result, check whether you accidentally paired entries with a different order. The same operation later scores a query against a key: a query expresses what a token is looking for, and a key describes what another token offers. Chapter 6 supplies their actual construction.

**Third task: matrix multiplication.** Draw both tables from entry 19. Draw an empty result table with the outer shape. For each output slot, underline its left row and right column. Write the two products before adding them. Do not multiply the upper-left entries alone. The output's first row reads nineteen and twenty-two in our check; those are different dot products sharing one left row. Explain aloud why compatible dimensions permit the calculation but do not establish that it represents the intended data.

**Fourth task: mean and variance.** Use the five numbers in entry 20. Add them, divide by their count, then write each signed deviation from that mean. Squaring makes negative and positive deviations contribute nonnegative amounts. Add the squares and divide by the count again. A **standard deviation** is the square root of variance and has the original unit; variance has squared units. For this task report population variance: these five values are the complete little collection we are describing, not a sample estimator for an unknown population.

**Fifth task: `log2(1024)`.** Ask “how many doublings from one?” Write a short doubling chain or work backward by halving. A logarithm converts a multiplicative distance into an additive coordinate. This is why machine-learning plots often use logarithmic scales: learning rates, dataset sizes, and compute budgets can span repeated factors. **Machine learning**, or ML, adjusts a model's parameters using data. A log axis lets a small and a large scale remain visible together, but it changes how you read gaps; the graphing primer explains that choice.

**Sixth task: compute `6ND`.** Here N means parameter count, the number of adjustable model values; D means training token count, the number of text pieces processed. Use the requested rounded N of 63 million and D of 2.5 billion. Write their scientific notation, multiply the coefficients, add the powers of ten, and include the unit. **FLOPs** are floating-point operations, arithmetic operations on approximate real-number representations. Chapter 8 §8.14 discusses this approximate training-compute rule ([Kaplan et al. 2020, §2.1](https://arxiv.org/abs/2001.08361)). It is not elapsed time; turning operations into time requires measured throughput and assumptions about the workload.

The requested rounded N is not the exact parameter count derived later in Chapter 8. Do not silently replace one with the other. The distinction between a rounded estimate and an exact count is part of reading the formula correctly.

**[run here: actual full output of the command above]**

```text
equals: (True, True)
subscript: 20
sum: 6
product: 6
membership: True
real_vector: [1.0, 2.0, 3.0]
function: [(0, 1), (1, 3), (2, 5)]
argmax: 2
absolute: 3
norm: 5.0
expectation: 3.0
log_exp: e=2.718282; exp(1)=2.718282; log(e)=1.000000
fractions: 19/24
percent: points=12; relative=25.0%
scale: 1e-3=0.001; 2**10=1024; log2(1024)=10.0
slope: secant=2.0; local=6.000100
gradient: partial_x=6; gradient=[6, 8]
dot: 32
matmul: [[19, 22], [43, 50]]
statistics: mean, population variance=(3.0, 2.0); proportion=0.75; softmax=[0.090031, 0.244728, 0.665241]
6ND=945000000000000000 FLOPs
```

Your visible result is a checked worksheet and this terminal transcript. Save the transcript if you want a durable artifact; **redirection** means the shell sends printed output into a file instead of the terminal:

**[run here; rerun verified, output saved rather than printed]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py > work/day0/p0d/math.txt
```

Now make one read-only comparison on the Spark. **SSH** is a secure remote shell connection. This invokes only standard-library arithmetic on its CPU; it neither trains a model nor asks for a GPU.

**[run on the Spark; typed in the laptop terminal]**

```bash
ssh -F /dev/null -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && OMP_NUM_THREADS=4 .venv/bin/python -c "import platform, math; print(platform.node(), platform.machine()); print(math.log2(1024)); print(6 * 63_000_000 * 2_500_000_000)"'
```

**[run on the Spark: actual output]**

```text
example-gpu-host aarch64
10.0
945000000000000000
```

The laptop is `example-gpu-host` with `x86_64` architecture; Spark reports `aarch64`, a different processor instruction family. The same arithmetic agrees. `-c` gives Python a short program; `BatchMode=yes` avoids waiting for a password. The requested default SSH command failed here because a system SSH configuration file has invalid ownership or permissions. `-F /dev/null` selects an empty client configuration for this invocation; it worked with the author's existing key and known-host entry. No configuration was edited. Chapter 27 explains normal SSH configuration; this flag is a local workaround, not an arithmetic requirement.

### 🔬 Do: how fast does doubling grow, and how fast does noise shrink?

**Question.** Every training curve in this tutorial is an average over many examples, and every comparison between two runs asks whether a difference is bigger than the noise. If you average 100 times more numbers, how much less does the average wobble from one random draw to the next?

**Research move: a seed-spread measurement.** You run the same computation under many random seeds and measure how much the answer moves. A **seed** fixes a random generator's starting state, so each seed is one reproducible "draw". The spread across seeds is the noise you will later need to beat.

**Warm-up: a rule you can check exactly.** Repeated doubling grows by the same *factor* over equal steps of the exponent. Predict the ratio between adjacent rows when the exponent advances by five, then run **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/math_check.py --powers
```

```text
n  2**n  ratio_to_previous
 0          1 -
 5         32 32
10       1024 32
15      32768 32
20    1048576 32
25   33554432 32
30 1073741824 32
```

This part is deterministic: every rerun prints the same table, so seeds would add nothing. Explain why the adjacent ratio stays fixed while the difference grows.

**Hypothesis and prediction for the experiment (write it in your log before running).** Draw `n` numbers from a standard normal distribution (mean 0, standard deviation 1) and take their mean. Repeat for 20 seeds and compute the **standard deviation** of those 20 means (the square root of their variance, item 20). Now multiply `n` by 100, from 100 to 10,000. Predict the **shrink factor**, the old standard deviation divided by the new one: about 100, about 10, or about 1 (no change)?

**Design.** The variable is `n` (100 versus 10,000). Held fixed: the distribution, the 20 seeds, and the code. Two independent batches of seeds (0–19 and 20–39) give a replicate.

**Metric.** The standard deviation of the 20 means at each `n`, and the shrink factor.

**Variance source (the error bar).** The 20 seeds themselves (the standard deviation is estimated from only 20 values, so it is itself noisy) and the difference between the two batches' shrink factors.

**Command [run here]** (under a second):

```bash
mkdir -p work/day0/math
OMP_NUM_THREADS=4 .venv/bin/python - <<'EOF' | tee work/day0/math/spread.txt
import numpy as np
for batch, seeds in (("A", range(0, 20)), ("B", range(20, 40))):
    sd = {}
    for n in (100, 10_000):
        means = [np.random.default_rng(s).normal(0.0, 1.0, n).mean() for s in seeds]
        sd[n] = np.std(means)
        print(f"batch={batch} n={n:>6} seeds=20 sd_of_means={sd[n]:.5f}")
    print(f"batch={batch} shrink_factor={sd[100] / sd[10_000]:.2f}")
EOF
```

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

**[run here]**, 2026-10-06:

```text
batch=A n=   100 seeds=20 sd_of_means=0.09318
batch=A n= 10000 seeds=20 sd_of_means=0.01180
batch=A shrink_factor=7.90
batch=B n=   100 seeds=20 sd_of_means=0.10438
batch=B n= 10000 seeds=20 sd_of_means=0.01074
batch=B shrink_factor=9.72
```

The shrink factor is about 10, not 100: 100 times more data made the average only about 10 times steadier. That is the square-root rule, `sd of the mean = 1 / √n` for this distribution (0.1 at `n = 100`, 0.01 at `n = 10,000`). The two batches disagree (7.9 versus 9.7) because 20 seeds estimate a standard deviation only roughly.

</details>

**Analysis questions.** Is your shrink factor nearer 100, 10 or 1? Square root is a power (½): how does that connect to the doubling table, where a fixed step in the exponent gave a fixed factor? If halving the noise needs four times the data, what does a tenfold noise reduction cost?

**What would change your mind.** A shrink factor near 100 in both batches would mean averaging removes noise in proportion to the amount of data, and the square-root rule would be wrong. A factor near 1 would mean the extra data did not help at all (which happens when the numbers are not independent, a real failure mode in correlated training batches).

**What this does not show.** That every average in machine learning follows `1/√n` exactly: it assumes independent draws with a finite spread. Do not infer a training runtime or a required dataset size from this table; hardware, memory and algorithms introduce other constraints.

### 📓 Act: the researcher's log

Append an entry to your Day 0 log, `work/day0/log.md` (create its parent directory when you do the exercise), in the [research log format](../code/research/research_log_template.md). Preserve your first prediction even if it was wrong.

```text
### Day 0: math, how noise shrinks with n
Date (with timezone):
Question: if n grows 100x, by what factor does the seed-to-seed spread of a mean shrink?
Prediction (written before running): shrink factor about 100 / 10 / 1 ; reason: ____
Result: batch A ____ ; batch B ____ ; raw: work/day0/math/spread.txt ; my hand/Python disagreement on the doubling table: ____
Surprise:
Prediction score (hit = both batches inside your bucket, where 100 means 50-200, 10 means 5-20 and 1 means under 2; near = one batch; miss = neither): ____
Next (one change, e.g. 200 seeds instead of 20, and predict first how much closer the batches will agree):
Critique and my response:
```

**Score the prediction** against what you wrote before running. Many careful people predict 100; if you did, write down the reasoning that led there.

**Open questions** (one line each):

1. How many seeds does a training comparison need before a difference counts? [Chapter 36 §36.4](36_experiments_one_gpu_to_many.md) compares like with like across seeds.
2. Why does a bigger batch make each gradient step less noisy, and by how much? The [Math Foundations probability course](00_math_foundations_4_probability_statistics_information.md) derives the variance of a mean; [Chapter 18](18_optimization_deep_dive.md) applies it to gradient noise and batch size.
3. When are training examples *not* independent, so the square-root rule overstates how quiet an average is? [Chapter 63](63_evaluating_research_claims.md) warns against treating correlated tokens as independent subjects.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: math/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/math/spread.txt > work/day0/math_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test "$(grep -sc shrink_factor work/day0/math/spread.txt)" -ge 2 2>/dev/null \
  && test -s work/day0/math_critique_prompt.txt \
  && sed -n '/^### Day 0: math/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 4. When it breaks

| Symptom | Likely cause | First useful action |
|---|---|---|
| `No such file` for the interpreter | Wrong checkout directory | Use the laptop `cd` line above, then retry |
| Bash rejects `print(...)` | Python entered at a shell prompt | Run the script through `.venv/bin/python` |
| Exponent answer looks unrelated | Used Python `^` | Replace with `**` and repeat a small case |
| Fraction result seems wrong | Added denominators | Rewrite both fractions with a common denominator |
| Math domain error | Logarithm of a nonpositive number | Identify the original domain before changing inputs |
| Matmul shape error | Inner dimensions differ | Label rows and columns; check the shared dimension |
| Variance differs from another tool | Different denominator convention | Compare population and sample definitions explicitly |
| SSH fails before connecting | Client configuration permissions | Use the verified `-F /dev/null` invocation; see Chapter 27 |

## 5. Go deeper

This is a repair map, not a compulsory reading list. Each row names the slower imported lesson and where the skill becomes useful in the main tutorial. Links to the numbered lessons preserve the original course provenance.

| Topic here | Imported course for depth | Tutorial use |
|---|---|---|
| Run and check an expression | [001](../prereq/lessons/01_foundations/001_learning_and_running_python.md), [002](../prereq/lessons/01_foundations/002_numbers_and_place_value.md) | Chapter 2 §2.1 |
| Signs, equality, operation order | [003](../prereq/lessons/01_foundations/003_signed_numbers_and_order.md), [007](../prereq/lessons/01_foundations/007_expressions_equations_and_inequalities.md) | Chapter 2 §§2.1, 2.10 |
| Fractions, percent, proportions, units | [004](../prereq/lessons/01_foundations/004_fractions.md), [005](../prereq/lessons/01_foundations/005_ratios_percentages_and_units.md) | Chapters 2 §2.8, 16 §16.2 |
| Powers, scientific notation, logs, exp | [006](../prereq/lessons/01_foundations/006_powers_roots_and_scale.md), [014](../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md) | Chapters 2 §2.7, 8 §8.14 |
| Functions, coordinates, slopes | [008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md), [039](../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md), [040](../prereq/lessons/05_calculus/040_product_quotient_and_chain_rules.md) | Chapters 2 §2.10, 18 §18.2 |
| Membership and real-number domains | [009](../prereq/lessons/02_algebra/009_sets_intervals_and_logic.md), [011](../prereq/lessons/02_algebra/011_polynomials_factoring_and_domains.md) | Chapter 8 §8.1 |
| Sum, product, indices, growth | [015](../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md), [019](../prereq/lessons/02_algebra/019_counting_and_combinatorics.md), [020](../prereq/lessons/02_algebra/020_graphs_and_growth_of_algorithms.md) | Chapters 16 §16.4, 18 §18.1 |
| Vectors, absolute value, norm, dot | [016](../prereq/lessons/02_algebra/016_geometry_distance_and_similarity.md), [021](../prereq/lessons/03_linear_algebra/021_vectors_and_shapes.md), [022](../prereq/lessons/03_linear_algebra/022_dot_products_norms_and_projections.md) | Chapters 2 §§2.2–2.3, 17 §17.8 |
| Tables, transpose, matmul shapes | [023](../prereq/lessons/03_linear_algebra/023_matrices_and_linear_maps.md), [030](../prereq/lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md) | Chapters 2 §§2.4–2.6, 8 §8.5 |
| Mean, variance, expectation | [054](../prereq/lessons/06_probability/054_expectation_and_conditional_expectation.md), [055](../prereq/lessons/06_probability/055_variance_covariance_and_correlation.md) | Chapters 16 §16.5, 18 §18.1 |
| Softmax, argmax, probability | [073](../prereq/lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) | Chapters 2 §2.9, 16 §§16.3, 16.9 |
| Partial derivative and gradient | [045](../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) | Chapters 15 §15.10, 18 §18.1 |

The math primer stops before solving general linear systems, proving identities, or deriving gradients. Lessons 010–013, 017–018, and 024–029 supply proofs, algebra, rotations, rank, and decompositions when Chapters 8 and 17 need them. The Python sequence 031–036 teaches language mechanics; 037–040 starts calculus. See the [course map](../prereq/README.md) to choose a gap rather than restarting all forty lessons. The imported assessment's items 8 and 18 inform our percentage and slope exercises; its full gate is deeper than today's orientation.

## ✅ Check yourself

1. What does $x_i$ mean? **Answer:** A component or observation selected by an index; its range must be defined.
2. Can a three-by-two matrix multiply a two-by-four matrix? **Answer:** Yes; the inner dimensions agree and the output is three by four. This establishes shape compatibility only.
3. Why subtract the largest score in softmax? **Answer:** It preserves the normalized weights while avoiding unnecessarily large exponentials.
4. What separates $\partial$ from $\nabla$? **Answer:** A partial is one input's local rate with other inputs fixed; the gradient collects all those rates.
5. Does matching Python output prove a formula for all inputs? **Answer:** No. It checks the chosen example. State domains and seek a derivation or a counterexample when making a general claim.

## Sources

All URLs were opened on 2026-12-08. The evidence table, with the supporting phrase from each page, is sources_checked_primer_math.md (local/historical artifact omitted). The pages under `docs.python.org/3/` describe a newer Python than the 3.13 installed here; each cited behaviour was also run on Python 3.13.5 on the laptop. The printed outputs in this primer are the repository's own runs and were not rechecked here.

**Primary sources**

1. *The Python Tutorial*, Python Software Foundation. [An Informal Introduction to Python](https://docs.python.org/3/tutorial/introduction.html): “The equal sign (`=`) is used to assign a value to a variable”; indices start at 0; `**` computes powers (entries 1, 2, 15). Accessed 2026-12-08.
2. *The Python Language Reference*, Python Software Foundation. [Expressions](https://docs.python.org/3/reference/expressions.html): `^` is bitwise XOR (entry 15, §4). [Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html): the letter `e` in a number means “times ten raised to the power of” (entry 15). Accessed 2026-12-08.
3. *The Python Standard Library*, Python Software Foundation. [`math`, Python 3.13](https://docs.python.org/3.13/library/math.html): `math.log` with one argument is the natural logarithm; `math.log2`; invalid inputs such as `log(0.0)` raise `ValueError` (entry 12, §4). [`fractions`](https://docs.python.org/3/library/fractions.html) (entry 13). [`statistics`](https://docs.python.org/3/library/statistics.html): population variance, and the sample variance “with Bessel's correction, also known as variance with N-1 degrees of freedom” (entry 20, §4). [`venv`](https://docs.python.org/3/library/venv.html): a virtual environment has its own set of installed packages and lives in a directory (opening). Accessed 2026-12-08.
4. *PyTorch 2.15 documentation: Softmax*, PyTorch Foundation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Softmax.html>: the exponential of each score divided by the sum of the exponentials, giving values in [0, 1] that sum to 1 (entry 20, §3). Accessed 2026-12-08.
5. Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu and Dario Amodei, “Scaling Laws for Neural Language Models”, arXiv:2001.08361, 2020, <https://arxiv.org/abs/2001.08361>: §2.1 defines the training compute as about 6N floating-point operations per training token, with the backward pass about twice the forward pass (§3, sixth task). The paper's N excludes the embedding parameters; the primer uses a rounded total count, so its product is an order-of-magnitude estimate. Accessed 2026-12-08.
6. OpenSSH manual pages, OpenBSD: [ssh(1)](https://man.openbsd.org/ssh) (`-F`: “If a configuration file is given on the command line, the system-wide configuration file (/etc/ssh/ssh_config) will be ignored”; a command after the destination runs on the remote host) and [ssh_config(5)](https://man.openbsd.org/ssh_config) (`BatchMode`: “user interaction such as password prompts and host key confirmation requests will be disabled”) (§3, §4). Accessed 2026-12-08.
7. OpenStax, *Introductory Statistics 2e*, [§7.1 The Central Limit Theorem for Sample Means](https://openstax.org/books/introductory-statistics-2e/pages/7-1-the-central-limit-theorem-for-sample-means-averages): the standard deviation of a sample mean is the original standard deviation “divided by the square root of n” (🔬 Do). Accessed 2026-12-08.
8. OpenStax, *Calculus Volume 3*, [§4.3 Partial Derivatives](https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives) and [§4.6 Directional Derivatives and the Gradient](https://openstax.org/books/calculus-volume-3/pages/4-6-directional-derivatives-and-the-gradient): a partial derivative holds the other inputs constant; the gradient collects the partial derivatives and points in the direction of greatest increase (entry 17). Accessed 2026-12-08.

**Secondary sources to expand with**

- OpenStax, *Calculus Volume 1*, [§1.5 Exponential and Logarithmic Functions](https://openstax.org/books/calculus-volume-1/pages/1-5-exponential-and-logarithmic-functions) and [§3.2 The Derivative as a Function](https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function): fuller treatments of entries 12, 15 and 16.
- David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *Computing Surveys*, March 1991, [reprint hosted by Oracle](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): why a decimal such as 0.333 is an approximation and how float error behaves (entry 1).
- The program's own deeper courses: [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) to [4](00_math_foundations_4_probability_statistics_information.md), linked from each entry.

**Unverified claims**

- The numbers N = 63 million and D = 2.5 billion (§3, sixth task): these are the program's own rounded inputs from Chapter 8 §8.14, not figures from a paper. Table 3 of “Attention Is All You Need” lists 65 million parameters for the base model.
- `x86_64` and `aarch64` as different processor instruction families (§3): the two names are the machines' own reports; no architecture documentation was opened.
- The matrix-product shape rule and the Euclidean norm (entries 10, 18, 19): standard definitions, checked by the primer's runs; no outside page was opened.
- The statement that `-F /dev/null` behaves as an empty client configuration (§3): the manual documents `-F none` for reading no configuration files; the `/dev/null` form is the author's recorded workaround and follows from giving an empty file.
