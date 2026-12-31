# Math Foundations, Part 4: Probability, statistics and information

> **Level:** 101 → 301. Assumes arithmetic, sums, logarithms, vectors and elementary derivatives from Math Foundations 1–3; integrals are explained as accumulated area when used.
> **Goal:** Build probability models, derive the training loss, and interpret experiments with explicit assumptions and uncertainty.
> **Code:** [math4.py](../code/math/math4.py), [CPU tests](../code/math/test_math_math4.py) · notebook: [notebooks/nb00m_4_probability_information.ipynb](../notebooks/nb00m_4_probability_information.ipynb).
> **Time:** Several study sessions: budget 12–18 hours including paper calculations, exercises and the experiment. This is a study estimate, not a measured completion time.

The [math primer](00_primer_math.md) gets you moving. This book explains the probability underneath its formulas. Probability starts with a model of possible outcomes; statistics asks what observations tell us about that model. Information theory measures uncertainty and the cost of predicting with the wrong probabilities. The connections matter: next-token training, attention scaling and an evaluation error bar all use the same expectation operator.

Read with paper beside you. Cover each solution until you have written a sample space, a denominator, or a reason a theorem applies. A successful Python run checks a finite calculation; a proof explains all cases covered by its hypotheses. All examples below are synthetic. In particular, the medical-test example is a stipulated probability model, not a claim about a clinical test.

The notation is introduced locally. Throughout, $\sum_i$ means add over the stated index values; $\prod_i$ means multiply. $\mathbb R$ is the real number line, $\in$ means “belongs to,” and $\geq$ includes equality. Uppercase $X$ describes a random variable before observation; lowercase $x$ usually denotes an observed value. A hat, as in $\hat p$, marks an estimate. $\ln$ uses base $e$; $\log_2$ uses base two. Never mix their units silently.

## Contents

- [Chapter A: Probability models](#chapter-a)
- [1. Sample spaces, events and axioms](#events)
- [2. Counting-based probability](#counting)
- [3. Conditional probability and the chain rule](#conditional)
- [4. Bayes’ rule and base rates](#bayes)
- [5. Independence and iid observations](#independence)
- [6. Random variables, PMFs and CDFs](#random_variables)
- [7. Densities and continuous variables](#density)
- [8. Joint, marginal and conditional laws](#joint)
- [Chapter B: Averages and variation](#chapter-b)
- [9. Expectation and linearity](#expectation)
- [10. Conditional expectation](#conditional_expectation)
- [11. Variance and standard deviation](#variance)
- [12. Covariance and correlation](#covariance)
- [13. Why attention divides by √d_k](#attention)
- [Chapter C: Useful distributions](#chapter-c)
- [14. Bernoulli variables and dropout](#bernoulli)
- [15. Categorical variables and one-hot targets](#categorical)
- [16. Binomial counts](#binomial)
- [17. Uniform distributions](#uniform)
- [18. Gaussian distributions](#gaussian)
- [Chapter D: Learning from samples](#chapter-d)
- [19. The law of large numbers](#lln)
- [20. The central limit theorem](#clt)
- [21. Sampling and decoding](#sampling)
- [22. Estimation, bias and n−1](#estimation)
- [23. Maximum likelihood and training](#mle)
- [24. The Bayesian view and MAP](#bayesian)
- [25. Tests, intervals and bootstrap](#inference)
- [Chapter E: Information and prediction](#chapter-e)
- [26. Entropy and perplexity](#entropy)
- [27. Cross-entropy](#cross_entropy)
- [28. KL divergence and Jensen’s inequality](#kl)
- [29. Mutual information](#mutual_information)
- [30. Softmax and maximum entropy](#max_entropy)
- [Chapter F: Sequences and experiments](#chapter-f)
- [31. Markov chains and bigrams](#markov)
- [32. Calibration](#calibration)
- [33. Monte Carlo and variance reduction](#monte_carlo)
- [34. Statistics of experiments](#experiments)
- [🔬 Do: Measure the square-root law](#do)
- [📓 Act: Keep an evidence-based log](#act)
- [Sources and routes deeper](#sources)

Run commands from the repository root using its CPU environment:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math4.py --item bayes
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math4.py --item all --save
OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest -q -p no:cacheprovider code/math/test_math_math4.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

Each Python block is the actual source selected by `--item NAME`, with its observed output marked **[run here]**. Arrays print under NumPy's six-decimal display setting in the script; numerical precision is not limited to the displayed digits. The snippets use `@` for a dot product, `**` for a power, `.sum()` for addition, and Boolean masks to select entries. No accelerator or download is needed.

<a id="chapter-a"></a>
## Chapter A: Probability models

> **Mental model.** Distribute one unit of weight over possible outcomes. Events collect weight; conditioning keeps part of the space and restores its total to one. First describe what can happen, then justify the weights. Uncertainty alone does not imply equal weights.

<a id="events"></a>
### 1. Sample spaces, events and axioms

**Definition.** A probability space is $(\Omega,\mathcal F,P)$: a sample space $\Omega$, an event family $\mathcal F$ that contains $\Omega$ and is closed under complements and countable unions, and a function $P$ satisfying nonnegativity, $P(\Omega)=1$, and countable additivity on disjoint events. An outcome $\omega$ is one member of $\Omega$; an event is a member of $\mathcal F$. On finite spaces we allow every subset.

**Why it exists / intuition.** The axioms make uncertainty internally consistent. A frequency is the proportion in an observed record; a probability is a model weight. A belief interpretation uses weights to describe uncertainty given information. Neither interpretation removes the need to state the model.

```text
Omega:   outcome 0   outcome 1   outcome 2   outcome 3
weight:      .1          .2          .3          .4
A even:       *                       *
B >= 2:                               *           *
```

$A\cap B$ means both; $A\cup B$ means at least one; $A^c$ means not $A$. Disjoint means no shared outcomes. **Theorem:** $P(A^c)=1-P(A)$ and $P(A\cup B)=P(A)+P(B)-P(A\cap B)$. Proof: partition $\Omega$ into $A,A^c$ for the first; split the union into $A\setminus B,A\cap B,B\setminus A$ for the second. Add disjoint weights. This also proves the union bound $P(A\cup B)\leq P(A)+P(B)$.

**Worked example, by hand.** Normalize weights proportional to $1,2,3,4$: their sum is ten. Thus $P(A)=(1+3)/10=.4$, $P(B)=(3+4)/10=.7$, overlap $3/10=.3$, and union $.4+.7-.3=.8$. Its complement has weight $.2$.

**In Python.** `--item events`:

```python
import numpy as np
p = np.array([1, 2, 3, 4]) / 10
A, B = np.array([True, False, True, False]), np.array([False, False, True, True])
result = [p[A].sum(), p[B].sum(), p[A & B].sum(), p[A | B].sum()]
print(np.round(result, 6))
```

**[run here]**

```text
[0.4 0.7 0.3 0.8]
```

**Common mistakes.**

- Counting an overlap twice.
- Treating a finite frequency as the exact future probability.
- Assuming probability zero always means an empty event; continuous points will disprove this.

**Where you will use this.** Chapter 16.2's probability rules and Chapter 42.1's evaluation population. Paper §3.4 requires normalized next-token probabilities; the axioms explain “normalized.”

**Exercises.** Adapted from prereq assessment 06, problem 1.

1. ★ Find the weight of outcome three.
2. ★ Find $P(A^c)$.
3. ★★ Add an outcome with zero weight. Do existing event probabilities change?
4. ★★★ Prove $A\subseteq B$ implies $P(A)\leq P(B)$.

<details><summary>Solutions</summary>

1. Its assigned weight is $4/10=.4$; outcome labels are not themselves probabilities.
2. The omitted weights are $.2+.4=.6$, also $1-.4$.
3. No. Every original sum retains its terms. New events can differ as sets while carrying identical weight.
4. Write $B=A\cup(B\setminus A)$ with disjoint pieces. Additivity gives $P(B)=P(A)+P(B\setminus A)$. The last term is nonnegative, proving the inequality without any independence assumption.

</details>

Weights sometimes follow from symmetry. To use that shortcut correctly, we must count at the resolution where symmetry actually holds.

<a id="counting"></a>
### 2. Counting-based probability

**Definition.** In a finite uniform model with $N=|\Omega|$ equally weighted outcomes, $P(A)=|A|/N$. Here $|A|$ is the number of members. For integers $0\leq k\leq n$, the binomial coefficient $\binom nk=n!/[k!(n-k)!]$ counts unordered selections of $k$ distinct objects; $n!=1\cdot2\cdots n$ and $0!=1$.

**Why it exists / intuition.** Counting replaces a long sum of identical weights. The multiplication principle counts sequential choices: if each first choice permits the same number of second choices, multiply their counts. It is a counting statement, not a probability-independence assumption.

```text
Ordered dice: (1,6) and (6,1) are two outcomes.
Recorded sum: both map to 7, collecting two weights.
```

**Theorem:** the coefficient formula counts subsets. Proof: an ordered selection has $n(n-1)\cdots(n-k+1)$ possibilities. Each unordered set occurs in $k!$ orders. Divide to remove that repetition. When objects may repeat, this argument no longer describes the experiment.

**Worked example, by hand.** Two independent fair dice have $6\cdot6=36$ ordered pairs. Sum seven occurs at $(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)$: six pairs, hence $6/36=1/6$. For a second experiment, select three of ten distinct items uniformly, with four marked. Exactly two marked can be selected in $\binom42\binom61=6\cdot6=36$ ways. Total selections: $\binom{10}3=120$. Probability $36/120=3/10$. The numerator counts compatible choices, not possible labels for the count.

**In Python.** `--item counting`:

```python
import numpy as np
from itertools import product
from math import comb
pairs = np.array(list(product(range(1, 7), repeat=2)))
print("sum seven", np.count_nonzero(pairs.sum(axis=1) == 7), "/", len(pairs))
print("two marked", comb(4, 2) * comb(6, 1), "/", comb(10, 3))
```

**[run here]**

```text
sum seven 6 / 36
two marked 36 / 120
```

**Common mistakes.**

- Declaring the possible dice sums equally likely.
- Mixing ordered numerators with unordered denominators.
- Using the replacement model after objects have been removed.

**Where you will use this.** Chapter 42's exact success-count calculations and Chapter 16.4's distinction between ordered token likelihood and count likelihood. No separate counting equation appears in the attention paper.

**Exercises.** Adapted from prereq lesson 051 and lesson 056's sampling-without-replacement exercise.

1. ★ How many ordered pairs sum to two?
2. ★★ How many triples of distinct objects can be drawn in order from ten?
3. ★★ Why divide that count by six for unordered triples?
4. ★★★ Prove $\binom nk=\binom n{n-k}$ without factorial algebra.

<details><summary>Solutions</summary>

1. Only $(1,1)$, so the probability is $1/36$ in the declared model.
2. There are ten first choices, nine second choices and eight third choices: $10\cdot9\cdot8=720$.
3. Each selected triple appears in $3!=6$ orders. Thus $720/6=120$ subsets; no subset should be counted repeatedly.
4. Map each $k$-element subset to its complement. The complement has $n-k$ elements. Complementing twice returns the original subset, so this is a one-to-one correspondence between the two collections, proving equal counts.

</details>

Removing an item changes which outcomes remain. Conditional probability formalizes that change even when nothing physical is removed.

<a id="conditional"></a>
### 3. Conditional probability and the chain rule

**Definition.** For events $A,B$ with $P(B)>0$, $P(A\mid B)=P(A\cap B)/P(B)$. The vertical bar means “given.” The denominator is the probability of the retained population.

**Why it exists / intuition.** Learning that $B$ happened deletes possibilities outside $B$ from the present calculation. The retained weights sum to $P(B)$, so divide by that total.

```text
faces:         1 2 3 | 4 5 6
retain B > 3:       | * * *
even within B:     | *   *
```

**Theorem, product and chain rules:** rearranging gives $P(A\cap B)=P(B)P(A\mid B)$. Apply it repeatedly to obtain $P(A_1,\ldots,A_T)=P(A_1)\prod_{t=2}^T P(A_t\mid A_1,\ldots,A_{t-1})$. Commas denote intersections; $T$ is the number of events. Every conditioning prefix must have positive mass. A zero-mass prefix already makes the full intersection zero; subsequent conditional ratios are undefined.

**Worked example, by hand.** A fair die conditioned on exceeding three leaves $4,5,6$. Two of these are even, giving $(2/6)/(3/6)=2/3$. Here reversing the condition happens to give the same answer because the two denominators both equal $3/6$; equality is not a general rule. In a bag with three red and two blue tokens, two uniform draws without replacement give $P(R_1,R_2)=(3/5)(2/4)=3/10$. The second factor changes after the first draw.

**In Python.** `--item conditional`:

```python
import numpy as np
faces = np.arange(1, 7)
A, B = faces % 2 == 0, faces > 3
print("P(A|B)", np.count_nonzero(A & B) / np.count_nonzero(B))
print("P(B|A)", np.count_nonzero(A & B) / np.count_nonzero(A))
print("red then red", (3 / 5) * (2 / 4))
```

**[run here]**

```text
P(A|B) 0.6666666666666666
P(B|A) 0.6666666666666666
red then red 0.3
```

**Common mistakes.**

- Reading the bar as an instruction to divide $P(A)$ by $P(B)$.
- Conditioning on zero probability using the finite ratio.
- Dropping the earlier context in a sequence without a modeling assumption.

**Where you will use this.** Chapter 16.2 and Chapter 5's autoregressive factorization. Paper §3.1's output generation uses previous outputs; the probability chain rule explains that factorization.

**Exercises.** Adapted from prereq lesson 052.

1. ★ Find $P(\text{even}\mid\text{face}\leq4)$.
2. ★ Find the reverse conditional probability.
3. ★★ Find red then blue in the bag example.
4. ★★★ Prove the conditional weights sum to one.

<details><summary>Solutions</summary>

1. Two even faces among $1,2,3,4$ gives $2/4=1/2$.
2. Among $2,4,6$, two are at most four: $2/3$. The denominators differ now.
3. After red, two blue remain among four tokens, giving $(3/5)(2/4)=3/10$.
4. In a finite space sum $p(\omega)/P(B)$ over $\omega\in B$. The numerator sum is exactly $P(B)$ by definition, so the quotient is one. Nonnegativity is preserved; disjoint additivity also survives division by this fixed positive constant.

</details>

We can calculate a test result given a hidden state. To infer the hidden state from the result, we need to reverse conditioning correctly.

<a id="bayes"></a>
### 4. Bayes’ rule and base rates

**Definition.** For a partition into hypotheses $H_j$ and evidence $E$ with positive total probability, Bayes’ rule is

$$P(H_j\mid E)=\frac{P(E\mid H_j)P(H_j)}{\sum_iP(E\mid H_i)P(H_i)}.$$

The prior $P(H_j)$ is the weight before this evidence; the likelihood $P(E\mid H_j)$ scores the evidence under that hypothesis; the posterior conditions on the evidence. Zero-prior cells can be omitted from the sum.

**Why it exists / intuition.** Most members of a large group can outnumber many members of a small group. “A test catches disease” and “a positive test indicates disease” have different denominators.

```text
Synthetic population      positive   negative
Disease                        18          2
No disease                     99       1881
```

**Theorem and derivation.** The partition splits $E$ into disjoint $E\cap H_i$, so total probability is $P(E)=\sum_iP(E\mid H_i)P(H_i)$. Substitute this denominator and $P(E\cap H_j)=P(E\mid H_j)P(H_j)$ into the conditional definition. Bayes is derived bookkeeping, not an extra axiom.

**Worked example, by hand.** In the synthetic table, disease prevalence is $20/2000=1/100$, sensitivity $18/20=9/10$, and false-positive probability $99/1980=1/20$. Positive mass is $(9/10)(1/100)+(1/20)(99/100)=117/2000$. Among positives, $18/117=2/13$ have disease. Among negatives, $2/(2+1881)=2/1883$ do. The table is adapted from prereq lesson 052's inspection example, relabeled to expose the familiar medical-test denominator trap.

**In Python.** `--item bayes`:

```python
import numpy as np
counts = np.array([[18, 2], [99, 1881]])  # disease rows, test columns
print("positive", counts[:, 0].sum())
print("posterior", counts[0, 0] / counts[:, 0].sum())
print("negative posterior", counts[0, 1] / counts[:, 1].sum())
```

**[run here]**

```text
positive 117
posterior 0.15384615384615385
negative posterior 0.0010621348911311736
```

**Common mistakes.**

- Replacing the posterior with sensitivity.
- Reusing a posterior after prevalence changes.
- Treating association as evidence of a causal intervention.

**Where you will use this.** Chapter 35's RAG retrieval and Chapter 42.6's model judges: a detector's true-positive rate alone does not determine the precision of accepted passages or answers. The attention paper does not claim a Bayesian detector model.

**Exercises.** Adapted from prereq lesson 052 and project 04.

1. ★ What fraction of positives are false positives?
2. ★★ Keep the test rates but set prevalence to one half. Derive the posterior.
3. ★★ Why might those test rates also change across populations?
4. ★★★ Derive posterior odds as prior odds times a likelihood ratio.

<details><summary>Solutions</summary>

1. $99/117=11/13$, the complement of $2/13$.
2. The numerator is $(9/10)(1/2)$. Divide by itself plus $(1/20)(1/2)$ to get $18/19$. This explicitly holds the conditional rates fixed.
3. The new population may have different cases, measurement conditions or difficulty. Bayes does not prove transportability of the likelihoods.
4. Divide $P(H\mid E)$ by $P(H^c\mid E)$. Their evidence denominators cancel, leaving $[P(H)/P(H^c)][P(E\mid H)/P(E\mid H^c)]$, provided the denominators are positive. This states exactly which odds and likelihood direction are used.

</details>

Conditioning sometimes changes nothing. That special property is independence, and it is stronger than merely collecting observations in separate rows.

<a id="independence"></a>
### 5. Independence and iid observations

**Definition.** Events $A,B$ are independent when $P(A\cap B)=P(A)P(B)$. Discrete variables are mutually independent when their joint probabilities factor for every value tuple. “Iid” means independent and identically distributed: mutual factorization plus one common marginal law.

**Why it exists / intuition.** Independence licenses multiplication of separate probabilities. Identical distributions license one shared parameter. Neither follows from identical file formats or separate calls to a data loader.

```text
Independent draws:   new outcome -> row 1; new outcome -> row 2
Duplicate rows:      one outcome -> row 1 and row 2
```

For positive $P(B)$, independence is equivalent to $P(A\mid B)=P(A)$: divide the factorization by $P(B)$. Disjoint positive-probability events cannot be independent because their intersection is zero while the product is positive.

**Worked example, by hand.** Take fair independent bits $X,Y$ and let $Z$ be their XOR, meaning one when they differ. The four triples are $000,011,101,110$, each weighted $1/4$. Each variable equals one in two rows, so its mean is $1/2$. Every pair has four equally likely value pairs and is independent. Yet $P(X=Y=Z=1)=0$, while multiplying the marginal probabilities gives $1/8$. Pairwise independence has missed a three-variable constraint.

**In Python.** `--item independence`:

```python
import numpy as np
xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
x, y = xy.T
z = x ^ y
print("means", np.array([x.mean(), y.mean(), z.mean()]))
print("pair and triple", np.mean((x == 1) & (y == 1)), np.mean((x == 1) & (y == 1) & (z == 1)))
```

**[run here]**

```text
means [0.5 0.5 0.5]
pair and triple 0.25 0.0
```

**Common mistakes.**

- Equating disjoint with independent.
- Equating uncorrelated with independent.
- Assuming shuffled overlapping text windows are iid; shuffling changes order, not shared information.

**Where you will use this.** Chapter 18's batch-noise argument and Chapter 42.1's standard errors. Paper §3.2.1 footnote 4 assumes independent query/key components for its variance argument, not as a measured universal fact about trained models.

**Exercises.** Adapted from prereq project 04's XOR rejection control.

1. ★ Find $P(X=1,Z=1)$ in the table.
2. ★★ Why does copying one Bernoulli bit into every row defeat averaging?
3. ★★ Does independent imply identically distributed?
4. ★★★ Prove independence passes to complements.

<details><summary>Solutions</summary>

1. Only triple $101$ qualifies, giving $1/4=(1/2)(1/2)$.
2. Every row has the same value, so their average equals that original bit for every sample size. Its randomness never shrinks.
3. No. One independent coin can have a different success rate from another. Independence constrains the joint law; equal distribution constrains marginals.
4. Subtract: $P(A\cap B^c)=P(A)-P(A\cap B)=P(A)[1-P(B)]=P(A)P(B^c)$. Applying the same reasoning in the other argument handles both complements. No conditional division is needed.

</details>

We now give outcomes numerical labels. This lets probability describe losses, runtimes and token counts with one language.

<a id="random_variables"></a>
### 6. Random variables, PMFs and CDFs

**Definition.** A real random variable is a function $X:\Omega\to\mathbb R$ whose threshold sets $\{\omega:X(\omega)\leq t\}$ are events. Its probability mass function, for discrete values, is $p_X(x)=P(X=x)$. Its cumulative distribution function is $F_X(t)=P(X\leq t)$, whether or not the law is discrete.

**Why it exists / intuition.** The function does not roll another die. It records a number from the original outcome. A distribution collects all weights mapped to each recorded value; it forgets some outcome detail.

```text
HH -> 2      HT -> 1      TH -> 1      TT -> 0
             two outcomes feed the same count
```

The positive-mass values are the discrete support. A value assigned only on zero-weight outcomes can belong to the function's image without entering that support. **Theorem:** a CDF is nondecreasing, because $s\leq t$ implies $\{X\leq s\}\subseteq\{X\leq t\}$. Its jumps equal point masses: the added event at a jump is exactly $\{X=t\}$. Full continuity properties are proved in prereq lesson 053.

**Worked example, by hand.** Count heads in two fair independent flips. $p_X(0)=1/4$, $p_X(1)=2/4$, $p_X(2)=1/4$. Thus $F(t)$ is zero below zero, $1/4$ on $0\leq t<1$, $3/4$ on $1\leq t<2$, and one for $t\geq2$. At one, the CDF includes the mass at one. By contrast $P(X<1)=1/4$.

**In Python.** `--item random_variables`:

```python
import numpy as np
x = np.array([0, 1, 1, 2])
p = np.bincount(x, minlength=3) / len(x)
print("pmf", p)
print("cdf", np.cumsum(p))
print("P(X<1)", np.mean(x < 1))
```

**[run here]**

```text
pmf [0.25 0.5  0.25]
cdf [0.25 0.75 1.  ]
P(X<1) 0.25
```

**Common mistakes.**

- Confusing $X$ with its realized value or its PMF.
- Giving equally many possible values equal probability.
- Dropping an endpoint that has positive mass.

**Where you will use this.** Chapter 16.2's token variable and Chapter 42.1's correctness indicator. Paper §3.4 predicts a categorical variable, whose labels need not be numerical quantities to average.

**Exercises.** Adapted from prereq lesson 053.

1. ★ Find $P(1<X\leq2)$.
2. ★ Find $P(1\leq X\leq2)$.
3. ★★ Find the law of $Y=(X-1)^2$.
4. ★★★ Derive $P(a<X\leq b)=F_X(b)-F_X(a)$ for $a\leq b$.

<details><summary>Solutions</summary>

1. Only two remains, with mass $1/4$.
2. Include both one and two, giving $1/2+1/4=3/4$.
3. $Y=0$ comes from $X=1$, weight $1/2$; $Y=1$ comes from zero or two, total weight $1/2$. Transform values first, then combine weights.
4. The event $\{X\leq b\}$ splits disjointly into $\{X\leq a\}$ and $\{a<X\leq b\}$. Subtract the first probability from the sum. Including $a$ would require adding its point mass back.

</details>

A discrete PMF places weight at points. Continuous models distribute it over intervals instead.

<a id="density"></a>
### 7. Densities and continuous variables

**Definition.** A probability density function $f$ is nonnegative and integrates to one, with $P(a<X\leq b)=\int_a^b f(x)\,dx$. An integral accumulates area, or a limit of height-times-width sums. For such a law, $F(t)=\int_{-\infty}^t f(x)\,dx$. A continuous CDF need not always have a density; we work with laws that do.

**Why it exists / intuition.** Probability is area, not curve height. A density has units reciprocal to $X$'s units, so multiplying by a width produces dimensionless probability.

```text
height f(x)
  |       /   thin rectangle: height times width
  |     /[]
  |   /  []
  +---------- x
```

A single point has zero width and hence zero probability under a density, though the sampled value must be some point. Countable additivity does not say an uncountable interval has probability equal to a countable sum of point masses. Mixtures can also contain atoms, meaning positive point masses; they require both discrete and continuous terms.

**Worked example, by hand.** Let $f(x)=2x$ for $0<x<1$, zero elsewhere. Its total area is $[x^2]_0^1=1$. On that interval $F(t)=t^2$. At $.75$, density height is $1.5$, valid despite exceeding one. The interval $(.5,.75]$ has probability $.75^2-.5^2=5/16$. Its mean is $\int_0^1x(2x)dx=2/3$, second moment $\int_0^1x^2(2x)dx=1/2$, and variance $1/2-4/9=1/18$; the next chapter derives these moment operations.

**In Python.** `--item density`:

```python
import numpy as np
F = lambda x: np.clip(x, 0, 1) ** 2
print("density at .75", 2 * .75)
print("interval mass", F(.75) - F(.5))
print("moments", 2 / 3, 1 / 2, 1 / 2 - (2 / 3) ** 2)
```

**[run here]**

```text
density at .75 1.5
interval mass 0.3125
moments 0.6666666666666666 0.5 0.05555555555555558
```

**Common mistakes.**

- Calling $f(x)$ the probability of exactly $x$.
- Forgetting the support when integrating.
- Hiding a point mass inside a finite density height.

**Where you will use this.** Chapter 18's initialization and noise models. The original attention paper's variance assumption does not require Gaussian densities.

**Exercises.** Adapted from prereq lesson 057 and assessment 06's density problems.

1. ★ Find $P(X\leq.5)$.
2. ★★ Find a median, a value with half the mass below it.
3. ★★ For $Y=2X$, derive its density.
4. ★★★ Prove an affine change $Y=aX+b$, $a\ne0$, has density $f_X((y-b)/a)/|a|$.

<details><summary>Solutions</summary>

1. $F(.5)=.5^2=1/4$.
2. Solve $m^2=1/2$ within the support: $m=1/\sqrt2$. The negative root is outside the support.
3. Divide the transformed height by the stretch two: $f_Y(y)=f_X(y/2)/2=y/2$ on $(0,2)$.
4. Map an interval of $y$ values back to $x=(y-b)/a$. Substitution in its probability integral gives $dx=dy/|a|$ after arranging endpoints in increasing order. Thus the proposed density gives every interval probability and integrates to one. The absolute value handles reversed orientation.

</details>

Whether weights are point masses or areas, relationships between variables live in a joint law.

<a id="joint"></a>
### 8. Joint, marginal and conditional laws

**Definition.** A joint PMF $p_{X,Y}(x,y)=P(X=x,Y=y)$ assigns mass to pairs. Marginalization sums over the unwanted coordinate: $p_X(x)=\sum_y p_{X,Y}(x,y)$. Conditioning divides a slice by its positive marginal: $p_{X\mid Y}(x\mid y)=p_{X,Y}(x,y)/p_Y(y)$.

**Why it exists / intuition.** A marginal forgets a coordinate. A conditional keeps its specified value and renormalizes. They answer different questions even when both produce a vector of probabilities.

```text
           Y=0  Y=1  Y=2    row sum
X=0         2    1    3        6
X=1         1    3    2        6
column sum  3    4    5       12
All entries above are counts; divide by 12 for joint masses.
```

**Theorem:** for finite variables, independence is equivalent to $p_{X,Y}(x,y)=p_X(x)p_Y(y)$ for every pair. Necessity follows by selecting singleton events; sufficiency follows by summing the factorization over any two sets, which separates into a product of sums.

**Worked example, by hand.** Both row sums are $6/12=1/2$. Column sums are $3/12,4/12,5/12$. Given $Y=1$, divide its entries by four: the conditional law of $X$ is $(1/4,3/4)$. For $X+Y=2$, collect cells $(0,2)$ and $(1,1)$: $(3+3)/12=1/2$. This collection uses the joint table directly; multiplying marginals would replace the specified dependence. Indeed the $(0,0)$ entry is $1/6$, not $(1/2)(1/4)=1/8$.

**In Python.** `--item joint`:

```python
import numpy as np
p = np.array([[2, 1, 3], [1, 3, 2]]) / 12
print("X marginal", p.sum(axis=1))
print("Y marginal", np.round(p.sum(axis=0), 6))
print("X given Y=1", p[:, 1] / p[:, 1].sum())
print("sum=2", p[0, 2] + p[1, 1])
```

**[run here]**

```text
X marginal [0.5 0.5]
Y marginal [0.25     0.333333 0.416667]
X given Y=1 [0.25 0.75]
sum=2 0.5
```

**Common mistakes.**

- Renormalizing when asked only to marginalize.
- Checking independence at one agreeing cell and stopping.
- Computing a sum distribution from marginals without a coupling assumption.

**Where you will use this.** Chapter 16.2's joint sequence law; Chapter 43.1's state/action distributions. Attention Eq. 1 normalizes each query's row, not the entire score matrix into one joint distribution.

**Exercises.** Adapted from prereq lesson 053's joint-table exercise.

1. ★ Find $P(Y=1\mid X=1)$.
2. ★★ Find $P(X+Y=0)$ and $P(X+Y=3)$.
3. ★★ Can we use the ordinary conditional formula at $Y=9$?
4. ★★★ Derive the convolution formula for independent integer-valued $X,Y$.

<details><summary>Solutions</summary>

1. Divide cell $3/12$ by row mass $6/12$, giving $1/2$.
2. Sum zero needs $(0,0)$, mass $2/12=1/6$. Sum three needs $(1,2)$, also $2/12=1/6$.
3. No: the conditioning marginal is zero. An all-zero vector would not be a conditional probability distribution either.
4. The event $X+Y=s$ is the disjoint union of pairs $(x,s-x)$. Add their joint masses. Independence replaces each with $p_X(x)p_Y(s-x)$, yielding $p_{X+Y}(s)=\sum_xp_X(x)p_Y(s-x)$. Define masses outside the supports as zero.

</details>

<a id="chapter-b"></a>
## Chapter B: Averages and variation

> **Mental model.** Expectation is a weighted balance point. Variance measures squared distance from it. Covariance asks whether two centered quantities move together. Before deleting a cross term, state why it vanishes; this single habit prevents many incorrect attention and batch-size arguments.

<a id="expectation"></a>
### 9. Expectation and linearity

**Definition.** For a discrete variable with absolutely summable weighted values, $\mathbb E[X]=\sum_xxp_X(x)$. For a density, replace the sum by $\int xf(x)dx$, requiring $\mathbb E[|X|]<\infty$ for a finite signed expectation. The symbol $\mathbb E$ means “average using the probability law.”

**Why it exists / intuition.** An average should account for how much weight each outcome carries. Expectation has the units of the values. It need not be a possible observation, and it is not a promise about the next draw.

```text
value:       -2          1          5
weight:      1/4        1/2        1/4
contribution:-1/2       1/2        5/4  -> total 5/4
```

**Theorem, linearity:** $\mathbb E[aX+bY]=a\mathbb E[X]+b\mathbb E[Y]$ for constants $a,b$ and integrable variables. In a finite space, expand $\sum_\omega[aX(\omega)+bY(\omega)]p(\omega)$, distribute multiplication and separate the two sums. This proof uses no independence. For integrable infinite laws, absolute convergence justifies the same rearrangement; see prereq lesson 054 for the extension.

**Worked example, by hand.** With the displayed law, $\mathbb E[X]=-2/4+1/2+5/4=5/4$. Squaring before averaging gives $\mathbb E[X^2]=4/4+1/2+25/4=31/4$. Squaring the mean gives $25/16$, a different result. Linearity gives $\mathbb E[3X-4]=3(5/4)-4=-1/4$. Set $Y=-X$: the variables are dependent, but their sum is always zero and its mean is zero.

**In Python.** `--item expectation`:

```python
import numpy as np
x, p = np.array([-2, 1, 5]), np.array([1, 2, 1]) / 4
print("mean and second moment", p @ x, p @ (x*x))
print("affine mean", p @ (3*x - 4))
print("dependent sum", p @ (x - x))
```

**[run here]**

```text
mean and second moment 1.25 7.75
affine mean -0.25
dependent sum 0.0
```

**Common mistakes.**

- Assuming $\mathbb E[g(X)]=g(\mathbb E[X])$ for nonlinear $g$.
- Demanding independence for addition.
- Factoring $\mathbb E[XY]$ without a reason: independent integrable variables permit it; arbitrary variables do not.

**Where you will use this.** Chapter 18's expected stochastic gradient and Chapter 43.2's expected reward. Paper Eq. 1 computes weighted value averages; weights sum to one along each attention row. For a fixed finite data law, differentiating its finite expected-loss sum termwise proves that an unbiased sampled gradient targets the population gradient. Infinite or continuous laws require conditions justifying interchange of derivative and expectation; linearity alone does not supply them.

**Exercises.** Adapted from prereq lesson 054.

1. ★ Find $\mathbb E[X+4]$.
2. ★★ Show $\mathbb E[1_A]=P(A)$, where $1_A$ is one on event $A$ and zero elsewhere.
3. ★★ If ten indicators share success probability $p$, find the expected count without independence.
4. ★★★ Derive the independent-product expectation rule from the joint PMF.

<details><summary>Solutions</summary>

1. Add four to the mean: $5/4+4=21/4$.
2. All outcomes outside $A$ contribute zero; those inside contribute their weights. Their sum is $P(A)$.
3. The count is the sum of the ten indicators. Linearity gives $10p$; dependence affects its spread, not this calculation.
4. Substitute $p_{X,Y}(x,y)=p_X(x)p_Y(y)$ into $\sum_{x,y}xy p_{X,Y}(x,y)$. Distribute the finite sums to get $(\sum_xxp_X(x))(\sum_yyp_Y(y))$. For infinite laws require integrability and justified interchange. Independence enters exactly at the substitution.

</details>

A prediction often uses partial information. Conditional expectation tells us how to average after that information is observed.

<a id="conditional_expectation"></a>
### 10. Conditional expectation

**Definition.** For a positive-probability event $B$, $\mathbb E[X\mid B]=\sum_xxP(X=x\mid B)$. For a finite-valued $Y$, $\mathbb E[X\mid Y]$ is itself a random variable: at an outcome with $Y=y$, it equals the conditional mean given that value.

**Why it exists / intuition.** Imagine seeing the group label but not the individual value. The group mean is the prediction available at that information level. Its value changes when the group changes.

```text
values:  0  2 | 4  8
weights: 1  3 | 2  2   (divide by 8)
group:    A  |  B
```

**Theorem, tower property:** $\mathbb E[\mathbb E[X\mid Y]]=\mathbb E[X]$. Proof: multiply each conditional mean $\sum_xx p(x,y)/p_Y(y)$ by its group weight $p_Y(y)$, cancel the positive denominator, and sum over $y$. This recovers the joint expectation. Zero-weight groups contribute nothing; their conditional value may be assigned arbitrarily without changing the identity.

**Worked example, by hand.** Group $A$ has mass $(1+3)/8=1/2$ and weighted value total $(0+6)/8=3/4$. Its conditional mean is $(3/4)/(1/2)=3/2$. Group $B$ has mass $1/2$ and total $(8+16)/8=3$, giving mean six. Averaging the two group means with their group weights gives $(1/2)(3/2)+(1/2)6=15/4$, the direct mean. Equal group weights happen to allow an unweighted mean here; unequal groups would not.

**In Python.** `--item conditional_expectation`:

```python
import numpy as np
x, p = np.array([0, 2, 4, 8]), np.array([1, 3, 2, 2]) / 8
m = np.array([p[:2] @ x[:2] / p[:2].sum(), p[2:] @ x[2:] / p[2:].sum()])
print("group means", m)
print("tower", np.array([.5, .5]) @ m, "direct", p @ x)
```

**[run here]**

```text
group means [1.5 6. ]
tower 3.75 direct 3.75
```

**Common mistakes.**

- Calling $\mathbb E[X\mid Y]$ a single constant before $Y$ is observed.
- Averaging group means without group probabilities.
- Treating conditioning as a causal intervention.

**Where you will use this.** Chapter 43.4's value function is an expected return given a state. Chapter 42's subgroup evaluation needs the appropriate group weights. This is background rather than a separate equation in the original attention paper.

**Exercises.** Adapted from prereq lesson 054 and assessment 06, problems 9–10.

1. ★ What is the conditional-mean variable's value on the outcome with $X=2$?
2. ★★ Explain why $X-\mathbb E[X\mid Y]$ has mean zero in each group.
3. ★★ What is the mean if group means are $a,b$ and group weights $w,1-w$?
4. ★★★ Prove $\operatorname{Var}(X)=\mathbb E[\operatorname{Var}(X\mid Y)]+\operatorname{Var}(\mathbb E[X\mid Y])$ for finite variables.

<details><summary>Solutions</summary>

1. That outcome belongs to $A$, so the value is $3/2$, not two.
2. Within a group, its mean is the original conditional mean minus itself, hence zero.
3. The tower property gives $wa+(1-w)b$. Equal weighting is justified only when the group probabilities match, or when the group means coincide.
4. Write $Z=\mathbb E[X\mid Y]$ and $\mu=\mathbb E[X]$. Expand $(X-\mu)^2=[(X-Z)+(Z-\mu)]^2$. The cross term has zero conditional mean because $Z-\mu$ is group-constant and $\mathbb E[X-Z\mid Y]=0$. Average the remaining squared terms: the first is the mean conditional variance and the second is $\operatorname{Var}(Z)$ by the tower property.

</details>

The last exercise separates within-group from between-group variation. We now define variation without relying on an informal notion of “spread.”

<a id="variance"></a>
### 11. Variance and standard deviation

**Definition.** For $\mu=\mathbb E[X]$ and finite second moment, $\operatorname{Var}(X)=\mathbb E[(X-\mu)^2]=\sigma^2$; the standard deviation is its nonnegative square root $\sigma$. Variance has squared units; standard deviation has the original units.

**Why it exists / intuition.** Signed deviations cancel, so their average cannot measure spread. Squaring prevents cancellation and makes large deviations count more heavily.

```text
observations -> subtract mean -> square -> average -> square root
                                   variance          standard deviation
```

**Theorem:** $\operatorname{Var}(X)=\mathbb E[X^2]-\mu^2$. Expand the centered square and use $\mathbb E[X]=\mu$. Also $\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$: after subtracting the new mean $a\mu+b$, the residual is $a(X-\mu)$. These are algebraic identities. The centered expression is often numerically safer than subtracting two nearly equal large moments.

**Worked example, by hand.** Give each entry of $[2,4,4,4,5,5,7,9]$ equal weight. Their sum is forty and mean five. Deviations are $[-3,-1,-1,-1,0,0,2,4]$; squared deviations sum to $9+1+1+1+0+0+4+16=32$. Divide by eight: variance four, standard deviation two. Standardization $Z=(X-5)/2$ gives the displayed centered values with variance one. For $3X+2$, variance becomes $9\cdot4=36$.

**In Python.** `--item variance`:

```python
import numpy as np
x = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
print("mean variance sd", x.mean(), x.var(), x.std())
print("standardized", (x - x.mean()) / x.std())
print("scaled variance", (3*x + 2).var())
```

**[run here]**

```text
mean variance sd 5.0 4.0 2.0
standardized [-1.5 -0.5 -0.5 -0.5  0.   0.   1.   2. ]
scaled variance 36.0
```

**Common mistakes.**

- Multiplying variance by the scale rather than its square.
- Calling standard deviation the standard error of an average.
- Inserting $n-1$ when calculating the variance of a specified empirical distribution.

**Where you will use this.** Chapters 2.8, 8's LayerNorm derivation and 15's LayerNorm backward pass. LayerNorm uses the feature-axis empirical variance, with an added positive $\epsilon$ before taking the square root; it is not an unbiased population-variance estimator. Paper §3.1 uses layer normalization.

**Exercises.** Adapted from prereq lesson 055.

1. ★ Find $\operatorname{Var}(X+100)$ in the example.
2. ★ Find the standard deviation of $-3X$.
3. ★★ Why can a constant not be standardized by its own standard deviation?
4. ★★★ Prove $\mathbb E[(X-c)^2]=\operatorname{Var}(X)+(\mu-c)^2$.

<details><summary>Solutions</summary>

1. Translation cancels during centering, leaving four.
2. Standard deviation scales by the absolute multiplier, giving $3\cdot2=6$.
3. Its variance is zero, so the denominator is zero. A numerical $\epsilon$ prevents division by zero but changes the exact normalization.
4. Write $X-c=(X-\mu)+(\mu-c)$. Expanding and averaging gives the variance plus the constant square plus $2(\mu-c)\mathbb E[X-\mu]$. The last term vanishes. Consequently the population mean minimizes squared prediction error among constant predictions.

</details>

A sum's variance depends on whether its components move together. Covariance records that missing information.

<a id="covariance"></a>
### 12. Covariance and correlation

**Definition.** $\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)]=\mathbb E[XY]-\mu_X\mu_Y$. If both standard deviations are positive, correlation is $\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$. It is dimensionless; it measures linear association.

**Why it exists / intuition.** Two positive or two negative deviations multiply positively; opposite signs multiply negatively. Standardizing both deviations removes arbitrary units.

```text
same-side movement: (+)(+) or (-)(-) -> positive contribution
opposed movement:   (+)(-) or (-)(+) -> negative contribution
```

**Theorem:** expanding a centered sum proves $\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)+2\operatorname{Cov}(X,Y)$. Independence makes covariance zero by the product-expectation rule. The converse fails. **Theorem:** $|\rho|\leq1$. Proof: for standardized variables $U,V$, nonnegativity of $\mathbb E[(U-tV)^2]=1-2t\rho+t^2$ at $t=\rho$ gives $1-\rho^2\geq0$.

**Worked example, by hand.** Let $X$ be uniform on $-1,0,1$ and $Y=X^2$. Then $\mu_X=0$, $\mu_Y=2/3$, and $\mathbb E[XY]=(-1+0+1)/3=0$, giving zero covariance. Yet $X=0$ forces $Y=0$: their joint zero probability is $1/3$, whereas multiplying the marginals gives $1/9$. Also $\operatorname{Var}(X)=2/3$ and $\operatorname{Var}(Y)=2/3-4/9=2/9$, so correlation is defined and equals zero despite dependence.

**In Python.** `--item covariance`:

```python
import numpy as np
x = np.array([-1., 0., 1.])
y = x*x
cov = np.mean((x-x.mean()) * (y-y.mean()))
print("covariance", cov, "variances", x.var(), y.var())
print("joint versus product", np.mean((x == 0) & (y == 0)), np.mean(x == 0)*np.mean(y == 0))
```

**[run here]**

```text
covariance 0.0 variances 0.6666666666666666 0.12345678900322224
joint versus product 0.1234567890053333 0.1234567890071111
```

Question: does zero covariance imply independence? The joint 1/3 against the product 1/9 rules it out. The variance-of-a-sum theorem's consequence, that positive covariance widens an average, is measured in the [🔬 Do](#do).

**Common mistakes.**

- Inferring independence from zero correlation.
- Reporting correlation when one variable is constant.
- Dropping covariance terms merely because they complicate a calculation.

**Where you will use this.** Chapters 8.1 and 18's gradient-noise discussion; Chapter 17's covariance/PCA interpretation. Paper Eq. 1's scaling uses a special zero-covariance case.

**Exercises.** Adapted from prereq lesson 055 and project 04.

1. ★ Find $\operatorname{Cov}(X,X)$.
2. ★★ Explain the sign change when replacing $Y$ by $-Y$.
3. ★★ Define $\Sigma_{ij}=\operatorname{Cov}(X_i,X_j)$. What does its diagonal contain?
4. ★★★ Prove $\operatorname{Var}(a^\top X)=a^\top\Sigma a\geq0$.

<details><summary>Solutions</summary>

1. The definition becomes the centered square, so it is $\operatorname{Var}(X)$.
2. Centering $-Y$ negates its residual. Covariance therefore changes sign; its standard deviation is unchanged, so correlation changes sign too.
3. Coordinate variances, because setting both arguments to $X_i$ gives a variance.
4. $a^\top X=\sum_i a_iX_i$. Its centered square expands into $\sum_{i,j}a_ia_j(X_i-\mu_i)(X_j-\mu_j)$. Average termwise to obtain the quadratic form. It is nonnegative because it is the expectation of a square. This proves that covariance matrices are positive semidefinite.

</details>

We can now derive the statistical motivation for the attention scaling, including the assumptions that make the derivation valid.

<a id="attention"></a>
### 13. Why attention divides by √d_k

**Definition.** A query $q$ and key $k$ each have $d_k$ coordinates. Their score is the dot product $S=q^\top k=\sum_{i=1}^{d_k}q_i k_i$. Scaled dot-product attention uses $S/\sqrt{d_k}$ before row-wise softmax.

**Why it exists / intuition.** Adding independent centered contributions increases typical magnitude with the square root of their count. The score's standard deviation, rather than its mean, is the scale to control.

```text
coordinate products -> sum of d_k terms -> SD sqrt(d_k)
                                      -> divide by sqrt(d_k) -> SD 1
```

**Theorem under explicit assumptions:** suppose all $2d_k$ coordinates are mutually independent, each with mean zero and variance one. Put $U_i=q_ik_i$. Independence gives $\mathbb E[U_i]=0$ and $\mathbb E[U_i^2]=\mathbb E[q_i^2]\mathbb E[k_i^2]=1$. Distinct $U_i$ are independent because they use disjoint independent coordinates. Consequently $\operatorname{Var}(S)=\sum_i1=d_k$ and $\operatorname{Var}(S/\sqrt{d_k})=d_k/d_k=1$. No Gaussian assumption was used.

**Worked example, by hand.** Let $d_k=2$ and every coordinate be an independent fair sign. Each product is again a fair sign. Their sum is $-2,0,2$ with probabilities $1/4,1/2,1/4$. Mean is zero; second moment is $4/4+0+4/4=2$. Division by $\sqrt2$ halves the variance. The code enumerates all sixteen coordinate assignments. As a counterexample, setting $k=q$ with fair-sign coordinates makes $q^\top q=2$ constant, with variance zero. Unit coordinate variances alone were insufficient.

**In Python.** `--item attention`:

```python
import numpy as np
from itertools import product
qk = np.array(list(product([-1., 1.], repeat=4)))
scores = np.sum(qk[:, :2] * qk[:, 2:], axis=1)
print("mean raw variance scaled variance", scores.mean(), scores.var(), (scores/np.sqrt(2)).var())
print("self dot variance", np.sum(qk[:, :2]**2, axis=1).var())
```

**[run here]**

```text
mean raw variance scaled variance 0.0 2.0 0.9999999999999998
self dot variance 0.0
```

**Common mistakes.**

- Dividing by $d_k$, which would make variance $1/d_k$.
- Claiming learned queries and keys satisfy the assumptions exactly.
- Treating attention weights as calibrated probabilities that passages are true.

**Where you will use this.** Chapter 8.1 and Chapter 15's scaled attention forward/backward formulas; original paper §3.2.1, Eq. 1 and footnote 4. Large score differences can saturate softmax; scaling controls their initial magnitude under this model.

**Exercises.**

1. ★ What is the unscaled score standard deviation at $d_k=64$?
2. ★★ Under the same independence, use coordinate variances $a,b$ instead of one.
3. ★★ Why is a self-attention diagonal score not automatically covered?
4. ★★★ Derive the variance when the products $U_i$ have nonzero covariances.

<details><summary>Solutions</summary>

1. $\sqrt{64}=8$, while the variance is sixty-four.
2. Centered independent coordinates give $\operatorname{Var}(U_i)=ab$. The sum variance is $d_kab$; scaling by $\sqrt{d_k}$ leaves $ab$.
3. Query and key can depend on the same input representation; separate learned projections do not establish statistical independence.
4. Expand $\operatorname{Var}(\sum_iU_i)$ using the covariance formula: $\sum_i\operatorname{Var}(U_i)+2\sum_{i<j}\operatorname{Cov}(U_i,U_j)$. Scaling divides this entire expression by $d_k$. Correlation can change how the unscaled variance grows with dimension.

</details>

<a id="chapter-c"></a>
## Chapter C: Useful distributions

> **Mental model.** A distribution family is a reusable mechanism with parameters. Ask what experiment produces it, what its support is, and which assumptions its moment formulas need. A familiar histogram is not proof of the mechanism.

<a id="bernoulli"></a>
### 14. Bernoulli variables and dropout

**Definition.** $X\sim\operatorname{Bernoulli}(p)$ means $P(X=1)=p$ and $P(X=0)=1-p$, with $0\leq p\leq1$. The symbol $\sim$ means “has this distribution,” not numerical approximation.

**Why it exists / intuition.** A success indicator records one binary question: correct or incorrect, kept or dropped, accepted or rejected. The parameter names the probability of whichever event you called one.

```text
Bernoulli switch: 0 with weight 1-p | 1 with weight p
```

**Theorem:** $\mathbb E[X]=p$ and $\operatorname{Var}(X)=p(1-p)$. Proof: $0(1-p)+1p=p$; since $X^2=X$, the second moment is also $p$, so variance is $p-p^2$. The boundary parameters give constants and zero variance.

**Worked example, by hand.** At $p=1/4$, mean is $1/4$ and variance $(1/4)(3/4)=3/16$. For inverted dropout, let a keep-mask $M\sim\operatorname{Bernoulli}(r)$ with $r>0$, and transform a fixed activation $x$ into $Y=Mx/r$. Then $\mathbb E[Y]=x$ and $\operatorname{Var}(Y)=x^2(1-r)/r$. With $x=2,r=3/4$, the output is zero with weight $1/4$ and $8/3$ with weight $3/4$. Its mean is two and variance $4/3$. Expectation is preserved; each particular output is changed.

**In Python.** `--item bernoulli`:

```python
import numpy as np
x, p = np.array([0., 1.]), np.array([.75, .25])
print("mean variance", p @ x, p @ (x - p @ x)**2)
keep = .75
print("dropout mean variance", keep*(2/keep), keep*(2/keep)**2 - 2**2)
```

**[run here]**

```text
mean variance 0.25 0.1875
dropout mean variance 2.0 1.123456789005333
```

**Common mistakes.**

- Confusing drop probability with keep probability.
- Thinking mean preservation preserves every prediction.
- Applying the fixed-activation calculation to a random mask dependent on that activation without conditioning carefully.

**Where you will use this.** Chapter 3's dropout, Chapter 18's regularization, and Chapter 42's accuracy indicators. Paper §5.4 applies residual dropout; this item explains the elementary mask mechanism.

**Exercises.** Adapted from prereq lesson 056.

1. ★ What law does $1-X$ have?
2. ★★ At which $p$ is variance largest?
3. ★★ Why does inverted dropout require $r>0$?
4. ★★★ Derive the dropout variance from scaling a Bernoulli variable.

<details><summary>Solutions</summary>

1. It equals one exactly when $X=0$, hence Bernoulli$(1-p)$.
2. Rewrite $p(1-p)=1/4-(p-1/2)^2$. Its largest value is $1/4$ at $p=1/2$.
3. Dividing by zero is undefined. Dropping everything cannot preserve a nonzero fixed activation's mean through this formula.
4. Treat $x/r$ as a constant. The variance scaling theorem gives $(x/r)^2r(1-r)=x^2(1-r)/r$. This derivation needs no approximation and explains why reducing the keep rate increases injected variance for fixed $x$.

</details>

A vocabulary needs more than two outcomes, but the same unit-weight idea extends directly.

<a id="categorical"></a>
### 15. Categorical variables and one-hot targets

**Definition.** A categorical variable on labels $1,\ldots,K$ has probabilities $p_1,\ldots,p_K\geq0$ summing to one. Its one-hot representation $Y$ has $Y_i=1$ when label $i$ occurs and zero elsewhere, so exactly one coordinate is one.

**Why it exists / intuition.** Vocabulary identifiers are labels, not numerical magnitudes. Averaging token IDs has no intrinsic semantic meaning. Averaging one-hot vectors produces frequencies for each label.

```text
cat -> [1,0,0]    dog -> [0,1,0]    EOS -> [0,0,1]
         probability weights [.5,.25,.25]
```

**Theorem:** $\mathbb E[Y]=p$ and $\operatorname{Cov}(Y)=\operatorname{diag}(p)-pp^\top$. The diagonal matrix $\operatorname{diag}(p)$ puts $p_i$ on its diagonal and zero elsewhere. Proof: each coordinate is Bernoulli$(p_i)$; distinct coordinates cannot both equal one, so $\mathbb E[Y_iY_j]=0$ for $i\ne j$ and covariance is $-p_ip_j$. Diagonal variances are $p_i-p_i^2$.

**Worked example, by hand.** For $p=(1/2,1/4,1/4)$, the first coordinate variance is $1/2-1/4=1/4$, the next two are $1/4-1/16=3/16$. The first/second covariance is $-(1/2)(1/4)=-1/8$. A smoothed target can be defined as $t=(1-\epsilon)y+\epsilon u$, where $u$ is uniform. With label one, $\epsilon=.1$, and $K=3$, the first target is $.9+.1/3$, the others $.1/3$. This convention includes the true label in the uniform component; alternatives exist.

**In Python.** `--item categorical`:

```python
import numpy as np
p = np.array([.5, .25, .25])
Y = np.eye(3)
print("one-hot mean", p @ Y)
print("covariance", np.diag(p) - np.outer(p, p))
print("smoothed target", .9*Y[0] + .1/3)
```

**[run here]**

```text
one-hot mean [0.5  0.25 0.25]
covariance [[ 0.25   -0.125  -0.125 ]
 [-0.125   0.1875 -0.0625]
 [-0.125  -0.0625  0.1875]]
smoothed target [0.933333 0.033333 0.033333]
```

**Common mistakes.**

- Treating categorical coordinates as independent Bernoulli variables.
- Averaging arbitrary label IDs and calling it a class probability.
- Forgetting that smoothing changes the target distribution.

**Where you will use this.** Chapters 2 and 16.3's softmax outputs, Chapter 15's target vector, paper §3.4's output probabilities and §5.4's label smoothing. The paper's smoothing value alone does not specify every implementation convention.

**Exercises.**

1. ★ What is $P(Y_1=1,Y_2=1)$?
2. ★★ Why does every covariance-matrix row sum to zero?
3. ★★ What happens to the smoothed target when $\epsilon=1$?
4. ★★★ Prove the covariance formula is positive semidefinite directly.

<details><summary>Solutions</summary>

1. Zero: one-hot coordinates are mutually exclusive.
2. Row $i$ sums to $p_i-p_i\sum_jp_j=0$. The sum of all coordinates is a constant, so it cannot vary.
3. It becomes $u$, independent of the original label. The target is then entirely uniform.
4. For any vector $v$, its quadratic form is $\sum_ip_iv_i^2-(\sum_ip_iv_i)^2$. Let $m=\sum_ip_iv_i$; expansion rewrites it as $\sum_ip_i(v_i-m)^2\geq0$. This is the variance of the selected coordinate value.

</details>

Repeating a binary experiment produces a count. Independence and a shared success rate determine its familiar law.

<a id="binomial"></a>
### 16. Binomial counts

**Definition.** $S\sim\operatorname{Binomial}(n,p)$ is the sum of $n$ iid Bernoulli$(p)$ trials. Its support is $0,\ldots,n$ and $P(S=k)=\binom nkp^k(1-p)^{n-k}$ for $0<p<1$. The endpoint laws are constants.

**Why it exists / intuition.** One ordered pattern with $k$ successes has probability $p^k(1-p)^{n-k}$. There are $\binom nk$ choices of success positions. Sum those disjoint pattern probabilities.

```text
n=4, k=2: 1100 1010 1001 0110 0101 0011
```

**Theorem:** $\mathbb E[S]=np$ by linearity; $\operatorname{Var}(S)=np(1-p)$ because independent trial variances add. The PMF sums to one because it partitions all binary trial records. The binomial expansion $(p+(1-p))^n=1$ proves the same normalization algebraically.

**Worked example, by hand.** Let $n=4,p=1/3$. The five numerators over $3^4=81$ are $16,32,24,8,1$: for two successes, $\binom42(1/3)^2(2/3)^2=24/81=8/27$. They sum to eighty-one. Mean is $4/3$; variance $4(1/3)(2/3)=8/9$. If all four indicators instead copy one Bernoulli variable, the count is only zero or four, so this PMF is wrong despite the same marginal success rate.

**In Python.** `--item binomial`:

```python
import numpy as np
from math import comb
k = np.arange(5)
p = np.array([comb(4, int(j))*(1/3)**j*(2/3)**(4-j) for j in k])
print("pmf", np.round(p, 6))
print("total mean variance", np.round([p.sum(), p @ k, p @ (k-p @ k)**2], 6))
```

**[run here]**

```text
pmf [0.197531 0.395062 0.296296 0.098765 0.012346]
total mean variance [1.       1.333333 0.888889]
```

**Common mistakes.**

- Omitting the count of success-position patterns.
- Using a binomial model for dependent trials.
- Using one average success rate when independent trials have different probabilities; their count is generally not binomial.

**Where you will use this.** Chapter 42.1's evaluation accuracy and exact count tails. The paper's reported translation scores are not automatically binomial observations; choose the sampling unit and metric first.

**Exercises.** Adapted from prereq lesson 056.

1. ★ Find $P(S=0)$.
2. ★★ Find $P(S\geq1)$.
3. ★★ Find the variance when all four trials copy a shared Bernoulli$(1/3)$.
4. ★★★ Derive $\operatorname{Var}(S/n)$ and explain its evaluation meaning.

<details><summary>Solutions</summary>

1. All trials must fail: $(2/3)^4=16/81$.
2. Complement the previous event: $1-16/81=65/81$.
3. The count equals $4X$, so its variance is $16(1/3)(2/3)=32/9$, larger than $8/9$.
4. Variance scaling gives $n^{-2}np(1-p)=p(1-p)/n$ for $n>0$. Thus a correctness proportion has standard deviation $\sqrt{p(1-p)/n}$ under the iid binary model. This is a sampling quantity, not the standard deviation of the individual correctness indicators.

</details>

We next need a continuous source of randomness from which other sampling procedures can be built.

<a id="uniform"></a>
### 17. Uniform distributions

**Definition.** $U\sim\operatorname{Uniform}(a,b)$, with $a<b$, has density $1/(b-a)$ on the interval and zero outside. Its CDF rises linearly from zero to one. A finite discrete uniform distribution instead assigns equal mass to each member of a finite set.

**Why it exists / intuition.** Equal-length subintervals get equal probability. This is a model of equal area per unit length, not equal positive mass on infinitely many individual points.

```text
height 1/(b-a):   +----------------+
                 |                |
                 a                b
                       area = 1
```

**Theorem:** if $V\sim\operatorname{Uniform}(0,1)$, then $a+(b-a)V$ is uniform on $(a,b)$. Apply the affine density transformation from item 7. Integrating $v$ and $v^2$ over $(0,1)$ gives $\mathbb E[V]=1/2$, $\mathbb E[V^2]=1/3$, and variance $1/12$. Thus $\mathbb E[U]=(a+b)/2$ and $\operatorname{Var}(U)=(b-a)^2/12$ by affine scaling.

**Worked example, by hand.** On $(-1,3)$ the width is four, so the density is $1/4$. The interval $(0,1)$ has width one and probability $1/4$. Mean is $(-1+3)/2=1$; variance $4^2/12=4/3$. The deterministic input values $0,1/4,1/2,3/4$ map through $-1+4v$ to $-1,0,1,2$. They check the transformation; they are not presented as random draws.

**In Python.** `--item uniform`:

```python
import numpy as np
a, b = -1., 3.
u = np.array([0., .25, .5, .75])
print("mapped draws", a + (b-a)*u)
print("mean variance", (a+b)/2, (b-a)**2/12)
print("P(0<X<1)", 1/(b-a))
```

**[run here]**

```text
mapped draws [-1.  0.  1.  2.]
mean variance 1.0 1.1234567890053333
P(0<X<1) 0.25
```

**Common mistakes.**

- Confusing an inclusive integer range with a continuous interval.
- Assuming a simulator gives exact real-valued randomness rather than finite represented values.
- Using a uniform model merely because little is known about the mechanism.

**Where you will use this.** Chapter 16.9's categorical sampling and Chapter 18's uniform initialization. The attention paper does not prescribe all modern initialization choices.

**Exercises.**

1. ★ Find the density on $(2,6)$.
2. ★★ What happens to the variance when interval width doubles?
3. ★★ Why does moving both endpoints by the same amount preserve variance?
4. ★★★ Prove the CDF of $V\sim U(0,1)$ is $F(v)=v$ within its support.

<details><summary>Solutions</summary>

1. Its width is four, giving density $1/4$ throughout the interval.
2. Width enters squared, so variance becomes four times as large.
3. The width is unchanged, or equivalently every centered deviation is unchanged by translation.
4. For $0<v<1$, integrate density one from zero to $v$: $F(v)=\int_0^v1\,du=v$. Below zero the event is empty; at or above one it contains the whole support. These branches are necessary for a complete CDF.

</details>

Uniform noise has sharp endpoints. Gaussian noise gives a smooth alternative with a useful location-and-scale interpretation.

<a id="gaussian"></a>
### 18. Gaussian distributions

**Definition.** $X\sim\mathcal N(\mu,\sigma^2)$, $\sigma>0$, has density

$$f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].$$

$\mu$ is the mean, $\sigma$ the standard deviation, and $\pi$ the circle constant. The second parameter here is variance, not standard deviation.

**Why it exists / intuition.** The density is symmetric around its center; changing $\sigma$ stretches its horizontal scale while reducing height to preserve area. Gaussian assumptions are useful models for initialization and noise, not a law that all data obey.

```text
low density       __/\__       low density
--------------------mu--------------------
                 width set by sigma
```

**Theorem [from docs]:** the normalizing integral is $\sqrt{2\pi}$ for $e^{-z^2/2}$; the standard normal has mean zero and variance one. See [NIST's normal distribution reference](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm). The normalization proof squares the integral and uses polar coordinates; those multivariable integration details are outside this part. The affine density formula then shows $Z=(X-\mu)/\sigma\sim\mathcal N(0,1)$.

**Worked example, by hand.** With $\mu=10,\sigma=2$, the value fourteen standardizes to $(14-10)/2=2$. The probability within $k$ standard deviations is $\int_{-k}^k e^{-z^2/2}/\sqrt{2\pi}\,dz=\operatorname{erf}(k/\sqrt2)$, where $\operatorname{erf}(a)=(2/\sqrt\pi)\int_0^a e^{-t^2}dt$. The code evaluates this integral function for $k=1,2,3$, giving the familiar approximate 68–95–99.7 rule. These percentages apply to a normal law, not every distribution with a mean and variance. For a centered linear layer, take four independent centered unit-variance inputs and independent centered weights, also independent of the inputs. Weight variance $1/4$, hence standard deviation $1/2$, makes the summed output variance one by the product-and-sum argument in item 13.

**In Python.** `--item gaussian`:

```python
import numpy as np
from math import erf, sqrt
print("central masses", np.round([erf(k/sqrt(2)) for k in (1, 2, 3)], 6))
mu, sigma = 10., 2.
print("standardized 14", (14-mu)/sigma)
print("init sd for fan-in 4", np.sqrt(1/4))
```

**[run here]**

```text
central masses [0.682689 0.9545   0.9973  ]
standardized 14 2.0
init sd for fan-in 4 0.5
```

**Common mistakes.**

- Passing variance where a sampling function expects standard deviation.
- Applying the three-sigma percentages to arbitrary heavy-tailed data.
- Calling standardized data Gaussian merely because their mean is zero and variance one.

**Where you will use this.** Chapter 18's initialization and noise, Chapter 42's approximate intervals. Paper Eq. 1's scaling is a variance argument and does not require Gaussian coordinates.

**Exercises.**

1. ★ What are the mean and variance of $3+2Z$ for standard-normal $Z$?
2. ★★ Does standardizing a Bernoulli variable make it Gaussian?
3. ★★ Why must the normal density's height change when width changes?
4. ★★★ Derive the $\mu,\sigma$ density from the standard normal by change of variables.

<details><summary>Solutions</summary>

1. Mean three and variance four, using expectation and variance scaling.
2. No. It still takes at most two values. Standardization changes coordinates, not the discrete nature of the law.
3. A stretch without compensating height multiplies area; total probability must remain one.
4. Write $x=\mu+\sigma z$. Then $z=(x-\mu)/\sigma$ and $dz=dx/\sigma$. Multiply the standard density evaluated at that $z$ by $1/\sigma$. This yields the stated density and preserves normalization by substitution.

</details>

<a id="chapter-d"></a>
## Chapter D: Learning from samples

> **Mental model.** A parameter describes a population model. An estimator is a rule applied to a random sample; an estimate is the resulting number. Imagine repeating the whole data-collection process. That distribution of possible estimates is where bias, standard errors and confidence coverage live.

<a id="lln"></a>
### 19. The law of large numbers

**Definition.** The sample mean is $\bar X_n=n^{-1}\sum_{i=1}^nX_i$. Convergence in probability to $\mu$ means that for every fixed $\epsilon>0$, $P(|\bar X_n-\mu|\geq\epsilon)\to0$ as $n\to\infty$. Epsilon names a tolerated error, not machine precision here.

**Why it exists / intuition.** Individual outcomes stay noisy. Averaging independent observations makes large fixed errors less likely. It does not require each new observation to improve the running average.

```text
one path:   up, down, up, down ...
claim:     probability of leaving a fixed error band -> 0
```

**Theorem, finite-variance weak law:** iid observations with mean $\mu$ and variance $\sigma^2<\infty$ have $\bar X_n\to\mu$ in probability. Proof: linearity gives the mean $\mu$, while independent variances give $\operatorname{Var}(\bar X_n)=\sigma^2/n$. For any nonnegative $W$, $W\geq a1_{W\geq a}$ implies $P(W\geq a)\leq\mathbb E[W]/a$; this is **Markov's inequality**. Apply it to $W=(\bar X_n-\mu)^2$ and $a=\epsilon^2$ to get **Chebyshev's inequality**, $P(|\bar X_n-\mu|\geq\epsilon)\leq\sigma^2/(n\epsilon^2)$. The bound tends to zero, proving the weak law.

**Worked example, by hand.** Fair Bernoulli observations have variance $1/4$. For $n=100$ and error threshold $.1$, Chebyshev gives $(1/4)/(100\cdot.1^2)=1/4$. This is an upper bound, not the exact error probability. The seeded sequence below separately shows observed prefix means. One sequence illustrates behavior; it does not prove the theorem.

**In Python.** `--item lln`:

```python
import numpy as np
n, epsilon = 100, .1
print("Chebyshev bound", .25/(n*epsilon**2))
rng = np.random.default_rng(0)
x = rng.binomial(1, .5, size=10000)
print("prefix means", [float(x[:k].mean()) for k in (10, 100, 1000, 10000)])
```

**[run here]**

```text
Chebyshev bound 0.24999999999999994
prefix means [0.7, 0.56, 0.527, 0.501]
```

One path can only illustrate the law; *how fast* the spread shrinks needs many averages per size, measured in the 🔬 block, which also breaks the third mistake's assumption on purpose.

**Common mistakes.**

- Expecting monotonically decreasing realized error.
- Calling an upper bound an exact tail probability.
- Replacing independent observations by copies while retaining the same bound.

**Where you will use this.** Chapter 42.1's evaluation averages and Chapter 18's batch means. The original paper's experimental scores require a sampling interpretation beyond its attention equations.

**Exercises.** Adapted from prereq lesson 058.

1. ★ What happens to the variance of the mean when $n$ quadruples?
2. ★★ Why cap a probability upper bound at one?
3. ★★ Does increasing sample size repair distribution shift?
4. ★★★ Derive a sufficient $n$ for error at least $\epsilon$ to have probability at most $\delta>0$.

<details><summary>Solutions</summary>

1. It becomes one quarter as large; its square root becomes half as large.
2. Probability never exceeds one. A larger bound remains mathematically valid but adds no information; replace it by the smaller bound one.
3. No. The theorem targets the common sampling mean. If deployment has a different mean, precise estimation of the old one still answers the old question.
4. Require $\sigma^2/(n\epsilon^2)\leq\delta$. Rearrangement gives $n\geq\sigma^2/(\delta\epsilon^2)$; choose an integer at least that large. Use a known variance or valid upper bound, not an unexplained noisy plug-in estimate.

</details>

The weak law says averages concentrate. The next theorem describes the shape of their remaining fluctuations.

<a id="clt"></a>
### 20. The central limit theorem

**Definition.** A standard error is the standard deviation of an estimator's sampling distribution. For the iid sample mean it is $\operatorname{SE}(\bar X_n)=\sigma/\sqrt n$. Standardizing its error gives $Z_n=\sqrt n(\bar X_n-\mu)/\sigma$ when $\sigma>0$.

**Why it exists / intuition.** The average becomes narrowly concentrated; magnifying its centered error by $\sqrt n$ reveals a limiting shape.

```text
raw means:      tighter around mu as n grows
standardized:   comparable width; shape approaches a bell
```

**Theorem, iid central limit theorem [from docs]:** for iid variables with finite mean and $0<\sigma^2<\infty$, $P(Z_n\leq z)\to\Phi(z)$ for every real $z$, where $\Phi$ is the standard-normal CDF. This is convergence in distribution, a statement about CDFs. A full proof requires additional limit machinery; see [MIT's probability lecture on the CLT](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/e813264f9fc161fe2146e0cf552d75c4_MITRES_6_012S18_L19AS.pdf). The theorem supplies no universal finite-sample accuracy or magic sample-size cutoff.

**Worked example, by hand.** Bernoulli$(.2)$ has variance $.2\cdot.8=.16$ and standard deviation $.4$. At $n=100$, the mean's standard error is $.4/10=.04$. A normal approximation puts a central error band at approximately $\pm1.96(.04)=\pm.0784$. We simulate independent sample means and count how often the true mean lies within that fixed band. The observed coverage below differs from nominal .95: the binomial mean is still discrete. That difference is evidence about this approximation, not a contradiction of a limiting theorem.

**In Python.** `--item clt`:

```python
import numpy as np
rng = np.random.default_rng(0)
means = rng.binomial(100, .2, size=20000) / 100
print("theoretical SE", np.sqrt(.2*.8/100))
print("measured mean SD", np.round([means.mean(), means.std(ddof=1)], 6))
print("within 1.96 SE", np.mean(np.abs(means-.2) <= 1.96*.04))
```

**[run here]**

```text
theoretical SE 0.04
measured mean SD [0.200316 0.039954]
within 1.96 SE 0.93985
```

**Common mistakes.**

- Saying the original observations become Gaussian.
- Using $\sigma/n$ instead of $\sigma/\sqrt n$.
- Assuming finite variance from a finite record alone.

**Where you will use this.** Chapter 42.1's evaluation confidence intervals and Chapter 36's repeated experiments. This extends beyond the original paper's equations.

**Exercises.**

1. ★ What is the standard error at $n=400$ in this model?
2. ★★ How much more data halves the standard error?
3. ★★ Why does the weak law alone not justify a normal interval?
4. ★★★ Derive the variance of a mean of equally variable observations with common pairwise correlation $\rho$.

<details><summary>Solutions</summary>

1. $.4/\sqrt{400}=.02$.
2. Four times as much independent data, since $1/\sqrt4=1/2$.
3. It controls fixed-error probabilities, not the limiting shape of standardized errors. Normal critical values need an additional approximation or exact normal model.
4. The mean's variance is $n^{-2}[n\sigma^2+n(n-1)\rho\sigma^2]=\sigma^2[1+(n-1)\rho]/n$. There are $n(n-1)$ ordered cross terms. For positive fixed $\rho$, the expression tends to $\rho\sigma^2$ as $n$ grows, not to zero; iid error bars can be seriously misleading.

</details>

A distribution can describe observations, but generation also requires an algorithm that produces draws from it.

<a id="sampling"></a>
### 21. Sampling and decoding

**Definition.** Sampling from a categorical law means producing label $i$ with probability $p_i$. With cumulative sums $c_i=\sum_{j\leq i}p_j$ and $U\sim U(0,1)$, choose the interval $[c_{i-1},c_i)$ containing $U$, taking $c_0=0$.

**Why it exists / intuition.** Lay the probability weights end to end along a unit ruler. A uniform location hits a segment with probability equal to its length.

```text
0 -------- label 0 -------- .5 --- label 1 --- .8 -- label 2 -- 1
```

**Theorem:** the rule samples the specified law, since $P(c_{i-1}\leq U<c_i)=c_i-c_{i-1}=p_i$. Endpoint conventions have no effect in the ideal continuous model; software still needs a consistent boundary rule.

Temperature $T>0$ changes a positive law to $q_i=p_i^{1/T}/\sum_jp_j^{1/T}$, equivalently softmax of logits divided by $T$. Top-$k$ retains the $k$ largest probabilities. Top-$p$—write its threshold as $\tau$ to avoid confusing it with the law—retains the smallest sorted prefix whose cumulative mass is at least $\tau$, including the crossing token. Both truncation methods renormalize retained weights.

**Theorem, temperature and entropy:** with fixed logits and inverse temperature $\beta=1/T$, $dH/d\beta=-\beta\operatorname{Var}_q(z)\leq0$. To derive it, set $Z(\beta)=\sum_i e^{\beta z_i}$. Differentiation gives $(\ln Z)'=\mathbb E_q[z]$ and $(\mathbb E_q[z])'=\mathbb E_q[z^2]-\mathbb E_q[z]^2$. Since $\ln q_i=\beta z_i-\ln Z$, entropy is $H=\ln Z-\beta\mathbb E_q[z]$. Its derivative cancels the two mean terms, leaving the claimed negative variance. Therefore increasing positive temperature cannot decrease entropy. Chapter 16.9 uses this identity.

**Worked example, by hand.** For $(.5,.3,.2)$, cumulative boundaries are $.5,.8,1$. Inputs $.1,.6,.9$ select labels zero, one, two. At temperature two, take square roots and divide each by $\sqrt{.5}+\sqrt{.3}+\sqrt{.2}$. Top-two and top-$p$ threshold $.75$ both retain the first two entries, total $.8$, giving $(.5/.8,.3/.8,0)=(.625,.375,0)$.

**In Python.** `--item sampling`:

```python
import numpy as np
p, u = np.array([.5, .3, .2]), np.array([.1, .6, .9])
print("inverse cdf", np.searchsorted(np.cumsum(p), u, side="right"))
q = p**.5; q /= q.sum()
print("temperature 2", np.round(q, 6))
kept = p.copy(); kept[2] = 0; kept /= kept.sum()
print("top-2 / top-p=.75", kept)
```

**[run here]**

```text
inverse cdf [0 1 2]
temperature 2 [0.415446 0.321803 0.262751]
top-2 / top-p=.75 [0.625 0.375 0.   ]
```

**Common mistakes.**

- Removing the token that crosses the top-$p$ threshold.
- Forgetting renormalization after truncation.
- Scoring the original model's likelihood using modified decoding probabilities without saying so.

**Where you will use this.** Chapter 16.9 and Chapter 19's generation code. Paper §6 uses beam search for translation; these sampling modifications are later decoding choices, not claims about its Eq. 1.

**Exercises.**

1. ★ What does top-one return here?
2. ★★ What is the limit as temperature grows without bound?
3. ★★ Why can greedy next-token decoding miss the most likely complete sequence?
4. ★★★ Prove truncation to retained set $S$ is conditioning on membership in $S$.

<details><summary>Solutions</summary>

1. It puts all retained mass on label zero, giving deterministic selection.
2. Each positive $p_i^{1/T}$ tends to one, so the law tends to uniform over its positive support.
3. Sequence probability multiplies subsequent conditional probabilities. The locally largest first factor may lead to much smaller later factors than another first choice. Greedy maximizes only the present factor.
4. For $i\in S$, the event $X=i$ already implies $X\in S$. The conditional formula gives $P(X=i\mid X\in S)=p_i/\sum_{j\in S}p_j$ when retained mass is positive, and zero outside $S$. This is exactly renormalized truncation.

</details>

Once observations arrive, we often estimate a distribution's parameters rather than treating them as known.

<a id="estimation"></a>
### 22. Estimation, bias and n−1

**Definition.** An estimator $\hat\theta$ is a function of the sample used to estimate a parameter $\theta$. Its bias is $\mathbb E[\hat\theta]-\theta$. For $n\geq2$, sample variance is $s^2=(n-1)^{-1}\sum_i(X_i-\bar X)^2$. The empirical-distribution variance instead divides by $n$.

**Why it exists / intuition.** Centering on the fitted sample mean makes deviations artificially small compared with centering on the true mean. The $n-1$ corrects the expectation of that squared-deviation estimate under iid sampling; it is not a universal rule that all variances must use this denominator.

```text
true center mu -> unknown
sample center Xbar -> chosen from these same observations
residuals sum to zero -> one linear constraint
```

**Theorem:** for iid observations with finite variance $\sigma^2$, $\mathbb E[s^2]=\sigma^2$. Proof: expand around the true mean to obtain

$$\sum_i(X_i-\bar X)^2=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2.$$

The cross terms simplify because $\sum_i(X_i-\mu)=n(\bar X-\mu)$. Taking expectations gives $n\sigma^2-n(\sigma^2/n)=(n-1)\sigma^2$. Divide by $n-1$. Independence entered through the variance of the sample mean.

**Worked example, by hand.** For $[0,1,1,4]$, the mean is $6/4=1.5$. Squared residuals are $2.25,.25,.25,6.25$, totaling nine. The empirical variance is $9/4=2.25$; the unbiased-variance statistic is $9/3=3$. Its plug-in standard error for the mean is $s/\sqrt n=\sqrt3/2$. A statistic being unbiased does not imply this particular value equals the unknown parameter.

**In Python.** `--item estimation`:

```python
import numpy as np
x = np.array([0., 1., 1., 4.])
print("mean centered sum", x.mean(), np.sum((x-x.mean())**2))
print("divisors n and n-1", x.var(), x.var(ddof=1))
print("SE", x.std(ddof=1)/np.sqrt(len(x)))
```

**[run here]**

```text
mean centered sum 1.5 9.0
divisors n and n-1 2.25 3.0
SE 0.8660254037844386
```

**Common mistakes.**

- Calling the $n$-divisor empirical variance incorrect.
- Inferring that $s$ is unbiased because $s^2$ is.
- Treating a small sample variance as proof that rare large errors cannot occur.

**Where you will use this.** Chapter 42.1's estimated standard errors and Chapter 36's run summaries. Chapters 2 and 15 use the empirical variance for normalization; keep the purposes distinct.

**Exercises.** Adapted from prereq assessment 06, problem 12.

1. ★ What does `ddof=1` request in the code?
2. ★★ Find the bias of the $n$-divisor statistic under iid sampling.
3. ★★ What happens if every observation is one shared nonconstant variable?
4. ★★★ Prove the bias–variance identity for squared estimation error.

<details><summary>Solutions</summary>

1. Divide the centered sum by the count minus one rather than by the count.
2. Its expectation is $(n-1)\sigma^2/n$, so bias is $-\sigma^2/n$.
3. All residuals are zero and $s^2=0$, although the common variable has positive population variance. The iid unbiasedness theorem does not apply.
4. Write $\hat\theta-\theta=(\hat\theta-\mathbb E\hat\theta)+(\mathbb E\hat\theta-\theta)$. Expand the square and average. The centered cross term vanishes, leaving $\mathbb E[(\hat\theta-\theta)^2]=\operatorname{Var}(\hat\theta)+\operatorname{Bias}(\hat\theta)^2$, provided the second moment exists.

</details>

How should we choose a probability model from observations? Maximum likelihood leads directly to the loss used in next-token training.

<a id="mle"></a>
### 23. Maximum likelihood and training

**Definition.** The likelihood $L(\theta)=p_\theta(x_1,\ldots,x_n)$ treats observed data as fixed and varies the model parameter $\theta$. A maximum-likelihood estimate maximizes it over the allowed parameter space. The negative log-likelihood is $-\ln L$.

**Why it exists / intuition.** Prefer parameters under which the observed record receives more probability. This does not mean the parameter itself has a probability distribution. For continuous observations use the joint density, not the probability of an exact point.

```text
observed ordered labels -> product of model probabilities
                         -> log turns product into a sum
                         -> negate to obtain a minimization objective
```

**Theorem, central training identity:** for iid categorical observations with label counts $n_i$ and empirical frequencies $\hat p_i=n_i/n$,

$$-\ln L(q)=-\sum_i n_i\ln q_i=n\left[-\sum_i\hat p_i\ln q_i\right].$$

The bracket is empirical cross-entropy in nats. Proof: independence yields $L=\prod_tq_{x_t}=\prod_iq_i^{n_i}$; apply the logarithm's product rule. A positive observed count with $q_i=0$ has infinite loss. Unobserved labels contribute zero without evaluating $\ln0$.

**Worked example, by hand.** Counts $(3,1,0)$ give empirical law $(3/4,1/4,0)$. At $q=(1/2,1/4,1/4)$, ordered-record likelihood is $(1/2)^3(1/4)=1/32$. Hence NLL is $5\ln2$; average CE is $(5/4)\ln2$. To derive the optimum, maximize $\sum_i n_i\ln q_i$ subject to $\sum_iq_i=1$. On observed coordinates, Lagrange differentiation gives $n_i/q_i=\lambda$. Summing $q_i=n_i/\lambda$ gives $\lambda=n$, hence $q_i=\hat p_i$. Log concavity establishes a maximum; item 28 proves the global result including boundary cases through KL. Unobserved coordinates get zero at the closed-simplex optimum.

**In Python.** `--item mle`:

```python
import numpy as np
q, counts = np.array([.5, .25, .25]), np.array([3, 1, 0])
p = counts/counts.sum()
print("likelihood", np.prod(q**counts))
print("NLL and nCE", -np.log(np.prod(q**counts)), -counts.sum()*(p @ np.log(q)))
print("MLE", p, "likelihood", p[0]**3*p[1])
```

**[run here]**

```text
likelihood 0.03125
NLL and nCE 3.4657359027997265 3.465735902799726
MLE [0.75 0.25 0.  ] likelihood 0.10546875
```

**Common mistakes.**

- Calling likelihood a normalized probability over parameters.
- Dropping token conditioning because the loss is a sum.
- Confusing count-vector likelihood with ordered-record likelihood; the former includes a parameter-independent combinatorial factor.

**Where you will use this.** Chapter 16.4, Chapter 15's cross-entropy gradient, and paper §3.4's next-token predictions. For a language model use $-\sum_t\ln p_\theta(x_t\mid x_{<t})$ by the chain rule; tokens need not be iid. $x_{<t}$ denotes the preceding tokens. A batch mean must specify whether it weights tokens or sequences equally.

**Exercises.**

1. ★ What is the optimal ordered-record likelihood here?
2. ★★ Can finite softmax logits exactly represent the zero-count optimum?
3. ★★ Does minimizing training CE prove low test CE?
4. ★★★ Derive the Bernoulli MLE from $h$ successes and $n-h$ failures.

<details><summary>Solutions</summary>

1. $(3/4)^3(1/4)=27/256$.
2. No. Finite exponentials are strictly positive. They can approach the boundary probabilities arbitrarily closely, so the optimal loss may be an unattained infimum in logit space.
3. No. The identity is about the observed empirical distribution. Generalization requires assumptions and held-out evidence.
4. Differentiate $h\ln p+(n-h)\ln(1-p)$: $h/p-(n-h)/(1-p)=0$ gives $p=h/n$. For $0<h<n$, the second derivative is negative. For all failures or all successes, monotonicity places the optimum at the corresponding endpoint.

</details>

Likelihood evaluates data under parameters. Bayes adds an explicit probability model over the parameters themselves.

<a id="bayesian"></a>
### 24. The Bayesian view and MAP

**Definition.** A prior density $p(\theta)$ and likelihood $p(D\mid\theta)$ determine posterior density $p(\theta\mid D)=p(D\mid\theta)p(\theta)/p(D)$ when the evidence normalizer is positive and finite. Maximum a posteriori estimation, MAP, chooses a posterior-density mode in the declared parameter coordinates.

**Why it exists / intuition.** Begin with a stated uncertainty distribution, multiply by how well each parameter explains the data, and normalize. The posterior is a whole distribution; reducing it to one mode discards uncertainty.

```text
prior shape × likelihood shape -> posterior shape -> mode or mean
```

**Theorem:** maximizing posterior density is equivalent to minimizing $-\ln p(D\mid\theta)-\ln p(\theta)$, because the evidence denominator is constant in $\theta$. An isotropic zero-mean Gaussian prior of variance $\tau^2$ yields penalty $\|\theta\|_2^2/(2\tau^2)$, up to a constant. Here $\|\theta\|_2^2$ is the sum of squared parameter coordinates. If the data loss is averaged over $n$ observations, divide this penalty by $n$ to preserve the same objective's optimizer.

**Worked example, by hand.** For a coin probability $p$, take a Beta prior: density proportional to $p^{\alpha-1}(1-p)^{\beta-1}$ on $(0,1)$, with positive parameters. Multiplication by $p^h(1-p)^t$ gives Beta$(\alpha+h,\beta+t)$. With prior parameters $(2,2)$ and counts $(3,1)$, the posterior is proportional to $p^4(1-p)^2$. Its mode solves $4/p-2/(1-p)=0$, hence $p=2/3$. Its mean is $5/8$, using the beta-integral recurrence $B(a+1,b)/B(a,b)=a/(a+b)$ obtained by integration by parts. The MLE is $3/4$. For the mean formula, define $B(a,b)=\int_0^1p^{a-1}(1-p)^{b-1}dp$. Integration by parts gives $B(a+1,b)=aB(a,b+1)/b$. Also $B(a,b)=B(a+1,b)+B(a,b+1)$ by inserting $p+(1-p)=1$. Combining these identities gives the stated ratio. These are three different summaries, not competing arithmetic answers.

**In Python.** `--item bayesian`:

```python
import numpy as np
heads, tails, alpha, beta = 3, 1, 2, 2
post = np.array([alpha+heads, beta+tails])
print("posterior parameters", post)
print("posterior mean MAP MLE", post[0]/post.sum(), (post[0]-1)/(post.sum()-2), heads/(heads+tails))
print("Gaussian penalty at theta=2 tau=2", 2**2/(2*2**2))
```

**[run here]**

```text
posterior parameters [5 3]
posterior mean MAP MLE 0.625 0.6666666666666666 0.75
Gaussian penalty at theta=2 tau=2 0.5
```

**Common mistakes.**

- Calling MAP the posterior mean.
- Treating the prior as information-free.
- Equating a Gaussian-prior penalty with every optimizer's weight-decay implementation.

**Where you will use this.** Chapter 18's L2/AdamW distinction and Chapter 47's explicit modeling assumptions. The original attention paper does not claim its optimizer is Bayesian MAP inference.

**Exercises.**

1. ★ What posterior parameters follow from no observations?
2. ★★ Why does stronger Gaussian shrinkage correspond to smaller $\tau$?
3. ★★ Why is a prior's parameterization relevant to MAP?
4. ★★★ Derive the interior Beta posterior mode formula.

<details><summary>Solutions</summary>

1. They remain $\alpha,\beta$: multiplying by the empty-record likelihood one changes nothing.
2. The penalty coefficient is $1/(2\tau^2)$, which increases as $\tau$ decreases. The prior concentrates closer to zero.
3. A change of variables changes density by a Jacobian factor, which can move its mode. MAP is a mode of a density in specified coordinates, not a coordinate-free probability of a single continuous point.
4. For Beta$(a,b)$ with $a,b>1$, differentiate $(a-1)\ln p+(b-1)\ln(1-p)$. Setting the derivative to zero gives $p=(a-1)/(a+b-2)$. Negative second derivative ensures the unique interior maximum. Boundary-shaped priors require separate cases rather than blindly using the formula.

</details>

An estimate is rarely enough for an evaluation table. We need a procedure that states how sampling uncertainty was assessed.

<a id="inference"></a>
### 25. Tests, confidence intervals and bootstrap

**Definition.** A confidence interval is a data-dependent interval procedure whose coverage is the probability, over repeated samples, of containing the fixed parameter. A hypothesis test compares a statistic to its distribution under a specified null model. A p-value is the null probability of a result at least as extreme by a prespecified rule.

**Why it exists / intuition.** An observed difference combines an effect and sampling noise. Specify the null, sampling unit, tail direction and uncertainty procedure before choosing an interpretation.

```text
repeat sample -> recompute interval -> covers fixed parameter? yes/no
```

**Theorem [from docs]:** with iid normal observations and known population standard deviation, $\bar X\pm z_{1-\alpha/2}\sigma/\sqrt n$ has coverage $1-\alpha$. Here $z_u$ is the standard-normal quantile containing lower-tail probability $u$. Standardize the sample mean to see the coverage; [NIST's confidence-interval reference](https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm) states the model. Estimated-standard-error normal intervals for nonnormal observations are approximations. Small-sample normal means with estimated variance instead use Student's $t$ critical values; we do not derive that distribution here.

**Worked example, by hand.** Under ten independent fair coin flips, the one-sided probability of at least nine heads is $[\binom{10}9+\binom{10}{10}]/2^{10}=11/1024$. It is not the posterior probability that the coin is fair. For accuracy $80/100$, a normal plug-in standard error is $\sqrt{.8\cdot.2/100}=.04$, giving $.8\pm1.96(.04)$. Near zero or one this simple interval can fail badly.

Bootstrap resamples observations with replacement from the empirical distribution, recomputes the statistic, and uses its simulated quantiles. For $[0,1,1,4]$, one possible resample $[0,0,1,4]$ has mean $5/4$; the code below produces many such means. The percentile endpoints are an illustration of the algorithm, not a claim of exact coverage with such a tiny sample. For theory and limitations see [Shalizi's bootstrap notes](https://www.stat.cmu.edu/~cshalizi/dst/20/lectures/16/lecture-16.html) [from docs].

**In Python.** `--item inference`:

```python
import numpy as np
from math import comb
x = np.array([0., 1., 1., 4.])
rng = np.random.default_rng(0)
boot = rng.choice(x, size=(20000, len(x)), replace=True).mean(axis=1)
print("bootstrap percentile CI", np.quantile(boot, [.025, .975]))
print("one-sided p for >=9 of 10", sum(comb(10, k) for k in (9, 10))/2**10)
print("normal CI at 80/100", np.round(.8 + np.array([-1, 1])*1.96*np.sqrt(.8*.2/100), 6))
```

**[run here]**

```text
bootstrap percentile CI [0.25 3.25]
one-sided p for >=9 of 10 0.0107421875
normal CI at 80/100 [0.7216 0.8784]
```

**Common mistakes.**

- Reading a p-value as $P(\text{null}\mid\text{data})$.
- Calling a fixed frequentist interval a posterior-probability interval.
- Resampling individual dependent tokens when documents are the independent units.

**Where you will use this.** Chapter 42.1's intervals and bootstrap, Chapter 42.6's paired comparisons, Chapter 47.4's experiment design. These are evaluation tools beyond the attention equation.

**Exercises.**

1. ★ What would a prespecified two-sided fair-coin extremeness rule add to the tail?
2. ★★ Why resample paired model outcomes together?
3. ★★ Does a wider interval prove an effect is absent?
4. ★★★ Prove that inverting valid level-$\alpha$ tests gives confidence coverage at least $1-\alpha$.

<details><summary>Solutions</summary>

1. Add the equally extreme lower tail, at most one head. Symmetry doubles this tail probability; the rule must be chosen before examining the result.
2. Pairing retains covariance due to question difficulty. Resampling the two systems independently destroys that comparison structure.
3. No. It indicates weak precision under the procedure. Absence of a rejection is not proof of equality; an equivalence claim needs a meaningful margin and suitable analysis.
4. Define the confidence set to contain parameter values whose null tests do not reject. At the true parameter, exclusion occurs exactly when its test rejects. By that test's level guarantee, exclusion probability is at most $\alpha$, so inclusion probability is at least $1-\alpha$.

</details>

<a id="chapter-e"></a>
## Chapter E: Information and prediction

> **Mental model.** The data distribution supplies averaging weights; the prediction distribution supplies probabilities inside a logarithm. Entropy measures self-prediction cost. Cross-entropy measures prediction cost using another law. KL is the excess. Keep the two roles visible.

<a id="entropy"></a>
### 26. Entropy and perplexity

**Definition.** For a finite distribution $p$, entropy in bits is $H_2(p)=-\sum_{i:p_i>0}p_i\log_2p_i$. The surprise of outcome $i$ is $-\log_2p_i$. Entropy averages that surprise. Perplexity associated with this entropy is $2^{H_2(p)}$; in nats it is $\exp(H(p))$.

**Why it exists / intuition.** Rare outcomes should be more surprising; independent-event surprises should add. A negative logarithm has both properties because probabilities multiply and logarithms turn products into sums.

```text
probability 1/2 -> 1 bit     probability 1/4 -> 2 bits
entropy = probability-weighted average of those lengths
```

**Theorem:** entropy is nonnegative since each supported probability is at most one. A point mass has zero entropy. Zero-weight terms are defined by the continuous extension $\lim_{x\downarrow0}x\ln x=0$, not by evaluating $\ln0$; the limit follows, for example, by substituting $x=e^{-t}$ and letting $t\to\infty$.

**Worked example, by hand.** A fair coin has $-(1/2)(-1)-(1/2)(-1)=1$ bit. For $p=(1/2,1/4,1/4)$, surprises are $1,2,2$, so entropy is $(1/2)1+(1/4)2+(1/4)2=3/2$ bits. Its perplexity is $2^{3/2}=\sqrt8$, not an integer count of labels. Convert bits to nats by multiplying by $\ln2$.

**In Python.** `--item entropy`:

```python
import numpy as np
p = np.array([.5, .25, .25])
h = -p @ np.log2(p)
print("surprises", -np.log2(p))
print("bits perplexity nats", h, 2**h, h*np.log(2))
print("fair coin entropy", -np.array([.5, .5]) @ np.log2([.5, .5]))
```

**[run here]**

```text
surprises [1. 2. 2.]
bits perplexity nats 1.5 2.8284271247461903 1.0397207708399179
fair coin entropy 1.0
```

**Common mistakes.**

- Exponentiating a bit-valued entropy with base $e$.
- Calling high output entropy high prediction accuracy.
- Comparing per-token perplexity across different tokenizations without a common unit.

**Where you will use this.** Chapter 16.5–16.8 and Chapter 42.2. Measured LM perplexity normally exponentiates held-out average cross-entropy, not the model's own output entropy. Paper §5.4 notes label smoothing can worsen perplexity while improving other metrics.

**Exercises.** Adapted from prereq lesson 072.

1. ★ Find entropy and perplexity of a uniform law on four labels.
2. ★★ Why can perplexity be nonintegral?
3. ★★ Why skip zero probabilities before taking logs?
4. ★★★ Prove entropy adds for independent finite variables.

<details><summary>Solutions</summary>

1. Each surprise is two bits; entropy is two and perplexity four.
2. It is an exponentiated average surprise, an effective uniform alphabet size rather than a literal count.
3. The logarithm is undefined at zero; the weighted contribution is defined separately by its limit.
4. Substitute $p_{ij}=p_iq_j$ into joint entropy. Split $\log_2(p_iq_j)=\log_2p_i+\log_2q_j$. Summing each part over the other normalized marginal gives $H(X)+H(Y)$.

</details>

Self-prediction uses the true weights twice. Training usually supplies one set of weights and asks a different distribution to predict them.

<a id="cross_entropy"></a>
### 27. Cross-entropy

**Definition.** Cross-entropy in bits is $H_2(p,q)=-\sum_{i:p_i>0}p_i\log_2q_i$ when $q$ is positive on $p$'s support. If some positive $p_i$ meets $q_i=0$, define it as $+\infty$.

**Why it exists / intuition.** Draw outcomes using $p$, but pay the surprise assigned by $q$. The expected cost uses $p$ outside the log and $q$ inside it.

```text
actual event frequency p_i × prediction cost -log(q_i)
```

**Theorem, decomposition:** define $D_2(p\|q)=\sum_{p_i>0}p_i\log_2(p_i/q_i)$. Expanding the logarithm gives $D_2=-H_2(p)+H_2(p,q)$, hence $H_2(p,q)=H_2(p)+D_2(p\|q)$. The next item proves the last term is nonnegative. If support is missing, both CE and KL are infinite; the identity is still defined without subtracting infinities.

**Worked example, by hand.** Let $p=(3/4,1/4)$ and $q=(1/2,1/2)$. Every outcome costs one bit under $q$, so CE is one bit. Self-entropy is $-(3/4)\log_2(3/4)-(1/4)\log_2(1/4)$. Subtract it from one to obtain the excess prediction cost shown below. For a one-hot target on the first label, natural-log CE reduces to $-\ln q_1=\ln2$; all other target weights vanish.

**In Python.** `--item cross_entropy`:

```python
import numpy as np
p, q = np.array([.75, .25]), np.array([.5, .5])
h, ce = -p @ np.log2(p), -p @ np.log2(q)
print("H CE gap bits", np.round([h, ce, ce-h], 6))
print("one-hot nats", -np.array([1., 0.]) @ np.log(q))
```

**[run here]**

```text
H CE gap bits [0.811278 1.       0.188722]
one-hot nats 0.6931471805599453
```

**Common mistakes.**

- Swapping target and prediction roles.
- Taking the model's entropy instead of its target-weighted loss.
- Clipping zero predictions without admitting the prediction law changed.

**Where you will use this.** Chapters 2's loss introduction, 15's backward pass, 16.6, and paper §3.4's output distribution. Soft targets from label smoothing still sum to one.

**Exercises.**

1. ★ What is $H(p,p)$?
2. ★★ Which terms survive with target label $j$?
3. ★★ Does one correct argmax guarantee a small CE?
4. ★★★ Derive $\partial L/\partial z_j=q_j-t_j$ for softmax logits and fixed normalized target $t$.

<details><summary>Solutions</summary>

1. Entropy $H(p)$, by identical definitions.
2. Only the selected target coordinate, giving $-\ln q_j$.
3. No. Argmax uses only ranking; CE depends on how much probability reaches the target.
4. Put $A(z)=\ln\sum_i e^{z_i}$ and $\ln q_i=z_i-A$. Since $\sum_i t_i=1$, $L=A-\sum_i t_iz_i$. Differentiate: $\partial A/\partial z_j=e^{z_j}/\sum_i e^{z_i}=q_j$, leaving $q_j-t_j$. The target must stay fixed during differentiation.

</details>

The excess term has a sign that is not obvious coordinate by coordinate. Its proof is a central information-theory argument.

<a id="kl"></a>
### 28. KL divergence and Jensen’s inequality

**Definition.** $D_{\mathrm{KL}}(p\|q)=\sum_{p_i>0}p_i\ln(p_i/q_i)$ is directed relative entropy in nats, with infinite value if $q$ misses positive $p$ support. The double bar is a separator, not a norm.

**Why it exists / intuition.** KL measures excess expected log loss from using $q$ for outcomes drawn under $p$. Direction specifies which distribution supplies those outcomes.

```text
p chooses where we look; q chooses the prediction cost there.
```

**Theorem, Jensen for $-\ln$:** for positive $x_i$ and weights $w_i$ summing to one, $\sum_iw_i(-\ln x_i)\geq-\ln(\sum_iw_ix_i)$. Proof: convexity means the graph lies below each chord, giving the two-point weighted inequality. Here $(-\ln x)''=1/x^2>0$ proves convexity. Inductively combine the first group of weights into their weighted mean, apply the two-point inequality, then apply the induction hypothesis within that group. Strict convexity makes equality require equal positively weighted inputs.

**Theorem, Gibbs inequality:** $D_{\mathrm{KL}}(p\|q)\geq0$, equality exactly when $p=q$. On $S=\{i:p_i>0\}$ apply Jensen with $w_i=p_i,x_i=q_i/p_i$:

$$D_{\mathrm{KL}}(p\|q)\geq-\ln\sum_{i\in S}q_i\geq0.$$

Equality requires both constant ratios on $S$ and no $q$ mass outside $S$, hence ratios one. Missing support gives infinity directly.

**Worked example, by hand.** For $(3/4,1/4)$ against $(1/2,1/2)$, the bit contributions are $(3/4)\log_2(3/2)$ and $(1/4)\log_2(1/2)=-1/4$. Their sum is positive, although one term is negative. Reversing the laws gives a different value.

**In Python.** `--item kl`:

```python
import numpy as np
p, q = np.array([.75, .25]), np.array([.5, .5])
print("terms bits", np.round(p*np.log2(p/q), 6))
print("forward reverse bits", np.round([p @ np.log2(p/q), q @ np.log2(q/p)], 6))
print("Jensen ratio mean", p @ (q/p))
```

**[run here]**

```text
terms bits [ 0.438722 -0.25    ]
forward reverse bits [0.188722 0.207519]
Jensen ratio mean 1.0
```

**Common mistakes.**

- Requiring every summand to be nonnegative.
- Calling KL a symmetric distance.
- Estimating a KL expectation with samples from the wrong law.

**Where you will use this.** Chapters 16.6 and 24: RLHF can penalize $\mathbb E_{y\sim\pi_\theta}[\ln\pi_\theta(y\mid x)-\ln\pi_{\rm ref}(y\mid x)]$. Here $x$ is the prompt, $y$ a response and $\pi_{\rm ref}$ a reference policy. DPO uses policy/reference log ratios derived from a KL-regularized preference objective; it is not simply supervised CE plus an arbitrary pairwise KL. See Chapter 43.6–43.7.

**Exercises.** Adapted from prereq lesson 072.

1. ★ What is $D(p\|p)$?
2. ★★ What if $p_i>0,q_i=0$?
3. ★★ Why is support mass included in the proof?
4. ★★★ Prove $H(p)\leq\ln K$ for $K$ labels.

<details><summary>Solutions</summary>

1. Zero: every supported ratio is one and its logarithm zero.
2. Divergence is infinite, not an ordinary finite computation involving division by zero.
3. The ratios average to $q(S)$, possibly less than one. Forgetting this allows a false equality claim when $q$ wastes mass outside $p$'s support.
4. Compare with uniform $u_i=1/K$. Expansion gives $D(p\|u)=\ln K-H(p)\geq0$. Equality holds exactly at the uniform distribution by Gibbs equality.

</details>

KL also measures how far a joint distribution is from what independence would predict.

<a id="mutual_information"></a>
### 29. Mutual information

**Definition.** For finite variables, mutual information is $I(X;Y)=D_{\mathrm{KL}}(p_{X,Y}\|p_Xp_Y)$. Conditional entropy is $H(X\mid Y)=\sum_yp_Y(y)H(p_{X\mid Y=y})$, omitting zero-mass conditions.

**Why it exists / intuition.** Compare the real joint table with a table reconstructed by multiplying its margins. Differences reveal statistical dependence, including patterns correlation can miss.

```text
joint table -> compare with outer product of its marginals
```

**Theorem:** $I(X;Y)=H(X)-H(X\mid Y)\geq0$, and it vanishes exactly under independence. Proof: use $p(x,y)=p_Y(y)p(x\mid y)$ inside the KL log ratio. The $p_Y$ factors cancel; the remaining terms sum to $H(X)-H(X\mid Y)$. Nonnegativity and the equality condition follow from Gibbs. Thus conditioning reduces entropy on average, though a particular condition can increase it.

**Worked example, by hand.** Let $X$ be a fair bit and $Y=X$. Joint mass $1/2$ lies at each diagonal cell; off-diagonal mass is zero. The product-of-marginals table has $1/4$ in every cell. Each supported ratio is two, so MI is $(1/2)\log_2 2+(1/2)\log_2 2=1$ bit. Equivalently, $H(X)=1$ and $H(X\mid Y)=0$ because observing $Y$ determines $X$.

**In Python.** `--item mutual_information`:

```python
import numpy as np
joint = np.diag([.5, .5])
product = np.outer(joint.sum(axis=1), joint.sum(axis=0))
mask = joint > 0
mi = np.sum(joint[mask]*np.log2(joint[mask]/product[mask]))
print("MI bits", mi, "independent joint", product.tolist())
```

**[run here]**

```text
MI bits 1.0 independent joint [[0.25, 0.25], [0.25, 0.25]]
```

**Common mistakes.**

- Reading dependence as causation.
- Confusing zero correlation with zero mutual information.
- Assuming continuous differential entropy has all finite-entropy properties.

**Where you will use this.** Chapter 16's conditional prediction and Chapter 26's contrastive-learning interpretation. The original attention weights do not directly measure mutual information.

**Exercises.**

1. ★ Find MI for independent fair bits.
2. ★★ What is $I(X;X)$?
3. ★★ Can a common cause create mutual information?
4. ★★★ Prove symmetry $I(X;Y)=I(Y;X)$.

<details><summary>Solutions</summary>

1. Zero: the joint law already equals the product law.
2. $H(X)$, because conditioning on itself leaves no uncertainty in a finite variable.
3. Yes. Shared dependence can change the joint table even without direct causal influence between the observed variables.
4. Expand the KL definition into $\sum p_{xy}\ln p_{xy}-\sum p_{xy}\ln p_X(x)-\sum p_{xy}\ln p_Y(y)$. Marginalize the last two sums to obtain $H(X)+H(Y)-H(X,Y)$, unchanged by exchanging the variables.

</details>

Entropy can also select a probability distribution when all we have are scores and a preference for retaining uncertainty.

<a id="max_entropy"></a>
### 30. Softmax and maximum entropy

**Definition.** For finite logits $z_i$, temperature $T>0$ and normalizer $Z=\sum_i e^{z_i/T}$, softmax gives $q_i=e^{z_i/T}/Z$. A logit is a real score, not itself a probability. Log-sum-exp is $\ln Z$.

**Why it exists / intuition.** Exponentiation makes weights positive, normalization gives total one, and score differences determine probability ratios.

```text
scores z -> positive weights exp(z/T) -> normalized law q
```

**Theorem, entropy-regularized maximization:** $q$ uniquely maximizes $\sum_ip_iz_i+TH(p)$ over probability vectors $p$. Derivation: a Lagrange multiplier $\lambda$ for $\sum p_i=1$ gives $z_i-T(\ln p_i+1)+\lambda=0$, hence $p_i\propto e^{z_i/T}$. To verify the global optimum including boundaries, expand KL to get

$$\sum_ip_iz_i+TH(p)=T\ln Z-TD_{\mathrm{KL}}(p\|q).$$

Gibbs proves the unique maximum. Equivalently, maximize entropy subject to a fixed expected score; its multiplier gives an exponential law. Without the score constraint, maximum entropy is uniform, not arbitrary softmax.

**Worked example, by hand.** At $T=1,z=(\ln2,0,0)$, exponential weights are $(2,1,1)$ and probabilities $(1/2,1/4,1/4)$. The maximum objective is $\ln4$. Adding a common thousand to the logits cancels during normalization. Compute with $d_i=z_i-\max_jz_j$: $\ln q_i=d_i-\ln\sum_j e^{d_j}$. This avoids overflowing exponentials and avoids taking a logarithm of an underflowed probability.

**In Python.** `--item max_entropy`:

```python
import numpy as np
z = np.log(np.array([2., 1., 1.])) + 1000
shifted = z - z.max()
logp = shifted - np.log(np.exp(shifted).sum())
p = np.exp(logp)
print("softmax", np.round(p, 6))
print("objective logZ", np.round(p @ (z-1000) - p @ logp, 6))
print("target gradient", np.round(p - np.array([1., 0., 0.]), 6))
```

**[run here]**

```text
softmax [0.5  0.25 0.25]
objective logZ 1.386294
target gradient [-0.5   0.25  0.25]
```

**Common mistakes.**

- Saying unconstrained maximum entropy yields any desired softmax.
- Normalizing over the wrong tensor axis.
- Masking every entry: an all-forbidden row has no distribution to normalize.

**Where you will use this.** Chapters 2, 8 and 15's softmax derivatives; paper Eq. 1 and §3.4. A mask removes forbidden support before normalizing the remaining entries.

**Exercises.** Adapted from prereq lesson 073.

1. ★ Recover $\ln(q_i/q_j)$ from the logits.
2. ★★ Why does a common shift cancel?
3. ★★ What does temperature trade off in the objective?
4. ★★★ Derive the softmax Jacobian and explain its covariance form.

<details><summary>Solutions</summary>

1. It equals $(z_i-z_j)/T$ because the normalizer cancels.
2. Each weight gains the same factor $e^{c/T}$, which divides out.
3. Larger $T$ gives entropy greater weight relative to expected score; finite unequal scores then produce a flatter distribution.
4. At $T=1$, differentiate $q_i=e^{z_i-\ln Z}$. Since $\partial\ln Z/\partial z_j=q_j$, $\partial q_i/\partial z_j=q_i(\delta_{ij}-q_j)$, with $\delta_{ij}$ one for equal indices and zero otherwise. The matrix is $\operatorname{diag}(q)-qq^\top$, exactly the one-hot covariance from item 15. General temperature adds a factor $1/T$.

</details>

<a id="chapter-f"></a>
## Chapter F: Sequences and experiments

> **Mental model.** Probabilities become a research tool when attached to a sampling process and a question. Identify what varies: tokens within a sequence, questions within an evaluation, or seeds across training runs. These are different sources of uncertainty.

<a id="markov"></a>
### 31. Markov chains and bigrams

**Definition.** A time-homogeneous Markov chain has $P(X_{t+1}=j\mid X_0,\ldots,X_t)=P_{X_tj}$: the next-state law depends only on the current state, through a fixed transition matrix $P$. Each row is nonnegative and sums to one. A stationary row distribution $\pi$ satisfies $\pi P=\pi$.

**Why it exists / intuition.** A bigram model remembers the previous token, replacing the full history by one state. Stationarity means the distribution is preserved by a transition, not that the chain stops moving.

```text
A --.25--> B       A --.75--> A
B --.50--> A       B --.50--> B
```

**Worked example, by hand.** Use $P=\begin{bmatrix}3/4&1/4\\1/2&1/2\end{bmatrix}$. Starting at $A$ gives row law $(1,0)P=(3/4,1/4)$. For stationarity write $\pi=(a,1-a)$. The first-coordinate equation is $a=(3/4)a+(1/2)(1-a)=1/2+a/4$, so $3a/4=1/2$ and $a=2/3$. Starting in this stationary law, sequence $ABA$ has probability $(2/3)(1/4)(1/2)=1/12$.

**Theorem for this example:** if the current probability of $A$ is $a_t$, then $a_{t+1}-2/3=(a_t-2/3)/4$. Iterating yields $(1/4)^t(a_0-2/3)\to0$, proving convergence here. We do not infer convergence for every transition matrix merely from existence of a stationary law.

**In Python.** `--item markov`:

```python
import numpy as np
P = np.array([[.75, .25], [.5, .5]])
pi = np.array([2/3, 1/3])
print("one step", np.array([1., 0.]) @ P)
print("stationarity residual", np.round(pi @ P - pi, 12))
print("A B A probability", pi[0]*P[0, 1]*P[1, 0])
```

**[run here]**

```text
one step [0.75 0.25]
stationarity residual [0. 0.]
A B A probability 0.08123456789005333
```

**Common mistakes.**

- Multiplying row distributions on the wrong side.
- Equating stationarity with independence of successive states.
- Claiming every chain converges; a deterministic alternating chain is periodic.

**Where you will use this.** Chapter 16's n-gram models. Paper §3.1's autoregressive Transformer uses the available prefix, not merely the preceding token; conditional-distribution language survives while the bigram restriction is relaxed.

**Exercises.**

1. ★ What is the probability of $B$ after starting at $A$ and taking one step?
2. ★★ How do observed transition counts estimate a row?
3. ★★ What ambiguity arises when a row has no observations?
4. ★★★ Prove a stochastic transition matrix preserves total probability.

<details><summary>Solutions</summary>

1. $1/4$, read from row $A$, column $B$.
2. Divide each outgoing count by the row's total, the categorical MLE for that context.
3. Division by zero is undefined; data supply no outgoing estimate. A declared smoothing or prior rule is needed.
4. If $r$ is a probability row, then $(rP)_j=\sum_i r_iP_{ij}\geq0$. Summing over $j$ gives $\sum_i r_i\sum_jP_{ij}=\sum_i r_i=1$.

</details>

A normalized model can still be overconfident. Calibration tests whether its probabilities match observed frequencies.

<a id="calibration"></a>
### 32. Calibration

**Definition.** A binary forecast $C\in[0,1]$ for correctness $Y\in\{0,1\}$ is calibrated when $\mathbb E[Y\mid C]=C$ almost surely, that is, with probability one. A reliability diagram groups similar forecasts and plots mean confidence against observed correctness frequency.

**Why it exists / intuition.** Among predictions made with a stated confidence, compare the success frequency. Calibration and accuracy answer different questions: a constant base-rate forecast can be calibrated while ranking examples poorly.

![Two confidence bins below the perfect-calibration diagonal](figures/math/math4_calibration.png)

**Worked example, by hand.** Four forecasts at $.6$ have correctness $1,1,0,0$, so accuracy is $2/4=.5$. Four at $.9$ have $1,1,1,0$, so accuracy is $3/4=.75$. Expected calibration error, ECE, is the count-weighted absolute bin gap: $(4/8)|.5-.6|+(4/8)|.75-.9|=.125$. This finite-bin statistic estimates a property of a sampling law and depends on the bins. The binary Brier score is mean squared probability error; here the total squared error is $1.04+.84=1.88$, divided by eight to give $.235$.

**In Python.** `--item calibration`:

```python
import numpy as np
confidence = np.array([.6, .6, .6, .6, .9, .9, .9, .9])
correct = np.array([1, 1, 0, 0, 1, 1, 1, 0])
gaps = [abs(correct[confidence == c].mean()-c) for c in (.6, .9)]
print("bin accuracies", [correct[confidence == c].mean() for c in (.6, .9)])
print("ECE", np.round(np.mean(gaps), 6))
print("Brier", np.round(np.mean((confidence-correct)**2), 6))
```

**[run here]**

```text
bin accuracies [np.float64(0.5), np.float64(0.75)]
ECE 0.125
Brier 0.235
```

**Common mistakes.**

- Reporting ECE without bin counts or binning rules.
- Assuming low ECE proves individual predictions are correct.
- Fitting a calibration transform and reporting its performance on the same labels.

**Where you will use this.** Chapters 16.10 and 42.7. A Transformer output softmax supplies probabilities; paper Eq. 1's attention weights are not, by normalization alone, confidence in factual correctness.

**Exercises.**

1. ★ Which displayed bin has the larger calibration gap?
2. ★★ What happens if both bins are merged?
3. ★★ Why can tiny bins mislead?
4. ★★★ Prove expected Brier score is minimized by the true Bernoulli probability.

<details><summary>Solutions</summary>

1. The $.9$ bin has gap $.15$, compared with $.1$.
2. Mean confidence is $.75$ and accuracy $.625$, giving gap $.125$ here. Other datasets can have opposite-signed bin errors that cancel after merging.
3. A bin's empirical success fraction can vary greatly with few observations. Apparent miscalibration may partly be sampling noise.
4. If $Y\sim\operatorname{Bernoulli}(p)$, expand $\mathbb E[(q-Y)^2]=q^2-2qp+p=(q-p)^2+p(1-p)$. Only the squared discrepancy depends on $q$, and it is uniquely minimized at $q=p$.

</details>

Expected quantities can be expensive to calculate exactly. Sampling provides a general numerical approximation, and probability tells us how to improve it.

<a id="monte_carlo"></a>
### 33. Monte Carlo and variance reduction

**Definition.** Monte Carlo estimation approximates $\mu=\mathbb E[f(X)]$ by $\hat\mu=n^{-1}\sum_i f(X_i)$ from iid draws. If the transformed variable has finite variance, the estimator is unbiased and its variance is $\operatorname{Var}(f(X))/n$, by linearity and the variance-of-a-mean theorem.

**Why it exists / intuition.** Spend random draws where the probability model puts weight. More draws help, but a lower-variance quantity with the same expectation can help more per draw.

```text
raw contribution f(X) -> subtract predictable zero-mean variation
                      -> same expectation, potentially smaller variance
```

A control variate uses a known-mean variable $G$: $F_c=f(X)-c(G-\mathbb E G)$. **Theorem:** its variance is $\operatorname{Var}(f)+c^2\operatorname{Var}(G)-2c\operatorname{Cov}(f,G)$. Expansion proves this; minimizing the quadratic gives $c^*=\operatorname{Cov}(f,G)/\operatorname{Var}(G)$ when that denominator is positive.

**Worked example, by hand.** Estimate $\int_0^1u^2du=1/3$. Under uniform $U$, raw variance is $\mathbb E[U^4]-(1/3)^2=1/5-1/9=4/45$. Choose $G=U$, with covariance $1/4-(1/3)(1/2)=1/12$ and variance $1/12$, hence $c^*=1$. The controlled contribution $U^2-U+1/2$ has variance $4/45-1/12=1/180$. Antithetic pairing $(U^2+(1-U)^2)/2$ gives exactly that same contribution. Compare equal computation costs: an antithetic pair uses two function evaluations. The fixed inputs below check arithmetic, not a stochastic accuracy guarantee.

**In Python.** `--item monte_carlo`:

```python
import numpy as np
u = np.array([.1, .3, .7, .9])
f = u*u
paired = (u*u + (1-u)**2)/2
controlled = f - (u-.5)
print("raw paired controlled means", f.mean(), paired.mean(), controlled.mean())
print("population variances", 4/45, 1/180, 1/180)
print("baseline gradients", np.array([-.5, .5])*np.array([0., 1.]), np.array([-.5, .5])*np.array([-.5, .5]))
```

**[run here]**

```text
raw paired controlled means 0.35 0.35 0.35
population variances 0.08888888888888889 0.005555555555555556 0.005555555555555556
baseline gradients [-0.   0.5] [0.25 0.25]
```

**Common mistakes.**

- Counting correlated members of a pair as independent replicates.
- Choosing controls whose expectations are unknown without accounting for their estimation.
- Assuming every baseline reduces variance.

**Where you will use this.** Chapter 43.2's policy gradient. For a finite positive policy $\pi_\theta(a\mid s)$, the score is $g=\nabla_\theta\ln\pi_\theta(a\mid s)$. Its expectation is $\sum_a\nabla_\theta\pi_\theta(a\mid s)=0$. Thus a state-only baseline $b(s)$ does not change $\mathbb E[gR]$ when subtracted from reward $R$. For a fair binary policy with score $a-.5$ and reward $a$, baseline $.5$ makes both gradient contributions $.25$ in the code.

**Exercises.**

1. ★ Why does control subtraction preserve expectation?
2. ★★ Does centering an action-dependent baseline automatically preserve a policy gradient?
3. ★★ What fails with infinite variance?
4. ★★★ Derive the optimal scalar policy-gradient baseline for minimizing the second moment of $g(R-b)$.

<details><summary>Solutions</summary>

1. The subtracted term has expectation $c(\mathbb E G-\mathbb E G)=0$.
2. No. The product with the score may have nonzero mean; state-only independence from the sampled action is the sufficient condition used here.
3. The finite-variance standard-error formula and stated CLT are unavailable; a finite simulation does not repair the missing moment.
4. Expand $\mathbb E[\|g\|^2(R-b)^2]$ as a quadratic in $b$. Differentiating gives $b^*=\mathbb E[\|g\|^2R]/\mathbb E[\|g\|^2]$ when the denominator is positive. Because the mean gradient is baseline-independent under the stated condition, minimizing this second moment minimizes total variance. It need not equal mean reward.

</details>

The final step is to apply these ideas to decisions about model changes, where selection itself affects the evidence.

<a id="experiments"></a>
### 34. Statistics of experiments

**Definition.** An effect size specifies the magnitude of a comparison, such as the population mean paired difference $\Delta=\mathbb E[B-A]$. A seed initializes a pseudorandom generator; changing it can vary initialization, sampling and other run choices. Multiple comparisons occur when several candidate effects or hypotheses are examined before selecting a reported result.

**Why it exists / intuition.** A result table has a sampling process behind it. Distinguish run-to-run variation from question-to-question variation and variation across datasets. More test questions do not estimate training-seed variance.

```text
matched run     A score     B score     difference
same conditions   A_i         B_i         B_i-A_i
```

**Worked example, by hand.** Scores $A=(70,72,68,74)$ and $B=(72,73,71,74)$ yield differences $(2,1,3,0)$ percentage points. Their mean is $6/4=1.5$. Squared deviations total five, so sample variance is $5/3$, SD $\sqrt{5/3}$ and SE $\sqrt{5/3}/2$. The four pairs are an arithmetic fixture, not evidence about an actual model. Standardized paired effect size divides the mean difference by its SD; raw percentage points often communicate the practical change more directly.

**Theorem, familywise union bound:** if each of $m$ true-null tests has false-rejection probability at most $\alpha/m$, the probability of at least one false rejection is at most $\alpha$. Sum the error-event probabilities using the union bound. No independence between tests is needed. Under independent tests each at level $.05$, twenty tests have at-least-one-error probability $1-.95^{20}$, much greater than $.05$.

**In Python.** `--item experiments`:

```python
import numpy as np
A, B = np.array([70., 72., 68., 74.]), np.array([72., 73., 71., 74.])
d = B-A
print("paired differences", d)
print("effect SD SE", d.mean(), d.std(ddof=1), d.std(ddof=1)/np.sqrt(len(d)))
print("20 independent false alarms", 1-.95**20)
print("Bonferroni threshold", .05/20)
```

**[run here]**

```text
paired differences [2. 1. 3. 0.]
effect SD SE 1.5 1.2909944487358056 0.6454972243679028
20 independent false alarms 0.6415140775914581
Bonferroni threshold 0.0025
```

**Common mistakes.**

- Reporting only the best seed or sweep winner.
- Counting repeated or overlapping examples as independent evidence.
- Treating statistical significance as practical importance.

**Where you will use this.** Chapters 36.4–36.5 and 47.4; Chapter 42's evaluation protocol. Paper result tables motivate comparisons, but reproducing a table also requires its experimental conditions.

**Exercises.** Adapted in part from prereq lesson 074's selection argument.

1. ★ What is the Bonferroni threshold for the displayed twenty tests?
2. ★★ Why preserve pairing in the analysis?
3. ★★ Why is the reported winner not a prespecified single model?
4. ★★★ If every fixed candidate's empirical risk differs from its population risk by at most $\epsilon$, prove that exact empirical-risk minimization has excess population risk at most $2\epsilon$ within that class.

<details><summary>Solutions</summary>

1. $.05/20=.0025$. This controls the union of true-null errors under valid individual tests.
2. Paired differences retain covariance from shared conditions. Their variability is the quantity relevant to the paired effect, rather than two unrelated score variances.
3. The evaluation data influenced which model was reported. Selection considered more possibilities than the final row shows; fresh held-out evaluation or a valid simultaneous guarantee is needed.
4. Let $\hat h$ minimize empirical risk $\hat R$ and $h^*$ minimize population risk $R$ in the fixed class. Then $R(\hat h)\leq\hat R(\hat h)+\epsilon\leq\hat R(h^*)+\epsilon\leq R(h^*)+2\epsilon$. The first inequality covers a selected index because the premise holds simultaneously for every candidate. It does not follow from a one-model bound applied after selection.

</details>

<a id="do"></a>
### 🔬 Do: Measure the square-root law, then break its assumption

**Research move:** a seed-replicated test with a declared tolerance, then a controlled violation of one assumption whose effect you predict. Item 19's $\sigma/\sqrt n$ law assumes independence; evaluation questions often come in clusters ([Chapter 42](42_evaluation.md)).

**Question.** (A) Do Bernoulli($.2$) sample means follow slope $-1/2$ on a log–log plot? (B) If the 256 observations behind each mean come in clusters of size $m$, each copying its cluster's shared draw with probability $1/2$, by what factor does the SD grow?

**Prediction: write in `work/day0/math4/log.md` before running.**

1. Each seed's slope is within ±____ of $-0.5$ (we use 0.02).
2. At $m=16$ the SD grows by ____. (Two cluster-mates both copy with probability $1/4$, so their correlation is $\rho=$ ____; item 12's variance of a sum gives $\sqrt{1+(m-1)\rho}$.)
3. Every cell, $m\in\{1,4,16,64\}$ and every seed, is within ____% of that model (we use 5%).

**Design.** A: the chapter's experiment, with $n$ from 1 to 1024, 20,000 means per size, and the shared-bit control. B: $n=256$ and $p=.2$ fixed, with cluster size $m$ as the only change. Metric: SD across means, and its ratio to $\sqrt{p(1-p)/n}$. Variance sources: three seeds per part, and the Monte Carlo error of an SD from 20,000 means (about 0.5%), which limits how tight a tolerance can be.

**[run here]** (about a second; leave off `--figures`, which rewrites the book's own figures in `tutorial/figures/math/`; the `>` redirect already saves each run, so `--save` is not needed):

```bash
mkdir -p work/day0/math4
for seed in 0 1 2; do
  OMP_NUM_THREADS=4 .venv/bin/python -B code/math/math4.py --experiment --seed $seed > work/day0/math4/iid_seed$seed.json
done
grep -h '"slope"' work/day0/math4/iid_seed*.json
OMP_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/math4/clusters.txt
import json
import numpy as np
p, n, share, reps = 0.2, 256, 0.5, 20_000      # 256 observations per mean, 20,000 means per cell
rows = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    for m in (1, 4, 16, 64):                    # cluster size; 256/m clusters per mean
        c = n // m
        shared = rng.random((reps, c, 1)) < p             # one Bernoulli draw per cluster
        own = rng.random((reps, c, m)) < p                # one Bernoulli draw per observation
        copy = rng.random((reps, c, m)) < share           # each observation copies its cluster's draw with prob. 0.5
        means = np.where(copy, shared, own).reshape(reps, n).mean(axis=1)
        inflation = means.std(ddof=1) / np.sqrt(p * (1 - p) / n)
        rows.append(dict(seed=seed, m=m, sd=float(means.std(ddof=1)), inflation=float(inflation)))
        print(f"seed {seed}  cluster size {m:2d}  SD of mean {means.std(ddof=1):.5f}  inflation over iid {inflation:.3f}")
json.dump(rows, open('work/day0/math4/clusters.json', 'w'), indent=1)
PY
```

**What would change your mind.** A slope outside tolerance sends you to the sampler and variance code before you doubt a proved theorem; check the shared-bit control first. A Part B cell outside tolerance falsifies $\sqrt{1+(m-1)\rho}$ for this generator. Using $\rho=1/2$ instead of $1/4$ fails visibly at $m=64$.

**What this does not show.** Real clusters have unequal sizes and an unknown $\rho$ that must be estimated. A simulation that matches your formula cannot catch an error the two share; your hand derivation is the independent check.

<details><summary>Author's reference results [run here]. Open after scoring.</summary>

Part A, seed zero (`n, measured SD, predicted SD, SD×√n`); fitted slope **−0.501229**, shared-bit control SD **0.400385**; seeds 1 and 2 gave −0.500521 and −0.500731:

```text
   1  0.400833  0.400000  0.400833
   4  0.198837  0.200000  0.397675
  16  0.100791  0.100000  0.403162
  64  0.049450  0.050000  0.395602
 256  0.024841  0.025000  0.397450
1024  0.012429  0.012500  0.397716
```

![Standardized Bernoulli sample means and the measured square-root error law](figures/math/math4_clt.png)

Part B:

```text
seed 0  cluster size  1  SD of mean 0.02501  inflation over iid 1.000
seed 0  cluster size  4  SD of mean 0.03294  inflation over iid 1.317
seed 0  cluster size 16  SD of mean 0.05451  inflation over iid 2.180
seed 0  cluster size 64  SD of mean 0.10230  inflation over iid 4.092
seed 1  cluster size  1  SD of mean 0.02510  inflation over iid 1.004
seed 1  cluster size  4  SD of mean 0.03282  inflation over iid 1.313
seed 1  cluster size 16  SD of mean 0.05442  inflation over iid 2.177
seed 1  cluster size 64  SD of mean 0.10345  inflation over iid 4.138
seed 2  cluster size  1  SD of mean 0.02498  inflation over iid 0.999
seed 2  cluster size  4  SD of mean 0.03309  inflation over iid 1.323
seed 2  cluster size 16  SD of mean 0.05477  inflation over iid 2.191
seed 2  cluster size 64  SD of mean 0.10097  inflation over iid 4.039
```

With $\rho=1/4$ the model gives 1.323, 2.179 and 4.093; every cell is within 2%. At $m=16$, 256 observations carry about as much information as 54 independent ones.

</details>

**Analysis.** Logarithms turn $\sigma/\sqrt n$ into slope $-1/2$. The discrete histogram in the figure is expected: the normal approximation concerns cumulative probabilities. What would an evaluation report that used the iid formula at $m=64$ have claimed?

<a id="act"></a>
### 📓 Act: Keep an evidence-based log

In `work/day0/math4/log.md` ([format](../code/research/research_log_template.md)), record the date, question, prediction, design, result (three slopes, your $\rho$, the worst Part B cell), surprise, prediction score and next step. Put a 150-word abstract in `abstract.md`, keeping proof and simulation separate. **Score each prediction** *hit*, *near* (right direction, wrong size, such as predicting $\sqrt{16}=4$) or *miss*, with the criterion.

**Done when** this prints PASS (it fails on a fresh clone):

```bash
test -s work/day0/math4/clusters.json && test -s work/day0/math4/iid_seed2.json && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/math4/log.md && grep -Eq '[0-9]\.[0-9]{2}' work/day0/math4/log.md && echo "math4 done-when: PASS"
```

Open questions: How should $\rho$ be estimated for a real benchmark ([Chapter 42](42_evaluation.md))? Do correlated samples in a batch undo variance-reducing baselines ([Chapter 43](43_rl_for_post_training.md))? How much does picking the best seed bias a reported score ([Chapter 47](47_how_research_works.md))?

**Submit for critique:** render the fixed [critique prompt](../code/research/critique_prompt.md) and paste it with the [research rubric](../code/research/rubric.md) attached. Then record what you accept, what you dispute with evidence, and the next experiment:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/math4/log.md ABSTRACT=work/day0/math4/abstract.md RESULTS=work/day0/math4/clusters.txt RAW=work/day0/math4/clusters.json > work/day0/math4/critique_prompt.txt
```

<a id="sources"></a>
## Sources and routes deeper

This chapter teaches the imported course in new words and adapts exercises with local provenance. The [course README](../prereq/README.md), [course map](../prereq/COURSE_MAP.md), [notation guide](../prereq/references/NOTATION.md) and [language guide](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md) support the reading conventions.

| Source | Items supported; where the source goes deeper |
| --- | --- |
| [051: probability spaces](../prereq/lessons/06_probability/051_sample_spaces_events_and_probability.md) | 1–2; countable models and impossibility of a uniform law on positive integers |
| [052: conditioning](../prereq/lessons/06_probability/052_conditional_probability_bayes_and_independence.md) | 3–5; conditional independence and selection-induced association |
| [053: random variables](../prereq/lessons/06_probability/053_random_variables_joint_and_marginal_laws.md) | 6, 8; CDF right continuity and countable regrouping |
| [054: expectation](../prereq/lessons/06_probability/054_expectation_and_conditional_expectation.md) | 9–10; integrability, undefined signed expectations and nested information partitions |
| [055: covariance](../prereq/lessons/06_probability/055_variance_covariance_and_correlation.md) | 11–13, 22; moment assumptions and covariance geometry |
| [056: discrete laws](../prereq/lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) | 2, 14–16; geometric, Poisson and hypergeometric laws |
| [057: continuous laws](../prereq/lessons/06_probability/057_continuous_laws_densities_and_transformations.md) | 7, 17–18; many-to-one transformations, mixtures and missing moments |
| [058: concentration](../prereq/lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) | 19–20, 34; Hoeffding bounds and a bounded strong law |
| [072: information](../prereq/lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md) | 23, 26–29; support boundaries, entropy concavity and unattained logit optima |
| [073: stable logits](../prereq/lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) | 27, 30; Hessian geometry, extreme floating-point inputs and strict convexity limits |
| [074: learning](../prereq/lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) | 34; finite-class uniform convergence and independent holdout guarantees |
| [Assessment 06](../prereq/assessments/06_probability_core.md) and [solutions](../prereq/assessments/06_probability_core_solutions.md) | Transfer problems, especially event normalization, moments and variance denominators |
| [Project 04](../prereq/projects/04_probability/README.md) | Exact rational finite-probability calculations and deliberate false-claim controls |

Lessons 075–079 belong to deeper linear algebra in this checkout, not information and learning. Their spectral iteration, Schur factorization and polynomial-root material belongs with Math Foundations 2; it is not presented as a probability prerequisite here. The general [exercise worksheet](../prereq/exercises/README.md) and [reference solutions](../prereq/solutions/foundations.py) support earlier arithmetic rather than this probability sequence.

The original-paper claims refer to [the local paper text](../paper/README.md), particularly §3.2.1 Eq. 1 and footnote 4, §3.4 and §5.4. Matrix operations, Jacobians and optimization mechanics used in Chapters 2, 8 and 15–18 are taught in Math Foundations 1–3; this part supplies their probability assumptions, moments, normalization, losses and sampling interpretation.

Next: [Chapter 2: Math from zero →](02_math_from_zero.md)
