# Neural Networks Foundations, Part 3: Generalization, phenomena, and generative models

> **Level:** 201 → 301. Assumes vectors, derivatives, expectation, conditional probability, neural-network training, and [Chapter 3 §§3.5–3.9](03_neural_networks_from_zero.md#35-the-output-logits--softmax--probabilities).
> **Goal:** Distinguish fitting from generalization; diagnose confidence and robustness; derive and train small generative models; defend each empirical claim with its actual experimental scope.
> **Code:** [`code/nn/nn3.py`](../code/nn/nn3.py), [`CPU tests`](../code/nn/test_nn_nn3.py), `run report` (local/historical artifact omitted). · notebook: [notebooks/nb00n_3_generalization_and_generative_models.ipynb](../notebooks/nb00n_3_generalization_and_generative_models.ipynb)
> **Tests:** `pytest code/nn -q` (CPU, anywhere). The GPU cases are opt-in: on the Spark run `NN3_GPU_TEST=1 flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python -m pytest code/nn -q` — see [`code/README.md`](../code/README.md) for the convention.
> **Time:** Several study sessions. Work the derivations and exercises before rerunning the bounded Spark labs. Each GPU command has an external timeout and a shared lock; the recorded accounting is in the report.

The first two foundations parts explain how to build networks. This part asks what those networks have learned and what kind of probability model they represent. Those questions are related. A classifier can memorize labels; a generator can memorize images. A low training objective does not settle either question.

This is a textbook with small empirical witnesses, not a catalogue of architectures. We do not repeat the chain rule from [Chapter 15 §15.10](15_backprop_by_hand.md#1510-gradient-checking-as-a-discipline), optimizer formulas from [Chapter 18 §18.3](18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c), or the autoregressive introduction from [Chapter 5 §5.4](05_sequences_before_transformers.md#54-generating-sequences-the-autoregressive-idea). We use them to ask new questions.

**Evidence convention.** **[run on the Spark]** means executed here on Linux `example-gpu-host`, aarch64, with the project venv. A **calculated fixture** uses stipulated small inputs: its arithmetic was executed, but it is not a training result. **[from docs]** identifies a paper claim. A plot of an illustrative formula is not a fitted scaling law. Training results below are finite experiments, with every attempt retained.

**Notation.** An example is $(x,y)$; $D$ is a dataset; $P$ is its proposed population law; $\theta$ denotes model parameters. $n$ counts examples, $B$ counts rows in a batch, and $d$ counts features. $\mathbb E$ averages under the distribution named in its subscript. $\|v\|_2^2=\sum_jv_j^2$; $\odot$ is coordinatewise multiplication. Logs are natural unless stated otherwise. In code, examples occupy rows. A scalar loss must specify whether it sums or averages across pixels, latent coordinates, tokens, and examples.

**Provenance and deeper prerequisites.** [Imported NN07](../prereq/research/neural_networks/07_minibatches_and_held_out_evaluation.md) supplies the train/validation/test custody and unequal-batch exercises adapted here. It goes deeper into exact resume state, delayed test access, and conditional concentration bounds. [Imported NN10](../prereq/research/neural_networks/10_regularization_dropout_and_stopping.md) supplies the distinction between penalties, updates, random forward functions, and stopping rules; it goes deeper into mask laws and checkpoint custody. Its own scope is mechanisms, not a new dropout training study. The [gradient audit](../prereq/research/neural_networks/GRADIENT_AUDIT_REPORT.md) and [array reverse-mode engine](../prereq/research/neural_networks/array_autodiff/README.md) explain independent derivative checks more fully than our focused tests. [Backpropagation](../prereq/documents/04_backpropagation/TUTORIAL.md), [initialization](../prereq/documents/05_initialization/TUTORIAL.md), and [historical perceptrons](../prereq/documents/06_perceptron/TUTORIAL.md) distinguish learned representations, initialized ensembles, and fixed feature banks. They are not interchangeable experiments. Math Foundations [part 2](00_math_foundations_2_linear_algebra.md), [part 3](00_math_foundations_3_calculus_optimization.md), and [part 4](00_math_foundations_4_probability_statistics_information.md) supply the deeper vector, derivative, and probability background; the notation above and imported prerequisite links make this chapter self-contained at its stated level.

## Contents

- [A. Learning beyond the observed sample](#chapter-a)
  - [1. Generalization and data roles](#generalization)
  - [2. Bias and variance](#bias-variance)
  - [3. Capacity: VC and Rademacher](#capacity)
  - [4. Double descent](#double-descent)
  - [5. Grokking](#grokking)
  - [6. Implicit regularization](#implicit)
  - [7. Scaling](#scaling)
- [B. What a successful classifier can still get wrong](#chapter-b)
  - [8. Calibration](#calibration)
  - [9. Shift and adversarial robustness](#robustness)
  - [10. Interpretability starter](#interpretability)
- [C. Learning distributions](#chapter-c)
  - [11. Generative taxonomy](#taxonomy)
  - [12. Autoencoders](#autoencoder)
  - [13. Variational autoencoders](#vae)
  - [14. Generative adversarial networks](#gan)
  - [15. Diffusion](#diffusion)
  - [16. Normalizing flows](#flows)
  - [17. Energy-based models](#energy)
  - [18. Evaluating generators](#evaluation)
  - [19. Language models in the taxonomy](#language)
- [Research practice and checkpoint](#research-practice)

<a id="chapter-a"></a>
## A. Learning beyond the observed sample

> **Mental model.** Training adjusts an instrument using observed examples. Generalization asks whether its readings remain useful on fresh examples from a specified population. Architecture, data, optimizer, and stopping policy jointly determine the instrument. A curve is evidence about that complete procedure, not a universal property of a model name.

### 🧠 Think: the question behind this chapter

[Power and colleagues](https://arxiv.org/abs/2201.02177) asked why networks on small algorithmic tasks can fit training examples long before they perform well on withheld examples. The familiar picture of early fitting followed by permanent overfitting is incomplete. Before reading §5, write a prediction: **Will modular-addition validation accuracy cross the declared threshold long after training reaches perfect accuracy, within our fixed budget?** Predict the direction of the effect of removing weight decay too. Prediction: ____ (write it in your log before continuing). Keep the prediction even if the first run fails. Extending a budget after seeing failure is an exploratory amendment, not a successful preregistered prediction.

<a id="generalization"></a>
### 1. Generalization: a population claim needs a population

**Definition.** For a predictor $f_\theta$ and loss $\ell$, population risk is $R_P(\theta)=\mathbb E_{(X,Y)\sim P}[\ell(f_\theta(X),Y)]$. Empirical risk on $D=\{(x_i,y_i)\}_{i=1}^n$ is $\widehat R_D(\theta)=n^{-1}\sum_i\ell(f_\theta(x_i),y_i)$. The generalization gap is $R_P(\theta)-\widehat R_D(\theta)$. Zero-one loss records a wrong label; cross-entropy additionally measures assigned probability. They are different risks.

**Why it exists / intuition.** A training loss averages cases the fitting procedure has already used. A test loss asks about cases held outside that procedure. Neither directly observes every future case. The figure contrasts a finite sample average with a known, deliberately constructed population average.

![Population and sample risks and unequal-batch arithmetic](figures/nn/nn3_generalization_fixture.png)

**Derivation.** For a predictor fixed independently of iid test observations, linearity gives $\mathbb E[\widehat R_{\rm test}]=R_P$. Independence from fitting matters: choosing the predictor to minimize those same observations changes the random variable. For zero-one loss, Hoeffding's inequality gives $\Pr(|\widehat R-R|\ge\epsilon)\le2e^{-2n\epsilon^2}$. Solving for a failure probability $\delta$ yields $\epsilon=\sqrt{\log(2/\delta)/(2n)}$. This theorem requires independent bounded observations; see imported NN07 §8 and its concentration prerequisite for the proof. It does not apply unchanged to unbounded cross-entropy or shifted data.

Training determines weights; validation chooses a procedure or checkpoint; test estimates the frozen choice. Preprocessing learned from data belongs to fitting too. A mean computed using test pixels leaks information even without test labels. Our MNIST split uses training-only rows, separate validation rows, and the official test split. Public benchmark reuse still limits claims of untouched scientific novelty.

**Worked example by hand.** A classifier fails only on the second of four possible cases. If population probabilities are $(.1,.2,.3,.4)$, risk is $.2$. If a sample contains each case once, empirical risk is $.25$. Neither calculation is wrong. For batches with sizes $(3,3,1)$ and means $(1,2,4)$, the dataset mean is $13/7$, not $7/3$. This last exercise is adapted from imported NN07 §3.

**In code.** Execute the item with `--item generalization`; the calculation is:

```python
import torch
errors = torch.tensor([0., 1., 0., 0.])  # (4,)
weights = torch.tensor([.1, .2, .3, .4])  # (4,)
empirical = errors.mean()  # scalar
population = weights @ errors  # scalar
print(float(empirical), float(population))
```

**Measured.** **[run on the Spark; calculated fixture]** `0.25 0.20000000298023224`. The float32 tail is numerical representation, not statistical uncertainty. The executed bound for $n=1000,\delta=.05$ has radius `0.04294694083467376`. Our classifier's measured train, validation, and test results appear in §8; they estimate different roles, even when their distributions are similar.

**Common mistakes.** Calling validation “unseen” after repeatedly using it to redesign the model; selecting the best test seed; averaging batch means without weighting the short batch; claiming a confidence interval repairs distribution shift.

**Where you will use this.** [Chapter 0 §0.6](00_foundations_ai_ml_deep_learning.md#06-generalization-knowing-versus-memorizing) introduces the distinction; [Chapter 42 §42.4](42_evaluation.md#424-contamination-and-goodharts-law) extends it to contamination. Nakkiran's [explainer](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) makes the complete procedure central.

**Exercises.**

1. ★ Which split may choose temperature in §8?
2. ★★ Prove the weighted-batch mean identity at fixed parameters.
3. ★★ Why may a training example and a test example have identical pixel values without necessarily being the same observation?
4. ★★★ Explain why a test interval for the selected model need not pay for every validation candidate, but selecting on test breaks that argument.

<details><summary>Full solutions</summary>

1. Validation may choose temperature. Test must score the already selected value. Changing temperature after seeing test ECE makes that ECE development evidence.
2. Let disjoint batches partition all rows. Then $\sum_j(|B_j|/n)(|B_j|^{-1}\sum_{i\in B_j}\ell_i)=n^{-1}\sum_i\ell_i$. All losses must use the same parameter vector; sequential training updates violate that premise.
3. Independent sampling with replacement can repeat a value. Copying one observed record into both splits creates dependence. IDs document custody but cannot prove the sampling process.
4. Condition on all training and validation information. That fixes one predictor independently of fresh test observations, so a one-predictor theorem applies. Selection using test outcomes makes the selected predictor depend on those observations; the conditioning argument no longer yields an independent test sample.

</details>

Risk notation tells us what we want. To explain why estimates differ across training sets, we must make the fitted predictor itself random.

<a id="bias-variance"></a>
### 2. Bias–variance: an identity with explicit randomness

**Definition.** At fixed input $x$, write a new response as $Y=f_*(x)+\varepsilon$, where $f_*(x)=\mathbb E[Y\mid X=x]$, $\mathbb E[\varepsilon\mid x]=0$, and $\mathbb E[\varepsilon^2\mid x]=\sigma^2(x)$. A learning procedure fitted on random dataset $D$ returns $\widehat f_D(x)$. Its bias is $\mathbb E_D[\widehat f_D(x)]-f_*(x)$; its variance is $\mathbb E_D[(\widehat f_D(x)-\mathbb E_D\widehat f_D(x))^2]$.

**Why it exists / intuition.** Imagine repeatedly collecting training data and rebuilding the model. Bias describes the average miss. Variance describes how much the fitted answer moves. Noise describes variation in a fresh target even if its conditional mean is known. These are not three separately visible columns in one ordinary training log.

![Exact bias, variance, and noise decomposition](figures/nn/nn3_bias_variance_fixture.png)

**Derivation.** Let $m=\mathbb E_D\widehat f_D(x)$ and assume the new target noise is independent of training given $x$. Expand

$$\widehat f_D-Y=(\widehat f_D-m)+(m-f_*)-\varepsilon.$$

Squaring produces three squares and three doubled cross terms. The centered fitted fluctuation has mean zero; noise has conditional mean zero; conditional independence kills their product expectation. Thus

$$\mathbb E_{D,Y\mid x}[(\widehat f_D(x)-Y)^2]
=\operatorname{Var}_D(\widehat f_D(x))+\operatorname{Bias}(x)^2+\sigma^2(x).$$

Averaging over $X$ gives the integrated decomposition. This is an algebraic identity, not a theorem that variance must rise monotonically with parameter count. It concerns squared loss, not directly classification accuracy. Random initialization can be included in the averaging law, but varying seeds on one dataset measures a different source of variability from resampling data.

**Worked example by hand.** Suppose two equally likely training outcomes predict $1$ and $3$ at an input with conditional mean $3$. Their average is $2$, so squared bias is $1$. Deviations from that average are $-1,+1$, giving variance $1$. Let fresh target noise be $-.5,+.5$ equally likely. Its variance is $.25$. The four equally weighted squared errors average to $2.25$.

**In code.** `--item bias_variance` checks these components; the independent test enumerates the joint law.

```python
import torch
pred = torch.tensor([1., 3.], dtype=torch.float64)  # (2,)
noise = torch.tensor([-.5, .5], dtype=torch.float64)  # (2,)
errors = pred[:, None] - (3 + noise[None, :])  # (2,2)
risk = errors.square().mean()  # scalar
print(float(risk))
```

**Measured.** **[run on the Spark; calculated fixture]** Total `2.25`, decomposed as bias squared `1.0`, variance `1.0`, noise variance `0.25`. The theorem is checked numerically on a finite law, not estimated from MNIST. The distinction matters: our width sweep changes a model family while holding the sampled dataset fixed.

**Common mistakes.** Equating bias with a network bias parameter; using sample variance with divisor $n-1$ inside an exact finite-law expectation; claiming the identity predicts a U-shaped curve; calling different optimizer seeds independent datasets.

**Where you will use this.** [Chapter 42 §42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) separates sampling uncertainty from exact arithmetic. [Double descent](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) warns against turning a familiar curve shape into a law.

**Exercises.**

1. ★ Why is bias squared rather than signed bias present in risk?
2. ★★ Reproduce every cross-term cancellation in the derivation.
3. ★★ If training and future target noise share a disturbance, which step can fail?
4. ★★★ Does averaging several fitted predictors always remove their variance?

<details><summary>Full solutions</summary>

1. Risk uses squared error; a consistently high and consistently low prediction with equal magnitude contribute equally. The signed bias remains useful diagnostically, but risk contains its square.
2. With $A=\widehat f_D-m$, $b=m-f_*$, and $e=\varepsilon$, the expansion is $A^2+b^2+e^2+2Ab-2Ae-2be$. Since $b$ is fixed, $\mathbb E[Ab]=b\mathbb E[A]=0$ and $\mathbb E[be]=b\mathbb E[e]=0$. Conditional independence and zero means give $\mathbb E[Ae]=0$.
3. The mixed term $\mathbb E[Ae]$ need not vanish. Its contribution is $-2\mathbb E[Ae]$. A shared disturbance changes the probability model, not merely the empirical estimate of one component.
4. No. For $K$ predictors the average variance is $K^{-2}\sum_{i,j}\operatorname{Cov}(f_i,f_j)$. Perfectly correlated fluctuations remain. Independent equal-variance fluctuations shrink by $1/K$; independence must be justified.

</details>

The identity describes a learning procedure across data draws. Capacity asks a different question: what functions are even available to that procedure?

<a id="capacity"></a>
### 3. Capacity: VC dimension and Rademacher complexity

**Definition.** A hypothesis class $\mathcal H$ is a collection of candidate functions. A binary class **shatters** a set of inputs if every possible assignment of binary labels to those inputs is realized by a member of the class. Its Vapnik–Chervonenkis, or **VC**, dimension is the largest size of a shattered set, or infinity. This is an existence property of a class, not a count of labels fitted by one trained model.

For real-valued functions and observed inputs $S=(x_1,\ldots,x_n)$, empirical **Rademacher complexity** is

$$\widehat{\mathfrak R}_S(\mathcal H)=\mathbb E_\sigma\left[\sup_{h\in\mathcal H}\frac1n\sum_i\sigma_i h(x_i)\right],$$

where independent signs $\sigma_i$ are equally likely to be $-1$ or $+1$. The supremum means best alignment within the whole class. Bounds need appropriate boundedness or loss assumptions; arbitrary unbounded functions can make this quantity infinite.

**Why it exists / intuition.** A class able to match arbitrary noise has many ways to explain a finite sample. Rademacher complexity measures how well it can follow random signs on the actual inputs. VC dimension instead asks about worst-case binary labelings. Neither directly specifies which function Adam will choose.

![Finite-class random-sign alignment](figures/nn/nn3_capacity_fixture.png)

**Derivation boundary.** We give intuition and an exact finite calculation, not the general uniform-convergence proof. **[from docs]** Bartlett and Mendelson develop complexity-based generalization bounds in [their primary paper](https://www.jmlr.org/papers/v3/bartlett02a.html). Those results connect class-wide random-sign fit to population-versus-sample deviations under assumptions. A parameter count alone is not such a bound.

**Worked example by hand.** On two inputs, let $\mathcal H$ contain only constant functions $h=+1$ and $h=-1$. For signs $++$ and $--$, the best normalized alignment is $1$. For $+-$ and $-+$, it is $0$. Averaging gives $.5$. If the class contains all four sign assignments, every sign vector is matched, so complexity is $1$. One-dimensional right-facing threshold classifiers can shatter one point but cannot label an ordered pair as positive then negative, so their VC dimension is one.

**In code.** `--item capacity` enumerates the finite law.

```python
import torch
signs = torch.tensor([[-1.,-1.], [-1.,1.], [1.,-1.], [1.,1.]])  # (4,2)
best_constant = signs.sum(1).abs() / 2  # (4,)
best_unrestricted = signs.square().mean(1)  # (4,)
print(float(best_constant.mean()))
print(float(best_unrestricted.mean()))
```

**Measured.** **[run on the Spark; calculated fixture]** `0.5` and `1.0`. This is exact enumeration, without a neural-network training claim. Our double-descent lab changes readout feature dimension, which is a concrete capacity intervention. Its observations do not estimate the full neural class's VC dimension.

**Common mistakes.** Confusing “there exists a shattered set” with “every set is shattered”; assuming zero training error means low population risk; presenting a loose worst-case upper bound as a useful numerical prediction; treating a fixed random-feature bank as learned hidden representations.

**Where you will use this.** The fixed-representation distinction is developed in [the perceptron prerequisite §7](../prereq/documents/06_perceptron/TUTORIAL.md#7-prove-what-the-structured-representation-already-does). [Chapter 49 §49.3](49_reproducing_papers.md#493-scope-the-claim-before-buying-compute) teaches how to scope a claim before running it.

**Exercises.**

1. ★ Why does fitting one random labeling not establish shattering?
2. ★★ Verify the threshold counterexample with two ordered points.
3. ★★ Explain why the unrestricted class in the fixture achieves alignment one for every sign vector.
4. ★★★ Give two reasons a complexity bound may be uninformative for a large neural network.

<details><summary>Full solutions</summary>

1. Shattering quantifies over every labeling of the same inputs. One successful fit witnesses one member of the class, not all required label patterns.
2. If $x_1<x_2$ and $h_a(x)=1\{x\ge a\}$, labeling $x_1$ positive requires $a\le x_1$. Then $x_2$ must also be positive. The positive-negative assignment is impossible.
3. Select $h(x_i)=\sigma_i$. Each product is $\sigma_i^2=1$, so their mean is one. With outputs restricted to signs, no term can exceed one, establishing optimality.
4. The bound can exceed the trivial loss range because worst-case capacity is large. It can also ignore data geometry or the optimizer's restricted reachable functions. Neither defect disproves the theorem; it limits its explanatory resolution for that experiment.

</details>

Capacity alone does not tell us whether widening will help. We now measure an example where the answer changes near interpolation.

<a id="double-descent"></a>
### 4. Double descent: fit can become fragile near interpolation

**Definition.** **Interpolation** means matching all specified training targets, to a declared numerical tolerance. **Double descent** describes a risk curve that falls, rises near an interpolation threshold, then falls again as effective capacity increases. Classification interpolation and squared-target interpolation need not begin at the same width.

**Why it exists / intuition.** Near the point where a model can just fit noisy constraints, the fit may require large coefficients along weakly constrained directions. Extra dimensions can provide less extreme ways to satisfy those constraints. This is a mechanism in linear and random-feature models; it is not a guarantee for every deep network.

![Measured error versus MLP hidden width](figures/nn/nn3_double_descent.png)

**Derivation.** Our MLP is $f(x)=\operatorname{ReLU}(xW+b)A$. We freeze randomly sampled $W,b$ and fit readout $A$ by least squares to one-hot targets. If the training feature matrix is $H=U\Sigma V^\top$, its minimum-norm solution is $A=V\Sigma^+U^\top Y$. Each nonzero singular value $s_j$ contributes division by $s_j$. Small singular values can amplify label components; the resulting function may behave badly away from observed inputs. The numerical solver truncates values below its stated tolerance. This is training a nonlinear MLP's readout, not training its feature map with backpropagation.

**Worked example by hand.** Let $H=\operatorname{diag}(1,.01)$ and target $y=(1,.1)$. Exact fitting requires $a=(1,10)$: a small target component along the weak direction creates a large coefficient. Norm is $\sqrt{101}$. A zero training residual says nothing about how that coefficient behaves on other inputs.

**In code.** `--item double_descent` executes the small solve. `--lab double_descent --device cuda` runs the full width sweep, including a CPU SVD readout solve.

```python
import torch
H = torch.diag(torch.tensor([1., .01], dtype=torch.float64))  # (2,2)
y = torch.tensor([1., .1], dtype=torch.float64)  # (2,)
a = torch.linalg.solve(H, y)  # (2,)
print(a.tolist())
print(float(a.norm()), float((H @ a - y).norm()))
```

**Measured.** **[run on the Spark; calculated fixture]** `[1.0, 10.0]`, norm `10.04987562112089`, residual `0.0`. The MNIST lab uses a fixed subset with guaranteed changed labels, nested random feature banks, and all declared seeds. The figure shows seed means and standard deviations, not confidence intervals over new datasets.

**[run on the Spark]** Fixed training size 256; 52 labels flipped; 2,000 official test images. Three feature seeds, with the same noisy labels.

| Width | Train error | Train MSE | Test error (mean ± seed SD, divisor 3) |
|---:|---:|---:|---:|
| 8 | 0.6901 | 0.0832 | 0.7350 ± 0.0199 |
| 16 | 0.5625 | 0.0761 | 0.6400 ± 0.0309 |
| 32 | 0.3919 | 0.0642 | 0.5460 ± 0.0033 |
| 64 | 0.1992 | 0.0492 | 0.4717 ± 0.0169 |
| 128 | 0.0378 | 0.0289 | 0.5182 ± 0.0137 |
| 192 | 0.0065 | 0.0138 | 0.6333 ± 0.0160 |
| 240 | 0.0000 | 0.00338 | 0.7602 ± 0.0080 |
| 256 | 0.0000 | 0.000233 | 0.8770 ± 0.0189 |
| 272 | 0.0000 | 3.53e-29 | 0.7987 ± 0.0162 |
| 320 | 0.0000 | 7.45e-30 | 0.7012 ± 0.0243 |
| 512 | 0.0000 | 3.37e-30 | 0.5458 ± 0.0319 |
| 1024 | 0.0000 | 4.18e-30 | 0.4457 ± 0.0082 |
| 2048 | 0.0000 | 3.13e-30 | 0.4327 ± 0.0006 |

Classification error reaches zero before squared-target interpolation. At width 256 the design is not fully interpolating under the solver tolerance; width 272 has near-zero squared residual. The peak is near this transition, not an asserted exact equality of width and rank.

The research question here was whether held-out error rises near interpolation by more than seed variation. The answer is in the error-bar column: width 256's test error, $0.8770\pm0.0189$, sits far above width 64's $0.4717\pm0.0169$, and the two seed ranges do not overlap. That rules out monotone improvement with width for this frozen-feature protocol. It does not rule out monotone improvement for end-to-end training, which was not run. The peak is measured rather than drawn schematically. All widths are reported. We did not choose a deployment model by its test score. This controlled experiment illustrates a related interpolation mechanism; it is **not a reproduction of Nakkiran's end-to-end ResNet or Transformer experiments**. [The local explainer](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md) and [primary paper](https://arxiv.org/abs/1912.02292) distinguish model-wise, epoch-wise, and sample-wise effects **[from docs]**.

**Common mistakes.** Plotting width without checking train residuals; smoothing a curve until it has the desired shape; hiding failed seeds; equating readout feature count with the entire network's trainable parameter count; expecting early-stopped, regularized models to preserve an interpolation spike.

**Where you will use this.** [Chapter 18 §18.10](18_optimization_deep_dive.md#1810-reading-loss-curves-and-what-to-do-when-training-diverges) teaches curve reading. [Chapter 49 §49.5](49_reproducing_papers.md#495-when-the-numbers-disagree) asks what a mismatch means before changing the experiment.

**Exercises.**

1. ★ What did this experiment train, and what did it freeze?
2. ★★ Derive the pseudoinverse readout from the SVD.
3. ★★ Why can zero classification error precede near-zero squared loss?
4. ★★★ Design a test of whether the observed peak depends on label noise, without selecting a noise rate by test performance.

<details><summary>Full solutions</summary>

1. It fitted the final linear map. The input-to-hidden matrix and hidden biases were sampled and frozen. The output function is nonlinear in pixels, but its optimization problem is linear least squares in the readout.
2. Rotate the residual into the orthogonal coordinates of $U$ and write $B=V^\top A$. Each constrained coordinate minimizes $(s_jB_j-(U^\top Y)_j)^2$, giving division by nonzero $s_j$. Set unconstrained coordinates to zero to minimize norm. Transform back with $V$.
3. Argmax classification needs the correct score only to exceed the other scores. Squared one-hot fitting requires all scores to reach their specified target values. These impose different constraints.
4. Declare several noise rates, shared data identities, feature seeds, widths, solver tolerances, and reporting rules before running. Plot all curves and interpolation residuals. Treat the existing test results as exploratory context; reserve fresh evaluation for a new selection claim. Do not publish only the rate with the prettiest spike.

</details>

Width is one axis. Training time can reveal another mismatch between fitting and learning a rule.

<a id="grokking"></a>
### 5. Grokking: memorization can precede generalization

**Definition.** In this chapter, grokking means a substantial delay between perfect observed training classification and high accuracy on withheld examples from a small algorithmic domain. We record the first measured perfect-training checkpoint and the first measured validation checkpoint exceeding the declared threshold. These are observation-grid times, not exact crossing times.

**Why it exists / intuition.** Memorizing a table and representing an algebraic rule can both fit the observed pairs. Their behavior on missing pairs differs. Training may spend a long period improving confidence on memorized answers before a more transferable solution dominates. Weight decay is a controlled influence on that process, not a proven explanation of every grokking trajectory.

![Modular-addition training and validation accuracy](figures/nn/nn3_grokking_wd1.png)

**Derivation boundary.** The target is $y=(a+b)\bmod p$, with input symbols represented by learned embeddings. Our fully trained MLP concatenates embeddings, applies a hidden linear map, squares its coordinates, and predicts residue logits. Squaring supplies multiplicative interactions. It is not explicitly given the addition algorithm. There is no theorem here guaranteeing delayed generalization. **[from docs]** [Power et al.](https://arxiv.org/abs/2201.02177) provide the phenomenon and experimental motivation; our MLP and budget are local choices.

Decoupled weight decay alone multiplies a parameter by $(1-\eta\lambda)$ per update. If its data-gradient update were zero throughout, after $t$ steps it would be $(1-\eta\lambda)^t\theta_0$. Real training also applies adaptive gradients, so this expression is an isolated mechanism, not the model's measured parameter trajectory.

**Worked example by hand.** With modulus $7$, $4+5$ has remainder $2$. A uniform residue guess for modulus $31$ succeeds with probability $1/31$. With $\eta=.001,\lambda=1$, the isolated shrink factor after $1000$ steps is $(.999)^{1000}$.

**In code.** `--item grokking` computes the fixture; the separate training lab records every evaluation checkpoint.

```python
import torch
pair = torch.tensor([4, 5])  # (2,)
answer = pair.sum() % 7  # scalar
chance = 1 / 31
shrink = (1 - .001) ** 1000
print(int(answer), chance, shrink)
```

**Measured.** **[run on the Spark; calculated fixture]** `2 0.03225806451612903 0.36769542477096373`. The initial short run did not reproduce high held-out accuracy. It remains in the record; extending training after seeing it is explicitly exploratory.

**[run on the Spark]** Modulus 31; 384 training and 577 validation pairs; seed zero; evaluations every 100 updates after the first update.

| Attempt | Updates | First train = 1 | First validation ≥ .95 | Final validation | Seconds |
|---|---:|---:|---:|---:|---:|
| decay 1 | 20000 | 100 | not reached | 0.311958 | 25.315 |
| decay 1 | 100000 | 100 | 34000 | 0.965338 | 122.086 |
| decay 0 | 100000 | 100 | not reached | 0.001733 | 163.858 |

The long decay run is a restart from the same seed with an amended budget, not continuation from an optimizer checkpoint. The threshold-crossing result is grid-dependent; final validation is below perfection.

As evidence, this table answers one question for one seed: under this recipe, can withheld-pair accuracy cross the threshold long after training accuracy is perfect, and does removing weight decay prevent it? The decay row at 100,000 updates and the no-decay row answer yes and yes for seed zero. They rule out "training accuracy and validation accuracy rise together" for this run. They do not show that the delay is typical across seeds, or that a first crossing is a lasting one. The [🔬 Do block](#research-practice) measures both on CPU.

![Matched no-decay control](figures/nn/nn3_grokking_wd0.png)

The train/validation split enumerates distinct ordered pairs; it does not claim iid natural-language examples. Even perfect performance on every remaining pair establishes this finite modulus, not arithmetic at larger moduli. The no-decay comparison holds the data and initialization seed fixed. It tests a local intervention; one seed cannot establish a universal causal theory of grokking.

**Common mistakes.** Reporting training accuracy as evidence of the arithmetic rule; suppressing the first failed budget; changing splits until a delayed transition appears; calling a late noisy fluctuation a sustained phase transition; explaining an accuracy jump solely from a weight-norm plot.

**Where you will use this.** The full replication block below connects to [Chapter 49 §49.3](49_reproducing_papers.md#493-scope-the-claim-before-buying-compute). Representation analysis in [Chapter 20](20_inside_a_trained_transformer.md) provides hypotheses to investigate after the behavioral curve exists.

**Exercises.**

1. ★ Why does a known deterministic label rule still permit poor held-out accuracy?
2. ★★ Derive the isolated decay factor by induction.
3. ★★ Why is the first observed threshold-crossing step an upper bound on the first crossing between checkpoints?
4. ★★★ Propose a stronger test of a learned modular rule than the same-modulus validation set.

<details><summary>Full solutions</summary>

1. The training algorithm sees examples, not the symbolic program defining their labels. A flexible model can fit seen pairs using a function that disagrees elsewhere.
2. If $\theta_{t+1}=c\theta_t$, the base case is $\theta_0=c^0\theta_0$. Substituting the inductive assumption gives $\theta_{t+1}=c^{t+1}\theta_0$. Here $c=1-\eta\lambda$. Nonzero adaptive updates invalidate that isolated recurrence.
3. The metric could first cross immediately after the previous measurement and remain above until the recorded one. It might also cross and recede between measurements. The recorded event is therefore a grid-dependent statistic, not continuous monitoring.
4. Test systematic withheld structures, such as selected residue rows or compositional identities, using a prespecified split. A new modulus also requires a representation that can express its symbols; simply changing labels under the old embedding vocabulary is not a fair transfer test. State the representation and generalization target before making the claim.

</details>

Grokking suggests that the training path matters even after classification interpolation. We next prove one narrow instance of that broader idea.

<a id="implicit"></a>
### 6. Implicit regularization: the optimizer selects among fits

**Definition.** Explicit regularization changes an objective or update through a named penalty, decay, constraint, or stopping rule. **Implicit regularization** is a preference induced by a training procedure even without such an explicit penalty. Initialization, parameterization, learning rate, minibatch noise, and optimization time can affect which interpolating solution is reached.

**Why it exists / intuition.** An underdetermined problem has multiple perfect fits. The data cannot distinguish them on observed rows. The optimizer still follows a particular path and arrives at one. That selection can matter on new inputs. “SGD generalizes” is not an explanation until the relevant problem and selection mechanism are identified.

![Minimum-norm and nullspace-preserving solutions](figures/nn/nn3_implicit_fixture.png)

**Derivation.** For linear least squares $L(w)=\frac12\|Xw-y\|_2^2$, gradient descent gives $w_{t+1}=w_t-\eta X^\top(Xw_t-y)$. Every update belongs to the row space of $X$. Starting at zero therefore leaves $w_t$ in that space. When the step size satisfies the usual stability condition $0<\eta<2/\|X\|_2^2$, the SVD coordinates converge to the pseudoinverse solution on nonzero singular directions. Nullspace coordinates remain zero. Thus the limit is the minimum-Euclidean-norm least-squares solution.

An arbitrary initialization retains its component in $\ker X$, because $X$ cannot see it and $X^\top$ updates cannot remove it. Minibatch gradients also lie in the full row space, but convergence needs additional conditions. The proof does not establish minimum norm for arbitrary deep-network SGD. **[from docs]** [Soudry et al.](https://arxiv.org/abs/1710.10345) analyze another special case: directional max-margin behavior for separable linear classification with exponentially tailed losses such as the logistic loss. Its assumptions matter.

**Worked example by hand.** With $X=(1,1)$ and $y=2$, every vector satisfying $w_1+w_2=2$ fits. Zero initialization preserves equality of coordinates and approaches $(1,1)$. Starting at $(2,0)$ already fits and stays there. The difference $(1,-1)$ is invisible to $X$.

**In code.** `--item implicit` executes both starts.

```python
import torch
X = torch.tensor([[1., 1.]], dtype=torch.float64)  # (1,2)
y = torch.tensor([2.], dtype=torch.float64)  # (1,)
w = torch.zeros(2, dtype=torch.float64)  # (2,)
for _ in range(100):
    w -= .1 * X.T @ (X @ w - y)  # (2,)
print(w.tolist())
```

**Measured.** **[run on the Spark; calculated optimization]** Zero start gives `[0.9999999997962964, 0.9999999997962964]`; the other gives `[2.0, 0.0]`. This is a real optimization trajectory on a fixed toy objective. It measures solution selection, not population accuracy or a deep SGD theorem.

**Common mistakes.** Calling any low-norm solution good; conflating norm in parameter space with norm of the represented function; attributing differences to minibatch noise without matching update budgets; importing a linear theorem into a nonlinear network without checking its assumptions.

**Where you will use this.** [Chapter 18 §18.1](18_optimization_deep_dive.md#181-the-loss-landscape-and-the-noisy-gradient-block-b) measures gradient noise. [AdamW](../paper/explainers/loshchilov_hutter_adamw_1711.05101.md) distinguishes explicit decay from coupled penalties; imported NN10 §§1–3 derives the state differences.

**Exercises.**

1. ★ Identify the nullspace direction in the worked example.
2. ★★ Prove that the nullspace component is invariant under a gradient update.
3. ★★ Why does changing feature units alter the meaning of minimum parameter norm?
4. ★★★ Design an SGD-versus-full-batch experiment that distinguishes update count from data exposure.

<details><summary>Full solutions</summary>

1. Any multiple of $(1,-1)$ has zero dot product with $(1,1)$ and hence cannot change the observed prediction.
2. For $v\in\ker X$, $v^\top(w_{t+1}-w_t)=-\eta(Xv)^\top(Xw_t-y)=0$. Every projection onto the nullspace is unchanged. Zero start has zero such projection.
3. Scaling a feature by $c$ permits the same function with its corresponding weight divided by $c$. Euclidean weight norm changes although predictions need not. Implicit preferences depend on representation.
4. Report both optimizer updates and examples processed. Prespecify comparisons at matched updates and at matched example counts, with learning-rate conventions and data order recorded. Neither match alone equalizes all compute or optimization properties; measuring both exposes the confound instead of pretending it disappears.

</details>

Local optimizer preferences coexist with broader trends across model and dataset sizes. Those trends are empirical models of risk, with their own uncertainty.

<a id="scaling"></a>
### 7. Scaling as a generalization phenomenon

**Definition.** A scaling law is an empirically fitted relationship between a performance measure and resources such as parameter count $N$, training data $D$, or compute $C$. A commonly used form is $L(N,D)=E+A N^{-\alpha}+B D^{-\beta}$, with fitted positive coefficients and exponents. $E$ is a fitted floor; it is not automatically a known irreducible entropy.

**Why it exists / intuition.** Larger datasets constrain more of the input distribution, while larger models can represent more structure. Under a fixed compute budget, spending on one resource leaves less for another. A smooth fit can summarize a regime without describing every local interpolation peak.

![Calculated scaling fixture, not a fitted training study](figures/nn/nn3_scaling_fixture.png)

**Derivation.** Suppose the compute approximation is $C=kND$ for fixed $k$. Substituting $D=C/(kN)$ gives excess loss $A N^{-\alpha}+B(kN/C)^\beta$. Differentiating with respect to $N$ and setting to zero gives

$$\alpha A N^{-\alpha-1}=\beta B(k/C)^\beta N^{\beta-1},$$

so

$$N_*^{\alpha+\beta}=\frac{\alpha A}{\beta B}(C/k)^\beta,
\quad N_*\propto C^{\beta/(\alpha+\beta)},
\quad D_*\propto C^{\alpha/(\alpha+\beta)}.$$

This derives the optimum **conditional on the assumed fitted function**, not the function itself. It ignores deployment cost, data repetition effects, hardware changes, and optimization mismatches unless modeled separately. **[from docs]** The [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) explains the original study and its fit; [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md) gives another regime.

**Worked example by hand.** For the stipulated one-axis law $L(N)=1+2N^{-1/2}$, sizes $1,4,16$ give losses $3,2,1.5$. Each quadrupling halves excess loss above the floor, not total loss. A log-log plot of total loss would curve toward the floor.

**In code.** `--item scaling` checks the arithmetic; it does not train language models.

```python
import torch
N = torch.tensor([1., 4., 16.], dtype=torch.float64)  # (3,)
loss = 1 + 2 * N.pow(-.5)  # (3,)
excess = loss - 1  # (3,)
print(loss.tolist())
print(float(excess[1] / excess[0]))
```

**Measured.** **[run on the Spark; calculated fixture]** `[3.0, 2.0, 1.5]` and `0.5`. No new exponent is fitted here. [Chapter 49 §49.4](49_reproducing_papers.md#494-a-real-end-to-end-scaling-study) contains the course's actual small scaling study; consult its workload and evidence rather than relabeling these constructed points as observations.

**Common mistakes.** Extrapolating many orders of magnitude from a few small runs; fitting a floor and exponent with too little information; comparing different tokenizers' raw loss; assuming compute-optimal training is deployment-optimal; hiding failed runs as “off the scaling curve.”

**Where you will use this.** [Chapter 22 §22.5](22_scaling_and_systems.md#225-compute-flops-per-token-mfu-and-how-long-will-this-take) supplies compute accounting. [Chapter 49](49_reproducing_papers.md) connects resource allocation to reproducible model selection.

**Exercises.**

1. ★ Does quadrupling size halve total loss in the fixture?
2. ★★ Derive the compute exponent for $D_*$ from $C=kN_*D_*$.
3. ★★ Why is the fitted floor confounded with the exponent on a narrow size range?
4. ★★★ Design a scaling study that could reveal an interpolation peak instead of fitting it away.

<details><summary>Full solutions</summary>

1. No. It halves $L-E$; the additive floor remains. The computed total sequence explicitly shows that distinction.
2. If $N_*\propto C^{\beta/(\alpha+\beta)}$, then $D_*=C/(kN_*)\propto C^{1-\beta/(\alpha+\beta)}=C^{\alpha/(\alpha+\beta)}$.
3. Raising the assumed floor changes every excess-loss value and therefore their log slopes. Several floor/exponent pairs can approximate the same short interval. More range and held-out predictions help test the fit.
4. Declare densely spaced capacities near expected interpolation, record training residuals and complete held-out curves, and use several seeds. Compare a smooth scaling fit with the raw points and residuals. A visibly structured residual is evidence against that fit's adequacy in the region, not permission to omit the points.

</details>

<a id="chapter-b"></a>
## B. What a successful classifier can still get wrong

> **Mental model.** Accuracy asks which label won. Calibration asks whether confidence matches observed success. Robustness asks whether success survives a specified change. Interpretability asks what computations or sensitivities support the output. None of these measurements automatically answers the others.

The next three items share one MNIST MLP. Its architecture and training duration were fixed before its final test evaluation. Keeping a common model makes the measurements comparable. It also prevents us from accidentally explaining one model's behavior with another model's gradient map.

<a id="calibration"></a>
### 8. Calibration and overconfidence

**Definition.** Let confidence $C=\max_kp_\theta(k\mid X)$ and correctness $A=1\{\arg\max_kp_\theta(k\mid X)=Y\}$. Top-label calibration means $\mathbb E[A\mid C=c]=c$ for relevant confidence values. For finite data, partition confidence into bins $B_m$ and compute **expected calibration error**, or ECE,

$$\operatorname{ECE}=\sum_m\frac{|B_m|}{n}\left|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)\right|.$$

Despite its name, the usual reported ECE is a finite-bin sample statistic, not the exact population calibration error. The bin definition belongs in the protocol.

**Why it exists / intuition.** A model assigning high probability to incorrect answers can be dangerous even when its top-label accuracy is useful. Calibration checks whether confidence is a meaningful guide on the measured population. A reliability diagram plots bin confidence against bin accuracy; perfect top-label calibration lies on the diagonal.

![MNIST reliability diagram with bin-size markers](figures/nn/nn3_calibration.png)

**Derivation.** Bin accuracy is the average of correctness indicators; bin confidence is the average predicted maximum probability. ECE weights their absolute difference by the fraction of observations in the bin. Empty bins contribute zero. **Temperature scaling** replaces logits $z$ by $z/T$ for $T>0$. Positive division preserves their order, hence preserves argmax accuracy, while changing softmax concentration. Fit $T$ by validation negative log likelihood, then freeze it before test. **[from docs]** [Guo et al.](https://arxiv.org/abs/1706.04599) study calibration and temperature scaling; the [Chapter 16 §16.10](16_probability_and_information_theory.md#1610-calibration-does-70-mean-70) example uses language probabilities.

**Worked example by hand.** Four confidences are $.9,.9,.6,.6$, with correctness $1,0,1,1$. If all lie in one broad bin, both mean confidence and accuracy are $.75$, so ECE is zero. Separating the $.9$ and $.6$ groups reveals an overconfident group and an underconfident group. Their signed errors cancel only in the broad aggregation. Zero binned ECE does not prove conditional calibration.

**In code.** `--item calibration` records this binning trap.

```python
import torch
from nn3 import ece
p = torch.tensor([[.9,.1],[.9,.1],[.6,.4],[.6,.4]], dtype=torch.float64)  # (4,2)
y = torch.tensor([0,1,0,0])  # (4,)
value, bins = ece(p, y, bins=2)
print(value, bins)
```

**Measured.** **[run on the Spark; calculated fixture]** ECE `0.0`; the populated bin contains `4` cases with confidence and accuracy both `0.75`. The Brier score, mean squared distance from the one-hot label, is `0.5700000000000001`. It captures probability error that broad-bin ECE hides.

**[run on the Spark]** MLP 784→128→10; 20 fixed epochs; 10,000 training, 2,000 validation, and the first 2,000 official test images. The last set is a convenience benchmark subset, not a fresh iid population sample.

| Split / transform | Accuracy | Mean NLL | ECE |
|---|---:|---:|---:|
| Training | 0.996300 | 0.030437 | 0.020358 |
| Validation | 0.946500 | 0.186466 | 0.014011 |
| Clean test | 0.938500 | 0.204944 | 0.012940 |

Validation selected temperature `1.25`. Test ECE after scaling: `0.012103`. Argmax predictions are unchanged.

The test ECE improvement from validation-chosen temperature is small. We report it descriptively, without claiming statistical significance. The validation criterion was likelihood, so an improvement in test ECE was neither directly optimized nor guaranteed. This short classifier is not offered as a universal example of severe clean-data overconfidence; its confidence failure is much larger under shift and attack.

**Common mistakes.** Fitting temperature on test labels; interpreting ECE as accuracy; failing to include confidence exactly one in any bin; comparing ECE values with different bins; assuming calibration on clean digits persists on shifted digits.

**Where you will use this.** [Chapter 42 §42.7](42_evaluation.md#427-calibration-refusal-and-safety-checks) extends calibration to selective answering. Guo's paper provides the primary experimental context.

**Exercises.**

1. ★ Why does positive temperature leave predicted classes unchanged?
2. ★★ Derive the ECE for the fixture when the two confidence groups are separated.
3. ★★ Explain why a constant class-frequency predictor can be calibrated and uninformative about individual inputs.
4. ★★★ Design a calibration comparison with uncertainty and fixed bins.

<details><summary>Full solutions</summary>

1. Dividing every logit by the same positive scalar preserves every pairwise ordering. Softmax also preserves order. Ties require a fixed tie-breaking rule but are not broken by positive scaling.
2. Each group has half the mass. The high-confidence group has accuracy $.5$ and confidence $.9$; the low group has accuracy $1$ and confidence $.6$. ECE is $.5|.5-.9|+.5|1-.6|=.4$. This is also checked by the CPU test.
3. Calibration groups predictions by reported probability, not by every possible input property. A constant report equal to population frequency can be correct on average while missing input-dependent variation. Discrimination and calibration are distinct properties.
4. Choose bins, evaluation examples, and temperature-fitting data before evaluation. Compare the models on the same held-out examples, then use paired resampling at the appropriate independence unit. Report bin counts and reliability diagrams; do not treat an ECE reduction alone as a guarantee of useful uncertainty.

</details>

A reliability diagram depends on the evaluation population. Changing that population is the next experiment.

<a id="robustness"></a>
### 9. Distribution shift and adversarial examples

**Definition.** Distribution shift means evaluation follows a law $Q$ different from the training-associated law $P$. **Covariate shift** specifically assumes changed input marginal but unchanged conditional label law. Not every image transformation satisfies that assumption. **Adversarial robustness** asks about loss under a defined threat set, such as all perturbations $\delta$ satisfying $\|\delta\|_\infty\le\epsilon$ and valid pixel bounds.

**Why it exists / intuition.** A clean test set measures ordinary examples under its protocol. Translating digits or perturbing pixels along a loss-increasing direction asks different questions. Three shifted pixels can matter to a flattened MLP because its weights attach to fixed positions. A small maximum per-pixel change can accumulate over many pixels.

![Clean, translated, and adversarial MNIST examples](figures/nn/nn3_robustness.png)

**Derivation: FGSM.** Linearize the loss at input $x$:

$$\ell(x+\delta,y)\approx\ell(x,y)+g^\top\delta,
\qquad g=\nabla_x\ell(x,y).$$

Under independent coordinate bounds $|\delta_j|\le\epsilon$, each term $g_j\delta_j$ is maximized by $\delta_j=\epsilon\operatorname{sign}(g_j)$. Their sum reaches $\epsilon\|g\|_1$. The **fast gradient sign method**, FGSM, therefore computes

$$x_{\rm adv}=\operatorname{clip}_{[0,1]}(x+\epsilon\operatorname{sign}\nabla_x\ell).$$

Clipping enforces pixel bounds and may reduce the attainable linear increase. The nonlinear loss can deviate from its Taylor approximation. This is a one-step attack, not a proof that no stronger adversary exists. **[from docs]** [Goodfellow et al.](https://arxiv.org/abs/1412.6572) provide the linear explanation and method.

**Worked example by hand.** For $g=(2,-3)$ and $\epsilon=.1$, choose $\delta=(.1,-.1)$. The linear increase is $.2+.3=.5$, matching $.1(2+3)$. Choosing a normalized Euclidean gradient would solve a different norm-constrained problem.

**In code.** `--item robustness` checks the linear witness; the classifier lab differentiates its actual loss with respect to pixels.

```python
import torch
g = torch.tensor([2., -3.], dtype=torch.float64)  # (2,)
delta = .1 * g.sign()  # (2,)
linear_increase = g @ delta  # scalar
print(delta.tolist())
print(float(linear_increase), float(delta.abs().max()))
```

**Measured.** **[run on the Spark; calculated fixture]** `[0.1, -0.1]`, increase `0.5`, maximum coordinate change `0.1`.

**[run on the Spark]** Same fixed test rows and model; no retraining.

| Input | Accuracy | Mean NLL | ECE |
|---|---:|---:|---:|
| Clean | 0.938500 | 0.204944 | 0.012940 |
| Right shift, 3 pixels | 0.396000 | 3.672981 | 0.405006 |
| FGSM, epsilon .2 | 0.000000 | 20.347494 | 0.921682 |


Our shift is a right translation with zero fill, never wraparound. This extends [Chapter 0 §0.7](00_foundations_ai_ml_deep_learning.md#07-data-the-quiet-half)'s distribution mismatch discussion with a controlled pixel operation. The attack uses true labels, full model gradients, evaluation mode, and pixels scaled to $[0,1]$. The declared $\epsilon$ is not claimed imperceptible. Adversarial test examples are intentionally label-informed diagnostic inputs; their score is not an iid clean-risk estimate.

**Common mistakes.** Applying epsilon in normalized coordinates without converting units; using `no_grad()` around attack construction; measuring only attack examples that already failed cleanly; confusing a failed weak attack with robustness; using circular translation unintentionally.

**Where you will use this.** [Chapter 42](42_evaluation.md) develops evaluation protocols. [Chapter 26](26_beyond_text.md) provides the bridge to image architectures whose invariances differ from a dense MLP.

**Exercises.**

1. ★ What does $\ell_\infty$ bound in this attack?
2. ★★ Prove the coordinatewise maximization used by FGSM.
3. ★★ Why is the same epsilon not comparable across different preprocessing scales?
4. ★★★ What extra evidence is needed before claiming robustness against the whole threat set?

<details><summary>Full solutions</summary>

1. It bounds the maximum absolute change to any one input coordinate. It does not bound the sum of all changes by epsilon or assert perceptual similarity.
2. If $g_j>0$, the linear term increases with $\delta_j$, so choose its upper bound. If $g_j<0$, choose its lower bound. If $g_j=0$, every permitted coordinate is equally good. The independent coordinate choices maximize the sum.
3. If preprocessing maps $u=(x-\mu)/s$, a perturbation of size epsilon in $u$ corresponds to size $s\epsilon$ in pixels. Different $s$ defines a different physical threat. Per-channel scales require coordinatewise conversion.
4. Stronger multi-step and restarted attacks, checks against gradient masking, clearly bounded preprocessing, and suitable baselines are needed for empirical robustness. A certified guarantee requires an actual certificate with stated assumptions. One failed FGSM run supplies neither.

</details>

An attack uses gradients to change a decision. Interpretation uses related tools to understand sensitivity, but the interpretation requires additional care.

<a id="interpretability"></a>
### 10. Saliency and feature visualization: questions, not explanations by default

**Definition.** **Saliency** here means an input derivative of a selected scalar score, such as $\nabla_x z_c(x)$ for class logit $z_c$. It describes local sensitivity. **Feature visualization** optimizes an input to increase a selected activation or score, often with constraints or regularization. A **causal intervention** changes a component and measures an outcome; a colorful gradient map alone is not such a mechanism test.

**Why it exists / intuition.** The derivative asks which infinitesimal changes would move a chosen score. Optimization asks what inputs the score can be made to like. These can reveal useful hypotheses, including sensitivity to nonsemantic patterns. Neither necessarily shows what a human sees or why the model made its decision in a broader causal sense.

![Input, saliency, adversarial input, and class-score ascent](figures/nn/nn3_interpretability.png)

**Derivation.** Taylor expansion gives $z_c(x+\delta)-z_c(x)\approx\nabla_xz_c(x)^\top\delta$. Gradient ascent uses $x_{t+1}=\Pi(x_t+\eta\nabla_xJ)$, where $J=z_c(x)-\lambda\|x\|^2$ is one possible objective and $\Pi$ enforces the valid input range. Our implementation normalizes the gradient step, so its step length has a controlled scale before clipping. The objective, starting image, and constraints all influence the visualization.

Input sensitivity need not equal attribution. If $z(x)=x^2$, the gradient is $2x$, while multiplying gradient by input gives $2x^2$, not $z(x)$. Completeness or causal semantics require separate assumptions and methods. Saturation can make a locally small gradient coexist with a decisive finite effect.

**Worked example by hand.** For $z(x_1,x_2)=x_1^2+2x_2$ at $(2,3)$, score is $10$, gradient is $(4,2)$, and gradient-times-input is $(8,6)$. Its sum is not the score. This is a direct counterexample to naive additive attribution.

**In code.** `--item interpretability` executes the derivative.

```python
import torch
x = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)  # (2,)
z = x[0].square() + 2 * x[1]  # scalar
saliency, = torch.autograd.grad(z, x)  # (2,)
print(float(z.detach()), saliency.tolist())
print((saliency * x).detach().tolist())
```

**Measured.** **[run on the Spark; calculated fixture]** `10.0 [4.0, 2.0]` and `[8.0, 6.0]`. The MNIST figure uses the same trained classifier as §§8–9. Absolute saliency is rescaled only for display. The final panel is class-3 logit ascent from noise, not a generated sample from a normalized image distribution. Any visual resemblance is a qualitative observation, not measured feature causality.

**Common mistakes.** Forgetting to specify the scalar score; comparing maps with independently adjusted color scales as if magnitudes matched; interpreting attention weights as explanation; selecting only attractive optimized images; using a class score as though it were image likelihood.

**Where you will use this.** [Chapter 20](20_inside_a_trained_transformer.md) goes deeper with ablations, probes, and induction-head tests. The [attention-not-explanation explainer](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md) makes the correlation-versus-mechanism boundary explicit. The imported backprop tutorial §9 analyzes interventions on a small known representation.

**Exercises.**

1. ★ Why choose a logit rather than silently changing to a softmax probability?
2. ★★ Derive the gradient-times-input counterexample.
3. ★★ Explain how pixel scaling changes the displayed gradient.
4. ★★★ Propose an intervention testing a hypothesis suggested by a bright saliency region.

<details><summary>Full solutions</summary>

1. They are different scalar functions. Softmax probabilities depend on competing logits and can saturate. Either is legitimate for a defined question; silently switching changes that question.
2. At $(2,3)$ the gradient is $(2x_1,2)=(4,2)$. Multiplying coordinatewise gives $(8,6)$, totaling $14$, whereas $x_1^2+2x_2=10$. A derivative measures local change rather than decomposing the original value.
3. Under $u=x/s$, the chain rule gives $\partial z/\partial u=s\,\partial z/\partial x$. Gradient magnitudes depend on coordinate units, even for equivalent represented functions.
4. Prespecify the region, replace or perturb it with a matched control, and compare score changes with similarly sized low-saliency regions. Account for out-of-distribution occlusions and repeat across examples. A stronger study tests whether the effect tracks meaningful content rather than the artifact introduced by the intervention.

</details>

<a id="chapter-c"></a>
## C. Learning distributions

> **Mental model.** A generator is a procedure for drawing new observations from a learned distribution. A density model also assigns probabilities or probability densities. Reconstruction, sampling, and evaluating density are separate capabilities. Each model family makes a different tradeoff among them.

We now switch from predicting a label given an image to modeling observations themselves. The same generalization discipline still applies: a plausible training reconstruction is not proof of new-sample coverage, and a low objective on the training set is not a population guarantee.

<a id="taxonomy"></a>
### 11. The generative taxonomy

**Definition.** A generative model specifies a distribution $p_\theta(x)$ or a sampling procedure whose output law is $p_\theta$. A conditional generator specifies $p_\theta(x\mid c)$ for context $c$. **Likelihood-based** models train using a probability objective or a bound related to it. **Implicit** generators can sample without providing an easily evaluated normalized density at arbitrary observations.

**Why it exists / intuition.** Ask three questions: can I sample, can I score an observation, and can I infer a latent representation? Those questions prevent architecture names from obscuring the actual model. A Transformer can parameterize an autoregressive distribution, a diffusion denoiser, or another conditional function; attention alone does not determine the probabilistic family.

![Different generative constructions: autoregressive factors, latent decoding, and implicit sampling](figures/nn/nn3_taxonomy_fixture.png)

| Family | Main probability construction | Typical computational issue |
|---|---|---|
| Autoregressive | Product of normalized conditional factors | Sequential sampling |
| VAE | Latent-variable joint distribution with approximate inference | Marginal likelihood usually bounded or estimated |
| GAN | Push random latent samples through a generator | No ordinary tractable image density |
| Diffusion | Latent forward/reverse chain | Many reverse transitions; likelihood needs care |
| Flow | Invertible change of variables | Invertibility and tractable Jacobians constrain design |
| Energy model | Unnormalized score divided by a partition function | Normalization and sampling can be difficult |

**Derivation.** Probability's chain rule gives $p(x_1,x_2)=p(x_1)p(x_2\mid x_1)$ wherever the conditional is defined. A latent model instead marginalizes $p(x)=\int p(x,z)\,dz$. These are mathematical constructions, not architecture labels. A deterministic map $x=G(z)$ also induces a distribution from a base law on $z$, but if latent dimension is lower than ambient dimension its output may lie on a lower-dimensional set and lack an ordinary full-dimensional density.

**Worked example by hand.** If a first symbol has probability $.6$ and the observed second symbol conditional on it has probability $.25$, their joint probability is $.15$. Its negative log likelihood is $-\log .15$. Sampling from these factors and evaluating them are distinct procedures using the same model.

**In code.** `--item taxonomy` records the calculation.

```python
import torch
factors = torch.tensor([.6, .25], dtype=torch.float64)  # (2,)
joint = factors.prod()  # scalar
nll = -factors.log().sum()  # scalar
print(float(joint))
print(float(nll))
```

**Measured.** **[run on the Spark; calculated fixture]** `0.15` and `1.8971199848858813`. This is arithmetic under specified probabilities, not a trained density estimate. The later labs instantiate reconstruction, latent sampling, adversarial sampling, and a reverse diffusion chain separately.

**Common mistakes.** Calling every network that produces an image a likelihood model; assuming an autoencoder can sample because it can decode; calling a classifier's softmax an image density; placing diffusion exclusively in an “implicit only” box despite its probabilistic chain and variational formulation.

**Where you will use this.** [Chapter 26](26_beyond_text.md) connects architectures across modalities. The [DiT explainer](../paper/explainers/peebles_xie_dit_2212.09748.md) demonstrates that a Transformer can serve as a diffusion backbone rather than an autoregressive text model.

**Exercises.**

1. ★ Which family directly uses the factorization taught in Chapter 5?
2. ★★ Prove that a product of normalized autoregressive factors defines a normalized joint distribution.
3. ★★ Why does a decoder without a latent sampling law not fully specify a generator?
4. ★★★ Can a model belong to more than one useful category in this table?

<details><summary>Full solutions</summary>

1. Autoregressive models. A language model predicts a distribution for the next token conditional on previous tokens.
2. Sum over the final variable first; its conditional factor sums to one for every fixed prefix. Repeat backward through the variables until only one remains. For continuous variables, the analogous integral argument needs the relevant measurability and normalization conditions.
3. The decoder only says what output follows a supplied latent. Different distributions on those latents induce different output distributions. Reconstruction supplies latents for observed inputs but does not choose a law for new ones.
4. Yes. A flow can enrich a VAE posterior; a diffusion process can operate in autoencoder latents; an autoregressive network can parameterize components inside another model. Taxonomy identifies the probability construction at a specified level, not mutually exclusive branding.

</details>

The most direct way to learn a representation without labels is reconstruction. Its limitations motivate the latent probability model that follows.

<a id="autoencoder"></a>
### 12. Autoencoders: a bottleneck is a constraint, not a prior

**Definition.** An autoencoder has encoder $z=e_\phi(x)$ and decoder $\widehat x=d_\theta(z)$. It minimizes reconstruction loss between $x$ and $\widehat x$. A bottleneck restricts latent dimension or otherwise limits the representation. It does not by itself define a probability distribution over latent codes.

**Why it exists / intuition.** To reconstruct an image through a small code, the network must preserve useful information while discarding something. What it preserves depends on the architecture and reconstruction objective. A very expressive network can still memorize the observed images. A visually smooth interpolation between two codes tests the decoder along that path, not every point in latent space.

![Trained autoencoder inputs, reconstructions, and latent interpolation](figures/nn/nn3_autoencoder_recon.png)

**Derivation.** For a linear encoder-decoder constrained to an orthogonal rank-$k$ projection $UU^\top$, with $U^\top U=I$, minimizing $\sum_i\|x_i-UU^\top x_i\|^2$ for centered inputs is equivalent to maximizing captured variance $\operatorname{tr}(U^\top X^\top XU)$. Expanding the square gives total squared norm minus projected squared norm because the projection is idempotent and symmetric. The leading eigenvectors of $X^\top X$ solve this constrained problem by the spectral theorem together with Ky Fan's trace-maximum principle. This gives the PCA connection; unrestricted nonlinear autoencoders are not simply PCA.

**Worked example by hand.** Let $u=(1,1)/\sqrt2$ and $x=(2,2)$. The scalar code is $u^\top x=2\sqrt2$. Decoding $u(u^\top x)$ recovers $(2,2)$ because this input lies on the retained line. Inputs in the discarded orthogonal direction cannot be recovered by that projection.

**In code.** `--item autoencoder` computes this projection; `--lab autoencoder --device cuda` trains the nonlinear network.

```python
import torch
x = torch.tensor([2., 2.], dtype=torch.float64)  # (2,)
u = torch.ones(2, dtype=torch.float64) / 2**.5  # (2,)
z = x @ u  # scalar
reconstruction = z * u  # (2,)
print(float(z), reconstruction.tolist())
```

**Measured.** **[run on the Spark; calculated fixture]** Code `2.82842712474619`, reconstruction `[1.9999999999999996, 1.9999999999999996]`; the squared residual is `3.944304526105059e-31`. The training lab uses an MLP encoder and decoder, a finite latent bottleneck, and binary cross-entropy summed over pixels then averaged over examples.

**[run on the Spark]** 10,000 training images, 25 epochs, latent dimension 16.

| Measurement | Reconstruction BCE per image | KL per image |
|---|---:|---:|
| First training epoch (online) | 300.520908 | 0.000000 |
| Last training epoch (online) | 84.141947 | 0.000000 |
| Held-out final model | 86.025734 | 0.000000 |


The bottom row decodes equally spaced interpolations between the first two held-out codes. It is intentionally unselected. Fractional grayscale pixels are treated as soft BCE targets: this is a reconstruction surrogate, not an exact Bernoulli likelihood of continuous pixel values. Sampling standard-normal latents from this ordinary autoencoder is also saved for comparison; no objective has required its code distribution to match that normal law.

**Common mistakes.** Treating reconstruction as generation; describing all latent paths as semantically meaningful; comparing summed-pixel loss with mean-pixel loss without conversion; assuming a narrow bottleneck prevents memorization for a finite dataset.

**Where you will use this.** [Chapter 26](26_beyond_text.md) introduces image representations. The [masked-autoencoder explainer](../paper/explainers/he_mae_2111.06377.md) uses a different reconstruction task; the [sparse-autoencoder explainer](../paper/explainers/cunningham_sparse_autoencoders_2309.08600.md) uses reconstruction to investigate model activations.

**Exercises.**

1. ★ What information is missing before sampling from an ordinary autoencoder?
2. ★★ Prove the projection error identity used above.
3. ★★ Why can an interpolation look smooth even when prior samples look poor?
4. ★★★ Design a reconstruction-generalization test that could expose memorization.

<details><summary>Full solutions</summary>

1. A latent distribution for generating new codes. Choosing a normal law is an additional modeling decision, not something reconstruction automatically validates.
2. For $P=UU^\top$, $P^\top=P$ and $P^2=P$. Thus $\|x-Px\|^2=x^\top x-2x^\top Px+x^\top P^\top Px=\|x\|^2-x^\top Px$. Summing yields the total-minus-captured-variance expression.
3. Interpolation joins encoded data points and may remain near regions the decoder has learned. Arbitrary normal samples may fall elsewhere because the aggregate code distribution was never constrained to be normal.
4. Freeze architecture and stopping policy, compare reconstruction on disjoint held-out identities, inspect nearest training examples, and test meaningful transformations. Report all selected examples by a fixed rule. A small train–test reconstruction gap alone still does not establish generative coverage or absence of memorization.

</details>

To sample latent codes coherently, we can build a probabilistic model and train an inference network along with the decoder.

<a id="vae"></a>
### 13. Variational autoencoders: derive the bound, then train it

**Definition.** A variational autoencoder, or VAE, defines a prior $p(z)$, decoder distribution $p_\theta(x\mid z)$, and inference distribution $q_\phi(z\mid x)$. The marginal likelihood is $p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz$. The inference network approximates the posterior over latents; it is not itself the generative direction.

**Why it exists / intuition.** The decoder can explain an observation through many latent values. Integrating over them is difficult. The encoder proposes useful latent values, and the training objective rewards good reconstruction while charging for departing from the prior. That charge makes sampling from the prior more meaningful than in an unconstrained autoencoder, without guaranteeing perfect samples.

![Unselected samples from the trained VAE prior](figures/nn/nn3_vae_samples.png)

**Derivation: Jensen to ELBO.** Assume $q_\phi(z\mid x)$ has support wherever needed for the following importance ratio and all expectations exist. Multiply and divide the joint density by $q$:

$$\log p_\theta(x)=\log\mathbb E_{q_\phi(z\mid x)}\left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right].$$

The logarithm is concave. Jensen's inequality says $\log\mathbb E[U]\ge\mathbb E[\log U]$ for positive $U$. Therefore

$$\log p_\theta(x)\ge\mathbb E_q[\log p_\theta(x,z)-\log q_\phi(z\mid x)]\equiv\mathcal L(x).$$

Factor the joint as $p_\theta(x\mid z)p(z)$ and collect terms:

$$\mathcal L(x)=\mathbb E_q\log p_\theta(x\mid z)-D_{\rm KL}(q_\phi(z\mid x)\|p(z)).$$

This is the **evidence lower bound**, ELBO. The exact gap follows from Bayes' rule:

$$\log p_\theta(x)-\mathcal L(x)=D_{\rm KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))\ge0.$$

Nonnegativity follows from Jensen applied to $\mathbb E_q\log(p/q)\le\log\int p=0$, under the usual absolute-continuity conditions. Maximizing the ELBO can improve both the model and approximate inference; it need not maximize true likelihood exactly when the posterior family is restricted.

**Closed-form Gaussian KL.** Let $q=\mathcal N(\mu,\operatorname{diag}\sigma^2)$ and $p=\mathcal N(0,I)$. For each coordinate, the log-density ratio is

$$-\log\sigma-\frac{(z-\mu)^2}{2\sigma^2}+\frac{z^2}{2}.$$

Under $q$, $\mathbb E(z-\mu)^2=\sigma^2$ and $\mathbb Ez^2=\mu^2+\sigma^2$. Summing expected ratios gives

$$D_{\rm KL}(q\|p)=\frac12\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2).$$

The implementation predicts log variance $v=\log\sigma^2$, so positive variance is $e^v$.

**Reparameterization.** Draw $\varepsilon\sim\mathcal N(0,I)$ independently and set $z=\mu+e^{v/2}\odot\varepsilon$. The randomness is now outside the parameter-dependent transformation. For fixed noise, $\partial z/\partial\mu=I$ and $\partial z/\partial v=\frac12e^{v/2}\odot\varepsilon$. Under differentiation-under-expectation conditions, averaging these pathwise gradients estimates the desired derivative. Drawing a detached sample from a distribution would lose this path.

**Worked example by hand.** For $\mu=(1,0)$, variances $(4,1)$, and noise $(.5,-1)$, sample $z=(2,-1)$. The KL is $\frac12(1+4-1-\log4)=1.306852819\ldots$. If expected reconstruction log probability is stipulated as $-3$, the ELBO is $-4.306852819\ldots$.

**In code.** `--item vae` checks the hand example. Tests compare KL to an independent distribution implementation and audit the fixed-noise gradients.

```python
import torch
from nn3 import gaussian_kl, reparameterize
mu = torch.tensor([[1., 0.]], dtype=torch.float64)  # (1,2)
logvar = torch.tensor([[4., 1.]], dtype=torch.float64).log()  # (1,2)
eps = torch.tensor([[.5, -1.]], dtype=torch.float64)  # (1,2)
print(float(gaussian_kl(mu, logvar)))
print(reparameterize(mu, logvar, eps).tolist())
```

**Measured.** **[run on the Spark]** Fixture KL `1.3068528194400546`; sample `[[2.0, -1.0]]`.

**[run on the Spark]** Fixed threshold `.5` binarization; 10,000 training images, 25 epochs, latent dimension 16.

| Measurement | Reconstruction NLL per image | KL per image |
|---|---:|---:|
| First training epoch (online) | 295.961407 | 13.223196 |
| Last training epoch (online) | 82.813979 | 23.473843 |
| Held-out final model | 85.788155 | 22.685364 |

The held-out reconstruction term uses one posterior draw per image: it estimates an expectation, so the sampled value is not itself guaranteed to bound likelihood. The expected objective is the negative Bernoulli ELBO. Pixels and latent coordinates are summed, examples averaged, with KL coefficient one. The sample grid draws both prior latents and Bernoulli pixels; reconstructions show decoder means.

![VAE reconstruction and latent interpolation](figures/nn/nn3_vae_recon.png)

An earlier grayscale soft-target run remains in the report as a reconstruction-surrogate experiment. Its objective was not a literal Bernoulli likelihood for grayscale observations. The final binarized run fixes that modeling mismatch; its losses should not be compared directly with the grayscale autoencoder as a common likelihood benchmark. **[from docs]** [Kingma and Welling](https://arxiv.org/abs/1312.6114) supply the VAE formulation; the derivation here reconstructs it explicitly.

**Common mistakes.** Using log standard deviation where the code expects log variance; taking the wrong KL direction; calling the bound exact likelihood; averaging pixel loss but summing latent KL, silently changing their relative weight; interpreting a collapsed posterior as evidence that useful latent variables were learned.

**Where you will use this.** [DiT](../paper/explainers/peebles_xie_dit_2212.09748.md) uses a pretrained VAE representation for diffusion. [Chapter 16 §16.6](16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor) develops KL more generally.

**Exercises.**

1. ★ Which network is used to sample a new image from the prior?
2. ★★ Derive the Gaussian KL without quoting its final formula.
3. ★★ Derive the fixed-noise derivative with respect to log variance.
4. ★★★ When does the ELBO equal the marginal log likelihood, and why can a restricted inference family prevent equality?

<details><summary>Full solutions</summary>

1. Draw $z$ from the prior and use the decoder distribution. The inference network is needed to infer latents for observed inputs during training or reconstruction, not to sample fresh prior latents.
2. Subtract the normal log densities. Normalization constants cancel except $-\log\sigma$. The centered quadratic has expected value one, and the prior quadratic has expected value $\mu^2+\sigma^2$. Halving and summing gives the displayed result. Independent coordinates make the joint log ratio additive.
3. Differentiate $z_j=\mu_j+\exp(v_j/2)\varepsilon_j$ at fixed $\varepsilon$: $\partial z_j/\partial v_j=\frac12\exp(v_j/2)\varepsilon_j$. Drawing new noise for plus/minus finite differences tests different functions; the gradient audit therefore fixes it.
4. Equality holds when $q_\phi(z\mid x)$ equals the true posterior almost everywhere, making the gap KL zero. A diagonal Gaussian cannot represent every possible correlated or multimodal posterior. Optimizing within that family can leave an irreducible approximation gap for the current decoder.

</details>

The VAE supplies a probability objective and explicit latent inference. A GAN instead learns from a discriminator's comparisons, leading to a different objective and failure modes.

<a id="gan"></a>
### 14. GANs: learning through an adversarial comparison

**Definition.** A generative adversarial network has generator $G_\theta(z)$ with $z\sim p(z)$ and discriminator $D_\psi(x)\in(0,1)$. The original game is

$$\min_\theta\max_\psi V(D,G)=\mathbb E_{x\sim p_{\rm data}}\log D(x)+\mathbb E_{z\sim p(z)}\log(1-D(G(z))).$$

The discriminator distinguishes real and generated observations. The generator changes its output distribution to frustrate that distinction.

**Why it exists / intuition.** Instead of specifying a pixelwise reconstruction distance, the generator learns from a trained comparison function. This can reward realistic structure, but the target changes as the discriminator changes. A generator producing only a few convincing varieties exhibits **mode collapse**: high local realism with poor distribution coverage.

![Unselected DCGAN samples](figures/nn/nn3_gan_samples.png)

**Derivation: optimal discriminator.** For a fixed generator and densities $p=p_{\rm data}(x)$, $q=p_G(x)$, maximize $p\log d+q\log(1-d)$ independently at each $x$. Its derivative is $p/d-q/(1-d)$. Setting it to zero gives $D^*(x)=p/(p+q)$ where $p+q>0$. The second derivative is $-p/d^2-q/(1-d)^2<0$ in the interior, so this stationary point maximizes the local expression. Boundary cases use limiting values; where both densities vanish the choice is irrelevant.

Substitute $m=(p+q)/2$ and $D^*$ into the objective:

$$V(D^*,G)=-\log4+D_{\rm KL}(p\|m)+D_{\rm KL}(q\|m)
=-\log4+2\operatorname{JS}(p\|q).$$

The Jensen–Shannon divergence is the average of those two KL terms. Its minimum is zero when the distributions agree. This ideal optimum assumes unrestricted discriminator optimization and does not prove convergence of finite alternating neural updates. **[from docs]** [Goodfellow et al.](https://arxiv.org/abs/1406.2661) present this game and result.

**Worked example by hand.** For two outcomes, take $p=(.75,.25)$ and $q=(.25,.75)$. The optimal discriminator is $(.75,.25)$. If $p=q$, it reports one half wherever the common density is positive; this is inability to distinguish the distributions, not a classification failure to fix by training longer.

**In code.** `--item gan` checks the optimal value.

```python
import torch
p = torch.tensor([.75, .25], dtype=torch.float64)  # (2,)
q = torch.tensor([.25, .75], dtype=torch.float64)  # (2,)
d = p / (p + q)  # (2,)
value = (p*d.log() + q*(1-d).log()).sum()  # scalar
print(d.tolist(), float(value))
```

**Measured.** **[run on the Spark; calculated fixture]** `[0.75, 0.25]`, value `-1.1246702892376166`; the equal-distribution reference is `-1.3862943611198906`.

**[run on the Spark]** 2,000 alternating updates; batch size 64; 10,000 training images.

| Checkpoint | Discriminator loss | Non-saturating generator loss |
|---|---:|---:|
| 100 | 0.823244 | 1.254624 |
| 2000 | 1.245340 | 0.774136 |


The small convolutional lab is inspired by [DCGAN](https://arxiv.org/abs/1511.06434) **[from docs]**, not a reproduction of its image benchmarks. The implemented generator minimizes the non-saturating loss $-\mathbb E\log D(G(z))$ for stronger early gradients; it is not literally the minimax generator update. The discriminator uses logits and stable softplus losses. Generated samples are detached only for its update. During the generator update, discriminator parameters are frozen while derivatives through its input remain available.

The fixed latent grid is shown without selecting attractive outputs. Some shapes can be ambiguous; neither this grid nor discriminator loss establishes class coverage, absence of memorization, or lack of mode collapse. We report no FID claim for this tiny run.

**Common mistakes.** Detaching generator outputs during its own update; treating discriminator loss as image quality; silently changing the generator objective; calling one repeated digit “good samples” without checking diversity.

**Where you will use this.** [Chapter 26](26_beyond_text.md) supplies convolutional and multimodal context. GANs also teach why [Chapter 42](42_evaluation.md)'s multiple-metric discipline is necessary.

**Exercises.**

1. ★ What distribution does the generator's noise source define?
2. ★★ Derive $D^*$ and check its second derivative.
3. ★★ Why can low generator loss coexist with missing modes?
4. ★★★ Propose a mode-collapse diagnostic beyond a sample grid.

<details><summary>Full solutions</summary>

1. It defines the base latent law; the deterministic generator pushes that law into observation space. Changing either changes the generated distribution.
2. Solve $p/d=q/(1-d)$ to obtain $d=p/(p+q)$. For positive densities the second derivative is strictly negative. Boundary values follow by limits when one density is zero.
3. The finite discriminator may reward a small region strongly, and the generator may exploit it repeatedly. The ideal divergence result presumes an optimal unrestricted discriminator, conditions not guaranteed during training.
4. Use fixed large sample sets, a suitable classifier or feature representation, per-mode counts, within-mode diversity, and nearest-training-neighbor analysis. Validate the classifier on generated-like distortions. A classifier can confidently label garbage, so its counts alone do not certify realistic coverage.

</details>

A GAN learns a comparison game. Diffusion instead supplies known corruptions and asks a model to reverse them.

<a id="diffusion"></a>
### 15. Diffusion: from a noisy chain to a noise-prediction objective

**Definition.** A denoising diffusion probabilistic model, DDPM, uses a fixed forward Markov chain and a learned reverse chain. Let $0<\beta_t<1$, $\alpha_t=1-\beta_t$, and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$, with $\bar\alpha_0=1$. Forward transitions are

$$q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_tI).$$

The generative chain starts with $p(x_T)=\mathcal N(0,I)$ and uses $p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I)$ for intermediate reverse steps.

**Why it exists / intuition.** Training chooses an observed point, adds a known amount of noise, and asks a network to estimate the noise. Sampling starts from noise and repeatedly applies the learned reverse transition. The figure shows a known two-dimensional mixture, its strongly corrupted form, and generated samples. This makes missing modes and off-manifold mass visible without hiding them behind image aesthetics.

![Data, forward noising, and reverse diffusion samples](figures/nn/nn3_diffusion.png)

**Derivation: forward marginal.** Repeatedly substitute the Gaussian transitions. The coefficient of $x_0$ is $\sqrt{\bar\alpha_t}$. If accumulated noise variance at step $t-1$ is $1-\bar\alpha_{t-1}$, the next variance is $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$. Independent Gaussian increments remain Gaussian, so

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon,
\quad\varepsilon\sim\mathcal N(0,I).$$

This lets training sample any timestep directly, without executing every earlier corruption.

**Derivation: posterior.** Bayes' rule gives $q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)$. In variable $u=x_{t-1}$, the negative log density has the form $\frac12Au^2-bu+\text{const}$, with

$$A=\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}},$$

and $b=\sqrt{\alpha_t}x_t/\beta_t+\sqrt{\bar\alpha_{t-1}}x_0/(1-\bar\alpha_{t-1})$. Completing the square yields variance $A^{-1}$ and mean $A^{-1}b$:

$$\widetilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,$$

$$\widetilde\mu_t=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.$$

These expressions apply to the nondegenerate intermediate case; at the data endpoint the reconstruction term must be handled separately.

**Derivation: ELBO to noise loss.** Apply the same Jensen argument as the VAE to latent path $x_{1:T}$. The negative bound is

$$L=\mathbb E_q\left[\log q(x_{1:T}\mid x_0)-\log p_\theta(x_{0:T})\right].$$

Use the reverse factorization $q(x_{1:T}\mid x_0)=q(x_T\mid x_0)\prod_{t=2}^Tq(x_{t-1}\mid x_t,x_0)$ and the generative reverse chain. Grouping log ratios gives

$$L= D_{\rm KL}(q(x_T\mid x_0)\|p(x_T))
+\sum_{t=2}^T\mathbb E_q D_{\rm KL}(q(x_{t-1}\mid x_t,x_0)\|p_\theta(x_{t-1}\mid x_t))
-\mathbb E_q\log p_\theta(x_0\mid x_1).$$

For fixed reverse variance, the parameter-dependent part of each intermediate Gaussian KL is $\|\widetilde\mu_t-\mu_\theta\|^2/(2\sigma_t^2)$. Substitute the forward expression for $x_0$ into the posterior mean, obtaining

$$\widetilde\mu_t=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon\right).$$

Parameterize the learned mean by replacing $\varepsilon$ with $\varepsilon_\theta(x_t,t)$. The KL's parameter-dependent term becomes

$$\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}
\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2.$$

The popular **simple loss** samples timesteps uniformly and drops that timestep-dependent weight. It is a reweighted surrogate, **not the exact ELBO with all terms unchanged**. **[from docs]** [Ho et al., §§2–3 and Appendix A](https://arxiv.org/html/2006.11239v2) derive the probabilistic formulation and distinguish the simplified objective.

**Sampling loop.** Begin with standard-normal $x_T$. For decreasing $t$, predict noise, compute the learned mean above, and sample $x_{t-1}=\mu_\theta+\sigma_t\xi$ with fresh normal $\xi$. Our lab uses posterior variance at intermediate steps and returns the mean at the final step. No final random noise is added. Python indices run from zero, so mathematical $t=1$ is array index zero. The CPU test checks the marginal coefficients; this index shift in the sampling loop is not separately tested, so read it in the code.

**Worked example by hand.** With $x_0=2$, $\bar\alpha_t=.64$, and $\varepsilon=-1$, the corrupted value is $.8(2)+.6(-1)=1$. For two forward steps with $\alpha_1=.9,\alpha_2=.8$, the second posterior variance is $.2(1-.9)/(1-.72)$.

**In code.** `--item diffusion` checks both values.

```python
import torch
from nn3 import q_sample
x = torch.tensor(2., dtype=torch.float64)  # scalar
noise = torch.tensor(-1., dtype=torch.float64)  # scalar
ab = torch.tensor(.64, dtype=torch.float64)  # scalar
print(float(q_sample(x, noise, ab)))
print(.2 * (1-.9) / (1-.9*.8))
```

**Measured.** **[run on the Spark]** Fixture values `1.0` and `0.07142857142857144`.

**[run on the Spark]** Eight Gaussian modes on a radius-two circle, within-mode standard deviation .12; 20,000 updates, batch size 256; 100 reverse steps and 4,000 unselected samples.

| Measurement | Value |
|---|---:|
| Final sampled training noise MSE | 0.295632 |
| Terminal cumulative alpha | 0.005619 |
| Mean nearest-mode distance | 0.172828 |
| Fraction within .35 of a center | 0.930000 |

Nearest-mode counts in circular order: `[504, 538, 507, 493, 493, 508, 504, 453]`. The initial 4,000-update run blurred the modes into a ring; its within-.35 fraction was `0.538250`. The longer exploratory run separates modes but retains visible off-mode samples. Both attempts remain in the report.

Our two-dimensional lab measures proximity and coverage against known mixture centers. Nearest-center counts assign even a poor faraway sample to a center, so they are reported alongside distances. This is not an MNIST diffusion benchmark. [The DiT explainer](../paper/explainers/peebles_xie_dit_2212.09748.md) explains the next architectural step: replace the noise predictor with a Transformer over image latents.

**Common mistakes.** Confusing $\alpha_t$ with its cumulative product; claiming unweighted MSE is exactly the ELBO; adding noise after the final sampling step accidentally; using a schedule whose terminal distribution still contains strong signal while assuming it is standard normal.

**Where you will use this.** [Chapter 26](26_beyond_text.md) and DiT connect this generative process to the Transformer architecture developed elsewhere in the course.

**Exercises.**

1. ★ Why can one training step jump directly to a sampled timestep?
2. ★★ Prove the forward variance recurrence.
3. ★★★ Derive the coefficient multiplying noise-prediction error in the intermediate KL.
4. ★★★ Why do mode counts alone fail to measure sample quality?

<details><summary>Full solutions</summary>

1. The closed-form marginal expresses $x_t$ directly in terms of $x_0$ and a fresh normal draw. The network only needs the selected pair $(x_t,t)$ and its known noise target for that training example.
2. Independent previous noise scaled by $\sqrt{\alpha_t}$ contributes variance $\alpha_t(1-\bar\alpha_{t-1})$. New noise contributes $\beta_t$. Add them and use $\alpha_t+\beta_t=1$ to obtain $1-\bar\alpha_t$.
3. The two mean formulas differ by $\beta_t(\varepsilon_\theta-\varepsilon)/\sqrt{\alpha_t(1-\bar\alpha_t)}$. Squaring its norm and dividing by $2\sigma_t^2$ gives the displayed coefficient. Terms involving fixed variances are independent of the mean network and do not change this derivative.
4. A nearest-center assignment partitions the entire plane. Samples far from every mode still populate some bin, and equal counts can therefore accompany poor quality. Distance thresholds and distributional comparisons complement counts; they answer different questions.

</details>

Diffusion trades a long stochastic chain for flexible sampling. Invertible models take another route: make the density transformation exactly computable.

<a id="flows"></a>
### 16. Normalizing flows: probability mass survives a coordinate change

**Definition.** A normalizing flow transforms $z\sim p_Z$ into $x=f_\theta(z)$ using an invertible differentiable map with nonsingular Jacobian. Its density is

$$\log p_X(x)=\log p_Z(f_\theta^{-1}(x))-\log|\det J_f(z)|.$$

**Why it exists / intuition.** Stretching space spreads the same probability mass over a larger volume, lowering density. Compression raises density. A flow keeps track of that volume change so sampling and scoring can use the same model.

![Affine-flow density calculation](figures/nn/nn3_flows_fixture.png)

**Derivation.** Conservation of mass gives $p_X(x)\,dx=p_Z(z)\,dz$; the multivariate change-of-variables theorem gives $dx=|\det J_f(z)|dz$. Divide and take logs. For composed maps, Jacobian determinants multiply and log determinants add. Affine coupling makes this tractable: split $z=(z_a,z_b)$, keep $x_a=z_a$, and set $x_b=z_b\odot e^{s(z_a)}+t(z_a)$. The Jacobian is block triangular, so its log absolute determinant is $\sum_j s_j(z_a)$. Inversion uses $z_b=(x_b-t(x_a))\odot e^{-s(x_a)}$.

**Worked example by hand.** For $x=2z+1$ with standard-normal $z$, observing $x=3$ means $z=1$. The density is the standard-normal density at one divided by two. Forgetting that division produces a function integrating to two rather than one.

**In code.** `--item flows` executes the density calculation.

```python
import torch
x = torch.tensor(3., dtype=torch.float64)  # scalar
z = (x - 1) / 2  # scalar
base = torch.distributions.Normal(0., 1.)
log_density = base.log_prob(z) - torch.tensor(2., dtype=torch.float64).log()
print(float(z), float(log_density))
```

**Measured.** **[run on the Spark; calculated fixture]** Inverse latent `1.0`; log density `-2.112085713764618`. The CPU test numerically integrates this transformed density and checks normalization. No learned flow benchmark is claimed.

**Common mistakes.** Reversing the determinant sign; confusing density with probability of an exact point; ignoring singular maps; treating dimension-reducing autoencoders as invertible flows.

**Where you will use this.** [Chapter 17](17_linear_algebra_deeper.md) supplies determinant and linear-map context. **[from docs]** [Rezende and Mohamed](https://arxiv.org/abs/1505.05770) use flows for flexible inference; [Real NVP](https://arxiv.org/abs/1605.08803) develops tractable density estimation.

**Exercises.**

1. ★ Why is an absolute determinant required?
2. ★★ Derive the affine inverse and density used above.
3. ★★ Prove the coupling Jacobian's determinant formula.
4. ★★★ What breaks if the map discards a coordinate?

<details><summary>Full solutions</summary>

1. Orientation reversal changes the determinant sign but cannot make volume or probability negative. Absolute value records volume scaling.
2. Solve $x=2z+1$ for $z=(x-1)/2$. Since $dx/dz=2$, density is $\phi((x-1)/2)/2$ and log density subtracts $\log2$.
3. The upper-left block is identity and upper-right zero. The lower-right block is diagonal with entries $e^{s_j}$; the lower-left block may be complicated but does not affect a triangular determinant. Its determinant is the product of those diagonal entries, whose logarithm is their summed exponents.
4. There is no unique inverse and the square nonsingular-Jacobian premise fails. Marginalization or a different measure-theoretic construction is needed; one cannot repair the formula by taking the determinant of a rectangular matrix.

</details>

Flows make normalization tractable through invertibility. Energy models instead allow a flexible score while exposing normalization as a separate problem.

<a id="energy"></a>
### 17. Energy-based models: scores need a normalizer

**Definition.** An energy model assigns $E_\theta(x)$ and defines $p_\theta(x)=e^{-E_\theta(x)}/Z_\theta$, where $Z_\theta=\int e^{-E_\theta(u)}du$ is the partition function. Replace the integral by a sum on a finite domain. The model is a probability distribution only when this normalizer is finite and positive.

**Why it exists / intuition.** Low energy marks preferred observations. Relative preferences are easy to represent; converting them into probabilities requires accounting for every possible observation. Finding low energy is also not the same as sampling the distribution: always returning its lowest point misses diversity.

![Finite energy model normalization](figures/nn/nn3_energy_fixture.png)

**Derivation.** Negative log likelihood is $E_\theta(x)+\log Z_\theta$. Assuming differentiation may pass through the integral,

$$\nabla_\theta\log Z_\theta=-\mathbb E_{u\sim p_\theta}\nabla_\theta E_\theta(u).$$

Hence the data-averaged negative-log-likelihood gradient is

$$\mathbb E_{x\sim p_{\rm data}}\nabla_\theta E_\theta(x)-\mathbb E_{u\sim p_\theta}\nabla_\theta E_\theta(u).$$

Gradient descent lowers energy on data relative to the model's own samples. The second expectation is often expensive because sampling itself is difficult. Finite-step Markov-chain sampling can introduce bias; it is not made exact by writing the expectation symbol.

**Worked example by hand.** Two energies are $0$ and $\log3$. Their unnormalized weights are $1$ and $1/3$, normalizer $4/3$, and probabilities $3/4,1/4$. Adding the same constant to both energies rescales the numerator and normalizer equally, leaving probabilities unchanged.

**In code.** `--item energy` evaluates the finite sum exactly.

```python
import torch
energy = torch.tensor([0., 3.], dtype=torch.float64)  # (2,)
energy[1] = energy[1].log()
weights = (-energy).exp()  # (2,)
print(float(weights.sum()))
print((weights / weights.sum()).tolist())
```

**Measured.** **[run on the Spark; calculated fixture]** Normalizer `1.1234567890053333`, probabilities `[0.75, 0.25]`. This exact finite model avoids the difficult sampling problem rather than pretending to solve it for images.

**Common mistakes.** Treating energy as a calibrated probability; dropping $Z$ when differentiating likelihood; assuming arbitrary neural energy is normalizable on an unbounded domain; calling deterministic minimization a sampler.

**Where you will use this.** [Chapter 16 §16.3](16_probability_and_information_theory.md#163-softmax-is-a-way-of-writing-down-a-categorical-distribution) gives a finite normalized-score case. **[from docs]** [Du and Mordatch](https://arxiv.org/abs/1903.08689) investigate neural energy models and sampling.

**Exercises.**

1. ★ What does lower energy imply about a density ratio?
2. ★★ Derive the negative-log-likelihood gradient including the normalizer.
3. ★★ Prove invariance to adding a constant energy offset.
4. ★★★ Why can a constant energy on all real inputs fail to define a probability distribution?

<details><summary>Full solutions</summary>

1. $p(x)/p(y)=e^{E(y)-E(x)}$. Lower energy gives higher density, assuming the same model and finite normalizer.
2. Differentiate $Z=\int e^{-E(u)}du$ to obtain $\nabla Z=-\int e^{-E(u)}\nabla E(u)du$. Divide by $Z$ to recognize the model expectation, then add the derivative of the observed energy.
3. Adding $c$ multiplies each unnormalized weight and $Z$ by $e^{-c}$. Their ratio is unchanged. If $c$ depends on parameters, its derivative cancels in the full likelihood gradient as well.
4. A positive constant density weight integrated over an infinite-volume domain has infinite normalizer. Finite energies at every point are insufficient; tail behavior determines integrability.

</details>

We now have several ways to produce observations. Deciding whether they are good requires more than selecting an attractive image.

<a id="evaluation"></a>
### 18. Evaluating generative models: scoring, fidelity, coverage, and use

**Definition.** Held-out likelihood evaluates probability assigned to observed data under a specified representation and measure. **Fidelity** asks whether samples resemble valid observations. **Coverage** asks whether generated samples represent the variety of the target distribution. Human evaluation assesses a defined judgment task; it is not a universal scalar ground truth.

**Why it exists / intuition.** A generator can produce a few excellent examples while missing entire modes. Another can cover modes while producing blurry samples. A density model can spend likelihood on low-level details unrelated to a person's preference. Different metrics measure different failures.

![One-dimensional Gaussian feature-distance fixture](figures/nn/nn3_evaluation_fixture.png)

**Derivation and definition of FID.** Fréchet Inception Distance computes feature means and covariances for real and generated images, then uses the squared Wasserstein distance between the Gaussian distributions with those moments:

$$\operatorname{FID}=\|\mu_r-\mu_g\|^2+
\operatorname{tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right).$$

The symmetric covariance expression avoids pretending a nonsymmetric product is itself symmetric. This Gaussian-distance formula is cited rather than proved here; **[from docs]** [Heusel et al.](https://arxiv.org/abs/1706.08500) introduce FID for generated-image evaluation. Inception features, preprocessing, sample counts, and finite-sample bias matter. Computing a Gaussian distance in arbitrary toy coordinates is not an Inception benchmark.

**Worked example by hand.** In one dimension, real mean and variance are $0,1$, generated mean and variance are $1,4$. The distance is $(0-1)^2+1+4-2\sqrt{1\cdot4}=2$. Distinct non-Gaussian distributions can have identical first two moments and hence zero Gaussian moment distance; this metric cannot see all differences.

**In code.** `--item evaluation` executes the scalar example.

```python
import torch
means = torch.tensor([0., 1.], dtype=torch.float64)  # (2,)
variances = torch.tensor([1., 4.], dtype=torch.float64)  # (2,)
mean_term = (means[0] - means[1]).square()  # scalar
cov_term = variances.sum() - 2 * variances.prod().sqrt()  # scalar
print(float(mean_term + cov_term))
```

**Measured.** **[run on the Spark; calculated fixture]** `2.0`. We did not compute or claim MNIST FID. The autoencoder and VAE report their reconstruction objective; the GAN shows a fixed sample grid and training losses; diffusion reports known-mode coverage and distance. These metrics cannot be used as a common leaderboard because they answer different questions.

For a human study, define the task, randomize presentation order, blind model identity, sample prompts or images using a fixed plan, and retain disagreement. For all generators, inspect possible training-example memorization and report the sampling temperature, guidance, rejection, or selection policy. Curating outputs changes the evaluated system.

**Common mistakes.** Comparing densities under different preprocessing units; treating an ELBO as exact likelihood; reporting selected images without saying so; assuming low FID proves coverage, safety, or lack of memorization.

**Where you will use this.** [Chapter 42 §§42.1–42.6](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) develops uncertainty, benchmarks, and human-like judging. DiT's [explainer](../paper/explainers/peebles_xie_dit_2212.09748.md) specifies FID comparisons in its own image-generation setting.

**Exercises.**

1. ★ Why are discriminator loss and VAE reconstruction loss not directly comparable?
2. ★★ Reduce the covariance term to the scalar formula used above.
3. ★★ Why can zero moment distance fail to imply equal distributions?
4. ★★★ Design an evaluation for a generator that may memorize training data.

<details><summary>Full solutions</summary>

1. They are different functions, reductions, and statistical objects. One belongs to a changing adversarial comparison, the other to reconstruction under a stated decoder surrogate. Numeric size alone has no common meaning.
2. One-dimensional covariance matrices are nonnegative scalars. The nested square roots reduce to $\sqrt{\sigma_r^2\sigma_g^2}=\sigma_r\sigma_g$. Thus the covariance contribution is $(\sigma_r-\sigma_g)^2$.
3. Mean and covariance summarize only two moments. A symmetric two-point law and a suitable centered continuous law can share those moments while assigning probability to entirely different sets. A Gaussian approximation discards that distinction.
4. Freeze sampling, generate an unselected set, compare nearest training and held-out neighbors under several suitable distances, and inspect suspicious matches. Include duplicate rates, coverage, and provenance. Nearness alone is not proof of memorization when the data naturally contain similar examples; use controls and explicit criteria.

</details>

Language models now fit naturally into the same taxonomy. Their familiar next-token objective is a particular generative factorization.

<a id="language"></a>
### 19. Language models: autoregressive generation and teacher forcing

**Definition.** For tokens $x_1,\ldots,x_T$, an autoregressive language model defines $p_\theta(x_{1:T})=\prod_{t=1}^Tp_\theta(x_t\mid x_{<t})$. Training with **teacher forcing** supplies the observed prefix for each target. Generation supplies the model's sampled prefix instead. **Exposure bias** names the resulting difference in encountered prefix distributions when model errors move generation away from training contexts (the term is from [Ranzato et al.](https://arxiv.org/abs/1511.06732)).

**Why it exists / intuition.** Training can score every observed next token efficiently under a causal mask. Generation must create its own history. A local error can lead to prefixes rarely represented in training, after which later conditionals may be unreliable. This is a limitation of an imperfect learned model, not a flaw in the probability chain rule.

![Conditional probabilities and their sequence product](figures/nn/nn3_language_fixture.png)

**Derivation.** Taking negative logs converts a product of conditional factors to a sum:

$$-\log p_\theta(x_{1:T})=-\sum_t\log p_\theta(x_t\mid x_{<t}).$$

Averaging counted targets yields mean token NLL; exponentiating it yields perplexity. Teacher forcing computes this likelihood objective exactly for the observed sequence, assuming the model and tokenization conventions are fixed. It is not an approximation caused by forgetting to sample during training. Replacing some prefixes with sampled tokens changes the training distribution and requires a new objective justification.

**Worked example by hand.** Conditional probabilities $.5,.25,.8$ yield joint probability $.1$. Mean negative log likelihood is $-\log(.1)/3$, and perplexity is its exponential. A sequence probability can be small because many valid factors multiply; that alone does not imply a poorly calibrated model.

**In code.** `--item language` performs this computation.

```python
import torch
p = torch.tensor([.5, .25, .8], dtype=torch.float64)  # (3,)
mean_nll = -p.log().mean()  # scalar
print(float(p.prod()))
print(float(mean_nll))
print(float(mean_nll.exp()))
```

**Measured.** **[run on the Spark; calculated fixture]** Probability `0.1`, NLL `0.7675283643313485`, perplexity `2.154434690031884`. These are specified factors, not a newly trained LM score. [Chapter 19](19_build_a_modern_gpt.md) provides the trained modern GPT and generation loop; [Chapter 16 §16.7](16_probability_and_information_theory.md#167-perplexity-precisely) discusses units and tokenization.

**Common mistakes.** Calling teacher forcing target leakage when the causal mask is correct; feeding the current target as an allowed input; comparing perplexities from different tokenizations as if units matched; treating greedy decoding as a sample from the learned joint law.

**Where you will use this.** [Chapter 5 §5.7](05_sequences_before_transformers.md#57-sequence-to-sequence-seq2seq-and-its-bottleneck) and the [seq2seq explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md) introduce conditional sequence modeling. [Chapter 19](19_build_a_modern_gpt.md) turns these semantics into code.

**Exercises.**

1. ★ Which prefix is supplied during teacher-forced scoring?
2. ★★ Derive the negative-log-likelihood sum from the product.
3. ★★ Why does a causal mask still matter when training all positions together?
4. ★★★ Explain why exposure bias does not invalidate maximum likelihood as an objective.

<details><summary>Full solutions</summary>

1. The observed tokens strictly preceding the target, with any declared start token and context truncation. The current target must not be available through an unmasked path.
2. Apply $\log\prod_ta_t=\sum_t\log a_t$ for positive factors and negate. A zero assigned factor makes both sequence NLL and the corresponding token loss infinite.
3. Parallel computation does not imply causal independence. Without masking, hidden states can use future or current target information and optimize a different, invalid next-token prediction problem.
4. Likelihood is a coherent proper distribution-fitting objective on observed data. An imperfect model can nevertheless produce prefixes that differ from the data distribution. Addressing that behavioral problem may motivate new training or decoding methods, but it does not make the chain-rule likelihood calculation incorrect.

</details>

<a id="research-practice"></a>
## Research practice and checkpoint

### 🔬 Do: an experiment, end to end

**Research move: a replication across seeds with a pre-declared threshold, a matched negative control, and a second metric that can disagree with the first.** §5's evidence is one seed on the Spark. Its own caveat is "one seed cannot establish a universal causal theory of grokking". The cheapest strengthening is to ask whether the delayed crossing survives other seeds, and whether "first crossing" is the same thing as "generalized".

**Question and hypothesis.** Under §5's architecture, modulus, split fraction, optimizer and evaluation grid, does weight decay produce delayed held-out accuracy for *every* tested seed? Hypothesis: with weight decay 1, each of seeds 0, 1 and 2 reaches perfect training accuracy early and first reaches validation accuracy $\geq .95$ much later, within 60,000 updates. With weight decay 0 (seed 0, the matched control), validation never reaches $.95$.

**Prediction: write it in `work/day0/nn3/log.md` before running.** Use the threshold and the "first logged checkpoint" definitions from §5; do not change them after seeing curves.

1. Number of decay seeds, out of 3, whose validation accuracy first reaches $\geq .95$ within 60,000 updates: ____. The control reaches it: yes / no.
2. The ratio of the latest to the earliest crossing step among the decay seeds will be below ____ (declare a number; we use 2).
3. Every decay seed that crosses $.95$ will still be at or above $.95$ at the final checkpoint: yes / no.

**Design.** Independent variables: weight decay (1 versus 0) and seed (0, 1, 2 for decay; 0 for the control). The seed sets both the train/validation split and the initialization, so a different seed is a different split as well as a different start. Held fixed: modulus 31, 40% of the 961 ordered pairs for training, `ModularMLP`, AdamW at $0.001$ with $\beta=(0.9,0.98)$, full-batch updates, and evaluation every 100 updates. Metrics: first perfect-training step, first validation $\geq .95$ step, final validation accuracy, and whether the threshold is *sustained* at the end. Variance source: three seeds; report all three rows, not the best one.

**[run here]** on a laptop CPU in about 100 seconds: four runs of about 25 s each, each bounded by `timeout 300`, plus the script's own 420 s guard. Each run writes a timestamped receipt directory with `grokking.pt` under your directory. The figure `nn3_grokking_wd<decay>.png` goes to the top of that directory, so each decay seed replaces the previous seed's figure; replot any seed from the `history` in its receipt:

```bash
mkdir -p work/day0/nn3
for run in "0 1" "1 1" "2 1" "0 0"; do            # "seed weight-decay": three decay seeds, one matched control
  set -- $run
  OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/work/day0/nn3/mpl" timeout 300 \
    .venv/bin/python code/nn/nn3.py --lab grokking --device cpu --seed $1 --weight-decay $2 \
    --steps 60000 --out work/day0/nn3 > /dev/null || echo "run seed=$1 wd=$2 FAILED"
done
.venv/bin/python - <<'PY' | tee work/day0/nn3/grokking_seeds.txt
import glob, json
print('seed  decay  first train=1  first val>=.95  final val  sustained  seconds')
for path in sorted(glob.glob('work/day0/nn3/*_grokking/result.json')):
    r = json.load(open(path)); m = r['result']; final = m['history'][-1]['validation_accuracy']
    print(f"{r['metadata']['seed']:4d}  {m['weight_decay']:5g}  {str(m['first_train_100']):>13}  {str(m['first_validation_95']):>14}"
          f"  {final:9.4f}  {'yes' if final >= .95 else 'no':>9}  {r['seconds']:7.1f}")
PY
```

**[run on the Spark]** (optional; this is §5's original budget). The CUDA generator draws a different split from the CPU one for the same seed, so compare Spark rows with Spark rows only:

```bash
nvidia-smi
OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/work/day0/nn3/mpl" \
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/nn/nn3.py \
  --lab grokking --device cuda --steps 100000 --weight-decay 1 --seed 0 --out work/day0/nn3
```

`flock` waits outside `timeout`, so lock waiting does not consume the process budget. Change `--seed` and `--weight-decay` for the other arms. `--out work/day0/nn3` keeps every receipt and figure in your directory. Without it, the script writes receipts to `work/day0/nn3/` and overwrites the tracked figures in `tutorial/figures/nn/`.

Fill this table from `grokking_seeds.txt` without copying the reference answer:

| Arm / seed | First train-perfect checkpoint | First validation ≥ .95 | Final validation | Sustained? | Seconds |
|---|---|---|---|---|---|
| Decay / 0 | | | | | |
| Decay / 1 | | | | | |
| Decay / 2 | | | | | |
| No decay / 0 | | | | | |

**What would change your mind.** If fewer than three decay seeds cross, the delayed-generalization claim does not hold across seeds under this budget. Report it as seed-dependent rather than extending the budget until it passes; an extension would be a new, exploratory protocol. If the control crosses, weight decay is not necessary under this split. If crossings happen but are not sustained, "first crossing" overstates what was learned: the final-checkpoint metric is the one that would mislead a reader least, and your claim should be scoped to it. Evidence that a split or label error caused the gap would override all of these.

**What this does not show.** Three seeds of a single 31-residue task do not support a claim about grokking in general, about other moduli, or about Transformers; §5's paper reference used a different architecture. A crossing step is measured on a 100-update grid, not as an exact time. Nothing here identifies *what* the network represents after crossing. That would need a representation intervention ([Chapter 20](20_inside_a_trained_transformer.md)).

<details><summary>Author's reference run [run here], x86_64 laptop CPU. Open it after you have scored your prediction.</summary>

```text
seed  decay  first train=1  first val>=.95  final val  sustained  seconds
   0      1            100           28200     0.9411         no     24.1
   1      1            100           30200     0.9064         no     24.4
   2      1            100           47400     0.9601        yes     25.3
   0      0            100            None     0.0035         no     23.6
```

All three decay seeds crossed, at steps differing by a factor of 1.68, and the control did not. Two of the three crossings were not sustained at the final checkpoint. Running the command again on the same CPU gave identical rows. Reference results on the Spark are §5's table; the complete timestamped receipts are in the report.

</details>

Analyze both accuracy and loss in each receipt's history. Did validation loss begin improving before classification crossed the threshold? For the two unsustained seeds, is the final dip a small wobble or a real reversal? Look at the last ten checkpoints rather than the last one.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** All four GPU arms use the optional Spark budget of 100,000 updates; compare these CUDA splits only with other CUDA splits. Each arm has its own receipt and figure directory. Measured output from the new reference folder (local/historical artifact omitted); 10.2037 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
seed decay first_train=1 first_val>=.95 final_val sustained last_step seconds
0 0 100 None 0.0017 no 100000 130.6
0 1 100 34000 0.9653 yes 100000 139.2
1 1 100 31900 0.9151 no 100000 178.9
2 1 100 57700 0.9965 yes 100000 157.6
```

### 🛠 Build: the artefact

Keep your receipts (`work/day0/nn3/*_grokking/result.json` and figures), `grokking_seeds.txt`, the filled table as `results.md`, and a short `limitations.md` in `work/day0/nn3/`. The note should separate first crossing from sustained accuracy and name the seed and split limits. Compare with the author's receipts in `runs/nn/nn3/`; do not copy them. A source hash binds bytes, not historical honesty. The saved `grokking.pt` files are inference snapshots, not exact-resume checkpoints: optimizer and random-generator states are not fully saved.

**Done when** this prints PASS (it fails on a fresh clone; it needs your four receipts, your scored log and your note):

```bash
test "$(ls work/day0/nn3/*_grokking/result.json 2>/dev/null | wc -l)" -ge 4 && test -s work/day0/nn3/limitations.md && grep -Eiq 'sustain' work/day0/nn3/limitations.md && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/nn3/log.md && echo "nn3 done-when: PASS"
```

### 🗣 Speak: explain it out loud

Use this two-minute skeleton: **claim**—name the finite task and local intervention; **why**—distinguish table fitting from withheld-pair prediction; **evidence**—give both crossing times and the control; **caveat**—state the exploratory extension, one-seed limit, and architecture difference from the paper. On a whiteboard, derive the Gaussian KL from log densities and the diffusion noise-MSE weight without notes. Then explain why an autoencoder interpolation is not a prior sample. Record the two-minute explanation a second time with your own three-seed table from the 🔬 block as the evidence, and make the caveat the difference between first and sustained crossing.

A measured-result abstract, in paper voice:

> We studied delayed generalization in a neural network trained on modular addition. A learned-embedding MLP was fitted to a fixed subset of ordered residue pairs, with the remaining pairs reserved for validation. Under AdamW with weight decay, training classification reached perfection well before validation exceeded the declared threshold. A shorter initial run failed to reach that threshold and was retained as an exploratory negative result. Extending the update budget produced delayed validation improvement. A matched no-decay run reached perfect training accuracy but did not reach the validation threshold. These observations support a local effect of the training procedure on withheld-pair prediction. They do not establish a universal mechanism of grokking, transfer to new moduli, or a faithful reproduction of the original Transformer experiment. Complete trajectories, source identities, and bounded runtime receipts distinguish observed behavior from the interpretation that a more general rule emerged. Further seeds and representation interventions remain necessary.

Senior-researcher questions: “Why not call this proof of learning addition?” *The finite-domain behavior does not identify the internal algorithm or establish transfer.* “What is the strongest next experiment?” *Repeat a declared seed set, then intervene on a proposed representation while preserving matched controls.*

### 📓 Act: the researcher's log

Use [the log template](../code/research/research_log_template.md) and keep the entry at `work/day0/nn3/log.md`: date and timezone; question; prediction; setup and source hash (from any receipt's `metadata`); result and raw paths; surprise; prediction score; next experiment. You have two predictions to score:

- The 🧠 prediction you made before §5, scored against §5's Spark table: *hit*, *near* (right direction, wrong timing) or *miss*. Score the original budget prediction separately from the amended run. A failed prediction followed by an informative amendment is useful research, not a reason to edit history.
- This experiment's three predictions, each scored *hit*, *near* or *miss* against the rows you measured, with the criterion written next to each.

Open questions this leaves:

- Can [Chapter 20's interventions](20_inside_a_trained_transformer.md) distinguish memorized from rule-like computation in the sustained seed and in an unsustained one?
- Would a declared larger seed set, analysed with [Chapter 49's replication practices](49_reproducing_papers.md), change the conclusion, and what spread of crossing steps would count as "robust"?
- Does the weight-decay effect survive a change of optimizer, as in [Chapter 18](18_optimization_deep_dive.md)'s comparisons, or is it specific to AdamW's decoupled decay?
- Which [DiT design choices](../paper/explainers/peebles_xie_dit_2212.09748.md) matter when replacing a two-dimensional denoiser with image-latent attention?

**Submit for critique:** render the fixed prompt with your files and paste it into Claude or Codex with [the rubric](../code/research/rubric.md) attached:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/nn3/log.md ABSTRACT=work/day0/nn3/abstract.md RESULTS=work/day0/nn3/results.md RAW=work/day0/nn3/grokking_seeds.txt > work/day0/nn3/critique_prompt.txt
```

Save the critique and your response: agree; disagree with evidence; next step. Keep the failed arm and the limitations visible.

## ✅ Check yourself

1. Does zero training error establish low population risk? *No; the data-generating law and held-out protocol are separate premises.*
2. Does the squared-loss bias–variance identity force a U-shaped width curve? *No; it decomposes risk without prescribing monotonicity of its components.*
3. Is the simplified diffusion MSE exactly the full ELBO? *No; it drops timestep weights and treats endpoint terms separately.*
4. Can a decoder reconstruct well without a useful prior sampler? *Yes; ordinary reconstruction does not match encoded latents to a chosen prior.*
5. Can one metric rank all the generators in this chapter? *No; likelihood, surrogate reconstruction, coverage, and human usefulness are different measurements.*

To run all mathematical items on CPU, use `OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn3.py --item all --out work/day0/nn3` (`--out` keeps your receipts and figures in your own directory instead of overwriting the tracked `tutorial/figures/nn/` images). To run a chapter excerpt that imports `nn3`, set `PYTHONPATH=code/nn`. The report records executed commands, source snapshots, figure inspection, numerical checks, limitations, and runtime accounting.

General population performance, broad seed robustness, and causal explanations of grokking remain **(unverified)** beyond the stated experiments.

## Sources

All URLs were opened on 2026-12-08; the phrase found on each page is recorded in the evidence file (local/historical artifact omitted). arXiv papers were checked in the PDF text behind the abstract page that is linked. A venue is given only where the paper or its arXiv record states it. The lesson's own measurements are **[run on the Spark]** results and are not sourced here.

**Primary sources**

1. S. Shalev-Shwartz and S. Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (Cambridge University Press, 2014), authors' free copy at <https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-theory-algorithms.pdf>: Lemma 4.5, Hoeffding's inequality with the bound $2\exp(-2m\epsilon^2/(b-a)^2)$ (§1); §6.3.1, threshold functions have VC dimension one (§3); chapter 26, Rademacher complexity with the $1/m$ normalization used here (§3). The inequality is from W. Hoeffding, “Probability Inequalities for Sums of Bounded Random Variables”, *Journal of the American Statistical Association* 58(301), 1963, pp. 13–30, <https://doi.org/10.1080/01621459.1963.10500830>, of which only the publisher's record was opened. Accessed 2026-12-08.
2. P. L. Bartlett and S. Mendelson, “Rademacher and Gaussian Complexities: Risk Bounds and Structural Results”, *Journal of Machine Learning Research* 3, 2002, pp. 463–482, <https://www.jmlr.org/papers/v3/bartlett02a.html> (complexity-based risk bounds; §3). Their definition takes an absolute value and a factor $2/n$; this lesson uses the $1/n$ form without the absolute value, as in source 1. Accessed 2026-12-08.
3. P. Nakkiran, G. Kaplun, Y. Bansal, T. Yang, B. Barak and I. Sutskever, “Deep Double Descent: Where Bigger Models and More Data Hurt”, arXiv, 2019, <https://arxiv.org/abs/1912.02292> (model-wise and epoch-wise double descent, sample-wise non-monotonicity; CNNs, ResNets and Transformers; §§1, 2, 4), and M. Belkin, D. Hsu, S. Ma and S. Mandal, “Reconciling modern machine learning practice and the bias-variance trade-off”, arXiv, 2018, <https://arxiv.org/abs/1812.11118> (the name “double descent” curve; §4). Accessed 2026-12-08.
4. A. Power, Y. Burda, H. Edwards, I. Babuschkin and V. Misra, “Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets”, arXiv, 2022, <https://arxiv.org/abs/2201.02177> (“generalization can happen well past the point of overfitting”; “weight decay is particularly effective”; 🧠 block and §5). Accessed 2026-12-08.
5. D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar and N. Srebro, “The Implicit Bias of Gradient Descent on Separable Data”, *Journal of Machine Learning Research* 19, 2018, pp. 1–57, <https://arxiv.org/abs/1710.10345> (convergence in direction to the max-margin solution; losses with an exponential tail; §6). Accessed 2026-12-08.
6. J. Hoffmann et al., “Training Compute-Optimal Large Language Models”, arXiv, 2022, <https://arxiv.org/abs/2203.15556> (§3.3, “Approach 3: Fitting a parametric loss function”, equation 2: $E+A/N^\alpha+B/D^\beta$; §7), and J. Kaplan et al., “Scaling Laws for Neural Language Models”, arXiv, 2020, <https://arxiv.org/abs/2001.08361> (power-law scaling with model size, data and compute; §7). Accessed 2026-12-08.
7. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, “On Calibration of Modern Neural Networks”, ICML 2017, <https://arxiv.org/abs/1706.04599> (expected calibration error, credited there to Naeini et al., 2015; temperature fitted by validation NLL, which “does not affect the model's accuracy”; §8). Accessed 2026-12-08.
8. I. J. Goodfellow, J. Shlens and C. Szegedy, “Explaining and Harnessing Adversarial Examples”, ICLR 2015, <https://arxiv.org/abs/1412.6572> (“fast gradient sign method”, $\eta=\epsilon\operatorname{sign}(\nabla_xJ)$, the linear explanation; §9). Accessed 2026-12-08.
9. K. Simonyan, A. Vedaldi and A. Zisserman, “Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps”, arXiv, 2013, <https://arxiv.org/abs/1312.6034> (class saliency maps from the gradient of a class score, and class-score maximization; §10). The lesson does not name this paper; it is the origin of both techniques in §10. Accessed 2026-12-08.
10. D. P. Kingma and M. Welling, “Auto-Encoding Variational Bayes”, arXiv, 2013, <https://arxiv.org/abs/1312.6114> (§2.4 the reparameterization trick; Appendix B the closed-form Gaussian KL term; §13). Accessed 2026-12-08.
11. I. J. Goodfellow et al., “Generative Adversarial Networks”, arXiv, 2014, <https://arxiv.org/abs/1406.2661> (the minimax value function; the optimal discriminator $p_{\rm data}/(p_{\rm data}+p_g)$; $C(G)=-\log4+2\,\mathrm{JSD}$; training $G$ to maximize $\log D(G(z))$; §14), and A. Radford, L. Metz and S. Chintala, “Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks”, arXiv, 2015, <https://arxiv.org/abs/1511.06434> (the DCGAN architecture; §14). Accessed 2026-12-08.
12. J. Ho, A. Jain and P. Abbeel, “Denoising Diffusion Probabilistic Models”, NeurIPS 2020, <https://arxiv.org/abs/2006.11239>, HTML at <https://arxiv.org/html/2006.11239v2> (equations 6 and 7, the posterior mean and variance; equation 12, the timestep weight; equation 14, the simple loss with $t$ uniform; Appendix A; §15). Accessed 2026-12-08.
13. D. J. Rezende and S. Mohamed, “Variational Inference with Normalizing Flows”, ICML 2015, <https://arxiv.org/abs/1505.05770> (a sequence of invertible maps for flexible posteriors; §16), and L. Dinh, J. Sohl-Dickstein and S. Bengio, “Density estimation using Real NVP”, ICLR 2017, <https://arxiv.org/abs/1605.08803> (coupling layers with a triangular Jacobian; §16). Accessed 2026-12-08.
14. Y. Du and I. Mordatch, “Implicit Generation and Modeling with Energy-Based Models”, NeurIPS 2019, <https://arxiv.org/abs/1903.08689> (neural energy models sampled with Langevin dynamics; §17). The arXiv record carries the earlier title “Implicit Generation and Generalization in Energy-Based Models”. Accessed 2026-12-08.
15. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and S. Hochreiter, “GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium”, NIPS 2017, <https://arxiv.org/abs/1706.08500> (introduces the Fréchet Inception Distance; equation 6; §18). The paper writes the trace term as $\operatorname{Tr}(C+C_w-2(CC_w)^{1/2})$; the symmetric form in §18 gives the same number, checked numerically on 2026-12-08. Accessed 2026-12-08.
16. M. Ranzato, S. Chopra, M. Auli and W. Zaremba, “Sequence Level Training with Recurrent Neural Networks”, ICLR 2016, <https://arxiv.org/abs/1511.06732> (“We refer to this discrepancy as exposure bias”; §19). Accessed 2026-12-08.
17. W. Peebles and S. Xie, “Scalable Diffusion Models with Transformers”, arXiv, 2022, <https://arxiv.org/abs/2212.09748> (a Transformer replaces the U-Net backbone; “an off-the-shelf pre-trained variational autoencoder”; §§11, 13). Accessed 2026-12-08.

**Secondary sources to expand with**

- M. Mohri, A. Rostamizadeh and A. Talwalkar, *Foundations of Machine Learning*, 2nd ed. (MIT Press, 2018), free at <https://cs.nyu.edu/~mohri/mlbook/>: full proofs of the Rademacher and VC bounds that §3 states without proof.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning* (MIT Press, 2016), free at <https://www.deeplearningbook.org/>: chapter 7 on regularization, chapter 20 on deep generative models.
- K. P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (MIT Press, 2023), free draft at <https://probml.github.io/pml-book/book2.html>: one notation for VAEs, GANs, flows, energy models and diffusion.
- D. P. Kingma and M. Welling, “An Introduction to Variational Autoencoders”, *Foundations and Trends in Machine Learning* 12(4), 2019, <https://arxiv.org/abs/1906.02691>: the ELBO derivation of §13 at tutorial length.
- C. Luo, “Understanding Diffusion Models: A Unified Perspective”, 2022, <https://arxiv.org/abs/2208.11970>: every step from the ELBO to the noise-prediction loss of §15.
- G. Papamakarios, E. Nalisnick, D. J. Rezende, S. Mohamed and B. Lakshminarayanan, “Normalizing Flows for Probabilistic Modeling and Inference”, *Journal of Machine Learning Research* 22(57), 2021, <https://arxiv.org/abs/1912.02762>: the survey to read after §16.
- Y. Song and D. P. Kingma, “How to Train Your Energy-Based Models”, 2021, <https://arxiv.org/abs/2101.03288>: training methods for §17 that avoid the normalizer.

**Unverified claims**

- Ky Fan's trace-maximum principle (§12): the publisher's record for K. Fan, “On a Theorem of Weyl Concerning Eigenvalues of Linear Transformations I”, *Proceedings of the National Academy of Sciences* 35(11), 1949, pp. 652–655, <https://doi.org/10.1073/pnas.35.11.652>, was opened; the theorem's statement in the paper was not read.
- Hoeffding's 1963 paper itself (§1): the statement was verified in source 1, not in the original, which is behind a paywall.
- The general theorems this lesson uses without a page-level source: the bias–variance identity (§2), minimum-norm convergence of gradient descent from zero on least squares (§6), Jensen's inequality (§13) and the change-of-variables formula for densities (§16). They are derived in the lesson or are textbook results; see the secondary sources.
- The closing sentence that broad seed robustness and causal explanations of grokking remain open is already marked **(unverified)** in the text.
- The secondary sources above were opened only far enough to confirm title, authors and year; their contents were not checked against this lesson.

Next: [Chapter 3: Neural networks from zero →](03_neural_networks_from_zero.md)
