# Classical machine learning: models, geometry, and honest experiments

> **Level:** 201–301, with research extensions; assumes elementary derivatives, vectors, probability, and Python arrays.  
> **Goal:** derive classical estimators, implement their core operations, and design a comparison whose result answers a stated prediction question.  
> **Code:** [ml1.py](../code/ml/ml1.py), [tests](../code/ml/test_ml1.py), [tabular_lab.py](../code/ml/tabular_lab.py) · notebook: [notebooks/nb00c_classical_ml.ipynb](../notebooks/nb00c_classical_ml.ipynb).  
> **Time:** several study sessions plus exercises; the code is bounded for the local x86 CPU.

## Contents

- [1. Supervised tasks, population risk, and empirical risk](#risk)
- [2. Splits, leakage, and fitting authority](#splits)
- [3. Least squares from calculus and the normal equations](#least_squares)
- [4. Projection and QR as a regression algorithm](#projection_qr)
- [5. Least squares through gradient descent](#gradient_descent)
- [6. Ridge regression and the geometry of a penalty](#ridge)
- [7. Lasso, subgradients, and sparsity](#lasso)
- [8. The bias–variance view](#bias_variance)
- [9. Logistic regression from Bernoulli likelihood](#logistic)
- [10. Generalized linear models](#glm)
- [11. Nearest neighbours and the curse of dimensionality](#knn)
- [12. Naive Bayes and a text classification lab](#naive_bayes)
- [13. Decision-tree impurity measures](#impurity)
- [14. Tree recursion and overfitting](#trees)
- [15. Bagging and random forests](#bagging)
- [16. AdaBoost from exponential loss](#adaboost)
- [17. Gradient boosting and modern tree systems](#boosting)
- [18. Support vector machines and maximum margin](#svm)
- [19. The SVM dual, kernels, and attention](#dual_kernels)
- [20. Kernels and Gaussian-process regression](#gp)
- [21. K-means and k-means++](#kmeans)
- [22. Gaussian mixtures and expectation–maximization](#em)
- [23. PCA from variance maximization and SVD](#pca)
- [24. t-SNE and UMAP on embeddings](#manifold)
- [25. Feature engineering and train-owned pipelines](#features)
- [26. Cross-validation, nested search, and one standard error](#cv)
- [27. Precision, recall, F1, ROC-AUC, and PR-AUC](#metrics)
- [28. Calibration and proper probability scores](#calibration)
- [29. Class imbalance, prevalence, and decision costs](#imbalance)
- [30. Feature importance and SHAP](#interpretability)
- [31. When classical methods beat deep learning](#classical_deep)
- [32. A complete tabular lab: linear to stacking](#lab)
- [Measurements and reproduction](#measurements-and-reproduction)
- [🔬 Do: measure the curse](#do-curse)
- [📓 Act: record and critique](#act-log)
- [Sources and prerequisite provenance](#sources-and-prerequisite-provenance)

Read this between [§0.3, kinds of learning](00_foundations_ai_ml_deep_learning.md#03-the-kinds-of-learning), [§0.6, generalization](00_foundations_ai_ml_deep_learning.md#06-generalization-knowing-versus-memorizing), and neural networks. Classical baselines help distinguish better representations from easier evaluations.

Notation: $n$ observations, $d$ features, design $X\in\mathbb R^{n\times d}$, targets $y$, coefficients $w$. An intercept is a constant offset, either separate or a ones column. Expectations use a probability law; empirical averages use observed rows.

Run `OMP_NUM_THREADS=4 .venv/bin/python code/ml/ml1.py --item ridge` from the repository root, substituting any item name. All snippets were **[run here]**. The report (local/historical artifact omitted) retains full outputs and versions. Numerical checks support examples; the text supplies proofs.

References below define ESL, ISLR, and PRML. Advanced cited results carry **[from docs]**. Most methods here do not occur in the Transformer paper; application links distinguish shared mathematics from its actual methods.

## Chapter A: the prediction contract

> **Mental model:** population → observed training rows → fitted rule → untouched future rows. The arrow from future rows back into fitting is exactly the boundary you must explain. A good score without this contract is an ambiguous number.

<a id="risk"></a>
### 1. Supervised tasks, population risk, and empirical risk

**Definition.** A supervised prediction task specifies an input $X$, target $Y$, their joint law $P$, a prediction rule $g$, and a loss $\ell$; its population risk is $R(g)=\mathbb E_P[\ell(g(X),Y)]$, while empirical risk on observations $D$ is $\widehat R_D(g)=n^{-1}\sum_i\ell(g(x_i),y_i)$.

**Why it exists / intuition.** Risk defines “good.” Regression predicts numbers; classification predicts classes or their probabilities. Squared loss emphasizes large errors; classification error records wrong labels. Feature availability remains a separate task constraint.

```text
possible future outcomes --population weights--> risk
observed rows            --equal row weights--> empirical risk
```

Training loss reuses the fitting observations. Minimizing over rules can make even individually unbiased loss estimates optimistic.

**Worked example, by hand.** Adapted from [ML01, worked example 1](../prereq/research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md#worked-example-1-six-outcomes-and-an-inspectable-risk): $X$ is uniform on $0,1,2$, and $Y=1+X+E$ with independent equiprobable $E=-1,+1$. The six targets are $0,2,1,3,2,4$. The rule $g(x)=1+x$ has errors $1,-1,1,-1,1,-1$, so every squared error is one and risk is one. The constant rule $g=2$ has squared errors $4,0,1,1,0,4$; their sum is ten and risk is $10/6=5/3$. We enumerated a stipulated law; we did not estimate an unknown one.

**Theorem (squared-loss optimum).** If conditional second moments exist, $\mu(x)=\mathbb E[Y\mid X=x]$ minimizes conditional squared risk. Proof: expand $(g-Y)^2=(g-\mu)^2+(\mu-Y)^2+2(g-\mu)(\mu-Y)$. Conditional expectation kills the cross term, leaving $(g-\mu)^2+\operatorname{Var}(Y\mid x)$. The first term is nonnegative. Values on zero-probability inputs do not affect risk and need no invented conditional mean.

**In Python.** `--item risk`

```python
import numpy as np
y = np.array([0., 2., 1., 3., 2., 4.])  # (6,)
g = np.repeat([1., 2., 3.], 2)  # (6,)
print(np.mean((g-y)**2), np.mean((2-y)**2))
```

**[run here]**

```text
1.0 1.6666666666666667
```

**Common mistakes.**

- Calling empirical risk “the true error.”
- Treating a predictive coefficient as a causal effect.
- Forgetting the target units after squaring errors.

**Where you will use this.** [§42.1, the estimand](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) asks the same question for language models. The paper's §5.3 optimizer and §6 evaluation are different parts of this contract.

**Exercises.**

1. ★ State the feature, target, and loss in the finite example.
2. ★ Fit a constant to targets $0,4$. (Adapted from ML01 exercise 2.)
3. ★★ Does a repeated feature value establish leakage?
4. ★★★ Derive the risk of $g(x)=1+x+a$.

<details><summary>Solutions</summary>

1. The feature is $x$, the target is $y$, and loss is $(g(x)-y)^2$. The noise value is unavailable at prediction time.
2. The empirical objective is $[c^2+(c-4)^2]/2=(c-2)^2+4$. Its minimum occurs at $c=2$, with loss four.
3. No. Independent draws may have identical values. Shared entity identity, target access, or duplicated records across roles can cause leakage; numerical equality alone does not establish it.
4. Conditional bias is $a$ everywhere and conditional noise variance is one. By the theorem, $R=1+a^2$. Alternatively every pair contributes $[(a+1)^2+(a-1)^2]/2=1+a^2$.

</details>

A risk names the destination. The next item describes which observations may influence the route.

<a id="splits"></a>
### 2. Splits, leakage, and fitting authority

**Definition.** A train/validation/test protocol assigns disjoint observation identities to parameter fitting, model selection, and final evaluation, respectively; leakage occurs when information crosses a boundary forbidden by that declared protocol.

**Why it exists / intuition.** Validation chooses settings; test evaluates the frozen choice. “No labels used” is insufficient: means, vocabularies, projections, and imputers also learn from data.

```text
train: fit parameters + transforms
validation: choose a complete candidate
test: evaluate the frozen choice
```

[ML01's protocol](../prereq/research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md#fitting-selecting-and-testing-have-different-authority) additionally records solver policy, row identities, randomness, and the selected predictor. Our final lab adopts that separation but is a new experiment, not a replay of the prerequisite's accepted study. A temporal prediction task needs future-held-out evaluation; repeated patients, authors, or machines may require group-held-out evaluation. Randomly shuffling their rows does not create independence.

**Worked example, by hand.** Training values $0,2,4$ give mean two and population variance $(4+0+4)/3=8/3$. Transforming a later value ten gives $(10-2)/\sqrt{8/3}=2\sqrt6$. If you pool the query into fitting, the mean becomes $(0+2+4+10)/4=4$ and variance $(16+4+0+36)/4=14$. The query now becomes $6/\sqrt{14}$. You changed the rule using the observation being evaluated. This adapts the [feature pipeline's H01/H02 controls](../prereq/research/machine_learning/projects/02_feature_pipeline/TUTORIAL.md).

**In Python.** `--item splits`

```python
import numpy as np
train = np.array([0., 2., 4.])  # (3,)
query = 10.
print(round((query-train.mean())/train.std(), 6))
pooled = np.append(train, query)  # (4,)
print(round((query-pooled.mean())/pooled.std(), 6))
```

**[run here]**

```text
4.898979
1.603567
```

Transductive tasks may explicitly permit unlabeled evaluation inputs during fitting. Declare that different contract before measuring results.

**Common mistakes.**

- Scaling once before cross-validation.
- Tuning repeatedly on the test score.
- Splitting correlated records instead of independent units.

**Where you will use this.** [§42.4, contamination](42_evaluation.md#424-contamination-and-goodharts-law) extends the same boundary to benchmark design; the paper's §5.1 names its training data, while §6 scores on a separate development set (newstest2013) and test set (newstest2014).

**Exercises.**

1. ★ Which split chooses ridge strength?
2. ★★ A scaler reads all inputs but no targets. Is the usual protocol satisfied?
3. ★★ How should overlapping windows from one document be split?
4. ★★★ Derive why repeatedly choosing the smallest noisy validation loss is optimistic in expectation for equally good fixed candidates.

<details><summary>Solutions</summary>

1. Validation, or inner cross-validation confined to development data, chooses strength. Training fits coefficients for each strength; the test set assesses the frozen procedure.
2. No. Its parameters depend on evaluation inputs. Fit it separately inside each training fold and apply its saved state to that fold's validation rows.
3. Keep windows from one document together unless the actual task explicitly predicts later text within known documents. Otherwise nearly identical contexts can occur on both sides. Record the document identity and task's prediction moment.
4. Write estimates as $R+\epsilon_j$ with zero-mean errors. Pointwise, $\min_j\epsilon_j\leq\epsilon_k$ for any fixed $k$. Taking expectations gives $\mathbb E\min_j\epsilon_j\leq0$. Strict inequality requires some nontrivial differences; identical noise across candidates gives equality. Independence is unnecessary for this weak inequality.

</details>

## Chapter B: linear prediction and controlled complexity

> **Mental model:** features define a space of possible predictions; optimization selects a point in it; regularization changes which points are preferred. Numerical stability, training fit, and future risk are separate questions.

<a id="least_squares"></a>
### 3. Least squares from calculus and the normal equations

**Definition.** Ordinary least squares minimizes $L(w)=\|y-Xw\|_2^2$ over $w\in\mathbb R^d$; its stationary coefficients satisfy $X^\top Xw=X^\top y$, the normal equations.

**Why it exists / intuition.** Columns are fixed features, possibly squares or interactions. Least squares finds the closest permitted prediction vector in squared Euclidean distance.

```text
features [ones, x] --coefficients [intercept, slope]--> fitted line
```

“Linear” refers to coefficients, not raw inputs. Hold the feature coordinates fixed when differentiating.

For coordinate $w_j$, the chain rule gives $\partial L/\partial w_j=-2\sum_iX_{ij}(y_i-\sum_kX_{ik}w_k)$. Collect the derivatives to get $\nabla L=-2X^\top(y-Xw)$. Setting this vector to zero yields the normal equations. A normal equation is an identity characterizing the optimum, not advice to compute a matrix inverse.

**Worked example, by hand.** Reuse [ML02's hand fixture](../prereq/research/machine_learning/lessons/ml02_linear_regression_with_qr.md#worked-example-1-the-accepted-hand-regression-fixture): $x=(0,1,2)$, $y=(1,2,2)$, and rows of $X$ equal $(1,x_i)$. Then $X^\top X=\begin{pmatrix}3&3\\3&5\end{pmatrix}$ and $X^\top y=(5,6)^\top$. Subtract $3a+3b=5$ from $3a+5b=6$ to obtain $2b=1$. Thus $b=1/2$ and $a=7/6$. Predictions are $(7/6,5/3,13/6)$; residuals $y-Xw$ are $(-1/6,1/3,-1/6)$. Squaring and summing gives $1/6$, and dividing by three gives MSE $1/18$.

**Theorem.** Every stationary solution is a global minimum, unique when $X$ has full column rank. Proof: if $r=y-X\hat w$ and $X^\top r=0$, then $\|r-Xh\|^2=\|r\|^2+\|Xh\|^2$. The added term is nonnegative and vanishes only at $h=0$ under full rank.

**In Python.** `--item least_squares`

```python
import numpy as np
X = np.column_stack([np.ones(3), np.arange(3)])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
w = np.linalg.solve(X.T@X, X.T@y)  # (2,)
print(np.round(w, 6), round(np.mean((y-X@w)**2), 6))
```

**[run here]**

```text
[1.166667 0.5     ] 0.055556
```

**Common mistakes.**

- Dropping the intercept column inadvertently.
- Confusing SSE with MSE when setting a penalty.
- Treating a stationary training fit as evidence of generalization.

**Where you will use this.** [§20.7, probes](20_inside_a_trained_transformer.md#207-tool-5-probing) uses simple fitted predictors to interrogate representations. The paper's Eq. (2) also applies linear maps, but does not fit them by least squares.

**Exercises.**

1. ★ State the shapes of $X,w,y$ here.
2. ★★ Fit these targets using only $x$, without an intercept.
3. ★★ Give a rank-deficient design with nonunique coefficients.
4. ★★★ Prove adding features cannot increase the minimum unregularized training SSE.

<details><summary>Solutions</summary>

1. They are $(3,2)$, $(2,)$, and $(3,)$; matrix multiplication therefore produces one prediction per row.
2. The normal equation is $5b=6$, so $b=6/5$. Residuals are $(1,4/5,-2/5)$ and SSE is $1+16/25+4/25=9/5$. Removing the intercept changed the family.
3. Two identical columns identify only their coefficient sum. If both columns are ones and the fitted mean is $c$, every pair $(a,c-a)$ produces the same prediction.
4. Extend every old coefficient vector by zeros in the new coordinates. All old predictions remain feasible, so minimizing over the larger feasible set cannot produce a greater minimum. This proves nothing about test loss.

</details>

The algebra characterizes the solution. Geometry supplies a more reliable way to compute it.

<a id="projection_qr"></a>
### 4. Projection and QR as a regression algorithm

**Definition.** For full-column-rank $X=QR$ with $Q^\top Q=I$ and upper-triangular $R$, the least-squares prediction is the orthogonal projection $QQ^\top y$, and coefficients solve $Rw=Q^\top y$.

**Why it exists / intuition.** The target may lie outside the feature-column space. Orthogonal coordinates separate its representable component from the residual before solving for coefficients.

```text
          y
          | perpendicular residual
          v
feature space ------ projection QQ' y ------
```

**Theorem (projection decomposition).** $\|y-QRw\|^2=\|Q^\top y-Rw\|^2+\|(I-QQ^\top)y\|^2$. Proof: write the error as $Q(Q^\top y-Rw)+(I-QQ^\top)y$. The terms are orthogonal because $Q^\top(I-QQ^\top)=0$. Pythagoras gives the identity and makes the minimizing triangular equation explicit.

**Worked example, by hand.** For the preceding design choose $q_1=(1,1,1)/\sqrt3$ and $q_2=(-1,0,1)/\sqrt2$. Dot products give $R_{11}=\sqrt3$, $R_{12}=\sqrt3$, $R_{22}=\sqrt2$, and $R_{21}=0$. Also $Q^\top y=(5/\sqrt3,1/\sqrt2)$. The second row says $\sqrt2 b=1/\sqrt2$, hence $b=1/2$. The first says $a+b=5/3$, hence $a=7/6$. The residual dot products with ones and $x$ are both zero.

For full rank, singular values of $X^\top X$ are squared singular values of $X$: substitute $X=U\Sigma V^\top$ to obtain $V\Sigma^2V^\top$. Thus $\kappa_2(X^\top X)=\kappa_2(X)^2$. This exact theorem explains a numerical hazard of normal-equation solving; it does not imply every such solve fails. Our NumPy implementation rejects rank deficiency; a general library may use an SVD and a minimum-norm convention instead.

**In Python.** `--item projection_qr`

```python
import numpy as np
X = np.column_stack([np.ones(3), np.arange(3)])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
Q, R = np.linalg.qr(X, mode="reduced")  # (3,2), (2,2)
w = np.linalg.solve(R, Q.T@y)  # (2,)
print(np.round(w, 6), np.round(X.T@(y-X@w), 6))
```

**[run here]**

```text
[1.166667 0.5     ] [0. 0.]
```

**Common mistakes.**

- Comparing QR signs instead of checking reconstruction.
- Assuming an unpivoted triangular diagonal certifies exact rank.
- Explicitly inverting $R$ rather than solving it.

**Where you will use this.** [Math 2, Chapter C](00_math_foundations_2_linear_algebra.md#chapter-c-geometry-of-a-map) develops the matrix geometry.

**Exercises.**

1. ★ Why may two valid QR routines return different signs?
2. ★★ What happens if the feature is replaced by $1000x$?
3. ★★ Can a zero residual establish that $Q$ is orthogonal?
4. ★★★ Prove $P=QQ^\top$ is symmetric and idempotent.

<details><summary>Solutions</summary>

1. Negating a column of $Q$ and its matching row of $R$ leaves their product unchanged. Either sign convention is valid.
2. Divide the slope by the same factor and keep the intercept. Exact predictions remain unchanged; conditioning and finite-precision behavior may change.
3. No. A product may reproduce the target despite a malformed factorization. Check both $QR\approx X$ and $Q^\top Q\approx I$ separately.
4. Transposition gives $P^\top=(QQ^\top)^\top=P$. Multiplication gives $P^2=Q(Q^\top Q)Q^\top=QQ^\top=P$. Consequently applying the projection again changes nothing.

</details>

A direct solve finds the optimum at once for a small dense problem. Iterative optimization connects the same objective to neural-network training.

<a id="gradient_descent"></a>
### 5. Least squares through gradient descent

**Definition.** Gradient descent for $J(w)=\|Xw-y\|^2/(2n)$ updates $w_{t+1}=w_t-\eta X^\top(Xw_t-y)/n$, where $\eta>0$ is the step size.

**Why it exists / intuition.** Gradient descent needs predictions and feature-weighted errors, avoiding a direct factorization. The factor $1/2$ simplifies differentiation; division by $n$ keeps duplicated datasets from changing full-batch gradient scale.

```text
coefficient -> predictions -> residuals -> gradient -> next coefficient
```

**Theorem (quadratic convergence condition).** For full-rank $X$, let $H=X^\top X/n$ and $e_t=w_t-w_*$. Then $e_{t+1}=(I-\eta H)e_t$. In an eigenvector of $H$ with eigenvalue $\lambda$, the error multiplies by $1-\eta\lambda$. Hence $0<\eta<2/\lambda_{\max}$ makes every component shrink. This proof explains why a poorly conditioned problem has slow directions even when the largest-curvature direction is stable. At the boundary a component may oscillate without decaying.

**Worked example, by hand.** Take $x=(-1,0,1)$, $y=2x$, no intercept, and $w_0=0$. The gradient is $(2/3)(w-2)$. With $\eta=1/2$, the update is $w_{t+1}=(2/3)w_t+2/3$. Thus $w_1=2/3$, $w_2=10/9$, and $w_3=38/27$. The error is $w_3-2=-16/27$, and $J=(w_3-2)^2/3=256/2187$. The displayed decimal comes from execution.

**In Python.** `--item gradient_descent`

```python
import numpy as np
x = np.array([-1., 0., 1.])  # (3,)
y = 2*x  # (3,)
w = 0.
for _ in range(3):
    w -= .5*np.mean(x*(x*w-y))
print(round(w, 6), round(np.mean((x*w-y)**2)/2, 6))
```

**[run here]**

```text
1.407407 0.117055
```

The larger `--experiments` run compares QR with `LinearRegression`. Incomplete optimizer convergence adds error; early stopping becomes a regularizer only through a specified, evaluated rule.

**Common mistakes.**

- Mixing a summed gradient with a mean-loss learning rate.
- Reporting early optimization error as model inadequacy.
- Forgetting that feature units change curvature.

**Where you will use this.** [§3.7, training](03_neural_networks_from_zero.md#37-the-training-loop-memorize-this-its-universal) generalizes this loop. The paper's §5.3 uses Adam, not full-batch least-squares descent.

**Exercises.**

1. ★ Compute the initial gradient in the fixture.
2. ★★ What step size reaches the scalar optimum immediately?
3. ★★ Why can minibatch loss rise after an update?
4. ★★★ Derive the eigenvector error multiplier.

<details><summary>Solutions</summary>

1. Substitute zero into $(2/3)(w-2)$ to obtain $-4/3$; subtracting a negative gradient increases the coefficient.
2. Set $1-(2/3)\eta=0$, giving $\eta=3/2$. This cancels the only curvature mode; a multidimensional problem generally has unequal modes.
3. A minibatch gradient is computed from only some rows and need not be a descent direction for the full observed objective. Noise and an excessive step can both cause increases.
4. Subtract the optimum's zero-gradient equation from the update: $e_{t+1}=(I-\eta H)e_t$. If $e_t=cv$ and $Hv=\lambda v$, then $e_{t+1}=c(1-\eta\lambda)v$.

</details>

We can now compute a fit. We still need to decide how much freedom that fit should have.

<a id="ridge"></a>
### 6. Ridge regression and the geometry of a penalty

**Definition.** Ridge with an unpenalized intercept minimizes $\|y-Xw\|^2+\lambda\|Dw\|^2$, where $\lambda\geq0$ and $D$ selects all slope coordinates while omitting the intercept.

**Why it exists / intuition.** Redundant columns can produce unstable coefficients that cancel. Ridge trades fit for smaller slopes. Feature units determine the meaning of “small.”

```text
training fit pulls toward data; quadratic penalty pulls slopes toward zero
```

Differentiate to obtain $(X^\top X+\lambda D^\top D)\hat w=X^\top y$. **Theorem (uniqueness).** For $\lambda>0$, the minimizer is unique iff $\ker X\cap\ker D=\{0\}$. Proof: a perturbation contributes curvature $\|Xh\|^2+\lambda\|Dh\|^2$, which is positive for every nonzero $h$ exactly under that condition. With a nonempty intercept column and every slope penalized, the condition holds even when slopes are redundant. No data are needed to select zero for a train-zero penalized feature; that value expresses the penalty convention.

**Worked example, by hand.** Center the earlier input to $t=(-1,0,1)$, keeping $y=(1,2,2)$. Since $\sum t=0$, intercept $a=\bar y=5/3$. The slope equation is $(\sum t^2+\lambda)b=\sum ty$, or $(2+\lambda)b=1$. At $\lambda=1$, $b=1/3$, predictions are $(4/3,5/3,2)$, and residuals are $(-1/3,1/3,0)$. SSE is $2/9$ and penalty is $1/9$, giving total $1/3$. This is [ML04's centered fixture](../prereq/research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md#worked-example-centered-hand-ridge-every-objective-term), independently recomputed.

**In Python.** `--item ridge`

```python
import numpy as np
X = np.column_stack([np.ones(3), [-1., 0., 1.]])  # (3,2)
y = np.array([1., 2., 2.])  # (3,)
w = np.linalg.solve(X.T@X + np.diag([0., 1.]), X.T@y)  # (2,)
print(np.round(w, 6), round(np.sum((y-X@w)**2), 6))
```

**[run here]**

```text
[1.666667 0.333333] 0.222222
```

`ridge_fit` stacks $\sqrt\lambda D$ below $X$ and zeros below $y$, then solves by QR. The stacked residual norm equals ridge’s objective. Scikit-learn’s `Ridge(alpha=...)` also uses the sum-loss convention.

**Common mistakes.**

- Penalizing the intercept unintentionally.
- Transferring a penalty unchanged between sum and mean losses.
- Claiming shrinkage must improve every future prediction.

**Where you will use this.** [§20.7, probing](20_inside_a_trained_transformer.md#207-tool-5-probing) needs regularized comparisons. The paper's §5.4 discusses other regularizers; ridge is not its stated training recipe.

**Exercises.**

1. ★ What happens as $\lambda\to\infty$ in the fixture?
2. ★★ Convert sum penalty $\lambda$ to a mean-SSE objective.
3. ★★ Rescale $t$ to $st$. Which slope penalty preserves the objective?
4. ★★★ Derive ridge's singular-direction shrinkage when all coordinates are penalized.

<details><summary>Solutions</summary>

1. The slope tends to zero and the centered intercept stays $5/3$, leaving the training-mean predictor.
2. Divide the whole objective by $n$. The equivalent coefficient is $\lambda/n$, not $\lambda$.
3. The new coefficient is $b/s$, so set the new penalty strength to $s^2\lambda$. Then $s^2\lambda(b/s)^2=\lambda b^2$.
4. Write $X=U\Sigma V^\top$. Substitution into the normal equations yields $\hat w=V\operatorname{diag}(\sigma_j/(\sigma_j^2+\lambda))U^\top y$. Fitted values multiply each data direction by $\sigma_j^2/(\sigma_j^2+\lambda)$; null directions receive zero coefficient under the penalty.

</details>

A smooth penalty shrinks coefficients continuously. A corner in the penalty can set them exactly to zero.

<a id="lasso"></a>
### 7. Lasso, subgradients, and sparsity

**Definition.** Lasso minimizes $\|y-Xw\|^2/(2n)+\alpha\sum_j|w_j|$ for $\alpha\geq0$, usually with a separately fitted unpenalized intercept and scaled features.

**Why it exists / intuition.** A sparse predictor is easier to store and inspect. Lasso’s corner at zero balances a range of data gradients without moving the coefficient; ridge’s smooth penalty lacks that mechanism.

```text
ridge penalty: smooth bowl U       lasso penalty: corner V
```

A subgradient is a supporting slope. For $|w|$ it is $1$ when positive, $-1$ when negative, and $[-1,1]$ at zero. That interval can cancel the data gradient at zero; it does not establish real-world irrelevance.

**Worked example, by hand.** In an orthonormal-coordinate problem minimize $\frac12\|w-z\|^2+\alpha\|w\|_1$ with $z=(3,-0.4,0)$ and $\alpha=1$. For positive $w$, stationarity gives $w-z+1=0$; for negative $w$, $w-z-1=0$. If $|z|\leq1$, choose zero because $z$ lies in the allowed subgradient interval. Hence $w=(2,0,0)$. Squared discrepancies sum to $1+0.16=1.16$; half is $0.58$. Add penalty two to obtain $2.58$.

**Theorem (soft threshold).** The scalar minimizer is $S_\alpha(z)=\operatorname{sign}(z)\max(|z|-\alpha,0)$. The preceding positive, negative, and zero stationarity cases exhaust the real line; strict convexity of the quadratic proves uniqueness. General lasso is not solved by applying this formula to an arbitrary ordinary-least-squares vector. Coordinate descent applies a scaled version repeatedly to partial residual correlations, as `lasso_cd` does.

**In Python.** `--item lasso`

```python
import numpy as np
z = np.array([3., -.4, 0.])  # (3,)
w = np.sign(z)*np.maximum(np.abs(z)-1., 0.)  # (3,)
print(w)
print(.5*np.sum((w-z)**2)+np.abs(w).sum())
```

**[run here]**

```text
[ 2. -0.  0.]
2.58
```

**Common mistakes.**

- Calling selected variables causal drivers.
- Ignoring instability among correlated predictors.
- Comparing alpha values with different objective normalizations.

**Where you will use this.** [§20.13, interpretation limits](20_inside_a_trained_transformer.md#2013-limits-what-these-tools-do-not-tell-you) applies to sparse probes too.

**Exercises.**

1. ★ Threshold the fixture at $\alpha=0$.
2. ★★ Why is zero optimal for the second coordinate?
3. ★★ What can identical feature columns do to variable selection?
4. ★★★ Derive the coordinate-descent update for arbitrary nonzero column $X_j$.

<details><summary>Solutions</summary>

1. The threshold map becomes the identity, so $w=z$ and the squared discrepancy is zero.
2. At zero, the smooth derivative is $0-(-0.4)=0.4$. The penalty can contribute $-0.4$, an allowed subgradient, making total derivative zero.
3. They permit different coefficient allocations with identical predictions and sometimes identical penalties. A selected column need not be uniquely supported by the data.
4. Hold other coordinates fixed and define $r=y-\sum_{k\ne j}X_kw_k$, $a=X_j^\top X_j/n$, and $c=X_j^\top r/n$. The coordinate objective is $aw_j^2/2-cw_j+\alpha|w_j|$ plus a constant. Its subgradient cases give $w_j=S_\alpha(c)/a$. A zero column can be set to zero.

</details>

Penalty geometry explains coefficients. Repeated-dataset reasoning explains why accepting training error can sometimes help prediction.

<a id="bias_variance"></a>
### 8. The bias–variance view

**Definition.** At fixed input $x$, the prediction bias of a learning procedure is $\mathbb E_D[\hat g_D(x)]-f(x)$ and its variance is $\mathbb E_D[(\hat g_D(x)-\mathbb E_D\hat g_D(x))^2]$, where $f(x)=\mathbb E[Y\mid x]$ and $D$ is a random training dataset.

**Why it exists / intuition.** Flexible procedures can follow accidental sample detail; constrained procedures can miss real patterns. Bias and variance describe repeated fitting, not one fit’s train–validation gap.

```text
many datasets -> many fitted predictions at one fixed input
                  center error = bias; spread = variance
```

**Theorem (squared-error decomposition).** If a fresh target has $Y=f(x)+\epsilon$, conditional mean-zero noise of variance $\sigma^2(x)$ independent of training data, and all second moments exist, then $\mathbb E_{D,Y}[(\hat g_D(x)-Y)^2]=\text{bias}^2+\text{variance}+\sigma^2(x)$. Proof: insert and subtract $m=\mathbb E_D\hat g_D(x)$. Expand $(\hat g_D-m+m-f-\epsilon)^2$. Every cross term has zero expectation by centering and independence. The remaining squared terms give the result.

**Worked example, by hand.** At a fixed input suppose two equally likely training datasets produce predictions one and three, while $f(x)=3$ and fresh-noise variance is one. Mean fitted prediction is two; squared bias is $(2-3)^2=1$. Variance is $[(1-2)^2+(3-2)^2]/2=1$. Expected test squared error is $1+1+1=3$. The spread concerns different fits, not the two possible values of the fresh target.

**In Python.** `--item bias_variance`

```python
import numpy as np
fits = np.array([1., 3.])  # (2,)
truth, noise = 3., 1.
bias2 = (fits.mean()-truth)**2
variance = np.mean((fits-fits.mean())**2)
print(bias2, variance, bias2+variance+noise)
```

**[run here]**

```text
1.0 1.0 3.0
```

For centered one-feature ridge with fixed design and correctly specified linear mean, let $S=\sum t_i^2$ and noise covariance $\sigma^2I$. Then $\hat b=(S\beta+\sum t_i\epsilon_i)/(S+\lambda)$, so its expectation is $S\beta/(S+\lambda)$ and variance is $\sigma^2S/(S+\lambda)^2$. This short calculation shows a real tradeoff under stated assumptions; it does not establish a universal monotone curve for every model, dataset, or metric. [ML04's conditional treatment](../prereq/research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md#conditional-bias-and-variance-declare-the-sampling-assumptions-first) is the depth reference.

**Common mistakes.**

- Identifying bias with an observed residual.
- Assuming classification error has this identical decomposition.
- Equating low variance with correct predictions.

**Where you will use this.** [§0.6](00_foundations_ai_ml_deep_learning.md#06-generalization-knowing-versus-memorizing) supplies the introductory picture. The paper's §5.4 regularization choices motivate the same generalization question without asserting this decomposition for translation scores.

**Exercises.**

1. ★ What if both fitted predictions equal two?
2. ★★ What if both equal three?
3. ★★ Can a single train/test split identify procedure bias exactly?
4. ★★★ Derive the displayed ridge coefficient variance.

<details><summary>Solutions</summary>

1. Variance becomes zero, squared bias remains one, and total expected squared error is two after adding noise variance one.
2. Both squared bias and variance vanish, leaving irreducible noise variance one under the stipulated information and law.
3. No. Bias averages over training datasets and depends on the unknown conditional mean. A synthetic experiment can stipulate that mean and simulate repeated datasets; a single residual cannot replace them.
4. The random part is $\sum t_i\epsilon_i/(S+\lambda)$. Its variance is $t^\top(\sigma^2I)t/(S+\lambda)^2=\sigma^2S/(S+\lambda)^2$. The covariance assumption is sufficient; normality is unnecessary.

</details>

## Chapter C: probabilities and local evidence

> **Mental model:** classification can model probabilities directly, model how each class generates observations, or borrow labels from nearby observations. Each route makes a different assumption about what can be shared between examples.

<a id="logistic"></a>
### 9. Logistic regression from Bernoulli likelihood

**Definition.** Binary logistic regression specifies $P(Y=1\mid x)=\sigma(x^\top w)$, where $\sigma(z)=1/(1+e^{-z})$, and fits $w$ by minimizing negative Bernoulli log likelihood, possibly with a penalty.

**Why it exists / intuition.** Put the line in log odds: $\log[p/(1-p)]=x^\top w$. Its inverse stays inside the probability interval. Coefficients add log odds, not probability increments.

```text
features -> linear log odds z -> sigmoid -> probability p
```

For independent binary labels, likelihood is $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$. Taking negative logs and substituting sigmoid gives mean loss $J=n^{-1}\sum_i[\log(1+e^{z_i})-y_i z_i]$. Differentiation gives $\partial J/\partial z_i=(p_i-y_i)/n$, hence $\nabla_wJ=X^\top(p-y)/n$. Use `logaddexp` to avoid overflow when computing the loss. **Theorem (convexity).** Its Hessian is $X^\top W X/n$ with diagonal $W_{ii}=p_i(1-p_i)\geq0$; every quadratic form equals $\sum_iW_{ii}(Xv)_i^2/n\geq0$. Convexity does not ensure an attained finite optimum on separable unpenalized data.

**Worked example, by hand.** Rows $(1,0),(1,2)$ have labels $0,1$. At $w=(0,0)$ both logits are zero and probabilities are one half. Each loss is $\log2$. Errors are $(1/2,-1/2)$; multiply by $X^\top$ to obtain $(0,-1)$ and divide by two to obtain gradient $(0,-1/2)$.

**In Python.** `--item logistic`

```python
import numpy as np
X = np.array([[1., 0.], [1., 2.]])  # (2,2)
y = np.array([0., 1.]); w = np.zeros(2)  # (2,), (2,)
z = X@w; p = 1/(1+np.exp(-z))  # (2,), (2,)
print(round(np.mean(np.logaddexp(0,z)-y*z), 6))
print(X.T@(p-y)/len(y))
```

**[run here]**

```text
0.693147
[ 0.  -0.5]
```

**Common mistakes.**

- Calling a probability threshold part of likelihood fitting.
- Assuming linear separability implies finite maximum-likelihood coefficients.
- Interpreting odds ratios as probability ratios.

**Where you will use this.** [§3.5, softmax](03_neural_networks_from_zero.md#35-the-output-logits--softmax--probabilities) and [§8.4, the gradient](08_math_deep_dive.md#84-softmax--cross-entropy-the-gradient-is-p-y-) generalize this result. The paper's §3.4 uses a learned output projection and softmax.

**Exercises.**

1. ★ What probability corresponds to zero log odds?
2. ★★ Express sigmoid as a two-class softmax.
3. ★★ Why does scaling a separating coefficient vector reduce unpenalized loss?
4. ★★★ Derive $\sigma'(z)$ and then the Hessian.

<details><summary>Solutions</summary>

1. Odds are one, so the two classes have equal probability.
2. Apply softmax to logits $(0,z)$. The second probability is $e^z/(1+e^z)=\sigma(z)$. Only the logit difference matters.
3. With correctly signed margins, increasing their magnitude moves each assigned true-label probability toward one. Loss approaches zero while coefficient norm diverges; no finite vector reaches probability exactly one.
4. Differentiating $(1+e^{-z})^{-1}$ gives $e^{-z}/(1+e^{-z})^2=\sigma(z)(1-\sigma(z))$. Apply the chain rule to $X^\top(p-y)/n$ to obtain $X^\top W X/n$.

</details>

Logistic regression is one member of a family that separates the response distribution from the linear predictor.

<a id="glm"></a>
### 10. Generalized linear models

**Definition.** A generalized linear model specifies an exponential-family conditional response law, a linear predictor $\eta=x^\top w$, and an invertible link $g$ satisfying $g(\mathbb E[Y\mid x])=\eta$.

**Why it exists / intuition.** A GLM combines features linearly while choosing a response law for the target’s support and noise. The link maps mean to predictor; its inverse maps back.

```text
x -> eta = x'w -> inverse link -> conditional mean
                 distribution -> noise around that mean
```

For a canonical exponential family, $\log p(y\mid\eta)=[y\eta-b(\eta)]/a(\phi)+c(y,\phi)$. Here $b$ is the log normalizer, $\phi$ a dispersion parameter, and $a,c$ known functions for the chosen family. Differentiating the normalization identity gives $\mathbb E Y=b'(\eta)$ and $\operatorname{Var}(Y)=a(\phi)b''(\eta)$ under differentiation/integration regularity. These identities and iteratively reweighted least squares are developed in PRML §§2.4, 4.3.3, 4.3.6 **[from docs]**. They describe a distributional model, not merely a transformed target.

**Worked example, by hand.** For Poisson counts, $\mu=e^\eta$ and negative log likelihood, ignoring target-only constants, is $\sum_i(e^{x_iw}-y_ix_iw)$. With $x=(1,2)$, $y=(1,3)$, and $w=0$, means are $(1,1)$. The derivative is $1(1-1)+2(1-3)=-4$. A positive step in $w$ increases both means, with the second responding faster. At $w=0.1$ the means are $e^{0.1},e^{0.2}$, printed below.

**In Python.** `--item glm`

```python
import numpy as np
x = np.array([1., 2.]); y = np.array([1., 3.])  # (2,), (2,)
w = 0.; mu = np.exp(x*w)  # (2,)
print(mu, np.sum(x*(mu-y)))
print(np.exp(x*.1))
```

**[run here]**

```text
[1. 1.] -4.0
[1.10517092 1.22140276]
```

**Common mistakes.**

- Logging a count target and calling the result Poisson regression.
- Using a Poisson variance assumption without checking dispersion.
- Forgetting an exposure offset for unequal observation durations.

**Where you will use this.** [§16.4, likelihood](16_probability_and_information_theory.md#164-maximum-likelihood-why-cross-entropy-is-the-objective) supplies the broader inference connection. The paper's output likelihood is categorical, not Poisson.

**Exercises.**

1. ★ Name the Bernoulli canonical inverse link.
2. ★★ Why is a negative predicted Poisson mean invalid?
3. ★★ Express exposure time $t$ as an offset.
4. ★★★ Derive convexity of canonical Poisson regression.

<details><summary>Solutions</summary>

1. Sigmoid: the canonical predictor is log odds.
2. A Poisson mean is also its nonnegative rate parameter; a negative value cannot define the distribution. The exponential link produces strictly positive rates.
3. If event rate is $e^{x^\top w}$ per unit exposure, expected count is $t e^{x^\top w}$. Therefore log mean is $\log t+x^\top w$; the offset has fixed coefficient one.
4. Differentiate the gradient $X^\top(\mu-y)$ to get $X^\top\operatorname{diag}(\mu)X$. Its quadratic forms are sums $\sum_i\mu_i(Xv)_i^2\geq0$, establishing convexity.

</details>

A parametric response law is not the only way to predict. We can instead ask what happened to nearby inputs.

<a id="knn"></a>
### 11. Nearest neighbours and the curse of dimensionality

**Definition.** A $k$-nearest-neighbour regressor averages targets of the $k$ training points closest to a query under a specified distance; a classifier votes or averages their class indicators.

**Why it exists / intuition.** Nearby examples supply a local model if distance reflects useful similarity. Larger $k$ smooths predictions; smaller $k$ follows detail and noise.

```text
0 ------ query 1.5 -- 2 ------------ 5
nearest pair: 0 and 2; average their targets
```

A geometric warning follows without any classifier. In a unit cube with independent uniform coordinates, an axis-aligned subcube of side $r$ has mass $r^d$. To contain fixed mass $q$, its side must be $q^{1/d}$. This approaches one as dimension grows. This theorem is just multiplication of independent coordinate probabilities; it is not a universal theorem about every learned representation or manifold.

**Worked example, by hand.** Training inputs $(0,2,5)$ have targets $(0,2,10)$. At query $1.5$, distances are $1.5,0.5,3.5$. The closest two indices are one and zero; their target average is $(2+0)/2=1$. For cube mass $q=0.1$, side length is $\sqrt{0.1}$ in dimension two and $0.1^{1/20}$ in dimension twenty. The executable check shows how much more of each coordinate must be covered.

**In Python.** `--item knn`

```python
import numpy as np
X = np.array([0., 2., 5.]); y = np.array([0., 2., 10.])  # (3,)
indices = np.argsort(np.abs(X-1.5))[:2]  # (2,)
print(indices, y[indices].mean())
print(round(.1**(1/2), 6), round(.1**(1/20), 6))
```

**[run here]**

```text
[1 0] 1.0
0.316228 0.891251
```

The measured curse experiment later holds the two informative coordinates fixed while adding independent nuisance coordinates. That isolates one distance failure mechanism. It does not demonstrate that all high-dimensional tasks are hard: irrelevant dimensions can sometimes be removed, and useful data may occupy a much smaller intrinsic space.

**Common mistakes.**

- Mixing unscaled physical units in Euclidean distance.
- Choosing $k$ on test data.
- Assuming computational nearestness guarantees semantic similarity.

**Where you will use this.** [§35.8, retrieval](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library) depends on representation geometry. The paper's Eq. (1) uses weighted similarities, not hard nearest-neighbour voting.

**Exercises.**

1. ★ Predict with $k=1$ in the fixture.
2. ★★ Why can rescaling one coordinate change neighbours?
3. ★★ What happens at $k=n$ for regression?
4. ★★★ Prove the fixed-mass cube side tends to one.

<details><summary>Solutions</summary>

1. The nearest input is two and its target is two.
2. Squared Euclidean distance adds coordinatewise squared differences. Multiplying a coordinate by $s$ multiplies its contribution by $s^2$, changing the ranking unless special symmetries hold.
3. Every query receives the training mean, so the method becomes a constant predictor.
4. For $0<q<1$, write $q^{1/d}=\exp((\log q)/d)$. The exponent tends to zero, and continuity of the exponential gives limit one. This argument assumes the uniform product-space construction used above.

</details>

Instead of comparing complete observations, naive Bayes combines simple class-specific evidence from individual features.

<a id="naive_bayes"></a>
### 12. Naive Bayes and a text classification lab

**Definition.** Naive Bayes predicts using $P(c\mid x)\propto P(c)\prod_jP(x_j\mid c)$ under conditional feature independence; multinomial text naive Bayes uses word counts and class-specific token probabilities.

**Why it exists / intuition.** Shared class-specific token counts support predictions for unseen documents. “Naive” names conditional independence, not an absence of probability theory.

```text
class prior + word evidence + word evidence -> posterior odds
```

Bayes' rule gives posterior proportional to likelihood times prior. For count vector $x$ with length $m=\sum_jx_j$, the multinomial likelihood is $m!\prod_j\theta_{cj}^{x_j}/\prod_jx_j!$. The factorial factor is common to classes for the observed document and cancels in posterior normalization. Therefore class score is $\log\pi_c+\sum_jx_j\log\theta_{cj}$. With additive smoothing $a$, estimate $\theta_{cj}=(N_{cj}+a)/(\sum_jN_{cj}+aV)$ for vocabulary size $V$. This is a Dirichlet posterior-mean estimate; do not call every smoothing convention a maximum-likelihood estimate.

**Worked example, by hand.** Two classes have token counts $(3,1)$ and $(1,3)$, equal priors, and $a=1$. Their token distributions become $(4/6,2/6)$ and $(2/6,4/6)$. Document counts $(2,1)$ give unnormalized scores $\frac12(2/3)^2(1/3)=2/27$ and $\frac12(1/3)^2(2/3)=1/27$. Dividing by their sum gives posterior $(2/3,1/3)$.

**In Python.** `--item naive_bayes`

```python
import numpy as np
counts = np.array([[3., 1.], [1., 3.]])  # (2 classes,2 words)
theta = (counts+1)/(counts.sum(axis=1, keepdims=True)+2)  # (2,2)
x = np.array([2., 1.])  # (2,)
s = np.log(.5)+np.log(theta)@x  # (2,)
p = np.exp(s-s.max()); p /= p.sum()  # (2,)
print(np.round(theta, 6)); print(np.round(p, 6))
```

**[run here]**

```text
[[0.666667 0.333333]
 [0.333333 0.666667]]
[0.666667 0.333333]
```

`text_lab` compares NumPy and `MultinomialNB` on invented phrases with train-only vocabulary. Results below demonstrate mechanics, not real spam performance.

**Common mistakes.**

- Multiplying many small probabilities instead of adding logs.
- Building vocabulary using held-out text under an inductive protocol.
- Interpreting correlated word evidence as independent confirmations.

**Where you will use this.** [§16.4](16_probability_and_information_theory.md#164-maximum-likelihood-why-cross-entropy-is-the-objective) links likelihood to loss. Unlike the paper's autoregressive target model in §3.1, this bag-of-words model ignores order.

**Exercises.**

1. ★ What does smoothing prevent?
2. ★★ What prediction does an empty count vector give?
3. ★★ Why can accurate classification coexist with poor calibration?
4. ★★★ Derive linearity of multinomial naive Bayes log posterior odds.

<details><summary>Solutions</summary>

1. A previously unseen token within a class no longer forces that class's entire likelihood to zero, provided the token belongs to the fitted vocabulary and $a>0$.
2. Every word contribution is zero, leaving the class priors. Out-of-vocabulary words ignored by the vectorizer can produce this case.
3. Dependence can make the model count the same evidence repeatedly, exaggerating probabilities while preserving the correct class ordering.
4. Subtract the two log scores: $\log[P(1\mid x)/P(0\mid x)]=\log(\pi_1/\pi_0)+\sum_jx_j\log(\theta_{1j}/\theta_{0j})$. The normalizing denominator cancels; the resulting function is affine in counts.

</details>

## Chapter D: partitions and ensembles

> **Mental model:** a tree asks a sequence of feature questions and predicts within the resulting regions. Ensembles combine many such rules, either averaging their fluctuations or sequentially correcting an objective.

<a id="impurity"></a>
### 13. Decision-tree impurity measures

**Definition.** For class proportions $p_c$ in a node, Gini impurity is $G=1-\sum_cp_c^2$ and entropy is $H=-\sum_cp_c\log_2p_c$, with $0\log0=0$; a split is scored by parent impurity minus the size-weighted child impurities.

**Why it exists / intuition.** Useful splits make labels less mixed. Weight children by size: isolating a tiny pure group may leave most observations difficult to predict.

```text
mixed parent -> feature threshold -> cleaner left / cleaner right
```

Gini has a direct interpretation: draw a label from the node distribution and independently guess from that same distribution. Agreement probability is $\sum_cp_c^2$; disagreement is Gini. Entropy instead measures average code length under ideal coding and links to likelihood. Neither quantity alone controls the complexity of a whole tree.

**Worked example, by hand.** A node with two zeros and two ones has proportions $(1/2,1/2)$. Gini is $1-1/4-1/4=1/2$. Entropy is $-2(1/2)\log_2(1/2)=1$ bit. Split into a left child containing only zeros and a right child containing only ones. Each child has Gini zero and entropy zero, so the weighted Gini reduction is $1/2$ and entropy reduction one bit.

**In Python.** `--item impurity`

```python
import numpy as np
p = np.array([.5, .5]); left = np.array([1., 0.])  # (2,)
gini = lambda v: 1-np.sum(v*v)
entropy = lambda v: -np.sum(v[v>0]*np.log2(v[v>0]))
print(gini(p), entropy(p), gini(p)-gini(left))
```

**[run here]**

```text
0.5 1.0 0.5
```

Regression trees minimize within-node squared error using mean-valued leaves. They are locally constant regressors, not little linear regressions.

**Common mistakes.**

- Averaging child impurities without child-size weights.
- Treating impurity reduction as held-out improvement.
- Taking a logarithm of zero without the limiting convention.

**Where you will use this.** [§16.5, entropy](16_probability_and_information_theory.md#165-entropy-the-average-surprise) develops information units.

**Exercises.**

1. ★ What is impurity for a pure node?
2. ★★ Why is Gini largest at balanced binary proportions?
3. ★★ Can a training split increase the best attainable leaf SSE?
4. ★★★ Prove nonnegative entropy reduction for any partition of a node.

<details><summary>Solutions</summary>

1. Gini and entropy are both zero: one class has probability one and all others zero.
2. Binary Gini is $2p(1-p)=1/2-2(p-1/2)^2$, maximized when $p=1/2$.
3. No. Both children may retain the old parent mean, reproducing the old SSE; optimizing their separate means cannot do worse.
4. Parent proportions equal the child-size-weighted average of child proportions. Entropy is concave: its coordinate second derivatives are $-1/(p_c\ln2)<0$ on positive coordinates, extended continuously to the boundary. Jensen's inequality therefore puts parent entropy at least as high as weighted child entropy.

</details>

An impurity criterion chooses one question. Recursion turns those questions into a complete model.

<a id="trees"></a>
### 14. Tree recursion and overfitting

**Definition.** A decision tree recursively partitions feature space using tests such as $x_j\leq t$, assigning each terminal region a constant class distribution or regression prediction.

**Why it exists / intuition.** A feature can matter only after an earlier condition holds: trees express interactions. Deep trees can also memorize isolated rows, so training accuracy cannot select depth.

```text
             x <= 1.5?
              /      
            yes       no
           class 0   class 1
```

The greedy algorithm considers candidate thresholds, chooses the largest impurity decrease, and repeats inside each child. Stop at a declared depth, insufficient leaf size, purity, or another criterion. Greedy means locally best at each step; it does not promise the globally best tree of a fixed size. Cost-complexity pruning considers $R(T)+\alpha|\text{leaves}(T)|$ and chooses complexity through validation; ESL Chapter 9 develops the pruning path **[from docs]**.

**Worked example, by hand.** Inputs $0,1,2,3$ have labels $0,0,1,1$. Candidate midpoint $1.5$ separates the labels perfectly, giving the preceding item's impurity reduction. A depth-one tree predicts zero at query $0.2$ and one at query $2.8$. It has a root question and two terminal leaves. No fitted scaling is needed for this one-dimensional ordering.

**In Python.** `--item trees`

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
X = np.arange(4.).reshape(-1,1); y = np.array([0,0,1,1])  # (4,1), (4,)
m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X,y)
print(m.tree_.threshold[0], m.predict([[.2], [2.8]]))
print(m.get_depth(), m.get_n_leaves())
```

**[run here]**

```text
1.5 [0 1]
1 2
```

Strictly monotone transforms preserve training order, but threshold interpolation can change new-point decisions. Missing values and ties need explicit policies.

**Common mistakes.**

- Searching depth on the same observations used for reporting.
- Assuming a greedy tree is globally optimal.
- Treating a leaf's empirical proportion as certain probability.

**Where you will use this.** [§42.4](42_evaluation.md#424-contamination-and-goodharts-law) explains selection pressure on reported scores.

**Exercises.**

1. ★ What would a depth-zero classifier predict here?
2. ★★ Why can a tree represent feature interactions?
3. ★★ Why does increasing depth usually lower training loss?
4. ★★★ Prove optimal squared-error leaf prediction is its mean.

<details><summary>Solutions</summary>

1. It has one leaf with equal class proportions. Its hard label depends on the declared tie convention; its probability distribution is balanced.
2. A later test applies only inside a region defined by earlier tests. The effect of the later feature therefore depends on earlier feature values.
3. The more complex family includes the earlier tree; retaining its leaves remains feasible. A particular greedy implementation's details need separate consideration, but the optimal feasible loss cannot increase.
4. For targets in a leaf, write $\sum_i(y_i-c)^2=\sum_i(y_i-\bar y)^2+m(c-\bar y)^2$, since centered targets sum to zero. The second term is minimized uniquely at $c=\bar y$ for a nonempty leaf.

</details>

Trees vary when a few training observations change. Averaging is one way to control that variation.

<a id="bagging"></a>
### 15. Bagging and random forests

**Definition.** Bagging averages predictors fitted to bootstrap resamples of the training data; a random forest additionally randomizes the candidate feature subset at each tree split.

**Why it exists / intuition.** Averaging cancels some fluctuations, but shared errors remain. Feature subsampling promotes diversity, potentially improving the ensemble even when individual trees weaken.

```text
training rows -> resample A -> tree A 
              -> resample B -> tree B -> average prediction
              -> resample C -> tree C /
```

**Theorem (equal-covariance average).** If $B$ predictions have variance $\sigma^2$ and every distinct pair has covariance $\rho\sigma^2$, their average has variance $\rho\sigma^2+(1-\rho)\sigma^2/B$. Proof: variance of the sum contains $B$ diagonal terms and $B(B-1)$ ordered off-diagonal terms; divide their total by $B^2$. This assumes the stated covariance structure. It is not an exact formula for every empirical random forest.

**Worked example, by hand.** Let $B=4$, $\sigma^2=4$, and $\rho=1/4$. The average variance is $1+(3/4)4/4=1.75$. Independent predictions would have variance one; perfectly correlated predictions would retain variance four. A realized collection $(1,2,3,2)$ averages to two, but that one collection does not estimate the hypothetical repeated-training variance used in the theorem.

**In Python.** `--item bagging`

```python
import numpy as np
variance, rho, B = 4., .25, 4
print(rho*variance+(1-rho)*variance/B)
pred = np.array([1., 2., 3., 2.])  # (4,)
print(pred.mean())
```

**[run here]**

```text
1.75
2.0
```

Out-of-bag predictions use trees whose bootstrap samples excluded the row. Global preprocessing can still leak that row. Reusing these scores for tuning makes them selection data.

**Common mistakes.**

- Expecting infinitely many correlated trees to eliminate variance.
- Treating feature importance as a causal decomposition.
- Sharing globally fitted preprocessing across supposedly held-out rows.

**Where you will use this.** [§42.1, uncertainty](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) also depends on correlation. The paper's §6 checkpoint averaging is a different averaging procedure, not bootstrap bagging.

**Exercises.**

1. ★ What is the theorem's limit as $B$ grows?
2. ★★ How does feature subsampling aim to help?
3. ★★ Derive the probability that a row is absent from a bootstrap sample of size $n$.
4. ★★★ Derive the variance formula without equal pairwise correlations.

<details><summary>Solutions</summary>

1. It tends to $\rho\sigma^2$, under the stipulated equal-covariance model.
2. It encourages different trees to use different splits, potentially reducing error correlation. Whether the resulting bias/variance tradeoff helps must be measured.
3. Each draw misses the row with probability $1-1/n$. Independent bootstrap draws give $(1-1/n)^n$, tending to $e^{-1}$.
4. For prediction covariance matrix $\Sigma$, averaging vector $a=\mathbf1/B$ gives variance $a^\top\Sigma a=B^{-2}\sum_{j,k}\Sigma_{jk}$. No identical variances or correlations are required.

</details>

Averaging constructs many peers. Boosting instead changes the training problem after each fitted component.

<a id="adaboost"></a>
### 16. AdaBoost from exponential loss

**Definition.** Binary AdaBoost constructs $F(x)=\sum_t\alpha_t h_t(x)$ with $y,h_t\in\{-1,+1\}$ by stagewise minimization of exponential loss $\sum_i e^{-y_iF(x_i)}$ using weighted weak classifiers.

**Why it exists / intuition.** Exponential loss increases weight on misclassified examples. This focuses learning but can also emphasize mislabeled points indefinitely.

```text
current scores -> weights -> weak classifier -> weighted correction
```

Let normalized weights be proportional to $e^{-y_iF(x_i)}$ and let weighted error be $\epsilon=\sum_{h_i\ne y_i}w_i$. Adding $\alpha h$ multiplies loss by $Z(\alpha)=(1-\epsilon)e^{-\alpha}+\epsilon e^\alpha$. Differentiate: $Z'=-(1-\epsilon)e^{-\alpha}+\epsilon e^\alpha$. For $0<\epsilon<1$, stationarity yields $e^{2\alpha}=(1-\epsilon)/\epsilon$, so $\alpha=\frac12\log[(1-\epsilon)/\epsilon]$. The positive second derivative proves this is the minimum. At zero error the ideal coefficient diverges; implementations need a stopping convention.

**Worked example, by hand.** Four examples initially have weight $1/4$. One is misclassified, so $\epsilon=1/4$ and $\alpha=\frac12\log3$. Correct weights multiply by $1/\sqrt3$ and the incorrect one by $\sqrt3$. The normalization is $3/(4\sqrt3)+\sqrt3/4=\sqrt3/2$. Each correct example therefore has new weight $1/6$, and the incorrect example weight $1/2$.

**In Python.** `--item adaboost`

```python
import numpy as np
y = np.array([1., 1., -1., -1.]); h = np.array([1., 1., -1., 1.])  # (4,)
w = np.full(4, .25); error = w[y != h].sum()  # (4,)
a = .5*np.log((1-error)/error)
w *= np.exp(-a*y*h); w /= w.sum()
print(round(a, 6), np.round(w, 6))
```

**[run here]**

```text
0.549306 [0.166667 0.166667 0.166667 0.5     ]
```

**Common mistakes.**

- Using labels zero and one in a formula derived for signs.
- Forgetting to normalize the weights.
- Assuming every weak learner has error below one half.

**Where you will use this.** [§3.6, loss](03_neural_networks_from_zero.md#36-measuring-wrongness-the-loss) highlights how an objective determines gradients and emphasis.

**Exercises.**

1. ★ What coefficient results from error one half?
2. ★★ What if error exceeds one half?
3. ★★ Why can mislabeled points receive large weights?
4. ★★★ Derive the optimal loss multiplier.

<details><summary>Solutions</summary>

1. The log ratio is zero, so the learner adds nothing.
2. The coefficient becomes negative. In a binary class closed under sign reversal, flip the learner to obtain error below one half; otherwise the weak-learning assumption failed.
3. If the ensemble repeatedly predicts against their labels, their margins stay negative and exponential weighting grows. Boosting has no automatic way to distinguish mislabeled data from recoverable mistakes.
4. At the optimum $e^\alpha=\sqrt{(1-\epsilon)/\epsilon}$. Substitute in $Z$ to obtain two identical terms $\sqrt{\epsilon(1-\epsilon)}$, hence $Z_*=2\sqrt{\epsilon(1-\epsilon)}<1$ when $0<\epsilon<1/2$.

</details>

The exponential objective has a particularly simple reweighting rule. Gradient boosting generalizes the stagewise idea to other differentiable losses.

<a id="boosting"></a>
### 17. Gradient boosting and modern tree systems

**Definition.** Gradient boosting adds a weak function $h_t$ approximating the negative loss gradient at the training predictions, then updates $F_t=F_{t-1}+\nu\gamma_t h_t$, with shrinkage $\nu$ and optional line-search coefficient $\gamma_t$.

**Why it exists / intuition.** The loss gradient tells each training prediction where to move. A fitted tree approximates those movements with a function applicable to new inputs.

```text
current predictions -> negative gradients -> fit tree -> add small correction
```

For half squared loss, the negative derivative is $y_i-F(x_i)$, the residual. For logistic loss in logit coordinates, it is $y_i-p_i$. Calling both “residuals” is convenient but must not erase their different coordinates. Fitting a tree to these values restricts descent to the tree function class; it is not arbitrary movement in all possible functions.

**Worked example, by hand.** Targets $(0,2,4)$ have initial mean prediction $(2,2,2)$. Negative gradients are $(-2,0,2)$. A stump isolates the first row and groups the other two, fitting leaf values $-2$ and $(0+2)/2=1$. With shrinkage $1/2$, new predictions are $(1,2.5,2.5)$. Old SSE is eight; new SSE is $1+0.25+2.25=3.5$. Divide by three to compare MSE.

**In Python.** `--item boosting`

```python
import numpy as np
y = np.array([0., 2., 4.]); F = np.full(3, 2.)  # (3,)
r = y-F  # (3,)
h = np.array([-2., 1., 1.])  # (3,)
updated = F+.5*h  # (3,)
print(r, updated)
print(round(np.mean((y-F)**2),6), round(np.mean((y-updated)**2),6))
```

**[run here]**

```text
[-2.  0.  2.] [1.  2.5 2.5]
2.666667 1.166667
```

**[from docs]** XGBoost's second-order approximation groups gradients $G$ and Hessians $H$ in each leaf; minimizing $Gw+\frac12(H+\lambda)w^2$ gives $w=-G/(H+\lambda)$. Its objective also penalizes tree complexity. [XGBoost's derivation](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) distinguishes this from merely fitting residual means. LightGBM uses histogram-based split search and leaf-wise growth; leaf/depth constraints matter for complexity. [LightGBM features](https://lightgbm.readthedocs.io/en/stable/Features.html). Our measured lab uses scikit-learn histogram boosting, not either external package.

**Common mistakes.**

- Adding probability corrections when the model stores logits.
- Treating more boosting rounds as harmless.
- Attributing scikit-learn timing to XGBoost or LightGBM.

**Where you will use this.** [§3.7](03_neural_networks_from_zero.md#37-the-training-loop-memorize-this-its-universal) is the parameter-space analogue.

**Exercises.**

1. ★ What are squared-loss pseudo-residuals?
2. ★★ Why does shrinkage require joint tuning with rounds?
3. ★★ What is $h$ in a constant leaf?
4. ★★★ Derive the second-order leaf optimum and its existence condition.

<details><summary>Solutions</summary>

1. For half squared loss they are $y-F$; omitting the half doubles them.
2. Each update becomes smaller, so more rounds may be required to reach the same fit. Fixing rounds while changing shrinkage compares different optimization progress and complexity.
3. For least-squares fitting to pseudo-residuals, it is their mean within that leaf, by the leaf-mean theorem.
4. Differentiate $Gw+(H+\lambda)w^2/2$ to get $G+(H+\lambda)w$. A unique finite minimum is $-G/(H+\lambda)$ when $H+\lambda>0$. Zero curvature needs separate handling; negative curvature would not give a minimum.

</details>

## Chapter E: margins, kernels, and uncertainty

> **Mental model:** a margin asks how safely classes are separated; a kernel specifies which inputs should interact; a Gaussian process turns a kernel into a prior over functions. These are related tools with different output meanings.

<a id="svm"></a>
### 18. Support vector machines and maximum margin

**Definition.** A hard-margin linear SVM minimizes $\frac12\|w\|^2$ subject to $y_i(w^\top x_i+b)\geq1$ for sign labels $y_i\in\{-1,+1\}$; a soft-margin SVM allows violations penalized by hinge loss.

**Why it exists / intuition.** Among separating boundaries, maximize nearest-example clearance. Scaling $w,b$ leaves the boundary unchanged, so fix a score normalization before minimizing norm.

```text
negative class | margin plane | decision plane | margin plane | positive class
```

The distance between parallel planes $w^\top x+b=-1$ and $+1$ is $2/\|w\|$: moving a distance $t$ along unit normal $w/\|w\|$ changes the score by $t\|w\|$. Fixing the closest functional margin at one therefore converts maximum width into minimum norm. If classes overlap, minimize $\frac12\|w\|^2+C\sum_i\max(0,1-y_if_i)$ instead. Larger $C$ charges more for violations; it is not the same convention as a larger ridge strength.

**Worked example, by hand.** Inputs $(-2,-1,1,2)$ have sign labels. At $w=1,b=0$, signed scores are $(2,1,1,2)$, all feasible. The points at $-1,+1$ impose $w-b\geq1$ and $w+b\geq1$. Adding gives $w\geq1$, so the minimum norm is achieved at $w=1,b=0$. Margin width is two and objective one half. The closest points are support vectors.

**In Python.** `--item svm`

```python
import numpy as np
x = np.array([-2., -1., 1., 2.]); y = np.sign(x)  # (4,)
w, b = 1., 0.
print(y*(w*x+b))
print(2/abs(w), .5*w*w)
```

**[run here]**

```text
[2. 1. 1. 2.]
2.0 0.5
```

**Common mistakes.**

- Confusing functional score with geometric distance.
- Forgetting that feature scaling changes the margin geometry.
- Calling SVM scores calibrated probabilities.

**Where you will use this.** [§20.7, probes](20_inside_a_trained_transformer.md#207-tool-5-probing) can use margin classifiers.

**Exercises.**

1. ★ Which fixture points are on the margin?
2. ★★ What does increasing $C$ emphasize?
3. ★★ What breaks if the hard-margin data are inseparable?
4. ★★★ Derive the soft-margin hinge formulation from slack variables.

<details><summary>Solutions</summary>

1. Inputs $-1$ and $+1$ have signed score exactly one. The other two have greater clearance.
2. Violations of the desired margin become more expensive relative to coefficient norm. It can fit training labels more aggressively.
3. No feasible $(w,b)$ satisfies all constraints. A soft margin, new features, or a different task formulation is required.
4. Start with constraints $y_if_i\geq1-\xi_i$ and $\xi_i\geq0$, penalizing $C\sum_i\xi_i$. For fixed scores the smallest feasible slack is $\max(0,1-y_if_i)$. Substitution eliminates slack and yields hinge loss exactly.

</details>

The margin problem becomes nonlinear without explicitly constructing a huge feature vector when its dual uses only inner products.

<a id="dual_kernels"></a>
### 19. The SVM dual, kernels, and attention

**Definition.** A positive-semidefinite kernel $k$ is a symmetric function whose finite Gram matrices satisfy $a^\top Ka\geq0$; kernel SVMs replace feature inner products in the dual by $K_{ij}=k(x_i,x_j)$.

**Why it exists / intuition.** Compute feature-space inner products without storing coordinates. Every PSD kernel has such a feature map (Moore–Aronszajn; ESL §5.8) **[from docs]**. Arbitrary similarity matrices need not satisfy the PSD condition required here.

```text
explicit route: x -> phi(x) -> dot product
kernel route:  (x,z) -> k(x,z) = phi(x)'phi(z)
```

The hard-margin Lagrangian is $\frac12\|w\|^2+\sum_i\alpha_i[1-y_i(w^\top x_i+b)]$. Minimizing over $w,b$ gives $w=\sum_i\alpha_i y_i x_i$ and $\sum_i\alpha_i y_i=0$. Substitution yields dual maximization $\sum_i\alpha_i-\frac12\sum_{ij}\alpha_i\alpha_jy_iy_jK_{ij}$ with $\alpha_i\geq0$. Soft margins add $\alpha_i\leq C$. Strong duality for a feasible convex SVM follows from the standard convex duality conditions; see ESL Chapter 12 **[from docs]**.

**Worked example, by hand.** For support inputs $(-1,+1)$ and matching sign labels, take $\alpha=(1/2,1/2)$. The equality constraint is $-1/2+1/2=0$, and $w=1$. The dual value is $1-1/2=1/2$, agreeing with the primal. Separately, attention-like scores $(0,\log3)$ normalize to weights $(1/4,3/4)$; values $(2,6)$ average to five.

**In Python.** `--item dual_kernels`

```python
import numpy as np
x = np.array([-1., 1.]); y = np.array([-1., 1.])  # (2,)
a = np.array([.5, .5]); K = np.outer(x,x)  # (2,), (2,2)
print(a.sum()-.5*(a*y)@K@(a*y), np.dot(a,y))
s = np.array([0., np.log(3.)]); weights = np.exp(s)/np.exp(s).sum()  # (2,)
print(weights, weights@np.array([2., 6.]))
```

**[run here]**

```text
0.5 0.0
[0.25 0.75] 5.000000000000001
```

Attention Eq. (1) is normalized kernel smoothing with positive weights $\exp(q^\top k/\sqrt{d_k})$. Different learned query/key maps and causal masks do not necessarily produce a symmetric PSD Gram matrix over tokens. The smoothing analogy therefore does not make attention an SVM. See [§8.9](08_math_deep_dive.md#89-attention-as-kernel-smoothing-and-as-message-passing) and Choromanski et al., [*Rethinking Attention with Performers*](https://arxiv.org/abs/2009.14794), **[from docs]**.

**Common mistakes.**

- Equating positive entries with positive semidefiniteness.
- Dropping the dual equality constraint.
- Calling attention weights posterior class probabilities.

**Where you will use this.** The explicit paper connection is §3.2.1, Eq. (1); the kernel interpretation is subsequent analysis.

**Exercises.**

1. ★ State the soft-margin dual box constraint.
2. ★★ Why can kernel matrices be expensive?
3. ★★ Is a nonsymmetric attention matrix a covariance matrix?
4. ★★★ Prove an inner-product Gram matrix is PSD.

<details><summary>Solutions</summary>

1. Every multiplier lies between zero and $C$, inclusive, alongside the label-weighted sum constraint.
2. A dense training Gram matrix has an entry for every pair, requiring quadratic storage in the number of examples.
3. No. A real covariance matrix is symmetric. Attention normalization and distinct query/key maps generally violate that condition.
4. For $K_{ij}=\phi(x_i)^\top\phi(x_j)$, $a^\top Ka=\|\sum_i a_i\phi(x_i)\|^2\geq0$. This proves the finite-matrix requirement directly.

</details>

A kernel can describe prior covariance instead of margin geometry. Then predictions naturally include uncertainty.

<a id="gp"></a>
### 20. Kernels and Gaussian-process regression

**Definition.** A Gaussian process is a collection of random function values whose every finite subset has a joint Gaussian distribution, specified by a mean function $m$ and covariance kernel $k$.

**Why it exists / intuition.** A kernel models correlated function values. Data update the prior; posterior variance depends on the assumed covariance and noise, not just the observations.

```text
prior functions + noisy observations -> posterior mean and uncertainty band
```

For zero prior mean, Gaussian noise variance $\sigma_n^2$, and one query, the derivation can be read in these ten lines:

$$
\begin{aligned}
1.&\quad f\sim N(0,K),\\
2.&\quad y=f+\epsilon,\quad\epsilon\sim N(0,\sigma_n^2I),\\
3.&\quad C=K+\sigma_n^2I,\\
4.&\quad \operatorname{Cov}(y)=C,\\
5.&\quad \operatorname{Cov}(y,f_*)=k_*,\\
6.&\quad \operatorname{Var}(f_*)=k_{**},\\
7.&\quad u=f_*-k_*^\top C^{-1}y,\\
8.&\quad \operatorname{Cov}(u,y)=k_*^\top-k_*^\top C^{-1}C=0,\\
9.&\quad \operatorname{Var}(u)=k_{**}-k_*^\top C^{-1}k_*,\\
10.&\quad f_*\mid y\sim N(k_*^\top C^{-1}y,\operatorname{Var}(u)).
\end{aligned}
$$

The final step uses the theorem that jointly Gaussian uncorrelated variables are independent. Proof: their joint Gaussian characteristic function has a block-diagonal covariance, so its exponential factors into the two marginal characteristic functions. Positive observation noise makes $C$ invertible. Compute solves, not explicit inverses. See Rasmussen and Williams, [*Gaussian Processes for Machine Learning*, Chapter 2](https://www.gaussianprocess.org/gpml/chapters/RW2.pdf), for the full treatment.

**Worked example, by hand.** One training value is two, prior variance one, observation noise variance $1/4$, and query covariance $1/2$. Then $C=5/4$, posterior mean $(1/2)(4/5)2=4/5$, and latent variance $1-(1/2)^2(4/5)=4/5$. A new noisy observation has variance $4/5+1/4=21/20$.

**In Python.** `--item gp`

```python
import numpy as np
K = np.array([[1.]]); k = np.array([.5]); y = np.array([2.])  # (1,1), (1,), (1,)
C = K+.25*np.eye(1)  # (1,1)
mean = k@np.linalg.solve(C,y)
variance = 1-k@np.linalg.solve(C,k)
print(mean, variance, variance+.25)
```

**[run here]**

```text
0.8 0.8 1.05
```

**Common mistakes.**

- Confusing latent-function uncertainty with noisy-observation uncertainty.
- Treating a fitted kernel as known without qualification.
- Forgetting cubic dense factorization cost.

**Where you will use this.** [§42.7, calibration](42_evaluation.md#427-calibration-refusal-and-safety-checks) asks whether stated uncertainty is trustworthy.

**Exercises.**

1. ★ What if query covariance is zero?
2. ★★ Why does observation variance add noise?
3. ★★ What happens far from data under a decaying covariance kernel?
4. ★★★ Prove posterior latent variance cannot exceed prior variance.

<details><summary>Solutions</summary>

1. Posterior mean stays at the zero prior mean and variance stays at the query's prior variance.
2. A fresh observation equals latent function plus independent noise, so variances add.
3. Cross-covariances tend toward zero; the prediction returns toward the prior mean and variance. This behavior depends on the kernel, not merely on Euclidean distance.
4. Positive-definite $C$ has positive-definite inverse, so $k_*^\top C^{-1}k_*\geq0$. Subtracting this from $k_{**}$ cannot increase variance. Nonnegativity of the remainder follows because it is the variance of $u$ above.

</details>

## Chapter F: structure without labels

> **Mental model:** clustering chooses groups under an objective; dimensionality reduction chooses coordinates under a preservation rule. Neither automatically discovers the true semantic categories. Inspect original-space evidence before interpreting a picture.

<a id="kmeans"></a>
### 21. K-means and k-means++

**Definition.** K-means minimizes $J(z,\mu)=\sum_i\|x_i-\mu_{z_i}\|^2$ over cluster assignments $z_i\in\{1,\ldots,K\}$ and centers $\mu_k$ by alternating nearest-center assignment and within-cluster mean updates.

**Why it exists / intuition.** Centers compress the observations. Nearest-center assignment and mean updates improve the same squared-distance objective.

```text
points -> nearest centers -> assignments -> recompute means -> repeat
```

**Theorem (descent).** Each exact alternating step cannot increase $J$. With centers fixed, every assignment independently picks the smallest squared distance. With assignments fixed, completing the square around each cluster mean proves its optimality. This establishes monotonic objective values, not a globally optimal partition. Empty clusters require a policy; our NumPy version retains their old centers.

K-means++ chooses an initial point at random and subsequent centers with probability proportional to squared distance from the nearest existing center. It spreads seeds across uncovered regions. The expected approximation guarantee under its precise sampling scheme is a theorem of Arthur and Vassilvitskii, [*k-means++: The Advantages of Careful Seeding*](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf), **[from docs]**. It does not guarantee the best run on every dataset; multiple restarts remain useful.

**Worked example, by hand.** Points $(0,2,8,10)$ start with centers $(0,8)$. Nearest assignments group $(0,2)$ and $(8,10)$. Old SSE is $0+4+0+4=8$. New means are one and nine; new squared deviations are all one, so SSE becomes four. Reassignment leaves these groups unchanged.

**In Python.** `--item kmeans`

```python
import numpy as np
x = np.array([0., 2., 8., 10.]); centers = np.array([0., 8.])  # (4,), (2,)
z = np.argmin((x[:,None]-centers)**2, axis=1)  # (4,)
new = np.array([x[z==j].mean() for j in range(2)])  # (2,)
print(z, new)
print(np.sum((x-centers[z])**2), np.sum((x-new[z])**2))
```

**[run here]**

```text
[0 0 1 1] [1. 9.]
8.0 4.0
```

The embedding experiment fixes PCA geometry and cluster count; silhouette measures geometric separation, not semantic truth.

**Common mistakes.**

- Choosing cluster count from a pleasing plot alone.
- Ignoring scale or normalization.
- Comparing cluster label numbers across runs as if labels had intrinsic meaning.

**Where you will use this.** [§35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library) supplies retrieval embeddings.

**Exercises.**

1. ★ What is the final fixture SSE?
2. ★★ Why can two runs disagree?
3. ★★ What does an empty cluster mean for its mean update?
4. ★★★ Prove the cluster mean minimizes within-cluster SSE.

<details><summary>Solutions</summary>

1. Four, from four unit squared deviations.
2. Initialization changes the alternating path, and the nonconvex joint problem has different local solutions. Permuted labels can also describe identical partitions.
3. There is no observed mean. Retain, reseed, or remove it according to a documented algorithm; silently dividing by zero is not an update.
4. For a nonempty cluster, $\sum_i\|x_i-\mu\|^2=\sum_i\|x_i-\bar x\|^2+m\|\mu-\bar x\|^2$. Centered vectors sum to zero, eliminating cross terms. The second term is minimized at the mean.

</details>

Hard assignments hide uncertainty near cluster boundaries. Mixture models replace them with fractional membership.

<a id="em"></a>
### 22. Gaussian mixtures and expectation–maximization

**Definition.** A Gaussian mixture has density $p(x)=\sum_k\pi_kN(x\mid\mu_k,\Sigma_k)$ with nonnegative weights summing to one; EM alternates posterior responsibilities and maximization of the expected complete-data log likelihood.

**Why it exists / intuition.** A point between two groups need not be committed permanently to one. Responsibilities $r_{ik}$ represent the model's posterior probability of component $k$ for observation $i$.

```text
current components -> soft assignments r -> weighted means/covariances
```

The E step is Bayes' rule: $r_{ik}=\pi_kN(x_i\mid\mu_k,\Sigma_k)/\sum_j\pi_jN(x_i\mid\mu_j,\Sigma_j)$. Define $N_k=\sum_i r_{ik}$. Maximizing the weighted log likelihood gives $\pi_k=N_k/n$, $\mu_k=\sum_i r_{ik}x_i/N_k$, and $\Sigma_k=\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top/N_k$. These are covariance maximum-likelihood updates, not unbiased sample covariance estimates.

**Theorem (EM ascent).** Exact E and M steps do not decrease observed log likelihood. For any responsibility law $q$, $\log p_\theta(x)=\mathcal L(q,\theta)+\mathrm{KL}(q\|p_\theta(z\mid x))$. The E step makes KL zero; the M step does not decrease $\mathcal L$; the new likelihood is at least its bound (PRML §9.4 **[from docs]**). Nonnegative KL follows from Jensen's inequality, or [§16.6](16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor). No global maximum guarantee follows; unrestricted mixture likelihood can diverge as a covariance collapses.

**Worked example, by hand.** Points zero and two, equal weights, means zero and two, and unit variances give density ratios $1:e^{-2}$ for the first point, reversed for the second. Its first responsibility is $1/(1+e^{-2})$. Each component has total responsibility one. Updated means are $2e^{-2}/(1+e^{-2})$ and $2/(1+e^{-2})$. The snippet checks the E step and mean part of the M step only.

**In Python.** `--item em`

```python
import numpy as np
x = np.array([0., 2.]); mu = np.array([0., 2.])  # (2,), (2,)
r = np.exp(-.5*(x[:,None]-mu)**2)  # (2,2)
r /= r.sum(axis=1, keepdims=True)
new_mu = (r.T@x)/r.sum(axis=0)  # (2,)
print(np.round(r,6)); print(np.round(new_mu,6))
```

**[run here]**

```text
[[0.880797 0.119203]
 [0.119203 0.880797]]
[0.238406 1.761594]
```

**Common mistakes.**

- Treating soft memberships as verified semantic probabilities.
- Letting covariance eigenvalues collapse unchecked.
- Expecting monotonicity after arbitrary approximate or regularized updates.

**Where you will use this.** [§35.2, mixture of experts](35_reasoning_agents_rag_moe.md#352-mixture-of-experts-the-ffn-as-a-memory-you-can-enlarge-for-free) uses a different kind of mixture; a router is not automatically EM. Neither is part of the original paper's Eq. (2).

**Exercises.**

1. ★ Why do responsibilities sum to one?
2. ★★ What do mixture weights estimate in the M step?
3. ★★ Why use diagonal covariance in a small high-dimensional sample?
4. ★★★ Derive the weighted-mean update.

<details><summary>Solutions</summary>

1. Each numerator is one summand of the denominator, which normalizes over components for that observation.
2. They become the fraction of total expected membership assigned to each component, $N_k/n$.
3. It reduces covariance parameters and avoids estimating every coordinate correlation from few observations, at the cost of conditional independence in the chosen coordinates.
4. Holding covariance fixed, differentiate the weighted Gaussian quadratic with respect to $\mu_k$: $\sum_i r_{ik}\Sigma_k^{-1}(x_i-\mu_k)=0$. Multiply by $\Sigma_k$ and rearrange to get $N_k\mu_k=\sum_i r_{ik}x_i$, assuming $N_k>0$.

</details>

We have grouped vectors. We next choose a lower-dimensional coordinate system in which their variation can be studied.

<a id="pca"></a>
### 23. PCA from variance maximization and SVD

**Definition.** For centered data matrix $X$, the first principal component is a unit vector maximizing $\|Xv\|^2/n$; subsequent components maximize the same projected variance subject to orthogonality to earlier components.

**Why it exists / intuition.** PCA rotates redundant coordinates into variance-ordered directions. Retaining large input variation need not retain label information.

```text
elongated point cloud -> rotate to long axis -> optionally discard short axis
```

**Theorem.** A maximizing vector is a leading eigenvector of $C=X^\top X/n$. Proof: let $C=V\Lambda V^\top$ and write unit $v=Va$. The objective is $\sum_j\lambda_ja_j^2\leq\lambda_{\max}\sum_ja_j^2=\lambda_{\max}$, with equality in a leading eigenspace. Orthogonality restricts later choices to the remaining eigenspaces. If $X=U\Sigma V^\top$, the same $V$ supplies principal directions and variances are $\sigma_j^2/n$. Denominator $n-1$ changes the variance scale but not directions.

**Worked example, by hand.** Centered rows $(-1,-1),(0,0),(1,1)$ give covariance $\frac13\begin{pmatrix}2&2\\2&2\end{pmatrix}$. Unit direction $(1,1)/\sqrt2$ has eigenvalue $4/3$; perpendicular direction $(1,-1)/\sqrt2$ has eigenvalue zero. Scores are $(-\sqrt2,0,\sqrt2)$. The nonzero singular value is two. Keeping the first direction reconstructs every row exactly.

**In Python.** `--item pca`

```python
import numpy as np
X = np.array([[-1., -1.], [0., 0.], [1., 1.]])  # (3,2), centered
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(np.round(s,6), np.round(s*s/len(X),6))
print(round(np.sum((X-(X@Vt[:1].T)@Vt[:1])**2),6))
```

**[run here]**

```text
[2. 0.] [1.333333 0.      ]
0.0
```

Projection minimizes squared reconstruction error among orthonormal subspaces of the chosen dimension: total squared norm splits into retained and discarded orthogonal parts, so maximizing retained variance minimizes discarded norm. For broader SVD approximation results, follow [Math 2, Chapter C](00_math_foundations_2_linear_algebra.md#chapter-c-geometry-of-a-map), rather than relearning its matrix machinery here. In supervised pipelines fit PCA inside each training fold.

**Common mistakes.**

- Forgetting centering or training-only fitting.
- Reading high variance as high label information.
- Comparing component signs as if uniquely determined.

**Where you will use this.** [§20.2, residual vectors](20_inside_a_trained_transformer.md#202-setup-getting-attention-weights-and-the-residual-stream-out-of-gpt-2) produces suitable representation matrices.

**Exercises.**

1. ★ What is the fixture's discarded variance?
2. ★★ Why can changing units rotate principal components?
3. ★★ What does a repeated leading eigenvalue imply?
4. ★★★ Prove retained plus discarded squared norm equals total norm.

<details><summary>Solutions</summary>

1. Zero: all observations lie on the retained line.
2. Scaling changes $X^\top X$ and therefore its eigenvectors. Standardization asks a different geometric question from raw-unit PCA.
3. Any orthonormal basis of that eigenspace is valid; a single component direction is not identifiable within it.
4. With orthogonal projector $P$, write $X=XP+X(I-P)$. The Frobenius inner product of the terms is zero because $P(I-P)=0$. Expanding the squared Frobenius norm gives the claimed sum.

</details>

A linear view is easy to interpret, but it can miss nonlinear neighbourhood structure. Nonlinear plots trade that simplicity for other preservation rules.

<a id="manifold"></a>
### 24. t-SNE and UMAP on embeddings

**Definition.** t-SNE optimizes a low-dimensional embedding to match high-dimensional neighbour probabilities using KL divergence; UMAP builds a weighted neighbourhood graph and optimizes a low-dimensional fuzzy-set representation of that graph.

**Why it exists / intuition.** Nonlinear layouts emphasize neighbourhoods that a plane may distort. A separated island is exploratory evidence, not a semantic-class test.

```text
high-dimensional neighbours -> weighted relations -> low-dimensional layout
```

**[from docs]** t-SNE uses heavy-tailed low-dimensional affinities, with perplexity controlling the effective neighbourhood scale. Its objective and initialization can yield different layouts. [Scikit-learn's manifold guide](https://scikit-learn.org/stable/modules/manifold.html#t-sne). UMAP's neighbour count and minimum-distance settings control aspects of local/global structure and packing. [UMAP's mathematical explanation](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html). Neither method promises preservation of all pairwise distances or globally meaningful inter-island spacing.

**Worked example, by hand.** Consider just two normalized relation probabilities, $p=(0.8,0.2)$ and $q=(0.5,0.5)$. The forward KL is $0.8\log(1.6)+0.2\log(0.4)$. Reversing arguments gives $0.5\log(0.625)+0.5\log(2.5)$. The unequal outputs below demonstrate why exchanging “data relations” and “display relations” changes an objective. This is an arithmetic KL fixture, not a complete t-SNE iteration.

**In Python.** `--item manifold`

```python
import numpy as np
p = np.array([.8,.2]); q = np.array([.5,.5])  # (2,)
print(round(np.sum(p*np.log(p/q)),6))
print(round(np.sum(q*np.log(q/p)),6))
```

**[run here]**

```text
0.192745
0.223144
```

All measured plots share observations, PCA preprocessing, and cluster colors. Silhouette uses the common PCA space. For Chapter 20 residuals, additionally specify token selection, layer, pooling, normalization, and document dependence.

**Common mistakes.**

- Comparing physical plot distances across methods.
- Selecting labels or clusters after seeing a pleasing layout.
- Treating random-seed stability as proof of semantic correctness.

**Where you will use this.** [§20.13, interpretation limits](20_inside_a_trained_transformer.md#2013-limits-what-these-tools-do-not-tell-you) and [§35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library).

**Exercises.**

1. ★ Is KL symmetric in the fixture?
2. ★★ What should stay fixed when comparing two layouts?
3. ★★ Why inspect neighbours in the original representation?
4. ★★★ Prove nonnegative KL for strictly positive finite distributions.

<details><summary>Solutions</summary>

1. No; the computed values differ because each divergence weights log ratios under a different distribution.
2. Hold observations, preprocessing, representation, and coloring fixed; record layout settings and seeds. Otherwise you cannot attribute differences to the layout algorithm.
3. A display can distort relationships. Retrieving actual nearest examples tests whether visible proximity corresponds to the information you intended to study.
4. Concavity of log gives $\sum_i p_i\log(q_i/p_i)\leq\log\sum_i p_i(q_i/p_i)=\log1=0$. Negating yields KL nonnegative; equality requires identical distributions on the support.

</details>

## Chapter G: evaluation is part of the model

> **Mental model:** the object you evaluate is the complete data-to-prediction procedure: transforms, model, search, threshold, and reporting rule. Changing any one of these changes the experiment, even if the classifier class name stays the same.

<a id="features"></a>
### 25. Feature engineering and train-owned pipelines

**Definition.** A fitted feature pipeline is a composition of transformations whose learned state—means, imputations, category vocabularies, encodings, and projections—is estimated only from the permitted training observations and then reused unchanged on new inputs.

**Why it exists / intuition.** Raw columns are not automatically useful numerical coordinates. Scaling changes distance and penalty geometry; one-hot encoding represents categories without inventing an ordinal distance; interactions let additive predictors express conditional effects.

```text
raw row -> impute -> encode / scale -> fixed column order -> model
```

The [prerequisite feature project](../prereq/research/machine_learning/projects/02_feature_pipeline/README.md) makes column meaning and ownership explicit. Its separate unknown-category coordinate distinguishes unseen labels from literal text such as `UNKNOWN`. Our shorter scikit-learn example instead uses `handle_unknown="ignore"`, which maps an unseen category to all zeros. These are different declared policies; neither should be silently substituted for the other.

**Worked example, by hand.** Fit the numerical scaler on $0,2,4$: mean two, variance $8/3$, query ten maps to $2\sqrt6$. Fit category vocabulary on `red, blue`; sorted one-hot columns are `blue, red`. Then red maps to $(0,1)$, blue to $(1,0)$, and unseen green maps to $(0,0)$ under our explicit ignore policy. The output meaning includes both column order and unknown handling.

**In Python.** `--item features`

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
s = StandardScaler().fit([[0.],[2.],[4.]])
e = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit([["red"],["blue"]])
print(np.round(s.transform([[10.]]),6))
print(e.categories_[0], e.transform([["green"]]))
```

**[run here]**

```text
[[4.898979]]
['blue' 'red'] [[0. 0.]]
```

Target encoding replaces a category by a smoothed target mean, for example $(\sum_{i:c_i=c}y_i+a\bar y)/(n_c+a)$. It must be cross-fitted: encode each training fold using targets from other folds, then fit the final category map on all development data for future rows. Otherwise a singleton category can reveal its own label. Outer validation folds must also remain outside every encoding fit. A `Pipeline` is necessary for ordinary transforms but does not automatically implement this supervised cross-fitting logic for arbitrary custom encoders.

**Common mistakes.**

- Scaling before the split.
- Giving category IDs artificial numerical distance.
- Letting a row's own target enter its encoded feature.

**Where you will use this.** [§35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library) also depends on a reproducible feature map. The paper's §3.4 learns embeddings jointly; it does not make every categorical encoding interchangeable.

**Exercises.**

1. ★ What state must a scaler retain?
2. ★★ Why can an intercept plus all one-hot columns be redundant?
3. ★★ How should a missing numeric value be distinguished from an observed mean?
4. ★★★ Prove positive-variance standardized training data have unit population variance.

<details><summary>Solutions</summary>

1. Training means, scales, feature order, and handling rules for constant or missing columns. Recomputing a mean at prediction time changes the model.
2. For known categories, their indicator columns sum to the all-ones intercept. The design has a linear dependence unless a column or the intercept is removed, or a declared regularized convention resolves it.
3. Add a missingness indicator while imputing using training-fitted state. Equal imputed numeric values do not imply equal observation histories.
4. For $z_i=(x_i-\bar x)/s$ and $s^2=n^{-1}\sum_i(x_i-\bar x)^2>0$, the mean is zero and $n^{-1}\sum_i z_i^2=s^2/s^2=1$. A constant column requires a separate branch.

</details>

Once the whole candidate is defined, model selection can compare complete procedures instead of partially leaked components.

<a id="cv"></a>
### 26. Cross-validation, nested search, and one standard error

**Definition.** $K$-fold cross-validation fits a complete candidate on each complementary training subset and averages its held-out fold losses; nested CV repeats hyperparameter selection inside each outer training subset and evaluates the selected procedure on the untouched outer fold.

**Why it exists / intuition.** Folds reuse scarce observations for validation across different fits. Searching their scores requires an outer evaluation of the selection procedure.

```text
outer training -> inner search -> refit winner -> outer held-out score
```

Grid search enumerates settings; random search samples declared distributions. Equalize search effort before comparing families. Reusing outer scores to redesign search makes them developmental. The executable `ml1.py --selection` demonstrates nested ridge search with fold-owned scaling; its measured output is retained in `nested_cv.json`.

The one-standard-error rule chooses the simplest candidate whose mean loss is at most the best mean plus the best candidate's estimated standard error. Define “simplest” in advance, such as shallower trees or stronger regularization. Fold losses share overlapping training data, so their sample standard deviation divided by $\sqrt K$ is a heuristic uncertainty summary, not a rigorous independent-sample confidence interval. See ESL §7.10 **[from docs]**.

**Worked example, by hand.** Candidate A has losses $(.20,.22,.18)$: mean $.20$, squared deviations sum $.0008$, sample variance $.0004$, and SE $.02/\sqrt3$. B has $(.19,.20,.18)$: mean $.19$, sample standard deviation $.01$, and SE $.01/\sqrt3$. B's threshold is $.19+.01/\sqrt3$. A lies above it and is not eligible, even if simpler.

**In Python.** `--item cv`

```python
import numpy as np
losses = np.array([[.20,.22,.18],[.19,.20,.18]])  # (2 models,3 folds)
means = losses.mean(axis=1); se = losses.std(axis=1,ddof=1)/np.sqrt(3)  # (2,)
best = means.argmin(); eligible = means <= means[best]+se[best]  # (2,)
print(np.round(means,6), np.round(se,6), eligible)
```

**[run here]**

```text
[0.2  0.19] [0.011547 0.005774] [False  True]
```

**Common mistakes.**

- Reporting the minimum inner CV score as unbiased search performance.
- Fitting preprocessing outside folds.
- Treating correlated fold scores as independent replications.

**Where you will use this.** [§42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) discusses uncertainty units; the paper's Table 3 ablations should not be read as a nested-CV experiment.

**Exercises.**

1. ★ Which observations may inner search access?
2. ★★ What is the statistical object evaluated by outer CV?
3. ★★ How does the rule change for a score you maximize?
4. ★★★ Prove a search minimum cannot exceed any candidate's estimated loss.

<details><summary>Solutions</summary>

1. Only the current outer training subset, including its targets and fitted preprocessing state. Outer held-out rows remain unavailable.
2. The full selection-and-fitting algorithm at the outer training size, not one universally fixed hyperparameter setting.
3. Eligible scores are at least the best mean minus its estimated standard error; choose the predeclared simplest eligible candidate.
4. By definition, a minimum over a set is no greater than any element of that set. Taking expectations preserves the inequality. If all estimates share the same true mean and are unbiased individually, this proves weak downward selection bias for the selected estimate.

</details>

Selection needs a metric. Classification offers several because ranking, decisions, and probability estimates answer different questions.

<a id="metrics"></a>
### 27. Precision, recall, F1, ROC-AUC, and PR-AUC

**Definition.** At a threshold, precision is $TP/(TP+FP)$, recall is $TP/(TP+FN)$, and $F_1=2TP/(2TP+FP+FN)$; ROC-AUC measures positive-versus-negative ranking, while a precision–recall area summarizes precision over increasing recall.

**Why it exists / intuition.** Confusion counts separate misses from false alarms. Ranking metrics compare score order; they do not assess numerical probability accuracy.

```text
                     actual positive  actual negative
predicted positive        TP               FP
predicted negative        FN               TN
```

Precision conditions on the prediction; recall conditions on the true class. Their denominators are therefore different populations. F1 is their harmonic mean: substitute $P=TP/(TP+FP)$ and $R=TP/(TP+FN)$ into $2PR/(P+R)$ and cancel to get the count formula. Undefined denominators require a declared policy.

**Worked example, by hand.** With $TP=2,FP=1,FN=1$, all three metrics equal $2/3$. For labels $(1,0,1,0)$ and scores $(.9,.8,.7,.1)$, positive-negative pairs produce three correct rankings out of four, so AUC is $.75$. Positives occur at ranked positions one and three, giving precision one and $2/3$. Each adds recall $1/2$, so average precision is $(1+2/3)/2=5/6$.

**In Python.** `--item metrics`

```python
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
TP, FP, FN = 2, 1, 1
print(round(TP/(TP+FP),6), round(TP/(TP+FN),6), round(2*TP/(2*TP+FP+FN),6))
y = np.array([1,0,1,0]); score = np.array([.9,.8,.7,.1])  # (4,)
print(roc_auc_score(y,score), round(average_precision_score(y,score),6))
```

**[run here]**

```text
0.666667 0.666667 0.666667
0.75 0.833333
```

ROC-AUC gives half credit to ties. Its empirical pair formula follows by sweeping the threshold: each negative increases false-positive rate by $1/n_-$, and the associated height counts the fraction of positives ranked above it, with trapezoidal tie handling. Average precision uses stepwise recall increments, $\sum_j\Delta R_jP_j$. Trapezoidal PR-AUC is a different interpolation; label the convention rather than calling both numbers interchangeable.

**Common mistakes.**

- Computing AUC from hard labels instead of continuous scores.
- Leaving the positive class unspecified.
- Comparing PR performance across prevalences without qualification.

**Where you will use this.** [§42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) supplies evaluation framing. The paper's BLEU scores in §6 measure another task, not these classification quantities.

**Exercises.**

1. ★ Which metric asks “how many real positives did we find?”
2. ★★ Can a monotone score transform change AUC?
3. ★★ Why can F1 ignore a large number of true negatives?
4. ★★★ Derive the tied-score AUC pair formula.

<details><summary>Solutions</summary>

1. Recall, because it divides detected positives by all actual positives.
2. A strictly increasing transform preserves every order and tie, so AUC is unchanged. A non-strict transform can create ties and change it.
3. Its count formula contains no $TN$. Increasing true negatives while holding other counts fixed leaves F1 unchanged, despite changing accuracy and prevalence.
4. Count all $n_+n_-$ positive-negative pairs. A higher positive score contributes one, a tie contributes one half, and a lower positive score contributes zero. Divide the sum by pair count. The half weight corresponds to averaging the two possible orderings within tied threshold jumps.

</details>

A good ranking can still produce misleading probabilities. Calibration asks a separate question.

<a id="calibration"></a>
### 28. Calibration and proper probability scores

**Definition.** A binary probabilistic predictor is calibrated when $\mathbb E[Y\mid p(X)]=p(X)$ almost surely; the Brier score is $\mathbb E[(p(X)-Y)^2]$ and log loss is $\mathbb E[-Y\log p-(1-Y)\log(1-p)]$.

**Why it exists / intuition.** Calibration compares probabilities with frequencies across groups of predictions. One observation cannot verify its assigned probability.

```text
predicted probability bucket -> observed positive fraction -> compare
```

**Theorem (Brier propriety).** At true conditional probability $q$, expected Brier loss is $q(1-p)^2+(1-q)p^2=(p-q)^2+q(1-q)$, uniquely minimized at $p=q$. Log loss has the analogous decomposition into Bernoulli entropy plus KL, linking back to [§16.6](16_probability_and_information_theory.md#166-cross-entropy-and-kl-divergence-the-loss-has-a-floor). Calibration alone is insufficient: always predicting population prevalence is calibrated but may fail to distinguish cases.

**Worked example, by hand.** Predictions $(.8,.8,.2,.2)$ meet labels $(1,0,0,0)$. Brier squared errors are $.04,.64,.04,.04$, totaling $.76$; mean is $.19$. With the two distinct probabilities as bins, the high bin's positive fraction is $.5$ and the low bin's zero. Weighted absolute gaps are $.5|.8-.5|+.5|.2-0|=.25$. This is a bin-dependent empirical calibration error, not the population definition.

**In Python.** `--item calibration`

```python
import numpy as np
p = np.array([.8,.8,.2,.2]); y = np.array([1.,0.,0.,0.])  # (4,)
brier = np.mean((p-y)**2)
ece = .5*abs(.8-.5)+.5*abs(.2-0.)
print(round(brier,6), round(ece,6))
```

**[run here]**

```text
0.19 0.25
```

Fit sigmoid or isotonic recalibration on separate calibration data or internal folds, never test targets. Reliability plots need bin counts and uncertainty because small-bin frequencies are noisy.

**Common mistakes.**

- Equating high ROC-AUC with calibrated probabilities.
- Tuning a calibrator on the final test labels.
- Reporting ECE without the binning rule.

**Where you will use this.** [§42.7](42_evaluation.md#427-calibration-refusal-and-safety-checks) and [§16.10](16_probability_and_information_theory.md#1610-calibration-does-70-mean-70) extend the topic. The paper's §5.4 label smoothing affects learned probabilities but does not guarantee calibration.

**Exercises.**

1. ★ What is the fixture's empirical high-bin frequency?
2. ★★ Can a constant forecast be calibrated?
3. ★★ Why can ECE decrease merely by changing bins?
4. ★★★ Prove Brier propriety by expanding the expectation.

<details><summary>Solutions</summary>

1. One positive among two observations gives one half, despite both forecasts being $.8$.
2. Yes, if it equals the population prevalence. It can remain uninformative about which particular cases are positive.
3. Binning merges different conditional errors and can cancel or conceal variation. ECE is a discretized statistic whose value depends on the partition.
4. Expand $q(1-2p+p^2)+(1-q)p^2=q-2pq+p^2$. Add and subtract $q^2$ to obtain $(p-q)^2+q-q^2$. Only the first term depends on $p$, minimized uniquely at $q$.

</details>

Probability quality matters especially when positive events are rare and mistakes have unequal costs.

<a id="imbalance"></a>
### 29. Class imbalance, prevalence, and decision costs

**Definition.** Class imbalance means unequal class prevalence; a cost-sensitive Bayes decision minimizes conditional expected decision cost using class probabilities and an explicit false-positive/false-negative cost model.

**Why it exists / intuition.** Majority prediction can have high accuracy and zero recall. Even strong detectors produce many false alarms when negatives dominate.

```text
rare positives + many negatives -> small false-positive rate can dominate alerts
```

Bayes' rule gives precision $\pi\,TPR/[\pi\,TPR+(1-\pi)FPR]$, where $\pi$ is positive prevalence, $TPR$ recall, and $FPR=FP/(FP+TN)$. Holding the class-conditional rates fixed while changing prevalence is an assumption about shift, not a general law of deployment.

**Worked example, by hand.** Let prevalence be $.01$, recall $.9$, and false-positive rate $.05$. The true-positive probability is $.009$ and false-positive probability $.0495$. Precision is $.009/(.009+.0495)=2/13$. An always-negative rule has accuracy $.99$ but recall zero. For costs $C_{FP}=1,C_{FN}=9$, predicting positive costs $1-p$ in expectation; negative costs $9p$. Positive is preferred when $1-p<9p$, or $p>.1$.

**In Python.** `--item imbalance`

```python
import numpy as np
prior, tpr, fpr = .01, .9, .05
precision = prior*tpr/(prior*tpr+(1-prior)*fpr)
print(round(precision,6), 1-prior)
Cfp, Cfn = 1., 9.
print(Cfp/(Cfp+Cfn))
```

**[run here]**

```text
0.153846 0.99
0.1
```

Weights and resampling alter fitting. Resample only within training folds; generated neighbours can otherwise leak. Recalibrate weighted probabilities for deployment where needed. Tune thresholds on development data using costs or capacity; no metric alone solves the decision problem.

**Common mistakes.**

- Calling majority accuracy a useful detector.
- Oversampling before splitting.
- Assuming a training class weight is a deployment probability adjustment.

**Where you will use this.** [§42.7](42_evaluation.md#427-calibration-refusal-and-safety-checks) includes rare-event evaluation. Token-frequency imbalance in the paper's §3.4 is related vocabulary, but its objective is not this binary cost rule.

**Exercises.**

1. ★ What is always-negative recall?
2. ★★ Why can precision change with prevalence?
3. ★★ Where may oversampling occur in CV?
4. ★★★ Derive the general optimal binary threshold under zero correct-decision costs.

<details><summary>Solutions</summary>

1. Zero whenever at least one true positive exists: none is detected.
2. Its denominator mixes true and false positives, and their relative numbers depend on the population's class proportions even if conditional error rates remain fixed.
3. Inside each training fold after the split. Validation rows retain the intended evaluation distribution.
4. Positive expected cost is $C_{FP}(1-p)$ and negative cost $C_{FN}p$. Choose positive when $C_{FP}<(C_{FP}+C_{FN})p$, giving threshold $C_{FP}/(C_{FP}+C_{FN})$. Equal expected costs require a declared tie rule.

</details>

A useful predictor still leaves a question: which inputs influence its output, and what kind of explanation does that supply?

<a id="interpretability"></a>
### 30. Feature importance and SHAP

**Definition.** Permutation importance measures a fitted model's score decrease when a feature is permuted under a declared evaluation distribution; SHAP assigns a prediction's difference from a baseline across features using Shapley values for a specified coalition value function.

**Why it exists / intuition.** Explanations summarize model use, not world interventions. Correlated features may substitute for one another when one is removed.

```text
baseline prediction + feature attributions = explained prediction
```

**[from docs]** Tree impurity importance aggregates training split improvements and can favor features with many possible split points. Permutation importance instead tests a particular model and score on supplied data. SHAP's coalition value depends on the background distribution and on how “missing” features are integrated out. [Scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [SHAP's introduction](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html). These are interpretation choices, not implementation trivia.

**Worked example, by hand.** For two features define coalition values $v(\varnothing)=1$, $v(\{A\})=3$, $v(\{B\})=4$, and $v(\{A,B\})=8$. Average A's incremental value over both orders: $\phi_A=[(3-1)+(8-4)]/2=3$. Similarly $\phi_B=[(4-1)+(8-3)]/2=4$. Baseline plus contributions is $1+3+4=8$. This exact coalition calculation needs no SHAP package and makes the allocation rule inspectable.

**In Python.** `--item interpretability`

```python
import numpy as np
v = {():1., (0,):3., (1,):4., (0,1):8.}
phi0 = .5*((v[(0,)]-v[()])+(v[(0,1)]-v[(1,)]))
phi1 = .5*((v[(1,)]-v[()])+(v[(0,1)]-v[(0,)]))
print(phi0, phi1, v[()]+phi0+phi1)
```

**[run here]**

```text
3.0 4.0 8.0
```

For $d$ features, Shapley value averages marginal contribution over all feature orderings, equivalently over subsets with weight $|S|!(d-|S|-1)!/d!$. Exact enumeration grows exponentially; specialized model algorithms exploit structure. A negative contribution means below-baseline influence under this value function, not that the feature is harmful or causally protective.

**Common mistakes.**

- Reading attribution as intervention effect.
- Ignoring correlated-feature substitution.
- Comparing explanations with different baselines as if identical.

**Where you will use this.** [§20.6, ablation](20_inside_a_trained_transformer.md#206-tool-4-ablation) also asks what a perturbation means. The paper's attention weights in Eq. (1) are not Shapley values.

**Exercises.**

1. ★ What baseline is used in the fixture?
2. ★★ Why can permutation create unrealistic observations?
3. ★★ Why can a redundant useful feature have low importance?
4. ★★★ Prove Shapley efficiency from the permutation definition.

<details><summary>Solutions</summary>

1. One, the empty-coalition value; it is part of the explanation specification.
2. Independent shuffling can combine correlated fields in ways absent from the real population. The score decrease then reflects that perturbation distribution too.
3. The model may retain equivalent information through another feature, so removing one changes little. Low measured importance is conditional on the fitted model and available alternatives.
4. In any feature ordering, sum each incremental contribution as the coalition grows. The sum telescopes to $v(\text{all})-v(\varnothing)$. Averaging over orderings preserves that sum, giving total attribution equal to the prediction-baseline difference.

</details>

## Chapter H: baselines as scientific instruments

> **Mental model:** model families are hypotheses about useful structure. Compare them under the same task, data access, search budget, and uncertainty protocol. A larger architecture earns its complexity through evidence.

<a id="classical_deep"></a>
### 31. When classical methods beat deep learning

**Definition.** A baseline comparison is a controlled evaluation of complete learning procedures under a shared data protocol and metric; a claim that one family “wins” must specify the task distribution, training size, representation, tuning budget, and uncertainty unit.

**Why it exists / intuition.** Tabular features often encode domain knowledge already. Trees exploit thresholds; linear methods exploit supplied representations. Pretraining, raw inputs, and larger datasets can change the comparison.

```text
raw task + available representation + budget -> candidate procedures -> evidence
```

This is a research question, not a rule that trees always beat neural networks. Grinsztajn, Oyallon, and Varoquaux, [*Why do tree-based models still outperform deep learning on typical tabular data?*](https://arxiv.org/abs/2207.08815), report benchmark evidence under their experimental scope **[from docs]**. It does not settle every modern pretrained tabular system or domain.

| Situation | Useful starting comparison | What could reverse the result |
|---|---|---|
| Small table with meaningful columns | Regularized linear model and boosted trees | Useful external pretraining or strong shared structure |
| Sparse token counts | Logistic regression and naive Bayes | Context and order carrying essential information |
| Images or raw sequences | Pretrained representation plus simple head | Sufficient data and compute for task-specific representation learning |
| Strict latency or explanation constraints | Compact linear model or shallow tree | A larger model's measured benefit exceeding operational cost |

**Worked example, by hand.** On three paired tasks, model A has losses $(.1,.2,.3)$ and B $(.2,.2,.5)$. Differences A minus B are $(-.1,0,-.2)$, averaging $-.1$. A wins two tasks and ties one. This synthetic arithmetic does not prove a model-family ranking: tasks need comparable loss scales, and uncertainty should treat tasks as the sampling units if the claim concerns new tasks.

**In Python.** `--item classical_deep`

```python
import numpy as np
loss = np.array([[.1,.2,.3],[.2,.2,.5]])  # (2 models,3 paired tasks)
d = loss[0]-loss[1]  # (3,)
print(np.round(d,6), round(d.mean(),6))
print(np.sum(d<0), np.sum(d==0))
```

**[run here]**

```text
[-0.1  0.  -0.2] -0.1
2 1
```

**Common mistakes.**

- Comparing a tuned model against a neglected baseline.
- Counting many rows as many independent tasks.
- Calling an unmeasured deep-learning comparison a result.

**Where you will use this.** [§20.7](20_inside_a_trained_transformer.md#207-tool-5-probing) separates representation quality from readout complexity. The paper's Table 2 is a task-specific comparison, not a universal architecture ranking.

**Exercises.**

1. ★ Which model has smaller mean loss in the fixture?
2. ★★ Why include wall-clock and inference cost?
3. ★★ Why is a frozen pretrained embedding plus linear head a hybrid?
4. ★★★ Prove paired differences retain covariance in their uncertainty.

<details><summary>Solutions</summary>

1. A; its mean paired difference is negative.
2. Scientific and operational usefulness depend on resource constraints. A small score gain may require unacceptable training, memory, or serving cost; report both rather than hiding the tradeoff.
3. The feature extractor uses deep representation learning, while the task-specific predictor is classical. Calling the whole pipeline “linear” omits where most representational capacity came from.
4. For paired losses $A,B$, $\operatorname{Var}(A-B)=\operatorname{Var}(A)+\operatorname{Var}(B)-2\operatorname{Cov}(A,B)$ by expansion. Independent resampling discards that covariance and answers a different comparison question.

</details>

The final item puts the protocol into executable form and gives the reader a concrete result to challenge.

<a id="lab"></a>
### 32. A complete tabular lab: linear to stacking

**Definition.** Stacking fits a meta-predictor on out-of-fold predictions from base learners, then refits the base learners on development data; held-out evaluation assesses this complete procedure after its configuration is fixed.

**Why it exists / intuition.** Stacking learns to combine complementary scores. In-sample base predictions are unrealistically easy meta-training inputs; out-of-fold scores approximate future inputs.

```text
base inner folds -> out-of-fold scores -> fit meta-model
all development -> refit bases         -> frozen stack -> test
```

Run [tabular_lab.py](../code/ml/tabular_lab.py) on scikit-learn's bundled Wisconsin diagnostic breast-cancer dataset, under the row-sampling protocol stated here. Malignant is the positive class; the loader's target encoding is inverted explicitly. This is an educational benchmark, not a clinical validation claim. The numerical arrays are below the requested dataset-size limit; the exact byte count and source description are recorded in `protocol.json`. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).

The candidates are standardized logistic regression, a shallow tree, a random forest, histogram boosting, and a logistic stack of linear and boosting predictions. Stratified development CV selects by mean ROC-AUC. Each stacking fit has its own internal folds, so outer validation data never train its bases or meta-model. Configurations, identities, data fingerprint, and the selected name are written before test prediction. The test leaderboard is descriptive; it does not select another winner.

**Worked example, by hand.** Before the full leaderboard, consider three correct predictions among four: accuracy is $3/4$. A normal approximation centered directly at that fraction behaves poorly near probability boundaries. The Wilson interval inverts the binomial score inequality. With normal cutoff $z=1.96$, center is $(\hat p+z^2/(2n))/(1+z^2/n)$ and half-width is $z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}/(1+z^2/n)$. Substituting $n=4,\hat p=.75$ yields the printed endpoints. This hand interval is not the AUC bootstrap used in the actual lab.

**In Python.** `--item lab`

```python
import numpy as np
correct = np.array([1.,1.,1.,0.])  # (4,)
p = correct.mean(); z = 1.96; n = len(correct)
center = (p+z*z/(2*n))/(1+z*z/n)
half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
print(p, round(center-half,6), round(center+half,6))
```

**[run here]**

```text
0.75 0.300636 0.954414
```

**Common mistakes.**

- Training the meta-model on in-sample base predictions.
- Re-selecting after seeing the test leaderboard.
- Treating fixed-fit bootstrap intervals as training-procedure uncertainty.

**Where you will use this.** [§42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) and [§42.9](42_evaluation.md#429-reporting-verification-and-troubleshooting) develop the reporting contract.

**Exercises.**

1. ★ Which candidate wins according to the saved selection rule?
2. ★★ Why resample the same test indices for all models?
3. ★★ What does the bootstrap omit?
4. ★★★ Derive the Wilson interval formula from the score inequality.

<details><summary>Solutions</summary>

1. Stacking wins development CV in the recorded run. The slightly higher linear test AUC does not change that pre-test decision.
2. The predictions concern the same observations. Shared resamples preserve paired difficulty and permit direct uncertainty intervals for AUC differences.
3. Fits are held fixed, so it omits variation from new training samples, search decisions, and new institutions or collection processes. Class-stratified resampling also conditions on the observed class counts. The displayed intervals are pointwise, not simultaneous guarantees for the whole table.
4. Start with $(\hat p-p)^2\leq z^2p(1-p)/n$. Rearrange to $(1+z^2/n)p^2-(2\hat p+z^2/n)p+\hat p^2\leq0$. The quadratic roots give the center and half-width above. Approximate coverage comes from the score-test approximation; the algebra itself does not create exact finite-sample coverage.

</details>


## Measurements and reproduction

These commands were **[run here]**, using the CPU only:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python code/ml/ml1.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/ml1-mpl NUMBA_CACHE_DIR=/tmp/ml1-numba .venv/bin/python code/ml/ml1.py --experiments --embeddings /home/learner/.cache/tutorial_data/rag_index/minilm_index.npz
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python code/ml/tabular_lab.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python -m pytest code/ml/test_ml1.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

The embedding path is this workstation's Chapter 35 cache. A portable copy of the actual sampled vectors and source indices is retained at `runs/ml/ml1/embedding_sample.npz`; pass that file to replay their geometry. It contains embeddings, not source texts or semantic labels. The source hash is in `experiments.json`.

The synthetic regression check used 600 rows and 8 nonintercept features. QR training MSE was 0.00969896; maximum prediction difference from scikit-learn was 3.91e-14. The single QR timing was 0.000199 seconds, an illustrative local measurement rather than a benchmark.

The text lab’s training phrases are `win prize`, `win cash`, `prize cash`, `team meeting`, `team project`, and `meeting project`. The first group has label one. Query probabilities for `win prize cash`, `team meeting`, and unseen `unknown` were **0.964286, 0.100000, 0.500000**. The last query has no known words and falls back to the equal priors. NumPy and scikit-learn agreed within **3.33e-16**.

![Five paired seeds: accuracy falls as nuisance dimensions increase; nearest-to-farthest distance ratios rise.](figures/ml/ml1_curse.png)

| Dimensions | Seed-zero accuracy | Nearest/farthest ratio |
|---|---:|---:|
| 2 | 0.983333 | 0.018276 |
| 10 | 0.846667 | 0.269591 |
| 50 | 0.763333 | 0.583306 |
| 100 | 0.660000 | 0.685517 |

Question: do irrelevant coordinates hurt kNN? Every paired seed answers yes, ruling out "more features cannot hurt". The mechanism and repairs are tested in the [🔬 Do](#do-curse).

![Same MiniLM sample and k-means colors in PCA, t-SNE, and UMAP layouts.](figures/ml/ml1_embeddings.png)

The source had 15,457 vectors with 384 coordinates. We sampled 400, normalized them, retained twelve PCA coordinates, and fitted six clusters. K-means silhouette was 0.134136; diagonal-GMM silhouette was 0.095908. The GMM converged by its stopping criterion. Silhouette compares within-cluster distance with nearest-other-cluster distance, normalized by the larger; these modest values do not establish semantic categories.

The tabular arrays occupy 141,112 bytes. The split contains 426 development and 143 test rows. Below, CIs use paired class-stratified test bootstrap resamples with fixed models, as specified in item 32.

| Model | Dev CV AUC | Test AUC | 95% test bootstrap CI | Accuracy | Fit + CV seconds |
|---|---:|---:|---|---:|---:|
| stacking | 0.9940 | 0.9956 | [0.9872, 1.0000] | 0.9790 | 0.711 |
| linear | 0.9930 | 0.9958 | [0.9878, 1.0000] | 0.9860 | 0.016 |
| forest | 0.9912 | 0.9835 | [0.9524, 1.0000] | 0.9650 | 0.315 |
| boosting | 0.9876 | 0.9889 | [0.9681, 1.0000] | 0.9650 | 0.182 |
| tree | 0.9509 | 0.9757 | [0.9475, 0.9972] | 0.9580 | 0.015 |

The selected stack minus linear test-AUC difference was -0.000210, with paired interval [-0.001887, 0.000839]. This run does not establish a stacking advantage. No neural network, XGBoost, or LightGBM benchmark was run.


<a id="do-curse"></a>
### 🔬 Do: measure the curse of dimensionality

**Research move:** an oracle ablation and two realizable repairs, paired over seeds. Hypothesis: the 98 nuisance coordinates dominate distance, so keeping the informative pair restores accuracy; PCA cannot find it (all coordinates have unit variance); a supervised $F$-score filter can.

**Prediction** (in `work/day0/ml1/log.md`, before running): oracle beats all-coordinates in ____/5 seeds by at least ____; PCA's mean is ____ (below 0.75 means no repair); the filter matches the oracle in ____/5.

**Design:** the curse run's data, seeds 0–4, 700/300 split, $k=5$; repairs fitted on training rows. Metric: held-out accuracy, compared per seed. Variance source: five seeds; report the range. **[run here]**, about a second:

```bash
mkdir -p work/day0/ml1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python - <<'PY' | tee work/day0/ml1/ablation.txt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
for seed in range(5):  # code/ml/ml1.py's curse data at 100 dimensions
    rng=np.random.default_rng(seed); s=rng.normal(size=(1000,2)); y=(s.sum(1)>0)*1
    X=np.column_stack([s,rng.normal(size=(1000,98))]); t=slice(0,700); v=slice(700,None)
    arms={'all':X,'oracle':X[:,:2],'pca':PCA(2,svd_solver='full').fit(X[t]).transform(X),
          'filter':SelectKBest(f_classif,k=2).fit(X[t],y[t]).transform(X)}
    print(seed,{k:round(KNN(5).fit(A[t],y[t]).score(A[v],y[v]),4) for k,A in arms.items()})
PY
```

**What would change your mind:** the oracle losing in any seed, PCA recovering, or the filter missing. **Not shown:** for labels like $x_1x_2>0$ no single coordinate predicts the label, so a univariate filter may fail.

<details><summary>Author's reference [run here]; open after scoring.</summary>

Means: all 0.638 (seed 0 matches the table's 0.66), oracle 0.988, PCA 0.511 (below doing nothing), filter 0.988; oracle minus all +0.32 to +0.40 in every seed.

</details>

<a id="act-log"></a>
### 📓 Act: record and critique

Log date, question, prediction, result, surprise, prediction score (*hit*, *near* or *miss*) and next in `work/day0/ml1/log.md`. **Done when** `test -s work/day0/ml1/ablation.txt && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/ml1/log.md && echo PASS` prints PASS.

Open questions: does the filter survive $x_1x_2>0$? Does metric learning help ([§35.8](35_reasoning_agents_rag_moe.md#358-build-it-a-retriever-over-this-tutorials-own-library))?

**Submit for critique** with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md); record your response.

## Sources and prerequisite provenance

- Hastie, Tibshirani, Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/): regression, selection, trees, boosting, and SVMs. Abbreviated ESL above.
- James et al., [*An Introduction to Statistical Learning*](https://www.statlearning.com/): accessible complementary treatment and applied exercises. Abbreviated ISLR.
- Bishop, [*Pattern Recognition and Machine Learning*](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): exponential families, mixtures, and latent-variable inference. Abbreviated PRML.
- [ML01](../prereq/research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md): finite risk fixture and constant-fit exercise; [ML02](../prereq/research/machine_learning/lessons/ml02_linear_regression_with_qr.md): regression/QR fixture and geometry exercises.
- [ML03](../prereq/research/machine_learning/lessons/ml03_features_and_owned_preprocessing.md), [ML04](../prereq/research/machine_learning/lessons/ml04_regularized_regression_and_capacity.md), and [pipeline project](../prereq/research/machine_learning/projects/02_feature_pipeline/TUTORIAL.md): train-owned transforms, unit-variance proof, centered ridge, penalty conversion, and scaling exercises, adapted here with local solutions.
- [Probability §052](../prereq/lessons/06_probability/052_conditional_probability_bayes_and_independence.md), [§054](../prereq/lessons/06_probability/054_expectation_and_conditional_expectation.md), and [§055](../prereq/lessons/06_probability/055_variance_covariance_and_correlation.md): Bayes, conditional expectation, and covariance derivations supporting items 1, 8, 12, 15, and 29.

Next: [Neural networks foundations: from neuron to deep MLP →](00_nn_foundations_1_from_neuron_to_deep_mlp.md)
